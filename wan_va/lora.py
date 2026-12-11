"""Dependency-free LoRA utilities for LingBot-VA's custom Wan transformer."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.distributed.tensor import DTensor

from .distributed.util import _materialize_dtensor


CHECKPOINT_WRAPPER_SEGMENT = "._checkpoint_wrapped_module"
STAGE_RESIDUAL_WEIGHTS = {"stage_residual.down.weight", "stage_residual.up.weight"}


def canonical_parameter_name(name: str) -> str:
    """Remove activation-checkpoint wrapper segments from saved adapter keys."""
    return name.replace(CHECKPOINT_WRAPPER_SEGMENT, "")


class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable low-rank residual."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"LoRA dropout must be in [0, 1), got {dropout}")

        self.base_layer = base_layer
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.lora_A = nn.Parameter(
            torch.empty(
                self.rank,
                base_layer.in_features,
                device=base_layer.weight.device,
                dtype=base_layer.weight.dtype,
            )
        )
        self.lora_B = nn.Parameter(
            torch.zeros(
                base_layer.out_features,
                self.rank,
                device=base_layer.weight.device,
                dtype=base_layer.weight.dtype,
            )
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.base_layer.requires_grad_(False)

    @property
    def weight(self):
        return self.base_layer.weight

    @property
    def bias(self):
        return self.base_layer.bias

    @property
    def in_features(self):
        return self.base_layer.in_features

    @property
    def out_features(self):
        return self.base_layer.out_features

    def forward(self, inputs):
        base_output = self.base_layer(inputs)
        lora_output = torch.nn.functional.linear(self.dropout(inputs), self.lora_A)
        lora_output = torch.nn.functional.linear(lora_output, self.lora_B)
        return base_output + lora_output * self.scaling


def _set_child_module(parent: nn.Module, child_name: str, module: nn.Module) -> None:
    if child_name.isdigit() and isinstance(parent, (nn.ModuleList, nn.Sequential)):
        parent[int(child_name)] = module
    else:
        setattr(parent, child_name, module)


def inject_lora(
    model: nn.Module,
    target_modules: str,
    rank: int,
    alpha: float,
    dropout: float = 0.0,
) -> list[str]:
    """Replace matching ``nn.Linear`` modules and return their canonical names."""
    pattern = re.compile(target_modules)
    matches = [
        (name, module)
        for name, module in model.named_modules()
        if name and isinstance(module, nn.Linear) and pattern.fullmatch(name)
    ]
    if not matches:
        linear_examples = [name for name, module in model.named_modules() if isinstance(module, nn.Linear)][:20]
        raise ValueError(
            f"LoRA target regex matched no linear modules: {target_modules!r}. "
            f"Example linear module names: {linear_examples}"
        )
    model.requires_grad_(False)
    for name, module in matches:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        _set_child_module(parent, child_name, LoRALinear(module, rank, alpha, dropout))
    return [name for name, _ in matches]


def mark_only_lora_trainable(model: nn.Module, *, train_stage_gate: bool = False) -> None:
    """Restore the intended freeze state after FSDP/model-wide state changes."""
    model.requires_grad_(False)
    found = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.lora_A.requires_grad_(True)
            module.lora_B.requires_grad_(True)
            found += 1
    if found == 0:
        raise RuntimeError("no LoRALinear modules found after model setup")
    if train_stage_gate:
        model.stage_gate.requires_grad_(True)
        model.condition_embedder.text_embedder.requires_grad_(False)
        if hasattr(model, "stage_residual"):
            model.stage_residual.requires_grad_(True)


def trainable_parameter_counts(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return int(trainable), int(total)


def gather_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Collect only adapter tensors, avoiding a full 5B-parameter state dict."""
    state = {}
    for name, parameter in model.named_parameters():
        canonical_name = canonical_parameter_name(name)
        if not (canonical_name.endswith((".lora_A", ".lora_B"))
                or (canonical_name in STAGE_RESIDUAL_WEIGHTS | {"stage_gate"} and parameter.requires_grad)):
            continue
        if isinstance(parameter, DTensor):
            value = _materialize_dtensor(parameter)
        else:
            value = parameter.detach().cpu()
        state[canonical_name] = value.contiguous()
    if not state:
        raise RuntimeError("no LoRA parameters were found while saving the adapter")
    return state


def load_lora_adapter(model: nn.Module, adapter_dir: str | Path) -> dict:
    """Inject and load an adapter into an unsharded base transformer."""
    adapter_dir = Path(adapter_dir)
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    inject_lora(
        model,
        target_modules=config["target_modules"],
        rank=int(config["rank"]),
        alpha=float(config["alpha"]),
        dropout=float(config.get("dropout", 0.0)),
    )
    tensors = load_file(adapter_dir / "adapter_model.safetensors", device="cpu")
    if config.get("stage_condition"):
        if "stage_gate" not in tensors:
            raise KeyError("stage-conditioned adapter is missing stage_gate")
        if config.get("stage_projection"):
            raise ValueError("An independent stage projector adapter cannot load as a stage residual adapter")
        residual_rank = int(config.get("stage_residual_rank", 0))
        if residual_rank:
            missing_residual = STAGE_RESIDUAL_WEIGHTS - tensors.keys()
            if missing_residual:
                raise KeyError(f"stage-conditioned adapter is missing {sorted(missing_residual)}")
        model.enable_stage_condition(residual_rank=residual_rank,
                                     isolated_vae=bool(config.get("isolated_stage_vae")))
    parameters = {
        canonical_parameter_name(name): parameter
        for name, parameter in model.named_parameters()
    }
    missing = sorted(set(tensors) - set(parameters))
    if missing:
        raise KeyError(f"adapter parameters do not exist in the base model: {missing[:10]}")
    with torch.no_grad():
        for name, value in tensors.items():
            parameters[name].copy_(value.to(parameters[name]))
    return config
