"""LoRA recovery fine-tuning with optional stage conditioning."""

import argparse
import gc
import json
import os

import torch
import torch.distributed as dist
from safetensors.torch import save_file

from . import train_recovery as full_train
from .lora import (
    gather_lora_state_dict,
    inject_lora,
    load_lora_adapter,
    mark_only_lora_trainable,
    trainable_parameter_counts,
)


_ORIGINAL_LOAD_TRANSFORMER = full_train.load_transformer
_ACTIVE_CONFIG = None


def _load_transformer_with_lora(*args, **kwargs):
    if _ACTIVE_CONFIG.resume_adapter:
        # Load the same frozen transformer used to train this adapter.
        args = (_ACTIVE_CONFIG.resume_adapter_base_transformer,) + args[1:]
    model = _ORIGINAL_LOAD_TRANSFORMER(*args, **kwargs)
    _ACTIVE_CONFIG.lora_base_transformer_path = os.path.abspath(args[0])
    if _ACTIVE_CONFIG.resume_adapter:
        adapter_config = load_lora_adapter(model, _ACTIVE_CONFIG.resume_adapter)
        matched_modules = adapter_config["matched_modules"]
    else:
        matched_modules = inject_lora(
            model,
            target_modules=_ACTIVE_CONFIG.lora_target_modules,
            rank=_ACTIVE_CONFIG.lora_rank,
            alpha=_ACTIVE_CONFIG.lora_alpha,
            dropout=_ACTIVE_CONFIG.lora_dropout,
        )
    _ACTIVE_CONFIG.lora_matched_modules = matched_modules
    if _ACTIVE_CONFIG.rank == 0:
        full_train.logger.info(
            "Injected LoRA into %d linear modules (rank=%d, alpha=%g, dropout=%g)",
            len(matched_modules),
            _ACTIVE_CONFIG.lora_rank,
            _ACTIVE_CONFIG.lora_alpha,
            _ACTIVE_CONFIG.lora_dropout,
        )
    return model


class LoRARecoveryTrainer(full_train.Trainer):
    """Reuse recovery sampling and train the adapter and optional stage gate."""

    def __init__(self, config):
        super().__init__(config)

        # The full trainer intentionally enables the complete transformer. Restore
        # the LoRA-only freeze state and replace its still-empty optimizer.
        mark_only_lora_trainable(
            self.transformer, train_stage_gate=bool(config.recovery_stage_cache))
        del self.optimizer
        del self.lr_scheduler
        gc.collect()

        trainable_parameters = [
            parameter for parameter in self.transformer.parameters() if parameter.requires_grad
        ]
        self.optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            eps=1e-8,
            weight_decay=config.weight_decay,
            fused=True,
            foreach=False,
        )
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda step: full_train.warmup_constant_lambda(
                step, warmup_steps=config.warmup_steps
            ),
        )

        if config.resume_adapter:
            self.step = config.resume_adapter_step
            learning_rate = config.learning_rate * full_train.warmup_constant_lambda(
                self.step, warmup_steps=config.warmup_steps
            )
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate
            scheduler_state = self.lr_scheduler.state_dict()
            scheduler_state.update(
                last_epoch=self.step,
                _step_count=self.step + 1,
                _last_lr=[group["lr"] for group in self.optimizer.param_groups],
            )
            self.lr_scheduler.load_state_dict(scheduler_state)
            if config.rank == 0:
                full_train.logger.warning(
                    "Continuing adapter %s from step %d to %d with a fresh "
                    "optimizer and data iterators",
                    config.resume_adapter, self.step, config.num_steps,
                )

        trainable, total = trainable_parameter_counts(self.transformer)
        if config.rank == 0:
            full_train.logger.info(
                "LoRA trainable parameters: %s / %s (%.4f%%)",
                f"{trainable:,}",
                f"{total:,}",
                100.0 * trainable / total,
            )
            if config.enable_wandb:
                self.wandb.config.update(
                    {
                        "lora/trainable_parameters": trainable,
                        "lora/total_parameters": total,
                        "lora/trainable_fraction": trainable / total,
                    },
                    allow_val_change=True,
                )

    def save_checkpoint(self):
        """Save adapter tensors only; the base transformer remains external."""
        try:
            adapter_state = gather_lora_state_dict(self.transformer)
            if self.config.rank == 0:
                checkpoint_dir = self.save_dir / f"checkpoint_step_{self.step}"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                save_file(adapter_state, checkpoint_dir / "adapter_model.safetensors")
                adapter_config = {
                    "format": "lingbot_va_lora_v1",
                    "rank": self.config.lora_rank,
                    "alpha": self.config.lora_alpha,
                    "dropout": self.config.lora_dropout,
                    "target_modules": self.config.lora_target_modules,
                    "matched_modules": self.config.lora_matched_modules,
                    "base_transformer_path": self.config.lora_base_transformer_path,
                    "training_step": self.step,
                    "stage_condition": bool(self.config.recovery_stage_cache),
                    "stage_projection": bool(self.transformer.config.get("stage_projection")),
                    "isolated_stage_vae": bool(self.transformer.config.get("isolated_stage_vae")),
                }
                with open(checkpoint_dir / "adapter_config.json", "w", encoding="utf-8") as handle:
                    json.dump(adapter_config, handle, indent=2, ensure_ascii=False)
                full_train.logger.info("LoRA adapter saved to %s", checkpoint_dir)
            if dist.is_initialized():
                dist.barrier()
        except Exception:
            if self.config.rank == 0:
                full_train.logger.exception("Failed to save LoRA adapter")
            if dist.is_initialized():
                dist.barrier()
            raise


def main():
    parser = argparse.ArgumentParser(description="LoRA recovery fine-tuning for LingBot-VA")
    parser.add_argument("--config-name", default="robotwin_train")
    parser.add_argument("--save-root", default=None)
    model_source = parser.add_mutually_exclusive_group()
    model_source.add_argument(
        "--base-model-path", default=None,
        help="Local base model directory containing transformer/; initialize a new LoRA adapter.",
    )
    model_source.add_argument(
        "--resume-adapter", default=None,
        help="Continue adapter weights and training_step with a fresh optimizer.",
    )
    parser.add_argument(
        "--num-steps", type=int, default=None,
        help="Total optimizer steps including the steps already in the checkpoint.",
    )
    parser.add_argument('--data-mode', choices=('clean', 'recovery', 'mixed'), default='mixed',
                        help='Choose nominal-only, recovery-only, or mixed training data.')
    parser.add_argument("--clean-dataset-path", default=None)
    parser.add_argument("--recovery-dataset-path", default=None)
    parser.add_argument("--recovery-stage-cache", default=None,
                        help="Stage sidecar generated by script.prepare_recovery_stages")
    parser.add_argument("--recovery-ratio", type=float, default=0.5)
    parser.add_argument("--mixture-seed", type=int, default=42)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=float, default=None)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default=r"blocks\.\d+\.(attn[12]\.to_[qkv]|ffn\.net\.(0\.proj|2))|action_embedder|action_proj_out",
        help="Full-match regex over transformer Linear module names",
    )
    args = parser.parse_args()
    if args.data_mode == 'clean':
        args.recovery_ratio = 0.0
    elif args.data_mode == 'recovery':
        args.recovery_ratio = 1.0
    elif not 0 < args.recovery_ratio < 1:
        parser.error('mixed mode requires 0 < --recovery-ratio < 1')
    if args.recovery_ratio < 1 and not args.clean_dataset_path:
        parser.error('--clean-dataset-path is required for clean/mixed mode')
    if args.recovery_ratio > 0 and not args.recovery_dataset_path:
        parser.error('--recovery-dataset-path is required for recovery/mixed mode')

    if args.recovery_stage_cache and args.recovery_ratio == 0:
        parser.error("--recovery-stage-cache requires recovery samples")

    global _ACTIVE_CONFIG
    config = full_train.VA_CONFIGS[args.config_name]
    if args.base_model_path:
        base_root = os.path.realpath(os.path.expanduser(args.base_model_path))
        if not os.path.isfile(os.path.join(base_root, "transformer", "config.json")):
            parser.error("--base-model-path must contain transformer/config.json")
        config.wan22_pretrained_model_name_or_path = base_root
        config.resume_from = None
    config.data_mode = args.data_mode
    config.lora_rank = args.lora_rank
    config.lora_alpha = args.lora_alpha if args.lora_alpha is not None else float(args.lora_rank)
    config.lora_dropout = args.lora_dropout
    config.lora_target_modules = args.lora_target_modules
    if args.num_steps is not None:
        if args.num_steps < 1:
            parser.error("--num-steps must be positive")
        config.num_steps = args.num_steps
    config.resume_adapter = None
    config.resume_adapter_step = 0
    if args.resume_adapter:
        adapter_dir = os.path.abspath(os.path.expanduser(args.resume_adapter))
        config_path = os.path.join(adapter_dir, "adapter_config.json")
        weights_path = os.path.join(adapter_dir, "adapter_model.safetensors")
        if not os.path.isfile(config_path) or not os.path.isfile(weights_path):
            parser.error("--resume-adapter requires adapter_config.json and adapter_model.safetensors")
        with open(config_path, encoding="utf-8") as handle:
            adapter_config = json.load(handle)
        if adapter_config.get("format") != "lingbot_va_lora_v1":
            parser.error("unsupported adapter checkpoint format")
        if adapter_config.get("stage_condition") and not args.recovery_stage_cache:
            parser.error("resuming a stage adapter requires --recovery-stage-cache")
        try:
            config.resume_adapter_step = int(adapter_config["training_step"])
            config.lora_rank = int(adapter_config["rank"])
            config.lora_alpha = float(adapter_config["alpha"])
            config.lora_dropout = float(adapter_config.get("dropout", 0.0))
            config.lora_target_modules = adapter_config["target_modules"]
            base_path = os.path.abspath(os.path.expanduser(adapter_config["base_transformer_path"]))
        except (KeyError, TypeError, ValueError) as error:
            parser.error(f"invalid adapter checkpoint metadata: {error}")
        if not 0 <= config.resume_adapter_step < config.num_steps:
            parser.error("checkpoint training_step must be below --num-steps (or configured num_steps)")
        if not os.path.isfile(os.path.join(base_path, "config.json")):
            parser.error(f"adapter base transformer is unavailable: {base_path}")
        config.resume_adapter = adapter_dir
        config.resume_adapter_base_transformer = base_path
        config.resume_from = None
    _ACTIVE_CONFIG = config

    full_train.load_transformer = _load_transformer_with_lora
    full_train.Trainer = LoRARecoveryTrainer
    full_train.run(args)


if __name__ == "__main__":
    full_train.init_logger()
    main()
