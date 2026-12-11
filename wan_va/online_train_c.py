# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import argparse
import os
import signal
import shutil
import sys
import time
from pathlib import Path

env = os.environ
env.setdefault("NCCL_IB_DISABLE", "1")
env.setdefault("NCCL_P2P_DISABLE", "1")
env.setdefault("TOKENIZERS_PARALLELISM", "false")
env.setdefault("PYTHONFAULTHANDLER", "1")
env.setdefault("TORCH_DISTRIBUTED_DEBUG", "OFF")
env.setdefault("OMP_NUM_THREADS", "1")
env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
env.setdefault("TORCH_DISTRIBUTED_DISABLE_COALESCED_COLLECTIVES", "1")

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
    StateDictOptions,
)
from safetensors.torch import save_file, load_file
import json
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from configs import VA_CONFIGS
from distributed.fsdp import shard_model, apply_ac
from distributed.util import (
    _configure_model,
    init_distributed,
    dist_mean,
    dist_max,
    gather_full_state_dict,
)
from einops import rearrange
from modules.utils import (
    load_transformer,
    load_vae,
)
from utils import (
    init_logger,
    logger,
    get_mesh_id,
    sample_timestep_id,
    data_seq_to_patch,
    warmup_constant_lambda,
    FlowMatchScheduler
)

from dataset.online_pkl_dataset import (
    OnlineIdmPklDataset,
    online_pkl_collate,
)
import gc
from wandb_utils import init_wandb_run, log_wandb_metrics


class PreencodedOnlineIdmDataset(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def preencoded_online_collate(batch):
    if len(batch) == 1:
        return batch[0]
    collated = {}
    for key in batch[0]:
        values = [sample[key] for sample in batch]
        if torch.is_tensor(values[0]):
            collated[key] = torch.cat(values, dim=0)
        else:
            collated[key] = values
    return collated


class Trainer:
    def __init__(self, config):
        self.step = 0
        self.config = config
        self.wandb_run = init_wandb_run(config, "idm")
        self.device = torch.device(f"cuda:{config.local_rank}")
        self.dtype = config.param_dtype
        self.patch_size = config.patch_size
        self.online_buffer_path = getattr(config, "online_buffer_path", None)
        self.use_online_buffer = self.online_buffer_path is not None
        self.vae = None
        self.online_buffer_preencoded = False

        self.gradient_accumulation_steps = getattr(config, 'gradient_accumulation_steps', 1)
        self.train_loader_iter = None
        self.train_loader = None
        self.train_task = getattr(config, 'train_task', 'idm')
        self.loaded_transformer_path = None
        self.daemon_mode = bool(getattr(config, "daemon_mode", False))
        self._signal_checkpoint_in_progress = False
        self._install_signal_handlers()
        if self.train_task != 'idm':
            raise NotImplementedError(
                f"train_c.py currently supports IDM training only, got {self.train_task}.")
        self.idm_use_empty_text = getattr(config, 'idm_use_empty_text', True)
        self.randomize_train_attention = getattr(config, 'randomize_train_attention', False)
        self.train_chunk_size = getattr(config, 'train_chunk_size',
                                        config.frame_chunk_size)
        self.train_attn_window = getattr(config, 'train_attn_window',
                                         config.attn_window)
        self.empty_text_emb = None
        if self.idm_use_empty_text:
            if not hasattr(config, 'empty_emb_path'):
                raise ValueError("IDM training with empty text requires config.empty_emb_path.")
            self.empty_text_emb = torch.load(config.empty_emb_path,
                                             weights_only=False)
            if self.empty_text_emb.ndim == 2:
                self.empty_text_emb = self.empty_text_emb.unsqueeze(0)

        preencoded_train_dataset = None
        if self.use_online_buffer:
            preencoded_train_dataset = self._prepare_online_dataset(self.online_buffer_path)

        # Load models
        logger.info("Loading models...")

        # Load and shard transformer with FSDP
        logger.info("Loading transformer...")

        if hasattr(config, 'resume_from') and config.resume_from:
            transformer_path = os.path.join(config.resume_from, 'transformer')
            if config.rank == 0:
                logger.info(f"Resuming from checkpoint: {transformer_path}")
        else:
            transformer_path = os.path.join(config.idm_pretrained_model_name_or_path, 'transformer')
        self.loaded_transformer_path = str(Path(transformer_path).resolve())

        self.transformer = load_transformer(
            transformer_path,
            torch_dtype=torch.float32,
            torch_device='cpu',
            attn_mode='flex',
        )

        logger.info("Setting up activation checkpointing ...")
        apply_ac(self.transformer)

        logger.info("Setting up FSDP...")
        shard_fn = shard_model
        self.transformer = _configure_model(
            model=self.transformer,
            shard_fn=shard_fn,
            param_dtype=self.dtype,
            device=self.device,
            eval_mode=False,
        )
        self.transformer.train()
        self.transformer.requires_grad_(True)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            [p for p in self.transformer.parameters() if p.requires_grad],
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            eps=1e-8,
            weight_decay=config.weight_decay,
            fused=False,
            foreach=False,
        )

        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer,
            lr_lambda=lambda step: warmup_constant_lambda(step, warmup_steps=config.warmup_steps))

        # Setup dataloaders
        logger.info("Setting up datasets...")
        if preencoded_train_dataset is not None:
            train_dataset = preencoded_train_dataset
        elif self.daemon_mode and not self.use_online_buffer:
            train_dataset = None
        if train_dataset is not None:
            self._set_train_dataset(train_dataset)

        self.train_scheduler_latent = FlowMatchScheduler(shift=self.config.snr_shift, sigma_min=0.0, extra_one_step=True)
        self.train_scheduler_latent.set_timesteps(1000, training=True)
        self.train_scheduler_action = FlowMatchScheduler(shift=self.config.action_snr_shift, sigma_min=0.0, extra_one_step=True)
        self.train_scheduler_action.set_timesteps(1000, training=True)

        self.save_dir = Path(config.save_root) / "checkpoints"
        self.save_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"Training task: {self.train_task}, "
            f"idm_use_empty_text={self.idm_use_empty_text}, "
            f"train_chunk_size={self.train_chunk_size}, "
            f"train_attn_window={self.train_attn_window}, "
            f"randomize_train_attention={self.randomize_train_attention}")
        if hasattr(config, 'resume_from') and config.resume_from:
            self._load_training_state(config.resume_from)

    def _set_train_dataset(self, train_dataset):
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=self.config.world_size,
            rank=self.config.rank,
            shuffle=True,
            seed=42
        ) if self.config.world_size > 1 else None
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=(train_sampler is None),
            num_workers=self.config.load_worker,
            sampler=train_sampler,
            collate_fn=preencoded_online_collate if self.online_buffer_preencoded else (
                online_pkl_collate if self.use_online_buffer else None
            ),
        )
        self.train_loader_iter = None

    def _rebuild_optimizer(self):
        self.optimizer = torch.optim.AdamW(
            [p for p in self.transformer.parameters() if p.requires_grad],
            lr=self.config.learning_rate,
            betas=(self.config.beta1, self.config.beta2),
            eps=1e-8,
            weight_decay=self.config.weight_decay,
            fused=False,
            foreach=False,
        )
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda step: warmup_constant_lambda(step, warmup_steps=self.config.warmup_steps),
        )

    def reset_train_state(self, reset_step=False):
        self._rebuild_optimizer()
        self.optimizer.zero_grad(set_to_none=True)
        if reset_step:
            self.step = 0

    def _install_signal_handlers(self):
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                signal.signal(sig, self._handle_termination_signal)
        sigusr1 = getattr(signal, "SIGUSR1", None)
        if sigusr1 is not None:
            signal.signal(sigusr1, self._handle_save_signal)

    def _save_checkpoint_from_signal(self, signum, exit_after_save):
        if self._signal_checkpoint_in_progress:
            message = f"Received signal {signum} during checkpoint save"
            if exit_after_save:
                raise KeyboardInterrupt(message)
            if self.config.rank == 0:
                logger.warning(message)
            return
        self._signal_checkpoint_in_progress = True
        try:
            if self.config.rank == 0:
                action = "and exit" if exit_after_save else "and continue"
                logger.warning(
                    f"Received signal {signum}, saving emergency checkpoint at step {self.step} {action}"
                )
            self.save_checkpoint()
        except Exception as e:
            if self.config.rank == 0:
                logger.error(f"Emergency checkpoint save failed on signal {signum}: {e}")
        finally:
            self._signal_checkpoint_in_progress = False


    def _handle_termination_signal(self, signum, frame):
        self._save_checkpoint_from_signal(signum, exit_after_save=True)
        raise KeyboardInterrupt(f"Received signal {signum}")

    def _handle_save_signal(self, signum, frame):
        self._save_checkpoint_from_signal(signum, exit_after_save=False)

    @staticmethod
    def _remove_path(path: Path):
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.exists():
            shutil.rmtree(path)

    def _cleanup_cuda_runtime(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _release_train_runtime_state(self):
        self.train_loader_iter = None
        self.train_loader = None
        if getattr(self, "lr_scheduler", None) is not None:
            old_lr_scheduler = self.lr_scheduler
            self.lr_scheduler = None
            del old_lr_scheduler
        if getattr(self, "optimizer", None) is not None:
            old_optimizer = self.optimizer
            self.optimizer = None
            del old_optimizer
        self._cleanup_cuda_runtime()

    def _get_next_batch(self):
        """Get next batch from iterator, reset if epoch is finished."""
        if self.train_loader is None:
            raise RuntimeError("Training requested before any dataset / online buffer was configured.")
        if self.train_loader_iter is None:
            self.train_loader_iter = iter(self.train_loader)

        try:
            batch = next(self.train_loader_iter)
        except StopIteration:
            # Reset sampler and iterator when epoch finishes
            if hasattr(self.train_loader.sampler, 'set_epoch'):
                self.train_loader.sampler.set_epoch(self.train_loader.sampler.epoch + 1)
            self.train_loader_iter = iter(self.train_loader)
            batch = next(self.train_loader_iter)

        return batch

    def _load_online_vae(self):
        logger.info(f"Loading online IDM VAE from {self.config.idm_pretrained_model_name_or_path}")
        self.vae = load_vae(
            os.path.join(self.config.idm_pretrained_model_name_or_path, "vae"),
            torch_dtype=self.dtype,
            torch_device=self.device,
        )
        self.vae.requires_grad_(False)

    def _release_online_vae(self):
        self.vae = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _preencode_online_dataset(self, raw_dataset):
        logger.info("Pre-encoding online IDM buffer before loading transformer...")
        samples = []
        for idx in range(len(raw_dataset)):
            batch = self._build_online_batch(raw_dataset[idx])
            samples.append({
                "latents": batch["latents"].cpu(),
                "actions": batch["actions"].cpu(),
                "actions_mask": batch["actions_mask"].cpu(),
                "action_condition": batch["action_condition"].cpu(),
                "text_emb": batch["text_emb"].cpu(),
            })
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        logger.info(f"Pre-encoded online IDM samples: {len(samples)}")
        return PreencodedOnlineIdmDataset(samples)

    def _prepare_online_dataset(self, buffer_path):
        raw_online_dataset = OnlineIdmPklDataset(buffer_path, config=self.config)
        logger.info(
            f"Using online IDM pkl dataset: {buffer_path}, "
            f"samples={len(raw_online_dataset)}"
        )
        self._load_online_vae()
        try:
            preencoded_train_dataset = self._preencode_online_dataset(raw_online_dataset)
        finally:
            self._release_online_vae()
        self.online_buffer_preencoded = True
        return preencoded_train_dataset

    def set_online_buffer(self, buffer_path):
        self.online_buffer_path = str(Path(buffer_path).resolve())
        self.use_online_buffer = True
        self.config.online_buffer_path = self.online_buffer_path
        self.config.load_worker = 0
        self.config.batch_size = max(1, int(getattr(
            self.config,
            "online_train_batch_size",
            getattr(self.config, "batch_size", 1),
        )))
        self.train_loader_iter = None
        train_dataset = self._prepare_online_dataset(self.online_buffer_path)
        self._set_train_dataset(train_dataset)

    def reload_transformer_from_checkpoint(self, checkpoint_root):
        checkpoint_root = Path(checkpoint_root)
        transformer_dir = checkpoint_root / "transformer"
        if not (transformer_dir / "diffusion_pytorch_model.safetensors").exists():
            raise FileNotFoundError(f"Missing transformer checkpoint under {transformer_dir}")

        resolved_path = str(transformer_dir.resolve())
        if resolved_path == self.loaded_transformer_path:
            logger.info(f"Transformer already loaded from {resolved_path}, skip reload.")
            return

        logger.info(f"Reload transformer weights from {resolved_path}")
        self._release_train_runtime_state()
        old_transformer = self.transformer
        self.transformer = None
        del old_transformer
        self._cleanup_cuda_runtime()

        transformer = load_transformer(
            str(transformer_dir),
            torch_dtype=torch.float32,
            torch_device='cpu',
        )
        apply_ac(transformer)
        self.transformer = _configure_model(
            model=transformer,
            shard_fn=shard_model,
            param_dtype=self.dtype,
            device=self.device,
            eval_mode=False,
        )
        self.transformer.train()
        self.transformer.requires_grad_(True)
        self.loaded_transformer_path = resolved_path
        self.config.resume_from = str(checkpoint_root.resolve())
        self._rebuild_optimizer()
        self.optimizer.zero_grad(set_to_none=True)
        self._cleanup_cuda_runtime()

    def _normalize_latents(self, latents, latents_mean, latents_std):
        latents_mean = latents_mean.view(1, -1, 1, 1, 1).to(device=latents.device)
        latents_std = latents_std.view(1, -1, 1, 1, 1).to(device=latents.device)
        return ((latents.float() - latents_mean) * latents_std).to(latents)

    def _require_prepared_obs_frames(self, obs_frames):
        if obs_frames is None or len(obs_frames) == 0:
            raise ValueError("Online pkl sample has empty observation sequence.")
        return list(obs_frames)

    @torch.no_grad()
    def _encode_obs_camera(self, images, key, height, width):
        video = torch.from_numpy(
            np.stack([np.asarray(each[key]) for each in images])
        ).float().permute(3, 0, 1, 2)
        video = F.interpolate(
            video,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        video = video.unsqueeze(0) / 255.0 * 2.0 - 1.0
        enc_out = self.vae.encode(video.to(self.device).to(self.dtype))
        mu = enc_out.latent_dist.mean
        latents_mean = torch.tensor(self.vae.config.latents_mean, device=mu.device)
        latents_std = torch.tensor(self.vae.config.latents_std, device=mu.device)
        mu_norm = self._normalize_latents(mu, latents_mean, 1.0 / latents_std)
        return mu_norm.to(self.device)

    @torch.no_grad()
    def _encode_obs_sequence(self, obs_frames, target_latent_frames=None):
        images = self._require_prepared_obs_frames(obs_frames)
        latents = []
        for k_i, key in enumerate(self.config.obs_cam_keys):
            if self.config.env_type == "robotwin_tshape" and k_i > 0:
                height_i, width_i = self.config.height // 2, self.config.width // 2
            else:
                height_i, width_i = self.config.height, self.config.width
            latents.append(self._encode_obs_camera(images, key, height_i, width_i))

        if self.config.env_type == "robotwin_tshape":
            wrist_latent = torch.cat(latents[1:], dim=-1)
            return torch.cat([wrist_latent, latents[0]], dim=-2)
        return torch.cat(latents, dim=-1)

    @torch.no_grad()
    def _build_online_batch(self, raw_batch):
        if isinstance(raw_batch, list):
            if len(raw_batch) != 1:
                raise ValueError("Online pkl training currently expects batch_size=1.")
            raw_batch = raw_batch[0]

        if raw_batch.get("target_latents") is not None:
            latents = raw_batch["target_latents"]
        else:
            latents = self._encode_obs_sequence(raw_batch["target_obs"], self.config.frame_chunk_size)
        actions = raw_batch["target_action_processed"]
        actions_mask = raw_batch["target_action_mask"]
        action_condition = raw_batch["target_action_condition_processed"]
        text_emb = self.empty_text_emb
        if text_emb.ndim == 2:
            text_emb = text_emb.unsqueeze(0)
        text_emb = text_emb[:1].to(dtype=self.dtype)
        return {
            "latents": latents,
            "actions": actions.unsqueeze(0),
            "actions_mask": actions_mask.unsqueeze(0),
            "action_condition": action_condition.unsqueeze(0),
            "text_emb": text_emb,
        }

    @torch.no_grad()
    def _add_noise(self, latent, train_scheduler, action_mask=False, action_mode=False, noisy_cond_prob=0., force_clean=False):
        B, C, F, H, W = latent.shape

        patch_f, patch_h, patch_w = self.patch_size
        if action_mode:
            patch_f = patch_h = patch_w = 1

        latent_grid_id = get_mesh_id(
            latent.shape[-3] // patch_f,  # F
            latent.shape[-2] // patch_h,  # H
            latent.shape[-1] // patch_w,  # W
            t=1 if action_mode else 0,  # 1 for action mode (0 for latent), not used
            f_w=1,
            f_shift=0,
            action=action_mode
        ).to(self.device)  # shape: [4, seq_len]
        latent_grid_id = latent_grid_id[None].repeat(B, 1, 1)

        if force_clean:
            # 无需去噪，整个latent固定，参考帧也固定
            timesteps = torch.zeros(F, device=self.device, dtype=latent.dtype)
            noisy_latents = latent.clone()
            targets = torch.zeros_like(latent)
            cond_timesteps = torch.zeros_like(timesteps)
            clean_latent = latent.clone()
        else:
            # 需要去噪
            timestep_ids = sample_timestep_id(batch_size=F, num_train_timesteps=train_scheduler.num_train_timesteps)
            noise = torch.zeros_like(latent).normal_()
            timesteps = train_scheduler.timesteps[timestep_ids].to(device=self.device)
            noisy_latents =train_scheduler.add_noise(latent, noise, timesteps, t_dim=2)
            targets =train_scheduler.training_target(latent, noise, timesteps)

            if torch.rand(1).item() < noisy_cond_prob:
                cond_timestep_ids = sample_timestep_id(
                        batch_size=F,
                        min_timestep_bd=0.5,
                        max_timestep_bd=1.0,
                        num_train_timesteps=train_scheduler.num_train_timesteps,
                    )
                noise = torch.zeros_like(latent).normal_()
                cond_timesteps = train_scheduler.timesteps[cond_timestep_ids].to(device=self.device)
                clean_latent = train_scheduler.add_noise(latent, noise, cond_timesteps, t_dim=2)
            else:
                cond_timesteps = torch.zeros_like(timesteps)
                clean_latent = latent

        if action_mask is not None:
            noisy_latents *= action_mask.float()
            targets *= action_mask.float()
            clean_latent *= action_mask.float()

        return dict(
            timesteps=timesteps[None].repeat(B, 1),
            noisy_latents=noisy_latents,
            targets=targets,
            latent=clean_latent,
            cond_timesteps=cond_timesteps[None].repeat(B, 1),
            grid_id=latent_grid_id,
        )

    def _get_idm_text_emb(self, batch_dict):
        if not self.idm_use_empty_text:
            return batch_dict['text_emb']

        batch_size = batch_dict['latents'].shape[0]
        empty_text_emb = self.empty_text_emb.to(
            device=self.device,
            dtype=self.dtype,
        )
        if empty_text_emb.shape[0] == batch_size:
            return empty_text_emb
        if empty_text_emb.shape[0] == 1:
            return empty_text_emb.expand(batch_size, -1, -1).contiguous()
        raise ValueError(
            f"empty text batch mismatch: got {empty_text_emb.shape[0]}, "
            f"expected 1 or {batch_size}.")

    def _get_train_attention_config(self):
        if self.randomize_train_attention:
            return (
                torch.randint(1, self.config.frame_chunk_size + 1, (1, )).item(),
                torch.randint(4, self.config.attn_window + 1, (1, )).item(),
            )
        return self.train_chunk_size, self.train_attn_window

    def _apply_idm_first_action_condition(self, action_dict, actions_mask, action_condition=None):
        """Match IDM inference: first action frame is a zero condition, not a target."""
        if not bool(getattr(self.config, "idm_condition_first_action_frame", True)):
            return actions_mask
        if action_dict['noisy_latents'].shape[2] <= 1:
            return actions_mask

        if action_condition is None:
            action_condition = torch.zeros_like(action_dict['noisy_latents'][:, :, 0:1])
        else:
            action_condition = action_condition.to(
                device=action_dict['noisy_latents'].device,
                dtype=action_dict['noisy_latents'].dtype,
            )
        action_dict['noisy_latents'][:, :, 0:1] = action_condition
        action_dict['latent'][:, :, 0:1] = action_condition
        action_dict['targets'][:, :, 0:1] = 0
        action_dict['timesteps'][:, 0:1] = 0
        action_dict['cond_timesteps'][:, 0:1] = 0

        actions_mask = actions_mask.clone()
        actions_mask[:, :, 0:1] = False
        return actions_mask

    @torch.no_grad()
    def _prepare_idm_input_dict(self, batch_dict):
        """IDM: condition on clean obs latents, denoise actions only."""
        latent_frame_num = batch_dict['latents'].shape[2]
        action_frame_num = batch_dict['actions'].shape[2]
        if latent_frame_num != self.config.frame_chunk_size:
            raise ValueError(
                f"IDM latent frame count mismatch: got {latent_frame_num}, "
                f"expected {self.config.frame_chunk_size}.")
        if action_frame_num != self.config.frame_chunk_size:
            raise ValueError(
                f"IDM action frame count mismatch: got {action_frame_num}, "
                f"expected {self.config.frame_chunk_size}.")

        latent_dict_idm = self._add_noise(
            latent=batch_dict['latents'],
            train_scheduler=self.train_scheduler_latent,
            action_mask=None,
            action_mode=False,
            noisy_cond_prob=0.0,
            force_clean=True,   # obs given
        )
        action_dict_idm = self._add_noise(
            latent=batch_dict['actions'],
            train_scheduler=self.train_scheduler_action,
            action_mask=batch_dict['actions_mask'],
            action_mode=True,
            noisy_cond_prob=0.0,
            force_clean=False,  # action predicted
        )
        actions_mask = self._apply_idm_first_action_condition(
            action_dict_idm,
            batch_dict['actions_mask'],
            batch_dict.get('action_condition'),
        )

        text_emb = self._get_idm_text_emb(batch_dict)
        latent_dict_idm['text_emb'] = text_emb
        action_dict_idm['text_emb'] = text_emb
        action_dict_idm['actions_mask'] = actions_mask
        chunk_size, window_size = self._get_train_attention_config()

        input_dict = {
            'latent_dict': latent_dict_idm,
            'action_dict': action_dict_idm,
            'chunk_size': chunk_size,
            'window_size': window_size,
        }
        return input_dict

    @torch.no_grad()
    def _prepare_input_dict(self, batch_dict):
        if self.train_task == 'idm':
            return self._prepare_idm_input_dict(batch_dict)
        raise NotImplementedError(f"Unsupported training task: {self.train_task}")

    def convert_input_format(self, input_dict):
        """Convert input dict to match transformer input format if needed."""
        for key, value in input_dict.items():
            input_dict[key] = value.to(self.device)#.to(self.dtype)
        return input_dict

    def compute_loss(self,
        input_dict,
        pred
    ):
        latent_pred, action_pred = pred
        action_pred = rearrange(action_pred, 'b (f n) c -> b c f n 1', f=input_dict['action_dict']['targets'].shape[-3])
        Bn_a, Fn_a = input_dict['action_dict']['timesteps'].shape
        action_loss_weight = self.train_scheduler_action.training_weight(input_dict['action_dict']['timesteps'].flatten()).reshape(Bn_a, Fn_a)

        # Frame-wise action loss calculation
        action_loss = F.mse_loss(action_pred.float(), input_dict['action_dict']['targets'].float().detach(), reduction='none')
        action_loss = action_loss * action_loss_weight[:, None, :, None, None]
        action_loss = action_loss * input_dict['action_dict']['actions_mask'].float()
        # Permute to (B, F, H, W, C) and flatten to (B*F, H*W*C)
        action_loss = action_loss.permute(0, 2, 3, 4, 1)  # (B, C, F, H, W) -> (B, F, H, W, C)
        action_mask = input_dict['action_dict']['actions_mask'].float().permute(0, 2, 3, 4, 1)  # (B, C, F, H, W) -> (B, F, H, W, C)
        action_loss = action_loss.flatten(0, 1).flatten(1)  # (B, F, H, W, C) -> (B*F, H*W*C)
        action_mask = action_mask.flatten(0, 1).flatten(1)  # (B, F, H, W, C) -> (B*F, H*W*C)
        # Sum per frame and normalize by mask per frame
        action_loss_per_frame = action_loss.sum(dim=1)  # (B*F,)
        action_mask_per_frame = action_mask.sum(dim=1)  # (B*F,)
        action_loss = (action_loss_per_frame / (action_mask_per_frame + 1e-6)).mean()

        return action_loss / self.gradient_accumulation_steps

    def _train_step(self, batch, batch_idx):
        """Train a single batch, returns losses for logging."""
        if self.use_online_buffer and not self.online_buffer_preencoded:
            batch = self._build_online_batch(batch)
        batch = self.convert_input_format(batch)
        input_dict = self._prepare_input_dict(batch)

        should_sync = (batch_idx + 1) % self.gradient_accumulation_steps == 0

        if not should_sync:
            self.transformer.set_requires_gradient_sync(False)
        else:
            self.transformer.set_requires_gradient_sync(True)

        output = self.transformer(input_dict, train_mode=True)
        action_loss = self.compute_loss(input_dict, output)
        action_loss.backward()

        losses = {'action_loss': action_loss.detach()}

        # Only update weights after accumulating gradients
        if should_sync:
            total_norm = torch.nn.utils.clip_grad_norm_(self.transformer.parameters(), 2.0)
            self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad()

            losses['total_norm'] = total_norm
            losses['should_log'] = True
        else:
            losses['should_log'] = False

        return losses

    def save_checkpoint(self,):
        """Save model checkpoint in the same format as pretrained model."""
        try:
            state_dict = gather_full_state_dict(self.transformer)
            state_dict_bf16 = {k: v.to(torch.bfloat16) for k, v in state_dict.items()}
            optim_state = get_optimizer_state_dict(
                    self.transformer, self.optimizer,
                    options=StateDictOptions(full_state_dict=True, cpu_offload=True),
                )

            # Only rank 0 saves the checkpoint
            if self.config.rank == 0:
                latest_checkpoint_dir = self.save_dir / "latest"
                temp_latest_dir = self.save_dir / f".latest_tmp_step_{int(self.step)}"

                self._remove_path(temp_latest_dir)
                temp_latest_dir.mkdir(parents=True, exist_ok=True)

                config_dict = dict(self.transformer.config)
                config_dict["attn_mode"] = "flex"
                config_dict.pop('_name_or_path', None)
                checkpoint_metadata = {
                    "step": int(self.step),
                    "save_time": time.time(),
                    "online_buffer_path": self.online_buffer_path,
                    "loaded_transformer_path": self.loaded_transformer_path,
                    "save_root": str(self.save_dir.resolve()),
                }
                training_state = {
                    "step": self.step,
                    "optimizer_state_dict": optim_state,
                    "lr_scheduler_state_dict": self.lr_scheduler.state_dict(),
                    "config": vars(self.config),
                    "online_buffer_path": self.online_buffer_path,
                    "loaded_transformer_path": self.loaded_transformer_path,
                }

                transformer_dir = temp_latest_dir / "transformer"
                transformer_dir.mkdir(parents=True, exist_ok=True)
                logger.info(f"Saving transformer to {transformer_dir}")

                model_file = transformer_dir / "diffusion_pytorch_model.safetensors"
                save_file(state_dict_bf16, model_file)

                config_file = transformer_dir / "config.json"
                with open(config_file, 'w', encoding='utf-8') as f:
                    json.dump(config_dict, f, indent=2, ensure_ascii=False)

                metadata_file = temp_latest_dir / "metadata.json"
                with open(metadata_file, 'w', encoding='utf-8') as f:
                    json.dump(checkpoint_metadata, f, indent=2, ensure_ascii=False)

                training_state_path = temp_latest_dir / "training_state.pt"
                logger.info(f"Saving training state to {training_state_path}")
                torch.save(training_state, training_state_path)

                self._remove_path(latest_checkpoint_dir)
                temp_latest_dir.rename(latest_checkpoint_dir)

                logger.info(f"Checkpoint saved successfully at step {self.step}")

            # Synchronize all processes after saving
            if dist.is_initialized():
                dist.barrier()

        except Exception as e:
            if self.config.rank == 0:
                logger.error(f"Failed to save checkpoint: {e}")
                import traceback
                logger.error(traceback.format_exc())
            # Ensure all processes stay synchronized even on error
            if dist.is_initialized():
                dist.barrier()

    def _load_training_state(self, checkpoint_path):
        """Load training state (optimizer + step) after FSDP and optimizer creation."""
        checkpoint_dir = Path(checkpoint_path)
        training_state_path = checkpoint_dir / "training_state.pt"

        if not training_state_path.exists():
            if self.config.rank == 0:
                logger.warning(f"Training state not found: {training_state_path}, starting from step 0")
            return

        if self.config.rank == 0:
            logger.info(f"Loading training state from {training_state_path}")

        # All ranks load the training state directly
        training_state = torch.load(training_state_path, map_location='cpu', weights_only=False)

        self.step = training_state.get('step', 0)
        if getattr(self.config, "resume_optimizer_state", False) and training_state.get('optimizer_state_dict') is not None:
            try:
                set_optimizer_state_dict(
                    self.transformer, self.optimizer,
                    optim_state_dict=training_state['optimizer_state_dict'],
                    options=StateDictOptions(full_state_dict=True, strict=False)
                )
            except Exception as e:
                if self.config.rank == 0:
                    logger.warning(
                        f"Failed to load optimizer state from {training_state_path}; "
                        f"continuing with a fresh optimizer. Error: {e}"
                    )
                self._rebuild_optimizer()
        elif self.config.rank == 0 and training_state.get('optimizer_state_dict') is not None:
            logger.info(
                f"Skipping optimizer state from {training_state_path}; "
                "resume_optimizer_state is disabled."
            )
        if training_state.get("lr_scheduler_state_dict") is not None:
            try:
                self.lr_scheduler.load_state_dict(training_state["lr_scheduler_state_dict"])
            except Exception as e:
                if self.config.rank == 0:
                    logger.warning(
                        f"Failed to load lr scheduler state from {training_state_path}; "
                        f"continuing with a fresh scheduler. Error: {e}"
                    )
        if training_state.get('online_buffer_path') is not None:
            self.online_buffer_path = training_state.get('online_buffer_path')

        if self.config.rank == 0:
            logger.info(f"Training state loaded, resuming from step {self.step}")

        # Synchronize all ranks
        if dist.is_initialized():
            dist.barrier()

    def train_for_steps(self, num_steps, save_at_end=True, interval_checkpoint=True):
        """Train for an incremental number of optimizer steps."""
        num_steps = int(num_steps)
        self.last_train_metrics = None
        if num_steps <= 0:
            logger.info("No training requested because num_steps <= 0.")
            return

        target_step = self.step + num_steps
        logger.info(f"Starting incremental training for {num_steps} steps (from {self.step} to {target_step})...")
        self.transformer.train()

        progress_bar = tqdm(
            total=target_step,
            desc="Training",
            disable=(self.config.rank != 0),
            leave=True,
            dynamic_ncols=True,
            initial=self.step
        )

        self.optimizer.zero_grad()
        accumulated_action_losses = []
        step_in_accumulation = 0

        while self.step < target_step:
            # Get next batch (handles epoch reset automatically)
            batch = self._get_next_batch()

            losses = self._train_step(batch, step_in_accumulation)

            # Accumulate losses for logging
            accumulated_action_losses.append(losses['action_loss'])
            step_in_accumulation += 1

            # Log and checkpoint when optimizer steps
            if losses['should_log']:
                lr = self.lr_scheduler.get_last_lr()[0]

                # Average accumulated losses
                action_loss_show = dist_mean(torch.stack(accumulated_action_losses).sum()).detach().cpu().item()
                max_action_loss_show = dist_max(torch.stack(accumulated_action_losses).sum()).detach().cpu().item()

                # Clear accumulated losses
                accumulated_action_losses = []
                step_in_accumulation = 0

                torch.cuda.synchronize()
                if self.step % self.config.gc_interval == 0:
                    torch.cuda.empty_cache()
                    gc.collect()

                if self.config.rank == 0:
                    total_norm = losses['total_norm']
                    progress_bar.n += self.gradient_accumulation_steps
                    progress_bar.set_postfix({
                        'action_loss': f'{action_loss_show:.4f}',
                        'step': self.step,
                        'grad_norm': f'{total_norm.item():.2f}',
                        'lr': f'{lr:.2e}'
                    })
                    self.last_train_metrics = {
                        "action_loss": float(action_loss_show),
                        "max_action_loss": float(max_action_loss_show),
                        "grad_norm": float(total_norm.item()),
                        "lr": float(lr),
                        "step": int(self.step),
                    }
                    log_wandb_metrics(self.wandb_run, "idm", self.last_train_metrics)

                self.step += 1

                if interval_checkpoint and self.step % self.config.save_interval == 0:
                    if self.config.rank == 0:
                        logger.info(f"Starting save model at step {self.step}")
                    self.save_checkpoint()

            if dist.is_initialized():
                dist.barrier()

        progress_bar.close()
        if save_at_end:
            if self.config.rank == 0:
                logger.info(f"Saving final checkpoint at step {self.step}")
            self.save_checkpoint()
        logger.info("Incremental training completed!")

    def train(self):
        """Backward-compatible full training entrypoint."""
        self.train_for_steps(self.config.num_steps, save_at_end=False)

    def latest_checkpoint(self):
        latest_checkpoint = self.save_dir / "latest"
        latest_transformer_dir = latest_checkpoint / "transformer"
        if (latest_transformer_dir / "diffusion_pytorch_model.safetensors").exists():
            return latest_checkpoint
        checkpoints = sorted(
            self.save_dir.glob("checkpoint_step_*"),
            key=lambda p: int(p.name.rsplit("_", 1)[-1]) if p.name.rsplit("_", 1)[-1].isdigit() else -1,
        )
        for checkpoint in reversed(checkpoints):
            transformer_dir = checkpoint / "transformer"
            if (transformer_dir / "diffusion_pytorch_model.safetensors").exists():
                return checkpoint
        return None

    def handle_request(self, request):
        request_type = request.get("type", "train")
        if request_type == "stop":
            return {"status": "stopped"}

        if request.get("batch_size") is not None:
            self.config.online_train_batch_size = max(1, int(request["batch_size"]))
        if request.get("resume_from"):
            self.reload_transformer_from_checkpoint(request["resume_from"])
        if request.get("reset_train_state"):
            self.reset_train_state(reset_step=bool(request.get("reset_step", False)))
        if request.get("online_buffer_path"):
            self.set_online_buffer(request["online_buffer_path"])

        num_steps = int(request.get("num_steps", 0))
        interval_checkpoint = bool(request.get("interval_checkpoint", False))
        self.train_for_steps(
            num_steps,
            save_at_end=True,
            interval_checkpoint=interval_checkpoint,
        )
        latest_checkpoint = self.latest_checkpoint()
        return {
            "status": "ok",
            "step": int(self.step),
            "num_steps": num_steps,
            "online_buffer_path": self.online_buffer_path,
            "latest_checkpoint": str(latest_checkpoint) if latest_checkpoint is not None else None,
            "loaded_transformer_path": self.loaded_transformer_path,
            "train_metrics": self.last_train_metrics,
        }


def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _next_daemon_request(request_dir):
    requests = sorted(Path(request_dir).glob("*.json"))
    if not requests:
        return None, None
    request_path = requests[0]
    return request_path, _read_json(request_path)


def run_daemon(args):
    config = VA_CONFIGS[args.config_name]

    rank = int(os.getenv("RANK", 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    init_distributed(world_size, local_rank, rank)

    config.rank = rank
    config.local_rank = local_rank
    config.world_size = world_size
    config.daemon_mode = True

    if args.save_root is not None:
        config.save_root = args.save_root
    if args.resume_from is not None:
        config.resume_from = args.resume_from
    config.resume_optimizer_state = bool(getattr(args, "resume_optimizer_state", False))

    control_dir = Path(args.control_dir).resolve()
    request_dir = control_dir / "requests"
    result_dir = control_dir / "results"
    status_file = control_dir / "status.json"
    pid_file = control_dir / "pid.txt"
    if rank == 0:
        request_dir.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)
        pid_file.write_text(str(os.getpid()), encoding="utf-8")
        _write_json(status_file, {
            "status": "starting",
            "pid": os.getpid(),
            "config_name": args.config_name,
            "save_root": str(Path(config.save_root).resolve()),
        })

    trainer = Trainer(config)

    if rank == 0:
        _write_json(status_file, {
            "status": "idle",
            "pid": os.getpid(),
            "step": int(trainer.step),
            "loaded_transformer_path": trainer.loaded_transformer_path,
        })

    poll_interval = float(args.poll_interval)
    while True:
        payload = None
        request_path = None
        if rank == 0:
            request_path, payload = _next_daemon_request(request_dir)
        obj_list = [(str(request_path) if request_path is not None else None, payload)]
        if dist.is_initialized():
            dist.broadcast_object_list(obj_list, src=0)
        request_path_str, payload = obj_list[0]

        if payload is None:
            time.sleep(poll_interval)
            continue

        request_path = Path(request_path_str)
        request_id = payload.get("request_id", request_path.stem)
        request_type = payload.get("type", "train")

        if rank == 0:
            _write_json(status_file, {
                "status": "busy",
                "pid": os.getpid(),
                "request_id": request_id,
                "request_type": request_type,
                "step": int(trainer.step),
            })

        try:
            result = trainer.handle_request(payload)
            result.update({
                "request_id": request_id,
                "request_type": request_type,
            })
        except Exception as e:
            trainer._cleanup_cuda_runtime()
            if getattr(trainer, "transformer", None) is not None:
                trainer._rebuild_optimizer()
            result = {
                "status": "error",
                "request_id": request_id,
                "request_type": request_type,
                "error": str(e),
            }
        else:
            trainer._cleanup_cuda_runtime()

        if dist.is_initialized():
            dist.barrier()

        if rank == 0:
            _write_json(result_dir / f"{request_id}.json", result)
            try:
                request_path.unlink()
            except FileNotFoundError:
                pass
            _write_json(status_file, {
                "status": "stopped" if request_type == "stop" else "idle",
                "pid": os.getpid(),
                "step": int(trainer.step),
                "last_request_id": request_id,
                "last_result": result,
                "loaded_transformer_path": trainer.loaded_transformer_path,
            })

        if request_type == "stop":
            break

        if dist.is_initialized():
            dist.barrier()


def run(args):
    """Main entry point."""
    if args.daemon:
        return run_daemon(args)

    config = VA_CONFIGS[args.config_name]

    rank = int(os.getenv("RANK", 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    init_distributed(world_size, local_rank, rank)

    config.rank = rank
    config.local_rank = local_rank
    config.world_size = world_size

    if args.save_root is not None:
        config.save_root = args.save_root
    if args.online_buffer_path is not None:
        config.online_buffer_path = args.online_buffer_path
        config.load_worker = 0
        config.batch_size = max(1, int(args.batch_size))
        config.online_train_batch_size = config.batch_size
    if args.num_steps is not None:
        config.num_steps = args.num_steps
    if args.save_interval is not None:
        config.save_interval = max(1, args.save_interval)
    if args.resume_from is not None:
        config.resume_from = args.resume_from
    config.resume_optimizer_state = bool(getattr(args, "resume_optimizer_state", False))

    if rank == 0:
        logger.info(f"Using config: {args.config_name}")
        logger.info(f"World size: {world_size}, Local rank: {local_rank}")
        logger.info(
            f"RANK={rank} LOCAL_RANK={local_rank} "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
            f"torch.cuda.current_device={torch.cuda.current_device()}"
        )
        if getattr(config, "resume_from", None):
            logger.info(f"Resume checkpoint root: {config.resume_from}")

    trainer = Trainer(config)
    trainer.train()


def main():
    """Parse arguments and run training."""
    parser = argparse.ArgumentParser(description="Train WAN model for robotics")
    parser.add_argument(
        "--config-name",
        type=str,
        default='robotwin_train',
        help="Config name",
    )
    parser.add_argument(
        "--save-root",
        type=str,
        default=None,
        help="Root directory for saving checkpoints",
    )
    parser.add_argument("--online-buffer-path", type=str, default="/home/jiaxin/src/RoboTwin/results/eval_policy_rollout/idm_replay_cleaned_test/idm_replay_latest.pkl")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-steps", type=int, default=10000)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--resume-optimizer-state", action="store_true", default=False)
    parser.add_argument("--daemon", action="store_true")
    parser.add_argument("--control-dir", type=str, default=None)
    parser.add_argument("--poll-interval", type=float, default=2.0)

    args = parser.parse_args()
    if args.daemon and args.control_dir is None:
        parser.error("--control-dir is required when --daemon is set")
    run(args)


if __name__ == "__main__":
    init_logger()
    main()
