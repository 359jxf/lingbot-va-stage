# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import argparse
import copy
import os
import random
import sys
from pathlib import Path
import wandb

import torch
import logging
# 屏蔽 distributed_c10d 大量 _tensor_to_object 刷屏警告
logging.getLogger("torch.distributed.distributed_c10d").setLevel(logging.ERROR)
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

from dataset import MultiLatentLeRobotDataset
import gc


def _resolve_empty_emb(dataset_path, configured_path):
    """Prefer the embedding shipped with the selected dataset."""
    dataset_path = Path(dataset_path).expanduser().resolve()
    candidates = [dataset_path / "empty_emb.pt"]
    if configured_path:
        candidates.append(Path(configured_path).expanduser())
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        f"empty_emb.pt was not found for dataset {dataset_path}; "
        f"checked: {', '.join(map(str, candidates))}"
    )


def _dataset_config(config, dataset_path):
    dataset_config = copy.deepcopy(config)
    dataset_config.dataset_path = str(Path(dataset_path).expanduser().resolve())
    dataset_config.empty_emb_path = _resolve_empty_emb(
        dataset_config.dataset_path,
        getattr(config, "empty_emb_path", None),
    )
    return dataset_config


def _decode_segment(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _video_loss_mask(frame_loss_mask, frame_ids, latent_frame_num):
    """Map source-frame labels onto the VAE's continuous temporal axis."""
    frame_ids = [int(frame_id) for frame_id in frame_ids]
    expected_latent_frames = (
        1 + (len(frame_ids) - 1) // 4 if frame_ids else 0
    )
    if latent_frame_num != expected_latent_frames:
        raise ValueError(
            "recovery video mask received an inconsistent latent timeline: "
            f"frame_ids={len(frame_ids)} require {expected_latent_frames} "
            f"latent frames, got {latent_frame_num}"
        )

    # Encoder chunks overlap at one RGB boundary frame and form one continuous
    # 4n+1 timeline. Only the first frame is a singleton latent; every
    # following latent represents four source frames. Resetting the grouping
    # at chunk boundaries made 325 frames produce 84 masks instead of 82.
    groups = [frame_ids[:1]]
    groups.extend(frame_ids[index:index + 4]
                  for index in range(1, len(frame_ids), 4))
    output = [bool(frame_loss_mask[group].all()) for group in groups]

    if len(output) != latent_frame_num:
        raise ValueError(
            "recovery video mask does not align with latent frames: "
            f"computed={len(output)}, latent={latent_frame_num}, "
            f"sampled_video_frames={len(frame_ids)}"
        )
    return torch.tensor(output, dtype=torch.bool)[None, :, None, None]


def _action_loss_mask(frame_loss_mask, latent_frame_ids, actions_mask):
    """Mirror LatentLeRobotDataset._action_post_process for segment labels."""
    if len(latent_frame_ids) < 2:
        raise ValueError("at least two latent frame ids are required for action alignment")
    frame_stride = int(latent_frame_ids[1] - latent_frame_ids[0])
    action_shift = int(latent_frame_ids[0])
    prefix_length = frame_stride * 4
    action_frame_num = actions_mask.shape[1]
    required_action_num = action_frame_num * prefix_length

    temporal_mask = torch.from_numpy(
        frame_loss_mask[action_shift:].astype("bool", copy=False)
    )
    temporal_mask = torch.cat(
        [torch.zeros(prefix_length, dtype=torch.bool), temporal_mask], dim=0
    )
    if temporal_mask.numel() < required_action_num:
        temporal_mask = F.pad(
            temporal_mask,
            (0, required_action_num - temporal_mask.numel()),
            value=False,
        )
    temporal_mask = temporal_mask[:required_action_num]
    temporal_mask = temporal_mask.reshape(action_frame_num, prefix_length)
    temporal_mask = temporal_mask[None, :, :, None]
    return actions_mask & temporal_mask


class RecoveryLatentLeRobotDataset(MultiLatentLeRobotDataset):
    """Attach video/action loss masks derived from recovery segment labels."""

    loss_mask_column = "recovery_loss_mask"

    def __init__(self, config):
        super().__init__(config=config)
        stage_cache = getattr(config, "recovery_stage_cache", None)
        self.stages = torch.load(stage_cache, map_location="cpu", weights_only=True) if stage_cache else None
        self.isolated_root = (Path(stage_cache).with_suffix(".latents")
                              if self.stages and self.stages.get("isolated_vae") else None)
        if self.stages is not None and Path(self.stages["dataset"]) != Path(config.dataset_path).resolve():
            raise ValueError("Recovery stage cache was generated for a different dataset")
        self._frame_loss_masks = {}
        for dataset_id, dataset in enumerate(self._datasets):
            for meta in dataset.new_metas:
                key = (dataset_id, int(meta["episode_index"]))
                if key not in self._frame_loss_masks:
                    self._frame_loss_masks[key] = self._load_frame_loss_mask(dataset, meta)

    def _load_frame_loss_mask(self, dataset, meta):
        episode_index = int(meta["episode_index"])
        episode_length = int(dataset.meta.episodes[episode_index]["length"])
        if self.loss_mask_column in dataset.hf_dataset.column_names:
            start = dataset._get_global_idx(episode_index, 0)
            end = start + episode_length
            values = dataset.hf_dataset[start:end][self.loss_mask_column]
            mask = torch.as_tensor(values, dtype=torch.bool).cpu().numpy()
        else:
            source_trajectory = meta.get("source_trajectory")
            if not source_trajectory:
                raise ValueError(
                    f"recovery episode {episode_index} has neither Parquet column "
                    f"'{self.loss_mask_column}' nor action_config.source_trajectory"
                )
            try:
                import h5py
            except ImportError as exc:
                raise ImportError(
                    "h5py is required to read legacy recovery segment labels; "
                    "reconvert the dataset with a recovery_loss_mask column or install h5py"
                ) from exc
            data_dir = Path(source_trajectory) / "data"
            hdf5_files = sorted(data_dir.glob("*.hdf5")) + sorted(data_dir.glob("*.h5"))
            if len(hdf5_files) != 1:
                raise FileNotFoundError(
                    f"expected exactly one recovery HDF5 under {data_dir}, "
                    f"found {len(hdf5_files)}"
                )
            with h5py.File(hdf5_files[0], "r") as handle:
                if "segment" not in handle:
                    raise KeyError(f"{hdf5_files[0]} has no /segment dataset")
                segments = handle["segment"][:]
            decoded_segments = [_decode_segment(value) for value in segments]
            unknown_segments = set(decoded_segments) - {"normal", "failure", "recovery"}
            if unknown_segments:
                raise ValueError(
                    f"unknown recovery segment labels in {hdf5_files[0]}: "
                    f"{sorted(unknown_segments)}"
                )
            mask = torch.tensor(
                [value in {"normal", "recovery"} for value in decoded_segments],
                dtype=torch.bool,
            ).numpy()

        if len(mask) != episode_length:
            raise ValueError(
                f"recovery mask length mismatch for episode {episode_index}: "
                f"mask={len(mask)}, episode={episode_length}"
            )
        return mask

    def __getitem__(self, idx):
        if idx >= len(self):
            raise IndexError(idx)
        dataset_id = self.item_id_to_dataset_id[idx]
        local_idx = idx - self.acc_dset_num[dataset_id]
        meta = self._datasets[dataset_id].new_metas[local_idx]
        dataset = self._datasets[dataset_id]
        episode_index = int(meta["episode_index"])
        start_frame = int(meta["start_frame"])
        end_frame = int(meta["end_frame"])

        if self.isolated_root is not None:
            return self._isolated_sample(dataset_id, dataset, episode_index, start_frame, end_frame)
        data = dataset._get_range_latent_data(start_frame, end_frame, episode_index)
        frame_ids = data[f"{dataset.used_video_keys[0]}.frame_ids"]
        global_start = dataset._get_global_idx(episode_index, start_frame)
        global_end = dataset._get_global_idx(episode_index, end_frame)
        data.update(dataset._get_range_hf_data(global_start, global_end))

        output = dataset._cat_video_latents(data)
        output["actions"], output["actions_mask"] = dataset._action_post_process(
            start_frame, end_frame, frame_ids, data["action"]
        )
        output["latents"] = output["latents"].permute(3, 0, 1, 2)

        local_frame_ids = [int(frame_id) - start_frame for frame_id in frame_ids]
        episode_mask = self._frame_loss_masks[(dataset_id, episode_index)]
        local_mask = episode_mask[start_frame:end_frame]
        output["latent_loss_mask"] = _video_loss_mask(
            local_mask,
            local_frame_ids,
            output["latents"].shape[1],
        )
        output["action_loss_mask"] = _action_loss_mask(
            local_mask,
            local_frame_ids,
            output["actions_mask"],
        )
        if self.stages is not None:
            segments = self.stages["episodes"][episode_index]["stage_config"]
            # Cell zero is the initial observation. Cell i > 0 predicts
            # actions beginning at RGB sample 4*(i-1), after the prefix cell.
            starts = [int(frame_ids[0]), *map(int, frame_ids[::4][:-1])]
            if len(starts) != output["latents"].shape[1] or output["actions"].shape[2] != 16:
                raise ValueError("Stage alignment expects RobotWin's 16 action steps per latent")
            stage_ids = torch.tensor([
                next(seg["stage_id"] for seg in segments
                     if seg["start_frame"] <= start < seg["end_frame"])
                for start in starts
            ], dtype=torch.long)
            output["stage_ids"] = stage_ids
            output["stage_emb"] = self.stages["embeddings"][stage_ids]
        return output


    def _isolated_sample(self, dataset_id, dataset, episode_index, start, end):
        index = self.stages["episodes"][episode_index]
        artifact = torch.load(self.isolated_root / f"episode_{episode_index:06d}.pt",
                              map_location="cpu", weights_only=True)
        segments = index["stage_config"]
        if artifact["segments"] != segments or segments[0]["start_frame"] != start or segments[-1]["end_frame"] != end:
            raise ValueError(f"Isolated stage cache does not match episode {episode_index}")

        chunk = dataset.meta.get_episode_chunk(episode_index)
        head = dataset.used_video_keys[0]
        legacy_dir = Path(dataset.latent_path) / f"chunk-{chunk:03d}" / head
        text = torch.load(legacy_dir / f"episode_{episode_index:06d}_{start}_{end}.pth",
                          map_location="cpu", weights_only=False)["text_emb"]
        if torch.rand(()).item() < dataset.cfg_prob:
            text = dataset.empty_emb

        # Reconstruct the entire episode before converting poses to the
        # original shared reference, then restore its individual stages.
        raw = torch.cat(artifact["actions"])
        if len(raw) != end - start:
            raise ValueError(f"Isolated actions do not cover episode {episode_index}")
        relative = torch.as_tensor(dataset._relative_action(raw))
        frame_loss = torch.from_numpy(self._frame_loss_masks[(dataset_id, episode_index)])
        actions, valid, supervise, predict_video, blocks, text_ids = [], [], [], [], [], []
        for block, (segment, latent, text_id) in enumerate(zip(
                segments, artifact["latents"], index["text_ids"], strict=True)):
            begin, finish = segment["start_frame"], segment["end_frame"]
            steps = finish - begin
            frames = latent.shape[1]
            if frames != 1 + (steps + 15) // 16:
                raise ValueError(f"Isolated stage has invalid action/video alignment: {segment}")
            tail = frames * 16 - 16 - steps
            actions.append(F.pad(relative[begin-start:finish-start], (0, 0, 16, tail)))
            valid.append(F.pad(torch.ones(steps, dtype=torch.bool), (16, tail)))
            labels = frame_loss[begin:finish]
            supervise.append(F.pad(labels, (16, tail)))
            # The first video latent is a real observation used to seed
            # the VAE. A cell with masked failure actions stays in context.
            padded = F.pad(labels, (0, tail), value=True).reshape(-1, 16)
            predict_video.extend([False, *padded.all(dim=1).tolist()])
            blocks.extend([block] * frames)
            text_ids.extend([text_id] * frames)

        valid = torch.cat(valid)
        frames = len(blocks)
        action, action_mask = dataset._normalize_actions(
            torch.cat(actions).numpy(),
            valid[:, None].expand(-1, relative.shape[1]).numpy(), frames)
        action_loss = action_mask & torch.cat(supervise).reshape(1, frames, 16, 1)
        return {
            "text_emb": text,
            "latents": torch.cat(artifact["latents"], dim=1),
            "actions": action,
            "actions_mask": action_mask,
            "action_loss_mask": action_loss,
            "action_valid_steps": valid.reshape(frames, 16),
            "latent_loss_mask": torch.tensor(predict_video, dtype=torch.bool)[None, :, None, None],
            "stage_ids": torch.tensor(blocks),
            "stage_emb": self.stages["embeddings"][torch.tensor(text_ids)],
        }


class Trainer:
    def __init__(self, config):
        if config.enable_wandb and config.rank == 0:
            wandb_mode = os.getenv("WANDB_MODE", "online").lower()
            if wandb_mode == "online":
                wandb.login(
                    host=os.getenv("WANDB_BASE_URL"),
                    key=os.getenv("WANDB_API_KEY"),
                )
            self.wandb = wandb
            self.wandb.init(
                entity=os.getenv("WANDB_TEAM_NAME"),
                project=os.getenv("WANDB_PROJECT", "va_robotwin"),
                # dir=log_dir,
                config=config,
                mode=wandb_mode,
                name='test_lln'
                # name=os.path.basename(os.path.normpath(job_config.job.dump_folder))
            )
            logger.info("WandB logging mode: %s", wandb_mode)
        self.step = 0
        self.config = config
        self.device = torch.device(f"cuda:{config.local_rank}")
        self.dtype = config.param_dtype
        self.patch_size = config.patch_size

        # Load models
        logger.info("Loading models...")

        # Load and shard transformer with FSDP
        logger.info("Loading transformer...")

        if hasattr(config, 'resume_from') and config.resume_from:
            transformer_path = os.path.join(config.resume_from, 'transformer')
            if config.rank == 0:
                logger.info(f"Resuming from checkpoint: {transformer_path}")
        else:
            transformer_path = os.path.join(config.wan22_pretrained_model_name_or_path, 'transformer')

        self.transformer = load_transformer(
            transformer_path,
            torch_dtype=torch.float32,
            torch_device='cpu',
            attn_mode='flex',
        )

        if getattr(config, "recovery_stage_cache", None):
            stage_cache = torch.load(config.recovery_stage_cache, map_location="cpu", weights_only=True)
            self.transformer.enable_stage_condition(
                residual_rank=self.transformer.config.get("stage_residual_rank") or 16,
                isolated_vae=bool(stage_cache.get("isolated_vae")))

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
        if getattr(config, "recovery_stage_cache", None):
            self.transformer.condition_embedder.text_embedder.requires_grad_(False)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            [p for p in self.transformer.parameters() if p.requires_grad],
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            eps=1e-8,
            weight_decay=config.weight_decay,
            fused=True,
            foreach=False,
        )

        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, 
            lr_lambda=lambda step: warmup_constant_lambda(step, warmup_steps=config.warmup_steps))

        # Setup independent clean/recovery loaders. Sampling happens per microbatch,
        # so the configured ratio is not distorted by different dataset sizes.
        logger.info("Setting up clean and recovery datasets...")
        clean_dataset, recovery_dataset = self._setup_dataset_loaders(config)
        self._loader_iters = {"clean": None, "recovery": None}
        self._loader_epochs = {"clean": 0, "recovery": 0}
        self._mix_rng = random.Random(config.mixture_seed)
        self._source_counts = {"clean": 0, "recovery": 0}
        logger.info(
            "Dataset mixture: clean=%d items, recovery=%d items, recovery_ratio=%.3f",
            len(clean_dataset) if clean_dataset is not None else 0,
            len(recovery_dataset) if recovery_dataset is not None else 0,
            config.recovery_ratio,
        )

        self.train_scheduler_latent = FlowMatchScheduler(shift=self.config.snr_shift, sigma_min=0.0, extra_one_step=True)
        self.train_scheduler_latent.set_timesteps(1000, training=True)
        self.train_scheduler_action = FlowMatchScheduler(shift=self.config.action_snr_shift, sigma_min=0.0, extra_one_step=True)
        self.train_scheduler_action.set_timesteps(1000, training=True)

        self.save_dir = Path(config.save_root) / "checkpoints"
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.gradient_accumulation_steps = getattr(config, 'gradient_accumulation_steps', 1)
        # if hasattr(config, 'resume_from') and config.resume_from:
        #     self._load_training_state(config.resume_from)

    def _make_loader(self, dataset, seed):
        sampler = DistributedSampler(
            dataset,
            num_replicas=self.config.world_size,
            rank=self.config.rank,
            shuffle=True,
            seed=seed,
        ) if self.config.world_size > 1 else None
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=(sampler is None),
            num_workers=self.config.load_worker,
            sampler=sampler,
        )

    def _setup_dataset_loaders(self, config):
        clean_dataset = recovery_dataset = None
        self.clean_loader = self.recovery_loader = None
        if config.recovery_ratio < 1:
            clean_config = _dataset_config(config, config.clean_dataset_path)
            clean_dataset = MultiLatentLeRobotDataset(config=clean_config)
            self.clean_loader = self._make_loader(clean_dataset, seed=42)
        if config.recovery_ratio > 0:
            recovery_config = _dataset_config(config, config.recovery_dataset_path)
            recovery_dataset = RecoveryLatentLeRobotDataset(config=recovery_config)
            self.recovery_loader = self._make_loader(recovery_dataset, seed=43)
        return clean_dataset, recovery_dataset

    def _next_from_loader(self, source):
        loader = self.recovery_loader if source == "recovery" else self.clean_loader
        iterator = self._loader_iters[source]
        if iterator is None:
            iterator = iter(loader)
        try:
            batch = next(iterator)
        except StopIteration:
            self._loader_epochs[source] += 1
            if hasattr(loader.sampler, "set_epoch"):
                loader.sampler.set_epoch(self._loader_epochs[source])
            iterator = iter(loader)
            batch = next(iterator)
        self._loader_iters[source] = iterator
        return batch

    def _get_next_batch(self):
        """Draw a synchronized clean/recovery source, then advance its loader."""
        source = (
            "recovery"
            if self._mix_rng.random() < self.config.recovery_ratio
            else "clean"
        )
        self._source_counts[source] += 1
        return self._next_from_loader(source), source

    @torch.no_grad()
    def _add_noise(
        self,
        latent,
        train_scheduler,
        action_mask=False,
        action_mode=False,
        noisy_cond_prob=0.,
        loss_mask=None,
    ):
        B, C, F, H, W = latent.shape
        clean_latent = latent

        timestep_ids = sample_timestep_id(batch_size=F, num_train_timesteps=train_scheduler.num_train_timesteps)
        noise = torch.zeros_like(latent).normal_()
        timesteps = train_scheduler.timesteps[timestep_ids].to(device=self.device)
        noisy_latents =train_scheduler.add_noise(latent, noise, timesteps, t_dim=2)
        targets =train_scheduler.training_target(latent, noise, timesteps)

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

        if torch.rand(1).item() < noisy_cond_prob:
            cond_timestep_ids = sample_timestep_id(
                    batch_size=F,
                    min_timestep_bd=0.5, 
                    max_timestep_bd=1.0, 
                    num_train_timesteps=train_scheduler.num_train_timesteps,
                )
            noise = torch.zeros_like(latent).normal_()
            cond_timesteps = train_scheduler.timesteps[cond_timestep_ids].to(device=self.device)
            latent = train_scheduler.add_noise(latent, noise, cond_timesteps, t_dim=2)
        else:
            cond_timesteps = torch.zeros_like(timesteps)

        timesteps = timesteps[None].repeat(B, 1)
        cond_timesteps = cond_timesteps[None].repeat(B, 1)
        if loss_mask is not None:
            loss_mask = loss_mask.bool()
            noisy_latents = torch.where(loss_mask, noisy_latents, clean_latent)
            latent = torch.where(loss_mask, latent, clean_latent)
            frame_has_loss = loss_mask.movedim(2, 1).flatten(2).any(dim=2)
            timesteps = torch.where(
                frame_has_loss, timesteps, torch.zeros_like(timesteps)
            )
            cond_timesteps = torch.where(
                frame_has_loss, cond_timesteps, torch.zeros_like(cond_timesteps)
            )

        if action_mask is not None:
            noisy_latents *= action_mask.float()
            targets *= action_mask.float()
            latent *= action_mask.float()

        return dict(
            timesteps=timesteps,
            noisy_latents=noisy_latents,
            targets=targets,
            latent=latent,
            cond_timesteps=cond_timesteps,
            grid_id=latent_grid_id,
        )

    @torch.no_grad()
    def _prepare_input_dict(self, batch_dict):
        """Prepare input dict following infer code pattern from wan_va_server.py."""
        # Generate grid_id following infer code (no batch dimension yet)
        # For action mode: get_mesh_id(shape[-3], shape[-2], shape[-1], t=1, f_w=1, f_shift, action=True)
        latent_dict = self._add_noise(
            latent=batch_dict['latents'], 
            train_scheduler=self.train_scheduler_latent, 
            action_mask=None, 
            action_mode=False,
            noisy_cond_prob=0.5,
            loss_mask=batch_dict.get('latent_loss_mask'))
        
        action_dict = self._add_noise(
            latent=batch_dict['actions'], 
            train_scheduler=self.train_scheduler_action, 
            action_mask=batch_dict['actions_mask'], 
            action_mode=True,
            noisy_cond_prob=0.0,
            loss_mask=batch_dict.get('action_loss_mask'))

        latent_dict['text_emb'] = batch_dict['text_emb']
        action_dict['text_emb'] = batch_dict['text_emb']
        action_dict['actions_mask'] = batch_dict['actions_mask']
        latent_dict['loss_mask'] = batch_dict.get(
            'latent_loss_mask',
            torch.ones(
                batch_dict['latents'].shape[0],
                1,
                batch_dict['latents'].shape[2],
                1,
                1,
                dtype=torch.bool,
                device=batch_dict['latents'].device,
            ),
        )
        action_dict['loss_mask'] = batch_dict.get(
            'action_loss_mask', batch_dict['actions_mask']
        )

        # Split at failure cells, but preserve the original per-action loss
        # mask. Mixed cells can contain the first supervised recovery actions.
        context_frames = None
        video_context = None
        action_context_steps = None
        if 'latent_loss_mask' in batch_dict:
            video_context = ~batch_dict['latent_loss_mask'].flatten(3).any(-1).any(1)
            action_context_steps = (
                batch_dict['actions_mask'].bool()
                & ~batch_dict['action_loss_mask'].bool()
            ).any(dim=1).squeeze(-1)
            action_context = action_context_steps.any(dim=-1)
            context_frames = video_context | action_context

        input_dict = {
            'latent_dict': latent_dict,
            'action_dict': action_dict,
            'chunk_size': torch.randint(1, getattr(self.config, 'frame_chunk_size', 4) + 1, (1,)).item(),
            'window_size': torch.randint(4, 65, (1,)).item(),
            'context_frames': context_frames,
            'video_context_frames': video_context,
            'action_context_steps': action_context_steps,
        }
        if "stage_ids" in batch_dict:
            input_dict["stage_ids"] = batch_dict["stage_ids"]
            input_dict["stage_emb"] = batch_dict["stage_emb"]
            if "action_valid_steps" in batch_dict:
                input_dict["action_valid_steps"] = batch_dict["action_valid_steps"]
        return input_dict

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
        latent_pred = data_seq_to_patch(
                        self.patch_size, latent_pred,
                        input_dict['latent_dict']['targets'].shape[-3], input_dict['latent_dict']['targets'].shape[-2],
                        input_dict['latent_dict']['targets'].shape[-1], batch_size=latent_pred.shape[0])
        Bn, Fn = input_dict['latent_dict']['timesteps'].shape
        Bn_a, Fn_a = input_dict['action_dict']['timesteps'].shape
        latent_loss_weight = self.train_scheduler_latent.training_weight(input_dict['latent_dict']['timesteps'].flatten()).reshape(Bn, Fn)
        action_loss_weight = self.train_scheduler_action.training_weight(input_dict['action_dict']['timesteps'].flatten()).reshape(Bn_a, Fn_a)

        # Failure frames stay in the model input as context, but are excluded
        # from both video and action objectives.
        latent_loss = F.mse_loss(latent_pred.float(), input_dict['latent_dict']['targets'].float().detach(), reduction='none')
        latent_loss = latent_loss * latent_loss_weight[:, None, :, None, None]
        latent_mask = input_dict['latent_dict']['loss_mask'].float()
        latent_mask = latent_mask.expand_as(latent_loss)
        latent_loss = (latent_loss * latent_mask).sum() / latent_mask.sum().clamp_min(1.0)

        action_loss = F.mse_loss(action_pred.float(), input_dict['action_dict']['targets'].float().detach(), reduction='none')
        action_loss = action_loss * action_loss_weight[:, None, :, None, None]
        action_mask = (
            input_dict['action_dict']['actions_mask'].bool()
            & input_dict['action_dict']['loss_mask'].bool()
        ).float()
        action_loss = (action_loss * action_mask).sum() / action_mask.sum().clamp_min(1.0)

        return latent_loss / self.gradient_accumulation_steps, action_loss / self.gradient_accumulation_steps

    def _train_step(self, batch, batch_idx):
        """Train a single batch, returns losses for logging."""
        batch = self.convert_input_format(batch)
        input_dict = self._prepare_input_dict(batch)
        
        should_sync = (batch_idx + 1) % self.gradient_accumulation_steps == 0
        
        if not should_sync:
            self.transformer.set_requires_gradient_sync(False)
        else:
            self.transformer.set_requires_gradient_sync(True)

        output = self.transformer(input_dict, train_mode=True)
        latent_loss, action_loss = self.compute_loss(input_dict, output)
        loss = latent_loss + action_loss

        loss.backward()

        # These fractions are measured after action padding/validity masks are
        # applied, i.e. they describe what can actually contribute to loss.
        latent_loss_fraction = input_dict['latent_dict']['loss_mask'].float().mean()
        valid_action_mask = input_dict['action_dict']['actions_mask'].bool()
        optimized_action_mask = (
            valid_action_mask & input_dict['action_dict']['loss_mask'].bool()
        )
        action_loss_fraction = (
            optimized_action_mask.float().sum()
            / valid_action_mask.float().sum().clamp_min(1.0)
        )
        losses = {
            'latent_loss': latent_loss.detach(),
            'action_loss': action_loss.detach(),
            'latent_loss_fraction': latent_loss_fraction.detach(),
            'action_loss_fraction': action_loss_fraction.detach(),
        }
        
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
            # optim_state = get_optimizer_state_dict(
            #         self.transformer, self.optimizer,
            #         options=StateDictOptions(full_state_dict=True, cpu_offload=True),
            #     )

            # Only rank 0 saves the checkpoint
            if self.config.rank == 0:
                checkpoint_dir = self.save_dir / f"checkpoint_step_{self.step}"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)

                # Save transformer in the same format as pretrained model
                transformer_dir = checkpoint_dir / "transformer"
                transformer_dir.mkdir(parents=True, exist_ok=True)

                logger.info(f"Saving transformer to {transformer_dir}")

                # Manually save in diffusers format (outside FSDP context to avoid deadlock)
                # Save model weights
                model_file = transformer_dir / "diffusion_pytorch_model.safetensors"
                save_file(state_dict_bf16, model_file)

                # Save config (copy from original transformer config and update _name_or_path)
                config_file = transformer_dir / "config.json"
                config_dict = dict(self.transformer.config)
                config_dict["attn_mode"] = "flex"
                config_dict.pop('_name_or_path', None)
                with open(config_file, 'w') as f:
                    json.dump(config_dict, f, indent=2)

                # # Save optimizer state and training metadata in PyTorch format
                # training_state_path = checkpoint_dir / "training_state.pt"
                # logger.info(f"Saving training state to {training_state_path}")
                # torch.save({
                #     'step': self.step,
                #     'optimizer_state_dict': optim_state,
                #     'config': vars(self.config),
                # }, training_state_path)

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

        # All ranks load optimizer state (required for FSDP)
        set_optimizer_state_dict(
            self.transformer, self.optimizer,
            optim_state_dict=training_state['optimizer_state_dict'],
            options=StateDictOptions(full_state_dict=True, strict=False)
        )
        self.step = training_state.get('step', 0)

        if self.config.rank == 0:
            logger.info(f"Training state loaded, resuming from step {self.step}")

        # Synchronize all ranks
        if dist.is_initialized():
            dist.barrier()

    def train(self):
        """Main training loop - train by steps instead of epochs."""
        logger.info(f"Starting training for {self.config.num_steps} steps...")
        self.transformer.train()

        progress_bar = tqdm(
            total=self.config.num_steps,
            desc="Training",
            disable=(self.config.rank != 0),
            leave=True,
            dynamic_ncols=True,
            initial=self.step
        )

        self.optimizer.zero_grad()
        accumulated_latent_losses = []
        accumulated_action_losses = []
        source_metrics = {
            'clean': {'latent_loss': [], 'action_loss': [], 'latent_fraction': [], 'action_fraction': []},
            'recovery': {'latent_loss': [], 'action_loss': [], 'latent_fraction': [], 'action_fraction': []},
        }
        step_in_accumulation = 0

        while self.step < self.config.num_steps:
            # Get next batch (handles epoch reset automatically)
            batch, source = self._get_next_batch()
            
            losses = self._train_step(batch, step_in_accumulation)
            
            # Accumulate losses for logging
            accumulated_latent_losses.append(losses['latent_loss'])
            accumulated_action_losses.append(losses['action_loss'])
            source_metrics[source]['latent_loss'].append(losses['latent_loss'])
            source_metrics[source]['action_loss'].append(losses['action_loss'])
            source_metrics[source]['latent_fraction'].append(losses['latent_loss_fraction'])
            source_metrics[source]['action_fraction'].append(losses['action_loss_fraction'])
            step_in_accumulation += 1

            # Log and checkpoint when optimizer steps
            if losses['should_log']:
                lr = self.lr_scheduler.get_last_lr()[0]

                # Average accumulated losses
                latent_loss_show = dist_mean(torch.stack(accumulated_latent_losses).sum()).detach().cpu().item()
                action_loss_show = dist_mean(torch.stack(accumulated_action_losses).sum()).detach().cpu().item()
                max_latent_loss_show = dist_max(torch.stack(accumulated_latent_losses).sum()).detach().cpu().item()
                max_action_loss_show = dist_max(torch.stack(accumulated_action_losses).sum()).detach().cpu().item()

                # Per-source values are batch means. Undo gradient scaling for
                # readability: W&B should show the actual source loss, not the
                # value reduced solely for gradient accumulation.
                source_log = {}
                for metric_source, metrics in source_metrics.items():
                    if not metrics['latent_loss']:
                        continue
                    video_loss = dist_mean(
                        torch.stack(metrics['latent_loss']).mean()
                        * self.gradient_accumulation_steps
                    ).detach().cpu().item()
                    action_loss = dist_mean(
                        torch.stack(metrics['action_loss']).mean()
                        * self.gradient_accumulation_steps
                    ).detach().cpu().item()
                    video_fraction = dist_mean(
                        torch.stack(metrics['latent_fraction']).mean()
                    ).detach().cpu().item()
                    action_fraction = dist_mean(
                        torch.stack(metrics['action_fraction']).mean()
                    ).detach().cpu().item()
                    source_log.update({
                        f'loss/{metric_source}_video': video_loss,
                        f'loss/{metric_source}_action': action_loss,
                        f'data/{metric_source}_video_loss_fraction': video_fraction,
                        f'data/{metric_source}_action_loss_fraction': action_fraction,
                    })
                    if metric_source == 'recovery':
                        source_log['recovery/failure_context_video_fraction'] = 1.0 - video_fraction
                        source_log['recovery/failure_context_action_fraction'] = 1.0 - action_fraction

                # Clear accumulated losses
                accumulated_latent_losses = []
                accumulated_action_losses = []
                source_metrics = {
                    'clean': {'latent_loss': [], 'action_loss': [], 'latent_fraction': [], 'action_fraction': []},
                    'recovery': {'latent_loss': [], 'action_loss': [], 'latent_fraction': [], 'action_fraction': []},
                }
                step_in_accumulation = 0

                torch.cuda.synchronize()
                if self.step % self.config.gc_interval == 0:
                    torch.cuda.empty_cache()
                    gc.collect()

                if self.config.rank == 0:
                    total_norm = losses['total_norm']
                    progress_bar.update(1)
                    progress_bar.set_postfix({
                        'latent_loss': f'{latent_loss_show:.4f}',
                        'action_loss': f'{action_loss_show:.4f}',
                        'source': source,
                        'step': self.step,
                        'grad_norm': f'{total_norm.item():.2f}',
                        'lr': f'{lr:.2e}'
                    })
                    if self.config.enable_wandb:
                        wandb_metrics = {
                            'loss_metrics/global_avg_video_loss': latent_loss_show,
                            'loss_metrics/global_avg_action_loss': action_loss_show,
                            'loss_metrics/global_max_video_loss': max_latent_loss_show,
                            'loss_metrics/global_max_action_loss': max_action_loss_show,
                            'grad_norm': total_norm.item(),
                            'lr': lr,
                            'data/recovery_ratio_config': self.config.recovery_ratio,
                            'data/recovery_sample_fraction': (
                                self._source_counts['recovery']
                                / sum(self._source_counts.values())
                            ),
                            'data/clean_batches': self._source_counts['clean'],
                            'data/recovery_batches': self._source_counts['recovery'],
                        }
                        wandb_metrics.update(source_log)
                        self.wandb.log(wandb_metrics, step=self.step)
                
                self.step += 1
                
                if self.step % self.config.save_interval == 0 or self.step == self.config.num_steps:
                    if self.config.rank == 0:
                        logger.info(f"Starting save model at step {self.step}")
                    self.save_checkpoint()

            if dist.is_initialized():
                dist.barrier()

        progress_bar.close()
        logger.info("Training completed!")


def run(args):
    """Main entry point."""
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
    if not 0.0 <= args.recovery_ratio <= 1.0:
        raise ValueError("--recovery-ratio must be between 0 and 1")
    config.clean_dataset_path = args.clean_dataset_path
    config.recovery_dataset_path = args.recovery_dataset_path
    config.recovery_ratio = args.recovery_ratio
    config.recovery_stage_cache = args.recovery_stage_cache
    if getattr(args, "model_root", None):
        config.wan22_pretrained_model_name_or_path = args.model_root
    config.data_mode = getattr(args, "data_mode", None)
    config.mixture_seed = args.mixture_seed

    if rank == 0:
        logger.info(f"Using config: {args.config_name}")
        logger.info(f"World size: {world_size}, Local rank: {local_rank}")
        logger.info(f"Clean dataset: {config.clean_dataset_path}")
        logger.info(f"Recovery dataset: {config.recovery_dataset_path}")

    trainer = Trainer(config)
    trainer.train()


def main():
    """Parse arguments and run training."""
    parser = argparse.ArgumentParser(description="Train WAN model for robotics")
    parser.add_argument(
        "--data-mode", choices=("clean", "recovery", "mixed"), default=None,
        help="Select data sources. If omitted, use --recovery-ratio directly.",
    )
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
    parser.add_argument(
        "--clean-dataset-path",
        type=str,
        default=None,
        help="LeRobot dataset containing nominal trajectories",
    )
    parser.add_argument(
        "--recovery-dataset-path",
        type=str,
        default=None,
        help="LeRobot dataset containing failure/recovery trajectories",
    )
    parser.add_argument(
        "--recovery-ratio",
        type=float,
        default=0.5,
        help="Probability of drawing a recovery microbatch (default: 0.5)",
    )
    parser.add_argument(
        "--mixture-seed",
        type=int,
        default=42,
        help="Seed for the clean/recovery source sequence",
    )

    parser.add_argument("--recovery-stage-cache", default=None,
                        help="Sidecar generated by script.prepare_recovery_stages")
    parser.add_argument("--model-root", default=None,
                        help="Model directory containing the initial transformer")
    args = parser.parse_args()
    if args.data_mode == "clean":
        args.recovery_ratio = 0.0
    elif args.data_mode == "recovery":
        args.recovery_ratio = 1.0
    elif args.data_mode == "mixed" and not 0 < args.recovery_ratio < 1:
        parser.error("mixed mode requires 0 < --recovery-ratio < 1")
    if not 0 <= args.recovery_ratio <= 1:
        parser.error("--recovery-ratio must be between 0 and 1")
    if args.recovery_ratio < 1 and not args.clean_dataset_path:
        parser.error("--clean-dataset-path is required for clean/mixed mode")
    if args.recovery_ratio > 0 and not args.recovery_dataset_path:
        parser.error("--recovery-dataset-path is required for recovery/mixed mode")
    run(args)


if __name__ == "__main__":
    init_logger()
    main()
