# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import argparse
import gc
import hashlib
import io
import json
import os
import re
import sys
import time
from functools import partial
from pathlib import Path
from PIL import Image
from diffusers.video_processor import VideoProcessor
from diffusers.utils import export_to_video

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from einops import rearrange
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from configs import VA_CONFIGS
from wan_va.stage_condition import LEGACY_STACK_STAGE_TEXTS, encode_stage_texts
from distributed.fsdp import shard_model
from distributed.util import _configure_model, _materialize_dtensor, init_distributed
from torch.distributed.tensor import DTensor, distribute_tensor
from modules.utils import (
    WanVAEStreamingWrapper,
    load_text_encoder,
    load_tokenizer,
    load_transformer,
    load_vae,
)
from utils import (
    FlowMatchScheduler,
    data_seq_to_patch,
    get_mesh_id,
    init_logger,
    logger,
    run_async_server_mode,
    save_async,
)


class VA_Server:

    def __init__(self, job_config):
        self.policy_cache_name = 'pos'
        self.idm_cache_name = 'idm'
        self.cache_name = self.policy_cache_name
        self.job_config = job_config
        self.save_root = job_config.save_root
        self.dtype = job_config.param_dtype
        self.device = torch.device(f"cuda:{job_config.local_rank}")
        # self.enable_offload = getattr(job_config, 'enable_offload', True)  # offload vae & text_encoder to save vram
        self.enable_offload = False
        self.scheduler = FlowMatchScheduler(shift=self.job_config.snr_shift,
                                            sigma_min=0.0,
                                            extra_one_step=True)
        self.action_scheduler = FlowMatchScheduler(
            shift=self.job_config.action_snr_shift,
            sigma_min=0.0,
            extra_one_step=True)
        self.scheduler.set_timesteps(1000, training=True)
        self.action_scheduler.set_timesteps(1000, training=True)

        self.vae = load_vae(
            os.path.join(job_config.wan22_pretrained_model_name_or_path,
                         'vae'),
            torch_dtype=self.dtype,
            torch_device='cpu' if self.enable_offload else self.device,
        )
        self.streaming_vae = WanVAEStreamingWrapper(self.vae)

        self.tokenizer = load_tokenizer(
            os.path.join(job_config.wan22_pretrained_model_name_or_path,
                         'tokenizer'), )

        self.text_encoder = load_text_encoder(
            os.path.join(job_config.wan22_pretrained_model_name_or_path,
                         'text_encoder'),
            torch_dtype=self.dtype,
            torch_device='cpu' if self.enable_offload else self.device,
        )

        transformer_path = os.path.join(
            job_config.wan22_pretrained_model_name_or_path,
            'transformer',
        )
        transformer_path = getattr(job_config, "transformer_path", None) or transformer_path
        transformer_load_kwargs = self._get_infer_transformer_load_kwargs(
            transformer_path)
        self.transformer = load_transformer(
            transformer_path,
            torch_dtype=self.dtype,
            torch_device=self.device,
            **transformer_load_kwargs,
        )
        lora_adapter = getattr(job_config, "lora_adapter", None)
        adapter_config = {}
        if lora_adapter:
            # The adapter must be injected before FSDP shards the transformer,
            # otherwise its LoRA parameters would not be part of the model's
            # distributed parameter layout.
            from .lora import load_lora_adapter
            adapter_config = load_lora_adapter(self.transformer, lora_adapter)
            logger.info(
                "Loaded LoRA adapter from %s (rank=%s, alpha=%s, targets=%s)",
                lora_adapter,
                adapter_config["rank"],
                adapter_config["alpha"],
                adapter_config["target_modules"],
            )
        requested_stage = getattr(job_config, "enable_stage_condition", None)
        self.stage_enabled = (
            bool(adapter_config.get("stage_condition")) if requested_stage is None else requested_stage)
        self.stage_vectors = None
        self.stage_text_vectors = {}
        self.isolated_stage_vae = self.stage_enabled and self.transformer.config.get("isolated_stage_vae", False)
        if self.stage_enabled:
            if not hasattr(self.transformer, "stage_gate"):
                raise ValueError("--enable-stage-condition requires a stage-trained transformer")
            self.text_encoder.eval()
            if not self.isolated_stage_vae:
                self.stage_vectors = encode_stage_texts(
                    self.tokenizer, self.text_encoder, LEGACY_STACK_STAGE_TEXTS).to(self.device)

        shard_fn = shard_model
        self.transformer = _configure_model(model=self.transformer,
                                            shard_fn=shard_fn,
                                            param_dtype=self.dtype,
                                            device=self.device,
                                            eval_mode=True,
                                            )

        self.env_type = job_config.env_type
        self.streaming_vae_half = None
        if self.env_type == 'robotwin_tshape':
            vae_half = load_vae(
                os.path.join(job_config.wan22_pretrained_model_name_or_path,
                             'vae'),
                torch_dtype=self.dtype,
                torch_device='cpu' if self.enable_offload else self.device,
            )
            self.streaming_vae_half = WanVAEStreamingWrapper(vae_half)

        self.video_processor = VideoProcessor(vae_scale_factor=1)
        self.current_prompt = None
        self.prompt_embeds = None
        self.negative_prompt_embeds = None
        self._policy_state_snapshots = {}
        self.idm_prompt_embeds = None
        self.idm_negative_prompt_embeds = None

    def _get_infer_transformer_load_kwargs(self, transformer_path):
        config_path = Path(transformer_path) / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Missing transformer config under {transformer_path}")

        with open(config_path, "r") as f:
            config = json.load(f)

        if config.get("attn_mode") == "flashattn":
            return {}

        logger.info("Override transformer attn_mode to flashattn for inference without modifying %s",
                    config_path)
        config["attn_mode"] = "flashattn"
        return {"attn_mode": config["attn_mode"]}

    def _get_t5_prompt_embeds(
        self,
        prompt=None,
        num_videos_per_prompt=1,
        max_sequence_length=512,
        device=None,
        dtype=None,
    ):
        device = device or self.device
        dtype = dtype or self.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        prompt = [prompt_clean(u) for u in prompt]
        batch_size = len(prompt)

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        text_encoder_device = next(self.text_encoder.parameters()).device
        prompt_embeds = self.text_encoder(text_input_ids.to(text_encoder_device),
                                          mask.to(text_encoder_device)).last_hidden_state
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        prompt_embeds = torch.stack([
            torch.cat(
                [u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))])
            for u in prompt_embeds
        ],
                                    dim=0)

        # duplicate text embeddings for each generation per prompt, using mps friendly method
        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_videos_per_prompt,
                                           seq_len, -1)

        return prompt_embeds.to(device)

    def encode_prompt(
        self,
        prompt,
        negative_prompt=None,
        do_classifier_free_guidance=True,
        num_videos_per_prompt=1,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        max_sequence_length=226,
        device=None,
        dtype=None,
    ):
        r"""
        TODO
        """
        device = device or self.device
        dtype = dtype or self.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        if prompt is not None:
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        if prompt_embeds is None:
            prompt_embeds = self._get_t5_prompt_embeds(
                prompt=prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        if do_classifier_free_guidance and negative_prompt_embeds is None:
            negative_prompt = negative_prompt or ""
            negative_prompt = batch_size * [negative_prompt] if isinstance(
                negative_prompt, str) else negative_prompt

            if prompt is not None and type(prompt) is not type(
                    negative_prompt):
                raise TypeError(
                    f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !="
                    f" {type(prompt)}.")
            elif batch_size != len(negative_prompt):
                raise ValueError(
                    f"`negative_prompt`: {negative_prompt} has batch size {len(negative_prompt)}, but `prompt`:"
                    f" {prompt} has batch size {batch_size}. Please make sure that passed `negative_prompt` matches"
                    " the batch size of `prompt`.")

            negative_prompt_embeds = self._get_t5_prompt_embeds(
                prompt=negative_prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )
        return prompt_embeds, negative_prompt_embeds

    def normalize_latents(
        self,
        latents: torch.Tensor,
        latents_mean: torch.Tensor,
        latents_std: torch.Tensor,
    ) -> torch.Tensor:
        latents_mean = latents_mean.view(1, -1, 1, 1,
                                         1).to(device=latents.device)
        latents_std = latents_std.view(1, -1, 1, 1,
                                       1).to(device=latents.device)
        latents = ((latents.float() - latents_mean) * latents_std).to(latents)
        return latents

    def preprocess_action(self, action):
        action_model_input = torch.from_numpy(action)
        CA, FA, HA = action_model_input.shape  # C, F, H
        action_model_input_paded = F.pad(action_model_input,
                                         [0, 0, 0, 0, 0, 1],
                                         mode='constant',
                                         value=0)

        action_model_input = action_model_input_paded[
            self.job_config.inverse_used_action_channel_ids]

        if self.action_norm_method == 'quantiles':
            action_model_input = (action_model_input - self.actions_q01) / (
                self.actions_q99 - self.actions_q01 + 1e-6) * 2. - 1.
        else:
            raise NotImplementedError
        return action_model_input.unsqueeze(0).unsqueeze(-1)  # B, C, F, H, W

    def preprocess_single_action_condition(self, action_condition):
        if action_condition is None:
            return None
        action = np.asarray(action_condition, dtype=np.float32).reshape(-1)
        if action.shape[0] == 0:
            return None
        q01 = self.actions_q01[:, 0, 0].detach().cpu().numpy()[None]
        q99 = self.actions_q99[:, 0, 0].detach().cpu().numpy()[None]
        full_dim = int(q01.shape[1])
        used_ids = list(getattr(self.job_config, "used_action_channel_ids", []))
        full_action = np.zeros(full_dim, dtype=np.float32)
        if action.shape[0] == full_dim:
            full_action = action.copy()
        elif len(used_ids):
            limit = min(action.shape[0], len(used_ids))
            if limit > 0:
                full_action[np.asarray(used_ids[:limit], dtype=np.int64)] = action[:limit]
        else:
            limit = min(action.shape[0], full_dim)
            if limit > 0:
                full_action[:limit] = action[:limit]
        action = full_action[None]
        if self.action_norm_method == 'quantiles':
            action = (action - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
        else:
            raise NotImplementedError
        action = np.repeat(action[:, None, :], int(self.action_per_frame), axis=1)
        action = rearrange(action, "n h c -> c n h 1")
        return torch.from_numpy(action).unsqueeze(0).to(device=self.device, dtype=self.dtype)

    @staticmethod
    def _extract_current_action_condition(obs):
        images = obs.get('obs') if isinstance(obs, dict) else None
        if not isinstance(images, list):
            images = [images] if images is not None else []
        for frame in images:
            if isinstance(frame, dict) and frame.get("observation.state") is not None:
                return frame["observation.state"]
        return None

    def postprocess_action(self, action):
        action = action.cpu()  # B, C, F, H, W

        action = action[0, ..., 0]  #C, F, H
        if self.action_norm_method == 'quantiles':
            action = (action + 1) / 2 * (self.actions_q99 - self.actions_q01 +
                                         1e-6) + self.actions_q01
        else:
            raise NotImplementedError
        action = action.squeeze(0).detach().cpu().numpy()
        return action[self.job_config.used_action_channel_ids]

    def decode_image(self, data: bytes) -> np.ndarray:
        """JPEG bytes → numpy uint8 (H,W,3)"""
        buf = io.BytesIO(data)
        return np.array(Image.open(buf))
    
    @staticmethod
    def _stage_request(obs):
        text = obs.get("stage_text")
        if text is not None:
            if not isinstance(text, str) or not text.strip() or len(text) > 512:
                raise ValueError("stage_text must be a non-empty string of up to 512 characters")
            return text.strip()
        return obs.get("stage_id")

    @staticmethod
    def _stage_key(obs, stage):
        key = obs.get("stage_key")
        if key is None:
            return stage
        if not isinstance(stage, str) or not isinstance(key, str) or not key.strip():
            raise ValueError("stage_key requires a non-empty phase name and stage_text")
        return key

    def _set_stage_input(self, video_input, stage):
        if stage is None:
            return
        if not self.stage_enabled:
            raise ValueError("Stage requests require --enable-stage-condition")
        if isinstance(stage, str):
            if stage not in self.stage_text_vectors:
                if len(self.stage_text_vectors) >= 256:
                    self.stage_text_vectors.clear()
                self.stage_text_vectors[stage] = encode_stage_texts(
                    self.tokenizer, self.text_encoder, [stage])[0].to(self.device)
            vector = self.stage_text_vectors[stage]
        elif type(stage) is int and not self.isolated_stage_vae and 0 <= stage < len(LEGACY_STACK_STAGE_TEXTS):
            # Legacy adapters used the original four stage IDs.
            vector = self.stage_vectors[stage]
        else:
            raise ValueError("Graph-conditioned checkpoints require stage_text")
        frames = video_input["noisy_latents"].shape[2]
        video_input["stage_emb"] = vector[None, None].expand(1, frames, -1)

    @torch.no_grad()
    def _start_stage(self, obs, stage):
        key = self._stage_key(obs, stage)
        if not self.isolated_stage_vae or key == self.current_graph_stage:
            return
        if self.frame_st_id:
            self.transformer.clear_pred_cache(self.cache_name)
            # Seed both streaming encoders from the actual first RGB observation
            # of the new stage, while keeping the Transformer KV history.
            self._ensure_vae_runtime_state()
            latent = self._encode_obs(obs)
            if latent.shape[2] != 1:
                raise ValueError("A graph stage must start from one RGB observation")
            video = self._prepare_latent_input(
                latent, None, frame_st_id=self.frame_st_id)["latent_res_lst"]
            self._set_stage_input(video, stage)
            self.transformer(self._repeat_input_for_cfg(video), update_cache=2,
                             cache_name=self.cache_name, action_mode=False)
            self.frame_st_id += 1
        self.current_graph_stage = key

    def _repeat_input_for_cfg(self, input_dict):
        if self.use_cfg:
            if "stage_emb" in input_dict:
                input_dict["stage_emb"] = input_dict["stage_emb"].repeat(2, 1, 1)
            input_dict['noisy_latents'] = input_dict['noisy_latents'].repeat(2, 1, 1, 1, 1)
            input_dict['text_emb'] = torch.cat([self.prompt_embeds.to(self.dtype).clone(), self.negative_prompt_embeds.to(self.dtype).clone()], dim=0)
            input_dict['grid_id'] = input_dict['grid_id'][None].repeat(2, 1, 1)
            input_dict['timesteps'] = input_dict['timesteps'][None].repeat(2, 1)
        else:
            input_dict['grid_id'] = input_dict['grid_id'][None]
            input_dict['timesteps'] = input_dict['timesteps'][None]
        return input_dict

    def _prepare_latent_input(self,
                              latent_model_input,
                              action_model_input,
                              latent_t=0,
                              action_t=0,
                              latent_cond=None,
                              action_cond=None,
                              frame_st_id=0,
                              patch_size=(1, 2, 2)):
        # logger.info(f"FRAME START ID: {frame_st_id}")
        input_dict = dict()
        if latent_model_input is not None:
            input_dict['latent_res_lst'] = {
                'noisy_latents':
                latent_model_input,
                'timesteps':
                torch.ones([latent_model_input.shape[2]],
                           dtype=torch.float32,
                           device=self.device) * latent_t,
                'grid_id':
                get_mesh_id(latent_model_input.shape[-3] // patch_size[0],
                            latent_model_input.shape[-2] // patch_size[1],
                            latent_model_input.shape[-1] // patch_size[2], 0,
                            1, frame_st_id).to(self.device),
                'text_emb':
                self.prompt_embeds.to(self.dtype).clone(),
            }
            if latent_cond is not None:
                input_dict['latent_res_lst'][
                    'noisy_latents'][:, :, 0:1] = latent_cond[:, :, 0:1]
                input_dict['latent_res_lst']['timesteps'][0:1] *= 0

        if action_model_input is not None:
            input_dict['action_res_lst'] = {
                'noisy_latents':
                action_model_input,
                'timesteps':
                torch.ones([action_model_input.shape[2]],
                           dtype=torch.float32,
                           device=self.device) * action_t,
                'grid_id':
                get_mesh_id(action_model_input.shape[-3],
                            action_model_input.shape[-2],
                            action_model_input.shape[-1],
                            1,
                            1,
                            frame_st_id,
                            action=True).to(self.device),
                'text_emb':
                self.prompt_embeds.to(self.dtype).clone(),
            }

            if action_cond is not None:
                input_dict['action_res_lst'][
                    'noisy_latents'][:, :, 0:1] = action_cond[:, :, 0:1]
                input_dict['action_res_lst']['timesteps'][0:1] *= 0
            input_dict['action_res_lst']['noisy_latents'][:, ~self.
                                                          action_mask] *= 0
        return input_dict

    def _encode_obs(self, obs, clear_vae_cache=False, pad_short_obs=False):
        images = obs['obs']
        if not isinstance(images, list):
            images = [images]
        if len(images) < 1:
            return None
        # if clear_vae_cache:
        #     self.streaming_vae.clear_cache()
        #     if self.streaming_vae_half is not None:
        #         self.streaming_vae_half.clear_cache()
        # min_warmup_frames = getattr(self.job_config, 'vae_temporal_stride',
        #                             self.job_config.frame_chunk_size)
        # if pad_short_obs and len(images) < min_warmup_frames:
        #     self.streaming_vae.clear_cache()
        #     if self.streaming_vae_half is not None:
        #         self.streaming_vae_half.clear_cache()
        #     logger.info(
        #         "Pad obs from %s to %s frames for streaming VAE warmup and clear VAE cache.",
        #         len(images),
        #         min_warmup_frames,
        #     )
        #     images = images + [images[-1]] * (min_warmup_frames - len(images))
            
        if self.env_type == 'realman':
            decoded_frames = []
            for frame_dict in images:
                decoded = {
                    "head_camera_image": self.decode_image(frame_dict["head_camera_image"])
                    if isinstance(frame_dict["head_camera_image"], (bytes, bytearray))
                    else frame_dict["head_camera_image"],
                    "left_wrist_image": self.decode_image(frame_dict["left_wrist_image"])
                    if isinstance(frame_dict["left_wrist_image"], (bytes, bytearray))
                    else frame_dict["left_wrist_image"],
                    "right_wrist_image": self.decode_image(frame_dict["right_wrist_image"])
                    if isinstance(frame_dict["right_wrist_image"], (bytes, bytearray))
                    else frame_dict["right_wrist_image"],
                }
                decoded_frames.append(decoded)
            images = decoded_frames

        videos = []
        for k_i, k in enumerate(self.job_config.obs_cam_keys):
            if self.env_type == 'robotwin_tshape':
                if k_i == 0:  # camera high
                    height_i, width_i = self.height, self.width
                else:
                    height_i, width_i = self.height // 2, self.width // 2
            else:
                height_i, width_i = self.height, self.width

            history_video_k = torch.from_numpy(
                np.stack([each[k]
                          for each in images])).float().permute(3, 0, 1, 2)
            history_video_k = F.interpolate(history_video_k,
                                            size=(height_i, width_i),
                                            mode='bilinear',
                                            align_corners=False).unsqueeze(0)
            videos.append(history_video_k)

        if self.env_type == 'robotwin_tshape':
            videos_high = videos[0] / 255.0 * 2.0 - 1.0
            videos_left_and_right = torch.cat(videos[1:],
                                              dim=0) / 255.0 * 2.0 - 1.0
            vae_device = next(self.streaming_vae.vae.parameters()).device
            enc_out_high = self.streaming_vae.encode_chunk(
                videos_high.to(vae_device).to(self.dtype))
            enc_out_left_and_right = self.streaming_vae_half.encode_chunk(
                videos_left_and_right.to(vae_device).to(self.dtype))
            enc_out = torch.cat([
                torch.cat(enc_out_left_and_right.split(1, dim=0), dim=-1),
                enc_out_high
            ],
                                dim=-2)
        else:
            videos = torch.cat(videos, dim=0) / 255.0 * 2.0 - 1.0
            vae_device = next(self.streaming_vae.vae.parameters()).device
            videos_chunk = videos.to(vae_device).to(self.dtype)
            enc_out = self.streaming_vae.encode_chunk(videos_chunk)
            # print(f"videos_chunk.shape:{videos_chunk.shape}")

        mu, logvar = torch.chunk(enc_out, 2, dim=1)
        latents_mean = torch.tensor(self.vae.config.latents_mean).to(mu.device)
        latents_std = torch.tensor(self.vae.config.latents_std).to(mu.device)
        mu_norm = self.normalize_latents(mu, latents_mean, 1.0 / latents_std)
        video_latent = torch.cat(mu_norm.split(1, dim=0), dim=-1)
        return video_latent.to(self.device)

    def _encode_obs_sequence(self, obs, target_latent_frames=None):
        images = obs['obs']
        if not isinstance(images, list):
            images = [images]
        if len(images) < 1:
            raise ValueError("IDM inference requires at least one obs frame.")

        vae_temporal_stride = getattr(self.job_config, 'vae_temporal_stride',
                                      self.job_config.frame_chunk_size)
        if target_latent_frames is None:
            target_latent_frames = 1 + (len(images) - 1) // vae_temporal_stride

        required_frames = 1 + (target_latent_frames - 1) * vae_temporal_stride
        if len(images) < required_frames:
            pad_num = required_frames - len(images)
            logger.info(
                f"Pad IDM obs from {len(images)} to {required_frames} frames "
                f"for {target_latent_frames} latent frames.")
            images = images + [images[-1]] * pad_num
        elif len(images) > required_frames:
            keep_indices = torch.linspace(
                0, len(images) - 1,
                steps=required_frames).round().long().tolist()
            images = [images[i] for i in keep_indices]

        self.streaming_vae.clear_cache()
        if self.streaming_vae_half is not None:
            self.streaming_vae_half.clear_cache()

        latent_chunks = [self._encode_obs(dict(obs=[images[0]]))]
        frame_idx = 1
        while len(latent_chunks) < target_latent_frames:
            chunk = images[frame_idx:frame_idx + vae_temporal_stride]
            latent_chunks.append(self._encode_obs(dict(obs=chunk)))
            frame_idx += vae_temporal_stride

        return torch.cat(latent_chunks, dim=2)

    def _recreate_transformer_cache(self, cache_name=None):
        cache_name = self.cache_name if cache_name is None else cache_name
        patch_size = self.job_config.patch_size
        latent_token_per_chunk = (self.job_config.frame_chunk_size *
                                  self.latent_height * self.latent_width) // (
                                      patch_size[0] * patch_size[1] *
                                      patch_size[2])
        action_token_per_chunk = self.job_config.frame_chunk_size * self.action_per_frame
        self.transformer.create_empty_cache(cache_name,
                                            self.job_config.attn_window,
                                            latent_token_per_chunk,
                                            action_token_per_chunk,
                                            dtype=self.dtype,
                                            device=self.device,
                                            batch_size=2 if self.use_cfg else 1)

    def _cfg_runtime_enabled(self):
        return bool(
            getattr(self.job_config, "enable_request_cfg", False)
            or self.job_config.guidance_scale > 1
            or self.job_config.action_guidance_scale > 1
        )

    def _reset(self, prompt=None):
        # logger.info('Reset.')
        self.current_prompt = prompt
        self.cache_name = self.policy_cache_name
        self.use_cfg = self._cfg_runtime_enabled()
        #### Reset all parameters
        self.frame_st_id = 0
        self.current_graph_stage = None
        self.init_latent = None
        #### clean vae and transformer cache
        self.transformer.clear_cache(self.cache_name)
        self.streaming_vae.clear_cache()

        self.action_per_frame = self.job_config.action_per_frame
        self.height, self.width = self.job_config.height, self.job_config.width

        if self.env_type == 'robotwin_tshape':
            self.latent_height, self.latent_width = (
                (self.height // 16) * 3) // 2, self.width // 16
            self.streaming_vae_half.clear_cache()
        else:
            self.latent_height, self.latent_width = self.height // 16, self.width // 16 * len(
                self.job_config.obs_cam_keys)

        self._recreate_transformer_cache(self.policy_cache_name)

        self.action_mask = torch.zeros([self.job_config.action_dim]).bool()
        self.action_mask[self.job_config.used_action_channel_ids] = True

        self.actions_q01 = torch.tensor(self.job_config.norm_stat['q01'],
                                        dtype=torch.float32).reshape(-1, 1, 1)
        self.actions_q99 = torch.tensor(self.job_config.norm_stat['q99'],
                                        dtype=torch.float32).reshape(-1, 1, 1)
        self.action_norm_method = self.job_config.action_norm_method

        ##### get prompt
        if prompt is None:
            self.prompt_embeds = self.negative_prompt_embeds = None
        else:
            self.prompt_embeds, self.negative_prompt_embeds = self.encode_prompt(
                prompt=prompt,
                negative_prompt=None,
                do_classifier_free_guidance=self.use_cfg,
                num_videos_per_prompt=1,
                prompt_embeds=None,
                negative_prompt_embeds=None,
                max_sequence_length=512,
                device=self.device,
                dtype=self.dtype,
            )

        self.exp_name = f"{time.strftime('%Y%m%d_%H%M%S')}_{prompt}" if prompt else "default"
        self.exp_save_root = os.path.join(self.save_root, 'real', self.exp_name)
        # os.makedirs(self.exp_save_root, exist_ok=True)
        torch.cuda.empty_cache()

    def _ensure_vae_runtime_state(self):
        self.height, self.width = self.job_config.height, self.job_config.width
        if self.env_type == 'robotwin_tshape':
            self.latent_height, self.latent_width = (
                (self.height // 16) * 3) // 2, self.width // 16
        else:
            self.latent_height, self.latent_width = self.height // 16, self.width // 16 * len(
                self.job_config.obs_cam_keys)
        self.streaming_vae.clear_cache()
        if self.streaming_vae_half is not None:
            self.streaming_vae_half.clear_cache()

    def _ensure_idm_prompt_embeds(self):
        if self.idm_prompt_embeds is None:
            self.idm_prompt_embeds, self.idm_negative_prompt_embeds = self.encode_prompt(
                prompt="",
                negative_prompt=None,
                do_classifier_free_guidance=self.use_cfg,
                num_videos_per_prompt=1,
                prompt_embeds=None,
                negative_prompt_embeds=None,
                max_sequence_length=512,
                device=self.device,
                dtype=self.dtype,
            )
        self.prompt_embeds = self.idm_prompt_embeds
        self.negative_prompt_embeds = self.idm_negative_prompt_embeds

    def _reset_idm_state(self):
        self.use_cfg = self._cfg_runtime_enabled()
        self.frame_st_id = 0
        self.init_latent = None
        self.transformer.clear_cache(self.idm_cache_name)
        self.streaming_vae.clear_cache()

        self.action_per_frame = self.job_config.action_per_frame
        self.height, self.width = self.job_config.height, self.job_config.width

        if self.env_type == 'robotwin_tshape':
            self.latent_height, self.latent_width = (
                (self.height // 16) * 3) // 2, self.width // 16
            self.streaming_vae_half.clear_cache()
        else:
            self.latent_height, self.latent_width = self.height // 16, self.width // 16 * len(
                self.job_config.obs_cam_keys)

        self._recreate_transformer_cache(self.idm_cache_name)

        self.action_mask = torch.zeros([self.job_config.action_dim]).bool()
        self.action_mask[self.job_config.used_action_channel_ids] = True
        self.actions_q01 = torch.tensor(self.job_config.norm_stat['q01'],
                                        dtype=torch.float32).reshape(-1, 1, 1)
        self.actions_q99 = torch.tensor(self.job_config.norm_stat['q99'],
                                        dtype=torch.float32).reshape(-1, 1, 1)
        self.action_norm_method = self.job_config.action_norm_method
        self._ensure_idm_prompt_embeds()

        self.exp_name = "idm"
        self.exp_save_root = os.path.join(self.save_root, 'real', self.exp_name)
        # os.makedirs(self.exp_save_root, exist_ok=True)
        torch.cuda.empty_cache()

    def _ensure_policy_prompt_embeds(self, prompt=None):
        if self.prompt_embeds is not None:
            return
        prompt = prompt if prompt is not None else (self.current_prompt or "")
        self.current_prompt = prompt
        self.prompt_embeds, self.negative_prompt_embeds = self.encode_prompt(
            prompt=prompt,
            negative_prompt=None,
            do_classifier_free_guidance=self.use_cfg,
            num_videos_per_prompt=1,
            prompt_embeds=None,
            negative_prompt_embeds=None,
            max_sequence_length=512,
            device=self.device,
            dtype=self.dtype,
        )

    def _update_prompt_preserve_cache(self, prompt):
        """Replace text conditioning without touching policy KV or VAE state."""
        if prompt is None or not str(prompt).strip():
            raise ValueError("update_prompt_preserve_cache requires a non-empty prompt")
        previous_prompt = self.current_prompt
        frame_st_id = int(self.frame_st_id)
        self.current_prompt = str(prompt)
        self.prompt_embeds, self.negative_prompt_embeds = self.encode_prompt(
            prompt=self.current_prompt,
            negative_prompt=None,
            do_classifier_free_guidance=self.use_cfg,
            num_videos_per_prompt=1,
            prompt_embeds=None,
            negative_prompt_embeds=None,
            max_sequence_length=512,
            device=self.device,
            dtype=self.dtype,
        )
        if int(self.frame_st_id) != frame_st_id:
            raise RuntimeError("prompt-only update unexpectedly changed frame_st_id")
        return {
            "previous_prompt": previous_prompt,
            "current_prompt": self.current_prompt,
            "frame_st_id": frame_st_id,
            "policy_kv_preserved": True,
            "vae_cache_preserved": True,
        }

    def _run_idm_inference(self, obs):
        prev_cache_name = self.cache_name
        prev_prompt_embeds = self.prompt_embeds
        prev_negative_prompt_embeds = self.negative_prompt_embeds
        prev_current_prompt = self.current_prompt
        prev_frame_st_id = getattr(self, "frame_st_id", 0)
        prev_init_latent = getattr(self, "init_latent", None)

        try:
            self.cache_name = self.idm_cache_name
            self._reset_idm_state()
            action, latents = self._infer_inverse_dynamics(
                obs,
                frame_st_id=0,
                action_condition=obs.get("action_condition"))
            return dict(action=action)
        finally:
            self.cache_name = prev_cache_name
            self.prompt_embeds = prev_prompt_embeds
            self.negative_prompt_embeds = prev_negative_prompt_embeds
            self.current_prompt = prev_current_prompt
            self.frame_st_id = prev_frame_st_id
            self.init_latent = prev_init_latent

    def _reload_transformer(self, checkpoint_path):
        transformer_path = Path(checkpoint_path)
        if transformer_path.name != "transformer" and (transformer_path / "transformer").exists():
            transformer_path = transformer_path / "transformer"
        if not (transformer_path / "diffusion_pytorch_model.safetensors").exists():
            raise FileNotFoundError(f"Missing transformer checkpoint under {transformer_path}")

        logger.info(f"Reload transformer from {transformer_path}")
        transformer_load_kwargs = self._get_infer_transformer_load_kwargs(transformer_path)
        self.transformer.clear_cache(self.cache_name)
        del self.transformer
        gc.collect()
        torch.cuda.empty_cache()

        transformer = load_transformer(
            str(transformer_path),
            torch_dtype=self.dtype,
            torch_device=self.device,
            **transformer_load_kwargs,
        )
        self.transformer = _configure_model(
            model=transformer,
            shard_fn=shard_model,
            param_dtype=self.dtype,
            device=self.device,
            eval_mode=True,
        )
        self._reset(prompt=getattr(self, "current_prompt", None))
        return {
            "reloaded": True,
            "checkpoint_path": str(transformer_path.parent),
            "transformer_path": str(transformer_path),
        }

    def _infer(self, obs, frame_st_id=0, decode_latent=False,
               initial_action_noise=None, return_hidden_features=False,
               visual_attn=None,
               action_condition=None,
               sampling_seed=None, video_guidance_scale=None,
               action_guidance_scale=None,
               video_sampling_seed=None, action_sampling_seed=None,
               traceflow_negative_actions=None,
               traceflow_negative_group_sizes=None,
               traceflow_repulsion_strength=0.0,
               traceflow_sigma=1.0,
               traceflow_cap_ratio=0.2,
               traceflow_active_fraction=0.5,
               traceflow_temporal_smoothing_kernel=1,
               traceflow_prefix_action_count=0,
               traceflow_action_channel_weights=None):
        frame_chunk_size = self.job_config.frame_chunk_size
        self._last_visual_attn_result = None
        visual_attn_spec = None
        if visual_attn is not None:
            patch_size = tuple(int(value) for value in self.job_config.patch_size)
            visual_attn_spec = dict(visual_attn)
            visual_attn_spec.update({
                'video_grid_shape': (
                    int(frame_chunk_size),
                    int(self.latent_height // patch_size[1]),
                    int(self.latent_width // patch_size[2]),
                ),
                'action_frames': int(frame_chunk_size),
                'action_steps_per_frame': int(self.action_per_frame),
            })
        # A normal task-start request historically conditions the first action
        # frame with zeros.  Keep that behaviour unless the caller explicitly
        # supplies the current pose in policy-action coordinates (used by a
        # fresh mid-episode recovery branch).
        action_condition = self.preprocess_single_action_condition(
            action_condition
        )
        if frame_st_id == 0:
            init_latent = self._encode_obs(obs)
            self.init_latent = init_latent
        hidden_states = None

        if video_sampling_seed is None:
            video_sampling_seed = sampling_seed
        if action_sampling_seed is None:
            action_sampling_seed = sampling_seed
        video_generator = None
        if video_sampling_seed is not None:
            video_generator = torch.Generator(device=self.device)
            video_generator.manual_seed(int(video_sampling_seed))
        action_generator = None
        if action_sampling_seed is not None:
            action_generator = torch.Generator(device=self.device)
            action_generator.manual_seed(int(action_sampling_seed))

        video_guidance_scale = float(
            self.job_config.guidance_scale
            if video_guidance_scale is None else video_guidance_scale
        )
        action_guidance_scale = float(
            self.job_config.action_guidance_scale
            if action_guidance_scale is None else action_guidance_scale
        )
        if video_guidance_scale <= 0 or action_guidance_scale <= 0:
            raise ValueError("guidance scales must be positive")
        if not self.use_cfg and (
                video_guidance_scale > 1 or action_guidance_scale > 1):
            raise ValueError(
                "Request-level guidance > 1 requires the server to be launched "
                "with --enable-request-cfg (or with guidance_scale > 1 in its "
                "job config). Restart wan_va_server.py with that flag."
            )

        traceflow_repulsion_strength = float(traceflow_repulsion_strength)
        traceflow_sigma = float(traceflow_sigma)
        traceflow_cap_ratio = float(traceflow_cap_ratio)
        traceflow_active_fraction = float(traceflow_active_fraction)
        traceflow_temporal_smoothing_kernel = int(
            traceflow_temporal_smoothing_kernel
        )
        traceflow_prefix_action_count = int(traceflow_prefix_action_count)
        if traceflow_repulsion_strength < 0:
            raise ValueError("traceflow_repulsion_strength must be non-negative")
        if traceflow_sigma <= 0:
            raise ValueError("traceflow_sigma must be positive")
        if traceflow_cap_ratio < 0:
            raise ValueError("traceflow_cap_ratio must be non-negative")
        if not 0 <= traceflow_active_fraction <= 1:
            raise ValueError("traceflow_active_fraction must be in [0, 1]")
        if traceflow_temporal_smoothing_kernel < 1 or (
                traceflow_temporal_smoothing_kernel % 2 == 0):
            raise ValueError(
                "traceflow_temporal_smoothing_kernel must be a positive odd integer"
            )
        if traceflow_prefix_action_count < 0:
            raise ValueError("traceflow_prefix_action_count must be >= 0")
        used_action_channel_ids = list(getattr(
            self.job_config, "used_action_channel_ids", []
        ))
        if traceflow_action_channel_weights is None:
            compact_channel_weights = [1.0] * len(used_action_channel_ids)
        else:
            compact_channel_weights = [
                float(value) for value in traceflow_action_channel_weights
            ]
            if len(compact_channel_weights) != len(used_action_channel_ids):
                raise ValueError(
                    "traceflow_action_channel_weights must contain one value "
                    "for each used action channel; got "
                    f"{len(compact_channel_weights)} for "
                    f"{len(used_action_channel_ids)} channels"
                )
            if any(value < 0 for value in compact_channel_weights):
                raise ValueError(
                    "traceflow_action_channel_weights must be non-negative"
                )
        traceflow_channel_weights = torch.zeros(
            self.job_config.action_dim,
            device=self.device,
            dtype=self.dtype,
        )
        for channel_id, weight in zip(
                used_action_channel_ids, compact_channel_weights):
            traceflow_channel_weights[channel_id] = weight
        negative_centers = []
        if traceflow_negative_actions is not None:
            values = traceflow_negative_actions
            if isinstance(values, np.ndarray) and values.ndim == 3:
                values = [values]
            elif not isinstance(values, (list, tuple)):
                values = [values]
            for value in values:
                array = np.asarray(value, dtype=np.float32)
                if array.ndim != 3:
                    raise ValueError(
                        "Each traceflow negative action must have shape [C,F,H], "
                        f"got {array.shape}"
                    )
                negative_centers.append(
                    self.preprocess_action(array).to(
                        device=self.device, dtype=self.dtype)
                )
        if negative_centers:
            if traceflow_negative_group_sizes is None:
                negative_group_sizes = [len(negative_centers)]
            else:
                negative_group_sizes = [
                    int(value) for value in traceflow_negative_group_sizes
                ]
                if (not negative_group_sizes
                        or any(value <= 0 for value in negative_group_sizes)
                        or sum(negative_group_sizes) != len(negative_centers)):
                    raise ValueError(
                        "traceflow_negative_group_sizes must contain positive "
                        "sizes summing to the number of negative actions; got "
                        f"{negative_group_sizes} for {len(negative_centers)} centers"
                    )
        else:
            negative_group_sizes = []
        negative_group_slices = []
        group_start = 0
        for group_size in negative_group_sizes:
            negative_group_slices.append(
                slice(group_start, group_start + group_size)
            )
            group_start += group_size
        traceflow_enabled = bool(
            negative_centers and traceflow_repulsion_strength > 0
            and traceflow_cap_ratio > 0 and traceflow_active_fraction > 0
        )
        traceflow_stats = {
            "enabled": traceflow_enabled,
            "negative_count": len(negative_centers),
            "negative_trajectory_count": len(negative_group_sizes),
            "negative_group_sizes": negative_group_sizes,
            "negative_aggregation": "clean_x0_variant_softmin_then_hard_nearest_trajectory",
            "distance_space": "weighted_predicted_clean_action_x0",
            "guidance_schedule": "late_linear_ramp",
            "guidance_scaling": "base_velocity_ratio",
            "repulsion_strength": traceflow_repulsion_strength,
            "sigma": traceflow_sigma,
            "cap_ratio": traceflow_cap_ratio,
            "active_fraction": traceflow_active_fraction,
            "temporal_smoothing_kernel": traceflow_temporal_smoothing_kernel,
            "temporal_smoothing_preserve_norm": True,
            "action_channel_weights": compact_channel_weights,
            "requested_prefix_action_count": traceflow_prefix_action_count,
            "effective_prefix_action_count": None,
            "solver_steps": None,
            "active_start_step": None,
            "active_steps": None,
            "guided_steps": 0,
            "mean_raw_guidance_norm": 0.0,
            "mean_applied_guidance_norm": 0.0,
            "mean_base_velocity_norm": 0.0,
            "active_trajectory_step_counts": [
                0 for _ in negative_group_sizes
            ],
        }
        traceflow_norm_sums = [0.0, 0.0, 0.0]

        latents = torch.randn(
            (1, 48, frame_chunk_size, self.latent_height, self.latent_width),
            device=self.device,
            dtype=self.dtype,
            generator=video_generator,
        )
        if initial_action_noise is not None:
            actions = initial_action_noise.clone()
        else:
            actions = torch.randn(
                (1, self.job_config.action_dim, frame_chunk_size,
                 self.action_per_frame, 1),
                device=self.device,
                dtype=self.dtype,
                generator=action_generator,
            )

        video_inference_step = self.job_config.num_inference_steps
        action_inference_step = self.job_config.action_num_inference_steps
        video_step = self.job_config.video_exec_step

        self.scheduler.set_timesteps(video_inference_step)
        self.action_scheduler.set_timesteps(action_inference_step)
        timesteps = self.scheduler.timesteps
        action_timesteps = self.action_scheduler.timesteps

        timesteps = F.pad(timesteps, (0, 1), mode='constant', value=0)

        if video_step != -1:
            timesteps = timesteps[:video_step]

        action_timesteps = F.pad(
            action_timesteps,
            (0,
             1),  # pad 1 element at the end (right side) of the last dimension
            mode='constant',
            value=0)

        with (
                torch.no_grad(),
        ):
            # 1. Video Generation Loop
            for i, t in enumerate(timesteps):
                last_step = i == len(timesteps) - 1
                latent_cond = init_latent[:, :, 0:1].to(
                    self.dtype) if frame_st_id == 0 else None
                input_dict = self._prepare_latent_input(
                    latents,
                    None,
                    t,
                    t,
                    latent_cond,
                    None,
                    frame_st_id=frame_st_id)

                self._set_stage_input(input_dict['latent_res_lst'], self._stage_request(obs))
                video_noise_pred = self.transformer(
                    self._repeat_input_for_cfg(input_dict['latent_res_lst']),
                    update_cache=1 if last_step else 0,
                    cache_name=self.cache_name,
                    action_mode=False,
                    return_hidden_states=return_hidden_features and last_step)
                if return_hidden_features and last_step:
                    video_noise_pred, hidden_states = video_noise_pred
                    hidden_states = hidden_states[:1].detach().cpu().float().numpy()

                if not last_step or video_step != -1:
                    video_noise_pred = data_seq_to_patch(
                        self.job_config.patch_size, video_noise_pred,
                        frame_chunk_size, self.latent_height,
                        self.latent_width, batch_size=2 if self.use_cfg else 1)
                    if self.use_cfg:
                        video_noise_pred = video_noise_pred[1:] + video_guidance_scale * (video_noise_pred[:1] - video_noise_pred[1:])
                    else:
                        video_noise_pred = video_noise_pred[:1]
                    latents = self.scheduler.step(video_noise_pred,
                                                  t,
                                                  latents,
                                                  return_dict=False)

                latents[:, :, 0:1] = latent_cond if frame_st_id == 0 else latents[:, :, 0:1]

            for i, t in enumerate(action_timesteps):
                last_step = i == len(action_timesteps) - 1
                action_cond = action_condition if frame_st_id == 0 else None
                if action_cond is None and frame_st_id == 0:
                    action_cond = torch.zeros(
                        [
                            1, self.job_config.action_dim, 1,
                            self.action_per_frame, 1
                        ],
                        device=self.device,
                        dtype=self.dtype)

                input_dict = self._prepare_latent_input(
                    None,
                    actions,
                    t,
                    t,
                    None,
                    action_cond,
                    frame_st_id=frame_st_id)
                action_noise_pred = self.transformer(
                    self._repeat_input_for_cfg(input_dict['action_res_lst']),
                    update_cache=1 if last_step else 0,
                    cache_name=self.cache_name,
                    action_mode=True,
                    visual_attn=visual_attn_spec)

                if not last_step:
                    action_noise_pred = rearrange(action_noise_pred,
                                                  'b (f n) c -> b c f n 1',
                                                  f=frame_chunk_size)
                    if self.use_cfg:
                        action_noise_pred = action_noise_pred[1:] + action_guidance_scale * (action_noise_pred[:1] - action_noise_pred[1:])
                    else:
                        action_noise_pred = action_noise_pred[:1]
                    # TraceFlow-style failure repulsion in normalized action
                    # chunk space.  The scheduler integrates from high to low
                    # sigma, so adding the failed-density score to the velocity
                    # moves the sample away from the failed center.
                    solver_steps = max(len(action_timesteps) - 1, 0)
                    active_steps = int(np.ceil(
                        solver_steps * traceflow_active_fraction
                    ))
                    # Failure identities are not meaningful while the action
                    # sample is mostly noise.  Reserve TraceFlow for the final
                    # fraction of the solver and increase its weight as the
                    # clean action estimate becomes more reliable.
                    active_start = max(solver_steps - active_steps, 0)
                    traceflow_stats["solver_steps"] = int(solver_steps)
                    traceflow_stats["active_start_step"] = int(active_start)
                    traceflow_stats["active_steps"] = int(active_steps)
                    if (traceflow_enabled and active_start <= i
                            and i < solver_steps):
                        sigma2 = traceflow_sigma ** 2
                        centers = torch.cat(negative_centers, dim=0)
                        # Flow matching uses
                        #   x_sigma=(1-sigma)*x0 + sigma*noise,
                        #   velocity=noise-x0.
                        # Therefore x0_hat=x_sigma-sigma*velocity.  Failed
                        # trajectories are clean x0 actions, so nearest-failure
                        # selection must happen in this clean action space,
                        # rather than comparing them directly with noisy
                        # intermediate samples.
                        action_sigma = self.action_scheduler.sigmas[i].to(
                            device=actions.device, dtype=actions.dtype
                        )
                        predicted_clean_actions = (
                            actions - action_sigma * action_noise_pred
                        )
                        delta = centers - predicted_clean_actions
                        # The action expert keeps a full internal channel
                        # layout, but RobotWin exposes only the configured
                        # arm/gripper channels.  Both the KDE geometry and the
                        # guidance cap must be measured in that same effective
                        # action space; otherwise unused channels alter the
                        # responsibilities and inflate the base-flow norm.
                        valid_action_mask = self.action_mask.to(delta.device)
                        channel_weights = traceflow_channel_weights.to(
                            device=delta.device, dtype=delta.dtype
                        ).view(1, -1, 1, 1, 1)
                        steering_action_mask = (
                            valid_action_mask
                            & (traceflow_channel_weights.to(delta.device) > 0)
                        )
                        total_action_steps = int(
                            delta.shape[2] * delta.shape[3] * delta.shape[4]
                        )
                        effective_prefix_count = (
                            total_action_steps
                            if traceflow_prefix_action_count == 0
                            else min(
                                traceflow_prefix_action_count,
                                total_action_steps,
                            )
                        )
                        traceflow_stats["effective_prefix_action_count"] = (
                            effective_prefix_count
                        )
                        temporal_mask_flat = torch.zeros(
                            total_action_steps,
                            device=delta.device,
                            dtype=delta.dtype,
                        )
                        temporal_mask_flat[:effective_prefix_count] = 1
                        temporal_mask = temporal_mask_flat.view(
                            1, 1, delta.shape[2], delta.shape[3], delta.shape[4]
                        )
                        masked_delta = delta * temporal_mask
                        distance2 = (
                            (masked_delta * channel_weights.sqrt())[
                                :, steering_action_mask
                            ]
                            .float().square().flatten(1).sum(dim=1)
                        )
                        # Active-set failure avoidance. First collapse temporal
                        # variants within each failed trajectory with a smooth
                        # minimum. Then select the single nearest trajectory.
                        # All failures participate in distance computation, but
                        # their directions are never averaged. As the sample
                        # moves, another trajectory can become the active one.
                        # `logmeanexp` makes each trajectory invariant to how
                        # many temporal variants were allocated to it.
                        trajectory_deltas = []
                        trajectory_distance2 = []
                        for group_slice in negative_group_slices:
                            group_distance2 = distance2[group_slice]
                            group_logits = -0.5 * group_distance2 / sigma2
                            within_weights = torch.softmax(
                                group_logits, dim=0
                            ).to(actions.dtype)
                            trajectory_deltas.append((
                                within_weights.view(-1, 1, 1, 1, 1)
                                * masked_delta[group_slice]
                            ).sum(dim=0, keepdim=True))
                            trajectory_distance2.append(
                                -2.0 * sigma2 * (
                                    torch.logsumexp(group_logits, dim=0)
                                    - np.log(max(group_distance2.numel(), 1))
                                )
                            )
                        trajectory_distance2 = torch.stack(
                            trajectory_distance2
                        )
                        active_trajectory_index = int(
                            torch.argmin(trajectory_distance2).item()
                        )
                        trajectory_weights = torch.zeros_like(
                            trajectory_distance2, dtype=actions.dtype
                        )
                        trajectory_weights[active_trajectory_index] = 1
                        score = (
                            trajectory_deltas[active_trajectory_index] / sigma2
                        )
                        score = score * channel_weights
                        traceflow_stats["last_active_trajectory_index"] = (
                            active_trajectory_index
                        )
                        traceflow_stats[
                            "active_trajectory_step_counts"
                        ][active_trajectory_index] += 1
                        score[:, ~steering_action_mask] = 0
                        if frame_st_id == 0:
                            # The first action frame is clamped to the initial
                            # condition and cannot respond to guidance.
                            score[:, :, 0:1] = 0
                        if traceflow_temporal_smoothing_kernel > 1:
                            # Smooth pose guidance over the flattened action
                            # horizon (F x actions_per_frame).  This suppresses
                            # high-frequency command oscillation without
                            # weakening the correction: the pose-score norm is
                            # restored after convolution.  Gripper channels are
                            # intentionally left untouched.
                            pose_mask = steering_action_mask.clone()
                            if bool(pose_mask.any()):
                                pose_score = score[:, pose_mask]
                                pose_norm = torch.linalg.vector_norm(
                                    pose_score.float().flatten(1),
                                    dim=1,
                                    keepdim=True,
                                )
                                batch, channels, frames, actions_per_frame, width = (
                                    pose_score.shape
                                )
                                sequence = pose_score.reshape(
                                    batch * channels, 1,
                                    frames * actions_per_frame * width,
                                )
                                radius = traceflow_temporal_smoothing_kernel // 2
                                ramp = torch.arange(
                                    1,
                                    radius + 2,
                                    device=sequence.device,
                                    dtype=torch.float32,
                                )
                                weights = torch.cat(
                                    [ramp, ramp[:-1].flip(0)]
                                )
                                weights = (weights / weights.sum()).to(
                                    sequence.dtype
                                ).view(1, 1, -1)
                                sequence = F.pad(
                                    sequence,
                                    (radius, radius),
                                    mode="replicate",
                                )
                                smoothed = F.conv1d(sequence, weights).reshape(
                                    batch, channels, frames,
                                    actions_per_frame, width,
                                )
                                if frame_st_id == 0:
                                    smoothed[:, :, 0:1] = 0
                                smoothed = smoothed * temporal_mask
                                smooth_norm = torch.linalg.vector_norm(
                                    smoothed.float().flatten(1),
                                    dim=1,
                                    keepdim=True,
                                )
                                norm_scale = (
                                    pose_norm / smooth_norm.clamp_min(1e-12)
                                ).to(smoothed.dtype)
                                smoothed = smoothed * norm_scale.view(
                                    -1, 1, 1, 1, 1
                                )
                                score[:, pose_mask] = smoothed
                        # Convolution and future extensions must never leak
                        # failure guidance into the unexecuted/censored suffix.
                        score = score * temporal_mask
                        # Ramp toward full strength at the clean end of the
                        # trajectory.  Unlike the old early-fade schedule, the
                        # correction does not disappear when x0 is clearest.
                        schedule = float(i - active_start + 1) / max(
                            active_steps, 1
                        )
                        base_norm = torch.linalg.vector_norm(
                            (action_noise_pred[:, steering_action_mask]
                             * temporal_mask)
                            .float().flatten(1), dim=1,
                            keepdim=True,
                        )
                        # A density score is exactly zero at the centre of a
                        # failed mode and its magnitude otherwise depends on
                        # dimensionality and KDE bandwidth.  Use it only as a
                        # direction; interpret repulsion_strength as a stable
                        # ratio of the policy velocity norm.  Random action
                        # restarts in the caller break the zero-gradient
                        # symmetry at an observed failed trajectory.
                        score_norm = torch.linalg.vector_norm(
                            (score[:, steering_action_mask] * temporal_mask)
                            .float().flatten(1), dim=1,
                            keepdim=True,
                        )
                        direction = score / score_norm.clamp_min(1e-12).to(
                            score.dtype
                        ).view(-1, 1, 1, 1, 1)
                        nonzero_score = (score_norm > 1e-12).to(
                            score.dtype
                        ).view(-1, 1, 1, 1, 1)
                        raw_guidance = (
                            direction * nonzero_score
                            * (
                                traceflow_repulsion_strength
                                * schedule
                                * base_norm
                            ).to(score.dtype).view(-1, 1, 1, 1, 1)
                        )
                        raw_norm = torch.linalg.vector_norm(
                            (raw_guidance[:, steering_action_mask]
                             * temporal_mask)
                            .float().flatten(1), dim=1,
                            keepdim=True,
                        )
                        max_norm = traceflow_cap_ratio * base_norm
                        scale = torch.minimum(
                            torch.ones_like(raw_norm),
                            max_norm / raw_norm.clamp_min(1e-12),
                        ).to(raw_guidance.dtype)
                        applied_guidance = raw_guidance * scale.view(
                            -1, 1, 1, 1, 1
                        )
                        action_noise_pred = action_noise_pred + applied_guidance
                        applied_norm = torch.linalg.vector_norm(
                            (applied_guidance[:, steering_action_mask]
                             * temporal_mask)
                            .float().flatten(1), dim=1
                        ).mean()
                        traceflow_stats["guided_steps"] += 1
                        traceflow_norm_sums[0] += float(raw_norm.mean().item())
                        traceflow_norm_sums[1] += float(applied_norm.item())
                        traceflow_norm_sums[2] += float(base_norm.mean().item())
                    actions = self.action_scheduler.step(action_noise_pred,
                                                         t,
                                                         actions,
                                                         return_dict=False)

                actions[:, :, 0:1] = action_cond if frame_st_id == 0 else actions[:, :, 0:1]

        actions[:, ~self.action_mask] *= 0

        # Measure the final candidate in exactly the same normalized action
        # space used by TraceFlow.  This is a failure-distribution diagnostic,
        # not a task-success score: a large distance only says that the sample
        # has left the observed failed-action tube.
        if negative_centers:
            centers = torch.cat(negative_centers, dim=0)
            valid_action_mask = self.action_mask.to(actions.device)
            channel_weights = traceflow_channel_weights.to(
                device=actions.device, dtype=actions.dtype
            ).view(1, -1, 1, 1, 1)
            steering_action_mask = (
                valid_action_mask
                & (traceflow_channel_weights.to(actions.device) > 0)
            )
            total_action_steps = int(
                actions.shape[2] * actions.shape[3] * actions.shape[4]
            )
            effective_prefix_count = (
                total_action_steps
                if traceflow_prefix_action_count == 0
                else min(traceflow_prefix_action_count, total_action_steps)
            )
            temporal_mask_flat = torch.zeros(
                total_action_steps, device=actions.device, dtype=actions.dtype
            )
            temporal_mask_flat[:effective_prefix_count] = 1
            temporal_mask = temporal_mask_flat.view(
                1, 1, actions.shape[2], actions.shape[3], actions.shape[4]
            )
            final_delta = (centers - actions) * temporal_mask
            final_distance2 = (
                (final_delta * channel_weights.sqrt())[
                    :, steering_action_mask
                ]
                .float().square().flatten(1).sum(dim=1)
            )
            effective_dims = max(
                float(traceflow_channel_weights[steering_action_mask].sum().item())
                * effective_prefix_count,
                1.0,
            )
            final_rms = torch.sqrt(final_distance2 / float(effective_dims))
            sigma2 = traceflow_sigma ** 2
            final_log_density = torch.logsumexp(
                -0.5 * final_distance2 / sigma2, dim=0
            ) - np.log(max(len(negative_centers), 1))
            final_trajectory_distance2 = []
            for group_slice in negative_group_slices:
                group_distance2 = final_distance2[group_slice]
                group_logits = -0.5 * group_distance2 / sigma2
                final_trajectory_distance2.append(
                    -2.0 * sigma2 * (
                        torch.logsumexp(group_logits, dim=0)
                        - np.log(max(group_distance2.numel(), 1))
                    )
                )
            final_trajectory_distance2 = torch.stack(
                final_trajectory_distance2
            ).clamp_min(0.0)
            final_trajectory_rms = torch.sqrt(
                final_trajectory_distance2 / float(effective_dims)
            )
            final_active_trajectory_index = int(
                torch.argmin(final_trajectory_distance2).item()
            )
            final_trajectory_weights = torch.zeros_like(
                final_trajectory_distance2
            )
            final_trajectory_weights[final_active_trajectory_index] = 1
            traceflow_stats.update({
                "final_failure_effective_dims": float(effective_dims),
                "final_failure_nearest_rms": float(final_rms.min().item()),
                "final_failure_mean_rms": float(final_rms.mean().item()),
                "final_failure_kde_log_density": float(
                    final_log_density.item()
                ),
                "final_failure_kde_nll_per_dim": float(
                    (-final_log_density / float(effective_dims)).item()
                ),
                "final_failure_trajectory_softmin_rms": [
                    float(value) for value in final_trajectory_rms.tolist()
                ],
                "final_failure_trajectory_weights": [
                    float(value) for value in final_trajectory_weights.tolist()
                ],
                "final_active_failure_trajectory_index": int(
                    final_active_trajectory_index
                ),
                "final_failure_set_clearance_rms": float(
                    final_trajectory_rms.min().item()
                ),
            })

        # save_async(latents, os.path.join(self.exp_save_root, f'latents_{frame_st_id}.pt'))
        decoded_video = None
        if decode_latent or visual_attn_spec is not None:
            decoded_video = self.decode_one_video(latents, 'np')[0]

        if visual_attn_spec is not None:
            captured_attention = getattr(
                self.transformer, '_last_visual_attn', None
            )
            if not captured_attention:
                raise RuntimeError(
                    "visual_attn was requested but no Action-DiT attention "
                    "was captured"
                )
            self._last_visual_attn_result = self._save_visual_attention(
                captured_attention, decoded_video, visual_attn_spec,
                frame_st_id=frame_st_id,
            )

        # save_async(actions, os.path.join(self.exp_save_root, f'actions_{frame_st_id}.pt'))
        actions = self.postprocess_action(actions)
        if traceflow_stats["guided_steps"]:
            count = float(traceflow_stats["guided_steps"])
            traceflow_stats["mean_raw_guidance_norm"] = traceflow_norm_sums[0] / count
            traceflow_stats["mean_applied_guidance_norm"] = traceflow_norm_sums[1] / count
            traceflow_stats["mean_base_velocity_norm"] = traceflow_norm_sums[2] / count
        self._last_traceflow_stats = traceflow_stats

        torch.cuda.empty_cache()
        return actions, latents, decoded_video, hidden_states

    @staticmethod
    def _visual_attn_uint8(frame):
        frame = np.asarray(frame)
        if np.issubdtype(frame.dtype, np.floating):
            if frame.size and float(np.nanmax(frame)) <= 1.0 + 1e-6:
                frame = frame * 255.0
        return np.clip(frame, 0, 255).astype(np.uint8)

    @staticmethod
    def _visual_attn_colormap(values):
        """Small dependency-free blue-to-red heatmap for [0, 1] values."""
        values = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
        red = np.clip(1.5 - np.abs(4.0 * values - 3.0), 0.0, 1.0)
        green = np.clip(1.5 - np.abs(4.0 * values - 2.0), 0.0, 1.0)
        blue = np.clip(1.5 - np.abs(4.0 * values - 1.0), 0.0, 1.0)
        return np.stack([red, green, blue], axis=-1)

    def _visual_attn_overlay(self, frame, heatmap, alpha):
        frame = self._visual_attn_uint8(frame)
        heatmap = np.asarray(heatmap, dtype=np.float32)
        low, high = np.percentile(heatmap, [1.0, 99.0])
        if high <= low:
            normalized = np.zeros_like(heatmap)
        else:
            normalized = np.clip((heatmap - low) / (high - low), 0.0, 1.0)
        resized = Image.fromarray(
            np.round(normalized * 255.0).astype(np.uint8)
        ).resize((frame.shape[1], frame.shape[0]), resample=Image.Resampling.BILINEAR)
        normalized = np.asarray(resized, dtype=np.float32) / 255.0
        color = self._visual_attn_colormap(normalized) * 255.0
        overlay = (1.0 - alpha) * frame.astype(np.float32) + alpha * color
        return np.clip(overlay, 0, 255).astype(np.uint8)

    def _save_visual_attention(self, captures, decoded_video, config,
                               frame_st_id):
        output_dir = config.get('output_dir')
        if output_dir is None:
            request_id = time.strftime('%Y%m%d_%H%M%S') + f"_{time.time_ns() % 10**9:09d}"
            output_dir = Path(self.save_root) / 'attention' / (
                f"{request_id}_chunk_{int(frame_st_id):06d}"
            )
        else:
            output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        alpha = float(config.get('alpha', 0.5))
        fps = int(config.get('fps', 10))
        video = np.asarray(decoded_video)
        if video.ndim != 4 or video.shape[-1] != 3:
            raise ValueError(
                f"visual_attn expected decoded video [T,H,W,3], got {video.shape}"
            )
        video = self._visual_attn_uint8(video)
        stats = {
            'output_dir': str(output_dir),
            'layers': [],
            'frame_st_id': int(frame_st_id),
            'decoded_video_frames': int(video.shape[0]),
            'attention_semantics': (
                'Action query to current predicted-video keys in attn1; '
                'heads and low-level action steps are averaged.'
            ),
            'normalization': (
                'Attention is softmax-normalized over all visible KV tokens, '
                'then conditioned on current-video keys for spatial maps.'
            ),
        }
        for layer_text, capture in sorted(
                captures.items(), key=lambda item: int(item[0])):
            layer = int(layer_text)
            layer_dir = output_dir / f"layer_{layer:02d}_step_final"
            layer_dir.mkdir(parents=True, exist_ok=True)
            head_mean = np.asarray(capture['head_mean'], dtype=np.float32)
            per_action = np.asarray(
                capture['per_action_frame_head_mean'], dtype=np.float32
            )
            value_analysis = {
                key: np.asarray(capture[key], dtype=np.float32)
                for key in (
                    'absolute_head_mean',
                    'per_action_frame_absolute_head_mean',
                    'value_norm_head_mean',
                    'contribution_head_mean',
                    'per_action_frame_contribution_head_mean',
                )
                if key in capture
            }
            np.savez_compressed(
                layer_dir / 'attention_arrays.npz',
                head_mean=head_mean,
                per_action_frame_head_mean=per_action,
                video_attention_mass_per_action_frame=np.asarray(
                    capture['video_attention_mass_per_action_frame'],
                    dtype=np.float32,
                ),
                **value_analysis,
            )
            video_latent_frames = int(head_mean.shape[0])
            latent_to_rgb = []
            for latent_frame in range(video_latent_frames):
                rgb_index = int(round(
                    latent_frame * max(video.shape[0] - 1, 0)
                    / max(video_latent_frames - 1, 1)
                ))
                latent_to_rgb.append(rgb_index)
                overlay = self._visual_attn_overlay(
                    video[rgb_index], head_mean[latent_frame], alpha
                )
                Image.fromarray(overlay).save(
                    layer_dir / f"latent_frame_{latent_frame:02d}_head_mean.png"
                )
            for action_frame in range(per_action.shape[0]):
                action_dir = layer_dir / f"action_frame_{action_frame:02d}"
                action_dir.mkdir(parents=True, exist_ok=True)
                for latent_frame in range(video_latent_frames):
                    rgb_index = latent_to_rgb[latent_frame]
                    overlay = self._visual_attn_overlay(
                        video[rgb_index], per_action[action_frame, latent_frame],
                        alpha,
                    )
                    Image.fromarray(overlay).save(
                        action_dir /
                        f"latent_frame_{latent_frame:02d}_head_mean.png"
                    )
            overlay_frames = []
            for rgb_index, frame in enumerate(video):
                latent_frame = int(round(
                    rgb_index * max(video_latent_frames - 1, 0)
                    / max(video.shape[0] - 1, 1)
                ))
                overlay_frames.append(self._visual_attn_overlay(
                    frame, head_mean[latent_frame], alpha
                ))
            overlay_path = layer_dir / 'overlay.mp4'
            export_to_video(overlay_frames, str(overlay_path), fps=fps)
            # These maps are deliberately separate from ``head_mean`` above:
            # head_mean is A conditioned on video keys, while the following
            # use A normalized over all keys and expose the associated V.
            value_analysis_paths = {}
            for name, title in (
                    ('absolute_head_mean', 'absolute_attention'),
                    ('value_norm_head_mean', 'value_norm'),
                    ('contribution_head_mean', 'value_contribution')):
                if name not in value_analysis:
                    continue
                spatial_map = value_analysis[name]
                map_frames = []
                for rgb_index, frame in enumerate(video):
                    latent_frame = int(round(
                        rgb_index * max(video_latent_frames - 1, 0)
                        / max(video.shape[0] - 1, 1)
                    ))
                    map_frames.append(self._visual_attn_overlay(
                        frame, spatial_map[latent_frame], alpha
                    ))
                map_path = layer_dir / f'{title}_overlay.mp4'
                export_to_video(map_frames, str(map_path), fps=fps)
                value_analysis_paths[title] = str(map_path)
            if 'per_action_frame_contribution_head_mean' in value_analysis:
                contribution_per_action = value_analysis[
                    'per_action_frame_contribution_head_mean'
                ]
                for action_frame in range(contribution_per_action.shape[0]):
                    action_dir = layer_dir / f"action_frame_{action_frame:02d}"
                    for latent_frame in range(video_latent_frames):
                        rgb_index = latent_to_rgb[latent_frame]
                        overlay = self._visual_attn_overlay(
                            video[rgb_index],
                            contribution_per_action[action_frame, latent_frame],
                            alpha,
                        )
                        Image.fromarray(overlay).save(
                            action_dir /
                            f"latent_frame_{latent_frame:02d}_value_contribution.png"
                        )
            layer_stats = {
                'layer': layer,
                'directory': str(layer_dir),
                'overlay_video': str(overlay_path),
                'attention_arrays': str(
                    layer_dir / 'attention_arrays.npz'
                ),
                'attention_shape': list(head_mean.shape),
                'per_action_frame_attention_shape': list(per_action.shape),
                'video_attention_mass_per_action_frame': np.asarray(
                    capture['video_attention_mass_per_action_frame']
                ).astype(float).tolist(),
                'video_key_count': int(capture['video_key_count']),
                'all_key_count': int(capture['all_key_count']),
                'conditional_batch_index': int(
                    capture['conditional_batch_index']
                ),
                'latent_frame_to_decoded_rgb_frame': latent_to_rgb,
            }
            if value_analysis:
                layer_stats.update({
                    'value_analysis_semantics': (
                        'absolute_attention is A normalized over all visible '
                        'KV tokens; value_norm is ||V||_2; value_contribution '
                        'is the head/action-query mean of A*||V||, i.e. a '
                        'pre-output-projection magnitude, not signed causality.'
                    ),
                    'value_analysis_arrays': sorted(value_analysis),
                    'value_analysis_overlay_videos': value_analysis_paths,
                })
            stats['layers'].append(layer_stats)
        stats_path = output_dir / 'attention_stats.json'
        stats['stats_path'] = str(stats_path)
        with stats_path.open('w', encoding='utf-8') as handle:
            json.dump(stats, handle, indent=2, ensure_ascii=False)
        logger.info("Saved Action-DiT attention visualization to %s", output_dir)
        return stats

    def _save_video_branch_contribution(self, captures, config, frame_st_id):
        """Persist token-aligned projected video-branch vectors and metrics."""
        output_dir = config.get('output_dir')
        if output_dir is None:
            request_id = time.strftime('%Y%m%d_%H%M%S') + f"_{time.time_ns() % 10**9:09d}"
            output_dir = Path(self.save_root) / 'video_branch_contribution' / (
                f"{request_id}_chunk_{int(frame_st_id):06d}"
            )
        else:
            output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        action_frames = int(config['action_frames'])
        action_steps = int(config['action_steps_per_frame'])
        token_count = action_frames * action_steps
        metric_keys = (
            'projected_video_branch_norm_per_token',
            'action_residual_norm_per_token',
            'projected_video_residual_cosine_per_token',
            'residual_plus_projected_video_norm_per_token',
            'effective_video_branch_norm_per_token',
            'effective_video_residual_cosine_per_token',
            'residual_plus_effective_video_norm_per_token',
        )
        report = {
            'experiment': 'video_branch_contribution',
            'output_dir': str(output_dir),
            'frame_st_id': int(frame_st_id),
            'token_aggregation': (
                'Metrics are computed per action token at the pre-norm residual '
                'location, then averaged uniformly over low-level steps and frames.'
            ),
            'projection_semantics': (
                'O_v uses full-KV-softmax video attention, current-video V, and '
                'the attn1 output-projection weight without its shared affine bias.'
            ),
            'layers': [],
        }
        for layer_text, capture in sorted(
                captures.items(), key=lambda item: int(item[0])):
            if 'projected_video_branch' not in capture:
                continue
            layer = int(layer_text)
            layer_dir = output_dir / f'layer_{layer:02d}_step_final'
            layer_dir.mkdir(parents=True, exist_ok=True)
            arrays = {
                'projected_video_branch': np.asarray(
                    capture['projected_video_branch'], dtype=np.float32
                ),
            }
            for key in metric_keys:
                arrays[key] = np.asarray(capture[key], dtype=np.float32)
            if arrays['projected_video_branch'].shape[0] != token_count:
                raise RuntimeError(
                    f"Layer {layer} branch token count mismatch: "
                    f"{arrays['projected_video_branch'].shape[0]} != {token_count}"
                )
            np.savez_compressed(layer_dir / 'video_branch_arrays.npz', **arrays)
            metrics = {}
            for key in metric_keys:
                values = arrays[key].reshape(action_frames, action_steps)
                metrics[key.removesuffix('_per_token')] = {
                    'mean': float(values.mean()),
                    'per_action_frame_mean': values.mean(axis=1).astype(float).tolist(),
                }
            layer_report = {
                'layer': layer,
                'arrays': str(layer_dir / 'video_branch_arrays.npz'),
                'absolute_attention_mass': float(np.asarray(
                    capture['absolute_head_mean'], dtype=np.float32
                ).sum()),
                'a_value_norm_contribution': float(np.asarray(
                    capture['contribution_head_mean'], dtype=np.float32
                ).sum()),
                'metrics': metrics,
            }
            report['layers'].append(layer_report)
        report_path = output_dir / 'video_branch_stats.json'
        report['stats_path'] = str(report_path)
        with report_path.open('w', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
        return report

    def _normalize_visual_attn_request(self, request):
        if request is None or request is False:
            return None
        if request is True:
            config = {}
        elif isinstance(request, dict):
            config = dict(request)
        else:
            raise TypeError("visual_attn must be a boolean or a dictionary")
        num_layers = int(getattr(self.transformer.config, 'num_layers', 30))
        layers = config.get('layers')
        if layers is None:
            layers = [max(num_layers - 6, 0), num_layers - 1]
        elif isinstance(layers, (int, np.integer)):
            layers = [int(layers)]
        elif isinstance(layers, str):
            layers = [
                int(value.strip()) for value in layers.split(',')
                if value.strip()
            ]
        else:
            layers = [int(value) for value in layers]
        layers = list(dict.fromkeys(layers))
        if not layers or any(layer < 0 or layer >= num_layers for layer in layers):
            raise ValueError(
                f"visual_attn layers must be in [0, {num_layers - 1}], got "
                f"{layers}"
            )
        alpha = float(config.get('alpha', 0.5))
        fps = int(config.get('fps', 10))
        score_chunk_size = int(config.get('score_chunk_size', 2048))
        capture_value_contribution = bool(
            config.get('capture_value_contribution', False)
        )
        capture_video_branch_output = bool(
            config.get('capture_video_branch_output', False)
        )
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("visual_attn alpha must be in [0, 1]")
        if fps < 1:
            raise ValueError("visual_attn fps must be positive")
        if score_chunk_size < 1:
            raise ValueError("visual_attn score_chunk_size must be positive")
        config.update({
            'layers': layers,
            'alpha': alpha,
            'fps': fps,
            'score_chunk_size': score_chunk_size,
            'capture_value_contribution': capture_value_contribution,
            'capture_video_branch_output': capture_video_branch_output,
        })
        return config

    def _sample_action_noise(self, frame_chunk_size):
        return torch.randn(
            (1, self.job_config.action_dim, frame_chunk_size,
             self.action_per_frame, 1),
            device=self.device,
            dtype=self.dtype,
        )

    def _denoise_action_from_latents(self, latents, frame_st_id=0,
                                     initial_actions=None, action_condition=None,
                                     action_generator=None, visual_attn=None,
                                     video_branch_remove_layers=None,
                                     mask_video_kv=False,
                                     action_guidance_scale=None,
                                     action_hidden_capture_layer=None,
                                     action_hidden_patches=None):
        frame_chunk_size = self.job_config.frame_chunk_size
        actions = initial_actions.clone() if initial_actions is not None else torch.randn(
            (1, self.job_config.action_dim, frame_chunk_size,
             self.action_per_frame, 1),
            device=self.device,
            dtype=self.dtype,
            generator=action_generator,
        )
        action_condition = self.preprocess_single_action_condition(action_condition)

        action_inference_step = self.job_config.action_num_inference_steps
        action_guidance_scale = float(
            self.job_config.action_guidance_scale
            if action_guidance_scale is None else action_guidance_scale
        )
        self.action_scheduler.set_timesteps(action_inference_step)
        action_timesteps = self.action_scheduler.timesteps
        action_timesteps = F.pad(action_timesteps,
                                 (0, 1),
                                 mode='constant',
                                 value=0)
        if action_hidden_patches is not None:
            if action_hidden_capture_layer is None:
                raise ValueError(
                    "action_hidden_patches requires action_hidden_capture_layer"
                )
            if len(action_hidden_patches) != len(action_timesteps):
                raise ValueError(
                    "action hidden patch timestep count mismatch: expected "
                    f"{len(action_timesteps)}, got {len(action_hidden_patches)}"
                )
        captured_action_hidden_states = []

        with torch.no_grad():
            input_dict = self._prepare_latent_input(latents,
                                                    None,
                                                    0,
                                                    0,
                                                    None,
                                                    None,
                                                    frame_st_id=frame_st_id)
            self.transformer(self._repeat_input_for_cfg(
                input_dict['latent_res_lst']),
                             update_cache=2,
                             cache_name=self.cache_name,
                             action_mode=False)
            if mask_video_kv:
                # This diagnostic cache starts empty, so every occupied slot
                # belongs to the supplied video. Remove those keys entirely,
                # rather than merely zeroing V and leaving them in softmax.
                for block in self.transformer.blocks:
                    cache = block.attn1.attn_caches[self.cache_name]
                    cache['mask'].fill_(False)
                    cache['id'].fill_(-1)
                    cache['is_pred'].fill_(False)

            for i, t in enumerate(action_timesteps):
                last_step = i == len(action_timesteps) - 1
                action_cond = action_condition if frame_st_id == 0 else None
                if action_cond is None and frame_st_id == 0:
                    action_cond = torch.zeros(
                        [
                            1, self.job_config.action_dim, 1,
                            self.action_per_frame, 1
                        ],
                        device=self.device,
                        dtype=self.dtype)

                input_dict = self._prepare_latent_input(
                    None,
                    actions,
                    0,
                    t,
                    None,
                    action_cond,
                    frame_st_id=frame_st_id)
                transformer_output = self.transformer(
                    self._repeat_input_for_cfg(input_dict['action_res_lst']),
                    update_cache=1 if last_step else 0,
                    cache_name=self.cache_name,
                    action_mode=True,
                    visual_attn=visual_attn,
                    video_branch_remove_layers=video_branch_remove_layers,
                    return_hidden_states=(action_hidden_capture_layer is not None),
                    action_hidden_capture_layer=action_hidden_capture_layer,
                    action_hidden_patch=(
                        action_hidden_patches[i]
                        if action_hidden_patches is not None else None
                    ),
                )
                if action_hidden_capture_layer is not None:
                    action_noise_pred, captured_hidden = transformer_output
                    captured_action_hidden_states.append(
                        captured_hidden.detach().cpu().float().numpy()
                    )
                else:
                    action_noise_pred = transformer_output

                if not last_step:
                    action_noise_pred = rearrange(action_noise_pred,
                                                  'b (f n) c -> b c f n 1',
                                                  f=frame_chunk_size)
                    if action_guidance_scale > 1:
                        action_noise_pred = action_noise_pred[1:] + action_guidance_scale * (action_noise_pred[:1] - action_noise_pred[1:])
                    else:
                        action_noise_pred = action_noise_pred[:1]
                    actions = self.action_scheduler.step(action_noise_pred,
                                                         t,
                                                         actions,
                                                         return_dict=False)
        
        actions[:, :, 0:1] = action_cond if frame_st_id == 0 else actions[:, :, 0:1]
        actions[:, ~self.action_mask] *= 0
        if action_hidden_capture_layer is not None:
            return actions, np.stack(captured_action_hidden_states, axis=0)
        return actions

    def _run_action_from_latent_diagnostic(self, obs, visual_attn=None):
        """Denoise actions from a caller-supplied video latent for ablations.

        This uses the isolated IDM cache so the request cannot mutate the
        policy rollout cache.  When ``include_policy_history`` is requested,
        the committed policy KV is copied into that isolated cache before the
        supplied video is appended.  This reproduces the normal next-chunk
        context while keeping the intervention side-effect free.
        """
        prev_cache_name = self.cache_name
        prev_prompt_embeds = self.prompt_embeds
        prev_negative_prompt_embeds = self.negative_prompt_embeds
        prev_current_prompt = self.current_prompt
        prev_frame_st_id = getattr(self, "frame_st_id", 0)
        prev_init_latent = getattr(self, "init_latent", None)
        temporary_component_backup = None
        temporary_block_backup = None
        temporary_component = obs.get('temporary_action_component')
        if temporary_component is not None:
            temporary_component_backup = self._apply_temporary_action_component(
                str(temporary_component),
                obs.get('temporary_action_component_state'),
            )
        temporary_block_indices = obs.get('temporary_action_block_indices')
        if temporary_block_indices is not None:
            temporary_block_backup = self._apply_temporary_action_blocks_from_file(
                temporary_block_indices,
                obs.get('temporary_action_block_state_path'),
            )
        include_policy_history = bool(obs.get('include_policy_history', False))
        policy_history = (
            self._snapshot_transformer_cache(self.policy_cache_name)
            if include_policy_history else None
        )
        try:
            self.cache_name = self.idm_cache_name
            self._reset_idm_state()
            if policy_history is not None:
                self._restore_transformer_cache(
                    self.idm_cache_name, policy_history)
            diagnostic_prompt = obs.get('prompt')
            if diagnostic_prompt is not None:
                self.prompt_embeds, self.negative_prompt_embeds = self.encode_prompt(
                    prompt=diagnostic_prompt,
                    negative_prompt=None,
                    do_classifier_free_guidance=self.use_cfg,
                    num_videos_per_prompt=1,
                    max_sequence_length=512,
                    device=self.device,
                    dtype=self.dtype,
                )
            latents = torch.as_tensor(
                obs['video_latent'], device=self.device, dtype=self.dtype)
            expected = (1, 48, self.job_config.frame_chunk_size,
                        self.latent_height, self.latent_width)
            if tuple(latents.shape) != expected:
                raise ValueError(
                    "video_latent must have shape "
                    f"{expected}, got {tuple(latents.shape)}"
                )
            action_seed = obs.get('action_sampling_seed', obs.get('sampling_seed'))
            action_generator = None
            if action_seed is not None:
                action_generator = torch.Generator(device=self.device)
                action_generator.manual_seed(int(action_seed))
            visual_attn_spec = None
            if visual_attn is not None:
                patch_size = tuple(int(value) for value in self.job_config.patch_size)
                visual_attn_spec = dict(visual_attn)
                visual_attn_spec.update({
                    'video_grid_shape': (
                        int(self.job_config.frame_chunk_size),
                        int(self.latent_height // patch_size[1]),
                        int(self.latent_width // patch_size[2]),
                    ),
                    'action_frames': int(self.job_config.frame_chunk_size),
                    'action_steps_per_frame': int(self.action_per_frame),
                })
                self._last_visual_attn_result = None
            diagnostic_frame_st_id = int(obs.get('frame_st_id', 0))
            if diagnostic_frame_st_id < 0:
                raise ValueError("frame_st_id must be non-negative")
            action_hidden_capture_layer = obs.get('action_hidden_capture_layer')
            if action_hidden_capture_layer is not None:
                action_hidden_capture_layer = int(action_hidden_capture_layer)
                if not 0 <= action_hidden_capture_layer < len(self.transformer.blocks):
                    raise ValueError(
                        "action_hidden_capture_layer must be in "
                        f"[0, {len(self.transformer.blocks) - 1}], got "
                        f"{action_hidden_capture_layer}"
                    )
            action_hidden_patches = obs.get('action_hidden_patches')
            if action_hidden_patches is not None:
                action_hidden_patches = torch.as_tensor(
                    action_hidden_patches, device=self.device, dtype=self.dtype
                )
                if action_hidden_patches.ndim != 4:
                    raise ValueError(
                        "action_hidden_patches must be [steps,B,tokens,channels], "
                        f"got {tuple(action_hidden_patches.shape)}"
                    )
                action_hidden_patches = [
                    action_hidden_patches[index]
                    for index in range(action_hidden_patches.shape[0])
                ]
            video_branch_remove_layers = obs.get('video_branch_remove_layers', ())
            if isinstance(video_branch_remove_layers, (int, np.integer)):
                video_branch_remove_layers = [int(video_branch_remove_layers)]
            if not isinstance(video_branch_remove_layers, (list, tuple)):
                raise TypeError("video_branch_remove_layers must be a list of layer indices")
            video_branch_remove_layers = [int(layer) for layer in video_branch_remove_layers]
            if len(set(video_branch_remove_layers)) != len(video_branch_remove_layers):
                raise ValueError("video_branch_remove_layers must not contain duplicates")
            if any(layer < 0 or layer >= len(self.transformer.blocks)
                   for layer in video_branch_remove_layers):
                raise ValueError("video_branch_remove_layers contains an invalid layer")
            denoised = self._denoise_action_from_latents(
                latents,
                frame_st_id=diagnostic_frame_st_id,
                action_condition=obs.get('action_condition'),
                action_generator=action_generator,
                visual_attn=visual_attn_spec,
                video_branch_remove_layers=video_branch_remove_layers,
                mask_video_kv=bool(obs.get('mask_video_kv', False)),
                action_guidance_scale=obs.get('action_guidance_scale'),
                action_hidden_capture_layer=action_hidden_capture_layer,
                action_hidden_patches=action_hidden_patches,
            )
            if action_hidden_capture_layer is not None:
                actions, captured_action_hidden_states = denoised
            else:
                actions = denoised
            if (visual_attn_spec is not None and
                    visual_attn_spec.get('capture_video_branch_output', False)):
                captured_attention = getattr(
                    self.transformer, '_last_visual_attn', None
                )
                if not captured_attention:
                    raise RuntimeError(
                        "video branch contribution requested but no attention "
                        "capture was produced"
                    )
                self._last_visual_attn_result = (
                    self._save_video_branch_contribution(
                        captured_attention, visual_attn_spec,
                        frame_st_id=diagnostic_frame_st_id,
                    )
                )
            response = {
                'action': self.postprocess_action(actions),
                'action_sampling_seed': (
                    int(action_seed) if action_seed is not None else None
                ),
                'mask_video_kv': bool(obs.get('mask_video_kv', False)),
                'included_policy_history': include_policy_history,
                'video_branch_remove_layers': video_branch_remove_layers,
            }
            if action_hidden_capture_layer is not None:
                response.update({
                    'action_hidden_capture_layer': action_hidden_capture_layer,
                    'action_hidden_num_layers': len(self.transformer.blocks),
                    'action_hidden_states': captured_action_hidden_states,
                })
            if visual_attn is not None:
                response['visual_attn'] = self._last_visual_attn_result
            return response
        finally:
            if temporary_block_backup is not None:
                self._restore_temporary_action_component(temporary_block_backup)
            if temporary_component_backup is not None:
                self._restore_temporary_action_component(
                    temporary_component_backup
                )
            self.cache_name = prev_cache_name
            self.prompt_embeds = prev_prompt_embeds
            self.negative_prompt_embeds = prev_negative_prompt_embeds
            self.current_prompt = prev_current_prompt
            self.frame_st_id = prev_frame_st_id
            self.init_latent = prev_init_latent

    def _analyze_action_difference(self, action1, action2, latent_source):
        action1 = np.asarray(action1, dtype=np.float32)
        action2 = np.asarray(action2, dtype=np.float32)
        diff = action1 - action2
        abs_diff = np.abs(diff)

        summary = {
            "shape": list(action1.shape),
            "mean_abs_diff": float(abs_diff.mean()),
            "max_abs_diff": float(abs_diff.max()),
            "rmse": float(np.sqrt(np.mean(diff ** 2))),
            "per_channel_mean_abs_diff": abs_diff.mean(axis=(1, 2)).tolist(),
            "per_frame_mean_abs_diff": abs_diff.mean(axis=0).mean(axis=1).tolist(),
        }

        reasons = []
        if summary["max_abs_diff"] < 1e-5:
            reasons.append(
                "action1 and action2 are numerically identical when reusing the same generated latent and the same initial action noise."
            )
            reasons.append(
                "This means the IDM action denoising path is consistent with the action branch used inside _infer; earlier differences were likely caused by different random action noise or different latent inputs."
            )
        else:
            reasons.append(
                "action1 and action2 differ even after reusing the same generated latent and the same initial action noise."
            )
            reasons.append(
                "This points to a path mismatch rather than sampling noise, most likely stale KV cache state, a difference in frame_st_id / positional ids, or a branch-specific side effect inside transformer cache updates."
            )
        if latent_source == "predicted":
            reasons.append(
                "This validation isolates the action branch by feeding action2 with latents produced by _infer, so the VAE re-encoding gap is not part of the comparison."
            )

        summary["difference_source"] = reasons
        return summary

    def convert_ndarray_to_list(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: self.convert_ndarray_to_list(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self.convert_ndarray_to_list(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(self.convert_ndarray_to_list(item) for item in obj)
        else:
            return obj

    def _flatten_action_for_report(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.ndim != 3:
            raise ValueError(
                f"Expected postprocessed action with shape [C, F, N], got {action.shape}."
            )
        return rearrange(action, 'c f n -> (f n) c')
            
    def validate_infer_vs_inverse_dynamics(self, obs, prompt="", decode_latent=False):
        self._reset(prompt=prompt)
        frame_st_id = 0
        frame_chunk_size = self.job_config.frame_chunk_size
        initial_action_noise = self._sample_action_noise(frame_chunk_size)

        action1, latents, decoded_video, _ = self._infer(
            obs,
            frame_st_id=frame_st_id,
            decode_latent=decode_latent,
            initial_action_noise=initial_action_noise,
        )

        self.transformer.clear_cache(self.cache_name)
        self._recreate_transformer_cache()
        action2_tensor = self._denoise_action_from_latents(
            latents,
            frame_st_id=frame_st_id,
            initial_actions=initial_action_noise,
        )
        action2 = self.postprocess_action(action2_tensor)

        diff_summary = self._analyze_action_difference(
            action1=action1,
            action2=action2,
            latent_source="predicted",
        )
        action1_flat = self._flatten_action_for_report(action1)
        action2_flat = self._flatten_action_for_report(action2)

        save_data = self.convert_ndarray_to_list({
            "prompt": prompt,
            "action1_shape": np.asarray(action1_flat.shape, dtype=np.int32),
            "action2_shape": np.asarray(action2_flat.shape, dtype=np.int32),
            "action1": action1_flat,
            "action2": action2_flat,
            "difference": diff_summary,
        })

        with open(os.path.join(self.exp_save_root, "validate_infer_vs_idm.json"), "w") as f:
            json.dump(save_data, f, indent=4)


    def _infer_inverse_dynamics(self, obs, frame_st_id=0, action_condition=None):
        frame_chunk_size = self.job_config.frame_chunk_size
        latents = self._encode_obs_sequence(
            obs,
            target_latent_frames=frame_chunk_size)
        if action_condition is None:
            action_condition = self._extract_current_action_condition(obs)
        actions = self._denoise_action_from_latents(
            latents,
            frame_st_id=frame_st_id,
            action_condition=action_condition,
        )
        actions = self.postprocess_action(actions)
        torch.cuda.empty_cache()
        return actions, latents

    def _compute_kv_cache(self, obs):
        stage = self._stage_request(obs)
        if self.isolated_stage_vae and self._stage_key(obs, stage) != self.current_graph_stage:
            raise ValueError("Commit the executed observations using their original stage_text")
        ### optional async save obs for debug
        self.transformer.clear_pred_cache(self.cache_name)
        # save_async(obs['obs'], os.path.join(self.exp_save_root, f'obs_data_{self.frame_st_id}.pt'))
        if self.isolated_stage_vae and stage is not None:
            images = obs["obs"]
            if not isinstance(images, list) or not images or len(images) % 4:
                raise ValueError("Stage KV commits need four RGB observations per action cell")
            latent_model_input = torch.cat([
                self._encode_obs({"obs": images[i:i + 4]})
                for i in range(0, len(images), 4)
            ], dim=2)
        else:
            latent_model_input = self._encode_obs(obs)
        if self.frame_st_id == 0:
            latent_model_input = torch.cat(
                [self.init_latent, latent_model_input],
                dim=2) if latent_model_input is not None else self.init_latent

        action_model_input = self.preprocess_action(obs['state'])
        self._commit_kv_cache(latent_model_input, action_model_input, stage)
        # float32 exactly represents bfloat16 values and is supported by the
        # websocket numpy codec. This is the actual latent sequence committed
        # to Transformer KV, including init_latent for the first chunk.
        return latent_model_input.detach().cpu().float().numpy()

    def _compute_kv_cache_from_latent(self, obs):
        """Rebuild policy KV directly from a previously committed latent."""
        self.transformer.clear_pred_cache(self.cache_name)
        latent_model_input = torch.as_tensor(
            obs["committed_latent"], device=self.device, dtype=self.dtype)
        action_model_input = self.preprocess_action(obs["state"])
        self._commit_kv_cache(latent_model_input, action_model_input, self._stage_request(obs))

    def _warmup_vae_cache(self, obs):
        """Advance only the streaming VAE state from real RGB observations."""
        if "obs" not in obs:
            raise ValueError("warmup_vae_cache requires obs")
        # The encoded value is intentionally discarded: committed latents are
        # replayed separately to reconstruct Transformer KV.
        self._encode_obs(obs)

    def _reset_vae_at_current_obs(self, obs):
        """Start a fresh VAE temporal segment without modifying policy KV.

        This is a diagnostic recovery operation: the current RGB initializes
        the streaming VAE state, while Transformer KV and ``frame_st_id`` stay
        untouched.  It can isolate VAE-history ghosting, but does not itself
        inject the current visual latent into policy Transformer KV.
        """
        if "obs" not in obs:
            raise ValueError("reset_vae_at_current_obs requires obs")
        frame_st_id = int(self.frame_st_id)
        self._ensure_vae_runtime_state()
        current_latent = self._encode_obs(obs)
        if int(self.frame_st_id) != frame_st_id:
            raise RuntimeError("VAE-only reset unexpectedly changed frame_st_id")
        return {
            "frame_st_id": frame_st_id,
            "current_latent_shape": (
                list(current_latent.shape) if current_latent is not None else None
            ),
            "policy_kv_preserved": True,
            "current_obs_in_policy_kv": False,
        }

    def _commit_kv_cache(self, latent_model_input, action_model_input, stage_id=None):
        action_model_input = action_model_input.to(latent_model_input)
        logger.info(
            f"get KV cache obs: {latent_model_input.shape} {action_model_input.shape}"
        )
        input_dict = self._prepare_latent_input(latent_model_input,
                                                action_model_input,
                                                frame_st_id=self.frame_st_id)

        self._set_stage_input(input_dict['latent_res_lst'], stage_id)
        with (
                torch.no_grad(),
        ):
            self.transformer(self._repeat_input_for_cfg(input_dict['latent_res_lst']),
                             update_cache=2,
                             cache_name=self.cache_name,
                             action_mode=False)

            self.transformer(self._repeat_input_for_cfg(input_dict['action_res_lst']),
                             update_cache=2,
                             cache_name=self.cache_name,
                             action_mode=True)
        torch.cuda.empty_cache()
        self.frame_st_id += latent_model_input.shape[2]

    @staticmethod
    def _export_cache_value(value):
        if value is None:
            return {"kind": "none"}
        if not isinstance(value, torch.Tensor):
            return {"kind": "marker", "value": str(value)}
        tensor = value.detach().contiguous()
        return {
            "kind": "tensor",
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "data": tensor.view(torch.uint8).cpu().numpy(),
        }

    @staticmethod
    def _import_cache_value(payload, device):
        kind = payload["kind"]
        if kind == "none":
            return None
        if kind == "marker":
            return payload["value"]
        if kind != "tensor":
            raise ValueError(f"Unknown VAE cache payload kind: {kind}")
        dtype_map = {
            "torch.bfloat16": torch.bfloat16,
            "torch.float16": torch.float16,
            "torch.float32": torch.float32,
            "torch.float64": torch.float64,
        }
        dtype = dtype_map.get(payload["dtype"])
        if dtype is None:
            raise ValueError(f"Unsupported VAE cache dtype: {payload['dtype']}")
        raw = np.asarray(payload["data"], dtype=np.uint8).reshape(-1).copy()
        tensor = torch.from_numpy(raw).view(dtype).reshape(payload["shape"])
        return tensor.to(device=device)

    def _export_vae_cache(self):
        wrappers = {"main": self.streaming_vae}
        if self.streaming_vae_half is not None:
            wrappers["half"] = self.streaming_vae_half
        return {
            "wrappers": {
                name: [self._export_cache_value(value) for value in wrapper.feat_cache]
                for name, wrapper in wrappers.items()
            }
        }

    def _restore_vae_cache(self, snapshot):
        wrappers = {"main": self.streaming_vae}
        if self.streaming_vae_half is not None:
            wrappers["half"] = self.streaming_vae_half
        if set(snapshot["wrappers"]) != set(wrappers):
            raise ValueError(
                f"VAE cache wrappers mismatch: snapshot={sorted(snapshot['wrappers'])}, "
                f"server={sorted(wrappers)}")
        for name, wrapper in wrappers.items():
            payloads = snapshot["wrappers"][name]
            if len(payloads) != len(wrapper.feat_cache):
                raise ValueError(
                    f"VAE cache entry count mismatch for {name}: "
                    f"snapshot={len(payloads)}, server={len(wrapper.feat_cache)}")
            device = next(wrapper.vae.parameters()).device
            wrapper.feat_cache = [
                self._import_cache_value(payload, device) for payload in payloads
            ]

    def _snapshot_transformer_cache(self, cache_name):
        """Copy only logically occupied attention slots to CPU memory."""
        entries = {}
        for module_name, module in self.transformer.named_modules():
            caches = getattr(module, "attn_caches", None)
            if not isinstance(caches, dict) or cache_name not in caches:
                continue
            cache = caches[cache_name]
            if cache is None:
                continue
            slots = torch.nonzero(cache["mask"], as_tuple=False).flatten()
            entries[module_name] = {
                "slots": slots.cpu(),
                "k": cache["k"][:, slots].detach().cpu().clone(),
                "v": cache["v"][:, slots].detach().cpu().clone(),
                "id": cache["id"][slots].detach().cpu().clone(),
                "is_pred": cache["is_pred"][slots].detach().cpu().clone(),
            }
        return entries

    def _restore_transformer_cache(self, cache_name, entries):
        """Recreate an empty cache and restore a logical CPU snapshot."""
        self._recreate_transformer_cache(cache_name)
        modules = dict(self.transformer.named_modules())
        for module_name, payload in entries.items():
            module = modules.get(module_name)
            caches = getattr(module, "attn_caches", None) if module is not None else None
            if not isinstance(caches, dict) or caches.get(cache_name) is None:
                raise RuntimeError(f"cannot restore transformer cache module {module_name!r}")
            cache = caches[cache_name]
            slots = payload["slots"].to(device=cache["mask"].device, dtype=torch.long)
            cache["mask"][slots] = True
            cache["id"][slots] = payload["id"].to(cache["id"])
            cache["is_pred"][slots] = payload["is_pred"].to(cache["is_pred"])
            cache["k"][:, slots] = payload["k"].to(cache["k"])
            cache["v"][:, slots] = payload["v"].to(cache["v"])

    def _save_policy_state(self, name):
        """Fork complete policy runtime state inside the inference server."""
        name = str(name or "").strip()
        if not name:
            raise ValueError("save_policy_state requires a non-empty state_name")
        cache_name = self.cache_name
        snapshot = {
            "cache_name": cache_name,
            "transformer": self._snapshot_transformer_cache(cache_name),
            "vae": self._export_vae_cache(),
            "frame_st_id": int(self.frame_st_id),
            "init_latent": (None if self.init_latent is None else
                            self.init_latent.detach().cpu().clone()),
            "current_prompt": self.current_prompt,
            "prompt_embeds": (None if self.prompt_embeds is None else
                              self.prompt_embeds.detach().cpu().clone()),
            "negative_prompt_embeds": (
                None if self.negative_prompt_embeds is None else
                self.negative_prompt_embeds.detach().cpu().clone()),
            "use_cfg": bool(self.use_cfg),
            "cpu_rng": torch.get_rng_state().cpu().clone(),
            "cuda_rng": torch.cuda.get_rng_state(self.device).cpu().clone(),
        }
        self._policy_state_snapshots[name] = snapshot
        logical_bytes = 0
        for payload in snapshot["transformer"].values():
            logical_bytes += payload["k"].numel() * payload["k"].element_size()
            logical_bytes += payload["v"].numel() * payload["v"].element_size()
        return {"state_name": name, "frame_st_id": snapshot["frame_st_id"],
                "current_prompt": snapshot["current_prompt"],
                "transformer_kv_bytes": int(logical_bytes), "saved": True}

    def _restore_policy_state(self, name, consume=False):
        """Restore a state fork without replaying observations over websocket."""
        name = str(name or "").strip()
        if name not in self._policy_state_snapshots:
            raise KeyError(f"unknown policy state snapshot {name!r}")
        snapshot = self._policy_state_snapshots[name]
        self.cache_name = snapshot["cache_name"]
        self.use_cfg = snapshot["use_cfg"]
        self.frame_st_id = snapshot["frame_st_id"]
        self.current_prompt = snapshot["current_prompt"]
        self.init_latent = (None if snapshot["init_latent"] is None else
                            snapshot["init_latent"].to(self.device, dtype=self.dtype))
        self.prompt_embeds = (None if snapshot["prompt_embeds"] is None else
                              snapshot["prompt_embeds"].to(self.device))
        self.negative_prompt_embeds = (
            None if snapshot["negative_prompt_embeds"] is None else
            snapshot["negative_prompt_embeds"].to(self.device))
        self._ensure_vae_runtime_state()
        self._restore_vae_cache(snapshot["vae"])
        self._restore_transformer_cache(self.cache_name, snapshot["transformer"])
        torch.set_rng_state(snapshot["cpu_rng"])
        torch.cuda.set_rng_state(snapshot["cuda_rng"], self.device)
        if consume:
            del self._policy_state_snapshots[name]
        torch.cuda.empty_cache()
        return {"state_name": name, "frame_st_id": int(self.frame_st_id),
                "current_prompt": self.current_prompt,
                "policy_kv_restored": True, "vae_cache_restored": True,
                "consumed": bool(consume)}

    def _clear_rejected_policy_candidate_state(self):
        self.transformer.clear_pred_cache(self.cache_name)
        if self.frame_st_id == 0:
            self.init_latent = None
            self.streaming_vae.clear_cache()
            if self.env_type == 'robotwin_tshape':
                self.streaming_vae_half.clear_cache()
        torch.cuda.empty_cache()

    @staticmethod
    def _debug_tensor_summary(value):
        """Return a compact, deterministic description of a tensor.

        This deliberately hashes only tensors that are logically present in a
        cache.  Empty KV slots contain uninitialised memory and must never be
        used for an equality check.
        """
        value = value.detach().contiguous()
        raw = value.view(torch.uint8).cpu().numpy().tobytes()
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    def _debug_cache_summary(self):
        """Summarise the *logical* policy/VAE state without exporting it.

        Kept as a debug RPC so recovery experiments can test whether a reset
        plus trusted-history replay really reconstructs the server state.
        """
        vae_entries, vae_bytes = [], 0
        vae_wrappers = [("main", self.streaming_vae)]
        if self.streaming_vae_half is not None:
            vae_wrappers.append(("half", self.streaming_vae_half))
        for wrapper_name, wrapper in vae_wrappers:
            for idx, value in enumerate(wrapper.feat_cache):
                if isinstance(value, torch.Tensor):
                    item = self._debug_tensor_summary(value)
                    item.update({"wrapper": wrapper_name, "index": idx})
                    vae_entries.append(item)
                    vae_bytes += item["bytes"]
                elif value is not None:
                    vae_entries.append({"wrapper": wrapper_name, "index": idx, "marker": str(value)})

        transformer_entries, transformer_logical_bytes, transformer_allocated_bytes = [], 0, 0
        for name, module in self.transformer.named_modules():
            caches = getattr(module, "attn_caches", None)
            if not isinstance(caches, dict) or self.cache_name not in caches:
                continue
            cache = caches[self.cache_name]
            if cache is None:
                continue
            mask = cache["mask"]
            # K/V in masked-out slots are uninitialised and irrelevant.
            logical = {
                "mask": self._debug_tensor_summary(mask),
                "id": self._debug_tensor_summary(cache["id"][mask]),
                "is_pred": self._debug_tensor_summary(cache["is_pred"][mask]),
                "k": self._debug_tensor_summary(cache["k"][:, mask]),
                "v": self._debug_tensor_summary(cache["v"][:, mask]),
            }
            nbytes = sum(item["bytes"] for item in logical.values())
            allocated_bytes = sum(
                int(value.numel() * value.element_size())
                for value in cache.values() if isinstance(value, torch.Tensor)
            )
            transformer_entries.append({
                "module": name,
                "used_slots": int(mask.sum().item()),
                # logical_bytes is the amount represented by valid slots;
                # allocated_bytes is the actual GPU allocation for this
                # preallocated attention cache.
                "logical_bytes": nbytes,
                "allocated_bytes": allocated_bytes,
                "state": logical,
            })
            transformer_logical_bytes += nbytes
            transformer_allocated_bytes += allocated_bytes

        return {
            "frame_st_id": int(self.frame_st_id),
            "cache_name": self.cache_name,
            # VAE cache tensors are dynamically retained boundary features;
            # their active and allocated size are the same here.
            "vae": {
                "active_bytes": vae_bytes,
                "allocated_bytes": vae_bytes,
                "entries": vae_entries,
            },
            "transformer": {
                "logical_bytes": transformer_logical_bytes,
                "allocated_bytes": transformer_allocated_bytes,
                "entries": transformer_entries,
            },
        }

    def _debug_rng_state(self):
        return {
            "cpu": torch.get_rng_state().cpu().numpy(),
            "cuda": torch.cuda.get_rng_state(self.device).cpu().numpy(),
        }

    def _debug_set_rng_state(self, state):
        torch.set_rng_state(torch.as_tensor(state["cpu"], dtype=torch.uint8))
        torch.cuda.set_rng_state(
            torch.as_tensor(state["cuda"], dtype=torch.uint8), self.device)

    @staticmethod
    def _action_component_parameter_names(component):
        components = {
            # The action output projection is the smallest and most direct
            # test of whether bad control is caused by the final readout.
            "action_proj_out": ("action_proj_out.weight", "action_proj_out.bias"),
            # norm_out is parameter-free, but this table controls the final
            # action-mode modulation before norm_out and action_proj_out.
            "action_output_stack": (
                "action_proj_out.weight", "action_proj_out.bias",
                "scale_shift_table",
            ),
            "action_embedder": (
                "action_embedder.weight", "action_embedder.bias",
            ),
        }
        if component not in components:
            raise ValueError(
                f"Unknown action component {component!r}; choose from "
                f"{sorted(components)}"
            )
        return components[component]

    def _export_action_component(self, component):
        names = self._action_component_parameter_names(component)
        parameters = dict(self.transformer.named_parameters())
        missing = [name for name in names if name not in parameters]
        if missing:
            raise RuntimeError(f"Transformer lacks action component parameters {missing}")
        return {
            "component": component,
            "state": {
                # FSDP2 exposes parameters as DTensor subclasses.  Calling
                # .numpy() directly on one is unsupported; first materialize
                # the full logical tensor collectively on every rank.
                name: (
                    _materialize_dtensor(parameters[name])
                    if isinstance(parameters[name], DTensor)
                    else parameters[name].detach().cpu()
                ).float().contiguous().numpy().copy()
                for name in names
            },
        }

    def _apply_temporary_action_component(self, component, state):
        """Install a foreign small action component and return local backup."""
        names = self._action_component_parameter_names(component)
        if not isinstance(state, dict) or set(state) != set(names):
            received = sorted(state) if isinstance(state, dict) else type(state).__name__
            raise ValueError(
                f"Action component {component!r} requires state keys {list(names)}, "
                f"got {received}"
            )
        parameters = dict(self.transformer.named_parameters())
        backup = {}
        with torch.no_grad():
            for name in names:
                parameter = parameters[name]
                incoming = torch.as_tensor(
                    state[name], device=parameter.device, dtype=parameter.dtype
                )
                if tuple(incoming.shape) != tuple(parameter.shape):
                    raise ValueError(
                        f"Action component {component!r} parameter {name} shape "
                        f"mismatch: expected {tuple(parameter.shape)}, got "
                        f"{tuple(incoming.shape)}"
                    )
                backup[name] = parameter.detach().clone()
                # The exported state is a full logical tensor.  Re-shard it
                # using precisely the existing parameter layout before the
                # in-place copy, so every FSDP rank receives its local shard.
                if isinstance(parameter, DTensor):
                    incoming = distribute_tensor(
                        incoming, parameter.device_mesh, parameter.placements
                    )
                parameter.copy_(incoming)
        return backup

    def _restore_temporary_action_component(self, backup):
        parameters = dict(self.transformer.named_parameters())
        with torch.no_grad():
            for name, value in backup.items():
                parameters[name].copy_(value)

    def _action_block_parameter_names(self, block_indices):
        """Return every parameter belonging to selected transformer blocks."""
        if not isinstance(block_indices, (list, tuple)) or not block_indices:
            raise ValueError("block_indices must be a non-empty list of integers")
        indices = tuple(sorted(set(int(index) for index in block_indices)))
        num_blocks = len(self.transformer.blocks)
        if any(index < 0 or index >= num_blocks for index in indices):
            raise ValueError(
                f"block_indices must be in [0, {num_blocks - 1}], got {indices}"
            )
        prefixes = tuple(f"blocks.{index}." for index in indices)
        names = tuple(
            name for name, _ in self.transformer.named_parameters()
            if name.startswith(prefixes)
        )
        if not names:
            raise RuntimeError(f"No parameters found for transformer blocks {indices}")
        return indices, names

    def _export_action_blocks_to_file(self, block_indices, output_path):
        """Collectively materialize good blocks into a shared local file.

        Sending block weights through the websocket is impractical under FSDP;
        every distributed rank participates in the materialization, while rank
        zero writes the one shared file consumed by the bad-model server.
        """
        indices, names = self._action_block_parameter_names(block_indices)
        path = Path(output_path).expanduser().resolve()
        parameters = dict(self.transformer.named_parameters())
        state = {
            name: (
                _materialize_dtensor(parameters[name])
                if isinstance(parameters[name], DTensor)
                else parameters[name].detach().cpu()
            ).float().contiguous()
            for name in names
        }
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        if rank == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"block_indices": indices, "state": state}, path)
        return {
            "block_indices": list(indices),
            "parameter_count": len(names),
            "path": str(path),
            "written": rank == 0,
        }

    def _apply_temporary_action_blocks_from_file(self, block_indices, state_path):
        indices, names = self._action_block_parameter_names(block_indices)
        path = Path(state_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Action-block swap file does not exist: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        saved_indices = tuple(payload.get("block_indices", ()))
        if not set(indices).issubset(saved_indices):
            raise ValueError(
                f"Block swap file contains {saved_indices}, requested {indices}"
            )
        state = payload.get("state")
        if not isinstance(state, dict) or not set(names).issubset(state):
            raise ValueError("Block swap file parameter names do not match requested blocks")
        parameters = dict(self.transformer.named_parameters())
        backup = {}
        with torch.no_grad():
            for name in names:
                parameter = parameters[name]
                incoming = torch.as_tensor(
                    state[name], device=parameter.device, dtype=parameter.dtype
                )
                if tuple(incoming.shape) != tuple(parameter.shape):
                    raise ValueError(
                        f"Block parameter {name} shape mismatch: expected "
                        f"{tuple(parameter.shape)}, got {tuple(incoming.shape)}"
                    )
                backup[name] = parameter.detach().clone()
                if isinstance(parameter, DTensor):
                    incoming = distribute_tensor(
                        incoming, parameter.device_mesh, parameter.placements
                    )
                parameter.copy_(incoming)
        return backup

    @torch.no_grad()
    def infer(self, obs):
        reset = obs.get('reset', False)
        prompt = obs.get('prompt', None)
        compute_kv_cache = obs.get('compute_kv_cache', False)
        clear_pred_cache = obs.get('clear_pred_cache', False)
        idm = obs.get('idm', False)
        action_from_latent = obs.get('action_from_latent', False)
        decode_latent = obs.get('decode_latent', False)
        visual_attn = self._normalize_visual_attn_request(
            obs.get('visual_attn', False)
        )
        sampling_seed = obs.get('sampling_seed', None)
        video_sampling_seed = obs.get('video_sampling_seed', None)
        action_sampling_seed = obs.get('action_sampling_seed', None)
        action_condition = obs.get('action_condition', None)
        video_guidance_scale = obs.get('video_guidance_scale', None)
        action_guidance_scale = obs.get('action_guidance_scale', None)
        traceflow_negative_actions = obs.get('traceflow_negative_actions', None)
        traceflow_negative_group_sizes = obs.get(
            'traceflow_negative_group_sizes', None
        )
        traceflow_repulsion_strength = obs.get('traceflow_repulsion_strength', 0.0)
        traceflow_sigma = obs.get('traceflow_sigma', 1.0)
        traceflow_cap_ratio = obs.get('traceflow_cap_ratio', 0.2)
        traceflow_active_fraction = obs.get('traceflow_active_fraction', 0.5)
        traceflow_temporal_smoothing_kernel = obs.get(
            'traceflow_temporal_smoothing_kernel', 1
        )
        traceflow_prefix_action_count = obs.get(
            'traceflow_prefix_action_count', 0
        )
        traceflow_action_channel_weights = obs.get(
            'traceflow_action_channel_weights'
        )
        reload_transformer = obs.get('reload_transformer', False)
        print(f"infer receive obs with reset:{reset}, prompt:{prompt}, compute_kv_cache:{compute_kv_cache}, clear_pred_cache:{clear_pred_cache}, idm:{idm}, action_from_latent:{action_from_latent}, decode_latent:{decode_latent}, visual_attn:{visual_attn}")

        if obs.get("debug_cache_summary", False):
            return self._debug_cache_summary()
        elif obs.get("export_action_blocks_to_path", None) is not None:
            return self._export_action_blocks_to_file(
                obs.get("action_block_indices"),
                obs["export_action_blocks_to_path"],
            )
        elif obs.get("export_action_component", None) is not None:
            return self._export_action_component(obs["export_action_component"])
        elif obs.get("save_policy_state", False):
            return self._save_policy_state(obs.get("state_name"))
        elif obs.get("restore_policy_state", False):
            return self._restore_policy_state(
                obs.get("state_name"), consume=bool(obs.get("consume", False)))
        elif obs.get("update_prompt_preserve_cache", False):
            return self._update_prompt_preserve_cache(prompt)
        elif obs.get("warmup_vae_cache", False):
            self._warmup_vae_cache(obs)
            return dict()
        elif obs.get("reset_vae_at_current_obs", False):
            return self._reset_vae_at_current_obs(obs)
        elif obs.get("export_vae_cache", False):
            return self._export_vae_cache()
        elif obs.get("restore_vae_cache", None) is not None:
            self._restore_vae_cache(obs["restore_vae_cache"])
            return dict()
        elif obs.get("debug_rng_state", False):
            return self._debug_rng_state()
        elif obs.get("debug_set_rng_state", None) is not None:
            self._debug_set_rng_state(obs["debug_set_rng_state"])
            return dict()
        elif reload_transformer:
            return self._reload_transformer(obs["checkpoint_path"])
        elif reset:
            logger.info(f"******************* Reset server ******************")
            self._reset(prompt=prompt)
            return dict()
        elif clear_pred_cache:
            logger.info(f"################# Clear Policy Pred Cache #################")
            self._clear_rejected_policy_candidate_state()
            return dict()
        elif compute_kv_cache:
            logger.info(
                f"################# Compute KV Cache #################")
            self._ensure_policy_prompt_embeds(prompt)
            committed_latent = self._compute_kv_cache(obs)
            if obs.get("return_committed_latent", False):
                return {"committed_latent": committed_latent}
            return dict()
        elif obs.get("compute_kv_cache_from_latent", False):
            logger.info(
                f"################# Compute KV Cache From Latent #################")
            self._ensure_policy_prompt_embeds(prompt)
            self._compute_kv_cache_from_latent(obs)
            return dict()
        elif action_from_latent:
            logger.info("################# Action From Latent Diagnostic #################")
            return self._run_action_from_latent_diagnostic(obs, visual_attn)
        elif idm:
            logger.info(
                f"################# Infer One Chunk with IDM #################")
            return self._run_idm_inference(obs)

        else:
            logger.info(f"################# Infer One Chunk #################")
            self._ensure_policy_prompt_embeds(prompt)
            self._start_stage(obs, self._stage_request(obs))
            return_hidden_features = obs.get('return_hidden_features', False) or obs.get('collect_hidden_features', False)
            try:
                action, latents, decoded_video, hidden_states = self._infer(
                    obs,
                    frame_st_id=self.frame_st_id,
                    decode_latent=decode_latent,
                    return_hidden_features=return_hidden_features,
                    visual_attn=visual_attn,
                    action_condition=action_condition,
                    sampling_seed=sampling_seed,
                    video_sampling_seed=video_sampling_seed,
                    action_sampling_seed=action_sampling_seed,
                    video_guidance_scale=video_guidance_scale,
                    action_guidance_scale=action_guidance_scale,
                    traceflow_negative_actions=traceflow_negative_actions,
                    traceflow_negative_group_sizes=(
                        traceflow_negative_group_sizes
                    ),
                    traceflow_repulsion_strength=traceflow_repulsion_strength,
                    traceflow_sigma=traceflow_sigma,
                    traceflow_cap_ratio=traceflow_cap_ratio,
                    traceflow_active_fraction=traceflow_active_fraction,
                    traceflow_temporal_smoothing_kernel=(
                        traceflow_temporal_smoothing_kernel
                    ),
                    traceflow_prefix_action_count=(
                        traceflow_prefix_action_count
                    ),
                    traceflow_action_channel_weights=(
                        traceflow_action_channel_weights
                    ),
                )
            except Exception:
                self._clear_rejected_policy_candidate_state()
                raise
            response = dict(action=action,latent=latents,video=decoded_video)
            if sampling_seed is not None:
                response["sampling_seed"] = int(sampling_seed)
            response["video_sampling_seed"] = (
                int(video_sampling_seed) if video_sampling_seed is not None
                else (int(sampling_seed) if sampling_seed is not None else None)
            )
            response["action_sampling_seed"] = (
                int(action_sampling_seed) if action_sampling_seed is not None
                else (int(sampling_seed) if sampling_seed is not None else None)
            )
            response["video_guidance_scale"] = float(
                self.job_config.guidance_scale
                if video_guidance_scale is None else video_guidance_scale
            )
            response["action_guidance_scale"] = float(
                self.job_config.action_guidance_scale
                if action_guidance_scale is None else action_guidance_scale
            )
            response["traceflow"] = getattr(
                self, "_last_traceflow_stats", {"enabled": False}
            )
            if return_hidden_features:
                response["hidden_states"] = hidden_states
            if visual_attn is not None:
                response["visual_attn"] = self._last_visual_attn_result
            return response

    def decode_one_video(self, latents, output_type):
        latents = latents.to(self.vae.dtype)
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
            latents.device, latents.dtype
        )
        latents = latents / latents_std + latents_mean
        video = self.vae.decode(latents, return_dict=False)[0]
        video = self.video_processor.postprocess_video(video, output_type=output_type)
        return video
    
    def load_init_obs(self):
        imf_dict = {v: np.array(Image.open(os.path.join(self.job_config.input_img_path, f"{v}.png")).convert("RGB")) for v in self.job_config.obs_cam_keys}
        init_obs = {}
        init_obs['obs'] = [imf_dict]
        return init_obs

    def _sorted_image_files(self, image_dir):
        valid_exts = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
        image_files = [
            f for f in os.listdir(image_dir)
            if os.path.splitext(f)[1].lower() in valid_exts
        ]

        def frame_key(filename):
            stem = os.path.splitext(filename)[0]
            numbers = re.findall(r'\d+', stem)
            frame_id = int(numbers[-1]) if numbers else -1
            return frame_id, stem

        return sorted(image_files, key=frame_key)

    def load_idm_obs(self):
        root_dir = self.job_config.input_img_path
        cam_keys = self.job_config.obs_cam_keys
        cam_img_map = {}
        num_frames = None

        for cam in cam_keys:
            cam_dir = os.path.join(root_dir, cam)
            if os.path.isdir(cam_dir):
                img_files = self._sorted_image_files(cam_dir)
                img_paths = [os.path.join(cam_dir, f) for f in img_files]
            else:
                img_path = os.path.join(root_dir, f"{cam}.png")
                if not os.path.exists(img_path):
                    raise FileNotFoundError(
                        f"Cannot find IDM obs images for camera {cam}: "
                        f"expected directory {cam_dir} or file {img_path}")
                img_paths = [img_path]

            if len(img_paths) == 0:
                raise ValueError(f"No IDM obs images found for camera {cam}.")
            if num_frames is None:
                num_frames = len(img_paths)
            elif len(img_paths) != num_frames:
                raise ValueError(
                    f"Camera {cam} has {len(img_paths)} frames, expected {num_frames}.")
            cam_img_map[cam] = img_paths

        frame_list = []
        for frame_idx in range(num_frames):
            frame_dict = {}
            for cam in cam_keys:
                frame_dict[cam] = np.array(
                    Image.open(cam_img_map[cam][frame_idx]).convert("RGB"))
            frame_list.append(frame_dict)

        return dict(obs=frame_list)
    
    @torch.no_grad()
    def generate(self):
        self._reset(self.job_config.prompt)
        init_obs = self.load_init_obs()
        pred_latent_lst = []
        pred_action_lst = []
        for chunk_id in range(self.job_config.num_chunks_to_infer):
            actions, latents, _, _ = self._infer(init_obs, frame_st_id=(chunk_id * self.job_config.frame_chunk_size))
            actions = torch.from_numpy(actions)
            pred_latent_lst.append(latents)
            pred_action_lst.append(actions)
        pred_latent = torch.cat(pred_latent_lst, dim=2)
        pred_action = torch.cat(pred_action_lst, dim=1).flatten(1)
        self.transformer.clear_cache(self.cache_name)
        self.streaming_vae.clear_cache()
        if self.streaming_vae_half:
            self.streaming_vae_half.clear_cache()
        del self.transformer
        del self.streaming_vae_half
        del self.text_encoder
        torch.cuda.empty_cache()
        
        # Move VAE to GPU for decoding
        if self.enable_offload:
            self.vae = self.vae.to(self.device).to(self.dtype)
        
        decoded_video = self.decode_one_video(pred_latent, 'np')[0]
        export_to_video(decoded_video, os.path.join(self.save_root, "demo.mp4"), fps=10)

    @torch.no_grad()
    def generate_idm(self):
        self._reset(prompt="")
        init_obs = self.load_idm_obs()
        frames = init_obs['obs']
        frame_chunk_size = self.job_config.frame_chunk_size
        vae_temporal_stride = getattr(self.job_config, 'vae_temporal_stride',
                                      frame_chunk_size)
        obs_frames_per_chunk = 1 + (frame_chunk_size - 1) * vae_temporal_stride
        obs_frame_stride = frame_chunk_size * vae_temporal_stride
        pred_latent_lst = []
        pred_action_lst = []

        for chunk_id, obs_frame_st_id in enumerate(
                range(0, len(frames), obs_frame_stride)):
            chunk_frames = frames[obs_frame_st_id:obs_frame_st_id + obs_frames_per_chunk]
            if len(chunk_frames) < 1:
                break
            frame_st_id = chunk_id * frame_chunk_size
            actions, latents = self._infer_inverse_dynamics(
                dict(obs=chunk_frames),
                frame_st_id=frame_st_id)
            pred_latent_lst.append(latents)
            pred_action_lst.append(torch.from_numpy(actions))

        if not pred_action_lst:
            raise ValueError(
                f"IDM requires at least {frame_chunk_size} obs frames, "
                f"got {len(frames)}.")

        pred_latent = torch.cat(pred_latent_lst, dim=2)
        pred_action = torch.cat(pred_action_lst, dim=1)
        flat_actions = rearrange(pred_action, 'c f n -> (f n) c').numpy()
        np.savetxt(os.path.join(self.save_root, "idm_actions_output.txt"),
                   flat_actions,
                   fmt="%.6f")

        self.transformer.clear_cache(self.cache_name)
        self.streaming_vae.clear_cache()
        if self.streaming_vae_half:
            self.streaming_vae_half.clear_cache()
        del self.transformer
        del self.streaming_vae_half
        del self.text_encoder
        torch.cuda.empty_cache()

        if self.enable_offload:
            self.vae = self.vae.to(self.device).to(self.dtype)

        decoded_video = self.decode_one_video(pred_latent, 'np')[0]
        export_to_video(decoded_video, os.path.join(self.save_root, "idm_obs_reconstruct.mp4"), fps=10)

    @torch.no_grad()
    def generate_validate_idm(self):
        init_obs = self.load_init_obs()
        self.validate_infer_vs_inverse_dynamics(
            init_obs,
            prompt=self.job_config.prompt or "",
        )

        self.transformer.clear_cache(self.cache_name)
        self.streaming_vae.clear_cache()
        if self.streaming_vae_half:
            self.streaming_vae_half.clear_cache()
        del self.transformer
        del self.streaming_vae_half
        del self.text_encoder
        torch.cuda.empty_cache()

def run(args):    
    config = VA_CONFIGS[args.config_name]
    config.enable_request_cfg = bool(args.enable_request_cfg)
    config.lora_adapter = args.lora_adapter
    config.transformer_path = args.transformer_path
    config.enable_stage_condition = args.enable_stage_condition
    if args.model_root:
        config.wan22_pretrained_model_name_or_path = args.model_root
    port = config.port if args.port is None else args.port
    if args.save_root is not None:
        config.save_root = args.save_root
    rank = int(os.getenv("RANK", 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    init_distributed(world_size, local_rank, rank)
    config.rank = rank
    config.local_rank = local_rank
    config.world_size = world_size
    model = VA_Server(config)
    if config.infer_mode == 'i2va':
        logger.info(f"******************************USE I2AV mode******************************")
        model.generate()
    elif config.infer_mode == 'idm':
        logger.info(f"******************************USE IDM mode******************************")
        model.generate_idm()
    elif config.infer_mode == 'v_idm':
        logger.info(f"******************************USE Validate IDM mode******************************")
        model.generate_validate_idm()
    elif config.infer_mode == 'server':
        logger.info(f"******************************USE Server mode******************************")
        run_async_server_mode(model, local_rank, config.host, port)
    else:
        raise ValueError(f"Unknown infer mode: {config.infer_mode}")

def main():
    """
    TODO
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config-name",
        type=str,
        required=False,
        default='robotwin',
        help="config name.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help='(start) port'
    )
    parser.add_argument(
        "--save_root",
        type=str,
        default=None,
        help='save root'
    )
    parser.add_argument(
        "--lora-adapter",
        type=str,
        default=None,
        help="Directory containing adapter_config.json and adapter_model.safetensors.",
    )
    parser.add_argument(
        "--enable-request-cfg",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Allocate two-branch CFG caches and negative prompt embeddings so "
            "individual inference requests can select guidance_scale > 1."
        ),
    )
    parser.add_argument("--enable-stage-condition", action=argparse.BooleanOptionalAction,
                        default=None, help="Defaults to the LoRA adapter's stage_condition metadata")
    parser.add_argument("--model-root", help="Model directory containing VAE, tokenizer and UMT5")
    parser.add_argument("--transformer-path", help="Override the transformer weights directory")
    args = parser.parse_args()
    run(args)
    logger.info("Finish all process!!!!!!!!!!!!")


if __name__ == "__main__":
    init_logger()
    main()
