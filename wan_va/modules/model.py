# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import math
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.attention import FeedForward
from diffusers.models.embeddings import (
    PixArtAlphaTextProjection,
    TimestepEmbedding,
    Timesteps,
)
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import FP32LayerNorm
from einops import rearrange
from typing import Callable, ClassVar
from torch.nn.attention.flex_attention import (
    _mask_mod_signature,
    BlockMask,
    create_block_mask,
    flex_attention,
    and_masks,
    or_masks
)
from functools import partial

try:
    from flash_attn_interface import flash_attn_func
except:
    from flash_attn import flash_attn_func

__all__ = ['WanTransformer3DModel']


def custom_sdpa(q, k, v):
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                         v.transpose(1, 2))
    return out.transpose(1, 2)

class FlexAttnFunc(nn.Module):
    flex_attn: ClassVar[Callable] = torch.compile(
        flex_attention, dynamic=True, 
    )
    compiled_create_block_mask: ClassVar[Callable] = torch.compile(create_block_mask)
    attention_mask: ClassVar[BlockMask] = None
    cross_attention_mask: ClassVar[BlockMask] = None

    def __init__(
        self, 
        is_cross=False,
    ) -> None:
        super().__init__()
        self.is_cross = is_cross
    
    def forward(
        self, 
        query: torch.Tensor, 
        key: torch.Tensor, 
        value: torch.Tensor,
        dtype=torch.bfloat16,
    ) -> torch.Tensor:
        q_varlen = rearrange(query[0], "s n d -> 1 n s d")
        k_varlen = rearrange(key[0], "s n d -> 1 n s d")
        v_varlen = rearrange(value[0], "s n d -> 1 n s d")

        half_dtypes = (torch.float16, torch.bfloat16)
        assert dtype in half_dtypes
        def half(x):
            return x if x.dtype in half_dtypes else x.to(dtype)
        
        q_varlen = half(q_varlen)
        k_varlen = half(k_varlen)
        v_varlen = half(v_varlen)
        q_varlen = q_varlen.to(v_varlen.dtype)
        k_varlen = k_varlen.to(v_varlen.dtype)

        block_mask = FlexAttnFunc.cross_attention_mask if self.is_cross else FlexAttnFunc.attention_mask

        x_out = FlexAttnFunc.flex_attn(q_varlen, k_varlen, v_varlen, block_mask=block_mask, kernel_options = {
                                                    "BLOCK_M": 64,
                                                    "BLOCK_N": 64,
                                                    "BLOCK_M1": 32,
                                                    "BLOCK_N1": 64,
                                                    "BLOCK_M2": 64,
                                                    "BLOCK_N2": 32,
                                                })

        x_out = rearrange(x_out, "b n s d -> b s n d")
        return x_out

    @staticmethod
    @torch.no_grad()
    def init_mask(
        latent_shape, 
        action_shape, 
        padded_length, 
        chunk_size,
        window_size,
        patch_size,
        device,
        context_frames=None,
        video_context_frames=None,
        action_context_steps=None,
        stage_ids=None,
        action_valid_steps=None,
    ):
        torch._inductor.config.realize_opcount_threshold = 100
        B, _, L_F, L_H, L_W = latent_shape
        _, _, A_F, A_H, A_W = action_shape

        latent_seq_id = torch.arange(B)[:, None, None, None].\
            expand(-1, L_F // patch_size[0], L_H // patch_size[1], L_W // patch_size[2]).flatten()
        action_seq_id = torch.arange(B)[:, None, None, None].expand(-1, A_F, A_H, A_W).flatten()
        seq_ids = torch.cat([latent_seq_id] * 2 + [action_seq_id] * 2)

        latent_frame_id = torch.arange(L_F)[None, :, None, None].expand(B, -1, L_H // patch_size[1], L_W // patch_size[2])[None].flatten()
        action_frame_id = torch.arange(A_F)[None, :, None, None].expand(B, -1, A_H, A_W)[None].flatten()
        if context_frames is None:
            frame_ids = torch.cat([latent_frame_id // chunk_size * 2] * 2 + [action_frame_id // chunk_size * 2 + 1] * 2)
            context_tokens = None
            observed_tokens = action_positions = None
        else:
            # Observed cells are committed individually. Prediction chunks stop
            # before each observed cell and restart immediately after it.
            if patch_size[0] != 1 or L_F != A_F:
                raise ValueError("Recovery context requires aligned video/action frames and temporal patch size 1")
            context_frames = context_frames.to(device=device, dtype=torch.bool)
            if tuple(context_frames.shape) != (B, L_F):
                raise ValueError("Recovery context_frames must have shape [batch, frames]")
            if video_context_frames is None:
                video_context_frames = context_frames
            if action_context_steps is None:
                action_context_steps = context_frames[:, :, None].expand(B, A_F, A_H)
            action_context_steps = action_context_steps.to(device=device, dtype=torch.bool)
            video_ids, action_ids = FlexAttnFunc._recovery_block_ids(
                context_frames, action_context_steps, chunk_size, stage_ids
            )
            video_blocks = video_ids[:, :, None, None].expand(
                B, L_F, L_H // patch_size[1], L_W // patch_size[2]).flatten()
            action_blocks = action_ids[:, :, :, None].expand(B, A_F, A_H, A_W).flatten()
            frame_ids = torch.cat([video_blocks * 2] * 2 + [action_blocks * 2 + 1] * 2)
            video_context_frames = video_context_frames.to(device=device, dtype=torch.bool)
            action_context_steps = action_context_steps.to(device=device, dtype=torch.bool)
            video_context = video_context_frames[:, :, None, None].expand(
                B, L_F, L_H // patch_size[1], L_W // patch_size[2]).flatten()
            action_context = action_context_steps[:, :, :, None].expand(B, A_F, A_H, A_W).flatten()
            context_tokens = torch.cat([
                video_context, torch.zeros_like(video_context),
                action_context, torch.zeros_like(action_context),
            ])
            context_tokens = F.pad(context_tokens, (0, padded_length), value=False)
            observed_tokens = torch.cat([
                torch.zeros_like(video_context), video_context,
                torch.zeros_like(action_context), action_context,
            ])
            observed_tokens = F.pad(observed_tokens, (0, padded_length), value=False)
            positions = torch.arange(A_F * A_H * A_W, device=device).repeat(B)
            action_positions = torch.cat([
                torch.full_like(video_blocks, -1), torch.full_like(video_blocks, -1),
                positions, positions,
            ])
            action_positions = F.pad(action_positions, (0, padded_length), value=-1)

        noise_ids = torch.cat(
            [
                torch.zeros_like(latent_frame_id),
                torch.ones_like(latent_frame_id),
                torch.zeros_like(action_frame_id),
                torch.ones_like(action_frame_id),
            ]
        )

        seq_ids = seq_ids.to(device)
        if action_valid_steps is not None:
            valid = action_valid_steps[:, :, :, None].expand(B, A_F, A_H, A_W).flatten().to(device)
            token_valid = torch.cat([torch.ones_like(latent_seq_id, dtype=torch.bool, device=device)] * 2
                                    + [valid] * 2)
            seq_ids = seq_ids.masked_fill(~token_valid, -1)
        seq_ids = F.pad(seq_ids, (0, padded_length), value=-1)
        frame_ids = F.pad(frame_ids, (0, padded_length), value=-1)
        noise_ids = F.pad(noise_ids, (0, padded_length), value=-1)

        mask_mod = FlexAttnFunc._get_mask_mod(seq_ids.long().to(device), frame_ids.long().to(device), noise_ids.long().to(device), window_size, context_tokens, observed_tokens, action_positions)
        block_mask = FlexAttnFunc.compiled_create_block_mask(
                mask_mod, 1, 1, len(seq_ids), len(seq_ids), device=device, _compile=True
            )
        FlexAttnFunc.attention_mask = block_mask

        text_seq_ids = torch.arange(B)[:, None].expand(-1, 512).flatten()
        mask_mod_cross = FlexAttnFunc._get_cross_mask_mod(seq_ids.long().to(device), text_seq_ids.long().to(device))
        block_mask_cross = FlexAttnFunc.compiled_create_block_mask(
                mask_mod_cross, 1, 1, len(seq_ids), len(text_seq_ids), device=device, _compile=True
            )
        FlexAttnFunc.cross_attention_mask = block_mask_cross
    
    @staticmethod
    def _recovery_block_ids(context_frames, action_context_steps, chunk_size, stage_ids=None):
        """Split action blocks at every observed/predicted transition.

        Tensor cells keep their original action-step layout. Attention block
        IDs can split a cell, so no recovery steps need to be dropped or padded.
        """
        batch_size, frames, steps = action_context_steps.shape
        device = action_context_steps.device
        video_ids = torch.empty((batch_size, frames), dtype=torch.long, device=device)
        action_ids = torch.empty_like(action_context_steps, dtype=torch.long)
        block = torch.zeros(batch_size, dtype=torch.long, device=device)
        length = torch.zeros_like(block)
        previous_observed = action_context_steps[:, 0, 0]
        previous_context = torch.zeros(batch_size, dtype=torch.bool, device=device)
        if stage_ids is not None:
            if stage_ids.shape != (batch_size, frames):
                raise ValueError("stage_ids must have shape [batch, latent frames]")
            stage_ids = stage_ids.to(device=device)
        for frame in range(frames):
            for step in range(steps):
                observed = action_context_steps[:, frame, step]
                new_block = (length >= chunk_size * steps) | (observed != previous_observed)
                if step == 0:
                    # Isolate cells containing observations, including a mixed
                    # failure/recovery cell, from their neighboring cells.
                    new_block = new_block | context_frames[:, frame] | previous_context
                    if stage_ids is not None and frame:
                        new_block = new_block | (stage_ids[:, frame] != stage_ids[:, frame - 1])
                if frame or step:
                    block = block + new_block.long()
                length = torch.where(new_block, torch.zeros_like(length), length) + 1
                action_ids[:, frame, step] = block
                previous_observed = observed
            # The visual endpoint follows the actions represented by this cell.
            video_ids[:, frame] = block
            previous_context = context_frames[:, frame]
        return video_ids, action_ids

    @staticmethod
    @torch.no_grad()
    def _get_cross_mask_mod(seq_ids, text_seq_ids):
        def seq_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (seq_ids[q_idx] == text_seq_ids[kv_idx]) & (seq_ids[q_idx] >=0 ) & (text_seq_ids[kv_idx] >= 0)
        return seq_mask
    
    @staticmethod
    @torch.no_grad()
    def _get_mask_mod(seq_ids, frame_ids, noise_ids, window_size, context_tokens=None,
                      observed_tokens=None, action_positions=None):
        def seq_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (seq_ids[q_idx] == seq_ids[kv_idx]) & (seq_ids[q_idx] >=0 ) & (seq_ids[kv_idx] >= 0)
        
        def block_causal_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] <= frame_ids[q_idx])
        
        def block_causal_mask_exclude_self(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] < frame_ids[q_idx])
        
        def block_self_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] == frame_ids[q_idx])
        
        def clean2clean_mask(
                b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (noise_ids[q_idx] == 1) & (noise_ids[kv_idx] == 1)
        
        def noise2clean_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (noise_ids[q_idx] == 0) & (noise_ids[kv_idx] == 1)
        def noise2noise_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (noise_ids[q_idx] == 0) & (noise_ids[kv_idx] == 0)
        
        def block_window_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor, window_size: int
        ):
            return ((frame_ids[q_idx] - frame_ids[kv_idx]).abs() <= window_size)

        mask_list = []
        mask_list.append(and_masks(clean2clean_mask, block_causal_mask))
        mask_list.append(and_masks(noise2clean_mask, block_causal_mask_exclude_self))
        mask_list.append(and_masks(noise2noise_mask, block_self_mask))
        if observed_tokens is not None:
            def earlier_observed_action(b, h, q_idx, kv_idx):
                return ((noise_ids[q_idx] == 0) & observed_tokens[kv_idx]
                        & (action_positions[q_idx] >= 0) & (action_positions[kv_idx] >= 0)
                        & (frame_ids[q_idx] == frame_ids[kv_idx])
                        & (action_positions[kv_idx] < action_positions[q_idx]))
            mask_list.append(earlier_observed_action)
        mask = or_masks(*mask_list)
        mask = and_masks(mask, seq_mask)
        mask = and_masks(mask, partial(block_window_mask, window_size=window_size))
        if context_tokens is not None:
            def observed_history_mask(b, h, q_idx, kv_idx):
                # Context is consumed exclusively through the clean/KV branch.
                # Keep an isolated diagonal for unused prediction rows to
                # avoid fully masked softmax rows.
                return (~context_tokens[q_idx] & ~context_tokens[kv_idx]) | (q_idx == kv_idx)
            mask = and_masks(mask, observed_history_mask)
        if observed_tokens is not None:
            def prevent_future_history(b, h, q_idx, kv_idx):
                # An observed failure action cannot absorb later recovery
                # actions or video through the clean stream. A mixed
                # observed video latent may also contain later recovery
                # results, so same-block actions cannot read it.
                future_action = ((noise_ids[q_idx] == 1)
                                 & (action_positions[q_idx] >= 0)
                                 & (action_positions[kv_idx] >= 0)
                                 & (frame_ids[q_idx] == frame_ids[kv_idx])
                                 & (action_positions[kv_idx] > action_positions[q_idx]))
                current_observed_video = ((action_positions[q_idx] >= 0)
                                          & (action_positions[kv_idx] < 0)
                                          & (observed_tokens[q_idx] | observed_tokens[kv_idx])
                                          & (frame_ids[q_idx] == frame_ids[kv_idx] + 1))
                return ~future_action & ~current_observed_video
            mask = and_masks(mask, prevent_future_history)
        return mask
       
class WanTimeTextImageEmbedding(nn.Module):

    def __init__(
        self,
        dim,
        time_freq_dim,
        time_proj_dim,
        text_embed_dim,
        pos_embed_seq_len,
    ):
        super().__init__()

        self.timesteps_proj = Timesteps(num_channels=time_freq_dim,
                                        flip_sin_to_cos=True,
                                        downscale_freq_shift=0)
        self.time_embedder = TimestepEmbedding(in_channels=time_freq_dim,
                                               time_embed_dim=dim)
        self.act_fn = nn.SiLU()
        self.time_proj = nn.Linear(dim, time_proj_dim)
        self.text_embedder = PixArtAlphaTextProjection(text_embed_dim,
                                                       dim,
                                                       act_fn="gelu_tanh")

    def forward(
        self,
        timestep: torch.Tensor,
        dtype=None,
    ):
        B, L = timestep.shape
        timestep = timestep.reshape(-1)
        timestep = self.timesteps_proj(timestep)
        # time_embedder_dtype = next(iter(self.time_embedder.parameters())).dtype
        time_embedder_dtype = self.time_embedder.linear_1.weight.dtype
        if timestep.dtype != time_embedder_dtype and time_embedder_dtype != torch.int8:
            timestep = timestep.to(time_embedder_dtype)
        temb = self.time_embedder(timestep).to(dtype=dtype)
        timestep_proj = self.time_proj(self.act_fn(temb))
        return temb.reshape(B, L, -1), timestep_proj.reshape(B, L, -1)


class WanRotaryPosEmbed(nn.Module):
    def __init__(
        self,
        attention_head_dim: int,
        patch_size,
        max_seq_len: int,
        theta: float = 10000.0,
    ):
        super().__init__()

        self.attention_head_dim = attention_head_dim
        self.patch_size = patch_size
        self.max_seq_len = max_seq_len
        self.theta = theta

        self.f_dim = self.attention_head_dim - 2 * (self.attention_head_dim // 3)
        self.h_dim = self.attention_head_dim // 3
        self.w_dim = self.attention_head_dim // 3

        # Precompute and register buffers
        f_freqs_base, h_freqs_base, w_freqs_base = self._precompute_freqs_base()
        self.f_freqs_base = f_freqs_base
        self.h_freqs_base = h_freqs_base
        self.w_freqs_base = w_freqs_base

    def _precompute_freqs_base(self):
        # freqs_base = 1.0 / (theta ** (2k / dim))
        f_freqs_base = 1.0 / (self.theta**(torch.arange(
            0, self.f_dim, 2)[:(self.f_dim // 2)].double() / self.f_dim))
        h_freqs_base = 1.0 / (self.theta**(torch.arange(
            0, self.h_dim, 2)[:(self.h_dim // 2)].double() / self.h_dim))
        w_freqs_base = 1.0 / (self.theta**(torch.arange(
            0, self.w_dim, 2)[:(self.w_dim // 2)].double() / self.w_dim))
        return f_freqs_base, h_freqs_base, w_freqs_base

    def forward(self, grid_ids):
        with torch.no_grad():
            f_freqs = grid_ids[:, 0, :].unsqueeze(-1) * self.f_freqs_base.to(grid_ids.device)
            h_freqs = grid_ids[:, 1, :].unsqueeze(-1) * self.h_freqs_base.to(grid_ids.device)
            w_freqs = grid_ids[:, 2, :].unsqueeze(-1) * self.w_freqs_base.to(grid_ids.device)
            freqs = torch.cat([f_freqs, h_freqs, w_freqs], dim=-1).float()
            freqs_cis = torch.polar(torch.ones_like(freqs), freqs)

        return freqs_cis


class WanAttention(torch.nn.Module):

    def __init__(
        self,
        dim,
        heads=8,
        dim_head=64,
        eps=1e-5,
        dropout=0.0,
        cross_attention_dim_head=None,
        attn_mode='torch',
    ):
        super().__init__()
        if attn_mode == 'torch':
            self.attn_op = custom_sdpa
        elif attn_mode == 'flashattn':
            self.attn_op = flash_attn_func
        elif attn_mode == 'flex':
            self.attn_op = FlexAttnFunc(cross_attention_dim_head is not None)
        else:
            raise ValueError(
                f"Unsupported attention mode: {attn_mode}, only support torch and flashattn"
            )

        self.inner_dim = dim_head * heads
        self.heads = heads
        self.cross_attention_dim_head = cross_attention_dim_head
        self.kv_inner_dim = self.inner_dim if cross_attention_dim_head is None else cross_attention_dim_head * heads

        self.to_q = torch.nn.Linear(dim, self.inner_dim, bias=True)
        self.to_k = torch.nn.Linear(dim, self.kv_inner_dim, bias=True)
        self.to_v = torch.nn.Linear(dim, self.kv_inner_dim, bias=True)
        self.to_out = torch.nn.ModuleList([
            torch.nn.Linear(self.inner_dim, dim, bias=True),
            torch.nn.Dropout(dropout),
        ])
        self.norm_q = torch.nn.RMSNorm(dim_head * heads,
                                       eps=eps,
                                       elementwise_affine=True)
        self.norm_k = torch.nn.RMSNorm(dim_head * heads,
                                       eps=eps,
                                       elementwise_affine=True)
        self.attn_caches = {} if cross_attention_dim_head is None else None
        # Optional inference-only instrumentation.  This never participates in
        # the model output; it only recomputes QK probabilities for selected
        # action-mode layers after FlashAttention has received the same Q/K/V.
        self.visual_attn_spec = None
        self.last_visual_attention = None
        # Set by WanTransformer only for a causal ablation request.
        self.remove_current_video_branch = False
        self.visual_attn_residual = None
        self.visual_attn_gate = None

    def clear_pred_cache(self, cache_name):
        if self.attn_caches is None:
            return
        cache = self.attn_caches[cache_name]
        is_pred = cache['is_pred']
        cache['mask'][is_pred] = False
        cache['id'][is_pred] = -1
        cache['is_pred'][is_pred] = False

    def clear_cache(self, cache_name):
        if self.attn_caches is None:
            return
        self.attn_caches[cache_name] = None

    def init_kv_cache(self, cache_name, total_tolen, num_head, head_dim,
                      device, dtype, batch_size):
        if self.attn_caches is None:
            return
        self.attn_caches[cache_name] = {
            'k':
            torch.empty([batch_size, total_tolen, num_head, head_dim],
                        device=device,
                        dtype=dtype),
            'v':
            torch.empty([batch_size, total_tolen, num_head, head_dim],
                        device=device,
                        dtype=dtype),
            'id':
            torch.full((total_tolen, ), -1, device=device),
            "mask":
            torch.zeros((total_tolen, ), dtype=torch.bool, device=device),
            "is_pred":
            torch.zeros((total_tolen, ), dtype=torch.bool, device=device),
        }

    def allocate_slots(self, cache_name, key_size):
        cache = self.attn_caches[cache_name]
        mask = cache["mask"]
        ids = cache["id"]
        free = (~mask).nonzero(as_tuple=False).squeeze(-1)

        if free.numel() < key_size:
            used = mask.nonzero(as_tuple=False).squeeze(-1)

            used_ids = ids[used]
            order = torch.argsort(used_ids)
            need = key_size - free.numel()
            to_free = used[order[:need]]

            mask[to_free] = False
            ids[to_free] = -1
            free = (~mask).nonzero(as_tuple=False).squeeze(-1)

        assert free.numel() >= key_size
        return free[:key_size]

    def _next_cache_id(self, cache_name):
        ids = self.attn_caches[cache_name]['id']
        mask = self.attn_caches[cache_name]['mask']

        if mask.any():
            return ids[mask].max() + 1
        else:
            return torch.tensor(0, device=ids.device, dtype=ids.dtype)

    def update_cache(self, cache_name, key, value, is_pred):
        cache = self.attn_caches[cache_name]

        key_size = key.shape[1]
        slots = self.allocate_slots(cache_name, key_size)

        new_id = self._next_cache_id(cache_name)

        cache['k'][:, slots] = key
        cache['v'][:, slots] = value
        cache['mask'][slots] = True
        cache['id'][slots] = new_id
        cache['is_pred'][slots] = is_pred
        return slots

    def restore_cache(self, cache_name, slots):
        self.attn_caches[cache_name]['mask'][slots] = False

    def _project_output_contribution(self, value):
        """Project one attention contribution using the same weights as forward."""
        projection = self.to_out[0]
        result = projection(value.to(projection.weight.dtype)).float()
        return result if projection.bias is None else result - projection.bias.float()

    def forward(
        self,
        q,
        k,
        v,
        rotary_emb,
        update_cache=0,
        cache_name='pos',
    ):
        kv_cache = self.attn_caches[
            cache_name] if (self.attn_caches is not None) and (cache_name in self.attn_caches) else None

        query, key, value = self.to_q(q), self.to_k(k), self.to_v(v)
        query = self.norm_q(query)
        query = query.unflatten(2, (self.heads, -1))
        key = self.norm_k(key)
        key = key.unflatten(2, (self.heads, -1))
        value = value.unflatten(2, (self.heads, -1))
        if rotary_emb is not None:

            def apply_rotary_emb(x, freqs):
                x_out = torch.view_as_complex(
                    x.to(torch.float64).reshape(x.shape[0], x.shape[1],
                                                x.shape[2], -1, 2))
                x_out = torch.view_as_real(x_out * freqs).flatten(3)
                return x_out.to(x.dtype)
            query = apply_rotary_emb(query, rotary_emb)
            key = apply_rotary_emb(key, rotary_emb)
        slots = None
        if kv_cache is not None and kv_cache['k'] is not None:
            slots = self.update_cache(cache_name,
                                      key,
                                      value,
                                      is_pred=(update_cache == 1))
            key_pool = self.attn_caches[cache_name]['k']
            value_pool = self.attn_caches[cache_name]['v']
            mask = self.attn_caches[cache_name]['mask']
            valid = mask.nonzero(as_tuple=False).squeeze(-1)
            key = key_pool[:, valid]
            value = value_pool[:, valid]

        self.last_visual_attention = None
        # Preserve the full attention normalization and all non-video terms;
        # subtract only the output-projected current-video contribution.
        removed_video_branch = None
        if self.remove_current_video_branch:
            if kv_cache is None or slots is None:
                raise RuntimeError(
                    "video branch removal requires an initialized transformer KV cache"
                )
            cache = self.attn_caches[cache_name]
            current_id = cache['id'][slots].max()
            valid_ids = cache['id'][valid]
            current_video_mask = valid_ids == (current_id - 1)
            if not bool(current_video_mask.any()):
                raise RuntimeError(
                    "video branch removal could not identify current video KV tokens"
                )
            scale = 1.0 / math.sqrt(query.shape[-1])
            scores = torch.einsum(
                'bqhd,bkhd->bhqk', query.float(), key.float()
            ) * scale
            attention = torch.softmax(scores, dim=-1)
            video_pre_projection = torch.einsum(
                'bhqk,bkhd->bqhd', attention[..., current_video_mask],
                value[:, current_video_mask].float(),
            ).flatten(2)
            removed_video_branch = self._project_output_contribution(video_pre_projection)
            del scores, attention, video_pre_projection
        if self.visual_attn_spec is not None:
            if kv_cache is None or slots is None:
                raise RuntimeError(
                    "visual_attn requires an initialized transformer KV cache"
                )
            cache = self.attn_caches[cache_name]
            current_ids = cache['id'][slots]
            current_id = current_ids.max()
            valid_ids = cache['id'][valid]
            # The current candidate video is committed immediately before the
            # action tokens, hence has the immediately preceding cache ID.
            # Do not rely on ``is_pred`` here: action_from_latent diagnostics
            # insert their caller-supplied video with update_cache=2, which is
            # deliberately not marked as a policy prediction.
            video_key_mask = valid_ids == (current_id - 1)
            video_key_count = int(video_key_mask.sum().item())
            video_grid_shape = tuple(
                int(value)
                for value in self.visual_attn_spec['video_grid_shape']
            )
            expected_video_keys = math.prod(video_grid_shape)
            if video_key_count != expected_video_keys:
                raise RuntimeError(
                    "visual_attn could not identify the current video KV "
                    f"tokens: expected {expected_video_keys}, got "
                    f"{video_key_count}"
                )
            action_frames = int(self.visual_attn_spec['action_frames'])
            action_steps = int(self.visual_attn_spec['action_steps_per_frame'])
            if query.shape[1] != action_frames * action_steps:
                raise RuntimeError(
                    "visual_attn action query shape mismatch: "
                    f"{query.shape[1]} != {action_frames}*{action_steps}"
                )
            # Keep normalization over every visible KV token, but calculate
            # its log-sum-exp in chunks so long histories do not materialize a
            # huge [B,H,Q,K] tensor.  Batch zero is the conditional CFG branch
            # in wan_va_server.py.  Only current-video scores are retained.
            scale = 1.0 / math.sqrt(query.shape[-1])
            query_cond = query[0].float()
            key_cond = key[0].float()
            all_logsumexp = None
            score_chunk_size = int(
                self.visual_attn_spec.get('score_chunk_size', 2048)
            )
            for key_start in range(0, key_cond.shape[0], score_chunk_size):
                key_chunk = key_cond[
                    key_start:key_start + score_chunk_size
                ]
                chunk_scores = torch.einsum(
                    'qhd,khd->hqk', query_cond, key_chunk
                ) * scale
                chunk_logsumexp = torch.logsumexp(chunk_scores, dim=-1)
                all_logsumexp = (
                    chunk_logsumexp if all_logsumexp is None else
                    torch.logaddexp(all_logsumexp, chunk_logsumexp)
                )
                del chunk_scores
            video_scores = torch.einsum(
                'qhd,khd->hqk', query_cond, key_cond[video_key_mask]
            ) * scale
            video_logsumexp = torch.logsumexp(video_scores, dim=-1)
            video_mass = torch.exp(video_logsumexp - all_logsumexp)
            conditioned = torch.softmax(video_scores, dim=-1)
            video_frames, video_height, video_width = video_grid_shape
            conditioned = conditioned.reshape(
                self.heads, action_frames, action_steps,
                video_frames, video_height, video_width,
            )
            # Average heads and the low-level action steps within each action
            # frame, retaining action-frame and video-frame resolution.
            per_action_frame = conditioned.mean(dim=(0, 2))
            head_mean = per_action_frame.mean(dim=0)
            mass_per_action_frame = video_mass.reshape(
                self.heads, action_frames, action_steps
            ).mean(dim=(0, 2))
            capture_value_contribution = bool(
                self.visual_attn_spec.get('capture_value_contribution', False)
            )
            self.last_visual_attention = {
                'head_mean': head_mean.detach().cpu().numpy(),
                'per_action_frame_head_mean': (
                    per_action_frame.detach().cpu().numpy()
                ),
                'video_attention_mass_per_action_frame': (
                    mass_per_action_frame.detach().cpu().numpy()
                ),
                'video_key_count': video_key_count,
                'all_key_count': int(key.shape[1]),
                'conditional_batch_index': 0,
            }
            if capture_value_contribution:
                # ``conditioned`` above is normalized only over current-video
                # keys for readability.  For actual information-flow maps we
                # need A normalized over *all* visible KV tokens.  Since V is
                # a vector, ||A_i V_i|| = A_i ||V_i|| is a stable scalar map
                # of its pre-output-projection contribution magnitude.
                absolute_attention = torch.exp(
                    video_scores - all_logsumexp.unsqueeze(-1)
                )
                value_norm = value[0, video_key_mask].float().norm(dim=-1)
                value_norm = value_norm.transpose(0, 1)  # [heads, video_keys]
                contribution = absolute_attention * value_norm[:, None, :]
                absolute_attention = absolute_attention.reshape(
                    self.heads, action_frames, action_steps,
                    video_frames, video_height, video_width,
                )
                contribution = contribution.reshape(
                    self.heads, action_frames, action_steps,
                    video_frames, video_height, video_width,
                )
                self.last_visual_attention.update({
                    'absolute_head_mean': (
                        absolute_attention.mean(dim=(0, 1, 2)).detach().cpu().numpy()
                    ),
                    'per_action_frame_absolute_head_mean': (
                        absolute_attention.mean(dim=(0, 2)).detach().cpu().numpy()
                    ),
                    'value_norm_head_mean': (
                        value_norm.reshape(
                            self.heads, video_frames, video_height, video_width
                        ).mean(dim=0).detach().cpu().numpy()
                    ),
                    'contribution_head_mean': (
                        contribution.mean(dim=(0, 1, 2)).detach().cpu().numpy()
                    ),
                    'per_action_frame_contribution_head_mean': (
                        contribution.mean(dim=(0, 2)).detach().cpu().numpy()
                    ),
                })
            if self.visual_attn_spec.get('capture_video_branch_output', False):
                if self.visual_attn_residual is None or self.visual_attn_gate is None:
                    raise RuntimeError(
                        "video branch output capture requires action residual and gate"
                    )
                # Isolate the current-video part of the *actual* full-softmax
                # attention sum, then apply the same output projection.  The
                # affine bias is intentionally excluded: it is shared by all
                # KV branches and cannot be attributed to video tokens.
                absolute_attention = torch.exp(
                    video_scores - all_logsumexp.unsqueeze(-1)
                )
                video_value = value[0, video_key_mask].float()
                video_pre_projection = torch.einsum(
                    'hqk,khd->qhd', absolute_attention, video_value
                ).flatten(1)
                projected_video = self._project_output_contribution(video_pre_projection).float()
                action_residual = self.visual_attn_residual[0].float()
                action_gate = self.visual_attn_gate[0].float()
                if projected_video.shape != action_residual.shape:
                    raise RuntimeError(
                        "projected video/action residual shape mismatch: "
                        f"{tuple(projected_video.shape)} vs "
                        f"{tuple(action_residual.shape)}"
                    )
                effective_video = projected_video * action_gate

                def token_metrics(branch):
                    branch_norm = branch.norm(dim=-1)
                    residual_norm = action_residual.norm(dim=-1)
                    cosine = F.cosine_similarity(
                        branch, action_residual, dim=-1, eps=1e-8
                    )
                    after_norm = (action_residual + branch).norm(dim=-1)
                    return branch_norm, residual_norm, cosine, after_norm

                projected_metrics = token_metrics(projected_video)
                effective_metrics = token_metrics(effective_video)
                self.last_visual_attention.update({
                    'projected_video_branch': (
                        projected_video.detach().cpu().numpy()
                    ),
                    'projected_video_branch_norm_per_token': (
                        projected_metrics[0].detach().cpu().numpy()
                    ),
                    'action_residual_norm_per_token': (
                        projected_metrics[1].detach().cpu().numpy()
                    ),
                    'projected_video_residual_cosine_per_token': (
                        projected_metrics[2].detach().cpu().numpy()
                    ),
                    'residual_plus_projected_video_norm_per_token': (
                        projected_metrics[3].detach().cpu().numpy()
                    ),
                    'effective_video_branch_norm_per_token': (
                        effective_metrics[0].detach().cpu().numpy()
                    ),
                    'effective_video_residual_cosine_per_token': (
                        effective_metrics[2].detach().cpu().numpy()
                    ),
                    'residual_plus_effective_video_norm_per_token': (
                        effective_metrics[3].detach().cpu().numpy()
                    ),
                })
            del video_scores, conditioned, query_cond, key_cond

        hidden_states = self.attn_op(query, key, value)

        if update_cache == 0:
            if kv_cache is not None and kv_cache['k'] is not None:
                self.restore_cache(cache_name, slots)

        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.type_as(query)
        hidden_states = self.to_out[0](hidden_states)
        if removed_video_branch is not None:
            hidden_states = hidden_states - removed_video_branch.to(hidden_states.dtype)
        hidden_states = self.to_out[1](hidden_states)
        return hidden_states


class WanTransformerBlock(nn.Module):

    def __init__(
        self,
        dim,
        ffn_dim,
        num_heads,
        cross_attn_norm=False,
        eps=1e-6,
        attn_mode: str = "flashattn",
    ):
        super().__init__()
        self.attn_mode = attn_mode

        # 1. Self-attention
        self.norm1 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        self.attn1 = WanAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            cross_attention_dim_head=None,
            attn_mode=attn_mode,
        )

        # 2. Cross-attention
        self.attn2 = WanAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            cross_attention_dim_head=dim // num_heads,
            attn_mode=attn_mode,
        )
        self.norm2 = FP32LayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()

        # 3. Feed-forward
        self.ffn = FeedForward(dim,
                               inner_dim=ffn_dim,
                               activation_fn="gelu-approximate")
        self.norm3 = FP32LayerNorm(dim, eps, elementwise_affine=False)

        self.scale_shift_table = nn.Parameter(
            torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        temb,
        rotary_emb,
        update_cache=0,
        cache_name='pos',
    ) -> torch.Tensor:
        temb_scale_shift_table = self.scale_shift_table[None] + temb.float()
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = \
            rearrange(temb_scale_shift_table, 'b l n c -> b n l c').chunk(6, dim=1)
        shift_msa = shift_msa.squeeze(1)
        scale_msa = scale_msa.squeeze(1)
        gate_msa = gate_msa.squeeze(1)
        c_shift_msa = c_shift_msa.squeeze(1)
        c_scale_msa = c_scale_msa.squeeze(1)
        c_gate_msa = c_gate_msa.squeeze(1)
        # 1. Self-attention
        norm_hidden_states = (self.norm1(hidden_states.float()) *
                              (1. + scale_msa) +
                              shift_msa).type_as(hidden_states)
        if self.attn1.visual_attn_spec is not None:
            self.attn1.visual_attn_residual = hidden_states
            self.attn1.visual_attn_gate = gate_msa
        attn_output = self.attn1(norm_hidden_states,
                                 norm_hidden_states,
                                 norm_hidden_states,
                                 rotary_emb,
                                 update_cache=update_cache,
                                 cache_name=cache_name)
        self.attn1.visual_attn_residual = None
        self.attn1.visual_attn_gate = None
        hidden_states = (hidden_states.float() +
                         attn_output * gate_msa).type_as(hidden_states)

        # 2. Cross-attention
        norm_hidden_states = self.norm2(
            hidden_states.float()).type_as(hidden_states)
        attn_output = self.attn2(norm_hidden_states,
                                 encoder_hidden_states,
                                 encoder_hidden_states,
                                 None,
                                 update_cache=0,
                                 cache_name=cache_name)
        hidden_states = hidden_states + attn_output

        # 3. Feed-forward
        norm_hidden_states = (self.norm3(hidden_states.float()) *
                              (1. + c_scale_msa) +
                              c_shift_msa).type_as(hidden_states)

        ff_output = self.ffn(norm_hidden_states)

        hidden_states = (hidden_states.float() +
                         ff_output.float() * c_gate_msa).type_as(hidden_states)
        return hidden_states


class WanTransformer3DModel(ModelMixin, ConfigMixin):
    r"""
    TODO
    """
    _supports_gradient_checkpointing = True
    _skip_layerwise_casting_patterns = [
                                        # "patch_embedding", 
                                        "patch_embedding_mlp",
                                        "condition_embedder", 
                                        'condition_embedder_action',
                                        "norm"]
    _no_split_modules = ["WanTransformerBlock"]
    _keep_in_fp32_modules = ["time_embedder", 
                             "scale_shift_table", 
                             "scale_shift_table_action",
                             "norm1", 
                             'action_norm1',
                             'text_norm1',
                             "norm2", 
                             'action_norm2',
                             'text_norm2',
                             "norm3",
                             'action_norm3',
                             'text_norm3'
                             ]
    _keys_to_ignore_on_load_unexpected = ["norm_added_q"]
    _repeated_blocks = ["WanTransformerBlock"]

    @register_to_config
    def __init__(self,
                 patch_size=[1, 2, 2],
                 num_attention_heads=24,
                 attention_head_dim=128,
                 in_channels=48,
                 out_channels=48,
                 action_dim=30,
                 text_dim=4096,
                 freq_dim=256,
                 ffn_dim=14336,
                 num_layers=30,
                 cross_attn_norm=True,
                 eps=1e-06,
                 rope_max_seq_len=1024,
                 pos_embed_seq_len=None,
                 attn_mode="torch",
                 stage_condition=False,
                 stage_residual_rank=0,
                 isolated_stage_vae=False):
        r"""
        TODO
        """
        super().__init__()
        self.patch_size = patch_size
        self.stage_text_dim = text_dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        inner_dim = num_attention_heads * attention_head_dim
        self.rope = WanRotaryPosEmbed(attention_head_dim, patch_size,
                                      rope_max_seq_len)
        self.patch_embedding_mlp = nn.Linear(
            in_channels * patch_size[0] * patch_size[1] * patch_size[2],
            inner_dim)
        self.action_embedder = nn.Linear(action_dim, inner_dim)
        if stage_condition:
            self.enable_stage_condition(residual_rank=stage_residual_rank,
                                        isolated_vae=isolated_stage_vae)
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=freq_dim,
            time_proj_dim=inner_dim * 6,
            text_embed_dim=text_dim,
            pos_embed_seq_len=pos_embed_seq_len,
        )
        self.condition_embedder_action = deepcopy(self.condition_embedder)

        self.blocks = nn.ModuleList([
            WanTransformerBlock(inner_dim,
                                ffn_dim,
                                num_attention_heads,
                                cross_attn_norm,
                                eps,
                                attn_mode=attn_mode) for _ in range(num_layers)
        ])

        self.norm_out = FP32LayerNorm(inner_dim, eps, elementwise_affine=False)
        self.proj_out = nn.Linear(inner_dim,
                                  out_channels * math.prod(patch_size))
        self.action_proj_out = nn.Linear(inner_dim, action_dim)
        self.scale_shift_table = nn.Parameter(
            torch.randn(1, 2, inner_dim) / inner_dim**0.5)

    def clear_cache(self, cache_name):
        for block in self.blocks:
            block.attn1.clear_cache(cache_name)

    def clear_pred_cache(self, cache_name):
        for block in self.blocks:
            block.attn1.clear_pred_cache(cache_name)

    def create_empty_cache(self, cache_name, attn_window,
                           latent_token_per_chunk, action_token_per_chunk,
                           device, dtype, batch_size):
        total_tolen = (attn_window // 2) * latent_token_per_chunk + (
            attn_window // 2) * action_token_per_chunk
        for block in self.blocks:
            block.attn1.init_kv_cache(cache_name, total_tolen,
                                      self.num_attention_heads,
                                      self.attention_head_dim, device, dtype, batch_size)
    
    def _input_embed(self, latents, input_type='latent'):
        if input_type == 'latent':
            hidden_states = rearrange(
                latents,
                'b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)',
                p1=self.patch_size[0],
                p2=self.patch_size[1],
                p3=self.patch_size[2])
            hidden_states = self.patch_embedding_mlp(hidden_states)
        elif input_type == 'action':
            hidden_states = rearrange(latents, 'b c f h w -> b (f h w) c')
            hidden_states = self.action_embedder(hidden_states)
        elif input_type == 'text':
            hidden_states = self.condition_embedder.text_embedder(latents)
        else:
            raise ValueError(f"Unsupported input type: {input_type}")
        return hidden_states

    def _time_embed(self, timesteps, H, W, dtype, action_mode=False):
        pach_scale_h, pach_scale_w = (1, 1) if action_mode else (
            self.patch_size[1], self.patch_size[2])
        latent_time_steps = torch.repeat_interleave(
            timesteps,
            (H // pach_scale_h) *
            (W // pach_scale_w), dim=1)  # L
        current_condition_embedder = self.condition_embedder_action if action_mode else self.condition_embedder
        temb, timestep_proj = current_condition_embedder(
            latent_time_steps, dtype=dtype)
        timestep_proj = timestep_proj.unflatten(2, (6, -1))  # B L 6 C
        return temb, timestep_proj

    def enable_stage_condition(self, *, residual_rank=0, isolated_vae=False):
        if residual_rank < 0:
            raise ValueError("Stage residual rank must be non-negative")
        weight = self.patch_embedding_mlp.weight
        if not hasattr(self, "stage_gate"):
            self.stage_gate = nn.Parameter(weight.new_full((1,), 0.01))
        if residual_rank and not hasattr(self, "stage_residual"):
            options = dict(bias=False, device=weight.device, dtype=weight.dtype)
            self.stage_residual = nn.ModuleDict({
                "down": nn.Linear(self.stage_text_dim, residual_rank, **options),
                "up": nn.Linear(residual_rank, self.patch_embedding_mlp.out_features, **options),
            })
            nn.init.zeros_(self.stage_residual["up"].weight)
        residual = getattr(self, "stage_residual", None)
        actual_rank = residual["down"].out_features if residual is not None else 0
        if residual_rank and residual_rank != actual_rank:
            raise ValueError(f"Stage residual rank is already {actual_rank}, requested {residual_rank}")
        self.register_to_config(stage_condition=True, stage_residual_rank=actual_rank,
                                isolated_stage_vae=isolated_vae)


    def _add_stage_embedding(self, hidden, stage_emb, latent):
        gate = getattr(self, "stage_gate", None)
        residual = getattr(self, "stage_residual", None)
        if stage_emb is None:
            if gate is None or not self.training:
                return hidden
            # Preserve accumulated gradients across clean/recovery microbatches.
            zero = gate.to(hidden) * 0
            if residual is not None:
                for layer in residual.values():
                    zero = zero + layer.weight[0, 0].to(hidden) * 0
            return hidden + zero
        if gate is None:
            raise ValueError("Stage embeddings require a stage-enabled transformer")
        batch, _, frames, height, width = latent.shape
        if self.patch_size[0] != 1 or stage_emb.shape[:2] != (batch, frames):
            raise ValueError("Stage embeddings must align with video latent frames")
        stage_input = stage_emb.to(hidden)
        stage = self.condition_embedder.text_embedder(stage_input)
        if residual is not None:
            stage = stage + residual["up"](residual["down"](stage_input))
        patches = (height // self.patch_size[1]) * (width // self.patch_size[2])
        hidden = hidden.unflatten(1, (frames, patches))
        return (hidden + gate.to(hidden) * stage[:, :, None, :]).flatten(1, 2)

    def forward_train(self, input_dict):
        input_dict['latent_dict']['noisy_latents'] = input_dict['latent_dict']['noisy_latents'].to(torch.bfloat16)
        input_dict['latent_dict']['latent'] = input_dict['latent_dict']['latent'].to(torch.bfloat16)
        input_dict['action_dict']['noisy_latents'] = input_dict['action_dict']['noisy_latents'].to(torch.bfloat16)
        input_dict['action_dict']['latent'] = input_dict['action_dict']['latent'].to(torch.bfloat16)

        latent_dict = input_dict['latent_dict']
        action_dict = input_dict['action_dict']
        batch_size = latent_dict['noisy_latents'].shape[0]

        stage_emb = input_dict.get("stage_emb")
        latent_hidden_states = self._add_stage_embedding(
            self._input_embed(latent_dict['noisy_latents'], input_type='latent'),
            stage_emb, latent_dict['noisy_latents']).flatten(0, 1)[None]
        action_hidden_states = self._input_embed(action_dict['noisy_latents'], input_type='action').flatten(0, 1)[None]
        text_hidden_states = self._input_embed(latent_dict["text_emb"], input_type='text')

        text_hidden_states = text_hidden_states.flatten(0, 1)[None]

        condition_latent_hidden_states = self._add_stage_embedding(
            self._input_embed(latent_dict['latent'], input_type='latent'),
            stage_emb, latent_dict['latent']).flatten(0, 1)[None]
        condition_action_hidden_states = self._input_embed(action_dict['latent'], input_type='action').flatten(0, 1)[None]

        hidden_states = torch.cat([latent_hidden_states, 
                                   condition_latent_hidden_states,
                                   action_hidden_states, 
                                   condition_action_hidden_states], dim=1)


        latent_grid_id = latent_dict['grid_id'].permute(1, 0, 2).flatten(1)[None]
        action_grid_id = action_dict['grid_id'].permute(1, 0, 2).flatten(1)[None]
        full_grid_id = torch.cat([latent_grid_id] * 2 + [action_grid_id] * 2, dim=2)

        rotary_emb = self.rope(full_grid_id)[:, :, None] 

        latent_time_steps = torch.cat(
            [latent_dict['timesteps'].flatten(0, 1), latent_dict['cond_timesteps'].flatten(0, 1)]
        )[None]
        action_time_steps = torch.cat(
            [action_dict['timesteps'].flatten(0, 1), action_dict['cond_timesteps'].flatten(0, 1)]
        )[None]
        latent_temb, latent_timestep_proj =self._time_embed(latent_time_steps, 
                        latent_dict['noisy_latents'].shape[-2], 
                        latent_dict['noisy_latents'].shape[-1], 
                        dtype=hidden_states.dtype, 
                        action_mode=False)
        action_temb, action_timestep_proj = self._time_embed(action_time_steps,
                        action_dict['noisy_latents'].shape[-2], 
                        action_dict['noisy_latents'].shape[-1], 
                        dtype=hidden_states.dtype, 
                        action_mode=True)
        temb = torch.cat([latent_temb, action_temb], dim=1)
        timestep_proj = torch.cat([latent_timestep_proj, action_timestep_proj], dim=1)

        total_length = hidden_states.shape[1]
        padded_length = (128 - total_length % 128) % 128
        hidden_states = F.pad(hidden_states, (0, 0, 0, padded_length))
        rotary_emb = F.pad(rotary_emb, (0, 0, 0, 0, 0, padded_length))
        temb = F.pad(temb, (0, 0, 0, padded_length))
        timestep_proj = F.pad(timestep_proj, (0, 0, 0, 0, 0, padded_length))

        split_list = [latent_hidden_states.shape[1], 
                      condition_latent_hidden_states.shape[1], 
                      action_hidden_states.shape[1], 
                      condition_action_hidden_states.shape[1],
                      padded_length]

        FlexAttnFunc.init_mask(latent_dict['noisy_latents'].shape, 
                               action_dict['noisy_latents'].shape, 
                               padded_length, 
                               input_dict["chunk_size"],
                               window_size=input_dict['window_size'],
                               patch_size=self.patch_size,
                               device=hidden_states.device,
                               context_frames=input_dict.get('context_frames'),
                               video_context_frames=input_dict.get('video_context_frames'),
                               action_context_steps=input_dict.get('action_context_steps'),
                               stage_ids=input_dict.get('stage_ids'),
                               action_valid_steps=input_dict.get('action_valid_steps'),
                               )

        for block in self.blocks:
            hidden_states = block(hidden_states,
                                         text_hidden_states,
                                         timestep_proj,
                                         rotary_emb,
                                         update_cache=False)
        temb_scale_shift_table = self.scale_shift_table[None] + temb[:, :, None, ...]
        shift, scale = rearrange(temb_scale_shift_table,
                                 'b l n c -> b n l c').chunk(2, dim=1)
        shift = shift.to(hidden_states.device).squeeze(1)
        scale = scale.to(hidden_states.device).squeeze(1)
        hidden_states = (self.norm_out(hidden_states.float()) *
                                (1. + scale) +
                                shift).type_as(hidden_states)
        latent_hidden_states, _, action_hidden_states, _, _ = torch.split(hidden_states, split_list, dim=1)
        latent_hidden_states = self.proj_out(latent_hidden_states)
        latent_hidden_states = rearrange(latent_hidden_states,
                                             '1 (b l) (n c) -> b (l n) c',
                                             n=math.prod(self.patch_size), b=batch_size)  #
        action_hidden_states = self.action_proj_out(action_hidden_states)
        action_hidden_states = rearrange(action_hidden_states,
                                             '1 (b l) c -> b l c',
                                             b=batch_size)  #

        return latent_hidden_states, action_hidden_states

    def forward(
        self,
        input_dict,
        update_cache=0,
        cache_name="pos",
        action_mode=False,
        train_mode=False,
        return_hidden_states=False,
        visual_attn=None,
        video_branch_remove_layers=None,
        action_hidden_capture_layer=None,
        action_hidden_patch=None,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        if train_mode:
            return self.forward_train(input_dict)
        if action_mode:  # action input emb
            latent_hidden_states = rearrange(input_dict['noisy_latents'],
                                             'b c f h w -> b (f h w) c')
            latent_hidden_states = self.action_embedder(
                latent_hidden_states)  # B L1 C
        else:  # latent input emb
            latent_hidden_states = rearrange(
                input_dict['noisy_latents'],
                'b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)',
                p1=self.patch_size[0],
                p2=self.patch_size[1],
                p3=self.patch_size[2])
            latent_hidden_states = self.patch_embedding_mlp(latent_hidden_states)
            latent_hidden_states = self._add_stage_embedding(
                latent_hidden_states, input_dict.get("stage_emb"), input_dict['noisy_latents'])
        text_hidden_states = self.condition_embedder.text_embedder(
            input_dict["text_emb"])  # B L2 C

        latent_grid_id = input_dict['grid_id']
        rotary_emb = self.rope(latent_grid_id)[:, :, None]  # 1 L 1 C
        pach_scale_h, pach_scale_w = (1, 1) if action_mode else (
            self.patch_size[1], self.patch_size[2])

        latent_time_steps = torch.repeat_interleave(
            input_dict['timesteps'],
            (input_dict['noisy_latents'].shape[-2] // pach_scale_h) *
            (input_dict['noisy_latents'].shape[-1] // pach_scale_w), dim=1)  # L
        current_condition_embedder = self.condition_embedder_action if action_mode else self.condition_embedder
        temb, timestep_proj = current_condition_embedder(
            latent_time_steps, dtype=latent_hidden_states.dtype)
        timestep_proj = timestep_proj.unflatten(2, (6, -1))  # B L 6 C

        capture_layers = set()
        if visual_attn is not None and action_mode and update_cache == 1:
            capture_layers = {
                int(layer) for layer in visual_attn.get('layers', ())
            }
            self._last_visual_attn = {}
        captured_action_hidden = None
        if action_hidden_patch is not None:
            if not action_mode:
                raise ValueError("action_hidden_patch requires action_mode=True")
            if action_hidden_capture_layer is None:
                raise ValueError(
                    "action_hidden_patch requires action_hidden_capture_layer"
                )
            if not 0 <= int(action_hidden_capture_layer) < len(self.blocks):
                raise ValueError(
                    f"action hidden patch layer {action_hidden_capture_layer} "
                    f"outside [0, {len(self.blocks) - 1}]"
                )
        elif action_hidden_capture_layer is not None:
            if not action_mode:
                raise ValueError("action hidden capture requires action_mode=True")
            if not 0 <= int(action_hidden_capture_layer) < len(self.blocks):
                raise ValueError(
                    f"action hidden capture layer {action_hidden_capture_layer} "
                    f"outside [0, {len(self.blocks) - 1}]"
                )
        removal_layers = set(
            int(layer) for layer in (video_branch_remove_layers or ())
        )
        if any(layer < 0 or layer >= len(self.blocks) for layer in removal_layers):
            raise ValueError(
                f"video branch removal layers outside [0, {len(self.blocks) - 1}]"
            )
        for block_index, block in enumerate(self.blocks):
            block.attn1.visual_attn_spec = (
                visual_attn if block_index in capture_layers else None
            )
            block.attn1.remove_current_video_branch = block_index in removal_layers
            latent_hidden_states = block(latent_hidden_states,
                                         text_hidden_states,
                                         timestep_proj,
                                         rotary_emb,
                                         update_cache=update_cache,
                                         cache_name=cache_name)
            if action_mode and block_index == action_hidden_capture_layer:
                if action_hidden_patch is not None:
                    if tuple(action_hidden_patch.shape) != tuple(latent_hidden_states.shape):
                        raise ValueError(
                            "action hidden patch shape mismatch: expected "
                            f"{tuple(latent_hidden_states.shape)}, got "
                            f"{tuple(action_hidden_patch.shape)}"
                        )
                    latent_hidden_states = action_hidden_patch.to(
                        device=latent_hidden_states.device,
                        dtype=latent_hidden_states.dtype,
                    )
                if return_hidden_states:
                    captured_action_hidden = latent_hidden_states
            if block_index in capture_layers:
                if block.attn1.last_visual_attention is None:
                    raise RuntimeError(
                        f"visual_attn layer {block_index} captured no attention"
                    )
                self._last_visual_attn[str(block_index)] = (
                    block.attn1.last_visual_attention
                )
            block.attn1.visual_attn_spec = None
            block.attn1.remove_current_video_branch = False
        temb_scale_shift_table = self.scale_shift_table[None] + temb[:, :, None, ...]
        shift, scale = rearrange(temb_scale_shift_table,
                                 'b l n c -> b n l c').chunk(2, dim=1)
        shift = shift.to(latent_hidden_states.device).squeeze(1)
        scale = scale.to(latent_hidden_states.device).squeeze(1)
        latent_hidden_states = (self.norm_out(latent_hidden_states.float()) *
                                (1. + scale) +
                                shift).type_as(latent_hidden_states)
        last_hidden_states = latent_hidden_states

        if action_mode:
            latent_hidden_states = self.action_proj_out(latent_hidden_states)
        else:
            latent_hidden_states = self.proj_out(latent_hidden_states)
            latent_hidden_states = rearrange(latent_hidden_states,
                                             'b l (n c) -> b (l n) c',
                                             n=math.prod(self.patch_size))  #

        if action_mode and action_hidden_capture_layer is not None:
            if captured_action_hidden is None:
                raise RuntimeError("requested action hidden state was not captured")
            return latent_hidden_states, captured_action_hidden
        if return_hidden_states:
            return latent_hidden_states, last_hidden_states

        return latent_hidden_states


if __name__ == '__main__':
    model = WanTransformer3DModel(patch_size=[1, 2, 2],
                                  num_attention_heads=24,
                                  attention_head_dim=128,
                                  in_channels=48,
                                  out_channels=48,
                                  action_dim=30,
                                  text_dim=4096,
                                  freq_dim=256,
                                  ffn_dim=14336,
                                  num_layers=30,
                                  cross_attn_norm=True,
                                  eps=1e-6,
                                  rope_max_seq_len=1024,
                                  pos_embed_seq_len=None,
                                  attn_mode="torch")
    print(model)
