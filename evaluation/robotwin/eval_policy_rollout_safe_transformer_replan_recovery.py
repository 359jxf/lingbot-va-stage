import sys
import os
import subprocess
import logging
import re
import math
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import cv2
from pathlib import Path
from diffusers.utils import export_to_video
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
import copy
import pickle
import fcntl
import hashlib

# SAPIEN/ODIN denoiser is known to be unstable on some driver / GPU
# combinations. Default to disabling it for rollout unless the caller
# explicitly opts in.
os.environ.setdefault("SAPIEN_RT_DENOISER", "none")

lingbot_root = Path("/home/jiaxin/src/lingbot-va")
if str(lingbot_root) not in sys.path:
    sys.path.insert(0, str(lingbot_root))

robowin_root = Path("/home/jiaxin/src/RoboTwin")
if str(robowin_root) not in sys.path:
    sys.path.insert(0, str(robowin_root))

safe_root = Path("/home/jiaxin/src/SAFE")
if str(safe_root) not in sys.path:
    sys.path.insert(0, str(safe_root))
from failure_prob.model import get_model
SAFE_DETECTOR_DEFAULT_PATH = "/home/jiaxin/src/SAFE/logs/lingbotva_robotwin_rgb_real_pred_causal_transformerv2_ac_tri/lingbotva_latent_pair-default-causal_transformerv2_ac-causal_transformerv2_ac/20261010/135346"

import os
os.chdir(robowin_root)

from envs import CONFIGS_PATH
from envs.utils.create_actor import UnStableError

import numpy as np
from pathlib import Path
from collections import deque
import traceback

import yaml
from datetime import datetime
import importlib
import importlib.util
import argparse
import pdb
from evaluation.robotwin.geometry import euler2quat
import numpy as np

from description.utils.generate_episode_instructions import *
import traceback

import imageio
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R
import json
from pathlib import Path
from tqdm import tqdm

from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy
from evaluation.robotwin.test_render import Sapien_TEST

from evaluation.robotwin.online_rollout_utils import (
    OnlineDataBuffer,
    OnlineEvalStats,
    action_step_to_ee_action,
    action_steps_to_tensor,
    infer_online_eval_resume_state,
    normalize_video_frames,
    pred_frames_to_obs_sequence,
    split_tshape_video,
)
from evaluation.robotwin.online_train_utils import (
    AsyncOnlineTrainer,
    flush_buffers_if_full,
    start_persistent_trainers,
)


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


class _FilteredLogStream:
    _ansi_re = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
    _step_re = re.compile(r"^\s*step:\s*")

    def __init__(self, stream):
        self.stream = stream
        self._buf = ""  # 行缓存

    def _is_step_line(self, line):
        clean = self._ansi_re.sub("", line).replace("\r", "").strip()
        return self._step_re.match(clean) is not None

    def _is_control_only(self, line):
        return not self._ansi_re.sub("", line).replace("\r", "").strip()

    def write(self, data):
        # 把新数据加入缓冲区，按换行分割完整行
        self._buf += data
        if "\n" not in self._buf:
            return

        lines = self._buf.split("\n")
        # 保留最后一段不完整行在缓存
        self._buf = lines.pop()

        for line in lines:
            line = f"{line}\n"
            # 过滤 step 行、纯回车/控制字符行，其余正常打印
            if self._is_control_only(line) or self._is_step_line(line):
                continue
            self.stream.write(line)
        self.stream.flush()

    def flush(self):
        if self._buf:
            # 剩余缓存不包含step才输出
            if not self._is_control_only(self._buf) and not self._is_step_line(self._buf):
                self.stream.write(self._buf)
            self._buf = ""
        self.stream.flush()


def _setup_rollout_logging(log_dir: Path) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "eval_policy_rollout.log"
    # 先以w模式打开一次，直接清空原有内容
    with open(log_path, "w", encoding="utf-8") as f:
        pass
    # 再用追加模式正常写入
    log_file = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, _FilteredLogStream(log_file))
    sys.stderr = _Tee(sys.__stderr__, _FilteredLogStream(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

    return log_path


def _format_progress_loss(value):
    if value is None:
        return "-"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "-"


def _extract_train_metrics(update_result):
    if not isinstance(update_result, dict):
        return {}
    train_result = update_result.get("train_result")
    if not isinstance(train_result, dict):
        return {}
    train_metrics = train_result.get("train_metrics")
    return train_metrics if isinstance(train_metrics, dict) else {}


def _update_progress_postfix(progress, stats, policy_metrics=None, unused_metrics=None):
    policy_metrics = policy_metrics or {}
    progress.set_postfix({
        "task_sr": f"{stats.task_success}/{max(1, stats.task_total)}",
        "updates": int(stats.update_count),
        "p_act": _format_progress_loss(policy_metrics.get("action_loss")),
        "p_lat": _format_progress_loss(policy_metrics.get("latent_loss")),
    })


def write_json(data: dict, fpath: Path) -> None:
    """Write data to a JSON file.

    Creates parent directories if they don't exist.

    Args:
        data (dict): The dictionary to write.
        fpath (Path): The path to the output JSON file.
    """
    fpath.parent.mkdir(exist_ok=True, parents=True)
    with open(fpath, "w") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)




def _to_numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu()
        if getattr(value, "dtype", None) == torch.bfloat16:
            value = value.float()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _cast_latent_for_export(value, dtype):
    array = _to_numpy(value)
    if array is None:
        return None
    if dtype == "float16":
        return array.astype(np.float16)
    if dtype == "float32":
        return array.astype(np.float32)
    return array


def _atomic_pickle_dump(value, path):
    path = Path(path)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp_path, "wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp_path, path)


def save_latent_pair_episode(output_task_dir, encoder, chunks, task_name, task_id,
                             prompt, episode_idx, seed, success, dtype="float16",
                             pad_real_to_pred=False):
    """Write one rollout in the same frame-prefix format as convert_wan_vae_latent.py."""
    output_task_dir = Path(output_task_dir)
    episode_dir = output_task_dir / "episodes"
    env_dir = output_task_dir / "env_records"
    policy_dir = output_task_dir / "policy_records"
    for directory in (episode_dir, env_dir, policy_dir):
        directory.mkdir(parents=True, exist_ok=True)

    succ = int(bool(success))
    episode_name = f"episode{episode_idx:06d}--seed{seed}--succ{succ}.pkl"
    episode_path = episode_dir / episode_name
    env_path = env_dir / f"{task_name}--task{task_id}--ep{episode_idx}--seed{seed}--succ{succ}.pkl"
    prepared_steps = []
    episode_real_video = []
    real_cursor = 0
    for chunk in chunks:
        pred_latents = _cast_latent_for_export(chunk.get("pred_latents"), dtype)
        real_frames = list(chunk.get("real_frames") or [])
        if pred_latents is None or not real_frames:
            continue
        episode_real_video.extend(real_frames)
        target_frames = None
        if pad_real_to_pred and pred_latents.ndim >= 5:
            target_frames = int(pred_latents.shape[2])
        chunk_idx = int(chunk["chunk_idx"])
        chunk_start = real_cursor
        for prefix_len in range(1, len(real_frames) + 1):
            real_latents = encoder.encode_obs_frames(
                real_frames[:prefix_len], target_frames=target_frames
            )
            prepared_steps.append({
                "chunk_idx": chunk_idx,
                "chunk_local_step": prefix_len - 1,
                "real_video_start": chunk_start,
                "real_video_end": chunk_start + prefix_len,
                "chunk_real_video_count": len(real_frames),
                "target_latent_frames": target_frames,
                "pred_latents": pred_latents,
                "real_latents": _cast_latent_for_export(real_latents, dtype),
                "actions": chunk.get("actions"),
                "raw_action": chunk.get("raw_action"),
                "source_policy_record": chunk.get("source_policy_record"),
                "planned_frame_length": chunk.get("planned_frame_length"),
                "pred_frame_start": chunk.get("pred_frame_start", 0),
            })
        real_cursor += len(real_frames)

    index_path = output_task_dir / "index.pkl"
    lock_path = output_task_dir / ".index.lock"
    with open(lock_path, "a+b") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        if index_path.exists():
            with open(index_path, "rb") as stream:
                index_records = pickle.load(stream)
        else:
            index_records = []
        index_records = [
            row for row in index_records
            if not (int(row.get("episode_idx", -1)) == int(episode_idx)
                    and int(row.get("seed", -1)) == int(seed))
        ]
        next_global_step = max(
            (int(row.get("global_step", -1)) for row in index_records), default=-1
        ) + 1
        safe_steps = []
        new_index_records = []
        for infer_index, step in enumerate(prepared_steps):
            global_step = next_global_step + infer_index
            chunk_idx = step["chunk_idx"]
            prefix_len = step["chunk_local_step"] + 1
            policy_path = policy_dir / (
                f"step_{global_step:06d}--task_{task_id}--ep_{episode_idx}"
                f"--chunk_{chunk_idx}--prefix_{prefix_len}--meta.pkl"
            )
            meta = {
                "source_episode_path": str(episode_path),
                "source_env_record_path": str(env_path),
                "source_policy_record_path": None,
                "source_policy_record_index": chunk_idx,
                "chunk_idx": chunk_idx,
                "source_chunk_id": chunk_idx,
                "chunk_local_step": step["chunk_local_step"],
                "global_safe_step": infer_index,
                "real_video_start": step["real_video_start"],
                "real_video_end": step["real_video_end"],
                "real_video_count": prefix_len,
                "chunk_real_video_count": step["chunk_real_video_count"],
                "planned_frame_length": step["planned_frame_length"],
                "pred_frame_start": int(step["pred_frame_start"]),
                "target_latent_frames": step["target_latent_frames"],
                "pad_real_to_pred": bool(pad_real_to_pred),
                "pred_latents_shape": tuple(step["pred_latents"].shape),
                "real_latents_shape": tuple(step["real_latents"].shape),
                "config_name": getattr(encoder, "config_name", "robotwin"),
            }
            meta["source_policy_record_path"] = str(policy_path)
            record = {
                "global_step": global_step,
                "infer_index": infer_index,
                "timestep": step["real_video_end"] - 1,
                "task": task_name,
                "task_id": task_id,
                "episode_idx": episode_idx,
                "seed": seed,
                "prompt": prompt,
                "actions": step["actions"],
                "raw_action": step["raw_action"],
                "pred_latents": step["pred_latents"],
                "real_latents": step["real_latents"],
                "step_label": 0,
                "latent_pair_meta": meta,
            }
            if step["source_policy_record"] is not None:
                record["source_policy_record"] = step["source_policy_record"]
            _atomic_pickle_dump(record, policy_path)
            safe_steps.append(record)
            new_index_records.append({
                "policy_record_path": str(policy_path),
                "episode_path": str(episode_path),
                "episode_idx": episode_idx,
                "seed": seed,
                "chunk_idx": chunk_idx,
                "source_chunk_id": chunk_idx,
                "chunk_local_step": step["chunk_local_step"],
                "global_safe_step": infer_index,
                "success": bool(success),
                "step_label": 0,
            })

        env_record = {
            "task": task_name, "task_name": task_name, "task_id": task_id,
            "task_description": prompt, "episode_idx": episode_idx, "seed": seed,
            "episode_success": bool(success), "model_infer_times": len(safe_steps),
            "source_model_infer_times": len(chunks), "latent_pair_output": True,
            "safe_step_granularity": "real_obs_prefix",
        }
        episode_record = {
            "task_suite_name": "robotwin", "task": task_name, "task_name": task_name,
            "task_id": task_id, "task_description": prompt, "prompt": prompt,
            "episode_idx": episode_idx, "episode_success": bool(success),
            "success": bool(success), "seed": seed,
            "model_infer_times": len(safe_steps), "source_model_infer_times": len(chunks),
            "safe_steps": safe_steps, "real_video": episode_real_video,
            "source_episode_path": str(episode_path),
            "source_env_record_path": str(env_path),
        }
        _atomic_pickle_dump(env_record, env_path)
        _atomic_pickle_dump(episode_record, episode_path)
        _atomic_pickle_dump(index_records + new_index_records, index_path)
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
    print(
        f"[latent_pair] saved episode={episode_idx} seed={seed} "
        f"chunks={len(chunks)} frame-prefix records={len(prepared_steps)} to {output_task_dir}",
        flush=True,
    )




def _latent_to_rows(latents):
    latents = _to_numpy(latents)
    latents = np.asarray(latents)
    if latents.ndim == 0:
        raise ValueError("SAFE latent-pair input must have at least one dimension.")
    if latents.ndim == 1:
        return latents.reshape(1, -1)
    if latents.ndim == 2:
        return latents
    if latents.ndim == 3:
        channels = latents.shape[0]
        return np.moveaxis(latents, 0, -1).reshape(-1, channels)
    if latents.ndim == 5:
        latents = np.moveaxis(latents, 1, -1)
        return latents.reshape(-1, latents.shape[-1])
    if latents.ndim == 4:
        latents = np.moveaxis(latents, 0, -1)
        return latents.reshape(-1, latents.shape[-1])
    if latents.ndim >= 3 and latents.shape[1] == 3:
        return latents.reshape(latents.shape[0] * latents.shape[1], -1)
    return latents.reshape(latents.shape[0], -1)




def _select_padded_item(seq, frame_idx):
    seq = list(seq or [])
    if frame_idx < len(seq):
        return seq[frame_idx], True
    return (seq[-1] if seq else None), False


def _to_uint8_image(img):
    img = np.asarray(img)
    if img.dtype == np.uint8:
        return np.ascontiguousarray(img)
    if img.size and img.max() <= 1.0001:
        img = img * 255.0
    return np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))


def _resize_obs_image(img, height, width):
    img = _to_uint8_image(img)
    if img.shape[:2] == (height, width):
        return img
    return np.ascontiguousarray(
        cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    )


class RobotwinVaeEncoder:
    def __init__(self, config_name="robotwin", model_path=None, device=None):
        from wan_va.configs import VA_CONFIGS
        from wan_va.modules.utils import WanVAEStreamingWrapper, load_vae

        self.cfg = copy.deepcopy(VA_CONFIGS[config_name])
        if model_path is not None:
            self.cfg.wan22_pretrained_model_name_or_path = model_path
        self.dtype = self.cfg.param_dtype
        if device is None or device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.height = int(self.cfg.height)
        self.width = int(self.cfg.width)
        self.env_type = self.cfg.env_type

        self.vae = load_vae(
            os.path.join(self.cfg.wan22_pretrained_model_name_or_path, "vae"),
            torch_dtype=self.dtype,
            torch_device=self.device,
        )
        self.streaming_vae = WanVAEStreamingWrapper(self.vae)
        self.streaming_vae_half = None
        if self.env_type == "robotwin_tshape":
            vae_half = load_vae(
                os.path.join(self.cfg.wan22_pretrained_model_name_or_path, "vae"),
                torch_dtype=self.dtype,
                torch_device=self.device,
            )
            self.streaming_vae_half = WanVAEStreamingWrapper(vae_half)

    def normalize_latents(self, latents):
        latents_mean = torch.tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(latents.device)
        latents_std = torch.tensor(self.vae.config.latents_std).view(1, -1, 1, 1, 1).to(latents.device)
        return ((latents.float() - latents_mean) / latents_std).to(latents)

    def clear_cache(self):
        self.streaming_vae.clear_cache()
        if self.streaming_vae_half is not None:
            self.streaming_vae_half.clear_cache()

    def _encode_obs_chunk(self, frames):
        if not frames:
            raise ValueError("_encode_obs_chunk requires at least one observation frame.")
        videos = []
        for cam_idx, cam_key in enumerate(self.cfg.obs_cam_keys):
            if self.env_type == "robotwin_tshape":
                if cam_idx == 0:
                    height_i, width_i = self.height, self.width
                else:
                    height_i, width_i = self.height // 2, self.width // 2
            else:
                height_i, width_i = self.height, self.width

            cam_frames = [_resize_obs_image(frame[cam_key], height_i, width_i) for frame in frames]
            history_video = torch.from_numpy(np.stack(cam_frames)).float().permute(3, 0, 1, 2)
            history_video = F.interpolate(
                history_video,
                size=(height_i, width_i),
                mode="bilinear",
                align_corners=False,
            ).unsqueeze(0)
            videos.append(history_video)

        with torch.no_grad():
            if self.env_type == "robotwin_tshape":
                videos_high = videos[0] / 255.0 * 2.0 - 1.0
                videos_left_and_right = torch.cat(videos[1:], dim=0) / 255.0 * 2.0 - 1.0
                enc_out_high = self.streaming_vae.encode_chunk(videos_high.to(self.device).to(self.dtype))
                enc_out_left_and_right = self.streaming_vae_half.encode_chunk(
                    videos_left_and_right.to(self.device).to(self.dtype)
                )
                enc_out = torch.cat(
                    [
                        torch.cat(enc_out_left_and_right.split(1, dim=0), dim=-1),
                        enc_out_high,
                    ],
                    dim=-2,
                )
            else:
                videos_all = torch.cat(videos, dim=0) / 255.0 * 2.0 - 1.0
                enc_out = self.streaming_vae.encode_chunk(videos_all.to(self.device).to(self.dtype))

            mu, _ = torch.chunk(enc_out, 2, dim=1)
            mu_norm = self.normalize_latents(mu)
            video_latent = torch.cat(mu_norm.split(1, dim=0), dim=-1)
        return video_latent.detach().cpu()

    def encode_obs_frames(self, frames, target_frames=None, per_frame=False):
        if not frames:
            raise ValueError("encode_obs_frames requires at least one observation frame.")
        frames = list(frames)
        if per_frame:
            self.clear_cache()
            return torch.cat(
                [self._encode_obs_chunk([frame, frame, frame]) for frame in frames], dim=2
            )
        vae_temporal_stride = getattr(self.cfg, "vae_temporal_stride", self.cfg.frame_chunk_size)
        if target_frames is None:
            target_frames = 1 + (len(frames) - 1) // vae_temporal_stride
        target_frames = int(target_frames)
        if target_frames <= 0:
            raise ValueError(f"target_frames must be positive, got {target_frames}")

        required_frames = 1 + (target_frames - 1) * vae_temporal_stride
        if len(frames) < required_frames:
            frames = frames + [frames[-1]] * (required_frames - len(frames))
        elif len(frames) > required_frames:
            indices = torch.linspace(0, len(frames) - 1, steps=required_frames).round().long().tolist()
            frames = [frames[i] for i in indices]

        self.clear_cache()
        latent_chunks = [self._encode_obs_chunk([frames[0]])]
        frame_idx = 1
        while len(latent_chunks) < target_frames:
            chunk = frames[frame_idx:frame_idx + vae_temporal_stride]
            latent_chunks.append(self._encode_obs_chunk(chunk))
            frame_idx += vae_temporal_stride
        return torch.cat(latent_chunks, dim=2)


@torch.inference_mode()
def decode_normalized_wan_latents(latents, vae_encoder):
    """Decode policy-normalized Wan latents exactly like RGB feature caching.

    SAFE training first decodes ``pred_latents`` with the fixed Wan VAE and
    then re-encodes the resulting RGB observations.  Do the same online,
    rather than consuming the policy's separately postprocessed ``video``.
    """
    from diffusers.video_processor import VideoProcessor

    latent = torch.as_tensor(latents, device=vae_encoder.device, dtype=vae_encoder.dtype)
    mean = torch.tensor(
        vae_encoder.vae.config.latents_mean, device=vae_encoder.device, dtype=vae_encoder.dtype
    )[None, :, None, None, None]
    std = torch.tensor(
        vae_encoder.vae.config.latents_std, device=vae_encoder.device, dtype=vae_encoder.dtype
    )[None, :, None, None, None]
    decoded = vae_encoder.vae.decode(latent * std + mean, return_dict=False)[0]
    frames = VideoProcessor(vae_scale_factor=1).postprocess_video(decoded, output_type="np")[0]
    return (frames * 255).clip(0, 255).astype(np.uint8)


def _infer_safe_input_dim(state_dict):
    if "input_proj.1.weight" in state_dict:
        return int(state_dict["input_proj.1.weight"].shape[1])
    raise ValueError(
        "Could not infer causal Transformer SAFE detector input dim from "
        "checkpoint key 'input_proj.1.weight'."
    )


def _infer_safe_num_classes(state_dict, model_cfg):
    head_weight = state_dict.get("head.weight")
    if head_weight is None:
        raise ValueError(
            "Causal Transformer SAFE detector checkpoint is missing 'head.weight'."
        )
    checkpoint_outputs = int(head_weight.shape[0])
    configured_classes = int(model_cfg.get("num_classes", 2))
    expected_outputs = configured_classes if configured_classes > 2 else 1
    if checkpoint_outputs != expected_outputs:
        print(
            "[safe_detector] config/checkpoint output mismatch: "
            f"config num_classes={configured_classes}, checkpoint outputs={checkpoint_outputs}; "
            "using checkpoint shape",
            flush=True,
        )
    return checkpoint_outputs if checkpoint_outputs > 1 else 2


def _safe_sinusoidal_positions(positions, dim, dtype):
    half = dim // 2
    frequencies = torch.exp(
        torch.arange(half, device=positions.device, dtype=torch.float32)
        * (-math.log(10000.0) / max(half - 1, 1))
    )
    angles = positions.float().unsqueeze(-1) * frequencies
    encoding = torch.cat((angles.sin(), angles.cos()), dim=-1)
    if dim % 2:
        encoding = F.pad(encoding, (0, 1))
    return encoding.to(dtype=dtype)


class _SafeCausalSelfAttention(torch.nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        if int(d_model) % int(n_heads):
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_heads = int(n_heads)
        self.head_dim = int(d_model) // self.n_heads
        self.qkv = torch.nn.Linear(int(d_model), 3 * int(d_model))
        self.out_proj = torch.nn.Linear(int(d_model), int(d_model))
        self.dropout = float(dropout)

    def _split_heads(self, value):
        batch, steps, _ = value.shape
        return value.view(batch, steps, self.n_heads, self.head_dim).transpose(1, 2)

    def forward_step(self, x, cache, history):
        query, key, value = self.qkv(x).chunk(3, dim=-1)
        query, key, value = map(self._split_heads, (query, key, value))
        if cache is not None:
            key = torch.cat((cache[0], key), dim=2)
            value = torch.cat((cache[1], value), dim=2)
        key = key[:, :, -history:]
        value = value[:, :, -history:]
        output = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0)
        output = output.transpose(1, 2).contiguous().view(x.shape)
        return self.out_proj(output), (key, value)


class _SafeTransformerBlock(torch.nn.Module):
    def __init__(self, d_model, n_heads, ff_dim, dropout):
        super().__init__()
        self.attn_norm = torch.nn.LayerNorm(int(d_model))
        self.attn = _SafeCausalSelfAttention(d_model, n_heads, dropout)
        self.ff_norm = torch.nn.LayerNorm(int(d_model))
        self.ff = torch.nn.Sequential(
            torch.nn.Linear(int(d_model), int(ff_dim)),
            torch.nn.GELU(),
            torch.nn.Dropout(float(dropout)),
            torch.nn.Linear(int(ff_dim), int(d_model)),
        )
        self.dropout = torch.nn.Dropout(float(dropout))

    def forward_step(self, x, cache, history):
        attended, cache = self.attn.forward_step(self.attn_norm(x), cache, history)
        x = x + self.dropout(attended)
        return x + self.dropout(self.ff(self.ff_norm(x))), cache


class _SafeCausalTransformerModel(torch.nn.Module):
    """Inference-only mirror of SAFE's causal Transformer, without Hydra."""
    def __init__(self, input_dim, model_cfg, num_classes):
        super().__init__()
        self.d_model = int(model_cfg.get("d_model", 128))
        self.n_history_steps = int(model_cfg.get("n_history_steps", 16))
        self.num_classes = int(num_classes)
        self.input_proj = torch.nn.Sequential(
            torch.nn.LayerNorm(int(input_dim)),
            torch.nn.Linear(int(input_dim), self.d_model),
        )
        self.blocks = torch.nn.ModuleList([
            _SafeTransformerBlock(
                self.d_model,
                int(model_cfg.get("n_heads", 4)),
                int(model_cfg.get("ff_dim", 256)),
                float(model_cfg.get("dropout", 0.1)),
            )
            for _ in range(int(model_cfg.get("n_layers", 2)))
        ])
        self.final_norm = torch.nn.LayerNorm(self.d_model)
        self.head = torch.nn.Linear(
            self.d_model, self.num_classes if self.num_classes > 2 else 1
        )
        self._kv_cache = []
        self._cache_position = 0

    def reset_cache(self):
        self._kv_cache = [None] * len(self.blocks)
        self._cache_position = 0

    def forward_step(self, x_t):
        if x_t.ndim == 2:
            x_t = x_t.unsqueeze(1)
        if not self._kv_cache:
            self.reset_cache()
        hidden = self.input_proj(x_t)
        position = torch.tensor([self._cache_position], device=hidden.device)
        hidden = hidden + _safe_sinusoidal_positions(
            position, self.d_model, hidden.dtype
        ).unsqueeze(0)
        new_cache = []
        for block, layer_cache in zip(self.blocks, self._kv_cache):
            hidden, layer_cache = block.forward_step(
                hidden, layer_cache, self.n_history_steps
            )
            new_cache.append(layer_cache)
        self._kv_cache = new_cache
        self._cache_position += 1
        logits = self.head(self.final_norm(hidden))
        return (
            torch.softmax(logits, dim=-1)
            if self.num_classes > 2
            else torch.sigmoid(logits)
        )


class SafeFailureDetector:
    def __init__(
        self, config_path, ckpt_path, device="auto", use_action=None,
        flow_raft_model="large", flow_max_magnitude=20.0,
    ):
        self.config_path = Path(config_path)
        self.ckpt_path = Path(ckpt_path)
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else device
        if self.device == "auto":
            self.device = "cpu"
        if not self.config_path.exists():
            raise FileNotFoundError(f"SAFE detector config not found: {self.config_path}")
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"SAFE detector checkpoint not found: {self.ckpt_path}")

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        state_dict = torch.load(self.ckpt_path, map_location="cpu")
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        input_dim = _infer_safe_input_dim(state_dict)
        model_cfg = self.cfg.get("model", {})
        self.num_classes = _infer_safe_num_classes(state_dict, model_cfg)
        self.n_history_steps = int(model_cfg.get("n_history_steps", -1))
        model_name = str(model_cfg.get("name", "")).lower()
        self.model_name = model_name
        action_model_names = {
            "causal_transformerv2_ac", "causal_transformer_v2_ac", "transformerv2_ac"
        }
        visual_model_names = {
            "causal_transformer", "transformer", "causal_transformerv2", "transformerv2"
        }
        self.use_action = model_name in action_model_names
        if model_name not in action_model_names | visual_model_names:
            raise ValueError(
                "This rollout only supports TransformerV2 or TransformerV2-AC SAFE detectors; "
                f"config model.name={model_name!r}."
            )
        if use_action is not None and bool(use_action) != self.use_action:
            requested = "action-conditioned" if use_action else "visual-only"
            configured = "action-conditioned" if self.use_action else "visual-only"
            raise ValueError(
                f"Requested a {requested} SAFE detector, but config model.name={model_name!r} "
                f"selects a {configured} checkpoint. Use the matching config/checkpoint pair."
            )
        if self.use_action:
            from failure_prob.model.causal_transformerv2_ac import CausalTransformerModel

            action_weight = state_dict.get("action_encoder.weight")
            if action_weight is None or action_weight.ndim != 2:
                raise ValueError(
                    "Action-conditioned SAFE checkpoint is missing 'action_encoder.weight'."
                )
            # Saved training configs can retain dataset.dim_action=???. The
            # checkpoint contains the exact flattened per-observation width.
            model_cfg["action_input_dim"] = int(action_weight.shape[1])
        else:
            from failure_prob.model.causal_transformerv2 import CausalTransformerModel

        # The v1/v2 parameter layouts are checkpoint-compatible.  v2 adds the
        # online-DTW chunk API and replacement semantics for repeated matches.
        self.model = CausalTransformerModel(OmegaConf.create(self.cfg), input_dim)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()
        self.total_updates = 0
        dataset_cfg = self.cfg.get("dataset", {})
        v13_input = bool(dataset_cfg.get("rgb_reencoded_real_first_current_delta_pair", False))
        v14_input = bool(dataset_cfg.get("rgb_reencoded_real_pred_pair", False))
        flow_input = bool(dataset_cfg.get("rgb_reencoded_pred_flow_real_flow_pair", False))
        if sum((v13_input, v14_input, flow_input)) != 1:
            raise ValueError(
                "Set exactly one SAFE detector input mode: "
                "dataset.rgb_reencoded_real_first_current_delta_pair or "
                "dataset.rgb_reencoded_real_pred_pair or "
                "dataset.rgb_reencoded_pred_flow_real_flow_pair."
            )
        configured_encoder = str(dataset_cfg.get("real_latent_encoder", "")).lower()
        if configured_encoder != "vae":
            raise ValueError(
                "This rollout only supports VAE detector features; set "
                f"dataset.real_latent_encoder='vae', got {configured_encoder!r}."
            )
        self.real_latent_encoder = "vae"
        self.input_mode = (
            "rgb_reencoded_pred_flow_real_flow_pair" if flow_input else
            "rgb_reencoded_real_pred_pair" if v14_input else
            "rgb_reencoded_real_first_current_delta_pair"
        )
        self.uses_flow = flow_input
        self.token_layout = str(model_cfg.get("token_layout", "paired"))
        if self.token_layout not in {"paired", "dual_stream"}:
            raise ValueError(f"Unsupported SAFE token_layout={self.token_layout!r}")
        if self.token_layout == "dual_stream":
            if not self.use_action:
                raise ValueError("dual_stream SAFE checkpoints require causal_transformerv2_ac")
            if self.uses_flow:
                raise ValueError("dual_stream SAFE rollout currently supports RGB paired inputs, not flow inputs")
            self._dual_history = []
            self._dual_active = None
            self._dual_next_chunk_id = 0
        self.flow_raft_model = str(flow_raft_model)
        self.flow_max_magnitude = float(flow_max_magnitude)
        if self.uses_flow and self.flow_max_magnitude <= 0:
            raise ValueError("flow_max_magnitude must be positive")
        self._raft_model = None
        self._raft_preprocess = None
        self.input_dim = input_dim
        self.non_normal_streak = 0
        print(
            f"[safe_detector] loaded ckpt={self.ckpt_path} config={self.config_path} "
            f"input_dim={input_dim} num_classes={self.num_classes} input_mode={self.input_mode} "
            f"model={self.model_name} use_action={self.use_action} "
            f"token_layout={self.token_layout} "
            f"real_latent_encoder={self.real_latent_encoder} device={self.device}",
            flush=True,
        )

    def reset(self):
        self.total_updates = 0
        self.non_normal_streak = 0
        self.model.reset_cache()
        if self.token_layout == "dual_stream":
            self._dual_history = []
            self._dual_active = None
            self._dual_next_chunk_id = 0

    def _dual_finish_active_chunk(self):
        """Commit observed real tokens from the previous chunk to history."""
        if self._dual_active is None:
            return
        active = self._dual_active
        for index, real in enumerate(active["real"]):
            feature = self._dual_pair_feature(real, index, active)
            self._dual_history.append((feature, active["frame_actions"][index], active["chunk_id"]))
        self._dual_active = None

    def _dual_pair_feature(self, real, index, active):
        """Match the v13/v14 paired feature order used during SAFE training."""
        pred = active["pred"][index]
        if self.input_mode == "rgb_reencoded_real_pred_pair":
            return np.concatenate((real, pred), axis=-1)
        previous_real = active["real"][index - 1] if index > 0 and index - 1 < len(active["real"]) else np.zeros_like(real)
        previous_pred = active["pred"][index - 1] if index > 0 else np.zeros_like(pred)
        return np.concatenate((real, real - previous_real, pred, pred - previous_pred), axis=-1)

    def _dual_score_current_observation(self):
        active = self._dual_active
        if active is None or not active["real"]:
            raise RuntimeError("dual_stream has no active real observation")
        # Retain every prediction token for the active chunk. Unobserved real
        # slots are zeros; causal real-to-real masking prevents their use.
        active_features = []
        zero_real = np.zeros_like(active["pred"][0])
        for index in range(len(active["pred"])):
            real = active["real"][index] if index < len(active["real"]) else zero_real
            active_features.append(self._dual_pair_feature(real, index, active))
        all_features = [item[0] for item in self._dual_history] + active_features
        all_actions = [item[1] for item in self._dual_history] + list(active["frame_actions"])
        all_chunks = [item[2] for item in self._dual_history] + [active["chunk_id"]] * len(active_features)
        batch = {
            "features": torch.from_numpy(np.stack(all_features).astype(np.float32, copy=False)).unsqueeze(0).to(self.device),
            "action_vectors": torch.from_numpy(np.stack(all_actions).astype(np.float32, copy=False)).unsqueeze(0).to(self.device),
            "chunk_ids": torch.tensor(all_chunks, dtype=torch.long, device=self.device).unsqueeze(0),
        }
        output = self.model(batch)[0, len(self._dual_history) + len(active["real"]) - 1]
        failure = output[0] if self.num_classes <= 2 else 1.0 - output[0]
        return float(failure.item()), len(active["real"]) - 1

    def flow_feature_between(self, previous_obs, current_obs, vae_encoder):
        """Encode FlowWAM motion from one detector observation to the next.

        RAFT is invoked on the reconstructed T-shaped frame, exactly as in
        ``precompute_raft_vae_features.py``; its FlowWAM result is then split
        back into the VAE's three camera inputs. The caller uses a zero latent
        for its first observation, matching the offline cache convention.
        """
        if not self.uses_flow:
            raise RuntimeError("flow_feature_between called for a non-flow detector")
        if self._raft_model is None:
            # load SAFE's RAFT implementation by absolute path to avoid the
            # repository-order dependent import.
            raft_spec = importlib.util.spec_from_file_location(
                "safe_raft_module", "/home/jiaxin/src/SAFE/scripts/raft.py"
            )
            if raft_spec is None or raft_spec.loader is None:
                raise ImportError("cannot load SAFE RAFT module")
            raft_module = importlib.util.module_from_spec(raft_spec)
            raft_spec.loader.exec_module(raft_module)
            _infer_flow = raft_module._infer_flow
            _load_raft = raft_module._load_raft
            flow_to_bgr = raft_module.flow_to_bgr
            self._raft_model, self._raft_preprocess = _load_raft(
                self.flow_raft_model, torch.device(self.device)
            )
            self._raft_infer_flow = _infer_flow
            self._raft_flow_to_bgr = flow_to_bgr
        def to_tshape(obs):
            high_key, left_key, right_key = vae_encoder.cfg.obs_cam_keys
            high = _to_uint8_image(obs[high_key])
            target_h = high.shape[0] // 2
            target_w = high.shape[1] // 2
            left = _resize_obs_image(obs[left_key], target_h, target_w)
            right = _resize_obs_image(obs[right_key], target_h, target_w)
            return np.ascontiguousarray(np.vstack((np.hstack((left, right)), high)))

        previous_rgb = to_tshape(previous_obs)
        current_rgb = to_tshape(current_obs)
        if previous_rgb.shape != current_rgb.shape:
            raise ValueError(
                "T-shaped detector observation changed shape: "
                f"{previous_rgb.shape} vs {current_rgb.shape}"
            )
        flow = self._raft_infer_flow(
            cv2.cvtColor(previous_rgb, cv2.COLOR_RGB2BGR),
            cv2.cvtColor(current_rgb, cv2.COLOR_RGB2BGR),
            model=self._raft_model,
            preprocess=self._raft_preprocess,
            device=torch.device(self.device),
        )
        flow_bgr = self._raft_flow_to_bgr(flow, max_magnitude=self.flow_max_magnitude)
        flow_high, flow_left, flow_right = split_tshape_video(
            cv2.cvtColor(flow_bgr, cv2.COLOR_BGR2RGB)
        )
        high_key, left_key, right_key = vae_encoder.cfg.obs_cam_keys
        flow_obs = {
            high_key: flow_high,
            left_key: flow_left,
            right_key: flow_right,
        }
        return _latent_to_rows(
            vae_encoder.encode_obs_frames([flow_obs])
        ).astype(np.float32, copy=False)

    def begin_prediction_chunk(
        self, predicted_feature_rows, predicted_actions=None,
        predicted_flow_feature_rows=None,
    ):
        """Pass one complete predicted visual/action chunk to online Soft-DTW."""
        predicted = np.asarray(predicted_feature_rows, dtype=np.float32)
        if predicted.ndim != 3:
            raise ValueError(
                f"Predicted VAE features must be [T,rows,D], got {predicted.shape}"
            )
        predicted_tensor = torch.from_numpy(predicted).unsqueeze(0).to(self.device)
        predicted_flow_tensor = None
        if self.uses_flow:
            if predicted_flow_feature_rows is None:
                raise ValueError("Flow SAFE detector requires predicted flow VAE features")
            predicted_flow = np.asarray(predicted_flow_feature_rows, dtype=np.float32)
            if predicted_flow.shape != predicted.shape:
                raise ValueError(
                    "Predicted RGB/flow VAE feature shapes must match, got "
                    f"{predicted.shape} and {predicted_flow.shape}"
                )
            predicted_flow_tensor = torch.from_numpy(predicted_flow).unsqueeze(0).to(self.device)
        if self.use_action:
            if predicted_actions is None:
                raise ValueError("Action-conditioned SAFE detector requires predicted_actions")
            actions = np.asarray(predicted_actions)
            if actions.ndim == 3:
                # Policy-native [action_dim, chunk, inner_step] -> [steps, action_dim].
                actions = np.moveaxis(actions, 0, -1).reshape(-1, actions.shape[0])
            elif actions.ndim != 2:
                raise ValueError(
                    "Predicted actions must be [action_dim,chunk,inner_step] or "
                    f"[steps,action_dim], got {actions.shape}"
                )
            action_tensor = torch.from_numpy(
                actions.astype(np.float32, copy=False)
            ).unsqueeze(0).to(self.device)
            if self.token_layout == "dual_stream":
                self._dual_finish_active_chunk()
                base_dim = self.model.action_input_dim // self.model.actions_per_observation
                if actions.shape[-1] != base_dim:
                    raise ValueError(
                        f"Dual-stream action dim {actions.shape[-1]} differs from checkpoint action dim {base_dim}"
                    )
                required = len(predicted) * self.model.actions_per_observation
                if len(actions) < required:
                    actions = np.concatenate((actions, np.repeat(actions[-1:], required - len(actions), axis=0)))
                frame_actions = actions[:required].reshape(len(predicted), self.model.action_input_dim)
                self._dual_active = {
                    "pred": predicted.mean(axis=1),
                    "frame_actions": frame_actions.astype(np.float32, copy=False),
                    "real": [],
                    "chunk_id": self._dual_next_chunk_id,
                }
                self._dual_next_chunk_id += 1
                return
            self.model.begin_prediction_chunk(
                predicted_tensor, action_tensor,
                predicted_flow_latents=predicted_flow_tensor,
            )
        else:
            self.model.begin_prediction_chunk(
                predicted_tensor, predicted_flow_latents=predicted_flow_tensor,
            )

    def update_real_feature_rows(
        self, real_feature_rows, *, real_flow_feature_rows=None, use_dtw=False,
        dtw_window_size=2, soft_dtw_gamma=0.1,
    ):
        real = np.asarray(real_feature_rows, dtype=np.float32)
        if real.ndim != 2:
            raise ValueError(f"Real VAE features must be [rows,D], got {real.shape}")
        if self.token_layout == "dual_stream":
            if real_flow_feature_rows is not None:
                raise ValueError("dual_stream SAFE rollout does not support flow features")
            if self._dual_active is None:
                raise RuntimeError("Call begin_prediction_chunk before dual_stream real observations")
            if len(self._dual_active["real"]) >= len(self._dual_active["pred"]):
                # The detector may run more frequently than prediction frames;
                # retain the final prediction slot, matching fixed-rate v2.
                self._dual_active["real"][-1] = real.mean(axis=0).astype(np.float32, copy=False)
            else:
                self._dual_active["real"].append(real.mean(axis=0).astype(np.float32, copy=False))
            with torch.no_grad():
                failure_probability, aligned_index = self._dual_score_current_observation()
            self.total_updates += 1
            return {
                "score": failure_probability,
                "failure_probability": failure_probability,
                "normal_probability": 1.0 - failure_probability,
                "history_len": len(self._dual_history) + len(self._dual_active["real"]),
                "total_updates": int(self.total_updates),
                "feature_shape": tuple(real.shape),
                "feature_mask_valid": int(real.shape[0]),
                "aligned_prediction_index": aligned_index,
                "dtw_match_pred_idx": aligned_index,
                # Dual-stream uses its full prediction chunk as attention
                # context rather than selecting a DTW endpoint.
                "alignment_confidence": 1.0,
                "alignment_cost": 0.0,
                "diverged": False,
            }
        with torch.no_grad():
            real_flow_tensor = None
            if self.uses_flow:
                if real_flow_feature_rows is None:
                    raise ValueError("Flow SAFE detector requires real flow VAE features")
                real_flow = np.asarray(real_flow_feature_rows, dtype=np.float32)
                if real_flow.shape != real.shape:
                    raise ValueError(
                        "Real RGB/flow VAE feature shapes must match, got "
                        f"{real.shape} and {real_flow.shape}"
                    )
                real_flow_tensor = torch.from_numpy(real_flow).unsqueeze(0).unsqueeze(0).to(self.device)
            aligned = self.model.observe_real_latent(
                torch.from_numpy(real).unsqueeze(0).unsqueeze(0).to(self.device),
                real_flow_latent=real_flow_tensor,
                use_dtw=bool(use_dtw),
                dtw_window_size=int(dtw_window_size),
                soft_dtw_gamma=float(soft_dtw_gamma),
            )
        self.total_updates += 1
        failure_probability = float(aligned.failure_probability.item())
        return {
            "score": failure_probability,
            "failure_probability": failure_probability,
            "normal_probability": float(aligned.confidence.item()),
            "history_len": int(self.model._cache_position),
            "total_updates": int(self.total_updates),
            "feature_shape": tuple(real.shape),
            "feature_mask_valid": int(real.shape[0]),
            "aligned_prediction_index": int(aligned.aligned_prediction_index.item()),
            "dtw_match_pred_idx": int(aligned.aligned_prediction_index.item()),
            "alignment_confidence": float(aligned.alignment_confidence.item()),
            "alignment_cost": float(aligned.alignment_cost.item()),
            "diverged": bool(aligned.diverged.item()),
        }


class V25OnsetDetector:
    """Online adapter for V25 pH or V26 intervention onset heads.

    A detector token is exactly the training feature ``[real_t, pred_t]``.
    Input representation is recovered from the checkpoint config: legacy
    repeated chunks, observation-local action groups, or pure visual input.
    """
    def __init__(self, run_dir, checkpoint="model_best.ckpt", horizon=4, device="auto"):
        self.run_dir = Path(run_dir)
        config_path = self.run_dir / "config.yaml"
        checkpoint = Path(checkpoint)
        self.ckpt_path = checkpoint if checkpoint.is_absolute() else self.run_dir / checkpoint
        if not config_path.is_file() or not self.ckpt_path.is_file():
            raise FileNotFoundError(f"Onset detector config/checkpoint missing: {config_path}, {self.ckpt_path}")
        self.cfg = OmegaConf.load(config_path)
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else device)
        if str(self.device) == "auto": self.device = torch.device("cpu")
        state = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        state = state.get("model_state_dict", state) if isinstance(state, dict) else state
        action_weight = state.get("action_encoder.weight")
        self.action_dim = int(action_weight.shape[1]) if action_weight is not None else 0
        self.action_input_mode = str(
            getattr(self.cfg.model, "action_input_mode", "chunk")
        ).lower()
        if self.action_input_mode not in {"chunk", "local", "none"}:
            raise ValueError(f"Unsupported action_input_mode={self.action_input_mode!r}")
        self.use_action = bool(getattr(self.cfg.model, "use_action", False))
        if self.use_action != bool(self.action_dim):
            raise ValueError(
                "Checkpoint/config action mismatch: model.use_action="
                f"{self.use_action}, action_encoder={'present' if self.action_dim else 'missing'}"
            )
        if self.action_input_mode == "none" and self.use_action:
            raise ValueError("action_input_mode=none cannot have an action encoder")
        self.action_stats = self._load_action_normalization() if self.use_action else None
        encoded_feature_dim = int(state["input_proj.1.weight"].shape[1])
        pool_area = (int(self.cfg.model.spatial_pool_height)
                     * int(self.cfg.model.spatial_pool_width))
        if encoded_feature_dim % pool_area:
            raise ValueError(
                f"Checkpoint encoded feature dim {encoded_feature_dim} is not divisible "
                f"by spatial pool area {pool_area}"
            )
        # get_model receives the per-spatial-row feature width. input_proj
        # receives this width after spatial pooling forms pool_area blocks.
        self.feature_dim = encoded_feature_dim // pool_area
        if self.use_action:
            self.cfg.model.action_input_dim = self.action_dim
        self.model = get_model(self.cfg, self.feature_dim).to(self.device)
        self.model.load_state_dict(state, strict=True); self.model.eval()
        self.horizons = tuple(int(x) for x in self.cfg.train.onset_horizons)
        self.target_mode = str(getattr(self.cfg.train, "onset_target_mode", None) or "v25_horizon")
        self.is_v26 = self.target_mode == "intervention_window_v26"
        if self.is_v26:
            if len(self.horizons) != 1:
                raise ValueError(f"V26 requires one onset head, got {self.horizons}")
            # V26's only logit is an intervention-window probability.  The
            # command-line --onset_horizon is intentionally ignored here so a
            # normal V25 default (--onset_horizon 4) remains usable.
            self.horizon, self.horizon_index = self.horizons[0], 0
            self.head_name = "intervention"
        else:
            if horizon not in self.horizons:
                raise ValueError(f"V25 horizon {horizon} unavailable; checkpoint has {self.horizons}")
            self.horizon, self.horizon_index = int(horizon), self.horizons.index(int(horizon))
            self.head_name = f"p{self.horizon}"
        # V25 is trained on random 32-token windows, so recreate that online.
        # V26 is trained on complete trajectories (train_window_steps=0): keep
        # its full observed history rather than silently changing its position
        # range and attention context to 32 tokens.
        configured_window = int(getattr(self.cfg.dataset, "train_window_steps", 0) or 0)
        self.max_online_steps = configured_window if (self.is_v26 or configured_window > 0) else 32
        if self.max_online_steps < 0:
            raise ValueError("Onset detector train_window_steps must be non-negative")
        self.input_mode, self.uses_flow = "rgb_reencoded_real_pred_pair", False
        self._instruction_tokenizer = self._instruction_encoder = None
        self._instruction_manifest = None
        self.reset()
        window_name = self.max_online_steps if self.max_online_steps else "full"
        print(f"[onset] mode={self.target_mode} ckpt={self.ckpt_path} {self.head_name} "
              f"action={self.action_input_mode}:{self.action_dim} row_feature_dim={self.feature_dim} window={window_name}", flush=True)

    def _load_action_normalization(self):
        kind = str(getattr(self.cfg.model, "action_normalization", "none"))
        if kind == "none":
            return None
        if kind != "train_zscore":
            raise ValueError(f"Unsupported action_normalization={kind!r}")
        path = self.run_dir / "action_normalization.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing action normalization artifact: {path}")
        payload = json.loads(path.read_text())
        mean = np.asarray(payload.get("mean"), dtype=np.float32)
        std = np.asarray(payload.get("std"), dtype=np.float32)
        if (payload.get("kind") != kind or mean.ndim != 1
                or std.shape != mean.shape or np.any(std <= 0)):
            raise ValueError(f"Invalid action normalization artifact: {path}")
        return mean, std

    def _normalize_action_vector(self, vector):
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.size > self.action_dim:
            raise ValueError(
                f"Action width {vector.size} exceeds checkpoint width {self.action_dim}"
            )
        if self.action_stats is not None:
            mean, std = self.action_stats
            if vector.size > len(mean):
                raise ValueError("Action normalization statistics are narrower than action input")
            vector = (vector - mean[:vector.size]) / std[:vector.size]
        return np.pad(vector, (0, self.action_dim - vector.size))

    @staticmethod
    def _action_chunk_to_steps(action):
        """Match SAFE's latent-pair loader action layout conversion exactly."""
        action = np.asarray(action)
        if action.ndim == 3:
            return np.moveaxis(action, 0, -1).reshape(-1, action.shape[0])
        if action.ndim == 2:
            return action
        if action.ndim < 2:
            raise ValueError(f"Expected action chunk with at least 2 dimensions, got {action.shape}")
        return action.reshape(-1, action.shape[-1])

    def _local_action_vectors(self, action, prediction_frames):
        steps = self._action_chunk_to_steps(action)
        if len(steps) == 0:
            raise ValueError("Candidate action chunk is empty")
        group_size = int(self.cfg.model.actions_per_observation)
        vectors = []
        for local_step in range(prediction_frames):
            group = steps[local_step * group_size:(local_step + 1) * group_size]
            if len(group) == 0:
                group = steps[-1:]
            if len(group) < group_size:
                group = np.concatenate(
                    (group, np.repeat(group[-1:], group_size - len(group), axis=0)), axis=0
                )
            vectors.append(self._normalize_action_vector(group.reshape(-1)))
        return np.stack(vectors).astype(np.float32, copy=False)

    def reset(self):
        self.features, self.actions, self.chunk_ids = [], [], []
        self.active_prediction, self.active_actions, self.active_chunk = None, None, 0
        self.active_real_count = self.total_updates = self.non_normal_streak = 0
        self.instruction_embedding = None

    def set_instruction(self, prompt):
        """Load the exact frozen T5 vector used by V25 training."""
        if not self.model.use_instruction:
            return
        cache_dir = Path(str(self.cfg.dataset.instruction_embedding_cache_dir))
        key = hashlib.sha256(str(prompt).encode("utf-8")).hexdigest()
        path = cache_dir / f"{key}.pt"
        if not path.is_file():
            self._encode_and_cache_instruction(str(prompt), cache_dir, path)
        embedding = torch.load(path, map_location=self.device, weights_only=True).float()
        expected = int(self.model.instruction_embedding_dim)
        if embedding.ndim != 1 or embedding.numel() != expected:
            raise ValueError(f"V25 instruction embedding at {path} must be [{expected}], got {tuple(embedding.shape)}")
        self.instruction_embedding = embedding.unsqueeze(0)

    def _encode_and_cache_instruction(self, prompt, cache_dir, path):
        """Reproduce precompute_t5_instruction_embeddings.py for a new prompt."""
        manifest_path = cache_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"V25 instruction cache manifest missing: {manifest_path}")
        if self._instruction_manifest is None:
            self._instruction_manifest = json.loads(manifest_path.read_text())
        metadata = self._instruction_manifest
        encoder_path = metadata.get("encoder")
        max_length = int(metadata.get("max_length", 64))
        if not encoder_path:
            raise ValueError(f"Instruction manifest has no encoder path: {manifest_path}")
        if self._instruction_encoder is None:
            from transformers import AutoTokenizer, T5EncoderModel
            self._instruction_tokenizer = AutoTokenizer.from_pretrained(encoder_path, local_files_only=True)
            self._instruction_encoder = T5EncoderModel.from_pretrained(
                encoder_path, local_files_only=True
            ).to(self.device).eval()
        with torch.inference_mode():
            tokens = self._instruction_tokenizer(
                [prompt], padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )
            tokens = {name: value.to(self.device) for name, value in tokens.items()}
            hidden = self._instruction_encoder(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden)
            embedding = ((hidden * mask).sum(1) / mask.sum(1).clamp_min(1))[0].float().cpu().contiguous()
        cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save(embedding, path)
        metadata.setdefault("entries", {})[path.stem] = {
            "instruction": prompt, "dimension": int(embedding.numel()),
        }
        manifest_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
        print(f"[v25] cached unseen instruction embedding: {path}", flush=True)

    def begin_prediction_chunk(self, predicted_feature_rows, predicted_actions=None, **_):
        pred = np.asarray(predicted_feature_rows, dtype=np.float32)
        if pred.ndim != 3: raise ValueError(f"V25 predicted features must be [T,R,D], got {pred.shape}")
        self.active_actions = None
        if self.use_action:
            if predicted_actions is None:
                raise ValueError("Action-conditioned onset detector requires candidate policy actions")
            if self.action_input_mode == "local":
                self.active_actions = self._local_action_vectors(predicted_actions, len(pred))
            else:  # legacy full candidate chunk, repeated for each observation.
                flat = self._action_chunk_to_steps(predicted_actions).reshape(-1)
                action_vector = self._normalize_action_vector(flat)
                self.active_actions = np.repeat(action_vector[None], len(pred), axis=0)
        if self.max_online_steps and len(pred) > self.max_online_steps:
            raise ValueError(
                f"Onset prediction chunk has {len(pred)} frames, exceeding its online "
                f"training window {self.max_online_steps}; cannot preserve full chunk context."
            )
        self.active_prediction, self.active_real_count = pred, 0
        self.active_chunk += 1

    @torch.no_grad()
    def update_real_feature_rows(self, real_feature_rows, **_):
        if self.active_prediction is None: raise RuntimeError("Call begin_prediction_chunk before V25 update")
        real = np.asarray(real_feature_rows, dtype=np.float32)
        index = min(self.active_real_count, len(self.active_prediction) - 1)
        pred = self.active_prediction[index]
        if real.shape != pred.shape: raise ValueError(f"V25 real/pred feature shape mismatch: {real.shape} vs {pred.shape}")
        feature = np.concatenate((real, pred), axis=-1)
        if feature.shape[-1] != self.feature_dim: raise ValueError(f"V25 feature dim {feature.shape[-1]} != checkpoint {self.feature_dim}")
        self.features.append(feature)
        if self.active_actions is not None:
            self.actions.append(self.active_actions[index])
        self.chunk_ids.append(self.active_chunk)
        self.active_real_count += 1; self.total_updates += 1

        # ``prediction_context=chunk`` was used to train V25.  Under that
        # topology, a real token may attend to *every* imagined frame in its
        # current policy chunk, not only the imagined frames whose matching
        # real observation has already arrived.  Keep observed real pairs in
        # ``self.features``, then materialize the unseen real slots as zeros
        # for this forward pass.  They are causally invisible to the current
        # real query, while their prediction-side tokens remain available.
        #
        # Do not commit these placeholders: a later observation replaces its
        # own slot with the actual real feature, and an interrupted chunk
        # retains only the prefix that was genuinely executed.
        observed = self.active_real_count
        prior_length = len(self.features) - observed
        rows, predicted_dim = self.active_prediction.shape[1:]
        paired_dim = self.feature_dim
        half_dim = paired_dim // 2
        if paired_dim % 2 or predicted_dim != half_dim:
            raise ValueError(
                f"Invalid V25 paired feature shape {self.active_prediction.shape}; "
                f"expected prediction width {half_dim} for paired width {paired_dim}"
            )
        current_features = np.zeros(
            (len(self.active_prediction), rows, paired_dim), dtype=np.float32
        )
        current_features[..., half_dim:] = self.active_prediction
        # The observed prefix already contains the exact [real, prediction]
        # pairs.  Copying it also guards against a future change in alignment.
        current_features[:observed] = np.stack(self.features[prior_length:])
        # Reserve enough of the training-sized window for the *entire*
        # prediction chunk.  A V26 full-trajectory model has no window cap.
        # This keeps current real tokens connected to all imagined chunk tokens.
        retained_prior = (
            prior_length if not self.max_online_steps
            else min(prior_length, max(0, self.max_online_steps - len(current_features)))
        )
        history_start = prior_length - retained_prior
        batch_features = np.concatenate(
            (np.stack(self.features[history_start:prior_length]) if retained_prior else np.empty((0, rows, paired_dim), np.float32),
             current_features), axis=0,
        )
        batch_chunk_ids = np.asarray(
            self.chunk_ids[history_start:prior_length] + [self.active_chunk] * len(self.active_prediction),
            dtype=np.int64,
        )
        batch = {
            "features": torch.from_numpy(batch_features).unsqueeze(0).to(self.device),
            "feature_masks": torch.ones((1, len(batch_features), rows), device=self.device),
            "valid_masks": torch.ones((1, len(batch_features)), device=self.device),
            "chunk_ids": torch.from_numpy(batch_chunk_ids).unsqueeze(0).to(self.device),
        }
        if self.active_actions is not None:
            batch_actions = np.concatenate(
                (np.stack(self.actions[history_start:prior_length]) if retained_prior else np.empty((0, self.action_dim), np.float32),
                 self.active_actions), axis=0,
            )
            batch["action_vectors"] = torch.from_numpy(batch_actions).unsqueeze(0).to(self.device)
        if self.model.use_instruction:
            if self.instruction_embedding is None:
                raise RuntimeError("Call V25OnsetDetector.set_instruction(prompt) after reset")
            batch["instruction_embedding"] = self.instruction_embedding
        score_index = retained_prior + observed - 1
        score = float(torch.sigmoid(self.model(batch)["onset_logits"][0, score_index, self.horizon_index]).item())
        return {"score": score, "failure_probability": score, "normal_probability": 1.0-score,
                "history_len": len(self.features), "model_sequence_length": len(batch_features),
                "total_updates": self.total_updates,
                "aligned_prediction_index": index, "dtw_match_pred_idx": index,
                "alignment_confidence": 1.0, "alignment_cost": 0.0, "diverged": False,
                "feature_mask_valid": int(feature.shape[0])}


def execute_action_chunk_safe(
    task_env,
    action,
    init_eef_pose,
    prompt,
    format_obs_fn,
    start_frame_idx=0,
    safe_detector_result=None,
    safe_detector=None,
    vae_encoder=None,
    pred_frames=None,
    stop_on_safe_detection=False,
    mismatch_log_prefix=None,
    rollout_log_prefix=None,
    detector_frame_history=None,
    safe_detector_threshold=0.5,
    detector_stop_count=1,
    safe_detector_observation_interval_actions=4,
    safe_detector_use_dtw=False,
    dtw_window_size=2,
    soft_dtw_gamma=0.1,
    max_env_steps=None,
    replan_cooldown_actions_remaining=0,
):
    action = np.asarray(action)
    assert action.shape[2] % 4 == 0
    action_per_frame = action.shape[2] // 4

    def rollout_log(message):
        if rollout_log_prefix:
            print(f"{rollout_log_prefix} {message}", flush=True)

    latent_detector_history = detector_frame_history if detector_frame_history is not None else []
    detector_history_start = len(latent_detector_history)
    detected_mismatch = {"result": None, "pred_index": None}
    safe_detector_threshold = float(safe_detector_threshold)
    if not 0.0 <= safe_detector_threshold <= 1.0:
        raise ValueError("safe_detector_threshold must be in [0, 1]")
    detector_stop_count = int(detector_stop_count)
    if detector_stop_count < 1:
        raise ValueError("detector_stop_count must be at least 1")
    cooldown_remaining = int(replan_cooldown_actions_remaining)
    if cooldown_remaining < 0:
        raise ValueError("replan_cooldown_actions_remaining must be non-negative")
    safe_detector_observation_interval_actions = int(
        safe_detector_observation_interval_actions
    )
    if safe_detector_observation_interval_actions < 1:
        raise ValueError(
            "safe_detector_observation_interval_actions must be at least 1"
        )
    dtw_window_size = int(dtw_window_size)
    if dtw_window_size < 1:
        raise ValueError("dtw_window_size must be at least 1")
    soft_dtw_gamma = float(soft_dtw_gamma)
    if soft_dtw_gamma <= 0:
        raise ValueError("soft_dtw_gamma must be positive")

    def encode_rgb_frame(frame):
        if vae_encoder is None:
            raise ValueError("RGB-reencoded VAE SAFE detector requires a VAE encoder.")
        return _latent_to_rows(
            vae_encoder.encode_obs_frames([frame])
        ).astype(np.float32, copy=False)

    def update_detector(real_obs_prefix):
        if safe_detector is None:
            return None
        frame_idx = len(real_obs_prefix or []) - 1
        if frame_idx < 0:
            raise ValueError("SAFE detector requires a real observation frame.")
        real_feature = encode_rgb_frame(real_obs_prefix[-1])
        if safe_detector.uses_flow:
            # Cache convention: source frame has no predecessor and therefore
            # gets an all-zero VAE flow feature.  Subsequent flow is measured
            # over detector observations (not policy KV-cache observations).
            real_flow_feature = (
                np.zeros_like(real_feature)
                if frame_idx == 0
                else safe_detector.flow_feature_between(
                    real_obs_prefix[-2], real_obs_prefix[-1], vae_encoder
                )
            )
        else:
            real_flow_feature = None
        result = safe_detector.update_real_feature_rows(
            real_feature,
            real_flow_feature_rows=real_flow_feature,
            use_dtw=safe_detector_use_dtw,
            dtw_window_size=dtw_window_size,
            soft_dtw_gamma=soft_dtw_gamma,
        )
        if result["failure_probability"] > safe_detector_threshold:
            safe_detector.non_normal_streak += 1
        else:
            safe_detector.non_normal_streak = 0
        result["non_normal_streak"] = int(safe_detector.non_normal_streak)
        result["detector_stop_count"] = detector_stop_count
        latent_detector_history.append({
            "model_version": "v26" if safe_detector.is_v26 else "v25",
            "onset_target_mode": safe_detector.target_mode,
            "onset_head": safe_detector.head_name,
            "onset_horizon": None if safe_detector.is_v26 else int(safe_detector.horizon),
            "onset_probability": float(result["score"]),
            "comparison": ">",
            "above_threshold": bool(result["score"] > safe_detector_threshold),
            "replan": False,
            "replan_suppressed_by_cooldown": False,
            "cooldown_actions_remaining": int(cooldown_remaining),
            "global_update": int(len(latent_detector_history) + 1),
            "frame": int(frame_idx),
            "action_step": int(len(executed_steps)),
            "observation_interval_actions": safe_detector_observation_interval_actions,
            "score": float(result["score"]),
            "failure_probability": float(result["failure_probability"]),
            "normal_probability": float(result["normal_probability"]),
            "aligned_prediction_index": int(result["aligned_prediction_index"]),
            "dtw_match_pred_idx": int(result["dtw_match_pred_idx"]),
            "threshold": safe_detector_threshold,
            "safe_detector_threshold": safe_detector_threshold,
            "non_normal_streak": int(result["non_normal_streak"]),
            "detector_stop_count": detector_stop_count,
            "safe_detector_use_dtw": bool(safe_detector_use_dtw),
            "dtw_window_size": dtw_window_size,
            "soft_dtw_gamma": soft_dtw_gamma,
            "alignment_confidence": float(result["alignment_confidence"]),
            "alignment_cost": float(result["alignment_cost"]),
            "diverged": bool(result["diverged"]),
            "history_len": int(result["history_len"]),
            "total_updates": int(result["total_updates"]),
            "feature_mask_valid": int(result["feature_mask_valid"]),
            "input_mode": safe_detector.input_mode,
        })
        rollout_log(
            f"safe_detector_{safe_detector.head_name}_{safe_detector.input_mode} "
            f"frame_idx={frame_idx} failure_probability={result['score']:.6e} "
            f"threshold={safe_detector_threshold:.6f} "
            f"non_normal_streak={result['non_normal_streak']}/{detector_stop_count} "
            f"alignment_mode={'soft_dtw' if safe_detector_use_dtw else 'hard'} "
            f"aligned_prediction_index={result['aligned_prediction_index']} "
            f"history_len={result['history_len']}"
        )
        return result

    def stop_for_safe_detector(result, mismatch_pred_index=0):
        if result is None:
            return None
        if result["failure_probability"] <= safe_detector_threshold:
            return None
        if result["non_normal_streak"] < detector_stop_count:
            rollout_log(
                f"safe_detector non-normal streak={result['non_normal_streak']}/"
                f"{detector_stop_count}; continue execution"
            )
            return None
        if not stop_on_safe_detection:
            rollout_log(
                f"safe_detector failure_probability={result['failure_probability']:.6f} "
                f"> threshold={safe_detector_threshold:.6f}; "
                "detection-only mode, continue execution"
            )
            return None
        if cooldown_remaining > 0:
            if latent_detector_history:
                latent_detector_history[-1]["replan_suppressed_by_cooldown"] = True
                latent_detector_history[-1]["cooldown_actions_remaining"] = int(cooldown_remaining)
            rollout_log(
                f"safe_detector failure_probability={result['failure_probability']:.6f} "
                f"> threshold={safe_detector_threshold:.6f}, but replan cooldown has "
                f"{cooldown_remaining} action(s) remaining; continue execution"
            )
            return None
        detected_mismatch["result"] = result
        detected_mismatch["pred_index"] = mismatch_pred_index
        if latent_detector_history:
            latent_detector_history[-1]["replan"] = True
        # Keep the detector streak across chunk boundaries. It is reset only
        # by a genuinely normal detector frame.
        rollout_log(
            f"safe_detector failure_probability={result['failure_probability']:.6f} "
            f"> threshold={safe_detector_threshold:.6f}; replan with policy"
        )
        obs = format_obs_fn(task_env.get_obs(), prompt)
        if mismatch_log_prefix:
            print(
                f"{mismatch_log_prefix} safe_detector "
                f"failure_probability={result['failure_probability']:.6f} "
                f"threshold={safe_detector_threshold:.6f} "
                f"history_len={result['history_len']}",
                flush=True,
            )
        rollout_log(
            "return stop_on_safe_detector "
            f"executed_steps={len(executed_steps)} key_frames=1 "
            f"mismatch_pred_index={mismatch_pred_index} "
            f"score={result['score']:.6f}"
        )
        return {
            "executed_steps": [],
            "key_frame_list": [obs],
            "mismatch": True,
            "mismatch_pred_index": mismatch_pred_index,
            "safe_detector_mismatch": True,
            "safe_detector_score": result["score"],
            "safe_detector_history_len": result["history_len"],
            "safe_detector_normal_probability": result["normal_probability"],
            "safe_detector_threshold": safe_detector_threshold,
            "detector_stop_count": detector_stop_count,
            "detector_non_normal_streak": result["non_normal_streak"],
            "dtw_match_pred_idx": result["dtw_match_pred_idx"],
            "safe_detector_frame_history": list(latent_detector_history[detector_history_start:]),
            "env_success": bool(task_env.eval_success),
            "replan_cooldown_actions_remaining": int(cooldown_remaining),
        }

    executed_steps = []
    executed_ee_steps = []
    key_frame_list = [format_obs_fn(task_env.get_obs(), prompt)]
    # Policy KV cache observations retain the policy-native fixed cadence in
    # ``key_frame_list``. Detector observations deliberately use an
    # independent cadence so detector compute need not match policy sampling.
    # V25 training stores only post-action real observations. The chunk-boundary
    # condition frame is used by the policy, but is not a V25 detector token.
    is_v25 = isinstance(safe_detector, V25OnsetDetector)
    detector_observation_list = [] if is_v25 else [key_frame_list[0]]
    if safe_detector is not None:
        pred_source = list(pred_frames or [])
        if not pred_source:
            raise ValueError("SAFE detector requires decoded policy RGB frames.")
        if is_v25:
            # Offline rgb-reencoded caches use pred_frame_start=1: the first
            # executed real observation aligns to imagined frame 1, not the
            # boundary condition frame 0.
            if len(pred_source) < 2:
                raise ValueError("V25 requires an initial condition and at least one predicted action frame")
            pred_source = pred_source[1:]
        predicted_features = [encode_rgb_frame(frame) for frame in pred_source]
        if any(feature.shape != predicted_features[0].shape for feature in predicted_features):
            raise ValueError("SAFE detector predicted VAE feature shapes changed within a chunk")
        # This resets DTW alignment state for the new chunk while preserving
        # the Transformer history, so match indices are always chunk-local.
        if safe_detector.uses_flow:
            predicted_flow_features = [np.zeros_like(predicted_features[0])]
            predicted_flow_features.extend(
                safe_detector.flow_feature_between(previous, current, vae_encoder)
                for previous, current in zip(pred_source[:-1], pred_source[1:])
            )
            if len(predicted_flow_features) != len(predicted_features):
                raise RuntimeError("Predicted RGB and flow sequence lengths differ")
        else:
            predicted_flow_features = None
        safe_detector.begin_prediction_chunk(
            np.stack(predicted_features, axis=0),
            predicted_actions=action if safe_detector.use_action else None,
            predicted_flow_feature_rows=(
                np.stack(predicted_flow_features, axis=0)
                if predicted_flow_features is not None else None
            ),
        )
        if not is_v25:
            safe_detector_result = update_detector(detector_observation_list)
            stopped = stop_for_safe_detector(safe_detector_result, mismatch_pred_index=0)
            if stopped is not None:
                return stopped
    # rollout_log(
    #     "begin "
    #     f"action_shape={tuple(action.shape)} start_frame_idx={start_frame_idx} "
    #     f"action_per_frame={action_per_frame} pred_frames={len(pred_frames) if pred_frames else 0} "
    #     f"safe_score={safe_detector_result.get('score') if safe_detector_result else None}"
    # )

    i = start_frame_idx
    j = 0
    total_i = action.shape[1]
    total_j = action.shape[2]

    while True:
        # The old implementation repeated ``last_raw_step`` until the aligned
        # prediction video ended.  Prediction latents now keep their native
        # length, so video length is no longer a valid action-loop boundary.
        # End this policy chunk as soon as its action tensor is exhausted.
        if i >= total_i:
            break
        if max_env_steps is not None and int(task_env.take_action_cnt) >= int(max_env_steps):
            rollout_log(
                f"return step_limit take_action_cnt={int(task_env.take_action_cnt)} "
                f"max_env_steps={int(max_env_steps)}"
            )
            break
        raw_action_step = action[:, i, j].flatten()

        executed_steps.append(raw_action_step)
        ee_action_step = action_step_to_ee_action(raw_action_step, init_eef_pose)
        executed_ee_steps.append(np.asarray(ee_action_step).copy())
        task_env.take_action(ee_action_step, action_type='ee')
        if cooldown_remaining > 0:
            cooldown_remaining -= 1

        policy_observation = None
        # ``action_per_frame`` is intentionally action.shape[2] // 4 above:
        # for RoboTwin it is 16 // 4 = 4 low-level actions per real RGB.
        if (j + 1) % action_per_frame == 0:
            policy_observation = format_obs_fn(task_env.get_obs(), prompt)
            key_frame_list.append(policy_observation)

        # Sample and evaluate detector observations at its own action-step
        # cadence. Reuse the policy observation if both schedules coincide.
        if (
            safe_detector is not None
            and len(executed_steps) % safe_detector_observation_interval_actions == 0
        ):
            detector_observation_list.append(
                policy_observation
                if policy_observation is not None
                else format_obs_fn(task_env.get_obs(), prompt)
            )
            safe_detector_result = update_detector(detector_observation_list)
            stopped = stop_for_safe_detector(
                safe_detector_result,
                mismatch_pred_index=safe_detector_result["aligned_prediction_index"],
            )
            if stopped is not None:
                stopped["executed_steps"] = list(executed_steps)
                stopped["executed_ee_steps"] = list(executed_ee_steps)
                # Do not promote a detector-only observation into the policy
                # cache sequence; policy cache cadence remains fixed.
                stopped["key_frame_list"] = list(key_frame_list)
                return stopped

        if (j + 1) % action_per_frame == 0:
            if task_env.eval_success:
                rollout_log(
                    "return env_success "
                    f"executed_steps={len(executed_steps)} key_frames={len(key_frame_list)}"
                )
                break

        j += 1
        if j >= total_j:
            j = 0
            i += 1

    mismatch_result = detected_mismatch["result"]
    reported_detector_result = mismatch_result or safe_detector_result
    has_detector_mismatch = mismatch_result is not None
    return {
        "executed_steps": executed_steps,
        "executed_ee_steps": executed_ee_steps,
        "key_frame_list": key_frame_list,
        "mismatch": has_detector_mismatch,
        "mismatch_pred_index": detected_mismatch["pred_index"],
        "safe_detector_mismatch": has_detector_mismatch,
        "safe_detector_score": reported_detector_result.get("score") if reported_detector_result else None,
        "safe_detector_history_len": (
            reported_detector_result.get("history_len") if reported_detector_result else None
        ),
        "safe_detector_normal_probability": (
            reported_detector_result.get("normal_probability") if reported_detector_result else None
        ),
        "safe_detector_threshold": safe_detector_threshold,
        "dtw_match_pred_idx": (
            reported_detector_result.get("dtw_match_pred_idx") if reported_detector_result else None
        ),
        "safe_detector_frame_history": list(latent_detector_history[detector_history_start:]),
        "replan_cooldown_actions_remaining": int(cooldown_remaining),
        "env_success": bool(task_env.eval_success),
    }


def add_title_bar(img, text, font_scale=0.8, thickness=2):
    """Add a black title bar with text above the image"""
    h, w, _ = img.shape
    bar_height = 40
    
    # Create black background bar
    title_bar = np.zeros((bar_height, w, 3), dtype=np.uint8)
    
    # Calculate text position to center it
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    text_x = (w - text_w) // 2
    text_y = (bar_height + text_h) // 2 - 5
    
    cv2.putText(title_bar, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 
                font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    
    return np.vstack([title_bar, img])

def quaternion_to_euler(quat):
    """
    Convert quaternion to Euler angles (roll, pitch, yaw)
    quat: [rx, ry, rz, rw] format
    Return: [roll, pitch, yaw] (radians)
    """
    # scipy uses [x, y, z, w] format
    rotation = R.from_quat(quat)
    euler = rotation.as_euler('xyz', degrees=False)  # returns [roll, pitch, yaw]
    return euler


def align_seq_length(short_seq, target_len):
    """
    线性插值生成图像，将短序列平滑对齐到 target_len

    这里不负责做像素反归一化。策略输出的视频帧可能仍处于
    [0, 1] 或 [-1, 1] 浮点值域，如果在这里直接 clip 到 [0, 255]
    再转 uint8，会把大部分像素压成 0，最终可视化黑屏。

    因此这里仅保持原始值域做重采样；真正转成可显示 uint8 的逻辑
    交给下游 pred_frame_to_obs / save_comparison_video。
    :param short_seq: 原图序列 list[BGR/RGB np.array]
    :param target_len: 目标总帧数
    :return: 插值后新序列
    """
    orig_len = len(short_seq)
    if orig_len == target_len:
        return short_seq.copy()
    if orig_len == 0:
        return []
    if orig_len == 1:
        return [short_seq[0].copy() for _ in range(target_len)]

    if isinstance(short_seq[0], dict):
        indices = np.linspace(0, orig_len - 1, num=target_len).round().astype(int)
        indices = np.clip(indices, 0, orig_len - 1)
        return [short_seq[int(i)] for i in indices]

    orig_x = np.arange(orig_len)
    target_x = np.linspace(0, orig_len - 1, num=target_len)

    new_seq = []
    for x in target_x:
        left_idx = int(np.floor(x))
        right_idx = min(left_idx + 1, orig_len - 1)
        t = x - left_idx
        src_left = np.asarray(short_seq[left_idx])
        src_right = np.asarray(short_seq[right_idx])
        img_left = src_left.astype(np.float32)
        img_right = src_right.astype(np.float32)
        interp_img = (1 - t) * img_left + t * img_right
        if np.issubdtype(src_left.dtype, np.integer) and np.issubdtype(src_right.dtype, np.integer):
            interp_img = np.rint(interp_img)
            info = np.iinfo(src_left.dtype)
            interp_img = np.clip(interp_img, info.min, info.max).astype(src_left.dtype)
        else:
            interp_img = interp_img.astype(np.float32, copy=False)
        new_seq.append(interp_img)

    # print(f"【序列插值对齐】原长度{orig_len} → 目标长度{target_len}，图像线性插值完成")
    return new_seq


def save_comparison_video(real_obs_list, imagined_video, save_path, fps=15, comparison_chunks=None):
    """
    生成可视化对比视频：
    上半部分：真实仿真画面（顶视相机+左右手腕相机横向拼接）
    下半部分：Policy 模型预测的未来想象视频
    新增逻辑：预测图像序列长度自动对齐真实观测帧数，长短序列均匀重采样匹配
    Args:
        real_obs_list: 每一步真实观测字典列表，含三路RGB图像
        imagined_video: Policy 预测的多帧想象画面
        save_path: 输出mp4路径
        fps: 视频帧率
    """
    if not real_obs_list:
        return

    def to_uint8(img):
        img = np.asarray(img)
        if img.dtype != np.uint8:
            if img.size > 0 and img.max() <= 1.0001:
                img = (img * 255).astype(np.uint8)
            else:
                img = np.clip(img, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img)

    def resize_h(img, h):
        img = to_uint8(img)
        if img.shape[0] != h:
            w = max(1, int(img.shape[1] * h / img.shape[0]))
            img = cv2.resize(img, (w, h))
        return np.ascontiguousarray(img)

    def obs_to_row(obs):
        cam_high = obs["observation.images.cam_high"]
        cam_left = obs["observation.images.cam_left_wrist"]
        cam_right = obs["observation.images.cam_right_wrist"]
        base_h = cam_high.shape[0]
        return np.hstack([
            resize_h(cam_high, base_h),
            resize_h(cam_left, base_h),
            resize_h(cam_right, base_h),
        ])

    def imagined_to_row(frame, target_height, target_width):
        if isinstance(frame, dict):
            row = obs_to_row(frame)
        else:
            frame = to_uint8(frame)
            if frame.ndim != 3:
                raise ValueError(
                    f"Expected imagined frame to be HWC image, got shape {frame.shape}. "
                    "Check video normalization upstream."
                )
            cam_high, cam_left, cam_right = split_tshape_video(frame)
            row = np.hstack([
                resize_h(cam_high, target_height),
                resize_h(cam_left, target_height),
                resize_h(cam_right, target_height),
            ])
        if row.shape[1] != target_width:
            row_h = max(1, int(row.shape[0] * target_width / row.shape[1]))
            row = cv2.resize(row, (target_width, row_h))
        return row

    frame_pairs = []
    n_real = len(real_obs_list)
    n_imagined = 0

    if comparison_chunks:
        for chunk in comparison_chunks:
            real_seq = list(chunk.get("real_obs", []))
            imagined_seq = normalize_video_frames(chunk.get("imagined_video"))
            if not real_seq:
                continue
            n_imagined += len(imagined_seq)
            target_len = max(len(real_seq), len(imagined_seq), 1)
            real_aligned = align_seq_length(real_seq, target_len)
            if imagined_seq:
                imagined_aligned = align_seq_length(imagined_seq, target_len)
            else:
                imagined_aligned = [None] * target_len
            frame_pairs.extend(zip(real_aligned, imagined_aligned))
    else:
        imagined_frames = normalize_video_frames(imagined_video) if imagined_video is not None else []
        n_imagined = len(imagined_frames)
        n_frames = max(n_real, n_imagined)
        for i in range(n_frames):
            real_idx = min(i, n_real - 1)
            imagined_idx = min(i, n_imagined - 1) if imagined_frames else None
            frame_pairs.append((
                real_obs_list[real_idx],
                imagined_frames[imagined_idx] if imagined_idx is not None else None,
            ))

    n_frames = len(frame_pairs)
    print(f"Saving video: Real {n_real} frames, Original Imagined {n_imagined} frames, Output {n_frames} frames...")
    final_frames = []

    # 逐帧拼接画面
    for obs, imagined_frame in frame_pairs:
        row_real = obs_to_row(obs)
        row_real = add_title_bar(row_real, "Real Observation (High / Left / Right)")
        target_width = row_real.shape[1]
        target_height = obs["observation.images.cam_high"].shape[0]

        if imagined_frame is not None:
            row_imagined = imagined_to_row(
                imagined_frame,
                target_height=target_height,
                target_width=target_width,
            )
        else:
            # 无预测帧时填充灰色占位图
            row_imagined = np.zeros((target_height, target_width, 3), dtype=np.uint8)
            cv2.putText(row_imagined, "Coming soon", (target_width//2 - 100, 150), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)

        row_imagined = add_title_bar(row_imagined, "Imagined Video Stream")
        # 垂直堆叠真实画面行 + 预测画面行
        full_frame = np.vstack([row_real, row_imagined])
        final_frames.append(full_frame)

    # imageio批量写入mp4
    imageio.mimsave(save_path, final_frames, fps=fps)
    print(f"Combined video saved to: {save_path}")


def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except:
        raise SystemExit("No Task")
    return env_instance


def get_camera_config(camera_type):
    camera_config_path = os.path.join(robowin_root, "task_config/_camera_config.yml")

    assert os.path.isfile(camera_config_path), "task config file is missing"

    with open(camera_config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    assert camera_type in args, f"camera {camera_type} is not defined"
    return args[camera_type]


def get_embodiment_config(robot_file):
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    return embodiment_args


def format_obs(observation, prompt):
    return {
                "observation.images.cam_high": observation["observation"]["head_camera"]["rgb"], # H,W,3
                "observation.images.cam_left_wrist": observation["observation"]["left_camera"]["rgb"],
                "observation.images.cam_right_wrist": observation["observation"]["right_camera"]["rgb"],
                "observation.state": observation["joint_action"]["vector"],
                "task": prompt,
            }

def add_policy_only_chunk_to_policy_buffer(
    policy_buffer,
    task_name,
    prompt,
    now_seed,
    episode,
    chunk_idx,
    action_shape,
    executed_steps,
    real_obs,
    first,
    succ,
    policy_safe=None,
    policy_action=None,
    policy_video=None,
):
    D, C, W = action_shape
    new_C = C-1 if first else C
    target_shape = (D, new_C, W)
    executed_action = action_steps_to_tensor(executed_steps, target_shape)
    policy_safe = policy_safe or {}
    detector_frames = policy_safe.get("safe_detector_frame_history") or []

    policy_buffer.add({
        "task": task_name,
        "prompt": prompt,
        "seed": now_seed,
        "episode": episode,
        "chunk": chunk_idx,
        "policy_action": np.asarray(policy_action) if policy_action is not None else None,
        "policy_video": list(policy_video) if policy_video is not None else None,
        "policy_observations": real_obs,
        "policy_executed_steps": np.asarray(executed_steps),
        "executed_action": executed_action,
        "real_video": real_obs,
        "policy_safe_detector_score": policy_safe.get("safe_detector_score"),
        "policy_safe_detector_history_len": policy_safe.get("safe_detector_history_len"),
        "policy_safe_detector_normal_probability": policy_safe.get(
            "safe_detector_normal_probability"
        ),
        "policy_safe_detector_threshold": policy_safe.get("safe_detector_threshold"),
        "policy_safe_detector_frame_history": detector_frames,
        "dtw_match_pred_idx": [
            item.get("dtw_match_pred_idx")
            for item in detector_frames
            if isinstance(item, dict)
        ],
        "policy_mismatch": bool(policy_safe.get("mismatch", False)),
        "policy_safe_detector_mismatch": bool(policy_safe.get("safe_detector_mismatch", False)),
        "env_success": succ,
    })

    return executed_action


def pad_policy_cache_inputs(obs_list, executed_steps, target_shape, obs_per_frame=4):
    """Pad policy KV-cache update inputs to the smallest valid temporal x."""
    D, max_frame_num, action_per_frame = target_shape
    obs_list = list(obs_list or [])
    executed_steps = list(executed_steps or [])
    if max_frame_num <= 0 or (not obs_list and not executed_steps):
        return obs_list, np.zeros(target_shape, dtype=np.float32)

    required_by_obs = int(np.ceil(len(obs_list) / float(obs_per_frame))) if obs_list else 0
    required_by_action = int(np.ceil(len(executed_steps) / float(action_per_frame))) if executed_steps else 0
    frame_num = max(1, required_by_obs, required_by_action)
    frame_num = min(max_frame_num, frame_num)

    target_obs_len = frame_num * obs_per_frame
    if obs_list and len(obs_list) < target_obs_len:
        obs_list = obs_list + [obs_list[-1]] * (target_obs_len - len(obs_list))
    elif len(obs_list) > target_obs_len:
        obs_list = obs_list[:target_obs_len]

    cache_action = action_steps_to_tensor(executed_steps, (D, frame_num, action_per_frame))
    return obs_list, cache_action


def _rollback_visual_observation(obs):
    return {key: np.asarray(value).copy() for key, value in obs.items()
            if key.startswith("observation.images.")}


def _rollback_ack(response, name):
    if not isinstance(response, dict) or any(key not in {"server_timing"} for key in response):
        raise RuntimeError(f"policy server did not acknowledge {name}; restart updated wan_va_server.py")


def _rollback_committed_latent(response):
    if not isinstance(response, dict) or "committed_latent" not in response:
        raise RuntimeError("policy server lacks return_committed_latent; restart updated wan_va_server.py")
    return np.asarray(response["committed_latent"], dtype=np.float32)


def rebuild_policy_at_anchor(
    policy_model,
    prompt,
    warmup_groups,
    kv_records,
    current_observation,
):
    """Rewind history, then re-encode the anchor endpoint from current reality.

    LingBot ignores ``obs`` during ordinary inference once ``frame_st_id > 0``.
    Replaying every old committed latent would therefore leave the old anchor
    image as the newest KV state.  Preserve all earlier history, replace the
    final RGB observation of the anchor chunk with the post-reverse real
    observation, and commit that final chunk again through the policy VAE.
    """
    if not kv_records:
        raise ValueError("cannot rebuild an anchor without committed KV records")
    if len(warmup_groups) != len(kv_records) + 1:
        raise ValueError(
            "rollback history mismatch: expected one initial RGB group plus "
            f"one group per KV record, got {len(warmup_groups)} RGB groups and "
            f"{len(kv_records)} KV records"
        )
    if not warmup_groups[-1]:
        raise ValueError("anchor's final RGB observation group is empty")

    rebased_group = [
        {key: np.asarray(value).copy() for key, value in observation.items()}
        for observation in warmup_groups[-1]
    ]
    rebased_group[-1] = _rollback_visual_observation(current_observation)

    policy_model.infer({"reset": True, "prompt": prompt})

    if len(kv_records) == 1:
        # The first committed chunk needs server.init_latent, which is created
        # only by initial policy inference. This also advances the streaming
        # VAE through the initial observation exactly as normal rollout does.
        # Do not call clear_pred_cache here: at frame_st_id==0 the server also
        # clears init_latent and the streaming-VAE feature cache. The following
        # compute_kv_cache already discards the uncommitted prediction cache.
        initial_observation = warmup_groups[0][-1]
        policy_model.infer({"obs": initial_observation, "prompt": prompt})
    else:
        # Warm only the history preceding the final anchor chunk. The final
        # group is encoded below after its endpoint has been replaced.
        for group in warmup_groups[:-1]:
            _rollback_ack(
                policy_model.infer({"warmup_vae_cache": True, "obs": group}),
                "warmup_vae_cache",
            )

    for record in kv_records[:-1]:
        _rollback_ack(policy_model.infer({
            "compute_kv_cache_from_latent": True,
            "committed_latent": record["committed_latent"],
            "state": record["action"],
        }), "compute_kv_cache_from_latent")

    final_response = policy_model.infer({
        "obs": rebased_group,
        "state": kv_records[-1]["action"],
        "compute_kv_cache": True,
        "return_committed_latent": True,
    })
    rebased_latent = _rollback_committed_latent(final_response)
    return rebased_group, rebased_latent


def reverse_to_anchor(
    task_env,
    ee_actions,
    anchor_action_count,
    initial_ee_action,
    step_limit,
    observation_fn=None,
):
    """Replay EE targets backward; sample visual recovery evidence every 4 actions."""
    total = len(ee_actions)
    if anchor_action_count < 0 or anchor_action_count > total:
        raise ValueError("invalid rollback anchor action count")
    if anchor_action_count == 0:
        targets = list(reversed(ee_actions[:max(0, total - 1)]))
        targets.append(np.asarray(initial_ee_action).copy())
    else:
        targets = list(reversed(ee_actions[anchor_action_count - 1:total - 1]))
    if int(task_env.take_action_cnt) + len(targets) > int(step_limit):
        return False, 0, []
    observations = []
    for action_index, target in enumerate(targets, start=1):
        task_env.take_action(np.asarray(target), action_type="ee")
        # Keep detector/cache cadence comparable to normal rollout visualization,
        # while always retaining the final state reached at the anchor.
        if observation_fn is not None and (
            action_index % 4 == 0 or action_index == len(targets)
        ):
            observations.append(observation_fn())
    return True, len(targets), observations


def main(usr_args):
    """
    程序主入口调度函数
    1. 读取任务yaml、相机/机器人配置、随机域参数
    2. 区分单机械臂/双异构机械臂配置
    3. 创建存储目录、打印全局配置信息
    4. 动态加载仿真任务环境
    5. 初始化 Policy WebSocket 客户端和 Transformer SAFE detector
    6. 调用核心在线评估循环 online_eval_and_collect
    """
    task_name = usr_args["task_name"]
    task_config = usr_args["task_config"]
    ckpt_setting = usr_args["ckpt_setting"]
    save_root = usr_args["save_root"]
    policy_name = usr_args["policy_name"]
    instruction_type = 'seen'
    video_size = None

    # 读取任务专属配置
    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args['task_name'] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = ckpt_setting
    args["save_root"] = save_root

    # 加载机器人本体总配置
    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise "No embodiment files"
        return robot_file

    # 相机配置
    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        _camera_config = yaml.load(f.read(), Loader=yaml.FullLoader)

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = _camera_config[head_camera_type]["h"]
    args["head_camera_w"] = _camera_config[head_camera_type]["w"]

    # 区分两种机械臂配置：
    # 长度1：左右同型号双臂；长度3：左右异构+间距参数
    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise "embodiment items should be 1 or 3"

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    if len(embodiment_type) == 1:
        embodiment_name = str(embodiment_type[0])
    else:
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])

    seed = usr_args["seed"]
    st_seed = 10000 * (1 + seed)
    save_root = Path(args["save_root"]) / "detectorv26-ab-recovery"
    _setup_rollout_logging(save_root)

    if args["eval_video_log"]:
        camera_config = get_camera_config(args["camera"]["head_camera_type"])
        video_size = str(camera_config["w"]) + "x" + str(camera_config["h"])
        # 不使用环境内置视频保存，改用自定义save_comparison_video
        args["eval_video_save_dir"] = None

    print("============= Config =============\n")
    print("\033[95mMessy Table:\033[0m " + str(args["domain_randomization"]["cluttered_table"]))
    print("\033[95mRandom Background:\033[0m " + str(args["domain_randomization"]["random_background"]))
    if args["domain_randomization"]["random_background"]:
        print(" - Clean Background Rate: " + str(args["domain_randomization"]["clean_background_rate"]))
    print("\033[95mRandom Light:\033[0m " + str(args["domain_randomization"]["random_light"]))
    if args["domain_randomization"]["random_light"]:
        print(" - Crazy Random Light Rate: " + str(args["domain_randomization"]["crazy_random_light_rate"]))
    print("\033[95mRandom Table Height:\033[0m " + str(args["domain_randomization"]["random_table_height"]))
    print("\033[95mRandom Head Camera Distance:\033[0m " + str(args["domain_randomization"]["random_head_camera_dis"]))

    print("\033[94mHead Camera Config:\033[0m " + str(args["camera"]["head_camera_type"]) + f", " +
          str(args["camera"]["collect_head_camera"]))
    print("\033[94mWrist Camera Config:\033[0m " + str(args["camera"]["wrist_camera_type"]) + f", " +
          str(args["camera"]["collect_wrist_camera"]))
    print("\033[94mEmbodiment Config:\033[0m " + embodiment_name)
    print("\n==================================")

    # 实例化仿真任务环境
    TASK_ENV = class_decorator(args["task_name"])
    args["policy_name"] = policy_name
    usr_args["left_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][0])
    usr_args["right_arm_dim"] = len(args["right_embodiment_config"]["arm_joints_name"][1])
    test_num = usr_args["test_num"]

    # 连接策略模型；SAFE 触发后仍由同一个 policy 从当前观测重新规划。
    websocket_infer_timeout = usr_args.get("websocket_infer_timeout", 900)
    policy_model = WebsocketClientPolicy(
        port=usr_args['port'],
        request_timeout=websocket_infer_timeout,
        role="policy",
    )
    safe_detector = V25OnsetDetector(
        run_dir=usr_args["model_dir"], checkpoint=usr_args["checkpoint"],
        horizon=usr_args["onset_horizon"], device=usr_args.get("safe_detector_device", "auto"),
    )
    safe_vae_encoder = RobotwinVaeEncoder(
        config_name=usr_args.get("safe_vae_config_name", "robotwin"),
        model_path=usr_args.get("safe_vae_model_path"),
        device=usr_args.get("safe_vae_device", "auto"),
    )
    if (
        usr_args.get("online_update_mode", "buffer_only") == "subprocess"
        and usr_args.get("prestart_online_trainers", False)
    ):
        prestart_info = start_persistent_trainers(save_root, usr_args)
        print(f"[online_train] daemon prestart info: {json.dumps(prestart_info, ensure_ascii=False)}")

    # 在线评估
    online_eval_and_collect(task_name,
                            TASK_ENV,
                            args,
                            policy_model,
                            st_seed,
                            save_root,
                            test_num=test_num,
                            video_size=video_size,
                            instruction_type=instruction_type,
                            usr_args=usr_args,
                            safe_detector=safe_detector,
                            safe_vae_encoder=safe_vae_encoder)


def online_eval_and_collect(task_name,
                            TASK_ENV,
                            args,
                            policy_model,
                            st_seed,
                            save_root,
                            test_num=100,
                            video_size=None,
                            instruction_type=None,
                            usr_args=None,
                            safe_detector=None,
                            safe_vae_encoder=None):
    """
    1.初始化缓存、统计指标；
    2.循环执行test_num个任务 episode；
    3.预运行 demo 校验环境稳定性，不稳定则跳过当前 seed；
    4.生成任务自然语言指令；
    5.重置远端 Policy 模型状态；
    6.单 episode 内循环执行动作块：
      Policy 预测动作 + 未来想象视频；
      执行动作块，用 VAE Transformer SAFE detector 校验真实画面与预测画面；
      SAFE：继续执行当前 Policy chunk；
      UNSAFE：终止当前 chunk，由 Policy 从最新真实观测重新规划；
    7.每轮 episode 结束，拼接真实 + 预测画面生成对比视频；
    8.实时更新成功率指标 JSON；
    9.缓存满则落盘轨迹数据，达到更新次数上限退出；
    10.全部测试结束，落地剩余缓存数据。
    """
    usr_args = usr_args or {}
    print(f"\033[34mTask Name: {args['task_name']}\033[0m")
    print(f"\033[34mPolicy Name: {args['policy_name']}\033[0m")
    print("\033[34mOnline eval + data collection mode\033[0m")

    clear_cache_freq = args["clear_cache_freq"]
    args["eval_mode"] = True
    resume_online_eval = bool(usr_args.get("resume_online_eval", False))
    resume_state = (
        infer_online_eval_resume_state(save_root, task_name, st_seed)
        if resume_online_eval
        else None
    )

    expert_check = True # 预跑demo校验环境稳定性开关
    TASK_ENV.suc = int(resume_state["task_success"]) if resume_state else 0
    TASK_ENV.test_num = int(resume_state["task_total"]) if resume_state else 0

    now_id = int(resume_state["now_id"]) if resume_state else 0
    succ_seed = 0
    suc_test_seed_list = []
    now_seed = int(resume_state["now_seed"]) if resume_state else st_seed
    if resume_state:
        print(
            f"[online_resume] enabled: task_success={TASK_ENV.suc}, "
            f"task_total={TASK_ENV.test_num}, next_seed={now_seed}, "
            f"next_update={resume_state['update_count']}"
        )

    # 数据缓存
    policy_buffer_capacity = int(usr_args.get("policy_buffer_capacity"))
    policy_buffer = OnlineDataBuffer("policy", policy_buffer_capacity)
    aux_buffer = OnlineDataBuffer("aux", 0)
    buffer_dir = save_root / "online_buffers"
    policy_preload_paths = usr_args.get("policy_preload_online_buffer_paths")
    policy_preload_count = int(usr_args.get("policy_preload_online_buffer_count")) if usr_args.get("policy_preload_online_buffer_count") is not None else policy_buffer_capacity

    if resume_online_eval:
        policy_resume_path = buffer_dir / policy_buffer.index_buffer_name
        policy_preloaded = policy_buffer.load_resume(policy_resume_path, max_samples=policy_preload_count)
        policy_buffer.set_next_episode_index(TASK_ENV.test_num)
    else:
        policy_preloaded = policy_buffer.load(policy_preload_paths, count_as_new=True, max_samples=policy_preload_count)
    policy_buffer.dump_latest(buffer_dir)
    print(
        f"[online_buffer] {'resumed' if resume_online_eval else 'preloaded'} policy samples: "
        f"{policy_preloaded}; buffer size: {len(policy_buffer)}; "
        f"new episode start index: {policy_buffer.new_episode_start_index}"
    )
    stats = OnlineEvalStats(
        task_success=TASK_ENV.suc,
        task_total=TASK_ENV.test_num,
        policy_rollout_ok=int(resume_state["policy_rollout_ok"]) if resume_state else 0,
        policy_rollout_total=int(resume_state["policy_rollout_total"]) if resume_state else 0,
        update_count=int(resume_state["update_count"]) if resume_state else 0,
    ) # 全局统计计数器（匹配成功、不匹配、成功任务等）
    # buffer_only模式：仅缓存落盘，不发起远程在线训练更新
    if usr_args.get("online_update_mode", "buffer_only") == "buffer_only":
        print(
            "\033[93mOnline update request disabled:\033[0m buffers will be dumped to disk; "
            "set --online_update_mode remote or subprocess when the update backend is ready."
        )

    progress = tqdm(
        total=test_num,
        initial=min(TASK_ENV.test_num, test_num),
        desc=f"{task_name} online_eval",
        dynamic_ncols=True,
        leave=True,
        file=sys.__stdout__,
    )
    last_policy_train_metrics = {}
    _update_progress_postfix(progress, stats, last_policy_train_metrics, {})
    async_trainer = None
    if usr_args.get("online_update_mode", "buffer_only") == "subprocess":
        async_trainer = AsyncOnlineTrainer(policy_model, None, save_root, stats, usr_args)

    stop_running_trainers = False
    try:
        # Evaluation length is defined by the requested episode count.  Online
        # updates may happen any number of times during those episodes and
        # must not truncate the rollout loop.
        while TASK_ENV.test_num < test_num:
            completed_info = async_trainer.poll_completed() if async_trainer is not None else {}
            if completed_info.get("policy_update"):
                completed_policy_metrics = _extract_train_metrics(completed_info.get("policy_update"))
                if completed_policy_metrics:
                    last_policy_train_metrics = completed_policy_metrics

            # 每轮任务前先触发训练。subprocess模式只提交后台训练，不阻塞eval。
            if async_trainer is not None:
                update_info = async_trainer.maybe_submit(policy_buffer, aux_buffer)
            else:
                update_info = flush_buffers_if_full(
                    policy_model,
                    None,
                    policy_buffer,
                    aux_buffer,
                    save_root,
                    stats,
                    usr_args,
                )
            if isinstance(update_info, dict):
                if update_info.get("policy_update"):
                    policy_metrics = _extract_train_metrics(update_info.get("policy_update"))
                    if policy_metrics:
                        last_policy_train_metrics = policy_metrics
            _update_progress_postfix(progress, stats, last_policy_train_metrics, {})

            render_freq = args["render_freq"]
            args["render_freq"] = 0

            # 预跑demo校验环境是否稳定
            if expert_check:
                try:
                    TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                    episode_info = TASK_ENV.play_once()
                    TASK_ENV.close_env()
                except UnStableError:
                    TASK_ENV.close_env()
                    now_seed += 1
                    args["render_freq"] = render_freq
                    continue
                except Exception as e:
                    TASK_ENV.close_env()
                    now_seed += 1
                    args["render_freq"] = render_freq
                    print(f"error occurs ! {e}")
                    traceback.print_exc()
                    continue

            # demo校验通过，判定任务是否可行，不可行则跳过
            if (not expert_check) or (TASK_ENV.plan_success and TASK_ENV.check_success()):
                succ_seed += 1
                suc_test_seed_list.append(now_seed)
            else:
                now_seed += 1
                args["render_freq"] = render_freq
                continue

            args["render_freq"] = render_freq
            # 正式初始化当前episode仿真环境
            TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
            episode_info_list = [episode_info["info"]]
            # 生成任务自然语言指令
            results = generate_episode_descriptions(args["task_name"], episode_info_list, test_num)
            instruction = np.random.choice(results[0][instruction_type])
            TASK_ENV.set_instruction(instruction=instruction)

            if TASK_ENV.eval_video_path is not None:
                ffmpeg = subprocess.Popen(
                    [
                        "ffmpeg",
                        "-y",
                        "-loglevel",
                        "error",
                        "-f",
                        "rawvideo",
                        "-pixel_format",
                        "rgb24",
                        "-video_size",
                        video_size,
                        "-framerate",
                        "10",
                        "-i",
                        "-",
                        "-pix_fmt",
                        "yuv420p",
                        "-vcodec",
                        "libx264",
                        "-crf",
                        "23",
                        f"{TASK_ENV.eval_video_path}/episode{TASK_ENV.test_num}.mp4",
                    ],
                    stdin=subprocess.PIPE,
                )
                TASK_ENV._set_eval_video_ffmpeg(ffmpeg)

            succ = False
            prompt = TASK_ENV.get_instruction()
            policy_model.infer(dict(reset=True, prompt=prompt))
            if safe_detector is not None:
                safe_detector.reset()
                safe_detector.set_instruction(prompt)
            detector_frame_history = []

            full_obs_list = []
            gen_video_list = []
            comparison_chunks = []
            full_action_history = []
            policy_video_sequence = []
            latent_pair_chunks = []

            initial_obs = TASK_ENV.get_obs()
            init_eef_pose = initial_obs['endpose']['left_endpose'] + \
                [initial_obs['endpose']['left_gripper']] + \
                initial_obs['endpose']['right_endpose'] + \
                [initial_obs['endpose']['right_gripper']]
            init_eef_pose = np.array(init_eef_pose, dtype=np.float64)
            # Anchors are only created after a complete, normal KV commit.
            # Their history is sufficient for exact policy rollback without a
            # simulator snapshot.
            rollback_warmup_groups = []
            rollback_kv_records = []
            rollback_ee_history = []
            rollback_anchors = []
            rollback_recovery_count = 0
            max_anchor_recoveries = int(usr_args.get("max_anchor_recoveries", 3))
            

            first = True # 是否首帧
            chunk_idx = 0
            no_progress_replans = 0
            max_no_progress_replans = int(usr_args.get("max_no_progress_replans", 3))
            replan_cooldown_actions = int(usr_args.get("replan_cooldown_actions", 16))
            if replan_cooldown_actions < 0:
                raise ValueError("replan_cooldown_actions must be non-negative")
            replan_cooldown_actions_remaining = 0
            # A confirmed SAFE mismatch is the detector's actionable
            # deviation/failure event: it has crossed the score threshold and
            # satisfied detector_stop_count, so this chunk is being replanned.
            consecutive_deviation_replans = 0
            consecutive_non_normal_frames = 0
            max_consecutive_deviation_replans = int(
                usr_args.get("max_consecutive_deviation_replans", 3)
            )
            if max_consecutive_deviation_replans < 0:
                raise ValueError("max_consecutive_deviation_replans must be non-negative")
            episode_terminated_by_deviation = False
            # 开始逐chunk预测
            step_lim = min(TASK_ENV.step_lim,600)
            while TASK_ENV.take_action_cnt < step_lim:
                action_cnt_before_chunk = int(TASK_ENV.take_action_cnt)
                current_obs = format_obs(TASK_ENV.get_obs(), prompt)
                if first and not rollback_warmup_groups:
                    rollback_warmup_groups.append([_rollback_visual_observation(current_obs)])

                ret = policy_model.infer(dict(
                    obs=current_obs,
                    prompt=prompt,
                    decode_latent=True,
                    return_hidden_features=False,
                    collect_hidden_features=False,
                ))
                action = ret["action"]
                safe_detector_result = None
                pred_latents = ret.get("latents")
                if pred_latents is None:
                    pred_latents = ret.get("latent")
                video = ret.get("video")
                action_shape = action.shape
                D,C,W = action_shape
                frame_length = C * (C-1 if first else C) + 1

                # V25's cached training features are built from normalized
                # policy ``pred_latents`` decoded by Wan VAE, then re-encoded
                # into VAE rows.  ``ret['video']`` can differ through policy
                # postprocessing, resize, or range conversion, so it is not a
                # valid detector input when latents are available.
                if isinstance(safe_detector, V25OnsetDetector) and pred_latents is not None:
                    if safe_vae_encoder is None:
                        raise RuntimeError("V25 pred_latent decoding requires the SAFE VAE encoder")
                    raw_pred_frames = normalize_video_frames(
                        decode_normalized_wan_latents(pred_latents, safe_vae_encoder)
                    )
                    prediction_source = "pred_latents_wan_decode"
                else:
                    raw_pred_frames = normalize_video_frames(video)
                    prediction_source = "policy_video_fallback"
                use_dtw = bool(usr_args.get("safe_detector_use_dtw", False))
                if raw_pred_frames and not use_dtw:
                    # Fixed-rate detector inference must reproduce the
                    # training alignment: one predicted frame for every real
                    # observation in this action chunk (including the initial
                    # observation). Keep native decoded frames only for DTW.
                    raw_pred_frames = align_seq_length(raw_pred_frames, frame_length)
                pred_frames = pred_frames_to_obs_sequence(raw_pred_frames, current_obs)
                if pred_frames and not use_dtw:
                    # pred_frames_to_obs_sequence may insert/retain the
                    # initial condition, so enforce the target length again
                    # on the exact sequence passed to the SAFE detector.
                    pred_frames = align_seq_length(pred_frames, frame_length)
                if safe_detector is not None:
                    print(
                        f"[safe_detector][policy][episode={TASK_ENV.test_num}] "
                        f"chunk={chunk_idx} first={first} action_frames={frame_length - 1} "
                        f"pred_frames={len(pred_frames)} real_frame_capacity={frame_length - 1} "
                        f"alignment_mode={'soft_dtw' if use_dtw else 'fixed_resampled'} "
                        f"prediction_source={prediction_source}",
                        flush=True,
                    )
                if raw_pred_frames:
                    gen_video_list.append(np.asarray(raw_pred_frames))
                if pred_frames:
                    policy_video_sequence.extend(pred_frames)

                stats.policy_rollout_total += 1
                start_idx = 1 if first else 0
                real_video_sequence = full_obs_list if full_obs_list else [current_obs]


                policy_exec = execute_action_chunk_safe(
                    TASK_ENV,
                    action,
                    init_eef_pose,
                    prompt,
                    format_obs,
                    start_frame_idx=start_idx,
                    pred_frames=pred_frames,
                    safe_detector_result=safe_detector_result,
                    safe_detector=safe_detector,
                    vae_encoder=safe_vae_encoder,
                    stop_on_safe_detection=True,
                    mismatch_log_prefix=f"\033[96m[policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}]\033[0m",
                    rollout_log_prefix=f"[rollout][policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}]",
                    detector_frame_history=detector_frame_history,
                    safe_detector_threshold=usr_args["threshold"],
                    detector_stop_count=int(usr_args.get("detector_stop_count", 1)),
                    safe_detector_observation_interval_actions=usr_args.get(
                        "safe_detector_observation_interval_actions", 4
                    ),
                    safe_detector_use_dtw=usr_args.get("safe_detector_use_dtw", False),
                    dtw_window_size=usr_args.get("dtw_window_size", 6),
                    soft_dtw_gamma=usr_args.get("soft_dtw_gamma", 0.1),
                    max_env_steps=step_lim,
                    replan_cooldown_actions_remaining=replan_cooldown_actions_remaining,
                )
                replan_cooldown_actions_remaining = int(
                    policy_exec.get("replan_cooldown_actions_remaining", 0)
                )
                full_obs_list.extend(policy_exec["key_frame_list"])
                full_action_history.extend(policy_exec["executed_steps"])
                rollback_ee_history.extend(policy_exec.get("executed_ee_steps", []))
                if usr_args.get("save_latent_pair", False):
                    latent_pair_chunks.append({
                        "chunk_idx": chunk_idx,
                        "pred_latents": pred_latents,
                        "actions": action,
                        "raw_action": np.asarray(policy_exec["executed_steps"]),
                        "planned_frame_length": frame_length,
                        "pred_frame_start": 1,
                        # The first item is the observation at the chunk boundary;
                        # it is not a newly executed real-video frame.
                        "real_frames": list(policy_exec["key_frame_list"][1:]),
                        "source_policy_record": {
                            "chunk_idx": chunk_idx,
                            "policy_safe_detector_score": policy_exec.get("safe_detector_score"),
                            "policy_safe_detector_normal_probability": policy_exec.get(
                                "safe_detector_normal_probability"
                            ),
                            "policy_mismatch": bool(policy_exec.get("mismatch", False)),
                        },
                    })
                policy_safe_summary = {
                    "mismatch": bool(policy_exec.get("mismatch", False)),
                    "safe_detector_mismatch": bool(policy_exec.get("safe_detector_mismatch", False)),
                    "safe_detector_score": policy_exec.get("safe_detector_score"),
                    "safe_detector_history_len": policy_exec.get("safe_detector_history_len"),
                    "safe_detector_normal_probability": policy_exec.get(
                        "safe_detector_normal_probability"
                    ),
                    "safe_detector_threshold": policy_exec.get("safe_detector_threshold"),
                    "dtw_match_pred_idx": policy_exec.get("dtw_match_pred_idx"),
                    "safe_detector_frame_history": policy_exec.get("safe_detector_frame_history"),
                }

                add_policy_only_chunk_to_policy_buffer(
                    policy_buffer=policy_buffer,
                    task_name=task_name,
                    prompt=prompt,
                    now_seed=now_seed,
                    episode=TASK_ENV.test_num,
                    chunk_idx=chunk_idx,
                    action_shape=action_shape,
                    executed_steps=policy_exec["executed_steps"],
                    real_obs=policy_exec["key_frame_list"],
                    first=first,
                    succ=policy_exec["env_success"],
                    policy_safe=policy_safe_summary,
                    policy_action=action,
                    policy_video=pred_frames,
                )
                current_buffer_sample = (
                    policy_buffer.samples[-1] if policy_buffer.samples else None
                )
                real_chunk = policy_exec["key_frame_list"]
                comparison_chunks.append({
                    "real_obs": real_chunk,
                    "imagined_video": raw_pred_frames,
                })
                if not policy_exec["mismatch"] or policy_exec["mismatch_pred_index"] >= frame_length - 1:
                    stats.policy_rollout_ok += 1
                if policy_exec["env_success"]:
                    succ = True
                    break

                detector_history_chunk = (
                    policy_exec.get("safe_detector_frame_history") or []
                )
                detector_has_normal_frame = any(
                    not bool(
                        item.get(
                            "above_threshold",
                            float(item.get("failure_probability", 1.0))
                            > float(usr_args["threshold"]),
                        )
                    )
                    for item in detector_history_chunk
                    if isinstance(item, dict)
                    and (
                        item.get("above_threshold") is not None
                        or item.get("failure_probability") is not None
                    )
                )
                if (
                    policy_exec["safe_detector_mismatch"]
                    and bool(usr_args.get("anchor_rollback_recovery", True))
                    and rollback_anchors
                    and rollback_recovery_count < max_anchor_recoveries
                ):
                    anchor = rollback_anchors[-1]
                    restored, reversed_actions, recovery_observations = reverse_to_anchor(
                        TASK_ENV,
                        rollback_ee_history,
                        anchor["ee_action_count"],
                        init_eef_pose,
                        step_lim,
                        observation_fn=lambda: format_obs(TASK_ENV.get_obs(), prompt),
                    )
                    if restored:
                        post_reverse_observation = format_obs(
                            TASK_ENV.get_obs(), prompt
                        )
                        rebased_group, rebased_latent = rebuild_policy_at_anchor(
                            policy_model, prompt,
                            rollback_warmup_groups[:anchor["warmup_group_count"]],
                            rollback_kv_records[:anchor["kv_record_count"]],
                            post_reverse_observation,
                        )
                        # Discard the abandoned branch before recording any new rollout.
                        # Otherwise a second recovery would replay stale post-anchor KV/VAE
                        # records together with the newly generated branch.
                        rollback_warmup_groups = rollback_warmup_groups[
                            :anchor["warmup_group_count"]
                        ]
                        rollback_kv_records = rollback_kv_records[
                            :anchor["kv_record_count"]
                        ]
                        # Keep the trusted history consistent with the cache
                        # that was actually rebuilt. A later recovery must use
                        # this real post-reverse endpoint, not the stale anchor
                        # image that it replaced.
                        rollback_warmup_groups[-1] = rebased_group
                        rollback_kv_records[-1] = {
                            **rollback_kv_records[-1],
                            "committed_latent": rebased_latent,
                        }
                        rollback_ee_history = rollback_ee_history[:anchor["ee_action_count"]]
                        full_action_history = full_action_history[:anchor["raw_action_count"]]
                        rollback_anchors = [candidate for candidate in rollback_anchors
                                            if candidate["kv_record_count"] <= anchor["kv_record_count"]]
                        rollback_recovery_count += 1
                        if isinstance(current_buffer_sample, dict):
                            current_buffer_sample.update({
                                "recovery_triggered": True,
                                "recovery_type": "anchor_action_reverse",
                                "recovery_index": int(rollback_recovery_count),
                                "recovery_anchor_chunk": int(anchor["chunk_idx"]),
                                "recovery_anchor_score": float(anchor["score"]),
                                "recovery_reversed_actions": int(reversed_actions),
                                "recovery_observations": recovery_observations,
                                "recovery_cache_rebuilt": True,
                                "recovery_cache_rebased_to_current_observation": True,
                            })
                        no_progress_replans = 0
                        replan_cooldown_actions_remaining = 0
                        consecutive_deviation_replans = 0
                        consecutive_non_normal_frames = 0
                        first = False
                        chunk_idx += 1
                        if safe_detector is not None:
                            safe_detector.reset()
                            safe_detector.set_instruction(prompt)
                        detector_frame_history.append({
                            "anchor_rollback_recovery": True,
                            "anchor_chunk_idx": anchor["chunk_idx"],
                            "anchor_score": anchor["score"],
                            "reversed_actions": int(reversed_actions),
                            "recovery_index": int(rollback_recovery_count),
                        })
                        print(
                            f"[recovery][episode={TASK_ENV.test_num}] hard rollback to "
                            f"normal anchor chunk={anchor['chunk_idx']} "
                            f"reversed_actions={reversed_actions} "
                            f"recovery={rollback_recovery_count}/{max_anchor_recoveries}",
                            flush=True,
                        )
                        continue
                    print(
                        f"[recovery] anchor rollback skipped: reverse path needs more "
                        f"than remaining step budget (anchor chunk={anchor['chunk_idx']})",
                        flush=True,
                    )
                if policy_exec["safe_detector_mismatch"]:
                    replan_cooldown_actions_remaining = replan_cooldown_actions
                    print(
                        f"[rollout][policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}] "
                        f"start replan cooldown for {replan_cooldown_actions_remaining} "
                        "low-level action(s)",
                        flush=True,
                    )
                    consecutive_deviation_replans += 1
                    consecutive_non_normal_frames += int(usr_args.get("detector_stop_count", 1))
                    print(
                        f"[rollout][policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}] "
                        "confirmed SAFE deviation; "
                        f"consecutive_non_normal_frames={consecutive_non_normal_frames}/"
                        f"{int(usr_args.get('detector_stop_count', 1)) * max_consecutive_deviation_replans}",
                        flush=True,
                    )
                    if (
                        max_consecutive_deviation_replans > 0
                        and consecutive_non_normal_frames >= int(usr_args.get("detector_stop_count", 1)) * max_consecutive_deviation_replans
                    ):
                        episode_terminated_by_deviation = True
                        print(
                            "[rollout][policy] abort episode after repeated confirmed "
                            "SAFE deviations; no further replan will be attempted",
                            flush=True,
                        )
                        break
                elif detector_has_normal_frame:
                    consecutive_deviation_replans = 0
                    consecutive_non_normal_frames = 0
                else:
                    # No stop in this chunk does not imply recovery: the
                    # detector may not have sampled a frame. Preserve the
                    # consecutive-stop count until a genuinely normal frame
                    # is observed.
                    print(
                        f"[rollout][policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}] "
                        f"no normal detector frame; preserve consecutive stop count="
                        f"{consecutive_deviation_replans}", flush=True,
                    )

                executed_step_count = len(policy_exec["executed_steps"])
                action_cnt_after_chunk = int(TASK_ENV.take_action_cnt)
                if executed_step_count == 0 or action_cnt_after_chunk == action_cnt_before_chunk:
                    no_progress_replans += 1
                    print(
                        f"[rollout][policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}] "
                        f"no environment progress after SAFE stop: "
                        f"no_progress_replans={no_progress_replans}/{max_no_progress_replans}",
                        flush=True,
                    )
                    if no_progress_replans >= max_no_progress_replans:
                        print("[rollout][policy] abort repeated zero-step replans", flush=True)
                        break
                else:
                    no_progress_replans = 0

                if policy_exec["key_frame_list"] and policy_exec["executed_steps"]:
                    new_C = C - 1 if first else C
                    target_shape = (D, new_C, W)
                    cache_obs, cache_action = pad_policy_cache_inputs(
                        policy_exec["key_frame_list"][1:],
                        policy_exec["executed_steps"],
                        target_shape,
                    )
                    if cache_obs:
                        cache_response = policy_model.infer(dict(
                            obs=cache_obs,
                            state=cache_action,
                            compute_kv_cache=True,
                            return_committed_latent=True,
                        ))
                        committed_latent = _rollback_committed_latent(cache_response)
                        rollback_warmup_groups.append([
                            _rollback_visual_observation(observation)
                            for observation in cache_obs
                        ])
                        rollback_kv_records.append({
                            "committed_latent": committed_latent,
                            "action": np.asarray(cache_action).copy(),
                        })
                        score = policy_exec.get("safe_detector_score")
                        is_normal_anchor = (
                            not bool(policy_exec.get("safe_detector_mismatch", False))
                            and score is not None
                        )
                        if is_normal_anchor:
                            rollback_anchors.append({
                                "chunk_idx": int(chunk_idx),
                                "score": float(score),
                                "warmup_group_count": len(rollback_warmup_groups),
                                "kv_record_count": len(rollback_kv_records),
                                "ee_action_count": len(rollback_ee_history),
                                "raw_action_count": len(full_action_history),
                            })
                            print(
                                f"[recovery] saved normal anchor chunk={chunk_idx} "
                                f"score={float(score):.6f} "
                                f"actions={len(rollback_ee_history)}",
                                flush=True,
                            )
                first = False
                chunk_idx += 1
                continue


            should_save_trajectory = not usr_args.get("failureonly", False) or not succ
            if usr_args.get("save_latent_pair", False) and should_save_trajectory:
                latent_pair_task_name = usr_args.get("latent_pair_task_name") or task_name
                latent_pair_task_dir = (
                    Path(usr_args["latent_pair_output_root"]) / latent_pair_task_name
                )
                save_latent_pair_episode(
                    output_task_dir=latent_pair_task_dir,
                    encoder=safe_vae_encoder,
                    chunks=latent_pair_chunks,
                    task_name=latent_pair_task_name,
                    task_id=int(args.get("task_id") or 0),
                    prompt=prompt,
                    episode_idx=TASK_ENV.test_num,
                    seed=now_seed,
                    success=succ,
                    dtype=usr_args.get("latent_pair_dtype", "float16"),
                    pad_real_to_pred=bool(usr_args.get("latent_pair_pad_real_to_pred", False)),
                )

            # 保存轨迹视频
            if should_save_trajectory:
                vis_dir = save_root / 'visualization' / task_name
                vis_dir.mkdir(parents=True, exist_ok=True)
                video_name = f"{TASK_ENV.test_num}_{prompt.replace(' ', '_')}_{succ}.mp4"
                out_img_file = vis_dir / video_name
                save_comparison_video(
                    real_obs_list=full_obs_list,
                    imagined_video=gen_video_list,
                    save_path=str(out_img_file),
                    fps=15,
                    comparison_chunks=comparison_chunks,
                )
            else:
                print("[failureonly] discarded successful trajectory outputs.", flush=True)

            # 剩余环境处理
            if TASK_ENV.eval_video_path is not None:
                TASK_ENV._del_eval_video_ffmpeg()

            if succ:
                TASK_ENV.suc += 1
                stats.task_success += 1
                print("\033[92mSuccess!\033[0m")
            else:
                if episode_terminated_by_deviation:
                    print(
                        "[rollout][policy] episode marked failed: repeated SAFE deviations",
                        flush=True,
                    )
                print("\033[91mFail!\033[0m")

            now_id += 1
            TASK_ENV.close_env(clear_cache=((succ_seed + 1) % clear_cache_freq == 0))

            if TASK_ENV.render_freq:
                TASK_ENV.viewer.close()

            TASK_ENV.test_num += 1
            stats.task_total += 1
            progress.update(1)
            _update_progress_postfix(progress, stats, last_policy_train_metrics, {})

            # 数据集写入磁盘
            buffer_dir = save_root / "online_buffers"
            if len(policy_buffer) > 0:
                policy_buffer.dump_latest(buffer_dir)

            metrics_dir = save_root / 'metrics' / task_name
            metrics_dir.mkdir(parents=True, exist_ok=True)
            out_json_file = metrics_dir / 'res.json'
            write_json({
                "succ_num": float(TASK_ENV.suc),
                "total_num": float(TASK_ENV.test_num),
                "succ_rate": float(TASK_ENV.suc / max(1, TASK_ENV.test_num)),
                "policy_buffer_size": len(policy_buffer),
                **stats.as_dict(),
            }, out_json_file)

            print(
                f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | \033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
                f"Task success: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => \033[95m{round(TASK_ENV.suc/max(1, TASK_ENV.test_num)*100, 1)}%\033[0m, current seed: \033[90m{now_seed}\033[0m\n"
                f"Policy rollout ok: {stats.policy_rollout_ok}/{stats.policy_rollout_total}, "
                f"policy buffer: {len(policy_buffer)}, updates: {stats.update_count}\n"
                f"total policy buffer size: {policy_buffer.total_samples_added}"
            )
            completed_info = async_trainer.poll_completed() if async_trainer is not None else {}
            if completed_info.get("policy_update"):
                completed_policy_metrics = _extract_train_metrics(completed_info.get("policy_update"))
                if completed_policy_metrics:
                    last_policy_train_metrics = completed_policy_metrics
            _update_progress_postfix(progress, stats, last_policy_train_metrics, {})
            now_seed += 1
    except KeyboardInterrupt:
        stop_running_trainers = True
        print("[online_eval] KeyboardInterrupt received; stopping running online trainer daemons.")
        raise
    except BaseException:
        stop_running_trainers = True
        raise
    finally:
        if async_trainer is not None:
            async_trainer.close(stop_running=stop_running_trainers)
        progress.close()

    return now_seed, TASK_ENV.suc


def parse_args_and_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default='policy/ACT/deploy_policy.yml')
    parser.add_argument("--train_config_name", type=str, default="robotwin_train")
    parser.add_argument("--task_name", type=str, default='adjust_bottle')
    parser.add_argument("--task_config", type=str, default='demo_clean')
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    parser.add_argument("--save_root", type=str, default="/mnt/data/jiaxin/lingbotva/eval_policy_rollout/")
    parser.add_argument("--test_num", type=int, default=100)
    parser.add_argument("--port", type=int, default=1107, help='remote policy socket port.')
    parser.add_argument("--websocket_infer_timeout", type=float, default=300, help="seconds to wait for one websocket inference/reload response")
    parser.add_argument("--online_update_mode", type=str, default="buffer_only", choices=["buffer_only", "remote", "subprocess"])
    parser.add_argument("--resume_online_eval", action="store_true", default=False, help="resume online eval counters, buffers, metrics and visualization numbering from save_root/stseed-*")
    parser.add_argument(
        "--failureonly", action=argparse.BooleanOptionalAction, default=False,
        help="save trajectory videos and latent-pair records only for failed episodes",
    )
    parser.add_argument(
        "--safe_detector_config",
        type=str,
        default=os.path.join(SAFE_DETECTOR_DEFAULT_PATH, "config.yaml"),
    )
    parser.add_argument(
        "--safe_detector_ckpt",
        type=str,
        default=os.path.join(SAFE_DETECTOR_DEFAULT_PATH, "model_final.ckpt"),
    )
    parser.add_argument("--model_dir", type=str, required=True,
                        help="V25 pH or V26 intervention-window run directory containing config.yaml and checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="model_best.ckpt")
    parser.add_argument("--onset_horizon", type=int, default=4,
                        help="Which V25 cumulative pH head to deploy; ignored by V26's single intervention head.")
    parser.add_argument(
        "--threshold", type=float, default=None,
        help=(
            "Explicit score threshold. If omitted, load model_dir/"
            "onset_deployment_threshold.json; explicit input overrides that file."
        ),
    )
    parser.add_argument("--safe_detector_device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument(
        "--safe_detector_use_action",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "select an action-conditioned detector; default auto-detects from "
            "model.name, while --no-safe_detector_use_action requires visual-only"
        ),
    )
    parser.add_argument(
        "--nostopondetector", action="store_true", default=False,
        help="record SAFE detector outputs without stopping or replanning above the failure threshold",
    )
    parser.add_argument(
        "--safe_detector_threshold", type=float, default=0.5,
        help="replan when SAFE failure probability 1-P(normal) is above this threshold",
    )
    parser.add_argument(
        "--detector_stop_count", type=int, default=2,
        help="require this many consecutive non-normal detector outputs before replanning",
    )
    parser.add_argument(
        "--safe_detector_observation_interval_actions",
        type=int,
        default=4,
        help=(
            "sample a fresh real observation and run SAFE detector every N executed "
            "action steps; policy KV-cache sampling keeps its native fixed cadence"
        ),
    )
    parser.add_argument(
        "--safe_detector_flow_raft_model", choices=("large", "small"), default="large",
        help="RAFT backbone used only when the detector config enables FlowWAM input",
    )
    parser.add_argument(
        "--safe_detector_flow_max_magnitude", type=float, default=20.0,
        help="FlowWAM saturation normalization constant m (pixels)",
    )
    parser.add_argument(
        "--dtw_window_size", type=int, default=6,
        help="number of current/future prediction frames searched by online DTW",
    )
    parser.add_argument(
        "--safe_detector_use_dtw", action="store_true", default=False,
        help=(
            "use streaming Soft-DTW for RGB real/prediction alignment; by default "
            "use hard chunk-local frame alignment (RGB and flow share that index)"
        ),
    )
    parser.add_argument(
        "--soft_dtw_gamma", type=float, default=0.1,
        help="streaming Soft-DTW softmin temperature; smaller approaches hard DTW",
    )
    parser.add_argument("--safe_vae_config_name", type=str, default="robotwin")
    parser.add_argument("--safe_vae_model_path", type=str, default=None)
    parser.add_argument("--safe_vae_device", type=str, default="auto")
    parser.add_argument(
        "--save_latent_pair", action=argparse.BooleanOptionalAction, default=False,
        help="also save frame-prefix VAE latent-pair records",
    )
    parser.add_argument(
        "--latent_pair_output_root", type=str,
        default="/home/jiaxin/src/RoboTwin/results/stseed-10000/safe_rollouts_latent_pair",
    )
    parser.add_argument(
        "--latent_pair_task_name", type=str, default=None,
        help="output task directory name; defaults to --task_name",
    )
    parser.add_argument(
        "--latent_pair_dtype", choices=("float16", "float32", "keep"), default="float16",
    )
    parser.add_argument(
        "--latent_pair_pad_real_to_pred", action=argparse.BooleanOptionalAction, default=False,
    )

    # 数据配置
    parser.add_argument("--policy_buffer_capacity", type=int, default=512, help="policy replay buffer capacity")
    parser.add_argument("--policy_min_train_samples", type=int, default=32, help="minimum policy replay samples before training")
    parser.add_argument("--policy_preload_online_buffer_paths", nargs="*", default=None, help="policy dirs/files/globs to preload")
    parser.add_argument("--policy_preload_online_buffer_count", type=int, default=None, help="number of policy samples loaded from previous replay buffers")
    parser.add_argument("--train_online_buffer_path", type=str, default=None, help="temporary override for all subprocess training buffer paths")
    parser.add_argument("--train_collect_same_buffer", action="store_true", default=False, help="use the collected rollout online_buffers for subprocess training, ignoring train_online_buffer_path overrides")
    
    # 模型训练
    parser.add_argument("--policy_online_train_steps", type=int, default=200, help="policy online train steps per replay update")
    parser.add_argument("--policy_online_train_batch_size", type=int, default=1, help="policy online train batch size")
    parser.add_argument("--online_train_request_timeout", type=float, default=86400, help="seconds to wait for one async online train request")
    parser.add_argument("--prestart_online_trainers", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stop_train_daemon_after_request", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--online_train_daemon_stop_timeout", type=float, default=300)
    parser.add_argument("--max_online_updates", type=int, default=100, help="online data buffer flush limit")
    parser.add_argument("--success_ratio_threshold", type=float, default=0.9,
                        help="deprecated compatibility option; evaluation always runs to --test_num")
    parser.add_argument("--push_online_checkpoint", action=argparse.BooleanOptionalAction, default=True)
       
    # 是否续训
    parser.add_argument("--policy_reset_train_state_each_request", action="store_true", default=False)
    parser.add_argument("--policy_reset_step_each_request", action="store_true", default=False)

    # 硬件和端口
    parser.add_argument("--policy_train_ngpu", type=int, default=2)
    parser.add_argument("--policy_train_cuda_visible_devices", type=str, default="2,3")
    parser.add_argument("--policy_train_master_port", type=int, default=29603)
    parser.add_argument("--max_no_progress_replans", type=int, default=3)
    parser.add_argument(
        "--anchor_rollback_recovery", action=argparse.BooleanOptionalAction, default=True,
        help=(
            "on a detector trigger, physically reverse executed EE targets to the "
            "latest complete normal anchor, then rebuild LingBot cache at that anchor"
        ),
    )
    parser.add_argument(
        "--max_anchor_recoveries", type=int, default=3,
        help="maximum physical anchor rollback recoveries per episode",
    )
    parser.add_argument(
        "--replan_cooldown_actions", type=int, default=24,
        help=(
            "number of low-level actions after a detector-triggered replan during "
            "which detector scores are logged but cannot trigger another replan; "
            "0 disables cooldown"
        ),
    )
    parser.add_argument(
        "--max_consecutive_deviation_replans", type=int, default=3,
        help=(
            "end the current episode after this many consecutive confirmed SAFE "
            "deviation/failure triggers; 0 disables this early-exit condition"
        ),
    )

    args = parser.parse_args()
    if not 0.0 <= args.safe_detector_threshold <= 1.0:
        parser.error("--safe_detector_threshold must be in [0, 1]")
    if args.threshold is None:
        threshold_path = Path(args.model_dir) / "onset_deployment_threshold.json"
        try:
            payload = json.loads(threshold_path.read_text())
            if payload.get("comparison", ">") != ">":
                raise ValueError(f"unsupported comparison {payload.get('comparison')!r}; expected '>'")
            args.threshold = float(payload["threshold"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            parser.error(
                "--threshold was omitted and no valid deployment threshold was found at "
                f"{threshold_path}: {error}"
            )
        print(
            f"[safe_detector] using saved {payload.get('target_mode', 'onset')} threshold "
            f"{args.threshold:.9f} from {threshold_path}",
            flush=True,
        )
    else:
        args.threshold = float(args.threshold)
        print(f"[safe_detector] using explicit threshold {args.threshold:.9f}", flush=True)
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold (explicit or saved) must be in [0, 1]")
    if args.detector_stop_count < 1:
        parser.error("--detector_stop_count must be at least 1")
    if args.safe_detector_observation_interval_actions < 1:
        parser.error("--safe_detector_observation_interval_actions must be at least 1")
    if args.safe_detector_flow_max_magnitude <= 0:
        parser.error("--safe_detector_flow_max_magnitude must be positive")
    if args.dtw_window_size < 1:
        parser.error("--dtw_window_size must be at least 1")
    if args.soft_dtw_gamma <= 0:
        parser.error("--soft_dtw_gamma must be positive")
    if args.replan_cooldown_actions < 0:
        parser.error("--replan_cooldown_actions must be non-negative")
    if args.max_consecutive_deviation_replans < 0:
        parser.error("--max_consecutive_deviation_replans must be non-negative")
    if args.max_anchor_recoveries < 0:
        parser.error("--max_anchor_recoveries must be non-negative")

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Parse overrides
    def parse_override_pairs(pairs):
        override_dict = {}
        for i in range(0, len(pairs), 2):
            key = pairs[i].lstrip("--")
            value = pairs[i + 1]
            try:
                value = eval(value)
            except:
                pass
            override_dict[key] = value
        return override_dict

    if args.overrides:
        overrides = parse_override_pairs(args.overrides)
        config.update(overrides)

    for key in [
        "task_name",
        "task_config",
        "port",
        "save_root",
        "test_num",
        "websocket_infer_timeout",
        "resume_online_eval",
        "failureonly",
        "policy_buffer_capacity",
        "policy_min_train_samples",
        "policy_online_train_steps",
        "policy_online_train_batch_size",
        "online_train_request_timeout",
        "prestart_online_trainers",
        "stop_train_daemon_after_request",
        "online_train_daemon_stop_timeout",
        "policy_preload_online_buffer_paths",
        "train_online_buffer_path",
        "train_collect_same_buffer",
        "policy_preload_online_buffer_count",
        "max_online_updates",
        "success_ratio_threshold",
        "online_update_mode",
        "train_config_name",
        "policy_train_ngpu",
        "policy_train_cuda_visible_devices",
        "policy_train_master_port",
        "push_online_checkpoint",
        "safe_detector_config",
        "safe_detector_ckpt",
        "model_dir",
        "checkpoint",
        "onset_horizon",
        "threshold",
        "safe_detector_device",
        "safe_detector_use_action",
        "nostopondetector",
        "safe_detector_threshold",
        "detector_stop_count",
        "safe_detector_observation_interval_actions",
        "safe_detector_flow_raft_model",
        "safe_detector_flow_max_magnitude",
        "safe_detector_use_dtw",
        "dtw_window_size",
        "soft_dtw_gamma",
        "max_no_progress_replans",
        "anchor_rollback_recovery",
        "max_anchor_recoveries",
        "replan_cooldown_actions",
        "max_consecutive_deviation_replans",
        "safe_vae_config_name",
        "safe_vae_model_path",
        "safe_vae_device",
        "save_latent_pair",
        "latent_pair_output_root",
        "latent_pair_task_name",
        "latent_pair_dtype",
        "latent_pair_pad_real_to_pred",
    ]:
        config[key] = getattr(args, key)
    return config


if __name__ == "__main__":
    if os.environ.get("RUN_SAPIEN_RENDER_SMOKE_TEST", "0") == "1":
        try:
            Sapien_TEST()
        except Exception as exc:
            print(f"[SAPIEN] smoke test failed, continuing with rollout: {exc}")
    usr_args = parse_args_and_config()
    main(usr_args)
