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
import copy
import pickle
import fcntl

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
# Rendering is only needed by the RoboTwin rollout path.  Keep this optional so
# LIBERO's latent-pair collector can reuse the encoder/exporter without pulling
# in RoboTwin's gymnasium/SAPIEN visualization stack.
try:
    from evaluation.robotwin.test_render import Sapien_TEST
except ModuleNotFoundError as exc:
    if exc.name == "gymnasium":
        Sapien_TEST = None
    else:
        raise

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


def _update_progress_postfix(progress, stats, policy_metrics=None, idm_metrics=None):
    policy_metrics = policy_metrics or {}
    idm_metrics = idm_metrics or {}
    progress.set_postfix({
        "task_sr": f"{stats.task_success}/{max(1, stats.task_total)}",
        "updates": int(stats.update_count),
        "p_act": _format_progress_loss(policy_metrics.get("action_loss")),
        "p_lat": _format_progress_loss(policy_metrics.get("latent_loss")),
        "idm_act": _format_progress_loss(idm_metrics.get("action_loss")),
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


HIDDEN_FEATURE_KEYS = (
    "hidden_states",
    "hidden_state",
    "hidden_feature",
    "hidden_features.hidden_states",
    "hidden_features.hidden_state",
    "hidden_features.hidden_feature",
    "hidden_features.action_model_input",
    "action_model_input",
    "action_input",
    "action_noisy_latents",
    "action_hidden_states",
    "hidden_features.video_model_last_layer_feature",
    "video_model_last_layer_feature",
    "video_last_layer_feature",
    "video_hidden_states",
    "latent_hidden_states",
    "latent_features",
)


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


def _get_nested(data, key):
    current = data
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _first_present(data, keys):
    for key in keys:
        value = _get_nested(data, key) if "." in key else data.get(key)
        if value is not None:
            return key, _to_numpy(value)
    return None, None


def _normalize_hidden_state(hidden_state):
    hidden_state = np.asarray(hidden_state)
    if hidden_state.ndim == 0:
        return hidden_state.reshape(1, 1)
    if hidden_state.ndim == 1:
        return hidden_state.reshape(1, -1)
    if hidden_state.ndim == 2:
        return hidden_state
    if hidden_state.ndim == 3:
        if hidden_state.shape[0] == 1:
            return hidden_state.reshape(-1, hidden_state.shape[-1])
        return np.moveaxis(hidden_state, 0, -1).reshape(-1, hidden_state.shape[0])
    if hidden_state.ndim == 5:
        hidden_state = np.moveaxis(hidden_state, 1, -1)
        return hidden_state.reshape(-1, hidden_state.shape[-1])
    return hidden_state.reshape(-1, hidden_state.shape[-1])


def extract_safe_hidden_state(ret):
    key, hidden_state = _first_present(ret, HIDDEN_FEATURE_KEYS)
    if hidden_state is None:
        return None, None
    return key, _normalize_hidden_state(hidden_state)


def process_safe_token_idx_rel(hidden_state, token_idx_rel):
    hidden_state = np.asarray(hidden_state)
    if isinstance(token_idx_rel, str):
        if token_idx_rel == "mean":
            return hidden_state.mean(axis=-2)
        try:
            token_idx_rel = float(token_idx_rel)
        except ValueError:
            raise ValueError(f"Unsupported SAFE token_idx_rel={token_idx_rel!r}")
    token_idx_rel = float(token_idx_rel)
    if not 0 <= token_idx_rel <= 1:
        raise ValueError(f"SAFE token_idx_rel must be in [0, 1], got {token_idx_rel}")
    token_idx = round((hidden_state.shape[-2] - 1) * token_idx_rel)
    return hidden_state[..., token_idx, :]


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


def _latent_to_frame_rows(latents):
    """Convert [B, C, T, H, W] latents to [T, H*W, C] rows."""
    latents = np.asarray(_to_numpy(latents))
    if latents.ndim == 5:
        if latents.shape[0] != 1:
            raise ValueError(f"Expected a single latent batch, got shape {latents.shape}.")
        latents = latents[0]
    if latents.ndim == 4:
        channels, n_frames, height, width = latents.shape
        return latents.transpose(1, 2, 3, 0).reshape(n_frames, height * width, channels)
    if latents.ndim == 3:
        return latents
    if latents.ndim == 2:
        return latents.reshape(1, latents.shape[0], latents.shape[1])
    raise ValueError(f"Unsupported frame latent shape: {latents.shape}")


def _resample_latent_frames(frames, target_frames):
    source_frames = frames.shape[0]
    if source_frames == target_frames:
        return frames
    if target_frames == 1:
        return frames.mean(axis=0, keepdims=True)
    positions = np.linspace(0.0, source_frames - 1.0, target_frames)
    left = np.floor(positions).astype(np.int64)
    right = np.ceil(positions).astype(np.int64)
    alpha = (positions - left).reshape(-1, 1, 1).astype(np.float32)
    return frames[left] * (1.0 - alpha) + frames[right] * alpha


def _latent_to_timestep_features(latents, token_idx_rel):
    latents = _to_numpy(latents)
    latents = np.asarray(latents)
    if latents.ndim == 0:
        raise ValueError("SAFE timestep latent input must have at least one dimension.")
    if latents.ndim >= 2 and latents.shape[0] == 1:
        latents = latents.squeeze(0)
    if latents.ndim >= 2:
        latents = process_safe_token_idx_rel(latents, token_idx_rel)
    latents = np.asarray(latents, dtype=np.float32)
    if latents.ndim == 1:
        return latents.reshape(1, 1, -1)
    if latents.ndim == 2:
        return latents.reshape(latents.shape[0], 1, latents.shape[-1])
    if latents.ndim == 3:
        return latents
    return latents.reshape(latents.shape[0], -1, latents.shape[-1])


def _select_frame_index(timestep: int, step_limit: int, seq_len: int) -> int:
    if seq_len <= 1:
        return 0
    if step_limit <= 1:
        return min(seq_len - 1, max(0, timestep))
    frame_idx = int(round(timestep * (seq_len - 1) / max(1, step_limit - 1)))
    return max(0, min(seq_len - 1, frame_idx))


def _select_padded_item(seq, frame_idx):
    seq = list(seq or [])
    if frame_idx < len(seq):
        return seq[frame_idx], True
    return (seq[-1] if seq else None), False


def _build_dino_latent_pair_feature(pred_frame, real_frame, dino_encoder, pred_valid=True, real_valid=True):
    cam_keys = (
        "observation.images.cam_high",
        "observation.images.cam_left_wrist",
        "observation.images.cam_right_wrist",
    )
    pred_latent_by_cam = dino_encoder.encode_obs_frame_multi(pred_frame) if pred_frame is not None else None
    real_latent_by_cam = dino_encoder.encode_obs_frame_multi(real_frame) if real_frame is not None else None
    if pred_latent_by_cam is None and real_latent_by_cam is None:
        raise ValueError("DINO latent-pair feature requires at least one pred or real frame.")
    if pred_latent_by_cam is None:
        pred_latent_by_cam = {cam_key: np.zeros_like(real_latent_by_cam[cam_key]) for cam_key in cam_keys}
    if real_latent_by_cam is None:
        real_latent_by_cam = {cam_key: np.zeros_like(pred_latent_by_cam[cam_key]) for cam_key in cam_keys}
    pred_rows = np.concatenate([_latent_to_rows(pred_latent_by_cam[cam_key]) for cam_key in cam_keys], axis=0)
    real_rows = np.concatenate([_latent_to_rows(real_latent_by_cam[cam_key]) for cam_key in cam_keys], axis=0)
    pred_mask = np.full(pred_rows.shape[0], float(pred_valid), dtype=np.float32)
    real_mask = np.full(real_rows.shape[0], float(real_valid), dtype=np.float32)
    return (
        pred_rows.astype(np.float32, copy=False),
        real_rows.astype(np.float32, copy=False),
        pred_mask,
        real_mask,
    )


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
    return np.ascontiguousarray(cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA))


class RobotwinDinoEncoder:
    def __init__(self, device=None, image_size=224, dino_repo_path=None):
        from image_utils.model.model import DinoEncoder

        if device is None or device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.image_size = int(image_size)
        self.dino = DinoEncoder(repo_path=dino_repo_path).to(self.device)
        self.dino.encoder.eval()
        self._cuda_fallback_warned = False
        self._mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1).to(self.device)
        self._std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1).to(self.device)

    def _move_to_device(self, device):
        self.device = torch.device(device)
        self.dino.to(self.device)
        self.dino.encoder.eval()
        self._mean = self._mean.to(self.device)
        self._std = self._std.to(self.device)

    def clear_cache(self):
        return None

    def _prepare_image(self, img):
        img = _resize_obs_image(img, self.image_size, self.image_size)
        tensor = torch.from_numpy(img).to(self.device, dtype=torch.float32)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0) / 255.0
        return (tensor - self._mean) / self._std

    def _patch_tokens(self, image_batch):
        backbone = self.dino.encoder
        with torch.inference_mode():
            if hasattr(backbone, "forward_features"):
                features = backbone.forward_features(image_batch)
                if isinstance(features, dict):
                    tokens = None
                    for key in ("x_norm_patchtokens", "x_prenorm_patchtokens"):
                        if key in features:
                            tokens = features[key]
                            break
                    if tokens is None:
                        raise RuntimeError("DINO forward_features did not expose patch tokens")
                else:
                    tokens = features
            elif hasattr(backbone, "get_intermediate_layers"):
                tokens = backbone.get_intermediate_layers(
                    image_batch,
                    n=1,
                    reshape=False,
                    return_class_token=False,
                )[0]
            else:
                raise RuntimeError("DINO backbone does not expose patch tokens")

        if tokens.ndim != 3:
            raise ValueError(f"expected DINO patch tokens [B,N,C], got {tuple(tokens.shape)}")
        return tokens

    def _patch_rows(self, img):
        tokens = self._patch_tokens(self._prepare_image(img))
        if tokens.ndim != 3:
            raise ValueError(f"expected DINO patch tokens [B,N,C], got {tuple(tokens.shape)}")
        rows = tokens[0]
        if rows.shape[-1] != 768 and rows.shape[0] == 768:
            rows = rows.transpose(0, 1)
        if rows.shape[-1] != 768:
            raise ValueError(f"expected DINO patch token dim 768, got {tuple(rows.shape)}")
        return rows

    def encode_images(self, images):
        if not images:
            raise ValueError("encode_images requires at least one image")
        batch = torch.cat([self._prepare_image(img) for img in images], dim=0)
        try:
            with torch.inference_mode():
                tokens = self._patch_tokens(batch)
        except RuntimeError as exc:
            message = str(exc)
            cuda_issue = (
                "CUDNN_STATUS_NOT_INITIALIZED" in message
                or "CUDA" in message
                or "cudnn" in message.lower()
            )
            if self.device.type != "cuda" or not cuda_issue:
                raise
            if not self._cuda_fallback_warned:
                print("[warn] CUDA path failed during DINO encoding; falling back to CPU.", flush=True)
                self._cuda_fallback_warned = True
            self._move_to_device("cpu")
            batch = torch.cat([self._prepare_image(img) for img in images], dim=0)
            with torch.inference_mode():
                tokens = self._patch_tokens(batch)
        batch_size, num_tokens, channels = tokens.shape
        side = int(round(num_tokens ** 0.5))
        if side * side != num_tokens:
            raise ValueError(f"cannot reshape {num_tokens} DINO tokens into a square grid")
        patch_map = tokens.transpose(1, 2).contiguous().reshape(batch_size, channels, side, side)
        return patch_map.detach().cpu()

    def encode_obs_frame_multi(self, frame):
        latent_by_cam = {}
        for cam_key in (
            "observation.images.cam_high",
            "observation.images.cam_left_wrist",
            "observation.images.cam_right_wrist",
        ):
            latent_by_cam[cam_key] = self.encode_images([frame[cam_key]])[0].numpy()
        return latent_by_cam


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

    def encode_obs_frames(self, frames, target_frames=None):
        if not frames:
            raise ValueError("encode_obs_frames requires at least one observation frame.")
        frames = list(frames)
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


def _infer_safe_input_dim(state_dict):
    if "input_proj.1.weight" in state_dict:
        return int(state_dict["input_proj.1.weight"].shape[1])
    if "lstm.weight_ih_l0" in state_dict:
        return int(state_dict["lstm.weight_ih_l0"].shape[1])
    for key, value in state_dict.items():
        if key.endswith("weight") and hasattr(value, "shape") and len(value.shape) == 2:
            return int(value.shape[1])
    raise ValueError("Could not infer SAFE detector input dim from checkpoint.")


def _infer_safe_num_classes(state_dict, model_cfg):
    fc_weight = state_dict.get("fc.weight", state_dict.get("head.weight"))
    checkpoint_outputs = int(fc_weight.shape[0]) if fc_weight is not None else 1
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


class _SafeLstmModel(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, n_layers, num_classes=2, dropout=0.0, cumsum=False, rmean=False):
        super().__init__()
        self.lstm = torch.nn.LSTM(
            int(input_dim),
            int(hidden_dim),
            int(n_layers),
            batch_first=True,
            dropout=float(dropout),
        )
        self.lstm.flatten_parameters = lambda: None
        self.num_classes = int(num_classes)
        self.fc = torch.nn.Linear(
            int(hidden_dim), self.num_classes if self.num_classes > 2 else 1
        )
        self.dropout = torch.nn.Dropout(float(dropout))
        self.cumsum = bool(cumsum)
        self.rmean = bool(rmean)

    def forward(self, batch):
        x = batch["features"]
        if x.ndim == 4:
            feature_masks = batch.get("feature_masks")
            if feature_masks is None:
                feature_masks = torch.ones(x.shape[:3], dtype=x.dtype, device=x.device)
            feature_masks = feature_masks.to(dtype=x.dtype, device=x.device)
            denom = feature_masks.sum(dim=2, keepdim=True).clamp_min(1.0)
            x = (x * feature_masks.unsqueeze(-1)).sum(dim=2) / denom
        with torch.backends.cudnn.flags(enabled=False):
            out, _ = self.lstm(x)
        out = self.dropout(out)
        logits = self.fc(out)
        scores = (
            torch.softmax(logits, dim=-1)
            if self.num_classes > 2
            else torch.sigmoid(logits)
        )
        if self.cumsum:
            scores = scores.cumsum(dim=1)
            if self.rmean:
                normalizer = scores.new_ones(scores.shape).cumsum(dim=1)
                scores = scores / normalizer
        return scores


class _SafeIndepModel(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, n_layers, final_act="sigmoid", cumsum=False, rmean=False):
        super().__init__()
        layers = []
        if int(n_layers) == 1:
            layers.append(torch.nn.Linear(int(input_dim), 1))
        else:
            layers.extend((torch.nn.Linear(int(input_dim), int(hidden_dim)), torch.nn.ReLU()))
            for _ in range(int(n_layers) - 2):
                layers.extend((torch.nn.Linear(int(hidden_dim), int(hidden_dim)), torch.nn.ReLU()))
            layers.append(torch.nn.Linear(int(hidden_dim), 1))
        if final_act == "sigmoid":
            layers.append(torch.nn.Sigmoid())
        elif final_act == "relu":
            layers.append(torch.nn.ReLU())
        elif final_act != "none":
            raise ValueError(f"Unsupported SAFE MLP final_act_layer: {final_act}")
        self.projector = torch.nn.Sequential(*layers)
        self.cumsum = bool(cumsum)
        self.rmean = bool(rmean)

    def forward(self, batch):
        x = batch["features"]
        if x.ndim == 4:
            feature_masks = batch.get("feature_masks")
            if feature_masks is None:
                feature_masks = torch.ones(x.shape[:3], dtype=x.dtype, device=x.device)
            feature_masks = feature_masks.to(dtype=x.dtype, device=x.device)
            denominator = feature_masks.sum(dim=2, keepdim=True).clamp_min(1.0)
            x = (x * feature_masks.unsqueeze(-1)).sum(dim=2) / denominator
        scores = self.projector(x)
        if self.cumsum or self.rmean:
            scores = scores.cumsum(dim=1)
            if self.rmean:
                scores = scores / scores.new_ones(scores.shape).cumsum(dim=1)
        return scores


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
    def __init__(self, config_path, ckpt_path, threshold, token_idx_rel=None, device="auto"):
        self.config_path = Path(config_path)
        self.ckpt_path = Path(ckpt_path)
        self.threshold = float(threshold)
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else device
        if self.device == "auto":
            self.device = "cpu"
        if not self.config_path.exists():
            raise FileNotFoundError(f"SAFE detector config not found: {self.config_path}")
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"SAFE detector checkpoint not found: {self.ckpt_path}")

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        if token_idx_rel is not None:
            self.cfg.setdefault("dataset", {})["token_idx_rel"] = token_idx_rel
        self.token_idx_rel = self.cfg.get("dataset", {}).get("token_idx_rel", "mean")

        state_dict = torch.load(self.ckpt_path, map_location="cpu")
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        input_dim = _infer_safe_input_dim(state_dict)
        model_cfg = self.cfg.get("model", {})
        self.num_classes = _infer_safe_num_classes(state_dict, model_cfg)
        self.n_history_steps = int(model_cfg.get("n_history_steps", -1))
        model_name = str(model_cfg.get("name", "lstm")).lower()
        self.model_name = model_name
        if model_name == "lstm":
            self.model = _SafeLstmModel(
                input_dim=input_dim,
                hidden_dim=model_cfg.get("hidden_dim", 256),
                n_layers=model_cfg.get("n_layers", 1),
                num_classes=self.num_classes,
                dropout=model_cfg.get("dropout", 0.0),
                cumsum=model_cfg.get("cumsum", False),
                rmean=model_cfg.get("rmean", False),
            )
        elif model_name in {"indep", "mlp"}:
            self.model = _SafeIndepModel(
                input_dim=input_dim,
                hidden_dim=model_cfg.get("hidden_dim", 256),
                n_layers=model_cfg.get("n_layers", 1),
                final_act=model_cfg.get("final_act_layer", "sigmoid"),
                cumsum=model_cfg.get("cumsum", False),
                rmean=model_cfg.get("rmean", False),
            )
        elif model_name in {"causal_transformer", "transformer"}:
            self.model = _SafeCausalTransformerModel(
                input_dim, model_cfg, self.num_classes
            )
        else:
            raise ValueError(f"Unsupported SAFE detector model: {model_name}")
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        self.hidden_history = []
        self.feature_mask_history = []
        self.total_updates = 0
        self.unsafe_count = 0
        dataset_cfg = self.cfg.get("dataset", {})
        self.dataset_name = dataset_cfg.get("name")
        self.real_latent_only = bool(dataset_cfg.get("real_latent_only", False))
        self.latent_residual = bool(dataset_cfg.get("latent_residual", False))
        self.latent_delta_residual = bool(dataset_cfg.get("latent_delta_residual", False))
        self.latent_delta_pair = bool(dataset_cfg.get("latent_delta_pair", False))
        self.rgb_reencoded_residual = bool(dataset_cfg.get("rgb_reencoded_residual", False))
        self.rgb_reencoded_delta_residual = bool(dataset_cfg.get("rgb_reencoded_delta_residual", False))
        self.rgb_reencoded_delta_pair = bool(dataset_cfg.get("rgb_reencoded_delta_pair", False))
        self.rgb_reencoded_current_delta_pair = bool(
            dataset_cfg.get("rgb_reencoded_current_delta_pair", False)
        )
        self.rgb_reencoded_real_first_current_delta_pair = bool(
            dataset_cfg.get("rgb_reencoded_real_first_current_delta_pair", False)
        )
        configured_encoder = dataset_cfg.get("real_latent_encoder")
        if configured_encoder is not None:
            configured_encoder = str(configured_encoder).lower()
            if configured_encoder not in {"vae", "dino"}:
                raise ValueError(
                    "SAFE detector dataset.real_latent_encoder must be 'vae' or 'dino', "
                    f"got {configured_encoder!r}."
                )
        self.real_latent_encoder = configured_encoder
        if self.real_latent_only and self.real_latent_encoder is None:
            # Backward compatibility for detector configs created before the
            # encoder choice was stored explicitly.
            self.real_latent_encoder = "dino" if input_dim == 768 else "vae"
        self.input_mode = "latent_pair" if (
            dataset_cfg.get("name") == "lingbotva_latent_pair"
            or dataset_cfg.get("name") == "lingbotva_timestep"
            or dataset_cfg.get("feat_name") == "latent_pair"
        ) else "hidden_state"
        self.input_dim = input_dim
        print(
            f"[safe_detector] loaded ckpt={self.ckpt_path} config={self.config_path} "
            f"threshold={self.threshold:.6f} token_idx_rel={self.token_idx_rel} "
            f"input_dim={input_dim} num_classes={self.num_classes} input_mode={self.input_mode} "
            f"real_latent_only={self.real_latent_only} "
            f"latent_residual={self.latent_residual} "
            f"latent_delta_residual={self.latent_delta_residual} "
            f"latent_delta_pair={self.latent_delta_pair} "
            f"rgb_reencoded_residual={self.rgb_reencoded_residual} "
            f"rgb_reencoded_delta_residual={self.rgb_reencoded_delta_residual} "
            f"rgb_reencoded_delta_pair={self.rgb_reencoded_delta_pair} "
            f"rgb_reencoded_current_delta_pair={self.rgb_reencoded_current_delta_pair} "
            f"rgb_reencoded_real_first_current_delta_pair={self.rgb_reencoded_real_first_current_delta_pair} "
            f"model={self.model_name} "
            f"real_latent_encoder={self.real_latent_encoder} device={self.device}",
            flush=True,
        )

    def reset(self):
        self.hidden_history = []
        self.feature_mask_history = []
        self.unsafe_count = 0
        self.total_updates = 0
        if hasattr(self.model, "reset_cache"):
            self.model.reset_cache()

    def _append_feature(self, feature, feature_mask):
        self.total_updates += 1
        self.hidden_history.append(feature)
        self.feature_mask_history.append(feature_mask)
        # Transformer KV caches are bounded internally. Keep the episode-level
        # feature list so a policy/IDM detector can rebuild a stale cache after
        # control switches between their two model instances.
        if self.model_name not in {"causal_transformer", "transformer"} and self.n_history_steps > 0:
            overflow = len(self.hidden_history) - self.n_history_steps
            if overflow > 0:
                del self.hidden_history[:overflow]
                del self.feature_mask_history[:overflow]

    def _attach_class_probabilities(self, result):
        if self.last_class_probabilities is not None:
            result["class_probabilities"] = {
                "normal": self.last_class_probabilities[0],
                "deviation": self.last_class_probabilities[1],
                "unrecoverable": self.last_class_probabilities[2],
            }
        return result

    @property
    def uses_latent_pair(self):
        return self.input_mode == "latent_pair"

    def _score_features(self, feature_history, mask_history=None):
        max_rows = max(feature.shape[0] for feature in feature_history)
        feature_dim = feature_history[0].shape[-1]
        features_np = np.zeros((len(feature_history), max_rows, feature_dim), dtype=np.float32)
        masks_np = np.zeros((len(feature_history), max_rows), dtype=np.float32)
        for i, feature in enumerate(feature_history):
            rows = feature.shape[0]
            features_np[i, :rows] = feature
            if mask_history is None:
                masks_np[i, :rows] = 1.0
            else:
                masks_np[i, :len(mask_history[i])] = mask_history[i]

        features = torch.from_numpy(features_np).unsqueeze(0).to(self.device)
        valid_masks = torch.ones((1, features.shape[1]), dtype=torch.float32, device=self.device)
        feature_masks = torch.from_numpy(masks_np).unsqueeze(0).to(self.device)
        with torch.no_grad():
            if self.model_name in {"causal_transformer", "transformer"}:
                pooled = (
                    (features * feature_masks.unsqueeze(-1)).sum(dim=2)
                    / feature_masks.sum(dim=2, keepdim=True).clamp_min(1.0)
                )
                cache_position = int(getattr(self.model, "_cache_position", 0))
                expected_previous_steps = pooled.shape[1] - 1
                if cache_position != expected_previous_steps:
                    # The other detector instance may have appended to the
                    # shared history while this instance was idle.
                    self.model.reset_cache()
                    probabilities = None
                    for step in range(pooled.shape[1]):
                        probabilities = self.model.forward_step(pooled[:, step])
                else:
                    probabilities = self.model.forward_step(pooled[:, -1])
                last_probabilities = probabilities[0, 0].detach().cpu()
            else:
                score_seq = self.model({
                    "features": features,
                    "valid_masks": valid_masks,
                    "feature_masks": feature_masks,
                })
                last_probabilities = score_seq[0, -1].detach().cpu()
        if self.num_classes > 2:
            self.last_class_probabilities = last_probabilities.numpy().tolist()
            score = float(1.0 - last_probabilities[0].item())
        else:
            self.last_class_probabilities = None
            score = float(last_probabilities[0].item())
        return score, features_np[-1].shape, masks_np[-1]

    def update(self, hidden_state):
        hidden_state = _normalize_hidden_state(hidden_state)
        feature = process_safe_token_idx_rel(hidden_state, self.token_idx_rel)
        feature = np.asarray(feature, dtype=np.float32).reshape(-1)
        if feature.shape[-1] != self.input_dim:
            raise ValueError(
                f"SAFE detector expected feature dim {self.input_dim}, got {feature.shape[-1]}. "
                "This usually means a latent-pair detector is being fed policy hidden states."
            )
        self.hidden_history.append(feature.reshape(1, -1))
        score, feature_shape, _ = self._score_features(self.hidden_history)
        result = {
            "score": score,
            "threshold": self.threshold,
            "unsafe": bool(score >= self.threshold),
            "history_len": int(len(self.hidden_history)),
            "total_updates": int(self.total_updates),
            "feature_shape": tuple(feature_shape),
        }
        return self._attach_class_probabilities(result)

    def update_latent_pair(self, pred_latents, real_latents, pred_mask=None, real_mask=None):
        if self.dataset_name == "lingbotva_timestep":
            pred_features = _latent_to_timestep_features(pred_latents, self.token_idx_rel)
            if pred_features.shape[-1] != self.input_dim:
                raise ValueError(
                    f"SAFE detector expected timestep latent feature dim {self.input_dim}, "
                    f"got pred={pred_features.shape}."
                )
            result = None
            for step_feature in pred_features:
                result = self.update_timestep_feature(step_feature)
            result["pred_rows"] = int(np.prod(pred_features.shape[:2]))
            result["real_rows"] = 0
            return result

        real_rows = _latent_to_rows(real_latents).astype(np.float32, copy=False)
        if self.latent_delta_residual:
            if pred_latents is None:
                raise ValueError("SAFE delta-residual detector requires predicted latents.")
            pred_frames = _latent_to_frame_rows(pred_latents).astype(np.float32, copy=False)
            real_frames = _latent_to_frame_rows(real_latents).astype(np.float32, copy=False)
            if pred_frames.shape[1:] != real_frames.shape[1:]:
                raise ValueError(
                    "SAFE delta-residual detector requires matching spatial/channel latent dimensions, "
                    f"got pred={pred_frames.shape} real={real_frames.shape}."
                )
            if real_frames.shape[-1] != self.input_dim:
                raise ValueError(
                    f"SAFE delta-residual detector expected feature dim {self.input_dim}, "
                    f"got pred={pred_frames.shape} real={real_frames.shape}."
                )

            if real_frames.shape[0] < 2:
                # Match the v8 loader: retain this timestamp but mask its zero
                # feature because no adjacent real latent pair exists yet.
                residual = np.zeros(
                    (real_frames.shape[1], real_frames.shape[2]),
                    dtype=np.float32,
                )
                feature_mask = np.zeros(residual.shape[0], dtype=np.float32)
                pred_delta_frames = 0
                real_delta_frames = 0
            else:
                pred_frames = _resample_latent_frames(pred_frames, real_frames.shape[0])
                pred_delta = np.diff(pred_frames, axis=0)
                real_delta = np.diff(real_frames, axis=0)
                delta_residual = pred_delta - real_delta
                residual = delta_residual.reshape(-1, delta_residual.shape[-1])
                feature_mask = np.ones(residual.shape[0], dtype=np.float32)
                pred_delta_frames = int(pred_delta.shape[0])
                real_delta_frames = int(real_delta.shape[0])

            self._append_feature(residual, feature_mask)
            score, feature_shape, mask = self._score_features(
                self.hidden_history,
                self.feature_mask_history,
            )
            return {
                "score": score,
                "threshold": self.threshold,
                "unsafe": bool(score >= self.threshold),
                "history_len": int(len(self.hidden_history)),
                "feature_shape": tuple(feature_shape),
                "feature_mask_valid": int(mask.sum()),
                "pred_rows": int(residual.shape[0]),
                "real_rows": int(residual.shape[0]),
                "pred_delta_frames": pred_delta_frames,
                "real_delta_frames": real_delta_frames,
                "delta_residual": True,
            }
        if self.latent_residual:
            if pred_latents is None:
                raise ValueError("SAFE residual detector requires predicted latents.")
            pred_frames = _latent_to_frame_rows(pred_latents).astype(np.float32, copy=False)
            real_frames = _latent_to_frame_rows(real_latents).astype(np.float32, copy=False)
            if pred_frames.shape[1:] != real_frames.shape[1:]:
                raise ValueError(
                    "SAFE residual detector requires matching spatial/channel latent dimensions, "
                    f"got pred={pred_frames.shape} real={real_frames.shape}."
                )
            pred_frames = _resample_latent_frames(pred_frames, real_frames.shape[0])
            residual = (pred_frames - real_frames).reshape(-1, real_frames.shape[-1])
            self.hidden_history.append(residual)
            self.feature_mask_history.append(np.ones(residual.shape[0], dtype=np.float32))
            score, feature_shape, mask = self._score_features(
                self.hidden_history,
                self.feature_mask_history,
            )
            return {
                "score": score,
                "threshold": self.threshold,
                "unsafe": bool(score >= self.threshold),
                "history_len": int(len(self.hidden_history)),
                "feature_shape": tuple(feature_shape),
                "feature_mask_valid": int(mask.sum()),
                "pred_rows": int(pred_frames.shape[0] * pred_frames.shape[1]),
                "real_rows": int(real_frames.shape[0] * real_frames.shape[1]),
            }
        if self.real_latent_only:
            if real_rows.shape[-1] != self.input_dim:
                raise ValueError(
                    f"SAFE detector expected real latent feature dim {self.input_dim}, "
                    f"got real={real_rows.shape}."
                )
            if real_mask is None:
                real_mask = np.ones(real_rows.shape[0], dtype=np.float32)
            else:
                real_mask = np.asarray(real_mask, dtype=np.float32).reshape(-1)
            if real_mask.shape[0] != real_rows.shape[0]:
                raise ValueError(
                    "SAFE real latent mask length mismatch: "
                    f"real_rows={real_rows.shape} real_mask={real_mask.shape}."
                )
            self.hidden_history.append(real_rows)
            self.feature_mask_history.append(real_mask)
            score, feature_shape, mask = self._score_features(
                self.hidden_history,
                self.feature_mask_history,
            )
            return {
                "score": score,
                "threshold": self.threshold,
                "unsafe": bool(score >= self.threshold),
                "history_len": int(len(self.hidden_history)),
                "feature_shape": tuple(feature_shape),
                "feature_mask_valid": int(mask.sum()),
                "pred_rows": 0,
                "real_rows": int(real_rows.shape[0]),
            }

        if pred_latents is None:
            raise ValueError("SAFE latent-pair detector requires predicted latents in pair mode.")
        pred_rows = _latent_to_rows(pred_latents).astype(np.float32, copy=False)
        if pred_rows.shape[-1] != real_rows.shape[-1]:
            raise ValueError(
                "SAFE latent-pair pred/real feature dim mismatch: "
                f"pred={pred_rows.shape} real={real_rows.shape}."
            )
        if pred_rows.shape[-1] != self.input_dim:
            raise ValueError(
                f"SAFE detector expected latent feature dim {self.input_dim}, "
                f"got pred={pred_rows.shape} real={real_rows.shape}."
            )
        feature = np.concatenate([pred_rows, real_rows], axis=0)
        if pred_mask is None:
            pred_mask = np.ones(pred_rows.shape[0], dtype=np.float32)
        else:
            pred_mask = np.asarray(pred_mask, dtype=np.float32).reshape(-1)
        if real_mask is None:
            real_mask = np.ones(real_rows.shape[0], dtype=np.float32)
        else:
            real_mask = np.asarray(real_mask, dtype=np.float32).reshape(-1)
        if pred_mask.shape[0] != pred_rows.shape[0] or real_mask.shape[0] != real_rows.shape[0]:
            raise ValueError(
                "SAFE latent-pair mask length mismatch: "
                f"pred_rows={pred_rows.shape} pred_mask={pred_mask.shape} "
                f"real_rows={real_rows.shape} real_mask={real_mask.shape}."
            )
        feature_mask = np.concatenate([pred_mask, real_mask], axis=0).astype(np.float32, copy=False)
        self.hidden_history.append(feature)
        self.feature_mask_history.append(feature_mask)
        score, feature_shape, mask = self._score_features(self.hidden_history, self.feature_mask_history)
        return self._attach_class_probabilities({
            "score": score,
            "threshold": self.threshold,
            "unsafe": bool(score >= self.threshold),
            "history_len": int(len(self.hidden_history)),
            "total_updates": int(self.total_updates),
            "feature_shape": tuple(feature_shape),
            "feature_mask_valid": int(mask.sum()),
            "pred_rows": int(pred_rows.shape[0]),
            "real_rows": int(real_rows.shape[0]),
        })

    def update_timestep_feature(self, step_feature):
        """Score one already token-reduced timestep and append it to history."""
        step_feature = np.asarray(step_feature, dtype=np.float32)
        if step_feature.ndim == 1:
            step_feature = step_feature.reshape(1, -1)
        if step_feature.ndim != 2 or step_feature.shape[-1] != self.input_dim:
            raise ValueError(
                "SAFE timestep feature must have shape [rows, feature_dim], "
                f"got {step_feature.shape}, expected feature_dim={self.input_dim}."
            )
        self.hidden_history.append(step_feature)
        self.feature_mask_history.append(np.ones(step_feature.shape[0], dtype=np.float32))
        score, feature_shape, mask = self._score_features(
            self.hidden_history,
            self.feature_mask_history,
        )
        return self._attach_class_probabilities({
            "score": score,
            "threshold": self.threshold,
            "unsafe": bool(score >= self.threshold),
            "history_len": int(len(self.hidden_history)),
            "total_updates": int(self.total_updates),
            "feature_shape": tuple(feature_shape),
            "feature_mask_valid": int(mask.sum()),
        })

    def update_feature_rows(self, step_feature, feature_mask):
        """Append one precomputed frame feature with an explicit spatial mask."""
        step_feature = np.asarray(step_feature, dtype=np.float32)
        if step_feature.ndim == 1:
            step_feature = step_feature.reshape(1, -1)
        feature_mask = np.asarray(feature_mask, dtype=np.float32).reshape(-1)
        if step_feature.ndim != 2 or step_feature.shape[-1] != self.input_dim:
            raise ValueError(
                f"SAFE RGB frame feature has shape {step_feature.shape}; "
                f"expected [rows, {self.input_dim}]."
            )
        if len(feature_mask) != len(step_feature):
            raise ValueError(
                f"SAFE RGB feature mask length {len(feature_mask)} does not match rows {len(step_feature)}."
            )
        self._append_feature(step_feature, feature_mask)
        score, feature_shape, mask = self._score_features(
            self.hidden_history,
            self.feature_mask_history,
        )
        return self._attach_class_probabilities({
            "score": score,
            "threshold": self.threshold,
            "unsafe": bool(score >= self.threshold),
            "history_len": int(len(self.hidden_history)),
            "total_updates": int(self.total_updates),
            "feature_shape": tuple(feature_shape),
            "feature_mask_valid": int(mask.sum()),
        })


def execute_action_chunk_safe(
    task_env,
    action,
    init_eef_pose,
    prompt,
    format_obs_fn,
    start_frame_idx=0,
    safe_detector_result=None,
    safe_detector=None,
    pred_latents=None,
    dino_encoder=None,
    vae_encoder=None,
    pred_frames=None,
    pred_video_sequence=None,
    real_video_sequence=None,
    safe_timestep=None,
    safe_step_limit=None,
    stop_on_safe_detection=False,
    mismatch_log_prefix=None,
    rollout_log_prefix=None,
    unsafe_streak_state=None,
    detector_frame_history=None,
):
    action = np.asarray(action)
    assert action.shape[2] % 4 == 0
    action_per_frame = action.shape[2] // 4

    def rollout_log(message):
        if rollout_log_prefix:
            print(f"{rollout_log_prefix} {message}", flush=True)

    latent_detector_history = detector_frame_history if detector_frame_history is not None else []
    detector_history_start = len(latent_detector_history)
    unsafe_streak_state = unsafe_streak_state if unsafe_streak_state is not None else {"count": 0}
    previous_rgb_features = {"pred": None, "real": None}

    def encode_rgb_frame(frame):
        if safe_detector.real_latent_encoder == "dino":
            if dino_encoder is None:
                raise ValueError("RGB-reencoded DINO SAFE detector requires a DINO encoder.")
            features_by_cam = dino_encoder.encode_obs_frame_multi(frame)
            return np.concatenate(
                [_latent_to_rows(features_by_cam[cam_key]) for cam_key in (
                    "observation.images.cam_high",
                    "observation.images.cam_left_wrist",
                    "observation.images.cam_right_wrist",
                )],
                axis=0,
            ).astype(np.float32, copy=False)
        if vae_encoder is None:
            raise ValueError("RGB-reencoded VAE SAFE detector requires a VAE encoder.")
        return _latent_to_rows(
            vae_encoder.encode_obs_frames([frame])
        ).astype(np.float32, copy=False)

    def count_unsafe_result(result):
        """Track consecutive unsafe detector results across the episode."""
        if result is None or result.get("_unsafe_counted", False):
            return 0
        result["_unsafe_counted"] = True
        if bool(result.get("unsafe", False)):
            unsafe_streak_state["count"] += 1
        else:
            unsafe_streak_state["count"] = 0
        result["unsafe_count"] = int(unsafe_streak_state["count"])
        return result["unsafe_count"]

    def update_latent_pair_detector(pred_obs_prefix, real_obs_prefix):
        if safe_detector is None or not safe_detector.uses_latent_pair:
            return None
        if safe_detector.latent_delta_pair:
            real_source = list(real_obs_prefix or [])
            if not real_source or pred_latents is None:
                raise ValueError("Latent delta-pair SAFE detector requires predicted latents and real observations.")
            if vae_encoder is None:
                raise ValueError("Latent delta-pair SAFE detector requires a VAE encoder.")
            real_frames = _latent_to_frame_rows(
                vae_encoder.encode_obs_frames(real_source)
            ).astype(np.float32, copy=False)
            pred_frames_local = _latent_to_frame_rows(pred_latents).astype(np.float32, copy=False)
            if pred_frames_local.shape[1:] != real_frames.shape[1:]:
                raise ValueError(
                    "Latent delta-pair pred/real shape mismatch: "
                    f"pred={pred_frames_local.shape} real={real_frames.shape}."
                )
            if len(real_frames) < 2:
                pair = np.zeros((real_frames.shape[1], real_frames.shape[2] * 2), dtype=np.float32)
                feature_mask = np.zeros(pair.shape[0], dtype=np.float32)
                pred_delta_frames = real_delta_frames = 0
            else:
                pred_frames_local = _resample_latent_frames(pred_frames_local, len(real_frames))
                pred_delta = pred_frames_local[-1] - pred_frames_local[-2]
                real_delta = real_frames[-1] - real_frames[-2]
                pair = np.concatenate([pred_delta, real_delta], axis=-1)
                feature_mask = np.ones(pair.shape[0], dtype=np.float32)
                pred_delta_frames = real_delta_frames = 1
            result = safe_detector.update_feature_rows(pair, feature_mask)
            latent_detector_history.append({
                "global_update": int(len(latent_detector_history) + 1),
                "frame": int(len(real_source) - 1),
                "score": float(result["score"]), "threshold": float(result["threshold"]),
                "unsafe": bool(result["unsafe"]), "history_len": int(result["history_len"]),
                "total_updates": int(result.get("total_updates", 0)),
                "feature_mask_valid": int(result["feature_mask_valid"]),
                "pred_delta_frames": pred_delta_frames, "real_delta_frames": real_delta_frames,
                "input_mode": "latent_delta_pair",
            })
            rollout_log(
                "safe_detector_latent_delta_pair "
                f"frame_idx={len(real_source) - 1} score={result['score']:.6e} "
                f"unsafe={result['unsafe']} history_len={result['history_len']} "
                f"feature_mask_valid={result['feature_mask_valid']}"
            )
            return result
        if safe_detector.rgb_reencoded_real_first_current_delta_pair:
            frame_idx = len(real_obs_prefix or []) - 1
            if frame_idx < 0:
                raise ValueError("RGB real-first current-delta SAFE detector requires a real observation frame.")
            pred_source = list(pred_frames or []) or list(pred_video_sequence or [])
            if not pred_source:
                raise ValueError("RGB real-first current-delta SAFE detector requires decoded policy RGB frames.")
            pred_frame, _ = _select_padded_item(pred_source, frame_idx)
            pred_feature = encode_rgb_frame(pred_frame)
            real_feature = encode_rgb_frame(real_obs_prefix[-1])
            if pred_feature.shape != real_feature.shape:
                raise ValueError(
                    "RGB real-first current-delta pred/real feature shape mismatch: "
                    f"pred={pred_feature.shape} real={real_feature.shape}."
                )
            previous_pred = previous_rgb_features["pred"]
            previous_real = previous_rgb_features["real"]
            pred_delta = np.zeros_like(pred_feature) if previous_pred is None else pred_feature - previous_pred
            real_delta = np.zeros_like(real_feature) if previous_real is None else real_feature - previous_real
            feature = np.concatenate([real_feature, real_delta, pred_feature, pred_delta], axis=-1)
            feature_mask = np.ones(feature.shape[0], dtype=np.float32)
            previous_rgb_features["pred"] = pred_feature
            previous_rgb_features["real"] = real_feature
            if feature.shape[-1] != safe_detector.input_dim:
                raise ValueError(
                    f"RGB real-first current-delta SAFE detector expected feature dim "
                    f"{safe_detector.input_dim}, got {feature.shape[-1]}."
                )
            result = safe_detector.update_feature_rows(feature, feature_mask)
            latent_detector_history.append({
                "global_update": int(len(latent_detector_history) + 1),
                "frame": int(frame_idx), "score": float(result["score"]),
                "threshold": float(result["threshold"]), "unsafe": bool(result["unsafe"]),
                "history_len": int(result["history_len"]),
                "total_updates": int(result.get("total_updates", 0)),
                "feature_mask_valid": int(result["feature_mask_valid"]),
                "input_mode": "rgb_reencoded_real_first_current_delta_pair",
            })
            rollout_log(
                "safe_detector_rgb_real_first_current_delta_pair "
                f"frame_idx={frame_idx} score={result['score']:.6e} "
                f"threshold={result['threshold']:.6f} unsafe={result['unsafe']} "
                f"history_len={result['history_len']} feature_mask_valid={result['feature_mask_valid']}"
            )
            return result
        if safe_detector.rgb_reencoded_current_delta_pair:
            frame_idx = len(real_obs_prefix or []) - 1
            if frame_idx < 0:
                raise ValueError("RGB current-delta SAFE detector requires a real observation frame.")
            pred_source = list(pred_frames or []) or list(pred_video_sequence or [])
            if not pred_source:
                raise ValueError("RGB current-delta SAFE detector requires decoded policy RGB frames.")
            pred_frame, _ = _select_padded_item(pred_source, frame_idx)
            pred_feature = encode_rgb_frame(pred_frame)
            real_feature = encode_rgb_frame(real_obs_prefix[-1])
            if pred_feature.shape != real_feature.shape:
                raise ValueError(
                    "RGB current-delta pred/real feature shape mismatch: "
                    f"pred={pred_feature.shape} real={real_feature.shape}."
                )
            previous_pred = previous_rgb_features["pred"]
            previous_real = previous_rgb_features["real"]
            pred_delta = np.zeros_like(pred_feature) if previous_pred is None else pred_feature - previous_pred
            real_delta = np.zeros_like(real_feature) if previous_real is None else real_feature - previous_real
            feature = np.concatenate([pred_feature, pred_delta, real_feature, real_delta], axis=-1)
            feature_mask = np.ones(feature.shape[0], dtype=np.float32)
            previous_rgb_features["pred"] = pred_feature
            previous_rgb_features["real"] = real_feature
            if feature.shape[-1] != safe_detector.input_dim:
                raise ValueError(
                    f"RGB current-delta SAFE detector expected feature dim {safe_detector.input_dim}, "
                    f"got {feature.shape[-1]}."
                )
            result = safe_detector.update_feature_rows(feature, feature_mask)
            latent_detector_history.append({
                "global_update": int(len(latent_detector_history) + 1),
                "frame": int(frame_idx), "score": float(result["score"]),
                "threshold": float(result["threshold"]), "unsafe": bool(result["unsafe"]),
                "history_len": int(result["history_len"]),
                "total_updates": int(result.get("total_updates", 0)),
                "feature_mask_valid": int(result["feature_mask_valid"]),
                "input_mode": "rgb_reencoded_current_delta_pair",
            })
            rollout_log(
                "safe_detector_rgb_current_delta_pair "
                f"frame_idx={frame_idx} score={result['score']:.6e} "
                f"threshold={result['threshold']:.6f} unsafe={result['unsafe']} "
                f"history_len={result['history_len']} feature_mask_valid={result['feature_mask_valid']}"
            )
            return result
        if safe_detector.rgb_reencoded_delta_pair:
            frame_idx = len(real_obs_prefix or []) - 1
            if frame_idx < 0:
                raise ValueError("RGB delta-pair SAFE detector requires a real observation frame.")
            pred_source = list(pred_frames or [])
            if not pred_source:
                pred_source = list(pred_video_sequence or [])
            if not pred_source:
                raise ValueError("RGB delta-pair SAFE detector requires decoded policy RGB frames.")
            pred_frame, _ = _select_padded_item(pred_source, frame_idx)
            pred_feature = encode_rgb_frame(pred_frame)
            real_feature = encode_rgb_frame(real_obs_prefix[-1])
            if pred_feature.shape != real_feature.shape:
                raise ValueError(
                    "RGB delta-pair pred/real feature shape mismatch: "
                    f"pred={pred_feature.shape} real={real_feature.shape}."
                )

            first_frame = previous_rgb_features["pred"] is None
            if first_frame:
                pair = np.zeros(
                    (pred_feature.shape[0], pred_feature.shape[-1] * 2),
                    dtype=np.float32,
                )
                feature_mask = np.zeros(len(pair), dtype=np.float32)
            else:
                pair = np.concatenate(
                    [
                        pred_feature - previous_rgb_features["pred"],
                        real_feature - previous_rgb_features["real"],
                    ],
                    axis=-1,
                )
                feature_mask = np.ones(len(pair), dtype=np.float32)
            previous_rgb_features["pred"] = pred_feature
            previous_rgb_features["real"] = real_feature
            if pair.shape[-1] != safe_detector.input_dim:
                raise ValueError(
                    f"RGB delta-pair SAFE detector expected feature dim {safe_detector.input_dim}, "
                    f"got {pair.shape[-1]}."
                )
            result = safe_detector.update_feature_rows(pair, feature_mask)
            latent_detector_history.append({
                "global_update": int(len(latent_detector_history) + 1),
                "frame": int(frame_idx),
                "score": float(result["score"]),
                "threshold": float(result["threshold"]),
                "unsafe": bool(result["unsafe"]),
                "history_len": int(result["history_len"]),
                "total_updates": int(result.get("total_updates", 0)),
                "feature_mask_valid": int(result["feature_mask_valid"]),
                "input_mode": "rgb_reencoded_delta_pair",
            })
            rollout_log(
                "safe_detector_rgb_delta_pair "
                f"frame_idx={frame_idx} score={result['score']:.6e} "
                f"threshold={result['threshold']:.6f} unsafe={result['unsafe']} "
                f"history_len={result['history_len']} "
                f"feature_mask_valid={result['feature_mask_valid']}"
            )
            return result
        if safe_detector.rgb_reencoded_delta_residual:
            frame_idx = len(real_obs_prefix or []) - 1
            if frame_idx < 0:
                raise ValueError("RGB delta-residual SAFE detector requires a real observation frame.")
            pred_source = list(pred_frames or [])
            if not pred_source:
                pred_source = list(pred_video_sequence or [])
            if not pred_source:
                raise ValueError("RGB delta-residual SAFE detector requires decoded policy RGB frames.")
            pred_frame, _ = _select_padded_item(pred_source, frame_idx)
            real_frame = real_obs_prefix[-1]
            pred_feature = encode_rgb_frame(pred_frame)
            real_feature = encode_rgb_frame(real_frame)
            if pred_feature.shape != real_feature.shape:
                raise ValueError(
                    "RGB delta-residual pred/real feature shape mismatch: "
                    f"pred={pred_feature.shape} real={real_feature.shape}."
                )

            first_frame = previous_rgb_features["pred"] is None
            if first_frame:
                residual = np.zeros_like(pred_feature)
                feature_mask = np.zeros(len(residual), dtype=np.float32)
            else:
                residual = (
                    pred_feature - previous_rgb_features["pred"]
                    - real_feature + previous_rgb_features["real"]
                )
                feature_mask = np.ones(len(residual), dtype=np.float32)
            previous_rgb_features["pred"] = pred_feature
            previous_rgb_features["real"] = real_feature
            result = safe_detector.update_feature_rows(residual, feature_mask)
            latent_detector_history.append({
                "global_update": int(len(latent_detector_history) + 1),
                "frame": int(frame_idx),
                "score": float(result["score"]),
                "threshold": float(result["threshold"]),
                "unsafe": bool(result["unsafe"]),
                "history_len": int(result["history_len"]),
                "total_updates": int(result["total_updates"]),
                "feature_mask_valid": int(result["feature_mask_valid"]),
                "input_mode": "rgb_reencoded_delta_residual",
            })
            rollout_log(
                "safe_detector_rgb_delta_residual "
                f"frame_idx={frame_idx} score={result['score']:.6e} "
                f"threshold={result['threshold']:.6f} unsafe={result['unsafe']} "
                f"history_len={result['history_len']} "
                f"feature_mask_valid={result['feature_mask_valid']}"
            )
            return result
        if safe_detector.rgb_reencoded_residual:
            frame_idx = len(real_obs_prefix or []) - 1
            pred_source = list(pred_frames or pred_video_sequence or [])
            if frame_idx < 0 or not pred_source:
                raise ValueError("RGB residual SAFE detector requires real and predicted RGB frames.")
            pred_frame, _ = _select_padded_item(pred_source, frame_idx)
            pred_feature = encode_rgb_frame(pred_frame)
            real_feature = encode_rgb_frame(real_obs_prefix[-1])
            if pred_feature.shape != real_feature.shape:
                raise ValueError(f"RGB residual feature shape mismatch: pred={pred_feature.shape} real={real_feature.shape}")
            result = safe_detector.update_feature_rows(
                pred_feature - real_feature,
                np.ones(pred_feature.shape[0], dtype=np.float32),
            )
            latent_detector_history.append({
                "global_update": int(len(latent_detector_history) + 1),
                "frame": int(frame_idx), "score": float(result["score"]),
                "threshold": float(result["threshold"]), "unsafe": bool(result["unsafe"]),
                "history_len": int(result["history_len"]),
                "total_updates": int(result["total_updates"]),
                "feature_mask_valid": int(result["feature_mask_valid"]),
                "input_mode": "rgb_reencoded_residual",
            })
            rollout_log(
                "safe_detector_rgb_residual "
                f"frame_idx={frame_idx} score={result['score']:.6e} "
                f"unsafe={result['unsafe']} history_len={result['history_len']}"
            )
            return result
        if safe_detector.latent_delta_residual:
            # v8 training builds one detector timestep from the current
            # chunk's cumulative observation prefix. Do not prepend episode
            # history here: it would align old real frames against the current
            # policy prediction chunk.
            real_source = list(real_obs_prefix or [])
            if not real_source:
                raise ValueError("Delta-residual SAFE detector requires real observation frames.")
            if pred_latents is None:
                raise KeyError("Delta-residual SAFE detector requires predicted VAE latents.")
            if vae_encoder is None:
                raise ValueError("Delta-residual SAFE detector requires a VAE encoder.")

            real_latents = vae_encoder.encode_obs_frames(real_source)
            result = safe_detector.update_latent_pair(pred_latents, real_latents)
            latent_detector_history.append({
                "frame": int(len(real_source) - 1),
                "score": float(result["score"]),
                "threshold": float(result["threshold"]),
                "unsafe": bool(result["unsafe"]),
                "history_len": int(result["history_len"]),
                "feature_mask_valid": int(result["feature_mask_valid"]),
                "pred_delta_frames": int(result["pred_delta_frames"]),
                "real_delta_frames": int(result["real_delta_frames"]),
                "input_mode": "latent_delta_residual",
            })
            rollout_log(
                "safe_detector_latent_delta_residual "
                f"frame_idx={len(real_source) - 1} score={result['score']:.6e} "
                f"threshold={result['threshold']:.6f} unsafe={result['unsafe']} "
                f"history_len={result['history_len']} "
                f"delta_frames={result['real_delta_frames']} "
                f"feature_mask_valid={result['feature_mask_valid']}"
            )
            return result
        if safe_detector.latent_residual:
            history_prefix = list(real_obs_prefix or [])
            history_base = list(real_video_sequence or [])
            if history_base:
                real_source = history_base + history_prefix[1:]
            else:
                real_source = history_prefix
            if not real_source:
                raise ValueError("Residual SAFE detector requires real observation frames.")

            if safe_detector.real_latent_encoder == "dino":
                if dino_encoder is None:
                    raise ValueError("Residual DINO SAFE detector requires a DINO encoder.")
                pred_source = pred_video_sequence if pred_video_sequence is not None else pred_obs_prefix
                if not pred_source:
                    raise ValueError("Residual DINO SAFE detector requires predicted frames.")
                pred_frame = pred_source[-1]
                real_frame = real_source[-1]
                pred_dino_latents, real_dino_latents, pred_mask, real_mask = _build_dino_latent_pair_feature(
                    pred_frame,
                    real_frame,
                    dino_encoder,
                )
                result = safe_detector.update_latent_pair(
                    pred_dino_latents,
                    real_dino_latents,
                    pred_mask,
                    real_mask,
                )
            else:
                if pred_latents is None:
                    raise KeyError("Residual VAE SAFE detector requires predicted latent features.")
                if vae_encoder is None:
                    raise ValueError("Residual VAE SAFE detector requires a VAE encoder.")
                real_latents = vae_encoder.encode_obs_frames(real_source)
                result = safe_detector.update_latent_pair(pred_latents, real_latents)

            latent_detector_history.append({
                "frame": int(len(real_source) - 1),
                "score": float(result["score"]),
                "threshold": float(result["threshold"]),
                "unsafe": bool(result["unsafe"]),
                "history_len": int(result["history_len"]),
                "pred_rows": int(result["pred_rows"]),
                "real_rows": int(result["real_rows"]),
            })
            rollout_log(
                "safe_detector_latent_residual "
                f"frame_idx={len(real_source) - 1} score={result['score']:.6e} "
                f"threshold={result['threshold']:.6f} unsafe={result['unsafe']} "
                f"history_len={result['history_len']}"
            )
            return result
        if safe_detector.real_latent_only:
            history_prefix = list(real_obs_prefix or [])
            history_base = list(real_video_sequence or [])
            if history_base:
                # real_video_sequence contains observations from prior chunks;
                # key_frame_list[0] is the current observation and is already
                # represented by the base at chunk boundaries.
                real_source = history_base + history_prefix[1:]
            else:
                real_source = history_prefix
            if not real_source:
                raise ValueError("Real-latent SAFE detector requires real observation frames.")
            if safe_detector.real_latent_encoder == "dino":
                if dino_encoder is None:
                    raise ValueError("Real-latent DINO SAFE detector requires a DINO encoder.")
                real_latent_by_cam = dino_encoder.encode_obs_frame_multi(real_source[-1])
                real_latents = np.concatenate(
                    [
                        _latent_to_rows(real_latent_by_cam[cam_key])
                        for cam_key in (
                            "observation.images.cam_high",
                            "observation.images.cam_left_wrist",
                            "observation.images.cam_right_wrist",
                        )
                    ],
                    axis=0,
                )
            else:
                if vae_encoder is None:
                    raise ValueError("Real-latent VAE SAFE detector requires a VAE encoder.")
                real_latents = vae_encoder.encode_obs_frames(real_source)
            result = safe_detector.update_latent_pair(None, real_latents)
            latent_detector_history.append({
                "frame": int(len(real_source) - 1),
                "score": float(result["score"]),
                "threshold": float(result["threshold"]),
                "unsafe": bool(result["unsafe"]),
                "history_len": int(result["history_len"]),
                "real_rows": int(result["real_rows"]),
            })
            rollout_log(
                "safe_detector_real_latent "
                f"frame_idx={len(real_source) - 1} score={result['score']:.6e} "
                f"threshold={result['threshold']:.6f} unsafe={result['unsafe']} "
                f"history_len={result['history_len']} real_rows={result['real_rows']}"
            )
            return result
        if safe_detector.input_dim != 768:
            if pred_latents is None:
                raise KeyError("Policy server response does not contain latent for VAE latent-pair SAFE detector.")
            if vae_encoder is None:
                raise ValueError("VAE latent-pair SAFE detector requires a VAE encoder.")
            real_source = real_video_sequence if real_video_sequence is not None else real_obs_prefix
            if not real_source:
                raise ValueError("VAE latent-pair SAFE detector requires real observation frames.")
            target_frames = None
            pred_latents_np = _to_numpy(pred_latents)
            if pred_latents_np.ndim >= 5:
                target_frames = int(pred_latents_np.shape[2])
            real_latents = vae_encoder.encode_obs_frames(real_source, target_frames=target_frames)
            result = safe_detector.update_latent_pair(pred_latents, real_latents)
            rollout_log(
                "safe_detector_vae_latent_pair "
                f"score={result['score']:.6e} threshold={result['threshold']:.6f} "
                f"unsafe={result['unsafe']} history_len={result['history_len']} "
                f"feature_shape={result['feature_shape']} "
                f"pred_rows={result['pred_rows']} real_rows={result['real_rows']}"
            )
        else:
            if dino_encoder is None:
                raise ValueError("DINO latent-pair SAFE detector requires a DINO encoder.")
            pred_source = pred_video_sequence if pred_video_sequence is not None else pred_obs_prefix
            real_source = real_video_sequence if real_video_sequence is not None else real_obs_prefix
            if not pred_source:
                raise ValueError("DINO latent-pair SAFE detector requires predicted frames.")
            if not real_source:
                raise ValueError("DINO latent-pair SAFE detector requires real observation frames.")
            aligned_len = max(len(pred_source), len(real_source))
            if safe_timestep is None:
                frame_idx = min(len(real_obs_prefix) - 1, aligned_len - 1)
            else:
                frame_idx = _select_frame_index(int(safe_timestep), int(safe_step_limit or aligned_len), aligned_len)
            pred_frame, pred_valid = _select_padded_item(pred_source, frame_idx)
            real_frame, real_valid = _select_padded_item(real_source, frame_idx)
            pred_dino_latents, real_dino_latents, pred_mask, real_mask = _build_dino_latent_pair_feature(
                pred_frame,
                real_frame,
                dino_encoder,
                pred_valid=pred_valid,
                real_valid=real_valid,
            )
            result = safe_detector.update_latent_pair(pred_dino_latents, real_dino_latents, pred_mask, real_mask)
            rollout_log(
                "safe_detector_dino_latent_pair "
                f"score={result['score']:.6e} threshold={result['threshold']:.6f} "
                f"unsafe={result['unsafe']} history_len={result['history_len']} "
                f"feature_shape={result['feature_shape']} "
                f"feature_mask_valid={result['feature_mask_valid']} "
                f"frame_idx={frame_idx} pred_valid={pred_valid} real_valid={real_valid} "
                f"pred_rows={result['pred_rows']} real_rows={result['real_rows']}"
            )
        return result

    timestep_frame_features = None
    timestep_frame_cursor = -1
    timestep_detector_history = []
    if (
        safe_detector is not None
        and safe_detector.uses_latent_pair
        and safe_detector.dataset_name == "lingbotva_timestep"
    ):
        if pred_latents is None:
            raise KeyError("Timestep SAFE detector requires predicted latent features.")
        timestep_frame_features = _latent_to_timestep_features(
            pred_latents,
            safe_detector.token_idx_rel,
        )
        if timestep_frame_features.shape[-1] != safe_detector.input_dim:
            raise ValueError(
                "SAFE timestep detector feature dimension mismatch: "
                f"got {timestep_frame_features.shape[-1]}, "
                f"expected {safe_detector.input_dim}."
            )

    def update_timestep_detector(frame_idx):
        nonlocal timestep_frame_cursor
        if timestep_frame_features is None or frame_idx < 0:
            return None
        if frame_idx >= timestep_frame_features.shape[0]:
            return None
        if frame_idx == timestep_frame_cursor:
            return safe_detector_result
        result = safe_detector.update_timestep_feature(timestep_frame_features[frame_idx])
        timestep_frame_cursor = frame_idx
        timestep_detector_history.append({
            "frame": int(frame_idx),
            "score": float(result["score"]),
            "threshold": float(result["threshold"]),
            "unsafe": bool(result["unsafe"]),
            "history_len": int(result["history_len"]),
        })
        rollout_log(
            "safe_detector_timestep_frame "
            f"frame_idx={frame_idx} score={result['score']:.6e} "
            f"threshold={result['threshold']:.6f} unsafe={result['unsafe']} "
            f"history_len={result['history_len']}"
        )
        return result

    def stop_for_safe_detector(result, mismatch_pred_index=0):
        unsafe_count = count_unsafe_result(result)
        if result is None or not bool(result.get("unsafe", False)):
            return None
        if len(executed_steps) < 1:
            # The first observation is only a pre-action warning. Always
            # execute at least one action before allowing SAFE to stop a chunk.
            rollout_log(
                f"safe_detector unsafe streak={unsafe_count}/5 before first action; "
                "continue one action"
            )
            return None
        abort_episode = unsafe_count >= 5
        rollout_log(
            f"safe_detector unsafe streak={unsafe_count}/5; "
            f"{'abort episode' if abort_episode else 'stop current chunk'}"
        )
        obs = format_obs_fn(task_env.get_obs(), prompt)
        if mismatch_log_prefix:
            print(
                f"{mismatch_log_prefix} safe_detector unsafe "
                f"score={result['score']:.6f} threshold={result['threshold']:.6f} "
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
            "safe_detector_threshold": result["threshold"],
            "safe_detector_history_len": result["history_len"],
            "safe_detector_unsafe_count": unsafe_count,
            "abort_episode": abort_episode,
            "safe_detector_frame_history": list(timestep_detector_history) + list(latent_detector_history[detector_history_start:]),
            "env_success": bool(task_env.eval_success),
        }

    executed_steps = []
    count_unsafe_result(safe_detector_result)

    if (
        stop_on_safe_detection
        and len(executed_steps) >= 1
        and safe_detector_result is not None
        and bool(safe_detector_result.get("unsafe", False))
    ):
        obs = format_obs_fn(task_env.get_obs(), prompt)
        if mismatch_log_prefix:
            print(
                f"{mismatch_log_prefix} safe_detector unsafe "
                f"score={safe_detector_result['score']:.6f} "
                f"threshold={safe_detector_result['threshold']:.6f} "
                f"history_len={safe_detector_result['history_len']}",
                flush=True,
            )
        if rollout_log_prefix:
            print(
                f"{rollout_log_prefix} return stop_on_safe_detector "
                f"executed_steps=0 key_frames=1 mismatch_pred_index=0 "
                f"score={safe_detector_result['score']:.6f}",
                flush=True,
            )
        return {
            "executed_steps": [],
            "key_frame_list": [obs],
            "mismatch": True,
            "mismatch_pred_index": 0,
            "safe_detector_mismatch": True,
            "safe_detector_score": safe_detector_result["score"],
            "safe_detector_threshold": safe_detector_result["threshold"],
            "safe_detector_history_len": safe_detector_result["history_len"],
            "safe_detector_frame_history": list(timestep_detector_history) + list(latent_detector_history[detector_history_start:]),
            "env_success": bool(task_env.eval_success),
        }

    key_frame_list = [format_obs_fn(task_env.get_obs(), prompt)]
    if timestep_frame_features is not None:
        safe_detector_result = update_timestep_detector(0)
        stopped = stop_for_safe_detector(safe_detector_result, mismatch_pred_index=0)
        if stopped is not None:
            return stopped
    elif stop_on_safe_detection and safe_detector is not None and safe_detector.uses_latent_pair:
        safe_detector_result = update_latent_pair_detector(pred_frames, key_frame_list)
        stopped = stop_for_safe_detector(safe_detector_result, mismatch_pred_index=0)
        if stopped is not None:
            return stopped
    # rollout_log(
    #     "begin "
    #     f"action_shape={tuple(action.shape)} start_frame_idx={start_frame_idx} "
    #     f"action_per_frame={action_per_frame} pred_frames={len(pred_frames) if pred_frames else 0} "
    #     f"safe_score={safe_detector_result.get('score') if safe_detector_result else None}"
    # )

    last_raw_step = None
    i = start_frame_idx
    j = 0
    total_i = action.shape[1]
    total_j = action.shape[2]

    while True:
        pred_idx = len(key_frame_list)
        if pred_frames and pred_idx >= len(pred_frames):
            rollout_log(
                "return pred_frames_exhausted "
                f"executed_steps={len(executed_steps)} key_frames={len(key_frame_list)} "
                f"env_success={bool(task_env.eval_success)}"
            )
            break

        if timestep_frame_features is not None:
            # The first chunk executes from frame 1 because frame 0 is the
            # current observation; later chunks execute from frame 0.
            detector_frame_idx = len(key_frame_list) - 1 + start_frame_idx
            safe_detector_result = update_timestep_detector(detector_frame_idx)
            stopped = stop_for_safe_detector(
                safe_detector_result,
                mismatch_pred_index=detector_frame_idx,
            )
            if stopped is not None:
                stopped["executed_steps"] = list(executed_steps)
                stopped["key_frame_list"] = list(key_frame_list)
                return stopped

        if i < total_i and j < total_j:
            raw_action_step = action[:, i, j].flatten()
            last_raw_step = raw_action_step.copy()
        else:
            raw_action_step = last_raw_step
        if raw_action_step is None:
            break

        executed_steps.append(raw_action_step)
        task_env.take_action(action_step_to_ee_action(raw_action_step, init_eef_pose), action_type='ee')

        if (j + 1) % action_per_frame == 0:
            key_frame_list.append(format_obs_fn(task_env.get_obs(), prompt))
            if safe_detector is not None and (
            safe_detector.real_latent_only
            or safe_detector.latent_residual
            or safe_detector.latent_delta_residual
            or safe_detector.latent_delta_pair
            or safe_detector.rgb_reencoded_real_first_current_delta_pair
            or safe_detector.rgb_reencoded_current_delta_pair
                or safe_detector.rgb_reencoded_delta_pair
                or safe_detector.rgb_reencoded_delta_residual
                or safe_detector.rgb_reencoded_residual
            ):
                safe_detector_result = update_latent_pair_detector(None, key_frame_list)
                stopped = stop_for_safe_detector(
                    safe_detector_result,
                    mismatch_pred_index=len(key_frame_list) - 1,
                )
                if stopped is not None:
                    stopped["executed_steps"] = list(executed_steps)
                    stopped["key_frame_list"] = list(key_frame_list)
                    return stopped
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

    return {
        "executed_steps": executed_steps,
        "key_frame_list": key_frame_list,
        "mismatch": False,
        "mismatch_pred_index": None,
        "safe_detector_mismatch": False,
        "safe_detector_score": safe_detector_result.get("score") if safe_detector_result else None,
        "safe_detector_threshold": safe_detector_result.get("threshold") if safe_detector_result else None,
        "safe_detector_history_len": safe_detector_result.get("history_len") if safe_detector_result else None,
        "safe_detector_frame_history": list(timestep_detector_history) + list(latent_detector_history[detector_history_start:]),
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

    这里不负责做像素反归一化。策略/IDM 输出的视频帧可能仍处于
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
    下半部分：IDM模型预测的未来想象视频
    新增逻辑：预测图像序列长度自动对齐真实观测帧数，长短序列均匀重采样匹配
    Args:
        real_obs_list: 每一步真实观测字典列表，含三路RGB图像
        imagined_video: IDM预测的多帧想象画面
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

def add_policy_only_chunk_to_idm_buffer(
    idm_buffer,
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

    idm_buffer.add({
        "task": task_name,
        "prompt": prompt,
        "seed": now_seed,
        "episode": episode,
        "chunk": chunk_idx,
        "policy_action": np.asarray(policy_action) if policy_action is not None else None,
        "policy_video": list(policy_video) if policy_video is not None else None,
        "policy_observations": real_obs,
        "policy_executed_steps": np.asarray(executed_steps),
        "idm_action": None,
        "idm_observations": None,
        "idm_executed_steps": None,
        "executed_action": executed_action,
        "real_video": real_obs,
        "policy_safe_detector_score": policy_safe.get("safe_detector_score"),
        "policy_safe_detector_threshold": policy_safe.get("safe_detector_threshold"),
        "policy_safe_detector_history_len": policy_safe.get("safe_detector_history_len"),
        "policy_safe_detector_frame_history": policy_safe.get("safe_detector_frame_history"),
        "policy_mismatch": bool(policy_safe.get("mismatch", False)),
        "policy_safe_detector_mismatch": bool(policy_safe.get("safe_detector_mismatch", False)),
        "idm_mismatch": False,
        "env_success": succ,
    })

    return executed_action


def get_policy_action_condition_for_idm(policy_action, mismatch_pred_index):
    if policy_action is None or mismatch_pred_index is None:
        return None
    action = np.asarray(policy_action)
    if action.ndim != 3 or action.shape[2] <= 0:
        return None
    if action.shape[2] % 4 != 0:
        raise ValueError(f"policy action width must be divisible by 4, got shape={action.shape}")

    steps_per_key_frame = action.shape[2] // 4
    condition_step_index = int(mismatch_pred_index) * steps_per_key_frame - 1
    if condition_step_index < 0:
        return None

    total_steps = action.shape[1] * action.shape[2]
    condition_step_index = min(condition_step_index, total_steps - 1)
    frame_idx = condition_step_index // action.shape[2]
    action_idx = condition_step_index % action.shape[2]
    return action[:, frame_idx, action_idx].reshape(-1).astype(np.float32)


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


def main(usr_args):
    """
    程序主入口调度函数
    1. 读取任务yaml、相机/机器人配置、随机域参数
    2. 区分单机械臂/双异构机械臂配置
    3. 创建存储目录、打印全局配置信息
    4. 动态加载仿真任务环境
    5. 初始化Policy、IDM两个远程WebSocket模型客户端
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
    save_root = Path(args["save_root"]) / f"stseed-{st_seed}"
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

    # 连接策略模型和idm模型
    websocket_infer_timeout = usr_args.get("websocket_infer_timeout", 900)
    policy_model = WebsocketClientPolicy(
        port=usr_args['port'],
        request_timeout=websocket_infer_timeout,
        role="policy",
    )
    idm_port = usr_args.get("idm_port", usr_args["port"])
    if idm_port == usr_args["port"]:
        print(
            "\033[93mWarning:\033[0m idm_port is the same as policy port. "
            "This only works if the server isolates state per connection."
        )
    idm_model = WebsocketClientPolicy(
        port=idm_port,
        request_timeout=websocket_infer_timeout,
        role="idm",
    )
    safe_detector = SafeFailureDetector(
        config_path=usr_args["safe_detector_config"],
        ckpt_path=usr_args["safe_detector_ckpt"],
        threshold=usr_args["safe_detector_threshold"],
        token_idx_rel=usr_args.get("safe_detector_token_idx_rel"),
        device=usr_args.get("safe_detector_device", "auto"),
    )
    safe_dino_encoder = None
    safe_vae_encoder = None
    if safe_detector.uses_latent_pair:
        if safe_detector.real_latent_only and safe_detector.real_latent_encoder == "dino":
            safe_dino_encoder = RobotwinDinoEncoder(
                device=usr_args.get("safe_dino_device", "auto"),
                dino_repo_path=usr_args.get("safe_dino_repo_path"),
            )
        elif safe_detector.real_latent_only and safe_detector.real_latent_encoder == "vae":
            safe_vae_encoder = RobotwinVaeEncoder(
                config_name=usr_args.get("safe_vae_config_name", "robotwin"),
                model_path=usr_args.get("safe_vae_model_path"),
                device=usr_args.get("safe_vae_device", "auto"),
            )
        elif (
            safe_detector.rgb_reencoded_residual
            or safe_detector.rgb_reencoded_delta_residual
            or safe_detector.rgb_reencoded_real_first_current_delta_pair
            or safe_detector.rgb_reencoded_current_delta_pair
            or safe_detector.rgb_reencoded_delta_pair
        ):
            if safe_detector.real_latent_encoder == "dino":
                safe_dino_encoder = RobotwinDinoEncoder(
                    device=usr_args.get("safe_dino_device", "auto"),
                    dino_repo_path=usr_args.get("safe_dino_repo_path"),
                )
            else:
                safe_vae_encoder = RobotwinVaeEncoder(
                    config_name=usr_args.get("safe_vae_config_name", "robotwin"),
                    model_path=usr_args.get("safe_vae_model_path"),
                    device=usr_args.get("safe_vae_device", "auto"),
                )
        elif safe_detector.input_dim != 768:
            safe_vae_encoder = RobotwinVaeEncoder(
                config_name=usr_args.get("safe_vae_config_name", "robotwin"),
                model_path=usr_args.get("safe_vae_model_path"),
                device=usr_args.get("safe_vae_device", "auto"),
            )
        else:
            safe_dino_encoder = RobotwinDinoEncoder(
                device=usr_args.get("safe_dino_device", "auto"),
                dino_repo_path=usr_args.get("safe_dino_repo_path"),
            )
    if usr_args.get("save_latent_pair", False) and safe_vae_encoder is None:
        safe_vae_encoder = RobotwinVaeEncoder(
            config_name=usr_args.get("safe_vae_config_name", "robotwin"),
            model_path=usr_args.get("safe_vae_model_path"),
            device=usr_args.get("safe_vae_device", "auto"),
        )
    idm_safe_detector = None
    if usr_args.get("safe_detector_on_idm", False):
        idm_safe_detector = SafeFailureDetector(
            config_path=usr_args["safe_detector_config"],
            ckpt_path=usr_args["safe_detector_ckpt"],
            threshold=usr_args["safe_detector_threshold"],
            token_idx_rel=usr_args.get("safe_detector_token_idx_rel"),
            device=usr_args.get("safe_detector_device", "auto"),
        )
        if safe_detector.real_latent_only:
            idm_safe_detector.real_latent_only = True
        if idm_safe_detector.uses_latent_pair:
            if idm_safe_detector.real_latent_only and idm_safe_detector.real_latent_encoder == "dino" and safe_dino_encoder is None:
                safe_dino_encoder = RobotwinDinoEncoder(
                    device=usr_args.get("safe_dino_device", "auto"),
                    dino_repo_path=usr_args.get("safe_dino_repo_path"),
                )
            elif idm_safe_detector.real_latent_only and idm_safe_detector.real_latent_encoder == "vae" and safe_vae_encoder is None:
                safe_vae_encoder = RobotwinVaeEncoder(
                    config_name=usr_args.get("safe_vae_config_name", "robotwin"),
                    model_path=usr_args.get("safe_vae_model_path"),
                    device=usr_args.get("safe_vae_device", "auto"),
                )
            elif (
                idm_safe_detector.rgb_reencoded_residual
                or idm_safe_detector.rgb_reencoded_delta_residual
                or idm_safe_detector.rgb_reencoded_real_first_current_delta_pair
                or idm_safe_detector.rgb_reencoded_current_delta_pair
                or idm_safe_detector.rgb_reencoded_delta_pair
            ):
                if idm_safe_detector.real_latent_encoder == "dino" and safe_dino_encoder is None:
                    safe_dino_encoder = RobotwinDinoEncoder(
                        device=usr_args.get("safe_dino_device", "auto"),
                        dino_repo_path=usr_args.get("safe_dino_repo_path"),
                    )
                elif idm_safe_detector.real_latent_encoder == "vae" and safe_vae_encoder is None:
                    safe_vae_encoder = RobotwinVaeEncoder(
                        config_name=usr_args.get("safe_vae_config_name", "robotwin"),
                        model_path=usr_args.get("safe_vae_model_path"),
                        device=usr_args.get("safe_vae_device", "auto"),
                    )
            elif not idm_safe_detector.real_latent_only and idm_safe_detector.input_dim != 768 and safe_vae_encoder is None:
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
                            idm_model,
                            st_seed,
                            test_num=test_num,
                            video_size=video_size,
                            instruction_type=instruction_type,
                            usr_args=usr_args,
                            safe_detector=safe_detector,
                            idm_safe_detector=idm_safe_detector,
                            safe_dino_encoder=safe_dino_encoder,
                            safe_vae_encoder=safe_vae_encoder)


def online_eval_and_collect(task_name,
                            TASK_ENV,
                            args,
                            policy_model,
                            idm_model,
                            st_seed,
                            test_num=100,
                            video_size=None,
                            instruction_type=None,
                            usr_args=None,
                            safe_detector=None,
                            idm_safe_detector=None,
                            safe_dino_encoder=None,
                            safe_vae_encoder=None):
    """
    1.初始化缓存、统计指标；
    2.循环执行test_num个任务 episode；
    3.预运行 demo 校验环境稳定性，不稳定则跳过当前 seed；
    4.生成任务自然语言指令；
    5.重置远端 Policy/IDM 模型状态；
    6.单 episode 内循环执行动作块：
      Policy 预测动作 + 未来想象视频；
      执行动作块，用 DINO 一致性分类器校验真实画面与预测画面是否匹配；
      匹配正常：继续用 Policy 预测，缓存轨迹；
      画面不匹配：切换 IDM 模型基于剩余预测帧重新规划动作兜底；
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
    save_root = Path(args["save_root"]) / f"stseed-{st_seed}"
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
    idm_buffer_capacity = int(usr_args.get("idm_buffer_capacity"))
    max_online_updates = int(usr_args.get("max_online_updates", 1))
    policy_buffer = OnlineDataBuffer("policy", policy_buffer_capacity)
    idm_buffer = OnlineDataBuffer("idm", idm_buffer_capacity)
    buffer_dir = save_root / "online_buffers"
    policy_preload_paths = usr_args.get("policy_preload_online_buffer_paths")
    idm_preload_paths = usr_args.get("idm_preload_online_buffer_paths")
    policy_preload_count = int(usr_args.get("policy_preload_online_buffer_count")) if usr_args.get("policy_preload_online_buffer_count") is not None else policy_buffer_capacity
    idm_preload_count = int(usr_args.get("idm_preload_online_buffer_count")) if usr_args.get("idm_preload_online_buffer_count") is not None else idm_buffer_capacity

    if resume_online_eval:
        policy_resume_path = buffer_dir / policy_buffer.index_buffer_name
        idm_resume_path = buffer_dir / idm_buffer.index_buffer_name
        policy_preloaded = policy_buffer.load_resume(policy_resume_path, max_samples=policy_preload_count)
        idm_preloaded = idm_buffer.load_resume(idm_resume_path, max_samples=idm_preload_count)
        policy_buffer.set_next_episode_index(TASK_ENV.test_num)
        idm_buffer.set_next_episode_index(TASK_ENV.test_num)
    else:
        policy_preloaded = policy_buffer.load(policy_preload_paths, count_as_new=True, max_samples=policy_preload_count)
        idm_preloaded = idm_buffer.load(idm_preload_paths, count_as_new=True, max_samples=idm_preload_count)
    policy_buffer.dump_latest(buffer_dir)
    idm_buffer.dump_latest(buffer_dir)
    print(
        f"[online_buffer] {'resumed' if resume_online_eval else 'preloaded'} policy/idm samples: "
        f"{policy_preloaded}/{idm_preloaded}; "
        f"buffer sizes: {len(policy_buffer)}/{len(idm_buffer)}; "
        f"new episode start indexes(policy/idm): "
        f"{policy_buffer.new_episode_start_index}/{idm_buffer.new_episode_start_index}"
    )
    stats = OnlineEvalStats(
        task_success=TASK_ENV.suc,
        task_total=TASK_ENV.test_num,
        policy_rollout_ok=int(resume_state["policy_rollout_ok"]) if resume_state else 0,
        policy_rollout_total=int(resume_state["policy_rollout_total"]) if resume_state else 0,
        idm_rollout_ok=int(resume_state["idm_rollout_ok"]) if resume_state else 0,
        idm_rollout_total=int(resume_state["idm_rollout_total"]) if resume_state else 0,
        update_count=int(resume_state["update_count"]) if resume_state else 0,
    ) # 全局统计计数器（匹配成功、不匹配、成功任务等）
    # buffer_only模式：仅缓存落盘，不发起远程在线训练更新
    if usr_args.get("online_update_mode", "buffer_only") == "buffer_only":
        print(
            "\033[93mOnline update request disabled:\033[0m buffers will be dumped to disk; "
            "set --online_update_mode remote or subprocess when the update backend is ready."
        )

    progress = tqdm(
        total=max_online_updates,
        desc=f"{task_name} online_eval",
        dynamic_ncols=True,
        leave=True,
        file=sys.__stdout__,
    )
    last_policy_train_metrics = {}
    last_idm_train_metrics = {}
    _update_progress_postfix(progress, stats, last_policy_train_metrics, last_idm_train_metrics)
    async_trainer = None
    if usr_args.get("online_update_mode", "buffer_only") == "subprocess":
        async_trainer = AsyncOnlineTrainer(policy_model, idm_model, save_root, stats, usr_args)

    stop_running_trainers = False
    try:
        while TASK_ENV.test_num < test_num and stats.update_count < max_online_updates:
            success_ratio_threshold = float(usr_args.get("success_ratio_threshold", 0.95))
            if TASK_ENV.test_num > 10:
                succ_rate = TASK_ENV.suc / TASK_ENV.test_num
                if succ_rate >= success_ratio_threshold:
                    print(f"\033[92m提前终止：任务成功率 {succ_rate:.2%} ≥ 阈值 {success_ratio_threshold:.2%}\033[0m")
                    break

            completed_info = async_trainer.poll_completed() if async_trainer is not None else {}
            if completed_info.get("policy_update"):
                completed_policy_metrics = _extract_train_metrics(completed_info.get("policy_update"))
                if completed_policy_metrics:
                    last_policy_train_metrics = completed_policy_metrics
            if completed_info.get("idm_update"):
                completed_idm_metrics = _extract_train_metrics(completed_info.get("idm_update"))
                if completed_idm_metrics:
                    last_idm_train_metrics = completed_idm_metrics

            # 每轮任务前先触发训练。subprocess模式只提交后台训练，不阻塞eval。
            if async_trainer is not None:
                update_info = async_trainer.maybe_submit(policy_buffer, idm_buffer)
            else:
                update_info = flush_buffers_if_full(
                    policy_model,
                    idm_model,
                    policy_buffer,
                    idm_buffer,
                    save_root,
                    stats,
                    usr_args,
                )
            if isinstance(update_info, dict):
                if update_info.get("policy_update"):
                    policy_metrics = _extract_train_metrics(update_info.get("policy_update"))
                    if policy_metrics:
                        last_policy_train_metrics = policy_metrics
                if update_info.get("idm_update"):
                    idm_metrics = _extract_train_metrics(update_info.get("idm_update"))
                    if idm_metrics:
                        last_idm_train_metrics = idm_metrics
            _update_progress_postfix(progress, stats, last_policy_train_metrics, last_idm_train_metrics)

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
            if idm_safe_detector is not None:
                idm_safe_detector.reset()
            if safe_detector is not None and idm_safe_detector is not None:
                # Policy and IDM use the same detector checkpoint. Keep one
                # trajectory-level history when control switches between them.
                idm_safe_detector.hidden_history = safe_detector.hidden_history
                idm_safe_detector.feature_mask_history = safe_detector.feature_mask_history
            unsafe_streak_state = {"count": 0}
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
            

            first = True # 是否首帧
            chunk_idx = 0
            # 开始逐chunk预测
            while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
                current_obs = format_obs(TASK_ENV.get_obs(), prompt)

                ret = policy_model.infer(dict(
                    obs=current_obs,
                    prompt=prompt,
                    decode_latent=True,
                    return_hidden_features=not (safe_detector is not None and safe_detector.uses_latent_pair),
                    collect_hidden_features=not (safe_detector is not None and safe_detector.uses_latent_pair),
                ))
                action = ret["action"]
                safe_detector_result = None
                pred_latents = ret.get("latents")
                if pred_latents is None:
                    pred_latents = ret.get("latent")
                if safe_detector is not None and not safe_detector.uses_latent_pair:
                    hidden_key, hidden_state = extract_safe_hidden_state(ret)
                    if hidden_state is None:
                        raise KeyError(
                            "Policy server response does not contain a SAFE hidden feature. "
                            f"Expected one of {HIDDEN_FEATURE_KEYS}, got keys {list(ret.keys())}."
                        )
                    safe_detector_result = safe_detector.update(hidden_state)
                    print(
                        f"[safe_detector][policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}] "
                        f"hidden_key={hidden_key} score={safe_detector_result['score']:.6f} "
                        f"threshold={safe_detector_result['threshold']:.6f} "
                        f"unsafe={safe_detector_result['unsafe']} "
                        f"history_len={safe_detector_result['history_len']}",
                        flush=True,
                    )
                video = ret.get("video")
                action_shape = action.shape
                D,C,W = action_shape
                frame_length = C * (C-1 if first else C) + 1

                raw_pred_frames = normalize_video_frames(video)
                if raw_pred_frames:
                    # A decoded Wan chunk may contain 13 frames by default.
                    # Align every chunk independently to the number of action
                    # frames that can actually produce observations: the first
                    # chunk reserves one frame for the initial condition.
                    raw_pred_frames = align_seq_length(raw_pred_frames, frame_length)
                pred_frames = pred_frames_to_obs_sequence(raw_pred_frames, current_obs)
                if pred_frames:
                    # Keep the detector and action executor on the same local
                    # frame axis even when the server returned a fixed-length
                    # decoded video.  Do not use policy_video_sequence here:
                    # it spans previous chunks and shifts detector indices.
                    pred_frames = align_seq_length(pred_frames, frame_length)
                if safe_detector is not None and safe_detector.uses_latent_pair:
                    print(
                        f"[safe_detector][policy][episode={TASK_ENV.test_num}] "
                        f"chunk={chunk_idx} first={first} action_frames={frame_length - 1} "
                        f"pred_frames={len(pred_frames)} real_frame_capacity={frame_length - 1}",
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
                    pred_latents=pred_latents,
                    dino_encoder=safe_dino_encoder,
                    vae_encoder=safe_vae_encoder,
                    pred_video_sequence=policy_video_sequence,
                    real_video_sequence=real_video_sequence,
                    safe_timestep=TASK_ENV.take_action_cnt,
                    safe_step_limit=TASK_ENV.step_lim,
                    stop_on_safe_detection=False,
                    mismatch_log_prefix=f"\033[96m[policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}]\033[0m",
                    rollout_log_prefix=f"[rollout][policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}]",
                    unsafe_streak_state=unsafe_streak_state,
                    detector_frame_history=detector_frame_history,
                )
                full_obs_list.extend(policy_exec["key_frame_list"])
                full_action_history.extend(policy_exec["executed_steps"])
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
                            "policy_safe_detector_threshold": policy_exec.get("safe_detector_threshold"),
                            "policy_mismatch": bool(policy_exec.get("mismatch", False)),
                        },
                    })
                policy_safe_summary = {
                    "mismatch": bool(policy_exec.get("mismatch", False)),
                    "safe_detector_mismatch": bool(policy_exec.get("safe_detector_mismatch", False)),
                    "safe_detector_score": policy_exec.get("safe_detector_score"),
                    "safe_detector_threshold": policy_exec.get("safe_detector_threshold"),
                    "safe_detector_history_len": policy_exec.get("safe_detector_history_len"),
                    "safe_detector_frame_history": policy_exec.get("safe_detector_frame_history"),
                }

                if policy_exec.get("abort_episode", False):
                    print(
                        "[safe_detector] consecutive unsafe count reached 5; "
                        "abort current episode and start the next task.",
                        flush=True,
                    )
                    break

                if not policy_exec["mismatch"] or policy_exec["mismatch_pred_index"]>=frame_length-1:# 如果在最后一帧不匹配还是算作成功，因为idm模型无法从仅剩的一帧中推理动作
                    executed_action = add_policy_only_chunk_to_idm_buffer(
                        idm_buffer=idm_buffer,
                        task_name=task_name,
                        prompt=prompt,
                        now_seed=now_seed,
                        episode=TASK_ENV.test_num,
                        chunk_idx=chunk_idx,
                        action_shape=action_shape,
                        executed_steps=policy_exec["executed_steps"],
                        real_obs= policy_exec["key_frame_list"],
                        first=first,
                        succ=policy_exec["env_success"],
                        policy_safe=policy_safe_summary,
                        policy_action=action,
                        policy_video=pred_frames,
                    )
                    
                    stats.policy_rollout_ok += 1
                    real_chunk =  policy_exec["key_frame_list"]
                    imagined_chunk = raw_pred_frames
                    comparison_chunks.append({
                        "real_obs": real_chunk,
                        "imagined_video": imagined_chunk,
                    })

                    msg = (
                        f"first={first}, real_chunk length={len(real_chunk)}, imagined_chunk length={len(imagined_chunk)}, "
                        f"raw action length={len(policy_exec['executed_steps'])}, action shape={executed_action.shape}"
                    )
                    print(msg)

                    if policy_exec["env_success"]:
                        succ = True
                        break
                        
                    if policy_exec["key_frame_list"]:
                        # 这时候policy的预测动作一定是全做完的状态
                        D, C, W = action_shape
                        new_C = C-1 if first else C
                        target_shape = (D, new_C, W)

                        cache_obs, updated_action = pad_policy_cache_inputs(
                            policy_exec["key_frame_list"][1:],
                            policy_exec["executed_steps"],
                            target_shape,
                        )
                        print(
                            f"[policy_kv_cache][policy] raw_obs={len(policy_exec['key_frame_list'][1:])} "
                            f"raw_steps={len(policy_exec['executed_steps'])} padded_obs={len(cache_obs)} "
                            f"state_shape={updated_action.shape}",
                            flush=True,
                        )
                        # 空观测无法编码 latent，不能发 compute_kv_cache。
                        if cache_obs:
                            policy_model.infer(dict(
                                obs=cache_obs,
                                state=updated_action,
                                compute_kv_cache=True,
                            ))
                        else:
                            print("[policy_kv_cache][policy] skip empty cache update", flush=True)
                    first = False
                    chunk_idx += 1
                    continue

                mismatch_pred_index = policy_exec["mismatch_pred_index"] or 0
                current_obs = format_obs(TASK_ENV.get_obs(), prompt)
                remaining_pred_frames = list(pred_frames[mismatch_pred_index:]) if pred_frames else []
                if remaining_pred_frames:
                    remaining_pred_frames[0] = current_obs
                pad_frames = [remaining_pred_frames[-1] for _ in range(frame_length - len(remaining_pred_frames))] if remaining_pred_frames else []
                idm_input_frames = remaining_pred_frames + pad_frames
                idm_action_condition = get_policy_action_condition_for_idm(
                    action,
                    mismatch_pred_index,
                )

                idm_ret = idm_model.infer(dict(
                    obs=idm_input_frames,
                    idm=True,
                    action_condition=idm_action_condition,
                ))
                idm_action = idm_ret["action"]
                stats.idm_rollout_total += 1

                idm_pred_latents = None
                if idm_safe_detector is not None:
                    if not idm_safe_detector.uses_latent_pair:
                        raise ValueError(
                            "IDM SAFE detector currently requires latent-pair mode because "
                            "the IDM websocket response does not return hidden features."
                        )
                    if idm_safe_detector.latent_delta_pair:
                        # IDM does not predict video latents. Its actions are
                        # evaluated against the unexecuted portion of the
                        # current policy prediction, so retain that policy
                        # latent chunk as the v9 delta-pred source.
                        if pred_latents is None:
                            raise KeyError(
                                "v9 IDM SAFE detection requires the current policy response "
                                "to contain 'latents' or 'latent'."
                            )
                        idm_pred_latents = pred_latents
                    if (
                        idm_safe_detector.input_dim != 768
                        and not idm_safe_detector.real_latent_only
                        and not idm_safe_detector.latent_delta_pair
                        and not idm_safe_detector.rgb_reencoded_real_first_current_delta_pair
                        and not idm_safe_detector.rgb_reencoded_current_delta_pair
                        and not idm_safe_detector.rgb_reencoded_delta_pair
                        and not idm_safe_detector.rgb_reencoded_residual
                        and not idm_safe_detector.rgb_reencoded_delta_residual
                    ):
                        if safe_vae_encoder is None:
                            raise ValueError("IDM VAE latent-pair SAFE detector requires a VAE encoder.")
                        idm_target_latent_frames = None
                        if pred_latents is not None:
                            pred_latents_np = _to_numpy(pred_latents)
                            if pred_latents_np.ndim >= 5:
                                idm_target_latent_frames = int(pred_latents_np.shape[2])
                        idm_pred_latents = safe_vae_encoder.encode_obs_frames(
                            idm_input_frames,
                            target_frames=idm_target_latent_frames,
                        )
                    elif (
                        idm_safe_detector.rgb_reencoded_residual
                        or idm_safe_detector.rgb_reencoded_delta_residual
                        or idm_safe_detector.rgb_reencoded_real_first_current_delta_pair
                        or idm_safe_detector.rgb_reencoded_current_delta_pair
                        or idm_safe_detector.rgb_reencoded_delta_pair
                    ) and idm_safe_detector.real_latent_encoder == "dino" and safe_dino_encoder is None:
                        safe_dino_encoder = RobotwinDinoEncoder(
                            device=usr_args.get("safe_dino_device", "auto"),
                            dino_repo_path=usr_args.get("safe_dino_repo_path"),
                        )
                    elif (
                        not idm_safe_detector.real_latent_only
                        and idm_safe_detector.real_latent_encoder == "dino"
                        and safe_dino_encoder is None
                    ):
                        raise ValueError("IDM DINO latent-pair SAFE detector requires a DINO encoder.")

                idm_exec = execute_action_chunk_safe(
                    TASK_ENV,
                    idm_action,
                    init_eef_pose,
                    prompt,
                    format_obs,
                    start_frame_idx=1,
                    pred_frames=remaining_pred_frames, # idm动作要和policy的拼起来，在合适的地方停止继续收集观测
                    safe_detector=idm_safe_detector,
                    pred_latents=idm_pred_latents,
                    dino_encoder=safe_dino_encoder,
                    vae_encoder=safe_vae_encoder,
                    pred_video_sequence=idm_input_frames,
                    real_video_sequence=full_obs_list if full_obs_list else [current_obs],
                    safe_timestep=TASK_ENV.take_action_cnt,
                    safe_step_limit=TASK_ENV.step_lim,
                    stop_on_safe_detection=False,
                    mismatch_log_prefix=f"\033[95m[idm][episode={TASK_ENV.test_num}][chunk={chunk_idx}]\033[0m",
                    rollout_log_prefix=f"[rollout][idm][episode={TASK_ENV.test_num}][chunk={chunk_idx}]",
                    unsafe_streak_state=unsafe_streak_state,
                    detector_frame_history=detector_frame_history,
                )

                full_obs_list.extend(idm_exec["key_frame_list"][1:])
                full_action_history.extend(idm_exec["executed_steps"])
                if usr_args.get("save_latent_pair", False) and latent_pair_chunks:
                    latent_pair_chunks[-1]["real_frames"].extend(idm_exec["key_frame_list"][1:])
                    combined_raw_steps = (
                        list(policy_exec["executed_steps"]) + list(idm_exec["executed_steps"])
                    )
                    latent_pair_chunks[-1]["raw_action"] = np.asarray(combined_raw_steps)
                    latent_pair_chunks[-1]["source_policy_record"].update({
                        "idm_safe_detector_score": idm_exec.get("safe_detector_score"),
                        "idm_safe_detector_threshold": idm_exec.get("safe_detector_threshold"),
                        "idm_mismatch": bool(idm_exec.get("mismatch", False)),
                    })
                idm_safe_summary = {
                    "mismatch": bool(idm_exec.get("mismatch", False)),
                    "safe_detector_mismatch": bool(idm_exec.get("safe_detector_mismatch", False)),
                    "safe_detector_score": idm_exec.get("safe_detector_score"),
                    "safe_detector_threshold": idm_exec.get("safe_detector_threshold"),
                    "safe_detector_history_len": idm_exec.get("safe_detector_history_len"),
                    "safe_detector_frame_history": idm_exec.get("safe_detector_frame_history"),
                }

                if idm_exec.get("abort_episode", False):
                    print(
                        "[safe_detector][idm] consecutive unsafe count reached 5; "
                        "abort current episode and start the next task.",
                        flush=True,
                    )
                    break

                real_chunk = policy_exec["key_frame_list"] + idm_exec["key_frame_list"][1:]
                imagined_chunk = raw_pred_frames
                comparison_chunks.append({
                    "real_obs": real_chunk,
                    "imagined_video": imagined_chunk,
                })

                D, _, W = action_shape
                new_C = C-1 if first else C
                target_shape = (D, new_C, W)
                combined_steps = policy_exec["executed_steps"] + idm_exec["executed_steps"]
                combined_action = action_steps_to_tensor(combined_steps, target_shape)

                msg = (
                    f"[safe_detector] policy_score={policy_safe_summary.get('safe_detector_score')} "
                    f"threshold={policy_safe_summary.get('safe_detector_threshold')} "
                    f"triggered={policy_safe_summary.get('safe_detector_mismatch')} "
                    f"idm_score={idm_safe_summary.get('safe_detector_score')} "
                    f"idm_triggered={idm_safe_summary.get('safe_detector_mismatch')} "
                    f"first={first}, raw policy obs length={len(policy_exec['key_frame_list'])}, "
                    f"raw idm obs length={len(idm_exec['key_frame_list'])}, real_chunk length={len(real_chunk)}, "
                    f"imagined_chunk length={len(imagined_chunk)}, raw policy action length={len(policy_exec['executed_steps'])}, "
                    f"raw idm action length={len(idm_exec['executed_steps'])}, raw action length={len(combined_steps)}, "
                    f"action shape={combined_action.shape}"
                )
                print(msg)

                if len(combined_steps) == 0:
                    print(
                        "[policy_kv_cache][policy_idm] abort episode because policy and IDM "
                        "were both stopped before executing any action.",
                        flush=True,
                    )
                    break

                if not idm_exec["mismatch"]:
                    stats.idm_rollout_ok += 1

                    policy_buffer.add({
                        "task": task_name,
                        "prompt": prompt,
                        "seed": now_seed,
                        "episode": TASK_ENV.test_num,
                        "chunk": chunk_idx,
                        "policy_action": action,
                        "target_action_condition": idm_action_condition,
                        "policy_video": pred_frames,
                        "idm_input_frames": idm_input_frames,
                        "policy_observations":  policy_exec["key_frame_list"],
                        "policy_executed_steps": np.asarray(policy_exec["executed_steps"]),
                        "idm_action": idm_action,
                        "idm_observations": idm_exec["key_frame_list"],
                        "idm_executed_steps": np.asarray(idm_exec["executed_steps"]),
                        "executed_action": np.asarray(combined_action),
                        "real_video": real_chunk,
                        "policy_safe_detector_score": policy_safe_summary.get("safe_detector_score"),
                        "policy_safe_detector_threshold": policy_safe_summary.get("safe_detector_threshold"),
                        "policy_safe_detector_history_len": policy_safe_summary.get("safe_detector_history_len"),
                        "policy_safe_detector_frame_history": policy_safe_summary.get("safe_detector_frame_history"),
                        "idm_safe_detector_score": idm_safe_summary.get("safe_detector_score"),
                        "idm_safe_detector_threshold": idm_safe_summary.get("safe_detector_threshold"),
                        "idm_safe_detector_history_len": idm_safe_summary.get("safe_detector_history_len"),
                        "idm_safe_detector_frame_history": idm_safe_summary.get("safe_detector_frame_history"),
                        "idm_safe_detector_mismatch": bool(idm_safe_summary.get("safe_detector_mismatch", False)),
                        "policy_mismatch": bool(policy_exec["mismatch"]),
                        "policy_safe_detector_mismatch": bool(policy_exec.get("safe_detector_mismatch", False)),
                        "idm_mismatch": bool(idm_exec["mismatch"]),
                        "env_success": bool(idm_exec["env_success"]),
                    })

                if idm_action is not None and idm_exec["key_frame_list"] and idm_exec["executed_steps"]:
                    idm_buffer.add({
                        "task": task_name,
                        "prompt": prompt,
                        "seed": now_seed,
                        "episode": TASK_ENV.test_num,
                        "chunk": chunk_idx,
                        "policy_action": action,
                        "target_action_condition": idm_action_condition,
                        "policy_video": pred_frames,
                        "idm_input_frames": idm_input_frames,
                        "policy_observations":  policy_exec["key_frame_list"],
                        "policy_executed_steps": np.asarray(policy_exec["executed_steps"]),
                        "idm_action": idm_action,
                        "idm_observations": idm_exec["key_frame_list"],
                        "idm_executed_steps": np.asarray(idm_exec["executed_steps"]),
                        "executed_action": np.asarray(combined_action),
                        "real_video": real_chunk,
                        "policy_safe_detector_score": policy_safe_summary.get("safe_detector_score"),
                        "policy_safe_detector_threshold": policy_safe_summary.get("safe_detector_threshold"),
                        "policy_safe_detector_history_len": policy_safe_summary.get("safe_detector_history_len"),
                        "policy_safe_detector_frame_history": policy_safe_summary.get("safe_detector_frame_history"),
                        "idm_safe_detector_score": idm_safe_summary.get("safe_detector_score"),
                        "idm_safe_detector_threshold": idm_safe_summary.get("safe_detector_threshold"),
                        "idm_safe_detector_history_len": idm_safe_summary.get("safe_detector_history_len"),
                        "idm_safe_detector_frame_history": idm_safe_summary.get("safe_detector_frame_history"),
                        "idm_safe_detector_mismatch": bool(idm_safe_summary.get("safe_detector_mismatch", False)),
                        "policy_mismatch": bool(policy_exec["mismatch"]),
                        "policy_safe_detector_mismatch": bool(policy_exec.get("safe_detector_mismatch", False)),
                        "idm_mismatch": bool(idm_exec["mismatch"]),
                        "env_success": bool(idm_exec["env_success"]),
                    })

                if idm_exec["env_success"]:
                    succ = True
                    break

                # 更新policy模型的KV缓存
                if combined_action is not None and real_chunk:
                    raw_cache_obs = policy_exec["key_frame_list"][1:] + idm_exec["key_frame_list"][1:]
                    cache_obs, cache_action = pad_policy_cache_inputs(
                        raw_cache_obs,
                        combined_steps,
                        target_shape,
                    )
                    print(
                        f"[policy_kv_cache][policy_idm] raw_obs={len(raw_cache_obs)} "
                        f"raw_steps={len(combined_steps)} padded_obs={len(cache_obs)} "
                        f"state_shape={cache_action.shape}",
                        flush=True,
                    )
                    if cache_obs:
                        policy_model.infer(dict(
                            obs=cache_obs,
                            state=cache_action,
                            compute_kv_cache=True,
                        ))
                    else:
                        print("[policy_kv_cache][policy_idm] skip empty cache update", flush=True)

                first = False
                chunk_idx += 1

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
                print("\033[91mFail!\033[0m")

            now_id += 1
            TASK_ENV.close_env(clear_cache=((succ_seed + 1) % clear_cache_freq == 0))

            if TASK_ENV.render_freq:
                TASK_ENV.viewer.close()

            TASK_ENV.test_num += 1
            stats.task_total += 1
            progress.update(1)
            _update_progress_postfix(progress, stats, last_policy_train_metrics, last_idm_train_metrics)

            # 数据集写入磁盘
            buffer_dir = save_root / "online_buffers"
            if len(policy_buffer) > 0:
                policy_buffer.dump_latest(buffer_dir)
            if len(idm_buffer) > 0:
                idm_buffer.dump_latest(buffer_dir)

            metrics_dir = save_root / 'metrics' / task_name
            metrics_dir.mkdir(parents=True, exist_ok=True)
            out_json_file = metrics_dir / 'res.json'
            write_json({
                "succ_num": float(TASK_ENV.suc),
                "total_num": float(TASK_ENV.test_num),
                "succ_rate": float(TASK_ENV.suc / max(1, TASK_ENV.test_num)),
                "policy_buffer_size": len(policy_buffer),
                "idm_buffer_size": len(idm_buffer),
                **stats.as_dict(),
            }, out_json_file)

            print(
                f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | \033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
                f"Task success: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => \033[95m{round(TASK_ENV.suc/max(1, TASK_ENV.test_num)*100, 1)}%\033[0m, current seed: \033[90m{now_seed}\033[0m\n"
                f"Policy rollout ok: {stats.policy_rollout_ok}/{stats.policy_rollout_total}, IDM rollout ok: {stats.idm_rollout_ok}/{stats.idm_rollout_total}, "
                f"buffers(policy/idm): {len(policy_buffer)}/{len(idm_buffer)}, updates: {stats.update_count}\n"
                f"total policy buffer size: {policy_buffer.total_samples_added}, total idm buffer size: {idm_buffer.total_samples_added}"
            )
            completed_info = async_trainer.poll_completed() if async_trainer is not None else {}
            if completed_info.get("policy_update"):
                completed_policy_metrics = _extract_train_metrics(completed_info.get("policy_update"))
                if completed_policy_metrics:
                    last_policy_train_metrics = completed_policy_metrics
            if completed_info.get("idm_update"):
                completed_idm_metrics = _extract_train_metrics(completed_info.get("idm_update"))
                if completed_idm_metrics:
                    last_idm_train_metrics = completed_idm_metrics
            _update_progress_postfix(progress, stats, last_policy_train_metrics, last_idm_train_metrics)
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
    parser.add_argument("--idm_port", type=int, default=1108, help="remote IDM socket port; defaults to policy port")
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
        default="/home/jiaxin/src/SAFE/logs/lingbotva_robotwin_rgb_real_first_current_delta_causal_transformer_tri/lingbotva_latent_pair-default-causal_transformer-causal_transformer/20260920/143431/config.yaml",
    )
    parser.add_argument(
        "--safe_detector_ckpt",
        type=str,
        default="/home/jiaxin/src/SAFE/logs/lingbotva_robotwin_rgb_real_first_current_delta_causal_transformer_tri/lingbotva_latent_pair-default-causal_transformer-causal_transformer/20260920/143431/model_final.ckpt",
    )
    parser.add_argument("--safe_detector_threshold", type=float, default=0.5)
    parser.add_argument("--safe_detector_token_idx_rel", type=str, default=None)
    parser.add_argument("--safe_detector_device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--safe_detector_on_idm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--safe_dino_repo_path", type=str, default=None)
    parser.add_argument("--safe_dino_device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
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
    parser.add_argument("--idm_buffer_capacity", type=int, default=512, help="idm replay buffer capacity")
    parser.add_argument("--policy_min_train_samples", type=int, default=32, help="minimum policy replay samples before training")
    parser.add_argument("--idm_min_train_samples", type=int, default=32, help="minimum idm replay samples before training")
    parser.add_argument("--policy_preload_online_buffer_paths", nargs="*", default=None, help="policy dirs/files/globs to preload")
    parser.add_argument("--idm_preload_online_buffer_paths", nargs="*", default=None, help="idm dirs/files/globs to preload")
    parser.add_argument("--policy_preload_online_buffer_count", type=int, default=None, help="number of policy samples loaded from previous replay buffers")
    parser.add_argument("--idm_preload_online_buffer_count", type=int, default=None, help="number of idm samples loaded from previous replay buffers")
    parser.add_argument("--train_online_buffer_path", type=str, default=None, help="temporary override for all subprocess training buffer paths")
    parser.add_argument("--train_collect_same_buffer", action="store_true", default=False, help="use the collected rollout online_buffers for subprocess training, ignoring train_online_buffer_path overrides")
    
    # 模型训练
    parser.add_argument("--policy_online_train_steps", type=int, default=200, help="policy online train steps per replay update")
    parser.add_argument("--idm_online_train_steps", type=int, default=100, help="idm online train steps per replay update")
    parser.add_argument("--policy_online_train_batch_size", type=int, default=1, help="policy online train batch size")
    parser.add_argument("--idm_online_train_batch_size", type=int, default=1, help="idm online train batch size")
    parser.add_argument("--policy_idm_online_train_async", action=argparse.BooleanOptionalAction, default=False, help="allow policy and idm online trainers to run at the same time")
    parser.add_argument("--online_train_request_timeout", type=float, default=86400, help="seconds to wait for one async online train request")
    parser.add_argument("--prestart_online_trainers", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stop_train_daemon_after_request", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--online_train_daemon_stop_timeout", type=float, default=300)
    parser.add_argument("--max_online_updates", type=int, default=100, help="online data buffer flush limit")
    parser.add_argument("--success_ratio_threshold", type=float, default=0.9, help="policy+idm匹配成功率阈值，达到则停止评估")
    parser.add_argument("--push_online_checkpoint", action=argparse.BooleanOptionalAction, default=True)
       
    # 是否续训
    parser.add_argument("--policy_reset_train_state_each_request", action="store_true", default=False)
    parser.add_argument("--policy_reset_step_each_request", action="store_true", default=False)
    parser.add_argument("--idm_reset_train_state_each_request", action="store_true", default=False)
    parser.add_argument("--idm_reset_step_each_request", action="store_true", default=False)

    # 硬件和端口
    parser.add_argument("--policy_train_ngpu", type=int, default=2)
    parser.add_argument("--idm_train_ngpu", type=int, default=2)
    parser.add_argument("--policy_train_cuda_visible_devices", type=str, default="2,3")
    parser.add_argument("--idm_train_cuda_visible_devices", type=str, default="4,5")
    parser.add_argument("--policy_train_master_port", type=int, default=29603)
    parser.add_argument("--idm_train_master_port", type=int, default=29604)

    args = parser.parse_args()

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
        "idm_port",
        "websocket_infer_timeout",
        "resume_online_eval",
        "failureonly",
        "policy_buffer_capacity",
        "idm_buffer_capacity",
        "policy_min_train_samples",
        "idm_min_train_samples",
        "policy_online_train_steps",
        "idm_online_train_steps",
        "policy_online_train_batch_size",
        "idm_online_train_batch_size",
        "policy_idm_online_train_async",
        "online_train_request_timeout",
        "prestart_online_trainers",
        "stop_train_daemon_after_request",
        "online_train_daemon_stop_timeout",
        "policy_preload_online_buffer_paths",
        "idm_preload_online_buffer_paths",
        "train_online_buffer_path",
        "train_collect_same_buffer",
        "policy_preload_online_buffer_count",
        "idm_preload_online_buffer_count",
        "max_online_updates",
        "success_ratio_threshold",
        "online_update_mode",
        "train_config_name",
        "policy_train_ngpu",
        "idm_train_ngpu",
        "policy_train_cuda_visible_devices",
        "idm_train_cuda_visible_devices",
        "policy_train_master_port",
        "idm_train_master_port",
        "push_online_checkpoint",
        "safe_detector_config",
        "safe_detector_ckpt",
        "safe_detector_threshold",
        "safe_detector_token_idx_rel",
        "safe_detector_device",
        "safe_detector_on_idm",
        "safe_dino_repo_path",
        "safe_dino_device",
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
    if config.get("idm_port") is None:
        config["idm_port"] = config["port"]

    return config


if __name__ == "__main__":
    if os.environ.get("RUN_SAPIEN_RENDER_SMOKE_TEST", "0") == "1":
        try:
            Sapien_TEST()
        except Exception as exc:
            print(f"[SAPIEN] smoke test failed, continuing with rollout: {exc}")
    usr_args = parse_args_and_config()
    main(usr_args)
