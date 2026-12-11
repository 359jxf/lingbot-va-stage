import pickle
import importlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
import torch

from evaluation.robotwin.geometry import euler2quat
from evaluation.robotwin.online_comparator import (
    DEFAULT_DINO_CHECKPOINT,
    OnlineLatentComparator,
    OnlineDinoComparator,
    OnlineDinoMotionComparator,
    OnlineDinoSpatialPatchComparator,
    OnlineFlowComparator,
)


CAMERA_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)


class _NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        candidate_modules = [module]
        if module.startswith("numpy._core"):
            candidate_modules.append(module.replace("numpy._core", "numpy.core", 1))
        elif module.startswith("numpy.core"):
            candidate_modules.append(module.replace("numpy.core", "numpy._core", 1))

        last_error = None
        for candidate in candidate_modules:
            try:
                imported = importlib.import_module(candidate)
                return getattr(imported, name)
            except (ModuleNotFoundError, AttributeError) as exc:
                last_error = exc
                continue
        if last_error is not None:
            raise last_error
        return super().find_class(module, name)


def compat_pickle_load(file_obj):
    return _NumpyCompatUnpickler(file_obj).load()


@dataclass
class OnlineDataBuffer:
    name: str
    capacity: int
    samples: list = field(default_factory=list)
    active_sample_ids: list = field(default_factory=list)
    dumped_sample_ids: set = field(default_factory=set)
    sample_files: list = field(default_factory=list)
    new_samples_since_last_train: int = 0
    total_samples_added: int = 0
    preload_sample_count: int = 0
    preload_episode_count: int = 0
    new_episode_start_index: int = 0
    _episode_id_map: dict = field(default_factory=dict)
    _next_episode_index: int = 0

    @property
    def index_buffer_name(self) -> str:
        return f"{self.name}_replay_latest.pkl"

    def _episode_values(self, samples=None):
        values = []
        for sample in self.samples if samples is None else samples:
            episode = sample.get("episode") if isinstance(sample, dict) else None
            if episode is not None:
                values.append(episode)
        return values

    def _episode_count(self, samples=None):
        return len(set(self._episode_values(samples)))

    def _rewrite_new_episode(self, sample):
        if "episode" not in sample:
            return sample
        sample = dict(sample)
        original_episode = sample.get("episode")
        if original_episode not in self._episode_id_map:
            self._episode_id_map[original_episode] = self._next_episode_index
            self._next_episode_index += 1
        sample["raw_episode"] = original_episode
        sample["episode"] = self._episode_id_map[original_episode]
        return sample

    def finalize_preload(self):
        self.preload_sample_count = int(len(self.samples))
        self.preload_episode_count = int(self._episode_count())
        self.new_episode_start_index = int(self.preload_episode_count)
        self._episode_id_map = {}
        self._next_episode_index = int(self.new_episode_start_index)
        return self.new_episode_start_index

    def add(self, sample):
        sample = self._rewrite_new_episode(sample)
        if "sample_id" not in sample:
            sample = dict(sample)
            sample["sample_id"] = f"{self.name}_{self.total_samples_added:012d}"
        self.samples.append(sample)
        self.active_sample_ids.append(sample["sample_id"])
        self.new_samples_since_last_train += 1
        self.total_samples_added += 1
        self._trim_active_window()

    def __len__(self):
        return len(self.active_sample_ids)

    @property
    def full(self):
        return len(self.active_sample_ids) >= self.capacity

    def clear(self):
        self.samples.clear()
        self.active_sample_ids.clear()
        self.dumped_sample_ids.clear()
        self.sample_files.clear()
        self.new_samples_since_last_train = 0
        self.preload_sample_count = 0
        self.preload_episode_count = 0
        self.new_episode_start_index = 0
        self._episode_id_map.clear()
        self._next_episode_index = 0

    def mark_trained(self):
        self.new_samples_since_last_train = 0

    def _trim_active_window(self):
        while len(self.active_sample_ids) > self.capacity:
            self.active_sample_ids.pop(0)

    def _active_samples(self):
        active_ids = set(self.active_sample_ids)
        return [sample for sample in self.samples if sample.get("sample_id") in active_ids]

    def extend(self, samples, count_as_new=False, max_samples=None):
        loaded = 0
        seen_ids = {sample.get("sample_id") for sample in self.samples}
        for sample in samples:
            if max_samples is not None and loaded >= max_samples:
                break
            if "sample_id" not in sample:
                sample = dict(sample)
                sample["sample_id"] = f"{self.name}_{self.total_samples_added:012d}"
            if sample["sample_id"] in seen_ids:
                continue
            self.samples.append(sample)
            self.active_sample_ids.append(sample["sample_id"])
            seen_ids.add(sample["sample_id"])
            self.total_samples_added += 1
            if count_as_new:
                self.new_samples_since_last_train += 1
            loaded += 1
            self._trim_active_window()
        return loaded

    def _samples_from_payload(self, data, base_dir: Path):
        if isinstance(data, dict) and isinstance(data.get("samples"), list):
            samples = data["samples"]
        elif isinstance(data, dict) and isinstance(data.get("sample_files"), list):
            samples = []
            active_sample_ids = data.get("active_sample_ids")
            active_sample_ids = set(active_sample_ids) if active_sample_ids is not None else None
            for sample_file in data["sample_files"]:
                sample_path = Path(sample_file)
                if not sample_path.is_absolute():
                    sample_path = base_dir / sample_path
                if not sample_path.exists():
                    continue
                with open(sample_path, "rb") as f:
                    sample_data = compat_pickle_load(f)
                if isinstance(sample_data, dict) and isinstance(sample_data.get("samples"), list):
                    file_samples = sample_data["samples"]
                else:
                    file_samples = sample_data if isinstance(sample_data, list) else [sample_data]
                if active_sample_ids is not None:
                    file_samples = [
                        sample for sample in file_samples
                        if sample.get("sample_id") in active_sample_ids
                    ]
                samples.extend(file_samples)
        else:
            samples = data if isinstance(data, list) else [data]
        return samples

    def load(self, paths, count_as_new=False, max_samples=None):
        if paths is None:
            return 0
        if isinstance(paths, (str, Path)):
            paths = [paths]

        files = []
        for path in paths:
            path = Path(path).expanduser()
            if path.is_dir():
                latest_file = path / self.index_buffer_name
                if latest_file.exists():
                    files.append(latest_file)
                else:
                    files.extend(sorted(path.glob(f"{self.name}_buffer_update_*.pkl")))
            else:
                files.extend(sorted(path.parent.glob(path.name)))

        loaded = 0
        for file_path in files:
            if max_samples is not None and loaded >= max_samples:
                break
            with open(file_path, "rb") as f:
                data = compat_pickle_load(f)
            samples = self._samples_from_payload(data, file_path.parent)
            if not samples:
                continue
            remaining = None if max_samples is None else max_samples - loaded
            loaded += self.extend(samples, count_as_new=count_as_new, max_samples=remaining)
        self.finalize_preload()
        return loaded

    def load_resume(self, path, max_samples=None):
        """Restore a latest replay buffer without treating existing samples as new."""
        if path is None:
            return 0
        path = Path(path).expanduser()
        if path.is_dir():
            path = path / self.index_buffer_name
        if not path.exists():
            return 0

        with open(path, "rb") as f:
            data = compat_pickle_load(f)
        samples = self._samples_from_payload(data, path.parent)
        if max_samples is not None:
            samples = samples[-max_samples:]

        self.clear()
        seen_ids = set()
        for sample in samples:
            if not isinstance(sample, dict):
                continue
            sample = dict(sample)
            if "sample_id" not in sample:
                sample["sample_id"] = f"{self.name}_{self.total_samples_added:012d}"
            if sample["sample_id"] in seen_ids:
                continue
            seen_ids.add(sample["sample_id"])
            self.samples.append(sample)
            self.active_sample_ids.append(sample["sample_id"])
            self.total_samples_added += 1

        if isinstance(data, dict):
            payload_active_ids = data.get("active_sample_ids")
            if payload_active_ids is not None:
                known_ids = {sample.get("sample_id") for sample in self.samples}
                self.active_sample_ids = [
                    sample_id for sample_id in payload_active_ids
                    if sample_id in known_ids
                ]
            self.sample_files = list(data.get("sample_files") or [])
            self.total_samples_added = int(data.get("total_samples_added", self.total_samples_added))
            self.preload_sample_count = int(data.get("preload_sample_count", len(self.samples)))
            self.preload_episode_count = int(data.get("preload_episode_count", self._episode_count()))
            self.new_episode_start_index = int(data.get("new_episode_start_index", self.preload_episode_count))
            self._next_episode_index = int(data.get(
                "next_episode_index",
                max(self._episode_values() or [-1]) + 1,
            ))
        else:
            self.preload_sample_count = len(self.samples)
            self.preload_episode_count = self._episode_count()
            self.new_episode_start_index = max(self._episode_values() or [-1]) + 1
            self._next_episode_index = self.new_episode_start_index

        self.dumped_sample_ids = {
            sample.get("sample_id") for sample in self.samples
            if sample.get("sample_id") is not None
        }
        self.new_samples_since_last_train = 0
        self._episode_id_map = {}
        self._trim_active_window()
        return len(self.active_sample_ids)

    def set_next_episode_index(self, episode_index):
        episode_index = int(max(0, episode_index))
        self.new_episode_start_index = episode_index
        self._next_episode_index = episode_index
        self._episode_id_map = {}

    def dump_latest(self, save_dir: Path):
        save_dir.mkdir(parents=True, exist_ok=True)
        out_file = save_dir / self.index_buffer_name
        new_samples = [
            sample for sample in self.samples
            if sample.get("sample_id") not in self.dumped_sample_ids
        ]
        if new_samples:
            update_idx = len(self.sample_files)
            while True:
                update_file = save_dir / f"{self.name}_buffer_update_{update_idx:06d}.pkl"
                if not update_file.exists():
                    break
                update_idx += 1
            update_payload = {
                "version": 3,
                "name": self.name,
                "preload_sample_count": int(self.preload_sample_count),
                "preload_episode_count": int(self.preload_episode_count),
                "new_episode_start_index": int(self.new_episode_start_index),
                "next_episode_index": int(self._next_episode_index),
                "samples": new_samples,
            }
            with open(update_file, "wb") as f:
                pickle.dump(update_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            self.sample_files.append(update_file.name)
            self.dumped_sample_ids.update(
                sample.get("sample_id") for sample in new_samples
                if sample.get("sample_id") is not None
            )
        payload = {
            "version": 3,
            "name": self.name,
            "capacity": int(self.capacity),
            "active_sample_ids": list(self.active_sample_ids),
            "total_samples_added": int(self.total_samples_added),
            "preload_sample_count": int(self.preload_sample_count),
            "preload_episode_count": int(self.preload_episode_count),
            "new_episode_start_index": int(self.new_episode_start_index),
            "next_episode_index": int(self._next_episode_index),
            "sample_files": list(self.sample_files),
        }
        with open(out_file, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        return out_file


@dataclass
class OnlineEvalStats:
    task_success: int = 0
    task_total: int = 0
    policy_rollout_ok: int = 0
    policy_rollout_total: int = 0
    idm_rollout_ok: int = 0
    idm_rollout_total: int = 0
    update_count: int = 0

    def as_dict(self):
        return {
            "task_success": float(self.task_success),
            "task_total": float(self.task_total),
            "task_success_rate": float(self.task_success / max(1, self.task_total)),
            "policy_rollout_ok": float(self.policy_rollout_ok),
            "policy_rollout_total": float(self.policy_rollout_total),
            "policy_rollout_success_rate": float(self.policy_rollout_ok / max(1, self.policy_rollout_total)),
            "idm_rollout_ok": float(self.idm_rollout_ok),
            "idm_rollout_total": float(self.idm_rollout_total),
            "idm_rollout_success_rate": float(self.idm_rollout_ok / max(1, self.idm_rollout_total)),
            "update_count": float(self.update_count),
        }


def _safe_int(value, default=0):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _next_online_update_index(metrics_root: Path):
    max_idx = -1
    for file_path in metrics_root.glob("online_update_*.json"):
        match = re.match(r"online_update_(\d+)", file_path.name)
        if match:
            max_idx = max(max_idx, int(match.group(1)))
    return max_idx + 1 if max_idx >= 0 else 0


def _next_visual_episode_index(save_root: Path, task_name: str):
    max_episode = -1
    vis_dir = save_root / "visualization" / task_name
    if not vis_dir.exists():
        return 0
    for file_path in vis_dir.glob("*.mp4"):
        match = re.match(r"(\d+)_", file_path.name)
        if match:
            max_episode = max(max_episode, int(match.group(1)))
    return max_episode + 1 if max_episode >= 0 else 0


def _next_seed_from_log(save_root: Path):
    log_file = save_root / "eval_policy_rollout.log"
    if not log_file.exists():
        return None
    try:
        text = log_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    matches = re.findall(r"current seed:\s*(\d+)", text)
    if not matches:
        return None
    return int(matches[-1]) + 1


def infer_online_eval_resume_state(save_root, task_name, st_seed):
    save_root = Path(save_root)
    metrics_root = save_root / "metrics"
    task_metrics_file = metrics_root / task_name / "res.json"
    metrics = {}
    if task_metrics_file.exists():
        try:
            metrics = json.loads(task_metrics_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metrics = {}

    task_total = max(
        _safe_int(metrics.get("total_num")),
        _safe_int(metrics.get("task_total")),
        _next_visual_episode_index(save_root, task_name),
    )
    task_success = max(
        _safe_int(metrics.get("succ_num")),
        _safe_int(metrics.get("task_success")),
    )
    update_count = max(
        _safe_int(metrics.get("update_count")),
        _next_online_update_index(metrics_root),
    )
    next_seed = _next_seed_from_log(save_root)
    if next_seed is None:
        next_seed = int(st_seed) + int(task_total)

    return {
        "task_total": int(task_total),
        "task_success": int(task_success),
        "now_id": int(task_total),
        "now_seed": int(next_seed),
        "update_count": int(update_count),
        "policy_rollout_ok": _safe_int(metrics.get("policy_rollout_ok")),
        "policy_rollout_total": _safe_int(metrics.get("policy_rollout_total")),
        "idm_rollout_ok": _safe_int(metrics.get("idm_rollout_ok")),
        "idm_rollout_total": _safe_int(metrics.get("idm_rollout_total")),
    }


def summarize_compare(exec_result):
    dino_enabled = bool(exec_result.get("dino_compare_enabled", False))
    flow_enabled = bool(exec_result.get("flow_compare_enabled", False))
    spatial_enabled = bool(exec_result.get("spatial_compare_enabled", False))
    dino_motion_enabled = bool(exec_result.get("dino_motion_compare_enabled", False))
    latent_enabled = bool(exec_result.get("latent_compare_enabled", False))
    dino_history = exec_result.get("dino_compare_history") or []
    flow_history = exec_result.get("flow_compare_history") or []
    spatial_history = exec_result.get("spatial_compare_history") or []
    dino_motion_history = exec_result.get("dino_motion_compare_history") or []
    latent_history = exec_result.get("latent_compare_history") or []
    first_dino_mismatch = next((item for item in dino_history if not item.get("match_ok", True)), None)
    first_flow_mismatch = next((item for item in flow_history if not item.get("match_ok", True)), None)
    first_spatial_mismatch = next((item for item in spatial_history if not item.get("match_ok", True)), None)
    first_dino_motion_mismatch = next((item for item in dino_motion_history if not item.get("match_ok", True)), None)
    first_latent_mismatch = next((item for item in latent_history if not item.get("match_ok", True)), None)
    selected_dino = first_dino_mismatch or (dino_history[-1] if dino_history else {})
    selected_flow = first_flow_mismatch or (flow_history[-1] if flow_history else {})
    selected_spatial = first_spatial_mismatch or (spatial_history[-1] if spatial_history else {})
    selected_dino_motion = first_dino_motion_mismatch or (dino_motion_history[-1] if dino_motion_history else {})
    selected_latent = first_latent_mismatch or (latent_history[-1] if latent_history else {})
    dino_metrics = selected_dino.get("metrics") or {}
    flow_metrics = selected_flow.get("metrics") or {}
    spatial_metrics = selected_spatial.get("metrics") or {}
    dino_motion_metrics = selected_dino_motion.get("metrics") or {}
    dino_motion_transition = dino_motion_metrics.get("dino_motion_transition") or {}
    latent_metrics = selected_latent.get("metrics") or {}
    return {
        "mismatch": bool(exec_result.get("mismatch", False)),
        "mismatch_pred_index": exec_result.get("mismatch_pred_index"),
        "dino_compare_enabled": dino_enabled,
        "dino_mismatch": (first_dino_mismatch is not None) if dino_enabled else None,
        "dino_mismatch_pred_index": first_dino_mismatch.get("pred_index") if first_dino_mismatch else None,
        "dino_pred_label": dino_metrics.get("dino_pred_label") if dino_enabled else None,
        "dino_label_name": dino_metrics.get("dino_label_name") if dino_enabled else None,
        "dino_consistent_prob": dino_metrics.get("dino_consistent_prob") if dino_enabled else None,
        "dino_inconsistent_prob": dino_metrics.get("dino_inconsistent_prob") if dino_enabled else None,
        "dino_match_threshold": dino_metrics.get("dino_match_threshold") if dino_enabled else None,
        "dino_compare_history": dino_history,
        "flow_compare_enabled": flow_enabled,
        "flow_mismatch": (first_flow_mismatch is not None) if flow_enabled else None,
        "flow_mismatch_pred_index": first_flow_mismatch.get("pred_index") if first_flow_mismatch else None,
        "flow_angle_wasserstein": flow_metrics.get("angle_wasserstein") if flow_enabled else None,
        "flow_insufficient_motion": flow_metrics.get("insufficient_motion") if flow_enabled else None,
        "flow_moving_points_1": flow_metrics.get("moving_points_1") if flow_enabled else None,
        "flow_moving_points_2": flow_metrics.get("moving_points_2") if flow_enabled else None,
        "flow_compare_history": flow_history,
        "spatial_compare_enabled": spatial_enabled,
        "spatial_mismatch": (first_spatial_mismatch is not None) if spatial_enabled else None,
        "spatial_mismatch_pred_index": first_spatial_mismatch.get("pred_index") if first_spatial_mismatch else None,
        "spatial_strong_count": spatial_metrics.get("spatial_strong_count") if spatial_enabled else None,
        "spatial_moved_semantic_score_max": (
            (spatial_metrics.get("spatial_moved_semantic_score") or {}).get("max")
            if spatial_enabled else None
        ),
        "spatial_cycle_moved_semantic_score_max": (
            spatial_metrics.get("spatial_cycle_moved_semantic_score_max")
            if spatial_enabled else None
        ),
        "spatial_compare_history": spatial_history,
        "dino_motion_compare_enabled": dino_motion_enabled,
        "dino_motion_mismatch": (first_dino_motion_mismatch is not None) if dino_motion_enabled else None,
        "dino_motion_mismatch_pred_index": (
            first_dino_motion_mismatch.get("pred_index") if first_dino_motion_mismatch else None
        ),
        "dino_motion_sequence_label": (
            dino_motion_metrics.get("dino_motion_sequence_label") if dino_motion_enabled else None
        ),
        "dino_motion_first_mismatch_frame": (
            dino_motion_metrics.get("dino_motion_first_mismatch_frame") if dino_motion_enabled else None
        ),
        "dino_motion_first_mismatch_window": (
            dino_motion_metrics.get("dino_motion_first_mismatch_window") if dino_motion_enabled else None
        ),
        "dino_motion_transition_mismatch": (
            dino_motion_transition.get("transition_mismatch") if dino_motion_enabled else None
        ),
        "dino_motion_valid_track_count": (
            dino_motion_transition.get("valid_track_count") if dino_motion_enabled else None
        ),
        "dino_motion_conflict_entity_ratio": (
            dino_motion_transition.get("conflict_entity_ratio") if dino_motion_enabled else None
        ),
        "dino_motion_unmatched_cross_bad_count": (
            dino_motion_transition.get("unmatched_cross_bad_count") if dino_motion_enabled else None
        ),
        "dino_motion_compare_history": dino_motion_history,
        "latent_compare_enabled": latent_enabled,
        "latent_mismatch": (first_latent_mismatch is not None) if latent_enabled else None,
        "latent_mismatch_pred_index": first_latent_mismatch.get("pred_index") if first_latent_mismatch else None,
        "latent_cosine_similarity": latent_metrics.get("latent_cosine_similarity") if latent_enabled else None,
        "latent_threshold": latent_metrics.get("latent_threshold") if latent_enabled else None,
        "latent_compare_history": latent_history,
    }


def normalize_video_frames(video):
    if video is None:
        return []
    if isinstance(video, list):
        if len(video) == 0:
            return []
        frames = []
        for item in video:
            if isinstance(item, dict):
                frames.append(item)
                continue
            item_arr = np.asarray(item)
            if item_arr.ndim == 4:
                frames.extend([item_arr[i] for i in range(item_arr.shape[0])])
            elif item_arr.ndim == 3:
                frames.append(item_arr)
            elif isinstance(item, list):
                frames.extend(normalize_video_frames(item))
        return frames
    video = np.asarray(video)
    if video.ndim == 5:
        video = video[0]
    if video.ndim == 4:
        return [video[i] for i in range(video.shape[0])]
    if video.ndim == 3:
        return [video]
    return []


def split_tshape_video(video):
    """
    兼容两种输入：
    1. 整段视频：[T, H, W, C]
    2. 单帧画面：[H, W, C]
    支持 np.ndarray / torch.Tensor
    return: cam0, cam1, cam2
    """
    # 判断是否单帧
    if len(video.shape) == 3:
        # 单帧 [H,W,C]，临时加T维度拆分，最后去掉
        is_single_frame = True
        vid = video.unsqueeze(0) if isinstance(video, torch.Tensor) else np.expand_dims(video, axis=0)
    else:
        is_single_frame = False
        vid = video

    T, H, W, C = vid.shape
    H_top = H // 3
    W_half = W // 2

    cam0 = vid[:, H_top:, :, :]
    cam1 = vid[:, :H_top, :W_half, :]
    cam2 = vid[:, :H_top, W_half:, :]

    # 单帧输入则 squeeze 掉T维度
    if is_single_frame:
        cam0 = cam0[0]
        cam1 = cam1[0]
        cam2 = cam2[0]

    return cam0, cam1, cam2

def split_3shape_video(video):
    """
    兼容两种输入：
    1. 整段视频：[T, H, W, C]
    2. 单帧画面：[H, W, C]
    支持 np.ndarray / torch.Tensor
    return: cam0, cam1, cam2
    """
    # 判断是否单帧
    if len(video.shape) == 3:
        # 单帧 [H,W,C]，临时加T维度拆分，最后去掉
        is_single_frame = True
        vid = video.unsqueeze(0) if isinstance(video, torch.Tensor) else np.expand_dims(video, axis=0)
    else:
        is_single_frame = False
        vid = video

    T, H, W, C = vid.shape
    W_single = W // 3

    cam0 = vid[:, :, :W_single, :]
    cam1 = vid[:, :, W_single:2*W_single, :]
    cam2 = vid[:, :, 2*W_single:, :]

    # 单帧输入则 squeeze 掉T维度
    if is_single_frame:
        cam0 = cam0[0]
        cam1 = cam1[0]
        cam2 = cam2[0]

    return cam0, cam1, cam2
    
def pred_frame_to_obs(frame, reference_obs, split_type: str = "tshape"):
    """
    将IDM预测单帧拼接图转为标准观测字典
    Args:
        frame: 模型预测单帧图像 np/torch tensor / dict
        reference_obs: 真实观测参考字典，用于复制指令、关节状态、相机分辨率
        split_type: 拼接图分割类型，可选 "3shape" 横向三分 / "tshape" T型上下分割
    Returns:
        与真实观测格式完全对齐的obs字典
    """
    # 传入本身就是完整观测字典，直接返回
    if isinstance(frame, dict):
        return frame

    # 统一转为numpy数组
    frame = np.asarray(frame)
    # 像素标准化到 uint8 0~255
    if frame.dtype != np.uint8:
        if frame.max() <= 1.0001:
            frame = (frame * 255).astype(np.uint8)
        else:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

    # 根据传入的图片类型选择分割函数
    if split_type == "tshape":
        cam0_img, cam1_img, cam2_img = split_tshape_video(frame)
    elif split_type == "3shape":
        cam0_img, cam1_img, cam2_img = split_3shape_video(frame)
    else:
        raise ValueError(f"不支持的split_type: {split_type}, 仅支持 '3shape' / 'tshape'")

    camera_imgs = [cam0_img, cam1_img, cam2_img]

    # 组装输出观测字典
    out = {"task": reference_obs.get("task", "")}
    for idx, key in enumerate(CAMERA_KEYS):
        ref_img = reference_obs[key]
        src = camera_imgs[idx]
        # 缩放至和真实相机分辨率一致
        if src.shape[:2] != ref_img.shape[:2]:
            src = cv2.resize(src, (ref_img.shape[1], ref_img.shape[0]))
        out[key] = np.ascontiguousarray(src)

    return out


def pred_frames_to_obs_sequence(frames, reference_obs):
    return [pred_frame_to_obs(frame, reference_obs) for frame in frames]


def add_eef_pose(new_pose, init_pose):
    new_pose_R = R.from_quat(new_pose[3:7][None])
    init_pose_R = R.from_quat(init_pose[3:7][None])
    out_rot = (init_pose_R * new_pose_R).as_quat().reshape(-1)
    out_trans = new_pose[:3] + init_pose[:3]
    return np.concatenate([out_trans, out_rot, new_pose[7:8]])


def add_init_pose(new_pose, init_pose):
    left_pose = add_eef_pose(new_pose[:8], init_pose[:8])
    right_pose = add_eef_pose(new_pose[8:], init_pose[8:])
    return np.concatenate([left_pose, right_pose])


def action_step_to_ee_action(action_step, init_eef_pose):
    ee_action = np.asarray(action_step).flatten()
    if ee_action.shape[0] == 14:
        ee_action = np.concatenate([
            ee_action[:3],
            euler2quat(ee_action[3], ee_action[4], ee_action[5]),
            ee_action[6:10],
            euler2quat(ee_action[10], ee_action[11], ee_action[12]),
            ee_action[13:14],
        ])
    elif ee_action.shape[0] == 16:
        ee_action = add_init_pose(ee_action, init_eef_pose)
        ee_action = np.concatenate([
            ee_action[:3],
            ee_action[3:7] / np.linalg.norm(ee_action[3:7]),
            ee_action[7:11],
            ee_action[11:15] / np.linalg.norm(ee_action[11:15]),
            ee_action[15:16],
        ])
    else:
        raise NotImplementedError(f"Unsupported action dim: {ee_action.shape[0]}")
    return ee_action


def action_steps_to_tensor(step_list, target_shape):
    """
    step_list: list[np.ndarray(D,)]，每一项单步动作
    target_shape: (D, C, W) 目标张量尺寸
    返回 shape = target_shape 的动作张量
    不足填充末尾动作，超出截断前半段
    """
    if len(step_list) == 0:
        return np.zeros(target_shape, dtype=np.float32)
    
    D, C, W = target_shape
    total_target = C * W

    # 转为 (T, D)
    steps = np.asarray(step_list)
    if steps.ndim != 2:
        steps = steps.reshape(len(step_list), -1)
    T = steps.shape[0]

    if T < total_target:
        # 填充：复制最后一步补到 total_target
        pad_num = total_target - T
        pad_block = np.repeat(steps[-1:], pad_num, axis=0)
        steps = np.concatenate([steps, pad_block], axis=0)
    else:
        # 截断：只取前 total_target 步
        steps = steps[:total_target]

    # steps: (total_target, D)
    # 转置 (D, total_target) -> reshape(D, C, W)
    return steps.T.reshape(D, C, W)

def execute_action_chunk(
    task_env,
    action,
    init_eef_pose,
    prompt,
    format_obs_fn,
    start_frame_idx=0,
    dino_comparator=None,
    flow_comparator=None,
    spatial_comparator=None,
    dino_motion_comparator=None,
    latent_comparator=None,
    pred_frames=None,
    pred_latents=None,
    stop_on_mismatch=True,
    mismatch_log_prefix=None,
    rollout_log_prefix=None,
    action_observer=None,
):
    action = np.asarray(action)
    assert action.shape[2] % 4 == 0
    action_per_frame = action.shape[2] // 4
    use_dino = dino_comparator is not None
    use_flow = flow_comparator is not None
    use_spatial = spatial_comparator is not None
    use_dino_motion = dino_motion_comparator is not None
    use_latent = latent_comparator is not None

    executed_steps = []
    key_frame_list = []
    dino_compare_history = []
    flow_compare_history = []
    spatial_compare_history = []
    dino_motion_compare_history = []
    latent_compare_history = []
    mismatch = False
    mismatch_pred_index = None
    dino_mismatch = False
    dino_mismatch_pred_index = None
    flow_mismatch = False
    flow_mismatch_pred_index = None
    spatial_mismatch = False
    spatial_mismatch_pred_index = None
    dino_motion_mismatch = False
    dino_motion_mismatch_pred_index = None
    latent_mismatch = False
    latent_mismatch_pred_index = None

    def rollout_log(message):
        if rollout_log_prefix:
            print(f"{rollout_log_prefix} {message}", flush=True)

    def build_result(env_success):
        return {
            "executed_steps": executed_steps,
            "key_frame_list": key_frame_list,
            "dino_compare_enabled": use_dino,
            "flow_compare_enabled": use_flow,
            "spatial_compare_enabled": use_spatial,
            "dino_motion_compare_enabled": use_dino_motion,
            "latent_compare_enabled": use_latent,
            "dino_compare_history": dino_compare_history,
            "flow_compare_history": flow_compare_history,
            "spatial_compare_history": spatial_compare_history,
            "dino_motion_compare_history": dino_motion_compare_history,
            "latent_compare_history": latent_compare_history,
            "mismatch": mismatch,
            "mismatch_pred_index": mismatch_pred_index,
            "dino_mismatch": dino_mismatch,
            "dino_mismatch_pred_index": dino_mismatch_pred_index,
            "flow_mismatch": flow_mismatch,
            "flow_mismatch_pred_index": flow_mismatch_pred_index,
            "spatial_mismatch": spatial_mismatch,
            "spatial_mismatch_pred_index": spatial_mismatch_pred_index,
            "dino_motion_mismatch": dino_motion_mismatch,
            "dino_motion_mismatch_pred_index": dino_motion_mismatch_pred_index,
            "latent_mismatch": latent_mismatch,
            "latent_mismatch_pred_index": latent_mismatch_pred_index,
            "env_success": bool(env_success),
        }

    def record_compare_result(dino_comp, flow_comp, spatial_comp, dino_motion_comp, latent_comp, pred_idx):
        nonlocal mismatch, mismatch_pred_index
        nonlocal dino_mismatch, dino_mismatch_pred_index
        nonlocal flow_mismatch, flow_mismatch_pred_index
        nonlocal spatial_mismatch, spatial_mismatch_pred_index
        nonlocal dino_motion_mismatch, dino_motion_mismatch_pred_index
        nonlocal latent_mismatch, latent_mismatch_pred_index

        enabled_failed = []
        if dino_comp is not None:
            dino_compare_history.append(dino_comp)
            if not dino_comp["match_ok"]:
                dino_mismatch = True
                if dino_mismatch_pred_index is None:
                    dino_mismatch_pred_index = pred_idx
                enabled_failed.append(True)
            else:
                enabled_failed.append(False)
        if flow_comp is not None:
            flow_compare_history.append(flow_comp)
            if not flow_comp["match_ok"]:
                flow_mismatch = True
                if flow_mismatch_pred_index is None:
                    flow_mismatch_pred_index = pred_idx
                enabled_failed.append(True)
            else:
                enabled_failed.append(False)
        if spatial_comp is not None:
            spatial_compare_history.append(spatial_comp)
            if not spatial_comp["match_ok"]:
                spatial_mismatch = True
                if spatial_mismatch_pred_index is None:
                    spatial_mismatch_pred_index = pred_idx
                enabled_failed.append(True)
            else:
                enabled_failed.append(False)
        if dino_motion_comp is not None:
            dino_motion_compare_history.append(dino_motion_comp)
            if not dino_motion_comp["match_ok"]:
                dino_motion_mismatch = True
                if dino_motion_mismatch_pred_index is None:
                    dino_motion_mismatch_pred_index = pred_idx
                enabled_failed.append(True)
            else:
                enabled_failed.append(False)
        if latent_comp is not None:
            latent_compare_history.append(latent_comp)
            if not latent_comp["match_ok"]:
                latent_mismatch = True
                if latent_mismatch_pred_index is None:
                    latent_mismatch_pred_index = pred_idx
                # A latent transition mismatch is a direct safety failure;
                # it must stop the chunk even when another optional
                # comparator is enabled and happens to agree.
                mismatch = True
                if mismatch_pred_index is None:
                    mismatch_pred_index = pred_idx
                enabled_failed.append(True)
            else:
                enabled_failed.append(False)
        if enabled_failed and all(enabled_failed):
            mismatch = True
            if mismatch_pred_index is None:
                mismatch_pred_index = pred_idx

    def log_mismatch_state(tag, pred_idx, dino_comp, flow_comp, spatial_comp, dino_motion_comp, latent_comp):
        if not mismatch_log_prefix:
            return
        parts = [f"{mismatch_log_prefix} {tag} pred_index={pred_idx}"]
        if dino_comp is not None:
            dino_metrics = dino_comp.get("metrics") or {}
            parts.extend([
                f"dino_match_ok={bool(dino_comp.get('match_ok', False))}",
                f"dino_label={dino_metrics.get('dino_label_name')}",
                f"dino_consistent_prob={dino_metrics.get('dino_consistent_prob')}",
                f"dino_inconsistent_prob={dino_metrics.get('dino_inconsistent_prob')}",
                f"dino_threshold={dino_metrics.get('dino_match_threshold')}",
            ])
        if flow_comp is not None:
            flow_metrics = flow_comp.get("metrics") or {}
            parts.extend([
                f"flow_match_ok={bool(flow_comp.get('match_ok', False))}",
                f"flow_angle_wasserstein={flow_metrics.get('angle_wasserstein')}",
                f"flow_insufficient_motion={flow_metrics.get('insufficient_motion')}",
                f"flow_moving_points_1={flow_metrics.get('moving_points_1')}",
                f"flow_moving_points_2={flow_metrics.get('moving_points_2')}",
            ])
        if spatial_comp is not None:
            spatial_metrics = spatial_comp.get("metrics") or {}
            moved_score = spatial_metrics.get("spatial_moved_semantic_score") or {}
            parts.extend([
                f"spatial_match_ok={bool(spatial_comp.get('match_ok', False))}",
                f"spatial_strong_count={spatial_metrics.get('spatial_strong_count')}",
                f"spatial_weak_count={spatial_metrics.get('spatial_weak_count')}",
                f"spatial_moved_semantic_score_max={moved_score.get('max')}",
                f"spatial_cycle_moved_semantic_score_max={spatial_metrics.get('spatial_cycle_moved_semantic_score_max')}",
            ])
        if dino_motion_comp is not None:
            motion_metrics = dino_motion_comp.get("metrics") or {}
            transition = motion_metrics.get("dino_motion_transition") or {}
            first_window = motion_metrics.get("dino_motion_first_mismatch_window") or {}
            parts.extend([
                f"dino_motion_match_ok={bool(dino_motion_comp.get('match_ok', False))}",
                f"dino_motion_transition_mismatch={transition.get('transition_mismatch')}",
                f"dino_motion_valid_tracks={transition.get('valid_track_count')}",
                f"dino_motion_conflict_ratio={transition.get('conflict_entity_ratio')}",
                f"dino_motion_unmatched_cross_bad_count={transition.get('unmatched_cross_bad_count')}",
                f"dino_motion_first_window_end={first_window.get('end_frame_exclusive')}",
            ])
        if latent_comp is not None:
            latent_metrics = latent_comp.get("metrics") or {}
            parts.extend([
                f"latent_match_ok={bool(latent_comp.get('match_ok', False))}",
                f"latent_cosine={latent_metrics.get('latent_cosine_similarity')}",
                f"latent_threshold={latent_metrics.get('latent_threshold')}",
            ])
        print(" ".join(parts), flush=True)

    rollout_log(
        "begin "
        f"action_shape={tuple(action.shape)} start_frame_idx={start_frame_idx} "
        f"action_per_frame={action_per_frame} pred_frames={len(pred_frames) if pred_frames else 0} "
        f"stop_on_mismatch={stop_on_mismatch}"
    )

    # 首帧处理
    obs = format_obs_fn(task_env.get_obs(), prompt)
    key_frame_list.append(obs)
    if pred_frames or pred_latents:
        dino_comp = dino_comparator.push(pred_frames[0], obs, pred_index=0) if use_dino and pred_frames else None
        flow_comp = flow_comparator.push(pred_frames[0], obs, pred_index=0) if use_flow and pred_frames else None
        spatial_comp = spatial_comparator.push(pred_frames[0], obs, pred_index=0) if use_spatial and pred_frames else None
        dino_motion_comp = dino_motion_comparator.push(pred_frames[0], obs, pred_index=0) if use_dino_motion and pred_frames else None
        latent_comp = latent_comparator.push(pred_latents[0], obs, pred_index=0) if use_latent and pred_latents else None
        record_compare_result(dino_comp, flow_comp, spatial_comp, dino_motion_comp, latent_comp, 0)

    # 缓存最后一个动作，遍历完action后持续复用
    last_raw_step = None
    i = start_frame_idx
    j = 0
    total_i = action.shape[1]
    total_j = action.shape[2]
    action_block_start = None

    while True:
        # 先判断预测帧是否耗尽，唯一终止条件
        pred_idx = len(key_frame_list)
        prediction_length = max(len(pred_frames or []), len(pred_latents or []))
        if prediction_length and pred_idx >= prediction_length:
            rollout_log(
                "return pred_frames_exhausted "
                f"executed_steps={len(executed_steps)} key_frames={len(key_frame_list)} "
                f"mismatch={mismatch} mismatch_pred_index={mismatch_pred_index} "
                f"env_success={bool(task_env.eval_success)}"
            )
            return build_result(task_env.eval_success)

        # 获取当前动作：没遍历完数组取对应位置，遍历完固定最后一个
        if i < total_i and j < total_j:
            raw_action_step = action[:, i, j].flatten()
            last_raw_step = raw_action_step.copy()
        else:
            raw_action_step = last_raw_step

        if len(executed_steps) % action_per_frame == 0:
            action_block_start = (i, j, len(executed_steps) + 1)

        executed_steps.append(raw_action_step)
        task_env.take_action(action_step_to_ee_action(raw_action_step, init_eef_pose), action_type='ee')
        if action_observer is not None:
            action_observer()

        if (j + 1) % action_per_frame == 0:
            if action_block_start is not None:
                start_i, start_j, start_step = action_block_start
                # rollout_log(
                #     "after take_action block "
                #     f"pred_idx={pred_idx} start_i={start_i} start_j={start_j} "
                #     f"end_i={i} end_j={j} steps={start_step}-{len(executed_steps)} "
                #     f"env_success={bool(task_env.eval_success)}"
                # )
                action_block_start = None
            obs = format_obs_fn(task_env.get_obs(), prompt)
            # rollout_log(f"after get_obs pred_idx={pred_idx}")
            key_frame_list.append(obs)

            if pred_frames or pred_latents:
                dino_comp = dino_comparator.push(pred_frames[pred_idx], obs, pred_index=pred_idx) if use_dino and pred_frames else None
                flow_comp = flow_comparator.push(pred_frames[pred_idx], obs, pred_index=pred_idx) if use_flow and pred_frames else None
                spatial_comp = spatial_comparator.push(pred_frames[pred_idx], obs, pred_index=pred_idx) if use_spatial and pred_frames else None
                dino_motion_comp = dino_motion_comparator.push(pred_frames[pred_idx], obs, pred_index=pred_idx) if use_dino_motion and pred_frames else None
                latent_comp = latent_comparator.push(pred_latents[pred_idx], obs, pred_index=pred_idx) if use_latent and pred_latents else None
                record_compare_result(dino_comp, flow_comp, spatial_comp, dino_motion_comp, latent_comp, pred_idx)
                compare_failed = []
                if dino_comp is not None:
                    compare_failed.append(not dino_comp["match_ok"])
                if flow_comp is not None:
                    compare_failed.append(not flow_comp["match_ok"])
                if spatial_comp is not None:
                    compare_failed.append(not spatial_comp["match_ok"])
                if dino_motion_comp is not None:
                    compare_failed.append(not dino_motion_comp["match_ok"])
                if latent_comp is not None:
                    compare_failed.append(not latent_comp["match_ok"])
                if (latent_comp is not None and not latent_comp["match_ok"]) or (
                    compare_failed and all(compare_failed)
                ):
                    log_mismatch_state("mismatch", pred_idx, dino_comp, flow_comp, spatial_comp, dino_motion_comp, latent_comp)
                    if stop_on_mismatch:
                        rollout_log(
                            "return stop_on_mismatch "
                            f"executed_steps={len(executed_steps)} key_frames={len(key_frame_list)} "
                            f"mismatch_pred_index={mismatch_pred_index} env_success={bool(task_env.eval_success)}"
                        )
                        return build_result(task_env.eval_success)

            if task_env.eval_success:
                rollout_log(
                    "return env_success "
                    f"executed_steps={len(executed_steps)} key_frames={len(key_frame_list)} "
                    f"mismatch={mismatch} mismatch_pred_index={mismatch_pred_index}"
                )
                return build_result(True)

        # 更新下标，数组遍历完后不再增加i,j，固定复用last_raw_step
        j += 1
        if j >= total_j:
            j = 0
            i += 1
