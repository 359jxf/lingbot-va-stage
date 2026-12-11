import pickle
import importlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from numbers import Real

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
import torch

from evaluation.robotwin.geometry import euler2quat
from image_utils.flow_diff_stream import StreamFlowTracker, compare_motion_distribution


CAMERA_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
DEFAULT_DINO_CHECKPOINT = (
    Path("/home/jiaxin/src/lingbot-va")
    / "image_utils"
    / "model"
    / "checkpoints"
    / "fold_00_best.pt"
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


class OnlineFlowComparator:
    def __init__(
        self,
        wd_thresh=1.68,
        pca_cos_thresh=0.5,
        min_compare_points=200,
        pca_window=4,
        angle_bins=24,
        mag_bins=16,
        mag_hist_max=30.0,
        fail_on_insufficient=False,
        save_img_dir=None,
    ):
        self.wd_thresh = wd_thresh
        self.pca_cos_thresh = pca_cos_thresh
        self.min_compare_points = min_compare_points
        self.pca_window = pca_window
        self.angle_bins = angle_bins
        self.mag_bins = mag_bins
        self.mag_hist_max = mag_hist_max
        self.fail_on_insufficient = fail_on_insufficient
        self.save_img_dir = Path(save_img_dir) if save_img_dir is not None else None
        self.angle_bin_width = 2.0 * np.pi / angle_bins
        self.mag_bin_width = mag_hist_max / mag_bins
        self.reset()

    def reset(self, tag=None):
        real_dir = pred_dir = None
        if self.save_img_dir is not None:
            base = self.save_img_dir / (tag or "default")
            real_dir = str(base / "real")
            pred_dir = str(base / "pred")
        self.tracker_real = StreamFlowTracker(
            save_img_dir=real_dir,
            pca_window=self.pca_window,
            angle_bins=self.angle_bins,
            mag_bins=self.mag_bins,
            mag_hist_max=self.mag_hist_max,
        )
        self.tracker_pred = StreamFlowTracker(
            save_img_dir=pred_dir,
            pca_window=self.pca_window,
            angle_bins=self.angle_bins,
            mag_bins=self.mag_bins,
            mag_hist_max=self.mag_hist_max,
        )
        self.step = 0
        self.history = []

    def _to_bgr(self, img):
        img = np.asarray(img)
        if img.dtype != np.uint8:
            if img.max() <= 1.0001:
                img = (img * 255).astype(np.uint8)
            else:
                img = np.clip(img, 0, 255).astype(np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR)    

    def _obs_to_image(self, obs):
        return obs[CAMERA_KEYS[0]] # 顶视

    @staticmethod
    def _is_valid_metric(value):
        return isinstance(value, Real) and np.isfinite(value)

    def _window_ready(self, dist_r, dist_p):
        return (
            int(dist_r.get("window_size", 0)) > 0 and
            int(dist_p.get("window_size", 0)) > 0
        )

    def push(self, pred_img, real_obs, pred_index=None):
        real_img = self._obs_to_image(real_obs)
        if isinstance(pred_img, dict):
            pred_img = self._obs_to_image(pred_img)
        pred_img = np.asarray(pred_img)
        if pred_img.shape[:2] != real_img.shape[:2]:
            real_img = cv2.resize(real_img, (pred_img.shape[1], pred_img.shape[0]))

        dist_r = self.tracker_real.push_frame(self._to_bgr(real_img), save_flow_img=self.save_img_dir is not None)
        dist_p = self.tracker_pred.push_frame(self._to_bgr(pred_img), save_flow_img=self.save_img_dir is not None)
        metrics = None
        match_ok = True

        if self._window_ready(dist_r, dist_p):
            metrics = compare_motion_distribution(
                dist_r,
                dist_p,
                self.angle_bin_width,
                self.mag_bin_width,
            )
            metrics["insufficient_motion"] = False if (
                metrics.get("moving_points_1", 0) >= self.min_compare_points and
                metrics.get("moving_points_2", 0) >= self.min_compare_points
            ) else True

            if metrics["insufficient_motion"]:
                match_ok = not self.fail_on_insufficient
            else:
                angle_was = metrics.get("angle_wasserstein")
                pca_mode1_cos = metrics.get("pca_mode1_cos")
                pca_mode2_cos = metrics.get("pca_mode2_cos")

                if self._is_valid_metric(angle_was):
                    match_ok = angle_was <= self.wd_thresh
                else:
                    match_ok = False

                # if self._is_valid_metric(pca_mode1_cos):
                #     match_ok = match_ok and pca_mode1_cos >= self.pca_cos_thresh
                # if self._is_valid_metric(pca_mode2_cos):
                #     match_ok = match_ok and pca_mode2_cos >= self.pca_cos_thresh

        item = {
            "step": self.step,
            "pred_index": pred_index,
            "match_ok": bool(match_ok),
            "metrics": metrics,
        }
        self.history.append(item)
        self.step += 1
        return item


class OnlineDinoComparator:
    def __init__(
        self,
        checkpoint_path,
        consistent_threshold=0.5,
        consistent_label=1,
        device=None,
    ):
        from PIL import Image
        from torchvision import transforms
        from image_utils.model.model import DinoEncoder, SimilarityClassifier

        self.image_cls = Image
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"DINO classifier checkpoint does not exist: {self.checkpoint_path}")
        self.consistent_threshold = float(consistent_threshold)
        self.consistent_label = int(consistent_label)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self.encoder = DinoEncoder().to(self.device)
        self.encoder.eval()
        self.classifier = SimilarityClassifier(dim=768).to(self.device)
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.classifier.load_state_dict(checkpoint["classifier_state_dict"])
        self.classifier.eval()
        self.reset()

    def reset(self, tag=None):
        self.tag = tag
        self.step = 0
        self.history = []

    def _obs_to_image(self, item):
        if isinstance(item, dict):
            return item[CAMERA_KEYS[0]]
        return item

    def _to_uint8_rgb(self, img):
        img = np.asarray(img)
        if img.dtype != np.uint8:
            if img.size > 0 and img.max() <= 1.0001:
                img = (img * 255).astype(np.uint8)
            else:
                img = np.clip(img, 0, 255).astype(np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if img.shape[-1] == 4:
            img = img[..., :3]
        return np.ascontiguousarray(img)

    def _to_tensor(self, img):
        img = self._to_uint8_rgb(img)
        return self.transform(self.image_cls.fromarray(img)).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def push(self, pred_img, real_obs, pred_index=None):
        pred_img = self._obs_to_image(pred_img)
        real_img = self._obs_to_image(real_obs)
        pred_tensor = self._to_tensor(pred_img)
        real_tensor = self._to_tensor(real_img)

        pred_feature = self.encoder(pred_tensor)
        real_feature = self.encoder(real_tensor)
        logits = self.classifier(pred_feature, real_feature)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu()
        pred_label = int(torch.argmax(probs).item()) # 二分得到概率更大的标签
        consistent_prob = float(probs[self.consistent_label].item())
        inconsistent_label = 1 - self.consistent_label
        inconsistent_prob = float(probs[inconsistent_label].item())
        match_ok = consistent_prob >= self.consistent_threshold # 就算incos概率更大，只要cos>阈值也算过，灵活处理
        metrics = {
            "dino_pred_label": pred_label,
            "dino_label_name": "consistent" if pred_label == self.consistent_label else "inconsistent",
            "dino_consistent_prob": consistent_prob,
            "dino_inconsistent_prob": inconsistent_prob,
            "dino_match_threshold": self.consistent_threshold,
        }
        item = {
            "step": self.step,
            "pred_index": pred_index,
            "match_ok": bool(match_ok),
            "metrics": metrics,
        }
        self.history.append(item)
        self.step += 1
        return item


class OnlineDinoSpatialPatchComparator:
    def __init__(
        self,
        threshold_path=None,
        score_thr=0.1,
        sim_thr=0.45,
        same_pos_max=0.2,
        disp_thr=0.2,
        min_count=2,
        cycle_required=False,
        weak_threshold=None,
        image_size=224,
        topk=20,
        device=None,
        track_sim_thr=0.70,
        track_margin_thr=0.03,
        track_cycle_required=False,
        temporal_search_radius=3.0,
        same_pos_tolerance=0.06,
        cross_sim_thr=0.55,
        cross_margin_thr=0.02,
        cross_cycle_required=False,
        motion_cos_thr=0.50,
        mag_ratio_thr=0.25,
        min_valid_tracks=12,
        min_trend_match_ratio=0.45,
        window_size=5,
        window_stride=1,
        min_window_frames=3,
        window_min_valid_tracks=30,
        window_min_trend_match_ratio=0.50,
    ):
        from PIL import Image
        from torchvision import transforms
        from image_utils.model.model import DinoEncoder

        self.image_cls = Image
        self.image_size = int(image_size)
        self.topk = int(topk)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.track_sim_thr = float(track_sim_thr)
        self.track_margin_thr = float(track_margin_thr)
        self.track_cycle_required = bool(track_cycle_required)
        self.temporal_search_radius = float(temporal_search_radius)
        self.same_pos_tolerance = float(same_pos_tolerance)
        self.cross_sim_thr = float(cross_sim_thr)
        self.cross_margin_thr = float(cross_margin_thr)
        self.cross_cycle_required = bool(cross_cycle_required)
        self.motion_cos_thr = float(motion_cos_thr)
        self.mag_ratio_thr = float(mag_ratio_thr)
        self.min_valid_tracks = int(min_valid_tracks)
        self.min_trend_match_ratio = float(min_trend_match_ratio)
        self.window_size = int(window_size)
        self.window_stride = int(window_stride)
        self.min_window_frames = int(min_window_frames)
        self.window_min_valid_tracks = int(window_min_valid_tracks)
        self.window_min_trend_match_ratio = float(window_min_trend_match_ratio)
        threshold = self._load_threshold(threshold_path)
        strong = threshold.get("strong") if isinstance(threshold, dict) else None
        weak = threshold.get("weak") if isinstance(threshold, dict) else None
        strong = strong or {
            "score_thr": score_thr,
            "sim_thr": sim_thr,
            "same_pos_max": same_pos_max,
            "disp_thr": disp_thr,
            "min_count": min_count,
            "cycle_required": cycle_required,
        }
        self.strong_threshold = self._normalize_threshold(strong)
        self.weak_threshold = self._normalize_threshold(weak_threshold or weak) if (weak_threshold or weak) else None

        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        self.encoder = DinoEncoder().to(self.device)
        self.encoder.eval()
        self.reset()

    @staticmethod
    def _load_threshold(threshold_path):
        if threshold_path is None:
            return {}
        path = Path(threshold_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"DINO spatial threshold does not exist: {path}")
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload.get("threshold", payload) if isinstance(payload, dict) else {}

    @staticmethod
    def _normalize_threshold(threshold):
        threshold = threshold or {}
        return {
            "score_thr": float(threshold.get("score_thr", 0.1)),
            "sim_thr": float(threshold.get("sim_thr", 0.45)),
            "same_pos_max": float(threshold.get("same_pos_max", 0.2)),
            "disp_thr": float(threshold.get("disp_thr", 0.2)),
            "min_count": int(threshold.get("min_count", 2)),
            "cycle_required": bool(threshold.get("cycle_required", False)),
        }

    def reset(self, tag=None):
        self.tag = tag
        self.step = 0
        self.history = []
        self.transition_history = []
        self.prev_pred_tokens = None
        self.prev_real_tokens = None
        self.prev_pred_image = None
        self.prev_real_image = None

    def _obs_to_image(self, item):
        if isinstance(item, dict):
            return item[CAMERA_KEYS[0]]
        return item

    def _to_uint8_rgb(self, img):
        img = np.asarray(img)
        if img.dtype != np.uint8:
            if img.size > 0 and img.max() <= 1.0001:
                img = (img * 255).astype(np.uint8)
            else:
                img = np.clip(img, 0, 255).astype(np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if img.shape[-1] == 4:
            img = img[..., :3]
        return np.ascontiguousarray(img)

    def _to_tensor(self, img):
        img = self._to_uint8_rgb(img)
        return self.transform(self.image_cls.fromarray(img)).unsqueeze(0).to(self.device)

    def _patch_tokens(self, tensor):
        backbone = self.encoder.encoder
        if hasattr(backbone, "forward_features"):
            features = backbone.forward_features(tensor)
            if isinstance(features, dict):
                for key in ("x_norm_patchtokens", "x_prenorm_patchtokens"):
                    if key in features:
                        return features[key]
        if hasattr(backbone, "get_intermediate_layers"):
            return backbone.get_intermediate_layers(
                tensor,
                n=1,
                reshape=False,
                return_class_token=False,
            )[0]
        raise RuntimeError("DINO backbone does not expose patch tokens")

    @staticmethod
    def _infer_grid(num_tokens):
        side = int(round(num_tokens ** 0.5))
        if side * side != num_tokens:
            raise ValueError(f"cannot infer square DINO patch grid from {num_tokens} tokens")
        return side, side

    @staticmethod
    def _summary(values):
        arr = np.asarray(values, dtype=np.float32)
        if arr.size == 0:
            return {"mean": None, "p90": None, "max": None}
        return {
            "mean": float(arr.mean()),
            "p90": float(np.percentile(arr, 90)),
            "max": float(arr.max()),
        }

    @staticmethod
    def _count_threshold(top_items, threshold):
        count = 0
        for item in top_items:
            if item["moved_semantic_score"] < threshold["score_thr"]:
                continue
            if item["best_match_similarity"] < threshold["sim_thr"]:
                continue
            if item["same_position_similarity"] > threshold["same_pos_max"]:
                continue
            if item["displacement_norm"] < threshold["disp_thr"]:
                continue
            if threshold["cycle_required"] and not item["cycle_consistent"]:
                continue
            count += 1
        return count

    @staticmethod
    def _top_item(flat_idx, grid_w, best_j, same_pos_sim, best_sim, displacement_norm, moved_score, cycle_ok):
        by, bx = divmod(int(best_j[flat_idx]), grid_w)
        ay, ax = divmod(int(flat_idx), grid_w)
        return {
            "a_patch": [ay, ax],
            "best_b_patch": [by, bx],
            "same_position_similarity": float(same_pos_sim.reshape(-1)[flat_idx]),
            "best_match_similarity": float(best_sim.reshape(-1)[flat_idx]),
            "displacement_cells": [int(by - ay), int(bx - ax)],
            "displacement_norm": float(displacement_norm.reshape(-1)[flat_idx]),
            "moved_semantic_score": float(moved_score.reshape(-1)[flat_idx]),
            "cycle_consistent": bool(cycle_ok.reshape(-1)[flat_idx]),
        }

    def _patch_coordinates(self, num_tokens):
        grid_h, grid_w = self._infer_grid(num_tokens)
        idx = torch.arange(num_tokens, device=self.device)
        y = torch.div(idx, grid_w, rounding_mode="floor")
        x = idx.remainder(grid_w)
        return torch.stack([y, x], dim=1).float(), grid_h, grid_w

    def _local_search_mask(self, coords):
        if self.temporal_search_radius < 0:
            return None
        delta = coords[:, None, :] - coords[None, :, :]
        distance = torch.linalg.norm(delta, dim=2)
        return distance <= self.temporal_search_radius

    def _transition_motion(self, tokens_t, tokens_next, coords):
        sim = tokens_t @ tokens_next.T
        mask = self._local_search_mask(coords)
        if mask is not None:
            sim = sim.masked_fill(~mask, -1.0e9)
        topk = min(2, sim.shape[1])
        top_values, top_indices = sim.topk(topk, dim=1)
        best_sim = top_values[:, 0]
        best_j = top_indices[:, 0]
        second_sim = top_values[:, 1] if topk > 1 else torch.full_like(best_sim, -1.0)
        margin = best_sim - second_sim
        src = torch.arange(tokens_t.shape[0], device=tokens_t.device)
        same_sim = sim[src, src]
        prefer_same = (best_sim - same_sim) <= self.same_pos_tolerance
        best_j = torch.where(prefer_same, src, best_j)
        best_sim = torch.where(prefer_same, same_sim, best_sim)
        reliable_margin = prefer_same | (margin >= self.track_margin_thr)
        valid = (best_sim >= self.track_sim_thr) & reliable_margin
        if self.track_cycle_required:
            reverse_i = sim.max(dim=0).indices
            valid = valid & (reverse_i[best_j] == src)
        vectors = coords[best_j] - coords
        norms = torch.linalg.norm(vectors, dim=1)
        return {
            "best_index": best_j,
            "best_similarity": best_sim,
            "same_position_similarity": same_sim,
            "same_position_prior_applied": prefer_same,
            "nearest_neighbor_margin": margin,
            "reliable_margin": reliable_margin,
            "valid": valid,
            "vectors": vectors,
            "norms": norms,
        }

    def _semantic_correspondence(self, pred_tokens, real_tokens):
        sim = pred_tokens @ real_tokens.T
        topk = min(2, sim.shape[1])
        top_values, top_indices = sim.topk(topk, dim=1)
        best_sim = top_values[:, 0]
        best_real = top_indices[:, 0]
        second_sim = top_values[:, 1] if topk > 1 else torch.full_like(best_sim, -1.0)
        margin = best_sim - second_sim
        valid = (best_sim >= self.cross_sim_thr) & (margin >= self.cross_margin_thr)
        if self.cross_cycle_required:
            reverse_pred = sim.max(dim=0).indices
            src = torch.arange(pred_tokens.shape[0], device=pred_tokens.device)
            valid = valid & (reverse_pred[best_real] == src)
        return best_real, best_sim, margin, valid

    def _stat_tensor(self, values, mask):
        selected = values[mask]
        if selected.numel() == 0:
            return {"mean": None, "p10": None, "p50": None, "p90": None}
        return {
            "mean": float(selected.mean().item()),
            "p10": float(torch.quantile(selected, 0.10).item()),
            "p50": float(torch.quantile(selected, 0.50).item()),
            "p90": float(torch.quantile(selected, 0.90).item()),
        }

    def _top_disagreeing_tracks(self, valid_idx, best_real, cross_sim, cross_margin, vec_pred, vec_real, norm_pred, norm_real, motion_cos, mag_ratio, trend_ok, grid_w):
        top_tracks = []
        if valid_idx.numel() == 0:
            return top_tracks
        badness = 1.0 - motion_cos
        order = valid_idx[torch.argsort(badness[valid_idx], descending=True)]
        for idx in order[: self.topk].tolist():
            ry, rx = divmod(int(best_real[idx].item()), grid_w)
            py, px = divmod(int(idx), grid_w)
            top_tracks.append({
                "pred_patch": [py, px],
                "gt_patch": [ry, rx],
                "cross_similarity": float(cross_sim[idx].item()),
                "cross_margin": float(cross_margin[idx].item()),
                "pred_motion_cells": [float(vec_pred[idx, 0].item()), float(vec_pred[idx, 1].item())],
                "gt_motion_cells": [float(vec_real[idx, 0].item()), float(vec_real[idx, 1].item())],
                "pred_motion_norm": float(norm_pred[idx].item()),
                "gt_motion_norm": float(norm_real[idx].item()),
                "motion_cos": float(motion_cos[idx].item()),
                "magnitude_ratio": float(mag_ratio[idx].item()),
                "trend_match": bool(trend_ok[idx].item()),
            })
        return top_tracks

    def _window_metrics(self):
        if not self.transition_history:
            return None
        transition_span = max(1, max(2, self.window_size) - 1)
        min_transitions = max(1, self.min_window_frames - 1)
        items = self.transition_history[-transition_span:]
        if len(items) < min_transitions:
            return {
                "window_mismatch": False,
                "window_insufficient_frames": True,
                "window_transition_count": int(len(items)),
                "window_valid_track_count": 0,
                "window_trend_match_count": 0,
                "window_trend_match_ratio": None,
            }
        valid_total = sum(int(item["valid_track_count"]) for item in items)
        match_total = sum(int(item["trend_match_count"]) for item in items)
        ratio = float(match_total / valid_total) if valid_total else None
        enough_tracks = valid_total >= self.window_min_valid_tracks
        return {
            "window_mismatch": bool(enough_tracks and ratio is not None and ratio < self.window_min_trend_match_ratio),
            "window_insufficient_frames": False,
            "window_transition_count": int(len(items)),
            "window_valid_track_count": int(valid_total),
            "window_trend_match_count": int(match_total),
            "window_trend_match_ratio": ratio,
            "window_min_valid_tracks": int(self.window_min_valid_tracks),
            "window_min_trend_match_ratio": float(self.window_min_trend_match_ratio),
        }

    def _semantic_motion_metrics(self, prev_pred_tokens, prev_real_tokens, pred_tokens, real_tokens, pred_index):
        if prev_pred_tokens.shape != pred_tokens.shape or prev_real_tokens.shape != real_tokens.shape or pred_tokens.shape != real_tokens.shape:
            raise ValueError(
                "DINO spatial token shape mismatch: "
                f"prev_pred={tuple(prev_pred_tokens.shape)} pred={tuple(pred_tokens.shape)} "
                f"prev_real={tuple(prev_real_tokens.shape)} real={tuple(real_tokens.shape)}"
            )

        coords, grid_h, grid_w = self._patch_coordinates(pred_tokens.shape[0])
        pred_motion = self._transition_motion(prev_pred_tokens, pred_tokens, coords)
        real_motion = self._transition_motion(prev_real_tokens, real_tokens, coords)
        best_real, cross_sim, cross_margin, cross_valid = self._semantic_correspondence(prev_pred_tokens, prev_real_tokens)

        valid = cross_valid & pred_motion["valid"] & real_motion["valid"][best_real]
        vec_pred = pred_motion["vectors"]
        vec_real = real_motion["vectors"][best_real]
        norm_pred = pred_motion["norms"]
        norm_real = real_motion["norms"][best_real]
        max_norm = torch.maximum(norm_pred, norm_real)
        min_norm = torch.minimum(norm_pred, norm_real)
        eps = 1e-6
        motion_cos = (vec_pred * vec_real).sum(dim=1) / torch.clamp(norm_pred * norm_real, min=eps)
        both_static = (norm_pred < eps) & (norm_real < eps)
        motion_cos = torch.where(both_static, torch.ones_like(motion_cos), motion_cos)
        mag_ratio = min_norm / torch.clamp(max_norm, min=eps)
        mag_ratio = torch.where(both_static, torch.ones_like(mag_ratio), mag_ratio)
        trend_ok = valid & (motion_cos >= self.motion_cos_thr) & (mag_ratio >= self.mag_ratio_thr)

        valid_idx = torch.nonzero(valid, as_tuple=False).flatten()
        trend_idx = torch.nonzero(trend_ok, as_tuple=False).flatten()
        valid_count = int(valid_idx.numel())
        trend_match_count = int(trend_idx.numel())
        trend_match_ratio = float(trend_match_count / valid_count) if valid_count else None
        transition_mismatch = bool(
            valid_count >= self.min_valid_tracks and
            trend_match_ratio is not None and
            trend_match_ratio < self.min_trend_match_ratio
        )

        transition_metrics = {
            "transition_index": int(max(0, self.step - 1)),
            "from_step": int(max(0, self.step - 1)),
            "to_step": int(self.step),
            "pred_index": pred_index,
            "valid_track_count": valid_count,
            "trend_match_count": trend_match_count,
            "trend_match_ratio": trend_match_ratio,
            "transition_mismatch": transition_mismatch,
            "pred_same_position_prior_count": int((pred_motion["same_position_prior_applied"] & pred_motion["valid"]).sum().item()),
            "gt_same_position_prior_count": int((real_motion["same_position_prior_applied"] & real_motion["valid"]).sum().item()),
            "pred_margin_reliable_count": int((pred_motion["reliable_margin"] & pred_motion["valid"]).sum().item()),
            "gt_margin_reliable_count": int((real_motion["reliable_margin"] & real_motion["valid"]).sum().item()),
            "mean_motion_cos": None if valid_count == 0 else float(motion_cos[valid].mean().item()),
            "mean_magnitude_ratio": None if valid_count == 0 else float(mag_ratio[valid].mean().item()),
            "cross_similarity": self._stat_tensor(cross_sim, valid),
            "cross_margin": self._stat_tensor(cross_margin, valid),
            "motion_cos": self._stat_tensor(motion_cos, valid),
            "magnitude_ratio": self._stat_tensor(mag_ratio, valid),
            "top_disagreeing_tracks": self._top_disagreeing_tracks(
                valid_idx,
                best_real,
                cross_sim,
                cross_margin,
                vec_pred,
                vec_real,
                norm_pred,
                norm_real,
                motion_cos,
                mag_ratio,
                trend_ok,
                grid_w,
            ),
        }
        self.transition_history.append(transition_metrics)
        window = self._window_metrics()
        spatial_mismatch = bool((window or {}).get("window_mismatch", False))
        return {
            "spatial_mismatch": spatial_mismatch,
            "spatial_decision_mode": "semantic_motion",
            "spatial_grid_h": int(grid_h),
            "spatial_grid_w": int(grid_w),
            "spatial_transition_mismatch": transition_mismatch,
            "spatial_valid_track_count": valid_count,
            "spatial_trend_match_count": trend_match_count,
            "spatial_trend_match_ratio": trend_match_ratio,
            "spatial_mean_motion_cos": transition_metrics["mean_motion_cos"],
            "spatial_mean_magnitude_ratio": transition_metrics["mean_magnitude_ratio"],
            "spatial_transition": transition_metrics,
            "spatial_window": window,
            "spatial_strong_count": int(valid_count - trend_match_count),
            "spatial_weak_count": 0,
            "spatial_moved_semantic_score": {"mean": None, "p90": None, "max": None},
            "spatial_cycle_moved_semantic_score_max": None,
            "spatial_cycle_consistent_ratio": None,
            "spatial_top_patches": transition_metrics["top_disagreeing_tracks"],
            "spatial_motion_config": self.motion_config,
        }

    @property
    def motion_config(self):
        return {
            "track_sim_thr": self.track_sim_thr,
            "track_margin_thr": self.track_margin_thr,
            "track_cycle_required": self.track_cycle_required,
            "temporal_search_radius": self.temporal_search_radius,
            "same_pos_tolerance": self.same_pos_tolerance,
            "cross_sim_thr": self.cross_sim_thr,
            "cross_margin_thr": self.cross_margin_thr,
            "cross_cycle_required": self.cross_cycle_required,
            "motion_cos_thr": self.motion_cos_thr,
            "mag_ratio_thr": self.mag_ratio_thr,
            "min_valid_tracks": self.min_valid_tracks,
            "min_trend_match_ratio": self.min_trend_match_ratio,
            "window_size": self.window_size,
            "window_stride": self.window_stride,
            "min_window_frames": self.min_window_frames,
            "window_min_valid_tracks": self.window_min_valid_tracks,
            "window_min_trend_match_ratio": self.window_min_trend_match_ratio,
        }

    @torch.inference_mode()
    def push(self, pred_img, real_obs, pred_index=None):
        pred_img = self._obs_to_image(pred_img)
        real_img = self._obs_to_image(real_obs)
        pred_tensor = self._to_tensor(pred_img)
        real_tensor = self._to_tensor(real_img)
        pred_tokens = torch.nn.functional.normalize(self._patch_tokens(pred_tensor)[0], dim=1)
        real_tokens = torch.nn.functional.normalize(self._patch_tokens(real_tensor)[0], dim=1)
        if self.prev_pred_tokens is None or self.prev_real_tokens is None:
            grid_h, grid_w = self._infer_grid(pred_tokens.shape[0])
            metrics = {
                "spatial_mismatch": False,
                "spatial_decision_mode": "semantic_motion",
                "spatial_warmup": True,
                "spatial_grid_h": int(grid_h),
                "spatial_grid_w": int(grid_w),
                "spatial_valid_track_count": 0,
                "spatial_trend_match_count": 0,
                "spatial_trend_match_ratio": None,
                "spatial_transition": None,
                "spatial_window": None,
                "spatial_strong_count": 0,
                "spatial_weak_count": 0,
                "spatial_moved_semantic_score": {"mean": None, "p90": None, "max": None},
                "spatial_cycle_moved_semantic_score_max": None,
                "spatial_cycle_consistent_ratio": None,
                "spatial_top_patches": [],
                "spatial_motion_config": self.motion_config,
            }
        else:
            metrics = self._semantic_motion_metrics(
                self.prev_pred_tokens,
                self.prev_real_tokens,
                pred_tokens,
                real_tokens,
                pred_index,
            )
        item = {
            "step": self.step,
            "pred_index": pred_index,
            "match_ok": not bool(metrics["spatial_mismatch"]),
            "metrics": metrics,
        }
        self.history.append(item)
        self.prev_pred_tokens = pred_tokens.detach()
        self.prev_real_tokens = real_tokens.detach()
        self.step += 1
        return item


def summarize_compare(exec_result):
    dino_enabled = bool(exec_result.get("dino_compare_enabled", False))
    flow_enabled = bool(exec_result.get("flow_compare_enabled", False))
    spatial_enabled = bool(exec_result.get("spatial_compare_enabled", False))
    dino_history = exec_result.get("dino_compare_history") or []
    flow_history = exec_result.get("flow_compare_history") or []
    spatial_history = exec_result.get("spatial_compare_history") or []
    first_dino_mismatch = next((item for item in dino_history if not item.get("match_ok", True)), None)
    first_flow_mismatch = next((item for item in flow_history if not item.get("match_ok", True)), None)
    first_spatial_mismatch = next((item for item in spatial_history if not item.get("match_ok", True)), None)
    selected_dino = first_dino_mismatch or (dino_history[-1] if dino_history else {})
    selected_flow = first_flow_mismatch or (flow_history[-1] if flow_history else {})
    selected_spatial = first_spatial_mismatch or (spatial_history[-1] if spatial_history else {})
    dino_metrics = selected_dino.get("metrics") or {}
    flow_metrics = selected_flow.get("metrics") or {}
    spatial_metrics = selected_spatial.get("metrics") or {}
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
        "spatial_decision_mode": spatial_metrics.get("spatial_decision_mode") if spatial_enabled else None,
        "spatial_valid_track_count": spatial_metrics.get("spatial_valid_track_count") if spatial_enabled else None,
        "spatial_trend_match_ratio": spatial_metrics.get("spatial_trend_match_ratio") if spatial_enabled else None,
        "spatial_mean_motion_cos": spatial_metrics.get("spatial_mean_motion_cos") if spatial_enabled else None,
        "spatial_mean_magnitude_ratio": spatial_metrics.get("spatial_mean_magnitude_ratio") if spatial_enabled else None,
        "spatial_window": spatial_metrics.get("spatial_window") if spatial_enabled else None,
        "spatial_moved_semantic_score_max": (
            (spatial_metrics.get("spatial_moved_semantic_score") or {}).get("max")
            if spatial_enabled else None
        ),
        "spatial_cycle_moved_semantic_score_max": (
            spatial_metrics.get("spatial_cycle_moved_semantic_score_max")
            if spatial_enabled else None
        ),
        "spatial_compare_history": spatial_history,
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
    pred_frames=None,
    stop_on_mismatch=True,
    mismatch_log_prefix=None,
    rollout_log_prefix=None,
):
    action = np.asarray(action)
    assert action.shape[2] % 4 == 0
    action_per_frame = action.shape[2] // 4
    use_dino = dino_comparator is not None
    use_flow = flow_comparator is not None
    use_spatial = spatial_comparator is not None

    executed_steps = []
    key_frame_list = []
    dino_compare_history = []
    flow_compare_history = []
    spatial_compare_history = []
    mismatch = False
    mismatch_pred_index = None
    dino_mismatch = False
    dino_mismatch_pred_index = None
    flow_mismatch = False
    flow_mismatch_pred_index = None
    spatial_mismatch = False
    spatial_mismatch_pred_index = None

    def rollout_log(message):
        if rollout_log_prefix:
            print(f"{rollout_log_prefix} {message}", flush=True)

    def record_compare_result(dino_comp, flow_comp, spatial_comp, pred_idx):
        nonlocal mismatch, mismatch_pred_index
        nonlocal dino_mismatch, dino_mismatch_pred_index
        nonlocal flow_mismatch, flow_mismatch_pred_index
        nonlocal spatial_mismatch, spatial_mismatch_pred_index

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
        if enabled_failed and all(enabled_failed):
            mismatch = True
            if mismatch_pred_index is None:
                mismatch_pred_index = pred_idx

    def log_mismatch_state(tag, pred_idx, dino_comp, flow_comp, spatial_comp):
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
            spatial_window = spatial_metrics.get("spatial_window") or {}
            parts.extend([
                f"spatial_match_ok={bool(spatial_comp.get('match_ok', False))}",
                f"spatial_valid_tracks={spatial_metrics.get('spatial_valid_track_count')}",
                f"spatial_trend_match_ratio={spatial_metrics.get('spatial_trend_match_ratio')}",
                f"spatial_mean_motion_cos={spatial_metrics.get('spatial_mean_motion_cos')}",
                f"spatial_window_trend_match_ratio={spatial_window.get('window_trend_match_ratio')}",
                f"spatial_moved_semantic_score_max={moved_score.get('max')}",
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
    if pred_frames:
        dino_comp = dino_comparator.push(pred_frames[0], obs, pred_index=0) if use_dino else None
        flow_comp = flow_comparator.push(pred_frames[0], obs, pred_index=0) if use_flow else None
        spatial_comp = spatial_comparator.push(pred_frames[0], obs, pred_index=0) if use_spatial else None
        record_compare_result(dino_comp, flow_comp, spatial_comp, 0)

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
        if pred_frames and pred_idx >= len(pred_frames):
            rollout_log(
                "return pred_frames_exhausted "
                f"executed_steps={len(executed_steps)} key_frames={len(key_frame_list)} "
                f"mismatch={mismatch} mismatch_pred_index={mismatch_pred_index} "
                f"env_success={bool(task_env.eval_success)}"
            )
            return {
                "executed_steps": executed_steps,
                "key_frame_list": key_frame_list,
                "dino_compare_enabled": use_dino,
                "flow_compare_enabled": use_flow,
                "spatial_compare_enabled": use_spatial,
                "dino_compare_history": dino_compare_history,
                "flow_compare_history": flow_compare_history,
                "spatial_compare_history": spatial_compare_history,
                "mismatch": mismatch,
                "mismatch_pred_index": mismatch_pred_index,
                "dino_mismatch": dino_mismatch,
                "dino_mismatch_pred_index": dino_mismatch_pred_index,
                "flow_mismatch": flow_mismatch,
                "flow_mismatch_pred_index": flow_mismatch_pred_index,
                "spatial_mismatch": spatial_mismatch,
                "spatial_mismatch_pred_index": spatial_mismatch_pred_index,
                "env_success": bool(task_env.eval_success),
            }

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

            if pred_frames:
                dino_comp = dino_comparator.push(pred_frames[pred_idx], obs, pred_index=pred_idx) if use_dino else None
                flow_comp = flow_comparator.push(pred_frames[pred_idx], obs, pred_index=pred_idx) if use_flow else None
                spatial_comp = spatial_comparator.push(pred_frames[pred_idx], obs, pred_index=pred_idx) if use_spatial else None
                record_compare_result(dino_comp, flow_comp, spatial_comp, pred_idx)
                compare_failed = []
                if dino_comp is not None:
                    compare_failed.append(not dino_comp["match_ok"])
                if flow_comp is not None:
                    compare_failed.append(not flow_comp["match_ok"])
                if spatial_comp is not None:
                    compare_failed.append(not spatial_comp["match_ok"])
                if compare_failed and all(compare_failed):
                    log_mismatch_state("mismatch", pred_idx, dino_comp, flow_comp, spatial_comp)
                    if stop_on_mismatch:
                        rollout_log(
                            "return stop_on_mismatch "
                            f"executed_steps={len(executed_steps)} key_frames={len(key_frame_list)} "
                            f"mismatch_pred_index={mismatch_pred_index} env_success={bool(task_env.eval_success)}"
                        )
                        return {
                            "executed_steps": executed_steps,
                            "key_frame_list": key_frame_list,
                            "dino_compare_enabled": use_dino,
                            "flow_compare_enabled": use_flow,
                            "spatial_compare_enabled": use_spatial,
                            "dino_compare_history": dino_compare_history,
                            "flow_compare_history": flow_compare_history,
                            "spatial_compare_history": spatial_compare_history,
                            "mismatch": mismatch,
                            "mismatch_pred_index": mismatch_pred_index,
                            "dino_mismatch": dino_mismatch,
                            "dino_mismatch_pred_index": dino_mismatch_pred_index,
                            "flow_mismatch": flow_mismatch,
                            "flow_mismatch_pred_index": flow_mismatch_pred_index,
                            "spatial_mismatch": spatial_mismatch,
                            "spatial_mismatch_pred_index": spatial_mismatch_pred_index,
                            "env_success": bool(task_env.eval_success),
                        }

            if task_env.eval_success:
                rollout_log(
                    "return env_success "
                    f"executed_steps={len(executed_steps)} key_frames={len(key_frame_list)} "
                    f"mismatch={mismatch} mismatch_pred_index={mismatch_pred_index}"
                )
                return {
                    "executed_steps": executed_steps,
                    "key_frame_list": key_frame_list,
                    "dino_compare_enabled": use_dino,
                    "flow_compare_enabled": use_flow,
                    "spatial_compare_enabled": use_spatial,
                    "dino_compare_history": dino_compare_history,
                    "flow_compare_history": flow_compare_history,
                    "spatial_compare_history": spatial_compare_history,
                    "mismatch": mismatch,
                    "mismatch_pred_index": mismatch_pred_index,
                    "dino_mismatch": dino_mismatch,
                    "dino_mismatch_pred_index": dino_mismatch_pred_index,
                    "flow_mismatch": flow_mismatch,
                    "flow_mismatch_pred_index": flow_mismatch_pred_index,
                    "spatial_mismatch": spatial_mismatch,
                    "spatial_mismatch_pred_index": spatial_mismatch_pred_index,
                    "env_success": True,
                }

        # 更新下标，数组遍历完后不再增加i,j，固定复用last_raw_step
        j += 1
        if j >= total_j:
            j = 0
            i += 1
