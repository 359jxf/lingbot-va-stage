import json
import sys
from pathlib import Path
from numbers import Real
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from image_utils.flow_diff_stream import StreamFlowTracker, compare_motion_distribution

DINO_SPATIAL_PATCH_DIR = Path("/home/jiaxin/src/lingbot-va/image_utils/dino_spatial_patch")
if str(DINO_SPATIAL_PATCH_DIR) not in sys.path:
    sys.path.insert(0, str(DINO_SPATIAL_PATCH_DIR))
from image_utils.dino_spatial_patch import dino_flow_diff as dino_motion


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
DEFAULT_LATENT_VAE_PATH = Path("/home/jiaxin/src/lingbot-va/base_model/vae")


class LatentVaeEncoder:
    """Encode one RobotWin observation frame with the direct Wan VAE API."""

    def __init__(self, config_name="robotwin", model_path=None, device="auto"):
        from wan_va.configs import VA_CONFIGS
        from wan_va.modules.utils import load_vae

        cfg = VA_CONFIGS[config_name]
        self.cfg = cfg
        self.dtype = cfg.param_dtype
        if device is None or device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.height = int(cfg.height)
        self.width = int(cfg.width)
        self.env_type = cfg.env_type
        self.model_path = Path(model_path or DEFAULT_LATENT_VAE_PATH).expanduser()
        if self.model_path.name != "vae":
            self.model_path = self.model_path / "vae"
        if not self.model_path.exists():
            raise FileNotFoundError(f"Latent comparator VAE path does not exist: {self.model_path}")
        self.vae = load_vae(
            str(self.model_path),
            torch_dtype=self.dtype,
            torch_device=self.device,
        )

    def _normalize_latents(self, latents):
        latents_mean = torch.tensor(self.vae.config.latents_mean, device=latents.device)
        latents_std = torch.tensor(self.vae.config.latents_std, device=latents.device)
        latents_mean = latents_mean.view(1, -1, 1, 1, 1)
        latents_std = latents_std.view(1, -1, 1, 1, 1)
        return ((latents.float() - latents_mean) * (1.0 / latents_std)).to(latents)

    @staticmethod
    def _resize_image(image, height, width):
        image = np.asarray(image)
        if image.dtype != np.uint8:
            if image.size and image.max() <= 1.0001:
                image = image * 255.0
            image = np.clip(image, 0, 255).astype(np.uint8)
        if image.shape[:2] != (height, width):
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(image)

    def _encode_camera(self, frames, camera_key, height, width):
        camera_frames = [self._resize_image(frame[camera_key], height, width) for frame in frames]
        video = torch.from_numpy(np.stack(camera_frames)).float().permute(3, 0, 1, 2)
        video = F.interpolate(video, size=(height, width), mode="bilinear", align_corners=False)
        video = (video / 255.0 * 2.0 - 1.0).unsqueeze(0)
        with torch.no_grad():
            encoded = self.vae.encode(video.to(self.device).to(self.dtype))
            latents = encoded.latent_dist.mean
        return self._normalize_latents(latents)

    def encode_obs_frames(self, frames, target_frames=None):
        frames = list(frames or [])
        if not frames:
            raise ValueError("encode_obs_frames requires at least one observation frame")
        if target_frames is not None and int(target_frames) != len(frames):
            target_frames = int(target_frames)
            indices = np.linspace(0, len(frames) - 1, target_frames).round().astype(np.int64)
            frames = [frames[index] for index in indices]

        camera_keys = list(self.cfg.obs_cam_keys)
        if self.env_type == "robotwin_tshape":
            high = self._encode_camera(frames, camera_keys[0], self.height, self.width)
            wrists = [
                self._encode_camera(frames, key, self.height // 2, self.width // 2)
                for key in camera_keys[1:]
            ]
            wrist_latents = torch.cat(wrists, dim=-1)
            return torch.cat([wrist_latents, high], dim=-2).detach().cpu()

        camera_latents = [
            self._encode_camera(frames, key, self.height, self.width)
            for key in camera_keys
        ]
        return torch.cat(camera_latents, dim=-1).detach().cpu()


class OnlineLatentComparator:
    """Compare frame-to-frame VAE latent changes for predicted and real frames."""

    def __init__(self, vae_encoder, cosine_threshold=0.5):
        if vae_encoder is None:
            raise ValueError("OnlineLatentComparator requires a VAE encoder.")
        self.vae_encoder = vae_encoder
        self.cosine_threshold = float(cosine_threshold)
        self.reset()

    def reset(self, tag=None):
        self.tag = tag
        self.previous_pred_latent = None
        self.previous_real_latent = None
        self.step = 0
        self.history = []

    @staticmethod
    def _frame_latent(latent, frame_index):
        if hasattr(latent, "detach"):
            latent = latent.detach().float().cpu().numpy()
        else:
            latent = np.asarray(latent)
        if latent.ndim == 5:
            latent = latent[0]
        if latent.ndim != 4:
            raise ValueError(f"Expected VAE latent shape [B,C,T,H,W] or [C,T,H,W], got {latent.shape}")
        if not 0 <= frame_index < latent.shape[1]:
            raise ValueError(f"Latent frame index {frame_index} out of range for shape {latent.shape}")
        return latent[:, frame_index].reshape(-1).astype(np.float32, copy=False)

    @staticmethod
    def split_latents(latents, target_frames):
        """Split a chunk latent tensor into frame-level flattened vectors."""
        if hasattr(latents, "detach"):
            latents = latents.detach().float().cpu().numpy()
        else:
            latents = np.asarray(latents)
        if latents.ndim == 5:
            if latents.shape[0] != 1:
                raise ValueError(f"Expected one latent batch, got shape {latents.shape}")
            latents = latents[0]
        if latents.ndim == 4:
            # [C,T,H,W] -> [T,C*H*W]
            latents = np.moveaxis(latents, 1, 0).reshape(latents.shape[1], -1)
        elif latents.ndim == 3:
            # [T,H,W] or [T,N,D], with T conventionally in axis 0.
            latents = latents.reshape(latents.shape[0], -1)
        elif latents.ndim == 2:
            latents = latents.reshape(latents.shape[0], -1)
        elif latents.ndim == 1:
            latents = latents.reshape(1, -1)
        else:
            raise ValueError(f"Unsupported predicted latent shape: {latents.shape}")

        target_frames = int(target_frames)
        if target_frames <= 0:
            return []
        if latents.shape[0] == target_frames:
            aligned = latents
        elif latents.shape[0] == 1:
            aligned = np.repeat(latents, target_frames, axis=0)
        else:
            # Interpolate in time instead of nearest-neighbor sampling. A
            # policy chunk commonly has 4 latent frames but 13/17 observed
            # action frames; nearest-neighbor sampling would duplicate the
            # first latent and make the first predicted delta exactly zero.
            target_positions = np.linspace(
                0.0, float(latents.shape[0] - 1), target_frames, dtype=np.float32
            )
            left = np.floor(target_positions).astype(np.int64)
            right = np.minimum(left + 1, latents.shape[0] - 1)
            alpha = (target_positions - left).reshape(-1, 1)
            aligned = latents[left] * (1.0 - alpha) + latents[right] * alpha
        return [np.asarray(row, dtype=np.float32) for row in aligned]

    def _encode_frame(self, frame):
        latent = self.vae_encoder.encode_obs_frames([frame], target_frames=1)
        return self._frame_latent(latent, 0)

    @staticmethod
    def _cosine_similarity(first, second):
        first_norm = float(np.linalg.norm(first))
        second_norm = float(np.linalg.norm(second))
        if first_norm == 0.0 and second_norm == 0.0:
            return 1.0
        if first_norm == 0.0 or second_norm == 0.0:
            return 0.0
        return float(np.dot(first, second) / (first_norm * second_norm))

    def push(self, pred_latent, real_obs, pred_index=None):
        pred_latent = np.asarray(pred_latent, dtype=np.float32).reshape(-1)
        real_latent = self._encode_frame(real_obs)
        if self.previous_pred_latent is None:
            self.previous_pred_latent = pred_latent
            self.previous_real_latent = real_latent
            item = {
                "step": self.step,
                "pred_index": pred_index,
                "match_ok": True,
                "metrics": {"latent_cosine_similarity": None, "latent_threshold": self.cosine_threshold},
            }
        else:
            pred_delta = pred_latent - self.previous_pred_latent
            real_delta = real_latent - self.previous_real_latent
            similarity = self._cosine_similarity(real_delta, pred_delta)
            item = {
                "step": self.step,
                "pred_index": pred_index,
                "match_ok": bool(similarity >= self.cosine_threshold),
                "metrics": {
                    "latent_cosine_similarity": similarity,
                    "latent_threshold": self.cosine_threshold,
                    "latent_delta_norm_real": float(np.linalg.norm(real_delta)),
                    "latent_delta_norm_pred": float(np.linalg.norm(pred_delta)),
                },
            }
            self.previous_pred_latent = pred_latent
            self.previous_real_latent = real_latent

        self.history.append(item)
        self.step += 1
        return item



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
        window_size=5,
        window_stride=1,
        min_window_frames=3,
        window_bad_count=3,
        ignore_first=0,
    ):
        from PIL import Image
        from torchvision import transforms
        from image_utils.model.model import DinoEncoder

        self.image_cls = Image
        self.image_size = int(image_size)
        self.topk = int(topk)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.window_size = max(1, int(window_size))
        self.window_stride = max(1, int(window_stride))
        self.min_window_frames = max(1, int(min_window_frames))
        self.window_bad_count = max(1, int(window_bad_count))
        self.ignore_first = max(0, int(ignore_first))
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
        self.frame_history = []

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

    def _spatial_metrics(self, pred_tensor, real_tensor):
        pred_tokens = torch.nn.functional.normalize(self._patch_tokens(pred_tensor)[0], dim=1)
        real_tokens = torch.nn.functional.normalize(self._patch_tokens(real_tensor)[0], dim=1)
        if pred_tokens.shape != real_tokens.shape:
            raise ValueError(f"DINO spatial token shape mismatch: {tuple(pred_tokens.shape)} vs {tuple(real_tokens.shape)}")

        grid_h, grid_w = self._infer_grid(pred_tokens.shape[0])
        sim = pred_tokens @ real_tokens.T
        same_pos_sim_t = sim.diag().reshape(grid_h, grid_w)
        same_pos_dist_t = 1.0 - same_pos_sim_t
        best_sim_t, best_j_t = sim.max(dim=1)
        best_i_reverse = sim.max(dim=0).indices
        src_indices = torch.arange(pred_tokens.shape[0], device=pred_tokens.device)
        cycle_ok_t = best_i_reverse[best_j_t] == src_indices

        same_pos_sim = same_pos_sim_t.detach().cpu().numpy()
        same_pos_dist = same_pos_dist_t.detach().cpu().numpy()
        best_sim = best_sim_t.detach().cpu().numpy().reshape(grid_h, grid_w)
        best_j = best_j_t.detach().cpu().numpy()
        cycle_ok = cycle_ok_t.detach().cpu().numpy().reshape(grid_h, grid_w)
        y1, x1 = np.divmod(np.arange(pred_tokens.shape[0]), grid_w)
        y2, x2 = np.divmod(best_j, grid_w)
        dx = (x2 - x1).reshape(grid_h, grid_w)
        dy = (y2 - y1).reshape(grid_h, grid_w)
        displacement = np.sqrt(dx.astype(np.float32) ** 2 + dy.astype(np.float32) ** 2)
        displacement_norm = displacement / max(1.0, float(np.sqrt(grid_h ** 2 + grid_w ** 2)))
        moved_score = same_pos_dist * best_sim * displacement_norm
        cycle_moved_score = np.where(cycle_ok, moved_score, 0.0)

        top_count = min(self.topk, pred_tokens.shape[0])
        top_indices = np.argsort(moved_score.reshape(-1))[::-1][:top_count]
        top_items = [
            self._top_item(idx, grid_w, best_j, same_pos_sim, best_sim, displacement_norm, moved_score, cycle_ok)
            for idx in top_indices
        ]
        strong_count = self._count_threshold(top_items, self.strong_threshold)
        weak_count = (
            self._count_threshold(top_items, self.weak_threshold)
            if self.weak_threshold is not None
            else 0
        )
        spatial_mismatch = (
            strong_count >= self.strong_threshold["min_count"] or
            (
                self.weak_threshold is not None and
                weak_count >= self.weak_threshold["min_count"]
            )
        )

        return {
            "spatial_frame_mismatch": bool(spatial_mismatch),
            "spatial_strong_count": int(strong_count),
            "spatial_weak_count": int(weak_count),
            "spatial_strong_threshold": dict(self.strong_threshold),
            "spatial_weak_threshold": dict(self.weak_threshold) if self.weak_threshold is not None else None,
            "spatial_grid_h": int(grid_h),
            "spatial_grid_w": int(grid_w),
            "spatial_same_position_distance": self._summary(same_pos_dist),
            "spatial_best_match_similarity": self._summary(best_sim),
            "spatial_displacement_norm": self._summary(displacement_norm),
            "spatial_moved_semantic_score": self._summary(moved_score),
            "spatial_cycle_moved_semantic_score_max": float(cycle_moved_score.max()),
            "spatial_cycle_consistent_ratio": float(cycle_ok.mean()),
            "spatial_top_patches": top_items,
        }

    @staticmethod
    def _first_frame_matching(frames, predicate):
        for frame in frames:
            if predicate(frame):
                return int(frame["frame_index"])
        return None

    def _window_decision(self, frames):
        windows = []
        if not frames:
            return windows
        for start in range(0, len(frames), self.window_stride):
            end = min(start + self.window_size, len(frames))
            window_frames = frames[start:end]
            if len(window_frames) < self.min_window_frames:
                break

            bad_count = sum(1 for item in window_frames if item["frame_mismatch"])
            window_mismatch = bad_count >= self.window_bad_count
            onset_frame = None
            if window_mismatch:
                onset_frame = self._first_frame_matching(
                    window_frames,
                    lambda item: item["frame_mismatch"],
                )

            windows.append({
                "start_frame": int(window_frames[0]["frame_index"]),
                "end_frame_exclusive": int(window_frames[-1]["frame_index"] + 1),
                "window_start_index": int(start),
                "window_end_index_exclusive": int(end),
                "frame_count": int(len(window_frames)),
                "window_mismatch": bool(window_mismatch),
                "onset_frame": onset_frame,
                "bad_count": int(bad_count),
                "bad_ratio": float(bad_count / max(1, len(window_frames))),
            })
            if end == len(frames):
                break
        return windows

    def _sequence_decision(self):
        decision_frames = [
            frame for frame in self.frame_history
            if frame["frame_index"] >= self.ignore_first
        ]
        windows = self._window_decision(decision_frames)
        mismatch_windows = [window for window in windows if window["window_mismatch"]]
        sequence_mismatch = bool(mismatch_windows)
        first_frame_mismatch = next(
            (frame["frame_index"] for frame in decision_frames if frame["frame_mismatch"]),
            None,
        )
        if first_frame_mismatch is not None:
            first_mismatch_frame = max(self.ignore_first, first_frame_mismatch)
        elif mismatch_windows:
            first_mismatch_frame = min(
                window["onset_frame"] for window in mismatch_windows
                if window["onset_frame"] is not None
            )
        else:
            first_mismatch_frame = None
        frame_mismatch_count = int(sum(1 for frame in decision_frames if frame["frame_mismatch"]))
        return {
            "spatial_mismatch": bool(sequence_mismatch),
            "spatial_sequence_label": "inconsistent" if sequence_mismatch else "consistent",
            "spatial_first_mismatch_window": mismatch_windows[0] if mismatch_windows else None,
            "spatial_first_mismatch_frame": first_mismatch_frame,
            "spatial_first_frame_mismatch": first_frame_mismatch,
            "spatial_frame_mismatch_count": frame_mismatch_count,
            "spatial_frame_mismatch_ratio": float(frame_mismatch_count / max(1, len(decision_frames))),
            "spatial_paired_frame_count": int(len(self.frame_history)),
            "spatial_decision_frame_count": int(len(decision_frames)),
            "spatial_window_config": {
                "window_size": int(self.window_size),
                "window_stride": int(self.window_stride),
                "min_window_frames": int(self.min_window_frames),
                "window_bad_count": int(self.window_bad_count),
                "ignore_first": int(self.ignore_first),
            },
            "spatial_windows": windows,
        }

    @torch.inference_mode()
    def push(self, pred_img, real_obs, pred_index=None):
        pred_img = self._obs_to_image(pred_img)
        real_img = self._obs_to_image(real_obs)
        pred_tensor = self._to_tensor(pred_img)
        real_tensor = self._to_tensor(real_img)
        metrics = self._spatial_metrics(pred_tensor, real_tensor)
        frame_index = self.step if pred_index is None else int(pred_index)
        frame_summary = {
            "frame_index": int(frame_index),
            "frame_mismatch": bool(metrics["spatial_frame_mismatch"]),
            "strong_count": int(metrics["spatial_strong_count"]),
            "weak_count": int(metrics["spatial_weak_count"]),
            "moved_semantic_score_max": (metrics["spatial_moved_semantic_score"] or {}).get("max"),
            "cycle_moved_semantic_score_max": metrics["spatial_cycle_moved_semantic_score_max"],
        }
        self.frame_history.append(frame_summary)
        metrics.update(self._sequence_decision())
        item = {
            "step": self.step,
            "pred_index": pred_index,
            "match_ok": not bool(metrics["spatial_mismatch"]),
            "metrics": metrics,
        }
        self.history.append(item)
        self.step += 1
        return item


class OnlineDinoMotionComparator:
    def __init__(
        self,
        image_size=448,
        track_sim_thr=0.70,
        temporal_search_radius=3.0,
        entity_feature_sim_thr=0.6,
        min_entity_patches=10,
        entity_track_sim_thr=0.6,
        entity_track_radius=5.0,
        entity_track_area_ratio=0.4,
        min_motion_cells=0.75,
        motion_cos_thr=0.1,
        mag_ratio_thr=0.0,
        min_valid_tracks=1,
        max_conflict_ratio=0.5,
        unmatched_cross_bad_frames=2,
        window_size=3,
        window_stride=1,
        min_window_frames=2,
        window_bad_count=2,
        render_only_cross_matched=False,
        device=None,
    ):
        from PIL import Image

        self.image_cls = Image
        self.image_size = int(image_size)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.transform = dino_motion.build_transform(self.image_size)
        self.encoder = dino_motion.DinoEncoder().to(self.device)
        self.encoder.eval()
        self.args = SimpleNamespace(
            image_size=int(image_size),
            track_sim_thr=float(track_sim_thr),
            temporal_search_radius=float(temporal_search_radius),
            entity_feature_sim_thr=float(entity_feature_sim_thr),
            min_entity_patches=int(min_entity_patches),
            entity_track_sim_thr=float(entity_track_sim_thr),
            entity_track_radius=float(entity_track_radius),
            entity_track_area_ratio=float(entity_track_area_ratio),
            min_motion_cells=float(min_motion_cells),
            motion_cos_thr=float(motion_cos_thr),
            mag_ratio_thr=float(mag_ratio_thr),
            min_valid_tracks=int(min_valid_tracks),
            max_conflict_ratio=float(max_conflict_ratio),
            unmatched_cross_bad_frames=int(unmatched_cross_bad_frames),
            window_size=int(window_size),
            window_stride=int(window_stride),
            min_window_frames=int(min_window_frames),
            window_bad_count=int(window_bad_count),
            render_only_cross_matched=bool(render_only_cross_matched),
        )
        self.reset()

    def reset(self, tag=None):
        self.tag = tag
        self.step = 0
        self.history = []
        self.frame_history = []
        self.transition_history = []
        self.prev_pred_tokens = None
        self.prev_gt_tokens = None
        self.coords = None
        self.grid_h = None
        self.grid_w = None
        self.known_pred_entities = []
        self.known_gt_entities = []
        self.unmatched_cross_streaks_pred = {}
        self.unmatched_cross_streaks_gt = {}
        self.next_pred_track_id = 0
        self.next_gt_track_id = 0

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

    @staticmethod
    def _rgb_fg_mask_from_image(img, grid_h, grid_w):
        image_bgr = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR)
        img_vec = np.float32(image_bgr.reshape((-1, 3)))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, label, cluster_center = cv2.kmeans(
            img_vec,
            2,
            None,
            criteria,
            10,
            cv2.KMEANS_RANDOM_CENTERS,
        )
        cluster_center = np.uint8(cluster_center)
        cluster_result = cluster_center[label.flatten()]
        img_result = cluster_result.reshape(image_bgr.shape)
        img_gray = cv2.cvtColor(img_result, cv2.COLOR_BGR2GRAY)
        bw_thresh = int((int(np.max(img_gray)) + int(np.min(img_gray))) / 2)
        _, thresh = cv2.threshold(img_gray, bw_thresh, 255, cv2.THRESH_BINARY_INV)
        mask_patch = cv2.resize(thresh, (grid_w, grid_h), interpolation=cv2.INTER_AREA)
        return np.asarray(mask_patch > 127, dtype=bool).reshape(grid_h, grid_w)

    @torch.inference_mode()
    def _extract_tokens(self, img):
        tensor = self._to_tensor(img)
        return torch.nn.functional.normalize(
            dino_motion.extract_patch_tokens(self.encoder, tensor)[0],
            dim=1,
        ).detach().cpu()

    def _ensure_grid(self, num_tokens):
        if self.coords is not None:
            return
        self.coords, self.grid_h, self.grid_w = dino_motion.patch_coordinates(num_tokens)
        self.args.grid_h = int(self.grid_h)
        self.args.grid_w = int(self.grid_w)

    @staticmethod
    def _compact_window(window):
        return {
            "start_frame": int(window["start_frame"]),
            "end_frame_exclusive": int(window["end_frame_exclusive"]),
            "window_mismatch": bool(window["window_mismatch"]),
            "mismatch_transition_index": list(window["mismatch_frames"]),
            "bad_count": int(window["bad_count"]),
            "bad_ratio": window["bad_ratio"],
            "window_bad_count_thr": int(window.get("window_bad_count_thr", window["bad_count"])),
        }

    @staticmethod
    def _compact_transition(item):
        return {
            "transition_index": int(item["transition_index"]),
            "from_frame": int(item["from_frame"]),
            "to_frame": int(item["to_frame"]),
            "pred_entity_count": int(item["pred_entity_count"]),
            "gt_entity_count": int(item["gt_entity_count"]),
            "matched_entity_count": int(item["matched_entity_count"]),
            "valid_track_count": int(item["valid_track_count"]),
            "trend_match_count": int(item["trend_match_count"]),
            "trend_match_ratio": item["trend_match_ratio"],
            "conflict_entity_count": int(item["conflict_entity_count"]),
            "conflict_entity_ratio": item["conflict_entity_ratio"],
            "mean_motion_cos": item["mean_motion_cos"],
            "mean_magnitude_ratio": item["mean_magnitude_ratio"],
            "insufficient_tracks": bool(item["insufficient_tracks"]),
            "motion_transition_mismatch": bool(item["motion_transition_mismatch"]),
            "unmatched_cross_bad_count": int(item.get("unmatched_cross_bad_count", 0)),
            "unmatched_cross_bad_entities": item.get("unmatched_cross_bad_entities", []),
            "transition_mismatch": bool(item["transition_mismatch"]),
            "entity_pair_metrics": item.get("entity_pair_metrics", []),
        }

    def _sequence_decision(self):
        windows = dino_motion.semantic_motion_window_decision(self.transition_history, self.args)
        mismatch_windows = [window for window in windows if window["window_mismatch"]]
        sequence_mismatch = bool(mismatch_windows)
        first_mismatch_frame = next(
            (
                item["to_frame"]
                for item in self.transition_history
                if item.get("transition_mismatch", False)
            ),
            None,
        )
        return {
            "dino_motion_mismatch": bool(sequence_mismatch),
            "dino_motion_sequence_label": "inconsistent" if sequence_mismatch else "consistent",
            "dino_motion_first_mismatch_window": (
                self._compact_window(mismatch_windows[0]) if mismatch_windows else None
            ),
            "dino_motion_first_mismatch_frame": first_mismatch_frame,
            "dino_motion_mismatch_frames_count": int(
                sum(1 for item in self.transition_history if item.get("transition_mismatch", False))
            ),
            "dino_motion_paired_frame_count": int(len(self.frame_history)),
            "dino_motion_transition_count": int(len(self.transition_history)),
            "dino_motion_mismatch_windows": [
                self._compact_window(window) for window in mismatch_windows
            ],
            "dino_motion_window_config": {
                "window_size": int(self.args.window_size),
                "window_stride": int(self.args.window_stride),
                "min_window_frames": int(self.args.min_window_frames),
                "window_bad_count": int(self.args.window_bad_count),
            },
        }

    @torch.inference_mode()
    def push(self, pred_img, real_obs, pred_index=None):
        pred_img = self._to_uint8_rgb(self._obs_to_image(pred_img))
        real_img = self._to_uint8_rgb(self._obs_to_image(real_obs))
        pred_tokens = self._extract_tokens(pred_img)
        gt_tokens = self._extract_tokens(real_img)
        if pred_tokens.shape != gt_tokens.shape:
            raise ValueError(f"DINO motion token shape mismatch: {tuple(pred_tokens.shape)} vs {tuple(gt_tokens.shape)}")
        self._ensure_grid(pred_tokens.shape[0])

        frame_index = self.step if pred_index is None else int(pred_index)
        motion_pred = dino_motion.estimate_backward_patch_motion(
            self.prev_pred_tokens,
            pred_tokens,
            self.coords,
            self.args,
        )
        motion_gt = dino_motion.estimate_backward_patch_motion(
            self.prev_gt_tokens,
            gt_tokens,
            self.coords,
            self.args,
        )
        pred_fg_mask = self._rgb_fg_mask_from_image(pred_img, self.grid_h, self.grid_w)
        gt_fg_mask = self._rgb_fg_mask_from_image(real_img, self.grid_h, self.grid_w)
        pred_entities = dino_motion.segment_semantic_entities(
            pred_tokens,
            motion_pred,
            self.grid_h,
            self.grid_w,
            self.args,
            pred_fg_mask,
        )
        gt_entities = dino_motion.segment_semantic_entities(
            gt_tokens,
            motion_gt,
            self.grid_h,
            self.grid_w,
            self.args,
            gt_fg_mask,
        )

        self.known_pred_entities, self.next_pred_track_id, pred_temporal_matches = dino_motion.assign_track_ids(
            self.known_pred_entities,
            pred_entities,
            self.next_pred_track_id,
            self.args,
            frame_index,
        )
        self.known_gt_entities, self.next_gt_track_id, gt_temporal_matches = dino_motion.assign_track_ids(
            self.known_gt_entities,
            gt_entities,
            self.next_gt_track_id,
            self.args,
            frame_index,
        )
        cross_matches = dino_motion.cross_align_entities(pred_entities, gt_entities, self.args)
        matched_pred_count = sum(1 for entity in pred_entities if entity.get("semantic_entity_ids"))
        matched_gt_count = sum(1 for entity in gt_entities if entity.get("semantic_entity_ids"))
        unmatched_cross_bad_entities = (
            dino_motion.update_unmatched_cross_streaks(
                self.unmatched_cross_streaks_pred,
                pred_entities,
                "pred",
                frame_index,
                self.args,
            ) +
            dino_motion.update_unmatched_cross_streaks(
                self.unmatched_cross_streaks_gt,
                gt_entities,
                "gt",
                frame_index,
                self.args,
            )
        )

        frame_summary = {
            "frame_index": int(frame_index),
            "pred_entity_count": int(len(pred_entities)),
            "gt_entity_count": int(len(gt_entities)),
            "matched_entity_count": int(len(cross_matches)),
            "matched_pred_entity_count": int(matched_pred_count),
            "matched_gt_entity_count": int(matched_gt_count),
            "unmatched_cross_bad_count": int(len(unmatched_cross_bad_entities)),
            "unmatched_cross_bad_entities": unmatched_cross_bad_entities,
            "pred_temporal_matches": pred_temporal_matches,
            "gt_temporal_matches": gt_temporal_matches,
            "pred_gt_entity_matches": cross_matches,
            "pred_entities": [dino_motion.json_entity(entity) for entity in pred_entities],
            "gt_entities": [dino_motion.json_entity(entity) for entity in gt_entities],
        }
        self.frame_history.append(frame_summary)

        transition = None
        if self.prev_pred_tokens is not None and self.prev_gt_tokens is not None:
            transition = dino_motion.summarize_entity_transition(
                frame_index - 1,
                f"pred_frame_{frame_index}",
                f"gt_frame_{frame_index}",
                pred_entities,
                gt_entities,
                cross_matches,
                self.args,
                unmatched_cross_bad_entities,
            )
            self.transition_history.append(transition)

        metrics = {
            "dino_motion_grid": {
                "height": int(self.grid_h),
                "width": int(self.grid_w),
                "tokens": int(pred_tokens.shape[0]),
            },
            "dino_motion_frame": frame_summary,
            "dino_motion_transition": self._compact_transition(transition) if transition is not None else None,
            "dino_motion_config": {
                "motion_unit": "semantic_entity",
                "track_sim_thr": float(self.args.track_sim_thr),
                "temporal_search_radius": float(self.args.temporal_search_radius),
                "min_motion_cells": float(self.args.min_motion_cells),
                "motion_cos_thr": float(self.args.motion_cos_thr),
                "mag_ratio_thr": float(self.args.mag_ratio_thr),
                "min_valid_tracks": int(self.args.min_valid_tracks),
                "max_conflict_ratio": float(self.args.max_conflict_ratio),
                "unmatched_cross_bad_frames": int(self.args.unmatched_cross_bad_frames),
                "entity_feature_sim_thr": float(self.args.entity_feature_sim_thr),
                "min_entity_patches": int(self.args.min_entity_patches),
                "entity_track_sim_thr": float(self.args.entity_track_sim_thr),
                "entity_track_radius": float(self.args.entity_track_radius),
                "entity_track_area_ratio": float(self.args.entity_track_area_ratio),
            },
        }
        metrics.update(self._sequence_decision())

        item = {
            "step": self.step,
            "pred_index": pred_index,
            "match_ok": not bool(metrics["dino_motion_mismatch"]),
            "metrics": metrics,
        }
        self.history.append(item)
        self.prev_pred_tokens = pred_tokens
        self.prev_gt_tokens = gt_tokens
        self.step += 1
        return item
