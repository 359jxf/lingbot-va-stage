#!/usr/bin/env python3
"""HTTP API for visualizing RoboTwin JEV-recovery rollout trajectories."""

import argparse
import io
import json
import pickle
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

import numpy as np


DEFAULT_DATA_PATH = "/home/jiaxin/src/RoboTwin/results/eval_policy_rollout/detectorv26-ab-noac-recover/online_buffers/policy_replay_latest.pkl"
HEAD_CAMERA_KEY = "observation.images.cam_high"
V23_HAZARD_FIELDS = {
    "current_recoverable": "current_state_ge_recoverable",
    "current_escalating": "current_state_ge_escalating",
    "current_terminal": "current_state_ge_terminal",
    "future_any_risk": "future_any_risk_horizon",
}


def _v23_hazard_values(record: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Read v23 hazard heads with concise, UI-facing names."""
    return {
        name: record.get(f"{prefix}{field}")
        for name, field in V23_HAZARD_FIELDS.items()
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, str):
        return value
    return str(value)


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def _samples_from_payload(data: Any, base_dir: Path) -> list[dict[str, Any]]:
    if isinstance(data, dict) and isinstance(data.get("samples"), list):
        return [sample for sample in data["samples"] if isinstance(sample, dict)]

    if isinstance(data, dict) and isinstance(data.get("sample_files"), list):
        samples: list[dict[str, Any]] = []
        active_ids = data.get("active_sample_ids")
        active_ids = set(active_ids) if active_ids is not None else None
        for sample_file in data["sample_files"]:
            sample_path = Path(sample_file)
            if not sample_path.is_absolute():
                sample_path = base_dir / sample_path
            if not sample_path.exists():
                continue
            payload = _load_pickle(sample_path)
            file_samples = _samples_from_payload(payload, sample_path.parent)
            if active_ids is not None:
                file_samples = [
                    sample for sample in file_samples
                    if sample.get("sample_id") in active_ids
                ]
            samples.extend(file_samples)
        return samples

    if isinstance(data, list):
        return [sample for sample in data if isinstance(sample, dict)]
    if isinstance(data, dict):
        return [data]
    return []


def _episode_key(value: Any) -> int | str:
    try:
        return int(value)
    except (TypeError, ValueError):
        return str(value)


def _sort_key(value: Any) -> tuple[int, Any]:
    try:
        return (0, int(value))
    except (TypeError, ValueError):
        return (1, str(value))


def _extract_head_frame(observation: Any) -> np.ndarray | None:
    if observation is None:
        return None
    if isinstance(observation, dict):
        frame = observation.get(HEAD_CAMERA_KEY)
        if frame is not None:
            return np.asarray(frame)
        nested = observation.get("observation")
        if isinstance(nested, dict):
            camera = nested.get("head_camera") or nested.get("camera") or nested.get("cam_high")
            if isinstance(camera, dict) and camera.get("rgb") is not None:
                return np.asarray(camera["rgb"])
    return None


def _frame_to_jpeg_bytes(frame: np.ndarray, max_width: int = 240, quality: int = 82) -> bytes:
    arr = np.asarray(frame)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"unsupported frame shape: {arr.shape}")
    arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.size and arr.min() < 0:
            arr = (arr + 1.0) * 127.5
        elif arr.size and arr.max() <= 1.5:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    try:
        import cv2

        h, w = arr.shape[:2]
        if max_width > 0 and w > max_width:
            scale = max_width / float(w)
            arr = cv2.resize(arr, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(
            ".jpg",
            cv2.cvtColor(arr, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
        )
        if not ok:
            raise ValueError("cv2.imencode returned false")
        return encoded.tobytes()
    except Exception:
        from PIL import Image

        image = Image.fromarray(arr)
        if max_width > 0 and image.width > max_width:
            ratio = max_width / float(image.width)
            image = image.resize((max_width, max(1, int(image.height * ratio))))
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=quality)
        return output.getvalue()


class RolloutStore:
    def __init__(self, data_path: Path):
        self.data_path = data_path
        self._cache: dict[str, Any] = {}

    def get_dataset(self) -> dict[str, Any]:
        files = self._buffer_files()
        signature = [(str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in files]
        if self._cache.get("signature") == signature:
            return self._cache["dataset"]
        dataset = self._build_dataset(files)
        self._cache = {"signature": signature, "dataset": dataset}
        return dataset

    def _buffer_files(self) -> list[Path]:
        if not self.data_path.exists():
            raise FileNotFoundError(f"data does not exist: {self.data_path}")

        if self.data_path.suffix.lower() == ".pkl":
            return [self.data_path]
        else:
            raise ValueError(f"--data-path is a file but not .pkl: {self.data_path}")

    def _build_dataset(self, files: list[Path]) -> dict[str, Any]:
        seen_ids: set[str] = set()
        episodes: dict[int | str, list[dict[str, Any]]] = {}
        for file_path in files:
            payload = _load_pickle(file_path)
            for sample in _samples_from_payload(payload, file_path.parent):
                sample_id = sample.get("sample_id")
                if sample_id is not None:
                    sample_id = str(sample_id)
                    if sample_id in seen_ids:
                        continue
                    seen_ids.add(sample_id)
                episode = _episode_key(sample.get("episode", len(episodes)))
                episodes.setdefault(episode, []).append(sample)

        for chunks in episodes.values():
            chunks.sort(key=lambda item: _sort_key(item.get("chunk", 0)))

        episode_ids = sorted(episodes.keys(), key=_sort_key)
        success_ids: list[int | str] = []
        failed_ids: list[int | str] = []
        for episode_id in episode_ids:
            chunks = episodes[episode_id]
            success = bool(chunks and chunks[-1].get("env_success"))
            if success:
                success_ids.append(episode_id)
            else:
                failed_ids.append(episode_id)

        return {
            "data_path": str(self.data_path),
            "files": [str(path) for path in files],
            "episodes": episodes,
            "episode_ids": episode_ids,
            "success_ids": success_ids,
            "failed_ids": failed_ids,
        }

    def stats(self) -> dict[str, Any]:
        dataset = self.get_dataset()
        all_chunks = [
            chunk
            for episode_chunks in dataset["episodes"].values()
            for chunk in episode_chunks
        ]
        return {
            "data_type": "jev_recovery",
            "data_path": dataset["data_path"],
            "file_count": len(dataset["files"]),
            "episodes_total": len(dataset["episode_ids"]),
            "episode_indices": [_json_safe(x) for x in dataset["episode_ids"]],
            "success_total": len(dataset["success_ids"]),
            "success_indices": [_json_safe(x) for x in dataset["success_ids"]],
            "failed_total": len(dataset["failed_ids"]),
            "failed_indices": [_json_safe(x) for x in dataset["failed_ids"]],
            "jev_total_cost_usd": self._jev_chunks_cost_usd(all_chunks, "policy"),
        }

    def episode(self, episode_id: int | str) -> dict[str, Any]:
        dataset = self.get_dataset()
        key = _episode_key(episode_id)
        if key not in dataset["episodes"]:
            raise KeyError(f"episode not found: {episode_id}")
        chunks = dataset["episodes"][key]
        success = bool(chunks and chunks[-1].get("env_success"))
        recovery_anchor_chunks = {
            _episode_key(chunk.get("recovery_anchor_chunk"))
            for chunk in chunks
            if chunk.get("recovery_triggered")
            and chunk.get("recovery_anchor_chunk") is not None
        }
        return {
            "data_type": "jev_recovery",
            "episode": _json_safe(key),
            "success": success,
            "recovery_count": sum(bool(chunk.get("recovery_triggered")) for chunk in chunks),
            "jev_episode_cost_usd": self._jev_chunks_cost_usd(chunks, "policy"),
            "chunks": [
                self._chunk_payload(
                    key,
                    idx,
                    chunk,
                    is_recovery_anchor=(
                        _episode_key(chunk.get("chunk", idx)) in recovery_anchor_chunks
                    ),
                )
                for idx, chunk in enumerate(chunks)
            ],
        }

    def _chunk_payload(
        self,
        episode_id: int | str,
        chunk_order: int,
        chunk: dict[str, Any],
        is_recovery_anchor: bool = False,
    ) -> dict[str, Any]:
        return {
            "chunk": _json_safe(chunk.get("chunk", chunk_order)),
            "chunk_order": chunk_order,
            "sample_id": _json_safe(chunk.get("sample_id")),
            "prompt": _json_safe(chunk.get("prompt", chunk.get("task_description", ""))),
            "policy_mismatch": _json_safe(chunk.get("policy_mismatch")),
            "env_success": _json_safe(chunk.get("env_success")),
            "jev_chunk_cost_usd": self._jev_chunk_cost_usd(chunk, "policy"),
            "recovery": {
                "triggered": bool(chunk.get("recovery_triggered")),
                "type": _json_safe(chunk.get("recovery_type")),
                "index": _json_safe(chunk.get("recovery_index")),
                "anchor_chunk": _json_safe(chunk.get("recovery_anchor_chunk")),
                "anchor_score": _json_safe(chunk.get("recovery_anchor_score")),
                "reversed_actions": _json_safe(chunk.get("recovery_reversed_actions")),
                "cache_rebuilt": _json_safe(chunk.get("recovery_cache_rebuilt")),
                "cache_rebased_to_current_observation": _json_safe(
                    chunk.get("recovery_cache_rebased_to_current_observation")
                ),
                "anchor_reason": _json_safe(chunk.get("recovery_anchor_reason")),
                "anchor_provisional": _json_safe(chunk.get("recovery_anchor_provisional")),
                "session_retry_index": _json_safe(chunk.get("recovery_session_retry_index")),
                "failure_trajectory_count": _json_safe(
                    chunk.get("recovery_failure_trajectory_count")
                ),
                "failure_added": _json_safe(chunk.get("recovery_failure_added")),
                "failure_nearest_mae": _json_safe(
                    chunk.get("recovery_failure_nearest_mae")
                ),
                "traceflow_enabled": _json_safe(
                    chunk.get("recovery_traceflow_enabled")
                ),
                "limit_exceeded": bool(chunk.get("recovery_limit_exceeded")),
                "limit_reason": _json_safe(chunk.get("recovery_limit_reason")),
                "total_retry_count": _json_safe(chunk.get("recovery_total_retry_count")),
                "is_anchor": bool(is_recovery_anchor),
            },
            "policy_video": self._frame_refs(episode_id, chunk_order, "policy_video", chunk.get("policy_video")),
            "policy_observations": self._frame_refs(
                episode_id,
                chunk_order,
                "policy_observations",
                chunk.get("policy_observations"),
                dino_history=chunk.get("policy_dino_compare_history"),
                flow_history=chunk.get("policy_flow_compare_history"),
                detector_history=self._safe_detector_history_payload(chunk, "policy"),
            ),
            "recovery_observations": self._frame_refs(
                episode_id,
                chunk_order,
                "recovery_observations",
                chunk.get("recovery_observations"),
            ),
        }

    @staticmethod
    def _jev_chunk_cost_usd(chunk: dict[str, Any], prefix: str) -> float | None:
        """Sum billable Jev calls for one rollout chunk, excluding other detectors."""
        history = chunk.get(f"{prefix}_safe_detector_frame_history")
        if not isinstance(history, list):
            return None
        costs = []
        for item in history:
            if not isinstance(item, dict) or item.get("model_version") != "jev":
                continue
            billing = item.get("billing")
            if not isinstance(billing, dict):
                continue
            try:
                cost = float(billing["total_cost_usd"])
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(cost):
                costs.append(cost)
        return float(sum(costs)) if costs else None

    @classmethod
    def _jev_chunks_cost_usd(
        cls,
        chunks: list[dict[str, Any]],
        prefix: str,
    ) -> float | None:
        """Sum the billed Jev calls in a trajectory or the complete evaluation."""
        costs = [cls._jev_chunk_cost_usd(chunk, prefix) for chunk in chunks]
        valid_costs = [cost for cost in costs if cost is not None]
        return float(sum(valid_costs)) if valid_costs else None

    @staticmethod
    def _executed_action_variance(executed_action: Any) -> list[float]:
        if executed_action is None:
            return []
        action = np.asarray(executed_action)
        if action.ndim != 3 or action.shape[0] == 0:
            return []
        variance = np.var(action, axis=(1, 2))
        return [float(value) for value in variance.tolist()]

    @staticmethod
    def _train_valid(chunk: dict[str, Any], executed_action_variance: list[float]) -> bool:
        train_valid = chunk.get("train_valid")
        if isinstance(train_valid, (np.bool_, bool)):
            return bool(train_valid)

        variance = np.asarray(executed_action_variance, dtype=np.float32)
        if variance.size == 0:
            variance = np.asarray(
                RolloutStore._executed_action_variance(chunk.get("executed_action")),
                dtype=np.float32,
            )
        if variance.size == 0:
            return False
        return bool(np.any(variance > 0.01))

    @staticmethod
    def _frame_refs(
        episode_id: int | str,
        chunk_order: int,
        source: str,
        observations: Any,
        dino_history: Any = None,
        flow_history: Any = None,
        detector_history: Any = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(observations, list):
            return []
        refs = []
        encoded_episode = quote(str(episode_id), safe="")
        dino_by_frame = RolloutStore._compare_history_by_frame(dino_history)
        flow_by_frame = RolloutStore._compare_history_by_frame(flow_history)

        start_idx = 1 if source == "idm_observations" else 0

        for frame_idx in range(start_idx, len(observations)):
            observation = observations[frame_idx]
            if _extract_head_frame(observation) is None:
                continue
            refs.append({
                "frame": frame_idx,
                "url": (
                    f"/api/image?episode={encoded_episode}&chunk_order={chunk_order}"
                    f"&source={source}&frame={frame_idx}"
                ),
                "comparator": RolloutStore._comparator_payload(
                    dino_by_frame.get(frame_idx),
                    flow_by_frame.get(frame_idx),
                ),
                "detector_history": RolloutStore._detector_history_for_frame(
                    detector_history,
                    frame_idx,
                ),
            })
        return refs

    @staticmethod
    def _safe_detector_history_payload(chunk: dict[str, Any], prefix: str) -> dict[str, Any] | None:
        score = chunk.get(f"{prefix}_safe_detector_score")
        threshold = chunk.get(f"{prefix}_safe_detector_threshold")
        history_len = chunk.get(f"{prefix}_safe_detector_history_len")
        class_probabilities = chunk.get(f"{prefix}_safe_detector_class_probabilities")
        mismatch = chunk.get(f"{prefix}_safe_detector_mismatch")
        frame_history = chunk.get(f"{prefix}_safe_detector_frame_history")
        jev_frames = [
            item for item in frame_history or []
            if isinstance(item, dict) and item.get("model_version") == "jev"
        ]
        if jev_frames:
            latest = jev_frames[-1]
            latest_billing = latest.get("billing") if isinstance(latest.get("billing"), dict) else {}
            latest_usage = latest.get("usage") if isinstance(latest.get("usage"), dict) else {}
            return {
                "model_version": "jev",
                "deviation_probability": _json_safe(
                    latest.get("failure_probability", latest.get("score"))
                ),
                "deviation_threshold": _json_safe(
                    latest.get("deviation_threshold", latest.get("threshold", threshold))
                ),
                "stable_retry_state_visible": _json_safe(
                    latest.get("stable_retry_state_visible")
                ),
                "stability_threshold": _json_safe(latest.get("stability_threshold")),
                "deviation_latched": _json_safe(latest.get("deviation_latched")),
                "recovery_actionable": _json_safe(latest.get("recovery_actionable")),
                "recovery_cancelled_at_chunk_end": _json_safe(
                    chunk.get(f"{prefix}_jev_recovery_cancelled_at_chunk_end")
                ),
                "replan": _json_safe(latest.get("replan", mismatch)),
                "history_len": _json_safe(latest.get("history_len", history_len)),
                "global_update": _json_safe(latest.get("global_update", latest.get("total_updates"))),
                "input_tokens": _json_safe(latest_billing.get("input_tokens", latest_usage.get("input_tokens"))),
                "output_tokens": _json_safe(latest_billing.get("output_tokens", latest_usage.get("output_tokens"))),
                "cost_usd": _json_safe(latest_billing.get("total_cost_usd")),
                "frames": [_json_safe(item) for item in jev_frames],
            }
        onset_frames = [item for item in frame_history or [] if isinstance(item, dict)
                        and (item.get("model_version") in {"v25", "v26"}
                             or "onset_probability" in item)]
        if onset_frames:
            latest = onset_frames[-1]
            return {
                "model_version": latest.get("model_version", "v25"),
                "onset_horizon": _json_safe(latest.get("onset_horizon")),
                "onset_probability": _json_safe(latest.get("onset_probability", latest.get("score"))),
                "threshold": _json_safe(latest.get("threshold", threshold)),
                "comparison": latest.get("comparison", ">"),
                "replan": _json_safe(latest.get("replan", mismatch)),
                "history_len": _json_safe(latest.get("history_len", history_len)),
                "global_update": _json_safe(latest.get("global_update", latest.get("total_updates"))),
                "frames": [_json_safe(item) for item in onset_frames],
            }
        dtw_match_pred_idx = chunk.get("dtw_match_pred_idx") if prefix == "policy" else None
        interaction_failure = chunk.get(f"{prefix}_safe_detector_interaction_failure")
        task_state_disruption = chunk.get(f"{prefix}_safe_detector_task_state_disruption")
        hazard_values = _v23_hazard_values(chunk, f"{prefix}_safe_detector_")
        terminal = chunk.get(f"{prefix}_safe_detector_terminal")
        delta_progress = chunk.get(f"{prefix}_safe_detector_delta_progress")
        replan_reason = chunk.get(f"{prefix}_safe_detector_replan_reason")
        has_v23_values = any(value is not None for value in hazard_values.values())
        has_v23_frames = isinstance(frame_history, list) and any(
            isinstance(item, dict) and any(field in item for field in V23_HAZARD_FIELDS.values())
            for item in frame_history
        )
        has_v20_frames = isinstance(frame_history, list) and any(
            isinstance(item, dict)
            and (
                "interaction_failure" in item
                or "task_state_disruption" in item
                or "delta_progress" in item
            )
            for item in frame_history
        )

        if (
            score is None
            and threshold is None
            and history_len is None
            and class_probabilities is None
            and mismatch is None
            and dtw_match_pred_idx is None
            and interaction_failure is None
            and task_state_disruption is None
            and not has_v23_values
            and terminal is None
            and delta_progress is None
            and replan_reason is None
            and not isinstance(frame_history, list)
        ):
            return None

        payload = {
            "score": _json_safe(score),
            "threshold": _json_safe(threshold),
            "safe_detector_threshold": _json_safe(threshold),
            "history_len": _json_safe(history_len),
            "class_probabilities": _json_safe(class_probabilities),
            "mismatch": _json_safe(mismatch),
            "dtw_match_pred_idx": _json_safe(dtw_match_pred_idx),
            "progress_rate": _json_safe(chunk.get(f"{prefix}_safe_detector_progress_rate")),
            "progress_velocity_ratio": _json_safe(
                chunk.get(
                    f"{prefix}_safe_detector_progress_velocity_ratio",
                    chunk.get(f"{prefix}_safe_detector_progress_rate"),
                )
            ),
            "risk_rate": _json_safe(chunk.get(f"{prefix}_safe_detector_risk_rate")),
            "interaction_failure": _json_safe(interaction_failure),
            "task_state_disruption": _json_safe(task_state_disruption),
            "hazard_probabilities": _json_safe(hazard_values) if has_v23_values else None,
            "terminal": _json_safe(terminal),
            "delta_progress": _json_safe(delta_progress),
            "replan_reason": _json_safe(replan_reason),
            "model_version": (
                "v23" if has_v23_values or has_v23_frames
                else "v20" if has_v20_frames or interaction_failure is not None
                else None
            ),
        }
        if class_probabilities is None:
            if has_v23_values:
                payload["class_probabilities"] = _json_safe(hazard_values)
            elif interaction_failure is not None or task_state_disruption is not None:
                payload["class_probabilities"] = {
                    "interaction_failure": _json_safe(interaction_failure),
                    "task_state_disruption": _json_safe(task_state_disruption),
                }
        if isinstance(frame_history, list):
            payload["frames"] = [
                _json_safe(item) for item in frame_history if isinstance(item, dict)
            ]
        return payload

    @staticmethod
    def _detector_frame_payload(
        item: dict[str, Any],
        detector_history: dict[str, Any],
        frame: Any,
    ) -> dict[str, Any]:
        if item.get("model_version") == "jev":
            billing = item.get("billing") if isinstance(item.get("billing"), dict) else {}
            usage = item.get("usage") if isinstance(item.get("usage"), dict) else {}
            return {
                "model_version": "jev",
                "deviation_probability": _json_safe(
                    item.get("failure_probability", item.get("score"))
                ),
                "deviation_threshold": _json_safe(
                    item.get("deviation_threshold", item.get("threshold", detector_history.get("deviation_threshold")))
                ),
                "stable_retry_state_visible": _json_safe(item.get("stable_retry_state_visible")),
                "stability_threshold": _json_safe(item.get("stability_threshold")),
                "deviation_latched": _json_safe(item.get("deviation_latched")),
                "recovery_actionable": _json_safe(item.get("recovery_actionable")),
                "replan": _json_safe(item.get("replan", False)),
                "history_len": _json_safe(item.get("history_len")),
                "global_update": _json_safe(item.get("global_update", item.get("total_updates"))),
                "input_tokens": _json_safe(billing.get("input_tokens", usage.get("input_tokens"))),
                "output_tokens": _json_safe(billing.get("output_tokens", usage.get("output_tokens"))),
                "cost_usd": _json_safe(billing.get("total_cost_usd")),
                "frame": _json_safe(frame),
                "frame_level": True,
            }
        if item.get("model_version") in {"v25", "v26"} or "onset_probability" in item:
            probability = item.get("onset_probability", item.get("score"))
            threshold = item.get("threshold", detector_history.get("threshold"))
            return {
                "model_version": item.get("model_version", "v25"),
                "onset_horizon": _json_safe(item.get("onset_horizon")),
                "onset_probability": _json_safe(probability),
                "threshold": _json_safe(threshold),
                "comparison": item.get("comparison", ">"),
                "replan": _json_safe(item.get("replan", probability is not None and threshold is not None and probability > threshold)),
                "history_len": _json_safe(item.get("history_len")),
                "global_update": _json_safe(item.get("global_update", item.get("total_updates"))),
                "frame": _json_safe(frame),
                "frame_level": True,
            }
        interaction_failure = item.get("interaction_failure")
        task_state_disruption = item.get("task_state_disruption")
        hazard_values = _v23_hazard_values(item)
        has_v23_values = any(value is not None for value in hazard_values.values())
        delta_progress = item.get(
            "delta_progress",
            item.get("progress_rate", item.get("progress")),
        )
        class_probabilities = item.get("class_probabilities")
        if class_probabilities is None:
            if has_v23_values:
                class_probabilities = hazard_values
            elif interaction_failure is not None or task_state_disruption is not None:
                class_probabilities = {
                    "interaction_failure": interaction_failure,
                    "task_state_disruption": task_state_disruption,
                }
        thresholds = {
            key: item.get(key)
            for key in (
                "risk_interaction_threshold",
                "risk_interaction_immediate_threshold",
                "risk_disruption_threshold",
                "risk_disruption_immediate_threshold",
                "delta_progress_replan_threshold",
                "combined_interaction_threshold",
                "combined_disruption_threshold",
                "combined_delta_progress_threshold",
                "hazard_recoverable_threshold",
                "hazard_escalating_threshold",
                "hazard_terminal_threshold",
                "hazard_future_any_risk_threshold",
                "hazard_combined_future_any_risk_threshold",
                "safe_replan_persistence",
            )
            if item.get(key) is not None
        }
        return {
            "score": _json_safe(item.get("score")),
            "progress_rate": _json_safe(item.get("progress_rate", item.get("progress"))),
            "progress_velocity_ratio": _json_safe(
                item.get(
                    "progress_velocity_ratio",
                    item.get("progress_rate", item.get("progress")),
                )
            ),
            "delta_progress": _json_safe(delta_progress),
            "risk_rate": _json_safe(item.get("risk_rate", item.get("risk_probability"))),
            "interaction_failure": _json_safe(interaction_failure),
            "task_state_disruption": _json_safe(task_state_disruption),
            "hazard_probabilities": _json_safe(hazard_values) if has_v23_values else None,
            "terminal": _json_safe(
                item.get(
                    "terminal",
                    item.get(
                        "abort_episode",
                        item.get("replan_reason") == "current_terminal_risk",
                    ),
                )
            ),
            "replan": _json_safe(item.get("replan", item.get("unsafe"))),
            "replan_reason": _json_safe(item.get("replan_reason")),
            "thresholds": _json_safe(thresholds) if thresholds else None,
            "threshold": _json_safe(item.get("threshold")),
            "history_len": _json_safe(item.get("history_len")),
            "safe_detector_threshold": _json_safe(
                item.get(
                    "safe_detector_threshold",
                    item.get("threshold", detector_history.get("threshold")),
                )
            ),
            "dtw_match_pred_idx": _json_safe(
                item.get("dtw_match_pred_idx", item.get("aligned_prediction_index"))
            ),
            "normal_probability": _json_safe(item.get("normal_probability")),
            "failure_probability": _json_safe(
                item.get("failure_probability", item.get("score"))
            ),
            "class_probabilities": _json_safe(class_probabilities),
            "global_update": _json_safe(item.get("global_update", item.get("total_updates"))),
            "mismatch": _json_safe(item.get("replan", item.get("unsafe"))),
            "model_version": (
                "v23" if has_v23_values
                else "v20" if interaction_failure is not None else None
            ),
            "frame": _json_safe(frame),
            "frame_level": True,
        }

    @staticmethod
    def _detector_history_for_frame(
        detector_history: dict[str, Any] | None,
        frame_idx: int,
    ) -> dict[str, Any] | None:
        if not isinstance(detector_history, dict):
            return None
        frames = detector_history.get("frames")
        if isinstance(frames, list):
            for item in frames:
                if not isinstance(item, dict):
                    continue
                try:
                    item_frame = int(item.get("frame"))
                except (TypeError, ValueError):
                    continue
                if item_frame == frame_idx:
                    return RolloutStore._detector_frame_payload(
                        item, detector_history, item_frame
                    )
            # Older buffers used frame=1 for the first detector observation,
            # while image references start at frame=0. Match by order before
            # falling back to the final chunk summary.
            candidates = [item for item in frames if isinstance(item, dict)]
            if 0 <= int(frame_idx) < len(candidates):
                item = candidates[int(frame_idx)]
                return RolloutStore._detector_frame_payload(
                    item,
                    detector_history,
                    item.get("frame", frame_idx),
                )
        # Backward compatibility for old pickle files that only contain the
        # final chunk-level detector result.
        return detector_history

    @staticmethod
    def _compare_history_by_frame(history: Any) -> dict[int, dict[str, Any]]:
        if not isinstance(history, list):
            return {}
        by_frame: dict[int, dict[str, Any]] = {}
        for order, item in enumerate(history):
            if not isinstance(item, dict):
                continue
            pred_index = item.get("pred_index", item.get("step", order))
            try:
                frame_idx = int(pred_index)
            except (TypeError, ValueError):
                continue
            by_frame[frame_idx] = item
        return by_frame

    @staticmethod
    def _metric_value(metrics: dict[str, Any], name: str) -> Any:
        value = metrics.get(name)
        if value is None:
            return None
        if isinstance(value, (np.floating, float)) and not np.isfinite(value):
            return None
        return _json_safe(value)

    @staticmethod
    def _comparator_payload(dino_item: Any, flow_item: Any) -> dict[str, Any] | None:
        dino_metrics = dino_item.get("metrics") if isinstance(dino_item, dict) else None
        flow_metrics = flow_item.get("metrics") if isinstance(flow_item, dict) else None
        payload: dict[str, Any] = {}

        if isinstance(dino_metrics, dict):
            payload["dino"] = {
                "match_ok": _json_safe(dino_item.get("match_ok")),
                "consistent_prob": RolloutStore._metric_value(
                    dino_metrics,
                    "dino_consistent_prob",
                ),
            }

        if isinstance(flow_metrics, dict):
            payload["flow"] = {
                "match_ok": _json_safe(flow_item.get("match_ok")),
                "angle_wasserstein": RolloutStore._metric_value(
                    flow_metrics,
                    "angle_wasserstein",
                ),
                "pca_mode1_cos": RolloutStore._metric_value(
                    flow_metrics,
                    "pca_mode1_cos",
                ),
                "pca_mode2_cos": RolloutStore._metric_value(
                    flow_metrics,
                    "pca_mode2_cos",
                ),
            }

        return payload or None

    def image(
        self,
        episode_id: int | str,
        chunk_order: int,
        source: str,
        frame_idx: int,
        max_width: int,
    ) -> bytes:
        if source not in {
            "policy_video", "policy_observations", "idm_observations",
            "recovery_observations",
        }:
            raise ValueError(
                "source must be policy_video, policy_observations, "
                "idm_observations, or recovery_observations"
            )
        dataset = self.get_dataset()
        key = _episode_key(episode_id)
        chunks = dataset["episodes"].get(key)
        if chunks is None:
            raise KeyError(f"episode not found: {episode_id}")
        if chunk_order < 0 or chunk_order >= len(chunks):
            raise IndexError(f"chunk_order out of range: {chunk_order}")
        observations = chunks[chunk_order].get(source)
        if not isinstance(observations, list) or frame_idx < 0 or frame_idx >= len(observations):
            raise IndexError(f"frame out of range: {frame_idx}")
        frame = _extract_head_frame(observations[frame_idx])
        if frame is None:
            raise KeyError("head camera frame not found")
        return _frame_to_jpeg_bytes(frame, max_width=max_width)


def _parse_one(query: dict[str, list[str]], name: str, default: str | None = None) -> str | None:
    values = query.get(name)
    if not values:
        return default
    return values[0]


def make_handler(store: RolloutStore):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            try:
                if parsed.path == "/api/stats":
                    self._send_json(store.stats())
                elif parsed.path == "/api/episode":
                    episode = _parse_one(query, "episode")
                    if episode is None:
                        raise ValueError("missing episode")
                    self._send_json(store.episode(episode))
                elif parsed.path == "/api/image":
                    episode = _parse_one(query, "episode")
                    if episode is None:
                        raise ValueError("missing episode")
                    chunk_order = int(str(_parse_one(query, "chunk_order", "0")))
                    frame = int(str(_parse_one(query, "frame", "0")))
                    source = str(_parse_one(query, "source", "policy_video"))
                    max_width = int(str(_parse_one(query, "max_width", "240")))
                    self._send_bytes(
                        store.image(episode, chunk_order, source, frame, max_width),
                        "image/jpeg",
                    )
                elif parsed.path in {"/", "/health"}:
                    self._send_json({"ok": True, "data_type": "jev_recovery", "data_path": str(store.data_path)})
                else:
                    self._send_error(HTTPStatus.NOT_FOUND, f"unknown path: {parsed.path}")
            except Exception as exc:
                status = HTTPStatus.NOT_FOUND if isinstance(exc, (FileNotFoundError, KeyError, IndexError)) else HTTPStatus.BAD_REQUEST
                self._send_error(status, str(exc))

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"{self.address_string()} - {fmt % args}")

        def _send_json(self, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8")

        def _send_error(self, status: HTTPStatus, message: str) -> None:
            self.send_response(status)
            body = json.dumps({"error": message}, ensure_ascii=False).encode("utf-8")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, body: bytes, content_type: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve RoboTwin JEV-recovery rollout visualization APIs.")
    parser.add_argument(
        "--data-path",
        default=DEFAULT_DATA_PATH,
        help="JEV-recovery policy_replay_latest.pkl buffer produced by eval_policy_rollout_safe_jev_replan_recovery.py.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8777)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    store = RolloutStore(Path(args.data_path).expanduser().resolve())
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    print(f"Rollout API server listening on http://{args.host}:{args.port}")
    print(f"Data directory: {store.data_path}")
    server.serve_forever()


if __name__ == "__main__":
    main()
