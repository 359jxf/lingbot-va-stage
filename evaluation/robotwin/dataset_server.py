#!/usr/bin/env python3
"""HTTP API for visualizing RoboTwin IDM rollout trajectories."""

import argparse
import io
import json
import importlib.util
import pickle
import sys
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

import numpy as np


DEFAULT_DATA_PATH = "/home/jiaxin/src/RoboTwin/results/eval_policy_rollout/idm_replay_cleaned_test/idm_replay_latest.pkl"
HEAD_CAMERA_KEY = "observation.images.cam_high"

lingbot_root = Path("/home/jiaxin/src/lingbot-va")
if str(lingbot_root) not in sys.path:
    sys.path.insert(0, str(lingbot_root))
wan_va_root = lingbot_root / "wan_va"
if str(wan_va_root) not in sys.path:
    sys.path.insert(0, str(wan_va_root))

_online_dataset_path = lingbot_root / "wan_va" / "dataset" / "online_pkl_dataset.py"
_online_dataset_spec = importlib.util.spec_from_file_location(
    "online_pkl_dataset_for_dataset_server",
    _online_dataset_path,
)
if _online_dataset_spec is None or _online_dataset_spec.loader is None:
    raise ImportError(f"failed to load dataset module from {_online_dataset_path}")
_online_dataset_module = importlib.util.module_from_spec(_online_dataset_spec)
_online_dataset_spec.loader.exec_module(_online_dataset_module)
OnlineIdmPklDataset = _online_dataset_module.OnlineIdmPklDataset
from configs import VA_CONFIGS


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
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


def _normalize_source(source: Any) -> str:
    if source == "full_real_rollout_legacy_rgb":
        return "full_real_rollout_legacy"
    if source is None:
        return "unknown"
    return str(source)


def _summarize_value(value: Any, max_items: int = 4, max_chars: int = 180) -> str:
    if value is None:
        return "None"
    if isinstance(value, (np.bool_, bool, np.integer, int, np.floating, float)):
        return str(_json_safe(value))
    if isinstance(value, str):
        text = value.replace("\n", " ")
        return text if len(text) <= max_chars else text[: max_chars - 3] + "..."
    if hasattr(value, "detach") and callable(getattr(value, "detach", None)):
        try:
            value = value.detach().cpu().numpy()
        except Exception:
            value = str(value)
    if isinstance(value, np.ndarray):
        arr = np.asarray(value)
        preview = np.array2string(
            arr.reshape(-1)[:max_items],
            precision=4,
            separator=", ",
            threshold=max_items,
        )
        text = f"ndarray(shape={tuple(arr.shape)}, dtype={arr.dtype}, preview={preview})"
        return text if len(text) <= max_chars else text[: max_chars - 3] + "..."
    if isinstance(value, (list, tuple)):
        if not value:
            return f"{type(value).__name__}(len=0)"
        first = _summarize_value(value[0], max_items=max_items, max_chars=max_chars // 2)
        text = f"{type(value).__name__}(len={len(value)}, first={first})"
        return text if len(text) <= max_chars else text[: max_chars - 3] + "..."
    if isinstance(value, dict):
        keys = list(value.keys())
        if not keys:
            return "dict(keys=[])"
        key_preview = ", ".join(str(key) for key in keys[:max_items])
        suffix = "" if len(keys) <= max_items else ", ..."
        text = f"dict(keys=[{key_preview}{suffix}])"
        return text if len(text) <= max_chars else text[: max_chars - 3] + "..."
    text = str(value).replace("\n", " ")
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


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


def _as_frame_sequence(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if hasattr(value, "detach") and callable(getattr(value, "detach", None)):
        try:
            value = value.detach().cpu().numpy()
        except Exception:
            return [value]
    arr = np.asarray(value)
    if arr.ndim >= 4:
        return [arr[i] for i in range(arr.shape[0])]
    return [value]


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
    def __init__(self, data_path: Path, config):
        self.data_path = data_path
        self.config = VA_CONFIGS[config]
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
        dataset = OnlineIdmPklDataset(self.data_path, config=self.config)
        samples = list(dataset.samples)
        source_counts = Counter(_normalize_source(sample.get("source")) for sample in samples)
        page_size = 5
        page_count = int(np.ceil(len(samples) / float(page_size))) if samples else 0

        return {
            "data_path": str(self.data_path),
            "files": [str(path) for path in files],
            "samples": samples,
            "sample_count": len(samples),
            "source_counts": {
                "policy_video_to_policy_executed_steps": int(source_counts.get("policy_video_to_policy_executed_steps", 0)),
                "idm_recovery_success": int(source_counts.get("idm_recovery_success", 0)),
                "full_real_rollout_legacy": int(source_counts.get("full_real_rollout_legacy", 0)),
            },
            "page_size": page_size,
            "page_count": page_count,
        }

    def stats(self) -> dict[str, Any]:
        dataset = self.get_dataset()
        return {
            "data_type": "online_idm_dataset",
            "data_path": dataset["data_path"],
            "file_count": len(dataset["files"]),
            "samples_total": int(dataset["sample_count"]),
            "page_size": int(dataset["page_size"]),
            "page_count": int(dataset["page_count"]),
            "source_counts": dataset["source_counts"],
        }

    def page(self, page_index: int, page_size: int = 5, source: str | None = None) -> dict[str, Any]:
        dataset = self.get_dataset()
        samples = dataset["samples"]
        source = _normalize_source(source) if source else ""
        indexed_samples = [
            (idx, sample)
            for idx, sample in enumerate(samples)
            if not source or _normalize_source(sample.get("source")) == source
        ]
        page_size = max(1, int(page_size))
        page_count = int(np.ceil(len(indexed_samples) / float(page_size))) if indexed_samples else 0
        page_index = int(page_index)
        if page_index < 0 or (page_count and page_index >= page_count):
            raise IndexError(f"page out of range: {page_index}")
        start = page_index * page_size
        end = min(start + page_size, len(indexed_samples))
        return {
            "data_type": "online_idm_dataset",
            "page": page_index,
            "page_size": page_size,
            "page_count": page_count,
            "samples_total": len(indexed_samples),
            "samples_all_total": len(samples),
            "source": source,
            "sample_start": start,
            "sample_end": end,
            "samples": [
                self._sample_payload(sample_index, sample)
                for sample_index, sample in indexed_samples[start:end]
            ],
        }

    def _sample_payload(self, sample_index: int, sample: dict[str, Any]) -> dict[str, Any]:
        return {
            "index": int(sample_index),
            "sample_id": _json_safe(sample.get("sample_id")),
            "source": _normalize_source(sample.get("source")),
            "pad": self._pad_payload(sample.get("pad")),
            "target_obs_frames": self._target_obs_frame_refs(sample_index, sample.get("target_obs")),
            "target_action": _summarize_value(sample.get("target_action_processed")),
        }

    @staticmethod
    def _pad_payload(pad: Any) -> dict[str, int]:
        if not isinstance(pad, dict):
            return {}
        payload = {}
        for key in (
            "target_obs_valid_frames",
            "target_obs_total_frames",
            "target_action_valid_steps",
            "target_action_total_steps",
            "target_action_frame_chunk_size",
            "target_action_per_frame",
        ):
            if key in pad:
                payload[key] = int(pad[key])
        return payload

    @staticmethod
    def _target_obs_frame_refs(sample_index: int, target_obs: Any) -> list[dict[str, Any]]:
        refs = []
        for frame_idx, observation in enumerate(_as_frame_sequence(target_obs)):
            if _extract_head_frame(observation) is None:
                continue
            refs.append({
                "frame": frame_idx,
                "url": f"/api/image?sample={sample_index}&frame={frame_idx}",
            })
        return refs

    def _chunk_payload(
        self,
        episode_id: int | str,
        chunk_order: int,
        chunk: dict[str, Any],
    ) -> dict[str, Any]:
        executed_action_variance = self._executed_action_variance(chunk.get("executed_action"))
        train_valid = self._train_valid(chunk, executed_action_variance)
        return {
            "chunk": _json_safe(chunk.get("chunk", chunk_order)),
            "chunk_order": chunk_order,
            "sample_id": _json_safe(chunk.get("sample_id")),
            "policy_mismatch": _json_safe(chunk.get("policy_mismatch")),
            "idm_mismatch": _json_safe(chunk.get("idm_mismatch")),
            "env_success": _json_safe(chunk.get("env_success")),
            "executed_action_variance": executed_action_variance,
            "train_valid": train_valid,
            "policy_video": self._frame_refs(episode_id, chunk_order, "policy_video", chunk.get("policy_video")),
            "policy_observations": self._frame_refs(
                episode_id,
                chunk_order,
                "policy_observations",
                chunk.get("policy_observations"),
            ),
            "idm_observations": self._frame_refs(
                episode_id,
                chunk_order,
                "idm_observations",
                chunk.get("idm_observations"),
            ),
        }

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
    ) -> list[dict[str, Any]]:
        if not isinstance(observations, list):
            return []
        refs = []
        encoded_episode = quote(str(episode_id), safe="")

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
            })
        return refs

    def image(self, sample_index: int, frame_idx: int, max_width: int) -> bytes:
        dataset = self.get_dataset()
        samples = dataset["samples"]
        if sample_index < 0 or sample_index >= len(samples):
            raise IndexError(f"sample out of range: {sample_index}")
        observations = _as_frame_sequence(samples[sample_index].get("target_obs"))
        if frame_idx < 0 or frame_idx >= len(observations):
            raise IndexError(f"frame out of range: {frame_idx}")
        frame = _extract_head_frame(observations[frame_idx])
        if frame is None:
            raise KeyError("target_obs cam_high frame not found")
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
                elif parsed.path == "/api/page":
                    page = int(str(_parse_one(query, "page", "0")))
                    page_size = int(str(_parse_one(query, "page_size", "5")))
                    source = str(_parse_one(query, "source", "") or "")
                    self._send_json(store.page(page, page_size=page_size, source=source))
                elif parsed.path == "/api/episode":
                    page = int(str(_parse_one(query, "episode", "0")))
                    page_size = int(str(_parse_one(query, "page_size", "5")))
                    source = str(_parse_one(query, "source", "") or "")
                    self._send_json(store.page(page, page_size=page_size, source=source))
                elif parsed.path == "/api/image":
                    sample = int(str(_parse_one(query, "sample", "0")))
                    frame = int(str(_parse_one(query, "frame", "0")))
                    max_width = int(str(_parse_one(query, "max_width", "240")))
                    self._send_bytes(
                        store.image(sample, frame, max_width),
                        "image/jpeg",
                    )
                elif parsed.path in {"/", "/health"}:
                    self._send_json({"ok": True, "data_type": "idm", "data_path": str(store.data_path)})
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
    parser = argparse.ArgumentParser(description="Serve RoboTwin IDM rollout visualization APIs.")
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH, help="Directory containing idm_buffer_update_*.pkl files.")
    parser.add_argument("--config", default="robotwin_train", help="Config file for the dataset.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8775)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    store = RolloutStore(Path(args.data_path).expanduser().resolve(), args.config)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    print(f"Rollout API server listening on http://{args.host}:{args.port}")
    print(f"Data directory: {store.data_path}")
    server.serve_forever()


if __name__ == "__main__":
    main()
