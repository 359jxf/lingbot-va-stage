#!/usr/bin/env python3
"""Clean RoboTwin rollout replay data and annotate valid chunks."""

import argparse
import pickle
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_DATASET_PATH = Path(
    "/home/jiaxin/src/RoboTwin/results/eval_policy_rollout/online-train-dino-buffers/idm_replay_latest.pkl"
)
DEFAULT_THRESHOLD = 0.01


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def _dump_pickle(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)


def _as_variance_vector(executed_action: Any, fallback: Any = None) -> list[float]:
    if fallback is not None:
        fallback_arr = np.asarray(fallback)
        if fallback_arr.ndim == 1:
            return [float(value) for value in fallback_arr.tolist()]

    if executed_action is None:
        return []

    action = np.asarray(executed_action)
    if action.ndim != 3 or action.shape[0] == 0:
        return []

    variance = np.var(action, axis=(1, 2))
    return [float(value) for value in variance.tolist()]


def _train_valid_from_chunk(chunk: dict[str, Any], threshold: float) -> bool:
    variance = _as_variance_vector(
        chunk.get("executed_action"),
        fallback=chunk.get("executed_action_variance"),
    )
    if not variance:
        return False
    return bool(np.any(np.asarray(variance, dtype=np.float32) > float(threshold)))


def _clean_chunk(chunk: Any, threshold: float) -> Any:
    if not isinstance(chunk, dict):
        return chunk

    cleaned = dict(chunk)
    cleaned["train_valid"] = _train_valid_from_chunk(cleaned, threshold)
    return cleaned


def _rewrite_sample_file(src_path: Path, dst_path: Path, threshold: float) -> tuple[int, int]:
    payload = _load_pickle(src_path)
    chunks_seen = 0
    chunks_valid = 0

    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        samples = payload["samples"]
        cleaned_samples = []
        for sample in samples:
            cleaned_sample = _clean_chunk(sample, threshold)
            if isinstance(cleaned_sample, dict):
                chunks_seen += 1
                if cleaned_sample.get("train_valid"):
                    chunks_valid += 1
            cleaned_samples.append(cleaned_sample)
        payload = dict(payload)
        payload["samples"] = cleaned_samples
    elif isinstance(payload, list):
        cleaned_samples = []
        for sample in payload:
            cleaned_sample = _clean_chunk(sample, threshold)
            if isinstance(cleaned_sample, dict):
                chunks_seen += 1
                if cleaned_sample.get("train_valid"):
                    chunks_valid += 1
            cleaned_samples.append(cleaned_sample)
        payload = cleaned_samples
    elif isinstance(payload, dict):
        payload = _clean_chunk(payload, threshold)
        if isinstance(payload, dict):
            chunks_seen = 1
            chunks_valid = int(bool(payload.get("train_valid")))

    _dump_pickle(payload, dst_path)
    return chunks_seen, chunks_valid


def _clean_dataset(dataset_path: Path, out_dir: Path, threshold: float) -> dict[str, Any]:
    payload = _load_pickle(dataset_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(payload, dict) and isinstance(payload.get("sample_files"), list):
        cleaned_sample_files: list[str] = []
        total_chunks = 0
        total_valid = 0
        base_dir = dataset_path.parent

        for sample_file in payload["sample_files"]:
            src_rel = Path(sample_file)
            src_path = src_rel if src_rel.is_absolute() else base_dir / src_rel
            if not src_path.exists():
                continue

            dst_rel = Path(src_rel.name if src_rel.is_absolute() else sample_file)
            dst_path = out_dir / dst_rel
            dst_path.parent.mkdir(parents=True, exist_ok=True)

            chunks_seen, chunks_valid = _rewrite_sample_file(src_path, dst_path, threshold)
            total_chunks += chunks_seen
            total_valid += chunks_valid
            cleaned_sample_files.append(dst_rel.as_posix())

        cleaned_payload = dict(payload)
        cleaned_payload["sample_files"] = cleaned_sample_files
        cleaned_latest = out_dir / dataset_path.name
        _dump_pickle(cleaned_payload, cleaned_latest)
        return {
            "output_path": str(cleaned_latest),
            "sample_file_count": len(cleaned_sample_files),
            "chunk_count": total_chunks,
            "valid_chunk_count": total_valid,
        }

    cleaned_payload = payload
    total_chunks = 0
    total_valid = 0

    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        cleaned_samples = []
        for sample in payload["samples"]:
            cleaned_sample = _clean_chunk(sample, threshold)
            if isinstance(cleaned_sample, dict):
                total_chunks += 1
                if cleaned_sample.get("train_valid"):
                    total_valid += 1
            cleaned_samples.append(cleaned_sample)
        cleaned_payload = dict(payload)
        cleaned_payload["samples"] = cleaned_samples
    elif isinstance(payload, list):
        cleaned_samples = []
        for sample in payload:
            cleaned_sample = _clean_chunk(sample, threshold)
            if isinstance(cleaned_sample, dict):
                total_chunks += 1
                if cleaned_sample.get("train_valid"):
                    total_valid += 1
            cleaned_samples.append(cleaned_sample)
        cleaned_payload = cleaned_samples
    else:
        cleaned_payload = _clean_chunk(payload, threshold)
        if isinstance(cleaned_payload, dict):
            total_chunks = 1
            total_valid = int(bool(cleaned_payload.get("train_valid")))

    output_path = out_dir / dataset_path.name
    _dump_pickle(cleaned_payload, output_path)
    return {
        "output_path": str(output_path),
        "sample_file_count": 1,
        "chunk_count": total_chunks,
        "valid_chunk_count": total_valid,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Add train_valid flags to RoboTwin rollout chunks.")
    parser.add_argument(
        "--pkl",
        type=str,
        default=str(DEFAULT_DATASET_PATH),
        help="Input rollout dataset pkl, usually idm_replay_latest.pkl.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for cleaned dataset copies.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Variance threshold for train_valid; any dimension above this marks the chunk valid.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.pkl).expanduser().resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"dataset not found: {dataset_path}")

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else dataset_path.parent / f"{dataset_path.stem}_cleaned"
    result = _clean_dataset(dataset_path, out_dir, float(args.threshold))
    print(f"Cleaned dataset written to: {result['output_path']}")
    print(
        f"Chunks: {result['valid_chunk_count']}/{result['chunk_count']} valid "
        f"(threshold={float(args.threshold):.4f})"
    )


if __name__ == "__main__":
    main()
