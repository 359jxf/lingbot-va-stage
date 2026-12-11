#!/usr/bin/env python3
"""Convert a LeRobot v2.1 dataset into policy replay buffer files."""

import argparse
import json
import pickle
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pandas as pd


DEFAULT_SOURCE_ROOT = (
    "/home/jiaxin/.cache/huggingface/lerobot/lingbot/robotwin_clean/"
    "adjust_bottle-demo_clean_collect_200-50"
)
DEFAULT_OUTPUT_DIR = (
    "/home/jiaxin/src/RoboTwin/results/eval_policy_rollout/"
    "demo_online_policy_buffers"
)
CAMERA_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
FIRST_CHUNK_ACTIONS = 48
NEXT_CHUNK_ACTIONS = 64
OBS_ACTION_STRIDE = 4
ACTION_TENSOR_WIDTH = 16


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _episode_chunk(episode_index: int, chunks_size: int) -> int:
    return int(episode_index) // int(chunks_size)


def _video_path(root: Path, chunks_size: int, episode_index: int, camera_key: str) -> Path:
    return (
        root
        / "videos"
        / f"chunk-{_episode_chunk(episode_index, chunks_size):03d}"
        / camera_key
        / f"episode_{episode_index:06d}.mp4"
    )


def _data_path(root: Path, chunks_size: int, episode_index: int) -> Path:
    return (
        root
        / "data"
        / f"chunk-{_episode_chunk(episode_index, chunks_size):03d}"
        / f"episode_{episode_index:06d}.parquet"
    )


def _load_video_frames(path: Path) -> list[np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"missing video: {path}")
    frames = []
    for frame in iio.imiter(path):
        frame = np.asarray(frame)
        if frame.ndim != 3 or frame.shape[-1] < 3:
            raise ValueError(f"expected RGB video frame [H, W, 3], got {frame.shape} in {path}")
        frames.append(np.ascontiguousarray(frame[..., :3].astype(np.uint8)))
    if not frames:
        raise ValueError(f"video contains no readable frames: {path}")
    return frames


def _load_episode_videos(root: Path, chunks_size: int, episode_index: int) -> dict[str, list[np.ndarray]]:
    return {
        camera_key: _load_video_frames(_video_path(root, chunks_size, episode_index, camera_key))
        for camera_key in CAMERA_KEYS
    }


def _load_episode_actions(root: Path, chunks_size: int, episode_index: int) -> np.ndarray:
    data_path = _data_path(root, chunks_size, episode_index)
    if not data_path.exists():
        raise FileNotFoundError(f"missing parquet data: {data_path}")
    df = pd.read_parquet(data_path, columns=["action"])
    actions = np.stack(df["action"].to_numpy()).astype(np.float32)
    if actions.ndim != 2:
        actions = actions.reshape(actions.shape[0], -1)
    return actions


def _pad_indices(indices: list[int], last_index: int, target_len: int) -> list[int]:
    indices = [min(max(0, int(idx)), last_index) for idx in indices]
    if not indices:
        indices = [last_index]
    while len(indices) < target_len:
        indices.append(indices[-1])
    return indices[:target_len]


def _pad_actions(actions: np.ndarray, start: int, size: int) -> np.ndarray:
    end = min(start + size, len(actions))
    chunk = actions[start:end]
    if len(chunk) == 0:
        chunk = actions[-1:]
    if len(chunk) < size:
        pad = np.repeat(chunk[-1:], size - len(chunk), axis=0)
        chunk = np.concatenate([chunk, pad], axis=0)
    return np.ascontiguousarray(chunk[:size].astype(np.float32))


def _action_steps_to_tensor(action_steps: np.ndarray, action_tensor_width: int) -> np.ndarray:
    action_steps = np.asarray(action_steps, dtype=np.float32)
    steps, action_dim = action_steps.shape
    if steps % action_tensor_width != 0:
        raise ValueError(
            f"action step count {steps} is not divisible by action tensor width {action_tensor_width}"
        )
    action_chunks = steps // action_tensor_width
    return np.ascontiguousarray(action_steps.T.reshape(action_dim, action_chunks, action_tensor_width))


def _build_observations(
    episode_videos: dict[str, list[np.ndarray]],
    frame_indices: list[int],
    prompt: str,
) -> list[dict]:
    observations = []
    for frame_idx in frame_indices:
        observations.append(
            {
                "observation.images.cam_high": episode_videos["observation.images.cam_high"][frame_idx],
                "observation.images.cam_left_wrist": episode_videos["observation.images.cam_left_wrist"][frame_idx],
                "observation.images.cam_right_wrist": episode_videos["observation.images.cam_right_wrist"][frame_idx],
                "observation.state": None,
                "task": prompt,
            }
        )
    return observations


def _episode_chunk_ranges(action_count: int) -> list[tuple[int, int]]:
    if action_count <= 0:
        return []
    ranges = [(0, FIRST_CHUNK_ACTIONS)]
    start = FIRST_CHUNK_ACTIONS
    while start < action_count:
        ranges.append((start, NEXT_CHUNK_ACTIONS))
        start += NEXT_CHUNK_ACTIONS
    return ranges


def _build_episode_samples(
    root: Path,
    chunks_size: int,
    episode: dict,
    sample_start_id: int,
    task_name: str,
    obs_action_stride: int,
    action_tensor_width: int,
) -> list[dict]:
    episode_index = int(episode["episode_index"])
    prompt = ""
    if episode.get("action_config"):
        prompt = str(episode["action_config"][0].get("action_text") or "")
    if not prompt and episode.get("tasks"):
        prompt = str(episode["tasks"][0])

    actions = _load_episode_actions(root, chunks_size, episode_index)
    videos = _load_episode_videos(root, chunks_size, episode_index)
    video_lengths = {key: len(value) for key, value in videos.items()}
    min_video_len = min(video_lengths.values())
    if min_video_len != len(actions):
        raise ValueError(
            f"episode {episode_index} length mismatch: actions={len(actions)}, videos={video_lengths}"
        )

    samples = []
    ranges = _episode_chunk_ranges(len(actions))
    for chunk_idx, (action_start, action_size) in enumerate(ranges):
        frame_count = action_size // obs_action_stride
        raw_frame_indices = list(
            range(action_start, action_start + action_size, obs_action_stride)
        )
        frame_indices = _pad_indices(raw_frame_indices, min_video_len - 1, frame_count)
        action_steps = _pad_actions(actions, action_start, action_size)
        observations = _build_observations(videos, frame_indices, prompt)
        sample_id = f"policy_{sample_start_id + len(samples):012d}"
        is_last_chunk = chunk_idx == len(ranges) - 1

        samples.append(
            {
                "task": task_name,
                "prompt": prompt,
                "seed": episode_index,
                "episode": episode_index,
                "chunk": chunk_idx,
                "policy_action": None,
                "policy_video": None,
                "policy_observations": observations,
                "policy_executed_steps": action_steps,
                "idm_action": None,
                "idm_observations": None,
                "idm_executed_steps": None,
                "executed_action": _action_steps_to_tensor(action_steps, action_tensor_width),
                "real_video": observations,
                "policy_mismatch": False,
                "idm_mismatch": False,
                "env_success": bool(is_last_chunk),
                "sample_id": sample_id,
            }
        )
    return samples


def _write_update_file(output_dir: Path, update_idx: int, samples: list[dict]) -> str:
    filename = f"policy_buffer_update_{update_idx:06d}.pkl"
    payload = {
        "version": 3,
        "name": "policy",
        "samples": samples,
    }
    with (output_dir / filename).open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return filename


def _prepare_output_dir(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists():
        existing = list(output_dir.glob("policy_buffer_update_*.pkl"))
        existing += list(output_dir.glob("policy_replay_latest.pkl"))
        if existing:
            if not overwrite:
                raise FileExistsError(
                    f"{output_dir} already contains policy replay files; pass --overwrite to replace them"
                )
            for path in existing:
                path.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)


def convert_dataset(
    source_root: Path,
    output_dir: Path,
    samples_per_file: int,
    overwrite: bool,
    max_episodes: int | None,
    obs_action_stride: int,
    action_tensor_width: int,
) -> dict:
    info = json.loads((source_root / "meta" / "info.json").read_text(encoding="utf-8"))
    chunks_size = int(info.get("chunks_size", 1000))
    episodes = _load_jsonl(source_root / "meta" / "episodes.jsonl")
    episodes = sorted(episodes, key=lambda item: int(item["episode_index"]))
    if max_episodes is not None:
        episodes = episodes[: int(max_episodes)]

    _prepare_output_dir(output_dir, overwrite=overwrite)
    task_name = source_root.name.split("-demo", 1)[0]

    active_sample_ids = []
    sample_files = []
    pending_samples = []
    total_samples = 0
    update_idx = 0

    for ep_i, episode in enumerate(episodes):
        episode_samples = _build_episode_samples(
            source_root,
            chunks_size,
            episode,
            total_samples,
            task_name,
            obs_action_stride,
            action_tensor_width,
        )
        total_samples += len(episode_samples)
        active_sample_ids.extend(sample["sample_id"] for sample in episode_samples)
        pending_samples.extend(episode_samples)

        while len(pending_samples) >= samples_per_file:
            to_write = pending_samples[:samples_per_file]
            pending_samples = pending_samples[samples_per_file:]
            sample_files.append(_write_update_file(output_dir, update_idx, to_write))
            update_idx += 1

        print(
            f"episode {episode['episode_index']:>4}: "
            f"{len(episode_samples)} chunks, total_samples={total_samples}"
        )

    if pending_samples:
        sample_files.append(_write_update_file(output_dir, update_idx, pending_samples))

    latest_payload = {
        "version": 3,
        "name": "policy",
        "capacity": int(total_samples),
        "active_sample_ids": active_sample_ids,
        "total_samples_added": int(total_samples),
        "sample_files": sample_files,
    }
    latest_path = output_dir / "policy_replay_latest.pkl"
    with latest_path.open("wb") as f:
        pickle.dump(latest_payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    return {
        "episodes": len(episodes),
        "samples": total_samples,
        "sample_files": len(sample_files),
        "latest_path": str(latest_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert adjust_bottle LeRobot data to policy_replay_latest.pkl compatible buffers."
    )
    parser.add_argument("--source-root", default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--samples-per-file", type=int, default=16)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--action-stride-per-frame",
        type=int,
        default=OBS_ACTION_STRIDE,
        help="Save one observation frame per N actions.",
    )
    parser.add_argument(
        "--action-tensor-width",
        type=int,
        default=ACTION_TENSOR_WIDTH,
        help="Last dimension for executed_action tensors in replay samples.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = convert_dataset(
        source_root=Path(args.source_root).expanduser().resolve(),
        output_dir=Path(args.output_dir).expanduser().resolve(),
        samples_per_file=max(1, int(args.samples_per_file)),
        overwrite=bool(args.overwrite),
        max_episodes=args.max_episodes,
        obs_action_stride=max(1, int(args.action_stride_per_frame)),
        action_tensor_width=max(1, int(args.action_tensor_width)),
    )
    print("conversion complete")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
