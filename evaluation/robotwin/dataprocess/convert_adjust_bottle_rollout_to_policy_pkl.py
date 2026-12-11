import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np


FIRST_CHUNK_ACTIONS = 48
FIRST_CHUNK_FRAMES = 12
REGULAR_CHUNK_ACTIONS = 64
REGULAR_CHUNK_FRAMES = 16
ACTION_DIM = 16
ACTION_PER_FRAME = 4
ROLLOUT_WIDTH = 16
CAMERA_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert adjust_bottle_rollout folders into a policy-buffer-style pkl."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/home/jiaxin/src/lingbot-va/visualization/adjust_bottle_rollout"),
        help="Root directory containing one trajectory folder per prompt.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/jiaxin/src/lingbot-va/visualization/adjust_bottle_rollout/policy_buffer_update.pkl"),
        help="Output pkl path.",
    )
    return parser.parse_args()


def load_actions(path: Path) -> np.ndarray:
    actions = np.loadtxt(path, dtype=np.float32)
    if actions.ndim == 1:
        actions = actions.reshape(1, -1)
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM:
        raise ValueError(f"{path} must have shape [T, {ACTION_DIM}], got {actions.shape}")
    return actions


def load_video_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(np.ascontiguousarray(frame))
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"No frames decoded from {path}")
    return frames


def split_tshape_frame(frame: np.ndarray) -> dict:
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected video frame with shape [H, W, 3], got {frame.shape}")
    height, width, _ = frame.shape
    if width % 3 != 0:
        raise ValueError(f"Expected horizontally concatenated triple-view frame width divisible by 3, got {width}")
    view_width = width // 3
    cam_high = np.ascontiguousarray(frame[:, 0:view_width, :])
    cam_left = np.ascontiguousarray(frame[:, view_width:2 * view_width, :])
    cam_right = np.ascontiguousarray(frame[:, 2 * view_width:3 * view_width, :])
    return {
        CAMERA_KEYS[0]: cam_high,
        CAMERA_KEYS[1]: cam_left,
        CAMERA_KEYS[2]: cam_right,
    }


def split_chunk_ranges(num_actions: int, num_frames: int) -> list[tuple[int, int, int, int]]:
    if num_actions != num_frames * ACTION_PER_FRAME:
        raise ValueError(
            f"Expected num_actions == num_frames * {ACTION_PER_FRAME}, got {num_actions} actions and {num_frames} frames"
        )

    ranges = []
    action_start = 0
    frame_start = 0
    chunk_idx = 0
    while action_start < num_actions:
        if chunk_idx == 0:
            chunk_actions = FIRST_CHUNK_ACTIONS
            chunk_frames = FIRST_CHUNK_FRAMES
        else:
            remaining_actions = num_actions - action_start
            remaining_frames = num_frames - frame_start
            if remaining_actions == FIRST_CHUNK_ACTIONS and remaining_frames == FIRST_CHUNK_FRAMES:
                chunk_actions = FIRST_CHUNK_ACTIONS
                chunk_frames = FIRST_CHUNK_FRAMES
            else:
                chunk_actions = REGULAR_CHUNK_ACTIONS
                chunk_frames = REGULAR_CHUNK_FRAMES

        if action_start + chunk_actions > num_actions or frame_start + chunk_frames > num_frames:
            raise ValueError(
                "Trajectory length does not align with the expected chunk pattern: "
                f"remaining actions={num_actions - action_start}, remaining frames={num_frames - frame_start}, "
                f"expected next chunk={chunk_actions} actions/{chunk_frames} frames"
            )

        ranges.append((action_start, action_start + chunk_actions, frame_start, frame_start + chunk_frames))
        action_start += chunk_actions
        frame_start += chunk_frames
        chunk_idx += 1

    return ranges


def action_steps_to_tensor(action_steps: np.ndarray) -> np.ndarray:
    if action_steps.ndim != 2 or action_steps.shape[1] != ACTION_DIM:
        raise ValueError(f"Expected action steps with shape [T, {ACTION_DIM}], got {action_steps.shape}")
    chunk_len = action_steps.shape[0]
    if chunk_len % ROLLOUT_WIDTH != 0:
        raise ValueError(f"Chunk action count must be divisible by {ROLLOUT_WIDTH}, got {chunk_len}")
    chunk_depth = chunk_len // ROLLOUT_WIDTH
    return action_steps.T.reshape(ACTION_DIM, chunk_depth, ROLLOUT_WIDTH)


def convert_trajectory(traj_dir: Path) -> list[dict]:
    actions = load_actions(traj_dir / "actions.txt")
    frames = load_video_frames(traj_dir / "video.mp4")

    chunk_ranges = split_chunk_ranges(num_actions=actions.shape[0], num_frames=len(frames))
    prompt = traj_dir.name
    samples = []
    for chunk_idx, (action_st, action_ed, frame_st, frame_ed) in enumerate(chunk_ranges):
        chunk_actions = actions[action_st:action_ed]
        chunk_frames = [split_tshape_frame(frame) for frame in frames[frame_st:frame_ed]]
        samples.append(
            {
                "prompt": prompt,
                "chunk": chunk_idx,
                "executed_action": action_steps_to_tensor(chunk_actions),
                "real_video": chunk_frames,
            }
        )
    return samples


def main():
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_path = args.output.expanduser().resolve()

    traj_dirs = sorted(path for path in input_dir.iterdir() if path.is_dir())
    if not traj_dirs:
        raise ValueError(f"No trajectory folders found under {input_dir}")

    all_samples = []
    for traj_dir in traj_dirs:
        all_samples.extend(convert_trajectory(traj_dir))

    payload = {
        "version": 3,
        "name": "policy",
        "samples": all_samples,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Saved {len(all_samples)} samples to {output_path}")


if __name__ == "__main__":
    main()
