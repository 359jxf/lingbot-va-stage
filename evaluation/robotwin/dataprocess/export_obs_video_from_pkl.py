import argparse
import importlib
import pickle
import warnings
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


CAMERA_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Read an observation sequence from a pkl file and export it as a video."
    )
    parser.add_argument("pkl_path", type=Path, help="Path to the input .pkl file.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output video path. Defaults to <pkl_stem>_sample<idx>_<field>.mp4.",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Sample index if the pkl contains a list of samples.",
    )
    parser.add_argument(
        "--field",
        type=str,
        default="real_video",
        help="Observation sequence field inside one sample, e.g. real_video/policy_video/policy_observations/idm_observations.",
    )
    parser.add_argument("--fps", type=int, default=15, help="Output video FPS.")
    return parser.parse_args()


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


def load_pickle(path: Path):
    with path.open("rb") as f:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=DeprecationWarning,
                message=r"numpy\.core\.numeric is deprecated.*",
            )
            return _NumpyCompatUnpickler(f).load()


def to_uint8(img):
    img = np.asarray(img)
    if img.dtype != np.uint8:
        if img.size > 0 and np.max(img) <= 1.0001:
            img = (img * 255).astype(np.uint8)
        else:
            img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image, got shape {img.shape}.")
    return np.ascontiguousarray(img)


def resize_to_height(img, target_height: int):
    img = to_uint8(img)
    if img.shape[0] == target_height:
        return img
    target_width = max(1, int(round(img.shape[1] * target_height / img.shape[0])))
    resized = cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(resized)


def split_tshape_frame(frame):
    frame = to_uint8(frame)
    height, width, _ = frame.shape
    top_height = height // 3
    half_width = width // 2

    cam_high = frame[top_height:, :, :]
    cam_left = frame[:top_height, :half_width, :]
    cam_right = frame[:top_height, half_width:, :]
    return cam_high, cam_left, cam_right


def obs_to_frame(obs: dict):
    missing = [key for key in CAMERA_KEYS if key not in obs]
    if missing:
        raise KeyError(f"Observation is missing camera keys: {missing}")

    cam_high = to_uint8(obs[CAMERA_KEYS[0]])
    base_height = cam_high.shape[0]
    cams = [
        cam_high,
        resize_to_height(obs[CAMERA_KEYS[1]], base_height),
        resize_to_height(obs[CAMERA_KEYS[2]], base_height),
    ]
    return np.hstack(cams)


def image_to_frame(frame):
    frame = to_uint8(frame)
    cam_high, cam_left, cam_right = split_tshape_frame(frame)
    base_height = cam_high.shape[0]
    cams = [
        cam_high,
        resize_to_height(cam_left, base_height),
        resize_to_height(cam_right, base_height),
    ]
    return np.hstack(cams)


def normalize_sequence_items(sequence):
    if sequence is None:
        return []
    if isinstance(sequence, list):
        items = []
        for item in sequence:
            if isinstance(item, dict):
                items.append(item)
                continue
            item_arr = np.asarray(item)
            if item_arr.ndim == 4:
                items.extend([item_arr[i] for i in range(item_arr.shape[0])])
            elif item_arr.ndim == 3:
                items.append(item_arr)
            elif isinstance(item, list):
                items.extend(normalize_sequence_items(item))
        return items

    sequence = np.asarray(sequence)
    if sequence.ndim == 5:
        sequence = sequence[0]
    if sequence.ndim == 4:
        return [sequence[i] for i in range(sequence.shape[0])]
    if sequence.ndim == 3:
        return [sequence]
    return []


def select_sample(data, sample_index: int):
    if isinstance(data, list):
        if not data:
            raise ValueError("The pkl file contains an empty list.")
        if sample_index < 0 or sample_index >= len(data):
            raise IndexError(f"sample-index {sample_index} out of range, total samples: {len(data)}")
        return data[sample_index]
    if isinstance(data, dict):
        if isinstance(data.get("samples"), list):
            samples = data["samples"]
            if not samples:
                raise ValueError("The pkl file contains an empty 'samples' list.")
            if sample_index < 0 or sample_index >= len(samples):
                raise IndexError(f"sample-index {sample_index} out of range, total samples: {len(samples)}")
            return samples[sample_index]
        if sample_index != 0:
            raise IndexError("The pkl file contains a single dict sample; sample-index must be 0.")
        return data
    raise TypeError(f"Unsupported pkl top-level type: {type(data)!r}")


def select_obs_sequence(sample, field: str):
    if isinstance(sample, dict):
        if field in sample:
            sequence = sample[field]
        elif all(key in sample for key in CAMERA_KEYS):
            sequence = [sample]
        else:
            raise KeyError(
                f"Field '{field}' not found in sample. Available keys: {sorted(sample.keys())}"
            )
    elif isinstance(sample, list):
        sequence = sample
    else:
        raise TypeError(f"Unsupported sample type: {type(sample)!r}")

    sequence = normalize_sequence_items(sequence)
    if not sequence:
        raise ValueError(f"Field '{field}' is empty or cannot be normalized into frames.")
    return sequence


def sequence_item_to_frame(item):
    if isinstance(item, dict):
        return obs_to_frame(item)
    return image_to_frame(item)


def default_output_path(pkl_path: Path, sample_index: int, field: str):
    base_dir = pkl_path.parent
    # 新增 videos 子目录
    out_dir = base_dir / "videos"
    filename = f"{pkl_path.stem}_sample{sample_index}_{field}.mp4"
    return out_dir / filename


def main():
    args = parse_args()
    data = load_pickle(args.pkl_path)
    sample = select_sample(data, args.sample_index)
    sequence = select_obs_sequence(sample, args.field)

    frames = [sequence_item_to_frame(item) for item in sequence]
    output_path = args.output or default_output_path(args.pkl_path, args.sample_index, args.field)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    imageio.mimsave(output_path, frames, fps=args.fps)

    print(f"Saved video to: {output_path}")
    print(f"Frame count: {len(frames)}")


if __name__ == "__main__":
    main()
