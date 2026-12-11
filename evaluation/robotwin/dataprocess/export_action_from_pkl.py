import argparse
import pickle
from pathlib import Path

import numpy as np


SUPPORTED_FIELDS = (
    "policy_executed_steps",
    "idm_executed_steps",
    "executed_action",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Read an action field from a pkl file and export it as a txt file."
    )
    parser.add_argument("pkl_path", type=Path, help="Path to the input .pkl file.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output txt path. Defaults to <pkl_stem>_sample<idx>_<field>.txt.",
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
        default="executed_action",
        choices=SUPPORTED_FIELDS,
        help="Action field inside one sample.",
    )
    parser.add_argument(
        "--fmt",
        type=str,
        default="%.8f",
        help="Numeric format passed to numpy.savetxt.",
    )
    return parser.parse_args()


def load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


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


def select_action(sample, field: str):
    if not isinstance(sample, dict):
        raise TypeError(f"Unsupported sample type: {type(sample)!r}")
    if field not in sample:
        raise KeyError(f"Field '{field}' not found in sample. Available keys: {sorted(sample.keys())}")

    action = np.asarray(sample[field])
    if action.size == 0:
        raise ValueError(f"Field '{field}' is empty.")
    return action


def action_to_2d(action: np.ndarray):
    if action.ndim == 0:
        return action.reshape(1, 1)
    if action.ndim == 1:
        return action.reshape(1, -1)
    if action.ndim == 2:
        return action
    return action.reshape(action.shape[0], -1)


def default_output_path(pkl_path: Path, sample_index: int, field: str):
    out_dir = pkl_path.parent / "actions"
    filename = f"{pkl_path.stem}_sample{sample_index}_{field}.txt"
    return out_dir / filename


def main():
    args = parse_args()
    data = load_pickle(args.pkl_path)
    sample = select_sample(data, args.sample_index)
    action = select_action(sample, args.field)
    action_2d = action_to_2d(action)

    output_path = args.output or default_output_path(args.pkl_path, args.sample_index, args.field)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    header = (
        f"field={args.field}\n"
        f"original_shape={tuple(action.shape)}\n"
        f"saved_shape={tuple(action_2d.shape)}"
    )
    np.savetxt(output_path, action_2d, fmt=args.fmt, header=header, comments="# ")

    print(f"Saved action txt to: {output_path}")
    print(f"Original shape: {tuple(action.shape)}")
    print(f"Saved shape: {tuple(action_2d.shape)}")


if __name__ == "__main__":
    main()
