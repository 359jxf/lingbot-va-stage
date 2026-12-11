#!/usr/bin/env python3
"""Recover actual-vs-predicted EEF pixel curves from existing overlay videos.

The original steering results contain stacked ``*_head_eef.mp4`` videos whose
top panel already shows actual EEF dots (left red, right cyan) and predicted
EEF rings (left yellow, right magenta).  This utility needs no model, server,
or simulator state: it detects those markers in the top panel and writes a
per-frame pixel-distance PNG and CSV next to each source video.
"""

import argparse
import csv
from pathlib import Path

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage


MARKERS = {
    "left": {
        "actual": np.array([240, 65, 55]),
        "predicted": np.array([255, 205, 35]),
        "color": "tab:red",
    },
    "right": {
        "actual": np.array([40, 185, 235]),
        "predicted": np.array([220, 75, 235]),
        "color": "tab:cyan",
    },
}


def _components(mask):
    labels, count = ndimage.label(ndimage.binary_closing(mask, iterations=1))
    result = []
    for label in range(1, count + 1):
        ys, xs = np.nonzero(labels == label)
        size = len(xs)
        # The actual dots/rings are small; this excludes scene objects with
        # similar colours while retaining compression-fragmented ring arcs.
        if 4 <= size <= 600:
            result.append((np.array([xs.mean(), ys.mean()]), size))
    return result


def _marker_candidates(panel, target):
    distance = np.linalg.norm(panel.astype(np.float32) - target, axis=-1)
    # MP4 compression shifts the rendered marker colours, hence a tolerant
    # colour radius; connected-component size filtering does the disambiguation.
    return _components(distance < 92.0)


def _paired_marker_centres(panel, arm):
    spec = MARKERS[arm]
    actual = _marker_candidates(panel, spec["actual"])
    predicted = _marker_candidates(panel, spec["predicted"])
    if not actual or not predicted:
        return None, None
    # The visual overlay is intended to compare a pair at the same EEF.  Among
    # any colour candidates, choose the closest dot/ring pair; avoid assigning
    # a visually unrelated coloured task object as a marker.
    pairs = [
        (np.linalg.norm(a[0] - p[0]), a[0], p[0], a[1], p[1])
        for a in actual for p in predicted
    ]
    distance, actual_xy, predicted_xy, _, _ = min(pairs, key=lambda item: item[0])
    if distance > 140.0:
        return None, None
    return actual_xy, predicted_xy


def _top_real_panel(frame):
    # _save_real_predicted_eef_comparison writes
    # [26px label | real head | 26px label | predicted head].
    height = (frame.shape[0] - 52) // 2
    if height < 1 or 2 * height + 52 != frame.shape[0]:
        raise ValueError(f"Unexpected stacked comparison frame shape {frame.shape}")
    return frame[26:26 + height]


def _output_paths(video_path):
    stem = video_path.name.replace("_real_vs_predicted_head_eef.mp4", "")
    if stem == video_path.name:
        stem = video_path.stem
    return (
        video_path.with_name(f"{stem}_real_vs_predicted_track_curve_offline.png"),
        video_path.with_name(f"{stem}_real_vs_predicted_track_curve_offline.csv"),
    )


def process(video_path):
    frames = np.asarray(imageio.mimread(video_path))
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected RGB video, got {frames.shape}: {video_path}")
    rows = []
    per_arm = {arm: [] for arm in MARKERS}
    for index, frame in enumerate(frames):
        panel = _top_real_panel(frame)
        for arm in MARKERS:
            actual, predicted = _paired_marker_centres(panel, arm)
            distance = None if actual is None else float(np.linalg.norm(actual - predicted))
            rows.append({
                "frame": index,
                "arm": arm,
                "pixel_distance": distance,
                "actual_x": None if actual is None else float(actual[0]),
                "actual_y": None if actual is None else float(actual[1]),
                "predicted_x": None if predicted is None else float(predicted[0]),
                "predicted_y": None if predicted is None else float(predicted[1]),
            })
            per_arm[arm].append(np.nan if distance is None else distance)
    png_path, csv_path = _output_paths(Path(video_path))
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    figure, axis = plt.subplots(figsize=(8, 4))
    frame_numbers = np.arange(len(frames))
    for arm, values in per_arm.items():
        axis.plot(
            frame_numbers, values, "o-", color=MARKERS[arm]["color"],
            label=f"{arm}: actual dot vs predicted ring",
        )
    axis.set_xlabel("comparison video frame")
    axis.set_ylabel("2D pixel distance")
    axis.set_title(f"Actual vs predicted EEF marker separation\n{Path(video_path).parent.name}")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(png_path, dpi=180)
    plt.close(figure)
    return {
        "video": str(video_path), "png": str(png_path), "csv": str(csv_path),
        "frames": len(frames),
        "detected_frames": {
            arm: int(np.isfinite(values).sum()) for arm, values in per_arm.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    videos = sorted({
        path for root in args.roots
        for path in root.rglob("*real_vs_predicted_head_eef.mp4")
    })
    if not videos:
        parser.error("No *_real_vs_predicted_head_eef.mp4 files found")
    for video in videos:
        result = process(video)
        print(result)


if __name__ == "__main__":
    main()
