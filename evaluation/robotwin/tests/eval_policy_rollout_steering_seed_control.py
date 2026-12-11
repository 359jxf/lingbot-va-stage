#!/usr/bin/env python3
"""Paired rollout control for testing TraceFlow steering against seed variation.

Every rollout resets to the same scene and replays the same anchor prefix.
The experiment first obtains an unsteered reference action with fixed video and
action seeds.  It then compares two interventions at that identical anchor:

* ``steering``: keep both seeds fixed and repel the reference action with
  TraceFlow at each requested strength.
* ``action_seed``: keep the video seed fixed, disable TraceFlow, and vary only
  the action seed.

This deliberately separates the effect of steering from ordinary action-noise
sampling.  A non-successful rollout is reported as a failed *task rollout*;
it is not treated as an observed local failure trigger.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.robotwin import eval_policy_rollout_anchor_test as recovery
from evaluation.robotwin.eval_policy_rollout_candidate_test import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_RUN_CONFIG,
    _CAMERA_VIEW_SPECS,
    _cache_summary,
    _candidate_world_trajectories,
    _draw_polyline,
    _execute_anchor_prefix,
    _execute_candidate_from_start,
    _prepare_environment,
    _project_world_trajectory,
    _save_predicted_video,
    _traceflow_channel_weights,
    _video_to_uint8,
)
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _write_json(payload, path):
    Path(path).write_text(
        json.dumps(_json_safe(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _digest(value):
    array = np.ascontiguousarray(np.asarray(value))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _parse_csv_numbers(text, cast, name, *, unique=False):
    try:
        values = [cast(item.strip()) for item in text.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid {name}: {error}") from error
    if not values:
        raise argparse.ArgumentTypeError(f"{name} must not be empty")
    if unique and len(values) != len(set(values)):
        raise argparse.ArgumentTypeError(f"{name} must be unique")
    return values


def _sample(model, observation, prompt, request, anchor_summary):
    """Sample without allowing prediction-cache changes to leak between arms."""
    response = model.infer(request)
    action = np.asarray(response["action"]).copy()
    latent = np.asarray(response["latent"]).copy()
    video = response.get("video")
    if video is not None:
        video = np.asarray(video).copy()
    recovery._validated_ack(
        model.infer({"clear_pred_cache": True}), "clear_pred_cache"
    )
    cache_preserved = recovery._nested_exact_equal(
        anchor_summary, _cache_summary(model)
    )
    if not cache_preserved:
        raise RuntimeError("sampling changed the committed anchor cache")
    return response, action, latent, video


def _save_group_trajectory_overlay(anchor_raw, init_eef_pose, reference_action,
                                   candidate_tracks, path, title):
    """Draw reference and candidate EEF tracks over the three anchor views."""
    candidate_colors = (
        (225, 70, 60), (30, 175, 95), (155, 80, 220), (235, 155, 20),
        (20, 180, 175), (210, 65, 155), (120, 175, 30), (0, 155, 225),
    )
    tracks = [{
        "label": "reference",
        "action": reference_action,
        "color": (25, 25, 25),
    }]
    tracks.extend({
        "label": item["label"],
        "action": item["action"],
        "color": candidate_colors[index % len(candidate_colors)],
    } for index, item in enumerate(candidate_tracks))

    panels = []
    for camera_name, view_label in _CAMERA_VIEW_SPECS:
        camera_config = anchor_raw["observation"][camera_name]
        panel = Image.fromarray(
            _video_to_uint8(np.asarray(camera_config["rgb"])[None])[0]
        )
        draw = ImageDraw.Draw(panel)
        draw.rectangle((0, 0, panel.width, 25), fill=(15, 18, 24))
        draw.text((8, 6), view_label, fill=(245, 245, 245))
        for track in tracks:
            paths = _candidate_world_trajectories(
                track["action"], init_eef_pose
            )
            for arm, width in (("left", 4), ("right", 2)):
                pixels, valid = _project_world_trajectory(
                    paths[arm], camera_config
                )
                in_frame = (
                    valid
                    & (pixels[:, 0] >= 0) & (pixels[:, 0] < panel.width)
                    & (pixels[:, 1] >= 26) & (pixels[:, 1] < panel.height)
                )
                _draw_polyline(
                    draw, pixels, in_frame, track["color"], width=width
                )
        panels.append(panel)

    margin = 8
    legend_row_height = 19
    legend_rows = (len(tracks) + 3) // 4
    header = 54 + legend_rows * legend_row_height
    canvas = Image.new(
        "RGB",
        (sum(panel.width for panel in panels) + margin * (len(panels) - 1),
         max(panel.height for panel in panels) + header),
        (245, 247, 250),
    )
    header_draw = ImageDraw.Draw(canvas)
    header_draw.text((12, 8), title, fill=(22, 27, 34))
    header_draw.text(
        (12, 27),
        "circle=start, square=end; thick=left arm, thin=right arm",
        fill=(75, 82, 92),
    )
    legend_width = max((canvas.width - 24) // 4, 1)
    for index, track in enumerate(tracks):
        row, column = divmod(index, 4)
        x = 12 + column * legend_width
        y = 49 + row * legend_row_height
        header_draw.line((x, y + 6, x + 18, y + 6),
                         fill=track["color"], width=4)
        header_draw.text((x + 24, y), track["label"], fill=(35, 40, 48))
    offset = 0
    for panel in panels:
        canvas.paste(panel, (offset, header))
        offset += panel.width + margin
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=95)
    return str(path)


def _resample_indices(source_count, target_count):
    if source_count < 1 or target_count < 1:
        raise ValueError("Cannot resample an empty sequence")
    return np.round(np.linspace(0, source_count - 1, target_count)).astype(int)


def _predicted_head_view(frame):
    """Extract the lower, full-width head panel from RoboTwin's T layout."""
    frame = _video_to_uint8(np.asarray(frame)[None])[0]
    head_height = int(round(frame.shape[0] * 2.0 / 3.0))
    return frame[frame.shape[0] - head_height:]


def _draw_eef_dots(frame, positions, camera_config, source_head_shape,
                   *, colors=None, marker="actual"):
    """Project actual or predicted EEF XYZ coordinates onto a head frame."""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    if colors is None:
        colors = {"left": (240, 65, 55), "right": (40, 185, 235)}
    source_height, source_width = source_head_shape[:2]
    for arm, color in colors.items():
        point = np.asarray(positions[arm], dtype=np.float64).reshape(1, 3)
        pixels, valid = _project_world_trajectory(point, camera_config)
        if not valid[0]:
            continue
        x = float(pixels[0, 0]) * image.width / source_width
        y = float(pixels[0, 1]) * image.height / source_height
        if not (0 <= x < image.width and 0 <= y < image.height):
            continue
        radius = max(4, int(round(min(image.width, image.height) * 0.012)))
        if marker == "predicted":
            # A larger ring stays visible even when prediction and execution
            # overlap exactly.
            radius += 4
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                outline=(20, 20, 20), width=5,
            )
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                outline=color, width=3,
            )
        else:
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=color, outline=(255, 255, 255), width=2,
            )
    return np.asarray(image)


def _save_real_predicted_eef_comparison(real_execution, predicted_video,
                                        predicted_action, init_eef_pose,
                                        anchor_raw, output_path, fps):
    """Save stacked head views with actual dots and predicted EEF rings."""
    if predicted_video is None:
        return None
    eef_positions = real_execution.get("candidate_eef_positions", [])
    if not eef_positions:
        return None
    real_all_frames = np.asarray(imageio.mimread(real_execution["path"]))
    if real_all_frames.ndim != 4 or real_all_frames.shape[-1] != 3:
        raise ValueError(
            f"Expected real execution video [T,H,W,3], got {real_all_frames.shape}"
        )
    candidate_start = int(real_execution["prefix_captured_frames"])
    candidate_stop = candidate_start + len(eef_positions)
    real_candidate_frames = real_all_frames[candidate_start:candidate_stop]
    if len(real_candidate_frames) != len(eef_positions):
        raise RuntimeError(
            "Real video/EFF-position alignment mismatch: "
            f"{len(real_candidate_frames)} frames vs {len(eef_positions)} positions"
        )

    camera_config = anchor_raw["observation"]["head_camera"]
    native_head = np.asarray(camera_config["rgb"])
    head_width = int(native_head.shape[1])
    real_head = real_candidate_frames[:, :, :head_width]
    predicted = _video_to_uint8(predicted_video)
    predicted_head = np.stack([
        _predicted_head_view(frame) for frame in predicted
    ])
    output_frames = max(len(real_head), len(predicted_head))
    real_indices = _resample_indices(len(real_head), output_frames)
    predicted_indices = _resample_indices(len(predicted_head), output_frames)
    position_indices = _resample_indices(len(eef_positions), output_frames)
    predicted_action = np.asarray(predicted_action)
    if predicted_action.ndim != 3:
        raise ValueError(
            f"Expected predicted action [C,F,H], got {predicted_action.shape}"
        )
    dense_predicted_tracks = _candidate_world_trajectories(
        predicted_action, init_eef_pose
    )
    # Each generated video frame represents one action-frame group. Use the
    # last low-level command in each group, preceded by the observed anchor
    # position, so prediction and execution share the same time convention.
    action_frame_ends = np.arange(
        predicted_action.shape[2] - 1,
        predicted_action.shape[1] * predicted_action.shape[2],
        predicted_action.shape[2],
    )
    predicted_tracks = {
        "left": np.concatenate([
            np.asarray(eef_positions[0]["left"], dtype=np.float64).reshape(1, 3),
            dense_predicted_tracks["left"][action_frame_ends],
        ]),
        "right": np.concatenate([
            np.asarray(eef_positions[0]["right"], dtype=np.float64).reshape(1, 3),
            dense_predicted_tracks["right"][action_frame_ends],
        ]),
    }
    predicted_position_indices = _resample_indices(
        len(predicted_tracks["left"]), output_frames
    )
    target_height = max(real_head.shape[1], predicted_head.shape[1])
    target_width = max(real_head.shape[2], predicted_head.shape[2])
    source_head_shape = native_head.shape
    separator_height = 26
    stacked = []
    for out_index in range(output_frames):
        positions = eef_positions[position_indices[out_index]]
        predicted_positions = {
            arm: track[predicted_position_indices[out_index]]
            for arm, track in predicted_tracks.items()
        }
        real_frame = _draw_eef_dots(
            real_head[real_indices[out_index]], positions, camera_config,
            source_head_shape,
        )
        predicted_frame = _draw_eef_dots(
            predicted_head[predicted_indices[out_index]], positions,
            camera_config, source_head_shape,
        )
        predicted_colors = {
            "left": (255, 205, 35), "right": (220, 75, 235),
        }
        real_frame = _draw_eef_dots(
            real_frame, predicted_positions, camera_config, source_head_shape,
            colors=predicted_colors, marker="predicted",
        )
        predicted_frame = _draw_eef_dots(
            predicted_frame, predicted_positions, camera_config,
            source_head_shape, colors=predicted_colors, marker="predicted",
        )
        real_frame = np.asarray(Image.fromarray(real_frame).resize(
            (target_width, target_height), Image.Resampling.BILINEAR
        ))
        predicted_frame = np.asarray(Image.fromarray(predicted_frame).resize(
            (target_width, target_height), Image.Resampling.BILINEAR
        ))
        def label_strip(text):
            strip = Image.fromarray(np.full(
                (separator_height, target_width, 3), 18, dtype=np.uint8
            ))
            ImageDraw.Draw(strip).text((8, 6), text, fill=(245, 245, 245))
            return np.asarray(strip)
        legend = "actual: left=red right=cyan | predicted rings: left=yellow right=magenta"
        top_label = label_strip(f"REAL execution (head) | {legend}")
        bottom_label = label_strip(f"PREDICTED video (head) | {legend}")
        stacked.append(np.concatenate(
            [top_label, real_frame, bottom_label, predicted_frame], axis=0
        ))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output_path, stacked, fps=int(fps), macro_block_size=1)
    return {
        "path": str(output_path),
        "frames": int(output_frames),
        "fps": int(fps),
        "layout": "top=real_head,bottom=predicted_head",
        "actual_dot_colors": {"left": "red", "right": "cyan"},
        "predicted_ring_colors": {"left": "yellow", "right": "magenta"},
        "real_candidate_source_frames": int(len(real_head)),
        "predicted_source_frames": int(len(predicted_head)),
    }


def _save_real_predicted_eef_track_curve(real_execution, predicted_video,
                                         predicted_action, init_eef_pose,
                                         anchor_raw, output_path):
    """Plot per-frame pixel separation of actual dots and predicted rings.

    This intentionally uses the same EEF/action-frame construction and output
    frame resampling as ``_save_real_predicted_eef_comparison``.  A NaN means
    at least one endpoint could not be projected into the head-camera image.
    """
    if predicted_video is None:
        return None
    actual_positions = real_execution.get("candidate_eef_positions", [])
    if not actual_positions:
        return None
    predicted_action = np.asarray(predicted_action)
    if predicted_action.ndim != 3:
        raise ValueError(
            f"Expected predicted action [C,F,H], got {predicted_action.shape}"
        )
    dense_tracks = _candidate_world_trajectories(predicted_action, init_eef_pose)
    action_frame_ends = np.arange(
        predicted_action.shape[2] - 1,
        predicted_action.shape[1] * predicted_action.shape[2],
        predicted_action.shape[2],
    )
    predicted_tracks = {
        arm: np.concatenate([
            np.asarray(actual_positions[0][arm], dtype=np.float64).reshape(1, 3),
            dense_tracks[arm][action_frame_ends],
        ])
        for arm in ("left", "right")
    }
    predicted_frame_count = len(np.asarray(predicted_video))
    output_frames = max(len(actual_positions), predicted_frame_count)
    actual_indices = _resample_indices(len(actual_positions), output_frames)
    predicted_indices = _resample_indices(
        len(predicted_tracks["left"]), output_frames
    )
    camera_config = anchor_raw["observation"]["head_camera"]
    image_height, image_width = np.asarray(camera_config["rgb"]).shape[:2]
    rows = []
    for arm in ("left", "right"):
        actual_xyz = np.asarray(
            [actual_positions[index][arm] for index in actual_indices],
            dtype=np.float64,
        )
        predicted_xyz = predicted_tracks[arm][predicted_indices]
        actual_pixels, actual_valid = _project_world_trajectory(actual_xyz, camera_config)
        predicted_pixels, predicted_valid = _project_world_trajectory(
            predicted_xyz, camera_config
        )
        in_frame = (
            actual_valid & predicted_valid
            & (actual_pixels[:, 0] >= 0) & (actual_pixels[:, 0] < image_width)
            & (actual_pixels[:, 1] >= 0) & (actual_pixels[:, 1] < image_height)
            & (predicted_pixels[:, 0] >= 0) & (predicted_pixels[:, 0] < image_width)
            & (predicted_pixels[:, 1] >= 0) & (predicted_pixels[:, 1] < image_height)
        )
        pixel_distance = np.full(output_frames, np.nan, dtype=np.float64)
        pixel_distance[in_frame] = np.linalg.norm(
            actual_pixels[in_frame] - predicted_pixels[in_frame], axis=1
        )
        for frame, distance, valid in zip(
                range(output_frames), pixel_distance, in_frame):
            rows.append({
                "frame": int(frame), "arm": arm,
                "pixel_distance": None if not valid else float(distance),
                "projectable_in_head_frame": bool(valid),
            })
        color = "tab:red" if arm == "left" else "tab:cyan"
        plt.plot(
            np.arange(output_frames), pixel_distance, "o-", color=color,
            label=f"{arm}: actual dot vs predicted ring",
        )
    plt.xlabel("comparison video frame")
    plt.ylabel("2D pixel distance")
    plt.title("Actual vs predicted EEF projection separation (head camera)")
    plt.grid(alpha=0.25)
    plt.legend()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    csv_path = output_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    finite = {
        arm: [row["pixel_distance"] for row in rows
              if row["arm"] == arm and row["pixel_distance"] is not None]
        for arm in ("left", "right")
    }
    return {
        "path": str(output_path), "csv": str(csv_path),
        "frames": int(output_frames),
        "mean_pixel_distance": {
            arm: (None if not values else float(np.mean(values)))
            for arm, values in finite.items()
        },
        "max_pixel_distance": {
            arm: (None if not values else float(np.max(values)))
            for arm, values in finite.items()
        },
    }


def _run_arm(name, cases, *, model, observation, prompt, anchor_summary,
             task_env, env_args, scene_seed, trusted_history, output_dir, cfg):
    arm_dir = output_dir / name
    arm_dir.mkdir(parents=True, exist_ok=True)
    records = []
    candidate_tracks = []
    for index, case in enumerate(cases):
        request = {
            "obs": observation,
            "prompt": prompt,
            "sampling_seed": int(cfg["sampling_seed"]),
            "video_sampling_seed": int(case["video_seed"]),
            "decode_latent": bool(cfg["decode_latent"]),
            "video_guidance_scale": float(cfg["video_guidance_scale"]),
            "action_guidance_scale": float(cfg["action_guidance_scale"]),
        }
        request["action_sampling_seed"] = int(case["action_seed"])
        if case["steering"]:
            request.update({
                "traceflow_negative_actions": [cfg["reference_action"]],
                "traceflow_negative_group_sizes": [1],
                "traceflow_repulsion_strength": float(case["strength"]),
                "traceflow_sigma": float(cfg["traceflow_sigma"]),
                "traceflow_cap_ratio": float(cfg["traceflow_cap_ratio"]),
                "traceflow_active_fraction": float(cfg["traceflow_active_fraction"]),
                "traceflow_temporal_smoothing_kernel": int(cfg["smoothing_kernel"]),
                "traceflow_prefix_action_count": int(cfg["prefix_action_count"]),
                "traceflow_action_channel_weights": _traceflow_channel_weights(
                    cfg["translation_weight"], cfg["rotation_weight"]
                ),
            })
        response, action, latent, video = _sample(
            model, observation, prompt, request, anchor_summary
        )
        stem = f"{index:02d}_{name}"
        record = {
            "index": index,
            "arm": name,
            "steering": bool(case["steering"]),
            "traceflow_repulsion_strength": float(case["strength"]),
            "video_sampling_seed": int(case["video_seed"]),
            "action_sampling_seed": int(case["action_seed"]),
            "action_sha256": _digest(action),
            "latent_sha256": _digest(latent),
            "traceflow": response.get("traceflow", {"enabled": False}),
            "action_mae_to_reference": float(
                np.mean(np.abs(action - cfg["reference_action"]))
            ),
        }
        if cfg["save_arrays"]:
            np.save(arm_dir / f"{stem}_action.npy", action)
        if cfg["decode_latent"] and video is not None:
            record["predicted_video"] = str(_save_predicted_video(
                video, arm_dir / f"{stem}_predicted.mp4", cfg["video_fps"]
            ))
        if cfg["execute_candidates"]:
            record["rollout"] = _execute_candidate_from_start(
                task_env=task_env, env_args=env_args, scene_seed=scene_seed,
                prompt=prompt, trusted_history=trusted_history,
                candidate_action=action,
                video_path=arm_dir / f"{stem}_real.mp4", fps=cfg["video_fps"],
                expected_anchor_observation=observation,
            )
            record["real_predicted_head_comparison"] = (
                _save_real_predicted_eef_comparison(
                    record["rollout"], video, action, cfg["init_eef_pose"],
                    cfg["anchor_raw_observation"],
                    arm_dir / f"{stem}_real_vs_predicted_head_eef.mp4",
                    cfg["video_fps"],
                )
            )
            if cfg["track_curve"]:
                record["real_predicted_track_curve"] = (
                    _save_real_predicted_eef_track_curve(
                        record["rollout"], video, action, cfg["init_eef_pose"],
                        cfg["anchor_raw_observation"],
                        arm_dir / f"{stem}_real_vs_predicted_track_curve.png",
                    )
                )
        records.append(record)
        label = (
            f"steering={case['strength']:g}"
            if case["steering"] else f"action_seed={case['action_seed']}"
        )
        candidate_tracks.append({"label": label, "action": action})
        print(json.dumps({
            "arm": name, "index": index,
            "mae_to_reference": record["action_mae_to_reference"],
            "success": record.get("rollout", {}).get("task_success"),
        }))
    overlay_path = _save_group_trajectory_overlay(
        cfg["anchor_raw_observation"], cfg["init_eef_pose"],
        cfg["reference_action"], candidate_tracks,
        arm_dir / "trajectory_overlay.jpg",
        f"{name}: reference and candidate EEF trajectories at shared anchor",
    )
    return records, overlay_path


def _arm_summary(records):
    successes = [item["rollout"]["task_success"] for item in records
                 if "rollout" in item]
    return {
        "candidate_count": len(records),
        "mean_action_mae_to_reference": float(np.mean([
            item["action_mae_to_reference"] for item in records
        ])),
        "unique_actions": len({item["action_sha256"] for item in records}),
        "executed_count": len(successes),
        "success_count": int(sum(successes)),
        "success_rate": None if not successes else float(np.mean(successes)),
    }


def _find_valid_expert_scene(task_env, env_args, first_scene_seed, max_attempts):
    """Match RoboTwin evaluation's retry behaviour for invalid expert demos."""
    last_error = None
    for offset in range(max_attempts):
        scene_seed = int(first_scene_seed) + offset
        try:
            task_env.setup_demo(
                now_ep_num=0, seed=scene_seed, is_test=True, **env_args
            )
            episode_info = task_env.play_once()
            expert_valid = bool(
                task_env.plan_success and task_env.check_success()
            )
        except Exception as error:
            expert_valid = False
            episode_info = None
            last_error = f"{type(error).__name__}: {error}"
        finally:
            task_env.close_env()
        if expert_valid:
            if offset:
                print(
                    f"expert demo retry: selected valid scene_seed={scene_seed} "
                    f"after skipping {offset} invalid scene(s)"
                )
            return scene_seed, episode_info
        print(f"expert demo invalid: scene_seed={scene_seed}; trying next")
    detail = f" Last error: {last_error}" if last_error else ""
    raise RuntimeError(
        f"No valid expert demonstration in {max_attempts} scene(s), starting "
        f"from scene_seed={first_scene_seed}.{detail}"
    )


def run(cfg):
    task_env, env_args = _prepare_environment(cfg)
    env_args["eval_mode"] = True
    requested_scene_seed = 10000 * (1 + int(cfg["seed"]))
    scene_seed, episode_info = _find_valid_expert_scene(
        task_env, env_args, requested_scene_seed,
        int(cfg["max_scene_seed_attempts"]),
    )
    output_dir = Path(cfg["output_dir"] or Path(cfg["save_root"])
                      / "steering_seed_control" / cfg["task_name"]
                      / f"scene-{scene_seed}")
    output_dir.mkdir(parents=True, exist_ok=True)
    task_env.setup_demo(now_ep_num=0, seed=scene_seed, is_test=True, **env_args)
    prompt = recovery.generate_episode_descriptions(
        cfg["task_name"], [episode_info["info"]], 1
    )[0][cfg["prompt_split"]][0]
    task_env.set_instruction(instruction=prompt)
    model = WebsocketClientPolicy(port=int(cfg["port"]))
    try:
        observation, trusted_history, init_eef_pose = _execute_anchor_prefix(
            task_env, model, prompt, cfg["anchor_chunks"],
            cfg["video_guidance_scale"], cfg["action_guidance_scale"],
        )
        anchor_raw_observation = task_env.now_obs
        anchor_summary = _cache_summary(model)
        reference_request = {
            "obs": observation, "prompt": prompt,
            "sampling_seed": cfg["sampling_seed"],
            "video_sampling_seed": cfg["fixed_video_seed"],
            "action_sampling_seed": cfg["fixed_action_seed"],
            "decode_latent": bool(cfg["decode_latent"]),
            "video_guidance_scale": cfg["video_guidance_scale"],
            "action_guidance_scale": cfg["action_guidance_scale"],
        }
        reference_response, reference_action, reference_latent, reference_video = _sample(
            model, observation, prompt, reference_request, anchor_summary
        )
        cfg["reference_action"] = reference_action
        cfg["anchor_raw_observation"] = anchor_raw_observation
        cfg["init_eef_pose"] = init_eef_pose
        np.save(output_dir / "reference_unsteered_action.npy", reference_action)
        reference_record = {
            "steering": False,
            "video_sampling_seed": cfg["fixed_video_seed"],
            "action_sampling_seed": cfg["fixed_action_seed"],
            "action_sha256": _digest(reference_action),
            "latent_sha256": _digest(reference_latent),
            "traceflow": reference_response.get("traceflow", {"enabled": False}),
        }
        if cfg["decode_latent"] and reference_video is not None:
            reference_record["predicted_video"] = str(_save_predicted_video(
                reference_video, output_dir / "reference_unsteered_predicted.mp4",
                cfg["video_fps"],
            ))
        if cfg["execute_candidates"]:
            reference_record["rollout"] = _execute_candidate_from_start(
                task_env=task_env, env_args=env_args, scene_seed=scene_seed,
                prompt=prompt, trusted_history=trusted_history,
                candidate_action=reference_action,
                video_path=output_dir / "reference_unsteered_real.mp4",
                fps=cfg["video_fps"], expected_anchor_observation=observation,
            )
            reference_record["real_predicted_head_comparison"] = (
                _save_real_predicted_eef_comparison(
                    reference_record["rollout"], reference_video,
                    reference_action, init_eef_pose,
                    anchor_raw_observation,
                    output_dir / "reference_real_vs_predicted_head_eef.mp4",
                    cfg["video_fps"],
                )
            )
            if cfg["track_curve"]:
                reference_record["real_predicted_track_curve"] = (
                    _save_real_predicted_eef_track_curve(
                        reference_record["rollout"], reference_video,
                        reference_action, init_eef_pose, anchor_raw_observation,
                        output_dir / "reference_real_vs_predicted_track_curve.png",
                    )
                )
        steering_cases = [dict(steering=True, strength=strength,
                               video_seed=cfg["fixed_video_seed"],
                               action_seed=cfg["fixed_action_seed"])
                          for strength in cfg["steering_strengths"]]
        seed_cases = [dict(steering=False, strength=0.0,
                           video_seed=cfg["fixed_video_seed"], action_seed=seed)
                      for seed in cfg["action_seeds"]]
        steering, steering_overlay = _run_arm(
            "steering", steering_cases, model=model, observation=observation,
            prompt=prompt, anchor_summary=anchor_summary, task_env=task_env,
            env_args=env_args, scene_seed=scene_seed,
            trusted_history=trusted_history, output_dir=output_dir, cfg=cfg,
        )
        action_seed, action_seed_overlay = _run_arm(
            "action_seed", seed_cases, model=model, observation=observation,
            prompt=prompt, anchor_summary=anchor_summary, task_env=task_env,
            env_args=env_args, scene_seed=scene_seed,
            trusted_history=trusted_history, output_dir=output_dir, cfg=cfg,
        )
        report = {
            "experiment": "fixed_seed_steering_vs_fixed_video_action_seed",
            "requested_scene_seed": requested_scene_seed,
            "scene_seed": scene_seed, "prompt": prompt,
            "anchor_chunks": cfg["anchor_chunks"],
            "reference": reference_record,
            "design": {
                "steering": "Both seeds fixed; only TraceFlow strength changes.",
                "action_seed": "Video seed fixed; steering disabled; only action seed changes.",
                "rollout_reset": "Each executed candidate resets and replays the identical anchor prefix.",
            },
            "steering": {"summary": _arm_summary(steering),
                         "trajectory_overlay": steering_overlay,
                         "records": steering},
            "action_seed": {"summary": _arm_summary(action_seed),
                            "trajectory_overlay": action_seed_overlay,
                            "records": action_seed},
        }
        _write_json(report, output_dir / "report.json")
        print(json.dumps(_json_safe({"output_dir": output_dir,
                                     "steering": report["steering"]["summary"],
                                     "action_seed": report["action_seed"]["summary"]}), indent=2))
    finally:
        task_env.close_env()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    parser.add_argument("--port", type=int)
    parser.add_argument("--save-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--video-guidance-scale", type=float)
    parser.add_argument("--action-guidance-scale", type=float)
    parser.add_argument("--anchor-chunks", type=int, default=1)
    parser.add_argument("--sampling-seed", type=int, default=12345)
    parser.add_argument("--fixed-video-seed", type=int, default=12345)
    parser.add_argument("--fixed-action-seed", type=int, default=12345)
    parser.add_argument(
        "--max-scene-seed-attempts", type=int, default=1000,
        help=(
            "Try consecutive actual RoboTwin scene seeds until an expert demo "
            "is valid (default: 1000)."
        ),
    )
    parser.add_argument("--steering-strengths", default="0.22,0.28,0.34")
    parser.add_argument("--action-seeds", default="12346,12347,12348")
    parser.add_argument("--traceflow-sigma", type=float, default=0.3)
    parser.add_argument("--traceflow-cap-ratio", type=float, default=1.0)
    parser.add_argument("--traceflow-active-fraction", type=float, default=1.0)
    parser.add_argument("--smoothing-kernel", type=int, default=5)
    parser.add_argument("--prefix-action-count", type=int, default=0)
    parser.add_argument("--translation-weight", type=float, default=1.0)
    parser.add_argument("--rotation-weight", type=float, default=0.25)
    parser.add_argument("--prompt-split", default="seen")
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument("--save-arrays", action="store_true")
    parser.add_argument("--track-curve", action=argparse.BooleanOptionalAction,
                        default=False)
    parser.add_argument("--decode-latent", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--execute-candidates", action=argparse.BooleanOptionalAction,
                        default=True)
    args = parser.parse_args()
    if args.anchor_chunks < 1 or args.video_fps < 1:
        parser.error("--anchor-chunks and --video-fps must be positive")
    if args.max_scene_seed_attempts < 1:
        parser.error("--max-scene-seed-attempts must be at least 1")
    if args.traceflow_sigma <= 0 or args.traceflow_cap_ratio < 0:
        parser.error("TraceFlow sigma must be positive and cap ratio non-negative")
    if not 0 <= args.traceflow_active_fraction <= 1:
        parser.error("--traceflow-active-fraction must be in [0, 1]")
    if args.smoothing_kernel < 1 or args.smoothing_kernel % 2 == 0:
        parser.error("--smoothing-kernel must be a positive odd integer")
    strengths = _parse_csv_numbers(args.steering_strengths, float,
                                   "--steering-strengths")
    if any(value <= 0 for value in strengths):
        parser.error("--steering-strengths must be positive")
    action_seeds = _parse_csv_numbers(args.action_seeds, int, "--action-seeds",
                                      unique=True)
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    for key, value in DEFAULT_RUN_CONFIG.items():
        if config.get(key) is None:
            config[key] = value
    if args.overrides:
        if len(args.overrides) % 2:
            parser.error("--overrides requires KEY VALUE pairs")
        for index in range(0, len(args.overrides), 2):
            config[args.overrides[index].lstrip("-")] = yaml.safe_load(
                args.overrides[index + 1]
            )
    for key in ("port", "save_root", "video_guidance_scale", "action_guidance_scale"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    config.update({
        "output_dir": args.output_dir, "anchor_chunks": args.anchor_chunks,
        "sampling_seed": args.sampling_seed, "fixed_video_seed": args.fixed_video_seed,
        "fixed_action_seed": args.fixed_action_seed, "steering_strengths": strengths,
        "max_scene_seed_attempts": args.max_scene_seed_attempts,
        "action_seeds": action_seeds, "traceflow_sigma": args.traceflow_sigma,
        "traceflow_cap_ratio": args.traceflow_cap_ratio,
        "traceflow_active_fraction": args.traceflow_active_fraction,
        "smoothing_kernel": args.smoothing_kernel,
        "prefix_action_count": args.prefix_action_count,
        "translation_weight": args.translation_weight,
        "rotation_weight": args.rotation_weight, "prompt_split": args.prompt_split,
        "video_fps": args.video_fps, "save_arrays": args.save_arrays,
        "track_curve": args.track_curve,
        "decode_latent": args.decode_latent,
        "execute_candidates": args.execute_candidates,
    })
    return config


if __name__ == "__main__":
    Sapien_TEST()
    run(parse_args())
