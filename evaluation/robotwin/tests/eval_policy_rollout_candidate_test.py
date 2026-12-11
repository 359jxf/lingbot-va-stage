#!/usr/bin/env python3
"""Test whether different diffusion seeds produce different policy candidates.

The script executes a short prefix to create one committed policy anchor.  It
then generates several *unexecuted* candidates from exactly that anchor,
clearing only the prediction cache after every candidate.  A repeated-seed
control distinguishes seed effects from cache drift.
"""

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import yaml
from PIL import Image, ImageDraw

LINGBOT_ROOT = Path(__file__).resolve().parents[2]
if str(LINGBOT_ROOT) not in sys.path:
    sys.path.insert(0, str(LINGBOT_ROOT))

DEFAULT_CONFIG_PATH = "/home/jiaxin/src/RoboTwin/policy/ACT/deploy_policy.yml"
DEFAULT_RUN_CONFIG = {
    "task_name": "stack_blocks_two",
    "task_config": "demo_clean",
    "train_config_name": 0,
    "model_name": 0,
    "ckpt_setting": 0,
    "seed": 0,
    "policy_name": "ACT",
    "save_root": "/home/jiaxin/src/RoboTwin/results",
    "port": 1107,
    "video_guidance_scale": 5.0,
    "action_guidance_scale": 1.0,
}

from evaluation.robotwin import eval_policy_rollout_anchor_test as recovery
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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2, ensure_ascii=False)


def _array_digest(value):
    array = np.ascontiguousarray(np.asarray(value))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _video_to_uint8(video):
    frames = np.asarray(video)
    if frames.ndim == 5 and frames.shape[0] == 1:
        frames = frames[0]
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(
            f"Expected decoded video [T,H,W,3], got {frames.shape}"
        )
    if np.issubdtype(frames.dtype, np.floating):
        frames = frames.astype(np.float32)
        if frames.size and float(frames.min()) < -0.01:
            frames = (frames + 1.0) * 0.5
        if frames.size and float(frames.max()) <= 1.01:
            frames = frames * 255.0
    return np.clip(frames, 0, 255).astype(np.uint8)


def _save_predicted_video(video, path, fps):
    frames = _video_to_uint8(video)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, list(frames), fps=int(fps), macro_block_size=1)
    return {
        "path": str(path),
        "frames": int(frames.shape[0]),
        "height": int(frames.shape[1]),
        "width": int(frames.shape[2]),
        "fps": int(fps),
    }


_CAMERA_VIEW_SPECS = (
    ("head_camera", "Head (fixed)"),
    ("left_camera", "Left wrist*"),
    ("right_camera", "Right wrist*"),
)


def _project_world_trajectory(points, camera_config):
    """Project world XYZ points with RoboTwin's OpenCV camera matrices."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    intrinsic = np.asarray(camera_config["intrinsic_cv"], dtype=np.float64)
    extrinsic = np.asarray(camera_config["extrinsic_cv"], dtype=np.float64)
    homogeneous = np.concatenate(
        [points, np.ones((points.shape[0], 1), dtype=np.float64)], axis=1
    )
    if extrinsic.shape == (4, 4):
        camera_points = (extrinsic @ homogeneous.T).T[:, :3]
    elif extrinsic.shape == (3, 4):
        camera_points = (extrinsic @ homogeneous.T).T
    else:
        raise ValueError(f"Unexpected camera extrinsic shape: {extrinsic.shape}")
    depth = camera_points[:, 2]
    pixels_h = (intrinsic @ camera_points.T).T
    pixels = pixels_h[:, :2] / np.maximum(depth[:, None], 1e-8)
    valid = np.isfinite(pixels).all(axis=1) & (depth > 1e-4)
    return pixels, valid


def _candidate_world_trajectories(action, init_eef_pose):
    action = np.asarray(action, dtype=np.float64).reshape(16, -1)
    init_eef_pose = np.asarray(init_eef_pose, dtype=np.float64)
    return {
        "left": action[0:3].T + init_eef_pose[None, 0:3],
        "right": action[8:11].T + init_eef_pose[None, 8:11],
    }


def _draw_polyline(draw, pixels, valid, color, width=3):
    indices = np.flatnonzero(valid)
    for left, right in zip(indices[:-1], indices[1:]):
        if right != left + 1:
            continue
        draw.line(
            [tuple(pixels[left]), tuple(pixels[right])],
            fill=color, width=width,
        )
    if indices.size:
        start = pixels[indices[0]]
        end = pixels[indices[-1]]
        radius = max(width + 1, 3)
        draw.ellipse(
            [start[0] - radius, start[1] - radius,
             start[0] + radius, start[1] + radius],
            outline=color, width=max(width, 2),
        )
        draw.rectangle(
            [end[0] - radius, end[1] - radius,
             end[0] + radius, end[1] + radius],
            fill=color,
        )


def _save_trajectory_overlay(anchor_raw, init_eef_pose, candidate_records,
                             path, title):
    """Overlay one or more candidate EEF paths on the anchor RGB views."""
    colors = (
        (0, 155, 225), (225, 70, 60), (30, 175, 95), (155, 80, 220),
        (235, 155, 20), (20, 180, 175), (210, 65, 155), (120, 175, 30),
    )
    panels = []
    for camera_name, view_label in _CAMERA_VIEW_SPECS:
        camera_config = anchor_raw["observation"][camera_name]
        panel = Image.fromarray(
            _video_to_uint8(np.asarray(camera_config["rgb"])[None])[0]
        )
        draw = ImageDraw.Draw(panel)
        draw.rectangle((0, 0, panel.width, 25), fill=(15, 18, 24))
        draw.text((8, 6), view_label, fill=(245, 245, 245))
        for record_index, record in enumerate(candidate_records):
            color = colors[record_index % len(colors)]
            paths = _candidate_world_trajectories(
                record["action"], init_eef_pose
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
                _draw_polyline(draw, pixels, in_frame, color, width=width)
            pixels, valid = _project_world_trajectory(paths["left"], camera_config)
            end_indices = np.flatnonzero(
                valid
                & (pixels[:, 0] >= 0) & (pixels[:, 0] < panel.width)
                & (pixels[:, 1] >= 26) & (pixels[:, 1] < panel.height)
            )
            if end_indices.size:
                endpoint = pixels[end_indices[-1]]
                draw.text(
                    (float(endpoint[0]) + 5, float(endpoint[1]) - 12),
                    f"{record['traceflow_repulsion_strength']:g}",
                    fill=color, stroke_width=2, stroke_fill=(0, 0, 0),
                )
        panels.append(panel)
    margin, header = 8, 54
    canvas = Image.new(
        "RGB",
        (sum(panel.width for panel in panels) + margin * (len(panels) - 1),
         max(panel.height for panel in panels) + header),
        (245, 247, 250),
    )
    header_draw = ImageDraw.Draw(canvas)
    header_draw.text((12, 9), title, fill=(22, 27, 34))
    header_draw.text(
        (12, 29),
        "circle=start, square=end; thick=left arm, thin=right arm; "
        "*wrist projection uses anchor camera pose",
        fill=(75, 82, 92),
    )
    offset = 0
    for panel in panels:
        canvas.paste(panel, (offset, header))
        offset += panel.width + margin
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=95)
    return str(path)


def _real_observation_frame(formatted_observation):
    """Place the three online RGB views side by side for execution videos."""
    keys = (
        "observation.images.cam_high",
        "observation.images.cam_left_wrist",
        "observation.images.cam_right_wrist",
    )
    views = []
    for key in keys:
        frame = np.asarray(formatted_observation[key])
        if frame.ndim != 3 or frame.shape[-1] != 3:
            raise ValueError(f"Expected RGB image for {key}, got {frame.shape}")
        if np.issubdtype(frame.dtype, np.floating):
            frame = frame.astype(np.float32)
            if frame.size and float(frame.max()) <= 1.01:
                frame = frame * 255.0
        views.append(np.clip(frame, 0, 255).astype(np.uint8))
    target_height = min(view.shape[0] for view in views)
    if any(view.shape[0] != target_height for view in views):
        # Camera configurations normally share a resolution.  Crop only as a
        # defensive fallback, avoiding a new image-processing dependency.
        views = [view[:target_height] for view in views]
    separator = np.full((target_height, 4, 3), 24, dtype=np.uint8)
    return np.concatenate(
        [views[0], separator, views[1], separator, views[2]], axis=1
    )


def _save_observation_frame(formatted_observation, path):
    """Save the same three-view composite used by a real-execution video."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_real_observation_frame(formatted_observation)).save(path)
    return str(path)


def _eef_world_positions(raw_observation):
    """Return the actually observed left/right EEF XYZ positions."""
    endpose = raw_observation["endpose"]
    return {
        "left": np.asarray(endpose["left_endpose"][:3], dtype=np.float64),
        "right": np.asarray(endpose["right_endpose"][:3], dtype=np.float64),
    }


def _execute_action_and_record(task_env, action, init_eef_pose, prompt,
                               frames, first_chunk=False,
                               stop_on_success=False,
                               eef_positions=None, contact_positions=None,
                               contact_actor_names=()):
    """Execute one [16,F,H] chunk and record one RGB frame per four actions."""
    action = np.asarray(action)
    if action.ndim != 3:
        raise ValueError(f"Expected action [C,F,H], got {action.shape}")
    start_frame = 1 if first_chunk else 0
    executed = 0
    captured = 0
    for frame_idx in range(start_frame, action.shape[1]):
        for action_idx in range(action.shape[2]):
            recovery._apply_robotwin_action(
                task_env, action[:, frame_idx, action_idx], init_eef_pose
            )
            executed += 1
            if contact_positions is not None and contact_actor_names:
                contacts = {}
                for actor_name in contact_actor_names:
                    points = task_env.get_gripper_actor_contact_position(actor_name)
                    if points:
                        contacts[actor_name] = [
                            np.asarray(point, dtype=np.float64).tolist()
                            for point in points
                        ]
                if contacts:
                    contact_positions.append({
                        "executed_action": int(executed),
                        "contacts": contacts,
                    })
            if executed % 4 == 0:
                raw_observation = task_env.get_obs()
                observation = recovery.format_obs(raw_observation, prompt)
                frames.append(_real_observation_frame(observation))
                if eef_positions is not None:
                    eef_positions.append(_eef_world_positions(raw_observation))
                captured += 1
            if stop_on_success and task_env.eval_success:
                return executed, captured, True
    return executed, captured, bool(task_env.eval_success)


def _execute_candidate_from_start(task_env, env_args, scene_seed, prompt,
                                  trusted_history, candidate_action,
                                  video_path, fps,
                                  expected_anchor_observation=None,
                                  diagnostic_dir=None,
                                  diagnostic_prefix=None,
                                  contact_actor_names=()):
    """Reset the simulator, replay the exact prefix, then execute a candidate."""
    task_env.close_env()
    task_env.setup_demo(
        now_ep_num=0, seed=scene_seed, is_test=True, **env_args
    )
    task_env.set_instruction(instruction=prompt)
    initial_raw = task_env.get_obs()
    init_eef_pose = np.asarray(
        initial_raw["endpose"]["left_endpose"]
        + [initial_raw["endpose"]["left_gripper"]]
        + initial_raw["endpose"]["right_endpose"]
        + [initial_raw["endpose"]["right_gripper"]],
        dtype=np.float64,
    )
    initial_observation = recovery.format_obs(initial_raw, prompt)
    frames = [_real_observation_frame(initial_observation)]
    prefix_actions = 0
    prefix_frames = 0
    for chunk_index, chunk in enumerate(trusted_history["chunks"]):
        executed, captured, _ = _execute_action_and_record(
            task_env,
            chunk["action"],
            init_eef_pose,
            prompt,
            frames,
            first_chunk=(chunk_index == 0),
            stop_on_success=False,
        )
        prefix_actions += executed
        prefix_frames += captured
    replayed_anchor = recovery.format_obs(task_env.get_obs(), prompt)
    candidate_eef_positions = [_eef_world_positions(task_env.get_obs())]
    candidate_contact_positions = []
    diagnostic_frames = {}
    if diagnostic_dir is not None:
        diagnostic_dir = Path(diagnostic_dir)
        prefix = diagnostic_prefix or Path(video_path).stem
        if expected_anchor_observation is not None:
            diagnostic_frames["prediction_anchor"] = _save_observation_frame(
                expected_anchor_observation,
                diagnostic_dir / "anchor_prediction.png",
            )
        diagnostic_frames["replayed_anchor"] = _save_observation_frame(
            replayed_anchor,
            diagnostic_dir / f"{prefix}_anchor_replayed.png",
        )
    anchor_replay = None
    if expected_anchor_observation is not None:
        anchor_replay = {
            "state": _difference_summary(
                expected_anchor_observation["observation.state"],
                replayed_anchor["observation.state"],
            ),
            "views": {
                key: _difference_summary(
                    expected_anchor_observation[key], replayed_anchor[key]
                )
                for key in (
                    "observation.images.cam_high",
                    "observation.images.cam_left_wrist",
                    "observation.images.cam_right_wrist",
                )
            },
        }
    candidate_frame_start = len(frames)
    candidate_actions, candidate_frames, success = _execute_action_and_record(
        task_env,
        candidate_action,
        init_eef_pose,
        prompt,
        frames,
        # At the physical task start, action frame 0 is the fixed conditioning
        # frame and must not be sent to the robot.  After a replayed prefix,
        # every candidate frame is executable.
        first_chunk=(len(trusted_history["chunks"]) == 0),
        stop_on_success=True,
        eef_positions=candidate_eef_positions,
        contact_positions=candidate_contact_positions,
        contact_actor_names=contact_actor_names,
    )
    if diagnostic_dir is not None and len(frames) > candidate_frame_start:
        first_candidate_path = (
            Path(diagnostic_dir) / f"{diagnostic_prefix or Path(video_path).stem}"
            "_first_candidate_observed.png"
        )
        Image.fromarray(frames[candidate_frame_start]).save(first_candidate_path)
        diagnostic_frames["first_candidate_observed"] = str(first_candidate_path)
    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(
        video_path, frames, fps=int(fps), macro_block_size=1
    )
    return {
        "path": str(video_path),
        "frames": int(len(frames)),
        "fps": int(fps),
        "views": ["head", "left_wrist", "right_wrist"],
        "sampling": "one frame per 4 low-level actions",
        "prefix_executed_actions": int(prefix_actions),
        "prefix_captured_frames": int(prefix_frames),
        "candidate_executed_actions": int(candidate_actions),
        "candidate_captured_frames": int(candidate_frames),
        "candidate_eef_positions": candidate_eef_positions,
        "candidate_contact_positions": candidate_contact_positions,
        "task_success": bool(success),
        "anchor_replay_comparison": anchor_replay,
        "diagnostic_frames": diagnostic_frames,
    }


def _difference_summary(first, second):
    first = np.asarray(first, dtype=np.float32)
    second = np.asarray(second, dtype=np.float32)
    if first.shape != second.shape:
        return {
            "same_shape": False,
            "first_shape": list(first.shape),
            "second_shape": list(second.shape),
        }
    delta = first - second
    first_flat = first.reshape(-1).astype(np.float64)
    second_flat = second.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(first_flat) * np.linalg.norm(second_flat)
    cosine = float(np.dot(first_flat, second_flat) / denom) if denom > 0 else None
    return {
        "same_shape": True,
        "exact_equal": bool(np.array_equal(first, second)),
        "mean_abs": float(np.mean(np.abs(delta))),
        "max_abs": float(np.max(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(np.square(delta)))),
        "cosine_similarity": cosine,
    }


def _candidate_comparison(left_index, right_index, candidates):
    left, right = candidates[left_index], candidates[right_index]
    return {
        "left": int(left["candidate_index"]),
        "right": int(right["candidate_index"]),
        "left_seed": int(left["sampling_seed"]),
        "right_seed": int(right["sampling_seed"]),
        "left_video_guidance_scale": float(left["video_guidance_scale"]),
        "right_video_guidance_scale": float(right["video_guidance_scale"]),
        "action": _difference_summary(left["action"], right["action"]),
        "latent": _difference_summary(left["latent"], right["latent"]),
    }


def _candidate_action_quality(action, reference_action):
    """Deployment-oriented action checks used before physical execution."""
    action = np.asarray(action, dtype=np.float32).reshape(16, -1)
    reference = np.asarray(reference_action, dtype=np.float32).reshape(16, -1)
    delta = action - reference
    pose_channels = [index for index in range(16) if index not in (7, 15)]
    pose = action[pose_channels]
    reference_pose = reference[pose_channels]
    jerk = np.diff(pose, n=2, axis=1)
    reference_jerk = np.diff(reference_pose, n=2, axis=1)
    jerk_mean = float(np.mean(np.abs(jerk))) if jerk.size else 0.0
    reference_jerk_mean = (
        float(np.mean(np.abs(reference_jerk))) if reference_jerk.size else 0.0
    )
    jerk_ratio = jerk_mean / max(reference_jerk_mean, 1e-8)
    quaternion_norms = np.concatenate([
        np.linalg.norm(action[3:7], axis=0),
        np.linalg.norm(action[11:15], axis=0),
    ])
    quaternion_max_error = float(np.max(np.abs(quaternion_norms - 1.0)))
    grippers = action[[7, 15]]
    return {
        "action_mae_from_failed_reference": float(np.mean(np.abs(delta))),
        "action_max_from_failed_reference": float(np.max(np.abs(delta))),
        "pose_jerk_mean": jerk_mean,
        "failed_reference_pose_jerk_mean": reference_jerk_mean,
        "pose_jerk_ratio": float(jerk_ratio),
        "quaternion_max_norm_error": quaternion_max_error,
        "quaternion_min_norm": float(quaternion_norms.min()),
        "gripper_min": float(grippers.min()),
        "gripper_max": float(grippers.max()),
    }


def _rank_traceflow_candidates(candidates, min_action_mae, max_action_mae,
                               max_jerk_ratio):
    """Reject invalid samples, then prefer maximum failure-set clearance."""
    missing_distance = [
        int(record["candidate_index"])
        for record in candidates
        if float(record.get("traceflow_repulsion_strength", 0.0)) > 0
        and record.get("traceflow", {}).get(
            "final_failure_nearest_rms"
        ) is None
    ]
    if missing_distance:
        raise RuntimeError(
            "Policy server did not return TraceFlow final failure-distance "
            f"metrics for candidates {missing_distance}. Restart the updated "
            "wan_va_server.py before running candidate selection. The old "
            "server cannot provide normalized failure-bank distances."
        )
    reference = candidates[0]["action"]
    ranked = []
    for record in candidates:
        strength = float(record.get("traceflow_repulsion_strength", 0.0))
        quality = _candidate_action_quality(record["action"], reference)
        reasons = []
        if strength <= 0:
            reasons.append("not_a_repel_candidate")
        if quality["action_mae_from_failed_reference"] < min_action_mae:
            reasons.append("insufficient_action_change")
        if quality["action_mae_from_failed_reference"] > max_action_mae:
            reasons.append("excessive_action_change")
        if quality["pose_jerk_ratio"] > max_jerk_ratio:
            reasons.append("excessive_pose_jerk")
        # RobotWin normalizes each quaternion immediately before execution.
        # A non-unit raw quaternion is therefore diagnostic only; reject just
        # the degenerate case that cannot be normalized safely.
        if quality["quaternion_min_norm"] < 1e-6:
            reasons.append("degenerate_quaternion")
        if quality["gripper_min"] < -0.1 or quality["gripper_max"] > 1.1:
            reasons.append("gripper_out_of_range")
        traceflow = record.get("traceflow", {})
        failure_distance = traceflow.get("final_failure_set_clearance_rms")
        if failure_distance is None:
            reasons.append("missing_failure_distribution_distance")
        record["selection"] = {
            "eligible": not reasons,
            "rejection_reasons": reasons,
            "failure_nearest_rms_normalized": (
                float(failure_distance)
                if failure_distance is not None else None
            ),
            "quality": quality,
            "rank": None,
        }
        if not reasons:
            ranked.append(record)
    ranked.sort(key=lambda item: (
        -item["selection"]["failure_nearest_rms_normalized"],
        item["candidate_index"],
    ))
    for rank, record in enumerate(ranked, start=1):
        record["selection"]["rank"] = rank
    return ranked


def _cache_summary(model):
    return recovery._validated_cache_summary(
        model.infer({"debug_cache_summary": True})
    )


def _execute_anchor_prefix(task_env, model, prompt, anchor_chunks,
                           video_guidance_scale, action_guidance_scale):
    initial_raw = task_env.get_obs()
    init_eef_pose = np.asarray(
        initial_raw["endpose"]["left_endpose"]
        + [initial_raw["endpose"]["left_gripper"]]
        + initial_raw["endpose"]["right_endpose"]
        + [initial_raw["endpose"]["right_gripper"]],
        dtype=np.float64,
    )
    initial_obs = recovery.format_obs(initial_raw, prompt)
    model.infer({"reset": True, "prompt": prompt})
    ret = model.infer({
        "obs": initial_obs,
        "prompt": prompt,
        "video_guidance_scale": video_guidance_scale,
        "action_guidance_scale": action_guidance_scale,
    })

    trusted_history = {
        "version": 3,
        "prompt": prompt,
        "chunks": [],
        "vae_warmup_observation_chunks": [
            [recovery._visual_only_observation(initial_obs)]
        ],
    }
    latest_observation = initial_obs
    first = True
    for chunk_idx in range(anchor_chunks):
        action = np.asarray(ret["action"]).copy()
        if action.ndim != 3 or action.shape[2] % 4:
            raise ValueError(f"Unexpected action shape: {action.shape}")
        action_per_observation = action.shape[2] // 4
        start_idx = 1 if first else 0
        key_frames = []
        for frame_idx in range(start_idx, action.shape[1]):
            for action_idx in range(action.shape[2]):
                if task_env.eval_success:
                    raise RuntimeError(
                        "Task succeeded before the requested anchor; use fewer "
                        "--anchor-chunks or another --seed."
                    )
                recovery._apply_robotwin_action(
                    task_env, action[:, frame_idx, action_idx], init_eef_pose
                )
                if (action_idx + 1) % action_per_observation == 0:
                    key_frames.append(recovery.format_obs(task_env.get_obs(), prompt))
        if not key_frames:
            raise RuntimeError("No observations were collected for the anchor chunk.")
        commit = model.infer({
            "obs": key_frames,
            "state": action,
            "compute_kv_cache": True,
            "return_committed_latent": True,
            "imagine": False,
        })
        trusted_history["chunks"].append({
            "chunk_idx": int(chunk_idx),
            "action": action,
            "committed_latent": recovery._validated_committed_latent(commit),
        })
        trusted_history["vae_warmup_observation_chunks"].append([
            recovery._visual_only_observation(frame) for frame in key_frames
        ])
        latest_observation = key_frames[-1]
        first = False
        if chunk_idx + 1 < anchor_chunks:
            ret = model.infer({
                "obs": latest_observation,
                "prompt": prompt,
                "video_guidance_scale": video_guidance_scale,
                "action_guidance_scale": action_guidance_scale,
            })
    return latest_observation, trusted_history, init_eef_pose


def _resample_action_time(action, source_positions, max_source_index=None):
    """Interpolate a [C,F,H] compact action chunk along its flattened time."""
    action = np.asarray(action, dtype=np.float32)
    channels, frames, actions_per_frame = action.shape
    flat = action.reshape(channels, frames * actions_per_frame)
    max_source_index = (
        flat.shape[1] - 1
        if max_source_index is None
        else min(int(max_source_index), flat.shape[1] - 1)
    )
    source_positions = np.clip(
        np.asarray(source_positions, dtype=np.float32), 0, max_source_index
    )
    left = np.floor(source_positions).astype(np.int64)
    right = np.minimum(left + 1, flat.shape[1] - 1)
    weight = (source_positions - left)[None]
    result = flat[:, left] * (1.0 - weight) + flat[:, right] * weight
    return result.reshape(action.shape).astype(action.dtype, copy=False)


def _build_structured_failure_bank(failed_action, bank_size,
                                   prefix_action_count=0):
    """Expand one failed chunk into behavior-preserving temporal variants.

    Duplicating a center has no effect on a KDE.  These variants instead make
    a local tube around the observed failed execution using small temporal
    shifts and speed warps.  They deliberately avoid independent per-element
    noise, which would describe arbitrary motor jitter rather than the same
    failed behavior.
    """
    reference = np.asarray(failed_action, dtype=np.float32)
    if reference.ndim != 3:
        raise ValueError(
            f"Expected failed action [C,F,H], got {reference.shape}"
        )
    bank_size = max(int(bank_size), 1)
    total_steps = reference.shape[1] * reference.shape[2]
    effective_prefix_count = (
        total_steps if int(prefix_action_count) == 0
        else min(int(prefix_action_count), total_steps)
    )
    if effective_prefix_count < 1:
        raise ValueError("Failure prefix must contain at least one action")
    base = np.arange(total_steps, dtype=np.float32)
    transforms = [
        ("reference", base),
        ("shift_m1", base - 1.0),
        ("shift_p1", base + 1.0),
        ("shift_m2", base - 2.0),
        ("shift_p2", base + 2.0),
        ("speed_0p90", base * 0.90),
        ("speed_1p10", base * 1.10),
        ("speed_0p95_shift_p1", base * 0.95 + 1.0),
        ("speed_1p05_shift_m1", base * 1.05 - 1.0),
    ]
    bank, names = [], []
    for name, positions in transforms[:bank_size]:
        # The suffix was never executed and is censored.  Temporal transforms
        # may therefore draw only from the observed prefix; the server mask
        # prevents the padded suffix from contributing to guidance.
        bank.append(_resample_action_time(
            reference,
            positions,
            max_source_index=effective_prefix_count - 1,
        ))
        names.append(name)
    return bank, names


def _nearest_failure_action_mae(action, failed_actions):
    """Return the nearest full-trajectory MAE, or None for an empty bank."""
    if not failed_actions:
        return None
    candidate = np.asarray(action, dtype=np.float32)
    return float(min(
        np.mean(np.abs(candidate - np.asarray(failed, dtype=np.float32)))
        for failed in failed_actions
    ))


def _traceflow_channel_weights(translation_weight, rotation_weight):
    """Compact RobotWin layout: xyz, quaternion, gripper for each arm."""
    arm = [float(translation_weight)] * 3 + [float(rotation_weight)] * 4 + [0.0]
    return arm + arm


def _run_iterative_recovery_simulation(
        task_env, env_args, model, scene_seed, prompt, latest_observation,
        trusted_history, init_eef_pose, anchor_raw_observation, anchor_summary,
        output_dir, sampling_seed, recovery_rounds, recovery_strength,
        recovery_strength_increment, recovery_strength_max,
        video_guidance_scale, action_guidance_scale, decode_latent, video_fps,
        save_arrays, traceflow_sigma, traceflow_cap_ratio,
        traceflow_active_fraction, traceflow_vary_video_seed,
        traceflow_vary_action_seed,
        min_traceflow_negative_bank_size, traceflow_temporal_smoothing_kernel,
        failure_history_mode,
        traceflow_prefix_action_count, traceflow_translation_weight,
        traceflow_rotation_weight, min_failure_clearance,
        resample_attempts):
    """Simulate repeated recovery from one immutable policy/environment anchor.

    Round zero executes the original candidate. Depending on
    ``failure_history_mode``, later rounds repel either every preceding failed
    candidate (``all``) or only the round-zero failure (``initial``).
    """
    records = []
    failed_actions = []
    if failure_history_mode not in {"all", "initial"}:
        raise ValueError(
            "failure_history_mode must be either 'all' or 'initial'"
        )
    cache_preserved = True
    previous_selected_clearance = None
    total_rounds = int(recovery_rounds) + 1
    for round_index in range(total_rounds):
        is_original = round_index == 0
        round_strength = 0.0 if is_original else min(
            float(recovery_strength_max),
            float(recovery_strength)
            + (round_index - 1) * float(recovery_strength_increment),
        )
        negative_bank, negative_names = [], []
        variants_per_failed_trajectory = []
        repelled_failure_indices = []
        if not is_original:
            repelled_failure_indices = (
                list(range(len(failed_actions)))
                if failure_history_mode == "all" else [0]
            )
            repelled_failed_actions = [
                failed_actions[index] for index in repelled_failure_indices
            ]
            # Keep exactly max(min_bank_size, failure_count) centers. Allocate
            # them as evenly as possible, giving remainder variants to recent
            # failures. With min=8: [8], [4,4], [2,3,3], [2,2,2,2], ...,
            # and eventually one exact center per failure.
            failure_count = len(repelled_failed_actions)
            target_bank_size = max(
                int(min_traceflow_negative_bank_size), failure_count
            )
            base_variants, remainder = divmod(
                target_bank_size, failure_count
            )
            variants_per_failed_trajectory = [
                base_variants + int(
                    remainder > 0 and failure_index >= failure_count - remainder
                )
                for failure_index in range(failure_count)
            ]
            for local_failure_index, failed_action in enumerate(
                    repelled_failed_actions):
                failure_index = repelled_failure_indices[local_failure_index]
                bank, names = _build_structured_failure_bank(
                    failed_action,
                    variants_per_failed_trajectory[local_failure_index],
                    traceflow_prefix_action_count,
                )
                negative_bank.extend(bank)
                negative_names.extend([
                    f"failure_{failure_index:02d}/{name}" for name in names
                ])
        required_clearance = None if is_original else max(
            float(min_failure_clearance),
            (
                1.1 * float(previous_selected_clearance)
                if previous_selected_clearance is not None else 0.0
            ),
        )
        attempts = []
        selected = None
        attempt_limit = 1 if is_original else max(int(resample_attempts), 1)
        for attempt_index in range(attempt_limit):
            seed_offset = round_index + attempt_index * total_rounds
            video_seed = int(
                sampling_seed + seed_offset
                if traceflow_vary_video_seed and not is_original
                else sampling_seed
            )
            action_seed = int(
                sampling_seed + seed_offset
                if traceflow_vary_action_seed and not is_original
                else sampling_seed
            )
            request = {
                "obs": latest_observation,
                "prompt": prompt,
                "sampling_seed": int(sampling_seed),
                "video_sampling_seed": video_seed,
                "action_sampling_seed": action_seed,
                "decode_latent": bool(decode_latent),
                "video_guidance_scale": float(video_guidance_scale),
                "action_guidance_scale": float(action_guidance_scale),
            }
            if not is_original:
                request.update({
                    "traceflow_negative_actions": negative_bank,
                    "traceflow_negative_group_sizes": variants_per_failed_trajectory,
                    "traceflow_repulsion_strength": float(round_strength),
                    "traceflow_sigma": float(traceflow_sigma),
                    "traceflow_cap_ratio": float(traceflow_cap_ratio),
                    "traceflow_active_fraction": float(traceflow_active_fraction),
                    "traceflow_temporal_smoothing_kernel": int(
                        traceflow_temporal_smoothing_kernel
                    ),
                    "traceflow_prefix_action_count": int(
                        traceflow_prefix_action_count
                    ),
                    "traceflow_action_channel_weights": (
                        _traceflow_channel_weights(
                            traceflow_translation_weight,
                            traceflow_rotation_weight,
                        )
                    ),
                })
            ret = model.infer(request)
            action = np.asarray(ret["action"])
            latent = np.asarray(ret["latent"])
            traceflow = ret.get("traceflow", {"enabled": False})
            clearance = traceflow.get("final_failure_set_clearance_rms")
            if not is_original and clearance is None:
                raise RuntimeError(
                    "Policy server did not return weighted TraceFlow clearance. "
                    "Restart the updated wan_va_server.py."
                )
            meets_clearance = bool(
                is_original or float(clearance) >= float(required_clearance)
            )
            attempt = {
                "attempt": int(attempt_index + 1),
                "video_sampling_seed": int(video_seed),
                "action_sampling_seed": int(action_seed),
                "failure_set_clearance_rms": (
                    None if clearance is None else float(clearance)
                ),
                "required_clearance_rms": required_clearance,
                "meets_clearance": meets_clearance,
            }
            attempts.append(attempt)
            recovery._validated_ack(
                model.infer({"clear_pred_cache": True}), "clear_pred_cache"
            )
            preserved = recovery._nested_exact_equal(
                anchor_summary, _cache_summary(model)
            )
            attempt["anchor_cache_preserved_after_clear"] = bool(preserved)
            cache_preserved = cache_preserved and preserved
            candidate = {
                "ret": ret,
                "action": action,
                "latent": latent,
                "clearance": clearance,
                "attempt_index": attempt_index,
                "video_seed": video_seed,
                "action_seed": action_seed,
                "preserved": preserved,
            }
            if (
                selected is None
                or float(clearance or -np.inf)
                > float(selected["clearance"] or -np.inf)
            ):
                selected = candidate
            print(
                f"recovery round={round_index} sample_attempt={attempt_index + 1}/"
                f"{attempt_limit} clearance={clearance} "
                f"required={required_clearance} accepted={meets_clearance}"
            )
        ret = selected["ret"]
        action = selected["action"]
        latent = selected["latent"]
        video_seed = selected["video_seed"]
        action_seed = selected["action_seed"]
        selected_clearance = selected["clearance"]
        clearance_requirement_met = bool(
            is_original
            or float(selected_clearance) >= float(required_clearance)
        )
        if not is_original:
            previous_selected_clearance = float(selected_clearance)
        nearest_failure_action_mae = _nearest_failure_action_mae(
            action, failed_actions
        )
        duplicate_failure_candidate = bool(
            nearest_failure_action_mae is not None
            and nearest_failure_action_mae <= 1e-6
        )
        stem = (
            "recovery_round_00_original" if is_original else
            f"recovery_round_{round_index:02d}_repel_{round_strength:g}"
        ).replace(".", "p")
        record = {
            "round": int(round_index),
            "kind": "original" if is_original else "recovery",
            "traceflow_repulsion_strength": (
                float(round_strength)
            ),
            "simulated_failed_trajectories_before": int(len(failed_actions)),
            "failure_history_mode": failure_history_mode,
            "repelled_failure_indices": repelled_failure_indices,
            "repelled_failure_trajectory_count": int(
                len(repelled_failure_indices)
            ),
            "variants_per_failed_trajectory": (
                variants_per_failed_trajectory
            ),
            "negative_bank_size": int(len(negative_bank)),
            "negative_group_sizes": variants_per_failed_trajectory,
            "negative_bank_transforms": negative_names,
            "sampling_seed": int(sampling_seed),
            "video_sampling_seed": int(
                ret.get("video_sampling_seed", video_seed)
            ),
            "action_sampling_seed": int(
                ret.get("action_sampling_seed", action_seed)
            ),
            "traceflow": ret.get("traceflow", {"enabled": False}),
            "sampling_attempts": attempts,
            "selected_sampling_attempt": int(selected["attempt_index"] + 1),
            "required_failure_set_clearance_rms": required_clearance,
            "selected_failure_set_clearance_rms": selected_clearance,
            "clearance_requirement_met": clearance_requirement_met,
            "nearest_failure_action_mae": nearest_failure_action_mae,
            "duplicate_failure_candidate": duplicate_failure_candidate,
            "action_shape": list(action.shape),
            "latent_shape": list(latent.shape),
            "action_sha256": _array_digest(action),
            "latent_sha256": _array_digest(latent),
            "action": action,
            "latent": latent,
            "file_stem": stem,
        }
        record["trajectory_overlay"] = _save_trajectory_overlay(
            anchor_raw_observation,
            init_eef_pose,
            [record],
            output_dir / f"{stem}_trajectory_overlay.jpg",
            f"Recovery round {round_index} | "
            f"failed history {len(failed_actions)}",
        )
        if decode_latent:
            if ret.get("video") is None:
                raise RuntimeError(
                    "Policy server returned no decoded video although "
                    "decode_latent=True. Restart the updated Wan VA server."
                )
            record["predicted_video"] = _save_predicted_video(
                ret["video"], output_dir / f"{stem}_predicted.mp4", video_fps
            )
        if save_arrays:
            np.save(output_dir / f"{stem}_action.npy", action)
            np.save(output_dir / f"{stem}_latent.npy", latent)
            if decode_latent and ret.get("video") is not None:
                np.save(
                    output_dir / f"{stem}_video.npy", np.asarray(ret["video"])
                )
        record["anchor_cache_preserved_after_clear"] = bool(
            selected["preserved"]
        )
        print(
            f"recovery round={round_index}/{recovery_rounds} "
            f"kind={record['kind']} failures_before={len(failed_actions)} "
            f"negative_centers={len(negative_bank)} "
            f"strength={record['traceflow_repulsion_strength']:g} "
            f"nearest_failure_mae={nearest_failure_action_mae} "
            f"clearance={selected_clearance} "
            f"clearance_ok={clearance_requirement_met} "
            f"cache_preserved={selected['preserved']}"
        )
        if duplicate_failure_candidate:
            # The bank, seed, and anchor would all remain unchanged after
            # rejecting this duplicate, so every following deterministic round
            # would reproduce it.  Do not execute the same failed action again.
            record["real_execution_video"] = None
            record["added_to_simulated_failure_history"] = False
            record["stop_reason"] = "duplicate_failure_candidate"
            records.append(record)
            print(
                f"recovery round={round_index}: candidate duplicates an "
                "existing failed trajectory; stop before real execution"
            )
            break
        record["real_execution_video"] = _execute_candidate_from_start(
            task_env=task_env,
            env_args=env_args,
            scene_seed=scene_seed,
            prompt=prompt,
            trusted_history=trusted_history,
            candidate_action=action,
            video_path=output_dir / f"{stem}_real.mp4",
            fps=video_fps,
            expected_anchor_observation=latest_observation,
        )
        records.append(record)
        if record["real_execution_video"]["task_success"]:
            record["stop_reason"] = "full_task_success"
            print(f"recovery round={round_index}: full task success; stop")
            break
        # This is an explicit simulation assumption, not an automatically
        # observed local recovery-failure label.
        record["added_to_simulated_failure_history"] = True
        failed_actions.append(action.copy())

    comparison_path = _save_trajectory_overlay(
        anchor_raw_observation,
        init_eef_pose,
        records,
        output_dir / "all_recovery_rounds_trajectory_overlay.jpg",
        "Original and cumulative-failure recovery rounds",
    )
    report = {
        "mode": "iterative_recovery_simulation",
        "instruction": prompt,
        "scene_seed": int(scene_seed),
        "requested_recovery_rounds": int(recovery_rounds),
        "completed_recovery_rounds": int(max(len(records) - 1, 0)),
        "recovery_strength_start": float(recovery_strength),
        "recovery_strength_increment": float(recovery_strength_increment),
        "recovery_strength_max": float(recovery_strength_max),
        "traceflow_vary_video_seed": bool(traceflow_vary_video_seed),
        "traceflow_vary_action_seed": bool(traceflow_vary_action_seed),
        "failure_history_mode": failure_history_mode,
        "min_traceflow_negative_bank_size": int(
            min_traceflow_negative_bank_size
        ),
        "traceflow_action_channel_weights": _traceflow_channel_weights(
            traceflow_translation_weight, traceflow_rotation_weight
        ),
        "minimum_failure_set_clearance_rms": float(min_failure_clearance),
        "maximum_resample_attempts": int(resample_attempts),
        "round_zero_is_original_candidate": True,
        "failure_history_semantics": (
            "All preceding candidates are recorded as simulated failures, "
            + (
                "and every recorded failure enters the repulsion bank."
                if failure_history_mode == "all" else
                "but only the round-zero failure enters the repulsion bank."
            )
        ),
        "trajectory_comparison": comparison_path,
        "all_anchor_cache_preserved": bool(cache_preserved),
        "rounds": [
            {key: value for key, value in record.items()
             if key not in {"action", "latent"}}
            for record in records
        ],
    }
    report_path = output_dir / "iterative_recovery_report.json"
    _write_json(report, report_path)
    print(json.dumps({
        "mode": report["mode"],
        "completed_rounds": len(records),
        "all_anchor_cache_preserved": cache_preserved,
        "report": str(report_path),
    }, indent=2))
    return report


def run_candidate_seed_test(task_name, task_env, env_args, model, scene_seed,
                            anchor_chunks, candidate_count, sampling_seed,
                            output_dir, prompt_split="seen",
                            video_guidance_scale=5.0,
                            action_guidance_scale=1.0,
                            save_arrays=False, decode_latent=True,
                            video_fps=10, guidance_scales=None,
                            traceflow_strengths=None, traceflow_sigma=1.0,
                            traceflow_cap_ratio=0.2,
                            traceflow_active_fraction=0.5,
                            traceflow_vary_video_seed=True,
                            traceflow_vary_action_seed=True,
                            min_traceflow_negative_bank_size=8,
                            traceflow_failure_history_mode="all",
                            traceflow_temporal_smoothing_kernel=5,
                            traceflow_prefix_action_count=0,
                            candidate_min_action_mae=0.001,
                            candidate_max_action_mae=0.2,
                            candidate_max_jerk_ratio=20.0,
                            candidate_execution_limit=0,
                            traceflow_translation_weight=1.0,
                            traceflow_rotation_weight=0.25,
                            candidate_min_failure_clearance=0.10,
                            candidate_resample_attempts=3,
                            recovery_rounds=1,
                            recovery_strength=0.22,
                            recovery_strength_increment=0.06,
                            recovery_strength_max=0.40,
                            execute_candidates=True):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env_args["eval_mode"] = True

    # Match normal evaluation: first verify that this scene has a valid expert demo.
    task_env.setup_demo(now_ep_num=0, seed=scene_seed, is_test=True, **env_args)
    try:
        episode_info = task_env.play_once()
        expert_valid = bool(task_env.plan_success and task_env.check_success())
    finally:
        task_env.close_env()
    if not expert_valid:
        raise RuntimeError(
            f"Seed {scene_seed} has no valid expert demonstration; choose another --seed."
        )

    task_env.setup_demo(now_ep_num=0, seed=scene_seed, is_test=True, **env_args)
    descriptions = recovery.generate_episode_descriptions(
        task_name, [episode_info["info"]], 1
    )
    prompt = descriptions[0][prompt_split][0]
    task_env.set_instruction(instruction=prompt)

    try:
        latest_observation, trusted_history, init_eef_pose = _execute_anchor_prefix(
            task_env, model, prompt, anchor_chunks,
            video_guidance_scale, action_guidance_scale,
        )
        # This is the calibrated raw observation underlying
        # `latest_observation`, retained by RoboTwin's get_obs().
        anchor_raw_observation = task_env.now_obs
        anchor_summary = _cache_summary(model)
        with (output_dir / "trusted_history.pkl").open("wb") as handle:
            pickle.dump(trusted_history, handle, protocol=pickle.HIGHEST_PROTOCOL)

        if recovery_rounds > 0:
            if not execute_candidates:
                raise ValueError(
                    "Iterative recovery simulation requires real execution; "
                    "remove --no-execute-candidates or set --recovery-round 0."
                )
            return _run_iterative_recovery_simulation(
                task_env=task_env,
                env_args=env_args,
                model=model,
                scene_seed=scene_seed,
                prompt=prompt,
                latest_observation=latest_observation,
                trusted_history=trusted_history,
                init_eef_pose=init_eef_pose,
                anchor_raw_observation=anchor_raw_observation,
                anchor_summary=anchor_summary,
                output_dir=output_dir,
                sampling_seed=sampling_seed,
                recovery_rounds=recovery_rounds,
                recovery_strength=recovery_strength,
                recovery_strength_increment=recovery_strength_increment,
                recovery_strength_max=recovery_strength_max,
                video_guidance_scale=video_guidance_scale,
                action_guidance_scale=action_guidance_scale,
                decode_latent=decode_latent,
                video_fps=video_fps,
                save_arrays=save_arrays,
                traceflow_sigma=traceflow_sigma,
                traceflow_cap_ratio=traceflow_cap_ratio,
                traceflow_active_fraction=traceflow_active_fraction,
                traceflow_vary_video_seed=traceflow_vary_video_seed,
                traceflow_vary_action_seed=traceflow_vary_action_seed,
                min_traceflow_negative_bank_size=(
                    min_traceflow_negative_bank_size
                ),
                failure_history_mode=traceflow_failure_history_mode,
                traceflow_temporal_smoothing_kernel=(
                    traceflow_temporal_smoothing_kernel
                ),
                traceflow_prefix_action_count=traceflow_prefix_action_count,
                traceflow_translation_weight=traceflow_translation_weight,
                traceflow_rotation_weight=traceflow_rotation_weight,
                min_failure_clearance=candidate_min_failure_clearance,
                resample_attempts=candidate_resample_attempts,
            )

        guidance_scales = (
            [float(video_guidance_scale)] if guidance_scales is None
            else [float(value) for value in guidance_scales]
        )
        if not guidance_scales or any(value <= 0 for value in guidance_scales):
            raise ValueError("guidance_scales must contain positive values")

        traceflow_mode = traceflow_strengths is not None
        if traceflow_mode:
            traceflow_strengths = [float(value) for value in traceflow_strengths]
            if not traceflow_strengths or traceflow_strengths[0] != 0.0:
                raise ValueError("traceflow strengths must start with 0.0")
            if any(value < 0 for value in traceflow_strengths):
                raise ValueError("traceflow strengths must be non-negative")
            # Keep seed and anchor exactly fixed. Candidate zero becomes the
            # failed action window; all later candidates are repelled from it.
            seeds = [int(sampling_seed)] * len(traceflow_strengths)
        else:
            # The final repeated base seed in each guidance group is its
            # deterministic control.
            seeds = [int(sampling_seed + index) for index in range(candidate_count)]
            seeds.append(int(sampling_seed))
        candidates = []
        cache_preserved = True
        guidance_groups = []
        for guidance_index, guidance in enumerate(guidance_scales):
            group_indices = []
            failed_reference_action = None
            failed_negative_bank = None
            failed_negative_bank_transforms = None
            guidance_tag = str(guidance).replace(".", "p")
            for local_index, seed in enumerate(seeds):
                candidate_idx = len(candidates)
                request = {
                    "obs": latest_observation,
                    "prompt": prompt,
                    "sampling_seed": seed,
                    "decode_latent": bool(decode_latent),
                    "video_guidance_scale": guidance,
                    "action_guidance_scale": action_guidance_scale,
                }
                repulsion_strength = (
                    traceflow_strengths[local_index] if traceflow_mode else 0.0
                )
                video_seed = int(seed)
                action_seed = int(seed)
                if traceflow_mode:
                    action_seed = int(sampling_seed)
                    # Keep candidates 0 and 1 as an exact deterministic
                    # control. Positive-repulsion candidates receive a new
                    # imagined video while reusing the same action noise.
                    if traceflow_vary_video_seed and local_index >= 2:
                        video_seed = int(sampling_seed + local_index - 1)
                    else:
                        video_seed = int(sampling_seed)
                    request.update({
                        "video_sampling_seed": video_seed,
                        "action_sampling_seed": action_seed,
                    })
                if traceflow_mode and failed_reference_action is not None:
                    request.update({
                        "traceflow_negative_actions": failed_negative_bank,
                        "traceflow_negative_group_sizes": [
                            len(failed_negative_bank)
                        ],
                        "traceflow_repulsion_strength": repulsion_strength,
                        "traceflow_sigma": float(traceflow_sigma),
                        "traceflow_cap_ratio": float(traceflow_cap_ratio),
                        "traceflow_active_fraction": float(traceflow_active_fraction),
                        "traceflow_temporal_smoothing_kernel": int(
                            traceflow_temporal_smoothing_kernel
                        ),
                        "traceflow_prefix_action_count": int(
                            traceflow_prefix_action_count
                        ),
                        "traceflow_action_channel_weights": (
                            _traceflow_channel_weights(
                                traceflow_translation_weight,
                                traceflow_rotation_weight,
                            )
                        ),
                    })
                ret = model.infer(request)
                action = np.asarray(ret["action"])
                latent = np.asarray(ret["latent"])
                if traceflow_mode and failed_reference_action is None:
                    failed_reference_action = action.copy()
                    (
                        failed_negative_bank,
                        failed_negative_bank_transforms,
                    ) = _build_structured_failure_bank(
                        failed_reference_action,
                        min_traceflow_negative_bank_size,
                        traceflow_prefix_action_count,
                    )
                record = {
                    "candidate_index": int(candidate_idx),
                    "guidance_group_index": int(guidance_index),
                    "guidance_local_index": int(local_index),
                    "sampling_seed": int(seed),
                    "video_sampling_seed": int(
                        ret.get("video_sampling_seed", video_seed)
                    ),
                    "action_sampling_seed": int(
                        ret.get("action_sampling_seed", action_seed)
                    ),
                    "video_guidance_scale": float(
                        ret.get("video_guidance_scale", guidance)
                    ),
                    "action_guidance_scale": float(
                        ret.get("action_guidance_scale", action_guidance_scale)
                    ),
                    "traceflow_repulsion_strength": float(repulsion_strength),
                    "traceflow": ret.get("traceflow", {"enabled": False}),
                    "traceflow_negative_bank_size": int(
                        len(failed_negative_bank or [])
                    ),
                    "traceflow_negative_bank_transforms": (
                        failed_negative_bank_transforms
                    ),
                    "action_shape": list(action.shape),
                    "latent_shape": list(latent.shape),
                    "action_sha256": _array_digest(action),
                    "latent_sha256": _array_digest(latent),
                    "action": action,
                    "latent": latent,
                }
                traceflow_tag = str(repulsion_strength).replace(".", "p")
                stem = (
                    f"candidate_g{guidance_tag}_{local_index:02d}_seed_{seed}"
                    f"_repel_{traceflow_tag}"
                )
                record["file_stem"] = stem
                record["trajectory_overlay"] = _save_trajectory_overlay(
                    anchor_raw_observation,
                    init_eef_pose,
                    [record],
                    output_dir / f"{stem}_trajectory_overlay.jpg",
                    f"Candidate {candidate_idx} | TraceFlow {repulsion_strength:g}",
                )
                if decode_latent:
                    if ret.get("video") is None:
                        raise RuntimeError(
                            "Policy server returned no decoded video although "
                            "decode_latent=True. Restart the updated Wan VA server."
                        )
                    record["predicted_video"] = _save_predicted_video(
                        ret["video"], output_dir / f"{stem}_predicted.mp4", video_fps
                    )
                if save_arrays:
                    np.save(output_dir / f"{stem}_action.npy", action)
                    np.save(output_dir / f"{stem}_latent.npy", latent)
                    if decode_latent and ret.get("video") is not None:
                        np.save(output_dir / f"{stem}_video.npy", np.asarray(ret["video"]))

                recovery._validated_ack(
                    model.infer({"clear_pred_cache": True}), "clear_pred_cache"
                )
                preserved = recovery._nested_exact_equal(
                    anchor_summary, _cache_summary(model)
                )
                record["anchor_cache_preserved_after_clear"] = bool(preserved)
                cache_preserved = cache_preserved and preserved
                candidates.append(record)
                group_indices.append(candidate_idx)
                print(
                    f"candidate={candidate_idx} guidance={guidance:g} seed={seed} "
                    f"video_seed={video_seed} action_seed={action_seed} "
                    f"repulsion={repulsion_strength:g} "
                    f"action={record['action_sha256'][:12]} "
                    f"latent={record['latent_sha256'][:12]} "
                    f"cache_preserved={preserved}"
                )

            comparisons = [
                _candidate_comparison(group_indices[left], group_indices[right], candidates)
                for left in range(len(group_indices))
                for right in range(left + 1, len(group_indices))
            ]
            repeat_comparison = _candidate_comparison(
                group_indices[0],
                group_indices[1] if traceflow_mode else group_indices[-1],
                candidates,
            )
            different_seed = [
                item for item in comparisons
                if item["left_seed"] != item["right_seed"]
            ]
            guidance_groups.append({
                "video_guidance_scale": float(guidance),
                "candidate_indices": group_indices,
                "traceflow_repulsion_strengths": (
                    traceflow_strengths if traceflow_mode else None
                ),
                "same_seed_repeat": repeat_comparison,
                "reference_to_all_comparisons": (
                    [
                        _candidate_comparison(
                            group_indices[0], index, candidates
                        )
                        for index in group_indices[1:]
                    ] if traceflow_mode else None
                ),
                "different_seed_all_actions_differ": bool(
                    different_seed and all(
                        not item["action"]["exact_equal"] for item in different_seed
                    )
                ),
                "different_seed_all_latents_differ": bool(
                    different_seed and all(
                        not item["latent"]["exact_equal"] for item in different_seed
                    )
                ),
                "within_guidance_pairwise_comparisons": comparisons,
            })

        cross_guidance = []
        group_size = len(seeds)
        for left_group in range(len(guidance_scales)):
            for right_group in range(left_group + 1, len(guidance_scales)):
                for seed_index in range(group_size):
                    cross_guidance.append(_candidate_comparison(
                        left_group * group_size + seed_index,
                        right_group * group_size + seed_index,
                        candidates,
                    ))
        trajectory_comparison_path = _save_trajectory_overlay(
            anchor_raw_observation,
            init_eef_pose,
            candidates,
            output_dir / "all_candidates_trajectory_overlay.jpg",
            "All candidate EEF trajectories at the shared anchor",
        )
        if traceflow_mode:
            ranked_candidates = _rank_traceflow_candidates(
                candidates,
                min_action_mae=float(candidate_min_action_mae),
                max_action_mae=float(candidate_max_action_mae),
                max_jerk_ratio=float(candidate_max_jerk_ratio),
            )
        else:
            ranked_candidates = list(candidates)
            for rank, record in enumerate(ranked_candidates, start=1):
                record["selection"] = {
                    "eligible": True,
                    "rejection_reasons": [],
                    "quality": None,
                    "rank": rank,
                }
        if candidate_execution_limit > 0:
            execution_candidates = ranked_candidates[:candidate_execution_limit]
        else:
            execution_candidates = ranked_candidates
        print("candidate execution ranking:")
        for record in ranked_candidates:
            print(
                f"  rank={record['selection']['rank']} "
                f"candidate={record['candidate_index']} "
                f"strength={record['traceflow_repulsion_strength']:g} "
                f"failure_distance="
                f"{record['selection'].get('failure_nearest_rms_normalized')}"
            )
        for record in candidates:
            if not record["selection"]["eligible"]:
                print(
                    f"  reject candidate={record['candidate_index']} "
                    f"strength={record['traceflow_repulsion_strength']:g} "
                    f"reasons={record['selection']['rejection_reasons']}"
                )
        if execute_candidates:
            for record in execution_candidates:
                print(
                    f"executing rank={record['selection']['rank']} "
                    f"candidate={record['candidate_index']} from the "
                    "deterministic task start"
                )
                record["real_execution_video"] = _execute_candidate_from_start(
                    task_env=task_env,
                    env_args=env_args,
                    scene_seed=scene_seed,
                    prompt=prompt,
                    trusted_history=trusted_history,
                    candidate_action=record["action"],
                    video_path=(
                        output_dir / f"{record['file_stem']}_real.mp4"
                    ),
                    fps=video_fps,
                    expected_anchor_observation=latest_observation,
                )
        report = {
            "task": task_name,
            "scene_seed": int(scene_seed),
            "prompt": prompt,
            "anchor_chunks": int(anchor_chunks),
            "candidate_count": int(candidate_count),
            "candidate_seeds": seeds,
            "video_guidance_scales": guidance_scales,
            "action_guidance_scale": float(action_guidance_scale),
            "traceflow_mode": bool(traceflow_mode),
            "traceflow_repulsion_strengths": traceflow_strengths,
            "traceflow_sigma": float(traceflow_sigma),
            "traceflow_cap_ratio": float(traceflow_cap_ratio),
            "traceflow_active_fraction": float(traceflow_active_fraction),
            "traceflow_vary_video_seed": bool(traceflow_vary_video_seed),
            "min_traceflow_negative_bank_size": int(
                min_traceflow_negative_bank_size
            ),
            "traceflow_temporal_smoothing_kernel": int(
                traceflow_temporal_smoothing_kernel
            ),
            "traceflow_prefix_action_count": int(
                traceflow_prefix_action_count
            ),
            "execute_candidates": bool(execute_candidates),
            "trajectory_comparison": trajectory_comparison_path,
            "candidate_selection": {
                "min_action_mae": float(candidate_min_action_mae),
                "max_action_mae": float(candidate_max_action_mae),
                "max_jerk_ratio": float(candidate_max_jerk_ratio),
                "execution_limit": int(candidate_execution_limit),
                "eligible_count": int(len(ranked_candidates)),
                "execution_order": [
                    int(item["candidate_index"])
                    for item in execution_candidates
                ],
                "selected_candidate_index": (
                    int(ranked_candidates[0]["candidate_index"])
                    if ranked_candidates else None
                ),
            },
            "all_anchor_cache_preserved": bool(cache_preserved),
            "guidance_sweeps": guidance_groups,
            "same_seed_cross_guidance_comparisons": cross_guidance,
            "candidates": [
                {key: value for key, value in item.items()
                 if key not in {"action", "latent"}}
                for item in candidates
            ],
        }
        report_path = output_dir / "candidate_guidance_report.json"
        _write_json(report, report_path)
        print(json.dumps({
            "all_anchor_cache_preserved": report["all_anchor_cache_preserved"],
            "video_guidance_scales": guidance_scales,
            "total_generated_candidates": len(candidates),
            "same_seed_repeat_controls": [
                {
                    "guidance": group["video_guidance_scale"],
                    "action_exact": group["same_seed_repeat"]["action"]["exact_equal"],
                    "latent_exact": group["same_seed_repeat"]["latent"]["exact_equal"],
                }
                for group in guidance_groups
            ],
            "report": str(report_path),
        }, indent=2))
        return report
    finally:
        task_env.close_env()


def _prepare_environment(config):
    task_name = config["task_name"]
    with open(
        f"./task_config/{config['task_config']}.yml", "r", encoding="utf-8"
    ) as handle:
        env_args = yaml.load(handle.read(), Loader=yaml.FullLoader)
    env_args.update({
        "task_name": task_name,
        "task_config": config["task_config"],
        "ckpt_setting": config["ckpt_setting"],
        "save_root": config["save_root"],
        "policy_name": config["policy_name"],
    })

    with open(recovery.CONFIGS_PATH + "_embodiment_config.yml", "r", encoding="utf-8") as handle:
        embodiment_types = yaml.load(handle.read(), Loader=yaml.FullLoader)
    with open(recovery.CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as handle:
        camera_config = yaml.load(handle.read(), Loader=yaml.FullLoader)
    head_type = env_args["camera"]["head_camera_type"]
    env_args["head_camera_h"] = camera_config[head_type]["h"]
    env_args["head_camera_w"] = camera_config[head_type]["w"]

    embodiment = env_args["embodiment"]
    if len(embodiment) == 1:
        env_args["left_robot_file"] = embodiment_types[embodiment[0]]["file_path"]
        env_args["right_robot_file"] = embodiment_types[embodiment[0]]["file_path"]
        env_args["dual_arm_embodied"] = True
    elif len(embodiment) == 3:
        env_args["left_robot_file"] = embodiment_types[embodiment[0]]["file_path"]
        env_args["right_robot_file"] = embodiment_types[embodiment[1]]["file_path"]
        env_args["embodiment_dis"] = embodiment[2]
        env_args["dual_arm_embodied"] = False
    else:
        raise ValueError("embodiment must contain one or three entries")
    env_args["left_embodiment_config"] = recovery.get_embodiment_config(
        env_args["left_robot_file"]
    )
    env_args["right_embodiment_config"] = recovery.get_embodiment_config(
        env_args["right_robot_file"]
    )
    return recovery.class_decorator(task_name), env_args


def parse_args_and_config():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"Robotwin deployment config (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    parser.add_argument("--port", type=int, default=1107)
    parser.add_argument("--save_root")
    parser.add_argument("--video_guidance_scale", type=float)
    parser.add_argument("--action_guidance_scale", type=float)
    parser.add_argument("--anchor-chunks", type=int, default=1)
    parser.add_argument(
        "--candidate-count", type=int, default=1,
        help="Legacy sweep candidate count; iterative recovery samples one per round.",
    )
    parser.add_argument("--sampling-seed", type=int, default=12345)
    parser.add_argument(
        "--recovery-round", type=int, default=6,
        help=(
            "Number of cumulative-failure recovery attempts after round 0. "
            "Default 1 produces original + one recovery trajectory; 0 runs "
            "the legacy candidate sweep."
        ),
    )
    parser.add_argument(
        "--recovery-strength", type=float, default=0.22,
        help="TraceFlow strength for the first recovery round (default: 0.22).",
    )
    parser.add_argument(
        "--recovery-strength-increment", type=float, default=0.06,
        help="Strength added after each failed recovery round (default: 0.06).",
    )
    parser.add_argument(
        "--recovery-strength-max", type=float, default=0.40,
        help="Maximum adaptive recovery strength (default: 0.40).",
    )
    parser.add_argument(
        "--guidance-scales",
        default="5.0",
        help="Comma-separated video CFG values tested at the same anchor.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--save-candidate-arrays", action="store_true")
    parser.add_argument(
        "--decode-latent",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Decode and save each candidate prediction as MP4 (default: enabled).",
    )
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument(
        "--execute-candidates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Reset the simulator for every candidate, replay the exact anchor "
            "prefix, execute the candidate, and save a three-view real video "
            "(default: enabled)."
        ),
    )
    parser.add_argument(
        "--traceflow-strengths",
        default="",
        help=(
            "Legacy sweep only (--recovery-round 0): comma-separated strengths "
            "starting with 0. Empty uses the legacy seed sweep."
        ),
    )
    parser.add_argument("--traceflow-sigma", type=float, default=0.3)
    parser.add_argument(
        "--min-traceflow-negative-bank-size",
        type=int,
        default=8,
        help=(
            "Approximate minimum total failure-bank size. Variants are "
            "distributed over failures and decrease as history grows: with "
            "8, one failure gets 8 variants, two get 4 each, and eight or "
            "more get one exact center each (default: 8)."
        ),
    )
    parser.add_argument(
        "--traceflow-failure-history-mode",
        choices=("all", "initial"),
        default="all",
        help=(
            "Which failed trajectories enter recovery repulsion: 'all' uses "
            "the complete accumulated failure history; 'initial' always uses "
            "only round 0 (default: all)."
        ),
    )
    parser.add_argument("--traceflow-cap-ratio", type=float, default=1)
    parser.add_argument("--traceflow-active-fraction", type=float, default=1)
    parser.add_argument(
        "--traceflow-temporal-smoothing-kernel",
        type=int,
        default=5,
        help=(
            "Odd temporal convolution width for pose guidance. 5 uses "
            "[1,2,3,2,1]/9; 1 disables smoothing (default: 5)."
        ),
    )
    parser.add_argument(
        "--traceflow-prefix-action-count",
        type=int,
        default=0,
        help=(
            "Number of executed low-level actions in the failed prefix that "
            "may enter steering. 0 uses the full chunk (default: 0)."
        ),
    )
    parser.add_argument(
        "--traceflow-translation-weight", type=float, default=1.0,
        help="TraceFlow weight for xyz channels of both arms (default: 1.0).",
    )
    parser.add_argument(
        "--traceflow-rotation-weight", type=float, default=0.25,
        help=(
            "TraceFlow weight for quaternion channels; both gripper channels "
            "are always zero-weighted (default: 0.25)."
        ),
    )
    parser.add_argument(
        "--candidate-min-failure-clearance", type=float, default=0.10,
        help=(
            "Reject and resample recovery candidates below this weighted "
            "failure-set RMS clearance (default: 0.10)."
        ),
    )
    parser.add_argument(
        "--candidate-resample-attempts", type=int, default=3,
        help=(
            "Maximum samples per recovery round before falling back to the "
            "candidate with largest clearance (default: 3)."
        ),
    )
    parser.add_argument(
        "--candidate-min-action-mae", type=float, default=0.001,
        help="Reject candidates closer than this MAE to the failed action.",
    )
    parser.add_argument(
        "--candidate-max-action-mae", type=float, default=0.2,
        help="Reject candidates farther than this MAE from the failed action.",
    )
    parser.add_argument(
        "--candidate-max-jerk-ratio", type=float, default=20.0,
        help="Maximum pose jerk relative to the failed-reference action.",
    )
    parser.add_argument(
        "--candidate-execution-limit", type=int, default=0,
        help=(
            "Execute only the top K eligible candidates in the reset-based "
            "test; 0 executes every eligible candidate (default: 0)."
        ),
    )
    parser.add_argument(
        "--traceflow-vary-video-seed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Use a different video-noise restart for each recovery round; "
            "action-noise restart is controlled independently (default: disabled)."
        ),
    )
    parser.add_argument(
        "--traceflow-vary-action-seed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Use a different action-noise restart for each recovery round to "
            "escape the zero-gradient centre of a failed trajectory while "
            "leaving video-seed control independent (default: disabled)."
        ),
    )
    cli = parser.parse_args()
    try:
        guidance_scales = [
            float(value.strip())
            for value in cli.guidance_scales.split(",")
            if value.strip()
        ]
    except ValueError as error:
        parser.error(f"invalid --guidance-scales: {error}")
    if not guidance_scales or any(value <= 0 for value in guidance_scales):
        parser.error("--guidance-scales requires positive comma-separated values")
    try:
        traceflow_strengths = [
            float(value.strip())
            for value in cli.traceflow_strengths.split(",")
            if value.strip()
        ]
    except ValueError as error:
        parser.error(f"invalid --traceflow-strengths: {error}")
    if traceflow_strengths and traceflow_strengths[0] != 0.0:
        parser.error("--traceflow-strengths must start with 0.0")
    if any(value < 0 for value in traceflow_strengths):
        parser.error("--traceflow-strengths must be non-negative")
    if cli.recovery_round < 0:
        parser.error("--recovery-round must be >= 0")
    if cli.recovery_strength < 0:
        parser.error("--recovery-strength must be >= 0")
    if cli.recovery_round > 0 and cli.recovery_strength == 0:
        parser.error(
            "--recovery-strength must be > 0 when --recovery-round > 0"
        )
    if cli.recovery_strength_increment < 0:
        parser.error("--recovery-strength-increment must be non-negative")
    if cli.recovery_strength_max < cli.recovery_strength:
        parser.error(
            "--recovery-strength-max must be >= --recovery-strength"
        )
    if cli.traceflow_sigma <= 0:
        parser.error("--traceflow-sigma must be positive")
    if not 1 <= cli.min_traceflow_negative_bank_size <= 9:
        parser.error("--min-traceflow-negative-bank-size must be in [1, 9]")
    if cli.traceflow_cap_ratio < 0:
        parser.error("--traceflow-cap-ratio must be non-negative")
    if not 0 <= cli.traceflow_active_fraction <= 1:
        parser.error("--traceflow-active-fraction must be in [0, 1]")
    if cli.traceflow_temporal_smoothing_kernel < 1 or (
            cli.traceflow_temporal_smoothing_kernel % 2 == 0):
        parser.error(
            "--traceflow-temporal-smoothing-kernel must be a positive odd integer"
        )
    if cli.traceflow_prefix_action_count < 0:
        parser.error("--traceflow-prefix-action-count must be >= 0")
    if cli.candidate_min_action_mae < 0:
        parser.error("--candidate-min-action-mae must be >= 0")
    if cli.candidate_max_action_mae <= cli.candidate_min_action_mae:
        parser.error(
            "--candidate-max-action-mae must exceed --candidate-min-action-mae"
        )
    if cli.candidate_max_jerk_ratio <= 0:
        parser.error("--candidate-max-jerk-ratio must be positive")
    if cli.traceflow_translation_weight <= 0:
        parser.error("--traceflow-translation-weight must be positive")
    if cli.traceflow_rotation_weight < 0:
        parser.error("--traceflow-rotation-weight must be non-negative")
    if cli.candidate_min_failure_clearance < 0:
        parser.error("--candidate-min-failure-clearance must be non-negative")
    if cli.candidate_resample_attempts < 1:
        parser.error("--candidate-resample-attempts must be at least 1")
    if cli.candidate_execution_limit < 0:
        parser.error("--candidate-execution-limit must be >= 0")
    with open(cli.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config = config or {}
    # RoboTwin deployment YAMLs intentionally leave task/model fields null.
    # Fill only missing/null values so a concrete YAML can still override the
    # candidate-test defaults.
    for key, value in DEFAULT_RUN_CONFIG.items():
        if config.get(key) is None:
            config[key] = value
    if cli.overrides:
        if len(cli.overrides) % 2:
            parser.error("--overrides requires KEY VALUE pairs")
        for index in range(0, len(cli.overrides), 2):
            key = cli.overrides[index].lstrip("-")
            value = cli.overrides[index + 1]
            try:
                value = yaml.safe_load(value)
            except yaml.YAMLError:
                pass
            config[key] = value
    for key in ("port", "save_root", "video_guidance_scale", "action_guidance_scale"):
        value = getattr(cli, key)
        if value is not None:
            config[key] = value
    config.update({
        "candidate_anchor_chunks": cli.anchor_chunks,
        "candidate_count": cli.candidate_count,
        "candidate_sampling_seed": cli.sampling_seed,
        "candidate_recovery_rounds": cli.recovery_round,
        "candidate_recovery_strength": cli.recovery_strength,
        "candidate_recovery_strength_increment": (
            cli.recovery_strength_increment
        ),
        "candidate_recovery_strength_max": cli.recovery_strength_max,
        "candidate_guidance_scales": guidance_scales,
        "candidate_output_dir": cli.output_dir,
        "save_candidate_arrays": cli.save_candidate_arrays,
        "decode_candidate_latent": cli.decode_latent,
        "candidate_video_fps": cli.video_fps,
        "execute_candidates": cli.execute_candidates,
        "candidate_traceflow_strengths": traceflow_strengths or None,
        "candidate_traceflow_sigma": cli.traceflow_sigma,
        "candidate_min_traceflow_negative_bank_size": (
            cli.min_traceflow_negative_bank_size
        ),
        "candidate_traceflow_failure_history_mode": (
            cli.traceflow_failure_history_mode
        ),
        "candidate_traceflow_cap_ratio": cli.traceflow_cap_ratio,
        "candidate_traceflow_active_fraction": cli.traceflow_active_fraction,
        "candidate_traceflow_temporal_smoothing_kernel": (
            cli.traceflow_temporal_smoothing_kernel
        ),
        "candidate_traceflow_prefix_action_count": (
            cli.traceflow_prefix_action_count
        ),
        "candidate_traceflow_translation_weight": (
            cli.traceflow_translation_weight
        ),
        "candidate_traceflow_rotation_weight": (
            cli.traceflow_rotation_weight
        ),
        "candidate_min_failure_clearance": (
            cli.candidate_min_failure_clearance
        ),
        "candidate_resample_attempts": cli.candidate_resample_attempts,
        "candidate_min_action_mae": cli.candidate_min_action_mae,
        "candidate_max_action_mae": cli.candidate_max_action_mae,
        "candidate_max_jerk_ratio": cli.candidate_max_jerk_ratio,
        "candidate_execution_limit": cli.candidate_execution_limit,
        "candidate_traceflow_vary_video_seed": cli.traceflow_vary_video_seed,
        "candidate_traceflow_vary_action_seed": cli.traceflow_vary_action_seed,
    })
    if config["candidate_anchor_chunks"] < 1:
        parser.error("--anchor-chunks must be at least 1")
    if (config["candidate_recovery_rounds"] == 0
            and config["candidate_count"] < 2):
        parser.error(
            "--candidate-count must be at least 2 in legacy sweep mode"
        )
    if config["candidate_video_fps"] < 1:
        parser.error("--video-fps must be positive")
    return config


def main(config):
    task_class, env_args = _prepare_environment(config)
    scene_seed = 10000 * (1 + int(config["seed"]))
    output_dir = config.get("candidate_output_dir")
    if not output_dir:
        output_dir = Path(config["save_root"]) / "candidate_seed_test" / \
            config["task_name"] / f"scene-{scene_seed}"
    model = WebsocketClientPolicy(port=int(config["port"]))
    return run_candidate_seed_test(
        config["task_name"], task_class, env_args, model, scene_seed,
        int(config["candidate_anchor_chunks"]), int(config["candidate_count"]),
        int(config["candidate_sampling_seed"]), output_dir,
        video_guidance_scale=float(config.get("video_guidance_scale", 5.0)),
        action_guidance_scale=float(config.get("action_guidance_scale", 1.0)),
        save_arrays=bool(config.get("save_candidate_arrays", False)),
        decode_latent=bool(config.get("decode_candidate_latent", True)),
        video_fps=int(config.get("candidate_video_fps", 10)),
        guidance_scales=config.get("candidate_guidance_scales", [5.0, 3.5, 2.0]),
        traceflow_strengths=config.get("candidate_traceflow_strengths"),
        traceflow_sigma=float(config.get("candidate_traceflow_sigma", 1.0)),
        min_traceflow_negative_bank_size=int(
            config.get("candidate_min_traceflow_negative_bank_size", 8)
        ),
        traceflow_failure_history_mode=config.get(
            "candidate_traceflow_failure_history_mode", "all"
        ),
        traceflow_cap_ratio=float(config.get("candidate_traceflow_cap_ratio", 0.2)),
        traceflow_active_fraction=float(
            config.get("candidate_traceflow_active_fraction", 0.5)
        ),
        traceflow_temporal_smoothing_kernel=int(
            config.get("candidate_traceflow_temporal_smoothing_kernel", 5)
        ),
        traceflow_prefix_action_count=int(
            config.get("candidate_traceflow_prefix_action_count", 0)
        ),
        traceflow_translation_weight=float(
            config.get("candidate_traceflow_translation_weight", 1.0)
        ),
        traceflow_rotation_weight=float(
            config.get("candidate_traceflow_rotation_weight", 0.25)
        ),
        candidate_min_failure_clearance=float(
            config.get("candidate_min_failure_clearance", 0.10)
        ),
        candidate_resample_attempts=int(
            config.get("candidate_resample_attempts", 3)
        ),
        candidate_min_action_mae=float(
            config.get("candidate_min_action_mae", 0.001)
        ),
        candidate_max_action_mae=float(
            config.get("candidate_max_action_mae", 0.2)
        ),
        candidate_max_jerk_ratio=float(
            config.get("candidate_max_jerk_ratio", 20.0)
        ),
        candidate_execution_limit=int(
            config.get("candidate_execution_limit", 0)
        ),
        recovery_rounds=int(
            config.get("candidate_recovery_rounds", 1)
        ),
        recovery_strength=float(
            config.get("candidate_recovery_strength", 0.22)
        ),
        recovery_strength_increment=float(
            config.get("candidate_recovery_strength_increment", 0.06)
        ),
        recovery_strength_max=float(
            config.get("candidate_recovery_strength_max", 0.40)
        ),
        traceflow_vary_video_seed=bool(
            config.get("candidate_traceflow_vary_video_seed", True)
        ),
        traceflow_vary_action_seed=bool(
            config.get("candidate_traceflow_vary_action_seed", True)
        ),
        execute_candidates=bool(config.get("execute_candidates", True)),
    )


if __name__ == "__main__":
    Sapien_TEST()
    main(parse_args_and_config())
