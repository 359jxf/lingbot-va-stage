#!/usr/bin/env python3
"""Test recovery from a failed microwave-door pull with retained KV history.

The experiment runs an ``open_microwave`` prefix until the door is roughly
half open.  It then injects a failure: the left gripper opens and retreats from
the handle, turns/offsets away from it, and closes in the misaligned pose.  The
same saved policy-server state is forked into two branches:

  direct_continue: continue directly from the failed pose;
  rule_align_handle_continue: align the gripper in front of the current door
      handle, open it, append that recovery trajectory to the same KV cache,
      and then return control to the model.

No cache rollback or reset is used in either branch.  This intentionally tests
the effect of retaining the failure (and recovery) history.
"""
import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.robotwin import eval_policy_rollout_safe_jev_replan_recovery as rec
from evaluation.robotwin.eval_policy_rollout_candidate_test import (
    _prepare_environment, _save_predicted_video)
from evaluation.robotwin.eval_policy_rollout_model_steering_ablation import safe
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy
from description.utils.generate_episode_instructions import generate_episode_descriptions

DEFAULT_CONFIG = "/home/jiaxin/src/RoboTwin/policy/ACT/deploy_policy.yml"
DEFAULTS = dict(task_name="open_microwave", task_config="demo_clean",
                train_config_name=0, model_name=0, ckpt_setting=0,
                policy_name="ACT", save_root="/home/jiaxin/src/RoboTwin/results",
                port=1107, video_guidance_scale=5.0, action_guidance_scale=1.0)


def write_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(safe(value), indent=2, ensure_ascii=False),
                    encoding="utf-8")


def resolve_config(value):
    path = Path(value).expanduser()
    candidates = [path]
    if not path.is_absolute():
        candidates += [ROOT / path, Path("/home/jiaxin/src/RoboTwin") / path]
    if "policy/lingbot/" in str(path).lower():
        candidates.append(Path(DEFAULT_CONFIG))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Cannot find deployment config {value}: {candidates}")


def initial_pose(raw):
    pose = raw["endpose"]
    return np.asarray(pose["left_endpose"] + [pose["left_gripper"]]
                      + pose["right_endpose"] + [pose["right_gripper"]],
                      dtype=np.float64)


def action_to_target(step, base):
    """Convert the model's relative 16-D action to Robotwin absolute EE control."""
    step = np.asarray(step, dtype=np.float64).reshape(16)
    target = np.empty(16, dtype=np.float64)
    for offset in (0, 8):
        target[offset:offset + 3] = base[offset:offset + 3] + step[offset:offset + 3]
        target[offset + 3:offset + 7] = (
            R.from_quat(base[offset + 3:offset + 7]) *
            R.from_quat(step[offset + 3:offset + 7])).as_quat()
        target[offset + 7] = step[offset + 7]
    return target


def target_to_action(target, base):
    """Inverse of action_to_target, used to cache hard-coded EE actions."""
    target = np.asarray(target, dtype=np.float64).reshape(16)
    action = np.empty(16, dtype=np.float32)
    for offset in (0, 8):
        action[offset:offset + 3] = target[offset:offset + 3] - base[offset:offset + 3]
        action[offset + 3:offset + 7] = (
            R.from_quat(base[offset + 3:offset + 7]).inv() *
            R.from_quat(target[offset + 3:offset + 7])).as_quat()
        action[offset + 7] = target[offset + 7]
    return action


def pose_rotation(quaternion_wxyz):
    """Convert a RoboTwin/Sapien [w, x, y, z] quaternion to scipy Rotation."""
    quaternion_wxyz = np.asarray(quaternion_wxyz, dtype=np.float64)
    return R.from_quat(quaternion_wxyz[[1, 2, 3, 0]])


def pose_quaternion(rotation):
    """Convert scipy's [x, y, z, w] quaternion to RoboTwin [w, x, y, z]."""
    quaternion_xyzw = rotation.as_quat()
    return quaternion_xyzw[[3, 0, 1, 2]]


def panel(obs):
    from PIL import Image
    keys = ("observation.images.cam_high", "observation.images.cam_left_wrist",
            "observation.images.cam_right_wrist")
    frames = [np.asarray(obs[key]).astype(np.uint8) for key in keys]
    height = min(frame.shape[0] for frame in frames)
    return np.concatenate([
        frame if frame.shape[0] == height else np.asarray(Image.fromarray(frame).resize(
            (round(frame.shape[1] * height / frame.shape[0]), height)))
        for frame in frames
    ], axis=1)


def save_real_video(path, observations, fps):
    if observations:
        imageio.mimsave(path, [panel(obs) for obs in observations], fps=fps)


def cache_history(model, observations, actions):
    """Append actual history in native 16-action / 4-key-frame cache blocks."""
    actions = np.asarray(actions, dtype=np.float32).reshape(-1, 16)
    if not len(actions):
        return None
    if len(actions) % 16:
        raise ValueError(f"cache alignment requires 16-action blocks, got {len(actions)} actions")
    block_count = len(actions) // 16
    cache_obs, state = rec.pad_policy_cache_inputs(
        list(observations), list(actions), (16, block_count, 16))
    if len(cache_obs) != 4 * block_count or state.shape != (16, block_count, 16):
        raise ValueError(f"unexpected cache alignment: actions={state.shape}, observations={len(cache_obs)}")
    response = model.infer({"obs": cache_obs, "state": state,
                            "compute_kv_cache": True,
                            "return_committed_latent": True})
    return {"state_shape": list(state.shape),
            "frame_count": len(cache_obs),
            "response_keys": sorted(response)}


def cache_policy_chunk(model, observations, policy_action):
    """Commit a sampled WAM chunk exactly as the normal Robotwin rollout does.

    The first WAM candidate has a non-executed frame-0 action condition.  It
    nevertheless belongs in ``state`` when committing the cache; dropping it
    shifts all later KV slots.  Hence this function intentionally accepts the
    full [16, C, 16] candidate rather than only physical executed steps.
    """
    policy_action = np.asarray(policy_action, dtype=np.float32)
    response = model.infer({"obs": list(observations), "state": policy_action,
                            "compute_kv_cache": True,
                            "return_committed_latent": True,
                            "imagine": False})
    return {"state_shape": list(policy_action.shape),
            "frame_count": len(observations),
            "response_keys": sorted(response)}


def door_open_fraction(env):
    """Return normalized microwave-door joint position in [0, 1]."""
    qpos = float(env.microwave.get_qpos()[0])
    lower, upper = np.asarray(env.microwave.get_qlimits()[0], dtype=np.float64)
    if upper <= lower:
        raise RuntimeError(f"invalid microwave door limits: {(lower, upper)}")
    return float(np.clip((qpos - lower) / (upper - lower), 0.0, 1.0))


def ready_to_perturb_door(env, cfg):
    """Trigger while a closed left gripper is pulling a half-open door."""
    fraction = door_open_fraction(env)
    handle = np.asarray(env.microwave.get_contact_point(0, "list")[:3])
    tcp = np.asarray(env.robot.get_left_tcp_pose()[:3])
    return (cfg["trigger_open_fraction"] <= fraction
            < cfg["trigger_max_open_fraction"]
            and env.robot.is_left_gripper_close()
            and np.linalg.norm(tcp - handle) <= cfg["trigger_max_handle_distance"])


def failed_gripper_target(start, step, cfg):
    """Create the release/retreat/misalign/close failure target for one step."""
    start = np.asarray(start, dtype=np.float64)
    target = start.copy()
    release_steps = int(cfg["failure_release_steps"])
    close_steps = int(cfg["failure_close_steps"])
    retreat = np.asarray(cfg["failure_retreat_xyz"], dtype=np.float64)
    yaw = np.deg2rad(float(cfg["failure_yaw_degrees"]))

    release_alpha = min((step + 1) / release_steps, 1.0)
    target[:3] = start[:3] + release_alpha * retreat
    start_rotation = pose_rotation(start[3:7])
    target[3:7] = pose_quaternion(
        R.from_rotvec([0.0, 0.0, release_alpha * yaw]) * start_rotation)
    target[7] = 1.0
    if step >= release_steps:
        close_alpha = min((step - release_steps + 1) / close_steps, 1.0)
        target[7] = 1.0 - close_alpha
    return target


def execute_policy_chunk(env, action, base, prompt, first, perturb, cfg):
    """Execute a sampled chunk and optionally inject the door-pull failure.

    Returns the *modified* relative actions, so the policy cache describes
    precisely what the robot saw and did rather than the unperturbed candidate.
    """
    action = np.asarray(action, dtype=np.float32).copy()
    steps, observations, targets = [], [], []
    start_i = 1 if first else 0
    triggered = bool(perturb.get("triggered", False))
    failure_step = int(perturb.get("failure_step", 0))
    total_failure_steps = (int(cfg["failure_release_steps"])
                           + int(cfg["failure_close_steps"]))
    width = int(action.shape[2])
    for i in range(start_i, action.shape[1]):
        for j in range(width):
            if (perturb.get("enabled", True) and not triggered
                    and ready_to_perturb_door(env, cfg)):
                triggered = True
                perturb["failure_start_target"] = initial_pose(env.get_obs())
                perturb["door_fraction_at_trigger"] = door_open_fraction(env)
                perturb["trigger_chunk"] = int(perturb.get("chunk", -1))
                perturb["trigger_action_index"] = len(steps)
            if triggered and perturb.get("enabled", True):
                target = failed_gripper_target(
                    perturb["failure_start_target"], failure_step, cfg)
                raw = target_to_action(target, base)
                action[:, i, j] = raw
                failure_step += 1
            else:
                raw = action[:, i, j].reshape(16)
                target = action_to_target(raw, base)
            env.take_action(target, action_type="ee")
            steps.append(raw.copy())
            targets.append(target.copy())
            if len(steps) % 4 == 0:
                observations.append(rec.format_obs(env.get_obs(), prompt))
    perturb["triggered"] = triggered
    perturb["failure_step"] = failure_step
    perturb["failure_complete"] = failure_step >= total_failure_steps
    return action, np.asarray(steps), observations, np.asarray(targets)


def settle_after_failure(env, base, prompt, steps=16):
    """Hold the final misaligned pose with the left gripper closed."""
    start = initial_pose(env.get_obs())
    end = start.copy()
    end[7] = 0.0
    actions, observations, targets = [], [], []
    for index in range(1, steps + 1):
        target = start + (end - start) * (index / steps)
        env.take_action(target, action_type="ee")
        actions.append(target_to_action(target, base))
        targets.append(target.copy())
        if index % 4 == 0:
            observations.append(rec.format_obs(env.get_obs(), prompt))
    return np.asarray(actions), observations, np.asarray(targets)


def execute_linear_segment(env, base, prompt, target, steps=16):
    start = initial_pose(env.get_obs())
    target = np.asarray(target, dtype=np.float64)
    actions, observations, targets = [], [], []
    for index in range(1, steps + 1):
        alpha = index / steps
        control = start + (target - start) * alpha
        # Interpolate rotations on SO(3), avoiding normalized-lerp sign flips.
        for offset in (0, 8):
            start_rotation = pose_rotation(start[offset + 3:offset + 7])
            delta = start_rotation.inv() * pose_rotation(target[offset + 3:offset + 7])
            control[offset + 3:offset + 7] = pose_quaternion(
                start_rotation * R.from_rotvec(delta.as_rotvec() * alpha))
        env.take_action(control, action_type="ee")
        actions.append(target_to_action(control, base))
        targets.append(control.copy())
        if index % 4 == 0:
            observations.append(rec.format_obs(env.get_obs(), prompt))
    return actions, observations, targets


def front_of_handle_pose(env, contact_point_id, center_point_id, front_distance):
    """Construct an EE pose whose TCP is directly in front of the handle.

    This is the unmodified contact-frame grasp pose.  In particular, it does
    not call ``choose_best_pose``, which rotates the EE around the contact and
    can move it above the handle while searching for an easier IK solution.
    RoboTwin controls the EE 12 cm behind the TCP along its local +X axis.
    """
    contact = np.asarray(
        env.microwave.get_contact_point(contact_point_id, "matrix"),
        dtype=np.float64)
    center_contact = np.asarray(
        env.microwave.get_contact_point(center_point_id, "matrix"),
        dtype=np.float64)
    handle_center = 0.5 * (contact[:3, 3] + center_contact[:3, 3])
    contact_to_gripper = np.asarray([
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ])
    rotation = contact[:3, :3] @ contact_to_gripper
    position = handle_center + rotation @ np.asarray(
        [-0.12 - front_distance, 0.0, 0.0])
    # RoboTwin/Sapien poses use [w, x, y, z], while scipy returns [x, y, z, w].
    quaternion_wxyz = pose_quaternion(R.from_matrix(rotation))
    desired_tcp = handle_center - rotation[:, 0] * front_distance
    return (np.concatenate([position, quaternion_wxyz]), contact,
            center_contact, handle_center, desired_tcp)


def rule_align_in_front_of_handle(env, base, prompt, cfg):
    """Align in front of the live door handle, open, then hand off to policy."""
    actions, observations, targets, labels = [], [], [], []
    contact_point_id = int(cfg["recovery_contact_point_id"])
    center_point_id = int(cfg["recovery_center_contact_point_id"])
    front_distance = float(cfg["recovery_front_distance"])
    (handle_front, handle_contact, center_contact,
     handle_center, desired_tcp) = front_of_handle_pose(
        env, contact_point_id, center_point_id, front_distance)
    aligned = initial_pose(env.get_obs())
    aligned[:7] = handle_front
    aligned[7] = 0.0
    tolerance = float(cfg["recovery_alignment_tolerance"])
    correction_passes = int(cfg["recovery_alignment_correction_passes"])
    alignment_attempts = []
    actual_tcp_after_alignment = None
    alignment_error = float("inf")
    for attempt in range(correction_passes + 1):
        part_actions, part_obs, part_targets = execute_linear_segment(
            env, base, prompt, aligned, steps=16)
        actions.extend(part_actions); observations.extend(part_obs); targets.extend(part_targets)
        label = ("align_in_front_of_handle" if attempt == 0
                 else f"correct_handle_alignment_{attempt}")
        labels.extend([label] * len(part_actions))

        actual_tcp_after_alignment = np.asarray(env.robot.get_left_tcp_pose()[:3])
        error_vector = desired_tcp - actual_tcp_after_alignment
        alignment_error = float(np.linalg.norm(error_vector))
        alignment_attempts.append({
            "attempt": attempt,
            "actual_tcp_world_xyz": actual_tcp_after_alignment.copy(),
            "error_world_xyz": error_vector.copy(),
            "error_norm": alignment_error,
        })
        if alignment_error <= tolerance:
            break

        # Compensate the observed world-frame TCP tracking error while keeping
        # the handle-facing orientation unchanged.  The next pass starts from
        # the robot's actual pose and remains a full 16-action cache block.
        aligned = initial_pose(env.get_obs())
        aligned[:3] += error_vector
        aligned[3:7] = handle_front[3:7]
        aligned[7] = 0.0

    if alignment_error > tolerance:
        raise RuntimeError(
            "front-of-handle recovery did not converge to its TCP target: "
            f"desired={desired_tcp}, actual={actual_tcp_after_alignment}, "
            f"error={alignment_error:.4f} m after {correction_passes + 1} attempts")

    opened = initial_pose(env.get_obs())
    opened[7] = 1.0
    part_actions, part_obs, part_targets = execute_linear_segment(
        env, base, prompt, opened, steps=16)
    actions.extend(part_actions); observations.extend(part_obs); targets.extend(part_targets)
    labels.extend(["open_gripper_before_policy_handoff"] * len(part_actions))
    return (np.asarray(actions), observations, np.asarray(targets), labels,
            {"arm": "left", "recovery_mode": "align_handle_front_then_open",
             "contact_point_id": contact_point_id,
             "center_contact_point_id": center_point_id,
             "front_distance": front_distance,
             "handle_front_pose": np.asarray(handle_front),
             "handle_contact_world_xyz": handle_contact[:3, 3],
             "second_handle_contact_world_xyz": center_contact[:3, 3],
             "handle_center_world_xyz": handle_center,
             "handle_approach_world_xyz": handle_contact[:3, :3]
                                          @ np.asarray([0.0, -1.0, 0.0]),
             "desired_tcp_world_xyz": desired_tcp,
             "actual_tcp_after_alignment": actual_tcp_after_alignment,
             "tcp_alignment_error": alignment_error,
             "alignment_attempts": alignment_attempts,
             "door_open_fraction_after": door_open_fraction(env),
             "handoff_gripper_open": bool(env.robot.is_left_gripper_open())})


def replay_targets(env, targets):
    for target in targets:
        env.take_action(np.asarray(target), action_type="ee")


def state_summary(env):
    limits = np.asarray(env.microwave.get_qlimits()[0], dtype=np.float64)
    handle = env.microwave.get_contact_point(0, "list")
    return {"door_qpos": float(env.microwave.get_qpos()[0]),
            "door_qlimits": limits,
            "door_open_fraction": door_open_fraction(env),
            "handle_world_xyz": np.asarray(handle[:3]),
            "left_ee": np.asarray(env.robot.get_left_ee_pose()),
            "left_tcp": np.asarray(env.robot.get_left_tcp_pose()),
            "left_gripper": float(env.robot.left_gripper_val),
            "right_ee": np.asarray(env.robot.get_right_ee_pose()),
            "success": bool(env.check_success())}


def failure_confirmed(env, cfg):
    """Check for a partially open door and a closed gripper off the handle."""
    fraction = door_open_fraction(env)
    handle = np.asarray(env.microwave.get_contact_point(0, "list")[:3])
    tcp = np.asarray(env.robot.get_left_tcp_pose()[:3])
    return bool(cfg["trigger_open_fraction"] <= fraction
                < cfg["trigger_max_open_fraction"]
                and env.robot.is_left_gripper_close()
                and np.linalg.norm(tcp - handle) >= cfg["failure_min_handle_distance"])


def restore_snapshot(model, name):
    response = model.infer({"restore_policy_state": True, "state_name": name,
                            "consume": False})
    if not response.get("policy_kv_restored") or not response.get("vae_cache_restored"):
        raise RuntimeError("Policy server does not support complete state restoration; restart it.")


def run_continuation(env, model, base, prompt, cfg, output, prefix_real, branch,
                     recovery=None):
    output.mkdir(parents=True, exist_ok=True)
    real = list(prefix_real)
    chunk_reports = []
    if recovery is not None:
        recovery_actions, recovery_obs, recovery_targets, labels, recovery_info = recovery
        cache_history(model, recovery_obs, recovery_actions)
        real.extend(recovery_obs)
        np.save(output / "rule_recovery_actions.npy", recovery_actions)
        np.save(output / "rule_recovery_targets.npy", recovery_targets)
        # Keep a standalone video for the hard-coded recovery itself.  The
        # branch timeline may also contain prefix observations.
        save_real_video(output / "rule_recovery_real_timeline.mp4",
                        recovery_obs, cfg["video_fps"])
        write_json({"labels_per_action": labels, **recovery_info}, output / "rule_recovery.json")
    for chunk in range(int(cfg["continuation_chunks"])):
        current = (recovery_obs[-1] if recovery is not None and chunk == 0
                   else rec.format_obs(env.get_obs(), prompt))
        result = model.infer({
            "obs": current, "prompt": prompt,
            "video_sampling_seed": int(cfg["video_seed"]) + chunk,
            "action_sampling_seed": int(cfg["action_seed"]) + chunk,
            "video_guidance_scale": cfg["video_guidance_scale"],
            "action_guidance_scale": cfg["action_guidance_scale"],
            "decode_latent": True,
        })
        action = np.asarray(result["action"], dtype=np.float32)
        executed_action, steps, observations, targets = execute_policy_chunk(
            env, action, base, prompt, first=False,
            perturb={"enabled": False}, cfg=cfg)
        cache_policy_chunk(model, observations, executed_action)
        chunk_dir = output / "chunks" / f"chunk_{chunk:03d}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        np.save(chunk_dir / "sampled_action.npy", action)
        np.save(chunk_dir / "executed_action.npy", executed_action)
        np.save(chunk_dir / "executed_targets.npy", targets)
        latent = result.get("latent", result.get("latents"))
        if latent is not None:
            np.save(chunk_dir / "latent.npy", np.asarray(latent))
        if result.get("video") is not None:
            _save_predicted_video(np.asarray(result["video"]),
                                  chunk_dir / "predicted_video.mp4", cfg["video_fps"])
        # Keep the exact post-recovery/pre-action state as the first real
        # video frame. KV observations remain sampled every four actions.
        save_real_video(chunk_dir / "real_execution.mp4",
                        [current] + observations, cfg["video_fps"])
        real.extend(observations)
        chunk_reports.append({"chunk": chunk, "executed_steps": len(steps),
                              "state_after": state_summary(env)})
        if env.eval_success:
            break
    save_real_video(output / "real_timeline.mp4", real, cfg["video_fps"])
    return {"branch": branch, "recovery_cache_updated": recovery is not None,
            "final_state": state_summary(env), "chunks": chunk_reports}


def resume_from_existing_prefix(env, model, env_args, base_cfg, root, prompt):
    """Resume after prefix/direct_continue already finished."""
    prefix_dir = root / "prefix"
    targets_path = prefix_dir / "all_executed_targets.npy"
    if not targets_path.is_file():
        raise FileNotFoundError(f"Resume requires {targets_path}")

    targets = np.load(targets_path)
    env_args = dict(env_args)
    env_args["eval_mode"] = True
    env.setup_demo(now_ep_num=0, seed=int(base_cfg["scene_seed"]),
                   is_test=True, **env_args)
    env.set_instruction(instruction=prompt)
    base = initial_pose(env.get_obs())
    replay_targets(env, targets)

    snapshot = f"failure_history_{base_cfg['scene_seed']}_{base_cfg['action_seed']}"
    restore_snapshot(model, snapshot)
    recovery = rule_align_in_front_of_handle(env, base, prompt, base_cfg)
    prefix_real = []
    continuation = run_continuation(
        env, model, base, prompt, base_cfg,
        root / "rule_align_handle_continue", prefix_real,
        "rule_align_handle_continue", recovery=recovery)
    write_json({
        "experiment": "kv_failure_history_continuation",
        "resumed": True,
        "scene_seed": int(base_cfg["scene_seed"]),
        "prompt": prompt,
        "prefix_targets": str(targets_path),
        "rule_align_handle_continue": continuation,
    }, root / "resume_report.json")
    return continuation


def run(cfg):
    env, env_args = _prepare_environment(cfg)
    env_args["eval_mode"] = True
    model = WebsocketClientPolicy(port=int(cfg["port"]))
    root = Path(cfg["output_dir"] or Path(cfg["save_root"]) / "kv_failure_history2" /
                cfg["task_name"] / f"scene-{cfg['scene_seed']}")
    root.mkdir(parents=True, exist_ok=True)
    # Normal Robotwin evaluation does not use a hand-written generic prompt:
    # it plans the seed once and fills the task template with the episode's
    # arm/object bindings.  Reuse that exact process unless the caller gives
    # an explicit prompt.
    env.setup_demo(now_ep_num=0, seed=int(cfg["scene_seed"]), is_test=True, **env_args)
    try:
        episode_info = env.play_once()
        expert_valid = bool(env.plan_success and env.check_success())
    finally:
        env.close_env()
    if not expert_valid:
        raise RuntimeError(f"scene seed {cfg['scene_seed']} has no valid expert demonstration")
    if cfg.get("prompt"):
        prompt = str(cfg["prompt"])
    else:
        descriptions = generate_episode_descriptions(
            cfg["task_name"], [episode_info["info"]], 1)
        prompt = str(descriptions[0][cfg["instruction_type"]][0])
        print(f"[kv-failure-history] using standard {cfg['instruction_type']!r} prompt: {prompt}")
    if cfg.get("resume"):
        try:
            result = resume_from_existing_prefix(
                env, model, env_args, cfg, root, prompt)
            print(json.dumps(safe({"output_dir": str(root),
                                   "resume": result}), indent=2,
                             ensure_ascii=False))
            return
        finally:
            try:
                env.close_env()
            except Exception:
                pass
    prefix_targets, prefix_real, prefix_reports = [], [], []
    try:
        env.setup_demo(now_ep_num=0, seed=int(cfg["scene_seed"]), is_test=True, **env_args)
        env.set_instruction(instruction=prompt)
        raw = env.get_obs()
        base = initial_pose(raw)
        initial = rec.format_obs(raw, prompt)
        prefix_real.append(initial)
        model.infer({"reset": True, "prompt": prompt})
        first = True
        perturb = {"enabled": True, "triggered": False, "failure_step": 0}
        for chunk in range(int(cfg["max_prefix_chunks"])):
            perturb["chunk"] = chunk
            result = model.infer({
                "obs": initial if first else rec.format_obs(env.get_obs(), prompt),
                "prompt": prompt,
                "video_sampling_seed": int(cfg["video_seed"]) + chunk,
                "action_sampling_seed": int(cfg["action_seed"]) + chunk,
                "video_guidance_scale": cfg["video_guidance_scale"],
                "action_guidance_scale": cfg["action_guidance_scale"],
                "decode_latent": True,
            })
            action = np.asarray(result["action"], dtype=np.float32)
            executed_action, steps, observations, targets = execute_policy_chunk(
                env, action, base, prompt, first, perturb, cfg)
            # Commit the full candidate (including first frame-0 condition),
            # matching eval_policy_rollout_anchor_test.py.
            cache_policy_chunk(model, observations, executed_action)
            prefix_targets.extend(targets)
            prefix_real.extend(observations)
            prefix_reports.append({"chunk": chunk, "steps": len(steps),
                                   "failure_triggered": bool(perturb["triggered"]),
                                   "state_after": state_summary(env)})
            write_json({"prompt": prompt, "trigger": perturb,
                        "chunks": prefix_reports}, root / "prefix" / "diagnostics.json")
            chunk_dir = root / "prefix" / f"chunk_{chunk:03d}"
            chunk_dir.mkdir(parents=True, exist_ok=True)
            np.save(chunk_dir / "sampled_action.npy", action)
            np.save(chunk_dir / "executed_action.npy", executed_action)
            np.save(chunk_dir / "executed_targets.npy", targets)
            if result.get("video") is not None:
                video = np.asarray(result["video"])
                _save_predicted_video(video, chunk_dir / "predicted_video.mp4", cfg["video_fps"])
            save_real_video(chunk_dir / "real_execution.mp4", observations, cfg["video_fps"])
            first = False
            if perturb.get("failure_complete", False):
                break
        if not perturb["triggered"]:
            raise RuntimeError(
                "Never reached the requested partial microwave-door opening. "
                "Increase --max-prefix-chunks or lower --trigger-open-fraction.")
        if not perturb.get("failure_complete", False):
            raise RuntimeError(
                "Failure trajectory did not finish. Increase --max-prefix-chunks.")
        settle_actions, settle_obs, settle_targets = settle_after_failure(
            env, base, prompt)
        cache_history(model, settle_obs, settle_actions)
        prefix_targets.extend(settle_targets)
        prefix_real.extend(settle_obs)
        settled_state = state_summary(env)
        prefix_reports.append({"stage": "post_failure_settle", "steps": len(settle_actions),
                               "failure_confirmed": failure_confirmed(env, cfg),
                               "state_after": settled_state})
        write_json({"prompt": prompt, "trigger": perturb,
                    "chunks": prefix_reports}, root / "prefix" / "diagnostics.json")
        if not failure_confirmed(env, cfg):
            raise RuntimeError(
                "The injected state is not a half-open door with the closed left gripper "
                f"away from its handle: {settled_state}. No branch was run.")
        save_real_video(root / "prefix" / "real_timeline.mp4", prefix_real, cfg["video_fps"])
        np.save(root / "prefix" / "all_executed_targets.npy", np.asarray(prefix_targets))

        snapshot = f"failure_history_{cfg['scene_seed']}_{cfg['action_seed']}"
        saved = model.infer({"save_policy_state": True, "state_name": snapshot})
        if not saved.get("saved"):
            raise RuntimeError("Policy server does not support save_policy_state; restart wan_va_server.py")
        failure_state = state_summary(env)

        # Branch A starts from the actual failed environment and the saved KV.
        restore_snapshot(model, snapshot)
        direct = run_continuation(env, model, base, prompt, cfg, root / "direct_continue",
                                  prefix_real, "direct_continue")

        # Recreate exactly the failed physical state, then restore the same KV fork.
        env.setup_demo(now_ep_num=0, seed=int(cfg["scene_seed"]), is_test=True, **env_args)
        env.set_instruction(instruction=prompt)
        replay_targets(env, prefix_targets)
        replay_state = state_summary(env)
        restore_snapshot(model, snapshot)
        recovery = rule_align_in_front_of_handle(env, base, prompt, cfg)
        recovered = run_continuation(env, model, base, prompt, cfg,
                                     root / "rule_align_handle_continue", prefix_real,
                                     "rule_align_handle_continue", recovery=recovery)
        report = {
            "experiment": "kv_failure_history_continuation",
            "meaning": "Both branches start from the same saved failure KV. The recovery branch "
                       "appends handle-alignment/open-gripper recovery history instead of rolling KV back.",
            "scene_seed": int(cfg["scene_seed"]), "prompt": prompt,
            "config": {key: cfg[key] for key in (
                "video_seed", "action_seed", "max_prefix_chunks", "continuation_chunks",
                "trigger_open_fraction", "trigger_max_open_fraction",
                "trigger_max_handle_distance",
                "failure_release_steps", "failure_close_steps",
                "failure_retreat_xyz", "failure_yaw_degrees",
                "failure_min_handle_distance", "recovery_contact_point_id",
                "recovery_center_contact_point_id", "recovery_front_distance",
                "recovery_alignment_tolerance",
                "recovery_alignment_correction_passes")},
            "failure_trigger": perturb, "failure_state": failure_state,
            "replayed_failure_state": replay_state, "prefix": prefix_reports,
            "direct_continue": direct, "rule_align_handle_continue": recovered,
        }
        write_json(report, root / "report.json")
        print(json.dumps(safe({"output_dir": str(root), "report": report}), indent=2, ensure_ascii=False))
    finally:
        try:
            env.close_env()
        except Exception:
            pass


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    parser.add_argument("--port", type=int)
    parser.add_argument("--save-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--resume", action="store_true",
                        help="Reuse prefix/all_executed_targets.npy and resume recovery branch.")
    parser.add_argument("--scene-seed", type=int, default=10000)
    parser.add_argument("--prompt", default=None,
                        help="Optional exact instruction. By default use Robotwin's seed-specific seen template.")
    parser.add_argument("--instruction-type", default="seen",
                        choices=("seen", "unseen"),
                        help="Robotwin instruction-template family when --prompt is omitted.")
    parser.add_argument("--video-seed", type=int, default=12346)
    parser.add_argument("--action-seed", type=int, default=12346)
    parser.add_argument("--max-prefix-chunks", type=int, default=12)
    parser.add_argument("--continuation-chunks", type=int, default=5)
    parser.add_argument("--trigger-open-fraction", type=float, default=0.45,
                        help="Inject failure once the door reaches this normalized opening.")
    parser.add_argument("--trigger-max-open-fraction", type=float, default=0.58,
                        help="Require the door to remain below this opening during failure.")
    parser.add_argument("--trigger-max-handle-distance", type=float, default=0.10,
                        help="Maximum TCP/handle distance for detecting an active pull.")
    parser.add_argument("--failure-release-steps", type=int, default=16,
                        help="Steps used to open, retreat, and turn away from the handle.")
    parser.add_argument("--failure-close-steps", type=int, default=16,
                        help="Steps used to close at the misaligned pose.")
    parser.add_argument("--failure-retreat-xyz", type=float, nargs=3,
                        default=(0.0, -0.08, 0.05), metavar=("X", "Y", "Z"),
                        help="World-frame left-EE offset used to leave/miss the handle.")
    parser.add_argument("--failure-yaw-degrees", type=float, default=30.0,
                        help="World-Z rotation that points the gripper away from the handle.")
    parser.add_argument("--failure-min-handle-distance", type=float, default=0.06,
                        help="Minimum TCP/handle distance required to confirm failure.")
    parser.add_argument("--recovery-front-distance", type=float, default=0.08,
                        help="Pre-grasp distance for the handle-aligned handoff pose.")
    parser.add_argument("--recovery-contact-point-id", type=int, default=1,
                        help="Front-facing microwave-handle frame used for recovery orientation.")
    parser.add_argument("--recovery-center-contact-point-id", type=int, default=2,
                        help="Second front-facing point used to compute the handle center.")
    parser.add_argument("--recovery-alignment-tolerance", type=float, default=0.015,
                        help="Maximum allowed TCP error before handing control to the model.")
    parser.add_argument("--recovery-alignment-correction-passes", type=int, default=3,
                        help="Closed-loop TCP correction passes after the initial alignment move.")
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument("--video-guidance-scale", type=float)
    parser.add_argument("--action-guidance-scale", type=float)
    args = parser.parse_args()
    with resolve_config(args.config).open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    for key, value in DEFAULTS.items():
        if cfg.get(key) is None:
            cfg[key] = value
    if args.overrides:
        if len(args.overrides) % 2:
            parser.error("--overrides requires KEY VALUE pairs")
        for index in range(0, len(args.overrides), 2):
            cfg[args.overrides[index].lstrip("-")] = yaml.safe_load(args.overrides[index + 1])
    for key in ("port", "save_root", "video_guidance_scale", "action_guidance_scale"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    cfg.update(**{key.replace("-", "_"): value for key, value in vars(args).items()
                  if key not in {"config", "overrides", "port", "save_root",
                                 "video_guidance_scale", "action_guidance_scale"}})
    # argparse uses underscores already; keep canonical config spelling explicit.
    cfg["video_guidance_scale"] = cfg.get("video_guidance_scale", DEFAULTS["video_guidance_scale"])
    cfg["action_guidance_scale"] = cfg.get("action_guidance_scale", DEFAULTS["action_guidance_scale"])
    # This script is deliberately task-specific even if a supplied deployment
    # YAML happens to name another RoboTwin task.
    cfg["task_name"] = "open_microwave"
    if not (0.0 < cfg["trigger_open_fraction"] < cfg["trigger_max_open_fraction"] <= 0.6):
        parser.error("door trigger fractions must satisfy 0 < trigger < max <= 0.6")
    if cfg["failure_release_steps"] <= 0 or cfg["failure_close_steps"] <= 0:
        parser.error("failure release/close step counts must be positive")
    if len(cfg["failure_retreat_xyz"]) != 3:
        parser.error("failure_retreat_xyz must contain exactly three values")
    if cfg["trigger_max_handle_distance"] <= 0 or cfg["failure_min_handle_distance"] <= 0:
        parser.error("handle-distance thresholds must be positive")
    if cfg["recovery_front_distance"] <= 0:
        parser.error("recovery_front_distance must be positive")
    if cfg["recovery_alignment_tolerance"] <= 0:
        parser.error("recovery_alignment_tolerance must be positive")
    if cfg["recovery_alignment_correction_passes"] < 0:
        parser.error("recovery_alignment_correction_passes must be non-negative")
    if cfg["recovery_contact_point_id"] < 0:
        parser.error("recovery_contact_point_id must be non-negative")
    if cfg["recovery_center_contact_point_id"] < 0:
        parser.error("recovery_center_contact_point_id must be non-negative")
    return cfg


if __name__ == "__main__":
    Sapien_TEST()
    run(parse_args())
