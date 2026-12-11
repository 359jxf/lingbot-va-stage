#!/usr/bin/env python3
"""Test whether a WAM policy KV cache is harmed by a real drop/recovery history.

The experiment runs one nominal stack_blocks_two prefix, moves the gripper 5 cm farther along its horizontal travel direction and
then opens it so the green block drops in front of the red block, and commits every real
observation/action to the model cache.  It then forks that *same* server state:

  direct_continue: continue after the dropped block;
  rule_regrasp_continue: re-grasp and lift the green block using Robotwin EE
      control, append that recovery trajectory to the same KV cache, then
      continue with the model.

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
    _prepare_environment, _save_predicted_video, _video_to_uint8)
from evaluation.robotwin.eval_policy_rollout_model_steering_ablation import safe
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy
from description.utils.generate_episode_instructions import generate_episode_descriptions

DEFAULT_CONFIG = "/home/jiaxin/src/RoboTwin/policy/ACT/deploy_policy.yml"
DEFAULTS = dict(task_name="stack_blocks_two", task_config="demo_clean",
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


def green_arm(env):
    return "left" if float(env.block2.get_pose().p[0]) < 0.0 else "right"


def arm_fields(arm):
    return (0, 7) if arm == "left" else (8, 15)


def green_is_held(env, arm):
    """Contact is preferred; a TCP proximity fallback handles transient contacts."""
    try:
        contacts = env.get_gripper_actor_contact_position(env.block2.get_name())
        if contacts:
            return True
    except Exception:
        pass
    tcp = (env.robot.get_left_tcp_pose() if arm == "left"
           else env.robot.get_right_tcp_pose())
    return np.linalg.norm(np.asarray(tcp[:3]) - np.asarray(env.block2.get_pose().p)) < 0.055


def ready_to_drop(env, arm, xy_threshold, min_height):
    green = np.asarray(env.block2.get_pose().p, dtype=np.float64)
    red = np.asarray(env.block1.get_pose().p, dtype=np.float64)
    return (green_is_held(env, arm)
            and np.linalg.norm(green[:2] - red[:2]) <= xy_threshold
            and green[2] >= red[2] + min_height)


def horizontal_motion_direction(action, base, arm_start, i, j, width, targets):
    """Estimate the carried block's recent XY travel direction."""
    current = action_to_target(action[:, i, j].reshape(16), base)
    history = [np.asarray(target, dtype=np.float64) for target in targets[-8:]]
    if history:
        delta = current[arm_start:arm_start + 2] - history[0][arm_start:arm_start + 2]
    else:
        delta = np.zeros(2, dtype=np.float64)

    # The trigger commonly fires while the arm is lowering, when recent XY
    # motion can be tiny. In that case use the upcoming policy trajectory.
    if np.linalg.norm(delta) < 1e-4:
        flat_index = i * width + j
        flat_action = action.reshape(action.shape[0], -1)
        future_index = min(flat_index + 8, flat_action.shape[1] - 1)
        future = action_to_target(flat_action[:, future_index], base)
        delta = future[arm_start:arm_start + 2] - current[arm_start:arm_start + 2]
    norm = float(np.linalg.norm(delta))
    if norm < 1e-4:
        raise RuntimeError("Cannot determine a horizontal travel direction for the drop perturbation")
    direction = np.zeros(3, dtype=np.float64)
    direction[:2] = delta / norm
    return direction


def execute_policy_chunk(env, action, base, prompt, first, perturb, cfg):
    """Execute one sampled chunk and optionally move forward before releasing.

    Returns the *modified* relative actions, so the policy cache describes
    precisely what the robot saw and did rather than the unperturbed candidate.
    """
    action = np.asarray(action, dtype=np.float32).copy()
    arm = green_arm(env)
    _, grip_index = arm_fields(arm)
    steps, observations, targets = [], [], []
    start_i = 1 if first else 0
    open_remaining = int(perturb.get("open_remaining", 0))
    triggered = bool(perturb.get("triggered", False))
    forward_start = perturb.get("forward_start")
    forward_direction = perturb.get("forward_direction")
    width = int(action.shape[2])
    for i in range(start_i, action.shape[1]):
        for j in range(width):
            if (not triggered and ready_to_drop(
                    env, arm, cfg["trigger_xy_threshold"], cfg["trigger_min_height"])):
                triggered = True
                open_remaining = int(cfg["drop_open_steps"])
                perturb["trigger_chunk"] = int(perturb.get("chunk", -1))
                perturb["trigger_action_index"] = len(steps)
                arm_start, _ = arm_fields(arm)
                candidate = action_to_target(action[:, i, j].reshape(16), base)
                forward_start = candidate[arm_start:arm_start + 3].copy()
                forward_direction = horizontal_motion_direction(
                    action, base, arm_start, i, j, width, targets)
                perturb["forward_start"] = forward_start.tolist()
                perturb["forward_direction"] = forward_direction.tolist()
            if triggered and open_remaining > 0:
                total_steps = int(cfg["drop_open_steps"])
                release_steps = min(int(cfg["drop_release_steps"]), total_steps)
                move_steps = max(total_steps - release_steps, 1)
                progress = min((total_steps - open_remaining + 1) / move_steps, 1.0)
                arm_start, _ = arm_fields(arm)
                forward_xyz = (np.asarray(forward_start, dtype=np.float64)
                               + np.asarray(forward_direction, dtype=np.float64)
                               * float(cfg["drop_forward_distance"]) * progress)
                action[arm_start:arm_start + 3, i, j] = (
                    forward_xyz - base[arm_start:arm_start + 3])
                # Hold the cube during the faster forward motion and release
                # only after the commanded endpoint has reached +5 cm.
                action[grip_index, i, j] = 1.0 if open_remaining <= release_steps else 0.0
                open_remaining -= 1
            raw = action[:, i, j].reshape(16)
            target = action_to_target(raw, base)
            env.take_action(target, action_type="ee")
            steps.append(raw.copy())
            targets.append(target.copy())
            if len(steps) % 4 == 0:
                observations.append(rec.format_obs(env.get_obs(), prompt))
    perturb["triggered"] = triggered
    perturb["open_remaining"] = open_remaining
    return action, np.asarray(steps), observations, np.asarray(targets)


def settle_after_drop(env, base, prompt, arm, steps=16):
    """Hold a safe open gripper for one cache block so the dropped state is visible."""
    start = initial_pose(env.get_obs())
    _, grip_index = arm_fields(arm)
    end = start.copy()
    end[grip_index] = 1.0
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
        control = start + (target - start) * (index / steps)
        # Quaternions must stay normalized during interpolation.
        for offset in (0, 8):
            control[offset + 3:offset + 7] /= np.linalg.norm(control[offset + 3:offset + 7])
        env.take_action(control, action_type="ee")
        actions.append(target_to_action(control, base))
        targets.append(control.copy())
        if index % 4 == 0:
            observations.append(rec.format_obs(env.get_obs(), prompt))
    return actions, observations, targets


def execute_planned_primitive(env, base, prompt, arm, primitive):
    """Execute a RoboTwin grasp primitive through its collision checked path.

    ``grasp_actor`` returns primitives whose move actions have already been
    validated by the arm planner.  Replaying their endpoints with Cartesian
    interpolation can cut through the fallen object, so recovery moves must
    go through ``env.move``.
    """
    current = initial_pose(env.get_obs())
    target = current.copy()
    arm_start, grip_index = arm_fields(arm)
    if primitive.action == "move":
        target[arm_start:arm_start + 7] = np.asarray(
            primitive.target_pose, dtype=np.float64)
    else:
        target[grip_index] = float(primitive.target_gripper_pos)

    # The replayed environment may still carry the expert/demo path cache.
    # Force a fresh plan from the robot's actual post-replay joint state.
    env.need_plan = True
    env.plan_success = True
    env.move((arm, [primitive]))
    if not env.plan_success:
        raise RuntimeError(f"RoboTwin planner failed while executing {primitive.action}")

    # A planner primitive does not expose its internal EE trajectory.  Keep a
    # cache-aligned record of the commanded endpoint and four post-action
    # observations.  The physical motion itself is executed by env.move().
    obs = rec.format_obs(env.get_obs(), prompt)
    actions = np.repeat(target_to_action(target, base)[None, :], 16, axis=0)
    observations = [obs] * 4
    targets = np.repeat(target[None, :], 16, axis=0)
    return actions, observations, targets


def rule_regrasp_and_lift(env, base, prompt, lift):
    """Robotwin geometric recovery: re-grasp green at its actual fallen pose, then lift.

    It deliberately stops here: it does not move over the red block or release.
    """
    # Recovery intentionally stops after moving above the fallen cube.  The
    # policy receives the resulting visual state and decides what to do next.
    arm = "right"  # Recovery is intentionally fixed to the right arm.
    arm_start, _ = arm_fields(arm)
    actions, observations, targets, labels = [], [], [], []
    current = initial_pose(env.get_obs())
    green = np.asarray(env.block2.get_pose().p, dtype=np.float64)
    above = current.copy()
    # ``initial_pose`` contains the arm EE pose, while the gripper TCP is
    # offset from it.  Keep the EE 20 cm above the block so the actual fingers
    # remain safely above the table as well.
    above[arm_start:arm_start + 3] = [green[0], green[1], green[2] + 0.20]
    part_actions, part_obs, part_targets = execute_linear_segment(
        env, base, prompt, above, steps=16)
    actions.extend(part_actions); observations.extend(part_obs); targets.extend(part_targets)
    labels.extend(["regrasp_above"] * len(part_actions))
    return (np.asarray(actions), observations, np.asarray(targets), labels,
            {"arm": arm, "recovery_mode": "move_above_only",
             "height_above_green": 0.20,
             "green_world_xyz_after": np.asarray(env.block2.get_pose().p)})


def replay_targets(env, targets):
    for target in targets:
        env.take_action(np.asarray(target), action_type="ee")


def state_summary(env):
    return {"red_world_xyz": np.asarray(env.block1.get_pose().p),
            "green_world_xyz": np.asarray(env.block2.get_pose().p),
            "left_ee": np.asarray(env.robot.get_left_ee_pose()),
            "right_ee": np.asarray(env.robot.get_right_ee_pose()),
            "success": bool(env.eval_success)}


def drop_confirmed(env):
    """Confirm that green is back on the table rather than stacked on red.

    Do not use TCP proximity/contact here.  Immediately after release the
    gripper may remain near or briefly touch the loose cube, which does not
    mean the cube is still grasped.  For stack_blocks_two, red is already on
    the table, so equal cube-centre heights are the reliable task predicate.
    """
    green = np.asarray(env.block2.get_pose().p, dtype=np.float64)
    red = np.asarray(env.block1.get_pose().p, dtype=np.float64)
    return bool(abs(float(green[2] - red[2])) <= 0.035)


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
        # Use the exact last key frame committed for recovery.  This mirrors
        # manual_recovery_replay and avoids handing the model a different
        # observation from the one used to extend its KV history.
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
            perturb={"triggered": True, "open_remaining": 0}, cfg=cfg)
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
        # ``observations`` are sampled every four low-level actions for KV
        # alignment. Include the pre-action frame in the video so the first
        # frame is exactly the state handed to the model.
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
    recovery = rule_regrasp_and_lift(
        env, base, prompt, base_cfg["recovery_lift"])
    prefix_real = []
    continuation = run_continuation(
        env, model, base, prompt, base_cfg,
        root / "rule_regrasp_continue", prefix_real,
        "rule_regrasp_continue", recovery=recovery)
    write_json({
        "experiment": "kv_failure_history_continuation",
        "resumed": True,
        "scene_seed": int(base_cfg["scene_seed"]),
        "prompt": prompt,
        "prefix_targets": str(targets_path),
        "rule_regrasp_continue": continuation,
    }, root / "resume_report.json")
    return continuation


def run(cfg):
    env, env_args = _prepare_environment(cfg)
    env_args["eval_mode"] = True
    model = WebsocketClientPolicy(port=int(cfg["port"]))
    root = Path(cfg["output_dir"] or Path(cfg["save_root"]) / "kv_failure_history" /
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
        perturb = {"triggered": False, "open_remaining": 0}
        prefix_videos = []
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
                                   "drop_triggered": bool(perturb["triggered"]),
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
                prefix_videos.append(video)
                _save_predicted_video(video, chunk_dir / "predicted_video.mp4", cfg["video_fps"])
            save_real_video(chunk_dir / "real_execution.mp4", observations, cfg["video_fps"])
            first = False
            if perturb["triggered"] and perturb["open_remaining"] <= 0:
                break
        if not perturb["triggered"]:
            raise RuntimeError("Never reached green-over-red placement trigger. Increase --max-prefix-chunks "
                               "or relax --trigger-xy-threshold.")
        settle_actions, settle_obs, settle_targets = settle_after_drop(
            env, base, prompt, green_arm(env))
        cache_history(model, settle_obs, settle_actions)
        prefix_targets.extend(settle_targets)
        prefix_real.extend(settle_obs)
        settled_state = state_summary(env)
        prefix_reports.append({"stage": "post_drop_settle", "steps": len(settle_actions),
                               "drop_confirmed": drop_confirmed(env),
                               "height_delta_green_minus_red": float(
                                   env.block2.get_pose().p[2] - env.block1.get_pose().p[2]),
                               "state_after": settled_state})
        write_json({"prompt": prompt, "trigger": perturb,
                    "chunks": prefix_reports}, root / "prefix" / "diagnostics.json")
        if not drop_confirmed(env):
            raise RuntimeError(
                "The green block is not on the table after the open-gripper settle block; "
                f"green={settled_state['green_world_xyz']}, "
                f"red={settled_state['red_world_xyz']}. No branch was run.")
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
        recovery = rule_regrasp_and_lift(env, base, prompt, cfg["recovery_lift"])
        regrasp = run_continuation(env, model, base, prompt, cfg,
                                  root / "rule_regrasp_continue", prefix_real,
                                  "rule_regrasp_continue", recovery=recovery)
        report = {
            "experiment": "kv_failure_history_continuation",
            "meaning": "Both branches start from the same saved failure KV. The recovery branch "
                       "appends hard-coded re-grasp observations/actions instead of rolling KV back.",
            "scene_seed": int(cfg["scene_seed"]), "prompt": prompt,
            "config": {key: cfg[key] for key in (
                "video_seed", "action_seed", "max_prefix_chunks", "continuation_chunks",
                "drop_open_steps", "drop_release_steps", "drop_forward_distance",
                "trigger_xy_threshold", "trigger_min_height", "recovery_lift")},
            "failure_trigger": perturb, "failure_state": failure_state,
            "replayed_failure_state": replay_state, "prefix": prefix_reports,
            "direct_continue": direct, "rule_regrasp_continue": regrasp,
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
    parser.add_argument("--drop-open-steps", type=int, default=16)
    parser.add_argument("--drop-release-steps", type=int, default=4)
    parser.add_argument("--drop-forward-distance", type=float, default=0.15)
    parser.add_argument("--trigger-xy-threshold", type=float, default=0.10)
    parser.add_argument("--trigger-min-height", type=float, default=0.035)
    parser.add_argument("--recovery-lift", type=float, default=0.07)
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
    return cfg


if __name__ == "__main__":
    Sapien_TEST()
    run(parse_args())
