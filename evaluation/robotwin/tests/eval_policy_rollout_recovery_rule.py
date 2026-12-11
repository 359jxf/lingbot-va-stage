#!/usr/bin/env python3
"""Direct replan at the recovery-trigger frame; no anchor rollback."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
import imageio.v2 as imageio
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.robotwin import eval_policy_rollout_anchor_test as anchor
from evaluation.robotwin import eval_policy_rollout_safe_jev_replan_recovery as rec
from evaluation.robotwin.eval_policy_rollout_candidate_test import _prepare_environment, _save_predicted_video
from evaluation.robotwin.eval_policy_rollout_model_steering_ablation import digest, geometry, safe
from evaluation.robotwin.online_rollout_utils import OnlineDataBuffer
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy

DEFAULT_CONFIG = "/home/jiaxin/src/RoboTwin/policy/ACT/deploy_policy.yml"
DEFAULT_BUFFER = "/home/jiaxin/src/RoboTwin/results/eval_policy_rollout/jev-sbt-recovery/online_buffers"
DEFAULTS = dict(task_name="stack_blocks_two", task_config="demo_clean", train_config_name=0,
                model_name=0, ckpt_setting=0, policy_name="ACT",
                save_root="/home/jiaxin/src/RoboTwin/results", port=1107,
                video_guidance_scale=5.0, action_guidance_scale=1.0)


def write_json(value, path):
    Path(path).write_text(json.dumps(safe(value), indent=2, ensure_ascii=False), encoding="utf-8")


def config_path(value):
    path = Path(value).expanduser()
    candidates = [path] + ([] if path.is_absolute() else [ROOT / path, Path("/home/jiaxin/src/RoboTwin") / path])
    if "policy/lingbot/" in str(path).lower():
        candidates.append(Path(DEFAULT_CONFIG))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Deployment config not found: {value}. Tried: {candidates}")


def load_source(path, episode, anchor_chunk, failure_chunk):
    buffer = OnlineDataBuffer(name="policy", capacity=100000)
    buffer.load(Path(path))
    samples = [x for x in buffer.samples if int(x.get("episode", -1)) == episode
               or int(x.get("raw_episode", -1)) == episode]
    chunks = {int(x["chunk"]): x for x in samples}
    try:
        anchor_sample, failure_sample = chunks[anchor_chunk], chunks[failure_chunk]
    except KeyError as error:
        raise RuntimeError(f"episode {episode}: need chunks {anchor_chunk},{failure_chunk}; have {sorted(chunks)}") from error
    return (anchor_sample, failure_sample, np.asarray(anchor_sample["policy_executed_steps"]),
            np.asarray(failure_sample["policy_executed_steps"]))


def initial_pose(raw):
    pose = raw["endpose"]
    return np.asarray(pose["left_endpose"] + [pose["left_gripper"]]
                      + pose["right_endpose"] + [pose["right_gripper"]], dtype=np.float64)


def target_from_step(step, base):
    step = np.asarray(step)
    if step.shape != (16,):
        raise ValueError(f"expected 16-D step, got {step.shape}")
    target = anchor.add_init_pose(step, base)
    return np.r_[target[:3], target[3:7] / np.linalg.norm(target[3:7]),
                 target[7:11], target[11:15] / np.linalg.norm(target[11:15]), target[15]]


def replay(env, steps, base, prompt):
    observations = []
    for index, step in enumerate(np.asarray(steps), 1):
        env.take_action(target_from_step(step, base), action_type="ee")
        if index % 4 == 0 or index == len(steps):
            observations.append(rec.format_obs(env.get_obs(), prompt))
    return observations


def commit_anchor(model, prompt, initial, observations, steps, policy_shape):
    model.infer({"reset": True, "prompt": prompt})
    model.infer({"obs": initial, "prompt": prompt})
    _, chunks, width = map(int, policy_shape)
    obs, action = rec.pad_policy_cache_inputs(list(observations), list(np.asarray(steps)),
                                              (16, chunks - 1, width))
    model.infer({"obs": obs, "state": action, "compute_kv_cache": True,
                 "return_committed_latent": True})


def commit_failure_prefix(model, observations, steps):
    """Append the trigger trajectory; deliberately do not reverse to an anchor."""
    steps = list(np.asarray(steps, dtype=np.float32))
    obs, action = rec.pad_policy_cache_inputs(list(observations), steps,
                                               (16, int(np.ceil(len(steps) / 16)), 16))
    response = model.infer({"obs": obs, "state": action, "compute_kv_cache": True,
                            "return_committed_latent": True})
    return {"action_count": len(steps), "key_frame_count": len(observations),
            "cache_action_shape": list(action.shape),
            "cache_hash": digest(rec._rollback_committed_latent(response))}


def red_block_displacement(env):
    """World-frame vector: red-block xyz minus each TCP xyz, in metres."""
    if not hasattr(env, "block1"):
        raise AttributeError("This metric currently supports stack_blocks_two, where block1 is red.")
    block = np.asarray(env.block1.get_pose().p, dtype=np.float64)
    tcp = {"left": np.asarray(env.robot.get_left_tcp_pose()[:3], dtype=np.float64),
           "right": np.asarray(env.robot.get_right_tcp_pose()[:3], dtype=np.float64)}
    offsets = {arm: block - xyz for arm, xyz in tcp.items()}
    nearest = min(offsets, key=lambda arm: np.linalg.norm(offsets[arm]))
    return {"frame": "world", "red_block_world_xyz_m": block, "tcp_world_xyz_m": tcp,
            "red_block_minus_tcp_xyz_m": offsets, "nearest_gripper": nearest,
            "nearest_gripper_xyz_displacement_m": offsets[nearest]}


def relative_pose(target, initial):
    """Convert an absolute two-arm EE target back to the policy's 16-D action."""
    result = np.empty(16, dtype=np.float32)
    for offset in (0, 8):
        result[offset:offset + 3] = target[offset:offset + 3] - initial[offset:offset + 3]
        result[offset + 3:offset + 7] = (
            R.from_quat(initial[offset + 3:offset + 7]).inv()
            * R.from_quat(target[offset + 3:offset + 7])).as_quat()
        result[offset + 7] = target[offset + 7]
    return result


def align_left_gripper_to_red_block(env, base, prompt, z_clearance, steps=16):
    """Move the left TCP above the red block while opening its gripper.

    EE control accepts the motion-group end-pose rather than the TCP pose.  The
    current TCP-to-EE world offset is therefore applied to the target, so the
    left TCP ends at red_block.xy and red_block.z + z_clearance.
    """
    if not hasattr(env, "block1"):
        raise AttributeError("Left-gripper alignment currently supports stack_blocks_two, where block1 is red.")
    if steps != 16:
        raise ValueError("alignment must use 16 actions so it forms one policy cache block")

    start = initial_pose(env.get_obs())
    red_xyz = np.asarray(env.block1.get_pose().p, dtype=np.float64)
    left_tcp_xyz = np.asarray(env.robot.get_left_tcp_pose()[:3], dtype=np.float64)
    desired_tcp_xyz = red_xyz + np.array([0.0, 0.0, z_clearance], dtype=np.float64)
    target = start.copy()
    target[:3] += desired_tcp_xyz - left_tcp_xyz
    # The left gripper is index 7 in the two-arm 16-D EE target.  Interpolate
    # this in the same 16 actions as the Cartesian alignment; do not append a
    # separate open-gripper cache block.
    target[7] = 1.0

    actions, observations = [], []
    for index in range(1, steps + 1):
        absolute = start + (target - start) * (index / steps)
        env.take_action(absolute, action_type="ee")
        actions.append(relative_pose(absolute, base))
        if index % 4 == 0:
            observations.append(rec.format_obs(env.get_obs(), prompt))

    final_tcp_xyz = np.asarray(env.robot.get_left_tcp_pose()[:3], dtype=np.float64)
    return {
        "action_count": steps,
        "actions": np.asarray(actions, dtype=np.float32),
        "observations": observations,
        "red_block_world_xyz_m": red_xyz,
        "target_left_tcp_world_xyz_m": desired_tcp_xyz,
        "final_left_tcp_world_xyz_m": final_tcp_xyz,
        "final_red_block_minus_left_tcp_xyz_m": red_xyz - final_tcp_xyz,
        "z_clearance_m": z_clearance,
        "target_left_gripper": 1.0,
        "final_left_gripper": float(initial_pose(env.get_obs())[7]),
    }


def panel(obs):
    """Combine the three policy RGB views into one video frame."""
    from PIL import Image
    keys = ("observation.images.cam_high", "observation.images.cam_left_wrist",
            "observation.images.cam_right_wrist")
    images = [np.asarray(obs[key]).astype(np.uint8) for key in keys]
    height = min(image.shape[0] for image in images)
    resized = []
    for image in images:
        if image.shape[0] != height:
            image = np.asarray(Image.fromarray(image).resize(
                (round(image.shape[1] * height / image.shape[0]), height)))
        resized.append(image)
    return np.concatenate(resized, axis=1)


def save_real_video(path, observations, fps):
    if observations:
        imageio.mimsave(path, [panel(obs) for obs in observations], fps=fps)


def execute(env, action, base, prompt):
    observations = [rec.format_obs(env.get_obs(), prompt)]
    count = 0
    for step in np.asarray(action).reshape(16, -1).T:
        env.take_action(target_from_step(step, base), action_type="ee")
        count += 1
        if count % 4 == 0 or env.eval_success:
            observations.append(rec.format_obs(env.get_obs(), prompt))
        if env.eval_success:
            break
    return observations, count, bool(env.eval_success)


def run(cfg):
    anchor_sample, failure_sample, anchor_steps, failure_steps = load_source(
        cfg["buffer_dir"], cfg["source_episode"], cfg["anchor_chunk"], cfg["failure_chunk"])
    scene_seed, prompt = int(anchor_sample["seed"]), str(anchor_sample["prompt"])
    if int(failure_sample["seed"]) != scene_seed:
        raise ValueError("source chunks have different seeds")
    env, env_args = _prepare_environment(cfg)
    env_args["eval_mode"] = True
    model = WebsocketClientPolicy(port=int(cfg["port"]))
    root = Path(cfg["output_dir"] or Path(cfg["save_root"]) / "direct_recovery" /
                cfg["task_name"] / f"scene-{scene_seed}-episode-{cfg['source_episode']}")
    root.mkdir(parents=True, exist_ok=True)
    reports = []
    try:
        for seed in cfg["sampling_seeds"]:
            env.setup_demo(now_ep_num=0, seed=scene_seed, is_test=True, **env_args)
            env.set_instruction(instruction=prompt)
            raw = env.get_obs()
            base, initial = initial_pose(raw), rec.format_obs(raw, prompt)
            anchor_obs = replay(env, anchor_steps, base, prompt)
            commit_anchor(model, prompt, initial, anchor_obs, anchor_steps,
                          np.asarray(anchor_sample["policy_action"]).shape)
            failure_obs = replay(env, failure_steps, base, prompt)
            history = commit_failure_prefix(model, failure_obs, failure_steps)

            # The exact last physical state before recovery. No reverse_to_anchor call.
            trigger_metric = red_block_displacement(env)
            alignment = align_left_gripper_to_red_block(
                env, base, prompt, cfg["recovery_z_clearance"])
            alignment_history = commit_failure_prefix(
                model, alignment["observations"], alignment["actions"])
            result = model.infer({"obs": rec.format_obs(env.get_obs(), prompt), "prompt": prompt,
                "video_sampling_seed": int(seed), "action_sampling_seed": int(seed),
                "video_guidance_scale": cfg["video_guidance_scale"],
                "action_guidance_scale": cfg["action_guidance_scale"], "decode_latent": True})
            action = np.asarray(result["action"]).copy()
            latent = result.get("latent", result.get("latents"))
            if latent is None:
                raise KeyError(f"missing latent: {sorted(result)}")
            replan_obs, executed, success = execute(env, action, base, prompt)
            output = root / f"sampling_seed_{seed}"
            output.mkdir(exist_ok=True)
            np.save(output / "replanned_action.npy", action)
            np.save(output / "replanned_latent.npy", np.asarray(latent))
            if result.get("video") is not None:
                _save_predicted_video(np.asarray(result["video"]),
                                      output / "replanned_predicted_video.mp4", cfg["video_fps"])
            save_real_video(output / "replanned_real_execution.mp4", replan_obs, cfg["video_fps"])
            save_real_video(output / "complete_real_execution.mp4",
                            [initial] + anchor_obs + failure_obs + alignment["observations"] + replan_obs[1:],
                            cfg["video_fps"])
            report = {"experiment": "direct_replan_at_recovery_trigger", "condition": "direct",
                      "sampling_seed": int(seed), "scene_seed": scene_seed,
                      "source_episode": cfg["source_episode"], "anchor_chunk": cfg["anchor_chunk"],
                      "failure_chunk": cfg["failure_chunk"], "anchor_rollback": False,
                      "reversed_actions": 0, "trigger_red_block_to_gripper": trigger_metric,
                      "failure_history": history, "left_gripper_alignment": alignment,
                      "alignment_history_written_to_cache": alignment_history,
                      "replanned_action_geometry": geometry(action),
                      "replanned_action_hash": digest(action),
                      "replanned_latent_hash": digest(np.asarray(latent)),
                      "replanned_executed_actions": executed,
                      "env_success_after_replanned_chunk": success}
            write_json(report, output / "result.json")
            reports.append(report)
            env.close_env()
        summary = {"experiment": "direct_replan_at_recovery_trigger", "conditions": ["direct"],
                   "anchor_rollback": False, "runs": reports}
        write_json(summary, root / "report.json")
        print(json.dumps(safe(summary), indent=2, ensure_ascii=False))
    finally:
        env.close_env()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    parser.add_argument("--buffer-dir", default=DEFAULT_BUFFER)
    parser.add_argument("--source-episode", type=int, default=1)
    parser.add_argument("--anchor-chunk", type=int, default=0)
    parser.add_argument("--failure-chunk", type=int, default=1)
    parser.add_argument("--sampling-seeds", default="12346")
    parser.add_argument("--port", type=int)
    parser.add_argument("--save-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--video_guidance_scale", type=float)
    parser.add_argument("--action_guidance_scale", type=float)
    parser.add_argument("--recovery-z-clearance", type=float, default=0.10,
                        help="Vertical TCP clearance above the red block, in metres.")
    parser.add_argument("--video-fps", type=int, default=10)
    args = parser.parse_args()
    with config_path(args.config).open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    # Deployment YAMLs often explicitly contain ``null`` placeholders.  Those
    # must be treated like absent values; dict.setdefault would preserve them
    # and make _prepare_environment look for task_config/None.yml.
    for key, value in DEFAULTS.items():
        if cfg.get(key) is None:
            cfg[key] = value
    if args.overrides:
        if len(args.overrides) % 2:
            parser.error("--overrides requires KEY VALUE pairs")
        for index in range(0, len(args.overrides), 2):
            cfg[args.overrides[index].lstrip("-")] = yaml.safe_load(args.overrides[index + 1])
    for key in ("port", "save_root", "video_guidance_scale", "action_guidance_scale"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    seeds = [int(value.strip()) for value in args.sampling_seeds.split(",") if value.strip()]
    if not seeds or len(seeds) != len(set(seeds)):
        parser.error("--sampling-seeds must be non-empty and unique")
    cfg.update(buffer_dir=args.buffer_dir, source_episode=args.source_episode,
               anchor_chunk=args.anchor_chunk, failure_chunk=args.failure_chunk,
               sampling_seeds=seeds, output_dir=args.output_dir,
               recovery_z_clearance=args.recovery_z_clearance, video_fps=args.video_fps)
    return cfg


if __name__ == "__main__":
    Sapien_TEST()
    run(parse_args())
