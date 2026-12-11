#!/usr/bin/env python3
"""Paired 2x2 ablation of prompt replacement and anchor rollback."""
import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.robotwin import eval_policy_rollout_recovery_replay_manual as common
from evaluation.robotwin import eval_policy_rollout_safe_jev_replan_recovery as rec
from evaluation.robotwin.eval_policy_rollout_candidate_test import (
    _prepare_environment, _save_predicted_video)
from evaluation.robotwin.eval_policy_rollout_model_steering_ablation import (
    digest, geometry, safe)
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy

DEFAULT_CONFIG = "/home/jiaxin/src/RoboTwin/policy/ACT/deploy_policy.yml"
DEFAULT_BUFFER = "/home/jiaxin/src/RoboTwin/results/eval_policy_rollout/jev-sbt-recovery/online_buffers"
DEFAULT_PROMPT = "pick up the red block."
DEFAULTS = dict(
    task_name="stack_blocks_two", task_config="demo_clean",
    train_config_name=0, model_name=0, ckpt_setting=0, policy_name="ACT",
    save_root="/home/jiaxin/src/RoboTwin/results", port=1107,
    video_guidance_scale=5.0, action_guidance_scale=1.0)


def write_json(value, path):
    Path(path).write_text(
        json.dumps(safe(value), indent=2, ensure_ascii=False), encoding="utf-8")


def prepare_trigger_state(env, env_args, model, scene_seed, original_prompt,
                          anchor_sample, anchor_steps, failure_steps,
                          rollback, step_limit):
    """Replay through the trigger; optionally append a physical rollback."""
    env.setup_demo(now_ep_num=0, seed=scene_seed, is_test=True, **env_args)
    env.set_instruction(instruction=original_prompt)
    raw = env.get_obs()
    base = common.init_pose(raw)
    initial = rec.format_obs(raw, original_prompt)

    anchor_ee, anchor_obs = common.replay(
        env, anchor_steps, base, original_prompt)
    common.commit_anchor(
        model, original_prompt, initial, anchor_obs, anchor_steps,
        np.asarray(anchor_sample["policy_action"]).shape)

    failure_ee, failure_obs = common.replay(
        env, failure_steps, base, original_prompt)
    failure_cache = common.commit_continuous_history(
        model, failure_obs, failure_steps)
    reverse_obs, reverse_cache, reversed_actions = [], None, 0

    if rollback:
        all_ee = anchor_ee + failure_ee
        reverse_targets = list(
            reversed(all_ee[len(anchor_ee) - 1:len(all_ee) - 1]))
        reverse_steps = [common.relative_pose(target, base)
                         for target in reverse_targets]
        ok, reversed_actions, reverse_obs = rec.reverse_to_anchor(
            env, all_ee, len(anchor_ee), base, step_limit,
            observation_fn=lambda: rec.format_obs(env.get_obs(), original_prompt))
        if not ok:
            raise RuntimeError("step limit prevents rollback")
        if reversed_actions != len(reverse_steps):
            raise RuntimeError(
                f"reverse action mismatch: env={reversed_actions}, "
                f"cache={len(reverse_steps)}")
        reverse_cache = common.commit_continuous_history(
            model, reverse_obs, reverse_steps)

    endpoint_raw = env.get_obs()
    endpoint = rec.format_obs(endpoint_raw, original_prompt)
    # Express the physical mid-episode pose in the exact 16-D action
    # coordinate system used by policy outputs.  This prevents a fresh
    # frame-0 recovery branch from being clamped to the training-set median
    # pose for its first action frame.
    current_action_condition = common.relative_pose(
        common.init_pose(endpoint_raw), base)
    timeline = [initial] + anchor_obs + failure_obs + reverse_obs
    return dict(
        obs=endpoint, base=base, timeline=timeline,
        current_action_condition=current_action_condition,
        reversed_actions=reversed_actions,
        failure_cache=failure_cache, reverse_cache=reverse_cache,
        cache_before_prompt=common.compact_cache_summary(model),
        state_hash=digest(endpoint["observation.state"]),
        visual_hash=digest(np.concatenate([
            np.asarray(endpoint[key]).reshape(-1) for key in sorted(endpoint)
            if key.startswith("observation.images.")])))


def save_policy_state(model, state_name):
    response = model.infer({"save_policy_state": True, "state_name": state_name})
    if not isinstance(response, dict) or not response.get("saved", False):
        raise RuntimeError(
            "server lacks save_policy_state; restart updated wan_va_server.py")
    return response


def restore_policy_state(model, state_name):
    response = model.infer({"restore_policy_state": True,
                            "state_name": state_name, "consume": True})
    if (not isinstance(response, dict)
            or not response.get("policy_kv_restored", False)
            or not response.get("vae_cache_restored", False)):
        raise RuntimeError(
            "server lacks restore_policy_state; restart updated wan_va_server.py")
    return response


def cache_record(cache):
    if cache is None:
        return None
    return dict(
        source_action_count=cache["source_action_count"],
        padded_action_count=cache["padded_action_count"],
        source_observation_count=cache["source_observation_count"],
        padded_observation_count=cache["padded_observation_count"],
        action_shape=cache["cache_action"].shape,
        committed_latent_hash=digest(cache["committed_latent"]))


def action_prefix(action, maximum_steps):
    """Return at most maximum_steps while preserving execute()'s [16, N] layout."""
    flat = np.asarray(action).reshape(16, -1)
    return flat[:, :max(0, min(int(maximum_steps), flat.shape[1]))]


def run_branch(env, env_args, model, cfg, output_dir, branch_name,
               rollback, replace_prompt, scene_seed, original_prompt,
               anchor_sample, anchor_steps, failure_steps):
    output_dir.mkdir(parents=True, exist_ok=True)
    state = prepare_trigger_state(
        env, env_args, model, scene_seed, original_prompt, anchor_sample,
        anchor_steps, failure_steps, rollback, cfg["step_limit"])
    active_prompt = cfg["recovery_prompt"] if replace_prompt else original_prompt
    snapshot_name = None
    snapshot_response = None
    if replace_prompt:
        snapshot_name = f"prompt_recovery_{cfg['sampling_seed']}_{branch_name}"
        snapshot_response = save_policy_state(model, snapshot_name)
        # The recovery policy is a genuinely independent frame-0 branch. It
        # sees only current reality and the short recovery instruction.
        model.infer({"reset": True, "prompt": active_prompt})
    cache_used_for_inference = common.compact_cache_summary(model)

    infer_request = {
        "obs": state["obs"], "prompt": active_prompt,
        "video_sampling_seed": cfg["sampling_seed"],
        "action_sampling_seed": cfg["sampling_seed"],
        "video_guidance_scale": cfg["video_guidance_scale"],
        "action_guidance_scale": cfg["action_guidance_scale"],
        "decode_latent": True,
    }
    # Only the independent, empty-cache prompt branch needs this override.
    # Existing rollout inference remains byte-for-byte compatible because it
    # does not send action_condition and the server retains the zero fallback.
    if replace_prompt:
        infer_request["action_condition"] = state["current_action_condition"]
    result = model.infer(infer_request)
    action = np.asarray(result["action"]).copy()
    latent = result.get("latent", result.get("latents"))
    if latent is None:
        raise KeyError(f"policy response is missing latent: {sorted(result)}")
    latent = np.asarray(latent).copy()
    np.save(output_dir / "replanned_action.npy", action)
    np.save(output_dir / "replanned_latent.npy", latent)
    if result.get("video") is not None:
        _save_predicted_video(
            np.asarray(result["video"]),
            output_dir / "replanned_predicted_video.mp4", cfg["video_fps"])

    # Observations are tagged with the original task because, after restoring
    # the main branch, this real execution is appended to the original task.
    physical_steps = len(anchor_steps) + len(failure_steps) + state["reversed_actions"]
    first_action = action
    if cfg["run_full_episode"]:
        first_action = action_prefix(action, cfg["step_limit"] - physical_steps)
    real_obs, executed, success = common.execute(
        env, first_action, state["base"], original_prompt)
    physical_steps += executed
    success_after_replanned_chunk = bool(success)
    imageio.mimsave(
        output_dir / "replanned_real_execution.mp4",
        [common.panel(item) for item in real_obs], fps=cfg["video_fps"])
    timeline = state["timeline"] + real_obs[1:]

    restore_response = None
    appended_recovery_cache = None
    cache_after_restore = None
    if replace_prompt:
        # Discard all imagined/prediction state from the temporary branch,
        # restore the long-horizon task state, then append only what physically
        # happened in the environment.
        restore_response = restore_policy_state(model, snapshot_name)
        cache_after_restore = common.compact_cache_summary(model)
        action_steps = np.asarray(action).reshape(16, -1).T[:executed]
        actual_observations = real_obs[1:]
        if len(action_steps) and actual_observations:
            appended_recovery_cache = common.commit_continuous_history(
                model, actual_observations, action_steps)

    # In the ordinary (non-forked) branch the first executed candidate must
    # also replace its prediction cache with reality before continuation.
    if cfg["run_full_episode"] and not replace_prompt and executed:
        action_steps = np.asarray(first_action).reshape(16, -1).T[:executed]
        actual_observations = real_obs[1:]
        if len(action_steps) and actual_observations:
            appended_recovery_cache = common.commit_continuous_history(
                model, actual_observations, action_steps)

    continuation_chunks = []
    continuation_index = 0
    while (cfg["run_full_episode"] and not success
           and physical_steps < cfg["step_limit"]):
        current_obs = rec.format_obs(env.get_obs(), original_prompt)
        continuation_seed = int(cfg["sampling_seed"]) + continuation_index + 1
        continuation_result = model.infer({
            "obs": current_obs,
            "prompt": original_prompt,
            "video_sampling_seed": continuation_seed,
            "action_sampling_seed": continuation_seed,
            "video_guidance_scale": cfg["video_guidance_scale"],
            "action_guidance_scale": cfg["action_guidance_scale"],
            "decode_latent": True,
        })
        continuation_action = np.asarray(continuation_result["action"]).copy()
        limited_action = action_prefix(
            continuation_action, cfg["step_limit"] - physical_steps)
        chunk_obs, chunk_executed, success = common.execute(
            env, limited_action, state["base"], original_prompt)
        physical_steps += chunk_executed
        timeline.extend(chunk_obs[1:])

        chunk_dir = output_dir / "continuation" / f"chunk_{continuation_index:03d}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        np.save(chunk_dir / "action.npy", continuation_action)
        latent_value = continuation_result.get(
            "latent", continuation_result.get("latents"))
        if latent_value is not None:
            np.save(chunk_dir / "latent.npy", np.asarray(latent_value))
        if continuation_result.get("video") is not None:
            _save_predicted_video(
                np.asarray(continuation_result["video"]),
                chunk_dir / "predicted_video.mp4", cfg["video_fps"])
        imageio.mimsave(
            chunk_dir / "real_execution.mp4",
            [common.panel(item) for item in chunk_obs], fps=cfg["video_fps"])

        cache_info = None
        executed_steps = np.asarray(limited_action).reshape(16, -1).T[:chunk_executed]
        if len(executed_steps) and len(chunk_obs) > 1:
            cache_info = common.commit_continuous_history(
                model, chunk_obs[1:], executed_steps)
        continuation_chunks.append(dict(
            index=continuation_index,
            sampling_seed=continuation_seed,
            executed_actions=chunk_executed,
            cumulative_physical_steps=physical_steps,
            success=bool(success),
            cache=cache_record(cache_info),
            output_dir=chunk_dir))
        continuation_index += 1
        if chunk_executed == 0:
            break

    imageio.mimsave(
        output_dir / "complete_real_timeline.mp4",
        [common.panel(item) for item in timeline], fps=cfg["video_fps"])

    report = dict(
        branch=branch_name, rollback_to_anchor=rollback,
        prompt_replaced=replace_prompt, original_prompt=original_prompt,
        recovery_inference_prompt=active_prompt,
        main_prompt_after_restore=(
            restore_response.get("current_prompt") if restore_response else original_prompt),
        snapshot_name=snapshot_name,
        snapshot_response=snapshot_response,
        restore_response=restore_response,
        paired_sampling_seed=cfg["sampling_seed"],
        physical_state_hash=state["state_hash"],
        physical_visual_hash=state["visual_hash"],
        frame0_action_condition=(
            state["current_action_condition"] if replace_prompt else None),
        reversed_actions=state["reversed_actions"],
        failure_cache=cache_record(state["failure_cache"]),
        reverse_cache=cache_record(state["reverse_cache"]),
        cache_before_fork=state["cache_before_prompt"],
        cache_used_for_inference=cache_used_for_inference,
        cache_after_restore=cache_after_restore,
        appended_recovery_cache=cache_record(appended_recovery_cache),
        replanned_action_hash=digest(action),
        replanned_latent_hash=digest(latent),
        replanned_action_geometry=geometry(action),
        replanned_executed_actions=executed,
        env_success_after_replanned_chunk=success_after_replanned_chunk,
        run_full_episode=cfg["run_full_episode"],
        final_episode_success=bool(success),
        total_physical_steps=physical_steps,
        continuation_chunks=continuation_chunks,
        output_dir=output_dir)
    write_json(report, output_dir / "result.json")
    return report


def run(cfg):
    anchor_sample, failure_sample, anchor_steps, failure_steps = common.load_source(
        cfg["buffer_dir"], cfg["source_episode"], cfg["anchor_chunk"],
        cfg["failure_chunk"])
    scene_seed = int(anchor_sample["seed"])
    original_prompt = str(anchor_sample["prompt"])
    if int(failure_sample["seed"]) != scene_seed:
        raise ValueError("source chunks have different scene seeds")
    env, env_args = _prepare_environment(cfg)
    env_args["eval_mode"] = True
    model = WebsocketClientPolicy(port=int(cfg["port"]))
    root = Path(cfg["output_dir"] or Path(cfg["save_root"]) /
                "recovery_prompt_ablation" / cfg["task_name"] /
                f"scene-{scene_seed}-episode-{cfg['source_episode']}")
    root.mkdir(parents=True, exist_ok=True)
    conditions = (
        ("direct_replan", False, False),
        ("prompt_replan", False, True),
        ("direct_anchor_replan", True, False),
        ("prompt_anchor_replan", True, True),
    )
    branches = []
    try:
        for sampling_seed in cfg["sampling_seeds"]:
            paired_cfg = dict(cfg)
            paired_cfg["sampling_seed"] = int(sampling_seed)
            seed_root = root / f"sampling_seed_{sampling_seed}"
            for branch_name, rollback, replace_prompt in conditions:
                branch = run_branch(
                    env, env_args, model, paired_cfg,
                    seed_root / branch_name, branch_name, rollback,
                    replace_prompt, scene_seed, original_prompt, anchor_sample,
                    anchor_steps, failure_steps)
                branches.append(branch)
                env.close_env()
        report = dict(
            experiment="paired_prompt_x_anchor_rollback_ablation",
            source_buffer=cfg["buffer_dir"],
            source_episode=cfg["source_episode"], scene_seed=scene_seed,
            original_prompt=original_prompt,
            recovery_prompt=cfg["recovery_prompt"],
            anchor_chunk=cfg["anchor_chunk"],
            failure_chunk=cfg["failure_chunk"],
            sampling_seeds=cfg["sampling_seeds"],
            conditions=[name for name, _, _ in conditions],
            branches=branches)
        write_json(report, root / "comparison_report.json")
        print(json.dumps(safe({
            "output_dir": root,
            "runs": len(branches),
            "sampling_seeds": cfg["sampling_seeds"],
        }), indent=2, ensure_ascii=False))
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
    parser.add_argument("--recovery-prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--sampling-seeds",
        default="12346,12347,12348,12349,12350,12351,12352,12353")
    parser.add_argument("--port", type=int)
    parser.add_argument("--save_root")
    parser.add_argument("--output-dir")
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument("--step-limit", type=int, default=400)
    parser.add_argument(
        "--run-full-episode", action="store_true",
        help="Continue normal original-task rollout after the tested replan chunk.")
    parser.add_argument("--video_guidance_scale", type=float)
    parser.add_argument("--action_guidance_scale", type=float)
    args = parser.parse_args()

    config_path = common.resolve_config_path(args.config)
    with config_path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream) or {}
    for key, value in DEFAULTS.items():
        if cfg.get(key) is None:
            cfg[key] = value
    if args.overrides:
        if len(args.overrides) % 2:
            parser.error("--overrides requires KEY VALUE pairs")
        for index in range(0, len(args.overrides), 2):
            cfg[args.overrides[index].lstrip("-")] = yaml.safe_load(
                args.overrides[index + 1])
    for key in ("port", "save_root", "video_guidance_scale",
                "action_guidance_scale"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    sampling_seeds = [int(value.strip()) for value in
                      args.sampling_seeds.split(",") if value.strip()]
    if not sampling_seeds:
        parser.error("--sampling-seeds cannot be empty")
    if len(sampling_seeds) != len(set(sampling_seeds)):
        parser.error("--sampling-seeds contains duplicates")
    cfg.update(
        buffer_dir=args.buffer_dir, source_episode=args.source_episode,
        anchor_chunk=args.anchor_chunk, failure_chunk=args.failure_chunk,
        recovery_prompt=args.recovery_prompt, sampling_seeds=sampling_seeds,
        output_dir=args.output_dir, video_fps=args.video_fps,
        step_limit=args.step_limit, run_full_episode=args.run_full_episode)
    return cfg


if __name__ == "__main__":
    Sapien_TEST()
    run(parse_args())
