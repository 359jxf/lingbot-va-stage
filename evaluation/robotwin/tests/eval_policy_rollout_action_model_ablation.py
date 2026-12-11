#!/usr/bin/env python3
"""Run a 2x2 ablation across good/bad WAN video and action models.

By default the intervention happens at the identical physical task start,
before either policy executes an action.  Each action model then consumes both
generated video latents with the same action seed, producing good-video/good-
action, bad-video/good-action, good-video/bad-action, and bad-video/bad-action
candidates.  A nonzero anchor prefix remains available for follow-up tests.
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.robotwin import eval_policy_rollout_anchor_test as recovery
from evaluation.robotwin.eval_policy_rollout_attn_test import (
    _find_valid_expert_scene,
    _json_safe,
)
from evaluation.robotwin.eval_policy_rollout_candidate_test import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_RUN_CONFIG,
    _execute_anchor_prefix,
    _execute_candidate_from_start,
    _prepare_environment,
    _save_predicted_video,
)
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy


DEFAULT_FIXED_PROMPT = (
    "Use the left arm to move red block and the right arm to stack green block."
)


def _digest(value):
    array = np.ascontiguousarray(np.asarray(value))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _error(action, reference):
    difference = np.asarray(action, dtype=np.float32) - np.asarray(
        reference, dtype=np.float32
    )
    return {
        "mae": float(np.abs(difference).mean()),
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "max_abs": float(np.abs(difference).max()),
    }


def _normal_sample(model, request):
    response = model.infer(request)
    return (
        response,
        np.asarray(response["action"]).copy(),
        np.asarray(response["latent"]).copy(),
        None if response.get("video") is None else np.asarray(response["video"]).copy(),
    )


def _action_from_latent(model, latent, prompt, action_seed, frame_st_id):
    response = model.infer({
        "action_from_latent": True,
        "video_latent": np.asarray(latent, dtype=np.float32),
        "prompt": prompt,
        "frame_st_id": int(frame_st_id),
        "action_sampling_seed": int(action_seed),
        "action_guidance_scale": 1.0,
        "include_policy_history": True,
    })
    return np.asarray(response["action"]).copy()


def _restore_anchor_history(model, prompt, trusted_history):
    """Rebuild a policy server at this experiment's physical anchor."""
    model.infer({"reset": True, "prompt": prompt})
    for observation_chunk in trusted_history["vae_warmup_observation_chunks"]:
        recovery._validated_ack(
            model.infer({"warmup_vae_cache": True, "obs": observation_chunk}),
            "warmup_vae_cache",
        )
    for record in trusted_history["chunks"]:
        recovery._validated_ack(
            model.infer({
                "compute_kv_cache_from_latent": True,
                "committed_latent": record["committed_latent"],
                "state": record["action"],
            }),
            "compute_kv_cache_from_latent",
        )
    return recovery._validated_cache_summary(
        model.infer({"debug_cache_summary": True})
    )


def _validate_latent_pair(good_latent, bad_latent):
    if good_latent.shape != bad_latent.shape:
        raise ValueError(
            "Video latents are incompatible: good server returned "
            f"{good_latent.shape}, video-source server returned "
            f"{bad_latent.shape}. Both models must share the VAE, latent "
            "layout, image layout, and frame_chunk_size."
        )
    if not np.isfinite(bad_latent).all():
        raise ValueError("video-source latent contains NaN or Inf")


def run(cfg):
    random.seed(int(cfg["experiment_seed"]))
    np.random.seed(int(cfg["experiment_seed"]))
    task_env, env_args = _prepare_environment(cfg)
    env_args["eval_mode"] = True
    requested_scene_seed = int(cfg["scene_seed"])
    scene_seed, episode_info = _find_valid_expert_scene(
        task_env, env_args, requested_scene_seed,
        int(cfg["max_scene_seed_attempts"]),
    )
    default_run_name = (
        "initial-state"
        if int(cfg["anchor_chunks"]) == 0
        else f"{cfg['anchor_model']}-before-anchor"
    )
    output_dir = Path(
        cfg["output_dir"]
        or Path(cfg["save_root"]) / "action_model_ablation"
        / cfg["task_name"] / default_run_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    task_env.setup_demo(now_ep_num=0, seed=scene_seed, is_test=True, **env_args)
    prompt = str(cfg["prompt"])
    task_env.set_instruction(instruction=prompt)

    good_model = WebsocketClientPolicy(port=int(cfg["good_model_port"]))
    bad_model = WebsocketClientPolicy(port=int(cfg["bad_model_port"]))
    try:
        if int(cfg["anchor_chunks"]) == 0:
            # The intervention happens before any policy action.  Keep both
            # Transformer and streaming-VAE histories empty; normal inference
            # will encode this initial observation exactly once.
            observation = recovery.format_obs(task_env.get_obs(), prompt)
            trusted_history = {
                "version": 3,
                "prompt": prompt,
                "chunks": [],
                "vae_warmup_observation_chunks": [],
            }
        else:
            anchor_model = (
                good_model if cfg["anchor_model"] == "good" else bad_model
            )
            observation, trusted_history, _ = _execute_anchor_prefix(
                task_env, anchor_model, prompt, cfg["anchor_chunks"],
                cfg["video_guidance_scale"], cfg["action_guidance_scale"],
            )
        good_anchor_summary = _restore_anchor_history(
            good_model, prompt, trusted_history
        )
        bad_anchor_summary = _restore_anchor_history(
            bad_model, prompt, trusted_history
        )
        anchor_frame_st_id = int(good_anchor_summary["frame_st_id"])
        if int(bad_anchor_summary["frame_st_id"]) != anchor_frame_st_id:
            raise RuntimeError(
                "Good and bad servers rebuilt different anchor frame_st_id: "
                f"{anchor_frame_st_id} vs {bad_anchor_summary['frame_st_id']}"
            )
        source_request = {
            "obs": observation,
            "prompt": prompt,
            "sampling_seed": int(cfg["sampling_seed"]),
            "video_sampling_seed": int(cfg["video_sampling_seed"]),
            "action_sampling_seed": int(cfg["action_sampling_seed"]),
            "decode_latent": bool(cfg["decode_latent"]),
            "video_guidance_scale": float(cfg["video_guidance_scale"]),
            "action_guidance_scale": 1.0,
            "visual_attn": False,
        }
        good_response, reference_action, good_latent, good_video = _normal_sample(
            good_model, source_request
        )
        bad_response, _, bad_latent, bad_video = _normal_sample(
            bad_model, source_request
        )
        _validate_latent_pair(good_latent, bad_latent)

        # Normal inference leaves the sampled next chunk in prediction-only
        # cache slots.  Remove those slots so action_from_latent copies only
        # the common committed anchor history, then appends the chosen latent.
        recovery._validated_ack(
            good_model.infer({"clear_pred_cache": True}),
            "clear_pred_cache",
        )
        recovery._validated_ack(
            bad_model.infer({"clear_pred_cache": True}),
            "clear_pred_cache",
        )

        # Full factorial intervention. Every call uses exactly the same action
        # seed and action guidance; only action weights or video latent change.
        action_good_video_good_model = _action_from_latent(
            good_model, good_latent, prompt, cfg["action_sampling_seed"],
            anchor_frame_st_id,
        )
        action_bad_video_good_model = _action_from_latent(
            good_model, bad_latent, prompt, cfg["action_sampling_seed"],
            anchor_frame_st_id,
        )
        action_good_video_bad_model = _action_from_latent(
            bad_model, good_latent, prompt, cfg["action_sampling_seed"],
            anchor_frame_st_id,
        )
        action_bad_video_bad_model = _action_from_latent(
            bad_model, bad_latent, prompt, cfg["action_sampling_seed"],
            anchor_frame_st_id,
        )
        errors = {
            "good_action_good_video_to_good_normal": _error(
                action_good_video_good_model, reference_action
            ),
            "good_action_bad_video_to_good_normal": _error(
                action_bad_video_good_model, reference_action
            ),
            "bad_action_bad_video_to_bad_normal": _error(
                action_bad_video_bad_model, np.asarray(bad_response["action"])
            ),
        }
        metrics = {
            "good_self_reconstruction_rmse": errors[
                "good_action_good_video_to_good_normal"
            ]["rmse"],
            "bad_self_reconstruction_rmse": errors[
                "bad_action_bad_video_to_bad_normal"
            ]["rmse"],
            "video_effect_on_good_action_rmse": _error(
                action_bad_video_good_model,
                action_good_video_good_model,
            )["rmse"],
            "video_effect_on_bad_action_rmse": _error(
                action_bad_video_bad_model,
                action_good_video_bad_model,
            )["rmse"],
            "action_model_effect_with_good_video_rmse": _error(
                action_good_video_bad_model,
                action_good_video_good_model,
            )["rmse"],
            "action_model_effect_with_bad_video_rmse": _error(
                action_bad_video_bad_model,
                action_bad_video_good_model,
            )["rmse"],
        }
        arrays = {
            "good_normal_policy_action": reference_action,
            "bad_normal_policy_action": np.asarray(bad_response["action"]),
            "good_action_good_video_model": action_good_video_good_model,
            "good_action_bad_video_model": action_bad_video_good_model,
            "bad_action_good_video_model": action_good_video_bad_model,
            "bad_action_bad_video_model": action_bad_video_bad_model,
            "good_video_latent": good_latent,
            "bad_video_latent": bad_latent,
        }
        for name, value in arrays.items():
            np.save(output_dir / f"{name}.npy", value)

        report = {
            "experiment": "video_action_model_2x2_ablation",
            "scene_seed": int(scene_seed),
            "requested_scene_seed": int(requested_scene_seed),
            "prompt": prompt,
            "experiment_seed": int(cfg["experiment_seed"]),
            "sampling_seed": int(cfg["sampling_seed"]),
            "video_sampling_seed": int(cfg["video_sampling_seed"]),
            "action_sampling_seed": int(cfg["action_sampling_seed"]),
            "anchor_chunks": int(cfg["anchor_chunks"]),
            "anchor_model": (
                "none_initial_state"
                if int(cfg["anchor_chunks"]) == 0
                else cfg["anchor_model"]
            ),
            "anchor_model_port": (
                None if int(cfg["anchor_chunks"]) == 0 else int(
                    cfg["good_model_port"]
                    if cfg["anchor_model"] == "good"
                    else cfg["bad_model_port"]
                )
            ),
            "anchor_frame_st_id": anchor_frame_st_id,
            "anchor_cache": {
                "good": good_anchor_summary,
                "bad": bad_anchor_summary,
            },
            "good_model_port": int(cfg["good_model_port"]),
            "bad_model_port": int(cfg["bad_model_port"]),
            "reference": "good server normal policy action at shared intervention state",
            "latent_shapes": {
                "good": list(good_latent.shape),
                "bad": list(bad_latent.shape),
            },
            "hashes": {
                "good_normal_policy_action": _digest(reference_action),
                "bad_normal_policy_action": _digest(bad_response["action"]),
                "good_action_good_video_model": _digest(
                    action_good_video_good_model
                ),
                "good_action_bad_video_model": _digest(
                    action_bad_video_good_model
                ),
                "bad_action_good_video_model": _digest(
                    action_good_video_bad_model
                ),
                "bad_action_bad_video_model": _digest(
                    action_bad_video_bad_model
                ),
                "good_video_latent": _digest(good_latent),
                "bad_video_latent": _digest(bad_latent),
            },
            "self_path_validation": errors,
            "metrics": metrics,
            "semantics": {
                "video_effect_on_good_action_rmse": (
                    "RMSE(source-video/good-action, good-video/good-action)"
                ),
                "video_effect_on_bad_action_rmse": (
                    "RMSE(bad-video/bad-action, good-video/bad-action)"
                ),
                "action_model_effect_with_good_video_rmse": (
                    "RMSE(good-video/source-action, good-video/good-action)"
                ),
                "action_model_effect_with_bad_video_rmse": (
                    "RMSE(bad-video/bad-action, bad-video/good-action)"
                ),
                "caveat": (
                    "All four factorial candidates use action_from_latent with "
                    "a copy of each model's committed anchor KV inside an "
                    "isolated action cache, plus identical prompt, physical "
                    "anchor history, video seed, action seed, guidance, and "
                    "anchor frame_st_id."
                ),
            },
        }
        if cfg["decode_latent"] and good_video is not None:
            report["good_predicted_video"] = str(_save_predicted_video(
                good_video, output_dir / "good_predicted.mp4", cfg["video_fps"]
            ))
        if cfg["decode_latent"] and bad_video is not None:
            report["bad_predicted_video"] = str(_save_predicted_video(
                bad_video, output_dir / "bad_predicted.mp4", cfg["video_fps"]
            ))
        if cfg["execute_candidates"]:
            # This helper resets/replays the trusted good-policy anchor before
            # each candidate, so both action conditions are evaluated fairly.
            rollout_candidates = {
                "good_action_good_video": action_good_video_good_model,
                "good_action_bad_video": action_bad_video_good_model,
                "bad_action_good_video": action_good_video_bad_model,
                "bad_action_bad_video": action_bad_video_bad_model,
            }
            report["rollouts"] = {}
            for candidate_name, candidate_action in rollout_candidates.items():
                report["rollouts"][candidate_name] = _execute_candidate_from_start(
                    task_env=task_env, env_args=env_args, scene_seed=scene_seed,
                    prompt=prompt, trusted_history=trusted_history,
                    candidate_action=candidate_action,
                    video_path=output_dir / f"{candidate_name}_real.mp4",
                    fps=cfg["video_fps"], expected_anchor_observation=observation,
                    diagnostic_dir=output_dir, diagnostic_prefix=candidate_name,
                )
        (output_dir / "report.json").write_text(
            json.dumps(_json_safe(report), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(json.dumps(_json_safe({
            "output_dir": output_dir,
            "metrics": metrics,
            "rollout_success": {
                name: rollout.get("task_success")
                for name, rollout in report.get("rollouts", {}).items()
            },
        }), indent=2, ensure_ascii=False))
    finally:
        task_env.close_env()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    parser.add_argument("--good-model-port", type=int, required=True)
    parser.add_argument("--bad-model-port", type=int, required=True)
    parser.add_argument("--save-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--video-guidance-scale", type=float)
    parser.add_argument("--action-guidance-scale", type=float)
    parser.add_argument(
        "--anchor-chunks", type=int, default=0,
        help="Executed prefix chunks before intervention (default: 0).",
    )
    parser.add_argument(
        "--anchor-model", choices=("good", "bad"), default="good",
        help=(
            "Policy that generates and physically executes the prefix before "
            "the shared ablation anchor; ignored when --anchor-chunks=0."
        ),
    )
    parser.add_argument("--prompt", default=DEFAULT_FIXED_PROMPT)
    parser.add_argument("--experiment-seed", type=int, default=12345)
    parser.add_argument("--scene-seed", type=int, default=10000)
    parser.add_argument("--sampling-seed", type=int, default=12345)
    parser.add_argument("--video-sampling-seed", type=int, default=12345)
    parser.add_argument("--action-sampling-seed", type=int, default=12345)
    parser.add_argument("--max-scene-seed-attempts", type=int, default=1000)
    parser.add_argument("--prompt-split", default="seen")
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument("--decode-latent", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--execute-candidates", action=argparse.BooleanOptionalAction,
                        default=True)
    args = parser.parse_args()
    if args.anchor_chunks < 0:
        parser.error("--anchor-chunks must be non-negative")
    if args.video_fps < 1:
        parser.error("--video-fps must be positive")
    if args.max_scene_seed_attempts < 1:
        parser.error("--max-scene-seed-attempts must be at least 1")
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
    for key in ("save_root", "video_guidance_scale", "action_guidance_scale"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    config.update({
        "output_dir": args.output_dir,
        "good_model_port": args.good_model_port,
        "bad_model_port": args.bad_model_port,
        "anchor_chunks": args.anchor_chunks,
        "anchor_model": args.anchor_model,
        "prompt": args.prompt,
        "experiment_seed": args.experiment_seed,
        "scene_seed": args.scene_seed,
        "sampling_seed": args.sampling_seed,
        "video_sampling_seed": args.video_sampling_seed,
        "action_sampling_seed": args.action_sampling_seed,
        "max_scene_seed_attempts": args.max_scene_seed_attempts,
        "prompt_split": args.prompt_split,
        "video_fps": args.video_fps,
        "decode_latent": args.decode_latent,
        "execute_candidates": args.execute_candidates,
    })
    return config


if __name__ == "__main__":
    Sapien_TEST()
    run(parse_args())
