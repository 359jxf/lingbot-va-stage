#!/usr/bin/env python3
"""Run one anchored RoboTwin rollout and capture Action-DiT visual attention.

This is intentionally a single-sample evaluation with no intervention or
seed-comparison arm.  It saves the predicted video, the optional executed
rollout video, and the server-produced ``visual_attn`` artefacts for
inspecting action-to-video attention.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.robotwin import eval_policy_rollout_anchor_test as recovery
from evaluation.robotwin.eval_policy_rollout_candidate_test import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_RUN_CONFIG,
    _cache_summary,
    _execute_anchor_prefix,
    _execute_candidate_from_start,
    _prepare_environment,
    _save_predicted_video,
)
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy


def _digest(value):
    array = np.ascontiguousarray(np.asarray(value))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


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


def _find_valid_expert_scene(task_env, env_args, first_scene_seed, max_attempts):
    """Match the normal RoboTwin retry behaviour for invalid demonstrations."""
    last_error = None
    for offset in range(max_attempts):
        scene_seed = int(first_scene_seed) + offset
        try:
            task_env.setup_demo(
                now_ep_num=0, seed=scene_seed, is_test=True, **env_args
            )
            episode_info = task_env.play_once()
            expert_valid = bool(task_env.plan_success and task_env.check_success())
        except Exception as error:
            expert_valid = False
            episode_info = None
            last_error = f"{type(error).__name__}: {error}"
        finally:
            task_env.close_env()
        if expert_valid:
            if offset:
                print(f"expert demo retry: selected valid scene_seed={scene_seed}")
            return scene_seed, episode_info
        print(f"expert demo invalid: scene_seed={scene_seed}; trying next")
    detail = f" Last error: {last_error}" if last_error else ""
    raise RuntimeError(
        f"No valid expert demonstration in {max_attempts} scene(s), starting "
        f"from scene_seed={first_scene_seed}.{detail}"
    )


def _parse_csv_ints(text, name):
    try:
        values = [int(item.strip()) for item in text.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid {name}: {error}") from error
    if not values or len(values) != len(set(values)) or any(value < 0 for value in values):
        raise argparse.ArgumentTypeError(
            f"{name} must be unique non-negative integers"
        )
    return values


def _visual_attn_request(cfg):
    if not cfg["visual_attn"]:
        return False
    return {
        "layers": list(cfg["visual_attn_layers"]),
        "alpha": float(cfg["visual_attn_alpha"]),
        "capture_value_contribution": bool(
            cfg.get("visual_attn_capture_value_contribution", False)
        ),
    }


def _sample(model, request, anchor_summary):
    """Sample once and ensure the committed history cache is unchanged."""
    response = model.infer(request)
    action = np.asarray(response["action"]).copy()
    latent = np.asarray(response["latent"]).copy()
    video = response.get("video")
    if video is not None:
        video = np.asarray(video).copy()
    recovery._validated_ack(
        model.infer({"clear_pred_cache": True}), "clear_pred_cache"
    )
    if not recovery._nested_exact_equal(anchor_summary, _cache_summary(model)):
        raise RuntimeError("sampling changed the committed anchor cache")
    return response, action, latent, video


def _action_error(action, reference):
    difference = np.asarray(action, dtype=np.float32) - np.asarray(
        reference, dtype=np.float32
    )
    return {
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "max_abs": float(np.max(np.abs(difference))),
    }


def _action_from_video_latent(model, latent, prompt, action_seed, frame_st_id,
                              action_guidance_scale, *, mask_video_kv=False):
    """Run the server's isolated action-from-latent diagnostic endpoint."""
    response = model.infer({
        "action_from_latent": True,
        "video_latent": np.asarray(latent, dtype=np.float32),
        "prompt": prompt,
        "action_sampling_seed": int(action_seed),
        "frame_st_id": int(frame_st_id),
        "action_guidance_scale": float(action_guidance_scale),
        "mask_video_kv": bool(mask_video_kv),
    })
    return np.asarray(response["action"]).copy(), response


def _other_episode_latent(task_env, env_args, model, cfg, *, scene_seed):
    """Generate the comparison video from another valid scene of this task."""
    requested_seed = scene_seed + int(cfg["other_scene_seed_offset"])
    other_seed, other_episode = _find_valid_expert_scene(
        task_env, env_args, requested_seed, int(cfg["max_scene_seed_attempts"])
    )
    if other_seed == scene_seed:
        raise RuntimeError("other episode resolved to the reference scene")
    task_env.setup_demo(now_ep_num=0, seed=other_seed, is_test=True, **env_args)
    other_prompt = recovery.generate_episode_descriptions(
        cfg["task_name"], [other_episode["info"]], 1
    )[0][cfg["prompt_split"]][0]
    task_env.set_instruction(instruction=other_prompt)
    other_observation, _, _ = _execute_anchor_prefix(
        task_env, model, other_prompt, cfg["anchor_chunks"],
        cfg["video_guidance_scale"], cfg["action_guidance_scale"],
    )
    response, _, latent, _ = _sample(model, {
        "obs": other_observation,
        "prompt": other_prompt,
        "sampling_seed": int(cfg["sampling_seed"]),
        "video_sampling_seed": int(cfg["video_sampling_seed"]),
        "action_sampling_seed": int(cfg["action_sampling_seed"]),
        "decode_latent": False,
        "video_guidance_scale": float(cfg["video_guidance_scale"]),
        "action_guidance_scale": float(cfg["action_guidance_scale"]),
        "visual_attn": False,
    }, _cache_summary(model))
    return latent, {
        "requested_scene_seed": int(requested_seed),
        "scene_seed": int(other_seed),
        "prompt": other_prompt,
        "latent_sha256": _digest(latent),
        "response_sampling_seed": response.get("sampling_seed"),
    }


def run(cfg):
    task_env, env_args = _prepare_environment(cfg)
    env_args["eval_mode"] = True
    requested_scene_seed = 10000 * (1 + int(cfg["seed"]))
    scene_seed, episode_info = _find_valid_expert_scene(
        task_env, env_args, requested_scene_seed,
        int(cfg["max_scene_seed_attempts"]),
    )
    output_dir = Path(cfg["output_dir"] or Path(cfg["save_root"])
                      / "attn_test" / cfg["task_name"] / f"scene-{scene_seed}")
    output_dir.mkdir(parents=True, exist_ok=True)
    task_env.setup_demo(now_ep_num=0, seed=scene_seed, is_test=True, **env_args)
    prompt = recovery.generate_episode_descriptions(
        cfg["task_name"], [episode_info["info"]], 1
    )[0][cfg["prompt_split"]][0]
    task_env.set_instruction(instruction=prompt)
    model = WebsocketClientPolicy(port=int(cfg["port"]))
    try:
        observation, trusted_history, _ = _execute_anchor_prefix(
            task_env, model, prompt, cfg["anchor_chunks"],
            cfg["video_guidance_scale"], cfg["action_guidance_scale"],
        )
        request = {
            "obs": observation,
            "prompt": prompt,
            "sampling_seed": int(cfg["sampling_seed"]),
            "video_sampling_seed": int(cfg["video_sampling_seed"]),
            "action_sampling_seed": int(cfg["action_sampling_seed"]),
            "decode_latent": bool(cfg["decode_latent"]),
            "video_guidance_scale": float(cfg["video_guidance_scale"]),
            "action_guidance_scale": float(cfg["action_guidance_scale"]),
            "visual_attn": _visual_attn_request(cfg),
        }
        response, action, latent, video = _sample(
            model, request, _cache_summary(model)
        )
        reference_frame_st_id = int(_cache_summary(model)["frame_st_id"])
        np.save(output_dir / "action.npy", action)
        np.save(output_dir / "latent.npy", latent)
        other_latent, other_episode_report = _other_episode_latent(
            task_env, env_args, model, cfg, scene_seed=scene_seed
        )
        shuffled_latent = latent[:, :, ::-1].copy()
        zero_latent = np.zeros_like(latent)
        conditions = {
            "correct": (latent, False),
            "other_episode": (other_latent, False),
            "temporal_shuffled": (shuffled_latent, False),
            "zero": (zero_latent, False),
            "video_kv_masked": (latent, True),
        }
        condition_results = {}
        for name, (condition_latent, mask_video_kv) in conditions.items():
            condition_action, condition_response = _action_from_video_latent(
                model, condition_latent, prompt, cfg["action_sampling_seed"],
                reference_frame_st_id, cfg["action_guidance_scale"],
                mask_video_kv=mask_video_kv,
            )
            np.save(output_dir / f"action_{name}.npy", condition_action)
            condition_results[name] = {
                "action_sha256": _digest(condition_action),
                "error_to_normal_policy_action": _action_error(
                    condition_action, action
                ),
                "mask_video_kv": bool(mask_video_kv),
                "server": {
                    key: value for key, value in condition_response.items()
                    if key != "action"
                },
            }
        metrics = {
            "E_correct": condition_results["correct"]["error_to_normal_policy_action"]["rmse"],
            "E_other": condition_results["other_episode"]["error_to_normal_policy_action"]["rmse"],
            "E_shuffle": condition_results["temporal_shuffled"]["error_to_normal_policy_action"]["rmse"],
            "E_zero": condition_results["zero"]["error_to_normal_policy_action"]["rmse"],
            "E_video_KV_masked": condition_results["video_kv_masked"]["error_to_normal_policy_action"]["rmse"],
        }
        metrics["delta_content"] = metrics["E_other"] - metrics["E_correct"]
        metrics["delta_motion"] = metrics["E_shuffle"] - metrics["E_correct"]
        metrics["delta_route"] = metrics["E_video_KV_masked"] - metrics["E_correct"]
        np.save(output_dir / "latent_other_episode.npy", other_latent)
        np.save(output_dir / "latent_temporal_shuffled.npy", shuffled_latent)
        np.save(output_dir / "latent_zero.npy", zero_latent)
        report = {
            "experiment": "video_condition_action_ablation",
            "requested_scene_seed": requested_scene_seed,
            "scene_seed": scene_seed,
            "prompt": prompt,
            "anchor_chunks": int(cfg["anchor_chunks"]),
            "reference_frame_st_id": reference_frame_st_id,
            "sampling_seed": int(cfg["sampling_seed"]),
            "video_sampling_seed": int(cfg["video_sampling_seed"]),
            "action_sampling_seed": int(cfg["action_sampling_seed"]),
            "action_sha256": _digest(action),
            "latent_sha256": _digest(latent),
            "visual_attn": response.get("visual_attn"),
            "reference": {
                "definition": "normal policy action from the unmodified inference request",
                "action_path": str(output_dir / "action.npy"),
            },
            "other_episode": other_episode_report,
            "conditions": condition_results,
            "metrics_rmse_to_normal_policy_action": metrics,
            "interpretation": {
                "delta_content": "E_other - E_correct",
                "delta_motion": "E_shuffle - E_correct",
                "delta_route": "E_video_KV_masked - E_correct",
                "caveat": (
                    "All ablation actions use the isolated action_from_latent "
                    "diagnostic cache. E_correct captures its path/cache gap "
                    "from normal policy inference and is subtracted in every delta."
                ),
            },
        }
        if cfg["decode_latent"] and video is not None:
            report["predicted_video"] = str(_save_predicted_video(
                video, output_dir / "predicted.mp4", cfg["video_fps"]
            ))
        if cfg["execute_candidate"]:
            report["rollout"] = _execute_candidate_from_start(
                task_env=task_env, env_args=env_args, scene_seed=scene_seed,
                prompt=prompt, trusted_history=trusted_history,
                candidate_action=action, video_path=output_dir / "real.mp4",
                fps=cfg["video_fps"], expected_anchor_observation=observation,
            )
        (output_dir / "report.json").write_text(
            json.dumps(_json_safe(report), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(json.dumps(_json_safe({
            "output_dir": output_dir,
            "task_success": report.get("rollout", {}).get("task_success"),
            "visual_attn": report["visual_attn"],
            "metrics": metrics,
        }), indent=2, ensure_ascii=False))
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
    parser.add_argument("--video-sampling-seed", type=int, default=12345)
    parser.add_argument("--action-sampling-seed", type=int, default=12345)
    parser.add_argument("--max-scene-seed-attempts", type=int, default=1000)
    parser.add_argument("--other-scene-seed-offset", type=int, default=1)
    parser.add_argument("--prompt-split", default="seen")
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument("--decode-latent", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--execute-candidate", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--visual-attn", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--visual-attn-layers", default="18,29")
    parser.add_argument("--visual-attn-alpha", type=float, default=0.5)
    parser.add_argument("--visual-attn-capture-value-contribution",
                        action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    if args.anchor_chunks < 1 or args.video_fps < 1:
        parser.error("--anchor-chunks and --video-fps must be positive")
    if args.max_scene_seed_attempts < 1:
        parser.error("--max-scene-seed-attempts must be at least 1")
    if args.other_scene_seed_offset == 0:
        parser.error("--other-scene-seed-offset must be non-zero")
    if not 0 <= args.visual_attn_alpha <= 1:
        parser.error("--visual-attn-alpha must be in [0, 1]")
    layers = _parse_csv_ints(args.visual_attn_layers, "--visual-attn-layers")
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
        "output_dir": args.output_dir,
        "anchor_chunks": args.anchor_chunks,
        "sampling_seed": args.sampling_seed,
        "video_sampling_seed": args.video_sampling_seed,
        "action_sampling_seed": args.action_sampling_seed,
        "max_scene_seed_attempts": args.max_scene_seed_attempts,
        "other_scene_seed_offset": args.other_scene_seed_offset,
        "prompt_split": args.prompt_split,
        "video_fps": args.video_fps,
        "decode_latent": args.decode_latent,
        "execute_candidate": args.execute_candidate,
        "visual_attn": args.visual_attn,
        "visual_attn_layers": layers,
        "visual_attn_alpha": args.visual_attn_alpha,
        "visual_attn_capture_value_contribution": (
            args.visual_attn_capture_value_contribution
        ),
    })
    return config


if __name__ == "__main__":
    Sapien_TEST()
    run(parse_args())
