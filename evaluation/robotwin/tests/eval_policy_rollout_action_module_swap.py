#!/usr/bin/env python3
"""Test whether small action modules cause bad first-chunk control.

The bad model keeps its own action residual stream.  For each component, only
the named parameters are temporarily replaced with those exported by the good
server, so this avoids cross-model residual-coordinate incompatibility.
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
from evaluation.robotwin.eval_policy_rollout_attn_test import _find_valid_expert_scene, _json_safe
from evaluation.robotwin.eval_policy_rollout_candidate_test import (
    DEFAULT_CONFIG_PATH, DEFAULT_RUN_CONFIG, _execute_candidate_from_start,
    _prepare_environment, _save_predicted_video,
)
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy


DEFAULT_PROMPT = "Use the left arm to move red block and the right arm to stack green block."
VALID_COMPONENTS = ("action_proj_out", "action_output_stack", "action_embedder")


def _digest(value):
    data = np.ascontiguousarray(np.asarray(value))
    return hashlib.sha256(data.view(np.uint8)).hexdigest()


def _error(action, reference):
    diff = np.asarray(action, np.float32) - np.asarray(reference, np.float32)
    return {
        "mae": float(np.abs(diff).mean()),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "max_abs": float(np.abs(diff).max()),
        "first_executable_frame_rmse": float(np.sqrt(np.mean(diff[:, 1] ** 2))),
    }


def _normal_sample(model, request):
    response = model.infer(request)
    return response, np.asarray(response["action"]).copy(), np.asarray(response["latent"]).copy(), response.get("video")


def _action_request(latent, prompt, action_seed, component=None, state=None):
    request = {
        "action_from_latent": True,
        "video_latent": np.asarray(latent, dtype=np.float32),
        "prompt": prompt,
        "frame_st_id": 0,
        "action_sampling_seed": int(action_seed),
        "action_guidance_scale": 1.0,
        "include_policy_history": True,
    }
    if component is not None:
        request["temporary_action_component"] = component
        request["temporary_action_component_state"] = state
    return request


def _components(spec):
    values = list(dict.fromkeys(x.strip() for x in spec.split(",") if x.strip()))
    if not values or any(x not in VALID_COMPONENTS for x in values):
        raise ValueError(f"--components must be comma-separated {VALID_COMPONENTS}")
    return values


def run(cfg):
    random.seed(int(cfg["experiment_seed"]))
    np.random.seed(int(cfg["experiment_seed"]))
    task_env, env_args = _prepare_environment(cfg)
    env_args["eval_mode"] = True
    scene_seed, _ = _find_valid_expert_scene(
        task_env, env_args, int(cfg["scene_seed"]),
        int(cfg["max_scene_seed_attempts"]),
    )
    output_dir = Path(cfg["output_dir"] or Path(cfg["save_root"])
                      / "action_module_swap" / cfg["task_name"] / "initial-state")
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt = str(cfg["prompt"])
    task_env.setup_demo(now_ep_num=0, seed=scene_seed, is_test=True, **env_args)
    task_env.set_instruction(instruction=prompt)
    observation = recovery.format_obs(task_env.get_obs(), prompt)
    empty_history = {"version": 3, "prompt": prompt, "chunks": [], "vae_warmup_observation_chunks": []}
    good_model = WebsocketClientPolicy(port=int(cfg["good_model_port"]))
    bad_model = WebsocketClientPolicy(port=int(cfg["bad_model_port"]))
    try:
        for model in (good_model, bad_model):
            recovery._validated_ack(model.infer({"reset": True, "prompt": prompt}), "reset")
        normal_request = {
            "obs": observation, "prompt": prompt,
            "sampling_seed": int(cfg["sampling_seed"]),
            "video_sampling_seed": int(cfg["video_sampling_seed"]),
            "action_sampling_seed": int(cfg["action_sampling_seed"]),
            "decode_latent": bool(cfg["decode_latent"]),
            "video_guidance_scale": float(cfg["video_guidance_scale"]),
            "action_guidance_scale": 1.0, "visual_attn": False,
        }
        _, good_normal, good_latent, good_video = _normal_sample(good_model, normal_request)
        _, bad_normal, _, _ = _normal_sample(bad_model, normal_request)
        for model in (good_model, bad_model):
            recovery._validated_ack(model.infer({"clear_pred_cache": True}), "clear_pred_cache")
        baseline = np.asarray(bad_model.infer(_action_request(
            good_latent, prompt, cfg["action_sampling_seed"]
        ))["action"]).copy()

        arrays = {
            "good_normal_policy_action": good_normal,
            "bad_normal_policy_action": bad_normal,
            "bad_action_good_video_unpatched": baseline,
            "good_video_latent": good_latent,
        }
        results = {}
        for component in _components(cfg["components"]):
            good_payload = good_model.infer({"export_action_component": component})
            bad_payload = bad_model.infer({"export_action_component": component})
            if good_payload.get("component") != component or bad_payload.get("component") != component:
                raise RuntimeError(f"Server returned malformed {component} export")
            # Self-swap is the module-level counterpart of the activation
            # self-patch control: it must leave the bad output unchanged.
            self_action = np.asarray(bad_model.infer(_action_request(
                good_latent, prompt, cfg["action_sampling_seed"], component,
                bad_payload["state"],
            ))["action"]).copy()
            self_error = _error(self_action, baseline)
            if self_error["max_abs"] > 1e-6:
                raise RuntimeError(f"{component} self-swap failed: {self_error}")
            swapped = np.asarray(bad_model.infer(_action_request(
                good_latent, prompt, cfg["action_sampling_seed"], component,
                good_payload["state"],
            ))["action"]).copy()
            arrays[f"bad_action_good_video_swap_{component}"] = swapped
            results[component] = {
                "self_swap_to_unpatched": self_error,
                "unpatched_to_good_normal": _error(baseline, good_normal),
                "swapped_to_good_normal": _error(swapped, good_normal),
                "swapped_to_unpatched": _error(swapped, baseline),
                "action_sha256": _digest(swapped),
                "parameter_shapes": {
                    key: list(np.asarray(value).shape)
                    for key, value in good_payload["state"].items()
                },
            }
        for name, value in arrays.items():
            np.save(output_dir / f"{name}.npy", value)
        report = {
            "experiment": "action_module_parameter_swap",
            "scene_seed": int(scene_seed), "prompt": prompt,
            "experiment_seed": int(cfg["experiment_seed"]),
            "sampling_seed": int(cfg["sampling_seed"]),
            "video_sampling_seed": int(cfg["video_sampling_seed"]),
            "action_sampling_seed": int(cfg["action_sampling_seed"]),
            "good_model_port": int(cfg["good_model_port"]),
            "bad_model_port": int(cfg["bad_model_port"]),
            "initial_state": True, "frame_st_id": 0,
            "components": list(results), "results": results,
        }
        if cfg["decode_latent"] and good_video is not None:
            report["good_predicted_video"] = str(_save_predicted_video(
                np.asarray(good_video), output_dir / "good_predicted.mp4", cfg["video_fps"]
            ))
        if cfg["execute_candidates"]:
            candidates = {"bad_unpatched": baseline}
            candidates.update({
                f"swap_{name}": arrays[f"bad_action_good_video_swap_{name}"]
                for name in results
            })
            report["rollouts"] = {}
            for name, action in candidates.items():
                report["rollouts"][name] = _execute_candidate_from_start(
                    task_env, env_args, scene_seed, prompt, empty_history, action,
                    output_dir / f"{name}_real.mp4", cfg["video_fps"],
                    expected_anchor_observation=observation,
                    diagnostic_dir=output_dir, diagnostic_prefix=name,
                )
        (output_dir / "report.json").write_text(
            json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(_json_safe({"output_dir": output_dir, "results": results}), indent=2, ensure_ascii=False))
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
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--scene-seed", type=int, default=10000)
    parser.add_argument("--experiment-seed", type=int, default=12345)
    parser.add_argument("--sampling-seed", type=int, default=12345)
    parser.add_argument("--video-sampling-seed", type=int, default=12345)
    parser.add_argument("--action-sampling-seed", type=int, default=12345)
    parser.add_argument("--components", default=",".join(VALID_COMPONENTS))
    parser.add_argument("--max-scene-seed-attempts", type=int, default=1000)
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument("--video-guidance-scale", type=float)
    parser.add_argument("--decode-latent", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--execute-candidates", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.max_scene_seed_attempts < 1 or args.video_fps < 1:
        parser.error("--max-scene-seed-attempts and --video-fps must be positive")
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    for key, value in DEFAULT_RUN_CONFIG.items():
        if config.get(key) is None:
            config[key] = value
    if args.overrides:
        if len(args.overrides) % 2:
            parser.error("--overrides requires KEY VALUE pairs")
        for index in range(0, len(args.overrides), 2):
            config[args.overrides[index].lstrip("-")] = yaml.safe_load(args.overrides[index + 1])
    if args.save_root is not None:
        config["save_root"] = args.save_root
    if args.video_guidance_scale is not None:
        config["video_guidance_scale"] = args.video_guidance_scale
    # Do not blindly merge argparse defaults here: optional CLI values such as
    # ``video_guidance_scale=None`` would otherwise erase the run-config
    # value loaded above.
    config.update({
        "good_model_port": args.good_model_port,
        "bad_model_port": args.bad_model_port,
        "output_dir": args.output_dir,
        "prompt": args.prompt,
        "scene_seed": args.scene_seed,
        "experiment_seed": args.experiment_seed,
        "sampling_seed": args.sampling_seed,
        "video_sampling_seed": args.video_sampling_seed,
        "action_sampling_seed": args.action_sampling_seed,
        "components": args.components,
        "max_scene_seed_attempts": args.max_scene_seed_attempts,
        "video_fps": args.video_fps,
        "decode_latent": args.decode_latent,
        "execute_candidates": args.execute_candidates,
    })
    return config


if __name__ == "__main__":
    Sapien_TEST()
    run(parse_args())
