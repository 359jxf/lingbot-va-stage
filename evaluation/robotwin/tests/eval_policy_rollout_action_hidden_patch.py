#!/usr/bin/env python3
"""Causally localize bad action-model behavior by layer-wise residual patching.

For one fixed initial RobotWin state, prompt, video latent, and action noise,
this script exports the post-block action residual stream from both models.
It then replaces one bad-model residual stream with the matching good-model
stream at every diffusion denoising step and measures action recovery.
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
    _execute_candidate_from_start,
    _prepare_environment,
    _save_predicted_video,
)
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy


DEFAULT_PROMPT = (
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
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "max_abs": float(np.max(np.abs(difference))),
        # Frame 0 is the initial conditioning frame. Frame 1 is the first
        # executable policy frame in this initial-state experiment.
        "first_executable_frame_rmse": float(
            np.sqrt(np.mean(difference[:, 1] ** 2))
        ),
    }


def _normal_sample(model, request):
    response = model.infer(request)
    return (
        response,
        np.asarray(response["action"]).copy(),
        np.asarray(response["latent"]).copy(),
        None if response.get("video") is None else np.asarray(response["video"]).copy(),
    )


def _action_hidden_request(latent, prompt, action_seed, *, layer,
                           patches=None):
    request = {
        "action_from_latent": True,
        "video_latent": np.asarray(latent, dtype=np.float32),
        "prompt": prompt,
        "frame_st_id": 0,
        "action_sampling_seed": int(action_seed),
        "action_guidance_scale": 1.0,
        "include_policy_history": True,
        "action_hidden_capture_layer": int(layer),
    }
    if patches is not None:
        request["action_hidden_patches"] = np.asarray(patches, dtype=np.float32)
    return request


def _parse_layers(spec, num_layers):
    if spec.strip().lower() == "all":
        return list(range(num_layers))
    layers = [int(value.strip()) for value in spec.split(",") if value.strip()]
    layers = list(dict.fromkeys(layers))
    if not layers or any(layer < 0 or layer >= num_layers for layer in layers):
        raise ValueError(
            f"--layers must be 'all' or layer ids in [0, {num_layers - 1}], "
            f"got {spec!r}"
        )
    return layers


def run(cfg):
    random.seed(int(cfg["experiment_seed"]))
    np.random.seed(int(cfg["experiment_seed"]))
    task_env, env_args = _prepare_environment(cfg)
    env_args["eval_mode"] = True
    requested_scene_seed = int(cfg["scene_seed"])
    scene_seed, _ = _find_valid_expert_scene(
        task_env, env_args, requested_scene_seed,
        int(cfg["max_scene_seed_attempts"]),
    )
    output_dir = Path(cfg["output_dir"] or Path(cfg["save_root"])
                      / "action_hidden_patch" / cfg["task_name"]
                      / "initial-state")
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt = str(cfg["prompt"])
    task_env.setup_demo(now_ep_num=0, seed=scene_seed, is_test=True, **env_args)
    task_env.set_instruction(instruction=prompt)
    observation = recovery.format_obs(task_env.get_obs(), prompt)
    empty_history = {
        "version": 3,
        "prompt": prompt,
        "chunks": [],
        "vae_warmup_observation_chunks": [],
    }

    good_model = WebsocketClientPolicy(port=int(cfg["good_model_port"]))
    bad_model = WebsocketClientPolicy(port=int(cfg["bad_model_port"]))
    try:
        # Fresh state is crucial: frame 0 encodes the shared physical initial
        # observation exactly once in each policy server.
        recovery._validated_ack(
            good_model.infer({"reset": True, "prompt": prompt}), "reset"
        )
        recovery._validated_ack(
            bad_model.infer({"reset": True, "prompt": prompt}), "reset"
        )
        request = {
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
        _, good_normal_action, good_latent, good_video = _normal_sample(
            good_model, request
        )
        _, bad_normal_action, _, _ = _normal_sample(bad_model, request)
        for model in (good_model, bad_model):
            recovery._validated_ack(
                model.infer({"clear_pred_cache": True}), "clear_pred_cache"
            )

        # A capture at layer zero reports the architecture size without a
        # separate model-specific debug RPC.
        probe = good_model.infer(_action_hidden_request(
            good_latent, prompt, cfg["action_sampling_seed"], layer=0
        ))
        required_probe_keys = {
            "action", "action_hidden_num_layers", "action_hidden_states",
        }
        if not isinstance(probe, dict) or not required_probe_keys.issubset(probe):
            received = sorted(probe) if isinstance(probe, dict) else type(probe).__name__
            raise RuntimeError(
                "The good WAN server does not expose the action hidden-state "
                "patch API. Restart BOTH policy servers from the updated "
                "/home/jiaxin/src/lingbot-va/wan_va/wan_va_server.py and "
                "/home/jiaxin/src/lingbot-va/wan_va/modules/model.py, then rerun. "
                f"Expected keys {sorted(required_probe_keys)}, got {received}."
            )
        num_layers = int(probe["action_hidden_num_layers"])
        layers = _parse_layers(cfg["layers"], num_layers)
        np.save(output_dir / "good_action_hidden_layer_000.npy",
                np.asarray(probe["action_hidden_states"]))
        if not np.array_equal(np.asarray(probe["action"]), good_normal_action):
            raise RuntimeError(
                "Good-model hidden capture changed action output; patch results "
                "would not be interpretable."
            )

        arrays = {
            "good_normal_policy_action": good_normal_action,
            "bad_normal_policy_action": bad_normal_action,
            "good_video_latent": good_latent,
        }
        layer_results = {}
        baseline_bad_action = None
        for layer in layers:
            good_response = probe if layer == 0 else good_model.infer(
                _action_hidden_request(
                    good_latent, prompt, cfg["action_sampling_seed"], layer=layer
                )
            )
            good_action = np.asarray(good_response["action"]).copy()
            good_hidden = np.asarray(good_response["action_hidden_states"]).copy()
            if not np.array_equal(good_action, good_normal_action):
                raise RuntimeError(
                    f"Good capture at layer {layer} changed the normal action"
                )
            np.save(output_dir / f"good_action_hidden_layer_{layer:03d}.npy",
                    good_hidden)

            bad_response = bad_model.infer(_action_hidden_request(
                good_latent, prompt, cfg["action_sampling_seed"], layer=layer
            ))
            bad_action = np.asarray(bad_response["action"]).copy()
            bad_hidden = np.asarray(bad_response["action_hidden_states"]).copy()
            np.save(output_dir / f"bad_action_hidden_layer_{layer:03d}.npy",
                    bad_hidden)
            if baseline_bad_action is None:
                baseline_bad_action = bad_action
                arrays["bad_action_good_video_unpatched"] = bad_action
            elif not np.array_equal(bad_action, baseline_bad_action):
                raise RuntimeError(
                    f"Bad capture at layer {layer} changed the unpatched action"
                )

            self_patch_error = None
            if cfg["validate_self_patch"]:
                # Mandatory causal-intervention control: a model must exactly
                # reproduce itself when we feed back its own exported state.
                # Otherwise cross-model patch results are not interpretable.
                self_patch_response = bad_model.infer(_action_hidden_request(
                    good_latent, prompt, cfg["action_sampling_seed"],
                    layer=layer, patches=bad_hidden,
                ))
                self_patch_action = np.asarray(
                    self_patch_response["action"]
                ).copy()
                self_patch_error = _error(self_patch_action, bad_action)
                if self_patch_error["max_abs"] > 1e-6:
                    raise RuntimeError(
                        f"Bad self-patch failed at layer {layer}: "
                        f"{self_patch_error}. Do not interpret cross-model "
                        "patch results until this control is exact."
                    )

            patched_response = bad_model.infer(_action_hidden_request(
                good_latent, prompt, cfg["action_sampling_seed"], layer=layer,
                patches=good_hidden,
            ))
            patched_action = np.asarray(patched_response["action"]).copy()
            arrays[f"bad_action_good_video_patch_layer_{layer:03d}"] = patched_action
            layer_results[str(layer)] = {
                "good_hidden_shape": list(good_hidden.shape),
                "bad_hidden_shape": list(bad_hidden.shape),
                "good_to_bad_hidden_rmse": float(
                    np.sqrt(np.mean((good_hidden - bad_hidden) ** 2))
                ),
                "unpatched_to_good_normal": _error(
                    bad_action, good_normal_action
                ),
                "patched_to_good_normal": _error(
                    patched_action, good_normal_action
                ),
                "patched_to_unpatched": _error(patched_action, bad_action),
                "bad_self_patch_to_unpatched": self_patch_error,
                "action_sha256": _digest(patched_action),
            }

        for name, value in arrays.items():
            np.save(output_dir / f"{name}.npy", value)
        report = {
            "experiment": "action_hidden_residual_patch",
            "scene_seed": int(scene_seed),
            "requested_scene_seed": int(requested_scene_seed),
            "prompt": prompt,
            "experiment_seed": int(cfg["experiment_seed"]),
            "sampling_seed": int(cfg["sampling_seed"]),
            "video_sampling_seed": int(cfg["video_sampling_seed"]),
            "action_sampling_seed": int(cfg["action_sampling_seed"]),
            "good_model_port": int(cfg["good_model_port"]),
            "bad_model_port": int(cfg["bad_model_port"]),
            "frame_st_id": 0,
            "initial_state": True,
            "num_transformer_layers": num_layers,
            "patched_layers": layers,
            "intervention": (
                "At every action diffusion timestep, replace bad model post-block "
                "action residual stream at layer k with the corresponding good "
                "model state. Both use good video latent and identical action seed."
            ),
            "layer_results": layer_results,
        }
        if cfg["decode_latent"] and good_video is not None:
            report["good_predicted_video"] = str(_save_predicted_video(
                good_video, output_dir / "good_predicted.mp4", cfg["video_fps"]
            ))
        if cfg["execute_candidates"]:
            candidates = {"bad_unpatched": baseline_bad_action}
            candidates.update({
                f"patch_layer_{layer:03d}": arrays[
                    f"bad_action_good_video_patch_layer_{layer:03d}"
                ]
                for layer in layers
            })
            report["rollouts"] = {}
            for name, action in candidates.items():
                report["rollouts"][name] = _execute_candidate_from_start(
                    task_env=task_env,
                    env_args=env_args,
                    scene_seed=scene_seed,
                    prompt=prompt,
                    trusted_history=empty_history,
                    candidate_action=action,
                    video_path=output_dir / f"{name}_real.mp4",
                    fps=cfg["video_fps"],
                    expected_anchor_observation=observation,
                    diagnostic_dir=output_dir,
                    diagnostic_prefix=name,
                )
        (output_dir / "report.json").write_text(
            json.dumps(_json_safe(report), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(json.dumps(_json_safe({
            "output_dir": output_dir,
            "layers": layers,
            "layer_results": layer_results,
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
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--scene-seed", type=int, default=10000)
    parser.add_argument("--experiment-seed", type=int, default=12345)
    parser.add_argument("--sampling-seed", type=int, default=12345)
    parser.add_argument("--video-sampling-seed", type=int, default=12345)
    parser.add_argument("--action-sampling-seed", type=int, default=12345)
    parser.add_argument("--layers", default="all",
                        help="Comma-separated post-block layer ids, or 'all'.")
    parser.add_argument("--max-scene-seed-attempts", type=int, default=1000)
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument("--video-guidance-scale", type=float)
    parser.add_argument("--decode-latent", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--execute-candidates", action=argparse.BooleanOptionalAction,
                        default=False)
    parser.add_argument("--validate-self-patch",
                        action=argparse.BooleanOptionalAction, default=True)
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
            config[args.overrides[index].lstrip("-")] = yaml.safe_load(
                args.overrides[index + 1]
            )
    if args.save_root is not None:
        config["save_root"] = args.save_root
    if args.video_guidance_scale is not None:
        config["video_guidance_scale"] = args.video_guidance_scale
    config.update({
        "output_dir": args.output_dir,
        "good_model_port": args.good_model_port,
        "bad_model_port": args.bad_model_port,
        "prompt": args.prompt,
        "scene_seed": args.scene_seed,
        "experiment_seed": args.experiment_seed,
        "sampling_seed": args.sampling_seed,
        "video_sampling_seed": args.video_sampling_seed,
        "action_sampling_seed": args.action_sampling_seed,
        "layers": args.layers,
        "max_scene_seed_attempts": args.max_scene_seed_attempts,
        "video_fps": args.video_fps,
        "decode_latent": args.decode_latent,
        "execute_candidates": args.execute_candidates,
        "validate_self_patch": args.validate_self_patch,
    })
    return config


if __name__ == "__main__":
    Sapien_TEST()
    run(parse_args())
