#!/usr/bin/env python3
"""Locate bad control by temporarily replacing contiguous transformer blocks.

Unlike activation patching, the bad model retains its own residual stream.  It
runs selected blocks with the corresponding good-model parameters.  Large FSDP
block state is exchanged through shared local .pt files, never WebSocket.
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
from evaluation.robotwin.eval_policy_rollout_action_module_swap import _error
from evaluation.robotwin.eval_policy_rollout_attn_test import _find_valid_expert_scene, _json_safe
from evaluation.robotwin.eval_policy_rollout_candidate_test import (
    DEFAULT_CONFIG_PATH, DEFAULT_RUN_CONFIG, _execute_candidate_from_start,
    _prepare_environment, _save_predicted_video,
)
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy


DEFAULT_PROMPT = "Use the left arm to move red block and the right arm to stack green block."


def _digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def _segments(spec):
    result = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split("-")
        if len(parts) == 1:
            indices = (int(parts[0]),)
        elif len(parts) == 2:
            first, last = (int(value) for value in parts)
            if first > last:
                raise ValueError(f"Segment must ascend, got {item!r}")
            indices = tuple(range(first, last + 1))
        else:
            raise ValueError(f"Bad segment {item!r}; use 29 or 26-29")
        if any(index < 0 for index in indices):
            raise ValueError(f"Negative block index in {item!r}")
        result.append(indices)
    if not result:
        raise ValueError("--segments cannot be empty")
    return list(dict.fromkeys(result))


def _action_request(latent, prompt, action_seed, indices=None, state_path=None):
    request = {
        "action_from_latent": True, "video_latent": np.asarray(latent, np.float32),
        "prompt": prompt, "frame_st_id": 0,
        "action_sampling_seed": int(action_seed), "action_guidance_scale": 1.0,
        "include_policy_history": True,
    }
    if indices is not None:
        request["temporary_action_block_indices"] = list(indices)
        request["temporary_action_block_state_path"] = str(state_path)
    return request


def run(cfg):
    random.seed(int(cfg["experiment_seed"]))
    np.random.seed(int(cfg["experiment_seed"]))
    segments = _segments(cfg["segments"])
    all_indices = sorted({index for segment in segments for index in segment})
    task_env, env_args = _prepare_environment(cfg)
    env_args["eval_mode"] = True
    scene_seed, _ = _find_valid_expert_scene(
        task_env, env_args, int(cfg["scene_seed"]), int(cfg["max_scene_seed_attempts"])
    )
    output_dir = Path(cfg["output_dir"] or Path(cfg["save_root"])
                      / "action_block_swap" / cfg["task_name"] / "initial-state").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    good_state_path = output_dir / "good_action_blocks.pt"
    bad_state_path = output_dir / "bad_action_blocks.pt"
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
        good_response = good_model.infer(normal_request)
        good_normal = np.asarray(good_response["action"]).copy()
        good_latent = np.asarray(good_response["latent"]).copy()
        good_video = good_response.get("video")
        bad_normal = np.asarray(bad_model.infer(normal_request)["action"]).copy()
        for model in (good_model, bad_model):
            recovery._validated_ack(model.infer({"clear_pred_cache": True}), "clear_pred_cache")
        baseline = np.asarray(bad_model.infer(_action_request(
            good_latent, prompt, cfg["action_sampling_seed"]
        ))["action"]).copy()

        export_request = {"action_block_indices": all_indices}
        good_export = good_model.infer({**export_request, "export_action_blocks_to_path": str(good_state_path)})
        bad_export = bad_model.infer({**export_request, "export_action_blocks_to_path": str(bad_state_path)})
        if not good_state_path.is_file() or not bad_state_path.is_file():
            raise RuntimeError("Block export did not create the shared state files")

        arrays = {
            "good_normal_policy_action": good_normal, "bad_normal_policy_action": bad_normal,
            "bad_action_good_video_unpatched": baseline, "good_video_latent": good_latent,
        }
        results = {}
        for indices in segments:
            label = "blocks_" + "_".join(map(str, indices))
            self_action = np.asarray(bad_model.infer(_action_request(
                good_latent, prompt, cfg["action_sampling_seed"], indices, bad_state_path
            ))["action"]).copy()
            self_error = _error(self_action, baseline)
            if self_error["max_abs"] > 1e-6:
                raise RuntimeError(f"{label} self-swap failed: {self_error}")
            swapped = np.asarray(bad_model.infer(_action_request(
                good_latent, prompt, cfg["action_sampling_seed"], indices, good_state_path
            ))["action"]).copy()
            arrays[f"bad_action_good_video_swap_{label}"] = swapped
            results[label] = {
                "block_indices": list(indices), "self_swap_to_unpatched": self_error,
                "unpatched_to_good_normal": _error(baseline, good_normal),
                "swapped_to_good_normal": _error(swapped, good_normal),
                "swapped_to_unpatched": _error(swapped, baseline),
                "action_sha256": _digest(swapped),
            }
        for name, value in arrays.items():
            np.save(output_dir / f"{name}.npy", value)
        report = {
            "experiment": "action_transformer_block_parameter_swap",
            "scene_seed": int(scene_seed), "prompt": prompt,
            "experiment_seed": int(cfg["experiment_seed"]), "sampling_seed": int(cfg["sampling_seed"]),
            "video_sampling_seed": int(cfg["video_sampling_seed"]), "action_sampling_seed": int(cfg["action_sampling_seed"]),
            "good_model_port": int(cfg["good_model_port"]), "bad_model_port": int(cfg["bad_model_port"]),
            "initial_state": True, "frame_st_id": 0, "segments": [list(x) for x in segments],
            "all_exported_blocks": all_indices, "exports": {"good": good_export, "bad": bad_export},
            "results": results,
        }
        if cfg["decode_latent"] and good_video is not None:
            report["good_predicted_video"] = str(_save_predicted_video(
                np.asarray(good_video), output_dir / "good_predicted.mp4", cfg["video_fps"]
            ))
        if cfg["execute_candidates"]:
            candidates = {"bad_unpatched": baseline}
            candidates.update({name.removeprefix("bad_action_good_video_swap_"): value
                               for name, value in arrays.items() if "_swap_" in name})
            report["rollouts"] = {}
            for name, action in candidates.items():
                report["rollouts"][name] = _execute_candidate_from_start(
                    task_env, env_args, scene_seed, prompt, empty_history, action,
                    output_dir / f"{name}_real.mp4", cfg["video_fps"],
                    expected_anchor_observation=observation, diagnostic_dir=output_dir,
                    diagnostic_prefix=name,
                )
        (output_dir / "report.json").write_text(json.dumps(
            _json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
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
    parser.add_argument("--segments", default="29,28-29,26-29")
    parser.add_argument("--max-scene-seed-attempts", type=int, default=1000)
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument("--video-guidance-scale", type=float)
    parser.add_argument("--decode-latent", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--execute-candidates", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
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
    config.update({key: getattr(args, key) for key in (
        "good_model_port", "bad_model_port", "output_dir", "prompt", "scene_seed",
        "experiment_seed", "sampling_seed", "video_sampling_seed", "action_sampling_seed",
        "segments", "max_scene_seed_attempts", "video_fps", "decode_latent", "execute_candidates",
    )})
    return config


if __name__ == "__main__":
    Sapien_TEST()
    run(parse_args())
