#!/usr/bin/env python3
"""Causal current-video-branch removal for good and weak Action-DiTs.

For each checkpoint independently, the script fixes its video latent, empty
history KV layout, prompt, physical initial state, action seed, and denoising
schedule.  ``remove`` subtracts only projected current-video terms from chosen
attn1 layers; it does not delete video keys or change the softmax denominator.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.robotwin import eval_policy_rollout_anchor_test as recovery
from evaluation.robotwin.eval_policy_rollout_attn_test import _find_valid_expert_scene, _json_safe
from evaluation.robotwin.eval_policy_rollout_candidate_test import (
    DEFAULT_CONFIG_PATH, DEFAULT_RUN_CONFIG, _execute_candidate_from_start,
    _prepare_environment,
)
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy


DEFAULT_PROMPT = "Use the left arm to move red block and the right arm to stack green block."


def _action_difference(full, removed):
    delta = np.asarray(full, np.float64) - np.asarray(removed, np.float64)
    return {
        "shape": list(delta.shape),
        "l2": float(np.linalg.norm(delta)),
        "rmse": float(np.sqrt(np.mean(delta ** 2))),
        "mae": float(np.abs(delta).mean()),
        "max_abs": float(np.abs(delta).max()),
        "per_channel_l2": np.linalg.norm(delta, axis=(1, 2)).tolist(),
        "per_action_frame_l2": np.linalg.norm(delta, axis=(0, 2)).tolist(),
    }


def _last_eef_delta(full_rollout, removed_rollout):
    full = full_rollout["candidate_eef_positions"][-1]
    removed = removed_rollout["candidate_eef_positions"][-1]
    result = {}
    for arm in ("left", "right"):
        delta = np.asarray(removed[arm], np.float64) - np.asarray(full[arm], np.float64)
        result[arm] = {
            "full_final_xyz": list(map(float, full[arm])),
            "remove_final_xyz": list(map(float, removed[arm])),
            "delta_xyz": delta.tolist(),
            "l2_m": float(np.linalg.norm(delta)),
        }
    return result


def _save_summary_plot(results, path):
    names = list(results)
    action_l2 = [results[name]["action_change"]["l2"] for name in names]
    left = [results[name]["final_eef_delta_to_baseline_m"]["left"]["l2_m"] for name in names]
    right = [results[name]["final_eef_delta_to_baseline_m"]["right"]["l2_m"] for name in names]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].bar(names, action_l2, color=("tab:blue", "tab:orange"))
    axes[0].set_title(r"$\|A_{full}-A_{remove}\|_2$")
    axes[0].set_ylabel("Action L2")
    axes[0].grid(axis="y", alpha=0.25)
    positions = np.arange(len(names))
    axes[1].bar(positions - 0.18, left, width=0.36, label="left")
    axes[1].bar(positions + 0.18, right, width=0.36, label="right")
    axes[1].set_xticks(positions, names)
    axes[1].set_title("Final EEF displacement after video-branch removal")
    axes[1].set_ylabel("meters")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _parse_layers(text):
    layers = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start, end = (int(value) for value in item.split("-", 1))
            if end < start:
                raise ValueError("layer range end must be >= start")
            layers.extend(range(start, end + 1))
        else:
            layers.append(int(item))
    if not layers or len(layers) != len(set(layers)) or any(layer < 0 or layer >= 30 for layer in layers):
        raise ValueError("--remove-layers must be unique transformer layers in [0, 29]")
    return layers


def _diagnostic_request(latent, prompt, seed, remove_layers=()):
    return {
        "action_from_latent": True,
        "video_latent": np.asarray(latent, dtype=np.float32),
        "prompt": prompt,
        "frame_st_id": 0,
        "action_sampling_seed": int(seed),
        "action_guidance_scale": 1.0,
        "include_policy_history": False,
        "video_branch_remove_layers": list(remove_layers),
    }


def run(cfg):
    random.seed(int(cfg["experiment_seed"]))
    np.random.seed(int(cfg["experiment_seed"]))
    remove_layers = _parse_layers(cfg["remove_layers"])
    removal_name = "l" + "_to_l".join((str(remove_layers[0]), str(remove_layers[-1])))
    if len(remove_layers) == 1:
        removal_name = f"l{remove_layers[0]}"
    task_env, env_args = _prepare_environment(cfg)
    env_args["eval_mode"] = True
    scene_seed, _ = _find_valid_expert_scene(
        task_env, env_args, int(cfg["scene_seed"]), int(cfg["max_scene_seed_attempts"])
    )
    output_dir = Path(cfg["output_dir"] or Path(cfg["save_root"])
                      / "action_video_branch_removal" / cfg["task_name"]
                      / "initial-state" / removal_name).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt = str(cfg["prompt"])
    task_env.setup_demo(now_ep_num=0, seed=scene_seed, is_test=True, **env_args)
    task_env.set_instruction(instruction=prompt)
    observation = recovery.format_obs(task_env.get_obs(), prompt)
    models = {
        "good": WebsocketClientPolicy(port=int(cfg["good_model_port"])),
        "weak": WebsocketClientPolicy(port=int(cfg["weak_model_port"])),
    }
    try:
        for model in models.values():
            recovery._validated_ack(model.infer({"reset": True, "prompt": prompt}), "reset")
        normal = {}
        for name, model in models.items():
            normal[name] = model.infer({
                "obs": observation, "prompt": prompt,
                "sampling_seed": int(cfg["sampling_seed"]),
                "video_sampling_seed": int(cfg["video_sampling_seed"]),
                "action_sampling_seed": int(cfg["action_sampling_seed"]),
                "action_guidance_scale": 1.0, "visual_attn": False,
            })
        for model in models.values():
            recovery._validated_ack(model.infer({"clear_pred_cache": True}), "clear_pred_cache")

        results = {}
        for name, model in models.items():
            model_dir = output_dir / name
            model_dir.mkdir(exist_ok=True)
            latent = np.asarray(normal[name]["latent"], dtype=np.float32)
            baseline = model.infer(_diagnostic_request(
                latent, prompt, cfg["action_sampling_seed"]
            ))
            removed = model.infer(_diagnostic_request(
                latent, prompt, cfg["action_sampling_seed"], remove_layers=remove_layers
            ))
            if removed.get("video_branch_remove_layers") != remove_layers:
                raise RuntimeError(f"{name} server did not acknowledge requested removal layers")
            full_action = np.asarray(baseline["action"], dtype=np.float32)
            removed_action = np.asarray(removed["action"], dtype=np.float32)
            np.save(model_dir / "video_latent.npy", latent)
            np.save(model_dir / "normal_policy_action.npy", normal[name]["action"])
            np.save(model_dir / "full_action.npy", full_action)
            np.save(model_dir / f"{removal_name}_video_removed_action.npy", removed_action)
            rollouts = {}
            if cfg["execute_candidates"]:
                history = {"chunks": []}
                for condition, action in (("full", full_action), ("remove", removed_action)):
                    rollouts[condition] = _execute_candidate_from_start(
                        task_env=task_env, env_args=env_args, scene_seed=scene_seed,
                        prompt=prompt, trusted_history=history, candidate_action=action,
                        video_path=model_dir / f"{condition}_real.mp4",
                        fps=cfg["video_fps"], expected_anchor_observation=observation,
                        diagnostic_dir=model_dir, diagnostic_prefix=condition,
                        contact_actor_names=cfg["contact_actor_names"],
                    )
            results[name] = {
                "fixed_video_latent_shape": list(latent.shape),
                "baseline_matches_normal": _action_difference(
                    normal[name]["action"], full_action
                ),
                "action_change": _action_difference(full_action, removed_action),
                "expert_trajectory_distance": None,
                "expert_trajectory_distance_note": (
                    "No temporally aligned successful expert action chunk is exposed "
                    "by this evaluation API; not reported rather than using an invalid proxy."
                ),
                "rollouts": rollouts,
            }
            if rollouts:
                results[name]["final_eef_delta_to_baseline_m"] = _last_eef_delta(
                    rollouts["full"], rollouts["remove"]
                )
        if cfg["execute_candidates"]:
            _save_summary_plot(results, output_dir / "causal_removal_summary.png")
        report = {
            "experiment": "current_video_branch_removal",
            "removed_layers": remove_layers,
            "operation": (
                "For every Action-DiT denoising timestep, subtract only the "
                f"attn1 output-projected contribution from current-video KV tokens at {remove_layers}. "
                "Video keys remain in the full-softmax denominator; text/action/history "
                "KV, attention gate, cross-attention, MLP, and all other layers remain."
            ),
            "scene_seed": int(scene_seed), "prompt": prompt,
            "seeds": {key: int(cfg[key]) for key in (
                "experiment_seed", "sampling_seed", "video_sampling_seed", "action_sampling_seed"
            )},
            "fixed_within_each_model": {
                "physical_initial_state": True, "prompt": True,
                "video_latent": True, "empty_history_kv": True,
                "action_noise_seed": True, "denoising_schedule": True,
            },
            "contact_position_recording": {
                "actor_names": list(cfg["contact_actor_names"]),
                "method": "all gripper-actor physics contact points after every low-level action",
            },
            "models": results,
        }
        (output_dir / "report.json").write_text(
            json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(_json_safe({
            "output_dir": output_dir,
            "action_l2": {name: item["action_change"]["l2"] for name, item in results.items()},
            "rollout_success": {
                name: {key: value["task_success"] for key, value in item["rollouts"].items()}
                for name, item in results.items()
            },
        }), indent=2, ensure_ascii=False))
    finally:
        task_env.close_env()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    parser.add_argument("--good-model-port", type=int, required=True)
    parser.add_argument("--weak-model-port", type=int, required=True)
    parser.add_argument("--save-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--scene-seed", type=int, default=10000)
    parser.add_argument("--experiment-seed", type=int, default=12345)
    parser.add_argument("--sampling-seed", type=int, default=12345)
    parser.add_argument("--video-sampling-seed", type=int, default=12345)
    parser.add_argument("--action-sampling-seed", type=int, default=12345)
    parser.add_argument("--remove-layers", default="20-29")
    parser.add_argument("--contact-actors", default="box")
    parser.add_argument("--max-scene-seed-attempts", type=int, default=1000)
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument("--execute-candidates", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.max_scene_seed_attempts < 1 or args.video_fps < 1:
        parser.error("--max-scene-seed-attempts and --video-fps must be positive")
    try:
        _parse_layers(args.remove_layers)
    except ValueError as error:
        parser.error(str(error))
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
    config.update({key: getattr(args, key) for key in (
        "good_model_port", "weak_model_port", "output_dir", "prompt", "scene_seed",
        "experiment_seed", "sampling_seed", "video_sampling_seed", "action_sampling_seed",
        "remove_layers", "max_scene_seed_attempts", "video_fps", "execute_candidates",
    )})
    config["contact_actor_names"] = tuple(
        item.strip() for item in args.contact_actors.split(",") if item.strip()
    )
    return config


if __name__ == "__main__":
    Sapien_TEST()
    run(parse_args())
