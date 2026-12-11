#!/usr/bin/env python3
"""Compare projected action-to-video branch outputs in good and weak models.

Both action models receive the same initial physical state, prompt, video
latent, and action-noise seed.  Every selected layer records the current-video
part of attn1 after the real output projection, together with its relationship
to the pre-norm action residual.
"""

import argparse
import csv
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
    DEFAULT_CONFIG_PATH, DEFAULT_RUN_CONFIG, _prepare_environment,
    _save_predicted_video, _execute_candidate_from_start,
)
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy


DEFAULT_PROMPT = "Use the left arm to move red block and the right arm to stack green block."


def _parse_layers(text):
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or len(values) != len(set(values)) or any(x < 0 for x in values):
        raise ValueError("--layers must contain unique non-negative integers")
    return values


def _error(action, reference):
    difference = np.asarray(action, np.float32) - np.asarray(reference, np.float32)
    return {
        "mae": float(np.abs(difference).mean()),
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "max_abs": float(np.abs(difference).max()),
    }


def _branch_request(latent, prompt, seed, layers, output_dir):
    return {
        "action_from_latent": True,
        "video_latent": np.asarray(latent, dtype=np.float32),
        "prompt": prompt,
        "frame_st_id": 0,
        "action_sampling_seed": int(seed),
        "action_guidance_scale": 1.0,
        "include_policy_history": False,
        "visual_attn": {
            "layers": list(layers),
            "capture_value_contribution": True,
            "capture_video_branch_output": True,
            "output_dir": str(output_dir),
        },
    }


def _layer_map(stats):
    return {int(item["layer"]): item for item in stats["layers"]}


def _mean_metric(layer_stats, name):
    return float(layer_stats["metrics"][name]["mean"])


def _cross_cosine(good_path, weak_path, action_frames, action_steps):
    good = np.load(good_path)["projected_video_branch"].astype(np.float64)
    weak = np.load(weak_path)["projected_video_branch"].astype(np.float64)
    if good.shape != weak.shape:
        raise RuntimeError(f"Good/weak O_v shape mismatch: {good.shape} vs {weak.shape}")
    denominator = np.linalg.norm(good, axis=-1) * np.linalg.norm(weak, axis=-1)
    cosine = np.divide(
        np.sum(good * weak, axis=-1), denominator,
        out=np.zeros_like(denominator), where=denominator > 1e-12,
    )
    cosine = cosine.reshape(action_frames, action_steps)
    return {
        "mean": float(cosine.mean()),
        "per_action_frame_mean": cosine.mean(axis=1).astype(float).tolist(),
    }


def _save_plot(rows, path):
    layers = [row["layer"] for row in rows]
    panels = (
        ("absolute_attention_mass", "Absolute attention mass"),
        ("a_value_norm_contribution", r"$A\|V\|$ contribution"),
        ("projected_video_branch_norm", r"Projected $\|O_v\|_2$"),
        ("projected_video_residual_cosine", r"$\cos(O_v,h_a)$"),
        ("residual_plus_projected_video_norm", r"$\|h_a+O_v\|_2$"),
    )
    figure, axes = plt.subplots(3, 2, figsize=(13, 12), constrained_layout=True)
    for axis, (key, title) in zip(axes.flat, panels):
        axis.plot(layers, [row["good"][key] for row in rows], "o-", label="good")
        axis.plot(layers, [row["weak"][key] for row in rows], "o-", label="weak")
        axis.set_title(title)
        axis.set_xlabel("Transformer layer")
        axis.grid(alpha=0.25)
        axis.legend()
    cross_axis = axes.flat[-1]
    cross_axis.plot(
        layers, [row["good_weak_projected_video_branch_cosine"] for row in rows],
        "o-", color="tab:purple",
    )
    cross_axis.axhline(0.0, color="black", linewidth=0.8)
    cross_axis.set_title(r"$\cos(O_v^{good},O_v^{weak})$")
    cross_axis.set_xlabel("Transformer layer")
    cross_axis.grid(alpha=0.25)
    figure.suptitle("Controlled Video Branch Contribution Analysis", fontsize=15)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(cfg):
    random.seed(int(cfg["experiment_seed"]))
    np.random.seed(int(cfg["experiment_seed"]))
    layers = _parse_layers(cfg["layers"])
    task_env, env_args = _prepare_environment(cfg)
    env_args["eval_mode"] = True
    scene_seed, _ = _find_valid_expert_scene(
        task_env, env_args, int(cfg["scene_seed"]), int(cfg["max_scene_seed_attempts"])
    )
    video_condition = str(cfg["video_condition"])
    if video_condition not in {"own_video", "fixed_good_video"}:
        raise ValueError("video_condition must be own_video or fixed_good_video")
    output_root = Path(cfg["output_dir"] or Path(cfg["save_root"])
                       / "video_branch_contribution" / cfg["task_name"]
                       / "initial-state").resolve()
    # Keep Experiment 1 and Experiment 2 physically separate: their video
    # conditions intentionally differ and their artifacts must never overwrite.
    output_dir = output_root / video_condition
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt = str(cfg["prompt"])
    task_env.setup_demo(now_ep_num=0, seed=scene_seed, is_test=True, **env_args)
    task_env.set_instruction(instruction=prompt)
    observation = recovery.format_obs(task_env.get_obs(), prompt)
    good_model = WebsocketClientPolicy(port=int(cfg["good_model_port"]))
    weak_model = WebsocketClientPolicy(port=int(cfg["weak_model_port"]))
    try:
        for model in (good_model, weak_model):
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
        good_normal_response = good_model.infer(normal_request)
        weak_normal_response = weak_model.infer(normal_request)
        good_normal_action = np.asarray(good_normal_response["action"]).copy()
        weak_normal_action = np.asarray(weak_normal_response["action"]).copy()
        common_video_latent = np.asarray(good_normal_response["latent"]).copy()
        weak_own_video_latent = np.asarray(weak_normal_response["latent"]).copy()
        good_video = good_normal_response.get("video")
        for model in (good_model, weak_model):
            recovery._validated_ack(model.infer({"clear_pred_cache": True}), "clear_pred_cache")

        # Experiment 1: each checkpoint is measured under its own generated
        # video condition.  Experiment 2: both use the good checkpoint's
        # latent, while K/V is rebuilt with each checkpoint's own projections.
        branch_latents = {
            "good": common_video_latent,
            "weak": (
                weak_own_video_latent
                if video_condition == "own_video" else common_video_latent
            ),
        }
        responses = {}
        actions = {}
        for name, model in (("good", good_model), ("weak", weak_model)):
            response = model.infer(_branch_request(
                branch_latents[name], prompt, cfg["action_sampling_seed"], layers,
                output_dir / name,
            ))
            if not response.get("visual_attn", {}).get("layers"):
                raise RuntimeError(f"{name} server returned no video branch metrics")
            responses[name] = response
            actions[name] = np.asarray(response["action"]).copy()

        # Compatibility control: run the weak action model once with its own
        # generated latent under the exact same action seed and empty history.
        # Comparing this to weak/common-good-video detects a latent-interface
        # mismatch without ever copying numeric K/V across model bases.
        weak_own_request = _branch_request(
            weak_own_video_latent, prompt, cfg["action_sampling_seed"], layers,
            output_dir / "weak_own_video_compatibility",
        )
        weak_own_request["visual_attn"] = False
        weak_action_own_video = np.asarray(
            weak_model.infer(weak_own_request)["action"]
        ).copy()

        np.save(output_dir / "good_video_latent.npy", common_video_latent)
        np.save(output_dir / "weak_own_video_latent.npy", weak_own_video_latent)
        np.save(output_dir / "good_normal_policy_action.npy", good_normal_action)
        np.save(output_dir / "weak_normal_policy_action.npy", weak_normal_action)
        np.save(output_dir / "good_action.npy", actions["good"])
        np.save(output_dir / "weak_action.npy", actions["weak"])
        np.save(output_dir / "weak_action_own_video.npy", weak_action_own_video)
        if cfg["decode_latent"] and good_video is not None:
            _save_predicted_video(
                np.asarray(good_video), output_dir / "good_predicted.mp4",
                cfg["video_fps"],
            )

        good_layers = _layer_map(responses["good"]["visual_attn"])
        weak_layers = _layer_map(responses["weak"]["visual_attn"])
        action_frames = int(common_video_latent.shape[2])
        action_steps = int(actions["good"].shape[2])
        rows = []
        metric_names = (
            "projected_video_branch_norm",
            "action_residual_norm",
            "projected_video_residual_cosine",
            "residual_plus_projected_video_norm",
            "effective_video_branch_norm",
            "effective_video_residual_cosine",
            "residual_plus_effective_video_norm",
        )
        for layer in layers:
            good_layer, weak_layer = good_layers[layer], weak_layers[layer]
            row = {"layer": layer, "good": {}, "weak": {}}
            for name, source in (("good", good_layer), ("weak", weak_layer)):
                row[name]["absolute_attention_mass"] = float(
                    source["absolute_attention_mass"]
                )
                row[name]["a_value_norm_contribution"] = float(
                    source["a_value_norm_contribution"]
                )
                for metric in metric_names:
                    row[name][metric] = _mean_metric(source, metric)
            cross = _cross_cosine(
                good_layer["arrays"], weak_layer["arrays"],
                action_frames, action_steps,
            )
            row["good_weak_projected_video_branch_cosine"] = cross["mean"]
            row["good_weak_projected_video_branch_cosine_per_action_frame"] = (
                cross["per_action_frame_mean"]
            )
            rows.append(row)

        plot_path = output_dir / "video_branch_layer_comparison.png"
        _save_plot(rows, plot_path)
        csv_path = output_dir / "video_branch_layer_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            fieldnames = ["layer"]
            plotted = (
                "absolute_attention_mass", "a_value_norm_contribution",
                "projected_video_branch_norm", "projected_video_residual_cosine",
                "residual_plus_projected_video_norm",
            )
            fieldnames += [f"{model}_{metric}" for model in ("good", "weak") for metric in plotted]
            fieldnames.append("good_weak_projected_video_branch_cosine")
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                flat = {"layer": row["layer"]}
                for model in ("good", "weak"):
                    for metric in plotted:
                        flat[f"{model}_{metric}"] = row[model][metric]
                flat["good_weak_projected_video_branch_cosine"] = row[
                    "good_weak_projected_video_branch_cosine"
                ]
                writer.writerow(flat)

        report = {
            "experiment": (
                "video_branch_contribution_own_video"
                if video_condition == "own_video"
                else "fixed_good_video_cross_model_comparison"
            ),
            "video_condition": video_condition,
            "scene_seed": int(scene_seed), "prompt": prompt,
            "experiment_seed": int(cfg["experiment_seed"]),
            "sampling_seed": int(cfg["sampling_seed"]),
            "video_sampling_seed": int(cfg["video_sampling_seed"]),
            "action_sampling_seed": int(cfg["action_sampling_seed"]),
            "good_model_port": int(cfg["good_model_port"]),
            "weak_model_port": int(cfg["weak_model_port"]),
            "controlled_inputs": {
                "same_physical_initial_state": True, "same_prompt": True,
                "same_video_latent": video_condition == "fixed_good_video",
                "same_action_denoising_schedule": True,
                "same_video_kv_cache_layout": True,
                "include_policy_history": False,
            },
            "video_kv_compatibility": {
                "method": (
                    "Both models start with empty history and independently project "
                    "the identical good-model video latent into model-native K/V. "
                    "Numeric K/V tensors are not copied across checkpoints because "
                    "their to_k/to_v representation bases may differ."
                ),
                "weak_fixed_good_video_to_weak_own_video": _error(
                    actions["weak"], weak_action_own_video
                ) if video_condition == "fixed_good_video" else None,
                "good_and_weak_latent_shape_equal": bool(
                    common_video_latent.shape == weak_own_video_latent.shape
                ),
            },
            "aggregation": (
                "All vector norms and cosines are computed per action token at "
                "the same pre-norm residual location, then uniformly averaged."
            ),
            "cross_model_cosine_caveat": (
                "This cosine assumes corresponding hidden channels have remained "
                "aligned across independently trained checkpoints."
            ),
            "action_errors": {
                "good_diagnostic_to_good_normal": _error(actions["good"], good_normal_action),
                "weak_diagnostic_to_weak_normal": _error(actions["weak"], weak_normal_action),
                "weak_to_good_under_this_condition": _error(actions["weak"], actions["good"]),
            },
            "plot": str(plot_path), "csv": str(csv_path), "layers": rows,
            "server_outputs": {
                "good": responses["good"]["visual_attn"]["output_dir"],
                "weak": responses["weak"]["visual_attn"]["output_dir"],
            },
        }
        if cfg["execute_candidates"]:
            report["rollouts"] = {}
            empty_history = {"chunks": []}
            for name, action in actions.items():
                report["rollouts"][name] = _execute_candidate_from_start(
                    task_env=task_env, env_args=env_args, scene_seed=scene_seed,
                    prompt=prompt, trusted_history=empty_history,
                    candidate_action=action,
                    video_path=output_dir / f"{name}_real.mp4",
                    fps=cfg["video_fps"], expected_anchor_observation=observation,
                    diagnostic_dir=output_dir, diagnostic_prefix=name,
                )
        report_path = output_dir / "report.json"
        report_path.write_text(
            json.dumps(_json_safe(report), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(json.dumps(_json_safe({
            "output_dir": output_dir, "plot": plot_path,
            "action_errors": report["action_errors"],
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
    parser.add_argument("--layers", default=",".join(map(str, range(30))))
    parser.add_argument(
        "--video-condition", choices=("own_video", "fixed_good_video"),
        default="fixed_good_video",
        help="own_video = Experiment 1; fixed_good_video = Experiment 2",
    )
    parser.add_argument("--max-scene-seed-attempts", type=int, default=1000)
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument("--video-guidance-scale", type=float)
    parser.add_argument("--decode-latent", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--execute-candidates", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.max_scene_seed_attempts < 1 or args.video_fps < 1:
        parser.error("--max-scene-seed-attempts and --video-fps must be positive")
    try:
        _parse_layers(args.layers)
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
    if args.video_guidance_scale is not None:
        config["video_guidance_scale"] = args.video_guidance_scale
    config.update({key: getattr(args, key) for key in (
        "good_model_port", "weak_model_port", "output_dir", "prompt", "scene_seed",
        "experiment_seed", "sampling_seed", "video_sampling_seed", "action_sampling_seed",
        "layers", "video_condition", "max_scene_seed_attempts", "video_fps", "decode_latent",
        "execute_candidates",
    )})
    return config


if __name__ == "__main__":
    Sapien_TEST()
    run(parse_args())
