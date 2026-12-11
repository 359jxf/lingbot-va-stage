#!/usr/bin/env python3
"""Two non-executing ablations for LingBot-VA video/action coupling.

1: fix video seed and vary action seed.
2: balanced video-seed x action-seed grid with action-variance decomposition.
"""
import argparse, csv, hashlib, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.robotwin import eval_policy_rollout_anchor_test as recovery
from evaluation.robotwin.eval_policy_rollout_candidate_test import (
    _cache_summary, _execute_anchor_prefix, _prepare_environment,
    _save_predicted_video,
)
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy

DEFAULT_CONFIG = "/home/jiaxin/src/RoboTwin/policy/ACT/deploy_policy.yml"
DEFAULTS = dict(task_name="stack_blocks_two", task_config="demo_clean",
                train_config_name=0, model_name=0, ckpt_setting=0, seed=0,
                policy_name="ACT", save_root="/home/jiaxin/src/RoboTwin/results",
                port=1108, video_guidance_scale=5.0, action_guidance_scale=1.0)


def safe(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, Path): return str(x)
    if isinstance(x, dict): return {str(k): safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [safe(v) for v in x]
    return x


def write_json(x, path):
    Path(path).write_text(json.dumps(safe(x), indent=2, ensure_ascii=False),
                          encoding="utf-8")


def digest(x):
    x = np.ascontiguousarray(np.asarray(x))
    return hashlib.sha256(x.view(np.uint8)).hexdigest()


def seeds(text, start, count):
    out = ([int(x) for x in text.split(",") if x.strip()] if text
           else list(range(int(start), int(start) + int(count))))
    if not out or len(out) != len(set(out)):
        raise ValueError(f"Seeds must be nonempty and unique: {out}")
    return out


def flat_action(action):
    action = np.asarray(action, dtype=np.float64)
    if action.ndim != 3 or action.shape[0] != 16:
        raise ValueError(f"Expected action [16,F,N], got {action.shape}")
    return action.reshape(16, -1).T


def arm_geometry(flat, name, xyz_cols, grip_col):
    xyz, grip = flat[:, xyz_cols], flat[:, grip_col]
    start, target = float(grip[0]), float(grip.min())
    detected = start - target >= 0.05
    threshold = target + 0.5 * (start - target)
    hits = np.flatnonzero(grip <= threshold)
    close_i = int(hits[0] if detected and hits.size else np.argmin(grip))
    low_i = int(np.argmin(xyz[:, 2]))
    return dict(arm=name, closure_detected=detected,
                closure_amount=start-target,
                displacement=float(np.linalg.norm(xyz[-1]-xyz[0])),
                closure_index=close_i, closure_xyz=xyz[close_i],
                min_z_index=low_i, min_z_xyz=xyz[low_i],
                xyz_min=xyz.min(0), xyz_max=xyz.max(0))


def geometry(action):
    flat = flat_action(action)
    arms = [arm_geometry(flat, "left", slice(0, 3), 7),
            arm_geometry(flat, "right", slice(8, 11), 15)]
    active = max(arms, key=lambda x: (x["closure_amount"], x["displacement"]))
    return dict(active_arm=active["arm"], active=active, arms=arms)


def sample(model, obs, prompt, video_seed, action_seed, cfg):
    before = _cache_summary(model)
    ret = model.infer(dict(
        obs=obs, prompt=prompt, video_sampling_seed=int(video_seed),
        action_sampling_seed=int(action_seed),
        video_guidance_scale=float(cfg["video_guidance_scale"]),
        action_guidance_scale=float(cfg["action_guidance_scale"]),
        decode_latent=True))
    latent_value = ret.get("latent", ret.get("latents"))
    if latent_value is None:
        raise KeyError(
            "Policy response contains no 'latent'/'latents' field; "
            f"available keys: {sorted(ret)}"
        )
    action = np.asarray(ret["action"]).copy()
    latent = np.asarray(latent_value).copy()
    video = None if ret.get("video") is None else np.asarray(ret["video"]).copy()
    recovery._validated_ack(
        model.infer({"clear_pred_cache": True}), "clear_pred_cache"
    )
    if not recovery._nested_exact_equal(before, _cache_summary(model)):
        raise RuntimeError("Candidate sampling changed committed policy cache")
    return dict(action=action, latent=latent, video=video,
                action_hash=digest(action), latent_hash=digest(latent),
                geometry=geometry(action))


def spread(points):
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 2:
        return dict(axis_std=[0., 0., 0.], rms_from_mean=0., max_pairwise=0.)
    pair = p[:, None] - p[None]
    return dict(axis_std=p.std(0),
                rms_from_mean=float(np.sqrt(np.mean((p-p.mean(0))**2))),
                max_pairwise=float(np.linalg.norm(pair, axis=-1).max()))


def public(record):
    return {k: v for k, v in record.items() if k not in {"action", "latent", "video"}}


def support_plot(records, path, color_key, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    color = np.asarray([r[color_key] for r in records], dtype=float)
    for ax, key, label in zip(axes, ("closure_xyz", "min_z_xyz"),
                              ("Gripper closure", "Minimum z")):
        p = np.asarray([r["geometry"]["active"][key] for r in records])
        s = ax.scatter(p[:, 0], p[:, 1], c=color, cmap="viridis", s=48)
        ax.set(xlabel="action x", ylabel="action y", title=label)
        ax.grid(alpha=.25)
        fig.colorbar(s, ax=ax, label=color_key)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def experiment1(model, obs, prompt, root, cfg):
    out = root / "experiment_1_fixed_video"; out.mkdir(parents=True, exist_ok=True)
    records = []
    for i, action_seed in enumerate(cfg["exp1_action_seeds"]):
        r = sample(model, obs, prompt, cfg["fixed_video_seed"], action_seed, cfg)
        r.update(index=i, video_seed=cfg["fixed_video_seed"], action_seed=action_seed)
        np.save(out / f"action_seed_{action_seed}.npy", r["action"])
        if i == 0:
            np.save(out / "fixed_video_latent.npy", r["latent"])
            if r["video"] is not None:
                _save_predicted_video(r["video"], out/"fixed_video.mp4", cfg["video_fps"])
        records.append(r)
        print(f"[exp1] a_seed={action_seed} action={r['action_hash'][:10]} latent={r['latent_hash'][:10]}")
    actions = np.stack([r["action"] for r in records])
    latent_hashes = {r["latent_hash"] for r in records}
    report = dict(
        experiment="fixed_video_vary_action_seed",
        valid_fixed_video=len(latent_hashes) == 1,
        fixed_video_seed=cfg["fixed_video_seed"],
        action_seeds=cfg["exp1_action_seeds"],
        unique_video_latents=len(latent_hashes),
        unique_actions=len({r["action_hash"] for r in records}),
        mean_elementwise_action_variance=float(np.var(actions, axis=0).mean()),
        closure_support=spread([r["geometry"]["active"]["closure_xyz"] for r in records]),
        minimum_z_support=spread([r["geometry"]["active"]["min_z_xyz"] for r in records]),
        records=[public(r) for r in records])
    write_json(report, out/"report.json")
    support_plot(records, out/"action_support.png", "action_seed",
                 "Experiment 1: fixed video, varied action seed")
    return report


def variance_decomposition(grid):
    x = np.asarray(grid, dtype=np.float64)
    grand, video_mean = x.mean((0, 1)), x.mean(1)
    between = float(np.mean((video_mean-grand)**2))
    within = float(np.mean((x-video_mean[:, None])**2))
    total = float(np.mean((x-grand)**2))
    return dict(between_video_variance=between, within_video_variance=within,
                total_variance=total, decomposition_error=total-between-within,
                between_fraction=between/total if total else 0.,
                within_fraction=within/total if total else 0.)


def experiment2(model, obs, prompt, root, cfg):
    out = root/"experiment_2_seed_grid"; out.mkdir(parents=True, exist_ok=True)
    records, grid, valid = [], [], {}
    for video_seed in cfg["exp2_video_seeds"]:
        row, hashes = [], set()
        for j, action_seed in enumerate(cfg["exp2_action_seeds"]):
            r = sample(model, obs, prompt, video_seed, action_seed, cfg)
            r.update(video_seed=video_seed, action_seed=action_seed)
            np.save(out/f"action_v{video_seed}_a{action_seed}.npy", r["action"])
            if j == 0:
                np.save(out/f"latent_v{video_seed}.npy", r["latent"])
                if r["video"] is not None:
                    _save_predicted_video(r["video"], out/f"video_v{video_seed}.mp4",
                                          cfg["video_fps"])
            row.append(r["action"]); hashes.add(r["latent_hash"]); records.append(r)
        grid.append(row); valid[str(video_seed)] = len(hashes) == 1
        print(f"[exp2] v_seed={video_seed} fixed_within_row={valid[str(video_seed)]}")
    report = dict(
        experiment="video_seed_x_action_seed_variance_decomposition",
        video_seeds=cfg["exp2_video_seeds"], action_seeds=cfg["exp2_action_seeds"],
        fixed_video_within_each_row=valid, all_rows_valid=all(valid.values()),
        variance_decomposition=variance_decomposition(grid),
        records=[public(r) for r in records])
    write_json(report, out/"report.json")
    support_plot(records, out/"action_support_by_video_seed.png", "video_seed",
                 "Experiment 2: video/action seed grid")
    return report


def run(cfg):
    env, env_args = _prepare_environment(cfg); env_args["eval_mode"] = True
    scene_seed = 10000 * (1 + int(cfg["seed"]))
    root = Path(cfg["output_dir"] or
                Path(cfg["save_root"])/"model_steering_ablation"/cfg["task_name"]/
                f"scene-{scene_seed}")
    root.mkdir(parents=True, exist_ok=True)
    env.setup_demo(now_ep_num=0, seed=scene_seed, is_test=True, **env_args)
    try:
        info = env.play_once()
        if not (env.plan_success and env.check_success()):
            raise RuntimeError(f"Seed {scene_seed} has no valid expert demonstration")
    finally:
        env.close_env()
    env.setup_demo(now_ep_num=0, seed=scene_seed, is_test=True, **env_args)
    prompt = recovery.generate_episode_descriptions(
        cfg["task_name"], [info["info"]], 1)[0][cfg.get("prompt_split", "seen")][0]
    env.set_instruction(instruction=prompt)
    model = WebsocketClientPolicy(port=int(cfg["port"]))
    try:
        obs, _, _ = _execute_anchor_prefix(
            env, model, prompt, cfg["anchor_chunks"],
            cfg["video_guidance_scale"], cfg["action_guidance_scale"])
        report = dict(task=cfg["task_name"], scene_seed=scene_seed, prompt=prompt,
                      anchor_chunks=cfg["anchor_chunks"])
        if cfg["experiment"] in ("1", "both"):
            report["experiment_1"] = experiment1(model, obs, prompt, root, cfg)
        if cfg["experiment"] in ("2", "both"):
            report["experiment_2"] = experiment2(model, obs, prompt, root, cfg)
        write_json(report, root/"ablation_report.json")
        rows = []
        if "experiment_1" in report:
            rows += [(1, "action_variance",
                      report["experiment_1"]["mean_elementwise_action_variance"]),
                     (1, "fixed_video_valid",
                      int(report["experiment_1"]["valid_fixed_video"]))]
        if "experiment_2" in report:
            rows += [(2, k, v) for k, v in
                     report["experiment_2"]["variance_decomposition"].items()]
        with (root/"summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(("experiment", "metric", "value")); w.writerows(rows)
        print(json.dumps(safe({"output_dir": root, "summary": rows}), indent=2))
    finally:
        env.close_env()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--overrides", nargs=argparse.REMAINDER)
    p.add_argument("--experiment", choices=("1", "2", "both"), default="both")
    p.add_argument("--anchor-chunks", type=int, default=1)
    p.add_argument("--fixed-video-seed", type=int, default=12345)
    p.add_argument("--experiment1-action-seeds")
    p.add_argument("--experiment1-action-count", type=int, default=16)
    p.add_argument("--experiment2-video-seeds")
    p.add_argument("--experiment2-video-count", type=int, default=8)
    p.add_argument("--experiment2-action-seeds")
    p.add_argument("--experiment2-action-count", type=int, default=8)
    p.add_argument("--action-seed-start", type=int, default=20000)
    p.add_argument("--video-seed-start", type=int, default=30000)
    p.add_argument("--port", type=int); p.add_argument("--save_root")
    p.add_argument("--output-dir"); p.add_argument("--video-fps", type=int, default=10)
    p.add_argument("--video_guidance_scale", type=float)
    p.add_argument("--action_guidance_scale", type=float)
    a = p.parse_args()
    if a.anchor_chunks < 0 or a.video_fps < 1:
        p.error("anchor chunks must be >= 0 and fps must be positive")
    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for k, v in DEFAULTS.items():
        if cfg.get(k) is None: cfg[k] = v
    if a.overrides:
        if len(a.overrides) % 2: p.error("--overrides requires KEY VALUE pairs")
        for i in range(0, len(a.overrides), 2):
            cfg[a.overrides[i].lstrip("-")] = yaml.safe_load(a.overrides[i+1])
    for k in ("port", "save_root", "video_guidance_scale", "action_guidance_scale"):
        if getattr(a, k) is not None: cfg[k] = getattr(a, k)
    cfg.update(experiment=a.experiment, anchor_chunks=a.anchor_chunks,
               fixed_video_seed=a.fixed_video_seed, output_dir=a.output_dir,
               video_fps=a.video_fps,
               exp1_action_seeds=seeds(a.experiment1_action_seeds,
                                       a.action_seed_start, a.experiment1_action_count),
               exp2_video_seeds=seeds(a.experiment2_video_seeds,
                                      a.video_seed_start, a.experiment2_video_count),
               exp2_action_seeds=seeds(a.experiment2_action_seeds,
                                       a.action_seed_start, a.experiment2_action_count))
    return cfg


if __name__ == "__main__":
    Sapien_TEST()
    run(parse_args())
