"""Collect LIBERO rollouts as SAFE latent-pair data.

This keeps the normal LIBERO websocket rollout protocol, but saves predicted
video latents and the real frames observed while each action chunk executes.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


LIBERO_CAMERA_KEYS = (
    "observation.images.agentview_rgb",
    "observation.images.eye_in_hand_rgb",
)

# LIBERO's source tree is ``LIBERO/libero/libero``.  Its current setup.py
# doesn't register the outer namespace package for editable installs, so make
# the local checkout importable before importing ``libero.libero``.
LIBERO_ROOT = Path("/home/jiaxin/src/LIBERO")
if str(LIBERO_ROOT) not in sys.path:
    sys.path.insert(0, str(LIBERO_ROOT))

from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wan_va.utils.Simple_Remote_Infer.deploy.websocket_client_policy import WebsocketClientPolicy


def to_numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu()
    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)


def action_chunk_to_steps(action):
    action = to_numpy(action)
    if action.ndim == 3:
        return np.moveaxis(action, 0, -1).reshape(-1, action.shape[0])
    return action.reshape(-1, action.shape[-1])


def extract_obs(obs):
    return {
        LIBERO_CAMERA_KEYS[0]: np.ascontiguousarray(obs["agentview_image"][::-1]),
        LIBERO_CAMERA_KEYS[1]: np.ascontiguousarray(
            obs["robot0_eye_in_hand_image"][::-1]
        ),
    }


def make_env(env_args):
    for attempt in range(5):
        try:
            return OffScreenRenderEnv(**env_args)
        except Exception as exc:
            print(
                f"Environment construction failed ({attempt + 1}/5): {exc!r}",
                flush=True,
            )
            traceback.print_exc()
            time.sleep(5)
    raise RuntimeError("Could not construct LIBERO environment after five attempts")


def reset_env(env, init_state):
    env.reset()
    env.set_init_state(init_state)
    for _ in range(5):
        obs, _, _, _ = env.step([0.0] * 7)
    return extract_obs(obs)


def save_trajectory_video(observations, output_path, fps=15):
    """Save sampled real camera observations as a side-by-side MP4."""
    if not observations:
        print(f"[collector] no real frames; skipping video {output_path}", flush=True)
        return
    key_left, key_right = (
        "observation.images.agentview_rgb",
        "observation.images.eye_in_hand_rgb",
    )
    height, width = observations[0][key_left].shape[:2]
    frames = []
    for observation in observations:
        left = cv2.resize(observation[key_left], (width, height))
        right = cv2.resize(observation[key_right], (width, height))
        frames.append(np.hstack((left, right)).astype(np.uint8))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output_path, frames, fps=fps, macro_block_size=1)
    print(f"[collector] trajectory video saved: {output_path}", flush=True)


def collect_episode(model, benchmark_name, task_id, episode_idx, max_steps, real_interval):
    suite = benchmark.get_benchmark_dict()[benchmark_name]()
    task = suite.get_task(task_id)
    prompt = task.language
    env = make_env({
        "bddl_file_name": suite.get_task_bddl_file_path(task_id),
        "camera_heights": 128,
        "camera_widths": 128,
    })
    print(f"[collector] task={task_id} episode={episode_idx}: environment ready", flush=True)
    init_states = suite.get_task_init_states(task_id)
    first_obs = reset_env(env, init_states[episode_idx % len(init_states)])
    print(f"[collector] task={task_id} episode={episode_idx}: initial observation ready", flush=True)
    print("[collector] sending policy reset request", flush=True)
    model.infer({"reset": True, "prompt": prompt})
    print("[collector] policy reset response received", flush=True)

    chunks, first, done, infer_index = [], True, False, 0
    try:
        while env.env.timestep < max_steps and not done:
            print(
                f"[collector] infer chunk={infer_index} env_step={env.env.timestep}",
                flush=True,
            )
            infer_start = time.monotonic()
            ret = model.infer({
                "obs": first_obs,
                "prompt": prompt,
                "decode_latent": True,
                "return_hidden_features": True,
                "collect_hidden_features": True,
            })
            print(
                f"[collector] infer chunk={infer_index} response received "
                f"in {time.monotonic() - infer_start:.1f}s",
                flush=True,
            )
            action = to_numpy(ret["action"])
            if action.ndim != 3 or action.shape[2] % 4:
                raise ValueError(
                    "Expected action shape [D, F, A] with A divisible by 4, got "
                    f"{action.shape}"
                )
            pred_latents = ret.get("latent", ret.get("latents"))
            if pred_latents is None:
                raise KeyError("Policy response lacks `latent`/`latents`; cannot collect latent pairs.")

            action_per_frame = action.shape[2] // 4
            start_frame = 1 if first else 0
            key_frames, real_frames, executed, last_obs = [], [], 0, first_obs
            for frame_idx in range(start_frame, action.shape[1]):
                for action_idx in range(action.shape[2]):
                    raw_obs, _, done, _ = env.step(action[:, frame_idx, action_idx])
                    last_obs = extract_obs(raw_obs)
                    executed += 1
                    if (action_idx + 1) % action_per_frame == 0:
                        key_frames.append(last_obs)
                    if executed % real_interval == 0:
                        real_frames.append(last_obs)
                    if done or env.env.timestep >= max_steps:
                        break
                if done or env.env.timestep >= max_steps:
                    break
            # Preserve a short partial chunk: otherwise it produces no training item.
            if executed and executed % real_interval:
                real_frames.append(last_obs)

            chunks.append({
                "chunk_idx": infer_index,
                "pred_latents": pred_latents,
                "actions": action_chunk_to_steps(action),
                "raw_action": action,
                "real_frames": real_frames,
                "planned_frame_length": 1 + (action.shape[1] - start_frame) * 4,
                "pred_frame_start": 1,
                "source_policy_record": {
                    "infer_index": infer_index,
                    "timestep": int(env.env.timestep),
                    "prompt": prompt,
                    "task_suite_name": "libero",
                    "task_id": task_id,
                    "episode_idx": episode_idx,
                    # The VAE receives these equal-size images in this order and
                    # concatenates them horizontally.  Persist this so viewers
                    # do not need to assume RoboTwin's three-camera T layout.
                    "camera_keys": list(LIBERO_CAMERA_KEYS),
                    "camera_count": len(LIBERO_CAMERA_KEYS),
                    "prediction_layout": "horizontal",
                },
            })
            infer_index += 1
            print(
                f"[collector] chunk={infer_index - 1} executed={executed} "
                f"env_step={env.env.timestep} done={done} real_frames={len(real_frames)}",
                flush=True,
            )
            first = False
            if not done and env.env.timestep < max_steps:
                print(
                    f"[collector] updating policy KV cache with {len(key_frames)} key frames",
                    flush=True,
                )
                model.infer({
                    "obs": key_frames,
                    "compute_kv_cache": True,
                    "imagine": False,
                    "state": action,
                })
                print("[collector] policy KV cache updated", flush=True)
    finally:
        env.close()
    return prompt, chunks, bool(done)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--libero-benchmark", default="libero_10",
                        choices=("libero_10", "libero_goal", "libero_spatial", "libero_object"))
    parser.add_argument("--task-range", type=int, nargs=2, default=None, metavar=("START", "END"))
    parser.add_argument(
        "--port",
        type=int,
        default=1105,
        help="Websocket policy-server port.",
    )
    parser.add_argument("--test-num", type=int, default=50)
    parser.add_argument(
        "--out-dir",
        default="/home/jiaxin/src/RoboTwin/results/stseed-10000/safe_rollouts_libero",
        help="Root directory for collected latent-pair rollouts (organized by benchmark and task).",
    )
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--real-observation-interval-actions", type=int, default=4)
    parser.add_argument("--latent-pair-dtype", choices=("float16", "float32", "keep"), default="float16")
    parser.add_argument("--latent-pair-pad-real-to-pred", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--latent-pair-vae-model-path", default=None)
    parser.add_argument("--latent-pair-vae-device", default="auto")
    args = parser.parse_args()
    if args.real_observation_interval_actions < 1:
        parser.error("--real-observation-interval-actions must be at least 1")

    # Reuse the proven streamer/exporter that eval_policy_collect_safe uses.
    # The LIBERO VAE config has the two LIBERO observation keys above.
    original_cwd = os.getcwd()
    from evaluation.robotwin.eval_policy_rollout_safe import RobotwinVaeEncoder, save_latent_pair_episode
    # The RoboTwin module changes cwd at import time for its own CLI. Restore
    # LIBERO's cwd because this process is running a LIBERO environment.
    os.chdir(original_cwd)
    vae_load_start = time.monotonic()
    print(
        "[collector] Loading LIBERO VAE for latent-pair export; "
        f"device={args.latent_pair_vae_device}. This loads about 2.7 GB of weights.",
        flush=True,
    )
    encoder = RobotwinVaeEncoder(
        config_name="libero",
        model_path=args.latent_pair_vae_model_path,
        device=args.latent_pair_vae_device,
    )
    print(
        f"[collector] VAE ready in {time.monotonic() - vae_load_start:.1f}s; "
        "connecting to the policy server.",
        flush=True,
    )
    model = WebsocketClientPolicy(port=args.port)
    suite = benchmark.get_benchmark_dict()[args.libero_benchmark]()
    start, end = args.task_range or (0, suite.get_num_tasks())
    if not (0 <= start <= end <= suite.get_num_tasks()):
        parser.error(f"--task-range must be within [0, {suite.get_num_tasks()}]")

    for task_id in tqdm(range(start, end), desc="LIBERO tasks"):
        success_count = 0
        task_name = f"{args.libero_benchmark}_task_{task_id:02d}"
        for episode_idx in tqdm(range(args.test_num), desc=f"task {task_id}", leave=False):
            prompt, chunks, success = collect_episode(
                model, args.libero_benchmark, task_id, episode_idx,
                args.max_steps, args.real_observation_interval_actions,
            )
            success_count += success
            trajectory_frames = [
                frame for chunk in chunks for frame in (chunk.get("real_frames") or [])
            ]
            video_path = (
                Path(args.out_dir)
                / "visualization"
                / args.libero_benchmark
                / task_name
                / f"episode{episode_idx:06d}--succ{int(bool(success))}.mp4"
            )
            save_trajectory_video(trajectory_frames, video_path)
            save_latent_pair_episode(
                output_task_dir=Path(args.out_dir) / args.libero_benchmark / task_name,
                encoder=encoder,
                chunks=chunks,
                task_name=task_name,
                task_id=task_id,
                prompt=prompt,
                episode_idx=episode_idx,
                seed=episode_idx,
                success=success,
                dtype=args.latent_pair_dtype,
                pad_real_to_pred=args.latent_pair_pad_real_to_pred,
            )
            metrics_path = Path(args.out_dir) / args.libero_benchmark / task_name / "metrics.json"
            metrics_path.write_text(json.dumps({
                "succ_num": success_count,
                "total_num": episode_idx + 1,
                "succ_rate": success_count / (episode_idx + 1),
            }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
