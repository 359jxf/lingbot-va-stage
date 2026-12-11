"""Evaluate a stage-conditioned LingBot-VA policy on RobotWin stacking."""

import argparse
import json
import logging
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from evaluation.robotwin.stack_stage import StackStageOracle
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy


TASK = "stack_blocks_two"
PROMPT = "Pick up red block and green block, set them at the center, then position green block above red block."
CAMERAS = {
    "observation.images.cam_high": "head_camera",
    "observation.images.cam_left_wrist": "left_camera",
    "observation.images.cam_right_wrist": "right_camera",
}
OBS_PER_LATENT = 4
ACTIONS_PER_LATENT = 16


def read_yaml(path):
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def robotwin_config(config_dir, task_config):
    config = read_yaml(Path("task_config") / f"{task_config}.yml")
    embodiments = config["embodiment"]
    catalog = read_yaml(config_dir / "_embodiment_config.yml")
    if len(embodiments) == 1:
        left = right = embodiments[0]
    elif len(embodiments) == 3:
        left, right, config["embodiment_dis"] = embodiments
    else:
        raise ValueError(f"Unexpected RobotWin embodiment configuration: {embodiments}")
    config["dual_arm_embodied"] = len(embodiments) == 1
    for arm, name in (("left", left), ("right", right)):
        folder = catalog[name]["file_path"]
        config[f"{arm}_robot_file"] = folder
        config[f"{arm}_embodiment_config"] = read_yaml(Path(folder) / "config.yml")
    camera = read_yaml(config_dir / "_camera_config.yml")[config["camera"]["head_camera_type"]]
    config.update(task_name=TASK, head_camera_h=camera["h"], head_camera_w=camera["w"],
                  eval_mode=True, render_freq=0, save_data=False, eval_video_save_dir=None)
    return config


def policy_obs(raw):
    return {key: raw["observation"][camera]["rgb"] for key, camera in CAMERAS.items()}


def to_absolute_action(relative, initial_ee):
    absolute = relative.copy()
    for start in (0, 8):
        absolute[start:start + 3] += initial_ee[start:start + 3]
        rot = slice(start + 3, start + 7)
        absolute[rot] = (Rotation.from_quat(initial_ee[rot])
                         * Rotation.from_quat(relative[rot])).as_quat()
    return absolute


def finished(env):
    return env.eval_success or env.take_action_cnt >= env.step_lim


def rollout(env, policy, seed, prompt, use_stage):
    oracle = StackStageOracle(env)
    initial_obs = env.get_obs()
    endpose = initial_obs["endpose"]
    initial_ee = np.concatenate([
        endpose["left_endpose"], [endpose["left_gripper"]],
        endpose["right_endpose"], [endpose["right_gripper"]],
    ])
    current = policy_obs(initial_obs)
    policy.infer({"reset": True, "prompt": prompt})
    stages = []
    first = True

    while not finished(env):
        stage = oracle.stage_id()
        condition = {"stage_id": stage} if use_stage else {}
        print(f"[stage][seed={seed}][chunk={len(stages)}] stage_id={stage}", flush=True)
        stages.append(stage)
        response = policy.infer({
            "obs": current, "prompt": prompt, "decode_latent": False, **condition,
        })
        action = np.asarray(response["action"], dtype=np.float32)
        if action.ndim != 3 or action.shape[0] != 16 or action.shape[2] != ACTIONS_PER_LATENT:
            raise ValueError(f"Expected RobotWin actions shaped [16, F, 16], got {action.shape}")
        # At reset the first latent cell corresponds to the initial observation.
        # The service prepends that observation itself on the first KV commit.
        executed = np.ascontiguousarray(action[:, 1 if first else 0:, :])
        if executed.shape[1] == 0:
            raise ValueError("Policy returned no robot actions")
        observations = []
        for frame in range(executed.shape[1]):
            for step in range(ACTIONS_PER_LATENT):
                env.take_action(to_absolute_action(executed[:, frame, step], initial_ee),
                                action_type="ee")
                oracle.observe_action()
                if finished(env):
                    break
                if (step + 1) % (ACTIONS_PER_LATENT // OBS_PER_LATENT) == 0:
                    current = policy_obs(env.get_obs())
                    observations.append(current)
            if finished(env):
                break

        if not finished(env):
            # Commit observations with the same stage as the executed chunk.
            # Recheck completion at the top of the next policy request.
            policy.infer({
                "compute_kv_cache": True, "obs": observations, "state": executed, **condition,
            })
            first = False

    return {
        "seed": seed, "success": bool(env.eval_success), "stage_ids": stages,
        "steps": env.take_action_cnt, "final_stage_id": oracle.stage_id(),
        "red_lifted": oracle.red_lifted, "red_placed": oracle.red_placed,
        "green_contact_before_red_placed": oracle.green_contact_before_red_placed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robowin-root", type=Path, default=Path("/home/jiaxin/src/RoboTwin"))
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=1107)
    parser.add_argument("--seed", type=int, default=10000, help="First RobotWin scene seed")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--stage", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-root", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    os.environ.setdefault("SAPIEN_RT_DENOISER", "none")
    robowin_root = args.robowin_root.resolve()
    save_root = args.save_root.resolve()
    sys.path.insert(0, str(robowin_root))
    os.chdir(robowin_root)
    from envs import CONFIGS_PATH
    from envs.stack_blocks_two import stack_blocks_two
    from envs.utils.create_actor import UnStableError

    config = robotwin_config(Path(CONFIGS_PATH), args.task_config)
    save_root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    policy = WebsocketClientPolicy(host=args.host, port=args.port, role="policy")

    results = []
    for seed in range(args.seed, args.seed + args.episodes * 5):
        env = stack_blocks_two()
        try:
            env.setup_demo(now_ep_num=len(results), seed=seed, is_test=True, **config)
            env.set_instruction(instruction=args.prompt)
            result = rollout(env, policy, seed, args.prompt, args.stage)
        except UnStableError:
            logging.warning("Skipping unstable RobotWin scene %d", seed)
            continue
        finally:
            env.close_env()

        results.append(result)
        (save_root / f"episode_{seed}.json").write_text(json.dumps(result, indent=2) + "\n")
        summary = {
            "episodes": len(results),
            "successes": sum(row["success"] for row in results),
            "red_lifted": sum(row["red_lifted"] for row in results),
            "red_placed": sum(row["red_placed"] for row in results),
            "early_green_contact": sum(row["green_contact_before_red_placed"] for row in results),
            "stage_enabled": args.stage,
        }
        (save_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({"seed": seed, "success": result["success"], **summary}), flush=True)
        if len(results) == args.episodes:
            return
    raise RuntimeError(f"Only {len(results)} stable episodes finished")


if __name__ == "__main__":
    main()
