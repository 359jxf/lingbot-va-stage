import sys
import os
import subprocess
import copy
import pickle
import time
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import cv2
from pathlib import Path

robowin_root = Path("/home/jiaxin/src/RoboTwin")
if str(robowin_root) not in sys.path:
    sys.path.insert(0, str(robowin_root))


import os
os.chdir(robowin_root)

from envs import CONFIGS_PATH
from envs.utils.create_actor import UnStableError

import numpy as np
from pathlib import Path
from collections import deque
import traceback

import yaml
from datetime import datetime
import importlib
import argparse
import pdb
from evaluation.robotwin.geometry import euler2quat
import numpy as np

from description.utils.generate_episode_instructions import *
import traceback

import imageio
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R
import json
from pathlib import Path

from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy
from evaluation.robotwin.test_render import Sapien_TEST

def write_json(data: dict, fpath: Path) -> None:
    """Write data to a JSON file.

    Creates parent directories if they don't exist.

    Args:
        data (dict): The dictionary to write.
        fpath (Path): The path to the output JSON file.
    """
    def json_safe(value):
        """Convert websocket/cache diagnostics to standard JSON values."""
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        # Avoid importing torch in the client just for output formatting.
        if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "tolist"):
            return value.detach().cpu().tolist()
        if isinstance(value, dict):
            return {str(key): json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_safe(item) for item in value]
        if isinstance(value, Path):
            return str(value)
        return value

    fpath.parent.mkdir(exist_ok=True, parents=True)
    with open(fpath, "w") as f:
        json.dump(json_safe(data), f, indent=4, ensure_ascii=False)

def add_title_bar(img, text, font_scale=0.8, thickness=2):
    """Add a black title bar with text above the image"""
    h, w, _ = img.shape
    bar_height = 40
    
    # Create black background bar
    title_bar = np.zeros((bar_height, w, 3), dtype=np.uint8)
    
    # Calculate text position to center it
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    text_x = (w - text_w) // 2
    text_y = (bar_height + text_h) // 2 - 5
    
    cv2.putText(title_bar, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 
                font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    
    return np.vstack([title_bar, img])

def quaternion_to_euler(quat):
    """
    Convert quaternion to Euler angles (roll, pitch, yaw)
    quat: [rx, ry, rz, rw] format
    Return: [roll, pitch, yaw] (radians)
    """
    # scipy uses [x, y, z, w] format
    rotation = R.from_quat(quat)
    euler = rotation.as_euler('xyz', degrees=False)  # returns [roll, pitch, yaw]
    return euler

def visualize_action_step(action_history, step_idx, window=50):
    """
    Plot dual-arm action curves:
    Subplot 1: Left arm XYZ Position + Gripper
    Subplot 2: Left arm Euler angles (Roll, Pitch, Yaw) - converted from quaternion
    Subplot 3: Right arm XYZ Position + Gripper
    Subplot 4: Right arm Euler angles (Roll, Pitch, Yaw) - converted from quaternion
    
    Input data format: [left_x, left_y, left_z, left_rx, left_ry, left_rz, left_rw, left_gripper,
                   right_x, right_y, right_z, right_rx, right_ry, right_rz, right_rw, right_gripper]
    Total 16 dimensions
    """
    # Create four subplots, sharing the X-axis
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 8), dpi=100, sharex=True)
    
    # 1. Determine slice range
    start = max(0, step_idx - window)
    end = step_idx + 1
    
    # 2. Get data subset
    history_subset = np.array(action_history)[start:end]
    
    # 3. Generate X-axis based on actual data length
    actual_len = len(history_subset)
    x_axis = range(start, start + actual_len)
    
    if actual_len > 0 and history_subset.shape[1] >= 16:
        # Convert quaternions to Euler angles
        left_euler = []
        right_euler = []
        
        for action in history_subset:
            # Left arm quaternion to Euler angles
            left_quat = action[3:7]  # [rx, ry, rz, rw]
            left_rpy = quaternion_to_euler(left_quat)
            left_euler.append(left_rpy)
            
            # Right arm quaternion to Euler angles
            right_quat = action[11:15]  # [rx, ry, rz, rw]
            right_rpy = quaternion_to_euler(right_quat)
            right_euler.append(right_rpy)
        
        left_euler = np.array(left_euler)
        right_euler = np.array(right_euler)
        
        # --- Left Arm ---
        # Subplot 1: Left Arm Translation (XYZ) + Gripper
        ax1.plot(x_axis, history_subset[:, 0], label='left_x', color='r', linewidth=1.5)
        ax1.plot(x_axis, history_subset[:, 1], label='left_y', color='g', linewidth=1.5)
        ax1.plot(x_axis, history_subset[:, 2], label='left_z', color='b', linewidth=1.5)
        ax1.plot(x_axis, history_subset[:, 7], label='left_grip', color='orange', 
                 linestyle=':', linewidth=2, alpha=0.8)
        ax1.set_ylabel('Position (m)')
        ax1.legend(loc='upper right', fontsize='x-small', ncol=4)
        ax1.grid(True, alpha=0.3)
        ax1.set_title(f"Step {step_idx}: Left Arm Position & Gripper")

        # Subplot 2: Left Arm Euler Angles (Roll, Pitch, Yaw)
        ax2.plot(x_axis, left_euler[:, 0], label='left_roll', color='c', linewidth=1.5)
        ax2.plot(x_axis, left_euler[:, 1], label='left_pitch', color='m', linewidth=1.5)
        ax2.plot(x_axis, left_euler[:, 2], label='left_yaw', color='y', linewidth=1.5)
        ax2.set_ylabel('Rotation (rad)')
        ax2.legend(loc='upper right', fontsize='x-small', ncol=3)
        ax2.grid(True, alpha=0.3)
        ax2.set_title("Left Arm Rotation (RPY from Quaternion)")

        # --- Right Arm ---
        # Subplot 3: Right Arm Translation (XYZ) + Gripper
        ax3.plot(x_axis, history_subset[:, 8], label='right_x', color='r', linewidth=1.5, linestyle='--')
        ax3.plot(x_axis, history_subset[:, 9], label='right_y', color='g', linewidth=1.5, linestyle='--')
        ax3.plot(x_axis, history_subset[:, 10], label='right_z', color='b', linewidth=1.5, linestyle='--')
        ax3.plot(x_axis, history_subset[:, 15], label='right_grip', color='orange', 
                 linestyle=':', linewidth=2, alpha=0.8)
        ax3.set_ylabel('Position (m)')
        ax3.legend(loc='upper right', fontsize='x-small', ncol=4)
        ax3.grid(True, alpha=0.3)
        ax3.set_title("Right Arm Position & Gripper")

        # Subplot 4: Right Arm Euler Angles (Roll, Pitch, Yaw)
        ax4.plot(x_axis, right_euler[:, 0], label='right_roll', color='c', linewidth=1.5, linestyle='--')
        ax4.plot(x_axis, right_euler[:, 1], label='right_pitch', color='m', linewidth=1.5, linestyle='--')
        ax4.plot(x_axis, right_euler[:, 2], label='right_yaw', color='y', linewidth=1.5, linestyle='--')
        ax4.set_ylabel('Rotation (rad)')
        ax4.legend(loc='upper right', fontsize='x-small', ncol=3)
        ax4.grid(True, alpha=0.3)
        ax4.set_title("Right Arm Rotation (RPY from Quaternion)")

    # Set X-axis display range to maintain sliding window effect
    ax1.set_xlim(max(0, step_idx - window), max(window, step_idx))
    ax3.set_xlabel('Step')
    ax4.set_xlabel('Step')
    
    plt.tight_layout()
    canvas = FigureCanvas(fig)
    canvas.draw()
    img = np.asarray(canvas.buffer_rgba())
    img = img[:, :, :3]
    
    # Convert to uint8
    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8)
        
    plt.close(fig)
    return img


def save_comparison_video(real_obs_list, imagined_video, action_history, save_path, fps=15):
    if not real_obs_list:
        return

    n_real = len(real_obs_list)
    if imagined_video is not None:
        imagined_video = np.concatenate(imagined_video, 0)
        n_imagined = len(imagined_video) 
    else:
        n_imagined = 0
    n_frames = n_real # Based on real observation frames
    
    print(f"Saving video: Real {n_real} frames, Imagined {n_imagined} frames...")

    final_frames = []

    for i in range(n_frames):
        obs = real_obs_list[i]
        cam_high = obs["observation.images.cam_high"]
        cam_left = obs["observation.images.cam_left_wrist"]
        cam_right = obs["observation.images.cam_right_wrist"]

        base_h = cam_high.shape[0]
        
        def resize_h(img, h):
            if img.shape[0] != h:
                w = int(img.shape[1] * h / img.shape[0])
                img = cv2.resize(img, (w, h))
            img = np.ascontiguousarray(img)
            if img.dtype != np.uint8:
                img = (img * 255).astype(np.uint8)
            return img

        row_real = np.hstack([
            resize_h(cam_high, base_h), 
            resize_h(cam_left, base_h), 
            resize_h(cam_right, base_h)
        ])
        
        row_real = np.ascontiguousarray(row_real)

        row_real = add_title_bar(row_real, "Real Observation (High / Left / Right)")

        target_width = row_real.shape[1]

        if imagined_video is not None and i < n_imagined:
            img_frame = imagined_video[i]
            if img_frame.dtype != np.uint8 and img_frame.max() <= 1.0001:
                img_frame = (img_frame * 255).astype(np.uint8)
            elif img_frame.dtype != np.uint8:
                img_frame = img_frame.astype(np.uint8)

            h = int(img_frame.shape[0] * target_width / img_frame.shape[1])
            row_imagined = cv2.resize(img_frame, (target_width, h))
        else:
            row_imagined = np.zeros((300, target_width, 3), dtype=np.uint8)
            cv2.putText(row_imagined, "Coming soon", (target_width//2 - 100, 150), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)

        row_imagined = np.ascontiguousarray(row_imagined)
        row_imagined = add_title_bar(row_imagined, "Imagined Video Stream")
        full_frame = np.vstack([row_real, row_imagined])
        full_frame = np.ascontiguousarray(full_frame)
        final_frames.append(full_frame)

    imageio.mimsave(save_path, final_frames, fps=fps)
    print(f"Combined video saved to: {save_path}")


def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except:
        raise SystemExit("No Task")
    return env_instance


def eval_function_decorator(policy_name, model_name):
    try:
        policy_model = importlib.import_module(policy_name)
        return getattr(policy_model, model_name)
    except ImportError as e:
        raise e

def get_camera_config(camera_type):
    camera_config_path = os.path.join(robowin_root, "task_config/_camera_config.yml")

    assert os.path.isfile(camera_config_path), "task config file is missing"

    with open(camera_config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    assert camera_type in args, f"camera {camera_type} is not defined"
    return args[camera_type]


def get_embodiment_config(robot_file):
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    return embodiment_args


def main(usr_args):
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    task_name = usr_args["task_name"]
    task_config = usr_args["task_config"]
    ckpt_setting = usr_args["ckpt_setting"]
    save_root = usr_args["save_root"]
    policy_name = usr_args["policy_name"]
    video_guidance_scale = usr_args["video_guidance_scale"]
    action_guidance_scale = usr_args["action_guidance_scale"]
    instruction_type = 'seen'
    save_dir = None
    video_save_dir = None
    video_size = None

    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args['task_name'] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = ckpt_setting
    args["save_root"] = save_root

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise "No embodiment files"
        return robot_file

    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        _camera_config = yaml.load(f.read(), Loader=yaml.FullLoader)

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = _camera_config[head_camera_type]["h"]
    args["head_camera_w"] = _camera_config[head_camera_type]["w"]

    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise "embodiment items should be 1 or 3"

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    if len(embodiment_type) == 1:
        embodiment_name = str(embodiment_type[0])
    else:
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])

    save_dir = Path(f"eval_result/{task_name}/{policy_name}/{task_config}/{ckpt_setting}/{current_time}")
    # save_dir.mkdir(parents=True, exist_ok=True)

    if args["eval_video_log"]:
        video_save_dir = save_dir
        camera_config = get_camera_config(args["camera"]["head_camera_type"])
        video_size = str(camera_config["w"]) + "x" + str(camera_config["h"])
        # 不存视频
        # video_save_dir.mkdir(parents=True, exist_ok=True)
        # args["eval_video_save_dir"] = video_save_dir
        args["eval_video_save_dir"] = None

    print("============= Config =============\n")
    print("\033[95mMessy Table:\033[0m " + str(args["domain_randomization"]["cluttered_table"]))
    print("\033[95mRandom Background:\033[0m " + str(args["domain_randomization"]["random_background"]))
    if args["domain_randomization"]["random_background"]:
        print(" - Clean Background Rate: " + str(args["domain_randomization"]["clean_background_rate"]))
    print("\033[95mRandom Light:\033[0m " + str(args["domain_randomization"]["random_light"]))
    if args["domain_randomization"]["random_light"]:
        print(" - Crazy Random Light Rate: " + str(args["domain_randomization"]["crazy_random_light_rate"]))
    print("\033[95mRandom Table Height:\033[0m " + str(args["domain_randomization"]["random_table_height"]))
    print("\033[95mRandom Head Camera Distance:\033[0m " + str(args["domain_randomization"]["random_head_camera_dis"]))

    print("\033[94mHead Camera Config:\033[0m " + str(args["camera"]["head_camera_type"]) + f", " +
          str(args["camera"]["collect_head_camera"]))
    print("\033[94mWrist Camera Config:\033[0m " + str(args["camera"]["wrist_camera_type"]) + f", " +
          str(args["camera"]["collect_wrist_camera"]))
    print("\033[94mEmbodiment Config:\033[0m " + embodiment_name)
    print("\n==================================")

    TASK_ENV = class_decorator(args["task_name"])
    args["policy_name"] = policy_name
    usr_args["left_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][0])
    usr_args["right_arm_dim"] = len(args["right_embodiment_config"]["arm_joints_name"][1])

    seed = usr_args["seed"]

    st_seed = 10000 * (1 + seed)
    suc_nums = []
    test_num = usr_args["test_num"]

    
    model = WebsocketClientPolicy(port=usr_args['port'])

    if usr_args.get("legacy_rollout", False):
        st_seed, suc_num = eval_policy(task_name,
                                       TASK_ENV,
                                       args,
                                       model,
                                       st_seed,
                                       test_num=test_num,
                                       video_size=video_size,
                                       instruction_type=instruction_type,
                                       save_visualization=True,
                                       video_guidance_scale=video_guidance_scale,
                                       action_guidance_scale=action_guidance_scale)
        suc_nums.append(suc_num)
    else:
        anchor_chunks = int(usr_args.get("recovery_anchor_chunks", 2))
        if anchor_chunks < 1:
            raise ValueError("recovery_anchor_chunks must be >= 1")
        output_dir = Path(usr_args.get("recovery_output_dir") or args["save_root"]) / \
            f"recovery_cache_test/{task_name}/seed-{st_seed}/anchor-{anchor_chunks}"
        run_recovery_cache_test(
            task_name, TASK_ENV, args, model, st_seed, anchor_chunks, output_dir,
            instruction_type=instruction_type,
            video_guidance_scale=video_guidance_scale,
            action_guidance_scale=action_guidance_scale,
        )

    # file_path = os.path.join(save_dir, f"_result.txt")
    # with open(file_path, "w") as file:
    #     file.write(f"Timestamp: {current_time}\n\n")
    #     file.write(f"Instruction Type: {instruction_type}\n\n")
    #     file.write("\n".join(map(str, np.array(suc_nums) / test_num)))

    # print(f"Data has been saved to {file_path}")

def format_obs(observation, prompt):
    return {
                "observation.images.cam_high": observation["observation"]["head_camera"]["rgb"], # H,W,3
                "observation.images.cam_left_wrist": observation["observation"]["left_camera"]["rgb"],
                "observation.images.cam_right_wrist": observation["observation"]["right_camera"]["rgb"],
                "observation.state": observation["joint_action"]["vector"],
                "task": prompt,
            }

def add_eef_pose(new_pose, init_pose):
    new_pose_R = R.from_quat(new_pose[3:7][None])
    init_pose_R = R.from_quat(init_pose[3:7][None])
    out_rot = (init_pose_R * new_pose_R).as_quat().reshape(-1)
    out_trans = new_pose[:3] + init_pose[:3]
    return np.concatenate([out_trans, out_rot, new_pose[7:8]])

def add_init_pose(new_pose, init_pose):
    left_pose = add_eef_pose(new_pose[:8], init_pose[:8])
    right_pose = add_eef_pose(new_pose[8:], init_pose[8:])
    return np.concatenate([left_pose, right_pose])


def _array_bytes(value):
    """Count raw numpy payload bytes in a nested trusted-history object."""
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, dict):
        return sum(_array_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_array_bytes(v) for v in value)
    return 0


def _observation_payload_bytes(observation):
    """Separate image payload from proprioception in a formatted observation."""
    rgb_bytes = sum(
        _array_bytes(value) for key, value in observation.items()
        if key.startswith("observation.images.")
    )
    state_bytes = _array_bytes(observation.get("observation.state"))
    return rgb_bytes, state_bytes


def _trusted_history_payload_bytes(history):
    if history.get("version") == 3:
        rgb_bytes = sum(
            _array_bytes(observation)
            for chunk in history["vae_warmup_observation_chunks"]
            for observation in chunk
        )
        latent_bytes = sum(int(record["committed_latent"].nbytes) for record in history["chunks"])
        action_bytes = sum(int(record["action"].nbytes) for record in history["chunks"])
        return {
            "rgb_bytes": rgb_bytes,
            "robot_state_bytes": 0,
            "latent_bytes": latent_bytes,
            "action_bytes": action_bytes,
            "vae_cache_snapshot_bytes": 0,
        }
    if history.get("version") == 2:
        latent_bytes = sum(int(record["committed_latent"].nbytes) for record in history["chunks"])
        action_bytes = sum(int(record["action"].nbytes) for record in history["chunks"])
        vae_cache_bytes = _array_bytes(history["vae_cache_snapshot"])
        return {
            "rgb_bytes": 0,
            "robot_state_bytes": 0,
            "latent_bytes": latent_bytes,
            "action_bytes": action_bytes,
            "vae_cache_snapshot_bytes": vae_cache_bytes,
        }
    rgb_bytes, state_bytes = _observation_payload_bytes(history["initial_obs"])
    for record in history["chunks"]:
        for observation in record["key_frames"]:
            rgb, state = _observation_payload_bytes(observation)
            rgb_bytes += rgb
            state_bytes += state
    action_bytes = sum(int(record["action"].nbytes) for record in history["chunks"])
    return {
        "rgb_bytes": rgb_bytes,
        "robot_state_bytes": state_bytes,
        "latent_bytes": 0,
        "action_bytes": action_bytes,
        "vae_cache_snapshot_bytes": 0,
    }


def _visual_only_observation(observation):
    """Keep lossless RGB arrays needed by Wan VAE, without state/task fields."""
    return {
        key: np.asarray(value).copy()
        for key, value in observation.items()
        if key.startswith("observation.images.")
    }


def _difference_summary(a, b):
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    if a.shape != b.shape:
        return {"same_shape": False, "original_shape": list(a.shape), "rebuilt_shape": list(b.shape)}
    diff = np.abs(a - b)
    return {
        "same_shape": True,
        "exact_equal": bool(np.array_equal(a, b)),
        "mean_abs": float(diff.mean()),
        "max_abs": float(diff.max()),
        "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
    }


def _nested_exact_equal(a, b):
    """Strict equality for websocket diagnostics containing numpy values."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))
        except (TypeError, ValueError):
            return False
    if isinstance(a, np.generic):
        a = a.item()
    if isinstance(b, np.generic):
        b = b.item()
    if isinstance(a, dict) or isinstance(b, dict):
        if not isinstance(a, dict) or not isinstance(b, dict) or a.keys() != b.keys():
            return False
        return all(_nested_exact_equal(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)) or len(a) != len(b):
            return False
        return all(_nested_exact_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _validated_cache_summary(response):
    """Validate the recovery debug protocol and remove transport metadata."""
    required = {"frame_st_id", "cache_name", "vae", "transformer"}
    if not isinstance(response, dict) or not required.issubset(response):
        keys = sorted(response.keys()) if isinstance(response, dict) else type(response).__name__
        raise RuntimeError(
            "Policy server does not support the recovery debug_cache_summary RPC. "
            f"Expected keys {sorted(required)}, got {keys}. Restart the policy server "
            "from the updated /home/jiaxin/src/lingbot-va/wan_va/wan_va_server.py."
        )
    # The websocket wrapper may append request-duration diagnostics. They are
    # not part of policy state and must not enter exact cache equality.
    return {key: value for key, value in response.items() if key != "server_timing"}


def _validated_rng_state(response):
    if not isinstance(response, dict) or "cpu" not in response or "cuda" not in response:
        keys = sorted(response.keys()) if isinstance(response, dict) else type(response).__name__
        raise RuntimeError(
            "Policy server does not support the recovery debug_rng_state RPC. "
            f"Expected cpu/cuda RNG state, got {keys}. Restart the updated policy server."
        )
    return {"cpu": response["cpu"], "cuda": response["cuda"]}


def _validated_committed_latent(response):
    if not isinstance(response, dict) or "committed_latent" not in response:
        keys = sorted(response.keys()) if isinstance(response, dict) else type(response).__name__
        raise RuntimeError(
            "Policy server does not support return_committed_latent. "
            f"Got {keys}; restart the updated policy server."
        )
    return np.asarray(response["committed_latent"], dtype=np.float32)


def _validated_vae_snapshot(response):
    if not isinstance(response, dict) or not isinstance(response.get("wrappers"), dict):
        keys = sorted(response.keys()) if isinstance(response, dict) else type(response).__name__
        raise RuntimeError(
            "Policy server does not support export_vae_cache. "
            f"Got {keys}; restart the updated policy server."
        )
    return {"wrappers": response["wrappers"]}


def _validated_ack(response, rpc_name):
    if not isinstance(response, dict) or any(
            key not in {"server_timing"} for key in response):
        keys = sorted(response.keys()) if isinstance(response, dict) else type(response).__name__
        raise RuntimeError(
            f"Policy server did not acknowledge {rpc_name}; got {keys}. "
            "Restart the updated policy server."
        )


def _apply_robotwin_action(task_env, action_step, init_eef_pose):
    ee_action = action_step
    if action_step.shape[0] == 14:
        ee_action = np.concatenate([
            action_step[:3], euler2quat(action_step[3], action_step[4], action_step[5]),
            action_step[6:10], euler2quat(action_step[10], action_step[11], action_step[12]),
            action_step[13:14],
        ])
    elif action_step.shape[0] == 16:
        ee_action = add_init_pose(action_step, init_eef_pose)
        ee_action = np.concatenate([
            ee_action[:3], ee_action[3:7] / np.linalg.norm(ee_action[3:7]), ee_action[7:11],
            ee_action[11:15] / np.linalg.norm(ee_action[11:15]), ee_action[15:16],
        ])
    else:
        raise NotImplementedError(f"Unsupported action dim: {action_step.shape[0]}")
    task_env.take_action(ee_action, action_type='ee')


def run_recovery_cache_test(task_name, task_env, args, model, st_seed,
                            anchor_chunks, output_dir, instruction_type='seen',
                            video_guidance_scale=5.0, action_guidance_scale=5.0):
    """Validate reset + trusted-history replay at one policy anchor.

    This intentionally does not alter simulator state after the anchor.  It is
    a cache-consistency test: both branches see exactly the same physical
    trajectory prefix, then the policy alone is reset and rebuilt from the
    stored observations/actions.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Keep this experiment in the same scene distribution as normal rollout.
    args["eval_mode"] = True

    task_env.setup_demo(now_ep_num=0, seed=st_seed, is_test=True, **args)
    try:
        episode_info = task_env.play_once()
        expert_valid = bool(task_env.plan_success and task_env.check_success())
    finally:
        task_env.close_env()
    if not expert_valid:
        raise RuntimeError(f"Seed {st_seed} has no valid expert demonstration; choose another --seed.")

    task_env.setup_demo(now_ep_num=0, seed=st_seed, is_test=True, **args)
    episode_info_list = [episode_info["info"]]
    descriptions = generate_episode_descriptions(task_name, episode_info_list, 1)
    prompt = descriptions[0][instruction_type][0]
    task_env.set_instruction(instruction=prompt)

    try:
        model.infer({"reset": True, "prompt": prompt})
        initial_obs_raw = task_env.get_obs()
        init_eef_pose = np.asarray(
            initial_obs_raw['endpose']['left_endpose'] + [initial_obs_raw['endpose']['left_gripper']] +
            initial_obs_raw['endpose']['right_endpose'] + [initial_obs_raw['endpose']['right_gripper']],
            dtype=np.float64,
        )
        initial_obs = format_obs(initial_obs_raw, prompt)
        # Required: this call creates server.init_latent used by the first
        # compute_kv_cache request.
        first_ret = model.infer({
            "obs": initial_obs, "prompt": prompt,
            "video_guidance_scale": video_guidance_scale,
            "action_guidance_scale": action_guidance_scale,
        })

        trusted_history = {
            "version": 3,
            "prompt": prompt,
            "chunks": [],
            "vae_warmup_observation_chunks": [[_visual_only_observation(initial_obs)]],
            "anchor_definition": "after compute_kv_cache for the final stored executed chunk",
            "rebuild_mode": "rgb_vae_warmup_plus_latent_action_kv_replay",
        }
        ret, first = first_ret, True
        latest_observation = initial_obs
        for chunk_idx in range(anchor_chunks):
            action = np.asarray(ret["action"]).copy()
            key_frames = []
            assert action.shape[2] % 4 == 0, action.shape
            action_per_observation = action.shape[2] // 4
            start_idx = 1 if first else 0
            planned_actions = (action.shape[1] - start_idx) * action.shape[2]
            if task_env.take_action_cnt + planned_actions > task_env.step_lim:
                raise RuntimeError(
                    f"Anchor {anchor_chunks} needs {planned_actions} more actions at chunk {chunk_idx}, "
                    f"but only {task_env.step_lim - task_env.take_action_cnt} remain before step_lim."
                )
            for frame_idx in range(start_idx, action.shape[1]):
                for action_idx in range(action.shape[2]):
                    if task_env.eval_success:
                        raise RuntimeError(
                            f"Task succeeded before requested anchor at chunk {chunk_idx}; "
                            "the anchor is not a valid full policy chunk."
                        )
                    _apply_robotwin_action(task_env, action[:, frame_idx, action_idx], init_eef_pose)
                    if (action_idx + 1) % action_per_observation == 0:
                        key_frames.append(format_obs(task_env.get_obs(), prompt))
            if not key_frames:
                raise RuntimeError("No real observations collected for a policy chunk.")
            commit_response = model.infer({
                "obs": key_frames,
                "compute_kv_cache": True,
                "return_committed_latent": True,
                "imagine": False,
                "state": action,
            })
            committed_latent = _validated_committed_latent(commit_response)
            trusted_history["chunks"].append({
                "chunk_idx": chunk_idx,
                "committed_latent": committed_latent,
                "action": action,
            })
            trusted_history["vae_warmup_observation_chunks"].append([
                _visual_only_observation(observation) for observation in key_frames
            ])
            latest_observation = key_frames[-1]
            first = False
            if chunk_idx + 1 < anchor_chunks:
                # At frame_st_id>0 the server uses cache history; the supplied
                # observation is ignored by _infer but kept identical to normal rollout.
                ret = model.infer({
                    "obs": key_frames[-1], "prompt": prompt,
                    "video_guidance_scale": video_guidance_scale,
                    "action_guidance_scale": action_guidance_scale,
                })

        original_summary = _validated_cache_summary(
            model.infer({"debug_cache_summary": True})
        )
        # Persist the useful artefacts before reset/replay.  A failed replay
        # must not discard the expensive physical rollout prefix.
        history_path = output_dir / "trusted_history.pkl"
        with history_path.open("wb") as f:
            pickle.dump(trusted_history, f, protocol=pickle.HIGHEST_PROTOCOL)
        write_json(original_summary, output_dir / "original_cache_summary.json")
        raw_history_bytes = _array_bytes(trusted_history)
        payload_bytes = _trusted_history_payload_bytes(trusted_history)

        probe_rng = _validated_rng_state(model.infer({"debug_rng_state": True}))
        probe_input = latest_observation
        original_probe = model.infer({
            "obs": probe_input, "prompt": prompt,
            "video_guidance_scale": video_guidance_scale,
            "action_guidance_scale": action_guidance_scale,
        })

        replay_start = time.perf_counter()
        model.infer({"reset": True, "prompt": prompt})
        for observation_chunk in trusted_history["vae_warmup_observation_chunks"]:
            _validated_ack(
                model.infer({"warmup_vae_cache": True, "obs": observation_chunk}),
                "warmup_vae_cache",
            )
        for record in trusted_history["chunks"]:
            _validated_ack(
                model.infer({
                    "compute_kv_cache_from_latent": True,
                    "committed_latent": record["committed_latent"],
                    "state": record["action"],
                }),
                "compute_kv_cache_from_latent",
            )
        replay_seconds = time.perf_counter() - replay_start
        rebuilt_summary = _validated_cache_summary(
            model.infer({"debug_cache_summary": True})
        )
        model.infer({"debug_set_rng_state": probe_rng})
        rebuilt_probe = model.infer({
            "obs": probe_input, "prompt": prompt,
            "video_guidance_scale": video_guidance_scale,
            "action_guidance_scale": action_guidance_scale,
        })

        metrics = {
            "rebuild_mode": "rgb_vae_warmup_plus_latent_action_kv_replay",
            "seed": int(st_seed),
            "prompt": prompt,
            "anchor_chunks": int(anchor_chunks),
            "anchor_latent_frames": int(sum(r["committed_latent"].shape[2] for r in trusted_history["chunks"])),
            "anchor_executed_actions": int(sum(r["action"].shape[1] * r["action"].shape[2] for r in trusted_history["chunks"]) - trusted_history["chunks"][0]["action"].shape[2]),
            "replay_seconds": replay_seconds,
            "trusted_history": {
                "path": str(history_path),
                "pickle_bytes": history_path.stat().st_size,
                "raw_array_bytes": raw_history_bytes,
                **payload_bytes,
            },
            "original_cache": original_summary,
            "rebuilt_cache": rebuilt_summary,
            "cache_exact_match": _nested_exact_equal(original_summary, rebuilt_summary),
            "probe": {
                "action": _difference_summary(original_probe["action"], rebuilt_probe["action"]),
                "latent": _difference_summary(original_probe["latent"], rebuilt_probe["latent"]),
            },
        }
        write_json(metrics, output_dir / "recovery_cache_report.json")
        print(json.dumps({
            "cache_exact_match": metrics["cache_exact_match"],
            "replay_seconds": round(replay_seconds, 3),
            "history_pickle_bytes": metrics["trusted_history"]["pickle_bytes"],
            "probe": metrics["probe"],
        }, indent=2))
        return metrics
    finally:
        task_env.close_env()

def eval_policy(task_name,
                TASK_ENV,
                args,
                model,
                st_seed,
                test_num=100,
                video_size=None,
                instruction_type=None,
                save_visualization=False,
                video_guidance_scale=5.0,
                action_guidance_scale=5.0):
    print(f"\033[34mTask Name: {args['task_name']}\033[0m")
    print(f"\033[34mPolicy Name: {args['policy_name']}\033[0m")

    expert_check = True
    TASK_ENV.suc = 0
    TASK_ENV.test_num = 0

    now_id = 0
    succ_seed = 0
    suc_test_seed_list = []


    now_seed = st_seed
    clear_cache_freq = args["clear_cache_freq"]

    args["eval_mode"] = True

    while succ_seed < test_num:
        render_freq = args["render_freq"]
        args["render_freq"] = 0

        if expert_check:
            try:
                TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                episode_info = TASK_ENV.play_once()
                TASK_ENV.close_env()
            except UnStableError as e:
                TASK_ENV.close_env()
                now_seed += 1
                args["render_freq"] = render_freq
                continue
            except Exception as e:
                TASK_ENV.close_env()
                now_seed += 1
                args["render_freq"] = render_freq
                print(f"error occurs ! {e}")
                traceback.print_exc()
                continue

        if (not expert_check) or (TASK_ENV.plan_success and TASK_ENV.check_success()):
            succ_seed += 1
            suc_test_seed_list.append(now_seed)
        else:
            now_seed += 1
            args["render_freq"] = render_freq
            continue

        args["render_freq"] = render_freq

        TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
        episode_info_list = [episode_info["info"]]
        results = generate_episode_descriptions(args["task_name"], episode_info_list, test_num)
        instruction = np.random.choice(results[0][instruction_type])
        TASK_ENV.set_instruction(instruction=instruction)  # set language instruction

        if TASK_ENV.eval_video_path is not None:
            ffmpeg = subprocess.Popen(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    video_size,
                    "-framerate",
                    "10",
                    "-i",
                    "-",
                    "-pix_fmt",
                    "yuv420p",
                    "-vcodec",
                    "libx264",
                    "-crf",
                    "23",
                    f"{TASK_ENV.eval_video_path}/episode{TASK_ENV.test_num}.mp4",
                ],
                stdin=subprocess.PIPE,
            )
            TASK_ENV._set_eval_video_ffmpeg(ffmpeg)

        succ = False

        prompt = TASK_ENV.get_instruction()
        ret = model.infer(dict(reset = True, prompt=prompt, save_visualization=save_visualization))
        
        first = True
        full_obs_list = []
        gen_video_list = []
        full_action_history = []

        initial_obs = TASK_ENV.get_obs() 
        inint_eef_pose = initial_obs['endpose']['left_endpose'] + \
        [initial_obs['endpose']['left_gripper']] + \
        initial_obs['endpose']['right_endpose'] + \
        [initial_obs['endpose']['right_gripper']]
        inint_eef_pose = np.array(inint_eef_pose, dtype=np.float64)
        initial_formatted_obs = format_obs(initial_obs, prompt)
        full_obs_list.append(initial_formatted_obs)
        first_obs = None
        while TASK_ENV.take_action_cnt<TASK_ENV.step_lim:
            if first:
                observation = TASK_ENV.get_obs()
                first_obs = format_obs(observation, prompt)

            ret = model.infer(dict(obs=first_obs, prompt=prompt, save_visualization=save_visualization, video_guidance_scale=video_guidance_scale, action_guidance_scale=action_guidance_scale)) #(TASK_ENV, model, observation)
            action = ret['action']
            if 'video' in ret:
                imagined_video = ret['video']
                gen_video_list.append(imagined_video)
            key_frame_list = []

            assert action.shape[2] % 4 == 0
            action_per_frame = action.shape[2] // 4

            start_idx = 1 if first else 0
            for i in range(start_idx, action.shape[1]):
                for j in range(action.shape[2]):
                    raw_action_step = action[:, i, j].flatten() 
                    full_action_history.append(raw_action_step)

                    ee_action = action[:, i, j]
                    if action.shape[0] == 14:
                        ee_action = np.concatenate([
                            ee_action[:3],
                            euler2quat(ee_action[3], ee_action[4], ee_action[5]),
                            ee_action[6:10],
                            euler2quat(ee_action[10], ee_action[11], ee_action[12]),
                            ee_action[13:14]
                        ])
                    elif action.shape[0] == 16:
                        ee_action =  add_init_pose(ee_action, inint_eef_pose)
                        ee_action = np.concatenate([
                            ee_action[:3],
                            ee_action[3:7] / np.linalg.norm(ee_action[3:7]),
                            ee_action[7:11],
                            ee_action[11:15] / np.linalg.norm(ee_action[11:15]),
                            ee_action[15:16]
                        ])
                    else:
                        raise NotImplementedError
                    TASK_ENV.take_action(ee_action, action_type='ee')
                   
                    if (j+1) % action_per_frame == 0:
                        obs = format_obs(TASK_ENV.get_obs(), prompt)
                        full_obs_list.append(obs)
                        key_frame_list.append(obs)
                    
            first = False

            model.infer(dict(obs = key_frame_list, compute_kv_cache=True, imagine=False, save_visualization=save_visualization, state=action))
  
            if TASK_ENV.eval_success:
                succ = True
                break
      

        vis_dir = Path(args['save_root']) / f'stseed-{st_seed}' / 'visualization' / task_name
        vis_dir.mkdir(parents=True, exist_ok=True)
        video_name = f"{TASK_ENV.test_num}_{prompt.replace(' ', '_')}_{succ}.mp4"
        out_img_file = vis_dir / video_name
        save_comparison_video(
            real_obs_list=full_obs_list,
            imagined_video=None, #gen_video_list,
            action_history=full_action_history,
            save_path=str(out_img_file),
            fps=15 # Suggest adjusting fps based on simulation step
        )
        if TASK_ENV.eval_video_path is not None:
            TASK_ENV._del_eval_video_ffmpeg()

        if succ:
            TASK_ENV.suc += 1
            print("\033[92mSuccess!\033[0m")
        else:
            print("\033[91mFail!\033[0m")

        now_id += 1
        TASK_ENV.close_env(clear_cache=((succ_seed + 1) % clear_cache_freq == 0))

        if TASK_ENV.render_freq:
            TASK_ENV.viewer.close()

        TASK_ENV.test_num += 1

        save_dir = Path(args['save_root']) / f'stseed-{st_seed}' / 'metrics' / task_name
        save_dir.mkdir(parents=True, exist_ok=True)
        out_json_file = save_dir / 'res.json'
        write_json({
          "succ_num": float(TASK_ENV.suc),
          "total_num": float(TASK_ENV.test_num),
          "succ_rate": float(TASK_ENV.suc / TASK_ENV.test_num),
        }, out_json_file)
        
        print(
            f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | \033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
            f"Success rate: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => \033[95m{round(TASK_ENV.suc/TASK_ENV.test_num*100, 1)}%\033[0m, current seed: \033[90m{now_seed}\033[0m\n"
        )
        now_seed += 1

    return now_seed, TASK_ENV.suc


def parse_args_and_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    parser.add_argument("--port", type=int, default=None, help='Override remote policy socket port from YAML.')
    parser.add_argument("--save_root", type=str, default=None, help='Override output root from YAML.')
    parser.add_argument("--video_guidance_scale", type=float, default=None)
    parser.add_argument("--action_guidance_scale", type=float, default=None)
    parser.add_argument("--test_num", type=int, default=1)
    parser.add_argument("--recovery-anchor-chunks", type=int, default=2,
                        help="Executed policy chunks to retain before rebuilding the policy cache (default: 2).")
    parser.add_argument("--recovery-output-dir", type=str, default="src/lingbot-va/evaluation/robotwin/recovery_anchor_test",
                        help="Directory for trusted_history.pkl and recovery_cache_report.json.")
    parser.add_argument("--legacy-rollout", action="store_true",
                        help="Run the old multi-episode rollout instead of the default single-anchor cache test.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Parse overrides
    def parse_override_pairs(pairs):
        override_dict = {}
        for i in range(0, len(pairs), 2):
            key = pairs[i].lstrip("--")
            value = pairs[i + 1]
            try:
                value = eval(value)
            except:
                pass
            override_dict[key] = value
        return override_dict

    if args.overrides:
        overrides = parse_override_pairs(args.overrides)
        config.update(overrides)

    # argparse options are intended to override the same YAML keys.  Keep
    # None distinct from a user-provided value so existing configs retain
    # their defaults when no command-line override is passed.
    for key in ("port", "save_root", "video_guidance_scale", "action_guidance_scale", "test_num"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if args.recovery_anchor_chunks is not None:
        config["recovery_anchor_chunks"] = args.recovery_anchor_chunks
    if args.recovery_output_dir is not None:
        config["recovery_output_dir"] = args.recovery_output_dir
    if args.legacy_rollout:
        config["legacy_rollout"] = True

    return config


if __name__ == "__main__":
    
    Sapien_TEST()
    usr_args = parse_args_and_config()
    main(usr_args)
