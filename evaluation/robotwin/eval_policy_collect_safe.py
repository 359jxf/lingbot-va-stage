import sys
import os
import subprocess
import re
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
import pickle
from pathlib import Path

from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.online_rollout_utils import normalize_video_frames, split_tshape_video

def write_json(data: dict, fpath: Path) -> None:
    """Write data to a JSON file.

    Creates parent directories if they don't exist.

    Args:
        data (dict): The dictionary to write.
        fpath (Path): The path to the output JSON file.
    """
    fpath.parent.mkdir(exist_ok=True, parents=True)
    with open(fpath, "w") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def find_next_episode_idx(output_task_dir: Path) -> int:
    """Return the first episode index after the existing saved trajectories."""
    episode_dir = output_task_dir / "episodes"
    if not episode_dir.exists():
        return 0

    pattern = re.compile(r"^episode(\d+)--seed\d+--succ[01]\.pkl$")
    episode_indices = []
    for episode_path in episode_dir.iterdir():
        match = pattern.match(episode_path.name)
        if match:
            episode_indices.append(int(match.group(1)))
    return max(episode_indices, default=-1) + 1


HIDDEN_FEATURE_KEYS = (
    "hidden_states",
    "hidden_state",
    "hidden_feature",
    "hidden_features.hidden_states",
    "hidden_features.hidden_state",
    "hidden_features.hidden_feature",
    "hidden_features.action_model_input",
    "action_model_input",
    "action_input",
    "action_noisy_latents",
    "action_hidden_states",
    "hidden_features.video_model_last_layer_feature",
    "video_model_last_layer_feature",
    "video_last_layer_feature",
    "video_hidden_states",
    "latent_hidden_states",
    "latent_features",
)


def to_numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def get_nested(data, key):
    current = data
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def first_present(data, keys):
    for key in keys:
        value = get_nested(data, key) if "." in key else data.get(key)
        if value is not None:
            return key, to_numpy(value)
    return None, None


def extract_hidden_state(ret):
    key, hidden_state = first_present(ret, HIDDEN_FEATURE_KEYS)
    if hidden_state is None:
        return None, None
    return key, normalize_hidden_state(hidden_state)


def normalize_hidden_state(hidden_state):
    hidden_state = np.asarray(hidden_state)
    if hidden_state.ndim == 0:
        return hidden_state.reshape(1, 1)
    if hidden_state.ndim == 1:
        return hidden_state.reshape(1, -1)
    if hidden_state.ndim == 2:
        return hidden_state
    if hidden_state.ndim == 3:
        if hidden_state.shape[0] == 1:
            return hidden_state.reshape(-1, hidden_state.shape[-1])
        # Action chunks often arrive as [C, F, N]; SAFE wants [T, D].
        return np.moveaxis(hidden_state, 0, -1).reshape(-1, hidden_state.shape[0])
    if hidden_state.ndim == 5:
        # Action model input is [B, C, F, H, W]; channels are the feature dimension.
        hidden_state = np.moveaxis(hidden_state, 1, -1)
        return hidden_state.reshape(-1, hidden_state.shape[-1])
    return hidden_state.reshape(-1, hidden_state.shape[-1])


def action_chunk_to_steps(action):
    action = to_numpy(action)
    if action is None:
        return None
    if action.ndim == 3:
        return np.moveaxis(action, 0, -1).reshape(-1, action.shape[0])
    if action.ndim == 2:
        return action
    return action.reshape(-1, action.shape[-1])


def stack_hidden_states(records):
    values = [record["hidden_states"] for record in records if record.get("hidden_states") is not None]
    if not values:
        return None
    try:
        return np.stack(values, axis=0)
    except ValueError:
        return values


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
    imagined_frames = normalize_video_frames(imagined_video)
    n_imagined = len(imagined_frames)
    n_frames = n_real # Based on real observation frames
    
    print(f"Saving video: Real {n_real} frames, Imagined {n_imagined} frames...")

    final_frames = []
    target_width = None
    target_height = None

    def fit_to_canvas(img, width, height):
        """Resize without distortion and pad to an exact, video-stable size."""
        scale = min(width / img.shape[1], height / img.shape[0])
        resized_width = max(1, int(round(img.shape[1] * scale)))
        resized_height = max(1, int(round(img.shape[0] * scale)))
        resized = cv2.resize(img, (resized_width, resized_height))
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        x = (width - resized_width) // 2
        y = (height - resized_height) // 2
        canvas[y:y + resized_height, x:x + resized_width] = resized
        return canvas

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

        if target_width is None:
            target_width = row_real.shape[1]
            target_height = row_real.shape[0]
        elif row_real.shape[:2] != (target_height, target_width):
            row_real = cv2.resize(row_real, (target_width, target_height))

        row_real = add_title_bar(row_real, "Real Observation (High / Left / Right)")

        if i < n_imagined:
            img_frame = np.asarray(imagined_frames[i])
            if img_frame.dtype != np.uint8 and img_frame.max() <= 1.0001:
                img_frame = (img_frame * 255).astype(np.uint8)
            elif img_frame.dtype != np.uint8:
                img_frame = np.clip(img_frame, 0, 255).astype(np.uint8)

            if img_frame.ndim != 3:
                raise ValueError(f"Expected imagined frame in HWC layout, got {img_frame.shape}")
            pred_high, pred_left, pred_right = split_tshape_video(img_frame)
            row_imagined = np.hstack([
                resize_h(pred_high, target_height),
                resize_h(pred_left, target_height),
                resize_h(pred_right, target_height),
            ])
            row_imagined = fit_to_canvas(row_imagined, target_width, target_height)
        else:
            row_imagined = np.zeros((target_height, target_width, 3), dtype=np.uint8)
            cv2.putText(row_imagined, "Coming soon", (target_width//2 - 100, target_height//2),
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
    print("\033[94mFailure-only save mode:\033[0m " + str(usr_args.get("failureonly", False)))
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

    # Every collected episode is saved in the latent-pair format.
    exporter_path = Path(__file__).with_name("eval_policy_rollout_safe.py")
    spec = importlib.util.spec_from_file_location("lingbot_latent_pair_exporter", exporter_path)
    exporter_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter_module)
    latent_pair_encoder = exporter_module.RobotwinVaeEncoder(
        config_name=usr_args.get("latent_pair_vae_config_name") or "robotwin",
        model_path=usr_args.get("latent_pair_vae_model_path"),
        device=usr_args.get("latent_pair_vae_device") or "auto",
    )
    latent_pair_save_fn = exporter_module.save_latent_pair_episode
    latent_pair_task_name = usr_args.get("latent_pair_task_name") or task_name
    latent_pair_output_dir = (
        Path("/home/jiaxin/src/RoboTwin/results/stseed-10000/safe_rollouts_latent_pair")
        / latent_pair_task_name
    )
    start_episode_idx = find_next_episode_idx(latent_pair_output_dir)
    print(
        f"[resume] latent-pair output: {latent_pair_output_dir}; "
        f"starting from episode {start_episode_idx}"
    )

    st_seed, suc_num = eval_policy(task_name,
                                   TASK_ENV,
                                   args,
                                   model,
                                   st_seed,
                                   test_num=test_num,
                                   video_size=video_size,
                                   instruction_type=instruction_type,
                                   save_visualization=False,
                                   video_guidance_scale=video_guidance_scale,
                                   action_guidance_scale=action_guidance_scale,
                                   usr_args=usr_args,
                                   latent_pair_encoder=latent_pair_encoder,
                                   latent_pair_save_fn=latent_pair_save_fn,
                                   start_episode_idx=start_episode_idx)
    suc_nums.append(suc_num)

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
                action_guidance_scale=5.0,
                usr_args=None,
                latent_pair_encoder=None,
                latent_pair_save_fn=None,
                start_episode_idx=0):
    usr_args = usr_args or {}
    print(f"\033[34mTask Name: {args['task_name']}\033[0m")
    print(f"\033[34mPolicy Name: {args['policy_name']}\033[0m")

    expert_check = True
    TASK_ENV.suc = 0
    TASK_ENV.test_num = start_episode_idx

    now_id = start_episode_idx
    succ_seed = 0
    suc_test_seed_list = []


    now_seed = st_seed
    clear_cache_freq = args["clear_cache_freq"]
    global_policy_record_step = 0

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
        policy_action_chunks = []
        policy_latent_chunks = []
        latent_pair_chunks = []
        policy_records = []
        model_infer_times = 0

        initial_obs = TASK_ENV.get_obs() 
        inint_eef_pose = initial_obs['endpose']['left_endpose'] + \
        [initial_obs['endpose']['left_gripper']] + \
        initial_obs['endpose']['right_endpose'] + \
        [initial_obs['endpose']['right_gripper']]
        inint_eef_pose = np.array(inint_eef_pose, dtype=np.float64)
        initial_formatted_obs = format_obs(initial_obs, prompt)
        full_obs_list.append(initial_formatted_obs)
        first_obs = None
        step_lim = min(600, TASK_ENV.step_lim)
        while TASK_ENV.take_action_cnt<step_lim:
            # A chunk can exhaust the episode limit. Do not issue another
            # websocket inference request after the environment is finished.
            if TASK_ENV.take_action_cnt >= step_lim:
                break
            if first:
                observation = TASK_ENV.get_obs()
                first_obs = format_obs(observation, prompt)

            infer_request = dict(
                obs=first_obs,
                prompt=prompt,
                decode_latent=True,
                save_visualization=save_visualization,
                video_guidance_scale=video_guidance_scale,
                action_guidance_scale=action_guidance_scale,
                return_hidden_features=True,
                collect_hidden_features=True,
            )
            ret = model.infer(infer_request) #(TASK_ENV, model, observation)
            model_infer_times += 1
            hidden_key, hidden_state = extract_hidden_state(ret)
            action = ret['action']
            if hidden_state is None:
                raise KeyError(
                    "Policy server response does not contain a SAFE hidden feature. "
                    f"Expected one of {HIDDEN_FEATURE_KEYS}, got keys {list(ret.keys())}."
                )
            policy_record = {
                "global_step": global_policy_record_step,
                "infer_index": model_infer_times - 1,
                "timestep": TASK_ENV.take_action_cnt,
                "task": task_name,
                "task_id": 0,
                "episode_idx": TASK_ENV.test_num,
                "seed": now_seed,
                "prompt": prompt,
                "hidden_states": hidden_state,
                "hidden_feature_key": hidden_key,
                "actions": action_chunk_to_steps(action),
                "raw_action": to_numpy(action),
                "real_observation_interval_actions": int(
                    usr_args["real_observation_interval_actions"]
                ),
            }
            policy_records.append(policy_record)
            global_policy_record_step += 1
            policy_action_chunks.append(to_numpy(action))
            response_latent = ret.get("latent")
            if response_latent is None:
                response_latent = ret.get("latents")
            if response_latent is not None:
                policy_latent_chunks.append(to_numpy(response_latent))
            if ret.get("video") is not None:
                imagined_video = ret['video']
                gen_video_list.append(imagined_video)
            # Keep policy KV-cache inputs at their native fixed cadence. The
            # rollout dataset can independently retain real observations at a
            # different action-step interval for temporal-rate augmentation.
            policy_key_frame_list = []
            collected_real_frame_list = []

            assert action.shape[2] % 4 == 0
            action_per_frame = action.shape[2] // 4

            start_idx = 1 if first else 0
            planned_frame_length = 1 + (
                (action.shape[1] - start_idx) * (action.shape[2] // action_per_frame)
            )
            executed_actions_in_chunk = 0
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

                    executed_actions_in_chunk += 1
                    policy_observation = None
                    if (j+1) % action_per_frame == 0:
                        policy_observation = format_obs(TASK_ENV.get_obs(), prompt)
                        policy_key_frame_list.append(policy_observation)

                    if (
                        executed_actions_in_chunk
                        % int(usr_args["real_observation_interval_actions"])
                        == 0
                    ):
                        observation = (
                            policy_observation
                            if policy_observation is not None
                            else format_obs(TASK_ENV.get_obs(), prompt)
                        )
                        full_obs_list.append(observation)
                        collected_real_frame_list.append(observation)

            # Keep the terminal state of a partially sampled chunk. Without
            # this, an interval longer than the chunk would emit no real
            # frames and make the latent-pair exporter discard that chunk.
            if (
                executed_actions_in_chunk > 0
                and executed_actions_in_chunk
                % int(usr_args["real_observation_interval_actions"])
                != 0
            ):
                terminal_observation = (
                    policy_observation
                    if policy_observation is not None
                    else format_obs(TASK_ENV.get_obs(), prompt)
                )
                full_obs_list.append(terminal_observation)
                collected_real_frame_list.append(terminal_observation)

            latent_pair_chunks.append({
                    "chunk_idx": model_infer_times - 1,
                    "pred_latents": response_latent,
                    "actions": policy_record["actions"],
                    "raw_action": policy_record["raw_action"],
                    "real_frames": list(collected_real_frame_list),
                    "planned_frame_length": planned_frame_length,
                    "pred_frame_start": 1,
                    "source_policy_record": {
                        key: value for key, value in policy_record.items()
                        if key not in {"hidden_states", "pred_latents", "real_latents"}
                    },
                })
                    
            first = False

            if TASK_ENV.take_action_cnt >= step_lim:
                break
            model.infer(dict(obs = policy_key_frame_list, compute_kv_cache=True, imagine=False, save_visualization=save_visualization, state=action))
  
            if TASK_ENV.eval_success:
                succ = True
                break
      

        if TASK_ENV.eval_video_path is not None:
            TASK_ENV._del_eval_video_ffmpeg()

        if succ:
            TASK_ENV.suc += 1
            print("\033[92mSuccess!\033[0m")
        else:
            print("\033[91mFail!\033[0m")

        # ``args`` is the task-config YAML; CLI overrides live in usr_args.
        # Reading the former silently disabled --failureonly.
        failureonly_flag = bool(usr_args.get("failureonly", False))
        should_save_trajectory = not failureonly_flag or not succ

        if should_save_trajectory:
            latent_output_task_dir = (
                Path("/home/jiaxin/src/RoboTwin/results/stseed-10000/safe_rollouts_latent_pair")
                / "visualization" / (usr_args.get("latent_pair_task_name") or task_name)
            )
            safe_video_file = latent_output_task_dir / (
                f"episode{TASK_ENV.test_num:06d}--seed{now_seed}--succ{int(bool(succ))}.mp4"
            )
            safe_video_file.parent.mkdir(parents=True, exist_ok=True)
            save_comparison_video(
                real_obs_list=full_obs_list,
                imagined_video=gen_video_list if gen_video_list else None,
                action_history=full_action_history,
                save_path=str(safe_video_file),
                fps=15 # Suggest adjusting fps based on simulation step
            )

            stacked_hidden_states = stack_hidden_states(policy_records)
            env_record = {
                "task_suite_name": "robotwin",
                "task": task_name,
                "task_name": task_name,
                "task_id": 0,
                "task_description": prompt,
                "episode_idx": TASK_ENV.test_num,
                "episode_success": bool(succ),
                "success": bool(succ),
                "mp4_path": str(safe_video_file),
                "model_infer_times": model_infer_times,
                "replan_steps": int(args.get("replan_steps", 1)),
                "end_step": int(TASK_ENV.take_action_cnt),
                "step_lim": int(step_lim),
                "seed": now_seed,
                "start_seed": st_seed,
                "video_guidance_scale": float(video_guidance_scale),
                "action_guidance_scale": float(action_guidance_scale),
                "real_observation_interval_actions": int(
                    usr_args["real_observation_interval_actions"]
                ),
            }
            rollout_sample = {
                "task": task_name,
                "task_name": task_name,
                "task_suite_name": "robotwin",
                "task_id": 0,
                "task_config": args["task_config"],
                "ckpt_setting": args["ckpt_setting"],
                "policy_name": args["policy_name"],
                "task_description": prompt,
                "prompt": prompt,
                "seed": now_seed,
                "start_seed": st_seed,
                "episode_idx": TASK_ENV.test_num,
                "episode_success": bool(succ),
                "success": bool(succ),
                "model_infer_times": model_infer_times,
                "video_guidance_scale": float(video_guidance_scale),
                "action_guidance_scale": float(action_guidance_scale),
                "end_step": int(TASK_ENV.take_action_cnt),
                "step_lim": int(step_lim),
                "policy_action": policy_action_chunks,
                "executed_action": np.asarray(full_action_history, dtype=np.float32) if full_action_history else None,
                "real_video": full_obs_list,
                "policy_video": gen_video_list,
                "policy_latent": policy_latent_chunks,
                "hidden_states": stacked_hidden_states,
                "policy_records": policy_records,
                "hidden_feature_keys": [record["hidden_feature_key"] for record in policy_records],
                "mp4_path": str(safe_video_file),
                "visualization_path": None,
            }
            # The latent-pair exporter is the only rollout output format.
            latent_pair_task_name = usr_args.get("latent_pair_task_name") or task_name
            latent_pair_save_fn(
                output_task_dir=Path("/home/jiaxin/src/RoboTwin/results/stseed-10000/safe_rollouts_latent_pair") / latent_pair_task_name,
                encoder=latent_pair_encoder,
                chunks=latent_pair_chunks,
                task_name=latent_pair_task_name,
                task_id=0,
                prompt=prompt,
                episode_idx=TASK_ENV.test_num,
                seed=now_seed,
                success=succ,
                dtype=usr_args.get("latent_pair_dtype") or "float16",
                pad_real_to_pred=bool(usr_args.get("latent_pair_pad_real_to_pred", False)),
            )
        else:
            if TASK_ENV.eval_video_path is not None:
                eval_video_file = Path(TASK_ENV.eval_video_path) / f"episode{TASK_ENV.test_num}.mp4"
                eval_video_file.unlink(missing_ok=True)
            print("Discarded successful trajectory (--failureonly).")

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
    parser.add_argument("--port", type=int, default=1107, help='remote policy socket port.')
    parser.add_argument("--save_root", type=str, default="results/default_vis_path")
    parser.add_argument("--video_guidance_scale", type=float, default=5.0)
    parser.add_argument("--action_guidance_scale", type=float, default=5.0)
    parser.add_argument("--test_num", type=int, default=1000)
    parser.add_argument(
        "--real_observation_interval_actions",
        type=int,
        default=4,
        help=(
            "retain one real observation for latent-pair collection every N executed "
            "action steps; policy KV-cache observations keep their fixed native cadence"
        ),
    )
    parser.add_argument(
        "--failureonly",
        action="store_true",
        help="Save only failed trajectories and discard successful ones.",
    )
    parser.add_argument("--latent_pair_task_name", type=str, default=None)
    parser.add_argument("--latent_pair_dtype", choices=("float16", "float32", "keep"), default="float16")
    parser.add_argument("--latent_pair_pad_real_to_pred", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--latent_pair_vae_config_name", type=str, default="robotwin")
    parser.add_argument("--latent_pair_vae_model_path", type=str, default="/home/jiaxin/src/lingbot-va/base_model")
    parser.add_argument("--latent_pair_vae_device", type=str, default=None)
    args = parser.parse_args()

    if args.real_observation_interval_actions < 1:
        parser.error("--real_observation_interval_actions must be at least 1")

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.failureonly is not None:
        config["failureonly"] = args.failureonly
    config["real_observation_interval_actions"] = args.real_observation_interval_actions
    latent_pair_defaults = {
        "latent_pair_task_name": None,
        "latent_pair_dtype": "float16",
        "latent_pair_pad_real_to_pred": False,
        "latent_pair_vae_config_name": "robotwin",
        "latent_pair_vae_model_path": None,
        "latent_pair_vae_device": "auto",
    }
    for key, default in latent_pair_defaults.items():
        value = getattr(args, key)
        if value is None:
            config.setdefault(key, default)
        else:
            config[key] = value

    # Parse overrides
    def parse_override_pairs(pairs):
        override_dict = {}
        i = 0
        boolean_overrides = {"failureonly", "latent_pair_pad_real_to_pred"}
        while i < len(pairs):
            key = pairs[i].lstrip("--")
            if i + 1 >= len(pairs):
                if key in boolean_overrides:
                    override_dict[key.replace("-", "_")] = True
                    break
                raise ValueError(f"Override '{pairs[i]}' is missing a value")
            value = pairs[i + 1]
            try:
                value = eval(value)
            except:
                pass
            # Config keys use underscores even when CLI aliases use hyphens.
            override_dict[key.replace("-", "_")] = value
            i += 2
        return override_dict

    if args.overrides:
        overrides = parse_override_pairs(args.overrides)
        config.update(overrides)

    return config


if __name__ == "__main__":
    
    Sapien_TEST()
    usr_args = parse_args_and_config()
    main(usr_args)
