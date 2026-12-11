import sys
import os
import subprocess
import logging
import re
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import cv2
from pathlib import Path
from diffusers.utils import export_to_video

# SAPIEN/ODIN denoiser is known to be unstable on some driver / GPU
# combinations. Default to disabling it for rollout unless the caller
# explicitly opts in.
os.environ.setdefault("SAPIEN_RT_DENOISER", "none")

lingbot_root = Path("/home/jiaxin/src/lingbot-va")
if str(lingbot_root) not in sys.path:
    sys.path.insert(0, str(lingbot_root))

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
from tqdm import tqdm

from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.eval_policy_rollout_safe import (
    RobotwinVaeEncoder,
    SafeFailureDetector,
    extract_safe_hidden_state,
)
from evaluation.robotwin.online_rollout_utils import (
    OnlineDataBuffer,
    OnlineEvalStats,
    action_step_to_ee_action,
    action_steps_to_tensor,
    infer_online_eval_resume_state,
    normalize_video_frames,
    pred_frames_to_obs_sequence,
    split_tshape_video,
)
from evaluation.robotwin.online_train_utils import (
    AsyncOnlineTrainer,
    flush_buffers_if_full,
    start_persistent_trainers,
)


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


class _FilteredLogStream:
    _ansi_re = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
    _step_re = re.compile(r"^\s*step:\s*")

    def __init__(self, stream):
        self.stream = stream
        self._buf = ""  # 行缓存

    def _is_step_line(self, line):
        clean = self._ansi_re.sub("", line).replace("\r", "").strip()
        return self._step_re.match(clean) is not None

    def _is_control_only(self, line):
        return not self._ansi_re.sub("", line).replace("\r", "").strip()

    def write(self, data):
        # 把新数据加入缓冲区，按换行分割完整行
        self._buf += data
        if "\n" not in self._buf:
            return

        lines = self._buf.split("\n")
        # 保留最后一段不完整行在缓存
        self._buf = lines.pop()

        for line in lines:
            line = f"{line}\n"
            # 过滤 step 行、纯回车/控制字符行，其余正常打印
            if self._is_control_only(line) or self._is_step_line(line):
                continue
            self.stream.write(line)
        self.stream.flush()

    def flush(self):
        if self._buf:
            # 剩余缓存不包含step才输出
            if not self._is_control_only(self._buf) and not self._is_step_line(self._buf):
                self.stream.write(self._buf)
            self._buf = ""
        self.stream.flush()


def _setup_rollout_logging(log_dir: Path) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "eval_policy_rollout.log"
    # 先以w模式打开一次，直接清空原有内容
    with open(log_path, "w", encoding="utf-8") as f:
        pass
    # 再用追加模式正常写入
    log_file = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, _FilteredLogStream(log_file))
    sys.stderr = _Tee(sys.__stderr__, _FilteredLogStream(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

    return log_path


def _format_progress_loss(value):
    if value is None:
        return "-"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "-"


def _extract_train_metrics(update_result):
    if not isinstance(update_result, dict):
        return {}
    train_result = update_result.get("train_result")
    if not isinstance(train_result, dict):
        return {}
    train_metrics = train_result.get("train_metrics")
    return train_metrics if isinstance(train_metrics, dict) else {}


def _update_progress_postfix(progress, stats, policy_metrics=None, aux_metrics=None):
    policy_metrics = policy_metrics or {}
    progress.set_postfix({
        "task_sr": f"{stats.task_success}/{max(1, stats.task_total)}",
        "updates": int(stats.update_count),
        "p_act": _format_progress_loss(policy_metrics.get("action_loss")),
        "p_lat": _format_progress_loss(policy_metrics.get("latent_loss")),
    })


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


def align_seq_length(short_seq, target_len):
    """
    线性插值生成图像，将短序列平滑对齐到 target_len

    这里不负责做像素反归一化。策略/IDM 输出的视频帧可能仍处于
    [0, 1] 或 [-1, 1] 浮点值域，如果在这里直接 clip 到 [0, 255]
    再转 uint8，会把大部分像素压成 0，最终可视化黑屏。

    因此这里仅保持原始值域做重采样；真正转成可显示 uint8 的逻辑
    交给下游 pred_frame_to_obs / save_comparison_video。
    :param short_seq: 原图序列 list[BGR/RGB np.array]
    :param target_len: 目标总帧数
    :return: 插值后新序列
    """
    orig_len = len(short_seq)
    if orig_len == target_len:
        return short_seq.copy()
    if orig_len == 0:
        return []
    if orig_len == 1:
        return [short_seq[0].copy() for _ in range(target_len)]

    if isinstance(short_seq[0], dict):
        indices = np.linspace(0, orig_len - 1, num=target_len).round().astype(int)
        indices = np.clip(indices, 0, orig_len - 1)
        return [short_seq[int(i)] for i in indices]

    orig_x = np.arange(orig_len)
    target_x = np.linspace(0, orig_len - 1, num=target_len)

    new_seq = []
    for x in target_x:
        left_idx = int(np.floor(x))
        right_idx = min(left_idx + 1, orig_len - 1)
        t = x - left_idx
        src_left = np.asarray(short_seq[left_idx])
        src_right = np.asarray(short_seq[right_idx])
        img_left = src_left.astype(np.float32)
        img_right = src_right.astype(np.float32)
        interp_img = (1 - t) * img_left + t * img_right
        if np.issubdtype(src_left.dtype, np.integer) and np.issubdtype(src_right.dtype, np.integer):
            interp_img = np.rint(interp_img)
            info = np.iinfo(src_left.dtype)
            interp_img = np.clip(interp_img, info.min, info.max).astype(src_left.dtype)
        else:
            interp_img = interp_img.astype(np.float32, copy=False)
        new_seq.append(interp_img)

    # print(f"【序列插值对齐】原长度{orig_len} → 目标长度{target_len}，图像线性插值完成")
    return new_seq


def save_comparison_video(real_obs_list, imagined_video, save_path, fps=15, comparison_chunks=None):
    """
    生成可视化对比视频：
    上半部分：真实仿真画面（顶视相机+左右手腕相机横向拼接）
    下半部分：IDM模型预测的未来想象视频
    新增逻辑：预测图像序列长度自动对齐真实观测帧数，长短序列均匀重采样匹配
    Args:
        real_obs_list: 每一步真实观测字典列表，含三路RGB图像
        imagined_video: IDM预测的多帧想象画面
        save_path: 输出mp4路径
        fps: 视频帧率
    """
    if not real_obs_list:
        return

    def to_uint8(img):
        img = np.asarray(img)
        if img.dtype != np.uint8:
            if img.size > 0 and img.max() <= 1.0001:
                img = (img * 255).astype(np.uint8)
            else:
                img = np.clip(img, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img)

    def resize_h(img, h):
        img = to_uint8(img)
        if img.shape[0] != h:
            w = max(1, int(img.shape[1] * h / img.shape[0]))
            img = cv2.resize(img, (w, h))
        return np.ascontiguousarray(img)

    def obs_to_row(obs):
        cam_high = obs["observation.images.cam_high"]
        cam_left = obs["observation.images.cam_left_wrist"]
        cam_right = obs["observation.images.cam_right_wrist"]
        base_h = cam_high.shape[0]
        return np.hstack([
            resize_h(cam_high, base_h),
            resize_h(cam_left, base_h),
            resize_h(cam_right, base_h),
        ])

    def imagined_to_row(frame, target_height, target_width):
        if isinstance(frame, dict):
            row = obs_to_row(frame)
        else:
            frame = to_uint8(frame)
            if frame.ndim != 3:
                raise ValueError(
                    f"Expected imagined frame to be HWC image, got shape {frame.shape}. "
                    "Check video normalization upstream."
                )
            cam_high, cam_left, cam_right = split_tshape_video(frame)
            row = np.hstack([
                resize_h(cam_high, target_height),
                resize_h(cam_left, target_height),
                resize_h(cam_right, target_height),
            ])
        if row.shape[1] != target_width:
            row_h = max(1, int(row.shape[0] * target_width / row.shape[1]))
            row = cv2.resize(row, (target_width, row_h))
        return row

    frame_pairs = []
    n_real = len(real_obs_list)
    n_imagined = 0

    if comparison_chunks:
        for chunk in comparison_chunks:
            real_seq = list(chunk.get("real_obs", []))
            imagined_seq = normalize_video_frames(chunk.get("imagined_video"))
            if not real_seq:
                continue
            n_imagined += len(imagined_seq)
            target_len = max(len(real_seq), len(imagined_seq), 1)
            real_aligned = align_seq_length(real_seq, target_len)
            if imagined_seq:
                imagined_aligned = align_seq_length(imagined_seq, target_len)
            else:
                imagined_aligned = [None] * target_len
            frame_pairs.extend(zip(real_aligned, imagined_aligned))
    else:
        imagined_frames = normalize_video_frames(imagined_video) if imagined_video is not None else []
        n_imagined = len(imagined_frames)
        n_frames = max(n_real, n_imagined)
        for i in range(n_frames):
            real_idx = min(i, n_real - 1)
            imagined_idx = min(i, n_imagined - 1) if imagined_frames else None
            frame_pairs.append((
                real_obs_list[real_idx],
                imagined_frames[imagined_idx] if imagined_idx is not None else None,
            ))

    n_frames = len(frame_pairs)
    print(f"Saving video: Real {n_real} frames, Original Imagined {n_imagined} frames, Output {n_frames} frames...")
    final_frames = []

    # 逐帧拼接画面
    for obs, imagined_frame in frame_pairs:
        row_real = obs_to_row(obs)
        row_real = add_title_bar(row_real, "Real Observation (High / Left / Right)")
        target_width = row_real.shape[1]
        target_height = obs["observation.images.cam_high"].shape[0]

        if imagined_frame is not None:
            row_imagined = imagined_to_row(
                imagined_frame,
                target_height=target_height,
                target_width=target_width,
            )
        else:
            # 无预测帧时填充灰色占位图
            row_imagined = np.zeros((target_height, target_width, 3), dtype=np.uint8)
            cv2.putText(row_imagined, "Coming soon", (target_width//2 - 100, 150), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)

        row_imagined = add_title_bar(row_imagined, "Imagined Video Stream")
        # 垂直堆叠真实画面行 + 预测画面行
        full_frame = np.vstack([row_real, row_imagined])
        final_frames.append(full_frame)

    # imageio批量写入mp4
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


def format_obs(observation, prompt):
    return {
                "observation.images.cam_high": observation["observation"]["head_camera"]["rgb"], # H,W,3
                "observation.images.cam_left_wrist": observation["observation"]["left_camera"]["rgb"],
                "observation.images.cam_right_wrist": observation["observation"]["right_camera"]["rgb"],
                "observation.state": observation["joint_action"]["vector"],
                "task": prompt,
            }

def add_policy_only_chunk_to_policy_buffer(
    policy_buffer,
    task_name,
    prompt,
    now_seed,
    episode,
    chunk_idx,
    succ,
    policy_safe=None,
    policy_action=None,
    policy_video=None,
    policy_observations=None,
):
    policy_safe = policy_safe or {}

    policy_buffer.add({
        "task": task_name,
        "prompt": prompt,
        "seed": now_seed,
        "episode": episode,
        "chunk": chunk_idx,
        "policy_action": np.asarray(policy_action) if policy_action is not None else None,
        "policy_video": list(policy_video) if policy_video is not None else None,
        "policy_observations": list(policy_observations) if policy_observations is not None else None,
        "policy_mismatch": bool(policy_safe.get("mismatch", False)),
        "policy_safe_detector_mismatch": bool(policy_safe.get("safe_detector_mismatch", False)),
        "policy_safe_detector_score": policy_safe.get("safe_detector_score"),
        "policy_safe_detector_threshold": policy_safe.get("safe_detector_threshold"),
        "policy_safe_detector_history_len": policy_safe.get("safe_detector_history_len"),
        "env_success": succ,
    })


def pad_policy_cache_inputs(obs_list, executed_steps, target_shape, obs_per_frame=4):
    """Pad real rollout inputs to the chunk shape required by cache refresh."""
    D, max_frame_num, action_per_frame = target_shape
    obs_list = list(obs_list or [])
    executed_steps = list(executed_steps or [])
    if max_frame_num <= 0 or (not obs_list and not executed_steps):
        return obs_list, np.zeros(target_shape, dtype=np.float32)

    required_by_obs = int(np.ceil(len(obs_list) / float(obs_per_frame))) if obs_list else 0
    required_by_action = int(np.ceil(len(executed_steps) / float(action_per_frame))) if executed_steps else 0
    frame_num = max(1, required_by_obs, required_by_action)
    frame_num = min(max_frame_num, frame_num)

    target_obs_len = frame_num * obs_per_frame
    if obs_list and len(obs_list) < target_obs_len:
        obs_list = obs_list + [obs_list[-1]] * (target_obs_len - len(obs_list))
    elif len(obs_list) > target_obs_len:
        obs_list = obs_list[:target_obs_len]

    cache_action = action_steps_to_tensor(executed_steps, (D, frame_num, action_per_frame))
    return obs_list, cache_action


def _format_safe_detector_tag(policy_safe, role_label):
    policy_safe = policy_safe or {}
    if policy_safe.get("safe_detector_mismatch") is True:
        return f"{role_label} safe_detector unsafe"
    if policy_safe.get("safe_detector_mismatch") is False:
        return f"{role_label} safe_detector safe"
    return f"{role_label} safe_detector unknown"


def _format_safe_detector_log(policy_safe, role_label):
    policy_safe = policy_safe or {}
    fields = [
        f"[{role_label}]",
        f"safe_detector_mismatch={policy_safe.get('safe_detector_mismatch')}",
        f"safe_detector_score={policy_safe.get('safe_detector_score')}",
        f"safe_detector_threshold={policy_safe.get('safe_detector_threshold')}",
        f"safe_detector_history_len={policy_safe.get('safe_detector_history_len')}",
        f"mismatch={policy_safe.get('mismatch')}",
        f"mismatch_pred_index={policy_safe.get('mismatch_pred_index')}",
    ]
    return " ".join(fields)


def execute_action_chunk_replan_safe(
    task_env,
    action,
    init_eef_pose,
    prompt,
    format_obs_fn,
    start_frame_idx=0,
    safe_detector=None,
    hidden_state=None,
    hidden_key=None,
    pred_latents=None,
    vae_encoder=None,
    pred_frames=None,
    stop_on_safe_detection=True,
    mismatch_log_prefix=None,
    rollout_log_prefix=None,
):
    action = np.asarray(action)
    assert action.shape[2] % 4 == 0
    action_per_frame = action.shape[2] // 4

    executed_steps = []
    key_frame_list = []
    safe_detector_result = None
    hidden_detector_consumed = False

    def rollout_log(message):
        if rollout_log_prefix:
            print(f"{rollout_log_prefix} {message}", flush=True)

    def build_result(mismatch=False, mismatch_pred_index=None):
        return {
            "executed_steps": executed_steps,
            "key_frame_list": key_frame_list,
            "mismatch": bool(mismatch),
            "mismatch_pred_index": mismatch_pred_index,
            "safe_detector_mismatch": bool(mismatch),
            "safe_detector_score": safe_detector_result.get("score") if safe_detector_result else None,
            "safe_detector_threshold": safe_detector_result.get("threshold") if safe_detector_result else None,
            "safe_detector_history_len": safe_detector_result.get("history_len") if safe_detector_result else None,
            "env_success": bool(task_env.eval_success),
        }

    def update_detector_after_action():
        nonlocal safe_detector_result, hidden_detector_consumed
        if safe_detector is None or not stop_on_safe_detection:
            return None
        if safe_detector.uses_latent_pair:
            if pred_latents is None:
                raise KeyError("Policy server response does not contain latent for latent-pair SAFE detector.")
            if vae_encoder is None:
                raise ValueError("latent-pair SAFE detector requires a VAE encoder.")
            real_latents = vae_encoder.encode_obs_frames(key_frame_list, target_frames=None)
            safe_detector_result = safe_detector.update_latent_pair(pred_latents, real_latents)
            rollout_log(
                "safe_detector_latent_pair "
                f"score={safe_detector_result['score']:.6f} "
                f"threshold={safe_detector_result['threshold']:.6f} "
                f"unsafe={safe_detector_result['unsafe']} "
                f"history_len={safe_detector_result['history_len']} "
                f"pred_rows={safe_detector_result['pred_rows']} "
                f"real_rows={safe_detector_result['real_rows']}"
            )
        else:
            if hidden_detector_consumed:
                return safe_detector_result
            if hidden_state is None:
                raise KeyError("Policy server response does not contain a SAFE hidden feature.")
            safe_detector_result = safe_detector.update(hidden_state)
            hidden_detector_consumed = True
            rollout_log(
                "safe_detector_hidden_state "
                f"hidden_key={hidden_key} "
                f"score={safe_detector_result['score']:.6f} "
                f"threshold={safe_detector_result['threshold']:.6f} "
                f"unsafe={safe_detector_result['unsafe']} "
                f"history_len={safe_detector_result['history_len']}"
            )
        return safe_detector_result

    rollout_log(
        "begin "
        f"action_shape={tuple(action.shape)} start_frame_idx={start_frame_idx} "
        f"action_per_frame={action_per_frame} pred_frames={len(pred_frames) if pred_frames else 0}"
    )

    key_frame_list.append(format_obs_fn(task_env.get_obs(), prompt))

    last_raw_step = None
    i = start_frame_idx
    j = 0
    total_i = action.shape[1]
    total_j = action.shape[2]

    while True:
        pred_idx = len(key_frame_list)
        if pred_frames and pred_idx >= len(pred_frames):
            rollout_log(
                "return pred_frames_exhausted "
                f"executed_steps={len(executed_steps)} key_frames={len(key_frame_list)} "
                f"env_success={bool(task_env.eval_success)}"
            )
            return build_result(False, None)

        if i < total_i and j < total_j:
            raw_action_step = action[:, i, j].flatten()
            last_raw_step = raw_action_step.copy()
        else:
            raw_action_step = last_raw_step
        if raw_action_step is None:
            return build_result(False, None)

        executed_steps.append(raw_action_step)
        task_env.take_action(action_step_to_ee_action(raw_action_step, init_eef_pose), action_type='ee')

        if (j + 1) % action_per_frame == 0:
            key_frame_list.append(format_obs_fn(task_env.get_obs(), prompt))

            detector_result = update_detector_after_action()
            if detector_result is not None and bool(detector_result.get("unsafe", False)):
                mismatch_idx = len(key_frame_list) - 1
                if mismatch_log_prefix:
                    print(
                        f"{mismatch_log_prefix} safe_detector unsafe "
                        f"score={detector_result['score']:.6f} "
                        f"threshold={detector_result['threshold']:.6f} "
                        f"history_len={detector_result['history_len']} "
                        f"mismatch_pred_index={mismatch_idx}",
                        flush=True,
                    )
                rollout_log(
                    "return stop_on_safe_detector "
                    f"executed_steps={len(executed_steps)} key_frames={len(key_frame_list)} "
                    f"mismatch_pred_index={mismatch_idx} score={detector_result['score']:.6f}"
                )
                return build_result(True, mismatch_idx)

            if task_env.eval_success:
                rollout_log(
                    "return env_success "
                    f"executed_steps={len(executed_steps)} key_frames={len(key_frame_list)}"
                )
                return build_result(False, None)

        j += 1
        if j >= total_j:
            j = 0
            i += 1


def main(usr_args):
    """
    程序主入口调度函数
    1. 读取任务yaml、相机/机器人配置、随机域参数
    2. 区分单机械臂/双异构机械臂配置
    3. 创建存储目录、打印全局配置信息
    4. 动态加载仿真任务环境
    5. 初始化Policy、IDM两个远程WebSocket模型客户端
    6. 调用核心在线评估循环 online_eval_and_collect
    """
    task_name = usr_args["task_name"]
    task_config = usr_args["task_config"]
    ckpt_setting = usr_args["ckpt_setting"]
    save_root = usr_args["save_root"]
    policy_name = usr_args["policy_name"]
    instruction_type = 'seen'
    video_size = None

    # 读取任务专属配置
    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args['task_name'] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = ckpt_setting
    args["save_root"] = save_root

    # 加载机器人本体总配置
    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise "No embodiment files"
        return robot_file

    # 相机配置
    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        _camera_config = yaml.load(f.read(), Loader=yaml.FullLoader)

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = _camera_config[head_camera_type]["h"]
    args["head_camera_w"] = _camera_config[head_camera_type]["w"]

    # 区分两种机械臂配置：
    # 长度1：左右同型号双臂；长度3：左右异构+间距参数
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

    seed = usr_args["seed"]
    st_seed = 10000 * (1 + seed)
    save_root = Path(args["save_root"]) / f"stseed-{st_seed}"
    _setup_rollout_logging(save_root)

    if args["eval_video_log"]:
        camera_config = get_camera_config(args["camera"]["head_camera_type"])
        video_size = str(camera_config["w"]) + "x" + str(camera_config["h"])
        # 不使用环境内置视频保存，改用自定义save_comparison_video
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

    # 实例化仿真任务环境
    TASK_ENV = class_decorator(args["task_name"])
    args["policy_name"] = policy_name
    usr_args["left_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][0])
    usr_args["right_arm_dim"] = len(args["right_embodiment_config"]["arm_joints_name"][1])
    test_num = usr_args["test_num"]

    # 连接策略模型
    websocket_infer_timeout = usr_args.get("websocket_infer_timeout", 900)
    policy_model = WebsocketClientPolicy(
        port=usr_args['port'],
        request_timeout=websocket_infer_timeout,
        role="policy",
    )

    if (
        usr_args.get("online_update_mode", "buffer_only") == "subprocess"
        and usr_args.get("prestart_online_trainers", False)
    ):
        prestart_info = start_persistent_trainers(save_root, usr_args)
        print(f"[online_train] daemon prestart info: {json.dumps(prestart_info, ensure_ascii=False)}")

    # 在线评估
    online_eval_and_collect(task_name,
                            TASK_ENV,
                            args,
                            policy_model,
                            st_seed,
                            test_num=test_num,
                            video_size=video_size,
                            instruction_type=instruction_type,
                            usr_args=usr_args)


def online_eval_and_collect(task_name,
                            TASK_ENV,
                            args,
                            policy_model,
                            st_seed,
                            test_num=100,
                            video_size=None,
                            instruction_type=None,
                            usr_args=None):
    """
    1.初始化缓存、统计指标；
    2.循环执行test_num个任务 episode；
    3.预运行 demo 校验环境稳定性，不稳定则跳过当前 seed；
    4.生成任务自然语言指令；
    5.重置远端 Policy 模型状态；
    6.单 episode 内循环执行动作块：
      Policy 预测动作 + 未来想象视频；
      执行动作块，用 SAFE detector 判断真实执行是否 unsafe；
      检测到 unsafe：从当前真实观测重新调用 Policy 推理并 replan。
    7.每轮 episode 结束，拼接真实 + 预测画面生成对比视频；
    8.实时更新成功率指标 JSON；
    9.缓存满则落盘轨迹数据，达到更新次数上限退出；
    10.全部测试结束，落地剩余缓存数据。
    """
    usr_args = usr_args or {}
    print(f"\033[34mTask Name: {args['task_name']}\033[0m")
    print(f"\033[34mPolicy Name: {args['policy_name']}\033[0m")
    print("\033[34mOnline eval + data collection mode\033[0m")

    clear_cache_freq = args["clear_cache_freq"]
    args["eval_mode"] = True
    save_root = Path(args["save_root"]) / f"stseed-{st_seed}"
    resume_online_eval = bool(usr_args.get("resume_online_eval", False))
    resume_state = (
        infer_online_eval_resume_state(save_root, task_name, st_seed)
        if resume_online_eval
        else None
    )

    expert_check = True # 预跑demo校验环境稳定性开关
    TASK_ENV.suc = int(resume_state["task_success"]) if resume_state else 0
    TASK_ENV.test_num = int(resume_state["task_total"]) if resume_state else 0

    now_id = int(resume_state["now_id"]) if resume_state else 0
    succ_seed = 0
    suc_test_seed_list = []
    now_seed = int(resume_state["now_seed"]) if resume_state else st_seed
    if resume_state:
        print(
            f"[online_resume] enabled: task_success={TASK_ENV.suc}, "
            f"task_total={TASK_ENV.test_num}, next_seed={now_seed}, "
            f"next_update={resume_state['update_count']}"
        )

    # 数据缓存
    policy_buffer_capacity = int(usr_args.get("policy_buffer_capacity"))
    max_online_updates = int(usr_args.get("max_online_updates", 1))
    policy_buffer = OnlineDataBuffer("policy", policy_buffer_capacity)
    aux_buffer = OnlineDataBuffer("aux", 0)
    buffer_dir = save_root / "online_buffers"
    policy_preload_paths = usr_args.get("policy_preload_online_buffer_paths")
    policy_preload_count = int(usr_args.get("policy_preload_online_buffer_count")) if usr_args.get("policy_preload_online_buffer_count") is not None else policy_buffer_capacity

    if resume_online_eval:
        policy_resume_path = buffer_dir / policy_buffer.index_buffer_name
        policy_preloaded = policy_buffer.load_resume(policy_resume_path, max_samples=policy_preload_count)
        policy_buffer.set_next_episode_index(TASK_ENV.test_num)
    else:
        policy_preloaded = policy_buffer.load(policy_preload_paths, count_as_new=True, max_samples=policy_preload_count)
    policy_buffer.dump_latest(buffer_dir)
    print(
        f"[online_buffer] {'resumed' if resume_online_eval else 'preloaded'} policy samples: "
        f"{policy_preloaded}; "
        f"buffer size: {len(policy_buffer)}; "
        f"new episode start index: {policy_buffer.new_episode_start_index}"
    )
    stats = OnlineEvalStats(
        task_success=TASK_ENV.suc,
        task_total=TASK_ENV.test_num,
        policy_rollout_ok=int(resume_state["policy_rollout_ok"]) if resume_state else 0,
        policy_rollout_total=int(resume_state["policy_rollout_total"]) if resume_state else 0,
        update_count=int(resume_state["update_count"]) if resume_state else 0,
    ) # 全局统计计数器（匹配成功、不匹配、成功任务等）
    # buffer_only模式：仅缓存落盘，不发起远程在线训练更新
    if usr_args.get("online_update_mode", "buffer_only") == "buffer_only":
        print(
            "\033[93mOnline update request disabled:\033[0m buffers will be dumped to disk; "
            "set --online_update_mode remote or subprocess when the update backend is ready."
        )

    safe_detector = SafeFailureDetector(
        config_path=usr_args["safe_detector_config"],
        ckpt_path=usr_args["safe_detector_ckpt"],
        threshold=usr_args["safe_detector_threshold"],
        token_idx_rel=usr_args.get("safe_detector_token_idx_rel"),
        device=usr_args.get("safe_detector_device", "auto"),
    )
    safe_vae_encoder = None
    if safe_detector.uses_latent_pair:
        safe_vae_encoder = RobotwinVaeEncoder(
            config_name=usr_args.get("safe_vae_config_name", "robotwin"),
            model_path=usr_args.get("safe_vae_model_path"),
            device=usr_args.get("safe_vae_device", "auto"),
        )

    progress = tqdm(
        total=max_online_updates,
        desc=f"{task_name} online_eval",
        dynamic_ncols=True,
        leave=True,
        file=sys.__stdout__,
    )
    last_policy_train_metrics = {}
    _update_progress_postfix(progress, stats, last_policy_train_metrics, {})
    async_trainer = None
    if usr_args.get("online_update_mode", "buffer_only") == "subprocess":
        async_trainer = AsyncOnlineTrainer(policy_model, None, save_root, stats, usr_args)

    stop_running_trainers = False
    try:
        while TASK_ENV.test_num < test_num and stats.update_count < max_online_updates:
            success_ratio_threshold = float(usr_args.get("success_ratio_threshold", 0.95))
            if TASK_ENV.test_num > 10:
                succ_rate = TASK_ENV.suc / TASK_ENV.test_num
                if succ_rate >= success_ratio_threshold:
                    print(f"\033[92m提前终止：任务成功率 {succ_rate:.2%} ≥ 阈值 {success_ratio_threshold:.2%}\033[0m")
                    break

            completed_info = async_trainer.poll_completed() if async_trainer is not None else {}
            if completed_info.get("policy_update"):
                completed_policy_metrics = _extract_train_metrics(completed_info.get("policy_update"))
                if completed_policy_metrics:
                    last_policy_train_metrics = completed_policy_metrics

            # 每轮任务前先触发训练。subprocess模式只提交后台训练，不阻塞eval。
            if async_trainer is not None:
                update_info = async_trainer.maybe_submit(policy_buffer, aux_buffer)
            else:
                update_info = flush_buffers_if_full(
                    policy_model,
                    None,
                    policy_buffer,
                    aux_buffer,
                    save_root,
                    stats,
                    usr_args,
                )
            if isinstance(update_info, dict):
                if update_info.get("policy_update"):
                    policy_metrics = _extract_train_metrics(update_info.get("policy_update"))
                    if policy_metrics:
                        last_policy_train_metrics = policy_metrics
            _update_progress_postfix(progress, stats, last_policy_train_metrics, {})

            render_freq = args["render_freq"]
            args["render_freq"] = 0

            # 预跑demo校验环境是否稳定
            if expert_check:
                try:
                    TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                    episode_info = TASK_ENV.play_once()
                    TASK_ENV.close_env()
                except UnStableError:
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

            # demo校验通过，判定任务是否可行，不可行则跳过
            if (not expert_check) or (TASK_ENV.plan_success and TASK_ENV.check_success()):
                succ_seed += 1
                suc_test_seed_list.append(now_seed)
            else:
                now_seed += 1
                args["render_freq"] = render_freq
                continue

            args["render_freq"] = render_freq
            # 正式初始化当前episode仿真环境
            TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
            episode_info_list = [episode_info["info"]]
            # 生成任务自然语言指令
            results = generate_episode_descriptions(args["task_name"], episode_info_list, test_num)
            instruction = np.random.choice(results[0][instruction_type])
            TASK_ENV.set_instruction(instruction=instruction)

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
            policy_model.infer(dict(reset=True, prompt=prompt))
            safe_detector.reset()

            full_obs_list = []
            gen_video_list = []
            comparison_chunks = []

            initial_obs = TASK_ENV.get_obs()
            init_eef_pose = initial_obs['endpose']['left_endpose'] + \
                [initial_obs['endpose']['left_gripper']] + \
                initial_obs['endpose']['right_endpose'] + \
                [initial_obs['endpose']['right_gripper']]
            init_eef_pose = np.array(init_eef_pose, dtype=np.float64)
            

            first = True # 是否首帧
            chunk_idx = 0
            no_progress_replans = 0
            max_no_progress_replans = int(usr_args.get("max_no_progress_replans", 3))
            # 开始逐chunk预测
            while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
                action_cnt_before_chunk = int(TASK_ENV.take_action_cnt)
                current_obs = format_obs(TASK_ENV.get_obs(), prompt)
                safe_detector.reset()

                ret = policy_model.infer(dict(
                    obs=current_obs,
                    prompt=prompt,
                    decode_latent=True,
                    return_hidden_features=not safe_detector.uses_latent_pair,
                    collect_hidden_features=not safe_detector.uses_latent_pair,
                ))
                action = ret["action"]
                pred_latents = ret.get("latent")
                hidden_key = None
                hidden_state = None
                if not safe_detector.uses_latent_pair:
                    hidden_key, hidden_state = extract_safe_hidden_state(ret)
                    if hidden_state is None:
                        raise KeyError(
                            "Policy server response does not contain a SAFE hidden feature. "
                            f"Got keys {list(ret.keys())}."
                        )
                elif pred_latents is None:
                    raise KeyError(
                        "Policy server response does not contain 'latent' for latent-pair SAFE detector. "
                        f"Got keys {list(ret.keys())}."
                    )
                video = ret.get("video")
                action_shape = action.shape
                D,C,W = action_shape
                frame_length = C * (C-1 if first else C) + 1

                raw_pred_frames = normalize_video_frames(video)
                if raw_pred_frames:
                    
                    raw_pred_frames = align_seq_length(raw_pred_frames, frame_length)
                pred_frames = pred_frames_to_obs_sequence(raw_pred_frames, current_obs)
                if raw_pred_frames:
                    gen_video_list.append(np.asarray(raw_pred_frames))

                stats.policy_rollout_total += 1
                start_idx = 1 if first else 0

                policy_exec = execute_action_chunk_replan_safe(
                    TASK_ENV,
                    action,
                    init_eef_pose,
                    prompt,
                    format_obs,
                    start_frame_idx=start_idx,
                    pred_frames=pred_frames,
                    safe_detector=safe_detector,
                    hidden_state=hidden_state,
                    hidden_key=hidden_key,
                    pred_latents=pred_latents,
                    vae_encoder=safe_vae_encoder,
                    stop_on_safe_detection=True,
                    mismatch_log_prefix=f"\033[96m[policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}]\033[0m",
                    rollout_log_prefix=f"[rollout][policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}]",
                )
                full_obs_list.extend(policy_exec["key_frame_list"])
                policy_safe_summary = {
                    "mismatch": bool(policy_exec.get("mismatch", False)),
                    "mismatch_pred_index": policy_exec.get("mismatch_pred_index"),
                    "safe_detector_mismatch": bool(policy_exec.get("safe_detector_mismatch", False)),
                    "safe_detector_score": policy_exec.get("safe_detector_score"),
                    "safe_detector_threshold": policy_exec.get("safe_detector_threshold"),
                    "safe_detector_history_len": policy_exec.get("safe_detector_history_len"),
                }

                real_chunk = policy_exec["key_frame_list"]
                imagined_chunk = raw_pred_frames
                comparison_chunks.append({
                    "real_obs": real_chunk,
                    "imagined_video": imagined_chunk,
                })

                msg = (
                    f"\033[92m[{_format_safe_detector_tag(policy_safe_summary, 'policy')}]\033[0m "
                    f"{_format_safe_detector_log(policy_safe_summary, 'policy')} "
                    f"first={first}, real_chunk length={len(real_chunk)}, imagined_chunk length={len(imagined_chunk)}, "
                    f"policy action length={len(action)}"
                )
                print(msg)

                add_policy_only_chunk_to_policy_buffer(
                    policy_buffer=policy_buffer,
                    task_name=task_name,
                    prompt=prompt,
                    now_seed=now_seed,
                    episode=TASK_ENV.test_num,
                    chunk_idx=chunk_idx,
                    succ=policy_exec["env_success"],
                    policy_safe=policy_safe_summary,
                    policy_action=action,
                    policy_video=pred_frames,
                    policy_observations=policy_exec["key_frame_list"],
                )

                if not policy_exec["mismatch"] or policy_exec["mismatch_pred_index"] >= frame_length - 1:
                    stats.policy_rollout_ok += 1

                if policy_exec["env_success"]:
                    succ = True
                    break

                executed_step_count = len(policy_exec["executed_steps"])
                action_cnt_after_chunk = int(TASK_ENV.take_action_cnt)
                if executed_step_count == 0 or action_cnt_after_chunk == action_cnt_before_chunk:
                    no_progress_replans += 1
                    print(
                        f"[rollout][policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}] "
                        f"no environment progress after safe detector stop: "
                        f"no_progress_replans={no_progress_replans}/{max_no_progress_replans} "
                        f"take_action_cnt={TASK_ENV.take_action_cnt} step_lim={TASK_ENV.step_lim}",
                        flush=True,
                    )
                    if no_progress_replans >= max_no_progress_replans:
                        print(
                            f"[rollout][policy][episode={TASK_ENV.test_num}] "
                            "abort episode after repeated zero-step replans.",
                            flush=True,
                        )
                        break
                else:
                    no_progress_replans = 0

                if policy_exec["key_frame_list"] and policy_exec["executed_steps"]:
                    D, C, W = action_shape
                    new_C = C - 1 if first else C
                    target_shape = (D, new_C, W)
                    cache_obs, cache_action = pad_policy_cache_inputs(
                        policy_exec["key_frame_list"][1:],
                        policy_exec["executed_steps"],
                        target_shape,
                    )
                    print(
                        f"[policy_kv_cache][policy] raw_obs={len(policy_exec['key_frame_list'][1:])} "
                        f"raw_steps={len(policy_exec['executed_steps'])} padded_obs={len(cache_obs)} "
                        f"state_shape={cache_action.shape}",
                        flush=True,
                    )
                    policy_model.infer(dict(
                        obs=cache_obs,
                        state=cache_action,
                        compute_kv_cache=True,
                    ))
                first = False
                chunk_idx += 1

            # 保存轨迹视频
            vis_dir = save_root / 'visualization' / task_name
            vis_dir.mkdir(parents=True, exist_ok=True)
            video_name = f"{TASK_ENV.test_num}_{prompt.replace(' ', '_')}_{succ}.mp4"
            out_img_file = vis_dir / video_name
            save_comparison_video(
                real_obs_list=full_obs_list,
                imagined_video=gen_video_list,
                save_path=str(out_img_file),
                fps=15,
                comparison_chunks=comparison_chunks,
            )

            # 剩余环境处理
            if TASK_ENV.eval_video_path is not None:
                TASK_ENV._del_eval_video_ffmpeg()

            if succ:
                TASK_ENV.suc += 1
                stats.task_success += 1
                print("\033[92mSuccess!\033[0m")
            else:
                print("\033[91mFail!\033[0m")

            now_id += 1
            TASK_ENV.close_env(clear_cache=((succ_seed + 1) % clear_cache_freq == 0))

            if TASK_ENV.render_freq:
                TASK_ENV.viewer.close()

            TASK_ENV.test_num += 1
            stats.task_total += 1
            progress.update(1)
            _update_progress_postfix(progress, stats, last_policy_train_metrics, {})

            # 数据集写入磁盘
            buffer_dir = save_root / "online_buffers"
            if len(policy_buffer) > 0:
                policy_buffer.dump_latest(buffer_dir)

            metrics_dir = save_root / 'metrics' / task_name
            metrics_dir.mkdir(parents=True, exist_ok=True)
            out_json_file = metrics_dir / 'res.json'
            write_json({
                "succ_num": float(TASK_ENV.suc),
                "total_num": float(TASK_ENV.test_num),
                "succ_rate": float(TASK_ENV.suc / max(1, TASK_ENV.test_num)),
                "policy_buffer_size": len(policy_buffer),
                **stats.as_dict(),
            }, out_json_file)

            print(
                f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | \033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
                f"Task success: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => \033[95m{round(TASK_ENV.suc/max(1, TASK_ENV.test_num)*100, 1)}%\033[0m, current seed: \033[90m{now_seed}\033[0m\n"
                f"Policy rollout ok: {stats.policy_rollout_ok}/{stats.policy_rollout_total}, "
                f"buffer(policy): {len(policy_buffer)}, updates: {stats.update_count}\n"
                f"total policy buffer size: {policy_buffer.total_samples_added}"
            )
            completed_info = async_trainer.poll_completed() if async_trainer is not None else {}
            if completed_info.get("policy_update"):
                completed_policy_metrics = _extract_train_metrics(completed_info.get("policy_update"))
                if completed_policy_metrics:
                    last_policy_train_metrics = completed_policy_metrics
            _update_progress_postfix(progress, stats, last_policy_train_metrics, {})
            now_seed += 1
    except KeyboardInterrupt:
        stop_running_trainers = True
        print("[online_eval] KeyboardInterrupt received; stopping running online trainer daemons.")
        raise
    except BaseException:
        stop_running_trainers = True
        raise
    finally:
        if async_trainer is not None:
            async_trainer.close(stop_running=stop_running_trainers)
        progress.close()

    return now_seed, TASK_ENV.suc


def parse_args_and_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default='policy/ACT/deploy_policy.yml')
    parser.add_argument("--train_config_name", type=str, default="robotwin_train")
    parser.add_argument("--task_name", type=str, default='adjust_bottle')
    parser.add_argument("--task_config", type=str, default='demo_clean')
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    parser.add_argument("--save_root", type=str, default="/mnt/data/jiaxin/lingbotva/eval_policy_rollout/")
    parser.add_argument("--test_num", type=int, default=100)
    parser.add_argument("--port", type=int, default=1106, help='remote policy socket port.')
    parser.add_argument("--websocket_infer_timeout", type=float, default=300, help="seconds to wait for one websocket inference/reload response")
    parser.add_argument(
        "--safe_detector_config",
        type=str,
        default="/home/jiaxin/src/SAFE/logs/lingbotva_robotwin_latent_pair/lstm/lingbotva_latent_pair-default-lstm-lstm/20260829/002639/config.yaml",
    )
    parser.add_argument(
        "--safe_detector_ckpt",
        type=str,
        default="/home/jiaxin/src/SAFE/logs/lingbotva_robotwin_latent_pair/lstm/lingbotva_latent_pair-default-lstm-lstm/20260830/210602/model_final.ckpt",
    )
    parser.add_argument("--safe_detector_threshold", type=float, default=0.998969)
    parser.add_argument("--safe_detector_token_idx_rel", type=str, default=None)
    parser.add_argument("--safe_detector_device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--safe_vae_config_name", type=str, default="robotwin")
    parser.add_argument("--safe_vae_model_path", type=str, default=None)
    parser.add_argument("--safe_vae_device", type=str, default="auto")
    parser.add_argument(
        "--max_no_progress_replans",
        type=int,
        default=3,
        help="abort the current episode after this many consecutive replans execute zero env steps",
    )
    parser.add_argument("--online_update_mode", type=str, default="buffer_only", choices=["buffer_only", "remote", "subprocess"])
    parser.add_argument("--resume_online_eval", action="store_true", default=False, help="resume online eval counters, buffers, metrics and visualization numbering from save_root/stseed-*")

    # 数据配置
    parser.add_argument("--policy_buffer_capacity", type=int, default=512, help="policy replay buffer capacity")
    parser.add_argument("--policy_min_train_samples", type=int, default=32, help="minimum policy replay samples before training")
    parser.add_argument("--policy_preload_online_buffer_paths", nargs="*", default=None, help="policy dirs/files/globs to preload")
    parser.add_argument("--policy_preload_online_buffer_count", type=int, default=None, help="number of policy samples loaded from previous replay buffers")
    parser.add_argument("--train_online_buffer_path", type=str, default=None, help="temporary override for all subprocess training buffer paths")
    parser.add_argument("--train_collect_same_buffer", action="store_true", default=False, help="use the collected rollout online_buffers for subprocess training, ignoring train_online_buffer_path overrides")
    
    # 模型训练
    parser.add_argument("--policy_online_train_steps", type=int, default=200, help="policy online train steps per replay update")
    parser.add_argument("--policy_online_train_batch_size", type=int, default=1, help="policy online train batch size")
    parser.add_argument("--online_train_request_timeout", type=float, default=86400, help="seconds to wait for one async online train request")
    parser.add_argument("--prestart_online_trainers", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stop_train_daemon_after_request", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--online_train_daemon_stop_timeout", type=float, default=300)
    parser.add_argument("--max_online_updates", type=int, default=100, help="online data buffer flush limit")
    parser.add_argument("--success_ratio_threshold", type=float, default=0.9, help="policy匹配成功率阈值，达到则停止评估")
    parser.add_argument("--push_online_checkpoint", action=argparse.BooleanOptionalAction, default=True)
       
    # 是否续训
    parser.add_argument("--policy_reset_train_state_each_request", action="store_true", default=False)
    parser.add_argument("--policy_reset_step_each_request", action="store_true", default=False)

    # 硬件和端口
    parser.add_argument("--policy_train_ngpu", type=int, default=2)
    parser.add_argument("--policy_train_cuda_visible_devices", type=str, default="2,3")
    parser.add_argument("--policy_train_master_port", type=int, default=29603)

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

    for key in [
        "task_name",
        "task_config",
        "port",
        "save_root",
        "test_num",
        "websocket_infer_timeout",
        "resume_online_eval",
        "policy_buffer_capacity",
        "policy_min_train_samples",
        "policy_online_train_steps",
        "policy_online_train_batch_size",
        "online_train_request_timeout",
        "prestart_online_trainers",
        "stop_train_daemon_after_request",
        "online_train_daemon_stop_timeout",
        "policy_preload_online_buffer_paths",
        "train_online_buffer_path",
        "train_collect_same_buffer",
        "policy_preload_online_buffer_count",
        "max_online_updates",
        "success_ratio_threshold",
        "online_update_mode",
        "train_config_name",
        "policy_train_ngpu",
        "policy_train_cuda_visible_devices",
        "policy_train_master_port",
        "push_online_checkpoint",
        "safe_detector_config",
        "safe_detector_ckpt",
        "safe_detector_threshold",
        "safe_detector_token_idx_rel",
        "safe_detector_device",
        "safe_vae_config_name",
        "safe_vae_model_path",
        "safe_vae_device",
        "max_no_progress_replans",
    ]:
        config[key] = getattr(args, key)

    return config


if __name__ == "__main__":
    if os.environ.get("RUN_SAPIEN_RENDER_SMOKE_TEST", "0") == "1":
        try:
            Sapien_TEST()
        except Exception as exc:
            print(f"[SAPIEN] smoke test failed, continuing with rollout: {exc}")
    usr_args = parse_args_and_config()
    main(usr_args)
