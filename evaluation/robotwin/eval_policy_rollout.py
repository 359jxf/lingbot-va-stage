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

lingbot_root = Path(__file__).resolve().parents[2]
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
from evaluation.robotwin.stack_stage import StackStageOracle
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
from evaluation.robotwin.online_comparator import (
    DEFAULT_DINO_CHECKPOINT,
    DEFAULT_LATENT_VAE_PATH,
    OnlineDinoComparator,
    OnlineDinoMotionComparator,
    OnlineDinoSpatialPatchComparator,
    OnlineFlowComparator,
    OnlineLatentComparator,
)
from evaluation.robotwin.online_rollout_utils import (
    OnlineDataBuffer,
    OnlineEvalStats,
    action_steps_to_tensor,
    execute_action_chunk,
    infer_online_eval_resume_state,
    normalize_video_frames,
    pred_frames_to_obs_sequence,
    summarize_compare,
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


def _update_progress_postfix(progress, stats, policy_metrics=None, idm_metrics=None):
    policy_metrics = policy_metrics or {}
    idm_metrics = idm_metrics or {}
    progress.set_postfix({
        "task_sr": f"{stats.task_success}/{max(1, stats.task_total)}",
        "updates": int(stats.update_count),
        "p_act": _format_progress_loss(policy_metrics.get("action_loss")),
        "p_lat": _format_progress_loss(policy_metrics.get("latent_loss")),
        "idm_act": _format_progress_loss(idm_metrics.get("action_loss")),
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

def add_policy_only_chunk_to_idm_buffer(
    idm_buffer,
    task_name,
    prompt,
    now_seed,
    episode,
    chunk_idx,
    action_shape,
    executed_steps,
    real_obs,
    first,
    succ,
    policy_compare=None,
    policy_action=None,
    policy_video=None,
):
    D, C, W = action_shape
    new_C = C-1 if first else C
    target_shape = (D, new_C, W)
    executed_action = action_steps_to_tensor(executed_steps, target_shape)
    policy_compare = policy_compare or {}
    dino_enabled = bool(policy_compare.get("dino_compare_enabled", False))
    flow_enabled = bool(policy_compare.get("flow_compare_enabled", False))
    spatial_enabled = bool(policy_compare.get("spatial_compare_enabled", False))
    dino_motion_enabled = bool(policy_compare.get("dino_motion_compare_enabled", False))

    idm_buffer.add({
        "task": task_name,
        "prompt": prompt,
        "seed": now_seed,
        "episode": episode,
        "chunk": chunk_idx,
        "policy_action": np.asarray(policy_action) if policy_action is not None else None,
        "policy_video": list(policy_video) if policy_video is not None else None,
        "policy_observations": real_obs,
        "policy_executed_steps": np.asarray(executed_steps),
        "idm_action": None,
        "idm_observations": None,
        "idm_executed_steps": None,
        "executed_action": executed_action,
        "real_video": real_obs,
        "policy_dino_consistent_prob": policy_compare.get("dino_consistent_prob") if dino_enabled else None,
        "policy_dino_inconsistent_prob": policy_compare.get("dino_inconsistent_prob") if dino_enabled else None,
        "policy_dino_mismatch_pred_index": policy_compare.get("dino_mismatch_pred_index") if dino_enabled else None,
        "policy_flow_mismatch_pred_index": policy_compare.get("flow_mismatch_pred_index") if flow_enabled else None,
        "policy_flow_angle_wasserstein": policy_compare.get("flow_angle_wasserstein") if flow_enabled else None,
        "policy_flow_insufficient_motion": policy_compare.get("flow_insufficient_motion") if flow_enabled else None,
        "policy_spatial_mismatch_pred_index": policy_compare.get("spatial_mismatch_pred_index") if spatial_enabled else None,
        "policy_spatial_moved_semantic_score_max": policy_compare.get("spatial_moved_semantic_score_max") if spatial_enabled else None,
        "policy_spatial_cycle_moved_semantic_score_max": policy_compare.get("spatial_cycle_moved_semantic_score_max") if spatial_enabled else None,
        "policy_spatial_strong_count": policy_compare.get("spatial_strong_count") if spatial_enabled else None,
        "policy_spatial_weak_count": policy_compare.get("spatial_weak_count") if spatial_enabled else None,
        "policy_dino_motion_mismatch_pred_index": policy_compare.get("dino_motion_mismatch_pred_index") if dino_motion_enabled else None,
        "policy_dino_motion_first_mismatch_frame": policy_compare.get("dino_motion_first_mismatch_frame") if dino_motion_enabled else None,
        "policy_dino_motion_first_mismatch_window": policy_compare.get("dino_motion_first_mismatch_window") if dino_motion_enabled else None,
        "policy_dino_motion_valid_track_count": policy_compare.get("dino_motion_valid_track_count") if dino_motion_enabled else None,
        "policy_dino_motion_conflict_entity_ratio": policy_compare.get("dino_motion_conflict_entity_ratio") if dino_motion_enabled else None,
        "policy_dino_motion_unmatched_cross_bad_count": policy_compare.get("dino_motion_unmatched_cross_bad_count") if dino_motion_enabled else None,
        "dino_match_threshold": policy_compare.get("dino_match_threshold") if dino_enabled else None,
        "policy_mismatch": bool(policy_compare.get("mismatch", False)),
        "policy_dino_mismatch": bool(policy_compare.get("dino_mismatch", False)) if dino_enabled else None,
        "policy_flow_mismatch": bool(policy_compare.get("flow_mismatch", False)) if flow_enabled else None,
        "policy_spatial_mismatch": bool(policy_compare.get("spatial_mismatch", False)) if spatial_enabled else None,
        "policy_dino_motion_mismatch": bool(policy_compare.get("dino_motion_mismatch", False)) if dino_motion_enabled else None,
        "idm_mismatch": False,
        "idm_dino_mismatch": False,
        "idm_flow_mismatch": False,
        "idm_spatial_mismatch": False,
        "idm_dino_motion_mismatch": False,
        "policy_dino_compare_history": policy_compare.get("dino_compare_history") if dino_enabled else None,
        "policy_flow_compare_history": policy_compare.get("flow_compare_history") if flow_enabled else None,
        "policy_spatial_compare_history": policy_compare.get("spatial_compare_history") if policy_compare.get("spatial_compare_enabled", False) else None,
        "policy_dino_motion_compare_history": policy_compare.get("dino_motion_compare_history") if dino_motion_enabled else None,
        "idm_dino_compare_history": None,
        "idm_flow_compare_history": None,
        "idm_spatial_compare_history": None,
        "idm_dino_motion_compare_history": None,
        "env_success": succ,
    })

    return executed_action


def _format_compare_enabled_tag(compare_summary, role_label):
    compare_summary = compare_summary or {}
    parts = []
    dino_enabled = bool(compare_summary.get("dino_compare_enabled", False))
    flow_enabled = bool(compare_summary.get("flow_compare_enabled", False))
    spatial_enabled = bool(compare_summary.get("spatial_compare_enabled", False))
    dino_motion_enabled = bool(compare_summary.get("dino_motion_compare_enabled", False))
    latent_enabled = bool(compare_summary.get("latent_compare_enabled", False))
    if dino_enabled:
        if compare_summary.get("dino_mismatch") is True:
            parts.append(f"{role_label} dino mismatch")
        elif compare_summary.get("dino_mismatch") is False:
            parts.append(f"{role_label} dino match")
        else:
            parts.append(f"{role_label} dino unknown")
    if flow_enabled:
        if compare_summary.get("flow_mismatch") is True:
            parts.append(f"{role_label} flow mismatch")
        elif compare_summary.get("flow_mismatch") is False:
            parts.append(f"{role_label} flow match")
        else:
            parts.append(f"{role_label} flow unknown")
    if spatial_enabled:
        if compare_summary.get("spatial_mismatch") is True:
            parts.append(f"{role_label} spatial mismatch")
        elif compare_summary.get("spatial_mismatch") is False:
            parts.append(f"{role_label} spatial match")
        else:
            parts.append(f"{role_label} spatial unknown")
    if dino_motion_enabled:
        if compare_summary.get("dino_motion_mismatch") is True:
            parts.append(f"{role_label} dino_motion mismatch")
        elif compare_summary.get("dino_motion_mismatch") is False:
            parts.append(f"{role_label} dino_motion match")
        else:
            parts.append(f"{role_label} dino_motion unknown")
    if latent_enabled:
        if compare_summary.get("latent_mismatch") is True:
            parts.append(f"{role_label} latent mismatch")
        elif compare_summary.get("latent_mismatch") is False:
            parts.append(f"{role_label} latent match")
        else:
            parts.append(f"{role_label} latent unknown")
    if not parts:
        parts.append(f"{role_label} no comparator")
    return " | ".join(parts)


def _format_compare_log(compare_summary, role_label):
    compare_summary = compare_summary or {}
    fields = [f"[{role_label}]"]
    if compare_summary.get("dino_compare_enabled", False):
        fields.extend([
            f"dino_label={compare_summary.get('dino_label_name')}",
            f"dino_consistent_prob={compare_summary.get('dino_consistent_prob')}",
            f"dino_inconsistent_prob={compare_summary.get('dino_inconsistent_prob')}",
            f"dino_mismatch={compare_summary.get('dino_mismatch')}",
            f"dino_mismatch_pred_index={compare_summary.get('dino_mismatch_pred_index')}",
        ])
    if compare_summary.get("flow_compare_enabled", False):
        fields.extend([
            f"flow_angle_wasserstein={compare_summary.get('flow_angle_wasserstein')}",
            f"flow_insufficient_motion={compare_summary.get('flow_insufficient_motion')}",
            f"flow_mismatch={compare_summary.get('flow_mismatch')}",
            f"flow_mismatch_pred_index={compare_summary.get('flow_mismatch_pred_index')}",
        ])
    if compare_summary.get("spatial_compare_enabled", False):
        fields.extend([
            f"spatial_moved_semantic_score_max={compare_summary.get('spatial_moved_semantic_score_max')}",
            f"spatial_cycle_moved_semantic_score_max={compare_summary.get('spatial_cycle_moved_semantic_score_max')}",
            f"spatial_strong_count={compare_summary.get('spatial_strong_count')}",
            f"spatial_weak_count={compare_summary.get('spatial_weak_count')}",
            f"spatial_mismatch={compare_summary.get('spatial_mismatch')}",
            f"spatial_mismatch_pred_index={compare_summary.get('spatial_mismatch_pred_index')}",
        ])
    if compare_summary.get("dino_motion_compare_enabled", False):
        fields.extend([
            f"dino_motion_mismatch={compare_summary.get('dino_motion_mismatch')}",
            f"dino_motion_mismatch_pred_index={compare_summary.get('dino_motion_mismatch_pred_index')}",
            f"dino_motion_first_mismatch_frame={compare_summary.get('dino_motion_first_mismatch_frame')}",
            f"dino_motion_first_mismatch_window={compare_summary.get('dino_motion_first_mismatch_window')}",
            f"dino_motion_valid_track_count={compare_summary.get('dino_motion_valid_track_count')}",
            f"dino_motion_conflict_entity_ratio={compare_summary.get('dino_motion_conflict_entity_ratio')}",
            f"dino_motion_unmatched_cross_bad_count={compare_summary.get('dino_motion_unmatched_cross_bad_count')}",
        ])
    if compare_summary.get("latent_compare_enabled", False):
        fields.extend([
            f"latent_cosine_similarity={compare_summary.get('latent_cosine_similarity')}",
            f"latent_threshold={compare_summary.get('latent_threshold')}",
            f"latent_mismatch={compare_summary.get('latent_mismatch')}",
            f"latent_mismatch_pred_index={compare_summary.get('latent_mismatch_pred_index')}",
        ])
    fields.append(f"combined_mismatch={compare_summary.get('mismatch')}")
    fields.append(f"combined_mismatch_pred_index={compare_summary.get('mismatch_pred_index')}")
    return " ".join(fields)


def get_policy_action_condition_for_idm(policy_action, mismatch_pred_index):
    if policy_action is None or mismatch_pred_index is None:
        return None
    action = np.asarray(policy_action)
    if action.ndim != 3 or action.shape[2] <= 0:
        return None
    if action.shape[2] % 4 != 0:
        raise ValueError(f"policy action width must be divisible by 4, got shape={action.shape}")

    steps_per_key_frame = action.shape[2] // 4
    condition_step_index = int(mismatch_pred_index) * steps_per_key_frame - 1
    if condition_step_index < 0:
        return None

    total_steps = action.shape[1] * action.shape[2]
    condition_step_index = min(condition_step_index, total_steps - 1)
    frame_idx = condition_step_index // action.shape[2]
    action_idx = condition_step_index % action.shape[2]
    return action[:, frame_idx, action_idx].reshape(-1).astype(np.float32)


def pad_policy_cache_inputs(obs_list, executed_steps, target_shape, obs_per_frame=4):
    """Pad policy KV-cache update inputs to the smallest valid temporal x."""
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

    # 连接策略模型和idm模型
    websocket_infer_timeout = usr_args.get("websocket_infer_timeout", 900)
    policy_model = WebsocketClientPolicy(
        host="127.0.0.1",
        port=usr_args['port'],
        request_timeout=websocket_infer_timeout,
        role="policy",
    )
    idm_port = usr_args.get("idm_port", usr_args["port"])
    if idm_port == usr_args["port"]:
        print(
            "\033[93mWarning:\033[0m idm_port is the same as policy port. "
            "This only works if the server isolates state per connection."
        )
    idm_model = WebsocketClientPolicy(
        host="127.0.0.1",
        port=idm_port,
        request_timeout=websocket_infer_timeout,
        role="idm",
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
                            idm_model,
                            st_seed,
                            test_num=test_num,
                            video_size=video_size,
                            instruction_type=instruction_type,
                            usr_args=usr_args)


def online_eval_and_collect(task_name,
                            TASK_ENV,
                            args,
                            policy_model,
                            idm_model,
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
    5.重置远端 Policy/IDM 模型状态；
    6.单 episode 内循环执行动作块：
      Policy 预测动作 + 未来想象视频；
      执行动作块，用 DINO 一致性分类器校验真实画面与预测画面是否匹配；
      匹配正常：继续用 Policy 预测，缓存轨迹；
      画面不匹配：切换 IDM 模型基于剩余预测帧重新规划动作兜底；
    7.每轮 episode 结束，拼接真实 + 预测画面生成对比视频；
    8.实时更新成功率指标 JSON；
    9.缓存满则落盘轨迹数据，达到更新次数上限退出；
    10.全部测试结束，落地剩余缓存数据。
    """
    usr_args = usr_args or {}
    if (usr_args.get("stage_oracle") or usr_args.get("track_stack_stages")) and task_name != "stack_blocks_two":
        raise ValueError("--stage-oracle currently supports stack_blocks_two")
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
    idm_buffer_capacity = int(usr_args.get("idm_buffer_capacity"))
    max_online_updates = int(usr_args.get("max_online_updates", 1))
    policy_buffer = OnlineDataBuffer("policy", policy_buffer_capacity)
    idm_buffer = OnlineDataBuffer("idm", idm_buffer_capacity)
    buffer_dir = save_root / "online_buffers"
    policy_preload_paths = usr_args.get("policy_preload_online_buffer_paths")
    idm_preload_paths = usr_args.get("idm_preload_online_buffer_paths")
    policy_preload_count = int(usr_args.get("policy_preload_online_buffer_count")) if usr_args.get("policy_preload_online_buffer_count") is not None else policy_buffer_capacity
    idm_preload_count = int(usr_args.get("idm_preload_online_buffer_count")) if usr_args.get("idm_preload_online_buffer_count") is not None else idm_buffer_capacity

    if resume_online_eval:
        policy_resume_path = buffer_dir / policy_buffer.index_buffer_name
        idm_resume_path = buffer_dir / idm_buffer.index_buffer_name
        policy_preloaded = policy_buffer.load_resume(policy_resume_path, max_samples=policy_preload_count)
        idm_preloaded = idm_buffer.load_resume(idm_resume_path, max_samples=idm_preload_count)
        policy_buffer.set_next_episode_index(TASK_ENV.test_num)
        idm_buffer.set_next_episode_index(TASK_ENV.test_num)
    else:
        policy_preloaded = policy_buffer.load(policy_preload_paths, count_as_new=True, max_samples=policy_preload_count)
        idm_preloaded = idm_buffer.load(idm_preload_paths, count_as_new=True, max_samples=idm_preload_count)
    policy_buffer.dump_latest(buffer_dir)
    idm_buffer.dump_latest(buffer_dir)
    print(
        f"[online_buffer] {'resumed' if resume_online_eval else 'preloaded'} policy/idm samples: "
        f"{policy_preloaded}/{idm_preloaded}; "
        f"buffer sizes: {len(policy_buffer)}/{len(idm_buffer)}; "
        f"new episode start indexes(policy/idm): "
        f"{policy_buffer.new_episode_start_index}/{idm_buffer.new_episode_start_index}"
    )
    stats = OnlineEvalStats(
        task_success=TASK_ENV.suc,
        task_total=TASK_ENV.test_num,
        policy_rollout_ok=int(resume_state["policy_rollout_ok"]) if resume_state else 0,
        policy_rollout_total=int(resume_state["policy_rollout_total"]) if resume_state else 0,
        idm_rollout_ok=int(resume_state["idm_rollout_ok"]) if resume_state else 0,
        idm_rollout_total=int(resume_state["idm_rollout_total"]) if resume_state else 0,
        update_count=int(resume_state["update_count"]) if resume_state else 0,
    ) # 全局统计计数器（匹配成功、不匹配、成功任务等）
    # buffer_only模式：仅缓存落盘，不发起远程在线训练更新
    if usr_args.get("online_update_mode", "buffer_only") == "buffer_only":
        print(
            "\033[93mOnline update request disabled:\033[0m buffers will be dumped to disk; "
            "set --online_update_mode remote or subprocess when the update backend is ready."
        )

    # dino空间位置一致性校验器
    use_dino_comparator = bool(usr_args.get("use_dino_comparator"))
    use_flow_comparator = bool(usr_args.get("use_flow_comparator"))
    use_spatial_comparator = bool(usr_args.get("use_spatial_comparator"))
    use_dino_motion_comparator = bool(usr_args.get("use_dino_motion_comparator"))
    use_latent_comparator = bool(usr_args.get("use_latent_comparator"))
    dino_comparator = None
    flow_comparator = None
    spatial_comparator = None
    dino_motion_comparator = None
    latent_comparator = None
    if use_dino_comparator:
        dino_checkpoint = Path(usr_args.get("dino_classifier_checkpoint") or DEFAULT_DINO_CHECKPOINT)
        dino_match_threshold = float(usr_args.get("dino_match_threshold", 0.5))
        dino_comparator = OnlineDinoComparator(
            checkpoint_path=dino_checkpoint,
            consistent_threshold=dino_match_threshold,
        )
        print(f"\033[94mDINO consistency checkpoint:\033[0m {dino_comparator.checkpoint_path}")
        print(f"\033[94mDINO consistency threshold:\033[0m {dino_match_threshold}")
    else:
        dino_match_threshold = None
        print("\033[93mDINO comparator disabled:\033[0m use_dino_comparator=False")

    if use_latent_comparator:
        from evaluation.robotwin.online_comparator import LatentVaeEncoder

        latent_vae_encoder = LatentVaeEncoder(
            config_name=usr_args.get("latent_vae_config_name", "robotwin"),
            model_path=usr_args.get("latent_vae_model_path") or str(DEFAULT_LATENT_VAE_PATH),
            device=usr_args.get("latent_vae_device", "auto"),
        )
        latent_comparator = OnlineLatentComparator(
            latent_vae_encoder,
            cosine_threshold=float(usr_args.get("latent_residential_thr", 0.5)),
        )
        print(
            f"\033[94mLatent comparator enabled:\033[0m "
            f"threshold={latent_comparator.cosine_threshold}"
        )
    else:
        print("\033[93mLatent comparator disabled:\033[0m use_latent_comparator=False")

    # 光流动态信息一致性校验器
    flow_save_dir = None
    if use_flow_comparator:
        if usr_args.get("save_flow_images", False):
            flow_save_dir = save_root / "flow_debug" / task_name
            flow_save_dir.mkdir(parents=True, exist_ok=True)
        flow_comparator = OnlineFlowComparator(
            save_img_dir=flow_save_dir,
            # fail_on_insufficient=True
        )
        print(f"\033[94mFlow debug images:\033[0m {flow_save_dir}")
    else:
        print("\033[93mFlow comparator disabled:\033[0m use_flow_comparator=False")

    # DINO patch token空间位置一致性校验器
    if use_spatial_comparator:
        spatial_threshold_path = usr_args.get("spatial_threshold_path")
        spatial_comparator = OnlineDinoSpatialPatchComparator(
            threshold_path=spatial_threshold_path,
            score_thr=float(usr_args.get("spatial_score_thr", 0.1)),
            sim_thr=float(usr_args.get("spatial_sim_thr", 0.45)),
            same_pos_max=float(usr_args.get("spatial_same_pos_max", 0.2)),
            disp_thr=float(usr_args.get("spatial_disp_thr", 0.2)),
            min_count=int(usr_args.get("spatial_min_count", 2)),
            cycle_required=bool(usr_args.get("spatial_cycle_required", False)),
            topk=int(usr_args.get("spatial_topk", 20)),
            window_size=int(usr_args.get("spatial_window_size", 5)),
            window_stride=int(usr_args.get("spatial_window_stride", 1)),
            min_window_frames=int(usr_args.get("spatial_min_window_frames", 3)),
            window_bad_count=int(usr_args.get("spatial_window_bad_count", 3)),
            ignore_first=int(usr_args.get("spatial_ignore_first", 0)),
        )
        print(f"\033[94mDINO spatial threshold path:\033[0m {spatial_threshold_path}")
        print(f"\033[94mDINO spatial strong threshold:\033[0m {spatial_comparator.strong_threshold}")
        print(f"\033[94mDINO spatial weak threshold:\033[0m {spatial_comparator.weak_threshold}")
        print(f"\033[94mDINO spatial window config:\033[0m window_size={spatial_comparator.window_size} window_stride={spatial_comparator.window_stride} min_window_frames={spatial_comparator.min_window_frames} window_bad_count={spatial_comparator.window_bad_count} ignore_first={spatial_comparator.ignore_first}")
    else:
        print("\033[93mDINO spatial comparator disabled:\033[0m use_spatial_comparator=False")

    # DINO semantic entity motion consistency comparator
    if use_dino_motion_comparator:
        dino_motion_comparator = OnlineDinoMotionComparator(
            image_size=int(usr_args.get("dino_motion_image_size", 448)),
            track_sim_thr=float(usr_args.get("dino_motion_track_sim_thr", 0.70)),
            temporal_search_radius=float(usr_args.get("dino_motion_temporal_search_radius", 3.0)),
            entity_feature_sim_thr=float(usr_args.get("dino_motion_entity_feature_sim_thr", 0.6)),
            min_entity_patches=int(usr_args.get("dino_motion_min_entity_patches", 10)),
            entity_track_sim_thr=float(usr_args.get("dino_motion_entity_track_sim_thr", 0.6)),
            entity_track_radius=float(usr_args.get("dino_motion_entity_track_radius", 5.0)),
            entity_track_area_ratio=float(usr_args.get("dino_motion_entity_track_area_ratio", 0.4)),
            min_motion_cells=float(usr_args.get("dino_motion_min_motion_cells", 0.75)),
            motion_cos_thr=float(usr_args.get("dino_motion_motion_cos_thr", 0.1)),
            mag_ratio_thr=float(usr_args.get("dino_motion_mag_ratio_thr", 0.0)),
            min_valid_tracks=int(usr_args.get("dino_motion_min_valid_tracks", 1)),
            max_conflict_ratio=float(usr_args.get("dino_motion_max_conflict_ratio", 0.5)),
            unmatched_cross_bad_frames=int(usr_args.get("dino_motion_unmatched_cross_bad_frames", 2)),
            window_size=int(usr_args.get("dino_motion_window_size", 3)),
            window_stride=int(usr_args.get("dino_motion_window_stride", 1)),
            min_window_frames=int(usr_args.get("dino_motion_min_window_frames", 2)),
            window_bad_count=int(usr_args.get("dino_motion_window_bad_count", 2)),
        )
        print(f"\033[94mDINO motion device:\033[0m {dino_motion_comparator.device}")
        print(f"\033[94mDINO motion config:\033[0m {vars(dino_motion_comparator.args)}")
    else:
        print("\033[93mDINO motion comparator disabled:\033[0m use_dino_motion_comparator=False")

    progress = tqdm(
        total=max_online_updates,
        desc=f"{task_name} online_eval",
        dynamic_ncols=True,
        leave=True,
        file=sys.__stdout__,
    )
    last_policy_train_metrics = {}
    last_idm_train_metrics = {}
    _update_progress_postfix(progress, stats, last_policy_train_metrics, last_idm_train_metrics)
    async_trainer = None
    if usr_args.get("online_update_mode", "buffer_only") == "subprocess":
        async_trainer = AsyncOnlineTrainer(policy_model, idm_model, save_root, stats, usr_args)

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
            if completed_info.get("idm_update"):
                completed_idm_metrics = _extract_train_metrics(completed_info.get("idm_update"))
                if completed_idm_metrics:
                    last_idm_train_metrics = completed_idm_metrics

            # 每轮任务前先触发训练。subprocess模式只提交后台训练，不阻塞eval。
            if async_trainer is not None:
                update_info = async_trainer.maybe_submit(policy_buffer, idm_buffer)
            else:
                update_info = flush_buffers_if_full(
                    policy_model,
                    idm_model,
                    policy_buffer,
                    idm_buffer,
                    save_root,
                    stats,
                    usr_args,
                )
            if isinstance(update_info, dict):
                if update_info.get("policy_update"):
                    policy_metrics = _extract_train_metrics(update_info.get("policy_update"))
                    if policy_metrics:
                        last_policy_train_metrics = policy_metrics
                if update_info.get("idm_update"):
                    idm_metrics = _extract_train_metrics(update_info.get("idm_update"))
                    if idm_metrics:
                        last_idm_train_metrics = idm_metrics
            _update_progress_postfix(progress, stats, last_policy_train_metrics, last_idm_train_metrics)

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

            full_obs_list = []
            gen_video_list = []
            comparison_chunks = []
            full_action_history = []

            track_stages = usr_args.get("stage_oracle") or usr_args.get("track_stack_stages")
            stage_oracle = StackStageOracle(TASK_ENV) if track_stages else None
            stage_observer = stage_oracle.observe_action if stage_oracle is not None else None
            stage_trace = []
            initial_obs = TASK_ENV.get_obs()
            init_eef_pose = initial_obs['endpose']['left_endpose'] + \
                [initial_obs['endpose']['left_gripper']] + \
                initial_obs['endpose']['right_endpose'] + \
                [initial_obs['endpose']['right_gripper']]
            init_eef_pose = np.array(init_eef_pose, dtype=np.float64)
            

            first = True # 是否首帧
            chunk_idx = 0
            # 开始逐chunk预测
            while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
                current_obs = format_obs(TASK_ENV.get_obs(), prompt)

                stage_fields = {}
                if stage_oracle is not None:
                    stage_id = stage_oracle.stage_id()
                    if usr_args.get("stage_oracle"):
                        stage_fields["stage_id"] = stage_id
                    stage_trace.append(stage_id)
                    print(f"[stage][chunk={chunk_idx}] stage_id={stage_id}", flush=True)
                ret = policy_model.infer(dict(
                    obs=current_obs,
                    prompt=prompt,
                    decode_latent=True,
                    **stage_fields,
                ))
                action = ret["action"]
                video = ret.get("video")
                raw_pred_latents = ret.get("latents", ret.get("latent"))
                action_shape = action.shape
                D,C,W = action_shape
                frame_length = C * (C-1 if first else C) + 1

                raw_pred_frames = normalize_video_frames(video)
                if raw_pred_frames:
                    
                    raw_pred_frames = align_seq_length(raw_pred_frames, frame_length)
                pred_frames = pred_frames_to_obs_sequence(raw_pred_frames, current_obs)
                pred_latents = []
                if raw_pred_latents is not None:
                    pred_latents = OnlineLatentComparator.split_latents(raw_pred_latents, frame_length)
                elif latent_comparator is not None:
                    raise ValueError(
                        "Latent comparator is enabled, but policy_model.infer() returned neither "
                        "'latents' nor 'latent'."
                    )
                if raw_pred_frames:
                    gen_video_list.append(np.asarray(raw_pred_frames))

                stats.policy_rollout_total += 1
                start_idx = 1 if first else 0

                if dino_comparator is not None:
                    dino_comparator.reset(tag=f"episode_{TASK_ENV.test_num:04d}_chunk_{chunk_idx:04d}_policy")
                if flow_comparator is not None:
                    flow_comparator.reset(tag=f"episode_{TASK_ENV.test_num:04d}_chunk_{chunk_idx:04d}_policy")
                if spatial_comparator is not None:
                    spatial_comparator.reset(tag=f"episode_{TASK_ENV.test_num:04d}_chunk_{chunk_idx:04d}_policy")
                if dino_motion_comparator is not None:
                    dino_motion_comparator.reset(tag=f"episode_{TASK_ENV.test_num:04d}_chunk_{chunk_idx:04d}_policy")
                if latent_comparator is not None:
                    latent_comparator.reset(tag=f"episode_{TASK_ENV.test_num:04d}_chunk_{chunk_idx:04d}_policy")

                policy_exec = execute_action_chunk(
                    TASK_ENV,
                    action,
                    init_eef_pose,
                    prompt,
                    format_obs,
                    start_frame_idx=start_idx,
                    dino_comparator=dino_comparator,
                    flow_comparator=flow_comparator,
                    spatial_comparator=spatial_comparator,
                    dino_motion_comparator=dino_motion_comparator,
                    latent_comparator=latent_comparator,
                    pred_frames=pred_frames,
                    pred_latents=pred_latents,
                    stop_on_mismatch=True,
                    mismatch_log_prefix=f"\033[96m[policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}]\033[0m",
                    rollout_log_prefix=f"[rollout][policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}]",
                    action_observer=stage_observer,
                )
                full_obs_list.extend(policy_exec["key_frame_list"])
                full_action_history.extend(policy_exec["executed_steps"])
                policy_compare_summary = summarize_compare(policy_exec)

                if not policy_exec["mismatch"] or policy_exec["mismatch_pred_index"]>=frame_length-1:# 如果在最后一帧不匹配还是算作成功，因为idm模型无法从仅剩的一帧中推理动作
                    executed_action = add_policy_only_chunk_to_idm_buffer(
                        idm_buffer=idm_buffer,
                        task_name=task_name,
                        prompt=prompt,
                        now_seed=now_seed,
                        episode=TASK_ENV.test_num,
                        chunk_idx=chunk_idx,
                        action_shape=action_shape,
                        executed_steps=policy_exec["executed_steps"],
                        real_obs= policy_exec["key_frame_list"],
                        first=first,
                        succ=policy_exec["env_success"],
                        policy_compare=policy_compare_summary,
                        policy_action=action,
                        policy_video=pred_frames,
                    )
                    
                    stats.policy_rollout_ok += 1
                    real_chunk =  policy_exec["key_frame_list"]
                    imagined_chunk = raw_pred_frames
                    comparison_chunks.append({
                        "real_obs": real_chunk,
                        "imagined_video": imagined_chunk,
                    })

                    msg = (
                        f"\033[92m[{_format_compare_enabled_tag(policy_compare_summary, 'policy')}]\033[0m "
                        f"{_format_compare_log(policy_compare_summary, 'policy')} "
                        f"first={first}, real_chunk length={len(real_chunk)}, imagined_chunk length={len(imagined_chunk)}, "
                        f"raw action length={len(policy_exec['executed_steps'])}, action shape={executed_action.shape}"
                    )
                    print(msg)

                    if policy_exec["env_success"]:
                        succ = True
                        break
                        
                    if policy_exec["key_frame_list"]:
                        # 这时候policy的预测动作一定是全做完的状态
                        D, C, W = action_shape
                        new_C = C-1 if first else C
                        target_shape = (D, new_C, W)

                        cache_obs, updated_action = pad_policy_cache_inputs(
                            policy_exec["key_frame_list"][1:],
                            policy_exec["executed_steps"],
                            target_shape,
                        )
                        print(
                            f"[policy_kv_cache][policy] raw_obs={len(policy_exec['key_frame_list'][1:])} "
                            f"raw_steps={len(policy_exec['executed_steps'])} padded_obs={len(cache_obs)} "
                            f"state_shape={updated_action.shape}",
                            flush=True,
                        )
                        # 更新policy模型的KV缓存
                        policy_model.infer(dict(
                            obs=cache_obs,
                            state=updated_action,
                            compute_kv_cache=True,
                            **stage_fields,
                        ))
                    first = False
                    chunk_idx += 1
                    continue

                mismatch_pred_index = policy_exec["mismatch_pred_index"] or 0
                current_obs = format_obs(TASK_ENV.get_obs(), prompt)
                remaining_pred_frames = list(pred_frames[mismatch_pred_index:]) if pred_frames else []
                if remaining_pred_frames:
                    remaining_pred_frames[0] = current_obs
                pad_frames = [remaining_pred_frames[-1] for _ in range(frame_length - len(remaining_pred_frames))] if remaining_pred_frames else []
                idm_input_frames = remaining_pred_frames + pad_frames
                idm_action_condition = get_policy_action_condition_for_idm(
                    action,
                    mismatch_pred_index,
                )

                idm_ret = idm_model.infer(dict(
                    obs=idm_input_frames,
                    idm=True,
                    action_condition=idm_action_condition,
                ))
                idm_action = idm_ret["action"]
                # IDM only predicts replacement actions. It does not return a
                # video latent chunk, so keep comparing against the policy's
                # prediction from the mismatch point onward.
                idm_pred_latents = (
                    pred_latents[mismatch_pred_index:]
                    if pred_latents
                    else []
                )
                stats.idm_rollout_total += 1

                if dino_comparator is not None:
                    dino_comparator.reset(tag=f"episode_{TASK_ENV.test_num:04d}_chunk_{chunk_idx:04d}_idm")
                if flow_comparator is not None:
                    flow_comparator.reset(tag=f"episode_{TASK_ENV.test_num:04d}_chunk_{chunk_idx:04d}_idm")
                if spatial_comparator is not None:
                    spatial_comparator.reset(tag=f"episode_{TASK_ENV.test_num:04d}_chunk_{chunk_idx:04d}_idm")
                if dino_motion_comparator is not None:
                    dino_motion_comparator.reset(tag=f"episode_{TASK_ENV.test_num:04d}_chunk_{chunk_idx:04d}_idm")
                if latent_comparator is not None:
                    latent_comparator.reset(tag=f"episode_{TASK_ENV.test_num:04d}_chunk_{chunk_idx:04d}_idm")

                idm_exec = execute_action_chunk(
                    TASK_ENV,
                    idm_action,
                    init_eef_pose,
                    prompt,
                    format_obs,
                    start_frame_idx=1,
                    dino_comparator=dino_comparator,
                    flow_comparator=flow_comparator,
                    spatial_comparator=spatial_comparator,
                    dino_motion_comparator=dino_motion_comparator,
                    latent_comparator=latent_comparator,
                    pred_frames=remaining_pred_frames, # idm动作要和policy的拼起来，在合适的地方停止继续收集观测
                    pred_latents=idm_pred_latents,
                    stop_on_mismatch=bool(usr_args.get("idm_stop_on_mismatch", True)),
                    mismatch_log_prefix=f"\033[95m[idm][episode={TASK_ENV.test_num}][chunk={chunk_idx}]\033[0m",
                    rollout_log_prefix=f"[rollout][idm][episode={TASK_ENV.test_num}][chunk={chunk_idx}]",
                    action_observer=stage_observer,
                )
                idm_compare_summary = summarize_compare(idm_exec)

                full_obs_list.extend(idm_exec["key_frame_list"][1:])
                full_action_history.extend(idm_exec["executed_steps"])

                real_chunk = policy_exec["key_frame_list"] + idm_exec["key_frame_list"][1:]
                imagined_chunk = raw_pred_frames
                comparison_chunks.append({
                    "real_obs": real_chunk,
                    "imagined_video": imagined_chunk,
                })

                D, _, W = action_shape
                new_C = C-1 if first else C
                target_shape = (D, new_C, W)
                combined_steps = policy_exec["executed_steps"] + idm_exec["executed_steps"]
                combined_action = action_steps_to_tensor(combined_steps, target_shape)

                msg = (
                    f"\033[91m[{_format_compare_enabled_tag(policy_compare_summary, 'policy')}]\033[0m "
                    f"{_format_compare_log(policy_compare_summary, 'policy')} "
                    f"\033[91m[{_format_compare_enabled_tag(idm_compare_summary, 'idm')}]\033[0m "
                    f"{_format_compare_log(idm_compare_summary, 'idm')} "
                    f"first={first}, raw policy obs length={len(policy_exec['key_frame_list'])}, "
                    f"raw idm obs length={len(idm_exec['key_frame_list'])}, real_chunk length={len(real_chunk)}, "
                    f"imagined_chunk length={len(imagined_chunk)}, raw policy action length={len(policy_exec['executed_steps'])}, "
                    f"raw idm action length={len(idm_exec['executed_steps'])}, raw action length={len(combined_steps)}, "
                    f"action shape={combined_action.shape}"
                )
                print(msg)

                if not idm_exec["mismatch"]:
                    stats.idm_rollout_ok += 1

                    policy_buffer.add({
                        "task": task_name,
                        "prompt": prompt,
                        "seed": now_seed,
                        "episode": TASK_ENV.test_num,
                        "chunk": chunk_idx,
                        "policy_action": action,
                        "target_action_condition": idm_action_condition,
                        "policy_video": pred_frames,
                        "idm_input_frames": idm_input_frames,
                        "policy_observations":  policy_exec["key_frame_list"],
                        "policy_executed_steps": np.asarray(policy_exec["executed_steps"]),
                        "idm_action": idm_action,
                        "idm_observations": idm_exec["key_frame_list"],
                        "idm_executed_steps": np.asarray(idm_exec["executed_steps"]),
                        "executed_action": np.asarray(combined_action),
                        "real_video": real_chunk,
                        "policy_dino_consistent_prob": policy_compare_summary.get("dino_consistent_prob"),
                        "policy_dino_inconsistent_prob": policy_compare_summary.get("dino_inconsistent_prob"),
                        "policy_dino_mismatch_pred_index": policy_compare_summary.get("dino_mismatch_pred_index"),
                        "policy_flow_mismatch_pred_index": policy_compare_summary.get("flow_mismatch_pred_index"),
                        "policy_flow_angle_wasserstein": policy_compare_summary.get("flow_angle_wasserstein"),
                        "policy_flow_insufficient_motion": policy_compare_summary.get("flow_insufficient_motion"),
                        "policy_spatial_mismatch_pred_index": policy_compare_summary.get("spatial_mismatch_pred_index"),
                        "policy_spatial_moved_semantic_score_max": policy_compare_summary.get("spatial_moved_semantic_score_max"),
                        "policy_spatial_cycle_moved_semantic_score_max": policy_compare_summary.get("spatial_cycle_moved_semantic_score_max"),
                        "policy_spatial_strong_count": policy_compare_summary.get("spatial_strong_count"),
                        "policy_spatial_weak_count": policy_compare_summary.get("spatial_weak_count"),
                        "policy_dino_motion_mismatch_pred_index": policy_compare_summary.get("dino_motion_mismatch_pred_index"),
                        "policy_dino_motion_first_mismatch_frame": policy_compare_summary.get("dino_motion_first_mismatch_frame"),
                        "policy_dino_motion_first_mismatch_window": policy_compare_summary.get("dino_motion_first_mismatch_window"),
                        "policy_dino_motion_valid_track_count": policy_compare_summary.get("dino_motion_valid_track_count"),
                        "policy_dino_motion_conflict_entity_ratio": policy_compare_summary.get("dino_motion_conflict_entity_ratio"),
                        "policy_dino_motion_unmatched_cross_bad_count": policy_compare_summary.get("dino_motion_unmatched_cross_bad_count"),
                        "idm_dino_consistent_prob": idm_compare_summary.get("dino_consistent_prob"),
                        "idm_dino_inconsistent_prob": idm_compare_summary.get("dino_inconsistent_prob"),
                        "idm_dino_mismatch_pred_index": idm_compare_summary.get("dino_mismatch_pred_index"),
                        "idm_flow_mismatch_pred_index": idm_compare_summary.get("flow_mismatch_pred_index"),
                        "idm_flow_angle_wasserstein": idm_compare_summary.get("flow_angle_wasserstein"),
                        "idm_flow_insufficient_motion": idm_compare_summary.get("flow_insufficient_motion"),
                        "idm_spatial_mismatch_pred_index": idm_compare_summary.get("spatial_mismatch_pred_index"),
                        "idm_spatial_moved_semantic_score_max": idm_compare_summary.get("spatial_moved_semantic_score_max"),
                        "idm_spatial_cycle_moved_semantic_score_max": idm_compare_summary.get("spatial_cycle_moved_semantic_score_max"),
                        "idm_spatial_strong_count": idm_compare_summary.get("spatial_strong_count"),
                        "idm_spatial_weak_count": idm_compare_summary.get("spatial_weak_count"),
                        "idm_dino_motion_mismatch_pred_index": idm_compare_summary.get("dino_motion_mismatch_pred_index"),
                        "idm_dino_motion_first_mismatch_frame": idm_compare_summary.get("dino_motion_first_mismatch_frame"),
                        "idm_dino_motion_first_mismatch_window": idm_compare_summary.get("dino_motion_first_mismatch_window"),
                        "idm_dino_motion_valid_track_count": idm_compare_summary.get("dino_motion_valid_track_count"),
                        "idm_dino_motion_conflict_entity_ratio": idm_compare_summary.get("dino_motion_conflict_entity_ratio"),
                        "idm_dino_motion_unmatched_cross_bad_count": idm_compare_summary.get("dino_motion_unmatched_cross_bad_count"),
                        "dino_match_threshold": idm_compare_summary.get("dino_match_threshold"),
                        "policy_mismatch": bool(policy_exec["mismatch"]),
                        "idm_mismatch": bool(idm_exec["mismatch"]),
                        "policy_dino_mismatch": bool(policy_exec.get("dino_mismatch", False)),
                        "policy_flow_mismatch": bool(policy_exec.get("flow_mismatch", False)),
                        "policy_spatial_mismatch": bool(policy_exec.get("spatial_mismatch", False)),
                        "policy_dino_motion_mismatch": bool(policy_exec.get("dino_motion_mismatch", False)),
                        "idm_dino_mismatch": bool(idm_exec.get("dino_mismatch", False)),
                        "idm_flow_mismatch": bool(idm_exec.get("flow_mismatch", False)),
                        "idm_spatial_mismatch": bool(idm_exec.get("spatial_mismatch", False)),
                        "idm_dino_motion_mismatch": bool(idm_exec.get("dino_motion_mismatch", False)),
                        "policy_dino_compare_history": policy_exec.get("dino_compare_history"),
                        "policy_flow_compare_history": policy_exec.get("flow_compare_history"),
                        "policy_spatial_compare_history": policy_exec.get("spatial_compare_history"),
                        "policy_dino_motion_compare_history": policy_exec.get("dino_motion_compare_history"),
                        "idm_dino_compare_history": idm_exec.get("dino_compare_history"),
                        "idm_flow_compare_history": idm_exec.get("flow_compare_history"),
                        "idm_spatial_compare_history": idm_exec.get("spatial_compare_history"),
                        "idm_dino_motion_compare_history": idm_exec.get("dino_motion_compare_history"),
                        "env_success": bool(idm_exec["env_success"]),
                    })

                if idm_action is not None and idm_exec["key_frame_list"] and idm_exec["executed_steps"]:
                    idm_buffer.add({
                        "task": task_name,
                        "prompt": prompt,
                        "seed": now_seed,
                        "episode": TASK_ENV.test_num,
                        "chunk": chunk_idx,
                        "policy_action": action,
                        "target_action_condition": idm_action_condition,
                        "policy_video": pred_frames,
                        "idm_input_frames": idm_input_frames,
                        "policy_observations":  policy_exec["key_frame_list"],
                        "policy_executed_steps": np.asarray(policy_exec["executed_steps"]),
                        "idm_action": idm_action,
                        "idm_observations": idm_exec["key_frame_list"],
                        "idm_executed_steps": np.asarray(idm_exec["executed_steps"]),
                        "executed_action": np.asarray(combined_action),
                        "real_video": real_chunk,
                        "policy_dino_consistent_prob": policy_compare_summary.get("dino_consistent_prob"),
                        "policy_dino_inconsistent_prob": policy_compare_summary.get("dino_inconsistent_prob"),
                        "policy_dino_mismatch_pred_index": policy_compare_summary.get("dino_mismatch_pred_index"),
                        "policy_flow_mismatch_pred_index": policy_compare_summary.get("flow_mismatch_pred_index"),
                        "policy_flow_angle_wasserstein": policy_compare_summary.get("flow_angle_wasserstein"),
                        "policy_flow_insufficient_motion": policy_compare_summary.get("flow_insufficient_motion"),
                        "policy_spatial_mismatch_pred_index": policy_compare_summary.get("spatial_mismatch_pred_index"),
                        "policy_spatial_moved_semantic_score_max": policy_compare_summary.get("spatial_moved_semantic_score_max"),
                        "policy_spatial_cycle_moved_semantic_score_max": policy_compare_summary.get("spatial_cycle_moved_semantic_score_max"),
                        "policy_spatial_strong_count": policy_compare_summary.get("spatial_strong_count"),
                        "policy_spatial_weak_count": policy_compare_summary.get("spatial_weak_count"),
                        "policy_dino_motion_mismatch_pred_index": policy_compare_summary.get("dino_motion_mismatch_pred_index"),
                        "policy_dino_motion_first_mismatch_frame": policy_compare_summary.get("dino_motion_first_mismatch_frame"),
                        "policy_dino_motion_first_mismatch_window": policy_compare_summary.get("dino_motion_first_mismatch_window"),
                        "policy_dino_motion_valid_track_count": policy_compare_summary.get("dino_motion_valid_track_count"),
                        "policy_dino_motion_conflict_entity_ratio": policy_compare_summary.get("dino_motion_conflict_entity_ratio"),
                        "policy_dino_motion_unmatched_cross_bad_count": policy_compare_summary.get("dino_motion_unmatched_cross_bad_count"),
                        "idm_dino_consistent_prob": idm_compare_summary.get("dino_consistent_prob"),
                        "idm_dino_inconsistent_prob": idm_compare_summary.get("dino_inconsistent_prob"),
                        "idm_dino_mismatch_pred_index": idm_compare_summary.get("dino_mismatch_pred_index"),
                        "idm_flow_mismatch_pred_index": idm_compare_summary.get("flow_mismatch_pred_index"),
                        "idm_flow_angle_wasserstein": idm_compare_summary.get("flow_angle_wasserstein"),
                        "idm_flow_insufficient_motion": idm_compare_summary.get("flow_insufficient_motion"),
                        "idm_spatial_mismatch_pred_index": idm_compare_summary.get("spatial_mismatch_pred_index"),
                        "idm_spatial_moved_semantic_score_max": idm_compare_summary.get("spatial_moved_semantic_score_max"),
                        "idm_spatial_cycle_moved_semantic_score_max": idm_compare_summary.get("spatial_cycle_moved_semantic_score_max"),
                        "idm_spatial_strong_count": idm_compare_summary.get("spatial_strong_count"),
                        "idm_spatial_weak_count": idm_compare_summary.get("spatial_weak_count"),
                        "idm_dino_motion_mismatch_pred_index": idm_compare_summary.get("dino_motion_mismatch_pred_index"),
                        "idm_dino_motion_first_mismatch_frame": idm_compare_summary.get("dino_motion_first_mismatch_frame"),
                        "idm_dino_motion_first_mismatch_window": idm_compare_summary.get("dino_motion_first_mismatch_window"),
                        "idm_dino_motion_valid_track_count": idm_compare_summary.get("dino_motion_valid_track_count"),
                        "idm_dino_motion_conflict_entity_ratio": idm_compare_summary.get("dino_motion_conflict_entity_ratio"),
                        "idm_dino_motion_unmatched_cross_bad_count": idm_compare_summary.get("dino_motion_unmatched_cross_bad_count"),
                        "dino_match_threshold": idm_compare_summary.get("dino_match_threshold"),
                        "policy_mismatch": bool(policy_exec["mismatch"]),
                        "idm_mismatch": bool(idm_exec["mismatch"]),
                        "policy_dino_mismatch": bool(policy_exec.get("dino_mismatch", False)),
                        "policy_flow_mismatch": bool(policy_exec.get("flow_mismatch", False)),
                        "policy_spatial_mismatch": bool(policy_exec.get("spatial_mismatch", False)),
                        "policy_dino_motion_mismatch": bool(policy_exec.get("dino_motion_mismatch", False)),
                        "idm_dino_mismatch": bool(idm_exec.get("dino_mismatch", False)),
                        "idm_flow_mismatch": bool(idm_exec.get("flow_mismatch", False)),
                        "idm_spatial_mismatch": bool(idm_exec.get("spatial_mismatch", False)),
                        "idm_dino_motion_mismatch": bool(idm_exec.get("dino_motion_mismatch", False)),
                        "policy_dino_compare_history": policy_exec.get("dino_compare_history"),
                        "policy_flow_compare_history": policy_exec.get("flow_compare_history"),
                        "policy_spatial_compare_history": policy_exec.get("spatial_compare_history"),
                        "policy_dino_motion_compare_history": policy_exec.get("dino_motion_compare_history"),
                        "idm_dino_compare_history": idm_exec.get("dino_compare_history"),
                        "idm_flow_compare_history": idm_exec.get("flow_compare_history"),
                        "idm_spatial_compare_history": idm_exec.get("spatial_compare_history"),
                        "idm_dino_motion_compare_history": idm_exec.get("dino_motion_compare_history"),
                        "env_success": bool(idm_exec["env_success"]),
                    })

                if idm_exec["env_success"]:
                    succ = True
                    break

                # 更新policy模型的KV缓存
                if combined_action is not None and real_chunk:
                    raw_cache_obs = policy_exec["key_frame_list"][1:] + idm_exec["key_frame_list"][1:]
                    cache_obs, cache_action = pad_policy_cache_inputs(
                        raw_cache_obs,
                        combined_steps,
                        target_shape,
                    )
                    print(
                        f"[policy_kv_cache][policy_idm] raw_obs={len(raw_cache_obs)} "
                        f"raw_steps={len(combined_steps)} padded_obs={len(cache_obs)} "
                        f"state_shape={cache_action.shape}",
                        flush=True,
                    )
                    policy_model.infer(dict(
                        obs=cache_obs,
                        state=cache_action,
                        compute_kv_cache=True,
                        **stage_fields,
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
            _update_progress_postfix(progress, stats, last_policy_train_metrics, last_idm_train_metrics)

            # 数据集写入磁盘
            buffer_dir = save_root / "online_buffers"
            if len(policy_buffer) > 0:
                policy_buffer.dump_latest(buffer_dir)
            if len(idm_buffer) > 0:
                idm_buffer.dump_latest(buffer_dir)

            metrics_dir = save_root / 'metrics' / task_name
            metrics_dir.mkdir(parents=True, exist_ok=True)
            if stage_oracle is not None:
                write_json({"seed": int(now_seed), "stage_ids": stage_trace,
                            "final_stage_id": stage_oracle.stage_id(), "success": bool(succ),
                            "red_lifted": stage_oracle.red_lifted,
                            "red_placed": stage_oracle.red_placed,
                            "green_contact_before_red_placed": stage_oracle.green_contact_before_red_placed},
                           metrics_dir / f"stages_seed_{now_seed}.json")
            out_json_file = metrics_dir / 'res.json'
            write_json({
                "succ_num": float(TASK_ENV.suc),
                "total_num": float(TASK_ENV.test_num),
                "succ_rate": float(TASK_ENV.suc / max(1, TASK_ENV.test_num)),
                "policy_buffer_size": len(policy_buffer),
                "idm_buffer_size": len(idm_buffer),
                **stats.as_dict(),
            }, out_json_file)

            print(
                f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | \033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
                f"Task success: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => \033[95m{round(TASK_ENV.suc/max(1, TASK_ENV.test_num)*100, 1)}%\033[0m, current seed: \033[90m{now_seed}\033[0m\n"
                f"Policy rollout ok: {stats.policy_rollout_ok}/{stats.policy_rollout_total}, IDM rollout ok: {stats.idm_rollout_ok}/{stats.idm_rollout_total}, "
                f"buffers(policy/idm): {len(policy_buffer)}/{len(idm_buffer)}, updates: {stats.update_count}\n"
                f"total policy buffer size: {policy_buffer.total_samples_added}, total idm buffer size: {idm_buffer.total_samples_added}"
            )
            completed_info = async_trainer.poll_completed() if async_trainer is not None else {}
            if completed_info.get("policy_update"):
                completed_policy_metrics = _extract_train_metrics(completed_info.get("policy_update"))
                if completed_policy_metrics:
                    last_policy_train_metrics = completed_policy_metrics
            if completed_info.get("idm_update"):
                completed_idm_metrics = _extract_train_metrics(completed_info.get("idm_update"))
                if completed_idm_metrics:
                    last_idm_train_metrics = completed_idm_metrics
            _update_progress_postfix(progress, stats, last_policy_train_metrics, last_idm_train_metrics)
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
    parser.add_argument("--stage-oracle", action="store_true")
    parser.add_argument("--track-stack-stages", action="store_true",
                        help="Record stacking stage metrics without conditioning the policy")
    parser.add_argument("--task_name", type=str, default='adjust_bottle')
    parser.add_argument("--task_config", type=str, default='demo_clean')
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    parser.add_argument("--save_root", type=str, default="/mnt/data/jiaxin/lingbotva/eval_policy_rollout/")
    parser.add_argument("--test_num", type=int, default=100)
    parser.add_argument("--port", type=int, default=1107, help='remote policy socket port.')
    parser.add_argument("--idm_port", type=int, default=1108, help="remote IDM socket port; defaults to policy port")
    parser.add_argument("--websocket_infer_timeout", type=float, default=300, help="seconds to wait for one websocket inference/reload response")
    parser.add_argument("--dino_classifier_checkpoint", type=str, default=str(DEFAULT_DINO_CHECKPOINT), help="local DINO consistency classifier checkpoint")
    parser.add_argument("--dino_match_threshold", type=float, default=0.5, help="minimum consistent probability for DINO match")
    parser.add_argument("--use_dino_comparator", action=argparse.BooleanOptionalAction, default=False, help="enable DINO comparator in rollout")
    parser.add_argument("--use_flow_comparator", action=argparse.BooleanOptionalAction, default=False, help="enable flow comparator in rollout")
    parser.add_argument("--use_spatial_comparator", action=argparse.BooleanOptionalAction, default=False, help="enable DINO spatial patch comparator in rollout")
    parser.add_argument("--use_dino_motion_comparator", action=argparse.BooleanOptionalAction, default=False, help="enable DINO semantic motion comparator in rollout")
    parser.add_argument("--use_latent_comparator", action=argparse.BooleanOptionalAction, default=False, help="enable VAE latent motion comparator in rollout")
    parser.add_argument("--latent_residential_thr", type=float, default=0.5, help="minimum cosine similarity between real and predicted latent changes")
    parser.add_argument("--latent_vae_config_name", type=str, default="robotwin", help="Wan VAE config used by the latent comparator")
    parser.add_argument("--latent_vae_model_path", type=str, default=str(DEFAULT_LATENT_VAE_PATH), help="Wan VAE directory or model root for the latent comparator")
    parser.add_argument("--latent_vae_device", type=str, default="auto", help="device for the latent comparator VAE")
    parser.add_argument("--spatial_threshold_path", type=str, default=None, help="threshold JSON from tune_dino_spatial_threshold.py")
    parser.add_argument("--spatial_score_thr", type=float, default=0.1, help="DINO spatial strong moved semantic score threshold")
    parser.add_argument("--spatial_sim_thr", type=float, default=0.45, help="DINO spatial strong best-match similarity threshold")
    parser.add_argument("--spatial_same_pos_max", type=float, default=0.2, help="DINO spatial strong same-position similarity upper bound")
    parser.add_argument("--spatial_disp_thr", type=float, default=0.2, help="DINO spatial strong displacement threshold")
    parser.add_argument("--spatial_min_count", type=int, default=2, help="DINO spatial strong per-frame bad patch count threshold")
    parser.add_argument("--spatial_cycle_required", action=argparse.BooleanOptionalAction, default=False, help="require cycle consistency for DINO spatial strong threshold")
    parser.add_argument("--spatial_topk", type=int, default=20, help="number of top moved semantic DINO patches to keep")
    parser.add_argument("--spatial_window_size", type=int, default=3, help="DINO spatial decision window size in frames")
    parser.add_argument("--spatial_window_stride", type=int, default=1, help="DINO spatial decision window stride")
    parser.add_argument("--spatial_min_window_frames", type=int, default=2, help="minimum frames before DINO spatial window decision")
    parser.add_argument("--spatial_window_bad_count", type=int, default=2, help="DINO spatial window mismatch if bad frame count reaches this value")
    parser.add_argument("--spatial_ignore_first", type=int, default=0, help="ignore first N paired frames in DINO spatial final sequence decision")
    parser.add_argument("--dino_motion_image_size", type=int, default=448, help="DINO motion input image size")
    parser.add_argument("--dino_motion_track_sim_thr", type=float, default=0.70, help="DINO motion patch tracking similarity threshold")
    parser.add_argument("--dino_motion_temporal_search_radius", type=float, default=3.0, help="DINO motion adjacent-frame patch search radius; negative means global")
    parser.add_argument("--dino_motion_entity_feature_sim_thr", type=float, default=0.6, help="DINO motion entity merge feature similarity threshold")
    parser.add_argument("--dino_motion_min_entity_patches", type=int, default=10, help="DINO motion minimum patches per entity")
    parser.add_argument("--dino_motion_entity_track_sim_thr", type=float, default=0.6, help="DINO motion entity temporal tracking similarity threshold")
    parser.add_argument("--dino_motion_entity_track_radius", type=float, default=5.0, help="DINO motion entity temporal tracking radius")
    parser.add_argument("--dino_motion_entity_track_area_ratio", type=float, default=0.4, help="DINO motion entity temporal tracking area ratio")
    parser.add_argument("--dino_motion_min_motion_cells", type=float, default=0.75, help="DINO motion minimum motion in patch cells")
    parser.add_argument("--dino_motion_motion_cos_thr", type=float, default=0.1, help="DINO motion entity direction cosine threshold")
    parser.add_argument("--dino_motion_mag_ratio_thr", type=float, default=0.0, help="DINO motion entity magnitude ratio threshold")
    parser.add_argument("--dino_motion_min_valid_tracks", type=int, default=1, help="DINO motion minimum valid tracks per transition")
    parser.add_argument("--dino_motion_max_conflict_ratio", type=float, default=0.5, help="DINO motion transition mismatch conflict ratio threshold")
    parser.add_argument("--dino_motion_unmatched_cross_bad_frames", type=int, default=2, help="DINO motion bad count after consecutive moving unmatched entities")
    parser.add_argument("--dino_motion_window_size", type=int, default=3, help="DINO motion decision window size in frames")
    parser.add_argument("--dino_motion_window_stride", type=int, default=1, help="DINO motion decision window stride")
    parser.add_argument("--dino_motion_min_window_frames", type=int, default=2, help="DINO motion minimum frames before window decision")
    parser.add_argument("--dino_motion_window_bad_count", type=int, default=2, help="DINO motion window mismatch bad transition threshold")
    parser.add_argument("--idm_stop_on_mismatch", action=argparse.BooleanOptionalAction, default=True, help="stop IDM fallback execution when DINO detects mismatch")
    parser.add_argument("--online_update_mode", type=str, default="buffer_only", choices=["buffer_only", "remote", "subprocess"])
    parser.add_argument("--resume_online_eval", action="store_true", default=False, help="resume online eval counters, buffers, metrics and visualization numbering from save_root/stseed-*")

    # 数据配置
    parser.add_argument("--policy_buffer_capacity", type=int, default=512, help="policy replay buffer capacity")
    parser.add_argument("--idm_buffer_capacity", type=int, default=512, help="idm replay buffer capacity")
    parser.add_argument("--policy_min_train_samples", type=int, default=32, help="minimum policy replay samples before training")
    parser.add_argument("--idm_min_train_samples", type=int, default=32, help="minimum idm replay samples before training")
    parser.add_argument("--policy_preload_online_buffer_paths", nargs="*", default=None, help="policy dirs/files/globs to preload")
    parser.add_argument("--idm_preload_online_buffer_paths", nargs="*", default=None, help="idm dirs/files/globs to preload")
    parser.add_argument("--policy_preload_online_buffer_count", type=int, default=None, help="number of policy samples loaded from previous replay buffers")
    parser.add_argument("--idm_preload_online_buffer_count", type=int, default=None, help="number of idm samples loaded from previous replay buffers")
    parser.add_argument("--train_online_buffer_path", type=str, default=None, help="temporary override for all subprocess training buffer paths")
    parser.add_argument("--train_collect_same_buffer", action="store_true", default=False, help="use the collected rollout online_buffers for subprocess training, ignoring train_online_buffer_path overrides")
    
    # 模型训练
    parser.add_argument("--policy_online_train_steps", type=int, default=200, help="policy online train steps per replay update")
    parser.add_argument("--idm_online_train_steps", type=int, default=100, help="idm online train steps per replay update")
    parser.add_argument("--policy_online_train_batch_size", type=int, default=1, help="policy online train batch size")
    parser.add_argument("--idm_online_train_batch_size", type=int, default=1, help="idm online train batch size")
    parser.add_argument("--policy_idm_online_train_async", action=argparse.BooleanOptionalAction, default=False, help="allow policy and idm online trainers to run at the same time")
    parser.add_argument("--online_train_request_timeout", type=float, default=86400, help="seconds to wait for one async online train request")
    parser.add_argument("--prestart_online_trainers", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stop_train_daemon_after_request", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--online_train_daemon_stop_timeout", type=float, default=300)
    parser.add_argument("--max_online_updates", type=int, default=100, help="online data buffer flush limit")
    parser.add_argument("--success_ratio_threshold", type=float, default=0.9, help="policy+idm匹配成功率阈值，达到则停止评估")
    parser.add_argument("--push_online_checkpoint", action=argparse.BooleanOptionalAction, default=True)
       
    # 是否续训
    parser.add_argument("--policy_reset_train_state_each_request", action="store_true", default=False)
    parser.add_argument("--policy_reset_step_each_request", action="store_true", default=False)
    parser.add_argument("--idm_reset_train_state_each_request", action="store_true", default=False)
    parser.add_argument("--idm_reset_step_each_request", action="store_true", default=False)

    # 硬件和端口
    parser.add_argument("--policy_train_ngpu", type=int, default=2)
    parser.add_argument("--idm_train_ngpu", type=int, default=2)
    parser.add_argument("--policy_train_cuda_visible_devices", type=str, default="2,3")
    parser.add_argument("--idm_train_cuda_visible_devices", type=str, default="4,5")
    parser.add_argument("--policy_train_master_port", type=int, default=29603)
    parser.add_argument("--idm_train_master_port", type=int, default=29604)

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
        "stage_oracle",
        "track_stack_stages",
        "task_name",
        "task_config",
        "port",
        "save_root",
        "test_num",
        "idm_port",
        "websocket_infer_timeout",
        "resume_online_eval",
        "policy_buffer_capacity",
        "idm_buffer_capacity",
        "policy_min_train_samples",
        "idm_min_train_samples",
        "policy_online_train_steps",
        "idm_online_train_steps",
        "policy_online_train_batch_size",
        "idm_online_train_batch_size",
        "policy_idm_online_train_async",
        "online_train_request_timeout",
        "prestart_online_trainers",
        "stop_train_daemon_after_request",
        "online_train_daemon_stop_timeout",
        "policy_preload_online_buffer_paths",
        "idm_preload_online_buffer_paths",
        "train_online_buffer_path",
        "train_collect_same_buffer",
        "policy_preload_online_buffer_count",
        "idm_preload_online_buffer_count",
        "max_online_updates",
        "success_ratio_threshold",
        "online_update_mode",
        "train_config_name",
        "policy_train_ngpu",
        "idm_train_ngpu",
        "policy_train_cuda_visible_devices",
        "idm_train_cuda_visible_devices",
        "policy_train_master_port",
        "idm_train_master_port",
        "push_online_checkpoint",
        "dino_classifier_checkpoint",
        "dino_match_threshold",
        "use_dino_comparator",
        "use_flow_comparator",
        "use_spatial_comparator",
        "use_dino_motion_comparator",
        "use_latent_comparator",
        "latent_residential_thr",
        "latent_vae_config_name",
        "latent_vae_model_path",
        "latent_vae_device",
        "spatial_threshold_path",
        "spatial_score_thr",
        "spatial_sim_thr",
        "spatial_same_pos_max",
        "spatial_disp_thr",
        "spatial_min_count",
        "spatial_cycle_required",
        "spatial_topk",
        "spatial_window_size",
        "spatial_window_stride",
        "spatial_min_window_frames",
        "spatial_window_bad_count",
        "spatial_ignore_first",
        "dino_motion_image_size",
        "dino_motion_track_sim_thr",
        "dino_motion_temporal_search_radius",
        "dino_motion_entity_feature_sim_thr",
        "dino_motion_min_entity_patches",
        "dino_motion_entity_track_sim_thr",
        "dino_motion_entity_track_radius",
        "dino_motion_entity_track_area_ratio",
        "dino_motion_min_motion_cells",
        "dino_motion_motion_cos_thr",
        "dino_motion_mag_ratio_thr",
        "dino_motion_min_valid_tracks",
        "dino_motion_max_conflict_ratio",
        "dino_motion_unmatched_cross_bad_frames",
        "dino_motion_window_size",
        "dino_motion_window_stride",
        "dino_motion_min_window_frames",
        "dino_motion_window_bad_count",
        "idm_stop_on_mismatch",
    ]:
        config[key] = getattr(args, key)
    if config.get("idm_port") is None:
        config["idm_port"] = config["port"]

    return config


if __name__ == "__main__":
    if os.environ.get("RUN_SAPIEN_RENDER_SMOKE_TEST", "0") == "1":
        try:
            Sapien_TEST()
        except Exception as exc:
            print(f"[SAPIEN] smoke test failed, continuing with rollout: {exc}")
    usr_args = parse_args_and_config()
    main(usr_args)
