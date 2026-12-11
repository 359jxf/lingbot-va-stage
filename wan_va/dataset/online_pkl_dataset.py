import glob
import os
import pickle
import importlib
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from scipy.spatial.transform import Rotation as R


YELLOW = "\033[93m"
RESET = "\033[0m"
DEFAULT_ACTION_VARIANCE_THRESHOLD = 0.01


def _has_value(sample, key):
    value = sample.get(key)
    if value is None:
        return False
    if hasattr(value, "__len__") and not torch.is_tensor(value):
        return len(value) > 0
    return True


class _NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        candidate_modules = [module]
        if module.startswith("numpy._core"):
            candidate_modules.append(module.replace("numpy._core", "numpy.core", 1))
        elif module.startswith("numpy.core"):
            candidate_modules.append(module.replace("numpy.core", "numpy._core", 1))

        last_error = None
        for candidate in candidate_modules:
            try:
                imported = importlib.import_module(candidate)
                return getattr(imported, name)
            except (ModuleNotFoundError, AttributeError) as exc:
                last_error = exc
                continue
        if last_error is not None:
            raise last_error
        return super().find_class(module, name)


def compat_pickle_load(file_obj):
    return _NumpyCompatUnpickler(file_obj).load()


class OnlineSampleProcessor:
    """
    在线 pkl 样本处理流水线
      - 步骤 0.0：保存 config
      - 步骤 0.1：观测统一成帧列表
      - 步骤 0.2：统计 action 时间步数
      - 步骤 0.3：提取第一帧 observation.state
      - 步骤 0.4：robotwin 绝对 pose 转相对 pose
      - 步骤 1：policy_video 按 action 窗口均匀采样
      - 步骤 2：过滤不可训练样本，观测帧足够且 target_action 方差大于阈值
      - 步骤 3：先处理 target_action
      - 步骤 4：再处理 target_obs
      - 步骤 5：最后处理 IDM action_condition
      - 步骤 6：完整流水线入口，按 target_action -> target_obs -> action_condition 顺序调用    
    """

    def __init__(self, config=None):
        """步骤 0.0：保存训练配置；后续所有维度、归一化和窗口长度都从 config 读取。"""
        self.config = config

    @staticmethod
    def as_frame_sequence(value):
        """步骤 0.1：把 list/tuple/tensor/ndarray 形式的观测统一成帧列表。"""
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return list(value)
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        arr = np.asarray(value)
        if arr.ndim >= 4:
            return [arr[i] for i in range(arr.shape[0])]
        return [value]

    @staticmethod
    def action_step_count(action):
        """步骤 0.2：统计动作时间步数；用于过滤、窗口对齐和 pad 信息记录。"""
        if action is None:
            return None
        if isinstance(action, (list, tuple)):
            return len(action)
        if torch.is_tensor(action):
            action = action.detach().cpu().numpy()
        arr = np.asarray(action)
        if arr.ndim == 0:
            return None
        if arr.ndim == 1:
            return 1
        if arr.ndim == 2:
            return int(arr.shape[0])
        if arr.ndim == 3:
            return int(arr.shape[1] * arr.shape[2])
        return int(arr.reshape(-1, arr.shape[-1]).shape[0])

    @classmethod
    def first_observation_state(cls, *sequences):
        """步骤 0.3：从观测序列中取第一帧 observation.state，作为 IDM 条件动作来源。"""
        for sequence in sequences:
            for frame in cls.as_frame_sequence(sequence):
                if isinstance(frame, dict) and frame.get("observation.state") is not None:
                    return np.asarray(frame["observation.state"], dtype=np.float32)
        return None

    @staticmethod
    def relative_pose(pose):
        """步骤 0.4：robotwin 绝对末端位姿转相对位姿；输入 [T, 7]，输出 [T, 7]。"""
        if torch.is_tensor(pose):
            pose = pose.detach().cpu().numpy()
        pose = np.asarray(pose)
        rot = R.from_quat(pose[:, 3:7])
        first_rot = R.from_quat(np.tile(pose[:1, 3:7], (pose.shape[0], 1)))
        relative_trans = pose[:, :3] - pose[0:1, :3]
        relative_quat = (first_rot.inv() * rot).as_quat()
        return np.concatenate([relative_trans, relative_quat], axis=1)

    def step1_sample_policy_video_to_action_window(self, policy_video, policy_action):
        """步骤 1：policy_video 按动作窗口均匀采样；输入多帧视频，输出与动作跨度匹配的 target_obs。"""
        frames = self.as_frame_sequence(policy_video)
        if len(frames) <= 1:
            return frames

        action_steps = self.action_step_count(policy_action)
        if action_steps is None:
            return frames

        steps_per_observation = 4
        keep_frames = int(action_steps // steps_per_observation) + 1
        keep_frames = max(1, min(len(frames), keep_frames))
        if keep_frames >= len(frames):
            return frames
        keep = np.linspace(0, len(frames) - 1, num=keep_frames).round().astype(np.int64)
        return [frames[int(i)] for i in keep]

    def step2_filter_trainable_item(self, item):
        """步骤 2：进入重预处理前过滤样本；保留观测帧数足够且 target_action 任一维方差大于阈值的 item。"""
        if len(self.as_frame_sequence(item.get("target_obs"))) < 4:
            return False

        action = item.get("target_action")
        if action is None:
            return False
        if torch.is_tensor(action):
            action = action.detach().cpu().numpy()
        try:
            action = np.asarray(action, dtype=np.float32)
        except Exception:
            return False
        if action.ndim == 3 and action.shape[0] > 0:
            variance = np.var(action, axis=(1, 2))
        elif action.ndim == 2 and action.shape[0] > 0:
            variance = np.var(action, axis=0)
        else:
            return False

        threshold = getattr(
            self.config,
            "online_action_variance_threshold",
            DEFAULT_ACTION_VARIANCE_THRESHOLD,
        )
        return bool(np.any(variance.astype(np.float32) > float(threshold)))

    def step3_process_target_action(self, item):
        """步骤 3：先处理 target_action；输入原始动作，输出 target_action_processed、target_action_mask 和动作 pad 信息。"""
        if self.config is None or "target_action" not in item:
            return item

        frame_num = int(self.config.frame_chunk_size)
        action_per_frame = int(self.config.action_per_frame)
        required_steps = frame_num * action_per_frame
        raw_action_steps = self.action_step_count(item["target_action"]) or 0

        action = np.asarray(item["target_action"], dtype=np.float32)
        if action.ndim == 3:
            if action.shape[1] == frame_num and action.shape[2] == action_per_frame:
                action = np.transpose(action, (1, 2, 0)).reshape(-1, action.shape[0])
            else:
                action = np.moveaxis(action, 0, -1).reshape(-1, action.shape[0])
        elif action.ndim != 2:
            action = action.reshape(-1, action.shape[-1])
        if action.shape[0] == 0:
            raise ValueError("Online pkl sample has empty action sequence.")

        if getattr(self.config, "env_type", None) == "robotwin_tshape" and action.shape[1] >= 16:
            left_action = self.relative_pose(action[:, :7])
            right_action = self.relative_pose(action[:, 8:15])
            action = np.concatenate([left_action, action[:, 7:8], right_action, action[:, 15:16]], axis=1)

        valid_steps = min(len(action), required_steps)
        if len(action) < required_steps:
            action = np.concatenate([action, np.repeat(action[-1:], required_steps - len(action), axis=0)], axis=0)
        else:
            keep = np.linspace(0, len(action) - 1, num=required_steps).round().astype(np.int64)
            action = action[keep]

        action_padded = np.pad(action, ((0, 0), (0, 1)), mode="constant", constant_values=0)
        source_mask = np.zeros_like(action_padded, dtype=bool)
        source_mask[:valid_steps, :action.shape[1]] = True
        action_aligned = action_padded[:, self.config.inverse_used_action_channel_ids]
        action_mask = source_mask[:, self.config.inverse_used_action_channel_ids]

        q01 = np.asarray(self.config.norm_stat["q01"], dtype=np.float32)[None]
        q99 = np.asarray(self.config.norm_stat["q99"], dtype=np.float32)[None]
        action_aligned = (action_aligned - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
        action_aligned = rearrange(action_aligned, "(f n) c -> c f n 1", f=frame_num)
        action_mask = rearrange(action_mask, "(f n) c -> c f n 1", f=frame_num)

        item = dict(item)
        item["target_action_processed"] = torch.from_numpy(action_aligned).float()
        item["target_action_mask"] = torch.from_numpy(action_mask).bool()
        item["target_action_processed"] *= item["target_action_mask"].float()
        item["pad"] = dict(item.get("pad") or {})
        item["pad"].update({
            "target_action_valid_steps": int(min(raw_action_steps, required_steps)),
            "target_action_total_steps": int(required_steps),
            "target_action_frame_chunk_size": int(frame_num),
            "target_action_per_frame": int(action_per_frame),
        })
        return item

    def step4_process_target_obs(self, item):
        """步骤 4：再处理 target_obs；输入原始观测帧，输出能编码成 frame_chunk_size 个 latent 的 VAE 对齐帧。"""
        if self.config is None or item.get("target_obs") is None:
            return item

        obs_frames = self.as_frame_sequence(item["target_obs"])
        if not obs_frames:
            raise ValueError("Online pkl sample has empty observation sequence.")
        original_obs_frames = len(obs_frames)

        target_latent_frames = int(self.config.frame_chunk_size)
        stride = int(getattr(self.config, "vae_temporal_stride", self.config.frame_chunk_size))
        required_frames = 1 + (target_latent_frames - 1) * stride
        if len(obs_frames) < required_frames:
            obs_frames = obs_frames + [obs_frames[-1]] * (required_frames - len(obs_frames))
        elif len(obs_frames) > required_frames:
            keep = np.linspace(0, len(obs_frames) - 1, num=required_frames).round().astype(np.int64)
            obs_frames = [obs_frames[int(i)] for i in keep]

        item = dict(item)
        item["target_obs"] = obs_frames
        item["pad"] = dict(item.get("pad") or {})
        item["pad"].update({
            "target_obs_valid_frames": int(min(original_obs_frames, len(obs_frames))),
            "target_obs_total_frames": int(len(obs_frames)),
        })
        return item

    def step5_process_action_condition(self, item):
        """步骤 5：最后处理 IDM 条件动作；输入原始 state/action，输出 target_action_condition_processed。"""
        if self.config is None:
            return item

        if not bool(getattr(self.config, "idm_use_current_action_condition", True)):
            action_condition = None
        elif item.get("target_action_condition") is not None:
            action_condition = item["target_action_condition"]
        else:
            action_condition = self.first_observation_state(item.get("target_obs"))

        item = dict(item)
        if action_condition is None:
            if item.get("target_action_processed") is not None:
                item["target_action_condition_processed"] = torch.zeros_like(item["target_action_processed"][:, 0:1])
            return item

        action = np.asarray(action_condition, dtype=np.float32).reshape(-1)
        if action.shape[0] == 0:
            item["target_action_condition_processed"] = torch.zeros_like(item["target_action_processed"][:, 0:1])
            return item

        q01 = np.asarray(self.config.norm_stat["q01"], dtype=np.float32)[None]
        q99 = np.asarray(self.config.norm_stat["q99"], dtype=np.float32)[None]
        full_dim = int(q01.shape[1])
        used_ids = list(getattr(self.config, "used_action_channel_ids", []))
        full_action = np.zeros(full_dim, dtype=np.float32)
        if action.shape[0] == full_dim:
            full_action = action.copy()
        elif used_ids:
            limit = min(action.shape[0], len(used_ids))
            full_action[np.asarray(used_ids[:limit], dtype=np.int64)] = action[:limit]
        else:
            full_action[:min(action.shape[0], full_dim)] = action[:min(action.shape[0], full_dim)]

        action = full_action[None]
        action = (action - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
        action = np.repeat(action[:, None, :], int(self.config.action_per_frame), axis=1)
        item["target_action_condition_processed"] = torch.from_numpy(
            rearrange(action, "n h c -> c n h 1")
        ).float()
        return item

    def step6_prepare_online_item(self, item, include_action_condition=False):
        """步骤 6：完整流水线；canonical item 依次经过 target_action、target_obs、可选 action_condition 处理。"""
        if self.config is None:
            return item
        item = dict(item)
        item = self.step3_process_target_action(item)
        item = self.step4_process_target_obs(item)
        if include_action_condition:
            item = self.step5_process_action_condition(item)
        return item


def _load_pkl_files(path_or_dir, wait_seconds=30, poll_interval=1.0):
    path = Path(path_or_dir)
    deadline = time.time() + max(0, wait_seconds)
    files = []

    while time.time() <= deadline:
        if path.is_dir():
            latest_files = sorted(glob.glob(str(path / "*_replay_latest.pkl")))
            files = latest_files if latest_files else sorted(glob.glob(str(path / "*.pkl")))
        else:
            files = sorted(glob.glob(str(path)))
        if files:
            break
        time.sleep(poll_interval)

    if not files:
        raise FileNotFoundError(f"No online buffer pkl files found at: {path_or_dir}")

    def samples_from_payload(data, base_dir, source_name=None):
        if isinstance(data, dict) and isinstance(data.get("samples"), list):
            active_sample_ids = data.get("active_sample_ids")
            replay_samples = data["samples"]
            if active_sample_ids is not None:
                active_sample_ids = set(active_sample_ids)
                replay_samples = [
                    sample for sample in replay_samples
                    if sample.get("sample_id") in active_sample_ids
                ]
            return replay_samples

        if isinstance(data, dict) and isinstance(data.get("sample_files"), list):
            active_sample_ids = data.get("active_sample_ids")
            active_sample_ids = set(active_sample_ids) if active_sample_ids is not None else None
            replay_samples = []
            for sample_file in data["sample_files"]:
                sample_path = Path(sample_file)
                if not sample_path.is_absolute():
                    sample_path = base_dir / sample_path
                if not sample_path.exists():
                    continue
                with open(sample_path, "rb") as f:
                    sample_data = compat_pickle_load(f)
                for sample in samples_from_payload(sample_data, sample_path.parent, source_name=sample_path):
                    if active_sample_ids is None or sample.get("sample_id") in active_sample_ids:
                        replay_samples.append(sample)
            return replay_samples

        if isinstance(data, list):
            return data
        return [data]

    samples = []
    for file_path in files:
        with open(file_path, "rb") as f:
            data = compat_pickle_load(f)
        samples.extend(samples_from_payload(data, Path(file_path).parent, source_name=file_path))
    return samples


class OnlinePolicyPklDataset(torch.utils.data.Dataset):
    """读取 policy 在线 buffer 样本。

    policy 在线训练只学习修正后的真实 rollout。旧 buffer 里可能仍保留预测
    video/action 用于调试，但这里不会把它们作为模型条件暴露出去。
    """

    def __init__(self, pkl_path, config=None):
        processor = OnlineSampleProcessor(config)
        self.samples = []
        for sample in _load_pkl_files(pkl_path):
            if "executed_action" not in sample:
                continue
            if _has_value(sample, "real_video"):
                # 原始 policy buffer 样本 -> 标准训练 item。
                # real_video/executed_action 变成 target_obs/target_action。
                item = {
                    "prompt": sample.get("prompt", ""),
                    "target_obs": sample["real_video"],
                    "target_action": sample["executed_action"],
                    "source": "policy_buffer_legacy_rgb",
                }
            else:
                continue
            # 标准 item -> 过滤；保留观测帧足够且 target_action 非静态的样本。
            if processor.step2_filter_trainable_item(item):
                # 标准 item -> 模型训练 sample。
                # 新增 target_action_processed、target_action_mask、VAE 对齐 target_obs 和 pad 信息。
                self.samples.append(processor.step6_prepare_online_item(item))
        if not self.samples:
            raise ValueError(f"No valid policy samples found in {pkl_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class OnlineIdmPklDataset(torch.utils.data.Dataset):
    """读取 IDM 在线 buffer 样本。

    优先级：
      1. policy_video -> policy_executed_steps，用 policy 生成的视频-动作对热启动 IDM。
      2. idm_input_frames -> idm_executed_steps，用 IDM 恢复成功的样本训练。
      3. real_video -> executed_action，仅作为旧格式 fallback。
    """

    def __init__(self, pkl_path, config=None):
        processor = OnlineSampleProcessor(config)
        preferred_samples = []
        legacy_samples = []
        for sample in _load_pkl_files(pkl_path):
            prompt = sample.get("prompt", "")

            if _has_value(sample, "policy_video") and (
                _has_value(sample, "policy_executed_steps") or sample.get("policy_action") is not None
            ):
                policy_action = (
                    sample["policy_executed_steps"]
                    if _has_value(sample, "policy_executed_steps")
                    else sample.get("policy_action")
                )
                # policy_video 可能长于动作窗口。
                # 这里均匀采样到 policy_action 对应的观测跨度。
                policy_video = processor.step1_sample_policy_video_to_action_window(
                    sample["policy_video"],
                    policy_action,
                )
                if policy_video and processor.action_step_count(policy_action):
                    # 原始 policy rollout -> 标准 IDM item。
                    # policy_video/policy_action 变成 target_obs/target_action。
                    condition_action = processor.first_observation_state(
                        sample.get("policy_observations"),
                        policy_video,
                    )
                    item = {
                        "prompt": prompt,
                        "target_obs": policy_video,
                        "target_action": policy_action,
                        "source": (
                            "policy_video_to_policy_executed_steps"
                            if _has_value(sample, "policy_executed_steps")
                            else "policy_video_to_policy_action"
                        ),
                    }
                    if condition_action is not None:
                        item["target_action_condition"] = condition_action
                    # 标准 item -> 过滤后的模型训练 IDM sample。
                    # 静态动作被丢弃，保留样本会生成 action/obs/condition 训练字段。
                    if processor.step2_filter_trainable_item(item):
                        preferred_samples.append(
                            processor.step6_prepare_online_item(item, include_action_condition=True)
                        )

            if (
                _has_value(sample, "idm_input_frames")
                and _has_value(sample, "idm_executed_steps")
                and not bool(sample.get("idm_mismatch", True))
            ):
                # IDM 恢复成功样本 -> 标准 IDM item。
                # idm_input_frames/idm_executed_steps 变成 target_obs/target_action。
                condition_action = processor.first_observation_state(
                    sample.get("idm_input_frames"),
                    sample.get("policy_observations"),
                )
                item = {
                    "prompt": prompt,
                    "target_obs": sample["idm_input_frames"],
                    "target_action": sample["idm_executed_steps"],
                    "source": "idm_recovery_success",
                }
                if condition_action is not None:
                    item["target_action_condition"] = condition_action
                # 标准 item -> 过滤后的模型训练 IDM sample。
                # target_obs 做 VAE 窗口对齐，target_action 变成 [C, F, N, 1]。
                if processor.step2_filter_trainable_item(item):
                    preferred_samples.append(
                        processor.step6_prepare_online_item(item, include_action_condition=True)
                    )
                
            if sample.get("executed_action") is not None and _has_value(sample, "real_video"):
                # 旧格式完整 rollout -> 标准 IDM fallback item。
                # real_video/executed_action 变成 target_obs/target_action。
                item = {
                    "prompt": prompt,
                    "target_obs": sample["real_video"],
                    "target_action": sample["executed_action"],
                    "source": "full_real_rollout_legacy_rgb",
                }
                condition_action = processor.first_observation_state(sample.get("real_video"))
                if condition_action is not None:
                    item["target_action_condition"] = condition_action
                # 标准 item -> 过滤后的模型训练 fallback sample。
                # 兼容旧 buffer，同时执行当前的方差和帧数过滤。
                if processor.step2_filter_trainable_item(item):
                    legacy_samples.append(
                        processor.step6_prepare_online_item(item, include_action_condition=True)
                    )
                
        self.samples = preferred_samples + legacy_samples
        if not self.samples:
            raise ValueError(f"No valid IDM samples found in {pkl_path}")
        self.source_counts = dict(Counter(sample.get("source", "unknown") for sample in self.samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def online_pkl_collate(batch):
    # 保留原始 Python 对象；在线训练器会在目标设备上编码图像和动作。
    if len(batch) == 1:
        return batch[0]
    return batch
