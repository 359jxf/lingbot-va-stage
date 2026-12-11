# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import json
import multiprocessing as mp
import os
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from einops import rearrange


def recursive_find_file(directory, filename="info.json"):
    result = []
    for root, _, files in os.walk(directory):
        if filename in files:
            result.append(os.path.join(root, filename))
    return result


def _resolve_repo_root(repo_id):
    repo_path = Path(repo_id).expanduser()
    if repo_path.is_absolute():
        return repo_path
    hf_home = Path(os.getenv("HF_LEROBOT_HOME", "~/.cache/huggingface/lerobot")).expanduser()
    return hf_home / repo_path


def _load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _quat_multiply(q1, q2):
    x1, y1, z1, w1 = np.split(q1, 4, axis=1)
    x2, y2, z2, w2 = np.split(q2, 4, axis=1)
    return np.concatenate(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=1,
    )


def get_relative_pose(pose):
    if torch.is_tensor(pose):
        pose = pose.detach().cpu().numpy()
    pose = np.asarray(pose, dtype=np.float32)
    quat = pose[:, 3:7]
    quat = quat / (np.linalg.norm(quat, axis=1, keepdims=True) + 1e-8)
    first_quat_inv = np.tile(quat[:1], (pose.shape[0], 1))
    first_quat_inv[:, :3] *= -1.0
    relative_trans = pose[:, :3] - pose[:1, :3]
    relative_quat = _quat_multiply(first_quat_inv, quat)
    return np.concatenate([relative_trans, relative_quat], axis=1)


def construct_lerobot(repo_id, config):
    return LatentChunkLeRobotDataset(repo_id=repo_id, config=config)


def construct_lerobot_multi_processor(config, num_init_worker=8):
    repo_list = recursive_find_file(config.dataset_path, "info.json")
    repo_list = [v.split("/meta/info.json")[0] for v in repo_list]
    num_init_worker = max(1, min(int(num_init_worker), len(repo_list) or 1))
    construct_func = partial(construct_lerobot, config=config)
    if num_init_worker == 1:
        return [construct_func(repo_id) for repo_id in repo_list]
    ctx = mp.get_context("spawn")
    with ctx.Pool(num_init_worker) as pool:
        return pool.map(construct_func, repo_list)


class MultiLatentLeRobotDataset(torch.utils.data.Dataset):
    """Multi-repo wrapper for chunked latent LeRobot v2.1 datasets."""

    def __init__(self, config, num_init_worker=None):
        if num_init_worker is None:
            num_init_worker = getattr(config, "dataset_init_worker", 1)
        self._datasets = construct_lerobot_multi_processor(config, num_init_worker)
        self.item_id_to_dataset_id, self.acc_dset_num = self._get_item_id_to_dataset_id()

    def __len__(self):
        return sum(len(v) for v in self._datasets)

    def _get_item_id_to_dataset_id(self):
        item_id_to_dataset_id = {}
        acc_dset_num = {}
        acc_nums = [0]
        item_id = 0
        for dset_id, dset in enumerate(self._datasets):
            acc_nums.append(acc_nums[-1] + len(dset))
            for _ in range(len(dset)):
                item_id_to_dataset_id[item_id] = dset_id
                item_id += 1
        for dset_id in range(len(self._datasets)):
            acc_dset_num[dset_id] = acc_nums[dset_id]
        return item_id_to_dataset_id, acc_dset_num

    def __getitem__(self, idx):
        assert idx < len(self)
        dset_id = self.item_id_to_dataset_id[idx]
        return self._datasets[dset_id][idx - self.acc_dset_num[dset_id]]


class LatentChunkLeRobotDataset(torch.utils.data.Dataset):
    """Return fixed-size latent/action chunks from a LeRobot v2.1 dataset.

    ``action_per_frame`` is the number of low-level actions represented by one
    latent frame. For robotwin, ``frame_chunk_size=4`` and
    ``action_per_frame=16`` means every sample contains 4 latent frames and 64
    low-level actions, represented as ``actions: [C, 4, 16, 1]``.
    """

    def __init__(self, repo_id, config):
        self.repo_id = repo_id
        self.root = _resolve_repo_root(repo_id)
        self.config = config
        self.used_video_keys = list(config.obs_cam_keys)
        self.latent_chunk_size = int(
            getattr(config, "latent_chunk_size", getattr(config, "frame_chunk_size", 4))
        )
        self.action_per_frame = int(config.action_per_frame)
        self.drop_last_latent_chunk = bool(getattr(config, "drop_last_latent_chunk", True))
        self.cfg_prob = float(getattr(config, "cfg_prob", 0.0))
        self.empty_emb = torch.load(config.empty_emb_path, weights_only=False, map_location="cpu")
        self.q01 = np.asarray(config.norm_stat["q01"], dtype=np.float32)[None]
        self.q99 = np.asarray(config.norm_stat["q99"], dtype=np.float32)[None]

        info_path = self.root / "meta" / "info.json"
        if not info_path.exists():
            raise FileNotFoundError(f"missing LeRobot metadata: {info_path}")
        self.info = json.loads(info_path.read_text(encoding="utf-8"))
        self.chunks_size = int(self.info.get("chunks_size", 1000))
        self.episodes = {
            int(item["episode_index"]): item
            for item in _load_jsonl(self.root / "meta" / "episodes.jsonl")
        }
        self.samples = self._build_chunk_index()

    def __len__(self):
        return len(self.samples)

    def _episode_chunk(self, episode_index):
        return int(episode_index) // self.chunks_size

    def _latent_file(self, episode_index, start_frame, end_frame, key):
        return (
            self.root
            / "latents"
            / f"chunk-{self._episode_chunk(episode_index):03d}"
            / key
            / f"episode_{episode_index:06d}_{start_frame}_{end_frame}.pth"
        )

    def _data_file(self, episode_index):
        return (
            self.root
            / "data"
            / f"chunk-{self._episode_chunk(episode_index):03d}"
            / f"episode_{episode_index:06d}.parquet"
        )

    def _build_chunk_index(self):
        samples = []
        for episode_index, episode in sorted(self.episodes.items()):
            for action_config in episode.get("action_config", []):
                start_frame = int(action_config["start_frame"])
                end_frame = int(action_config["end_frame"])
                if not self._has_all_latents(episode_index, start_frame, end_frame):
                    continue
                latent_count = self._load_latent_meta(
                    episode_index,
                    start_frame,
                    end_frame,
                    self.used_video_keys[0],
                )["latent_num_frames"]
                if self.drop_last_latent_chunk:
                    chunk_count = latent_count // self.latent_chunk_size
                else:
                    chunk_count = (latent_count + self.latent_chunk_size - 1) // self.latent_chunk_size
                for chunk_idx in range(chunk_count):
                    latent_start = chunk_idx * self.latent_chunk_size
                    latent_end = min(latent_start + self.latent_chunk_size, latent_count)
                    if latent_end <= latent_start:
                        continue
                    if self.drop_last_latent_chunk and latent_end - latent_start != self.latent_chunk_size:
                        continue
                    samples.append(
                        {
                            "episode_index": episode_index,
                            "start_frame": start_frame,
                            "end_frame": end_frame,
                            "latent_start": latent_start,
                            "latent_end": latent_end,
                            "latent_chunk_index": chunk_idx,
                            "latent_frame_count": latent_count,
                        }
                    )
        return samples

    def _has_all_latents(self, episode_index, start_frame, end_frame):
        return all(
            self._latent_file(episode_index, start_frame, end_frame, key).exists()
            for key in self.used_video_keys
        )

    def _load_latent_meta(self, episode_index, start_frame, end_frame, key):
        latent_file = self._latent_file(episode_index, start_frame, end_frame, key)
        data = torch.load(latent_file, weights_only=False, map_location="cpu")
        return {
            "latent_num_frames": int(data["latent_num_frames"]),
            "latent_height": int(data["latent_height"]),
            "latent_width": int(data["latent_width"]),
        }

    def _load_latent_data(self, sample):
        out = {}
        for key in self.used_video_keys:
            latent_file = self._latent_file(
                sample["episode_index"],
                sample["start_frame"],
                sample["end_frame"],
                key,
            )
            latent_data = torch.load(latent_file, weights_only=False, map_location="cpu")
            for inner_key, inner_value in latent_data.items():
                out[f"{key}.{inner_key}"] = inner_value
        return out

    def _cat_video_latents(self, data_dict):
        latent_list = []
        for key in self.used_video_keys:
            latent = data_dict[f"{key}.latent"]
            latent_num_frames = data_dict[f"{key}.latent_num_frames"]
            latent_height = data_dict[f"{key}.latent_height"]
            latent_width = data_dict[f"{key}.latent_width"]
            latent = rearrange(
                latent,
                "(f h w) c -> f h w c",
                f=latent_num_frames,
                h=latent_height,
                w=latent_width,
            )
            latent_list.append(latent)

        if self.config.env_type == "robotwin_tshape":
            wrist_latent = torch.cat(latent_list[1:], dim=2)
            cat_latent = torch.cat([wrist_latent, latent_list[0]], dim=1)
        else:
            cat_latent = torch.cat(latent_list, dim=2)

        text_emb = data_dict[f"{self.used_video_keys[0]}.text_emb"]
        if torch.rand(1).item() < self.cfg_prob:
            text_emb = self.empty_emb
        return {
            "latents": cat_latent.permute(3, 0, 1, 2),
            "text_emb": text_emb,
        }

    def _load_action(self, sample):
        data_file = self._data_file(sample["episode_index"])
        if not data_file.exists():
            raise FileNotFoundError(f"missing LeRobot parquet data: {data_file}")
        df = pd.read_parquet(data_file, columns=["action"])
        actions = np.stack(df["action"].iloc[sample["start_frame"]:sample["end_frame"]].to_numpy())
        return actions.astype(np.float32)

    def _action_post_process(self, local_start_frame, latent_frame_ids, action):
        act_shift = int(latent_frame_ids[0] - local_start_frame)
        if len(latent_frame_ids) < 2:
            raise ValueError("latent frame ids must contain at least two frames")
        frame_stride = int(latent_frame_ids[1] - latent_frame_ids[0])

        action = action[act_shift:]
        if self.config.env_type == "robotwin_tshape":
            left_action = get_relative_pose(action[:, :7])
            right_action = get_relative_pose(action[:, 8:15])
            action = np.concatenate(
                [left_action, action[:, 7:8], right_action, action[:, 15:16]],
                axis=1,
            )

        action = np.pad(
            action,
            pad_width=((frame_stride * 4, 0), (0, 0)),
            mode="constant",
            constant_values=0,
        )
        latent_frame_num = (len(latent_frame_ids) - 1) // 4 + 1
        required_action_num = latent_frame_num * frame_stride * 4
        action = action[:required_action_num]
        action_mask = np.ones_like(action, dtype=bool)
        if action.shape[0] != required_action_num:
            raise ValueError(
                f"action length mismatch: got {action.shape[0]}, expected {required_action_num}"
            )

        action_padded = np.pad(action, ((0, 0), (0, 1)), mode="constant", constant_values=0)
        action_mask_padded = np.pad(action_mask, ((0, 0), (0, 1)), mode="constant", constant_values=0)
        action_aligned = action_padded[:, self.config.inverse_used_action_channel_ids]
        action_mask_aligned = action_mask_padded[:, self.config.inverse_used_action_channel_ids]
        action_aligned = (action_aligned - self.q01) / (self.q99 - self.q01 + 1e-6) * 2.0 - 1.0
        action_aligned = rearrange(action_aligned, "(f n) c -> c f n 1", f=latent_frame_num)
        action_mask_aligned = rearrange(action_mask_aligned, "(f n) c -> c f n 1", f=latent_frame_num)
        action_aligned *= action_mask_aligned
        return torch.from_numpy(action_aligned).float(), torch.from_numpy(action_mask_aligned).bool()

    def __getitem__(self, idx):
        sample = self.samples[idx % len(self.samples)]
        data_dict = self._load_latent_data(sample)
        out_dict = self._cat_video_latents(data_dict)
        latent_frame_ids = data_dict[f"{self.used_video_keys[0]}.frame_ids"]
        actions = self._load_action(sample)
        out_dict["actions"], out_dict["actions_mask"] = self._action_post_process(
            sample["start_frame"],
            latent_frame_ids,
            actions,
        )

        latent_start = int(sample["latent_start"])
        latent_end = int(sample["latent_end"])
        out_dict["latents"] = out_dict["latents"][:, latent_start:latent_end]
        out_dict["actions"] = out_dict["actions"][:, latent_start:latent_end]
        out_dict["actions_mask"] = out_dict["actions_mask"][:, latent_start:latent_end]

        if not self.drop_last_latent_chunk and out_dict["latents"].shape[1] < self.latent_chunk_size:
            out_dict = self._pad_chunk(out_dict)

        self._validate_chunk(out_dict, sample)
        return out_dict

    def _pad_chunk(self, out_dict):
        frame_count = out_dict["latents"].shape[1]
        pad_frames = self.latent_chunk_size - frame_count
        if pad_frames <= 0:
            return out_dict
        out_dict["latents"] = torch.cat(
            [
                out_dict["latents"],
                torch.zeros(
                    out_dict["latents"].shape[0],
                    pad_frames,
                    out_dict["latents"].shape[2],
                    out_dict["latents"].shape[3],
                    dtype=out_dict["latents"].dtype,
                ),
            ],
            dim=1,
        )
        out_dict["actions"] = torch.cat(
            [
                out_dict["actions"],
                torch.zeros(
                    out_dict["actions"].shape[0],
                    pad_frames,
                    out_dict["actions"].shape[2],
                    out_dict["actions"].shape[3],
                    dtype=out_dict["actions"].dtype,
                ),
            ],
            dim=1,
        )
        out_dict["actions_mask"] = torch.cat(
            [
                out_dict["actions_mask"],
                torch.zeros(
                    out_dict["actions_mask"].shape[0],
                    pad_frames,
                    out_dict["actions_mask"].shape[2],
                    out_dict["actions_mask"].shape[3],
                    dtype=out_dict["actions_mask"].dtype,
                ),
            ],
            dim=1,
        )
        return out_dict

    def _validate_chunk(self, out_dict, sample):
        latent_frames = out_dict["latents"].shape[1]
        action_frames = out_dict["actions"].shape[1]
        action_steps_per_frame = out_dict["actions"].shape[2]
        if latent_frames != self.latent_chunk_size:
            raise ValueError(
                f"latent chunk length mismatch for episode={sample['episode_index']} "
                f"chunk={sample['latent_chunk_index']}: got {latent_frames}, "
                f"expected {self.latent_chunk_size}"
            )
        if action_frames != latent_frames:
            raise ValueError(
                f"action/latent frame mismatch for episode={sample['episode_index']} "
                f"chunk={sample['latent_chunk_index']}: actions={action_frames}, "
                f"latents={latent_frames}"
            )
        if action_steps_per_frame != self.action_per_frame:
            raise ValueError(
                f"action_per_frame mismatch for episode={sample['episode_index']} "
                f"chunk={sample['latent_chunk_index']}: got {action_steps_per_frame}, "
                f"expected {self.action_per_frame}"
            )
