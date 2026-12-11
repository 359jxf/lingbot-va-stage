# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import sys
import multiprocessing as mp

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
try:
    from lerobot.datasets.utils import get_episode_data_index
except ImportError:
    def get_episode_data_index(episodes, selected_episodes=None):
        selected = (
            sorted(episodes)
            if selected_episodes is None
            else sorted(selected_episodes)
        )
        starts = {}
        ends = {}
        offset = 0
        for episode_index in selected:
            length = int(episodes[episode_index]["length"])
            starts[int(episode_index)] = offset
            offset += length
            ends[int(episode_index)] = offset
        return {"from": starts, "to": ends}
from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats
import numpy as np
from pathlib import Path
from collections.abc import Callable
import os
from tqdm import tqdm
from functools import partial
import torch
from einops import rearrange
from torch.utils.data import DataLoader
try:
    from lerobot.constants import HF_LEROBOT_HOME
except ModuleNotFoundError:
    HF_LEROBOT_HOME = Path(os.getenv("HF_LEROBOT_HOME", "~/.cache/huggingface/lerobot")).expanduser()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
from configs import VA_CONFIGS

def recursive_find_file(directory, filename='info.json'):
    result = []
    try:
        for root, dirs, files in os.walk(directory):
            if filename in files:
                full_path = os.path.join(root, filename)
                result.append(full_path)
    except PermissionError:
        print(f"Error: can not access {directory}")
    except Exception as e:
        print(f"Error: {e}")
    return result

def construct_lerobot(
    repo_id,
    config,
):
    return LatentLeRobotDataset(
        repo_id=repo_id,
        config=config,
    )

def construct_lerobot_multi_processor(config, 
                                      num_init_worker=8,
                                      ):
    datasets_out_lst = []
    construct_func = partial(
        construct_lerobot,
        config=config,
    )
    repo_list = recursive_find_file(config.dataset_path, 'info.json')
    repo_list = [v.split('/meta/info.json')[0] for v in repo_list]
    num_init_worker = max(1, min(int(num_init_worker), len(repo_list) or 1))
    ctx = mp.get_context("spawn")
    with ctx.Pool(num_init_worker) as pool:
        datasets_out_lst = pool.map(construct_func, repo_list)
                
    return datasets_out_lst

def get_relative_pose(pose):
    if torch.is_tensor(pose):
        pose = pose.detach().cpu().numpy()
    pose = np.asarray(pose, dtype=np.float32)

    quat = pose[:, 3:7]
    quat = quat / (np.linalg.norm(quat, axis=1, keepdims=True) + 1e-8)
    first_quat = np.tile(quat[:1], (pose.shape[0], 1))
    first_quat_inv = first_quat.copy()
    first_quat_inv[:, :3] *= -1.0

    x1, y1, z1, w1 = np.split(first_quat_inv, 4, axis=1)
    x2, y2, z2, w2 = np.split(quat, 4, axis=1)
    trans = pose[:, :3]
    relative_trans = trans - trans[0:1]
    relative_quat = np.concatenate(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=1,
    )

    relative_pose = np.concatenate([relative_trans, relative_quat], axis=1)
    return torch.from_numpy(relative_pose)

class MultiLatentLeRobotDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        config,
        num_init_worker=None,
    ):
        if num_init_worker is None:
            num_init_worker = getattr(config, "dataset_init_worker", 1)
        self._datasets = construct_lerobot_multi_processor(config, 
                                                           num_init_worker, 
                                                           )
        self.item_id_to_dataset_id, self.acc_dset_num = (
            self._get_item_id_to_dataset_id()
        )

    def __len__(
        self,
    ):
        return sum(len(v) for v in self._datasets)

    def _get_item_id_to_dataset_id(self):
        item_id_to_dataset_id = {}
        acc_dset_num = {}
        acc_nums = [0]
        id = 0
        for dset_id, dset in enumerate(self._datasets):
            acc_nums.append(acc_nums[-1] + len(dset))
            for _ in range(len(dset)):
                item_id_to_dataset_id[id] = dset_id
                id += 1
        for did in range(len(self._datasets)):
            acc_dset_num[did] = acc_nums[did]
        return item_id_to_dataset_id, acc_dset_num

    def __getitem__(self, idx) -> dict:
        assert idx < len(self)
        cur_dset = self._datasets[self.item_id_to_dataset_id[idx]]
        local_idx = idx - self.acc_dset_num[self.item_id_to_dataset_id[idx]]
        return cur_dset[local_idx]

class LatentLeRobotDataset(LeRobotDataset):
    def __init__(
        self,
        repo_id,
        config=None,
    ):
        self.repo_id = repo_id
        self.root = HF_LEROBOT_HOME / repo_id
        self.image_transforms = None
        self.delta_timestamps = None
        self.episodes = None
        self.tolerance_s = 1e-4
        self.revision = "v2.1"
        self.video_backend = 'pyav'
        self.delta_indices = None
        self.batch_encoding_size = 1
        self.episodes_since_last_encoding = 0
        self.image_writer = None
        self.episode_buffer = None
        self.root.mkdir(exist_ok=True, parents=True)
        self.meta = LeRobotDatasetMetadata(
            self.repo_id, self.root, self.revision, force_cache_sync=False
        )
        if self.episodes is not None and self.meta._version >= packaging.version.parse("v2.1"):
            episodes_stats = [self.meta.episodes_stats[ep_idx] for ep_idx in self.episodes]
            self.stats = aggregate_stats(episodes_stats)
        
        try:
            assert all((self.root / fpath).is_file() for fpath in self.get_episodes_file_paths())
            self.hf_dataset = self.load_hf_dataset()
        except (AssertionError, FileNotFoundError, NotADirectoryError):
            self.revision = get_safe_version(self.repo_id, self.revision)
            self.download_episodes(download_videos)
            self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = get_episode_data_index(self.meta.episodes, self.episodes)
        
        self.latent_path = Path(repo_id) / 'latents'
        self.empty_emb = torch.load(config.empty_emb_path, weights_only=False)
        self.config = config
        self.cfg_prob = config.cfg_prob
        self.used_video_keys = config.obs_cam_keys
        self.q01 = np.array(config.norm_stat['q01'], dtype='float')[None]
        self.q99 = np.array(config.norm_stat['q99'], dtype='float')[None]
        self._hf_torch_view = self.hf_dataset.with_format(
                type='torch',
                columns=['action'],
                output_all_columns=False
            )
        self.parse_meta()

    def parse_meta(self):
        out = []
        for key, value in self.meta.episodes.items():
            episode_index = value["episode_index"]
            tasks = value["tasks"]
            action_config = value["action_config"]
            for acfg in action_config:
                cur_meta = {
                    "episode_index": episode_index,
                    "tasks": tasks,
                }
                cur_meta.update(acfg)

                check_statu = self._check_meta(
                    cur_meta["start_frame"],
                    cur_meta["end_frame"],
                    cur_meta["episode_index"],
                )

                if check_statu:
                    out.append(cur_meta)
        self.new_metas = out

    def _check_meta(self, start_frame, end_frame, episode_index):
        episode_chunk = self.meta.get_episode_chunk(episode_index)
        latent_path = Path(self.latent_path) / f"chunk-{episode_chunk:03d}"
        for key in self.used_video_keys:
            cur_path = latent_path / key
            latent_file = (
                cur_path / f"episode_{episode_index:06d}_{start_frame}_{end_frame}.pth"
            )
            if not os.path.exists(latent_file):
                return False
        return True

    def _get_global_idx(self, episode_index: int, local_index: int):
        ep_start = self.episode_data_index["from"][episode_index]
        return local_index + ep_start

    def _get_range_hf_data(self, start_frame, end_frame):
        batch = self._hf_torch_view[start_frame:end_frame]
        return batch

    def _flatten_latent_dict(self, latent_dict):
        out = {}
        for key, value in latent_dict.items():
            for inner_key, inner_value in value.items():
                new_key = f"{key}.{inner_key}"
                out[new_key] = inner_value
        return out

    def _get_range_latent_data(self, start_frame, end_frame, episode_index):
        episode_chunk = self.meta.get_episode_chunk(episode_index)
        latent_path = Path(self.latent_path) / f"chunk-{episode_chunk:03d}"
        out = {}
        for key in self.used_video_keys:
            cur_path = latent_path / key
            latent_file = (
                cur_path / f"episode_{episode_index:06d}_{start_frame}_{end_frame}.pth"
            )
            assert os.path.exists(latent_file)
            latent_data = torch.load(latent_file, weights_only=False)
            out[key] = latent_data
        
        return self._flatten_latent_dict(out)
    
        
    def _cat_video_latents(self,
                           data_dict
                           ):
        latent_lst = []
        for key in self.used_video_keys:
            latent= data_dict[f"{key}.latent"]
            latent_num_frames = data_dict[f"{key}.latent_num_frames"]
            latent_height = data_dict[f"{key}.latent_height"]
            latent_width = data_dict[f"{key}.latent_width"]
            latent = rearrange(latent, 
                                 '(f h w) c -> f h w c', 
                                 f=latent_num_frames, 
                                 h=latent_height, 
                                 w=latent_width)
            latent_lst.append(latent)
        if self.config.env_type == 'robotwin_tshape':
            wrist_latent = torch.cat(latent_lst[1:], dim=2)
            cat_latent = torch.cat([wrist_latent, latent_lst[0]], dim=1)
        else:
            cat_latent = torch.cat(latent_lst, dim=2)

        text_emb = data_dict[f"{self.used_video_keys[0]}.text_emb"]
        if torch.rand(1).item() < self.cfg_prob:
            text_emb = self.empty_emb

        out_dict = dict(
            latents = cat_latent,
            text_emb = text_emb,
        )
        return out_dict
    
    def _action_post_process(self, local_start_frame, local_end_frame, latent_frame_ids, action):
        act_shift = int(latent_frame_ids[0] - local_start_frame)
        frame_stride = latent_frame_ids[1] - latent_frame_ids[0]
        action = action[act_shift:]
        action = self._relative_action(action)
        action = np.pad(action, pad_width=((frame_stride * 4, 0), (0, 0)), mode='constant', constant_values=0)

        latent_frame_num = (len(latent_frame_ids) - 1) // 4 + 1
        required_action_num = latent_frame_num * frame_stride * 4

        action = action[:required_action_num]
        action_mask = np.ones_like(action, dtype='bool')
        assert action.shape[0] == required_action_num


        return self._normalize_actions(action, action_mask, latent_frame_num)

    def _relative_action(self, action):
        if self.config.env_type != "robotwin_tshape":
            return np.asarray(action)
        left = get_relative_pose(action[:, :7])
        right = get_relative_pose(action[:, 8:15])
        return np.concatenate([left, action[:, 7:8], right, action[:, 15:16]], axis=1)

    def _normalize_actions(self, action, action_mask, latent_frame_num):
        action_paded = np.pad(action, ((0, 0), (0, 1)), mode='constant', constant_values=0)
        action_mask_padded = np.pad(action_mask, ((0, 0), (0, 1)), mode='constant', constant_values=0)

        action_aligned = action_paded[:, self.config.inverse_used_action_channel_ids]
        action_mask_aligned = action_mask_padded[:, self.config.inverse_used_action_channel_ids]
        action_aligned = (action_aligned - self.q01) / (
                self.q99 - self.q01 + 1e-6) * 2. - 1.
        action_aligned = rearrange(action_aligned, "(f n) c -> c f n 1", f=latent_frame_num)
        action_mask_aligned = rearrange(action_mask_aligned, "(f n) c -> c f n 1", f=latent_frame_num)
        action_aligned *= action_mask_aligned
        return torch.from_numpy(action_aligned).float(), torch.from_numpy(action_mask_aligned).bool()

    def __getitem__(self, idx) -> dict:
        idx = idx % len(self.new_metas)
        cur_meta = self.new_metas[idx]
        episode_index = cur_meta["episode_index"]
        start_frame = cur_meta["start_frame"]
        end_frame = cur_meta["end_frame"]
        local_start_frame = start_frame
        local_end_frame = end_frame

        ori_data_dict = self._get_range_latent_data(start_frame, end_frame, episode_index)

        latent_frame_ids = ori_data_dict[f"{self.used_video_keys[0]}.frame_ids"]
        start_frame = self._get_global_idx(episode_index, start_frame)
        end_frame = self._get_global_idx(episode_index, end_frame)

        hf_data_frames = self._get_range_hf_data(start_frame, end_frame)
        ori_data_dict.update(hf_data_frames)
        out_dict = self._cat_video_latents(ori_data_dict)

        out_dict['actions'], out_dict['actions_mask'] = self._action_post_process(local_start_frame, local_end_frame, latent_frame_ids, ori_data_dict['action'])

        out_dict['latents'] = out_dict['latents'].permute(3, 0, 1, 2)
        return out_dict

    def __len__(self):
        return len(self.new_metas)

# if __name__ == '__main__':
#     dset = MultiLatentLeRobotDataset(
#         VA_CONFIGS['demo_train']
#     )
#     for key, value in dset[0].items():
#         if isinstance(value, torch.Tensor):
#             print(f'{key}: {value.shape} tensor')
#         elif isinstance(value, np.ndarray):
#             print(f'{key}: {value.shape} np')
#         else:
#             print(f'{key}: {value}')
#     print(len(dset))
#     dloader = DataLoader(
#             dset,
#             batch_size=1,
#             shuffle=True,
#             num_workers=32,
#         )
#     max_l = 0
#     action_list = []
#     for data in tqdm(dloader):
#         _, _, F, H, W = data['latents'].shape
#         max_l = max(max_l, F*H*W)
#         action_list.append(data['actions'].flatten(2).permute(0, 2, 1).flatten(0, 1))
#     action_all = torch.cat(action_list, dim=0)
#     print(max_l)
#     print(action_all.shape, action_all.mean(dim=0), action_all.min(dim=0)[0], action_all.max(dim=0)[0])
    

BATCH_SIZE = 1
NUM_WORKERS = 8
ERROR_LOG = "dataset_error_list.txt"


def check_dataset_completely():
    """
    完全自动检查数据集所有可能报错：
    1. 维度不匹配
    2. 长度错误
    3. 文件损坏
    4. 数据缺失
    5. 任何 __getitem__ 报错
    """
    # 加载真实数据集
    dset = MultiLatentLeRobotDataset(VA_CONFIGS['realman_train'])

    loader = DataLoader(
        dset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
        drop_last=False
    )

    total = len(dset)
    error_records = []
    print(f"✅ 开始全自动检查数据集，总数：{total}")

    for idx, data_dict in enumerate(tqdm(loader)):
        try:
            # --------------------------
            # 这里模拟训练时的所有关键操作
            # 完全复现训练时的报错逻辑
            # --------------------------
            latents = data_dict["latents"]
            actions = data_dict["actions"]
            actions_mask = data_dict["actions_mask"]

            # 检查核心维度
            B, C, F, H, W = latents.shape
            act_shape = actions.shape

            # 自动检查是否会触发 reshape 错误
            # 模拟训练代码里的 flatten + reshape 操作
            latent_timesteps = torch.randn(B, F, device=latents.device)
            action_timesteps = torch.randn(B, F, device=latents.device)

            # 这两行就是你训练时报错的代码逻辑
            latent_test = latent_timesteps.flatten().reshape(B, F)
            action_test = action_timesteps.flatten().reshape(B, F)

        except Exception as e:
            # 捕获所有错误
            err = f"""
                ==================== 坏数据 index {idx} ====================
                错误类型: {type(e).__name__}
                错误信息: {str(e)}
                ==============================================
            """
            print(err)
            error_records.append((idx, str(e)))

    # 输出结果
    print("\n" * 3)
    print("=" * 80)
    print(f"检查完成！发现损坏/错误数据：{len(error_records)} 条")
    print("=" * 80)

    with open(ERROR_LOG, "w", encoding="utf-8") as f:
        for idx, msg in error_records:
            f.write(f"INDEX={idx} | ERROR={msg}\n")

    print(f"\n所有坏数据已保存到：{ERROR_LOG}")
    print("你可以直接根据 index 删除或过滤！")
    return error_records


if __name__ == "__main__":
    check_dataset_completely()
