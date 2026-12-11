# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from easydict import EasyDict
from .va_robotwin_cfg import va_robotwin_cfg
import os

va_robotwin_train_cfg = EasyDict(__name__='Config: VA robotwin train')
va_robotwin_train_cfg.update(va_robotwin_cfg)

# va_robotwin_train_cfg.resume_from = '/home/jiaxin/src/lingbot-va/visualization/handover_block_demo/checkpoints/checkpoint_step_4000_0'

va_robotwin_train_cfg.dataset_path = "/home/jiaxin/.cache/huggingface/lerobot/lingbot/robotwin_clean/open_microwave-demo_clean_collect_200-50" #
va_robotwin_train_cfg.empty_emb_path = os.path.join(va_robotwin_train_cfg.dataset_path, 'empty_emb.pt')
va_robotwin_train_cfg.enable_wandb = True
va_robotwin_train_cfg.load_worker = 16
va_robotwin_train_cfg.dataset_init_worker = 1
va_robotwin_train_cfg.save_interval = 2000
va_robotwin_train_cfg.gc_interval = 50
va_robotwin_train_cfg.cfg_prob = 0.1 # 1

# va_robotwin_train_cfg.dual_frame_cond = True
# # va_robotwin_train_cfg.train_task = 'idm'
# va_robotwin_train_cfg.idm_use_empty_text = True
# va_robotwin_train_cfg.randomize_train_attention = False
# va_robotwin_train_cfg.train_chunk_size = va_robotwin_train_cfg.frame_chunk_size
# va_robotwin_train_cfg.train_attn_window = va_robotwin_train_cfg.attn_window
# va_robotwin_train_cfg.chunk_latent_dataset = True
# va_robotwin_train_cfg.latent_chunk_size = va_robotwin_train_cfg.frame_chunk_size
# va_robotwin_train_cfg.drop_last_latent_chunk = True

# Training parameters
va_robotwin_train_cfg.frame_chunk_size = 2
va_robotwin_train_cfg.learning_rate = 4e-5
va_robotwin_train_cfg.beta1 = 0.9
va_robotwin_train_cfg.beta2 = 0.95
va_robotwin_train_cfg.weight_decay = 0.1
va_robotwin_train_cfg.warmup_steps = 100
va_robotwin_train_cfg.batch_size = 1
va_robotwin_train_cfg.gradient_accumulation_steps = 4
va_robotwin_train_cfg.num_steps = 10000
