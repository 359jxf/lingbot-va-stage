# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from easydict import EasyDict
from .va_realman_left_cfg import va_realman_left_cfg
import os

va_realman_train_left_cfg = EasyDict(__name__='Config: VA realman train')
va_realman_train_left_cfg.update(va_realman_left_cfg)

# va_realman_train_left_cfg.resume_from = '/home/jiaxin/src/lingbot-va/train_out/checkpoints_cleanpose/checkpoint_step_15000'

va_realman_train_left_cfg.dataset_path = '/home/jiaxin/.cache/huggingface/lerobot/mailtaii/sorting_demo_both_policy_0427_cleanpose_left'
va_realman_train_left_cfg.empty_emb_path = os.path.join(va_realman_train_left_cfg.dataset_path, 'empty_emb.pt')
va_realman_train_left_cfg.enable_wandb = True
va_realman_train_left_cfg.load_worker = 16
va_realman_train_left_cfg.save_interval = 5000
va_realman_train_left_cfg.gc_interval = 50
va_realman_train_left_cfg.cfg_prob = 0.1

# Training parameters
va_realman_train_left_cfg.learning_rate = 1e-5
va_realman_train_left_cfg.beta1 = 0.9
va_realman_train_left_cfg.beta2 = 0.95
va_realman_train_left_cfg.weight_decay = 0.1
va_realman_train_left_cfg.warmup_steps = 10
va_realman_train_left_cfg.batch_size = 1 
va_realman_train_left_cfg.gradient_accumulation_steps = 1
va_realman_train_left_cfg.num_steps = 15000
