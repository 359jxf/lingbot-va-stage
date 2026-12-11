# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import os
from easydict import EasyDict
from .va_robotwin_cfg import va_robotwin_cfg

va_robotwin_i2va_dual_cfg = EasyDict(__name__='Config: VA robotwin i2va dual-frame')
va_robotwin_i2va_dual_cfg.update(va_robotwin_cfg)

va_robotwin_i2va_dual_cfg.wan22_pretrained_model_name_or_path = "/home/jiaxin/src/lingbot-va/robotwin_model"
va_robotwin_i2va_dual_cfg.input_img_path = 'example/robotwin/start'
va_robotwin_i2va_dual_cfg.goal_img_path = 'example/robotwin/goal'
va_robotwin_i2va_dual_cfg.empty_emb_path = os.path.join(
    "/home/jiaxin/.cache/huggingface/lerobot/lingbot/robotwin_clean", 'empty_emb.pt')
va_robotwin_i2va_dual_cfg.num_chunks_to_infer = 10
va_robotwin_i2va_dual_cfg.dual_frame_cond = True
va_robotwin_i2va_dual_cfg.guidance_scale = 1
va_robotwin_i2va_dual_cfg.infer_mode = 'i2va_dual'
