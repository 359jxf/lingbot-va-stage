# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from easydict import EasyDict
from .va_robotwin_cfg import va_robotwin_cfg

va_robotwin_i2va_cfg = EasyDict(__name__='Config: VA robotwin i2va')
va_robotwin_i2va_cfg.update(va_robotwin_cfg)

va_robotwin_i2va_cfg.wan22_pretrained_model_name_or_path = "/home/jiaxin/src/lingbot-va/robotwin_model"
va_robotwin_i2va_cfg.input_img_path = '/home/jiaxin/src/lingbot-va/visualization/videos/20260624_155814_real_images_resized/'
va_robotwin_i2va_cfg.input_act_path = '/home/jiaxin/src/lingbot-va/train_out/actions_reconstruct.txt'
va_robotwin_i2va_cfg.empty_emb_path = '/home/jiaxin/src/lingbot-va/data_utils/empty_emb.pt'
va_robotwin_i2va_cfg.num_chunks_to_infer = 10
va_robotwin_i2va_cfg.prompt = "Lift the narrow-necked bottle from the table upright"
va_robotwin_i2va_cfg.infer_mode = 'v_idm'