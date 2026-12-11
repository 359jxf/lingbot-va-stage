# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from easydict import EasyDict
from .va_realman_cfg import va_realman_cfg

va_realman_i2va_cfg = EasyDict(__name__='Config: VA realman i2va')
va_realman_i2va_cfg.update(va_realman_cfg)

va_realman_i2va_cfg.wan22_pretrained_model_name_or_path = "/home/jiaxin/src/lingbot-va/realman_model"
va_realman_i2va_cfg.input_img_path = 'example/realman'
va_realman_i2va_cfg.num_chunks_to_infer = 10
va_realman_i2va_cfg.prompt = 'Pick up one small box using right arm.'
va_realman_i2va_cfg.infer_mode = 'i2va'