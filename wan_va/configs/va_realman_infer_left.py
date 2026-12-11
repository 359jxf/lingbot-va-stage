# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from easydict import EasyDict

from .va_realman_left_cfg import va_realman_left_cfg

va_realman_infer_left_cfg = EasyDict(__name__='Config: VA realman infer left')
va_realman_infer_left_cfg.update(va_realman_left_cfg)

va_realman_infer_left_cfg.wan22_pretrained_model_name_or_path = "/home/jiaxin/src/lingbot-va/realman_model"
