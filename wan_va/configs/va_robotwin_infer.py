# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from easydict import EasyDict

from .va_robotwin_cfg import va_robotwin_cfg

va_robotwin_infer_cfg = EasyDict(__name__='Config: VA robotwin infer')
va_robotwin_infer_cfg.update(va_robotwin_cfg)

va_robotwin_infer_cfg.wan22_pretrained_model_name_or_path = "/home/jiaxin/src/lingbot-va/base_model"
