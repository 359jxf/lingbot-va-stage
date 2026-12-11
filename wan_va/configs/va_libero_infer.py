# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from easydict import EasyDict

from .va_libero_cfg import va_libero_cfg

va_libero_infer_cfg = EasyDict(__name__='Config: VA libero infer')
va_libero_infer_cfg.update(va_libero_cfg)

va_libero_infer_cfg.wan22_pretrained_model_name_or_path = "/home/jiaxin/src/lingbot-va/libero_demo_model"
