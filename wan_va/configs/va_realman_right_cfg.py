# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import torch
from easydict import EasyDict

from .shared_config import va_shared_cfg

va_realman_right_cfg = EasyDict(__name__='Config: VA realman')
va_realman_right_cfg.update(va_shared_cfg)
va_shared_cfg.infer_mode = 'server'

va_realman_right_cfg.wan22_pretrained_model_name_or_path = "/home/jiaxin/src/lingbot-va/base_model"

va_realman_right_cfg.attn_window = 30
va_realman_right_cfg.frame_chunk_size = 4
va_realman_right_cfg.env_type = 'realman'

va_realman_right_cfg.height = 256
va_realman_right_cfg.width = 320
va_realman_right_cfg.action_dim = 30
va_realman_right_cfg.action_per_frame = 20
va_realman_right_cfg.obs_cam_keys = [
    'head_camera_image', 'left_wrist_image',
    'right_wrist_image'
]
va_realman_right_cfg.guidance_scale = 5
va_realman_right_cfg.action_guidance_scale = 1

va_realman_right_cfg.num_inference_steps = 5
va_realman_right_cfg.video_exec_step = -1
va_realman_right_cfg.action_num_inference_steps = 10

va_realman_right_cfg.snr_shift = 5.0
va_realman_right_cfg.action_snr_shift = 1.0

va_realman_right_cfg.used_action_channel_ids = list(range(14, 21)) + list(range(
    28, 29)) + list(range(21, 28)) + list(range(29, 30))
inverse_used_action_channel_ids = [len(va_realman_right_cfg.used_action_channel_ids)
                                   ] * va_realman_right_cfg.action_dim
for i, j in enumerate(va_realman_right_cfg.used_action_channel_ids):
    inverse_used_action_channel_ids[j] = i
va_realman_right_cfg.inverse_used_action_channel_ids = inverse_used_action_channel_ids

va_realman_right_cfg.action_norm_method = 'quantiles'
va_realman_right_cfg.norm_stat = {
    "q01": [0.] * 14 + [
        -1.164239,                                                                                                                                 
        -2.090835,                                                                                                                                 
        -0.118106,                                                                                                                                 
        -0.254591,                                                                                                                                 
        -0.638145,                                                                                                                                 
        -1.789521,                                                                                                                                 
        -0.196367,                                                                                                                                 
        0.007750,                                                                                                                                  
        0.480275,                                                                                                                                  
        1.812936,                                                                                                                                  
        -2.319682,                                                                                                                                 
        -1.904005,                                                                                                                                 
        0.039654,                                                                                                                                  
        0.428094,                                                                                                                                  
        -1.130175,                                                                                                                                 
        0.121333,
    ],
    "q99": [0.] * 14 + [
        -0.087389,
        -1.788631,
        1.290688,
        1.716444,
        0.684169,
        0.136485,
        0.757805,
        0.608083,
        1.373053,
        2.090730,
        -0.865392,
        -0.410479,
        1.076798,
        2.057958,
        1.100752,
        0.962500,
    ]
}
