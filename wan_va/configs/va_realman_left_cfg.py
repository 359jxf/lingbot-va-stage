# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import torch
from easydict import EasyDict

from .shared_config import va_shared_cfg

va_realman_left_cfg = EasyDict(__name__='Config: VA realman')
va_realman_left_cfg.update(va_shared_cfg)
va_shared_cfg.infer_mode = 'server'

va_realman_left_cfg.wan22_pretrained_model_name_or_path = "/home/jiaxin/src/lingbot-va/base_model"

va_realman_left_cfg.attn_window = 30
va_realman_left_cfg.frame_chunk_size = 4
va_realman_left_cfg.env_type = 'realman'

va_realman_left_cfg.height = 256
va_realman_left_cfg.width = 320
va_realman_left_cfg.action_dim = 30
va_realman_left_cfg.action_per_frame = 20
va_realman_left_cfg.obs_cam_keys = [
    'head_camera_image', 'left_wrist_image',
    'right_wrist_image'
]
va_realman_left_cfg.guidance_scale = 5
va_realman_left_cfg.action_guidance_scale = 1

va_realman_left_cfg.num_inference_steps = 5
va_realman_left_cfg.video_exec_step = -1
va_realman_left_cfg.action_num_inference_steps = 10

va_realman_left_cfg.snr_shift = 5.0
va_realman_left_cfg.action_snr_shift = 1.0

va_realman_left_cfg.used_action_channel_ids = list(range(14, 21)) + list(range(
    28, 29)) + list(range(21, 28)) + list(range(29, 30))
inverse_used_action_channel_ids = [len(va_realman_left_cfg.used_action_channel_ids)
                                   ] * va_realman_left_cfg.action_dim
for i, j in enumerate(va_realman_left_cfg.used_action_channel_ids):
    inverse_used_action_channel_ids[j] = i
va_realman_left_cfg.inverse_used_action_channel_ids = inverse_used_action_channel_ids

va_realman_left_cfg.action_norm_method = 'quantiles'
va_realman_left_cfg.norm_stat = {
    "q01": [0.] * 14 + [
        -1.353971,
        -2.090782,
        0.851721,
        0.430817,
        -0.764078,
        -1.951705,
        -0.890912,
        0.007083,
        0.104283,
        1.550184,
        -1.533464,
        -2.017897,
        -0.704083,
        -0.076707,
        -0.961799,
        0.122667,
    ],
    "q99": [0.] * 14 + [
        -0.392028,
        -1.675125,
        2.182971,
        1.766106,
        -0.030543,
        -0.525170,
        0.821131,
        0.923917,
        1.118215,
        2.084691,
        0.294489,
        0.222826,
        0.601283,
        2.084045,
        0.321333,
        0.298000,
    ]
}
