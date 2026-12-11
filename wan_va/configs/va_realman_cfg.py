# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import torch
from easydict import EasyDict

from .shared_config import va_shared_cfg

va_realman_cfg = EasyDict(__name__='Config: VA realman')
va_realman_cfg.update(va_shared_cfg)
va_shared_cfg.infer_mode = 'server'

va_realman_cfg.wan22_pretrained_model_name_or_path = "/home/jiaxin/src/lingbot-va/base_model"

va_realman_cfg.attn_window = 30
va_realman_cfg.frame_chunk_size = 4
va_realman_cfg.env_type = 'realman'

va_realman_cfg.height = 256
va_realman_cfg.width = 320
va_realman_cfg.action_dim = 30
va_realman_cfg.action_per_frame = 20
va_realman_cfg.obs_cam_keys = [
    'head_camera_image', 'left_wrist_image',
    'right_wrist_image'
]
va_realman_cfg.guidance_scale = 5
va_realman_cfg.action_guidance_scale = 1

va_realman_cfg.num_inference_steps = 5
va_realman_cfg.video_exec_step = -1
va_realman_cfg.action_num_inference_steps = 10

va_realman_cfg.snr_shift = 5.0
va_realman_cfg.action_snr_shift = 1.0

va_realman_cfg.used_action_channel_ids = list(range(14, 21)) + list(range(
    28, 29)) + list(range(21, 28)) + list(range(29, 30))
inverse_used_action_channel_ids = [len(va_realman_cfg.used_action_channel_ids)
                                   ] * va_realman_cfg.action_dim
for i, j in enumerate(va_realman_cfg.used_action_channel_ids):
    inverse_used_action_channel_ids[j] = i
va_realman_cfg.inverse_used_action_channel_ids = inverse_used_action_channel_ids

va_realman_cfg.action_norm_method = 'quantiles'
va_realman_cfg.norm_stat = {
    "q01": [0.] * 14 + [
        -1.30550839805007,
        -2.09096239695549,
        -0.11833676894009114,
        -0.2522977756977081,
        -0.7318890634059906,
        -1.9330450006067752,
        -0.7958381584167481,
        0.007673999786376953,
        0.10723620209991933,
        1.736370096874237,
        -2.2153069075345995,
        -2.01588226917088,
        -0.7043160204410553,
        -0.06912059136033058,
        -0.9810811267852784,
        0.1214469342648983
    ],
    "q99": [0.] * 14 + [
        -0.08773622902035716,
        -1.708495994091034,
        2.121912036985159,
        1.7290905929207803,
        0.6839857019782065,
        0.13343693905472787,
        0.7576521041870117,
        0.9149326245307922,
        1.3435190763548017,
        2.0881608150959017,
        0.28195722045898464,
        0.22084127190709113,
        0.9863629729747772,
        2.08248978959322,
        0.9030906330108639,
        0.9487452000543476
    ]
}
