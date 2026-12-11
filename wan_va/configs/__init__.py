# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from .va_franka_cfg import va_franka_cfg
from .va_franka_i2va import va_franka_i2va_cfg
from .va_robotwin_cfg import va_robotwin_cfg
from .va_robotwin_i2va import va_robotwin_i2va_cfg
from .va_robotwin_i2va_dual import va_robotwin_i2va_dual_cfg
from .va_robotwin_infer import va_robotwin_infer_cfg
from .va_robotwin_train_cfg import va_robotwin_train_cfg
from .va_demo_train_cfg import va_demo_train_cfg
from .va_demo_cfg import va_demo_cfg
from .va_demo_i2va import va_demo_i2va_cfg
from .va_libero_cfg import va_libero_cfg
from .va_libero_train_cfg import va_libero_train_cfg
from .va_libero_i2va import va_libero_i2va_cfg
from .va_libero_infer import va_libero_infer_cfg
from .va_realman_cfg import va_realman_cfg
from .va_realman_left_cfg import va_realman_left_cfg
from .va_realman_right_cfg import va_realman_right_cfg
from .va_realman_train_cfg import va_realman_train_cfg
from .va_realman_train_left_cfg import va_realman_train_left_cfg
from .va_realman_train_right_cfg import va_realman_train_right_cfg
from .va_realman_i2va import va_realman_i2va_cfg
from .va_realman_infer_both import va_realman_infer_cfg
from .va_realman_infer_left import va_realman_infer_left_cfg
from .va_realman_infer_right import va_realman_infer_right_cfg

VA_CONFIGS = {
    'franka': va_franka_cfg,
    'franka_i2av': va_franka_i2va_cfg,

    'robotwin': va_robotwin_cfg,
    'robotwin_infer': va_robotwin_infer_cfg,
    'robotwin_i2av': va_robotwin_i2va_cfg,
    'robotwin_i2av_dual': va_robotwin_i2va_dual_cfg,
    'robotwin_train': va_robotwin_train_cfg,

    'demo': va_demo_cfg,
    'demo_train': va_demo_train_cfg,
    'demo_i2av': va_demo_i2va_cfg,

    'libero': va_libero_cfg,
    'libero_train': va_libero_train_cfg,
    'libero_i2av': va_libero_i2va_cfg,
    'libero_infer': va_libero_infer_cfg,
    'realman': va_realman_cfg,
    'realman_left': va_realman_left_cfg,
    'realman_right': va_realman_right_cfg,
    'realman_train': va_realman_train_cfg,
    'realman_train_left': va_realman_train_left_cfg,
    'realman_train_right': va_realman_train_right_cfg,
    'realman_i2av': va_realman_i2va_cfg,
    'realman_infer': va_realman_infer_cfg,
    'realman_infer_left': va_realman_infer_left_cfg,
    'realman_infer_right': va_realman_infer_right_cfg,
}