#!/usr/bin/env python3
"""Controlled good/weak Action Model attention-value comparison.

By default this runs Experiment 1 (``own_video``): each checkpoint is measured
with its own generated video.  Pass ``--video-condition fixed_good_video`` for
Experiment 2, which fixes the good-model video latent.  Each model always
builds K/V in its own parameter basis; numeric cross-checkpoint K/V is not
copied.  Controlled real rollouts report task success.
"""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.robotwin import eval_policy_rollout_video_branch_contribution as controlled
from evaluation.robotwin.test_render import Sapien_TEST


def _has_option(option):
    return option in sys.argv or any(
        argument.startswith(option + "=") for argument in sys.argv
    )


def main():
    if not _has_option("--layers"):
        sys.argv.extend(["--layers", "10,15,20,25,29"])
    if not _has_option("--video-condition"):
        sys.argv.extend(["--video-condition", "own_video"])
    Sapien_TEST()
    controlled.run(controlled.parse_args())


if __name__ == "__main__":
    main()
