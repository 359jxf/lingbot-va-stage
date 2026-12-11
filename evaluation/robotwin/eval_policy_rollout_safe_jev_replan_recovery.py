import sys
import os
import subprocess
import logging
import re
import math
import cv2
from pathlib import Path
import requests

# SAPIEN/ODIN denoiser is known to be unstable on some driver / GPU
# combinations. Default to disabling it for rollout unless the caller
# explicitly opts in.
os.environ.setdefault("SAPIEN_RT_DENOISER", "none")

lingbot_root = Path("/home/jiaxin/src/lingbot-va")
if str(lingbot_root) not in sys.path:
    sys.path.insert(0, str(lingbot_root))

robowin_root = Path("/home/jiaxin/src/RoboTwin")
if str(robowin_root) not in sys.path:
    sys.path.insert(0, str(robowin_root))

safe_qwen_root = Path("/home/jiaxin/src/safe-qwen")
if str(safe_qwen_root) not in sys.path:
    sys.path.insert(0, str(safe_qwen_root))
import jev_s1 as jev_prompt_a
import jev_s2 as jev_prompt_b

os.chdir(robowin_root)

from envs import CONFIGS_PATH
from envs.utils.create_actor import UnStableError

import numpy as np
import traceback

import yaml
import importlib
import argparse

from description.utils.generate_episode_instructions import *

import imageio
import json
from tqdm import tqdm

from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy
from evaluation.robotwin.test_render import Sapien_TEST

from evaluation.robotwin.online_rollout_utils import (
    OnlineDataBuffer,
    OnlineEvalStats,
    action_step_to_ee_action,
    action_steps_to_tensor,
    infer_online_eval_resume_state,
    normalize_video_frames,
    pred_frames_to_obs_sequence,
    split_tshape_video,
)

ANSI_RESET = "\033[0m"
ANSI_BOLD_YELLOW = "\033[1;33m"
ANSI_BOLD_MAGENTA = "\033[1;35m"
ANSI_BOLD_GREEN = "\033[1;32m"
ANSI_BOLD_CYAN = "\033[1;36m"


def highlighted_log(message, color=ANSI_BOLD_MAGENTA):
    return f"{color}{message}{ANSI_RESET}"


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


class _FilteredLogStream:
    _ansi_re = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
    _step_re = re.compile(r"^\s*step:\s*")

    def __init__(self, stream):
        self.stream = stream
        self._buf = ""  # 行缓存

    def _is_step_line(self, line):
        clean = self._ansi_re.sub("", line).replace("\r", "").strip()
        return self._step_re.match(clean) is not None

    def _is_control_only(self, line):
        return not self._ansi_re.sub("", line).replace("\r", "").strip()

    def write(self, data):
        # 把新数据加入缓冲区，按换行分割完整行
        self._buf += data
        if "\n" not in self._buf:
            return

        lines = self._buf.split("\n")
        # 保留最后一段不完整行在缓存
        self._buf = lines.pop()

        for line in lines:
            line = f"{line}\n"
            # 过滤 step 行、纯回车/控制字符行，其余正常打印
            if self._is_control_only(line) or self._is_step_line(line):
                continue
            self.stream.write(line)
        self.stream.flush()

    def flush(self):
        if self._buf:
            # 剩余缓存不包含step才输出
            if not self._is_control_only(self._buf) and not self._is_step_line(self._buf):
                self.stream.write(self._buf)
            self._buf = ""
        self.stream.flush()


def _setup_rollout_logging(log_dir: Path) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "eval_policy_rollout.log"
    # 先以w模式打开一次，直接清空原有内容
    with open(log_path, "w", encoding="utf-8") as f:
        pass
    # 再用追加模式正常写入
    log_file = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, _FilteredLogStream(log_file))
    sys.stderr = _Tee(sys.__stderr__, _FilteredLogStream(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

    return log_path


def _update_progress_postfix(progress, stats):
    progress.set_postfix({
        "task_sr": f"{stats.task_success}/{max(1, stats.task_total)}",
        "policy_ok": f"{stats.policy_rollout_ok}/{max(1, stats.policy_rollout_total)}",
    })


def write_json(data: dict, fpath: Path) -> None:
    """Write data to a JSON file.

    Creates parent directories if they don't exist.

    Args:
        data (dict): The dictionary to write.
        fpath (Path): The path to the output JSON file.
    """
    fpath.parent.mkdir(exist_ok=True, parents=True)
    with open(fpath, "w") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)




class JevExecutionDetector:
    """Online Prompt-B detector using TypeSafe's official System One API."""

    input_mode = "jev_rgb_storyboard"
    head_name = "execution_deviation_from_plan_present"
    target_mode = "jev_prompt_b"

    def __init__(self, deviation_threshold=0.5, stability_threshold=0.5,
                 actions_per_observation=4, timeout=180, no_proxy=False):
        jev_prompt_a.load_dotenv(safe_qwen_root / ".env")
        self.api_key = os.environ.get("TYPESAFE_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                f"TYPESAFE_API_KEY is not set in the environment or {safe_qwen_root / '.env'}"
            )
        self.deviation_threshold = float(deviation_threshold)
        self.stability_threshold = float(stability_threshold)
        self.actions_per_observation = int(actions_per_observation)
        self.timeout = float(timeout)
        self.session = requests.Session()
        if no_proxy:
            self.session.trust_env = False
        self.instruction = ""
        self.total_updates = 0
        self.episode_usage = []
        self.reset()

    def reset(self):
        self.predicted = []
        self.chunk_start = None
        self.planned_frame_count = 0
        self.chunk_updates = 0
        self.deviation_latched = False
        self.non_normal_streak = 0

    def set_instruction(self, prompt):
        self.instruction = str(prompt)

    def begin_prediction_chunk(self, predicted_frames, predicted_actions=None,
                               current_observation=None, **_):
        self.predicted = list(predicted_frames or [])
        if not self.predicted:
            raise ValueError("Jev detector requires decoded predicted RGB frames")
        if current_observation is None:
            raise ValueError("Jev detector requires the real chunk-start observation")
        self.chunk_start = current_observation
        action_array = np.asarray(predicted_actions)
        if action_array.ndim == 3:
            action_count = int(action_array.shape[1] * action_array.shape[2])
        elif action_array.ndim >= 1:
            action_count = int(action_array.shape[0])
        else:
            raise ValueError(f"Unexpected candidate action shape: {action_array.shape}")
        self.planned_frame_count = max(
            1, math.ceil(action_count / self.actions_per_observation)
        )
        self.chunk_updates = 0
        self.deviation_latched = False
        self.non_normal_streak = 0

    @staticmethod
    def _noul(answers, key):
        answer = answers.get(key, {})
        return float(answer.get("noul", 0.0)) if answer.get("type") == "noul" else 0.0

    def update_real_observations(self, real_prefix):
        if not real_prefix:
            raise ValueError("Jev detector requires at least one executed real observation")
        current_index = len(real_prefix) - 1
        milestone_indices = jev_prompt_b.plan_milestone_indices(len(self.predicted))
        plan_rows = [("CURRENT\nchunk start", self.chunk_start, False)]
        plan_rows.extend(
            (f"PLAN {percent}%\npred {index:02d}", self.predicted[index], False)
            for percent, index in zip((25, 50, 75, 100), milestone_indices)
        )
        context_indices, stability_indices = jev_prompt_b.real_history_windows(current_index)
        total = self.planned_frame_count
        context_rows = [
            (f"REAL {index + 1}/{total}" + ("\nCURRENT" if index == current_index else ""),
             real_prefix[index], index == current_index)
            for index in context_indices
        ]
        stability_rows = [
            (f"REAL {index + 1}/{total}" + ("\nCURRENT" if index == current_index else ""),
             real_prefix[index], index == current_index)
            for index in stability_indices
        ]
        real_rows = list(context_rows)
        if context_rows:
            real_rows.append((
                "CURRENT STABILITY WINDOW — use only the rows below for stability",
                None, False,
            ))
        real_rows.extend(stability_rows)
        pages = [
            ("plan", jev_prompt_b.page_image(
                plan_rows, (256, 160),
                "Chunk Plan: Current | 25% | 50% | 75% | 100%",
            )),
            ("real", jev_prompt_b.page_image(
                real_rows, (256, 160),
                f"Real Execution: collected {len(real_prefix)}/{total} chunk frames",
            )),
        ]
        assets, references = {}, []
        try:
            for page_index, (kind, page) in enumerate(pages, 1):
                reference, asset = jev_prompt_a.storyboard_asset(
                    page, f"online-prompt-b-{kind}-{page_index:03d}"
                )
                assets[reference] = asset
                references.append(reference)
        finally:
            for _, page in pages:
                page.close()
        state = {
            "evaluation_instructions": jev_prompt_b.PROMPT_B,
            "task_instruction": self.instruction,
            "current_real_frame_index": current_index,
            "real_chunk_progress": f"{len(real_prefix)}/{total}",
            "plan_milestone_predicted_indices": milestone_indices,
            "sparse_context_indices": context_indices,
            "stability_window_indices": stability_indices,
            "stability_window_complete": len(stability_indices) == 3,
            "storyboard_pages": references,
        }
        payload = {
            "model": jev_prompt_b.MODEL,
            "state": state,
            "assets": assets,
            "questions": jev_prompt_b.QUESTIONS,
        }
        try:
            response = self.session.post(
                jev_prompt_b.API_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "TypeSafe-Danger-Zone-Images": "true",
                },
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as error:
            body = error.response.text if error.response is not None else ""
            raise RuntimeError(f"TypeSafe Jev request failed: {error}\n{body}") from error
        result = response.json()
        answers = result.get("answers", {})
        deviation = self._noul(answers, "execution_deviation_from_plan_present")
        stability = self._noul(answers, "stable_retry_state_visible")
        stability_window_complete = len(stability_indices) == 3
        deviation_just_latched = (
            not self.deviation_latched and deviation > self.deviation_threshold
        )
        if deviation > self.deviation_threshold:
            self.deviation_latched = True
        actionable = (
            self.deviation_latched
            and stability > self.stability_threshold
        )
        self.non_normal_streak = 1 if self.deviation_latched else 0
        self.chunk_updates += 1
        self.total_updates += 1
        usage = result.get("usage", {})
        billing = jev_prompt_a.billing_summary(usage)
        self.episode_usage.append(billing)
        message = (
            "[jev] "
            f"frame={current_index} deviation={deviation:.4f} "
            f"stable={stability:.4f} latched={self.deviation_latched} "
            f"actionable={actionable} input_tokens={billing['input_tokens']} "
            f"output_tokens={billing['output_tokens']} "
            f"cost_usd={billing['total_cost_usd']:.10f}"
        )
        if actionable:
            message = highlighted_log(message, ANSI_BOLD_MAGENTA)
        elif deviation_just_latched:
            message = highlighted_log(message, ANSI_BOLD_YELLOW)
        print(message, flush=True)
        return {
            "score": deviation,
            "failure_probability": deviation,
            "normal_probability": 1.0 - deviation,
            "deviation_threshold": self.deviation_threshold,
            "stability_threshold": self.stability_threshold,
            "stable_retry_state_visible": stability,
            "stability_window_complete": bool(stability_window_complete),
            "deviation_latched": bool(self.deviation_latched),
            "deviation_just_latched": bool(deviation_just_latched),
            "recovery_actionable": bool(actionable),
            "answers": answers,
            "usage": usage,
            "billing": billing,
            "history_len": self.chunk_updates,
            "total_updates": self.total_updates,
            "aligned_prediction_index": min(current_index, len(self.predicted) - 1),
            "dtw_match_pred_idx": min(current_index, len(self.predicted) - 1),
            "alignment_confidence": 1.0,
            "alignment_cost": 0.0,
            "diverged": bool(self.deviation_latched),
            "feature_mask_valid": 1,
        }


def execute_action_chunk_safe(
    task_env,
    action,
    init_eef_pose,
    prompt,
    format_obs_fn,
    start_frame_idx=0,
    safe_detector=None,
    pred_frames=None,
    stop_on_safe_detection=False,
    mismatch_log_prefix=None,
    rollout_log_prefix=None,
    detector_frame_history=None,
    safe_detector_threshold=0.5,
    detector_stop_count=1,
    safe_detector_observation_interval_actions=4,
    terminal_anchor_grace_frames=0,
    max_env_steps=None,
    replan_cooldown_actions_remaining=0,
):
    action = np.asarray(action)
    assert action.shape[2] % 4 == 0
    action_per_frame = action.shape[2] // 4

    def rollout_log(message):
        if rollout_log_prefix:
            print(f"{rollout_log_prefix} {message}", flush=True)

    latent_detector_history = detector_frame_history if detector_frame_history is not None else []
    detector_history_start = len(latent_detector_history)
    detected_mismatch = {"result": None, "pred_index": None}
    safe_detector_threshold = float(safe_detector_threshold)
    if not 0.0 <= safe_detector_threshold <= 1.0:
        raise ValueError("safe_detector_threshold must be in [0, 1]")
    detector_stop_count = int(detector_stop_count)
    if detector_stop_count < 1:
        raise ValueError("detector_stop_count must be at least 1")
    cooldown_remaining = int(replan_cooldown_actions_remaining)
    if cooldown_remaining < 0:
        raise ValueError("replan_cooldown_actions_remaining must be non-negative")
    safe_detector_observation_interval_actions = int(
        safe_detector_observation_interval_actions
    )
    if safe_detector_observation_interval_actions < 1:
        raise ValueError(
            "safe_detector_observation_interval_actions must be at least 1"
        )
    terminal_anchor_grace_frames = int(terminal_anchor_grace_frames)
    if terminal_anchor_grace_frames < 0:
        raise ValueError("terminal_anchor_grace_frames must be non-negative")
    terminal_freeze_latched = False
    def update_detector(real_obs_prefix):
        if safe_detector is None:
            return None
        frame_idx = len(real_obs_prefix or []) - 1
        if frame_idx < 0:
            raise ValueError("JEV detector requires a real observation frame.")
        result = safe_detector.update_real_observations(real_obs_prefix)
        if result["failure_probability"] > safe_detector_threshold:
            safe_detector.non_normal_streak += 1
        else:
            safe_detector.non_normal_streak = 0
        result["non_normal_streak"] = int(safe_detector.non_normal_streak)
        result["detector_stop_count"] = detector_stop_count
        latent_detector_history.append({
            "model_version": "jev",
            "onset_target_mode": safe_detector.target_mode,
            "onset_head": safe_detector.head_name,
            "onset_horizon": None,
            "onset_probability": float(result["score"]),
            "comparison": ">",
            "above_threshold": bool(result["score"] > safe_detector_threshold),
            "replan": False,
            "replan_suppressed_by_cooldown": False,
            "cooldown_actions_remaining": int(cooldown_remaining),
            "global_update": int(len(latent_detector_history) + 1),
            # Jev samples only post-action observations.  Policy frame 0 is
            # the chunk boundary, so shift its visual-overlay index by one.
            "frame": int(frame_idx + 1),
            "action_step": int(len(executed_steps)),
            "observation_interval_actions": safe_detector_observation_interval_actions,
            "score": float(result["score"]),
            "failure_probability": float(result["failure_probability"]),
            "normal_probability": float(result["normal_probability"]),
            "aligned_prediction_index": int(result["aligned_prediction_index"]),
            "dtw_match_pred_idx": int(result["dtw_match_pred_idx"]),
            "threshold": safe_detector_threshold,
            "safe_detector_threshold": safe_detector_threshold,
            "non_normal_streak": int(result["non_normal_streak"]),
            "detector_stop_count": detector_stop_count,
            "alignment_confidence": float(result["alignment_confidence"]),
            "alignment_cost": float(result["alignment_cost"]),
            "diverged": bool(result["diverged"]),
            "history_len": int(result["history_len"]),
            "total_updates": int(result["total_updates"]),
            "feature_mask_valid": int(result["feature_mask_valid"]),
            "input_mode": safe_detector.input_mode,
            "stable_retry_state_visible": result.get("stable_retry_state_visible"),
            "deviation_threshold": result.get("deviation_threshold", safe_detector_threshold),
            "stability_threshold": result.get("stability_threshold"),
            "stability_window_complete": result.get("stability_window_complete"),
            "deviation_latched": result.get("deviation_latched"),
            "deviation_just_latched": result.get("deviation_just_latched"),
            "recovery_actionable": result.get("recovery_actionable"),
            "jev_answers": result.get("answers"),
            "usage": result.get("usage"),
            "billing": result.get("billing"),
        })
        rollout_log(
            f"safe_detector_{safe_detector.head_name}_{safe_detector.input_mode} "
            f"frame_idx={frame_idx} failure_probability={result['score']:.6e} "
            f"threshold={safe_detector_threshold:.6f} "
            f"non_normal_streak={result['non_normal_streak']}/{detector_stop_count} "
            f"aligned_prediction_index={result['aligned_prediction_index']} "
            f"history_len={result['history_len']}"
        )
        return result

    def stop_for_safe_detector(result, mismatch_pred_index=0):
        nonlocal terminal_freeze_latched
        if result is None:
            return None
        # The final detector frames compare a complete physical outcome with a
        # blurry imagined endpoint.  Do not start an expensive, physically
        # irreversible rollback this late in the candidate; finish the chunk
        # and let the next policy inference replan from the real endpoint.
        remaining_actions = total_i * total_j - start_frame_idx * total_j - len(executed_steps)
        in_terminal_freeze = (
            terminal_anchor_grace_frames > 0
            and remaining_actions < (
                terminal_anchor_grace_frames * safe_detector_observation_interval_actions
            )
        )
        if in_terminal_freeze and result.get("deviation_latched", False):
            terminal_freeze_latched = True
            if latent_detector_history:
                latent_detector_history[-1]["replan_suppressed_by_terminal_freeze"] = True
                latent_detector_history[-1]["terminal_freeze_frames"] = (
                    terminal_anchor_grace_frames
                )
            rollout_log(
                "JEV terminal freeze: deviation is recorded but recovery is "
                f"disabled in the final {terminal_anchor_grace_frames} detector frame(s); "
                f"remaining_actions={remaining_actions}"
            )
            return None
        if not result.get("recovery_actionable", False):
            if result.get("deviation_latched", False):
                rollout_log(
                    "JEV deviation latched, waiting for stable retry state: "
                    f"stability={result.get('stable_retry_state_visible', 0.0):.6f} "
                    f"threshold={safe_detector.stability_threshold:.6f}"
                )
            return None
        if not stop_on_safe_detection:
            rollout_log(
                f"safe_detector failure_probability={result['failure_probability']:.6f} "
                f"> threshold={safe_detector_threshold:.6f}; "
                "detection-only mode, continue execution"
            )
            return None
        if cooldown_remaining > 0:
            if latent_detector_history:
                latent_detector_history[-1]["replan_suppressed_by_cooldown"] = True
                latent_detector_history[-1]["cooldown_actions_remaining"] = int(cooldown_remaining)
            rollout_log(
                f"safe_detector failure_probability={result['failure_probability']:.6f} "
                f"> threshold={safe_detector_threshold:.6f}, but replan cooldown has "
                f"{cooldown_remaining} action(s) remaining; continue execution"
            )
            return None
        detected_mismatch["result"] = result
        detected_mismatch["pred_index"] = mismatch_pred_index
        if latent_detector_history:
            latent_detector_history[-1]["replan"] = True
        # Keep the detector streak across chunk boundaries. It is reset only
        # by a genuinely normal detector frame.
        rollout_log(highlighted_log(
            f"safe_detector failure_probability={result['failure_probability']:.6f} "
            f"> threshold={safe_detector_threshold:.6f}; trigger recovery/replan",
            ANSI_BOLD_MAGENTA,
        ))
        obs = format_obs_fn(task_env.get_obs(), prompt)
        if mismatch_log_prefix:
            print(highlighted_log(
                f"{mismatch_log_prefix} safe_detector "
                f"failure_probability={result['failure_probability']:.6f} "
                f"threshold={safe_detector_threshold:.6f} "
                f"stable={result.get('stable_retry_state_visible')} "
                f"history_len={result['history_len']} — RECOVERY/REPLAN TRIGGERED",
                ANSI_BOLD_MAGENTA,
            ),
                flush=True,
            )
        rollout_log(
            "return stop_on_safe_detector "
            f"executed_steps={len(executed_steps)} key_frames=1 "
            f"mismatch_pred_index={mismatch_pred_index} "
            f"score={result['score']:.6f}"
        )
        return {
            "executed_steps": [],
            "key_frame_list": [obs],
            "mismatch": True,
            "mismatch_pred_index": mismatch_pred_index,
            "safe_detector_mismatch": True,
            "safe_detector_score": result["score"],
            "safe_detector_history_len": result["history_len"],
            "safe_detector_normal_probability": result["normal_probability"],
            "stable_retry_state_visible": result.get("stable_retry_state_visible"),
            "deviation_latched": result.get("deviation_latched"),
            "recovery_actionable": result.get("recovery_actionable"),
            "safe_detector_threshold": safe_detector_threshold,
            "detector_stop_count": detector_stop_count,
            "detector_non_normal_streak": result["non_normal_streak"],
            "dtw_match_pred_idx": result["dtw_match_pred_idx"],
            "safe_detector_frame_history": list(latent_detector_history[detector_history_start:]),
            "env_success": bool(task_env.eval_success),
            "replan_cooldown_actions_remaining": int(cooldown_remaining),
        }

    executed_steps = []
    executed_ee_steps = []
    key_frame_list = [format_obs_fn(task_env.get_obs(), prompt)]
    # Policy cache observations and JEV observations deliberately keep
    # independent cadences.
    detector_observation_list = []
    if safe_detector is not None:
        pred_source = list(pred_frames or [])
        if not pred_source:
            raise ValueError("JEV detector requires decoded policy RGB frames.")
        safe_detector.begin_prediction_chunk(
            pred_source,
            predicted_actions=action,
            current_observation=key_frame_list[0],
        )

    safe_detector_result = None

    i = start_frame_idx
    j = 0
    total_i = action.shape[1]
    total_j = action.shape[2]

    while True:
        # The old implementation repeated ``last_raw_step`` until the aligned
        # prediction video ended.  Prediction latents now keep their native
        # length, so video length is no longer a valid action-loop boundary.
        # End this policy chunk as soon as its action tensor is exhausted.
        if i >= total_i:
            break
        if max_env_steps is not None and int(task_env.take_action_cnt) >= int(max_env_steps):
            rollout_log(
                f"return step_limit take_action_cnt={int(task_env.take_action_cnt)} "
                f"max_env_steps={int(max_env_steps)}"
            )
            break
        raw_action_step = action[:, i, j].flatten()

        executed_steps.append(raw_action_step)
        ee_action_step = action_step_to_ee_action(raw_action_step, init_eef_pose)
        executed_ee_steps.append(np.asarray(ee_action_step).copy())
        task_env.take_action(ee_action_step, action_type='ee')
        if cooldown_remaining > 0:
            cooldown_remaining -= 1

        policy_observation = None
        # ``action_per_frame`` is intentionally action.shape[2] // 4 above:
        # for RoboTwin it is 16 // 4 = 4 low-level actions per real RGB.
        if (j + 1) % action_per_frame == 0:
            policy_observation = format_obs_fn(task_env.get_obs(), prompt)
            key_frame_list.append(policy_observation)

        # Sample and evaluate detector observations at its own action-step
        # cadence. Reuse the policy observation if both schedules coincide.
        if (
            safe_detector is not None
            and len(executed_steps) % safe_detector_observation_interval_actions == 0
        ):
            detector_observation_list.append(
                policy_observation
                if policy_observation is not None
                else format_obs_fn(task_env.get_obs(), prompt)
            )
            safe_detector_result = update_detector(detector_observation_list)
            stopped = stop_for_safe_detector(
                safe_detector_result,
                mismatch_pred_index=safe_detector_result["aligned_prediction_index"],
            )
            if stopped is not None:
                stopped["executed_steps"] = list(executed_steps)
                stopped["executed_ee_steps"] = list(executed_ee_steps)
                # Do not promote a detector-only observation into the policy
                # cache sequence; policy cache cadence remains fixed.
                stopped["key_frame_list"] = list(key_frame_list)
                return stopped

        if (j + 1) % action_per_frame == 0:
            if task_env.eval_success:
                rollout_log(
                    "return env_success "
                    f"executed_steps={len(executed_steps)} key_frames={len(key_frame_list)}"
                )
                break

        j += 1
        if j >= total_j:
            j = 0
            i += 1

    mismatch_result = detected_mismatch["result"]
    reported_detector_result = mismatch_result or safe_detector_result
    has_detector_mismatch = mismatch_result is not None
    return {
        "executed_steps": executed_steps,
        "executed_ee_steps": executed_ee_steps,
        "key_frame_list": key_frame_list,
        "mismatch": has_detector_mismatch,
        "mismatch_pred_index": detected_mismatch["pred_index"],
        "safe_detector_mismatch": has_detector_mismatch,
        "safe_detector_score": reported_detector_result.get("score") if reported_detector_result else None,
        "safe_detector_history_len": (
            reported_detector_result.get("history_len") if reported_detector_result else None
        ),
        "safe_detector_normal_probability": (
            reported_detector_result.get("normal_probability") if reported_detector_result else None
        ),
        "stable_retry_state_visible": (
            reported_detector_result.get("stable_retry_state_visible") if reported_detector_result else None
        ),
        "deviation_latched": (
            reported_detector_result.get("deviation_latched") if reported_detector_result else False
        ),
        "recovery_actionable": (
            reported_detector_result.get("recovery_actionable") if reported_detector_result else False
        ),
        "recovery_cancelled_at_chunk_end": bool(
            terminal_freeze_latched
            or (
                reported_detector_result
                and reported_detector_result.get("deviation_latched", False)
                and not reported_detector_result.get("recovery_actionable", False)
            )
        ),
        "safe_detector_threshold": safe_detector_threshold,
        "dtw_match_pred_idx": (
            reported_detector_result.get("dtw_match_pred_idx") if reported_detector_result else None
        ),
        "safe_detector_frame_history": list(latent_detector_history[detector_history_start:]),
        "replan_cooldown_actions_remaining": int(cooldown_remaining),
        "env_success": bool(task_env.eval_success),
    }


def add_title_bar(img, text, font_scale=0.8, thickness=2):
    """Add a black title bar with text above the image"""
    h, w, _ = img.shape
    bar_height = 40
    
    # Create black background bar
    title_bar = np.zeros((bar_height, w, 3), dtype=np.uint8)
    
    # Calculate text position to center it
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    text_x = (w - text_w) // 2
    text_y = (bar_height + text_h) // 2 - 5
    
    cv2.putText(title_bar, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 
                font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    
    return np.vstack([title_bar, img])

def align_seq_length(short_seq, target_len):
    """
    线性插值生成图像，将短序列平滑对齐到 target_len

    这里不负责做像素反归一化。策略输出的视频帧可能仍处于
    [0, 1] 或 [-1, 1] 浮点值域，如果在这里直接 clip 到 [0, 255]
    再转 uint8，会把大部分像素压成 0，最终可视化黑屏。

    因此这里仅保持原始值域做重采样；真正转成可显示 uint8 的逻辑
    交给下游 pred_frame_to_obs / save_comparison_video。
    :param short_seq: 原图序列 list[BGR/RGB np.array]
    :param target_len: 目标总帧数
    :return: 插值后新序列
    """
    orig_len = len(short_seq)
    if orig_len == target_len:
        return short_seq.copy()
    if orig_len == 0:
        return []
    if orig_len == 1:
        return [short_seq[0].copy() for _ in range(target_len)]

    if isinstance(short_seq[0], dict):
        indices = np.linspace(0, orig_len - 1, num=target_len).round().astype(int)
        indices = np.clip(indices, 0, orig_len - 1)
        return [short_seq[int(i)] for i in indices]

    target_x = np.linspace(0, orig_len - 1, num=target_len)

    new_seq = []
    for x in target_x:
        left_idx = int(np.floor(x))
        right_idx = min(left_idx + 1, orig_len - 1)
        t = x - left_idx
        src_left = np.asarray(short_seq[left_idx])
        src_right = np.asarray(short_seq[right_idx])
        img_left = src_left.astype(np.float32)
        img_right = src_right.astype(np.float32)
        interp_img = (1 - t) * img_left + t * img_right
        if np.issubdtype(src_left.dtype, np.integer) and np.issubdtype(src_right.dtype, np.integer):
            interp_img = np.rint(interp_img)
            info = np.iinfo(src_left.dtype)
            interp_img = np.clip(interp_img, info.min, info.max).astype(src_left.dtype)
        else:
            interp_img = interp_img.astype(np.float32, copy=False)
        new_seq.append(interp_img)

    # print(f"【序列插值对齐】原长度{orig_len} → 目标长度{target_len}，图像线性插值完成")
    return new_seq


def save_comparison_video(real_obs_list, imagined_video, save_path, fps=15, comparison_chunks=None):
    """
    生成可视化对比视频：
    上半部分：真实仿真画面（顶视相机+左右手腕相机横向拼接）
    下半部分：Policy 模型预测的未来想象视频
    新增逻辑：预测图像序列长度自动对齐真实观测帧数，长短序列均匀重采样匹配
    Args:
        real_obs_list: 每一步真实观测字典列表，含三路RGB图像
        imagined_video: Policy 预测的多帧想象画面
        save_path: 输出mp4路径
        fps: 视频帧率
    """
    if not real_obs_list:
        return

    def to_uint8(img):
        img = np.asarray(img)
        if img.dtype != np.uint8:
            if img.size > 0 and img.max() <= 1.0001:
                img = (img * 255).astype(np.uint8)
            else:
                img = np.clip(img, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img)

    def resize_h(img, h):
        img = to_uint8(img)
        if img.shape[0] != h:
            w = max(1, int(img.shape[1] * h / img.shape[0]))
            img = cv2.resize(img, (w, h))
        return np.ascontiguousarray(img)

    def obs_to_row(obs):
        cam_high = obs["observation.images.cam_high"]
        cam_left = obs["observation.images.cam_left_wrist"]
        cam_right = obs["observation.images.cam_right_wrist"]
        base_h = cam_high.shape[0]
        return np.hstack([
            resize_h(cam_high, base_h),
            resize_h(cam_left, base_h),
            resize_h(cam_right, base_h),
        ])

    def imagined_to_row(frame, target_height, target_width):
        if isinstance(frame, dict):
            row = obs_to_row(frame)
        else:
            frame = to_uint8(frame)
            if frame.ndim != 3:
                raise ValueError(
                    f"Expected imagined frame to be HWC image, got shape {frame.shape}. "
                    "Check video normalization upstream."
                )
            cam_high, cam_left, cam_right = split_tshape_video(frame)
            row = np.hstack([
                resize_h(cam_high, target_height),
                resize_h(cam_left, target_height),
                resize_h(cam_right, target_height),
            ])
        if row.shape[1] != target_width:
            row_h = max(1, int(row.shape[0] * target_width / row.shape[1]))
            row = cv2.resize(row, (target_width, row_h))
        return row

    frame_pairs = []
    n_real = len(real_obs_list)
    n_imagined = 0

    if comparison_chunks:
        for chunk in comparison_chunks:
            real_seq = list(chunk.get("real_obs", []))
            imagined_seq = normalize_video_frames(chunk.get("imagined_video"))
            if not real_seq:
                continue
            n_imagined += len(imagined_seq)
            target_len = max(len(real_seq), len(imagined_seq), 1)
            real_aligned = align_seq_length(real_seq, target_len)
            if imagined_seq:
                imagined_aligned = align_seq_length(imagined_seq, target_len)
            else:
                imagined_aligned = [None] * target_len
            frame_pairs.extend(zip(real_aligned, imagined_aligned))
    else:
        imagined_frames = normalize_video_frames(imagined_video) if imagined_video is not None else []
        n_imagined = len(imagined_frames)
        n_frames = max(n_real, n_imagined)
        for i in range(n_frames):
            real_idx = min(i, n_real - 1)
            imagined_idx = min(i, n_imagined - 1) if imagined_frames else None
            frame_pairs.append((
                real_obs_list[real_idx],
                imagined_frames[imagined_idx] if imagined_idx is not None else None,
            ))

    n_frames = len(frame_pairs)
    print(f"Saving video: Real {n_real} frames, Original Imagined {n_imagined} frames, Output {n_frames} frames...")
    final_frames = []

    # 逐帧拼接画面
    for obs, imagined_frame in frame_pairs:
        row_real = obs_to_row(obs)
        row_real = add_title_bar(row_real, "Real Observation (High / Left / Right)")
        target_width = row_real.shape[1]
        target_height = obs["observation.images.cam_high"].shape[0]

        if imagined_frame is not None:
            row_imagined = imagined_to_row(
                imagined_frame,
                target_height=target_height,
                target_width=target_width,
            )
        else:
            # 无预测帧时填充灰色占位图
            row_imagined = np.zeros((target_height, target_width, 3), dtype=np.uint8)
            cv2.putText(row_imagined, "Coming soon", (target_width//2 - 100, 150), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)

        row_imagined = add_title_bar(row_imagined, "Imagined Video Stream")
        # 垂直堆叠真实画面行 + 预测画面行
        full_frame = np.vstack([row_real, row_imagined])
        final_frames.append(full_frame)

    # imageio批量写入mp4
    imageio.mimsave(save_path, final_frames, fps=fps)
    print(f"Combined video saved to: {save_path}")


def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except:
        raise SystemExit("No Task")
    return env_instance


def get_camera_config(camera_type):
    camera_config_path = os.path.join(robowin_root, "task_config/_camera_config.yml")

    assert os.path.isfile(camera_config_path), "task config file is missing"

    with open(camera_config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    assert camera_type in args, f"camera {camera_type} is not defined"
    return args[camera_type]


def get_embodiment_config(robot_file):
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    return embodiment_args


def format_obs(observation, prompt):
    return {
                "observation.images.cam_high": observation["observation"]["head_camera"]["rgb"], # H,W,3
                "observation.images.cam_left_wrist": observation["observation"]["left_camera"]["rgb"],
                "observation.images.cam_right_wrist": observation["observation"]["right_camera"]["rgb"],
                "observation.state": observation["joint_action"]["vector"],
                "task": prompt,
            }

def add_policy_only_chunk_to_policy_buffer(
    policy_buffer,
    task_name,
    prompt,
    now_seed,
    episode,
    chunk_idx,
    action_shape,
    executed_steps,
    real_obs,
    first,
    succ,
    policy_safe=None,
    policy_action=None,
    policy_video=None,
    policy_traceflow=None,
):
    D, C, W = action_shape
    new_C = C-1 if first else C
    target_shape = (D, new_C, W)
    executed_action = action_steps_to_tensor(executed_steps, target_shape)
    policy_safe = policy_safe or {}
    detector_frames = policy_safe.get("safe_detector_frame_history") or []

    policy_buffer.add({
        "task": task_name,
        "prompt": prompt,
        "seed": now_seed,
        "episode": episode,
        "chunk": chunk_idx,
        "policy_action": np.asarray(policy_action) if policy_action is not None else None,
        "policy_video": list(policy_video) if policy_video is not None else None,
        "policy_traceflow": policy_traceflow,
        "policy_observations": real_obs,
        "policy_executed_steps": np.asarray(executed_steps),
        "executed_action": executed_action,
        "real_video": real_obs,
        "policy_safe_detector_score": policy_safe.get("safe_detector_score"),
        "policy_safe_detector_history_len": policy_safe.get("safe_detector_history_len"),
        "policy_safe_detector_normal_probability": policy_safe.get(
            "safe_detector_normal_probability"
        ),
        "policy_safe_detector_threshold": policy_safe.get("safe_detector_threshold"),
        "policy_jev_stable_retry_state_visible": policy_safe.get("stable_retry_state_visible"),
        "policy_jev_deviation_latched": bool(policy_safe.get("deviation_latched", False)),
        "policy_jev_recovery_actionable": bool(policy_safe.get("recovery_actionable", False)),
        "policy_jev_recovery_cancelled_at_chunk_end": bool(
            policy_safe.get("recovery_cancelled_at_chunk_end", False)
        ),
        "policy_safe_detector_frame_history": detector_frames,
        "dtw_match_pred_idx": [
            item.get("dtw_match_pred_idx")
            for item in detector_frames
            if isinstance(item, dict)
        ],
        "policy_mismatch": bool(policy_safe.get("mismatch", False)),
        "policy_safe_detector_mismatch": bool(policy_safe.get("safe_detector_mismatch", False)),
        "env_success": succ,
    })

    return executed_action


def pad_policy_cache_inputs(obs_list, executed_steps, target_shape, obs_per_frame=4):
    """Pad an interrupted chunk to the smallest native cache block.

    RoboTwin stores one key frame per four low-level actions.  LingBot's
    action tensor is [D, C, W] with W=16 actions per cache block, so each
    block corresponds to four already-subsampled key frames.  Consequently
    ``obs_per_frame=4`` is key-frames-per-block, not observations-per-action.
    """
    D, max_frame_num, action_per_frame = target_shape
    obs_list = list(obs_list or [])
    executed_steps = list(executed_steps or [])
    if max_frame_num <= 0 or (not obs_list and not executed_steps):
        return obs_list, np.zeros(target_shape, dtype=np.float32)

    required_by_obs = int(np.ceil(len(obs_list) / float(obs_per_frame))) if obs_list else 0
    required_by_action = int(np.ceil(len(executed_steps) / float(action_per_frame))) if executed_steps else 0
    frame_num = max(1, required_by_obs, required_by_action)
    frame_num = min(max_frame_num, frame_num)

    target_obs_len = frame_num * obs_per_frame
    if obs_list and len(obs_list) < target_obs_len:
        obs_list = obs_list + [obs_list[-1]] * (target_obs_len - len(obs_list))
    elif len(obs_list) > target_obs_len:
        obs_list = obs_list[:target_obs_len]

    cache_action = action_steps_to_tensor(executed_steps, (D, frame_num, action_per_frame))
    return obs_list, cache_action


def _resample_failure_action_time(action, source_positions,
                                  max_source_index=None):
    """Interpolate a compact [C,F,H] failed action along flattened time."""
    action = np.asarray(action, dtype=np.float32)
    channels, frames, actions_per_frame = action.shape
    flat = action.reshape(channels, frames * actions_per_frame)
    max_source_index = (
        flat.shape[1] - 1 if max_source_index is None
        else min(int(max_source_index), flat.shape[1] - 1)
    )
    positions = np.clip(
        np.asarray(source_positions, dtype=np.float32), 0, max_source_index
    )
    left = np.floor(positions).astype(np.int64)
    right = np.minimum(left + 1, flat.shape[1] - 1)
    weight = (positions - left)[None]
    result = flat[:, left] * (1.0 - weight) + flat[:, right] * weight
    return result.reshape(action.shape).astype(action.dtype, copy=False)


def _build_recovery_failure_bank(failed_actions, min_bank_size,
                                 prefix_action_count=0):
    """Build candidate-test-compatible temporal tubes around failed chunks."""
    if not failed_actions:
        return [], [], []
    failure_count = len(failed_actions)
    target_size = max(int(min_bank_size), failure_count)
    base, remainder = divmod(target_size, failure_count)
    variants_per_failure = [
        base + int(remainder > 0 and index >= failure_count - remainder)
        for index in range(failure_count)
    ]
    transforms = [
        ("reference", lambda x: x),
        ("shift_m1", lambda x: x - 1.0),
        ("shift_p1", lambda x: x + 1.0),
        ("shift_m2", lambda x: x - 2.0),
        ("shift_p2", lambda x: x + 2.0),
        ("speed_0p90", lambda x: x * 0.90),
        ("speed_1p10", lambda x: x * 1.10),
        ("speed_0p95_shift_p1", lambda x: x * 0.95 + 1.0),
        ("speed_1p05_shift_m1", lambda x: x * 1.05 - 1.0),
    ]
    bank, names = [], []
    for failure_index, (failed_action, variant_count) in enumerate(zip(
            failed_actions, variants_per_failure)):
        reference = np.asarray(failed_action, dtype=np.float32)
        if reference.ndim != 3:
            raise ValueError(
                f"Expected failed action [C,F,H], got {reference.shape}"
            )
        total_steps = reference.shape[1] * reference.shape[2]
        effective_prefix = (
            total_steps if int(prefix_action_count) == 0
            else min(int(prefix_action_count), total_steps)
        )
        base_positions = np.arange(total_steps, dtype=np.float32)
        for name, transform in transforms[:variant_count]:
            bank.append(_resample_failure_action_time(
                reference,
                transform(base_positions),
                max_source_index=effective_prefix - 1,
            ))
            names.append(f"failure_{failure_index:02d}/{name}")
    return bank, variants_per_failure, names


def _append_distinct_failed_action(failed_actions, action, atol=1e-6):
    """Append a failed chunk unless it is numerically already in the bank."""
    candidate = np.asarray(action, dtype=np.float32)
    nearest_mae = None
    if failed_actions:
        nearest_mae = float(min(
            np.mean(np.abs(candidate - np.asarray(old, dtype=np.float32)))
            for old in failed_actions
        ))
        if nearest_mae <= float(atol):
            return False, nearest_mae
    failed_actions.append(candidate.copy())
    return True, nearest_mae


def _rollback_visual_observation(obs):
    return {key: np.asarray(value).copy() for key, value in obs.items()
            if key.startswith("observation.images.")}


def _rollback_ack(response, name):
    if not isinstance(response, dict) or any(key not in {"server_timing"} for key in response):
        raise RuntimeError(f"policy server did not acknowledge {name}; restart updated wan_va_server.py")


def _rollback_committed_latent(response):
    if not isinstance(response, dict) or "committed_latent" not in response:
        raise RuntimeError("policy server lacks return_committed_latent; restart updated wan_va_server.py")
    return np.asarray(response["committed_latent"], dtype=np.float32)


def rebuild_policy_at_anchor(
    policy_model,
    prompt,
    warmup_groups,
    kv_records,
    current_observation,
):
    """Rewind history, then re-encode the anchor endpoint from current reality.

    LingBot ignores ``obs`` during ordinary inference once ``frame_st_id > 0``.
    Replaying every old committed latent would therefore leave the old anchor
    image as the newest KV state.  Preserve all earlier history, replace the
    final RGB observation of the anchor chunk with the post-reverse real
    observation, and commit that final chunk again through the policy VAE.
    """
    if not kv_records:
        raise ValueError("cannot rebuild an anchor without committed KV records")
    if len(warmup_groups) != len(kv_records) + 1:
        raise ValueError(
            "rollback history mismatch: expected one initial RGB group plus "
            f"one group per KV record, got {len(warmup_groups)} RGB groups and "
            f"{len(kv_records)} KV records"
        )
    if not warmup_groups[-1]:
        raise ValueError("anchor's final RGB observation group is empty")

    rebased_group = [
        {key: np.asarray(value).copy() for key, value in observation.items()}
        for observation in warmup_groups[-1]
    ]
    rebased_group[-1] = _rollback_visual_observation(current_observation)

    policy_model.infer({"reset": True, "prompt": prompt})

    if len(kv_records) == 1:
        # The first committed chunk needs server.init_latent, which is created
        # only by initial policy inference. This also advances the streaming
        # VAE through the initial observation exactly as normal rollout does.
        # Do not call clear_pred_cache here: at frame_st_id==0 the server also
        # clears init_latent and the streaming-VAE feature cache. The following
        # compute_kv_cache already discards the uncommitted prediction cache.
        initial_observation = warmup_groups[0][-1]
        policy_model.infer({"obs": initial_observation, "prompt": prompt})
    else:
        # Warm only the history preceding the final anchor chunk. The final
        # group is encoded below after its endpoint has been replaced.
        for group in warmup_groups[:-1]:
            _rollback_ack(
                policy_model.infer({"warmup_vae_cache": True, "obs": group}),
                "warmup_vae_cache",
            )

    for record in kv_records[:-1]:
        _rollback_ack(policy_model.infer({
            "compute_kv_cache_from_latent": True,
            "committed_latent": record["committed_latent"],
            "state": record["action"],
        }), "compute_kv_cache_from_latent")

    final_response = policy_model.infer({
        "obs": rebased_group,
        "state": kv_records[-1]["action"],
        "compute_kv_cache": True,
        "return_committed_latent": True,
    })
    rebased_latent = _rollback_committed_latent(final_response)
    return rebased_group, rebased_latent


def rebuild_policy_at_initial_anchor(policy_model, prompt):
    """Restore the canonical pre-observation policy state for bootstrap anchor 0.

    Unlike a normal trusted anchor, task initialization has no committed action
    chunk and therefore no KV latent to replay.  A policy reset is the exact
    initial KV/streaming-VAE state; the next rollout iteration will feed the
    post-reverse real initial observation through the ordinary first inference.
    """
    policy_model.infer({"reset": True, "prompt": prompt})


def reverse_to_anchor(
    task_env,
    ee_actions,
    anchor_action_count,
    initial_ee_action,
    step_limit,
    observation_fn=None,
):
    """Replay EE targets backward; sample visual recovery evidence every 4 actions."""
    total = len(ee_actions)
    if anchor_action_count < 0 or anchor_action_count > total:
        raise ValueError("invalid rollback anchor action count")
    if anchor_action_count == 0:
        targets = list(reversed(ee_actions[:max(0, total - 1)]))
        targets.append(np.asarray(initial_ee_action).copy())
    else:
        targets = list(reversed(ee_actions[anchor_action_count - 1:total - 1]))
    if int(task_env.take_action_cnt) + len(targets) > int(step_limit):
        return False, 0, []
    observations = []
    for action_index, target in enumerate(targets, start=1):
        task_env.take_action(np.asarray(target), action_type="ee")
        # Keep detector/cache cadence comparable to normal rollout visualization,
        # while always retaining the final state reached at the anchor.
        if observation_fn is not None and (
            action_index % 4 == 0 or action_index == len(targets)
        ):
            observations.append(observation_fn())
    return True, len(targets), observations


def main(usr_args):
    """
    程序主入口调度函数
    1. 读取任务yaml、相机/机器人配置、随机域参数
    2. 区分单机械臂/双异构机械臂配置
    3. 创建存储目录、打印全局配置信息
    4. 动态加载仿真任务环境
    5. 初始化 Policy WebSocket 客户端和 JEV detector
    6. 调用核心在线评估循环 online_eval_and_collect
    """
    task_name = usr_args["task_name"]
    task_config = usr_args["task_config"]
    ckpt_setting = usr_args["ckpt_setting"]
    save_root = usr_args["save_root"]
    policy_name = usr_args["policy_name"]
    instruction_type = 'seen'
    video_size = None

    # 读取任务专属配置
    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args['task_name'] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = ckpt_setting
    args["save_root"] = save_root

    # 加载机器人本体总配置
    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise "No embodiment files"
        return robot_file

    # 相机配置
    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        _camera_config = yaml.load(f.read(), Loader=yaml.FullLoader)

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = _camera_config[head_camera_type]["h"]
    args["head_camera_w"] = _camera_config[head_camera_type]["w"]

    # 区分两种机械臂配置：
    # 长度1：左右同型号双臂；长度3：左右异构+间距参数
    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise "embodiment items should be 1 or 3"

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    if len(embodiment_type) == 1:
        embodiment_name = str(embodiment_type[0])
    else:
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])

    seed = usr_args["seed"]
    st_seed = 10000 * (1 + seed)
    save_root = Path(args["save_root"]) / "jev-hm-recovery"
    _setup_rollout_logging(save_root)

    if args["eval_video_log"]:
        camera_config = get_camera_config(args["camera"]["head_camera_type"])
        video_size = str(camera_config["w"]) + "x" + str(camera_config["h"])
        # 不使用环境内置视频保存，改用自定义save_comparison_video
        args["eval_video_save_dir"] = None

    print("============= Config =============\n")
    print("\033[95mMessy Table:\033[0m " + str(args["domain_randomization"]["cluttered_table"]))
    print("\033[95mRandom Background:\033[0m " + str(args["domain_randomization"]["random_background"]))
    if args["domain_randomization"]["random_background"]:
        print(" - Clean Background Rate: " + str(args["domain_randomization"]["clean_background_rate"]))
    print("\033[95mRandom Light:\033[0m " + str(args["domain_randomization"]["random_light"]))
    if args["domain_randomization"]["random_light"]:
        print(" - Crazy Random Light Rate: " + str(args["domain_randomization"]["crazy_random_light_rate"]))
    print("\033[95mRandom Table Height:\033[0m " + str(args["domain_randomization"]["random_table_height"]))
    print("\033[95mRandom Head Camera Distance:\033[0m " + str(args["domain_randomization"]["random_head_camera_dis"]))

    print("\033[94mHead Camera Config:\033[0m " + str(args["camera"]["head_camera_type"]) + f", " +
          str(args["camera"]["collect_head_camera"]))
    print("\033[94mWrist Camera Config:\033[0m " + str(args["camera"]["wrist_camera_type"]) + f", " +
          str(args["camera"]["collect_wrist_camera"]))
    print("\033[94mEmbodiment Config:\033[0m " + embodiment_name)
    print("\n==================================")

    # 实例化仿真任务环境
    TASK_ENV = class_decorator(args["task_name"])
    args["policy_name"] = policy_name
    usr_args["left_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][0])
    usr_args["right_arm_dim"] = len(args["right_embodiment_config"]["arm_joints_name"][1])
    test_num = usr_args["test_num"]

    # 连接策略模型；SAFE 触发后仍由同一个 policy 从当前观测重新规划。
    websocket_infer_timeout = usr_args.get("websocket_infer_timeout", 900)
    policy_model = WebsocketClientPolicy(
        port=usr_args['port'],
        request_timeout=websocket_infer_timeout,
        role="policy",
    )
    safe_detector = JevExecutionDetector(
        deviation_threshold=usr_args["jev_deviation_threshold"],
        stability_threshold=usr_args["jev_stability_threshold"],
        actions_per_observation=usr_args.get("safe_detector_observation_interval_actions", 4),
        timeout=usr_args.get("jev_timeout", 180),
        no_proxy=usr_args.get("jev_no_proxy", False),
    )
    # 在线评估
    online_eval_and_collect(task_name,
                            TASK_ENV,
                            args,
                            policy_model,
                            st_seed,
                            save_root,
                            test_num=test_num,
                            video_size=video_size,
                            instruction_type=instruction_type,
                            usr_args=usr_args,
                            safe_detector=safe_detector)


def online_eval_and_collect(task_name,
                            TASK_ENV,
                            args,
                            policy_model,
                            st_seed,
                            save_root,
                            test_num=100,
                            video_size=None,
                            instruction_type=None,
                            usr_args=None,
                            safe_detector=None):
    """
    1.初始化缓存、统计指标；
    2.循环执行test_num个任务 episode；
    3.预运行 demo 校验环境稳定性，不稳定则跳过当前 seed；
    4.生成任务自然语言指令；
    5.重置远端 Policy 模型状态；
    6.单 episode 内循环执行动作块：
      Policy 预测动作 + 未来想象视频；
      执行动作块，用 JEV 比较真实执行与预测计划；
      正常：继续执行当前 Policy chunk；
      偏离且稳定：终止 chunk，回退 anchor 并执行 recovery；
    7.每轮 episode 结束，拼接真实 + 预测画面生成对比视频；
    8.实时更新成功率指标 JSON；
    9.每个 episode 后落盘轨迹 buffer 和评估指标。
    """
    usr_args = usr_args or {}
    print(f"\033[34mTask Name: {args['task_name']}\033[0m")
    print(f"\033[34mPolicy Name: {args['policy_name']}\033[0m")
    print("\033[34mOnline eval + data collection mode\033[0m")

    clear_cache_freq = args["clear_cache_freq"]
    args["eval_mode"] = True
    resume_online_eval = bool(usr_args.get("resume_online_eval", False))
    resume_state = (
        infer_online_eval_resume_state(save_root, task_name, st_seed)
        if resume_online_eval
        else None
    )

    expert_check = True # 预跑demo校验环境稳定性开关
    TASK_ENV.suc = int(resume_state["task_success"]) if resume_state else 0
    TASK_ENV.test_num = int(resume_state["task_total"]) if resume_state else 0

    now_id = int(resume_state["now_id"]) if resume_state else 0
    succ_seed = 0
    suc_test_seed_list = []
    now_seed = int(resume_state["now_seed"]) if resume_state else st_seed
    if resume_state:
        print(
            f"[online_resume] enabled: task_success={TASK_ENV.suc}, "
            f"task_total={TASK_ENV.test_num}, next_seed={now_seed}, "
            f"next_buffer_episode={resume_state['now_id']}"
        )

    # 数据缓存
    policy_buffer_capacity = int(usr_args.get("policy_buffer_capacity"))
    policy_buffer = OnlineDataBuffer("policy", policy_buffer_capacity)
    buffer_dir = save_root / "online_buffers"
    policy_preload_paths = usr_args.get("policy_preload_online_buffer_paths")
    policy_preload_count = int(usr_args.get("policy_preload_online_buffer_count")) if usr_args.get("policy_preload_online_buffer_count") is not None else policy_buffer_capacity

    if resume_online_eval:
        policy_resume_path = buffer_dir / policy_buffer.index_buffer_name
        policy_preloaded = policy_buffer.load_resume(policy_resume_path, max_samples=policy_preload_count)
        policy_buffer.set_next_episode_index(TASK_ENV.test_num)
    else:
        policy_preloaded = policy_buffer.load(policy_preload_paths, count_as_new=True, max_samples=policy_preload_count)
    policy_buffer.dump_latest(buffer_dir)
    print(
        f"[online_buffer] {'resumed' if resume_online_eval else 'preloaded'} policy samples: "
        f"{policy_preloaded}; buffer size: {len(policy_buffer)}; "
        f"new episode start index: {policy_buffer.new_episode_start_index}"
    )
    stats = OnlineEvalStats(
        task_success=TASK_ENV.suc,
        task_total=TASK_ENV.test_num,
        policy_rollout_ok=int(resume_state["policy_rollout_ok"]) if resume_state else 0,
        policy_rollout_total=int(resume_state["policy_rollout_total"]) if resume_state else 0,
        update_count=0,
    ) # 全局统计计数器（匹配成功、不匹配、成功任务等）

    progress = tqdm(
        total=test_num,
        initial=min(TASK_ENV.test_num, test_num),
        desc=f"{task_name} online_eval",
        dynamic_ncols=True,
        leave=True,
        file=sys.__stdout__,
    )
    _update_progress_postfix(progress, stats)
    try:
        while TASK_ENV.test_num < test_num:
            render_freq = args["render_freq"]
            args["render_freq"] = 0

            # 预跑demo校验环境是否稳定
            if expert_check:
                try:
                    TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                    episode_info = TASK_ENV.play_once()
                    TASK_ENV.close_env()
                except UnStableError:
                    TASK_ENV.close_env()
                    now_seed += 1
                    args["render_freq"] = render_freq
                    continue
                except Exception as e:
                    TASK_ENV.close_env()
                    now_seed += 1
                    args["render_freq"] = render_freq
                    print(f"error occurs ! {e}")
                    traceback.print_exc()
                    continue

            # demo校验通过，判定任务是否可行，不可行则跳过
            if (not expert_check) or (TASK_ENV.plan_success and TASK_ENV.check_success()):
                succ_seed += 1
                suc_test_seed_list.append(now_seed)
            else:
                now_seed += 1
                args["render_freq"] = render_freq
                continue

            args["render_freq"] = render_freq
            # 正式初始化当前episode仿真环境
            TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
            episode_info_list = [episode_info["info"]]
            # 生成任务自然语言指令
            results = generate_episode_descriptions(args["task_name"], episode_info_list, test_num)
            instruction = np.random.choice(results[0][instruction_type])
            TASK_ENV.set_instruction(instruction=instruction)

            if TASK_ENV.eval_video_path is not None:
                ffmpeg = subprocess.Popen(
                    [
                        "ffmpeg",
                        "-y",
                        "-loglevel",
                        "error",
                        "-f",
                        "rawvideo",
                        "-pixel_format",
                        "rgb24",
                        "-video_size",
                        video_size,
                        "-framerate",
                        "10",
                        "-i",
                        "-",
                        "-pix_fmt",
                        "yuv420p",
                        "-vcodec",
                        "libx264",
                        "-crf",
                        "23",
                        f"{TASK_ENV.eval_video_path}/episode{TASK_ENV.test_num}.mp4",
                    ],
                    stdin=subprocess.PIPE,
                )
                TASK_ENV._set_eval_video_ffmpeg(ffmpeg)

            succ = False
            prompt = TASK_ENV.get_instruction()
            policy_model.infer(dict(reset=True, prompt=prompt))
            if safe_detector is not None:
                safe_detector.reset()
                safe_detector.set_instruction(prompt)
            detector_frame_history = []

            full_obs_list = []
            gen_video_list = []
            comparison_chunks = []
            full_action_history = []

            initial_obs = TASK_ENV.get_obs()
            init_eef_pose = initial_obs['endpose']['left_endpose'] + \
                [initial_obs['endpose']['left_gripper']] + \
                initial_obs['endpose']['right_endpose'] + \
                [initial_obs['endpose']['right_gripper']]
            init_eef_pose = np.array(init_eef_pose, dtype=np.float64)
            # Bootstrap anchor 0 is the task's physical initial state. It has
            # no committed KV record: its policy state is reconstructed by a
            # reset, while its visual endpoint is retained for accounting and
            # for replacing the initial warmup group after a reverse path.
            initial_anchor_observation = _rollback_visual_observation(
                format_obs(initial_obs, prompt)
            )
            rollback_warmup_groups = [[initial_anchor_observation]]
            rollback_kv_records = []
            rollback_ee_history = []
            rollback_anchors = [{
                "chunk_idx": -1,
                "score": 0.0,
                "warmup_group_count": 1,
                "kv_record_count": 0,
                "ee_action_count": 0,
                "raw_action_count": 0,
                "bootstrap": True,
            }]
            rollback_recovery_count = 0
            recovery_session_retry_count = 0
            max_recovery_retries_per_trigger = int(usr_args.get(
                "max_recovery_retries_per_trigger", 4
            ))
            max_total_recovery_retries = int(usr_args.get(
                "max_total_recovery_retries", 10
            ))
            recovery_traceflow_enabled = bool(
                usr_args.get("recovery_traceflow", True)
            )
            recovery_failed_actions = []
            recovery_failure_anchor_key = None
            recovery_traceflow_pending = False
            recovery_traceflow_retry_index = 0

            first = True # 是否首帧
            chunk_idx = 0
            no_progress_replans = 0
            max_no_progress_replans = int(usr_args.get("max_no_progress_replans", 3))
            replan_cooldown_actions = int(usr_args.get("replan_cooldown_actions", 16))
            if replan_cooldown_actions < 0:
                raise ValueError("replan_cooldown_actions must be non-negative")
            replan_cooldown_actions_remaining = 0
            # A confirmed SAFE mismatch is the detector's actionable
            # deviation/failure event: it has crossed the score threshold and
            # satisfied detector_stop_count, so this chunk is being replanned.
            consecutive_deviation_replans = 0
            consecutive_non_normal_frames = 0
            max_consecutive_deviation_replans = int(
                usr_args.get("max_consecutive_deviation_replans", 3)
            )
            if max_consecutive_deviation_replans < 0:
                raise ValueError("max_consecutive_deviation_replans must be non-negative")
            episode_terminated_by_deviation = False
            # 开始逐chunk预测
            step_lim = min(TASK_ENV.step_lim,600)
            while TASK_ENV.take_action_cnt < step_lim:
                action_cnt_before_chunk = int(TASK_ENV.take_action_cnt)
                current_obs = format_obs(TASK_ENV.get_obs(), prompt)
                infer_request = dict(
                    obs=current_obs,
                    prompt=prompt,
                    decode_latent=True,
                    return_hidden_features=False,
                    collect_hidden_features=False,
                )
                traceflow_request_summary = None
                if (recovery_traceflow_enabled and recovery_traceflow_pending
                        and recovery_failed_actions):
                    negative_bank, negative_group_sizes, negative_names = (
                        _build_recovery_failure_bank(
                            recovery_failed_actions,
                            int(usr_args.get(
                                "recovery_traceflow_min_negative_bank_size", 8
                            )),
                            int(usr_args.get(
                                "recovery_traceflow_prefix_action_count", 0
                            )),
                        )
                    )
                    base_seed = int(usr_args.get(
                        "recovery_traceflow_sampling_seed", 12345
                    ))
                    retry_seed = base_seed + recovery_traceflow_retry_index
                    video_seed = (
                        retry_seed if bool(usr_args.get(
                            "recovery_traceflow_vary_video_seed", True
                        )) else base_seed
                    )
                    action_seed = (
                        retry_seed if bool(usr_args.get(
                            "recovery_traceflow_vary_action_seed", True
                        )) else base_seed
                    )
                    infer_request.update({
                        "sampling_seed": int(base_seed),
                        "video_sampling_seed": int(video_seed),
                        "action_sampling_seed": int(action_seed),
                        "traceflow_negative_actions": negative_bank,
                        "traceflow_negative_group_sizes": negative_group_sizes,
                        "traceflow_repulsion_strength": float(usr_args.get(
                            "recovery_traceflow_strength", 0.14
                        )),
                        "traceflow_sigma": float(usr_args.get(
                            "recovery_traceflow_sigma", 0.3
                        )),
                        "traceflow_cap_ratio": float(usr_args.get(
                            "recovery_traceflow_cap_ratio", 1.0
                        )),
                        "traceflow_active_fraction": float(usr_args.get(
                            "recovery_traceflow_active_fraction", 1.0
                        )),
                        "traceflow_temporal_smoothing_kernel": int(
                            usr_args.get(
                                "recovery_traceflow_temporal_smoothing_kernel",
                                5,
                            )
                        ),
                        "traceflow_prefix_action_count": int(usr_args.get(
                            "recovery_traceflow_prefix_action_count", 0
                        )),
                    })
                    traceflow_request_summary = {
                        "retry_index": int(recovery_traceflow_retry_index),
                        "failure_trajectory_count": int(
                            len(recovery_failed_actions)
                        ),
                        "negative_bank_size": int(len(negative_bank)),
                        "negative_group_sizes": list(negative_group_sizes),
                        "negative_bank_transforms": list(negative_names),
                        "video_sampling_seed": int(video_seed),
                        "action_sampling_seed": int(action_seed),
                    }
                    print(highlighted_log(
                        f"[traceflow][episode={TASK_ENV.test_num}] recovery "
                        f"retry={recovery_traceflow_retry_index} "
                        f"failures={len(recovery_failed_actions)} "
                        f"negative_centers={len(negative_bank)} "
                        f"video_seed={video_seed} action_seed={action_seed}",
                        ANSI_BOLD_CYAN,
                    ), flush=True)
                ret = policy_model.infer(infer_request)
                action = ret["action"]
                policy_traceflow = ret.get("traceflow", {"enabled": False})
                if traceflow_request_summary is not None:
                    policy_traceflow = {
                        **traceflow_request_summary,
                        **policy_traceflow,
                    }
                    if not bool(policy_traceflow.get("enabled", False)):
                        raise RuntimeError(
                            "Recovery TraceFlow request was ignored; restart "
                            "the updated wan_va_server.py"
                        )
                    base_norm = float(
                        policy_traceflow.get("mean_base_velocity_norm", 0.0)
                        or 0.0
                    )
                    applied_norm = float(
                        policy_traceflow.get("mean_applied_guidance_norm", 0.0)
                        or 0.0
                    )
                    print(highlighted_log(
                        f"[traceflow][episode={TASK_ENV.test_num}] sampled "
                        f"applied/base={applied_norm:.4f}/{base_norm:.4f} "
                        f"ratio={(applied_norm / base_norm if base_norm else 0.0):.4f} "
                        f"active_failures={policy_traceflow.get('active_trajectory_step_counts')}",
                        ANSI_BOLD_CYAN,
                    ), flush=True)
                video = ret.get("video")
                action_shape = action.shape
                D,C,W = action_shape
                frame_length = C * (C-1 if first else C) + 1

                raw_pred_frames = normalize_video_frames(video)
                prediction_source = "policy_decoded_video"
                if raw_pred_frames:
                    raw_pred_frames = align_seq_length(raw_pred_frames, frame_length)
                pred_frames = pred_frames_to_obs_sequence(raw_pred_frames, current_obs)
                if pred_frames:
                    pred_frames = align_seq_length(pred_frames, frame_length)
                if safe_detector is not None:
                    print(
                        f"[safe_detector][policy][episode={TASK_ENV.test_num}] "
                        f"chunk={chunk_idx} first={first} action_frames={frame_length - 1} "
                        f"pred_frames={len(pred_frames)} real_frame_capacity={frame_length - 1} "
                        "alignment_mode=fixed_resampled "
                        f"prediction_source={prediction_source}",
                        flush=True,
                    )
                if raw_pred_frames:
                    gen_video_list.append(np.asarray(raw_pred_frames))
                stats.policy_rollout_total += 1
                start_idx = 1 if first else 0

                policy_exec = execute_action_chunk_safe(
                    TASK_ENV,
                    action,
                    init_eef_pose,
                    prompt,
                    format_obs,
                    start_frame_idx=start_idx,
                    pred_frames=pred_frames,
                    safe_detector=safe_detector,
                    stop_on_safe_detection=True,
                    mismatch_log_prefix=f"\033[96m[policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}]\033[0m",
                    rollout_log_prefix=f"[rollout][policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}]",
                    detector_frame_history=detector_frame_history,
                    safe_detector_threshold=usr_args["threshold"],
                    detector_stop_count=int(usr_args.get("detector_stop_count", 1)),
                    safe_detector_observation_interval_actions=usr_args.get(
                        "safe_detector_observation_interval_actions", 4
                    ),
                    terminal_anchor_grace_frames=usr_args.get(
                        "jev_terminal_anchor_grace_frames", 3
                    ),
                    max_env_steps=step_lim,
                    replan_cooldown_actions_remaining=replan_cooldown_actions_remaining,
                )
                replan_cooldown_actions_remaining = int(
                    policy_exec.get("replan_cooldown_actions_remaining", 0)
                )
                full_obs_list.extend(policy_exec["key_frame_list"])
                full_action_history.extend(policy_exec["executed_steps"])
                rollback_ee_history.extend(policy_exec.get("executed_ee_steps", []))
                policy_safe_summary = {
                    "mismatch": bool(policy_exec.get("mismatch", False)),
                    "safe_detector_mismatch": bool(policy_exec.get("safe_detector_mismatch", False)),
                    "safe_detector_score": policy_exec.get("safe_detector_score"),
                    "safe_detector_history_len": policy_exec.get("safe_detector_history_len"),
                    "safe_detector_normal_probability": policy_exec.get(
                        "safe_detector_normal_probability"
                    ),
                    "safe_detector_threshold": policy_exec.get("safe_detector_threshold"),
                    "stable_retry_state_visible": policy_exec.get("stable_retry_state_visible"),
                    "deviation_latched": policy_exec.get("deviation_latched", False),
                    "recovery_actionable": policy_exec.get("recovery_actionable", False),
                    "recovery_cancelled_at_chunk_end": policy_exec.get(
                        "recovery_cancelled_at_chunk_end", False
                    ),
                    "dtw_match_pred_idx": policy_exec.get("dtw_match_pred_idx"),
                    "safe_detector_frame_history": policy_exec.get("safe_detector_frame_history"),
                }
                if policy_exec.get("recovery_cancelled_at_chunk_end", False):
                    print(highlighted_log(
                        f"[jev][episode={TASK_ENV.test_num}][chunk={chunk_idx}] "
                        "terminal deviation is deferred; cancel recovery and "
                        "infer a new chunk from the current real state",
                        ANSI_BOLD_YELLOW,
                    ),
                        flush=True,
                    )

                add_policy_only_chunk_to_policy_buffer(
                    policy_buffer=policy_buffer,
                    task_name=task_name,
                    prompt=prompt,
                    now_seed=now_seed,
                    episode=TASK_ENV.test_num,
                    chunk_idx=chunk_idx,
                    action_shape=action_shape,
                    executed_steps=policy_exec["executed_steps"],
                    real_obs=policy_exec["key_frame_list"],
                    first=first,
                    succ=policy_exec["env_success"],
                    policy_safe=policy_safe_summary,
                    policy_action=action,
                    policy_video=pred_frames,
                    policy_traceflow=policy_traceflow,
                )
                current_buffer_sample = (
                    policy_buffer.samples[-1] if policy_buffer.samples else None
                )
                real_chunk = policy_exec["key_frame_list"]
                comparison_chunks.append({
                    "real_obs": real_chunk,
                    "imagined_video": raw_pred_frames,
                })
                if not policy_exec["mismatch"] or policy_exec["mismatch_pred_index"] >= frame_length - 1:
                    stats.policy_rollout_ok += 1
                if policy_exec["env_success"]:
                    succ = True
                    break

                detector_history_chunk = (
                    policy_exec.get("safe_detector_frame_history") or []
                )
                detector_has_normal_frame = any(
                    not bool(item.get("deviation_latched", False))
                    and not bool(
                        item.get(
                            "above_threshold",
                            float(item.get("failure_probability", 1.0))
                            > float(usr_args["threshold"]),
                        )
                    )
                    for item in detector_history_chunk
                    if isinstance(item, dict)
                    and (
                        item.get("above_threshold") is not None
                        or item.get("failure_probability") is not None
                    )
                )
                # Prompt-B can become over-sensitive in the final few frames:
                # the complete real outcome is compared against a blurry plan
                # endpoint, so an otherwise useful completed chunk may finish
                # with a short latched suffix.  Keep such endpoints as
                # provisional anchors instead of starving recovery of every
                # intermediate anchor.  A latch spanning more than the
                # configured terminal suffix remains ineligible.
                terminal_latched_frames = 0
                for item in reversed(detector_history_chunk):
                    if not isinstance(item, dict) or not bool(
                        item.get("deviation_latched", False)
                    ):
                        break
                    terminal_latched_frames += 1
                terminal_anchor_grace = int(
                    usr_args.get("jev_terminal_anchor_grace_frames", 3)
                )
                provisional_terminal_anchor = bool(
                    policy_exec.get("recovery_cancelled_at_chunk_end", False)
                    and detector_has_normal_frame
                    and terminal_anchor_grace > 0
                    and 0 < terminal_latched_frames <= terminal_anchor_grace
                )
                recovery_limit_reason = None
                if (
                    policy_exec["safe_detector_mismatch"]
                    and bool(usr_args.get("anchor_rollback_recovery", True))
                    and rollback_anchors
                ):
                    if (rollback_recovery_count
                            >= max_total_recovery_retries):
                        recovery_limit_reason = "episode_total_limit"
                    elif (recovery_session_retry_count
                          >= max_recovery_retries_per_trigger):
                        recovery_limit_reason = "single_trigger_limit"
                if recovery_limit_reason is not None:
                    episode_terminated_by_deviation = True
                    if isinstance(current_buffer_sample, dict):
                        current_buffer_sample.update({
                            "recovery_limit_exceeded": True,
                            "recovery_limit_reason": recovery_limit_reason,
                            "recovery_session_retry_count": int(
                                recovery_session_retry_count
                            ),
                            "recovery_total_retry_count": int(
                                rollback_recovery_count
                            ),
                        })
                    print(highlighted_log(
                        f"[recovery][episode={TASK_ENV.test_num}] abort trajectory: "
                        f"reason={recovery_limit_reason} "
                        f"session={recovery_session_retry_count}/"
                        f"{max_recovery_retries_per_trigger} "
                        f"total={rollback_recovery_count}/"
                        f"{max_total_recovery_retries}",
                        ANSI_BOLD_MAGENTA,
                    ), flush=True)
                    break
                if (
                    policy_exec["safe_detector_mismatch"]
                    and bool(usr_args.get("anchor_rollback_recovery", True))
                    and rollback_anchors
                ):
                    anchor = rollback_anchors[-1]
                    restored, reversed_actions, recovery_observations = reverse_to_anchor(
                        TASK_ENV,
                        rollback_ee_history,
                        anchor["ee_action_count"],
                        init_eef_pose,
                        step_lim,
                        observation_fn=lambda: format_obs(TASK_ENV.get_obs(), prompt),
                    )
                    if restored:
                        anchor_key = (
                            "bootstrap" if bool(anchor.get("bootstrap", False))
                            else (
                                int(anchor["chunk_idx"]),
                                int(anchor["kv_record_count"]),
                                int(anchor["ee_action_count"]),
                            )
                        )
                        if recovery_failure_anchor_key != anchor_key:
                            recovery_failed_actions = []
                            recovery_traceflow_retry_index = 0
                            recovery_failure_anchor_key = anchor_key
                        failure_added, nearest_failure_mae = (
                            _append_distinct_failed_action(
                                recovery_failed_actions, action
                            )
                        )
                        recovery_traceflow_retry_index += 1
                        recovery_traceflow_pending = bool(
                            recovery_traceflow_enabled
                            and recovery_failed_actions
                        )
                        post_reverse_observation = format_obs(
                            TASK_ENV.get_obs(), prompt
                        )
                        is_bootstrap_anchor = bool(anchor.get("bootstrap", False))
                        if is_bootstrap_anchor:
                            # Anchor 0 has no committed latent. Reset is its
                            # canonical KV and streaming-VAE state; the next
                            # loop performs normal initial-observation infer.
                            rebuild_policy_at_initial_anchor(policy_model, prompt)
                            initial_anchor_observation = _rollback_visual_observation(
                                post_reverse_observation
                            )
                            rollback_warmup_groups = [[initial_anchor_observation]]
                            rollback_kv_records = []
                            rollback_ee_history = []
                            full_action_history = []
                            rollback_anchors = [{
                                "chunk_idx": -1,
                                "score": 0.0,
                                "warmup_group_count": 1,
                                "kv_record_count": 0,
                                "ee_action_count": 0,
                                "raw_action_count": 0,
                                "bootstrap": True,
                            }]
                        else:
                            rebased_group, rebased_latent = rebuild_policy_at_anchor(
                                policy_model, prompt,
                                rollback_warmup_groups[:anchor["warmup_group_count"]],
                                rollback_kv_records[:anchor["kv_record_count"]],
                                post_reverse_observation,
                            )
                            # Discard the abandoned branch before recording any new rollout.
                            # Otherwise a second recovery would replay stale post-anchor KV/VAE
                            # records together with the newly generated branch.
                            rollback_warmup_groups = rollback_warmup_groups[
                                :anchor["warmup_group_count"]
                            ]
                            rollback_kv_records = rollback_kv_records[
                                :anchor["kv_record_count"]
                            ]
                            # Keep the trusted history consistent with the cache
                            # that was actually rebuilt. A later recovery must use
                            # this real post-reverse endpoint, not the stale anchor
                            # image that it replaced.
                            rollback_warmup_groups[-1] = rebased_group
                            rollback_kv_records[-1] = {
                                **rollback_kv_records[-1],
                                "committed_latent": rebased_latent,
                            }
                            rollback_ee_history = rollback_ee_history[:anchor["ee_action_count"]]
                            full_action_history = full_action_history[:anchor["raw_action_count"]]
                            rollback_anchors = [candidate for candidate in rollback_anchors
                                                if candidate["kv_record_count"] <= anchor["kv_record_count"]]
                        rollback_recovery_count += 1
                        recovery_session_retry_count += 1
                        if isinstance(current_buffer_sample, dict):
                            current_buffer_sample.update({
                                "recovery_triggered": True,
                                "recovery_type": (
                                    "initial_anchor_action_reverse"
                                    if is_bootstrap_anchor else "anchor_action_reverse"
                                ),
                                "recovery_index": int(rollback_recovery_count),
                                "recovery_session_retry_index": int(
                                    recovery_session_retry_count
                                ),
                                "recovery_anchor_chunk": (
                                    "initial (anchor 0)" if is_bootstrap_anchor
                                    else int(anchor["chunk_idx"])
                                ),
                                "recovery_anchor_score": float(anchor["score"]),
                                "recovery_anchor_provisional": bool(
                                    anchor.get("provisional", False)
                                ),
                                "recovery_anchor_reason": anchor.get(
                                    "anchor_reason", "bootstrap"
                                ),
                                "recovery_reversed_actions": int(reversed_actions),
                                "recovery_observations": recovery_observations,
                                "recovery_cache_rebuilt": True,
                                "recovery_cache_rebased_to_current_observation": True,
                                "recovery_traceflow_enabled": bool(
                                    recovery_traceflow_enabled
                                ),
                                "recovery_failure_added": bool(failure_added),
                                "recovery_failure_nearest_mae": (
                                    nearest_failure_mae
                                ),
                                "recovery_failure_trajectory_count": int(
                                    len(recovery_failed_actions)
                                ),
                            })
                        no_progress_replans = 0
                        replan_cooldown_actions_remaining = 0
                        consecutive_deviation_replans = 0
                        consecutive_non_normal_frames = 0
                        # A bootstrap rollback restores the reset state, so
                        # the next policy call must follow initial-chunk
                        # scheduling again. Normal anchors keep streaming.
                        first = bool(is_bootstrap_anchor)
                        chunk_idx += 1
                        if safe_detector is not None:
                            safe_detector.reset()
                            safe_detector.set_instruction(prompt)
                        detector_frame_history.append({
                            "anchor_rollback_recovery": True,
                            "anchor_chunk_idx": (
                                "initial (anchor 0)" if is_bootstrap_anchor
                                else anchor["chunk_idx"]
                            ),
                            "anchor_score": anchor["score"],
                            "reversed_actions": int(reversed_actions),
                            "recovery_index": int(rollback_recovery_count),
                        })
                        anchor_label = (
                            "bootstrap initial anchor 0"
                            if is_bootstrap_anchor
                            else (
                                f"provisional terminal anchor chunk={anchor['chunk_idx']}"
                                if anchor.get("provisional", False)
                                else f"normal anchor chunk={anchor['chunk_idx']}"
                            )
                        )
                        print(highlighted_log(
                            f"[recovery][episode={TASK_ENV.test_num}] hard rollback to "
                            f"{anchor_label} "
                            f"reversed_actions={reversed_actions} "
                            f"session_recovery={recovery_session_retry_count}/"
                            f"{max_recovery_retries_per_trigger} "
                            f"total_recovery={rollback_recovery_count}/"
                            f"{max_total_recovery_retries} "
                            f"traceflow_failures={len(recovery_failed_actions)} "
                            f"failure_added={failure_added}",
                            ANSI_BOLD_GREEN,
                        ),
                            flush=True,
                        )
                        continue
                    print(
                        f"[recovery] anchor rollback skipped: reverse path needs more "
                        f"than remaining step budget (anchor chunk={anchor['chunk_idx']})",
                        flush=True,
                    )
                if policy_exec["safe_detector_mismatch"]:
                    replan_cooldown_actions_remaining = replan_cooldown_actions
                    print(highlighted_log(
                        f"[rollout][policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}] "
                        f"start replan cooldown for {replan_cooldown_actions_remaining} "
                        "low-level action(s)",
                        ANSI_BOLD_MAGENTA,
                    ),
                        flush=True,
                    )
                    consecutive_deviation_replans += 1
                    consecutive_non_normal_frames += int(usr_args.get("detector_stop_count", 1))
                    print(highlighted_log(
                        f"[rollout][policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}] "
                        "confirmed SAFE deviation; "
                        f"consecutive_non_normal_frames={consecutive_non_normal_frames}/"
                        f"{int(usr_args.get('detector_stop_count', 1)) * max_consecutive_deviation_replans}",
                        ANSI_BOLD_MAGENTA,
                    ),
                        flush=True,
                    )
                    if (
                        max_consecutive_deviation_replans > 0
                        and consecutive_non_normal_frames >= int(usr_args.get("detector_stop_count", 1)) * max_consecutive_deviation_replans
                    ):
                        episode_terminated_by_deviation = True
                        print(
                            "[rollout][policy] abort episode after repeated confirmed "
                            "SAFE deviations; no further replan will be attempted",
                            flush=True,
                        )
                        break
                elif detector_has_normal_frame:
                    consecutive_deviation_replans = 0
                    consecutive_non_normal_frames = 0
                else:
                    # No stop in this chunk does not imply recovery: the
                    # detector may not have sampled a frame. Preserve the
                    # consecutive-stop count until a genuinely normal frame
                    # is observed.
                    print(
                        f"[rollout][policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}] "
                        f"no normal detector frame; preserve consecutive stop count="
                        f"{consecutive_deviation_replans}", flush=True,
                    )

                executed_step_count = len(policy_exec["executed_steps"])
                action_cnt_after_chunk = int(TASK_ENV.take_action_cnt)
                if executed_step_count == 0 or action_cnt_after_chunk == action_cnt_before_chunk:
                    no_progress_replans += 1
                    print(
                        f"[rollout][policy][episode={TASK_ENV.test_num}][chunk={chunk_idx}] "
                        f"no environment progress after SAFE stop: "
                        f"no_progress_replans={no_progress_replans}/{max_no_progress_replans}",
                        flush=True,
                    )
                    if no_progress_replans >= max_no_progress_replans:
                        print("[rollout][policy] abort repeated zero-step replans", flush=True)
                        break
                else:
                    no_progress_replans = 0

                if policy_exec["key_frame_list"] and policy_exec["executed_steps"]:
                    new_C = C - 1 if first else C
                    target_shape = (D, new_C, W)
                    cache_obs, cache_action = pad_policy_cache_inputs(
                        policy_exec["key_frame_list"][1:],
                        policy_exec["executed_steps"],
                        target_shape,
                    )
                    if cache_obs:
                        cache_response = policy_model.infer(dict(
                            obs=cache_obs,
                            state=cache_action,
                            compute_kv_cache=True,
                            return_committed_latent=True,
                        ))
                        committed_latent = _rollback_committed_latent(cache_response)
                        rollback_warmup_groups.append([
                            _rollback_visual_observation(observation)
                            for observation in cache_obs
                        ])
                        rollback_kv_records.append({
                            "committed_latent": committed_latent,
                            "action": np.asarray(cache_action).copy(),
                        })
                        score = policy_exec.get("safe_detector_score")
                        is_strict_normal_anchor = (
                            not bool(policy_exec.get("safe_detector_mismatch", False))
                            and not bool(policy_exec.get("deviation_latched", False))
                            and score is not None
                        )
                        is_anchor = bool(
                            is_strict_normal_anchor
                            or (provisional_terminal_anchor and score is not None)
                        )
                        if is_anchor:
                            rollback_anchors.append({
                                "chunk_idx": int(chunk_idx),
                                "score": float(score),
                                "warmup_group_count": len(rollback_warmup_groups),
                                "kv_record_count": len(rollback_kv_records),
                                "ee_action_count": len(rollback_ee_history),
                                "raw_action_count": len(full_action_history),
                                "provisional": bool(provisional_terminal_anchor),
                                "anchor_reason": (
                                    "terminal_latch_grace"
                                    if provisional_terminal_anchor else "strict_normal"
                                ),
                                "terminal_latched_frames": int(terminal_latched_frames),
                            })
                            anchor_kind = (
                                "provisional terminal" if provisional_terminal_anchor
                                else "normal"
                            )
                            message = (
                                f"[recovery] saved {anchor_kind} anchor chunk={chunk_idx} "
                                f"score={float(score):.6f} "
                                f"terminal_latched_frames={terminal_latched_frames} "
                                f"actions={len(rollback_ee_history)}"
                            )
                            print(
                                highlighted_log(message, ANSI_BOLD_YELLOW)
                                if provisional_terminal_anchor else message,
                                flush=True,
                            )
                # This branch advances from the current physical state instead
                # of rolling back to the failure bank's anchor.  Failure
                # trajectories are anchor-local and must not steer a later,
                # unrelated chunk.
                recovery_traceflow_pending = False
                recovery_failed_actions = []
                recovery_failure_anchor_key = None
                recovery_traceflow_retry_index = 0
                recovery_session_retry_count = 0
                first = False
                chunk_idx += 1
                continue


            should_save_trajectory = not usr_args.get("failureonly", False) or not succ
            # 保存轨迹视频
            if should_save_trajectory:
                vis_dir = save_root / 'visualization' / task_name
                vis_dir.mkdir(parents=True, exist_ok=True)
                video_name = f"{TASK_ENV.test_num}_{prompt.replace(' ', '_')}_{succ}.mp4"
                out_img_file = vis_dir / video_name
                save_comparison_video(
                    real_obs_list=full_obs_list,
                    imagined_video=gen_video_list,
                    save_path=str(out_img_file),
                    fps=15,
                    comparison_chunks=comparison_chunks,
                )
            else:
                print("[failureonly] discarded successful trajectory outputs.", flush=True)

            # 剩余环境处理
            if TASK_ENV.eval_video_path is not None:
                TASK_ENV._del_eval_video_ffmpeg()

            if succ:
                TASK_ENV.suc += 1
                stats.task_success += 1
                print("\033[92mSuccess!\033[0m")
            else:
                if episode_terminated_by_deviation:
                    print(
                        "[rollout][policy] episode marked failed: repeated SAFE deviations",
                        flush=True,
                    )
                print("\033[91mFail!\033[0m")

            now_id += 1
            TASK_ENV.close_env(clear_cache=((succ_seed + 1) % clear_cache_freq == 0))

            if TASK_ENV.render_freq:
                TASK_ENV.viewer.close()

            TASK_ENV.test_num += 1
            stats.task_total += 1
            progress.update(1)
            _update_progress_postfix(progress, stats)

            # 数据集写入磁盘
            buffer_dir = save_root / "online_buffers"
            if len(policy_buffer) > 0:
                policy_buffer.dump_latest(buffer_dir)

            metrics_dir = save_root / 'metrics' / task_name
            metrics_dir.mkdir(parents=True, exist_ok=True)
            out_json_file = metrics_dir / 'res.json'
            write_json({
                "succ_num": float(TASK_ENV.suc),
                "total_num": float(TASK_ENV.test_num),
                "succ_rate": float(TASK_ENV.suc / max(1, TASK_ENV.test_num)),
                "policy_buffer_size": len(policy_buffer),
                **stats.as_dict(),
            }, out_json_file)

            print(
                f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | \033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
                f"Task success: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => \033[95m{round(TASK_ENV.suc/max(1, TASK_ENV.test_num)*100, 1)}%\033[0m, current seed: \033[90m{now_seed}\033[0m\n"
                f"Policy rollout ok: {stats.policy_rollout_ok}/{stats.policy_rollout_total}, "
                f"policy buffer: {len(policy_buffer)}\n"
                f"total policy buffer size: {policy_buffer.total_samples_added}"
            )
            _update_progress_postfix(progress, stats)
            now_seed += 1
    except KeyboardInterrupt:
        print("[online_eval] KeyboardInterrupt received; stopping evaluation.")
        raise
    finally:
        progress.close()

    return now_seed, TASK_ENV.suc


def parse_args_and_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default='policy/ACT/deploy_policy.yml')
    parser.add_argument("--task_name", type=str, default='adjust_bottle')
    parser.add_argument("--task_config", type=str, default='demo_clean')
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    parser.add_argument("--save_root", type=str, default="/mnt/data/jiaxin/lingbotva/eval_policy_rollout/")
    parser.add_argument("--test_num", type=int, default=50)
    parser.add_argument("--port", type=int, default=1107, help='remote policy socket port.')
    parser.add_argument("--websocket_infer_timeout", type=float, default=300, help="seconds to wait for one websocket inference/reload response")
    parser.add_argument("--resume_online_eval", action="store_true", default=False, help="resume online eval counters, buffers, metrics and visualization numbering from save_root/stseed-*")
    parser.add_argument(
        "--failureonly", action=argparse.BooleanOptionalAction, default=False,
        help="save trajectory videos only for failed episodes",
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="deprecated alias for --jev-deviation-threshold",
    )
    parser.add_argument("--jev-deviation-threshold", type=float, default=0.7,
                        help="latch deviation when Jev probability exceeds this value")
    parser.add_argument("--jev-stability-threshold", type=float, default=0.5,
                        help="allow recovery only when Jev stability probability exceeds this value")
    parser.add_argument(
        "--jev-terminal-anchor-grace-frames", type=int, default=3,
        help=(
            "freeze recovery in the final N JEV detector frames of each chunk; "
            "a completed chunk with a short terminal deviation suffix may also "
            "be saved as a provisional anchor; 0 disables both behaviors"
        ),
    )
    parser.add_argument("--jev-timeout", type=float, default=180.0,
                        help="timeout in seconds for each TypeSafe Jev call")
    parser.add_argument("--jev-no-proxy", action="store_true", default=False,
                        help="ignore environment proxy variables for TypeSafe calls")
    parser.add_argument(
        "--detector_stop_count", type=int, default=1,
        help="deprecated for Jev; recovery uses deviation latch plus stability gate",
    )
    parser.add_argument(
        "--safe_detector_observation_interval_actions",
        type=int,
        default=4,
        help=(
            "sample a fresh real observation and run JEV every N executed "
            "action steps; policy KV-cache sampling keeps its native fixed cadence"
        ),
    )
    # 数据配置
    parser.add_argument(
        "--policy_buffer_capacity", type=int, default=512,
        help="maximum number of rollout chunks retained for visualization",
    )
    parser.add_argument(
        "--policy_preload_online_buffer_paths", nargs="*", default=None,
        help="optional rollout buffers to preload",
    )
    parser.add_argument(
        "--policy_preload_online_buffer_count", type=int, default=None,
        help="maximum number of preloaded rollout chunks",
    )

    parser.add_argument("--max_no_progress_replans", type=int, default=3)
    parser.add_argument(
        "--anchor_rollback_recovery", action=argparse.BooleanOptionalAction, default=True,
        help=(
            "on a detector trigger, physically reverse executed EE targets to the "
            "latest complete normal anchor, then rebuild LingBot cache at that anchor"
        ),
    )
    parser.add_argument(
        "--max-recovery-retries-per-trigger", type=int, default=4,
        help=(
            "maximum consecutive rollback/retry attempts in one recovery "
            "chain; another required retry aborts the trajectory (default: 4)"
        ),
    )
    parser.add_argument(
        "--max-total-recovery-retries", type=int, default=10,
        help=(
            "maximum rollback/retry attempts accumulated over one episode; "
            "another required retry aborts the trajectory (default: 10)"
        ),
    )
    parser.add_argument(
        "--recovery-traceflow",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "after anchor rollback, repel the next candidate from failed "
            "chunks collected at that same anchor (default: enabled)"
        ),
    )
    parser.add_argument(
        "--recovery-traceflow-sampling-seed", type=int, default=12345,
    )
    parser.add_argument(
        "--recovery-traceflow-strength", type=float, default=0.14,
        help="clean-action repulsion as a ratio of base velocity norm",
    )
    parser.add_argument(
        "--recovery-traceflow-sigma", type=float, default=0.3,
    )
    parser.add_argument(
        "--recovery-traceflow-cap-ratio", type=float, default=1.0,
    )
    parser.add_argument(
        "--recovery-traceflow-active-fraction", type=float, default=1.0,
    )
    parser.add_argument(
        "--recovery-traceflow-min-negative-bank-size", type=int, default=8,
    )
    parser.add_argument(
        "--recovery-traceflow-temporal-smoothing-kernel", type=int, default=5,
    )
    parser.add_argument(
        "--recovery-traceflow-prefix-action-count", type=int, default=0,
        help="0 steers using the complete failed candidate chunk",
    )
    parser.add_argument(
        "--recovery-traceflow-vary-video-seed",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--recovery-traceflow-vary-action-seed",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--replan_cooldown_actions", type=int, default=24,
        help=(
            "number of low-level actions after a detector-triggered replan during "
            "which detector scores are logged but cannot trigger another replan; "
            "0 disables cooldown"
        ),
    )
    parser.add_argument(
        "--max_consecutive_deviation_replans", type=int, default=3,
        help=(
            "end the current episode after this many consecutive confirmed SAFE "
            "deviation/failure triggers; 0 disables this early-exit condition"
        ),
    )

    args = parser.parse_args()
    if args.threshold is not None:
        args.jev_deviation_threshold = float(args.threshold)
        print("[jev] --threshold is deprecated; using it as deviation threshold", flush=True)
    args.threshold = float(args.jev_deviation_threshold)
    print(
        f"[jev] deviation threshold={args.jev_deviation_threshold:.3f}, "
        f"stability threshold={args.jev_stability_threshold:.3f}",
        flush=True,
    )
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--jev-deviation-threshold must be in [0, 1]")
    if not 0.0 <= args.jev_stability_threshold <= 1.0:
        parser.error("--jev-stability-threshold must be in [0, 1]")
    if args.jev_terminal_anchor_grace_frames < 0:
        parser.error("--jev-terminal-anchor-grace-frames must be non-negative")
    if args.jev_timeout <= 0:
        parser.error("--jev-timeout must be positive")
    if args.detector_stop_count < 1:
        parser.error("--detector_stop_count must be at least 1")
    if args.safe_detector_observation_interval_actions < 1:
        parser.error("--safe_detector_observation_interval_actions must be at least 1")
    if args.replan_cooldown_actions < 0:
        parser.error("--replan_cooldown_actions must be non-negative")
    if args.max_consecutive_deviation_replans < 0:
        parser.error("--max_consecutive_deviation_replans must be non-negative")
    if args.max_recovery_retries_per_trigger < 0:
        parser.error(
            "--max-recovery-retries-per-trigger must be non-negative"
        )
    if args.max_total_recovery_retries < 0:
        parser.error("--max-total-recovery-retries must be non-negative")
    if args.recovery_traceflow_strength < 0:
        parser.error("--recovery-traceflow-strength must be non-negative")
    if args.recovery_traceflow_sigma <= 0:
        parser.error("--recovery-traceflow-sigma must be positive")
    if args.recovery_traceflow_cap_ratio < 0:
        parser.error("--recovery-traceflow-cap-ratio must be non-negative")
    if not 0 <= args.recovery_traceflow_active_fraction <= 1:
        parser.error("--recovery-traceflow-active-fraction must be in [0, 1]")
    if not 1 <= args.recovery_traceflow_min_negative_bank_size <= 9:
        parser.error(
            "--recovery-traceflow-min-negative-bank-size must be in [1, 9]"
        )
    if args.recovery_traceflow_temporal_smoothing_kernel < 1 or (
            args.recovery_traceflow_temporal_smoothing_kernel % 2 == 0):
        parser.error(
            "--recovery-traceflow-temporal-smoothing-kernel must be a positive odd integer"
        )
    if args.recovery_traceflow_prefix_action_count < 0:
        parser.error(
            "--recovery-traceflow-prefix-action-count must be non-negative"
        )
    if args.recovery_traceflow and (
            args.recovery_traceflow_strength <= 0
            or args.recovery_traceflow_cap_ratio <= 0
            or args.recovery_traceflow_active_fraction <= 0):
        parser.error(
            "enabled --recovery-traceflow requires positive strength, "
            "cap ratio, and active fraction; use --no-recovery-traceflow "
            "to disable steering"
        )

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Parse overrides
    def parse_override_pairs(pairs):
        override_dict = {}
        for i in range(0, len(pairs), 2):
            key = pairs[i].lstrip("--")
            value = pairs[i + 1]
            try:
                value = eval(value)
            except:
                pass
            override_dict[key] = value
        return override_dict

    if args.overrides:
        overrides = parse_override_pairs(args.overrides)
        config.update(overrides)

    for key in [
        "task_name",
        "task_config",
        "port",
        "save_root",
        "test_num",
        "websocket_infer_timeout",
        "resume_online_eval",
        "failureonly",
        "policy_buffer_capacity",
        "policy_preload_online_buffer_paths",
        "policy_preload_online_buffer_count",
        "threshold",
        "jev_deviation_threshold",
        "jev_stability_threshold",
        "jev_terminal_anchor_grace_frames",
        "jev_timeout",
        "jev_no_proxy",
        "detector_stop_count",
        "safe_detector_observation_interval_actions",
        "max_no_progress_replans",
        "anchor_rollback_recovery",
        "max_recovery_retries_per_trigger",
        "max_total_recovery_retries",
        "recovery_traceflow",
        "recovery_traceflow_sampling_seed",
        "recovery_traceflow_strength",
        "recovery_traceflow_sigma",
        "recovery_traceflow_cap_ratio",
        "recovery_traceflow_active_fraction",
        "recovery_traceflow_min_negative_bank_size",
        "recovery_traceflow_temporal_smoothing_kernel",
        "recovery_traceflow_prefix_action_count",
        "recovery_traceflow_vary_video_seed",
        "recovery_traceflow_vary_action_seed",
        "replan_cooldown_actions",
        "max_consecutive_deviation_replans",
    ]:
        config[key] = getattr(args, key)
    return config


if __name__ == "__main__":
    if os.environ.get("RUN_SAPIEN_RENDER_SMOKE_TEST", "0") == "1":
        try:
            Sapien_TEST()
        except Exception as exc:
            print(f"[SAPIEN] smoke test failed, continuing with rollout: {exc}")
    usr_args = parse_args_and_config()
    main(usr_args)
