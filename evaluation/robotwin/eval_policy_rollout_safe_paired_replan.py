"""Paired counterfactual evaluation for SAFE-triggered replanning in RoboTwin.

For every accepted task seed this script first runs an adaptive branch in which
SAFE may interrupt an action chunk and request a fresh policy plan.  If SAFE
fires, the script recreates the same initial environment and instruction, then
runs a shadow/nostop branch.  Policy plans up to and including the first
triggered chunk are replaced by the plans recorded in the adaptive branch, so
the shadow branch reaches the intervention point with exactly the same issued
actions and continues the rejected remainder instead of replanning.

This is deliberately an evaluation-only script: it does not update either
model or abort an episode on terminal SAFE scores. It does save read-only
policy rollout samples for inspection with ``rollout_server.py``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml


LINGBOT_ROOT = Path("/home/jiaxin/src/lingbot-va")
ROBOTWIN_ROOT = Path("/home/jiaxin/src/RoboTwin")
for root in (LINGBOT_ROOT, ROBOTWIN_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

# Importing the existing evaluator gives this script the exact same policy,
# detector, VAE, alignment and action-execution implementations.
from evaluation.robotwin import (  # noqa: E402
    eval_policy_rollout_safe_transformer_2head_replan as base,
)
from envs import CONFIGS_PATH  # noqa: E402
from envs.utils.create_actor import UnStableError  # noqa: E402


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _write_json(value: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(_jsonable(value), f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _copy_rng_state() -> Dict[str, Any]:
    return {
        "numpy": copy.deepcopy(np.random.get_state()),
        "python": copy.deepcopy(random.getstate()),
        "torch": torch.random.get_rng_state().clone(),
    }


def _restore_rng_state(state: Dict[str, Any]) -> None:
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    torch.random.set_rng_state(state["torch"])


def _pose_array(pose: Any) -> np.ndarray:
    return np.concatenate((np.asarray(pose.p), np.asarray(pose.q))).astype(np.float64)


def _dynamic_velocity(entity: Any, name: str) -> Optional[np.ndarray]:
    """Read a SAPIEN 3 rigid-body velocity without depending on one API spelling."""
    try:
        import sapien

        component = entity.find_component_by_type(
            sapien.physx.PhysxRigidDynamicComponent
        )
    except Exception:
        component = None
    if component is None:
        return None
    value = getattr(component, name, None)
    if callable(value):
        value = value()
    return None if value is None else np.asarray(value, dtype=np.float64).copy()


def capture_validation_state(task_env: Any) -> Dict[str, Any]:
    """Capture observable physical state used to validate action replay."""
    robot = task_env.robot
    state: Dict[str, Any] = {
        "take_action_cnt": int(task_env.take_action_cnt),
        "left_qpos": np.asarray(robot.left_entity.get_qpos(), dtype=np.float64).copy(),
        "left_qvel": np.asarray(robot.left_entity.get_qvel(), dtype=np.float64).copy(),
        "right_qpos": np.asarray(robot.right_entity.get_qpos(), dtype=np.float64).copy(),
        "right_qvel": np.asarray(robot.right_entity.get_qvel(), dtype=np.float64).copy(),
    }
    bottle = getattr(task_env, "bottle", None)
    entity = getattr(bottle, "actor", None)
    if entity is not None:
        state["bottle_pose"] = _pose_array(entity.get_pose())
        linear = _dynamic_velocity(entity, "linear_velocity")
        angular = _dynamic_velocity(entity, "angular_velocity")
        if linear is not None:
            state["bottle_linear_velocity"] = linear
        if angular is not None:
            state["bottle_angular_velocity"] = angular
    return state


def compare_validation_states(
    reference: Optional[Dict[str, Any]],
    replay: Optional[Dict[str, Any]],
    qpos_tolerance: float,
    qvel_tolerance: float,
    object_pose_tolerance: float,
    object_velocity_tolerance: float,
) -> Dict[str, Any]:
    if reference is None or replay is None:
        return {"valid": False, "reason": "missing_trigger_state"}
    errors: Dict[str, float] = {}
    for key in sorted(set(reference).intersection(replay)):
        if key == "take_action_cnt":
            errors[key] = float(abs(int(reference[key]) - int(replay[key])))
            continue
        lhs = np.asarray(reference[key], dtype=np.float64)
        rhs = np.asarray(replay[key], dtype=np.float64)
        if lhs.shape == rhs.shape and lhs.size:
            errors[key] = float(np.max(np.abs(lhs - rhs)))
    if "bottle_pose" in reference and "bottle_pose" in replay:
        lhs_pose = np.asarray(reference["bottle_pose"], dtype=np.float64)
        rhs_pose = np.asarray(replay["bottle_pose"], dtype=np.float64)
        if lhs_pose.shape == (7,) and rhs_pose.shape == (7,):
            errors["bottle_position"] = float(
                np.max(np.abs(lhs_pose[:3] - rhs_pose[:3]))
            )
            # q and -q encode the same orientation.
            errors["bottle_quaternion"] = float(
                min(
                    np.max(np.abs(lhs_pose[3:] - rhs_pose[3:])),
                    np.max(np.abs(lhs_pose[3:] + rhs_pose[3:])),
                )
            )
    qpos_error = max(
        errors.get("left_qpos", math.inf), errors.get("right_qpos", math.inf)
    )
    qvel_error = max(
        errors.get("left_qvel", math.inf), errors.get("right_qvel", math.inf)
    )
    object_error = max(
        errors.get("bottle_position", 0.0),
        errors.get("bottle_quaternion", 0.0),
    )
    object_velocity_error = max(
        errors.get("bottle_linear_velocity", 0.0),
        errors.get("bottle_angular_velocity", 0.0),
    )
    valid = (
        errors.get("take_action_cnt", math.inf) == 0
        and qpos_error <= qpos_tolerance
        and qvel_error <= qvel_tolerance
        and object_error <= object_pose_tolerance
        and object_velocity_error <= object_velocity_tolerance
    )
    return {
        "valid": bool(valid),
        "max_abs_error": errors,
        "qpos_tolerance": float(qpos_tolerance),
        "qvel_tolerance": float(qvel_tolerance),
        "object_pose_tolerance": float(object_pose_tolerance),
        "object_velocity_tolerance": float(object_velocity_tolerance),
    }


def _flatten_planned_steps(action: np.ndarray, first: bool) -> List[np.ndarray]:
    action = np.asarray(action)
    start_i = 1 if first else 0
    return [
        action[:, i, j].reshape(-1).copy()
        for i in range(start_i, action.shape[1])
        for j in range(action.shape[2])
    ]


def _max_action_error(lhs: Sequence[np.ndarray], rhs: Sequence[np.ndarray]) -> float:
    if len(lhs) != len(rhs):
        return math.inf
    if not lhs:
        return 0.0
    return float(
        max(np.max(np.abs(np.asarray(a) - np.asarray(b))) for a, b in zip(lhs, rhs))
    )


def _detector_kwargs(usr_args: Dict[str, Any]) -> Dict[str, Any]:
    names_defaults = {
        "risk_interaction_threshold": 0.08,
        "risk_interaction_immediate_threshold": 0.18,
        "risk_disruption_threshold": 0.20,
        "risk_disruption_immediate_threshold": 0.50,
        "delta_progress_replan_threshold": -0.05,
        "combined_interaction_threshold": 0.03,
        "combined_disruption_threshold": 0.01,
        "combined_delta_progress_threshold": 0.0,
        "hazard_recoverable_threshold": 0.50,
        "hazard_escalating_threshold": 0.50,
        "hazard_terminal_threshold": 0.50,
        "hazard_future_any_risk_threshold": 0.70,
        "progress_velocity_replan_threshold": 0.0,
        "safe_enable_recoverable_replan": False,
        "safe_enable_progress_velocity_replan": False,
        "safe_replan_persistence": 2,
        "safe_replan_cooldown_actions": 12,
        "safe_detector_observation_interval_actions": 4,
        "safe_detector_use_dtw": False,
        "dtw_window_size": 6,
        "soft_dtw_gamma": 0.1,
    }
    return {name: usr_args.get(name, default) for name, default in names_defaults.items()}


def _prepare_prediction(
    ret: Dict[str, Any], current_obs: Dict[str, Any], first: bool, use_dtw: bool
) -> Tuple[np.ndarray, List[np.ndarray], int]:
    action = np.asarray(ret["action"])
    _, channels, width = action.shape
    frame_length = channels * (channels - 1 if first else channels) + 1
    frames = base.normalize_video_frames(ret.get("video"))
    if frames and not use_dtw:
        frames = base.align_seq_length(frames, frame_length)
    pred_frames = base.pred_frames_to_obs_sequence(frames, current_obs)
    if pred_frames and not use_dtw:
        pred_frames = base.align_seq_length(pred_frames, frame_length)
    return action, pred_frames, frame_length


def run_branch(
    *,
    task_env: Any,
    policy_model: Any,
    safe_detector: Any,
    safe_vae_encoder: Any,
    prompt: str,
    usr_args: Dict[str, Any],
    episode_index: int,
    episode_seed: int,
    branch_name: str,
    active_replan: bool,
    policy_buffer: Any,
    replay_plans: Optional[List[Dict[str, Any]]] = None,
    trigger_action_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Run one branch. Terminal SAFE decisions replan instead of aborting."""
    policy_model.infer({"reset": True, "prompt": prompt})
    safe_detector.reset()
    safe_detector.set_instruction(prompt)

    initial_obs = task_env.get_obs()
    init_eef_pose = np.asarray(
        initial_obs["endpose"]["left_endpose"]
        + [initial_obs["endpose"]["left_gripper"]]
        + initial_obs["endpose"]["right_endpose"]
        + [initial_obs["endpose"]["right_gripper"]],
        dtype=np.float64,
    )

    detector_history: List[Dict[str, Any]] = []
    all_executed: List[np.ndarray] = []
    recorded_plans: List[Dict[str, Any]] = []
    first_trigger: Optional[Dict[str, Any]] = None
    replay_trigger_state: Optional[Dict[str, Any]] = None
    trigger_count = 0
    first = True
    chunk_idx = 0
    success = False
    step_limit = min(int(task_env.step_lim), int(usr_args["paired_step_limit"]))
    use_dtw = bool(usr_args.get("safe_detector_use_dtw", False))

    original_take_action = task_env.take_action

    def observed_take_action(*args: Any, **kwargs: Any) -> Any:
        nonlocal replay_trigger_state
        result = original_take_action(*args, **kwargs)
        if (
            trigger_action_count is not None
            and replay_trigger_state is None
            and int(task_env.take_action_cnt) == int(trigger_action_count)
        ):
            replay_trigger_state = capture_validation_state(task_env)
        return result

    task_env.take_action = observed_take_action
    if trigger_action_count == 0:
        replay_trigger_state = capture_validation_state(task_env)

    try:
        while int(task_env.take_action_cnt) < step_limit:
            current_obs = base.format_obs(task_env.get_obs(), prompt)
            ret = policy_model.infer(
                {
                    "obs": current_obs,
                    "prompt": prompt,
                    "decode_latent": True,
                    "return_hidden_features": False,
                    "collect_hidden_features": False,
                }
            )
            inferred_action, pred_frames, frame_length = _prepare_prediction(
                ret, current_obs, first, use_dtw
            )
            action = inferred_action
            replay_action_error = None
            if replay_plans is not None and chunk_idx < len(replay_plans):
                recorded = replay_plans[chunk_idx]
                if bool(recorded["first"]) != first:
                    raise RuntimeError(
                        f"paired replay chunk {chunk_idx} first flag differs: "
                        f"recorded={recorded['first']} replay={first}"
                    )
                forced_action = np.asarray(recorded["action"])
                if forced_action.shape != inferred_action.shape:
                    raise RuntimeError(
                        f"paired replay action shape differs at chunk {chunk_idx}: "
                        f"recorded={forced_action.shape} inferred={inferred_action.shape}"
                    )
                replay_action_error = float(
                    np.max(np.abs(forced_action - inferred_action))
                )
                action = forced_action.copy()

            recorded_plans.append(
                {
                    "chunk_idx": int(chunk_idx),
                    "first": bool(first),
                    "action": action.copy(),
                    "inferred_vs_forced_max_abs_error": replay_action_error,
                }
            )
            before = len(all_executed)
            policy_exec = base.execute_action_chunk_safe(
                task_env,
                action,
                init_eef_pose,
                prompt,
                base.format_obs,
                start_frame_idx=1 if first else 0,
                pred_frames=pred_frames,
                safe_detector=safe_detector,
                vae_encoder=safe_vae_encoder,
                stop_on_safe_detection=active_replan,
                mismatch_log_prefix=(
                    f"[paired][{branch_name}][episode={episode_index}]"
                    f"[chunk={chunk_idx}]"
                ),
                rollout_log_prefix=(
                    f"[paired][{branch_name}][episode={episode_index}]"
                    f"[chunk={chunk_idx}]"
                ),
                detector_frame_history=detector_history,
                max_env_steps=step_limit,
                **_detector_kwargs(usr_args),
            )
            executed = [np.asarray(x).copy() for x in policy_exec["executed_steps"]]
            all_executed.extend(executed)

            # Store each paired branch as an independent visualizable episode.
            # This helper writes the schema consumed by rollout_server.py.
            base.add_policy_only_chunk_to_policy_buffer(
                policy_buffer=policy_buffer,
                task_name=usr_args["task_name"],
                prompt=prompt,
                now_seed=episode_seed,
                episode=f"{episode_index:04d}-{branch_name}",
                chunk_idx=chunk_idx,
                action_shape=action.shape,
                executed_steps=executed,
                real_obs=policy_exec.get("key_frame_list", []),
                first=first,
                succ=bool(policy_exec.get("env_success", False) or task_env.eval_success),
                policy_safe=policy_exec,
                policy_action=action,
                policy_video=pred_frames,
            )

            if policy_exec.get("safe_detector_mismatch", False):
                trigger_count += 1
                if first_trigger is None:
                    first_trigger = {
                        "chunk_idx": int(chunk_idx),
                        "action_count": int(len(all_executed)),
                        "env_action_count": int(task_env.take_action_cnt),
                        "executed_in_trigger_chunk": int(len(executed)),
                        "reason": policy_exec.get("safe_detector_replan_reason"),
                        "terminal_score_trigger": bool(
                            policy_exec.get("safe_detector_terminal", False)
                        ),
                        "progress_velocity_ratio": policy_exec.get(
                            "safe_detector_progress_velocity_ratio"
                        ),
                        "current_state_ge_recoverable": policy_exec.get(
                            "safe_detector_current_state_ge_recoverable"
                        ),
                        "current_state_ge_escalating": policy_exec.get(
                            "safe_detector_current_state_ge_escalating"
                        ),
                        "current_state_ge_terminal": policy_exec.get(
                            "safe_detector_current_state_ge_terminal"
                        ),
                        "future_any_risk_horizon": policy_exec.get(
                            "safe_detector_future_any_risk_horizon"
                        ),
                        "state": capture_validation_state(task_env),
                    }
                print(
                    f"[paired][{branch_name}] trigger={trigger_count} "
                    f"chunk={chunk_idx} reason="
                    f"{policy_exec.get('safe_detector_replan_reason')} "
                    f"env_steps={task_env.take_action_cnt}; replanning",
                    flush=True,
                )

            if policy_exec.get("env_success", False) or bool(task_env.eval_success):
                success = True
                break

            # Keep the remote policy cache consistent with all physically
            # executed actions, including a prefix interrupted by SAFE.
            if policy_exec["key_frame_list"] and executed:
                depth, channels, width = action.shape
                target_shape = (depth, channels - 1 if first else channels, width)
                cache_obs, cache_action = base.pad_policy_cache_inputs(
                    policy_exec["key_frame_list"][1:], executed, target_shape
                )
                if cache_obs:
                    policy_model.infer(
                        {
                            "obs": cache_obs,
                            "state": cache_action,
                            "compute_kv_cache": True,
                        }
                    )

            if len(all_executed) == before and not policy_exec.get(
                "safe_detector_mismatch", False
            ):
                print(
                    f"[paired][{branch_name}] no action progress at chunk {chunk_idx}; "
                    "ending branch",
                    flush=True,
                )
                break
            first = False
            chunk_idx += 1
    finally:
        task_env.take_action = original_take_action

    return {
        "branch": branch_name,
        "success": bool(success or task_env.check_success()),
        "env_steps": int(task_env.take_action_cnt),
        "policy_chunks": int(chunk_idx + 1),
        "trigger_count": int(trigger_count),
        "first_trigger": first_trigger,
        "replay_trigger_state": replay_trigger_state,
        "executed_actions": all_executed,
        "recorded_plans": recorded_plans,
        "detector_history": detector_history,
    }


def _pair_class(replan_success: bool, continue_success: bool) -> str:
    if replan_success and not continue_success:
        return "beneficial_replan"
    if not replan_success and continue_success:
        return "harmful_replan"
    if replan_success and continue_success:
        return "both_success"
    return "both_fail"


def _branch_summary(branch: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: value
        for key, value in branch.items()
        if key not in {"executed_actions", "recorded_plans", "detector_history"}
    }


def paired_eval(
    task_name: str,
    task_env: Any,
    env_args: Dict[str, Any],
    policy_model: Any,
    safe_detector: Any,
    safe_vae_encoder: Any,
    st_seed: int,
    save_root: Path,
    usr_args: Dict[str, Any],
) -> None:
    policy_buffer = base.OnlineDataBuffer(
        "policy", int(usr_args["paired_online_buffer_capacity"])
    )
    buffer_dir = save_root / "online_buffers"
    # Create a stable viewer target before the first trajectory completes.
    policy_buffer.dump_latest(buffer_dir)
    env_args["eval_mode"] = True
    instruction_type = "seen"
    test_num = int(usr_args["test_num"])
    now_seed = st_seed
    episode_index = 0
    results: List[Dict[str, Any]] = []

    while episode_index < test_num:
        expert_info = None
        render_freq = env_args["render_freq"]
        env_args["render_freq"] = 0
        try:
            random.seed(now_seed)
            task_env.setup_demo(
                now_ep_num=episode_index, seed=now_seed, is_test=True, **env_args
            )
            expert_info = task_env.play_once()
            accepted = bool(task_env.plan_success and task_env.check_success())
            task_env.close_env()
        except UnStableError:
            task_env.close_env()
            now_seed += 1
            env_args["render_freq"] = render_freq
            continue
        except Exception:
            task_env.close_env()
            traceback.print_exc()
            now_seed += 1
            env_args["render_freq"] = render_freq
            continue
        if not accepted:
            now_seed += 1
            env_args["render_freq"] = render_freq
            continue
        env_args["render_freq"] = render_freq

        # Construct the instruction once and reuse the exact string in both
        # branches. Save RNG state after choosing it so branch order cannot
        # change any subsequent Python-side sampling.
        random.seed(now_seed)
        task_env.setup_demo(
            now_ep_num=episode_index, seed=now_seed, is_test=True, **env_args
        )
        descriptions = base.generate_episode_descriptions(
            env_args["task_name"], [expert_info["info"]], test_num
        )
        prompt = str(np.random.choice(descriptions[0][instruction_type]))
        task_env.set_instruction(instruction=prompt)
        branch_rng = _copy_rng_state()
        print(
            f"\n[paired] episode={episode_index} seed={now_seed} prompt={prompt!r}",
            flush=True,
        )

        replan = run_branch(
            task_env=task_env,
            policy_model=policy_model,
            safe_detector=safe_detector,
            safe_vae_encoder=safe_vae_encoder,
            prompt=prompt,
            usr_args=usr_args,
            episode_index=episode_index,
            episode_seed=now_seed,
            branch_name="replan",
            active_replan=True,
            policy_buffer=policy_buffer,
        )
        task_env.close_env()

        trigger = replan["first_trigger"]
        run_nostop = trigger is not None or bool(
            usr_args["paired_run_nostop_without_trigger"]
        )
        nostop = None
        state_comparison = None
        prefix_action_error = None
        pair_label = "no_trigger"
        if run_nostop:
            random.seed(now_seed)
            task_env.setup_demo(
                now_ep_num=episode_index, seed=now_seed, is_test=True, **env_args
            )
            _restore_rng_state(branch_rng)
            task_env.set_instruction(instruction=prompt)
            replay_plans = None
            trigger_count = None
            if trigger is not None:
                trigger_chunk = int(trigger["chunk_idx"])
                replay_plans = copy.deepcopy(
                    replan["recorded_plans"][: trigger_chunk + 1]
                )
                trigger_count = int(trigger["env_action_count"])
            nostop = run_branch(
                task_env=task_env,
                policy_model=policy_model,
                safe_detector=safe_detector,
                safe_vae_encoder=safe_vae_encoder,
                prompt=prompt,
                usr_args=usr_args,
                episode_index=episode_index,
                episode_seed=now_seed,
                branch_name="nostop",
                active_replan=False,
                policy_buffer=policy_buffer,
                replay_plans=replay_plans,
                trigger_action_count=trigger_count,
            )
            if trigger is not None:
                n = int(trigger["action_count"])
                prefix_action_error = _max_action_error(
                    replan["executed_actions"][:n], nostop["executed_actions"][:n]
                )
                state_comparison = compare_validation_states(
                    trigger["state"],
                    nostop["replay_trigger_state"],
                    qpos_tolerance=float(usr_args["paired_qpos_tolerance"]),
                    qvel_tolerance=float(usr_args["paired_qvel_tolerance"]),
                    object_pose_tolerance=float(
                        usr_args["paired_object_pose_tolerance"]
                    ),
                    object_velocity_tolerance=float(
                        usr_args["paired_object_velocity_tolerance"]
                    ),
                )
                state_comparison["prefix_action_max_abs_error"] = prefix_action_error
                state_comparison["valid"] = bool(
                    state_comparison["valid"]
                    and prefix_action_error
                    <= float(usr_args["paired_action_tolerance"])
                )
                pair_label = _pair_class(
                    bool(replan["success"]), bool(nostop["success"])
                )
            task_env.close_env()

        episode_result = {
            "episode": int(episode_index),
            "seed": int(now_seed),
            "instruction": prompt,
            "pair_label": pair_label,
            "pair_valid": bool(state_comparison and state_comparison["valid"]),
            "replan": _branch_summary(replan),
            "nostop": _branch_summary(nostop) if nostop is not None else None,
            "trigger_state_comparison": state_comparison,
        }
        results.append(episode_result)
        _write_json(
            episode_result,
            save_root / "pairs" / f"episode_{episode_index:04d}.json",
        )
        buffer_path = policy_buffer.dump_latest(buffer_dir)
        counts = {
            label: sum(item["pair_label"] == label for item in results)
            for label in (
                "beneficial_replan",
                "harmful_replan",
                "both_success",
                "both_fail",
                "no_trigger",
            )
        }
        aggregate = {
            "task_name": task_name,
            "episodes": len(results),
            "valid_pairs": sum(bool(item["pair_valid"]) for item in results),
            "counts": counts,
            "replan_success": sum(bool(item["replan"]["success"]) for item in results),
            "nostop_success": sum(
                bool(item["nostop"] and item["nostop"]["success"])
                for item in results
            ),
            "results": results,
        }
        _write_json(aggregate, save_root / "paired_results.json")
        print(
            f"[paired] episode={episode_index} label={pair_label} "
            f"valid={episode_result['pair_valid']} "
            f"replan_success={replan['success']} "
            f"nostop_success={None if nostop is None else nostop['success']} "
            f"online_buffer={buffer_path}",
            flush=True,
        )
        episode_index += 1
        now_seed += 1


def build_environment_args(usr_args: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
    task_name = usr_args["task_name"]
    with open(
        ROBOTWIN_ROOT / "task_config" / f"{usr_args['task_config']}.yml",
        "r",
        encoding="utf-8",
    ) as f:
        env_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    env_args.update(
        {
            "task_name": task_name,
            "task_config": usr_args["task_config"],
            "ckpt_setting": usr_args["ckpt_setting"],
            "save_root": usr_args["paired_save_root"],
            "policy_name": usr_args["policy_name"],
            # Custom comparison videos are intentionally disabled in this
            # evaluator; JSON branch outcomes are the primary artifact.
            "eval_video_save_dir": None,
        }
    )
    with open(Path(CONFIGS_PATH) / "_camera_config.yml", "r", encoding="utf-8") as f:
        camera_configs = yaml.load(f.read(), Loader=yaml.FullLoader)
    head_camera_type = env_args["camera"]["head_camera_type"]
    env_args["head_camera_h"] = camera_configs[head_camera_type]["h"]
    env_args["head_camera_w"] = camera_configs[head_camera_type]["w"]
    with open(Path(CONFIGS_PATH) / "_embodiment_config.yml", "r", encoding="utf-8") as f:
        embodiments = yaml.load(f.read(), Loader=yaml.FullLoader)

    embodiment_type = env_args["embodiment"]

    def robot_file(name: str) -> str:
        value = embodiments[name]["file_path"]
        if value is None:
            raise ValueError(f"No embodiment file configured for {name}")
        return value

    if len(embodiment_type) == 1:
        env_args["left_robot_file"] = robot_file(embodiment_type[0])
        env_args["right_robot_file"] = robot_file(embodiment_type[0])
        env_args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        env_args["left_robot_file"] = robot_file(embodiment_type[0])
        env_args["right_robot_file"] = robot_file(embodiment_type[1])
        env_args["embodiment_dis"] = embodiment_type[2]
        env_args["dual_arm_embodied"] = False
    else:
        raise ValueError("embodiment must contain one or three items")
    env_args["left_embodiment_config"] = base.get_embodiment_config(
        env_args["left_robot_file"]
    )
    env_args["right_embodiment_config"] = base.get_embodiment_config(
        env_args["right_robot_file"]
    )
    usr_args["left_arm_dim"] = len(
        env_args["left_embodiment_config"]["arm_joints_name"][0]
    )
    usr_args["right_arm_dim"] = len(
        env_args["right_embodiment_config"]["arm_joints_name"][1]
    )
    return base.class_decorator(task_name), env_args


def main(usr_args: Dict[str, Any]) -> None:
    os.chdir(ROBOTWIN_ROOT)
    save_root = Path(usr_args["paired_save_root"])
    base._setup_rollout_logging(save_root)
    task_env, env_args = build_environment_args(usr_args)
    timeout = usr_args.get("websocket_infer_timeout", 900)
    policy_model = base.WebsocketClientPolicy(
        port=usr_args["port"], request_timeout=timeout, role="paired-policy"
    )
    detector = base.SafeFailureDetector(
        config_path=usr_args["safe_detector_config"],
        ckpt_path=usr_args["safe_detector_ckpt"],
        device=usr_args.get("safe_detector_device", "auto"),
        use_action=usr_args.get("safe_detector_use_action"),
        flow_raft_model=usr_args.get("safe_detector_flow_raft_model", "large"),
        flow_max_magnitude=usr_args.get("safe_detector_flow_max_magnitude", 20.0),
        instruction_cache_dir=usr_args.get("safe_detector_instruction_cache_dir"),
    )
    vae = base.RobotwinVaeEncoder(
        config_name=usr_args.get("safe_vae_config_name", "robotwin"),
        model_path=usr_args.get("safe_vae_model_path"),
        device=usr_args.get("safe_vae_device", "auto"),
    )
    seed = int(usr_args["seed"])
    paired_eval(
        task_name=usr_args["task_name"],
        task_env=task_env,
        env_args=env_args,
        policy_model=policy_model,
        safe_detector=detector,
        safe_vae_encoder=vae,
        st_seed=10000 * (1 + seed),
        save_root=save_root,
        usr_args=usr_args,
    )


def parse_args_and_config() -> Dict[str, Any]:
    # Parse paired-only arguments first, then delegate all existing detector,
    # policy and task arguments to the proven evaluator parser.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--paired_save_root",
        default="/home/jiaxin/src/RoboTwin/results/eval_policy_rollout/detectorv23-paired-replan",
    )
    parser.add_argument("--paired_step_limit", type=int, default=600)
    parser.add_argument(
        "--paired_online_buffer_capacity",
        type=int,
        default=512,
        help="maximum paired rollout chunks retained for rollout_server.py",
    )
    parser.add_argument("--paired_action_tolerance", type=float, default=1e-7)
    parser.add_argument("--paired_qpos_tolerance", type=float, default=1e-4)
    parser.add_argument("--paired_qvel_tolerance", type=float, default=1e-3)
    parser.add_argument("--paired_object_pose_tolerance", type=float, default=1e-4)
    parser.add_argument("--paired_object_velocity_tolerance", type=float, default=1e-3)
    parser.add_argument(
        "--paired_run_nostop_without_trigger",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    paired, remaining = parser.parse_known_args()
    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0], *remaining]
        config = base.parse_args_and_config()
    finally:
        sys.argv = old_argv
    config.update(vars(paired))
    if config["paired_step_limit"] < 1:
        raise ValueError("--paired_step_limit must be positive")
    if config["paired_online_buffer_capacity"] < 1:
        raise ValueError("--paired_online_buffer_capacity must be positive")
    for name in (
        "paired_action_tolerance",
        "paired_qpos_tolerance",
        "paired_qvel_tolerance",
        "paired_object_pose_tolerance",
        "paired_object_velocity_tolerance",
    ):
        if config[name] < 0 or not math.isfinite(config[name]):
            raise ValueError(f"--{name} must be finite and non-negative")
    return config


if __name__ == "__main__":
    main(parse_args_and_config())
