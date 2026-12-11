import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LINGBOT_ROOT = Path("/home/jiaxin/src/lingbot-va")


TRAIN_ENTRYPOINTS = {
    "policy": {
        "module": "wan_va.online_train",
        "trainer": "wan_va.online_train.Trainer",
        "reference": "/home/jiaxin/src/lingbot-va/wan_va/online_train.py",
    },
    "idm": {
        "module": "wan_va.online_train_c",
        "trainer": "wan_va.online_train_c.Trainer",
        "reference": "/home/jiaxin/src/lingbot-va/wan_va/online_train_c.py",
    },
}


def write_json(data: dict, fpath: Path) -> None:
    fpath.parent.mkdir(exist_ok=True, parents=True)
    with open(fpath, "w") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def _append_rollout_log(save_root, text):
    log_path = Path(save_root) / "eval_policy_rollout.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if normalized and not normalized.endswith("\n"):
        normalized += "\n"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(normalized)


def _shared_wandb_meta_path(save_root):
    return Path(save_root) / "online_train" / "wandb_run.json"


def _resolve_shared_wandb_context(save_root, usr_args):
    meta_path = _shared_wandb_meta_path(save_root)
    if meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    save_root = Path(save_root).resolve()
    run_name = usr_args.get("wandb_run_name") or save_root.name
    context = {
        "run_id": str(usr_args.get("wandb_run_id") or f"robotwin-online-{uuid.uuid4().hex[:12]}"),
        "run_name": str(run_name),
        "project": str(usr_args.get("wandb_project") or os.environ.get("WANDB_PROJECT", "va_robotwin")),
        "entity": usr_args.get("wandb_entity") or os.environ.get("WANDB_TEAM_NAME"),
        "group": usr_args.get("wandb_group") or str(run_name),
        "mode": str(usr_args.get("wandb_mode") or os.environ.get("WANDB_MODE", "online")),
    }
    write_json(context, meta_path)
    return context


def _get_train_save_root(role, usr_args, save_root):
    train_save_root = usr_args.get(f"{role}_train_save_root")
    if train_save_root is None:
        train_save_root = Path(save_root) / "online_train" / role
    return str(Path(train_save_root).resolve())


def _get_train_control_dir(role, usr_args, save_root):
    control_dir = usr_args.get(f"{role}_train_control_dir")
    if control_dir is None:
        control_dir = Path(_get_train_save_root(role, usr_args, save_root)) / "daemon"
    return str(Path(control_dir).resolve())


def _get_role_int(usr_args, role, name, default):
    return int(usr_args.get(f"{role}_{name}", usr_args.get(name, default)))


def _get_role_train_batch_size(usr_args, role):
    return _get_role_int(usr_args, role, "online_train_batch_size", 1)


def _get_role_bool(usr_args, role, name, default=False):
    value = usr_args.get(f"{role}_{name}", usr_args.get(name, default))
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


class AsyncOnlineTrainer:
    def __init__(self, policy_model, idm_model, save_root, stats, usr_args):
        self.models = {
            "policy": policy_model,
            "idm": idm_model,
        }
        self.save_root = Path(save_root)
        self.stats = stats
        self.usr_args = usr_args
        self.policy_idm_async = self._bool_arg("policy_idm_online_train_async", False)
        max_workers = 2 if self.policy_idm_async else 1
        self.executor = ThreadPoolExecutor(max_workers=max(1, max_workers), thread_name_prefix="online-train")
        self.futures = {}
        self.next_serial_role = "policy"
        print(
            f"[online_train] async scheduler: policy_idm_online_train_async={self.policy_idm_async}, "
            f"max_workers={max_workers}, "
            f"stop_train_daemon_after_request={self._bool_arg('stop_train_daemon_after_request', False)}"
        )

    def _bool_arg(self, name, default=False):
        value = self.usr_args.get(name, default)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def close(self, stop_running=False):
        if stop_running:
            for role in list(self.futures):
                try:
                    stop_info = _stop_train_daemon(role, self.usr_args, self.save_root, force=True)
                    print(f"[online_train][{role}] daemon stop on shutdown: {stop_info}")
                except Exception as e:
                    print(f"[online_train][{role}] daemon stop on shutdown failed: {e}")
        self.executor.shutdown(wait=False, cancel_futures=True)

    def _role_ready(self, role, buffer):
        return len(buffer) >= _get_role_int(self.usr_args, role, "min_train_samples", buffer.capacity)

    def _submit_role(self, role, buffer, buffer_dir, update_idx):
        if role in self.futures:
            return None
        if not self._role_ready(role, buffer):
            return None

        buffer.dump_latest(buffer_dir)
        buffer_file = buffer_dir / buffer.index_buffer_name
        sample_count = len(buffer)
        new_sample_count = buffer.new_samples_since_last_train
        buffer.mark_trained()
        future = self.executor.submit(
            run_subprocess_model_update,
            role,
            buffer_file,
            sample_count,
            self.save_root,
            self.usr_args,
        )
        self.futures[role] = {
            "future": future,
            "update_idx": update_idx,
            "buffer_file": str(buffer_file),
            "sample_count": sample_count,
            "new_sample_count": new_sample_count,
        }
        print(
            f"[online_train][{role}] async request submitted: "
            f"update={update_idx} samples={sample_count} new_samples={new_sample_count}"
        )
        return self.futures[role]

    def maybe_submit(self, policy_buffer, idm_buffer):
        if self.usr_args.get("online_update_mode", "buffer_only") != "subprocess":
            return {"submitted": False, "flushed": False, "policy_update": None, "idm_update": None}

        policy_ready = self._role_ready("policy", policy_buffer) and "policy" not in self.futures
        idm_ready = self._role_ready("idm", idm_buffer) and "idm" not in self.futures
        if not (policy_ready or idm_ready):
            return {"submitted": False, "flushed": False, "policy_update": None, "idm_update": None}

        update_idx = self.stats.update_count
        buffer_dir = self.save_root / "online_buffers"
        policy_info = None
        idm_info = None
        if self.policy_idm_async:
            policy_info = self._submit_role("policy", policy_buffer, buffer_dir, update_idx) if policy_ready else None
            idm_info = self._submit_role("idm", idm_buffer, buffer_dir, update_idx) if idm_ready else None
        elif self.futures:
            return {"submitted": False, "flushed": False, "policy_update": None, "idm_update": None}
        else:
            ordered_roles = (
                ("policy", "idm") if self.next_serial_role == "policy" else ("idm", "policy")
            )
            for role in ordered_roles:
                if role == "policy" and policy_ready:
                    policy_info = self._submit_role("policy", policy_buffer, buffer_dir, update_idx)
                    self.next_serial_role = "idm"
                    break
                if role == "idm" and idm_ready:
                    idm_info = self._submit_role("idm", idm_buffer, buffer_dir, update_idx)
                    self.next_serial_role = "policy"
                    break
        if policy_info is None and idm_info is None:
            return {"submitted": False, "flushed": False, "policy_update": None, "idm_update": None}
        self.stats.update_count += 1

        metrics_dir = self.save_root / "metrics"
        write_json(
            {
                "update_idx": update_idx,
                "async_submitted": True,
                "policy_submitted": policy_info is not None,
                "idm_submitted": idm_info is not None,
                "policy_buffer_file": policy_info.get("buffer_file") if policy_info else None,
                "idm_buffer_file": idm_info.get("buffer_file") if idm_info else None,
                "policy_train_samples": policy_info.get("sample_count") if policy_info else 0,
                "idm_train_samples": idm_info.get("sample_count") if idm_info else 0,
                "policy_new_samples_since_last_train": policy_info.get("new_sample_count") if policy_info else policy_buffer.new_samples_since_last_train,
                "idm_new_samples_since_last_train": idm_info.get("new_sample_count") if idm_info else idm_buffer.new_samples_since_last_train,
                "policy_idm_online_train_async": self.policy_idm_async,
                **self.stats.as_dict(),
            },
            metrics_dir / f"online_update_{update_idx:04d}.json",
        )
        return {
            "submitted": True,
            "flushed": True,
            "update_idx": update_idx,
            "policy_update": {"requested": True, "async_status": "running"} if policy_info else None,
            "idm_update": {"requested": True, "async_status": "running"} if idm_info else None,
        }

    def poll_completed(self):
        completed = {}
        for role, info in list(self.futures.items()):
            future = info["future"]
            if not future.done():
                continue

            self.futures.pop(role, None)
            try:
                update = future.result()
            except Exception as e:
                update = {
                    "requested": True,
                    "mode": "subprocess",
                    "error": str(e),
                }

            result = update.get("train_result") if isinstance(update, dict) else None
            latest_checkpoint = update.get("latest_checkpoint") if isinstance(update, dict) else None
            if isinstance(result, dict) and result.get("status") == "ok":
                print(
                    f"\033[96m[online_train][{role}] training completed; "
                    f"pausing eval at episode boundary to push latest checkpoint: {latest_checkpoint}\033[0m"
                )
                if self.usr_args.get("push_online_checkpoint", True):
                    update["reload_update"] = reload_inference_model(self.models[role], latest_checkpoint)
                    print(f"[online_train][{role}] latest checkpoint pushed to inference model: {update['reload_update']}")
                else:
                    print(f"[online_train][{role}] push_online_checkpoint disabled; eval continues with current inference model.")
            else:
                print(f"[online_train][{role}] async training failed: {update.get('error') or result}")

            update_idx = info["update_idx"]
            metrics = {
                "update_idx": update_idx,
                "async_completed_role": role,
                f"{role}_update": update,
                **_extract_top_level_train_metrics(update, role),
                **self.stats.as_dict(),
            }
            write_json(
                metrics,
                self.save_root / "metrics" / f"online_update_{update_idx:04d}_{role}_complete.json",
            )
            completed[f"{role}_update"] = update
        return completed


def _find_free_port(start_port, max_tries=100):
    start_port = int(start_port)
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"No free TCP port found in [{start_port}, {start_port + max_tries})")


def _build_train_command(role, buffer_file, usr_args, save_root):
    entry = TRAIN_ENTRYPOINTS[role]
    ngpu = str(usr_args.get(f"{role}_train_ngpu",1))
    master_port = str(usr_args.get(f"{role}_train_master_port"))
    config_name = usr_args.get(f"train_config_name")

    train_save_root = _get_train_save_root(role, usr_args, save_root)
    resume_checkpoint = _latest_checkpoint(train_save_root)
    train_buffer_file = _resolve_train_buffer_file(buffer_file, usr_args)

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={ngpu}",
        "--master_port",
        master_port,
        "-m",
        entry["module"],
        "--config-name",
        str(config_name),
        "--save-root",
        str(train_save_root),
        "--online-buffer-path",
        str(Path(train_buffer_file).resolve()),
        "--num-steps",
        str(usr_args.get(f"{role}_online_train_steps", usr_args.get("online_train_steps", 1))),
        "--batch-size",
        str(_get_role_train_batch_size(usr_args, role)),
    ]
    if resume_checkpoint is not None:
        cmd.extend(["--resume-from", str(resume_checkpoint)])
    return cmd


def _resolve_train_buffer_file(buffer_file, usr_args):
    if usr_args.get("train_collect_same_buffer", False):
        return Path(buffer_file)
    override = usr_args.get("train_online_buffer_path")
    if override:
        return Path(override).expanduser()
    return Path(buffer_file)


def _build_train_daemon_command(role, usr_args, save_root, master_port=None):
    entry = TRAIN_ENTRYPOINTS[role]
    ngpu = str(usr_args.get(f"{role}_train_ngpu", 1))
    if master_port is None:
        master_port = usr_args.get(f"{role}_train_master_port")
    master_port = str(master_port)
    config_name = usr_args.get(f"train_config_name")

    train_save_root = _get_train_save_root(role, usr_args, save_root)
    control_dir = _get_train_control_dir(role, usr_args, save_root)
    resume_checkpoint = _latest_checkpoint(train_save_root)

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={ngpu}",
        "--master_port",
        master_port,
        "-m",
        entry["module"],
        "--daemon",
        "--control-dir",
        str(control_dir),
        "--config-name",
        str(config_name),
        "--save-root",
        str(train_save_root),
    ]
    if resume_checkpoint is not None:
        cmd.extend(["--resume-from", str(resume_checkpoint)])
    return cmd


def _build_train_env(role, usr_args, save_root=None):
    env = os.environ.copy()
    cuda_visible_devices = usr_args.get(f"{role}_train_cuda_visible_devices")
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    env.setdefault("NCCL_IB_DISABLE", "1")
    env.setdefault("NCCL_P2P_DISABLE", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("PYTHONFAULTHANDLER", "1")
    env.setdefault("TORCH_DISTRIBUTED_DEBUG", "OFF")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    if save_root is not None:
        wandb_context = _resolve_shared_wandb_context(save_root, usr_args)
        env["LINGBOT_WANDB_RUN_ID"] = str(wandb_context["run_id"])
        env["LINGBOT_WANDB_RUN_NAME"] = str(wandb_context["run_name"])
        env["LINGBOT_WANDB_PROJECT"] = str(wandb_context["project"])
        env["LINGBOT_WANDB_MODE"] = str(wandb_context["mode"])
        if wandb_context.get("entity"):
            env["LINGBOT_WANDB_ENTITY"] = str(wandb_context["entity"])
        if wandb_context.get("group"):
            env["LINGBOT_WANDB_GROUP"] = str(wandb_context["group"])
    return env


def _latest_checkpoint(save_root):
    checkpoint_root = Path(save_root) / "checkpoints"
    if not checkpoint_root.exists():
        return None
    latest_checkpoint = checkpoint_root / "latest"
    latest_transformer_dir = latest_checkpoint / "transformer"
    if (latest_transformer_dir / "diffusion_pytorch_model.safetensors").exists():
        return latest_checkpoint
    checkpoints = sorted(
        checkpoint_root.glob("checkpoint_step_*"),
        key=lambda p: int(p.name.rsplit("_", 1)[-1]) if p.name.rsplit("_", 1)[-1].isdigit() else -1,
    )
    for checkpoint in reversed(checkpoints):
        transformer_dir = checkpoint / "transformer"
        if (transformer_dir / "diffusion_pytorch_model.safetensors").exists():
            return checkpoint
    return None


def _daemon_pid_file(role, usr_args, save_root):
    return Path(_get_train_control_dir(role, usr_args, save_root)) / "pid.txt"


def _daemon_launcher_pid_file(role, usr_args, save_root):
    return Path(_get_train_control_dir(role, usr_args, save_root)) / "launcher_pid.txt"


def _daemon_status_file(role, usr_args, save_root):
    return Path(_get_train_control_dir(role, usr_args, save_root)) / "status.json"


def _is_pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_daemon_pid(pid_file):
    if not pid_file.exists():
        return None
    try:
        return int(pid_file.read_text(encoding="utf-8").strip())
    except Exception:
        return None


def _is_daemon_running(role, usr_args, save_root):
    pid = _read_daemon_pid(_daemon_pid_file(role, usr_args, save_root))
    if pid is None or not _is_pid_alive(pid):
        return False
    status_file = _daemon_status_file(role, usr_args, save_root)
    if not status_file.exists():
        return False
    try:
        with open(status_file, "r", encoding="utf-8") as f:
            status_payload = json.load(f)
    except Exception:
        return False
    return status_payload.get("status") in {"idle", "busy"}


def _ensure_train_daemon(role, usr_args, save_root):
    control_dir = Path(_get_train_control_dir(role, usr_args, save_root))
    control_dir.mkdir(parents=True, exist_ok=True)
    if _is_daemon_running(role, usr_args, save_root):
        status_payload = {}
        status_file = _daemon_status_file(role, usr_args, save_root)
        try:
            with open(status_file, "r", encoding="utf-8") as f:
                status_payload = json.load(f)
        except Exception:
            pass
        return {
            "started": False,
            "control_dir": str(control_dir),
            "pid": _read_daemon_pid(_daemon_pid_file(role, usr_args, save_root)),
            "status": status_payload,
        }

    requested_port = usr_args.get(f"{role}_train_master_port")
    master_port = _find_free_port(requested_port)
    if int(master_port) != int(requested_port):
        message = (
            f"[online_train][{role}] master_port {requested_port} is busy; "
            f"using free port {master_port}"
        )
        print(message)
        _append_rollout_log(save_root, message)
    cmd = _build_train_daemon_command(role, usr_args, save_root, master_port=master_port)
    env = _build_train_env(role, usr_args, save_root=save_root)
    log_path = control_dir / "daemon.log"
    with open(log_path, "a", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            cmd,
            cwd=str(LINGBOT_ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    (_daemon_launcher_pid_file(role, usr_args, save_root)).write_text(str(process.pid), encoding="utf-8")

    deadline = time.time() + float(usr_args.get(f"{role}_train_daemon_start_timeout", usr_args.get("online_train_daemon_start_timeout", 300)))
    status_file = _daemon_status_file(role, usr_args, save_root)
    while time.time() < deadline:
        pid = _read_daemon_pid(_daemon_pid_file(role, usr_args, save_root))
        if pid is not None and _is_pid_alive(pid) and status_file.exists():
            try:
                with open(status_file, "r", encoding="utf-8") as f:
                    status_payload = json.load(f)
            except Exception:
                status_payload = {}
            if status_payload.get("status") == "idle":
                return {
                    "started": True,
                    "pid": pid,
                    "control_dir": str(control_dir),
                    "cmd": cmd,
                    "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
                    "master_port": str(master_port),
                    "log_path": str(log_path),
                    "status": status_payload,
                }
        if process.poll() is not None:
            break
        time.sleep(1.0)
    log_tail = _tail_log(log_path)
    raise RuntimeError(
        f"Failed to start persistent online trainer for role={role}. "
        f"Check log: {log_path}\n{log_tail or ''}"
    )


def _submit_train_request(role, buffer_file, usr_args, save_root):
    control_dir = Path(_get_train_control_dir(role, usr_args, save_root))
    request_dir = control_dir / "requests"
    result_dir = control_dir / "results"
    request_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    request_id = f"{role}_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    train_save_root = _get_train_save_root(role, usr_args, save_root)
    resume_checkpoint = _latest_checkpoint(train_save_root)
    train_buffer_file = _resolve_train_buffer_file(buffer_file, usr_args)
    payload = {
        "request_id": request_id,
        "type": "train",
        "online_buffer_path": str(Path(train_buffer_file).resolve()),
        "rollout_buffer_path": str(Path(buffer_file).resolve()),
        "num_steps": int(usr_args.get(f"{role}_online_train_steps", usr_args.get("online_train_steps", 1))),
        "batch_size": _get_role_train_batch_size(usr_args, role),
        "resume_from": str(resume_checkpoint) if resume_checkpoint is not None else None,
        "reset_train_state": _get_role_bool(usr_args, role, "reset_train_state_each_request", False),
        "reset_step": _get_role_bool(usr_args, role, "reset_step_each_request", False),
    }
    request_path = request_dir / f"{request_id}.json"
    write_json(payload, request_path)
    return request_id, request_path, result_dir / f"{request_id}.json"


def _submit_stop_request(role, usr_args, save_root):
    control_dir = Path(_get_train_control_dir(role, usr_args, save_root))
    request_dir = control_dir / "requests"
    result_dir = control_dir / "results"
    request_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    request_id = f"{role}_stop_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    request_path = request_dir / f"{request_id}.json"
    write_json(
        {
            "request_id": request_id,
            "type": "stop",
        },
        request_path,
    )
    return request_id, request_path, result_dir / f"{request_id}.json"


def _wait_train_result(result_path, usr_args, role, save_root=None):
    timeout_value = usr_args.get("online_train_request_timeout", 86400)
    if timeout_value is None:
        timeout_value = 86400
    timeout = float(timeout_value)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if result_path.exists():
            with open(result_path, "r", encoding="utf-8") as f:
                return json.load(f)
        if save_root is not None and not _is_daemon_running(role, usr_args, save_root):
            raise RuntimeError(
                f"Persistent online trainer for role={role} exited before writing result: {result_path}"
            )
        time.sleep(2.0)
    raise TimeoutError(f"Timed out waiting for persistent online trainer result: {result_path}")


def _wait_for_pid_exit(pid, timeout=300):
    deadline = time.time() + float(timeout)
    while time.time() < deadline:
        if not _is_pid_alive(pid):
            return True
        time.sleep(1.0)
    return not _is_pid_alive(pid)


def _terminate_process_group(pid, timeout=10):
    try:
        pgid = os.getpgid(pid)
    except OSError as e:
        return f"getpgid failed: {e}"
    if pgid == os.getpgrp():
        return "skip killpg: target process is in evaluator process group"

    try:
        os.killpg(pgid, signal.SIGTERM)
        signal_sent = "SIGTERM(process_group)"
    except OSError as e:
        return f"SIGTERM(process_group) failed: {e}"

    if _wait_for_pid_exit(pid, timeout=timeout):
        return signal_sent

    try:
        os.killpg(pgid, signal.SIGKILL)
        signal_sent = "SIGKILL(process_group)"
    except OSError as e:
        signal_sent = f"SIGKILL(process_group) failed: {e}"
    return signal_sent


def _stop_train_daemon(role, usr_args, save_root, force=False):
    pid = _read_daemon_pid(_daemon_pid_file(role, usr_args, save_root))
    launcher_pid = _read_daemon_pid(_daemon_launcher_pid_file(role, usr_args, save_root))
    if (pid is None or not _is_pid_alive(pid)) and (launcher_pid is None or not _is_pid_alive(launcher_pid)):
        return {
            "requested": False,
            "reason": "daemon is not running",
        }

    request_id, request_path, result_path = _submit_stop_request(role, usr_args, save_root)
    timeout_value = usr_args.get("online_train_daemon_stop_timeout", 300)
    if timeout_value is None:
        timeout_value = 300
    timeout = float(timeout_value)
    deadline = time.time() + timeout
    result = None
    while time.time() < deadline:
        if result_path.exists():
            with open(result_path, "r", encoding="utf-8") as f:
                result = json.load(f)
            break
        if pid is not None and not _is_pid_alive(pid):
            break
        time.sleep(1.0)

    signal_sent = None
    if force and result is None:
        target_pid = launcher_pid if launcher_pid is not None and _is_pid_alive(launcher_pid) else pid
        if target_pid is not None and _is_pid_alive(target_pid):
            signal_sent = _terminate_process_group(target_pid, timeout=10)
        if pid is not None and _is_pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
                signal_sent = f"{signal_sent}; SIGTERM(pid)" if signal_sent else "SIGTERM(pid)"
            except OSError as e:
                signal_sent = f"{signal_sent}; SIGTERM(pid) failed: {e}" if signal_sent else f"SIGTERM(pid) failed: {e}"
            exited_after_term = _wait_for_pid_exit(pid, timeout=10)
            if not exited_after_term and _is_pid_alive(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                    signal_sent = f"{signal_sent}; SIGKILL(pid)" if signal_sent else "SIGKILL(pid)"
                except OSError as e:
                    signal_sent = f"{signal_sent}; SIGKILL(pid) failed: {e}" if signal_sent else f"SIGKILL(pid) failed: {e}"

    exited_targets = []
    if pid is not None:
        exited_targets.append(_wait_for_pid_exit(pid, timeout=max(1.0, min(30.0, timeout))))
    if launcher_pid is not None:
        exited_targets.append(_wait_for_pid_exit(launcher_pid, timeout=max(1.0, min(30.0, timeout))))
    return {
        "requested": True,
        "request_id": request_id,
        "request_path": str(request_path),
        "result_path": str(result_path),
        "result": result,
        "pid": pid,
        "launcher_pid": launcher_pid,
        "exited": all(exited_targets) if exited_targets else True,
        "force": bool(force),
        "signal_sent": signal_sent,
    }


def _tail_log(log_path, max_lines=120):
    log_path = Path(log_path)
    if not log_path.exists():
        return None
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        content = content.replace("\r\n", "\n").replace("\r", "\n")
        lines = content.splitlines(keepends=True)
        tail = "".join(lines[-max_lines:])
        if tail and not tail.endswith("\n"):
            tail += "\n"
        return tail
    except Exception as e:
        return f"<failed to read log tail: {e}>"


def _extract_top_level_train_metrics(update_result, prefix):
    if not isinstance(update_result, dict):
        return {}
    train_result = update_result.get("train_result")
    if not isinstance(train_result, dict):
        return {}
    train_metrics = train_result.get("train_metrics")
    if not isinstance(train_metrics, dict):
        return {}

    top_level_metrics = {}
    metric_mapping = {
        "action_loss": f"{prefix}_action_loss",
        "latent_loss": f"{prefix}_latent_loss",
        "max_action_loss": f"{prefix}_max_action_loss",
        "max_latent_loss": f"{prefix}_max_latent_loss",
        "grad_norm": f"{prefix}_grad_norm",
        "lr": f"{prefix}_lr",
        "step": f"{prefix}_train_step",
    }
    for source_key, target_key in metric_mapping.items():
        if source_key in train_metrics:
            top_level_metrics[target_key] = train_metrics[source_key]
    return top_level_metrics


def _reload_inference_model(model, checkpoint_path):
    if checkpoint_path is None:
        return {
            "requested": False,
            "reason": "no checkpoint found",
        }
    try:
        return model.infer({
            "reload_transformer": True,
            "checkpoint_path": str(checkpoint_path),
        })
    except Exception as e:
        return {
            "requested": True,
            "checkpoint_path": str(checkpoint_path),
            "error": str(e),
        }


def reload_inference_model(model, checkpoint_path):
    return _reload_inference_model(model, checkpoint_path)


def run_subprocess_model_update(role, buffer_file, num_samples, save_root, usr_args):
    train_ref = TRAIN_ENTRYPOINTS[role]
    if int(num_samples) <= 0:
        return {
            "requested": False,
            "mode": "subprocess",
            "reason": "empty buffer",
            "train_reference": train_ref,
        }

    try:
        daemon_info = _ensure_train_daemon(role, usr_args, save_root)
        request_id, request_path, result_path = _submit_train_request(role, buffer_file, usr_args, save_root)
        result = _wait_train_result(result_path, usr_args, role, save_root=save_root)
        train_save_root = _get_train_save_root(role, usr_args, save_root)
        latest_checkpoint = _latest_checkpoint(train_save_root)
        log_tail = None
        if daemon_info.get("log_path"):
            log_tail = _tail_log(daemon_info["log_path"])
        if result.get("status") == "ok":
            message = (
                f"[online_train][{role}] daemon request {request_id} finished: "
                f"step={result.get('step')} checkpoint={result.get('latest_checkpoint')}"
            )
            print(message)
            _append_rollout_log(save_root, message)
        else:
            message = (
                f"[online_train][{role}] daemon request {request_id} failed: "
                f"{result.get('error')}"
            )
            print(message)
            _append_rollout_log(save_root, message)
            if log_tail:
                tail_message = f"[online_train][{role}] daemon log tail:\n{log_tail}"
                print(tail_message, end="" if tail_message.endswith("\n") else "\n")
                _append_rollout_log(save_root, tail_message)
        stop_update = None
        if usr_args.get("stop_train_daemon_after_request", False):
            stop_update = _stop_train_daemon(role, usr_args, save_root)
            message = (
                f"[online_train][{role}] daemon stop after request: "
                f"requested={stop_update.get('requested')} exited={stop_update.get('exited')}"
            )
            print(message)
            _append_rollout_log(save_root, message)
        return {
            "requested": True,
            "mode": "subprocess",
            "returncode": 0 if result.get("status") == "ok" else 1,
            "daemon": daemon_info,
            "request_id": request_id,
            "request_path": str(request_path),
            "result_path": str(result_path),
            "train_reference": train_ref,
            "online_buffer_path": str(buffer_file),
            "latest_checkpoint": str(latest_checkpoint) if latest_checkpoint is not None else None,
            "reload_update": None,
            "train_result": result,
            "stop_update": stop_update,
            "daemon_log_tail": log_tail,
        }
    except Exception as e:
        stop_update = None
        if usr_args.get("stop_train_daemon_after_request", False):
            try:
                stop_update = _stop_train_daemon(role, usr_args, save_root)
            except Exception as stop_error:
                stop_update = {
                    "requested": True,
                    "error": str(stop_error),
                }
        return {
            "requested": True,
            "mode": "subprocess",
            "error": str(e),
            "stop_update": stop_update,
            "train_reference": train_ref,
        }


def maybe_update_model(model, role, buffer_file, num_samples, save_root, usr_args):
    mode = usr_args.get("online_update_mode", "buffer_only")
    train_ref = TRAIN_ENTRYPOINTS[role]

    if int(num_samples) <= 0:
        return {
            "requested": False,
            "mode": mode,
            "reason": "empty buffer",
            "train_reference": train_ref,
        }

    if mode == "buffer_only":
        return {
            "requested": False,
            "mode": mode,
            "reason": "buffer dumped; no model update requested",
            "train_reference": train_ref,
        }

    if mode == "remote":
        return {
            "requested": False,
            "mode": mode,
            "error": (
                "remote online training is not implemented in the websocket server; "
                "use online_update_mode='subprocess' for local training plus reload."
            ),
            "train_reference": train_ref,
        }

    if mode == "subprocess":
        update = run_subprocess_model_update(role, buffer_file, num_samples, save_root, usr_args)
        latest_checkpoint = update.get("latest_checkpoint")
        result = update.get("train_result") if isinstance(update, dict) else None
        if (
            isinstance(result, dict)
            and result.get("status") == "ok"
            and usr_args.get("push_online_checkpoint", True)
        ):
            update["reload_update"] = _reload_inference_model(model, latest_checkpoint)
        return update

    return {
        "requested": False,
        "mode": mode,
        "error": f"Unsupported online_update_mode: {mode}",
        "train_reference": train_ref,
    }


def start_persistent_trainers(save_root, usr_args):
    usr_args = usr_args or {}
    mode = usr_args.get("online_update_mode", "buffer_only")
    results = {}
    if mode != "subprocess":
        message = (
            f"[online_train] skip daemon prestart because online_update_mode={mode}"
        )
        print(message)
        _append_rollout_log(save_root, message)
        return {
            "requested": False,
            "mode": mode,
            "reason": "daemon prestart only applies to subprocess mode",
            "roles": results,
        }

    for role in ("policy", "idm"):
        try:
            info = _ensure_train_daemon(role, usr_args, save_root)
            results[role] = {
                "status": "ok",
                **info,
            }
            message = (
                f"[online_train][{role}] daemon ready: pid={info.get('pid')} "
                f"control_dir={info.get('control_dir')} started={info.get('started')}"
            )
            print(message)
            _append_rollout_log(save_root, message)
        except Exception as e:
            results[role] = {
                "status": "error",
                "error": str(e),
            }
            message = f"[online_train][{role}] daemon prestart failed: {e}"
            print(message)
            _append_rollout_log(save_root, message)

    return {
        "requested": True,
        "mode": mode,
        "roles": results,
    }


def _skipped_update(role, reason, usr_args):
    return {
        "requested": False,
        "mode": usr_args.get(
            "online_update_mode",
            "remote" if usr_args.get("remote_online_update", False) else "buffer_only",
        ),
        "reason": reason,
        "train_reference": TRAIN_ENTRYPOINTS[role],
    }


def _flush_one_replay_buffer_if_ready(
    role,
    model,
    buffer,
    buffer_dir,
    update_idx,
    save_dir,
    usr_args,
):
    min_samples = _get_role_int(usr_args, role, "min_train_samples", buffer.capacity)
    if len(buffer) < min_samples:
        reason = f"replay buffer has {len(buffer)} samples; waiting for min_train_samples={min_samples}"
        return None, _skipped_update(role, reason, usr_args), False, 0

    active_sample_count = len(buffer)
    buffer_file = buffer_dir / buffer.index_buffer_name
    update = maybe_update_model(
        model,
        role,
        buffer_file,
        active_sample_count,
        save_dir,
        usr_args,
    )
    buffer.mark_trained()
    return buffer_file, update, True, active_sample_count


def flush_buffers_if_full(
    policy_model,
    idm_model,
    policy_buffer,
    idm_buffer,
    save_dir,
    stats,
    usr_args,
):
    policy_ready = len(policy_buffer) >= _get_role_int(usr_args, "policy", "min_train_samples", policy_buffer.capacity)
    idm_ready = len(idm_buffer) >= _get_role_int(usr_args, "idm", "min_train_samples", idm_buffer.capacity)
    if not (policy_ready or idm_ready):
        return {
            "policy_update": None,
            "idm_update": None,
            "flushed": False,
        }

    update_idx = stats.update_count
    save_dir = Path(save_dir)
    buffer_dir = save_dir / "online_buffers"
    policy_samples = len(policy_buffer)
    idm_samples = len(idm_buffer)
    policy_new_samples = policy_buffer.new_samples_since_last_train
    idm_new_samples = idm_buffer.new_samples_since_last_train

    policy_file, policy_update, policy_flushed, policy_train_samples = _flush_one_replay_buffer_if_ready(
        "policy",
        policy_model,
        policy_buffer,
        buffer_dir,
        update_idx,
        save_dir,
        usr_args,
    )
    idm_file, idm_update, idm_flushed, idm_train_samples = _flush_one_replay_buffer_if_ready(
        "idm",
        idm_model,
        idm_buffer,
        buffer_dir,
        update_idx,
        save_dir,
        usr_args,
    )

    stats.update_count += 1
    policy_top_level_metrics = _extract_top_level_train_metrics(policy_update, "policy")
    idm_top_level_metrics = _extract_top_level_train_metrics(idm_update, "idm")
    write_json(
        {
            "update_idx": update_idx,
            "policy_buffer_file": str(policy_file) if policy_file is not None else None,
            "idm_buffer_file": str(idm_file) if idm_file is not None else None,
            "policy_flushed": bool(policy_flushed),
            "idm_flushed": bool(idm_flushed),
            "policy_samples": policy_samples,
            "idm_samples": idm_samples,
            "policy_new_samples_since_last_train": policy_new_samples,
            "idm_new_samples_since_last_train": idm_new_samples,
            "policy_train_samples": policy_train_samples,
            "idm_train_samples": idm_train_samples,
            "policy_remaining_samples": len(policy_buffer),
            "idm_remaining_samples": len(idm_buffer),
            **policy_top_level_metrics,
            **idm_top_level_metrics,
            "policy_update": policy_update,
            "idm_update": idm_update,
            **stats.as_dict(),
        },
        save_dir / "metrics" / f"online_update_{update_idx:04d}.json",
    )
    return {
        "policy_update": policy_update,
        "idm_update": idm_update,
        "flushed": bool(policy_flushed or idm_flushed),
        "update_idx": update_idx,
    }
