import hashlib
import os
from pathlib import Path

import wandb

from utils import logger


def _to_serializable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_serializable(v) for k, v in value.items()}
    return str(value)


def _config_to_dict(config):
    if hasattr(config, "items"):
        items = config.items()
    else:
        items = vars(config).items()
    return {str(k): _to_serializable(v) for k, v in items}


def _default_run_id(save_root, role):
    resolved = str(Path(save_root).resolve())
    digest = hashlib.sha1(f"{resolved}:{role}".encode("utf-8")).hexdigest()[:12]
    return f"{role}-{digest}"


def init_wandb_run(config, role):
    if not bool(getattr(config, "enable_wandb", False)):
        return None
    if int(getattr(config, "rank", 0)) != 0:
        return None

    save_root = Path(getattr(config, "save_root", ".")).resolve()
    shared_run_id = os.getenv("LINGBOT_WANDB_RUN_ID")
    run_id = shared_run_id or os.getenv("WANDB_RUN_ID") or _default_run_id(save_root, role)
    shared_run_name = os.getenv("LINGBOT_WANDB_RUN_NAME")
    default_name = save_root.name if shared_run_id else f"{save_root.name}-{role}"
    run_name = shared_run_name or os.getenv("WANDB_NAME") or default_name
    project = os.getenv("LINGBOT_WANDB_PROJECT") or os.getenv("WANDB_PROJECT") or "va_robotwin"
    entity = os.getenv("LINGBOT_WANDB_ENTITY") or os.getenv("WANDB_TEAM_NAME")
    group = os.getenv("LINGBOT_WANDB_GROUP")
    mode = os.getenv("LINGBOT_WANDB_MODE") or os.getenv("WANDB_MODE") or "online"
    base_url = os.getenv("WANDB_BASE_URL")
    api_key = os.getenv("WANDB_API_KEY")

    login_kwargs = {}
    if base_url:
        login_kwargs["host"] = base_url
    if api_key:
        login_kwargs["key"] = api_key
    if login_kwargs:
        wandb.login(**login_kwargs)

    init_kwargs = {
        "project": project,
        "id": run_id,
        "resume": "allow",
        "name": run_name,
        "mode": mode,
        "dir": str(save_root),
        "config": {
            **_config_to_dict(config),
            "trainer_role": role,
            "shared_wandb_run": bool(shared_run_id),
        },
        "job_type": role,
    }
    if entity:
        init_kwargs["entity"] = entity
    if group:
        init_kwargs["group"] = group

    run = wandb.init(**init_kwargs)
    run.define_metric(f"{role}/trainer_step")
    run.define_metric(f"{role}/*", step_metric=f"{role}/trainer_step")
    logger.info(
        f"WandB logging enabled for role={role}, "
        f"run_id={run_id}, run_name={run_name}, project={project}"
    )
    return run


def log_wandb_metrics(run, role, metrics):
    if run is None or not isinstance(metrics, dict) or not metrics:
        return

    payload = {}
    step_value = metrics.get("step")
    if step_value is not None:
        payload[f"{role}/trainer_step"] = int(step_value)

    for key, value in metrics.items():
        if value is None or key == "step":
            continue
        if isinstance(value, bool):
            payload[f"{role}/{key}"] = value
        elif isinstance(value, int):
            payload[f"{role}/{key}"] = int(value)
        elif isinstance(value, float):
            payload[f"{role}/{key}"] = float(value)
        else:
            payload[f"{role}/{key}"] = str(value)

    if payload:
        wandb.log(payload)
