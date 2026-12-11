# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.placement_types import Replicate, Shard


def _barrier_on_current_cuda_device():
    if not dist.is_initialized():
        return
    if torch.cuda.is_available():
        dist.barrier(device_ids=[torch.cuda.current_device()])
    else:
        dist.barrier()


def _gather_objects(obj):
    world_size = dist.get_world_size()
    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, obj)
    return gathered


def _materialize_dtensor(dtensor):
    local_tensor = dtensor.to_local().detach().cpu()
    placements = tuple(dtensor.placements)

    if all(isinstance(placement, Replicate) for placement in placements):
        return local_tensor

    shard_dims = [placement.dim for placement in placements if isinstance(placement, Shard)]
    if len(shard_dims) == 1 and len(placements) == 1:
        gathered = _gather_objects(local_tensor)
        full_tensor = torch.cat(gathered, dim=shard_dims[0])
        global_shape = tuple(int(dim) for dim in dtensor.shape)
        slices = tuple(slice(0, dim) for dim in global_shape)
        return full_tensor[slices].contiguous()

    raise NotImplementedError(
        f"Unsupported DTensor placements for checkpoint save: {placements}"
    )


def gather_full_state_dict(module):
    state_dict = module.state_dict()
    gathered_state = {}
    for key, value in state_dict.items():
        if isinstance(value, DTensor):
            full_value = _materialize_dtensor(value)
        elif torch.is_tensor(value):
            full_value = value.detach().cpu()
        else:
            full_value = value
        gathered_state[key] = full_value
    return gathered_state


def _configure_model(model, shard_fn, param_dtype, device, eval_mode=True):
    """
    TODO
    """
    if eval_mode:
        model.eval().requires_grad_(False)
    if dist.is_initialized():
        _barrier_on_current_cuda_device()

    if dist.is_initialized():
        model = shard_fn(model)
    else:
        model.to(param_dtype)
        model.to(device)

    return model


def init_distributed(world_size, local_rank, rank):
    # if world_size > 1:
    torch.cuda.set_device(local_rank)
    init_kwargs = dict(
        backend="nccl",
        init_method="env://",
        rank=rank,
        world_size=world_size,
    )
    try:
        dist.init_process_group(device_id=local_rank, **init_kwargs)
    except TypeError:
        dist.init_process_group(**init_kwargs)
    _barrier_on_current_cuda_device()

def dist_mean(local_tensor):
    if dist.is_initialized():
        dist.all_reduce(local_tensor, op=dist.ReduceOp.AVG)
    return local_tensor

def dist_max(local_tensor):
    if dist.is_initialized():
        dist.all_reduce(local_tensor, op=dist.ReduceOp.MAX)
    return local_tensor
