#!/usr/bin/bash
export CUDA_VISIBLE_DEVICES=0,4 #
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export TORCH_DISTRIBUTED_DISABLE_COALESCED_COLLECTIVES=1 # save checkpoints报错

set -x

umask 007
 
NGPU=${NGPU:-"2"}
MASTER_PORT=${MASTER_PORT:-"29601"} #29601 
PORT=${PORT:-"1206"} 
LOG_RANK=${LOG_RANK:-"all"}
TORCHFT_LIGHTHOUSE=${TORCHFT_LIGHTHOUSE:-"http://localhost:29611"} #29610
CONFIG_NAME=${CONFIG_NAME:-"robotwin_train"}
SAVE_ROOT=${SAVE_ROOT:-"./visualization/libero_demo"} #
LOG_DIR=${LOG_DIR:-"./logs/torchrun_posttrain"}

overrides=""
if [ $# -ne 0 ]; then
    overrides="$*"
fi

export WANDB_API_KEY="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"
export WANDB_BASE_URL="https://api.wandb.ai"
export WANDB_TEAM_NAME="1151976118-tongji-university"
export WANDB_PROJECT="lingbot-va"

## node setting
num_gpu=${NGPU}
master_port=${MASTER_PORT}
log_rank=${LOG_RANK}
torchft_lighthouse=${TORCHFT_LIGHTHOUSE}
config_name=${CONFIG_NAME}
save_root=${SAVE_ROOT}
log_dir=${LOG_DIR}

log_filter_args=()
if [ "${log_rank}" != "all" ]; then
    log_filter_args+=(--local-ranks-filter=${log_rank})
fi

## cmd setting
export TOKENIZERS_PARALLELISM=false
export PYTHONFAULTHANDLER=1
export TORCH_DISTRIBUTED_DEBUG=${TORCH_DISTRIBUTED_DEBUG:-"DETAIL"}
PYTORCH_ALLOC_CONF="expandable_segments:True" TORCHFT_LIGHTHOUSE=${torchft_lighthouse} \
python -m torch.distributed.run \
    --nproc_per_node=${num_gpu} \
    "${log_filter_args[@]}" \
    --master_port ${master_port} \
    --log-dir ${log_dir} \
    --tee 3 \
    -m wan_va.train --config-name ${config_name} --save-root ${save_root} $overrides #
