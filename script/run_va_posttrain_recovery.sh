#!/usr/bin/bash
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,4}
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
SAVE_ROOT=${SAVE_ROOT:-"./visualization/robotwin_recovery"}
LOG_DIR=${LOG_DIR:-"./logs/torchrun_posttrain_recovery"}
CLEAN_DATASET_PATH=${CLEAN_DATASET_PATH:-"/home/jiaxin/.cache/huggingface/lerobot/lingbot/robotwin_clean/stack_blocks_two-demo_clean_collect_200-50"}
RECOVERY_DATASET_PATH=${RECOVERY_DATASET_PATH:-"/home/jiaxin/.cache/huggingface/lerobot/lingbot/robotwin_clean_recovery/stack_blocks_two"}
RECOVERY_RATIO=${RECOVERY_RATIO:-"0.5"}
DATA_MODE=${DATA_MODE:-"mixed"}
MIXTURE_SEED=${MIXTURE_SEED:-"42"}

extra_args=()
if [ -n "${RECOVERY_STAGE_CACHE:-}" ]; then
    extra_args+=(--recovery-stage-cache "$RECOVERY_STAGE_CACHE")
fi
if [ -n "${MODEL_ROOT:-}" ]; then
    extra_args+=(--model-root "$MODEL_ROOT")
fi
extra_args+=("$@")

export WANDB_MODE=${WANDB_MODE:-"online"}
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
    --master_port "${master_port}" \
    --log-dir "${log_dir}" \
    --tee 3 \
    -m wan_va.train_recovery \
    --config-name "${config_name}" \
    --save-root "${save_root}" \
    --data-mode "${DATA_MODE}" \
    --clean-dataset-path "${CLEAN_DATASET_PATH}" \
    --recovery-dataset-path "${RECOVERY_DATASET_PATH}" \
    --recovery-ratio "${RECOVERY_RATIO}" \
    --mixture-seed "${MIXTURE_SEED}" \
    "${extra_args[@]}"
