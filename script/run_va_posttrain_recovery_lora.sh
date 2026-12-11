#!/usr/bin/bash
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export TORCH_DISTRIBUTED_DISABLE_COALESCED_COLLECTIVES=1

set -x
umask 007

NGPU=${NGPU:-"1"}
MASTER_PORT=${MASTER_PORT:-"29601"}
LOG_RANK=${LOG_RANK:-"all"}
TORCHFT_LIGHTHOUSE=${TORCHFT_LIGHTHOUSE:-"http://localhost:29611"}
CONFIG_NAME=${CONFIG_NAME:-"robotwin_train"}
SAVE_ROOT=${SAVE_ROOT:-"./visualization/robotwin_recovery_lora_demo"}
LOG_DIR=${LOG_DIR:-"./logs/torchrun_posttrain_recovery_lora"}
CLEAN_DATASET_PATH=${CLEAN_DATASET_PATH:-"/home/jiaxin/.cache/huggingface/lerobot/lingbot/robotwin_clean/stack_blocks_two-demo_clean_collect_200-50"}
RECOVERY_DATASET_PATH=${RECOVERY_DATASET_PATH:-"/home/jiaxin/.cache/huggingface/lerobot/lingbot/robotwin_clean_recovery/stack_blocks_two"}
RECOVERY_RATIO=${RECOVERY_RATIO:-"0.5"}
# clean: nominal only; recovery: composed recovery only; mixed: both.
# Examples: DATA_MODE=clean bash script/run_va_posttrain_recovery_lora.sh
#           DATA_MODE=recovery bash script/run_va_posttrain_recovery_lora.sh
#           DATA_MODE=mixed RECOVERY_RATIO=0.5 bash script/run_va_posttrain_recovery_lora.sh
DATA_MODE=${DATA_MODE:-"mixed"}
MIXTURE_SEED=${MIXTURE_SEED:-"42"}
LORA_RANK=${LORA_RANK:-"64"}
LORA_ALPHA=${LORA_ALPHA:-"64"}
LORA_DROPOUT=${LORA_DROPOUT:-"0.05"}
LORA_TARGET_MODULES=${LORA_TARGET_MODULES:-'blocks\.\d+\.(attn[12]\.to_[qkv]|ffn\.net\.(0\.proj|2))|action_embedder|action_proj_out'}

extra_args=()
if [ -n "${RECOVERY_STAGE_CACHE:-}" ]; then
    extra_args+=(--recovery-stage-cache "$RECOVERY_STAGE_CACHE")
fi
if [ -n "${MODEL_ROOT:-}" ]; then
    extra_args+=(--base-model-path "$MODEL_ROOT")
fi
extra_args+=("$@")

export WANDB_MODE=${WANDB_MODE:-"offline"}
export WANDB_BASE_URL=${WANDB_BASE_URL:-"https://api.wandb.ai"}
export WANDB_TEAM_NAME=${WANDB_TEAM_NAME:-"1151976118-tongji-university"}
export WANDB_PROJECT=${WANDB_PROJECT:-"lingbot-va-recovery-lora"}
export TOKENIZERS_PARALLELISM=false
export PYTHONFAULTHANDLER=1
export TORCH_DISTRIBUTED_DEBUG=${TORCH_DISTRIBUTED_DEBUG:-"DETAIL"}

log_filter_args=()
if [ "${LOG_RANK}" != "all" ]; then
    log_filter_args+=(--local-ranks-filter="${LOG_RANK}")
fi

PYTORCH_ALLOC_CONF="expandable_segments:True" TORCHFT_LIGHTHOUSE="${TORCHFT_LIGHTHOUSE}" \
python -m torch.distributed.run \
    --nproc_per_node="${NGPU}" \
    "${log_filter_args[@]}" \
    --master_port "${MASTER_PORT}" \
    --log-dir "${LOG_DIR}" \
    --tee 3 \
    -m wan_va.train_recovery_lora \
    --config-name "${CONFIG_NAME}" \
    --save-root "${SAVE_ROOT}" \
    --data-mode "${DATA_MODE}" \
    --clean-dataset-path "${CLEAN_DATASET_PATH}" \
    --recovery-dataset-path "${RECOVERY_DATASET_PATH}" \
    --recovery-ratio "${RECOVERY_RATIO}" \
    --mixture-seed "${MIXTURE_SEED}" \
    --lora-rank "${LORA_RANK}" \
    --lora-alpha "${LORA_ALPHA}" \
    --lora-dropout "${LORA_DROPOUT}" \
    --lora-target-modules "${LORA_TARGET_MODULES}" \
    "${extra_args[@]}"
