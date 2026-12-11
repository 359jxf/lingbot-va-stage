#!/usr/bin/bash

set -x

umask 007
 
NGPU=${NGPU:-"1"}
MASTER_PORT=${MASTER_PORT:-"29503"}
PORT=${PORT:-"1107"}
LOG_RANK=${LOG_RANK:-"0"}
TORCHFT_LIGHTHOUSE=${TORCHFT_LIGHTHOUSE:-"http://localhost:29510"}
CONFIG_NAME=${CONFIG_NAME:-"robotwin_infer"}
SAVE_ROOT=${SAVE_ROOT:-"./visualization/"}
SERVER_MODULE=${SERVER_MODULE:-"wan_va.wan_va_server"}
LORA_ADAPTER=${LORA_ADAPTER:-"/home/jiaxin/src/lingbot-va/visualization/robotwin_demo_lora_pretrain_bigrank/checkpoints/checkpoint_step_10000"}

extra_args=()
if [ "${ENABLE_STAGE_CONDITION:-0}" = "1" ]; then
    extra_args+=(--enable-stage-condition)
fi
if [ -n "${MODEL_ROOT:-}" ]; then
    extra_args+=(--model-root "$MODEL_ROOT")
fi
extra_args+=("$@")

## node setting
num_gpu=${NGPU}
master_port=${MASTER_PORT}
log_rank=${LOG_RANK}
torchft_lighthouse=${TORCHFT_LIGHTHOUSE}
config_name=${CONFIG_NAME}
save_root=${SAVE_ROOT}
server_module=${SERVER_MODULE}
lora_adapter=${LORA_ADAPTER}

## cmd setting
export TOKENIZERS_PARALLELISM=false
# Use socket/shared-memory transport on hosts where GPU peer access stalls
# NCCL initialization. These defaults can be overridden by the caller.
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" TORCHFT_LIGHTHOUSE=${torchft_lighthouse} \
python -m torch.distributed.run \
    --nproc_per_node=${num_gpu} \
    --local-ranks-filter=${log_rank} \
    --master_port ${master_port} \
    --tee 3 \
    -m ${server_module} --config-name ${config_name} --port ${PORT} --save_root ${save_root} --lora-adapter "${lora_adapter}" --enable-request-cfg "${extra_args[@]}"
