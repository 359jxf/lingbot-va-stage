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

extra_args=()
if [ "${ENABLE_STAGE_CONDITION:-0}" = "1" ]; then
    extra_args+=(--enable-stage-condition)
fi
if [ -n "${MODEL_ROOT:-}" ]; then
    extra_args+=(--model-root "$MODEL_ROOT")
fi
if [ -n "${TRANSFORMER_PATH:-}" ]; then
    extra_args+=(--transformer-path "$TRANSFORMER_PATH")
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

## cmd setting
export TOKENIZERS_PARALLELISM=false
PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" TORCHFT_LIGHTHOUSE=${torchft_lighthouse} \
python -m torch.distributed.run \
    --nproc_per_node=${num_gpu} \
    --local-ranks-filter=${log_rank} \
    --master_port ${master_port} \
    --tee 3 \
    -m ${server_module} --config-name ${config_name} --port ${PORT} --save_root ${save_root} --enable-request-cfg "${extra_args[@]}"
