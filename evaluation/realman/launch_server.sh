
save_root='visualization/'
mkdir -p $save_root

python -m torch.distributed.run \
    --nproc_per_node 1 \
    --master_port 29063 \
    wan_va/wan_va_server.py \
    --config-name realman \
    --port 29055 