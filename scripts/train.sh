#!/usr/bin/env bash
set -euo pipefail

CONFIG_FILE=${1:-configs/gc_vit_morph2.py}
source scripts/device.sh "${MASTER_PORT:-}"

if [ "$DEVICES_NUMBER" -gt 1 ]; then
    accelerate launch \
        --num_processes="$DEVICES_NUMBER" \
        --num_machines=1 \
        --multi_gpu \
        --mixed_precision=no \
        --main_process_port="$MASTER_PORT" \
        scripts/train.py --config_file "$CONFIG_FILE"
elif [ "$DEVICES_NUMBER" -eq 1 ]; then
    accelerate launch \
        --num_processes=1 \
        --num_machines=1 \
        --mixed_precision=no \
        --main_process_port="$MASTER_PORT" \
        scripts/train.py --config_file "$CONFIG_FILE"
else
    python scripts/train.py --config_file "$CONFIG_FILE"
fi
