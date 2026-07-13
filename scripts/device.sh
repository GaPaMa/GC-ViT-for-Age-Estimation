#!/usr/bin/env bash

MASTER_PORT=${1:-${MASTER_PORT:-$((1024 + RANDOM % 64512))}}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
DEVICES_TYPE="cpu"
DEVICES_NUMBER=0
DEVICES_LIST=""

if command -v nvidia-smi >/dev/null 2>&1; then
    DEVICES_TYPE="cuda"
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        DEVICES_LIST="$CUDA_VISIBLE_DEVICES"
    else
        DEVICES_NUMBER=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
        if [ "$DEVICES_NUMBER" -gt 0 ]; then
            DEVICES_LIST=$(seq -s, 0 $((DEVICES_NUMBER - 1)))
            export CUDA_VISIBLE_DEVICES="$DEVICES_LIST"
        fi
    fi
    if [ -n "$DEVICES_LIST" ]; then
        DEVICES_NUMBER=$(printf '%s' "$DEVICES_LIST" | tr ',' '\n' | wc -l)
    fi
fi

export MASTER_ADDR MASTER_PORT DEVICES_TYPE DEVICES_NUMBER DEVICES_LIST
echo "Using $DEVICES_TYPE with $DEVICES_NUMBER device(s): ${DEVICES_LIST:-CPU}"
