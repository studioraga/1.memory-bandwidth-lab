#!/usr/bin/env bash
set -euo pipefail

CONFIG_FILE="${1:-configs/node1_x86_64.env}"
source "$CONFIG_FILE"

echo "[INFO] Building STREAM for $NODE_NAME"
echo "[INFO] STREAM_ARRAY_SIZE=$STREAM_ARRAY_SIZE NTIMES=$NTIMES"

make clean
make STREAM_ARRAY_SIZE="$STREAM_ARRAY_SIZE" NTIMES="$NTIMES"
