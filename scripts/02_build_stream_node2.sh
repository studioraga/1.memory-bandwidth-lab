#!/usr/bin/env bash
set -euo pipefail

CONFIG_FILE="${1:-configs/node1_x86_64.env}"
source "$CONFIG_FILE"

ARCH="$(uname -m)"
KERNEL="$(uname -r)"

echo "[INFO] Building STREAM for $NODE_NAME"
echo "[INFO] STREAM_ARRAY_SIZE=$STREAM_ARRAY_SIZE NTIMES=$NTIMES"
echo "[INFO] ARCH=$ARCH KERNEL=$KERNEL"

make clean

if [[ "$ARCH" == "aarch64" ]]; then
    echo "[INFO] Detected aarch64. Using Cortex-A78-compatible flags for Jetson Orin."
    make STREAM_ARRAY_SIZE="$STREAM_ARRAY_SIZE" NTIMES="$NTIMES" CFLAGS_ARCH="-mcpu=cortex-a78"
else
    make STREAM_ARRAY_SIZE="$STREAM_ARRAY_SIZE" NTIMES="$NTIMES"
fi
