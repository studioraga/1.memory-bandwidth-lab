#!/usr/bin/env bash
set -euo pipefail

CONFIG_FILE="${1:-configs/node1_x86_64.env}"
source "$CONFIG_FILE"

echo "[INFO] Running full lab for $NODE_NAME"

./scripts/01_collect_system_info.sh "$CONFIG_FILE"
./scripts/02_build_stream.sh "$CONFIG_FILE"
./scripts/03_run_stream_perf.sh "$CONFIG_FILE"

. .venv/bin/activate

python3 scripts/04_parse_results.py \
    --result-dir "$RESULT_DIR" \
    --node-name "$NODE_NAME"

echo "[INFO] Full lab complete for $NODE_NAME"
