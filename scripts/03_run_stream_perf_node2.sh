#!/usr/bin/env bash
set -euo pipefail

CONFIG_FILE="${1:-configs/node1_x86_64.env}"
source "$CONFIG_FILE"

mkdir -p "$RESULT_DIR/raw"

BIN="./build/stream"

if [[ ! -x "$BIN" ]]; then
    echo "[ERROR] $BIN not found. Run scripts/02_build_stream.sh first."
    exit 1
fi

HAS_PERF=0
if command -v perf >/dev/null 2>&1; then
    if perf --version >/dev/null 2>&1; then
        HAS_PERF=1
    else
        HAS_PERF=0
    fi
fi

EVENTS_COMMON="cycles,instructions,cache-references,cache-misses,branches,branch-misses,page-faults,context-switches,cpu-migrations,task-clock"

echo "[INFO] Running benchmark for $NODE_NAME"
echo "[INFO] THREAD_LIST=$THREAD_LIST"

if [[ "$HAS_PERF" -eq 1 ]]; then
    echo "[INFO] perf found and usable. Running STREAM + perf."
else
    echo "[WARN] perf not found or not usable for this kernel."
    echo "[WARN] Running STREAM-only mode."
    echo "[WARN] On Jetson Tegra kernels this is acceptable for first-pass bandwidth characterization."
fi

for t in $THREAD_LIST; do
    echo
    echo "[INFO] Running OMP_NUM_THREADS=$t"

    export OMP_NUM_THREADS="$t"
    export OMP_PROC_BIND=close
    export OMP_PLACES=cores

    OUT_PREFIX="$RESULT_DIR/raw/stream_threads_${t}"

    CPU_MASK_START=0
    CPU_MASK_END=$((t - 1))

    if [[ "$HAS_PERF" -eq 1 ]]; then
        /usr/bin/time -v \
          perf stat \
            -x, \
            -e "$EVENTS_COMMON" \
            -o "${OUT_PREFIX}_perf.csv" \
            taskset -c "${CPU_MASK_START}-${CPU_MASK_END}" \
            "$BIN" \
          > "${OUT_PREFIX}_stdout.txt" \
          2> "${OUT_PREFIX}_stderr.txt" || {
              echo "[WARN] perf run failed for $t threads. Retrying STREAM-only."
              /usr/bin/time -v \
                taskset -c "${CPU_MASK_START}-${CPU_MASK_END}" \
                "$BIN" \
                > "${OUT_PREFIX}_stdout.txt" \
                2> "${OUT_PREFIX}_stderr.txt"
          }
    else
        /usr/bin/time -v \
          taskset -c "${CPU_MASK_START}-${CPU_MASK_END}" \
          "$BIN" \
          > "${OUT_PREFIX}_stdout.txt" \
          2> "${OUT_PREFIX}_stderr.txt"

        cat > "${OUT_PREFIX}_perf.csv" << PERFEOF
# perf unavailable on this node/kernel
# node=$NODE_NAME
# threads=$t
# kernel=$(uname -r)
PERFEOF
    fi

    echo "[INFO] Completed thread count $t"
done

echo "[INFO] All runs complete. Results in $RESULT_DIR/raw"
