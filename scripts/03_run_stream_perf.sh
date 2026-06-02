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

EVENTS_COMMON="cycles,instructions,cache-references,cache-misses,branches,branch-misses,page-faults,context-switches,cpu-migrations,task-clock"

echo "[INFO] Running benchmark for $NODE_NAME"
echo "[INFO] THREAD_LIST=$THREAD_LIST"

for t in $THREAD_LIST; do
    echo
    echo "[INFO] Running OMP_NUM_THREADS=$t"

    export OMP_NUM_THREADS="$t"
    export OMP_PROC_BIND=close
    export OMP_PLACES=cores

    OUT_PREFIX="$RESULT_DIR/raw/stream_threads_${t}"

    echo "[INFO] Output prefix: $OUT_PREFIX"

    # taskset keeps the run bounded to first N logical CPUs.
    # For heterogeneous CPU systems, you may later customize this.
    CPU_MASK_START=0
    CPU_MASK_END=$((t - 1))

    /usr/bin/time -v \
      perf stat \
        -x, \
        -e "$EVENTS_COMMON" \
        -o "${OUT_PREFIX}_perf.csv" \
        taskset -c "${CPU_MASK_START}-${CPU_MASK_END}" \
        "$BIN" \
      > "${OUT_PREFIX}_stdout.txt" \
      2> "${OUT_PREFIX}_stderr.txt" || {
          echo "[WARN] perf run failed for $t threads. Retrying with sudo perf..."
          sudo /usr/bin/time -v \
            perf stat \
              -x, \
              -e "$EVENTS_COMMON" \
              -o "${OUT_PREFIX}_perf.csv" \
              taskset -c "${CPU_MASK_START}-${CPU_MASK_END}" \
              "$BIN" \
            > "${OUT_PREFIX}_stdout.txt" \
            2> "${OUT_PREFIX}_stderr.txt"
      }

    echo "[INFO] Completed thread count $t"
done

echo "[INFO] All runs complete. Results in $RESULT_DIR/raw"
