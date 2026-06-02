#!/usr/bin/env bash
set -euo pipefail

CONFIG_FILE="${1:-configs/node1_x86_64.env}"
source "$CONFIG_FILE"

mkdir -p "$RESULT_DIR"

OUT="$RESULT_DIR/system_info.txt"

{
echo "================ SYSTEM INFO ================"
date
echo
echo "NODE_NAME=$NODE_NAME"
echo
echo "================ UNAME ================"
uname -a
echo
echo "================ CPU ================"
lscpu || true
echo
echo "================ MEMORY ================"
free -h || true
cat /proc/meminfo | head -40 || true
echo
echo "================ NUMA ================"
numactl --hardware || true
echo
echo "================ CACHE ================"
lscpu -C || true
echo
echo "================ KERNEL PERF SETTINGS ================"
cat /proc/sys/kernel/perf_event_paranoid || true
cat /proc/sys/kernel/kptr_restrict || true
echo
echo "================ GOVERNOR ================"
grep . /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null || true
echo
echo "================ FREQUENCY ================"
grep . /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq 2>/dev/null || true
echo
echo "================ PERF VERSION ================"
perf --version || true
echo
echo "================ PERF LIST SHORT ================"
perf list hw cache 2>/dev/null | head -120 || true
echo
echo "================ JETSON INFO ================"
if command -v tegrastats >/dev/null 2>&1; then
    which tegrastats
fi
if command -v nvpmodel >/dev/null 2>&1; then
    sudo nvpmodel -q || true
fi
} | tee "$OUT"

echo "[INFO] System info saved to $OUT"
