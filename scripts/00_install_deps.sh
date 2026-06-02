#!/usr/bin/env bash
set -euo pipefail

echo "[INFO] Updating package list..."
sudo apt update

echo "[INFO] Installing build and profiling tools..."
sudo apt install -y \
  build-essential \
  gcc \
  g++ \
  make \
  git \
  linux-tools-common \
  linux-tools-generic \
  linux-tools-$(uname -r) \
  hwloc \
  numactl \
  sysstat \
  stress-ng \
  bc

echo "[INFO] Creating project-local Python virtual environment..."

sudo apt install -y python3-full python3-venv python3-pip

if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi

. .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install pandas matplotlib tabulate

echo "[INFO] Python virtual environment ready."
echo "[INFO] Activate it using:"
echo "       source .venv/bin/activate"


echo "[INFO] Checking perf..."
if command -v perf >/dev/null 2>&1; then
    perf --version || true
else
    echo "[WARN] perf not found in PATH"
fi

echo "[INFO] Done."
