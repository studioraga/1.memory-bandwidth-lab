#!/usr/bin/env bash
set -euo pipefail

echo "[INFO] Updating package list..."
sudo apt update

KERNEL="$(uname -r)"
ARCH="$(uname -m)"

echo "[INFO] Kernel: $KERNEL"
echo "[INFO] Arch  : $ARCH"

echo "[INFO] Installing common build and profiling tools..."
sudo apt install -y \
  build-essential \
  gcc \
  g++ \
  make \
  git \
  hwloc \
  numactl \
  sysstat \
  stress-ng \
  bc \
  time

echo "[INFO] Installing generic linux-tools only when this is not a Tegra kernel..."

if echo "$KERNEL" | grep -q "tegra"; then
    echo "[WARN] Detected NVIDIA Tegra kernel: $KERNEL"
    echo "[WARN] Skipping linux-tools-\$(uname -r), because Ubuntu apt usually does not provide linux-tools-$KERNEL."
    echo "[WARN] STREAM benchmark will still run. perf collection will be skipped unless perf is installed manually."
else
    sudo apt install -y \
      linux-tools-common \
      linux-tools-generic \
      "linux-tools-$KERNEL" || {
        echo "[WARN] linux-tools-$KERNEL unavailable. Continuing without kernel-specific perf."
      }
fi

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
    echo "[WARN] perf not found in PATH."
    echo "[WARN] On Jetson this is expected unless perf is built from matching kernel sources."
fi

echo "[INFO] Done."
