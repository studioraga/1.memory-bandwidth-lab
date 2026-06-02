# STREAM + perf Memory Bandwidth Lab

STREAM is the standard benchmark for measuring sustained memory bandwidth, especially the Copy, Scale, Add, and Triad kernels. perf stat is the Linux tool we will use to run a command and collect performance-counter statistics around it.

Ref: https://www.cs.virginia.edu/stream/

1. Lab objective
Node1

Your Node1 is the high-performance x86_64 workstation, likely RTX GPU based. For this first lab, we focus on CPU-to-DRAM bandwidth, not GPU memory bandwidth yet.

Node1 target measurements:

CPU DRAM bandwidth
cache behavior
page faults
context switches
scaling with OpenMP threads
impact of compiler optimization
impact of CPU pinning
optional NUMA behavior if Node1 exposes multiple NUMA nodes

Node2

Node2 is Jetson Orin Nano / Jetson Orin-class edge GPU node. NVIDIA states the Jetson Orin Nano Super update improves memory bandwidth from 68 GB/s to 102 GB/s, depending on software/platform configuration. Your measured STREAM numbers will normally be lower than theoretical peak because STREAM measures sustained CPU-visible memory bandwidth, not raw LPDDR theoretical bandwidth.

Ref: https://www.nvidia.com/en-in/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/

Node2 target measurements:

ARM Cortex-A78AE CPU memory bandwidth
LPDDR5 sustained bandwidth
effect of Jetson power mode
effect of CPU governor
effect of thread count: 1, 2, 4, 6
perf counter availability on ARM
thermal throttling behavior

For Node1:

cd ~/dev/10.SoC/1.memory-bandwidth-lab

sudo apt update
sudo apt install -y python3-full python3-venv python3-pip

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install pandas matplotlib tabulate



This README consolidates the complete setup, fixes, run steps, and interpretation for the **STREAM + perf memory bandwidth lab** across:

- **Node1**: x86_64 RTX workstation / desktop-class Ubuntu system
- **Node2**: NVIDIA Jetson Orin / Jetson Linux Tegra aarch64 edge node

The lab measures **CPU-visible sustained memory bandwidth** using STREAM-style kernels and collects Linux `perf` counters where available. On Jetson Node2, the lab supports **STREAM-only + tegrastats mode**, because Ubuntu's generic `linux-tools` packages do not match the running NVIDIA `5.15.148-tegra` kernel.

---

## 1. Lab objective

This lab answers:

```text
What is the sustainable CPU-visible DRAM/LPDDR bandwidth?
How does bandwidth scale with CPU thread count?
At what point does bandwidth saturate?
Does using all CPU cores improve or reduce memory bandwidth?
Is the run affected by governor, frequency, power mode, thermal behavior, scheduling noise, or wrong benchmark setup?
```

This is useful for mobile, edge, and server workload characterization because many real systems are limited by memory movement rather than pure compute:

```text
camera frame preprocessing
image resize / color conversion
tensor normalization
CPU fallback inference
RAG chunking and embedding preprocessing
vector search
database scans
ring-buffer writes
network packet/event preprocessing
```

For your Node2 AI camera pipeline, this lab helps decide how many CPU cores to use for memory-heavy preprocessing and how many to reserve for RTSP ingest, GStreamer, telemetry, scheduling, and GPU/NPU orchestration.

---

## 2. STREAM kernels

The benchmark uses four STREAM-style kernels:

```text
Copy   : c[i] = a[i]
Scale  : b[i] = scalar * c[i]
Add    : c[i] = a[i] + b[i]
Triad  : a[i] = b[i] + scalar * c[i]
```

The most important number is usually **Triad bandwidth**, because it includes two reads and one write per element.

---

## 3. Recommended repository layout

```text
memory-bandwidth-lab/
├── README.md
├── Makefile
├── src/
│   └── stream.c
├── configs/
│   ├── node1_x86_64.env
│   ├── node2_jetson.env
│   └── node2_jetson_long.env
├── scripts/
│   ├── 00_install_deps.sh
│   ├── 00_install_deps_node2.sh
│   ├── 01_collect_system_info.sh
│   ├── 02_build_stream.sh
│   ├── 02_build_stream_node2.sh
│   ├── 03_run_stream_perf.sh
│   ├── 03_run_stream_perf_node2.sh
│   ├── 04_parse_results.py
│   ├── 05_compare_nodes.py
│   ├── 06_run_all.sh
│   └── 06_run_all_node2.sh
├── results/
│   ├── node1/
│   ├── node2/
│   └── node2_long/
└── docs/
    ├── METHODOLOGY.md
    └── REPORT_TEMPLATE.md
```

Create the directories:

```bash
mkdir -p ~/dev/10.SoC/1.memory-bandwidth-lab
cd ~/dev/10.SoC/1.memory-bandwidth-lab
mkdir -p src scripts configs docs results/node1 results/node2 results/node2_long
```

On Node2 Jetson, your working path was:

```bash
cd ~/dev/ai-system/10.SoC/1.memory-bandwidth-lab
```

---

## 4. Python virtual environment fix

### Problem on Node1 Ubuntu 24.04

`pip install --user pandas matplotlib tabulate` failed with:

```text
error: externally-managed-environment
```

### Correct fix

Use a project-local virtual environment:

```bash
sudo apt update
sudo apt install -y python3-full python3-venv python3-pip

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install pandas matplotlib tabulate

which python
which pip
python --version
pip --version
python -c "import pandas, matplotlib, tabulate; print('Python deps OK')"
```

Expected Node1 Python path:

```text
/home/rmk/dev/10.SoC/1.memory-bandwidth-lab/.venv/bin/python
```

Expected Node2 Python path:

```text
/home/srrmk/dev/ai-system/10.SoC/1.memory-bandwidth-lab/.venv/bin/python
```

Do **not** use `--break-system-packages` for this lab.

---

## 5. STREAM source file

Create `src/stream.c`:

```c
/*
 * Minimal STREAM-like memory bandwidth benchmark.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <sys/time.h>
#include <omp.h>

#ifndef STREAM_ARRAY_SIZE
#define STREAM_ARRAY_SIZE 100000000
#endif

#ifndef NTIMES
#define NTIMES 20
#endif

static double *a;
static double *b;
static double *c;

static double mysecond(void)
{
    struct timeval tp;
    gettimeofday(&tp, NULL);
    return (double) tp.tv_sec + (double) tp.tv_usec * 1.0e-6;
}

static void checkSTREAMresults(double scalar)
{
    double aj, bj, cj;
    double asum = 0.0, bsum = 0.0, csum = 0.0;
    double epsilon = 1.e-8;
    ssize_t j;

    aj = 1.0;
    bj = 2.0;
    cj = 0.0;

    aj = 2.0 * aj;

    for (int k = 0; k < NTIMES; k++) {
        cj = aj;
        bj = scalar * cj;
        cj = aj + bj;
        aj = bj + scalar * cj;
    }

    aj = aj * (double) STREAM_ARRAY_SIZE;
    bj = bj * (double) STREAM_ARRAY_SIZE;
    cj = cj * (double) STREAM_ARRAY_SIZE;

    #pragma omp parallel for reduction(+:asum,bsum,csum)
    for (j = 0; j < STREAM_ARRAY_SIZE; j++) {
        asum += a[j];
        bsum += b[j];
        csum += c[j];
    }

    double aerr = fabs((aj - asum) / asum);
    double berr = fabs((bj - bsum) / bsum);
    double cerr = fabs((cj - csum) / csum);

    if (aerr > epsilon || berr > epsilon || cerr > epsilon) {
        printf("Validation failed: aerr=%e berr=%e cerr=%e\n", aerr, berr, cerr);
    } else {
        printf("Solution validates.\n");
    }
}

int main(void)
{
    int k;
    ssize_t j;
    double scalar = 3.0;
    double times[4][NTIMES];

    size_t bytes_per_array = STREAM_ARRAY_SIZE * sizeof(double);
    size_t total_bytes = 3 * bytes_per_array;

    printf("STREAM-like Memory Bandwidth Benchmark\n");
    printf("Array size          = %zu elements\n", (size_t)STREAM_ARRAY_SIZE);
    printf("Array element       = double, %zu bytes\n", sizeof(double));
    printf("Bytes per array     = %.2f MiB\n", bytes_per_array / 1024.0 / 1024.0);
    printf("Total memory        = %.2f MiB\n", total_bytes / 1024.0 / 1024.0);
    printf("NTIMES              = %d\n", NTIMES);
    printf("OpenMP max threads  = %d\n", omp_get_max_threads());

    if (posix_memalign((void**)&a, 64, bytes_per_array) != 0 ||
        posix_memalign((void**)&b, 64, bytes_per_array) != 0 ||
        posix_memalign((void**)&c, 64, bytes_per_array) != 0) {
        fprintf(stderr, "Allocation failed. Try smaller STREAM_ARRAY_SIZE.\n");
        return 1;
    }

    #pragma omp parallel for
    for (j = 0; j < STREAM_ARRAY_SIZE; j++) {
        a[j] = 1.0;
        b[j] = 2.0;
        c[j] = 0.0;
    }

    #pragma omp parallel for
    for (j = 0; j < STREAM_ARRAY_SIZE; j++) {
        a[j] = 2.0 * a[j];
    }

    for (k = 0; k < NTIMES; k++) {
        times[0][k] = mysecond();
        #pragma omp parallel for
        for (j = 0; j < STREAM_ARRAY_SIZE; j++)
            c[j] = a[j];
        times[0][k] = mysecond() - times[0][k];

        times[1][k] = mysecond();
        #pragma omp parallel for
        for (j = 0; j < STREAM_ARRAY_SIZE; j++)
            b[j] = scalar * c[j];
        times[1][k] = mysecond() - times[1][k];

        times[2][k] = mysecond();
        #pragma omp parallel for
        for (j = 0; j < STREAM_ARRAY_SIZE; j++)
            c[j] = a[j] + b[j];
        times[2][k] = mysecond() - times[2][k];

        times[3][k] = mysecond();
        #pragma omp parallel for
        for (j = 0; j < STREAM_ARRAY_SIZE; j++)
            a[j] = b[j] + scalar * c[j];
        times[3][k] = mysecond() - times[3][k];
    }

    const char *label[4] = {"Copy", "Scale", "Add", "Triad"};
    double bytes[4] = {
        2.0 * sizeof(double) * STREAM_ARRAY_SIZE,
        2.0 * sizeof(double) * STREAM_ARRAY_SIZE,
        3.0 * sizeof(double) * STREAM_ARRAY_SIZE,
        3.0 * sizeof(double) * STREAM_ARRAY_SIZE
    };

    printf("\nFunction    Best Rate MB/s     Avg time     Min time     Max time\n");

    for (int i = 0; i < 4; i++) {
        double avg = 0.0;
        double min = 1.0e99;
        double max = 0.0;

        for (k = 1; k < NTIMES; k++) {
            avg += times[i][k];
            if (times[i][k] < min) min = times[i][k];
            if (times[i][k] > max) max = times[i][k];
        }

        avg /= (double)(NTIMES - 1);
        printf("%-10s %15.2f %12.6f %12.6f %12.6f\n",
               label[i],
               1.0e-6 * bytes[i] / min,
               avg,
               min,
               max);
    }

    checkSTREAMresults(scalar);

    free(a);
    free(b);
    free(c);

    return 0;
}
```

---

## 6. Makefile

Create `Makefile`:

```make
CC ?= gcc
BUILD_DIR := build
SRC := src/stream.c
BIN := $(BUILD_DIR)/stream

STREAM_ARRAY_SIZE ?= 100000000
NTIMES ?= 20
CFLAGS_BASE := -O3 -fopenmp -DSTREAM_ARRAY_SIZE=$(STREAM_ARRAY_SIZE) -DNTIMES=$(NTIMES)

ARCH := $(shell uname -m)

ifeq ($(ARCH),x86_64)
    CFLAGS_ARCH ?= -march=native
else
    CFLAGS_ARCH ?= -mcpu=native
endif

.PHONY: all clean info

all: $(BIN)

$(BIN): $(SRC)
	mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS_BASE) $(CFLAGS_ARCH) $(SRC) -o $(BIN) -lm

info:
	@echo "ARCH=$(ARCH)"
	@echo "CC=$(CC)"
	@echo "STREAM_ARRAY_SIZE=$(STREAM_ARRAY_SIZE)"
	@echo "NTIMES=$(NTIMES)"
	@echo "CFLAGS=$(CFLAGS_BASE) $(CFLAGS_ARCH)"

clean:
	rm -rf $(BUILD_DIR)
```

For Jetson, the Node2 build script overrides `CFLAGS_ARCH` with:

```text
-mcpu=cortex-a78
```

---

## 7. Node1 dependency script

Create `scripts/00_install_deps.sh`:

```bash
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
  build-essential gcc g++ make git hwloc numactl sysstat stress-ng bc time

echo "[INFO] Installing linux-tools when available..."

if echo "$KERNEL" | grep -q "tegra"; then
    echo "[WARN] Detected NVIDIA Tegra kernel: $KERNEL"
    echo "[WARN] Skipping linux-tools-$KERNEL. Use STREAM-only mode on Jetson unless perf is built manually."
else
    sudo apt install -y linux-tools-common linux-tools-generic "linux-tools-$KERNEL" || {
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
echo "[INFO] Activate it using: source .venv/bin/activate"

echo "[INFO] Checking perf..."
if command -v perf >/dev/null 2>&1; then
    perf --version || true
else
    echo "[WARN] perf not found in PATH."
fi

echo "[INFO] Done."
```

```bash
chmod +x scripts/00_install_deps.sh
```

---

## 8. Node2 Jetson dependency script

Create `scripts/00_install_deps_node2.sh`:

```bash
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
  build-essential gcc g++ make git hwloc numactl sysstat stress-ng bc time

echo "[INFO] Installing generic linux-tools only when this is not a Tegra kernel..."

if echo "$KERNEL" | grep -q "tegra"; then
    echo "[WARN] Detected NVIDIA Tegra kernel: $KERNEL"
    echo "[WARN] Skipping linux-tools-$(uname -r), because Ubuntu apt usually does not provide linux-tools-$KERNEL."
    echo "[WARN] STREAM benchmark will still run. perf collection will be skipped unless perf is installed manually."
else
    sudo apt install -y linux-tools-common linux-tools-generic "linux-tools-$KERNEL" || {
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
echo "[INFO] Activate it using: source .venv/bin/activate"

echo "[INFO] Checking perf..."
if command -v perf >/dev/null 2>&1; then
    perf --version || true
else
    echo "[WARN] perf not found in PATH."
    echo "[WARN] On Jetson this is expected unless perf is built from matching kernel sources."
fi

echo "[INFO] Done."
```

```bash
chmod +x scripts/00_install_deps_node2.sh
```

---

## 9. Config files

### Node1

Create `configs/node1_x86_64.env`:

```bash
NODE_NAME="node1_x86_64_rtx_workstation"
STREAM_ARRAY_SIZE=100000000
NTIMES=20
THREAD_LIST="1 2 4 8 16 24 32"
RESULT_DIR="results/node1"
```

For a larger Node1 run:

```bash
STREAM_ARRAY_SIZE=200000000
```

Approximate memory usage:

```text
100,000,000 doubles × 8 bytes × 3 arrays ≈ 2.24 GiB
200,000,000 doubles × 8 bytes × 3 arrays ≈ 4.47 GiB
```

### Node2 short run

Create `configs/node2_jetson.env`:

```bash
NODE_NAME="node2_jetson_orin"
STREAM_ARRAY_SIZE=25000000
NTIMES=20
THREAD_LIST="1 2 4 6"
RESULT_DIR="results/node2"
```

Approximate memory usage:

```text
25,000,000 doubles × 8 bytes × 3 arrays ≈ 572 MiB
```

### Node2 long run

Create `configs/node2_jetson_long.env`:

```bash
NODE_NAME="node2_jetson_orin_long"
STREAM_ARRAY_SIZE=50000000
NTIMES=100
THREAD_LIST="1 2 3 4 5 6"
RESULT_DIR="results/node2_long"
```

Approximate memory usage:

```text
50,000,000 doubles × 8 bytes × 3 arrays ≈ 1.12 GiB
```

---

## 10. System info script

Create `scripts/01_collect_system_info.sh`:

```bash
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
```

```bash
chmod +x scripts/01_collect_system_info.sh
```

---

## 11. Build scripts

### Generic build script

Create `scripts/02_build_stream.sh`:

```bash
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
```

```bash
chmod +x scripts/02_build_stream.sh
```

### Node2 build script

Create `scripts/02_build_stream_node2.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

CONFIG_FILE="${1:-configs/node2_jetson.env}"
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
```

```bash
chmod +x scripts/02_build_stream_node2.sh
```

If `-mcpu=cortex-a78` fails:

```bash
make STREAM_ARRAY_SIZE="$STREAM_ARRAY_SIZE" NTIMES="$NTIMES" CFLAGS_ARCH=""
```

---

## 12. Run scripts with perf fallback

### Generic run script

Create `scripts/03_run_stream_perf.sh`:

```bash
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
          perf stat -x, -e "$EVENTS_COMMON" \
            -o "${OUT_PREFIX}_perf.csv" \
            taskset -c "${CPU_MASK_START}-${CPU_MASK_END}" "$BIN" \
          > "${OUT_PREFIX}_stdout.txt" \
          2> "${OUT_PREFIX}_stderr.txt" || {
              echo "[WARN] perf run failed for $t threads. Retrying STREAM-only."
              /usr/bin/time -v taskset -c "${CPU_MASK_START}-${CPU_MASK_END}" "$BIN" \
                > "${OUT_PREFIX}_stdout.txt" \
                2> "${OUT_PREFIX}_stderr.txt"
          }
    else
        /usr/bin/time -v taskset -c "${CPU_MASK_START}-${CPU_MASK_END}" "$BIN" \
          > "${OUT_PREFIX}_stdout.txt" \
          2> "${OUT_PREFIX}_stderr.txt"

        cat > "${OUT_PREFIX}_perf.csv" << PERF_UNAVAILABLE
# perf unavailable on this node/kernel
# node=$NODE_NAME
# threads=$t
# kernel=$(uname -r)
PERF_UNAVAILABLE
    fi

    echo "[INFO] Completed thread count $t"
done

echo "[INFO] All runs complete. Results in $RESULT_DIR/raw"
```

```bash
chmod +x scripts/03_run_stream_perf.sh
```

### Node2 run script

Create `scripts/03_run_stream_perf_node2.sh` with the same contents as above, except the default config should be:

```bash
CONFIG_FILE="${1:-configs/node2_jetson.env}"
```

```bash
cp scripts/03_run_stream_perf.sh scripts/03_run_stream_perf_node2.sh
sed -i 's|CONFIG_FILE="${1:-configs/node1_x86_64.env}"|CONFIG_FILE="${1:-configs/node2_jetson.env}"|' scripts/03_run_stream_perf_node2.sh
chmod +x scripts/03_run_stream_perf_node2.sh
```

---

## 13. Parser script

Create `scripts/04_parse_results.py`:

```python
#!/usr/bin/env python3

import argparse
import re
from pathlib import Path
import pandas as pd

STREAM_RE = re.compile(
    r'^(Copy|Scale|Add|Triad)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)'
)

def parse_stream_stdout(path: Path):
    rows = []
    thread_match = re.search(r'stream_threads_(\d+)_stdout', path.name)
    threads = int(thread_match.group(1)) if thread_match else None

    with path.open() as f:
        for line in f:
            m = STREAM_RE.match(line.strip())
            if m:
                rows.append({
                    "threads": threads,
                    "kernel": m.group(1),
                    "best_rate_MBps": float(m.group(2)),
                    "avg_time_s": float(m.group(3)),
                    "min_time_s": float(m.group(4)),
                    "max_time_s": float(m.group(5)),
                })
    return rows

def parse_perf_csv(path: Path):
    thread_match = re.search(r'stream_threads_(\d+)_perf', path.name)
    threads = int(thread_match.group(1)) if thread_match else None

    rows = []
    with path.open(errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split(",")
            if len(parts) < 3:
                continue

            value = parts[0].strip()
            unit = parts[1].strip() if len(parts) > 1 else ""
            event = parts[2].strip() if len(parts) > 2 else ""

            if not event:
                continue

            value = value.replace("<not counted>", "").replace("<not supported>", "").strip()
            value = value.replace(",", "")

            try:
                numeric = float(value)
            except ValueError:
                continue

            rows.append({
                "threads": threads,
                "event": event,
                "value": numeric,
                "unit": unit,
            })

    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-dir", required=True)
    ap.add_argument("--node-name", required=True)
    args = ap.parse_args()

    result_dir = Path(args.result_dir)
    raw_dir = result_dir / "raw"

    stream_rows = []
    perf_rows = []

    for path in sorted(raw_dir.glob("stream_threads_*_stdout.txt")):
        stream_rows.extend(parse_stream_stdout(path))

    for path in sorted(raw_dir.glob("stream_threads_*_perf.csv")):
        perf_rows.extend(parse_perf_csv(path))

    stream_df = pd.DataFrame(stream_rows)
    perf_df = pd.DataFrame(perf_rows)

    if stream_df.empty:
        print("[WARN] No STREAM rows parsed.")
    else:
        stream_df.insert(0, "node", args.node_name)
        stream_df.to_csv(result_dir / "stream_summary.csv", index=False)
        print(stream_df)

    if perf_df.empty:
        print("[WARN] No perf rows parsed.")
    else:
        perf_df.insert(0, "node", args.node_name)
        perf_df.to_csv(result_dir / "perf_summary_long.csv", index=False)

        pivot = perf_df.pivot_table(
            index=["node", "threads"],
            columns="event",
            values="value",
            aggfunc="first"
        ).reset_index()

        pivot.to_csv(result_dir / "perf_summary_wide.csv", index=False)
        print(pivot)

    print(f"[INFO] Wrote summaries to {result_dir}")

if __name__ == "__main__":
    main()
```

```bash
chmod +x scripts/04_parse_results.py
```

Important fix:

```python
"best_rate_MBps": float(m.group(2)),
```

This avoids a bad CSV column named `.`.

---

## 14. Compare script

Create `scripts/05_compare_nodes.py`:

```python
#!/usr/bin/env python3

from pathlib import Path
import pandas as pd
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node1", default="results/node1/stream_summary.csv")
    ap.add_argument("--node2", default="results/node2/stream_summary.csv")
    ap.add_argument("--out", default="results/comparison_report.md")
    args = ap.parse_args()

    df1 = pd.read_csv(args.node1)
    df2 = pd.read_csv(args.node2)
    df = pd.concat([df1, df2], ignore_index=True)

    triad = df[df["kernel"] == "Triad"].copy()
    best = triad.sort_values(["node", "best_rate_MBps"], ascending=[True, False]).groupby("node").head(1)

    pivot = df.pivot_table(
        index=["node", "threads"],
        columns="kernel",
        values="best_rate_MBps",
        aggfunc="first"
    ).reset_index()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w") as f:
        f.write("# STREAM + perf Memory Bandwidth Comparison Report\n\n")
        f.write("## Best Triad Result Per Node\n\n")
        f.write(best.to_markdown(index=False))
        f.write("\n\n")
        f.write("## Bandwidth by Thread Count\n\n")
        f.write(pivot.to_markdown(index=False))
        f.write("\n\n")
        f.write("## Interpretation Checklist\n\n")
        f.write("- Check where Triad bandwidth saturates as threads increase.\n")
        f.write("- Check whether Copy/Scale/Add/Triad follow expected scaling.\n")
        f.write("- Compare Node1 x86 memory subsystem against Node2 Jetson LPDDR subsystem.\n")
        f.write("- Look for drops at higher thread counts, indicating memory-controller saturation, scheduling noise, power policy, or thermal throttling.\n")
        f.write("- For Jetson, correlate results with tegrastats logs and nvpmodel/jetson_clocks state.\n")

    print(f"[INFO] Wrote {out}")

if __name__ == "__main__":
    main()
```

```bash
chmod +x scripts/05_compare_nodes.py
```

---

## 15. Run-all scripts

### Node1

Create `scripts/06_run_all.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

CONFIG_FILE="${1:-configs/node1_x86_64.env}"
source "$CONFIG_FILE"

echo "[INFO] Running full lab for $NODE_NAME"

./scripts/01_collect_system_info.sh "$CONFIG_FILE"
./scripts/02_build_stream.sh "$CONFIG_FILE"
./scripts/03_run_stream_perf.sh "$CONFIG_FILE"

. .venv/bin/activate

python scripts/04_parse_results.py \
    --result-dir "$RESULT_DIR" \
    --node-name "$NODE_NAME"

echo "[INFO] Full lab complete for $NODE_NAME"
```

```bash
chmod +x scripts/06_run_all.sh
```

### Node2

Create `scripts/06_run_all_node2.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

CONFIG_FILE="${1:-configs/node2_jetson.env}"
source "$CONFIG_FILE"

echo "[INFO] Running full lab for $NODE_NAME"

./scripts/01_collect_system_info.sh "$CONFIG_FILE"
./scripts/02_build_stream_node2.sh "$CONFIG_FILE"
./scripts/03_run_stream_perf_node2.sh "$CONFIG_FILE"

. .venv/bin/activate

python scripts/04_parse_results.py \
    --result-dir "$RESULT_DIR" \
    --node-name "$NODE_NAME"

echo "[INFO] Full lab complete for $NODE_NAME"
```

```bash
chmod +x scripts/06_run_all_node2.sh
```

Important Node2 fix:

```bash
CONFIG_FILE="${1:-configs/node2_jetson.env}"
```

Do not let Node2 scripts default to Node1 config.

---

## 16. Node1 run steps

```bash
cd ~/dev/10.SoC/1.memory-bandwidth-lab

./scripts/00_install_deps.sh
source .venv/bin/activate

sudo sysctl kernel.perf_event_paranoid=0
sudo sysctl kernel.kptr_restrict=0

./scripts/06_run_all.sh configs/node1_x86_64.env
```

Check outputs:

```bash
ls -lh results/node1
ls -lh results/node1/raw
cat results/node1/stream_summary.csv
head -40 results/node1/perf_summary_wide.csv 2>/dev/null || true
```

Expected outputs:

```text
results/node1/system_info.txt
results/node1/stream_summary.csv
results/node1/perf_summary_long.csv       # if perf available
results/node1/perf_summary_wide.csv       # if perf available
results/node1/raw/stream_threads_*_stdout.txt
results/node1/raw/stream_threads_*_stderr.txt
results/node1/raw/stream_threads_*_perf.csv
```

---

## 17. Node2 Jetson run steps

```bash
cd ~/dev/ai-system/10.SoC/1.memory-bandwidth-lab

./scripts/00_install_deps_node2.sh
source .venv/bin/activate

sudo sysctl kernel.perf_event_paranoid=0
sudo sysctl kernel.kptr_restrict=0
```

Set Jetson power mode:

```bash
sudo nvpmodel -q --verbose
sudo nvpmodel -m 1 || sudo nvpmodel -m 0 || true
sudo jetson_clocks || true
sudo nvpmodel -q
```

From your logs:

```text
mode 1 = NV Power Mode: 25W
mode 0 = NV Power Mode: 15W
```

Prefer **25W mode** for benchmarking.

Start `tegrastats` in a second terminal:

```bash
cd ~/dev/ai-system/10.SoC/1.memory-bandwidth-lab
mkdir -p results/node2
tegrastats --interval 1000 | tee results/node2/tegrastats_stream.log
```

Run benchmark in the main terminal:

```bash
cd ~/dev/ai-system/10.SoC/1.memory-bandwidth-lab
source .venv/bin/activate

./scripts/06_run_all_node2.sh configs/node2_jetson.env
```

After the benchmark completes, stop `tegrastats` with `Ctrl+C`.

Check outputs:

```bash
ls -lh results/node2
ls -lh results/node2/raw
cat results/node2/stream_summary.csv
cat results/node2/raw/stream_threads_1_stdout.txt
cat results/node2/raw/stream_threads_2_stdout.txt
cat results/node2/raw/stream_threads_4_stdout.txt
cat results/node2/raw/stream_threads_6_stdout.txt
```

---

## 18. Node2 perf issue and correct handling

On Node2, this failed:

```bash
sudo apt install linux-tools-$(uname -r)
```

because the running kernel was:

```text
5.15.148-tegra
```

Unavailable packages included:

```text
linux-tools-5.15.148-tegra
linux-cloud-tools-5.15.148-tegra
linux-tools-tegra
linux-cloud-tools-tegra
```

Installing generic tools created `/usr/bin/perf` and `/usr/lib/linux-tools/5.15.0-179-generic/perf`, but that `perf` still refused to run because it did not match the running Tegra kernel.

Wrong workaround attempted:

```bash
sudo ln -sf /usr/lib/linux-tools/5.15.0-179-generic/perf /usr/local/bin/perf
```

Correct cleanup:

```bash
sudo rm -f /usr/local/bin/perf
hash -r
which perf || true
perf --version || true
```

Expected warning on Jetson:

```text
WARNING: perf not found for kernel 5.15.148
```

Correct engineering decision:

```text
Use STREAM-only + tegrastats mode on Node2.
Do not block the benchmark on perf.
Build perf later from matching Jetson kernel sources only if full PMU profiling is required.
```

---

## 19. Known fixes applied

### Fix 1: Python externally managed environment

Problem:

```text
error: externally-managed-environment
```

Fix:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pandas matplotlib tabulate
```

### Fix 2: Jetson linux-tools unavailable

Problem:

```text
E: Unable to locate package linux-tools-5.15.148-tegra
```

Fix:

```text
Skip kernel-specific linux-tools on Tegra.
Use STREAM-only + tegrastats.
```

### Fix 3: Bad perf symlink

Problem:

```bash
sudo ln -sf /usr/lib/linux-tools/5.15.0-179-generic/perf /usr/local/bin/perf
```

Fix:

```bash
sudo rm -f /usr/local/bin/perf
hash -r
```

### Fix 4: Shell typo

Problem:

```bash
vim scripts/03_run_stream_perf.sh ;;;
```

Fix:

```bash
vim scripts/03_run_stream_perf.sh
```

### Fix 5: Wrong absolute path

Problem:

```bash
/scripts/06_run_all.sh configs/node2_jetson.env
```

Fix:

```bash
./scripts/06_run_all_node2.sh configs/node2_jetson.env
```

### Fix 6: Node2 script defaulted to Node1 config

Problem observed:

```text
[INFO] Running full lab for node1_x86_64_rtx_workstation
```

while the system was actually:

```text
aarch64 Jetson 5.15.148-tegra
```

Fix:

```bash
CONFIG_FILE="${1:-configs/node2_jetson.env}"
```

in all Node2-specific scripts.

### Fix 7: tegrastats log deleted before real run

Problem:

```bash
rm results/node2/tegrastats_stream.log
```

Fix:

```text
Start tegrastats immediately before the benchmark.
Stop it only after benchmark completion.
Keep the log for reporting.
```

### Fix 8: Parser generated `.` column

Problem:

```text
node,threads,kernel,.,avg_time_s,min_time_s,max_time_s
```

Fix:

```python
"best_rate_MBps": float(m.group(2)),
```

---

## 20. Current valid Node2 result

The valid Node2 short run used:

```text
NODE_NAME=node2_jetson_orin
STREAM_ARRAY_SIZE=25000000
NTIMES=20
THREAD_LIST=1 2 4 6
RESULT_DIR=results/node2
```

Raw STREAM results:

| Threads | Copy MB/s | Scale MB/s | Add MB/s | Triad MB/s |
|---:|---:|---:|---:|---:|
| 1 | 13,554.28 | 13,553.40 | 11,484.11 | 11,481.75 |
| 2 | 18,983.26 | 18,973.60 | 17,672.01 | 17,677.72 |
| 4 | 36,859.23 | 36,839.00 | 33,854.15 | 33,846.87 |
| 6 | 27,689.29 | 27,785.59 | 25,515.64 | 25,530.92 |

Approximate GB/s:

| Threads | Copy GB/s | Triad GB/s |
|---:|---:|---:|
| 1 | 13.55 | 11.48 |
| 2 | 18.98 | 17.68 |
| 4 | 36.86 | 33.85 |
| 6 | 27.69 | 25.53 |

Main conclusion:

```text
Best Node2 point = 4 OpenMP threads
Best Triad       = ~33.85 GB/s
6-thread Triad   = ~25.53 GB/s
6-thread drop    = about 24.6% below the 4-thread result
```

---

## 21. Node2 interpretation

Node2 hardware observed:

```text
6 × Cortex-A78AE CPU cores
2 clusters
3 cores per cluster
L1d: 384 KiB total
L1i: 384 KiB total
L2: 1.5 MiB total
L3: 4 MiB total
single NUMA node
LPDDR memory subsystem
```

Interpretation:

```text
4 CPU threads saturate the best sustainable CPU-visible memory bandwidth.
6 CPU threads add contention and reduce bandwidth.
```

Likely causes:

```text
memory controller saturation
cluster/interconnect contention
shared cache pressure
OpenMP/thread placement effects
power/frequency policy effects
```

Practical Node2 AI camera tuning recommendation:

```text
Use 4 CPU threads for memory-heavy preprocessing.
Reserve 1–2 CPU cores for RTSP ingest, GStreamer, telemetry, scheduler, and GPU/NPU orchestration.
Avoid unnecessary CPU-side frame copies.
Move resize/color conversion/normalization to GPU/NVMM where possible.
```

---

## 22. Recommended long Node2 run

Use the long config to better correlate with `tegrastats`:

```bash
cat > configs/node2_jetson_long.env <<'CFG'
NODE_NAME="node2_jetson_orin_long"
STREAM_ARRAY_SIZE=50000000
NTIMES=100
THREAD_LIST="1 2 3 4 5 6"
RESULT_DIR="results/node2_long"
CFG
```

Terminal 2:

```bash
cd ~/dev/ai-system/10.SoC/1.memory-bandwidth-lab
mkdir -p results/node2_long
tegrastats --interval 500 | tee results/node2_long/tegrastats_stream.log
```

Terminal 1:

```bash
cd ~/dev/ai-system/10.SoC/1.memory-bandwidth-lab
source .venv/bin/activate

sudo nvpmodel -m 1 || true
sudo jetson_clocks || true

./scripts/06_run_all_node2.sh configs/node2_jetson_long.env
```

---

## 23. Copy Node2 results to Node1

From Node1:

```bash
cd ~/dev/10.SoC/1.memory-bandwidth-lab

scp -r <jetson-user>@<node2-ip>:~/dev/ai-system/10.SoC/1.memory-bandwidth-lab/results/node2 results/
scp -r <jetson-user>@<node2-ip>:~/dev/ai-system/10.SoC/1.memory-bandwidth-lab/results/node2_long results/ 2>/dev/null || true
```

Compare:

```bash
source .venv/bin/activate
python scripts/05_compare_nodes.py
cat results/comparison_report.md
```

---

## 24. Clean rerun commands

### Node1

```bash
cd ~/dev/10.SoC/1.memory-bandwidth-lab
source .venv/bin/activate
rm -rf results/node1/raw results/node1/*.csv
./scripts/06_run_all.sh configs/node1_x86_64.env
```

### Node2

```bash
cd ~/dev/ai-system/10.SoC/1.memory-bandwidth-lab
source .venv/bin/activate
rm -rf results/node2/raw results/node2/*.csv
mkdir -p results/node2
sudo nvpmodel -m 1 || true
sudo jetson_clocks || true
./scripts/06_run_all_node2.sh configs/node2_jetson.env
```

---

## 25. Troubleshooting

### Allocation failed

Reduce array size.

Node1:

```bash
make clean
make STREAM_ARRAY_SIZE=100000000 NTIMES=20
```

Node2:

```bash
make clean
make STREAM_ARRAY_SIZE=25000000 NTIMES=20 CFLAGS_ARCH="-mcpu=cortex-a78"
```

### perf permission denied

```bash
sudo sysctl kernel.perf_event_paranoid=0
sudo sysctl kernel.kptr_restrict=0
```

### perf unavailable on Jetson

Expected on `5.15.148-tegra` unless manually built.

Use:

```text
STREAM-only + tegrastats
```

### Wrong node name

```bash
cat configs/node2_jetson.env
grep CONFIG_FILE scripts/06_run_all_node2.sh
```

Correct values:

```bash
NODE_NAME="node2_jetson_orin"
CONFIG_FILE="${1:-configs/node2_jetson.env}"
```

### No tegrastats log

Run it manually in another terminal:

```bash
tegrastats --interval 1000 | tee results/node2/tegrastats_stream.log
```

---

## 26. Reporting text

Use this in your report:

```text
Node2 Jetson Orin STREAM memory bandwidth characterization was completed in STREAM-only mode because Linux perf was unavailable for the NVIDIA 5.15.148-tegra kernel. The platform used 6 Cortex-A78AE cores, 7.4 GiB memory, and Jetson nvpmodel 25W mode. With 25M double elements and 20 iterations, the benchmark showed best sustained CPU-visible bandwidth at 4 OpenMP threads: Copy ≈ 36.86 GB/s and Triad ≈ 33.85 GB/s. Scaling improved from 1 to 4 threads but dropped at 6 threads, indicating that full CPU-core utilization is not optimal for this memory-streaming workload. The first tuning recommendation is to use 4 CPU threads for memory-heavy preprocessing and reserve remaining CPU capacity for ingest, scheduling, telemetry, or GPU/NPU orchestration.
```

---

## 27. CV bullet

```text
Built a cross-platform STREAM memory bandwidth characterization lab across x86_64 workstation and Jetson Orin ARM edge node using OpenMP, taskset CPU affinity, Linux perf where available, Jetson tegrastats telemetry, and Python-based reporting. Characterized sustained CPU-visible memory bandwidth, thread scaling, saturation point, and platform-policy effects. On Jetson Orin, identified 4 CPU threads as the optimal point for memory-streaming workloads, with Triad bandwidth around 33.85 GB/s and a 24.6% drop at 6 threads, guiding CPU-thread allocation for AI camera preprocessing and edge inference pipelines.
```

---

## 28. Next labs

```text
Lab 2: pointer-chasing memory latency benchmark
Lab 3: memcpy/tensor-copy benchmark
Lab 4: Jetson CPU↔GPU memory-copy benchmark
Lab 5: camera pipeline zero-copy benchmark using GStreamer/NVMM
Lab 6: RAG/vector-search memory footprint benchmark
Lab 7: trace-driven replay and what-if memory model
```

