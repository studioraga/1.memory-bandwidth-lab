#!/usr/bin/env python3

import argparse
import csv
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
