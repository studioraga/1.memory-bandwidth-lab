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
    best = triad.sort_values(["node", "best_rate_MBps"], ascending=[True, False]) \
                .groupby("node") \
                .head(1)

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
        f.write("- Look for performance drops at higher thread counts, which may indicate memory-controller saturation, scheduling noise, CPU migration, or thermal throttling.\n")
        f.write("- For Jetson, correlate results with tegrastats logs and nvpmodel/jetson_clocks state.\n")

    print(f"[INFO] Wrote {out}")

if __name__ == "__main__":
    main()
