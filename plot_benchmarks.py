#!/usr/bin/env python3
"""Phase 4 chart generator: runs the benchmark and saves runtime_comparison.png (+ CSV).
Requires: pip install matplotlib"""
import csv

import matplotlib
matplotlib.use("Agg")                      # works without a display; remove for interactive use
import matplotlib.pyplot as plt

from courier_capstone import benchmark, print_benchmark

SIZES = (10, 50, 150, 300)
STAGES = [("sort_ms", "Merge Sort"), ("knapsack_ms", "0/1 Knapsack (2D)"),
          ("knapsack_1d_ms", "0/1 Knapsack (1D)"), ("dijkstra_ms", "Dijkstra (k+1 runs)"),
          ("nn_tsp_ms", "Nearest-Neighbor"), ("two_opt_ms", "2-opt")]


def main() -> None:
    rows = benchmark(SIZES)
    print_benchmark(rows)
    with open("benchmark_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ns = [r["N"] for r in rows]
    for key, label in STAGES:
        ax1.plot(ns, [r[key] for r in rows], marker="o", label=label)
    ax1.set_xlabel("Number of parcels N"); ax1.set_ylabel("Runtime (ms)")
    ax1.set_title("Runtime per stage (linear)"); ax1.grid(alpha=.3); ax1.legend()
    for key, label in STAGES:
        ax2.plot(ns, [max(r[key], 1e-3) for r in rows], marker="o", label=label)
    ax2.set_yscale("log"); ax2.set_xlabel("Number of parcels N"); ax2.set_ylabel("Runtime (ms, log)")
    ax2.set_title("Runtime per stage (log scale)"); ax2.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig("runtime_comparison.png", dpi=150)
    print("Saved runtime_comparison.png and benchmark_results.csv")


if __name__ == "__main__":
    main()
