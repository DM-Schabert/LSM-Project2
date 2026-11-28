"""Plot the completed application-level algorithm comparison. Usage: plot.py JOBID"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLITS = ("24+8", "16+16")
METHODS = ("system_default", "tuned_auto", "tuned_ring")


def main() -> None:
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        raise SystemExit("Usage: python3 plot.py <JOBID>")
    job = sys.argv[1]
    path = HERE / "out" / f"application_summary_{job}.csv"
    with path.open(newline="") as fh:
        data = {(r["split"], r["method"]): r for r in csv.DictReader(fh)}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    variables = [
        ("comm_mean_us", "Application Allgatherv, mean rank (µs/step)"),
        ("step_ms", "Full timestep (ms)"),
        ("force_max_ms", "Force calculation, slowest rank (ms/step)"),
    ]
    x = list(range(len(SPLITS)))
    for ax, (field, ylabel) in zip(axes, variables):
        for method in METHODS:
            y = [float(data[(split, method)][field]) for split in SPLITS]
            lo = [max(0, v - float(data[(split, method)][field+"_min"]))
                  for split, v in zip(SPLITS, y)]
            hi = [max(0, float(data[(split, method)][field+"_max"]) - v)
                  for split, v in zip(SPLITS, y)]
            ax.errorbar(x, y, yerr=[lo, hi], marker="o", capsize=4,
                        linewidth=2, label=method)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.set_xticks(x)
        ax.set_xticklabels(SPLITS)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("MPI rank distribution: node A + node B (same 32 ranks)")
    fig.suptitle(f"Full N-body application · MPI Allgatherv algorithms · N=5000 · job {job}")
    fig.tight_layout()
    folder = HERE / "plots"
    folder.mkdir(exist_ok=True)
    out = folder / f"application_algorithms_{job}.png"
    fig.savefig(out, dpi=160)
    print("Saved", out)


if __name__ == "__main__":
    main()
