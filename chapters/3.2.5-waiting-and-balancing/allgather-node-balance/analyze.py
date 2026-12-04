"""Summarise the 9 Allgatherv MPI placement settings and plot communication vs balance.

Usage from repo root: python3 chapters/3.2.5-waiting-and-balancing/allgather-node-balance/analyze.py
Does not modify the existing group results.csv or communication pages.
"""
from __future__ import annotations

import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
PLOTS = HERE / "plots"
PATTERN = re.compile(r"^allgather_balance_(?P<job>[^_]+)_N(?P<n>\d+)_A(?P<a>\d+)_B(?P<b>\d+)_r(?P<repeat>\d+)$")
METRICS = ("comm_us", "comm_max_us", "step_us", "forces_us")


def load_app_runs():
    rows = []
    for path in sorted(OUT.glob("simulation_*.csv")):
        with path.open(newline="") as fh:
            for run in csv.DictReader(fh):
                matched = PATTERN.match(run.get("run_name", ""))
                if not matched:
                    continue
                if run.get("stop_reason") != "finished":
                    print(f"SKIP unfinished {run.get('run_name')}: {run.get('stop_reason')}")
                    continue
                d = {k: int(v) if k != "job" else v for k, v in matched.groupdict().items()}
                steps = int(float(run["iterations"]))
                if not steps or d["a"] + d["b"] != 32 or int(float(run["n_ranks"])) != 32:
                    continue
                rows.append({**d, "steps": steps,
                             "comm_us": float(run["communication_time_mean_s"]) * 1e6 / steps,
                             "comm_max_us": float(run["communication_time_s"]) * 1e6 / steps,
                             "forces_us": float(run["forces_time_mean_s"]) * 1e6 / steps,
                             "step_us": float(run["simulation_time_s"]) * 1e6 / steps})
    return rows


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["job"], row["n"], row["a"], row["b"])].append(row)
    summary = []
    for (job, n, a, b), runs in sorted(grouped.items()):
        x = {"job": job, "N": n, "P": 32, "A": a, "B": b,
             "split": f"{a}+{b}", "reps": len(runs), "steps": runs[0]["steps"]}
        for metric in METRICS:
            values = [r[metric] for r in runs]
            x[metric] = round(statistics.median(values), 3)
            x[metric + "_min"] = round(min(values), 3)
            x[metric + "_max"] = round(max(values), 3)
        summary.append(x)
    return sorted(summary, key=lambda r: (r["job"], r["N"], -r["A"]))


def load_micro():
    rows = []
    for path in sorted(OUT.glob("micro_*_N*_A*_B*.csv")):
        match = re.match(r"micro_(?P<job>[^_]+)_N(?P<N>\d+)_A(?P<A>\d+)_B(?P<B>\d+)", path.stem)
        if match is None:
            continue
        with path.open(newline="") as fh:
            value = next(csv.DictReader(fh), None)
        if value:
            rows.append({**{k: int(v) if k != "job" else v for k, v in match.groupdict().items()},
                         "median_us": float(value["median_us"]),
                         "p25_us": float(value["p25_us"]), "p75_us": float(value["p75_us"]),
                         "samples": int(value["samples"])})
    return sorted(rows, key=lambda r: (r["job"], r["N"], -r["A"]))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def make_plots(summary, micro):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable: summary CSVs still saved")
        return
    PLOTS.mkdir(exist_ok=True)
    jobs = sorted({row["job"] for row in summary})
    for job in jobs:
        ns = sorted({r["N"] for r in summary if r["job"] == job})
        for n in ns:
            sub = sorted([r for r in summary if r["job"] == job and r["N"] == n], key=lambda r: -r["A"])
            x = list(range(len(sub)))
            fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
            for ax, metric, ylabel in [
                    (axes[0], "comm_us", "Allgatherv (µs/step; mean rank)"),
                    (axes[1], "step_us", "Full timestep (µs; slowest rank)")]:
                y = [r[metric] for r in sub]
                yerr = [[v - r[metric + "_min"] for v, r in zip(y, sub)],
                        [r[metric + "_max"] - v for v, r in zip(y, sub)]]
                ax.errorbar(x, y, yerr=yerr, marker="o", capsize=4)
                ax.set_ylabel(ylabel)
                ax.grid(alpha=.22)
            axes[-1].set_xticks(x)
            axes[-1].set_xticklabels([r["split"] for r in sub])
            axes[-1].set_xlabel("MPI rank distribution: node A + node B (same 32 ranks)")
            fig.suptitle(f"N={n}, 32 ranks across two HPC nodes · job {job}\n"
                         "Points = median of runs; whiskers = min–max across repeats")
            fig.tight_layout()
            path = PLOTS / f"node_balance_job{job}_N{n}.png"
            fig.savefig(path, dpi=160)
            plt.close(fig)
            print(f"Saved {path}")

            ms = [r for r in micro if r["job"] == job and r["N"] == n]
            if ms:
                ms.sort(key=lambda r: -r["A"])
                fig, ax = plt.subplots(figsize=(10, 3.5))
                mids = [r["median_us"] for r in ms]
                err = [[r["median_us"] - r["p25_us"] for r in ms],
                       [r["p75_us"] - r["median_us"] for r in ms]]
                ax.errorbar(range(len(ms)), mids, yerr=err, marker="o", capsize=4)
                ax.set_xticks(range(len(ms)))
                ax.set_xticklabels([f"{r['A']}+{r['B']}" for r in ms])
                ax.set_xlabel("Node A + node B")
                ax.set_ylabel("Allgatherv (µs/call; slowest rank)")
                ax.set_title(f"Standalone Allgatherv, N={n}, job {job}; whiskers = IQR")
                ax.grid(alpha=.22)
                fig.tight_layout()
                path = PLOTS / f"micro_job{job}_N{n}.png"
                fig.savefig(path, dpi=160)
                plt.close(fig)
                print(f"Saved {path}")


def main():
    runs = load_app_runs()
    if not runs:
        raise SystemExit("No completed runs found in chapters/3.2.5-waiting-and-balancing/allgather-node-balance/out/simulation_*.csv")
    summary = summarize(runs)
    micro = load_micro()
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "micro_summary.csv", micro)
    print("\nAPPLICATION: median µs/step, 4 repeats expected (actual counts below)")
    print(f"{'job':>10} {'N':>5} {'split':>7} {'reps':>5} {'comm mean':>11} {'comm max':>10} {'step':>12} {'force mean':>11}")
    for r in summary:
        print(f"{r['job']:>10} {r['N']:>5} {r['split']:>7} {r['reps']:>5} "
              f"{r['comm_us']:>11.2f} {r['comm_max_us']:>10.2f} {r['step_us']:>12.2f} "
              f"{r['forces_us']:>11.2f}")
    print("\nRELATIVE TO 16+16 (>1 means the given split is slower)")
    for job, n in sorted({(r["job"], r["N"]) for r in summary}):
        subgroup = [r for r in summary if r["job"] == job and r["N"] == n]
        baseline = next((r for r in subgroup if r["A"] == 16), None)
        if baseline:
            for row in subgroup:
                if baseline["comm_us"] and baseline["step_us"]:
                    print(f"job={job} N={n} split={row['split']:>5}: "
                          f"comm {row['comm_us']/baseline['comm_us']:.2f}x, "
                          f"step {row['step_us']/baseline['step_us']:.2f}x")
    if micro:
        print("\nSTANDALONE Allgatherv: median µs/call (slowest rank; IQR in micro_summary.csv)")
        for row in micro:
            print(f"job={row['job']} N={row['N']} {row['A']}+{row['B']}: "
                  f"{row['median_us']:.2f} µs, p25–p75 {row['p25_us']:.2f}–{row['p75_us']:.2f}")
    make_plots(summary, micro)


if __name__ == "__main__":
    main()
