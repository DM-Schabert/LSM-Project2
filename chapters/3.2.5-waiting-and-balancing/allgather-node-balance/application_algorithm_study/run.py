"""Application-level control experiment for MPI_Allgatherv's tuned ring algorithm.

Uses the unchanged reference_code/ParallelImplementation.py, the existing rank
placement probe and the validated launch helpers from run_experiment.py.

Compares default MPI, tuned (auto algorithm), and tuned (forced ring) on the
same two allocated HPC nodes at 24+8 and 16+16, N=5000, P=32, 100 steps.
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BALANCE = HERE.parent
sys.path.insert(0, str(BALANCE))
import run_experiment as placement  # noqa: E402: reuse verified HPC launcher/probe

ROOT = BALANCE.parents[2]
OUT = HERE / "out"
LOGS = HERE / "logs"
SPLITS = [(24, 8), (16, 16)]
METHODS = ("system_default", "tuned_auto", "tuned_ring")
N = 5000
STEPS = 100
REPEATS = 4

# Applied to mpirun, before the Python executable. The tuned_auto condition
# isolates the consequence of selecting a different collective component.
TUNED_BASE = [
    "--mca", "coll", "tuned,basic,libnbc,self",
    "--mca", "coll_tuned_priority", "100",
]
TUNED_RING = TUNED_BASE + [
    "--mca", "coll_tuned_use_dynamic_rules", "1",
    "--mca", "coll_tuned_allgatherv_algorithm", "3",
]


def command(rankfile: Path, method: str, *app_args: object) -> list[str]:
    cmd = ["mpirun", "--map-by", f"rankfile:file={rankfile}", "-np", "32"]
    if method == "tuned_auto":
        cmd += TUNED_BASE
    elif method == "tuned_ring":
        cmd += TUNED_RING
    elif method != "system_default":
        raise ValueError(f"Unknown method: {method}")
    return cmd + ["python3", str(placement.REFERENCE_CODE / "ParallelImplementation.py"),
                  *(str(arg) for arg in app_args)]


def get_float(row: dict, key: str) -> float:
    if key not in row or not row[key]:
        raise ValueError(f"Missing {key!r} in simulation results")
    return float(row[key])


def summary_row(job: str, split: str, method: str, rows: list[dict]) -> dict:
    metric_fields = {
        "step_ms": lambda r: get_float(r, "simulation_time_s") / STEPS * 1e3,
        "comm_mean_us": lambda r: get_float(r, "communication_time_mean_s") / STEPS * 1e6,
        "comm_max_us": lambda r: get_float(r, "communication_time_s") / STEPS * 1e6,
        "force_mean_ms": lambda r: get_float(r, "forces_time_mean_s") / STEPS * 1e3,
        "force_max_ms": lambda r: get_float(r, "forces_time_s") / STEPS * 1e3,
        "sync_max_us": lambda r: get_float(r, "sync_time_s") / STEPS * 1e6,
        "force_imbalance": lambda r: get_float(r, "load_imbalance"),
    }
    result = {"job": job, "n": N, "steps": STEPS, "split": split,
              "method": method, "reps": len(rows)}
    for key, extract in metric_fields.items():
        vals = [extract(r) for r in rows]
        result[key] = statistics.median(vals)
        result[f"{key}_min"] = min(vals)
        result[f"{key}_max"] = max(vals)
    return result


def main() -> None:
    dry_run = "--dry-run" in sys.argv[1:]
    if len(sys.argv) > 1 and not dry_run:
        raise SystemExit("Supported option: --dry-run")
    job = os.getenv("LSB_JOBID", "dryrun")
    if dry_run and not os.getenv("LSB_JOBID"):
        hosts = ("DRYRUN_A", "DRYRUN_B")
    else:
        hosts = placement.allocated_hosts()
    print(f"JOB={job} HOSTS={hosts} N={N} STEPS={STEPS} P=32 REPEATS={REPEATS}", flush=True)
    print("METHODS:", METHODS, flush=True)

    if not (placement.REFERENCE_CODE / "ParallelImplementation.py").is_file():
        raise RuntimeError("Missing unchanged reference_code/ParallelImplementation.py")
    if not (placement.REFERENCE_CODE / "SerialImplementation.py").is_file():
        raise RuntimeError("Missing unchanged reference_code/SerialImplementation.py")
    if not dry_run and not (ROOT / f"gaia_subsets/gaia_nearest_{N}.csv").is_file():
        raise RuntimeError("Missing GAIA input: gaia_subsets/gaia_nearest_5000.csv")

    rankdir = OUT / f"rankfiles_{job}"
    logdir = LOGS / job
    rankfiles = {}
    for a, b in SPLITS:
        split = f"{a}+{b}"
        path = rankdir / f"A{a}_B{b}.txt"
        if not dry_run:
            placement.make_rankfile(path, a, b, *hosts)
        rankfiles[split] = path

    if not dry_run:
        LOGS.mkdir(parents=True, exist_ok=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"design_{job}.json").write_text(json.dumps({
            "job": job, "hosts": hosts, "lsb_mcpu_hosts": os.getenv("LSB_MCPU_HOSTS"),
            "n": N, "steps": STEPS, "repeats": REPEATS, "splits": SPLITS,
            "methods": {"system_default": [], "tuned_auto": TUNED_BASE,
                        "tuned_ring": TUNED_RING},
            "note": "All methods run unchanged N-body source, same 32 ranks and data"
        }, indent=2))
        for a, b in SPLITS:
            split = f"{a}+{b}"
            cmd = placement.mpi_command(rankfiles[split], BALANCE / "check_placement.py",
                                        report_bindings=True)
            result = placement.execute(cmd, logdir / f"probe_A{a}_B{b}.log")
            probes = [line.partition("PLACEMENT_JSON:")[2].strip()
                      for line in result.splitlines() if "PLACEMENT_JSON:" in line]
            if len(probes) != 1:
                raise RuntimeError(f"Expected exactly one placement probe: {split}")
            payload = json.loads(probes[0])
            placement.verify_probe(payload, *hosts, a, b)
            print(f"VERIFIED {split}: {payload['hosts']}", flush=True)

    result_csv = OUT / f"application_raw_{job}.csv"
    runs = {}
    cases = [(a, b, method) for a, b in SPLITS for method in METHODS]
    for rep in range(1, REPEATS + 1):
        ordered = cases if rep % 2 else list(reversed(cases))
        for a, b, method in ordered:
            split = f"{a}+{b}"
            run_name = f"app_algo_{job}_N{N}_A{a}_B{b}_{method}_r{rep}"
            cmd = command(
                rankfiles[split], method,
                "--data", f"gaia_subsets/gaia_nearest_{N}.csv",
                "--steps", STEPS,
                "--decomposition", "allgather",
                "--tile-rows", 0,
                "--merge-radius", 0,
                "--dt", 0.01,
                "--softening", 0.01,
                "--time-limit", 180,
                "--run-name", run_name,
                "--results", result_csv,
            )
            if dry_run:
                print(f"DRY RUN: {split:>5} {method:>14} rep={rep}: {' '.join(cmd)}")
                continue
            placement.execute(cmd, logdir / f"N{N}_A{a}_B{b}_{method}_r{rep}.log")
            row = placement.one_result(result_csv, run_name, STEPS, N)
            runs.setdefault((split, method), []).append(row)
            print(f"COMPLETE {split:>5} {method:>14} rep={rep}: "
                  f"comm_mean={get_float(row, 'communication_time_mean_s') / STEPS * 1e6:.1f} us, "
                  f"step={get_float(row, 'simulation_time_s') / STEPS * 1e3:.2f} ms",
                  flush=True)

    if dry_run:
        print(f"DRY RUN ONLY: {len(cases) * REPEATS} app runs; no files written")
        return

    summary = [summary_row(job, split, method, runs[(split, method)])
               for a, b in SPLITS for split in [f"{a}+{b}"] for method in METHODS]
    outfile = OUT / f"application_summary_{job}.csv"
    with outfile.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    print("\nAPPLICATION-LEVEL SUMMARY (median across 4 runs):", flush=True)
    print("  split          method     MPI mean µs   step ms   force max ms", flush=True)
    for row in summary:
        print(f"  {row['split']:>5} {row['method']:>16} "
              f"{row['comm_mean_us']:>12.2f} {row['step_ms']:>9.2f} "
              f"{row['force_max_ms']:>13.2f}", flush=True)
    for a, b in SPLITS:
        split = f"{a}+{b}"
        base = next(r for r in summary if r['split'] == split and r['method'] == "system_default")
        ring = next(r for r in summary if r['split'] == split and r['method'] == "tuned_ring")
        comm_improvement = 100 * (1 - ring['comm_mean_us'] / base['comm_mean_us'])
        step_improvement = 100 * (1 - ring['step_ms'] / base['step_ms'])
        print(f"RING vs DEFAULT {split}: comm mean {comm_improvement:+.2f}% improvement; "
              f"whole timestep {step_improvement:+.2f}% improvement", flush=True)
    print(f"FINISHED: {len(cases) * REPEATS}/{len(cases) * REPEATS} completed app runs", flush=True)
    print(f"Summary: {outfile}", flush=True)
    print(f"Raw application CSV: {result_csv}", flush=True)


if __name__ == "__main__":
    try:
        os.chdir(ROOT)
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise
