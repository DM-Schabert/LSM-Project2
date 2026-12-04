"""Allgatherv MPI placement sweep: 32 ranks on the same two 24-core nodes.

Compare 24+8, 23+9, ..., 16+16 using EXPLICIT Open MPI 5 rankfiles.
Only runs the existing ParallelImplementation and allgather_rows; never edits them.
Run from the repository root inside jobs/compare_placements.lsf.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REFERENCE_CODE = HERE / "reference_code"
RANKS = 32
NODE_SLOTS = 24
PLACEMENTS = [(a, RANKS - a) for a in range(24, 15, -1)]  # 24+8 ... 16+16
CONFIGS = {f"{a}+{b}": (a, b) for a, b in PLACEMENTS}


def allocated_hosts() -> tuple[str, str]:
    """Use ONLY the actual LSF allocation; do not silently select arbitrary nodes."""
    raw = os.getenv("LSB_MCPU_HOSTS", "").split()
    if len(raw) != 4:
        raise RuntimeError(f"Expected two host/count pairs in LSB_MCPU_HOSTS; got {raw!r}")
    try:
        alloc = [(raw[i], int(raw[i + 1])) for i in (0, 2)]
    except ValueError as exc:
        raise RuntimeError(f"Bad LSB_MCPU_HOSTS={raw!r}") from exc
    if len({h.split('.')[0] for h, _ in alloc}) != 2 or any(n != NODE_SLOTS for _, n in alloc):
        raise RuntimeError(f"Expected 24+24 slots on two distinct nodes; got {alloc!r}")
    if os.getenv("LSB_DJOB_NUMPROC", "48") != "48":
        raise RuntimeError("Expected a 48-slot allocation")
    return alloc[0][0], alloc[1][0]


def make_rankfile(path: Path, a: int, b: int, host_a: str, host_b: str) -> str:
    """Rank r is on A if r<a, otherwise B; unique logical core per rank."""
    assert a + b == RANKS and 0 <= a <= NODE_SLOTS and 0 <= b <= NODE_SLOTS
    lines = [f"rank {r}={host_a} slot={r}" for r in range(a)]
    lines.extend(f"rank {a + r}={host_b} slot={r}" for r in range(b))
    text = "\n".join(lines) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text


def mpi_command(rankfile: Path, script: Path, *args: object, report_bindings=False) -> list[str]:
    # The rankfile controls *both* node placement and CPU binding; do not use --map-by node/slot.
    command = ["mpirun", "--map-by", f"rankfile:file={rankfile}", "-np", str(RANKS)]
    if report_bindings:
        command.insert(1, "--report-bindings")
    return command + ["python3", str(script), *(str(x) for x in args)]


def execute(command: list[str], log_path: Path, *, dry_run=False) -> str:
    print("$ " + shlex.join(command), flush=True)
    if dry_run:
        return ""
    result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f"Exit {result.returncode} for {shlex.join(command)}. "
                           f"See {log_path}:\n{result.stdout[-1800:]}")
    return result.stdout


def verify_probe(payload: dict, host_a: str, host_b: str, a: int, b: int) -> None:
    names = {host_a.split('.')[0]: a, host_b.split('.')[0]: b}
    actual = {host.split('.')[0]: int(count) for host, count in payload['hosts'].items()}
    if payload['ranks'] != RANKS or actual != names:
        raise RuntimeError(f"Wrong placement: expected {names}, received {actual}")
    ranks = payload['rank_map']
    if len(ranks) != RANKS or sorted(int(r['rank']) for r in ranks) != list(range(RANKS)):
        raise RuntimeError("Probe omitted or duplicated ranks")
    # Verify not merely 24+8 counts but that the same logical ranks are mapped as requested.
    for r in ranks:
        expected = host_a.split('.')[0] if r['rank'] < a else host_b.split('.')[0]
        if r['host'].split('.')[0] != expected:
            raise RuntimeError(f"Rank {r['rank']} unexpectedly on {r['host']} (expected {expected})")
    # If CPU affinity is available, check that each rank has a disjoint binding.
    seen: dict[str, set[int]] = {}
    for r in ranks:
        affinity = set(r.get('affinity', []))
        if not affinity:
            raise RuntimeError(f"Empty CPU affinity for rank {r['rank']}; cannot verify binding")
        key = r['host'].split('.')[0]
        overlap = seen.setdefault(key, set()).intersection(affinity)
        if overlap:
            raise RuntimeError(f"Overlapping CPU bindings on {key}: {sorted(overlap)}")
        seen[key].update(affinity)


def one_result(path: Path, name: str, steps: int, n: int) -> dict:
    if not path.exists():
        raise RuntimeError(f"Simulation did not write results: {path}")
    with path.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("run_name") == name]
    if len(rows) != 1:
        raise RuntimeError(f"Expected exactly one row for {name}, got {len(rows)}")
    row = rows[0]
    if (int(float(row["iterations"])) != steps or row.get("stop_reason") != "finished"
            or row.get("decomposition") != "allgather_block"
            or int(float(row["n_ranks"])) != RANKS
            or int(float(row["n_stars_start"])) != n
            or int(float(row["kernel_tile_rows"])) != 0):
        raise RuntimeError(f"Unexpected/incomplete simulation {name}: "
                           f"{row.get('stop_reason')}, {row.get('iterations')} steps, "
                           f"{row.get('decomposition')}, tile={row.get('kernel_tile_rows')}")
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeats", type=int, default=4, help="Application repeats per placement and N")
    ap.add_argument("--n", nargs="+", type=int, default=[5000, 1000], choices=[1000, 5000],
                    help="Subset sizes to run (default: 5000 1000)")
    ap.add_argument("--samples", type=int, default=200, help="Standalone collective samples per placement")
    ap.add_argument("--no-micro", action="store_true", help="Skip the optional standalone benchmark")
    ap.add_argument("--probe-only", action="store_true", help="Check every placement then exit")
    ap.add_argument("--dry-run", action="store_true", help="Show commands; no MPI or simulator runs")
    args = ap.parse_args()
    if args.repeats < 1 or args.samples < 1:
        ap.error("--repeats and --samples must be >=1")
    if not (REFERENCE_CODE / "ParallelImplementation.py").is_file() or not (REFERENCE_CODE / "SerialImplementation.py").is_file():
        raise RuntimeError(f"Missing source snapshot in {REFERENCE_CODE}")
    os.chdir(ROOT)
    job = os.getenv("LSB_JOBID", "manual")
    logdir = HERE / "logs" / str(job)
    outdir = HERE / "out"
    rankdir = outdir / f"rankfiles_{job}"
    result_csv = outdir / f"simulation_{job}.csv"
    if args.dry_run and not os.getenv('LSB_JOBID'):
        hosts = ("DRYRUN_NODE_A", "DRYRUN_NODE_B")
        print("DRY RUN ONLY: placeholder nodes; real rankfiles use names from LSF", flush=True)
    else:
        hosts = allocated_hosts()
    print(f"Job={job} hosts={hosts}, allocation={os.getenv('LSB_MCPU_HOSTS', '(dry run)')}", flush=True)

    files = {}
    for label, (a, b) in CONFIGS.items():
        rankfile = rankdir / f"rankfile_A{a}_B{b}.txt"
        files[label] = rankfile
        if not args.dry_run:
            make_rankfile(rankfile, a, b, *hosts)
        print(f"Placement {label}: {a} ranks on {hosts[0]}, {b} on {hosts[1]}", flush=True)

    observations = {}
    for label, (a, b) in CONFIGS.items():
        output = execute(mpi_command(files[label], HERE / "check_placement.py", report_bindings=True),
                         logdir / f"probe_A{a}_B{b}.log", dry_run=args.dry_run)
        if args.dry_run:
            continue
        payloads = [line.partition("PLACEMENT_JSON:")[2].strip()
                    for line in output.splitlines() if "PLACEMENT_JSON:" in line]
        if len(payloads) != 1:
            raise RuntimeError(f"Probe did not report one placement for {label}. Check {logdir}")
        payload = json.loads(payloads[0])
        verify_probe(payload, *hosts, a, b)
        observations[label] = payload
        print(f"VERIFIED {label}: {payload['hosts']} (32 ranks with nonoverlapping bindings)", flush=True)

    if args.dry_run:
        print("Would next run all 9 placements for each N, alternating order across repetitions.")
        for n in args.n:
            print(f"N={n}, steps={100 if n == 5000 else 300}; repetitions={args.repeats}")
            if not args.no_micro:
                print(f"  microbenchmark {len(CONFIGS)} x {args.samples} samples")
            print(f"  application runs: {len(CONFIGS)} x {args.repeats}")
        print("DRY RUN ONLY; no MPI launched or files written")
        return

    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"placement_{job}.json").write_text(json.dumps({
        "hosts": hosts, "job": job, "allocation": os.getenv("LSB_MCPU_HOSTS", ""),
        "mapping": "Open MPI 5 rankfile, rank r -> node A if r<a else B",
        "placements": observations,
        "settings": {"n": args.n, "repeats": args.repeats, "samples": args.samples,
                     "micro": not args.no_micro},
    }, indent=2))
    if args.probe_only:
        print("PLACEMENT PROBES PASSED. No timings collected.")
        return

    for n in args.n:
        steps = 100 if n == 5000 else 300
        data = Path(f"gaia_subsets/gaia_nearest_{n}.csv")
        if not data.exists():
            raise RuntimeError(f"Missing {data}; expected existing group dataset")
        if not args.no_micro:
            # Standalone benchmark uses the actual team's allgather_rows function.
            for label, (a, b) in CONFIGS.items():
                micro_csv = outdir / f"micro_{job}_N{n}_A{a}_B{b}.csv"
                execute(mpi_command(files[label], HERE / "microbenchmark.py", "--n", n,
                                    "--label", label, "--samples", args.samples,
                                    "--output", micro_csv),
                        logdir / f"micro_N{n}_A{a}_B{b}.log")
        for repeat in range(1, args.repeats + 1):
            # Forward/reverse order reduces systematic run-order bias.
            labels = list(CONFIGS) if repeat % 2 else list(reversed(CONFIGS))
            for label in labels:
                a, b = CONFIGS[label]
                name = f"allgather_balance_{job}_N{n}_A{a}_B{b}_r{repeat}"
                cmd = mpi_command(files[label], REFERENCE_CODE / "ParallelImplementation.py",
                                  "--data", data, "--steps", steps, "--decomposition", "allgather",
                                  "--tile-rows", 0, "--merge-radius", 0,
                                  "--dt", 0.01, "--softening", 0.01, "--time-limit", 180,
                                  "--run-name", name, "--results", result_csv)
                execute(cmd, logdir / f"N{n}_A{a}_B{b}_r{repeat}.log")
                row = one_result(result_csv, name, steps, n)
                print(f"COMPLETE N={n} {label} rep={repeat}: "
                      f"Allgatherv mean {float(row['communication_time_mean_s'])/steps*1e6:.1f} µs/step; "
                      f"step {float(row['simulation_time_s'])/steps*1e3:.2f} ms", flush=True)
    print(f"Results: {result_csv}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise
