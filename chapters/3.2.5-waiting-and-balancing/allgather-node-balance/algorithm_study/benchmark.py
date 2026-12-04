import os
import sys
import csv
import json
import random
import socket
import statistics
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / "out"
SPLITS = [(24, 8), (17, 15), (16, 16)]
ALGORITHMS = {
    "system_default": None,
    "tuned_fixed": 0,
    "bruck": 2,
    "ring": 3,
    "neighbor": 4,
    "sparbit": 6,
}

def worker():
    import numpy as np
    from mpi4py import MPI

    a, b, host_a, host_b = (
        int(sys.argv[2]), int(sys.argv[3]),
        sys.argv[4], sys.argv[5]
    )
    comm = MPI.COMM_WORLD
    rank, p = comm.Get_rank(), comm.Get_size()
    assert p == 32

    # Verify node placement and non-overlapping CPU bindings.
    info = comm.allgather((
        socket.gethostname().split(".")[0],
        sorted(os.sched_getaffinity(0))
    ))
    expected = [host_a] * a + [host_b] * b
    if [v[0] for v in info] != expected:
        raise RuntimeError("Incorrect rank placement: " + str(info))

    for i in range(p):
        for j in range(i):
            if info[i][0] == info[j][0]:
                if set(info[i][1]) & set(info[j][1]):
                    raise RuntimeError("Overlapping CPU bindings")

    # Same data volume and MPI.DOUBLE as the N-body simulation.
    n = 5000
    counts = [3 * (n // p + (r < n % p)) for r in range(p)]
    displs = [sum(counts[:r]) for r in range(p)]

    send = np.full(counts[rank], rank, dtype=np.float64)
    recv = np.empty(3 * n, dtype=np.float64)

    def exchange():
        comm.Allgatherv(
            [send, MPI.DOUBLE],
            [recv, counts, displs, MPI.DOUBLE]
        )

    exchange()
    for r in range(p):
        if not np.all(recv[displs[r]:displs[r] + counts[r]] == r):
            raise RuntimeError("Allgatherv correctness check failed")

    for _ in range(20):
        exchange()

    comm.Barrier()
    samples = []
    for _ in range(200):
        t0 = MPI.Wtime()
        exchange()
        samples.append((MPI.Wtime() - t0) * 1e6)

    gathered = comm.gather(samples, root=0)
    if rank == 0:
        slowest = np.max(np.array(gathered), axis=0)
        print("RESULT " + json.dumps({
            "median_us": float(np.median(slowest)),
            "p25_us": float(np.percentile(slowest, 25)),
            "p75_us": float(np.percentile(slowest, 75))
        }), flush=True)


def driver():
    job = os.environ.get("LSB_JOBID", "manual")
    tokens = os.environ["LSB_MCPU_HOSTS"].split()
    hosts = [
        (tokens[i], int(tokens[i+1]))
        for i in range(0, len(tokens), 2)
    ]
    if len(hosts) != 2 or any(slots < 24 for _, slots in hosts):
        raise RuntimeError("Expected exactly two 24-slot nodes: " + str(hosts))

    host_a, host_b = hosts[0][0], hosts[1][0]
    print("Allocated nodes:", hosts, flush=True)

    rankfiles = {}
    for a, b in SPLITS:
        path = OUT / f"rankfile_{job}_{a}_{b}.txt"
        lines = [
            f"rank {i}={host_a} slot={i}" for i in range(a)
        ] + [
            f"rank {a+i}={host_b} slot={i}" for i in range(b)
        ]
        path.write_text("\n".join(lines) + "\n")
        rankfiles[(a, b)] = path

    raw = OUT / f"raw_{job}.csv"
    errors = OUT / f"errors_{job}.txt"
    fields = [
        "job", "host_a", "host_b", "split", "algorithm",
        "rep", "median_us", "p25_us", "p75_us"
    ]
    results = []
    failures = 0

    with raw.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for rep in range(1, 4):
            cases = [
                (split, algorithm)
                for split in SPLITS
                for algorithm in ALGORITHMS
            ]
            random.Random(2026 + rep).shuffle(cases)

            for (a, b), algorithm in cases:
                mca = []
                if algorithm != "system_default":
                    mca = [
                        "--mca", "coll", "tuned,basic,libnbc,self",
                        "--mca", "coll_tuned_priority", "100",
                    ]
                    if ALGORITHMS[algorithm] != 0:
                        mca += [
                            "--mca", "coll_tuned_use_dynamic_rules", "1",
                            "--mca", "coll_tuned_allgatherv_algorithm",
                            str(ALGORITHMS[algorithm])
                        ]

                cmd = [
                    "mpirun", "-np", "32",
                    "--rankfile", str(rankfiles[(a, b)])
                ] + mca + [
                    sys.executable, str(Path(__file__).resolve()),
                    "--worker", str(a), str(b), host_a, host_b
                ]

                try:
                    run = subprocess.run(
                        cmd, capture_output=True, text=True, timeout=180
                    )
                    matches = [
                        line[7:] for line in run.stdout.splitlines()
                        if line.startswith("RESULT ")
                    ]
                    if run.returncode != 0 or len(matches) != 1:
                        raise RuntimeError(
                            f"Exit {run.returncode}\n"
                            + run.stdout[-2000:] + "\n" + run.stderr[-3000:]
                        )

                    row = {
                        "job": job, "host_a": host_a, "host_b": host_b,
                        "split": f"{a}+{b}", "algorithm": algorithm,
                        "rep": rep, **json.loads(matches[0])
                    }
                    writer.writerow(row)
                    f.flush()
                    results.append(row)
                    print(
                        f"COMPLETE {row['split']:>5} "
                        f"{algorithm:>14} rep={rep}: "
                        f"{row['median_us']:.2f} us",
                        flush=True
                    )
                except Exception as exc:
                    failures += 1
                    with errors.open("a") as ef:
                        ef.write(
                            f"\nFAILED {a}+{b} {algorithm} "
                            f"rep={rep}\n{exc}\n"
                        )
                    print(f"FAILED {a}+{b} {algorithm} rep={rep}", flush=True)

    summary = OUT / f"summary_{job}.csv"
    with summary.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "algorithm", "reps", "median_us"])
        for a, b in SPLITS:
            split = f"{a}+{b}"
            for algorithm in ALGORITHMS:
                values = [
                    r["median_us"] for r in results
                    if r["split"] == split and r["algorithm"] == algorithm
                ]
                if values:
                    writer.writerow([
                        split, algorithm, len(values),
                        round(statistics.median(values), 3)
                    ])

    print(f"\nFINISHED: {len(results)}/54 successful cases", flush=True)
    print("Summary:", summary, flush=True)
    if failures:
        print("WARNING: Check", errors, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker()
    else:
        driver()
