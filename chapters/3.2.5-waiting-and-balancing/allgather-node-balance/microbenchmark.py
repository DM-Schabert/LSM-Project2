"""Standalone timed calls to the team's EXISTING allgather_rows implementation.

Timer encloses Allgatherv only. Barrier and MAX over ranks are outside it.
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

# When launched as a script under chapters/3.2.5-waiting-and-balancing/allgather-node-balance/, make parent code importable.
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent / "reference_code"))

import numpy as np
from mpi4py import MPI
from ParallelImplementation import make_blocks, allgather_rows
from SerialImplementation import Perf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--label", required=True)
    args = ap.parse_args()
    comm = MPI.COMM_WORLD
    blocks = make_blocks(args.n, comm.size)
    i0, i1 = blocks.range_of(comm.rank)
    own = np.zeros((i1 - i0, 3), dtype=np.float64)
    own[:, 0] = np.arange(i0, i1)
    recv = np.empty((args.n, 3), dtype=np.float64)
    perf = Perf()

    for _ in range(args.warmup):
        allgather_rows(comm, own, recv, blocks, perf)
    if not np.array_equal(recv[:, 0], np.arange(args.n)):
        comm.Abort(2)

    measures = []
    for _ in range(args.samples):
        comm.Barrier()
        t0 = MPI.Wtime()
        allgather_rows(comm, own, recv, blocks, perf)
        us = (MPI.Wtime() - t0) * 1e6
        worst_us = comm.allreduce(us, op=MPI.MAX)
        if comm.rank == 0:
            measures.append(worst_us)

    if comm.rank == 0:
        values = sorted(measures)
        def percentile(p):
            at = p * (len(values) - 1)
            lo = int(at)
            frac = at - lo
            return values[lo] * (1 - frac) + values[min(lo + 1, len(values) - 1)] * frac
        row = dict(label=args.label, N=args.n, P=comm.size, samples=args.samples,
                   median_us=statistics.median(values), p25_us=percentile(.25),
                   p75_us=percentile(.75), min_us=min(values), max_us=max(values))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        print("MICRO_JSON:" + json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
