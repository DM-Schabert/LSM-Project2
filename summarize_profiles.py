"""One table from the per-rank cProfile reports of a week 9 style run.

    python3 summarize_profiles.py PROFDIR [--ranks-per-node 24] [--top 15]

Reads either binary profiles PROFDIR/rank_N.prof (python3 -m cProfile -o, one
file per rank: what profile_job.sh writes) or the text reports
PROFDIR/.../rank.N/stdout of `mpirun --output dir=PROFDIR python3 -m cProfile`
(week 9, slide 14; on 2 nodes Open MPI 5 failed to create those files and
mixed every rank's report into stdout instead, PMIX_ERR_EXISTS). For every
rank this prints the profiled total, the time in the force kernel (cumtime of
block_accelerations / compute_accelerations, i.e. including the NumPy calls it
makes), and the time in MPI. Then the same per node, and the functions with the
most tottime summed over all ranks.

cProfile does not list mpi4py's MPI calls as functions of their own (they are
compiled Cython methods): their time is counted in the tottime of the Python
function that calls them. In ParallelImplementation.py each per-step MPI call
has a small function of its own, so their tottime is the MPI time:
    allgather_rows        the Allgatherv of positions (and velocities, at merges/output)
    close_pairs_anywhere  the merge-check Allreduce
    agree_on_stop         the stop-check Allreduce
For a blocking collective that is the transfer plus the waiting for the slowest rank.

Node = rank // --ranks-per-node, which matches LSF's span[ptile=24] with block
placement (check --report-bindings in the job's .err).
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("profdir", type=Path)
ap.add_argument("--ranks-per-node", type=int, default=24)
ap.add_argument("--top", type=int, default=15)
a = ap.parse_args()

ROW = re.compile(r"^\s*([\d/]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(.+?)\s*$")
TOTAL = re.compile(r"function calls.*in ([\d.]+) seconds")
MPI_WRAPPERS = {"(allgather_rows)": "Allgatherv", "(close_pairs_anywhere)": "merge_check",
                "(agree_on_stop)": "stop_check"}
KERNELS = ("(block_accelerations)", "(compute_accelerations)")


def parse(path: Path) -> Tuple[float, Dict[str, Tuple[int, float, float]]]:
    """Total seconds and {function: (ncalls, tottime, cumtime)} from one cProfile text report."""
    total, funcs = float("nan"), {}
    for line in path.read_text(errors="replace").splitlines():
        m = TOTAL.search(line)
        if m:
            total = float(m.group(1))
            continue
        m = ROW.match(line)
        if m:
            calls = int(m.group(1).split("/")[0])
            name = m.group(6)
            old = funcs.get(name, (0, 0.0, 0.0))
            funcs[name] = (old[0] + calls, old[1] + float(m.group(2)), max(old[2], float(m.group(4))))
    return total, funcs


def parse_prof(path: Path) -> Tuple[float, Dict[str, Tuple[int, float, float]]]:
    """The same from a binary profile (python3 -m cProfile -o FILE)."""
    import pstats
    st = pstats.Stats(str(path))
    funcs: Dict[str, Tuple[int, float, float]] = {}
    for (filename, line, func), (_, ncalls, tt, ct, _) in st.stats.items():
        name = f"{Path(filename).name}:{line}({func})" if filename != "~" else func
        funcs[name] = (ncalls, tt, ct)
    return st.total_tt, funcs


binary = sorted(a.profdir.rglob("rank_*.prof"), key=lambda p: int(p.stem.split("_")[1]))
text = sorted(a.profdir.rglob("rank.*/stdout"), key=lambda p: int(p.parent.name.split(".")[1]))
if binary:
    reports = [(int(p.stem.split("_")[1]), p, parse_prof) for p in binary]
elif text:
    reports = [(int(p.parent.name.split(".")[1]), p, parse) for p in text]
else:
    raise SystemExit(f"No rank_N.prof or rank.N/stdout files under {a.profdir}")

rows = []
summed: Dict[str, float] = defaultdict(float)
for rank, path, reader in reports:
    total, funcs = reader(path)
    kernel = sum(cum for name, (_, _, cum) in funcs.items() if name.endswith(KERNELS))
    mpi: Dict[str, float] = defaultdict(float)
    for name, (_, tot, _) in funcs.items():
        for suffix, label in MPI_WRAPPERS.items():
            if name.endswith(suffix):
                mpi[label] += tot
    for name, (_, tot, _) in funcs.items():
        summed[name] += tot
    rows.append((rank, rank // a.ranks_per_node, total, kernel, dict(mpi)))

calls = sorted({c for *_, mpi in rows for c in mpi}, key=lambda c: -sum(r[4].get(c, 0) for r in rows))
print(f"{len(rows)} rank reports under {a.profdir}. Seconds over the whole run "
      f"(cProfile adds some overhead to Python calls).")
print(f"{'rank':>4} {'node':>4} {'total':>8} {'kernel':>8} {'MPI':>7} " + " ".join(f"{c:>10}" for c in calls))
for rank, node, total, kernel, mpi in rows:
    print(f"{rank:4d} {node:4d} {total:8.2f} {kernel:8.2f} {sum(mpi.values()):7.2f} "
          + " ".join(f"{mpi.get(c, 0.0):10.3f}" for c in calls))

print("\nPer node (mean over its ranks, and min-max):")
for node in sorted({r[1] for r in rows}):
    mine = [r for r in rows if r[1] == node]
    k = [r[3] for r in mine]
    m = [sum(r[4].values()) for r in mine]
    print(f"  node {node}: {len(mine):2d} ranks  kernel {sum(k) / len(k):8.2f} s ({min(k):.2f}-{max(k):.2f})  "
          f"in MPI {sum(m) / len(m):7.2f} s ({min(m):.2f}-{max(m):.2f})")

print(f"\nTop {a.top} functions by tottime summed over all ranks (s):")
for name, tot in sorted(summed.items(), key=lambda kv: -kv[1])[:a.top]:
    print(f"  {tot:10.2f}  {name}")