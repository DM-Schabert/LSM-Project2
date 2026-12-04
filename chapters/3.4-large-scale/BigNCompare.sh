#!/bin/bash
# =============================================================================
#  BigNCompare.sh: one large-N point. N = 100 000 on 2 nodes (48 ranks):
#  is the hierarchical ring (v3b) faster than one Allgatherv per step (v1)?
#  Submit from the project root with:   bsub < chapters/3.4-large-scale/BigNCompare.sh
#
#  Both variants run in ONE job, so they run on the same node pair. In
#  Hierarchical_Ring_results, different node pairs differed by 5-10 %, which
#  is more than the difference we are looking for. The runs alternate
#  (A B A B), so a core that slows down for a while makes two repeats of the
#  same variant disagree instead of looking like a difference between variants.
#  All runs use HierarchicalImplementation.py, so the only change is the exchange:
#      --hier none   v1's path: one Allgatherv of all N positions per step
#      --hier ring   v3b: ring over the 2 nodes (node Allgatherv + 1 network
#                    round, overlapped with the kernel)
#
#  Expected cost, scaled from N = 19 200 (~855 ms of kernel per step, ~9 M
#  pairs/s per rank): 100 000^2 / 48 pairs per rank -> ~23 s per step.
#  STEPS=20 -> ~8 min per run, ~35 min for four runs. --time-limit 900 per run
#  is a guard: if a run is slower than expected, it stops itself and still
#  writes its results row and trace before the job's walltime.
#
#  Environment variables (LSF passes them to the job):
#      VARIANTS  default "none ring none ring"; e.g. VARIANTS="none ring shm none"
#      STEPS     steps per run (default 20)
#      SKIP      first steps left out of the steady state (default 3)
#      N         stars (default 100000)
#  The data file gaia_subsets/gaia_clusters_C1_n<N>.csv is made in the job if
#  it is missing. It's better to make it on the login node first:
#      python3 chapters/2.4-clusters/MakeClusters.py --clusters 1 --n 100000
#  n-62-21-75 (the turbo node, results point 10) is kept out of the job.
#  Results rows go to results.csv as steps900_hier_hier-<variant>_n<N>_p48,
#  so  ./time.sh --summary 100000  lists them too. Traces: bigN_<jobid>/.
#
#  Every mpirun line is ONE line: bsub < script mangles lines ending in "\".
# =============================================================================
#BSUB -J bigN
#BSUB -q hpcintro
#BSUB -n 48
#BSUB -R "select[hname!='n-62-21-75'] span[ptile=24]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 1:10
#BSUB -o bigN_%J.out
#BSUB -e bigN_%J.err

module load pandas/2.3.0-python-3.12.11 matplotlib/3.10.3-numpy-2.3.1-python-3.12.11 mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1

N=${N:-100000}
STEPS=${STEPS:-20}
SKIP=${SKIP:-3}
VARIANTS=${VARIANTS:-none ring none ring}
LIMIT=900
DATA=gaia_subsets/gaia_clusters_C1_n${N}.csv
OUT=bigN_${LSB_JOBID:-local}
mkdir -p "$OUT"

if [ ! -f "$DATA" ]; then
    echo "=== making $DATA"
    python3 chapters/2.4-clusters/MakeClusters.py --clusters 1 --n "$N" || { echo "Could not make $DATA, nothing was run"; exit 1; }
fi
echo "=== N = $N, $STEPS steps per run (steady state from step $((SKIP + 1))), runs: $VARIANTS"
echo "=== 48 ranks on ${LSB_MCPU_HOSTS:-this machine}"

i=0
for v in $VARIANTS; do
    i=$((i + 1))
    NAME=steps${LIMIT}_hier_hier-${v}_n${N}_p48
    echo; echo "=== run $i: --hier $v ($(date +%H:%M:%S))"
    mpirun -np 48 python3 HierarchicalImplementation.py --hier "$v" --data "$DATA" --steps "$STEPS" --time-limit $LIMIT --tile-rows 0 --merge-radius 0.001 --run-name "$NAME" --trace "$OUT/trace_${i}_${v}.npz" 2>&1 | grep -E "MPI:|Variant|Stars:|merged|ms/step|memory|communication|Stopped|Saved the|Error|error:"
done

echo; echo "=== steady state (steps after $SKIP), from the traces"
python3 - "$OUT" "$SKIP" <<'EOF'
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

out, skip = Path(sys.argv[1]), int(sys.argv[2])
files = sorted(out.glob("trace_*.npz"), key=lambda f: int(f.stem.split("_")[1]))
if not files:
    sys.exit("No traces found")

print(f"{'run':>4} {'variant':>12} {'steps':>5} {'median s':>9} {'mean s':>8} {'min s':>7} "
      f"{'forces mean/max s':>18} {'comm ms':>8} {'comm %':>7} {'sync ms':>8} {'stars':>14}")
medians = defaultdict(list)
hosts_seen = set()
for f in files:
    d = np.load(f)
    c = [str(x) for x in d["columns"]]
    t = d["times"]                                   # (ranks, steps, columns), seconds
    steady = t[:, skip:, :]
    if steady.shape[1] == 0:
        print(f"{f.name}: only {t.shape[1]} steps, none after SKIP={skip}")
        continue
    step = steady[:, :, c.index("step")].max(axis=0)          # slowest rank per step, as results.csv
    forces = steady[:, :, c.index("forces")].mean(axis=1)     # per rank, s/step
    comm = steady[:, :, c.index("communication")].mean() * 1e3
    sync = steady[:, :, c.index("sync")].mean() * 1e3
    stars = t[:, :, c.index("stars")].sum(axis=0)
    variant = str(d["variant"])
    med = float(np.median(step))
    medians[variant].append(med)
    hosts_seen.add(";".join(dict.fromkeys(str(h) for h in d["hosts"])))
    print(f"{f.stem.split('_')[1]:>4} {variant:>12} {steady.shape[1]:5d} {med:9.2f} {step.mean():8.2f} "
          f"{step.min():7.2f} {forces.mean():8.2f} / {forces.max():7.2f} {comm:8.1f} "
          f"{100 * comm / 1e3 / med:6.2f}% {sync:8.1f} {round(stars[0]):>6}->{round(stars[-1]):<6}")

print("\nPer variant: median of the runs' median steps; spread = (max - min) / mean over its repeats")
base_name = next(iter(medians))
base = float(np.median(medians[base_name]))
for variant, runs in medians.items():
    m = float(np.median(runs))
    spread = f"{100 * (max(runs) - min(runs)) / np.mean(runs):.1f} %" if len(runs) > 1 else "one run"
    print(f"  {variant:>12}: {m:8.2f} s/step  ({len(runs)} run(s), spread {spread}, "
          f"{100 * (m / base - 1):+.1f} % vs {base_name})")
print(f"Hosts: {' | '.join(sorted(hosts_seen))}")
print("A difference between variants that is smaller than the spread between repeats of the same "
      "variant is noise.")
EOF

for f in "$OUT"/trace_*.npz; do echo; echo "=== $f"; python3 analyse_trace.py "$f" --skip "$SKIP" | sed -n '1,12p'; done
echo; echo "Done: $OUT/"
