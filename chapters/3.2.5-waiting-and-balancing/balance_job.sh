#!/bin/bash
# =============================================================================
#  balance_job.sh: does speed-weighted load balancing pay? (Hierarchical_Ring_results, point 10)
#  Submit from the project root with:   bsub < chapters/3.2.5-waiting-and-balancing/balance_job.sh
#
#  Nodes differ in speed (turbo on some, not on others) and single cores can be
#  slow for a while, so the three settings are compared on the SAME two nodes,
#  in one job: v1's code path (HierarchicalImplementation.py --hier none) with
#      --balance off      the even split, as v1
#      --balance static   speeds measured once (steps 11-20), stars re-split once
#      --balance dynamic  re-measured every 10 steps, re-split when > 2 % faster
#  at N = 19 200 (STEPS_BIG steps) and N = 9 600 (STEPS_SMALL steps), each with
#  a per-step trace. Results rows go to results.csv as balance_<mode>_n<N>_p48_<jobid>.
#  The summary at the end compares the steady state (steps after SKIP).
#  Submit it 2-3 times: whether it pays depends on the node pair you get.
#
#  Choose what runs with environment variables (LSF passes them to the job):
#      MODES   settings to compare (default "off static dynamic"). static and
#              dynamic measure each rank's speed as the MEDIAN over the window's
#              steps (ignores bursts of single slow steps). Suffixes, combinable:
#                _total  speed from window totals (the first version), e.g. dynamic_total
#                _minS   --balance-min-seconds S (a time-based window: at N = 9 600 a
#                        step has ~0.22 s of force time, so S = 4 gives ~20-step windows)
#      SIZES   N values, each as N:STEPS (default "19200:STEPS_BIG 9600:STEPS_SMALL")
#  Examples: median vs totals, and the churn test at N = 9 600:
#      MODES="off dynamic_total dynamic" bsub < chapters/3.2.5-waiting-and-balancing/balance_job.sh
#      MODES="off dynamic dynamic_min4" SIZES="9600:1200" bsub < chapters/3.2.5-waiting-and-balancing/balance_job.sh
#
#  Every mpirun line is ONE line: bsub < script mangles lines ending in "\".
# =============================================================================
#BSUB -J balance
#BSUB -q hpcintro
#BSUB -n 48
#BSUB -R "span[ptile=24]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 0:45
#BSUB -o balance_%J.out
#BSUB -e balance_%J.err

module load pandas/2.3.0-python-3.12.11 matplotlib/3.10.3-numpy-2.3.1-python-3.12.11 mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1

STEPS_BIG=${STEPS_BIG:-200}
STEPS_SMALL=${STEPS_SMALL:-600}
SKIP=${SKIP:-30}
MODES=${MODES:-off static dynamic}
SIZES=${SIZES:-19200:$STEPS_BIG 9600:$STEPS_SMALL}
OUT=balance_${LSB_JOBID:-local}
mkdir -p "$OUT"
echo "=== balance: 48 ranks on ${LSB_MCPU_HOSTS}"
echo "=== modes: $MODES; sizes (N:steps): $SIZES"

for spec in $SIZES; do
    N=${spec%%:*}; STEPS=${spec##*:}
    DATA=gaia_subsets/gaia_clusters_C1_n${N}.csv
    [ -f "$DATA" ] || { echo "Missing $DATA (chapters/2.4-clusters/MakeClusters.py --clusters 1 --n $N)"; continue; }
    for mode in $MODES; do
        case $mode in
            off) BAL="--balance off" ;;
            static|static_*|dynamic|dynamic_*)
                BAL="--balance ${mode%%_*}"
                [[ $mode == *_total* ]] && BAL="$BAL --balance-measure total"
                [[ $mode =~ _min([0-9.]+) ]] && BAL="$BAL --balance-min-seconds ${BASH_REMATCH[1]}" ;;
            *) echo "Unknown mode $mode (off, static, dynamic, + _total and/or _minS)"; continue ;;
        esac
        NAME=balance_${mode}_n${N}_p48_${LSB_JOBID:-local}
        echo; echo "=== N = $N, $BAL"
        mpirun -np 48 python3 HierarchicalImplementation.py --hier none $BAL --data $DATA --steps $STEPS --time-limit 900 --tile-rows 0 --merge-radius 0.001 --run-name $NAME --trace $OUT/trace_${mode}_n${N}.npz | grep -E "MPI:|ms/step|load balancing|Saved the"
    done
done

echo; echo "=== steady state (steps after $SKIP), from the traces"
python3 - "$OUT" "$SKIP" "$MODES" "$SIZES" <<'EOF'
import sys
from pathlib import Path
import numpy as np
out, skip = Path(sys.argv[1]), int(sys.argv[2])
modes = sys.argv[3].split()
sizes = [int(s.split(":")[0]) for s in sys.argv[4].split()]
# Medians as well as means: single slow steps (up to 2 s) distort the mean.
print(f"{'N':>6} {'balance':>18} {'mean':>8} {'median':>8} {'vs off':>7} {'forces min/mean/max (ms)':>26} {'stars min-max':>14}  hosts")
for n in sizes:
    base = None
    for mode in modes:
        f = out / f"trace_{mode}_n{n}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        c = [str(x) for x in d["columns"]]
        t = d["times"][:, skip:, :] * 1e3
        steps = t[:, :, c.index("wall")].max(axis=0)
        step, med = steps.mean(), np.median(steps)
        F = t[:, :, c.index("forces")].mean(axis=1)
        stars = d["times"][:, -1, c.index("stars")]
        base = med if mode == "off" else base
        rel = f"{100 * (med / base - 1):+6.1f}%" if base else ""      # median vs median
        hosts = ";".join(dict.fromkeys(str(h) for h in d["hosts"]))
        print(f"{n:6d} {mode:>18} {step:8.1f} {med:8.1f} {rel:>7} {F.min():8.1f} {F.mean():8.1f} {F.max():8.1f} "
              f"{int(stars.min()):6d}-{int(stars.max()):<6d}  {hosts}")
EOF

for f in "$OUT"/trace_*.npz; do echo; echo "=== $f"; python3 analyse_trace.py "$f" --skip "$SKIP" --plot "${f%.npz}.png" | sed -n '1,12p'; done
echo; echo "Done: $OUT/"
