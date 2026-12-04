#!/bin/bash
# =============================================================================
#  validate_hier.sh: check HierarchicalImplementation.py against v1 on REAL nodes
#  (the local tests use --fake-node-size). Submit with:   bsub < chapters/2.6-validation/hierarchical/validate_hier.sh
#
#  Runs v1 (ParallelImplementation.py) once as the reference, then every v3
#  variant with the same options, and compares the final states:
#      none, allgather  must be bit-identical to v1
#      ring, shm        must match within TOL (default 1e-9), same merges
#  Then --hier none and ring with load balancing forced to move stars every
#  20 steps (--balance): none must stay bit-identical, ring within TOL.
#  Before this job, the data file must exist. Make it with
#  python3 chapters/2.4-clusters/MakeClusters.py --clusters 1 --n 480, or by any
#  real (not --dry-run) ./time.sh 480 call: --dry-run only prints the command.
#  Change P / DATA / STEPS below or in the environment.
# =============================================================================
#BSUB -J validate_hier
#BSUB -q hpcintro
#BSUB -n 48
#BSUB -R "span[ptile=24]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 0:30
#BSUB -o validate_hier_%J.out
#BSUB -e validate_hier_%J.err

module load pandas/2.3.0-python-3.12.11 matplotlib/3.10.3-numpy-2.3.1-python-3.12.11 mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1

P=${P:-48}
DATA=${DATA:-gaia_subsets/gaia_clusters_C1_n480.csv}
STEPS=${STEPS:-300}
TOL=${TOL:-1e-9}
OPTS="--data ${DATA} --steps ${STEPS} --merge-radius 0.01 --tile-rows 1 --no-results"
OUT=validate_hier_${LSB_JOBID:-local}
mkdir -p "$OUT"

echo "=== v1 reference, $P ranks on ${LSB_MCPU_HOSTS:-this machine}"
mpirun -np "$P" python3 ParallelImplementation.py $OPTS --save-final "$OUT/v1.csv" | tail -3

failed=0
for v in none allgather ring shm; do
    echo "=== --hier $v"
    # one line: bsub < script mangles lines that end in a backslash
    mpirun --report-bindings -np "$P" python3 HierarchicalImplementation.py --hier "$v" $OPTS --save-final "$OUT/$v.csv" 2>&1 | grep -E "MPI:|Variant|ms/step|Placement|Error|error:"
    flag=""; [[ $v == none || $v == allgather ]] && flag="--exact"
    python3 compare_final.py "$OUT/v1.csv" "$OUT/$v.csv" --tol "$TOL" $flag || failed=$((failed + 1))
done
# load balancing, forced to move stars every 20 steps: ownership changes, the physics must not
BAL="--balance dynamic --balance-window 20 --balance-warmup 5 --balance-threshold 0 --balance-min-seconds 0"
for v in none ring; do
    echo "=== --hier $v with $BAL"
    mpirun -np "$P" python3 HierarchicalImplementation.py --hier "$v" $OPTS $BAL --save-final "$OUT/${v}_balance.csv" 2>&1 | grep -E "ms/step|load balancing|Error|error:"
    flag=""; [[ $v == none ]] && flag="--exact"
    python3 compare_final.py "$OUT/v1.csv" "$OUT/${v}_balance.csv" --tol "$TOL" $flag || failed=$((failed + 1))
done
echo
[ "$failed" -eq 0 ] && echo "ALL PASSED" || echo "$failed variant(s) FAILED"
