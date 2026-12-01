#!/bin/bash
# =============================================================================
#  profile_job.sh: where does the waiting at large N come from? (week 9 tools)
#  Submit from the project root with:   bsub < profile_job.sh
#
#  Three runs of v1 (one Allgatherv per step) on the SAME two nodes, N = 19 200:
#    1. per-step trace: HierarchicalImplementation.py --hier none --trace
#       (v1's code path; every rank's time per section for every step)
#    2. cProfile per rank, as on week 9 slide 14 / Labs/singlenode_cprofile.sub:
#       mpirun --output dir=... python3 -m cProfile ./ParallelImplementation.py
#    3. mpiP, as on week 9 slide 18 / Labs/singlenode_mpiP.sub:
#       module load mpiP; MPIP="-d -f dir"; mpiPrun python3 ./ParallelImplementation.py
#  Then it prints analyse_trace.py and summarize_profiles.py, and the first two
#  sections of the .mpip report. Everything goes to profile_<jobid>/.
#  STEPS (default 150, ~0.9 s each) and N can be set in the environment.
#
#  Every mpirun line is ONE line: bsub < script mangles lines ending in "\".
# =============================================================================
#BSUB -J profile_n19200
#BSUB -q hpcintro
#BSUB -n 48
#BSUB -R "span[ptile=24]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 0:25
#BSUB -o profile_%J.out
#BSUB -e profile_%J.err

module load pandas/2.3.0-python-3.12.11 matplotlib/3.10.3-numpy-2.3.1-python-3.12.11 mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1

N=${N:-19200}
STEPS=${STEPS:-150}
DATA=gaia_subsets/gaia_clusters_C1_n${N}.csv
OPTS="--data ${DATA} --steps ${STEPS} --time-limit 900 --tile-rows 0 --merge-radius 0.001 --no-results"
OUT=profile_${LSB_JOBID:-local}
mkdir -p "$OUT"
[ -f "$DATA" ] || { echo "Missing $DATA (make it with IO_Improvements/MakeClusters.py --clusters 1 --n $N)"; exit 1; }
echo "=== profile: N = $N, $STEPS steps, 48 ranks on ${LSB_MCPU_HOSTS}"

echo; echo "=== 1. per-step trace (v1 path, no profiler)"
mpirun --report-bindings -np 48 python3 HierarchicalImplementation.py --hier none $OPTS --trace "$OUT/trace.npz" | grep -E "MPI:|ms/step|Saved"

echo; echo "=== 2. cProfile per rank (week 9)"
mpirun -np 48 --output dir="$OUT/cprofile" python3 -m cProfile -s tottime ./ParallelImplementation.py $OPTS

echo; echo "=== 3. mpiP (week 9)"
module load mpiP
mkdir -p "$OUT/mpip"
export MPIP="-d -f $OUT/mpip"
mpiPrun python3 ./ParallelImplementation.py $OPTS | tail -3
module unload mpiP

echo; echo "=== trace analysis"
python3 analyse_trace.py "$OUT/trace.npz" --plot "$OUT/trace.png"

echo; echo "=== cProfile summary"
python3 summarize_profiles.py "$OUT/cprofile" --ranks-per-node 24

echo; echo "=== mpiP: job summary and MPI time per task"
for f in "$OUT"/mpip/*.mpip; do [ -f "$f" ] && sed -n '1,/^@--- Callsites/p' "$f"; done
echo; echo "Done: $OUT/"