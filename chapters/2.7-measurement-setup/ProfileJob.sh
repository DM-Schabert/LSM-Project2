#!/bin/bash
# =============================================================================
#  profile_job.sh: where does the waiting at large N come from? (week 9 tools)
#  Submit from the project root with:   bsub < profile_job.sh
#  Only some parts:                      PARTS="cpu cprofile" bsub < profile_job.sh
#
#  Parts (all by default, in this order), v1 (one Allgatherv per step) on the
#  SAME two nodes, N = 19 200:
#    cpu       CPU model, clock and frequency governor of each node (one rank per node)
#    trace     HierarchicalImplementation.py --hier none --trace: v1's code path,
#              every rank's time per section for every step -> analyse_trace.py
#    cprofile  cProfile per rank on ParallelImplementation.py (week 9, slide 14).
#              One binary profile per rank (-o rank_N.prof) instead of the
#              lecture's mpirun --output dir=...: on 2 nodes Open MPI 5 failed to
#              create those files (PMIX_ERR_EXISTS, job 30499460) and mixed all
#              48 reports into stdout. -> summarize_profiles.py
#    mpip      mpiP (week 9, slide 18): module load mpiP; MPIP="-d -f dir"; mpiPrun.
#              The report is <dir>/*.mpiP; its first two sections are printed.
#  Everything goes to profile_<jobid>/. STEPS (default 150, ~0.9 s each) and N
#  can be set in the environment.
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
PARTS=${PARTS:-cpu trace cprofile mpip}
DATA=gaia_subsets/gaia_clusters_C1_n${N}.csv
OPTS="--data ${DATA} --steps ${STEPS} --time-limit 900 --tile-rows 0 --merge-radius 0.001 --no-results"
OUT=profile_${LSB_JOBID:-local}
mkdir -p "$OUT"
[ -f "$DATA" ] || { echo "Missing $DATA (make it with chapters/2.4-clusters/MakeClusters.py --clusters 1 --n $N)"; exit 1; }
want() { [[ " $PARTS " == *" $1 "* ]]; }
echo "=== profile: N = $N, $STEPS steps, parts: $PARTS, 48 ranks on ${LSB_MCPU_HOSTS}"

if want cpu; then
    echo; echo "=== cpu: one rank per node"
    mpirun -np 2 --map-by ppr:1:node bash -c 'echo "--- $(hostname)"; lscpu | grep -E "^Model name|^CPU MHz|^CPU max MHz|^CPU min MHz|^Stepping|^NUMA node[0-9]"; echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"; echo "current MHz, cores 0-23: $(grep MHz /proc/cpuinfo | head -24 | awk "{printf \"%.0f \", \$4}")"; free -g | head -2'
fi

if want trace; then
    echo; echo "=== trace (v1 path, no profiler)"
    mpirun --report-bindings -np 48 python3 HierarchicalImplementation.py --hier none $OPTS --trace "$OUT/trace.npz" | grep -E "MPI:|ms/step|Saved"
    python3 analyse_trace.py "$OUT/trace.npz" --plot "$OUT/trace.png"
fi

if want cprofile; then
    echo; echo "=== cProfile per rank (week 9)"
    mkdir -p "$OUT/cprofile"
    mpirun -np 48 bash -c "python3 -m cProfile -o $OUT/cprofile/rank_\${OMPI_COMM_WORLD_RANK}.prof ./ParallelImplementation.py $OPTS" | grep -E "MPI:|ms/step"
    python3 chapters/2.7-measurement-setup/summarize_profiles.py "$OUT/cprofile" --ranks-per-node 24
fi

if want mpip; then
    echo; echo "=== mpiP (week 9)"
    module load mpiP
    mkdir -p "$OUT/mpip"
    export MPIP="-d -f $OUT/mpip"
    mpiPrun python3 ./ParallelImplementation.py $OPTS | grep -E "MPI:|ms/step|mpiP: Storing"
    module unload mpiP
    for f in "$OUT"/mpip/*.mpi[Pp]; do [ -f "$f" ] && { echo "--- $f"; sed -n '1,/^@--- Callsites/p' "$f"; }; done
fi
echo; echo "Done: $OUT/"