#!/bin/bash
# =============================================================================
#  LSF job script: physics validation (PhysicsValidation.py), one core.
#
#  Submit from the folder with SerialImplementation.py:   bsub < chapters/2.6-validation/physics/PhysicsValidation.sh
#  Watch: bstat / bjobs -w        Results: PhysicsValidation_<jobid>/PhysicsValidationSummary.md
#
#  Runs as ONE process (no mpirun): it validates the serial physics; the MPI
#  versions are validated against the serial program by batch.sh MODE=validate,
#  validate_hier.sh and compare_final.py. A full run takes about 5-15 minutes.
#
#  Choose what runs by editing the settings below (LSF does not pass your
#  shell variables on to the job). To check final states written by MPI runs
#  (--save-final), set FINAL and INITIAL.
#
#  On a laptop, run the Python script directly instead:
#      python3 PhysicsValidation.py --quick
# =============================================================================
#BSUB -J physics_validation
#BSUB -q hpcintro
#BSUB -n 1
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 00:40
#BSUB -o physics_validation_%J.out
#BSUB -e physics_validation_%J.err

# ----------------------------------------------------------------- settings
TESTS="twobody plummer merge gaia"         # add "final" with FINAL/INITIAL below
QUICK=""                                    # "--quick" for a ~1 minute check
KERNEL="row"                                # row (serial kernel) or tiled (ParallelImplementation's)
DT=0.01                                     # as the production runs
SOFTENING=0.01                              # as the production runs
GAIA_DATA="gaia_subsets/gaia_nearest_1000.csv"
GAIA_STEPS=1000                             # steps at DT; the dt/2 run does twice as many
PLUMMER_N=1000

# Optional: final-state CSVs from any implementation, all started from INITIAL
# with the same SOFTENING, e.g. FINAL="final_serial_123.csv final_mpi_123.csv"
FINAL=""
INITIAL="gaia_subsets/gaia_nearest_1000.csv"
# ---------------------------------------------------------------------------

module load pandas/2.3.0-python-3.12.11
module load matplotlib/3.10.3-numpy-2.3.1-python-3.12.11
module load mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8   # only needed for KERNEL=tiled

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1

echo "=== job ${LSB_JOBID} (${LSB_JOBNAME}) started $(date) on $(hostname)"
echo "cpu: $(lscpu | grep 'Model name' | sed 's/Model name:[[:space:]]*//')"

OUT="PhysicsValidation_${LSB_JOBID:-local}"
FINAL_ARGS=""
[ -n "$FINAL" ] && FINAL_ARGS="--final $FINAL --initial $INITIAL"

python3 PhysicsValidation.py --tests $TESTS $QUICK --kernel "$KERNEL" --dt "$DT" --softening "$SOFTENING" \
        --gaia-data "$GAIA_DATA" --gaia-steps "$GAIA_STEPS" --plummer-n "$PLUMMER_N" --out "$OUT" $FINAL_ARGS
STATUS=$?

echo
cat "$OUT/PhysicsValidationSummary.md"
echo "=== job ${LSB_JOBID} finished $(date), exit code $STATUS"
exit $STATUS
