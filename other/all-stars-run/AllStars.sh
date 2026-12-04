#!/bin/bash
# =============================================================================
#  AllStars.sh: every Gaia star (~590 000) for 10 000 steps, as a chain of LSF jobs.
#
#  The stars are split into one spatial cluster per MPI rank (equal counts,
#  IO_Improvements/MakeAllClusters.py). Inside a cluster: direct summation;
#  between clusters: the monopole far field (as ClusterImplementation.py).
#  Stars merge (merge radius 0.01 pc) and every merge is logged.
#
#  The run is cut into segments of one walltime each. Every segment:
#    1. continues from the newest snapshot (IO_Improvements/AllStarsRun.py
#       --restart auto), or starts from the CSV the first time;
#    2. writes a snapshot of all stars every 100 steps with MPI-IO, and one
#       more when it stops at its time limit, so nothing is lost;
#    3. submits the next segment itself (bsub inside the job);
#    4. after the last step, joins the snapshots into the flow of every star
#       (IO_Improvements/AssembleFlow.py) in the same job.
#  A restarted run is bit-identical to one that never stopped (tested locally).
#
#  Run it on the LOGIN node, from the project root (don't bsub it):
#      ./AllStars.sh             # make the cluster file if needed, then start or resume the chain
#      ./AllStars.sh --status    # how far it is, the queue, and the speed so far
#      ./AllStars.sh --assemble  # build the flow now from the snapshots there are (1-core job)
#  If a segment couldn't submit the next one (bsub not allowed inside jobs),
#  just run ./AllStars.sh again: it resumes from the newest snapshot.
#
#  Settings (environment variables; defaults in brackets):
#      NODES [6]  RANKS_PER_NODE [24]  CLUSTERS [NODES*RANKS_PER_NODE]
#      STEPS [10000]  EVERY [100]  MERGE [0.01]  WALL [1:00] per segment (H:MM)
#      RESERVE [300] s of each walltime kept for start-up, saving and the next bsub
#      OUT [allstars]  QUEUE [hpcintro]  MEM [2GB per rank]  MAX_SEGMENTS [40]
#      CSV [gaia_cleaned.csv]  DATA [gaia_subsets/gaia_all_C<CLUSTERS>.csv]
#      EXTRA [""] more options for AllStarsRun.py, e.g. EXTRA="--tile-rows 0"
#      MPIRUN_OPTS ["--map-by core --bind-to core --report-bindings"]
#  Example: WALL=4:00 ./AllStars.sh   (if the queue allows 4 h; --status shows its RUNLIMIT)
#
#  Output in $OUT/: snapshots/ (step_<k>.bin, ~52 MB each for 590 000 stars),
#  merges/, segments/ (time of every step, time and memory of every rank),
#  logs/ (LSF .out/.err, with LSF's memory and CPU summary), flow/ (the result).
#  Every segment also adds a row to results.csv (run name allstars_C<C>_p<P>_from<step>).
# =============================================================================

set -u
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
ROOT="$(dirname "$SELF")"
cd "$ROOT" || exit 1

export NODES=${NODES:-6}
export RANKS_PER_NODE=${RANKS_PER_NODE:-24}
P=$((NODES * RANKS_PER_NODE))
export CLUSTERS=${CLUSTERS:-$P}
export STEPS=${STEPS:-10000}
export EVERY=${EVERY:-100}
export MERGE=${MERGE:-0.01}
export WALL=${WALL:-1:00}
export RESERVE=${RESERVE:-300}
export OUT=${OUT:-allstars}
export QUEUE=${QUEUE:-hpcintro}
export MEM=${MEM:-2GB}
export MAX_SEGMENTS=${MAX_SEGMENTS:-40}
export CSV=${CSV:-gaia_cleaned.csv}
export DATA=${DATA:-gaia_subsets/gaia_all_C${CLUSTERS}.csv}
export EXTRA=${EXTRA:-}
export MPIRUN_OPTS=${MPIRUN_OPTS:---map-by core --bind-to core --report-bindings}
export JOBNAME=${JOBNAME:-allstars}

load_modules() {
    if command -v module >/dev/null 2>&1; then
        module load pandas/2.3.0-python-3.12.11 matplotlib/3.10.3-numpy-2.3.1-python-3.12.11 \
                    mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8 >/dev/null 2>&1
    fi
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
}

latest_step() {   # step of the newest complete snapshot, or -1
    local f
    f=$(ls "$OUT"/snapshots/step_*.bin 2>/dev/null | sort | tail -1)
    if [ -z "$f" ]; then echo -1; return; fi
    f=${f##*step_}; f=${f%.bin}
    echo $((10#$f))
}

wall_seconds() {  # "H:MM" or "MM" -> seconds
    if [[ "$WALL" == *:* ]]; then echo $(( 10#${WALL%%:*} * 3600 + 10#${WALL##*:} * 60 )); else echo $(( 10#$WALL * 60 )); fi
}

submit_segment() {
    mkdir -p "$OUT/logs"
    bsub -J "$JOBNAME" -q "$QUEUE" -n "$P" -R "span[ptile=$RANKS_PER_NODE]" -R "rusage[mem=$MEM]" \
         -W "$WALL" -o "$OUT/logs/segment_%J.out" -e "$OUT/logs/segment_%J.err" "$SELF --segment"
}

assemble() {
    python3 IO_Improvements/AssembleFlow.py --out "$OUT" --data "$DATA" --every "$EVERY"
}

# ---------------------------------------------------------------- inside a job: one segment
run_segment() {
    load_modules
    local before after status wall limit done_segments
    before=$(latest_step)
    wall=$(wall_seconds)
    limit=$((wall - RESERVE))
    echo "=== segment: job ${LSB_JOBID:-?} on ${LSB_HOSTS:-$(hostname)} | $(date)"
    echo "=== $P ranks, $CLUSTERS clusters, from step $before (-1 = fresh start) to $STEPS; time limit $limit s"
    # Every mpirun line is ONE line: bsub < script mangles lines ending in "\"
    mpirun -np "$P" $MPIRUN_OPTS python3 IO_Improvements/AllStarsRun.py --data "$DATA" --out "$OUT" --steps "$STEPS" --snapshot-every "$EVERY" --merge-radius "$MERGE" --clusters "$CLUSTERS" --restart auto --time-limit "$limit" $EXTRA
    status=$?
    after=$(latest_step)
    echo "=== segment done: step $before -> $after (mpirun exit status $status) | $(date)"

    if [ "$after" -ge "$STEPS" ]; then
        echo "=== all $STEPS steps done; joining the snapshots into the flow"
        assemble
        echo "=== finished: results in $OUT/flow/"
        return 0
    fi
    if [ "$after" -le "$before" ]; then
        echo "=== NO PROGRESS in this segment: not submitting another one (a crash or a broken setup would"
        echo "    otherwise loop through the queue). Check $OUT/logs/segment_${LSB_JOBID:-?}.err, fix it,"
        echo "    then run ./AllStars.sh again from the login node; it resumes from step $after."
        return 1
    fi
    done_segments=$(ls "$OUT"/segments/segment_*.npz 2>/dev/null | wc -l)
    if [ "$done_segments" -ge "$MAX_SEGMENTS" ]; then
        echo "=== $done_segments segments reached MAX_SEGMENTS=$MAX_SEGMENTS; stopping the chain."
        echo "    Run ./AllStars.sh again (or raise MAX_SEGMENTS) to go on from step $after."
        return 0
    fi
    if submit_segment; then
        echo "=== submitted the next segment (from step $after)"
    else
        echo "=== bsub failed inside the job. Run ./AllStars.sh from the login node to go on from step $after."
    fi
}

# ---------------------------------------------------------------- login node
status() {
    load_modules
    echo "Run folder: $OUT/   newest snapshot: step $(latest_step) of $STEPS"
    ls "$OUT"/segments/segment_*.npz 2>/dev/null | sed 's/^/  /'
    echo "Jobs named $JOBNAME:"; bjobs -w -J "$JOBNAME" 2>/dev/null || echo "  (bjobs not available)"
    echo "Queue $QUEUE run limit:"; bqueues -l "$QUEUE" 2>/dev/null | grep -A1 RUNLIMIT | sed 's/^/  /'
    [ -d "$OUT/segments" ] && python3 IO_Improvements/AssembleFlow.py --out "$OUT" --performance-only
}

start_chain() {
    load_modules
    if [ $((P % CLUSTERS)) -ne 0 ]; then
        echo "$P ranks can't be split evenly over CLUSTERS=$CLUSTERS"; exit 1
    fi
    for f in IO_Improvements/AllStarsRun.py IO_Improvements/AssembleFlow.py IO_Improvements/ClusterImplementation.py; do
        [ -f "$f" ] || { echo "Missing $f (run from the project root)"; exit 1; }
    done
    if [ ! -f "$DATA" ]; then
        echo "Making $DATA ($CLUSTERS clusters from $CSV) ..."
        python3 IO_Improvements/MakeAllClusters.py --clusters "$CLUSTERS" --csv "$CSV" || exit 1
    fi
    local step running n frames gb est_ms
    step=$(latest_step)
    if [ "$step" -ge "$STEPS" ]; then
        echo "Already done: newest snapshot is step $step. ./AllStars.sh --assemble builds the flow."; exit 0
    fi
    running=$(bjobs -noheader -J "$JOBNAME" 2>/dev/null | grep -E "RUN|PEND" | wc -l)
    if [ "$running" -gt 0 ] && [ "${FORCE:-0}" != 1 ]; then
        echo "A segment of this chain is already queued or running (bjobs -J $JOBNAME); not submitting another."
        echo "Use FORCE=1 ./AllStars.sh to submit anyway."; exit 1
    fi

    n=$(( $(wc -l < "$DATA") - 1 ))
    frames=$(( STEPS / EVERY + 1 ))
    gb=$(python3 -c "print(f'{($frames * $n * 88 + $frames * $n * 12) / 1e9:.1f}')")
    est_ms=$(python3 -c "n=$n/$CLUSTERS; print(f'{n*n/9e6*1000:.0f}')")  # ~9 M pairs/s per rank (N = 19 200 - 100 000 runs)
    echo "$n stars, $CLUSTERS clusters of ~$((n / CLUSTERS)) on $P ranks ($NODES nodes); $STEPS steps, frames every $EVERY"
    echo "Expected ~${est_ms} ms per step (direct summation inside each cluster), plus the far field and merging"
    echo "Disk: ~${gb} GB in $OUT/ (snapshots + flow). Free space there:"; mkdir -p "$OUT/logs"; df -h "$OUT" | tail -1
    bqueues -l "$QUEUE" 2>/dev/null | grep -A1 RUNLIMIT | sed 's/^/  queue /'
    if [ "$step" -ge 0 ]; then echo "Resuming from step $step."; else echo "Fresh start."; fi
    submit_segment && echo "Submitted. Follow it with: ./AllStars.sh --status"
}

case "${1:-}" in
    --segment)  run_segment ;;
    --status)   status ;;
    --assemble)
        mkdir -p "$OUT/logs"
        bsub -J "${JOBNAME}_assemble" -q "$QUEUE" -n 1 -R "rusage[mem=4GB]" -W 0:30 \
             -o "$OUT/logs/assemble_%J.out" -e "$OUT/logs/assemble_%J.err" "$SELF --assemble-here" ;;
    --assemble-here) load_modules; assemble ;;
    "")         start_chain ;;
    *)          echo "Unknown option $1; see the top of $SELF"; exit 1 ;;
esac
