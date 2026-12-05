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
#      ./AllStars.sh               # make the cluster file if needed, then start or resume the chain
#      ./AllStars.sh --status      # how far it is, the queue, and the speed so far
#      ./AllStars.sh --assemble    # build the flow now from the snapshots there are (1-core job)
#      ./AllStars.sh --test-email  # a 1-core job that sends the two emails, to check they arrive
#  If a segment couldn't submit the next one (bsub not allowed inside jobs),
#  just run ./AllStars.sh again: it resumes from the newest snapshot.
#
#  Emails (to $EMAIL), sent by LSF itself (the nodes can't send mail; DTU's
#  HPC uses bsub -B / -u for this):
#    * when a segment starts (bsub -B): the job name says how far the run is,
#      e.g. "allstars_step1700_of10000";
#    * when it stops: LSF mails the job's output, which is a short summary
#      (the long program output goes to $OUT/logs/segment_<job>.log): what
#      happened and what comes next (next segment queued / finished / stopped
#      and why), this segment's numbers, how far the whole run is (step k of
#      10 000, median step time, computing time left), and LSF's own memory
#      and CPU report. A copy of the summary is in $OUT/logs/segment_<job>.out.
#  EMAIL="" turns the emails off.
#
#  Settings (environment variables; defaults in brackets):
#      NODES [4]  RANKS_PER_NODE [24]  CLUSTERS [NODES*RANKS_PER_NODE]
#      STEPS [10000]  EVERY [100]  MERGE [0.01]  WALL [4:00] per segment (H:MM)
#  hpcintro limits: 96 slots per user at a time (hpcintro_default_slot_limit),
#  so at most 4 nodes; RUNLIMIT 240 min, so WALL at most 4:00. A job above
#  either limit stays pending forever (bjobs -p shows why).
#      RESERVE [300] s of each walltime kept for start-up, saving and the next bsub
#      OUT [allstars]  QUEUE [hpcintro]  MEM [2GB per rank]  MAX_SEGMENTS [40]
#      CSV [gaia_cleaned.csv]  DATA [gaia_subsets/gaia_all_C<CLUSTERS>.csv]
#      EXTRA [""] more options for AllStarsRun.py, e.g. EXTRA="--tile-rows 0"
#      MPIRUN_OPTS ["--map-by core --bind-to core --report-bindings"]
#      EMAIL [$USER@student.dtu.dk]
#  Example: EMAIL=me@gmail.com ./AllStars.sh   (--status shows the queue's RUNLIMIT)
#
#  Output in $OUT/: snapshots/ (step_<k>.bin, ~52 MB each for 590 000 stars),
#  merges/, segments/ (time of every step, time and memory of every rank),
#  logs/ (segment_<job>.out summary, .log program output, .err), flow/ (the result).
#  Every segment also adds a row to results.csv (run name allstars_C<C>_p<P>_from<step>).
# =============================================================================

set -u
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
ROOT="$(dirname "$SELF")"
cd "$ROOT" || exit 1

# Inside a job: the settings come from the file written when the job was submitted,
# because LSF here doesn't pass the submitting shell's variables (NODES=2 ...) on.
if [ "${1:-}" = "--segment" ] && [ -n "${2:-}" ]; then
    if [ -f "$2" ]; then
        # shellcheck disable=SC1090
        source "$2"
    else
        echo "Settings file $2 is missing; can't run the segment with the right settings" >&2
        exit 1
    fi
fi

export NODES=${NODES:-4}
export RANKS_PER_NODE=${RANKS_PER_NODE:-24}
P=$((NODES * RANKS_PER_NODE))
export CLUSTERS=${CLUSTERS:-$P}
export STEPS=${STEPS:-10000}
export EVERY=${EVERY:-100}
export MERGE=${MERGE:-0.01}
export WALL=${WALL:-4:00}
export RESERVE=${RESERVE:-300}
export OUT=${OUT:-allstars}
export QUEUE=${QUEUE:-hpcintro}
export MEM=${MEM:-2GB}
export MAX_SEGMENTS=${MAX_SEGMENTS:-40}
export CSV=${CSV:-gaia_cleaned.csv}
export DATA=${DATA:-gaia_subsets/gaia_all_C${CLUSTERS}.csv}
export EXTRA=${EXTRA:-}
export MPIRUN_OPTS=${MPIRUN_OPTS---map-by core --bind-to core --report-bindings}
export JOBNAME=${JOBNAME:-allstars}
export EMAIL=${EMAIL-${USER:-$(whoami)}@student.dtu.dk}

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

progress_text() {  # how far the whole run is, from the snapshots and the segment files
    local step
    step=$(latest_step)
    [ "$step" -lt 0 ] && step=0
    python3 - "$OUT" "$STEPS" "$step" <<'PY'
import glob, sys
import numpy as np
out, target, step = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
print(f"Progress: step {step:,} of {target:,} ({100 * step / target:.1f} %)")
files = sorted(glob.glob(f"{out}/segments/segment_*.npz"))
print(f"Segments so far: {len(files)}")
if files:
    times = np.concatenate([np.load(f)["step_time_s"] for f in files])
    if times.size:
        median = float(np.median(times))
        left = max(target - step, 0)
        print(f"Median step time so far: {median:.2f} s; about {left * median / 3600:.1f} h of computing "
              f"left ({left:,} steps), plus the waits in the queue")
    last = np.load(files[-1])
    print(f"Last finished segment: steps {int(last['start_step'])}-{int(last['end_step'])} "
          f"(stop: {last['stop_reason']}), peak memory per rank up to {last['rank_values'][:, 7].max():.0f} MB")
PY
}

# Output and email options for a job: with EMAIL set, no -o, so LSF mails the
# job's output when it ends; -B adds an email when it starts.
mail_options() {  # mail_options <name of the .out file without .out>
    if [ -n "$EMAIL" ]; then
        echo "-B -u $EMAIL"
    else
        echo "-o $OUT/logs/$1.out"
    fi
}

save_settings() {  # every setting of this run, for the segments (they run without our environment)
    local f="$OUT/settings.env" v
    mkdir -p "$OUT"
    {
        echo "# AllStars.sh settings, written $(date) by the submission of a segment"
        for v in NODES RANKS_PER_NODE CLUSTERS STEPS EVERY MERGE WALL RESERVE OUT QUEUE MEM MAX_SEGMENTS \
                 CSV DATA EXTRA MPIRUN_OPTS JOBNAME EMAIL; do
            printf 'export %s=%q\n' "$v" "${!v}"
        done
    } > "$f"
}

submit_segment() {
    mkdir -p "$OUT/logs"
    save_settings
    local step
    step=$(latest_step); [ "$step" -lt 0 ] && step=0
    # The job name is the start email's headline: how far the run is when this segment starts
    bsub -J "${JOBNAME}_step${step}_of${STEPS}" -q "$QUEUE" -n "$P" -R "span[ptile=$RANKS_PER_NODE]" \
         -R "rusage[mem=$MEM]" -W "$WALL" $(mail_options "segment_%J") -e "$OUT/logs/segment_%J.err" \
         "$SELF --segment $ROOT/$OUT/settings.env"
}

assemble() {
    python3 IO_Improvements/AssembleFlow.py --out "$OUT" --data "$DATA" --every "$EVERY"
}

# ---------------------------------------------------------------- inside a job: one segment
#
# Everything this function prints is the job's output: with EMAIL set, LSF
# mails it when the job ends, so it is kept short. say() also keeps a copy in
# $OUT/logs/segment_<job>.out. The program's own output goes to the .log file.
run_segment() {
    load_modules
    local job=${LSB_JOBID:-local} before after status wall limit hosts started run_log summary
    local done_segments outcome next
    mkdir -p "$OUT/logs"
    summary="$OUT/logs/segment_${job}.out"
    run_log="$OUT/logs/segment_${job}.log"
    say() { printf '%s\n' "$@" | tee -a "$summary"; }

    if [ -n "${LSB_DJOB_NUMPROC:-}" ] && [ "$LSB_DJOB_NUMPROC" != "$P" ]; then
        say "AllStars segment, job $job: NOT STARTED" \
            "LSF gave this job $LSB_DJOB_NUMPROC slots, but the settings ask for $P ranks" \
            "(NODES=$NODES x RANKS_PER_NODE=$RANKS_PER_NODE, from $OUT/settings.env)." \
            "Nothing was run and no next segment was submitted. Fix the settings and run ./AllStars.sh again."
        return 1
    fi
    before=$(latest_step)
    wall=$(wall_seconds)
    limit=$((wall - RESERVE))
    hosts=$(echo "${LSB_HOSTS:-$(hostname)}" | tr ' ' '\n' | sort -u | paste -sd ' ')
    started=$(date)
    say "AllStars segment, job $job" \
        "Started $started on $hosts ($P ranks, $CLUSTERS clusters)" \
        "From step $((before < 0 ? 0 : before)) towards $STEPS; stops itself after $limit s" \
        "Folder: $ROOT/$OUT" ""

    # Every mpirun line is ONE line: bsub < script mangles lines ending in "\"
    mpirun -np "$P" $MPIRUN_OPTS python3 IO_Improvements/AllStarsRun.py --data "$DATA" --out "$OUT" --steps "$STEPS" --snapshot-every "$EVERY" --merge-radius "$MERGE" --clusters "$CLUSTERS" --restart auto --time-limit "$limit" $EXTRA > "$run_log"
    status=$?
    after=$(latest_step)
    local progress
    progress=$(progress_text)  # before the next segment is submitted, so it describes this point

    if [ "$after" -ge "$STEPS" ]; then
        assemble >> "$run_log" 2>&1
        progress=$(progress_text)
        outcome="FINISHED: all $STEPS steps are done"
        next="The flow of every star is in $ROOT/$OUT/flow/ (flow.npy, frames.csv, performance_segments.csv, plots).
$(grep -E "^(Total:|Stars [0-9])" "$run_log")"
        status=0
    elif [ "$after" -le "$before" ]; then
        outcome="STOPPED: no progress in this segment (mpirun exit status $status)"
        next="No new segment was submitted (a crash would otherwise loop through the queue).
Check $ROOT/$OUT/logs/segment_${job}.err and .log, fix the problem, then run ./AllStars.sh
from the login node; it resumes from step $((after < 0 ? 0 : after)). Last lines of the error file:
$(tail -12 "$OUT/logs/segment_${job}.err" 2>/dev/null | tr -d '\000')"
        status=1
    else
        done_segments=$(ls "$OUT"/segments/segment_*.npz 2>/dev/null | wc -l)
        if [ "$done_segments" -ge "$MAX_SEGMENTS" ]; then
            outcome="PAUSED at step $after: MAX_SEGMENTS=$MAX_SEGMENTS reached"
            next="Run ./AllStars.sh (or raise MAX_SEGMENTS) to go on from step $after."
        elif submit_segment > "$OUT/logs/bsub_${job}.txt" 2>&1; then
            outcome="Stopped at step $after; the next segment is queued"
            next="$(cat "$OUT/logs/bsub_${job}.txt")
It continues from step $after when $NODES nodes are free."
        else
            outcome="Stopped at step $after; the NEXT SEGMENT COULD NOT BE SUBMITTED"
            next="bsub failed inside the job: $(cat "$OUT/logs/bsub_${job}.txt")
Run ./AllStars.sh from the login node to go on from step $after."
        fi
        status=0
    fi
    say "$outcome" "Ended $(date); steps $((before < 0 ? 0 : before)) -> $after" "" "$next" "" \
        "This segment:" \
        "$(grep -E "^(Stopped|Stars:|Far field:|Segment:|Snapshots:)|interactions/s|load imbalance" "$run_log")" \
        "" "$progress" "" "Full program output: $ROOT/$run_log"
    return $status
}

# ---------------------------------------------------------------- login node
status() {
    load_modules
    echo "Run folder: $OUT/   newest snapshot: step $(latest_step) of $STEPS"
    ls "$OUT"/segments/segment_*.npz 2>/dev/null | sed 's/^/  /'
    echo "Jobs named ${JOBNAME}*:"; bjobs -w -J "${JOBNAME}*" 2>/dev/null || echo "  (none, or bjobs not available)"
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
    if [ "$P" -gt "${SLOT_LIMIT:-96}" ] && [ "${FORCE:-0}" != 1 ]; then
        echo "$P ranks is more than the ${SLOT_LIMIT:-96} slots hpcintro allows per user, so the job would"
        echo "never start. Use NODES=$(( ${SLOT_LIMIT:-96} / RANKS_PER_NODE )) or fewer (FORCE=1 to submit anyway)."; exit 1
    fi
    step=$(latest_step)
    if [ "$step" -ge "$STEPS" ]; then
        echo "Already done: newest snapshot is step $step. ./AllStars.sh --assemble builds the flow."; exit 0
    fi
    running=$(bjobs -noheader -J "${JOBNAME}_step*" 2>/dev/null | grep -E "RUN|PEND" | wc -l)
    if [ "$running" -gt 0 ] && [ "${FORCE:-0}" != 1 ]; then
        echo "A segment of this chain is already queued or running (bjobs -J '${JOBNAME}_step*'); not submitting another."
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
    if [ -n "$EMAIL" ]; then echo "Emails at the start and end of every segment go to $EMAIL"; else echo "No emails (EMAIL is empty)"; fi
    if [ "$step" -ge 0 ]; then echo "Resuming from step $step."; else echo "Fresh start."; fi
    submit_segment && echo "Submitted. Follow it with: ./AllStars.sh --status"
}

case "${1:-}" in
    --segment)  run_segment ;;
    --status)   status ;;
    --assemble)
        mkdir -p "$OUT/logs"
        bsub -J "${JOBNAME}_assemble" -q "$QUEUE" -n 1 -R "rusage[mem=4GB]" -W 0:30 \
             $(mail_options "assemble_%J") -e "$OUT/logs/assemble_%J.err" "$SELF --assemble-here" ;;
    --assemble-here) load_modules; assemble ;;
    --test-email)
        [ -z "$EMAIL" ] && { echo "EMAIL is empty, so there is nothing to test"; exit 1; }
        mkdir -p "$OUT/logs"
        bsub -J "${JOBNAME}_test_email" -q "$QUEUE" -n 1 -W 0:05 -B -u "$EMAIL" -e "$OUT/logs/test_email_%J.err" \
             "$SELF --test-email-body" && \
        echo "Submitted a 1-core test job: $EMAIL should get one email when it starts and one when it ends." ;;
    --test-email-body)
        load_modules
        echo "If you can read this, AllStars.sh can email you a summary at the end of every segment."
        echo; progress_text ;;
    "")         start_chain ;;
    *)          echo "Unknown option $1; see the top of $SELF"; exit 1 ;;
esac