#!/bin/bash
# perf stat around one MPI rank, for chapters/3.2.6-cache-and-tiles/counters.sh when only per-process counters are allowed.
#   chapters/3.2.6-cache-and-tiles/perf_rank.sh <output prefix> <command ...>   ->   <output prefix>_r<rank>.txt
# The events come from $PERF_EVENTS (passed with mpirun -x).
out=$1
shift
exec perf stat -x, -o "${out}_r${OMPI_COMM_WORLD_RANK:-0}.txt" -e "$PERF_EVENTS" "$@"
