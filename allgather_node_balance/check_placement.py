"""MPI rank placement probe; launched under the exact mapping used for the simulation."""
import json
import os
import socket
from collections import Counter
from mpi4py import MPI

comm = MPI.COMM_WORLD
info = comm.gather({
    "rank": comm.rank,
    "host": socket.gethostname(),
    "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [],
}, root=0)
if comm.rank == 0:
    counts = dict(sorted(Counter(item["host"] for item in info).items()))
    print("PLACEMENT_JSON:" + json.dumps({"ranks": comm.size, "hosts": counts, "rank_map": info}, separators=(",", ":")), flush=True)
