"""All Gaia stars, one cluster per rank, run in segments that restart from snapshots (AllStars.sh).

ClusterImplementation.py runs one simulation from a CSV in one go. A run of
all ~590 000 stars for 10 000 steps doesn't fit in one job, so this program
adds what a run in pieces needs, and reuses everything else from
ClusterImplementation.py (communicators, force pass, the one world exchange
per step, the monopole far field, the timing and the results row):

    * Restart: --restart SNAPSHOT (or `auto` = the newest complete snapshot in
      <out>/snapshots, or the CSV when there is none). The state is read from
      the snapshot (positions, velocities, masses, cluster, star id, member
      count, class), and the run carries on from that snapshot's step up to
      --steps in total. With the same number of ranks, a run stopped and
      restarted is bit-identical to one that never stopped.
    * Snapshots (format version 2): every --snapshot-every steps, and before
      the first step of a fresh run, one binary file per snapshot written with
      MPI-IO (every rank writes its own rows with Write_at_all at an offset
      from Scan, lecture 9). The file is written as .tmp and renamed when it is
      complete, so a restart never reads a half-written file.
          header (8 doubles): magic, 2, N, 11, step, simulated time, C, 0
          N rows (11 doubles): x, y, z [pc], vx, vy, vz [km/s], mass [M_sun],
              cluster, star_id, members, class code
      star_id is the row of the star in the input CSV. A merged star keeps the
      smallest star_id of its members. class code = index in "OBAFGKM?"
      (+10 when the class was guessed).
    * Checkpoint when a segment stops early (time limit, SIGTERM): one more
      snapshot of the last completed step, so the next segment loses nothing.
      Those extra files are not on the --snapshot-every grid; AssembleFlow.py
      uses only the grid.
    * Merge log: <out>/merges/cluster_<k>.csv, one line per star that merged
      into another (step, star_id, into_id), written by the cluster's first
      rank. AssembleFlow.py uses it to follow every original star through
      merges. On restart, lines after the restart step (steps that are done
      again after a crash) are dropped first.
    * Per-segment timing: <out>/segments/segment_<from>_<to>_<job>.npz with the
      time of every step (slowest rank), and per rank: host, forces, comm,
      sync, merge, integrate, far field and IO time, peak memory. Plus the
      usual row in results.csv, with segment_start_step / segment_end_step.

The last line printed is "SEGMENT_END step=<k> target=<steps> stop=<reason>",
for AllStars.sh.

Usage (normally through AllStars.sh; from the project root):
    python3 IO_Improvements/MakeAllClusters.py --clusters 144
    mpirun -np 144 python3 IO_Improvements/AllStarsRun.py --data gaia_subsets/gaia_all_C144.csv \\
        --steps 10000 --restart auto --out allstars --time-limit 3300
    mpirun --oversubscribe -np 4 python3 IO_Improvements/AllStarsRun.py --data ... --steps 60  # laptop
"""

import argparse
import os
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from mpi4py import MPI

import ClusterImplementation as ci  # puts the project root on sys.path (for the two imports below)
import ParallelImplementation as pi
import SerialImplementation as serial
from SerialImplementation import BoolArray, FloatArray, IntArray, Pair, Perf, Stars, StrArray, Value, format_thousands

SNAPSHOT_VERSION: float = 2.0
SNAPSHOT_FIELDS: Tuple[str, ...] = ("x_pc", "y_pc", "z_pc", "vx_kms", "vy_kms", "vz_kms", "mass_msun",
                                    "cluster", "star_id", "members", "class_code")
SNAPSHOT_COLUMNS: int = len(SNAPSHOT_FIELDS)  # 11
CLASS_LETTERS: str = serial.SPECTRAL_CLASSES + serial.UNKNOWN_CLASS  # "OBAFGKM?"
GUESSED_OFFSET: int = 10
NO_ID: int = np.iinfo(np.int64).max


# ---------------------------------------------------------------- snapshot rows

def encode_classes(sptypes: StrArray, guessed: BoolArray) -> FloatArray:
    lookup: Dict[str, int] = {letter: k for k, letter in enumerate(CLASS_LETTERS)}
    codes: IntArray = np.array([lookup.get(str(s), len(CLASS_LETTERS) - 1) for s in sptypes], dtype=np.int64)
    return (codes + GUESSED_OFFSET * guessed.astype(np.int64)).astype(np.float64)


def decode_classes(codes: FloatArray) -> Tuple[StrArray, BoolArray]:
    c: IntArray = np.rint(codes).astype(np.int64)
    letters: StrArray = np.array(list(CLASS_LETTERS), dtype="<U1")[c % GUESSED_OFFSET]
    return letters, c >= GUESSED_OFFSET


def snapshot_header(n_stars: int, step: int, sim_time: float, n_clusters: int) -> FloatArray:
    return np.array([ci.SNAPSHOT_MAGIC, SNAPSHOT_VERSION, n_stars, SNAPSHOT_COLUMNS, step, sim_time,
                     n_clusters, 0.0], dtype=np.float64)


def latest_snapshot(folder: Path) -> Optional[Path]:
    """The complete snapshot with the highest step in `folder` (names sort by step), or None."""
    files: List[Path] = sorted(folder.glob("step_*.bin")) if folder.is_dir() else []
    return files[-1] if files else None


def write_snapshot(folder: Path, state: "pi.ParallelState", ids: IntArray, layout: ci.ClusterLayout,
                   world: MPI.Comm, step: int, sim_time: float) -> int:
    """Collective (world): every rank writes its own rows into one file with MPI-IO. Returns the file's bytes."""
    rank: int = world.Get_rank()
    final: Path = ci.snapshot_path(folder, step)
    tmp: Path = final.with_name(final.name + ".tmp")
    if rank == 0 and tmp.exists():
        tmp.unlink()  # lecture 9: start from an empty file
    world.Barrier()
    start, stop = state.my_range
    rows: FloatArray = np.empty((state.my_count, SNAPSHOT_COLUMNS), dtype=np.float64)
    rows[:, 0:3] = state.my_positions
    rows[:, 3:6] = state.my_velocities
    rows[:, 6] = state.masses[start:stop]
    rows[:, 7] = layout.cluster_id
    rows[:, 8] = ids[start:stop]
    rows[:, 9] = state.members[start:stop]
    rows[:, 10] = encode_classes(state.sptypes[start:stop], state.sptype_guessed[start:stop])
    mine: IntArray = np.array([state.my_count], dtype=np.int64)
    up_to_me: IntArray = np.empty(1, dtype=np.int64)
    world.Scan(mine, up_to_me, op=MPI.SUM)
    total: IntArray = np.empty(1, dtype=np.int64)
    world.Allreduce(mine, total, op=MPI.SUM)
    first: int = int(up_to_me[0]) - state.my_count

    handle = MPI.File.Open(world, str(tmp), MPI.MODE_CREATE | MPI.MODE_WRONLY | MPI.MODE_UNIQUE_OPEN)
    handle.Set_view(0, MPI.DOUBLE)  # offsets count doubles
    if rank == 0:
        handle.Write_at(0, snapshot_header(int(total[0]), step, sim_time, layout.n_clusters))
    handle.Write_at_all(ci.SNAPSHOT_HEADER + first * SNAPSHOT_COLUMNS, rows)
    handle.Close()
    if rank == 0:
        os.replace(tmp, final)  # complete files only: a restart never sees a half-written one
    world.Barrier()
    return (ci.SNAPSHOT_HEADER + int(total[0]) * SNAPSHOT_COLUMNS) * 8


# ---------------------------------------------------------------- start: CSV or snapshot

@dataclass
class Start:
    stars: Stars
    cluster_of: IntArray
    ids: IntArray      # star_id of every row
    step: int          # step of the state (0 for the CSV)
    source: str


def read_start(args: argparse.Namespace) -> Tuple[Stars, IntArray, IntArray, int, str]:
    """Rank 0 only: the state to start from, from the snapshot or the CSV."""
    restart: Optional[Path] = args.restart
    if restart is not None and str(restart) == "auto":
        restart = latest_snapshot(args.out / "snapshots")
    if restart is None:
        if "cluster" not in pd.read_csv(args.data, nrows=0).columns:
            raise ValueError(f"{args.data} has no 'cluster' column; make it with IO_Improvements/MakeAllClusters.py")
        stars: Stars = serial.load_subset(args.data, np.random.default_rng(args.seed))
        cluster_of: IntArray = pd.read_csv(args.data, usecols=["cluster"])["cluster"].to_numpy(dtype=np.int64)
        return stars, cluster_of, np.arange(stars.count, dtype=np.int64), 0, str(args.data)

    header, rows = ci.read_snapshot(restart)
    if header["version"] != SNAPSHOT_VERSION or int(header["columns"]) != SNAPSHOT_COLUMNS:
        raise ValueError(f"{restart} is a version {header['version']:g} snapshot with {header['columns']:g} "
                         f"columns; restarting needs version {SNAPSHOT_VERSION:g} (written by AllStarsRun.py)")
    step: int = int(header["step"])
    if abs(header["sim_time"] - step * args.dt) > 1e-9 * max(1.0, abs(header["sim_time"])):
        raise ValueError(f"{restart} is at t = {header['sim_time']:g} after {step} steps, which is not "
                         f"{step} × --dt {args.dt:g}; restart with the dt of the first segment")
    n: int = len(rows)
    sptypes, guessed = decode_classes(rows[:, 10])
    stars = Stars(positions=np.ascontiguousarray(rows[:, 0:3]), velocities=np.ascontiguousarray(rows[:, 3:6]),
                  masses=rows[:, 6].copy(), members=np.rint(rows[:, 9]).astype(np.int64),
                  owner=np.arange(n, dtype=np.int64), sptypes=sptypes, sptype_guessed=guessed)
    return (stars, np.rint(rows[:, 7]).astype(np.int64), np.rint(rows[:, 8]).astype(np.int64), step,
            str(restart))


def load_start(args: argparse.Namespace, world: MPI.Comm, perf: Perf) -> Start:
    """Rank 0 reads the start state; every rank gets it by Bcast (as ClusterImplementation.load_clusters)."""
    rank: int = world.Get_rank()
    stars: Optional[Stars] = None
    cluster_of: Optional[IntArray] = None
    ids: Optional[IntArray] = None
    step: int = 0
    source: str = ""
    error: Optional[str] = None
    with perf.time("load"):
        if rank == 0:
            try:
                stars, cluster_of, ids, step, source = read_start(args)
                error = ci.check_cluster_ids(cluster_of, world.Get_size(), args.clusters)
            except Exception as exc:  # tell the other ranks instead of leaving them waiting
                error = f"{type(exc).__name__}: {exc}"

    with perf.time("distribute"):
        error = world.bcast(error, root=0)
        if error is not None:
            if rank == 0:
                print(f"Could not start: {error}", file=sys.stderr)
            raise SystemExit(1)
        n, step, source = world.bcast((stars.count, step, source) if rank == 0 else None, root=0)
        if rank != 0:
            stars = Stars(positions=np.empty((n, 3), dtype=np.float64),
                          velocities=np.empty((n, 3), dtype=np.float64),
                          masses=np.empty(n, dtype=np.float64), members=np.empty(n, dtype=np.int64),
                          owner=np.empty(n, dtype=np.int64), sptypes=np.empty(n, dtype="<U1"),
                          sptype_guessed=np.empty(n, dtype=np.bool_))
            cluster_of = np.empty(n, dtype=np.int64)
            ids = np.empty(n, dtype=np.int64)
        assert stars is not None and cluster_of is not None and ids is not None
        if rank == 0:
            stars.positions = np.ascontiguousarray(stars.positions)
            stars.velocities = np.ascontiguousarray(stars.velocities)
        for array in (stars.positions, stars.velocities, stars.masses, stars.members, stars.owner,
                      cluster_of, ids):
            world.Bcast(array, root=0)
        stars.sptypes, stars.sptype_guessed = world.bcast(
            (stars.sptypes, stars.sptype_guessed) if rank == 0 else None, root=0)
    return Start(stars=stars, cluster_of=cluster_of, ids=ids, step=step, source=source)


# ---------------------------------------------------------------- merging with star ids

class MergeLog:
    """<out>/merges/cluster_<k>.csv: step, star_id, into_id for every star that merged into another."""

    def __init__(self, folder: Path, cluster_id: int, active: bool, start_step: int) -> None:
        self.path: Path = folder / f"cluster_{cluster_id:05d}.csv"
        self.active: bool = active  # only the cluster's first rank writes
        self.written: int = 0
        if not active:
            return
        if start_step == 0 or not self.path.exists():
            self.path.write_text("step,star_id,into_id\n")
        else:  # restarted: steps after the snapshot are done again, so their merges are written again
            log: pd.DataFrame = pd.read_csv(self.path)
            log[log["step"] <= start_step].to_csv(self.path, index=False)

    def write(self, step: int, absorbed: IntArray, into: IntArray) -> None:
        if not self.active or len(absorbed) == 0:
            return
        with open(self.path, "a") as handle:
            handle.writelines(f"{step},{a},{b}\n" for a, b in zip(absorbed.tolist(), into.tolist()))
        self.written += len(absorbed)


def merge_cluster(state: "pi.ParallelState", my_pairs: List[Pair], ids: IntArray, comm: MPI.Comm,
                  perf: Perf, step: int, log: MergeLog) -> Tuple["pi.ParallelState", IntArray]:
    """Collective (cluster): ClusterImplementation.cluster_merge, plus the star ids and the merge log."""
    with perf.time("merge"):
        all_pairs: List[Pair] = [pair for rank_pairs in comm.allgather(my_pairs) for pair in rank_pairs]
        perf.comm_bytes += (len(all_pairs) - len(my_pairs)) * 16
        assert state.positions is not None  # still current: gathered by this step's force pass
        velocities: FloatArray = np.empty((state.count, 3), dtype=np.float64)
        pi.allgather_rows(comm, state.my_velocities, velocities, state.blocks, perf)
        full: Stars = Stars(positions=state.positions, velocities=velocities, masses=state.masses,
                            members=state.members, owner=state.owner,
                            sptypes=state.sptypes, sptype_guessed=state.sptype_guessed)
        merged: Stars = serial.merge_stars(full, all_pairs)
        labels: IntArray = serial.group_close_stars(full.count, all_pairs)  # the groups merge_stars used
        new_ids: IntArray = np.full(merged.count, NO_ID, dtype=np.int64)
        np.minimum.at(new_ids, labels, ids)  # a merged star keeps the smallest id of its members
        absorbed: BoolArray = ids != new_ids[labels]
        log.write(step, ids[absorbed], new_ids[labels[absorbed]])
        return pi.state_from_stars(merged, comm), new_ids


def cluster_step(state: "pi.ParallelState", ids: IntArray, layout: ci.ClusterLayout,
                 exchanger: ci.StepExchanger, gather: ci.PositionGather, my_code: Optional[int],
                 args: argparse.Namespace, perf: Perf, step: int, log: MergeLog
                 ) -> Tuple["pi.ParallelState", IntArray, int, int, Optional[ci.ClusterSummaries]]:
    """ClusterImplementation.cluster_step with star ids: the same order, the same collectives."""
    comm: MPI.Comm = layout.comm
    n_before: int = state.count
    accelerations, my_pairs = ci.cluster_accelerations(state, comm, gather, args, perf)
    summaries: Optional[ci.ClusterSummaries] = None
    has_pairs: bool = False
    if my_code is not None:  # collective (world): stop requests + merge check + far-field summaries
        code: int = exchanger(state, my_code, len(my_pairs), perf)
        if code != pi.STOP_NONE:
            return state, ids, 0, code, None  # stop before anything moves
        summaries = exchanger.summaries
        has_pairs = exchanger.pairs_in_my_cluster > 0
    while has_pairs:  # per cluster, as in ClusterImplementation
        state, ids = merge_cluster(state, my_pairs, ids, comm, perf, step, log)
        accelerations, my_pairs = ci.cluster_accelerations(state, comm, gather, args, perf)
        has_pairs = pi.close_pairs_anywhere(comm, my_pairs, perf)
    far: Optional[FloatArray] = ci.far_field_accelerations(state, layout, summaries, args, perf)
    start_time: float = time.perf_counter()
    if far is not None:
        accelerations += far
    state.my_velocities += accelerations * args.dt
    state.my_positions += state.my_velocities * args.dt
    ci.record(perf, "integrate", start_time)
    return state, ids, n_before - state.count, pi.STOP_NONE, summaries


# ---------------------------------------------------------------- command line

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="All Gaia stars, one cluster per rank, run in segments that restart from snapshots.")
    parser.add_argument("--data", type=Path, required=True,
                        help="CSV with a 'cluster' column from MakeAllClusters.py (read only for a fresh start)")
    parser.add_argument("--restart", type=Path, default=None,
                        help="Snapshot to continue from, or 'auto': the newest one in <out>/snapshots "
                             "(a fresh start from --data when there is none). Default: fresh start")
    parser.add_argument("--out", type=Path, default=Path("allstars"),
                        help="Folder for snapshots/, merges/ and segments/ (default: allstars)")
    parser.add_argument("--steps", type=serial.positive_int, default=10_000,
                        help="Total number of steps of the whole run, over all segments (default: 10000)")
    parser.add_argument("--snapshot-every", type=serial.positive_int, default=100, metavar="K",
                        help="Snapshot every K steps (and before the first step); default: 100")
    parser.add_argument("--quick", action="store_true", help="Stop this segment after at most 15 s")
    parser.add_argument("--time-limit", type=serial.non_negative_float, default=None, metavar="SECONDS",
                        help="Time limit of this segment (program start to end); keep it below the walltime")
    parser.add_argument("--dt", type=float, default=0.01, help="Time step in pc/(km/s) (default: 0.01)")
    parser.add_argument("--softening", type=serial.non_negative_float, default=0.01,
                        help="Softening length in pc (default: 0.01)")
    parser.add_argument("--merge-radius", type=serial.non_negative_float, default=0.01,
                        help="Stars closer than this (pc) merge; 0 turns merging off (default: 0.01)")
    parser.add_argument("--seed", type=int, default=serial.DEFAULT_SEED,
                        help="Seed for the random classes of stars without one (fresh start only)")
    parser.add_argument("--tile-rows", type=ci_non_negative_int, default=0, metavar="K",
                        help="Force kernel rows per tile; 0 = automatic (default), 1 = the v1 kernel")
    parser.add_argument("--clusters", type=serial.positive_int, default=None, metavar="C",
                        help="Expected number of clusters (default: take it from the file)")
    parser.add_argument("--far-field", choices=("monopole", "off"), default="monopole",
                        help="Pull between clusters (default: monopole)")
    parser.add_argument("--theta-max", type=serial.non_negative_float, default=ci.DEFAULT_THETA_MAX,
                        help=f"Count steps where a cluster pair's theta is above this (default: {ci.DEFAULT_THETA_MAX:g})")
    parser.add_argument("--stop-check-every", type=serial.positive_int, default=1, metavar="K",
                        help="Only used with no merging and no far field (default: 1)")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Name in results.csv (default: allstars_C<C>_p<P>_from<step>)")
    parser.add_argument("--results", type=Path, default=serial.DEFAULT_RESULTS_PATH,
                        help=f"CSV that gets one row per segment (default: {serial.DEFAULT_RESULTS_PATH})")
    parser.add_argument("--no-results", action="store_true", help="Don't write to the results file")
    args = parser.parse_args()
    args.plot, args.plot_iter = False, None  # build_results_row reads these
    return args


def ci_non_negative_int(value: str) -> int:
    n: int = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("must be 0 or larger")
    return n


# ---------------------------------------------------------------- main

def main() -> None:
    args: argparse.Namespace = parse_args()
    world: MPI.Comm = MPI.COMM_WORLD.Clone()
    rank: int = world.Get_rank()
    size: int = world.Get_size()
    is_root: bool = rank == 0
    run_started: datetime = datetime.now()
    program_start: float = time.perf_counter()
    perf: Perf = Perf()
    mode, time_limit = serial.run_mode(args)

    start: Start = load_start(args, world, perf)
    if start.step >= args.steps:
        if is_root:
            print(f"{start.source} is at step {start.step}, already at or past --steps {args.steps}; nothing to do")
            print(f"SEGMENT_END step={start.step} target={args.steps} stop=finished")
        world.Free()
        return

    n_start: int = start.stars.count
    n_clusters: int = int(start.cluster_of.max()) + 1
    rows_by_cluster: List[IntArray] = [np.nonzero(start.cluster_of == k)[0] for k in range(n_clusters)]
    ranks_per_cluster: int = size // n_clusters
    cluster_id: int = rank // ranks_per_cluster
    layout: ci.ClusterLayout = ci.ClusterLayout(n_clusters=n_clusters, ranks_per_cluster=ranks_per_cluster,
                                                cluster_id=cluster_id,
                                                comm=world.Split(color=cluster_id, key=rank))
    state: "pi.ParallelState" = pi.state_from_stars(ci.stars_of_cluster(start.stars, rows_by_cluster[cluster_id]),
                                                    layout.comm)
    ids: IntArray = start.ids[rows_by_cluster[cluster_id]].copy()  # every rank of the cluster has all of them
    hosts_by_cluster: Optional[List[List[str]]] = ci.cluster_hosts(layout, world)  # collective
    if args.run_name is None:
        args.run_name = f"allstars_C{n_clusters}_p{size}_from{start.step}"

    snapshot_dir: Path = args.out / "snapshots"
    if is_root:
        for folder in (snapshot_dir, args.out / "merges", args.out / "segments"):
            folder.mkdir(parents=True, exist_ok=True)
        assert hosts_by_cluster is not None
        sizes: List[int] = [len(r) for r in rows_by_cluster]
        hosts: List[str] = sorted({h for hs in hosts_by_cluster for h in hs})
        print(f"MPI: {size} ranks = {n_clusters} cluster(s) × {ranks_per_cluster} ranks on {len(hosts)} host(s): "
              f"{', '.join(hosts)}")
        print(f"Start: step {format_thousands(start.step)} from {start.source}; {format_thousands(n_start)} stars, "
              f"{min(sizes):,}-{max(sizes):,} per cluster; target {format_thousands(args.steps)} steps")
        print(f"Mode: {mode} (time limit {time_limit:.0f} s); far field: {args.far_field}; "
              f"merge radius {args.merge_radius} pc; kernel tile rows: {args.tile_rows or 'auto'}; "
              f"snapshots every {args.snapshot_every} steps in {snapshot_dir}/")
        spread: List[int] = [k for k, h in enumerate(hosts_by_cluster) if len(h) > 1]
        if spread:
            print(f"WARNING: {len(spread)} cluster(s) run on more than one host")
    world.Barrier()  # the folders exist before anyone writes in them
    log: MergeLog = MergeLog(args.out / "merges", cluster_id, layout.is_leader, start.step)
    del start.stars  # every rank keeps only its cluster from here on

    deadline: float = program_start + time_limit * (1 - serial.FINISH_RESERVE_FRACTION)
    stop_request = pi.ParallelStopRequest(rank)
    stop_request.install()
    stop_reason: str = "finished"
    steps_done: int = start.step  # the global step of the current state

    use_far_field: bool = args.far_field == "monopole" and n_clusters > 1
    exchange_every_step: bool = use_far_field or args.merge_radius > 0
    check_every: int = 1 if exchange_every_step else args.stop_check_every
    theta_log: Optional[ci.ThetaLog] = ci.ThetaLog(limit=args.theta_max) if use_far_field and is_root else None
    far_interactions: int = 0

    def my_stop_code() -> int:
        code: int = pi.STOP_INTERRUPTED if stop_request.requested else pi.STOP_NONE
        if is_root:
            expected_step_time: float = perf.step_times[-1] if perf.step_times else 0.0
            if time.perf_counter() + expected_step_time * check_every > deadline:
                code = max(code, pi.STOP_TIME_LIMIT)
        return code

    exchanger: ci.StepExchanger = ci.StepExchanger(layout, world, with_summaries=use_far_field)
    gather: ci.PositionGather = ci.PositionGather()
    snapshots_written: int = 0
    snapshot_bytes: int = 0

    def take_snapshot(step: int) -> None:
        nonlocal snapshots_written, snapshot_bytes
        start_time: float = time.perf_counter()
        snapshot_bytes += write_snapshot(snapshot_dir, state, ids, layout, world, step, step * args.dt)
        snapshots_written += 1
        ci.record(perf, "io", start_time)

    if start.step == 0:
        take_snapshot(0)  # frame 0 of the flow; a restart's own snapshot already exists

    world.Barrier()  # start the step clock together
    try:
        for i in range(start.step + 1, args.steps + 1):
            step_start: float = time.perf_counter()
            has_exchange: bool = exchange_every_step or (i - 1) % check_every == 0
            state, ids, n_merged, code, summaries = cluster_step(
                state, ids, layout, exchanger, gather, my_stop_code() if has_exchange else None,
                args, perf, i, log)
            if code != pi.STOP_NONE:
                stop_reason = pi.STOP_REASONS[code]
                break
            if i % args.snapshot_every == 0:
                take_snapshot(i)  # collective (world); in the time of this step, as in ClusterImplementation
            perf.step_times.append(time.perf_counter() - step_start)
            if theta_log is not None and summaries is not None:
                theta_log.add(summaries.theta(), i)
            steps_done = i
            if use_far_field:
                far_interactions += state.my_count * (n_clusters - 1)
            if n_merged > 0 and layout.is_leader:
                print(f"Step {format_thousands(i)}: cluster {cluster_id}: {n_merged} star(s) merged, "
                      f"{format_thousands(state.count)} left")
    finally:
        stop_request.restore()

    # Checkpoint: the next segment starts exactly where this one stopped
    checkpoint: bool = steps_done > start.step and steps_done % args.snapshot_every != 0
    if checkpoint:
        take_snapshot(steps_done)

    with perf.time("output"):
        final, final_cluster_of = ci.gather_world_state(state, layout, world, rows_by_cluster, n_start, perf)
    # Per rank, for the segment file: where it ran, its time per section and its memory
    per_rank_vector: FloatArray = np.array(
        [perf.totals.get(s, 0.0) for s in ("forces", "communication", "sync", "merge", "integrate",
                                           "far_field", "io")] + [serial.peak_memory_mb(), float(state.count)],
        dtype=np.float64)
    per_rank: Optional[list] = world.gather((MPI.Get_processor_name(), per_rank_vector), root=0)
    merges_logged: int = world.reduce(log.written, op=MPI.SUM, root=0)
    combined, extra = ci.reduce_cluster_perf(world, perf, layout, args, hosts_by_cluster,  # collective
                                             far_interactions, theta_log)
    layout.comm.Free()
    world.Free()
    if not is_root:
        return

    # ---- world rank 0 only from here
    assert combined is not None and final is not None and final_cluster_of is not None and per_rank is not None
    iterations: int = steps_done - start.step
    simulation_time: float = float(sum(combined.step_times))
    if stop_reason != "finished":
        print(f"Stopped ({stop_reason}) at step {format_thousands(steps_done)} of {format_thousands(args.steps)}, "
              f"{time.perf_counter() - program_start:.1f} s into a {time_limit:.0f} s limit"
              + (f"; checkpoint snapshot at step {steps_done}" if checkpoint else ""))
    print(f"Stars: {format_thousands(n_start)} at the start of this segment, {format_thousands(final.count)} "
          f"now ({format_thousands(merges_logged)} merged away in this segment)")
    print(f"Total momentum: {np.round(serial.total_momentum(final), 8)} M_sun·km/s; mean distance to the "
          f"centre of mass {serial.mean_distance_to_centre_of_mass(final):.3f} pc")
    if theta_log is not None:
        print(f"Far field: largest theta {theta_log.largest:.3f}, above {args.theta_max:g} in "
              f"{theta_log.steps_over} of {iterations} steps")
    print(f"Segment: steps {start.step + 1}-{steps_done} ({iterations} steps, "
          f"{iterations * args.dt * serial.MYR_PER_TIME_UNIT:.3f} Myr) in {simulation_time:.2f} s "
          f"({simulation_time / max(iterations, 1) * 1000:.2f} ms/step, slowest rank)")
    io_s: float = float(combined.totals["io"])
    print(f"Snapshots: {snapshots_written} written, {snapshot_bytes / 1e6:.1f} MB, {io_s:.2f} s "
          f"({io_s / max(simulation_time, 1e-12) * 100:.2f} % of the step time)")

    job: str = os.environ.get("LSB_JOBID", "local")
    segment_file: Path = args.out / "segments" / f"segment_{start.step:07d}_{steps_done:07d}_{job}.npz"
    np.savez(segment_file,
             steps=np.arange(start.step + 1, steps_done + 1, dtype=np.int64),
             step_time_s=np.array(combined.step_times, dtype=np.float64),
             rank_host=np.array([h for h, _ in per_rank]),
             rank_values=np.array([v for _, v in per_rank]),
             rank_value_names=np.array(["forces_s", "communication_s", "sync_s", "merge_s", "integrate_s",
                                        "far_field_s", "io_s", "peak_memory_mb", "stars_at_end"]),
             start_step=start.step, end_step=steps_done, target_steps=args.steps, stop_reason=stop_reason,
             n_clusters=n_clusters, n_ranks=size, stars_start=n_start, stars_end=final.count,
             total_time_s=time.perf_counter() - program_start, job=job,
             load_s=float(combined.totals["load"]), distribute_s=float(combined.totals["distribute"]))
    print(f"Saved per-step and per-rank timing to {segment_file}")

    row: Dict[str, Value] = serial.build_results_row(
        args=args, perf=combined, run_started=run_started, total_time=time.perf_counter() - program_start,
        simulation_time=simulation_time, iterations=iterations, n_stars_start=n_start, stars=final,
        stop_reason=stop_reason, implementation="mpi", n_ranks=size,
        n_threads=int(os.environ.get("OMP_NUM_THREADS", "1") or 1),
        load_imbalance=float(extra["load_imbalance"]))
    row.update(extra)
    row.update({"completed": steps_done >= args.steps, "segment_start_step": start.step,
                "segment_end_step": steps_done, "target_steps": args.steps, "restart_from": start.source,
                "snapshot_every": args.snapshot_every, "snapshot_method": "mpiio",
                "snapshots_written": snapshots_written, "snapshot_bytes": snapshot_bytes,
                "end_simulated_myr": steps_done * args.dt * serial.MYR_PER_TIME_UNIT})
    serial.print_performance_summary(row)
    print(f"  communication {float(row['communication_time_s']):8.3f} s · sync {float(row['sync_time_s']):.3f} s · "
          f"far field {float(row['far_field_time_s']):.3f} s · io {io_s:.3f} s · "
          f"load imbalance (forces max/mean) {float(row['load_imbalance']):.3f}")
    if not args.no_results:
        serial.append_results(args.results, row)
        print(f"Added run '{row['run_name']}' to {args.results}")
    print(f"SEGMENT_END step={steps_done} target={args.steps} stop={stop_reason}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        print(f"[rank {MPI.COMM_WORLD.Get_rank()}] unhandled error:", file=sys.stderr)
        traceback.print_exc()
        sys.stderr.flush()
        MPI.COMM_WORLD.Abort(1)
