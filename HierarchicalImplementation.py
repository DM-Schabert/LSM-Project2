"""v3: the ring over NODES instead of over ranks (plan: Hierarchical_Ring_Plan_v1.md).

Same physics, same command line (plus --hier and --fake-node-size) and the same
results.csv columns as ParallelImplementation.py. The kernel, the merge, the
loader and the stop logic are borrowed from there (checked at import), so the
only thing that differs between the variants is how the positions travel.
ParallelImplementation.py itself is not changed.

Why (the short version; the plan has the numbers):
    * In the flat ring (v2) every one of the P - 1 rounds crosses the network,
      and every round pays a fixed overhead (posting, Waitall, Python) of
      ~10-30 us. At our N (100-4 800) that overhead, times P - 1, is the cost.
    * So: fewer rounds. Ranks on one node share memory, so a collective INSIDE
      the node is cheap, and only one slice per rank has to cross between
      nodes. A ring over the k nodes needs k rounds instead of P - 1.

Two extra communicators, made once:
    node     the ranks on one node (Split_type(COMM_TYPE_SHARED)), or with
             --fake-node-size R groups of R consecutive ranks (laptops).
    column   rank l of every node (Split(color=l, key=node)), as a periodic
             1-D Cartesian communicator: Shift(0, 1) gives the counterpart on
             the previous / next node. This communicator IS the pairing.

Variants (--hier):
    none       v1: one Allgatherv of all positions over all ranks. The same
               path as ParallelImplementation.py, inside this program, so the
               timings compare one change at a time.
    allgather  v3a: the same Allgatherv split in two. A column Allgatherv
               (network) gives each rank its counterparts' slices, a node
               Allgatherv (shared memory) shares them, a copy puts the rows in
               star order. Every rank still holds all N positions and runs the
               v1 kernel, so the result is BIT-IDENTICAL to v1.
    ring       v3b: no rank holds all positions. Round 0 builds the own
               node's block with a node Allgatherv. Then a column ring: each
               rank forwards its slice of the current node block to its
               counterpart on the next node (Isend/Irecv, overlapped with the
               compute on the current block), and a node Allgatherv builds the
               next node's block. k rounds, k - 1 over the network. Forces are
               summed block by block, so it matches v1 to a tolerance.
    shm        v3c: v3b with the node Allgatherv replaced by an MPI-3 shared
               memory window (two node-block buffers per node). Ranks write
               their own slice, and receive their counterpart's slice, straight
               into the shared block; one node Barrier per round makes the
               whole block visible. One copy per node instead of one per rank.

Placement: the node's block is one contiguous range of stars only if every
node has the same number of ranks and its ranks are consecutive (rank r on
node r // R; LSF span[ptile=24] with block mapping). This is checked at start
and every rank stops with a message if it doesn't hold.

Usage:
    mpirun -np 48 python3 HierarchicalImplementation.py --hier ring --data ... --tile-rows 0
    mpirun -np 8 python3 HierarchicalImplementation.py --hier shm --fake-node-size 4 ...   # laptop: 2 "nodes"
On one (real) node, k = 1: every variant is v1 with extra steps. Compare on >= 2 nodes.

Timing sections as in v1: communication = all position traffic of the force
evaluation (column + node, barriers included), forces = the kernel.
"""

import argparse
import os
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from mpi4py import MPI

import SerialImplementation as serial
import ParallelImplementation as par
from SerialImplementation import FloatArray, IntArray, Pair, Perf, Stars, Value

# What we borrow from v1. Checked here, so a change in ParallelImplementation.py
# gives one clear message instead of an error halfway through a job.
_BORROWED = ("load_and_distribute", "state_from_stars", "allgather_rows", "gather_full_state",
             "block_accelerations", "close_pairs_anywhere", "agree_on_stop", "ParallelStopRequest",
             "cpu_model", "save_final_state", "STOP_NONE", "STOP_INTERRUPTED", "STOP_TIME_LIMIT",
             "STOP_REASONS", "non_negative_int", "ParallelState")
_missing = [name for name in _BORROWED if not hasattr(par, name)]
if _missing:
    raise ImportError(f"ParallelImplementation.py no longer has: {', '.join(_missing)}")

ParallelState = par.ParallelState
BYTES_PER_ROW: int = 3 * 8
COLUMN_TAG: int = 11
SECTIONS: Tuple[str, ...] = ("load", "distribute", "communication", "forces", "merge",
                             "integrate", "sync", "output")
VARIANT_NAMES: Dict[str, str] = {"none": "hier_none_v1", "allgather": "hier_allgather",
                                 "ring": "hier_ring", "shm": "hier_shm"}


# ---------------------------------------------------------------- node layout (made once)

class PlacementError(Exception):
    pass


@dataclass
class Layout:
    node: MPI.Comm          # ranks on my node
    column: MPI.Cartcomm    # rank `local` of every node, periodic 1-D
    left: int               # column rank (= node index) I receive from
    right: int              # column rank I send to
    n_nodes: int            # k
    per_node: int           # R
    node_index: int         # n
    local: int              # l
    fake: bool

    def free(self) -> None:
        self.column.Free()
        self.node.Free()


def make_layout(comm: MPI.Comm, fake_node_size: int) -> Layout:
    """Collective: node and column communicators, after checking the placement on every rank."""
    rank, size = comm.Get_rank(), comm.Get_size()
    if fake_node_size > 0:
        node: MPI.Comm = comm.Split(color=rank // fake_node_size, key=rank)
    else:
        node = comm.Split_type(MPI.COMM_TYPE_SHARED, key=rank)
    node_ranks: List[int] = node.allgather(rank)
    sizes: List[int] = comm.allgather(node.Get_size())

    problem: str = ""
    if node_ranks != list(range(node_ranks[0], node_ranks[0] + len(node_ranks))):
        problem = f"node of rank {rank} holds ranks {node_ranks}, which are not consecutive"
    elif len(set(sizes)) != 1:
        problem = f"nodes have different numbers of ranks: {sorted(set(sizes))}"
    problems: List[str] = [p for p in comm.allgather(problem) if p]
    if problems:  # every rank gets the same list, so every rank stops
        node.Free()
        raise PlacementError(problems[0] + ". Use whole nodes with block placement "
                             "(LSF: span[ptile=24]), or --fake-node-size R with P a multiple of R.")

    per_node: int = sizes[0]
    node_index: int = rank // per_node
    local: int = rank % per_node
    assert node.Get_rank() == local
    column_plain: MPI.Comm = comm.Split(color=local, key=node_index)
    column: MPI.Cartcomm = column_plain.Create_cart([size // per_node], periods=[True], reorder=False)
    column_plain.Free()
    assert column.Get_rank() == node_index
    left, right = column.Shift(0, 1)
    return Layout(node=node, column=column, left=left, right=right, n_nodes=size // per_node,
                  per_node=per_node, node_index=node_index, local=local, fake=fake_node_size > 0)


# ---------------------------------------------------------------- per-N tables (rebuilt after a merge)

@dataclass
class NodeBlocks:
    """Where every node's and every rank's stars are, for the current N.

    Counts and offsets are in doubles (3 per star) where they go to MPI, in
    rows where they index arrays. Built once per N, so the per-step path
    makes no lists.
    """
    n_stars: int
    node_rows: IntArray                 # (k,) stars per node
    node_start: IntArray                # (k,) first star of each node
    slice_rows: IntArray                # (k, R) stars of rank (m, l)
    slice_off: IntArray                 # (k, R) row of rank (m, l) inside its node's block
    node_counts: List[List[int]]        # [m] -> node Allgatherv counts (doubles) for node m's block
    node_displs: List[List[int]]
    # v3a only
    column_counts: List[int]            # my column: one slice per node (doubles)
    column_displs: List[int]
    column_rows: int                    # rows I hold after the column Allgatherv
    gather_counts: List[int]            # node Allgatherv of the column buffers (doubles)
    gather_displs: List[int]
    star_of_row: IntArray               # row of the gathered buffer -> star index

    @classmethod
    def build(cls, blocks: "par.Blocks", layout: Layout) -> "NodeBlocks":
        k, r = layout.n_nodes, layout.per_node
        counts: IntArray = np.asarray(blocks.counts, dtype=np.int64).reshape(k, r)
        displs: IntArray = np.asarray(blocks.displs, dtype=np.int64).reshape(k, r)
        node_rows: IntArray = counts.sum(axis=1)
        node_start: IntArray = displs[:, 0].copy()
        slice_off: IntArray = displs - node_start[:, np.newaxis]
        node_counts = [[int(c) * 3 for c in counts[m]] for m in range(k)]
        node_displs = [[int(d) * 3 for d in slice_off[m]] for m in range(k)]

        l: int = layout.local
        mine: IntArray = counts[:, l]                       # my column's slice on every node
        column_counts = [int(c) * 3 for c in mine]
        column_displs = [int(d) * 3 for d in np.concatenate([[0], np.cumsum(mine)[:-1]])]
        per_local: IntArray = counts.sum(axis=0)            # rows each local rank holds after the column step
        gather_counts = [int(c) * 3 for c in per_local]
        gather_displs = [int(d) * 3 for d in np.concatenate([[0], np.cumsum(per_local)[:-1]])]
        # gathered rows come ordered by local rank, then node: map them back to star order
        star_of_row: IntArray = np.concatenate(
            [np.arange(displs[m, ll], displs[m, ll] + counts[m, ll]) for ll in range(r) for m in range(k)]
        ).astype(np.int64) if blocks.counts.sum() > 0 else np.zeros(0, dtype=np.int64)
        return cls(n_stars=int(blocks.counts.sum()), node_rows=node_rows, node_start=node_start,
                   slice_rows=counts, slice_off=slice_off, node_counts=node_counts, node_displs=node_displs,
                   column_counts=column_counts, column_displs=column_displs, column_rows=int(mine.sum()),
                   gather_counts=gather_counts, gather_displs=gather_displs, star_of_row=star_of_row)


# ---------------------------------------------------------------- the exchange

class Exchange:
    """Owns the layout, the per-N tables and the buffers of one variant."""

    def __init__(self, variant: str, layout: Layout) -> None:
        self.variant: str = variant
        self.layout: Layout = layout
        self.tables: Optional[NodeBlocks] = None
        self.buffers: Tuple[FloatArray, FloatArray] = (np.empty((0, 3)), np.empty((0, 3)))
        self.column_buf: FloatArray = np.empty((0, 3))
        self.gather_buf: FloatArray = np.empty((0, 3))
        self.slice_buf: FloatArray = np.empty((0, 3))
        self.window: Optional[MPI.Win] = None
        self.shared: Optional[np.ndarray] = None   # (2, rows, 3) view of the node's window
        self.last_buffer: int = 1                  # shm: buffer the previous step ended on

    @property
    def keeps_all_positions(self) -> bool:
        return self.variant in ("none", "allgather")

    def tables_for(self, state: ParallelState) -> NodeBlocks:
        if self.tables is None or self.tables.n_stars != state.count:
            self.tables = NodeBlocks.build(state.blocks, self.layout)
            rows: int = int(self.tables.node_rows.max())
            if self.variant == "allgather":
                self.column_buf = np.empty((self.tables.column_rows, 3), dtype=np.float64)
                self.gather_buf = np.empty((state.count, 3), dtype=np.float64)
            elif self.variant == "ring":
                self.buffers = (np.empty((rows, 3)), np.empty((rows, 3)))
                self.slice_buf = np.empty((int(self.tables.slice_rows.max()), 3))
            elif self.variant == "shm" and (self.shared is None or self.shared.shape[1] < rows):
                self._allocate_window(rows)  # N only shrinks (merges), so this happens once
        return self.tables

    # -------- v3c window
    def _allocate_window(self, rows: int) -> None:
        self._free_window()
        node: MPI.Comm = self.layout.node
        rows = max(rows, 1)
        nbytes: int = 2 * rows * 3 * 8 if node.Get_rank() == 0 else 0
        self.window = MPI.Win.Allocate_shared(nbytes, 8, comm=node)
        buf, _ = self.window.Shared_query(0)
        self.shared = np.ndarray(buffer=buf, dtype=np.float64, shape=(2, rows, 3))
        self.window.Lock_all(MPI.MODE_NOCHECK)

    def _sync_node(self) -> None:
        """Make every rank's writes to the shared block visible to the whole node."""
        assert self.window is not None
        self.window.Sync()
        self.layout.node.Barrier()
        self.window.Sync()

    def _free_window(self) -> None:
        if self.window is not None:
            self.window.Unlock_all()
            self.window.Free()
            self.window, self.shared = None, None

    def free(self) -> None:
        self._free_window()
        self.layout.free()

    # -------- the force evaluation of each variant
    def accelerations(self, state: ParallelState, comm: MPI.Comm, args: argparse.Namespace,
                      perf: Perf) -> Tuple[FloatArray, List[Pair]]:
        """Collective: forces on the own block from all N stars."""
        if self.variant in ("none", "allgather"):
            assert state.positions is not None
            with perf.time("communication"):
                if self.variant == "none":
                    par.allgather_rows(comm, state.my_positions, state.positions, state.blocks, perf)
                else:
                    self._two_level_allgather(state, perf)
            start, stop = state.my_range
            with perf.time("forces"):
                if args.tile_rows == 1:  # the v1 kernel: bit-identical to serial and v1
                    result = serial.compute_accelerations(
                        state.positions, state.masses, args.softening, args.merge_radius, start, stop)
                else:
                    result = par.block_accelerations(state.positions[start:stop], start, state.positions,
                                                     state.masses, 0, args.softening, args.merge_radius,
                                                     args.tile_rows)
        else:
            result = self._node_ring(state, args, perf)
        perf.interactions += state.my_count * (state.count - 1)
        return result

    def _two_level_allgather(self, state: ParallelState, perf: Perf) -> None:
        """v3a: column Allgatherv (network), node Allgatherv (shared memory), reorder into star order."""
        t: NodeBlocks = self.tables_for(state)
        lay: Layout = self.layout
        lay.column.Allgatherv(state.my_positions, [self.column_buf, t.column_counts, t.column_displs, MPI.DOUBLE])
        lay.node.Allgatherv(self.column_buf, [self.gather_buf, t.gather_counts, t.gather_displs, MPI.DOUBLE])
        assert state.positions is not None
        state.positions[t.star_of_row] = self.gather_buf
        perf.comm_bytes += (state.count - state.my_count) * BYTES_PER_ROW

    def _node_ring(self, state: ParallelState, args: argparse.Namespace,
                   perf: Perf) -> Tuple[FloatArray, List[Pair]]:
        """v3b / v3c: k rounds, each against one node's whole block."""
        t: NodeBlocks = self.tables_for(state)
        lay: Layout = self.layout
        k, l = lay.n_nodes, lay.local
        shm: bool = self.variant == "shm"
        my_start, _ = state.my_range
        accelerations: FloatArray = np.zeros((state.my_count, 3), dtype=np.float64)
        pairs: List[Pair] = []

        # Round 0: my own node's block
        m: int = lay.node_index
        with perf.time("communication"):
            if shm:
                assert self.shared is not None
                cur: int = 1 - self.last_buffer  # not the buffer anyone may still be reading
                off: int = int(t.slice_off[m, l])
                self.shared[cur, off:off + state.my_count] = state.my_positions
                self._sync_node()
                current: FloatArray = self.shared[cur]
            else:
                current, upcoming = self.buffers
                lay.node.Allgatherv(state.my_positions, [current, t.node_counts[m], t.node_displs[m], MPI.DOUBLE])
            perf.comm_bytes += (int(t.node_rows[m]) - state.my_count) * BYTES_PER_ROW

        for round_ in range(k):
            last: bool = round_ == k - 1
            m_next: int = (m - 1) % k
            n_in: int = int(t.slice_rows[m_next, l])
            requests: List[MPI.Request] = []
            if not last:  # pass my slice of this block on, while computing with it
                with perf.time("communication"):
                    out0: int = int(t.slice_off[m, l])
                    send: FloatArray = current[out0:out0 + int(t.slice_rows[m, l])]
                    if shm:
                        assert self.shared is not None
                        in0: int = int(t.slice_off[m_next, l])
                        recv: FloatArray = self.shared[1 - cur, in0:in0 + n_in]
                    else:
                        recv = self.slice_buf[:n_in]
                    requests = [lay.column.Irecv(recv, source=lay.left, tag=COLUMN_TAG),
                                lay.column.Isend(send, dest=lay.right, tag=COLUMN_TAG)]
            with perf.time("forces"):
                rows: int = int(t.node_rows[m])
                j0: int = int(t.node_start[m])
                block_acc, block_pairs = par.block_accelerations(
                    state.my_positions, my_start, current[:rows], state.masses[j0:j0 + rows], j0,
                    args.softening, args.merge_radius, args.tile_rows)
                accelerations += block_acc
                pairs.extend(block_pairs)
            if not last:
                with perf.time("communication"):
                    MPI.Request.Waitall(requests)
                    if shm:
                        self._sync_node()  # all slices are in, and nobody reads the old block any more
                        cur = 1 - cur
                        assert self.shared is not None
                        current = self.shared[cur]
                    else:
                        lay.node.Allgatherv(self.slice_buf[:n_in],
                                            [upcoming, t.node_counts[m_next], t.node_displs[m_next], MPI.DOUBLE])
                        current, upcoming = upcoming, current
                    perf.comm_bytes += int(t.node_rows[m_next]) * BYTES_PER_ROW
                m = m_next
        if shm:
            self.last_buffer = cur
        return accelerations, pairs


# ---------------------------------------------------------------- step and merge (as v1)

def merge(state: ParallelState, my_pairs: List[Pair], comm: MPI.Comm, exchange: Exchange,
          perf: Perf) -> ParallelState:
    """Collective: v1's merge path. The ring variants keep no full positions, so gather them first."""
    with perf.time("merge"):
        all_pairs: List[Pair] = [pair for rank_pairs in comm.allgather(my_pairs) for pair in rank_pairs]
        if state.positions is not None:
            positions: FloatArray = state.positions  # current: gathered by this step's force pass
        else:
            positions = np.empty((state.count, 3), dtype=np.float64)
            par.allgather_rows(comm, state.my_positions, positions, state.blocks, perf)
        velocities: FloatArray = np.empty((state.count, 3), dtype=np.float64)
        par.allgather_rows(comm, state.my_velocities, velocities, state.blocks, perf)
        full: Stars = Stars(positions=positions, velocities=velocities, masses=state.masses,
                            members=state.members, owner=state.owner,
                            sptypes=state.sptypes, sptype_guessed=state.sptype_guessed)
        merged: Stars = serial.merge_stars(full, all_pairs)
        return par.state_from_stars(merged, comm, keep_all_positions=exchange.keeps_all_positions)


def step(state: ParallelState, comm: MPI.Comm, exchange: Exchange, args: argparse.Namespace,
         perf: Perf) -> Tuple[ParallelState, int]:
    """One time step, in v1's order: forces -> (merge -> forces)* -> kick -> drift."""
    n_before: int = state.count
    accelerations, my_pairs = exchange.accelerations(state, comm, args, perf)
    if args.merge_radius > 0:
        while par.close_pairs_anywhere(comm, my_pairs, perf):
            state = merge(state, my_pairs, comm, exchange, perf)
            accelerations, my_pairs = exchange.accelerations(state, comm, args, perf)
    with perf.time("integrate"):
        state.my_velocities += accelerations * args.dt
        state.my_positions += state.my_velocities * args.dt
    return state, n_before - state.count


# ---------------------------------------------------------------- results

def reduce_perf(comm: MPI.Comm, perf: Perf, args: argparse.Namespace,
                layout: Layout) -> Tuple[Optional[Perf], Dict[str, Value]]:
    """Collective: v1's reduction (max per section, sums of counters) plus the layout columns."""
    totals: FloatArray = np.array([perf.totals.get(s, 0.0) for s in SECTIONS], dtype=np.float64)
    t_max, t_min, t_sum = (np.empty_like(totals) for _ in range(3))
    comm.Reduce(totals, t_max, op=MPI.MAX, root=0)
    comm.Reduce(totals, t_min, op=MPI.MIN, root=0)
    comm.Reduce(totals, t_sum, op=MPI.SUM, root=0)
    steps: FloatArray = np.array(perf.step_times, dtype=np.float64)
    steps_max: FloatArray = np.empty_like(steps)
    comm.Reduce(steps, steps_max, op=MPI.MAX, root=0)
    counters: IntArray = np.array([perf.interactions, perf.comm_bytes], dtype=np.int64)
    counters_sum: IntArray = np.empty_like(counters)
    comm.Reduce(counters, counters_sum, op=MPI.SUM, root=0)
    memory: FloatArray = np.array([serial.peak_memory_mb()], dtype=np.float64)
    memory_max: FloatArray = np.empty_like(memory)
    comm.Reduce(memory, memory_max, op=MPI.MAX, root=0)
    hosts: Optional[List[str]] = comm.gather(MPI.Get_processor_name(), root=0)
    if comm.Get_rank() != 0:
        return None, {}

    combined: Perf = Perf()
    combined.totals = defaultdict(float, {s: float(v) for s, v in zip(SECTIONS, t_max)})
    combined.calls = perf.calls
    combined.step_times = steps_max.tolist()
    combined.interactions = int(counters_sum[0])
    combined.comm_bytes = int(counters_sum[1])
    t_mean: FloatArray = t_sum / comm.Get_size()
    i_forces: int = SECTIONS.index("forces")
    assert hosts is not None
    extra: Dict[str, Value] = {
        "load_imbalance": float(t_max[i_forces] / t_mean[i_forces]) if t_mean[i_forces] > 0 else 1.0,
        "n_nodes": len(set(hosts)),
        "hosts": ";".join(sorted(set(hosts))),
        "cpu_model": par.cpu_model(),
        "decomposition": VARIANT_NAMES[args.hier],
        "kernel_tile_rows": args.tile_rows,
        "peak_memory_mb": float(memory_max[0]),
        "lsb_jobid": os.environ.get("LSB_JOBID", ""),
        "hier_node_groups": layout.n_nodes,
        "hier_ranks_per_node": layout.per_node,
        "hier_fake_nodes": layout.fake,
        "hier_rounds_per_force": layout.n_nodes if args.hier in ("ring", "shm") else 1,
    }
    for s, mn, mean in zip(SECTIONS, t_min, t_mean):
        if s in ("load", "output"):
            continue
        extra[f"{s}_time_min_s"] = float(mn)
        extra[f"{s}_time_mean_s"] = float(mean)
    extra["sync_time_s"] = float(t_max[SECTIONS.index("sync")])
    extra["distribute_time_s"] = float(t_max[SECTIONS.index("distribute")])
    return combined, extra


# ---------------------------------------------------------------- per-step trace (--trace)

# What each rank records per step. "sync" includes the stop check before the step;
# "step" is the step clock (as in results.csv), "wall" also covers the stop check.
TRACE_SECTIONS: Tuple[str, ...] = ("forces", "communication", "sync", "merge", "integrate")
TRACE_COLUMNS: Tuple[str, ...] = TRACE_SECTIONS + ("step", "wall")


def save_trace(comm: MPI.Comm, rows: List[List[float]], args: argparse.Namespace, layout: Layout) -> None:
    """Collective: gather every rank's (steps, columns) times to rank 0 and save them as .npz.

    Every rank did the same number of steps (they stop together), so the
    arrays stack into (ranks, steps, columns). Seconds.
    """
    mine: FloatArray = np.ascontiguousarray(np.array(rows, dtype=np.float64).reshape(-1, len(TRACE_COLUMNS)))
    everyone: Optional[FloatArray] = (np.empty((comm.Get_size(),) + mine.shape, dtype=np.float64)
                                      if comm.Get_rank() == 0 else None)
    comm.Gather(mine, everyone, root=0)
    hosts: Optional[List[str]] = comm.gather(MPI.Get_processor_name(), root=0)
    if comm.Get_rank() == 0:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.trace, times=everyone, columns=np.array(TRACE_COLUMNS), hosts=np.array(hosts),
                 ranks_per_node=layout.per_node, variant=VARIANT_NAMES[args.hier], data=str(args.data),
                 tile_rows=args.tile_rows)
        print(f"Saved the per-step trace ({everyone.shape[0]} ranks x {everyone.shape[1]} steps) to {args.trace}")


# ---------------------------------------------------------------- command line and main

def parse_args() -> argparse.Namespace:
    """v1's options (same names and defaults, no plotting) plus --hier and --fake-node-size."""
    p = argparse.ArgumentParser(description="v3: hierarchical (node-level) ring for the direct-summation "
                                            "N-body simulation. Run with mpirun on whole nodes.")
    p.add_argument("--hier", choices=("none", "allgather", "ring", "shm"), default="ring",
                   help="none: v1 Allgatherv; allgather: v3a two-level Allgatherv (bit-identical to v1); "
                        "ring: v3b ring over nodes; shm: v3c ring over nodes with a shared-memory node block "
                        "(default: ring)")
    p.add_argument("--fake-node-size", type=par.non_negative_int, default=0, metavar="R",
                   help="Treat each R consecutive ranks as one node (laptop tests). 0 = real nodes (default)")
    p.add_argument("--data", type=Path, default=serial.DEFAULT_DATA_PATH)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--time-limit", type=serial.non_negative_float, default=None, metavar="SECONDS")
    p.add_argument("--steps", type=serial.positive_int, default=5_000)
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--softening", type=serial.non_negative_float, default=0.01)
    p.add_argument("--merge-radius", type=serial.non_negative_float, default=0.01)
    p.add_argument("--seed", type=int, default=serial.DEFAULT_SEED)
    p.add_argument("--save-final", type=Path, default=None)
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--results", type=Path, default=serial.DEFAULT_RESULTS_PATH)
    p.add_argument("--no-results", action="store_true")
    p.add_argument("--stop-check-every", type=serial.positive_int, default=1, metavar="K")
    p.add_argument("--tile-rows", type=par.non_negative_int, default=1, metavar="K")
    p.add_argument("--trace", type=Path, default=None, metavar="FILE.npz",
                   help="Save every rank's time per section for every step (for analyse_trace.py). "
                        "Costs one list append per step")
    args = p.parse_args()
    args.plot, args.plot_iter = False, None  # build_results_row expects them
    return args


def main() -> None:
    args: argparse.Namespace = parse_args()
    comm: MPI.Comm = MPI.COMM_WORLD.Clone()
    rank, size = comm.Get_rank(), comm.Get_size()
    is_root: bool = rank == 0
    if args.fake_node_size and size % args.fake_node_size:
        if is_root:
            print(f"--fake-node-size {args.fake_node_size} doesn't divide {size} ranks", file=sys.stderr)
        raise SystemExit(1)
    try:
        layout: Layout = make_layout(comm, args.fake_node_size)
    except PlacementError as exc:
        if is_root:
            print(f"Placement check failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
    exchange: Exchange = Exchange(args.hier, layout)

    run_started: datetime = datetime.now()
    program_start: float = time.perf_counter()
    perf: Perf = Perf()
    mode, time_limit = serial.run_mode(args)
    hosts: Optional[List[str]] = comm.gather(MPI.Get_processor_name(), root=0)
    if is_root:
        assert hosts is not None
        rounds: str = (f"{layout.n_nodes} rounds per force evaluation, {layout.n_nodes - 1} over the network"
                       if args.hier in ("ring", "shm") else "1 gather per force evaluation")
        print(f"MPI: {size} ranks on {len(set(hosts))} host(s); {layout.n_nodes} "
              f"{'fake ' if layout.fake else ''}node(s) of {layout.per_node} ranks")
        print(f"Variant: {VARIANT_NAMES[args.hier]} ({rounds}); kernel tile rows: {args.tile_rows or 'auto'}")
        print(f"Mode: {mode} (time limit {time_limit:.0f} s, at most {args.steps} steps)")
        if layout.n_nodes == 1 and args.hier != "none":
            print("Note: only one node, so this variant is v1 with extra steps")

    state: ParallelState = par.load_and_distribute(args, comm, perf)
    n_original: int = state.count
    if not exchange.keeps_all_positions:
        state.positions = None
    if is_root:
        print(f"Loaded {n_original} stars from {args.data}")

    deadline: float = program_start + time_limit * (1 - serial.FINISH_RESERVE_FRACTION)
    stop_request = par.ParallelStopRequest(rank)
    stop_request.install()
    stop_reason: str = "finished"
    steps_done: int = 0
    trace_rows: Optional[List[List[float]]] = [] if args.trace is not None else None
    comm.Barrier()
    try:
        for i in range(1, args.steps + 1):
            if trace_rows is not None:  # section totals before this step (stop check included)
                before: List[float] = [perf.totals[s] for s in TRACE_SECTIONS]
                trace_start: float = time.perf_counter()
            if (i - 1) % args.stop_check_every == 0:  # as v1: outside the step clock
                my_code: int = par.STOP_INTERRUPTED if stop_request.requested else par.STOP_NONE
                if is_root:
                    expected: float = perf.step_times[-1] if perf.step_times else 0.0
                    if time.perf_counter() + expected * args.stop_check_every > deadline:
                        my_code = max(my_code, par.STOP_TIME_LIMIT)
                code: int = par.agree_on_stop(comm, my_code, perf)
                if code != par.STOP_NONE:
                    stop_reason = par.STOP_REASONS[code]
                    break
            step_start: float = time.perf_counter()
            state, n_merged = step(state, comm, exchange, args, perf)
            perf.step_times.append(time.perf_counter() - step_start)
            if trace_rows is not None:
                trace_rows.append([perf.totals[s] - b for s, b in zip(TRACE_SECTIONS, before)]
                                  + [perf.step_times[-1], time.perf_counter() - trace_start])
            steps_done = i
            if n_merged > 0 and is_root:
                print(f"Iteration {i}: {n_merged} star(s) merged, {state.count} left")
    finally:
        stop_request.restore()

    simulation_time: float = float(sum(perf.step_times))
    with perf.time("output"):
        final: Stars = par.gather_full_state(state, comm, perf)
    combined, extra = reduce_perf(comm, perf, args, layout)
    if trace_rows is not None:
        save_trace(comm, trace_rows, args, layout)  # collective
    exchange.free()
    comm.Free()
    if not is_root:
        return

    assert combined is not None
    simulation_time = float(sum(combined.step_times))
    if stop_reason != "finished":
        print(f"Stopped early ({stop_reason}) after {steps_done} of {args.steps} steps")
    print(f"Stars: {n_original} at start, {final.count} at end")
    print(f"Simulated {steps_done} steps in {simulation_time:.2f} s "
          f"({simulation_time / max(steps_done, 1) * 1000:.3f} ms/step, slowest rank)")
    if args.save_final is not None:
        par.save_final_state(final, args.save_final)
        print(f"Saved final state to {args.save_final}")
    total_time: float = time.perf_counter() - program_start
    row: Dict[str, Value] = serial.build_results_row(
        args=args, perf=combined, run_started=run_started, total_time=total_time,
        simulation_time=simulation_time, iterations=steps_done,
        n_stars_start=n_original, stars=final, stop_reason=stop_reason,
        implementation="mpi", n_ranks=size,
        n_threads=int(os.environ.get("OMP_NUM_THREADS", "1") or 1),
        load_imbalance=float(extra["load_imbalance"]))
    row.update(extra)
    serial.print_performance_summary(row)
    print(f"  communication {float(row['communication_time_s']):8.3f} s (slowest rank) · "
          f"sync {float(row['sync_time_s']):.3f} s")
    if not args.no_results:
        serial.append_results(args.results, row)
        print(f"Added run '{row['run_name']}' to {args.results}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        # One rank failing would leave the others waiting in the next collective.
        print(f"[rank {MPI.COMM_WORLD.Get_rank()}] unhandled error:", file=sys.stderr)
        traceback.print_exc()
        sys.stderr.flush()
        MPI.COMM_WORLD.Abort(1)