# v3: a ring over nodes instead of over ranks (plan, 29 Nov 2026)

Goal: make the ring cheaper on several nodes, measured one change at a time against v1 with the same timing setup (`baseline.sh` / `time.sh`). No clusters: one set of N stars spread over every rank, as in v1 and v2.

## Status (29 Nov)

- **Implemented** in `code/HierarchicalImplementation.py`: all four variants (`--hier none | allgather | ring | shm`), plus `--fake-node-size R` for laptops. `ParallelImplementation.py` is unchanged.
- **New tools:** `code/compare_final.py` (compare two `--save-final` CSVs; `--exact` for bit-identical) and `code/validate_hier.sh` (LSF job, 48 ranks on 2 real nodes: v1 reference + every variant, compared).
- **`time.sh`:** new `--program hier`; the variant goes after `--`, e.g. `./time.sh 480 "48" --program hier -- --hier ring`.
- **`baseline.sh`:** new blocks `hier` (2 nodes: v1, v2, then the four v3 variants at N = 4 800, 480, 100; 18 jobs) and `hier96` (4 nodes, N = 4 800 and 480; 12 jobs).
- **Local validation (MPICH, fake nodes), 80 comparisons, all PASSED:**
  - Layouts P:R = 1:1, 4:1, 4:2, 4:4, 6:2, 6:3, 8:2, 8:4.
  - Data: 300 stars without merging; 80 stars merging partway (from step 10, down to 9 stars); 5 stars on 6–8 ranks (N < P); 1 000 stars tiled (`--tile-rows 0`); `--tile-rows 7` with merges.
  - `--hier none` and `--hier allgather` (v3a): **bit-identical to v1** in every case, tiled ones included.
  - `--hier ring` (v3b) and `--hier shm` (v3c): identical to each other, the same merges and the same `merged_from` as v1. Usually ≤ 1e-15 relative; at most 1.3e-11 (velocity, the merge-heavy case at P = 6, R = 2).
  - Also checked: one node (R = P) is bit-identical, as expected (one round); the time limit stops cleanly; a layout that doesn't fit stops every rank with a message; the results row has the new columns.
- **Next, on the HPC:**
  1. `./baseline.sh probe` (do 2-node jobs start?);
  2. `bsub < validate_hier.sh` (first test on real nodes, with the team's current `ParallelImplementation.py`);
  3. `./baseline.sh hier`, then `./time.sh --summary 4800 / 480 / 100`.
- **Note:** the local tests used the project's copy of `ParallelImplementation.py`. The new file checks at import that everything it borrows from there still exists (the same functions `ClusterImplementation.py` uses, plus `load_and_distribute` and `save_final_state`). If the team's version has changed them, it stops with a list of what's missing.

## The logic behind it

**How the flat ring (v2) behaves on several nodes**
- In every round, every rank sends at the same time. With block placement (rank r on node r // 24), only the hops 23 → 24 and 47 → 0 cross the network, but they are used in **all** P − 1 rounds, each time with a different block. At P = 48 that is 47 network hops per force evaluation, not one.
- Delays spread one rank per round: rank 0 can only forward in round s + 1 what it received in round s. After a few rounds every rank is paced by the slowest hop, so round time ≈ max(compute per block, slowest hop).
- **Timesteps can't overlap.** Step t + 1 needs the positions of all N stars at t + 1, and each block only has them once its owner has finished every round of step t. The ring lets a rank get about one round ahead of its neighbours and no more. Computing several steps at once would mean using old positions, which changes the method.

**Where the time goes**
- Compute per round grows as (N/P)² (block × block). The message grows only as N/P (24 bytes per star). Bigger blocks hide communication more easily.
- Example: N = 10 000 on 48 ranks gives 208 stars per block, 6.2 ms of compute per round (7 M interactions/s, untiled), against ~2.5 µs for the 5 KB message (assuming ~2 µs latency, ~10 GB/s; not measured on our cluster). **At large N the network is not the problem**, provided the overlap really happens.
- At small N the cost is **fixed overhead per round**: posting `Irecv`/`Isend`, slicing, `Waitall`, timing and the Python around them. `exchange_bench.py` measured that wrapper overhead at ~10–30 µs per call at 24 ranks.
- Crossover with ~20 µs per round: (N/P)² / 7·10⁶ = 20 µs, so N/P ≈ 12 and N ≈ 570 at P = 48. At N = 1 000 the overhead adds about a third to each round. A faster kernel makes it worse: 4× faster (tiled) moves the crossover to N ≈ 1 100.
- Our N values (100–4 800) sit around that crossover, which fits the laptop result at N = 1 000: ring 39.8 against allgather 32.6 ms/step.
- **So the lever is the number of rounds, not the network.**

**The hierarchical ring**
- Two extra communicators:
  - **node communicator** (`Split_type(COMM_TYPE_SHARED)`): the 24 ranks on one node;
  - **column communicator** (`Split(color=local_rank, key=node_index)`): rank l of every node. This communicator *is* the pairing. Inside it, a rank's number is its node index, and `Create_cart([k], periods=[True])` + `Shift(0, 1)` gives the ring neighbours exactly as in v2. No table of pairings is needed.
- Within a node, a collective builds the node's whole block (shared memory, no network). Between nodes, each rank passes only its own slice to its counterpart on the next node, so the message sizes on the network stay as in v2.
- No tally or "ping" is needed: a collective returns on a rank only once that rank has the complete result, and `Waitall` gives the same guarantee for the ring messages.
- Rounds per step: **k** (own node + k − 1 visiting nodes) instead of P − 1. Rounds over the network: **k − 1**. At k = 2: 2 rounds (1 over the network) against 47.
- Price: each rank holds its own node's block and the visiting one, 2N/k positions against 2N/P for the flat ring, i.e. **24× more** (ranks per node). At k = 2 that is all N stars, the same as v1. MPI-3 shared memory brings it back to one copy per node. In practice memory isn't binding: N = 100 000 is 2.4 MB of positions, and direct summation runs out of time (N²) long before memory.
- On one node (k = 1) every v3 variant is v1 with extra steps. **All comparisons need at least 2 nodes.**

## The variants (one change each)

| Variant | Run with | What changes | Check against v1 |
|---|---|---|---|
| v1 | `--program parallel` | baseline, every rank gets all N positions by one `Allgatherv` | — |
| v1 in v3 | `--program hier -- --hier none` | v1's path inside the new program: separates the program from the communication | **bit-identical** (done) |
| v2 | `--program parallel -- --decomposition ring` | flat ring over all P ranks | tolerance |
| v3a | `--hier allgather` | the `Allgatherv` split in two: column `Allgatherv` of own slices (network), then node `Allgatherv` (shared memory), then a reorder copy. Still all N positions on every rank, same v1 kernel. | **bit-identical** (done) |
| v3b | `--hier ring` | v3a's column `Allgatherv` replaced by a column ring with overlap: k rounds, each one node's block at a time, built by a node `Allgatherv` | tolerance (done) |
| v3c | `--hier shm` | v3b with the node `Allgatherv` replaced by an MPI-3 shared-memory window: ranks write and receive straight into one array per node, then a node barrier (one per round) | same as v3b (done) |

- v3a may show no gain: Open MPI often already splits its `Allgatherv` by node internally. That is still a result, and it isolates what the ring adds in v3b.
- v3b should beat v2 at small N (2 rounds instead of 47). Whether it beats v1 is the open question.

## Implementation notes

- `HierarchicalImplementation.py` has its own `main`, the same as v1's (stop check outside the step clock, merge loop, timing sections, results row), and borrows the kernel, merge, loader and stop logic from `ParallelImplementation.py`. Only the position traffic differs between variants.
- **Placement check:** a node's block is one contiguous range of stars only if each node's ranks are consecutive and every node has the same number of ranks. Checked at start through the node communicator; every rank stops cleanly if it doesn't hold.
- **v3c buffers:** two node-block buffers in one shared window per node, allocated once (merges only shrink N). Each step starts on the buffer the previous step did *not* end on, so one barrier per round is enough: nobody is still reading the buffer being written.
- The node `Allgatherv` in v3b is not overlapped with compute; the column messages are (`Isend`/`Irecv` posted before the kernel).
- Results columns: `decomposition` = `hier_none_v1` / `hier_allgather` / `hier_ring` / `hier_shm`, plus `hier_node_groups`, `hier_ranks_per_node`, `hier_fake_nodes`, `hier_rounds_per_force`. Timing section `communication` = all position traffic (column, node, barriers); `forces` = the kernel.

## Timing runs on the HPC (after the 2-node probe passes)

- `./baseline.sh hier`: N = 4 800, 480, 100 on 48 ranks (largest first), tiled kernel and merge radius 0.001 as in the other `time.sh` runs. `./baseline.sh hier96` on 4 nodes if the probe allows.
- Report per variant: ms/step, `comm us`, rounds per force evaluation, peak memory.

## After this

- **Does the overlap really happen?** Large messages switch from the eager protocol to rendezvous. Without MPI calls during the NumPy kernel, the transfer may not start until `Waitall`. Test: v2 and v3b at large N with and without overlap, and if needed an `MPI.Request.Testall` between kernel tiles.
- `Iallgatherv` for the node step in v3b, so it overlaps with compute too.
