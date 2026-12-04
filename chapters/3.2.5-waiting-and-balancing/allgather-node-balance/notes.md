# Allgatherv node-balance sweep — 24+8 through 16+16

## Research question

**With 32 MPI ranks on the same two compute nodes, how does the distribution of ranks between nodes affect `MPI_Allgatherv` time and whole-timestep performance?**

This follows up on the group's C3 `v1-tile` result at **N=5,000, P=32**: median **2,289.62 µs per timestep** in the communication phase, versus **471.37 µs at P=48**. That is a *previous observation*, not a prediction for these new jobs; changes in node placement, node speed and collective selection are plausible explanations, not proven ones.

## What stays untouched

- Reuses an **unmodified snapshot of the group's updated** `ParallelImplementation.py` (provided in the 28 Nov repository ZIP) with `--decomposition allgather --tile-rows 0 --merge-radius 0` (v1-tile). No changes to the team's main code, job scripts, `communication/` folder or root `results.csv`.
- Optional isolated microbenchmark calls the **same unmodified snapshot's** `ParallelImplementation.allgather_rows()` without reimplementing it.
- All scripts, snapshots, logs, rankfiles, CSVs and figures are **contained in `chapters/3.2.5-waiting-and-balancing/allgather-node-balance/`**. The HPC root's older `ParallelImplementation.py` is **never overwritten or imported** for this study.
- HPC queue: **`hpcintro`**, same module versions as the team's `batch.sh`.

## Exact design

Reserve **48 slots on exactly two 24-core nodes**, then use only **32 MPI ranks** in *each* test. Open MPI v5 rankfiles pin every rank to an explicit logical core. For example:

```text
rank 0=node-A slot=0
...
rank 23=node-A slot=23
rank 24=node-B slot=0
...
rank 31=node-B slot=7
```

This is the **24+8** case. The other cases use the same rule with the split moved one rank at a time.

| Node A | Node B | Total ranks | Number of tests |
|---:|---:|---:|---:|
| 24, 23, 22, 21, 20, 19, 18, 17, 16 | 8, 9, 10, 11, 12, 13, 14, 15, 16 | 32 always | **9 placements** |

**Controls:** Same two physical hosts **within each job**, fixed rank count, same input data and per-rank star ownership, same `Allgatherv` implementation, same NumPy kernel, same timestep count, same 1-thread-per-rank setting. The rankfile changes which physical node hosts a rank, **not** which stars the rank owns. It is an experiment on physical process placement, not star-count load balancing.

The job runs **nine placement probes first**, and refuses to benchmark if it finds wrong host counts, a rank on the wrong host, or overlapping CPU affinities. The actual mappings are saved in `out/placement_<JOBID>.json`, and the rankfiles under `out/rankfiles_<JOBID>/`.

Measurements:

- **N = 5000**: 100 timesteps, **4 repetitions per placement** (primary application experiment).
- **N = 1000**: 300 timesteps, **4 repetitions per placement** (secondary comparison).
- **Optional microbenchmark**: 200 separately timed calls to the team's original `allgather_rows()` per N and placement; 20 untimed warm-ups. Barrier and MAX reduction are *outside* the timer.
- The application measurements run in **alternating forward / reverse order** across repetitions to reduce temporal drift (24+8 → 16+16, then 16+16 → 24+8).
- Every run has its own log. Results remain in `out/simulation_<JOBID>.csv`. Analysis uses **median across application repetitions**, with min/max range.

**Important limitation:** The nine configurations share a fixed rank-number order (low ranks first on node A). Differences may involve which collective tree paths cross nodes as well as how many ranks are on each node. A non-linear graph would **not by itself prove** that Open MPI changed algorithms. Node-to-node comparisons need a new job on other physical nodes to assess reproducibility.

## 1. Install safely

Extract the ZIP into the **root of your local clone**, creating the directory:

```text
LSM-Project2/
├── ParallelImplementation.py      ← unchanged
├── gaia_subsets/                 ← unchanged
└── chapters/3.2.5-waiting-and-balancing/allgather-node-balance/       ← new only
    ├── run_experiment.py
    ├── check_placement.py
    ├── microbenchmark.py
    ├── analyze.py
    ├── reference_code/                 ← exact copies of updated group source, unchanged
    │   ├── ParallelImplementation.py
    │   └── SerialImplementation.py
    ├── jobs/compare_placements.lsf
    ├── logs/
    ├── out/
    └── plots/
```

If you have the **previous two-placement ZIP** already, replace *only the contents of `chapters/3.2.5-waiting-and-balancing/allgather-node-balance/`* with these updated files; leave the main repository files alone. Existing results from the earlier version, if any, should be backed up first.

Local PowerShell from the repository root:

```powershell
scp -r .\allgather_node_balance s225141@login1.hpc.dtu.dk:~/courses/02616_LSM/gaia/
```

If an older folder already exists on HPC, `scp -r` may copy into a nested directory instead of merging predictably. **Check** `ls chapters/3.2.5-waiting-and-balancing/allgather-node-balance/run_experiment.py` after copying. If updating an existing folder, copy just the files using VS Code remote or carefully target that directory.

## 2. Run on HPC

From the repository root:

```bash
cd ~/courses/02616_LSM/gaia
mkdir -p chapters/3.2.5-waiting-and-balancing/allgather-node-balance/logs chapters/3.2.5-waiting-and-balancing/allgather-node-balance/out
python3 chapters/3.2.5-waiting-and-balancing/allgather-node-balance/run_experiment.py --dry-run
ls -lh gaia_subsets/gaia_nearest_{1000,5000}.csv
bsub < chapters/3.2.5-waiting-and-balancing/allgather-node-balance/jobs/compare_placements.lsf
bjobs
```

The **dry run** does not need MPI or modules: it prints the planned rankfile mappings and commands, using placeholder hostnames when outside LSF. It does **not** run the experiment.

The LSF job requests **48 slots with `span[ptile=24]`** and has a **30-minute job limit**. The preflight requires an actual 24+24 allocation on two distinct nodes; otherwise it stops without collecting timings. The syntax follows DTU's LSF guidance (the earlier `span[hosts=2]` was rejected at submission). If the scheduler cannot provide two entire nodes, it will remain pending; do **not** bypass this allocation requirement or oversubscribe nodes.

### After the job

```bash
bjobs -a | tail -10
ls -lt chapters/3.2.5-waiting-and-balancing/allgather-node-balance/logs/balance_*.out
cat chapters/3.2.5-waiting-and-balancing/allgather-node-balance/logs/balance_<JOBID>.out
python3 chapters/3.2.5-waiting-and-balancing/allgather-node-balance/analyze.py
```

Expect the LSF `.out` to contain **nine `VERIFIED ...` lines**, followed by `COMPLETE N=...` for the simulations. If the job fails on mapping, inspect `logs/<JOBID>/probe_A*_B*.log`; **do not use incomplete/unverified measurements**.

The analyzer saves:

- `out/summary.csv` — median per-step communication (mean rank and slowest rank separately), force, total timestep, min/max across repeats.
- `out/micro_summary.csv` — standalone median and IQR per placement, if enabled.
- `plots/node_balance_job<JOBID>_N5000.png` and `_N1000.png` — performance vs distribution, with min/max across application repetitions.
- `plots/micro_job<JOBID>_N5000.png` and `_N1000.png` — standalone `Allgatherv` samples, if enabled.

Copy results into **local VS Code PowerShell**:

```powershell
scp -r s225141@login1.hpc.dtu.dk:~/courses/02616_LSM/gaia/chapters/3.2.5-waiting-and-balancing/allgather-node-balance/out/. .\allgather_node_balance\out\
scp -r s225141@login1.hpc.dtu.dk:~/courses/02616_LSM/gaia/chapters/3.2.5-waiting-and-balancing/allgather-node-balance/plots/. .\allgather_node_balance\plots\
```

## 3. Interpretation

- **Gradual drop in time as 24+8 approaches 16+16:** evidence that placement imbalance (or a correlated placement effect) matters.
- **Abrupt jump or non-monotonic trend:** suggests a more complicated interaction, but cannot alone identify the MPI internal collective algorithm.
- **No consistent trend:** uneven rank counts by themselves probably do not explain the old C3 anomaly.
- **Standalone vs application differ:** consider contention during the force kernel, MPI synchronisation, and differences in measurement definitions.

For fair comparison to C3, use `communication_time_mean_s / iterations × 10^6`: **mean rank** communication time per step. The script also displays the slowest-rank phase time and whole timestep. Phase maxima need not add to overall simulation time.

**No conclusion should be drawn until rank placement probes succeed and repetitions are complete.**

## Compatibility note (28 Nov 2026)

The HPC root `ParallelImplementation.py` shown in the user's directory listing was about 33 KB and dated 11 November: an older group implementation without `--decomposition` or `--tile-rows`. This experiment therefore keeps byte-for-byte copies of the updated 58 KB `ParallelImplementation.py` and matching `SerialImplementation.py` in `reference_code/`, drawn from the uploaded `LSM-Project2zip.zip`. These are **not modified forks** and are used by both the application and isolated microbenchmark. The original HPC root files stay untouched.

For a quick check before submitting on HPC:

```bash
python3 chapters/3.2.5-waiting-and-balancing/allgather-node-balance/reference_code/ParallelImplementation.py --help | grep -E "decomposition|tile-rows"
grep -n "span" chapters/3.2.5-waiting-and-balancing/allgather-node-balance/jobs/compare_placements.lsf
```
