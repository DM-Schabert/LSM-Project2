# Gaia N-body with MPI: code and measurements

Code and raw data for our report in 02616 Large-Scale Modelling, Project 2.
The programs simulate stars from the Gaia catalogue by direct summation (every star pulls on every other star).
They run in parallel with MPI (mpi4py) on the DTU cluster.

**How this folder is ordered.** Every measured number in the report comes from one folder in `chapters/`.
The folder name starts with the section number.
So if you read a number in Section 3.2.1, open `chapters/3.2.1-message-cost/`.
There you find the job script that made the data, the raw output and the script that turns it into the table or figure.
Each chapter folder has a short `notes.md` with the details.

## Layout

```
README.md                      this file
SerialImplementation.py        serial program (the reference)
ParallelImplementation.py      MPI program: Allgather, ring, 2D grid, tiled kernel
HierarchicalImplementation.py  two-level schemes (ring over nodes, shared memory) and load balancing
GaiaSubsetSelection.py         makes the star subsets in gaia_subsets/
PhysicsValidation.py           physics tests of the code (Section 2.6)
compare_final.py               compares two final states (used by the validation jobs)
analyse_trace.py               time per rank from a --trace file (Section 3.2.5)
TestBalanceMeasure.py          checks how the load balancer measures speed (no MPI)
batch.sh, submit.sh            LSF job for one simulation run, and a helper that submits it with settings
time.sh, baseline.sh           steps in 300 s at several rank counts, and the baseline runs
requirements.txt               Python packages
gaia_cleaned.csv               cleaned Gaia catalogue (input)
gaia_subsets/                  nearest and random subsets, 2 to 20,000 stars
results.csv, serial.csv        one line per run, written by the programs
isoeff/                        weak scaling: the largest number of stars that fits in 300 s (Section 3.1.1)
plotting-scripts/              general plots from results.csv
chapters/                      one folder per report section: job scripts, raw data, analysis
other/                         earlier work that the report does not use
```

## Run it

Run every command from this root folder.
On the DTU cluster, load the modules as in `batch.sh`.
On a laptop, `pip install -r requirements.txt` is enough for small runs.

```bash
# 1,000 stars, 4 ranks, 100 steps, Allgather
mpirun -np 4 python3 ParallelImplementation.py --data gaia_subsets/gaia_nearest_1000.csv --steps 100 --decomposition allgather

# the same with the serial program
python3 SerialImplementation.py --data gaia_subsets/gaia_nearest_1000.csv --steps 100
```

The job scripts are LSF scripts. Submit them from this root folder with `bsub < path/to/script.sh`.
Some jobs write a new output folder into the root folder, for example `bigN_<jobid>/`.
The outputs we used in the report are already sorted into the chapter folders.

## Where the numbers of each section come from

All folders below are in `chapters/`.

| Section | Folder | What is in it | Run it again |
| --- | --- | --- | --- |
| 2.1 Data and subsets | `2.1-data-and-subsets/` | notebook that picks the subsets, plots of three subsets | `python3 GaiaSubsetSelection.py --n 1000 5000 --save --no-show` |
| 2.2 One time step, 2.5 Load balancing | none | these sections describe the code in the root folder | |
| 2.3 Communication strategies | `2.3-communication-strategies/` | page that explains the 2D grid | `--decomposition allgather`, `ring` or `2d` in `ParallelImplementation.py`, `--hier` in `HierarchicalImplementation.py` |
| 2.4 Clusters | `2.4-clusters/` | cluster programs, cluster runs (`runs/`) | `python3 chapters/2.4-clusters/MakeClusters.py --clusters 1 --n 480` |
| 2.6 Validation | `2.6-validation/` | MPI against serial (`validate.sh`, `out/`), two-level schemes (`hierarchical/`), physics tests (`physics/`) | `bsub < chapters/2.6-validation/validate.sh`, `bsub < chapters/2.6-validation/hierarchical/validate_hier.sh`, `bsub < chapters/2.6-validation/physics/PhysicsValidation.sh` |
| 2.7 Measurements | `2.7-measurement-setup/` | hardware of the nodes (`node_info/`), profiles (`profiles/`) | `bash chapters/2.7-measurement-setup/NodeInfo.sh`, `bsub < chapters/2.7-measurement-setup/ProfileJob.sh` |
| 3.1.1 Strong and weak scaling | `3.1.1-scaling/` and `isoeff/` in the root | strong scaling and Amdahl fit; largest number of stars in 300 s (`isoeff/results.html`) | `bash chapters/3.1.1-scaling/run_all.sh`, then `python3 chapters/3.1.1-scaling/amdahl_analysis.py`; `./isoeff/start.sh v1 --merge-radius 0.001` |
| 3.1.2 Memory, I/O and merges | `3.1.2-memory-io-merges/` | memory and I/O probes | `bsub < chapters/3.1.2-memory-io-merges/memory_batch.sh`, then `python3 chapters/3.1.2-memory-io-merges/make_page.py` |
| 3.2.1 Cost of a message | `3.2.1-message-cost/` | ping-pong and exchange benchmarks with fits | `bsub < chapters/3.2.1-message-cost/bench_1node.sh` and `bench_2nodes.sh`, then `python3 chapters/3.2.1-message-cost/analyse_bench.py` |
| 3.2.2 Fewer rounds | `3.2.2-rounds/` | Allgather, rings and 2D grid compared; five-minute runs (`five-minute-runs/`) | `python3 chapters/3.2.2-rounds/make_page.py` (reads `results.csv`) |
| 3.2.3 A cheaper call | `3.2.3-cheaper-calls/` | MPI data type benchmark (`data-types/`), five-minute runs with Allgather and shared memory; Allgather algorithms are in `3.2.5-waiting-and-balancing/allgather-node-balance/algorithm_study/` | `cd chapters/3.2.3-cheaper-calls/data-types && bsub < jobs/benchmark.lsf` |
| 3.2.4 Overlap | `3.2.4-overlap/` | overlap benchmark, five-minute runs with the blocking ring | `bsub < chapters/3.2.4-overlap/overlap_batch.sh`, then `python3 chapters/3.2.4-overlap/make_page.py` |
| 3.2.5 Waiting and load balancing | `3.2.5-waiting-and-balancing/` | time per rank with and without balancing (`balance-runs/`), placement of ranks on nodes (`allgather-node-balance/`) | `bsub < chapters/3.2.5-waiting-and-balancing/balance_job.sh`, `bsub < chapters/3.2.5-waiting-and-balancing/allgather-node-balance/jobs/compare_placements.lsf` |
| 3.2.6 Cache and tiles | `3.2.6-cache-and-tiles/` | tile sizes, sockets, hardware counters, 100,000 stars | `bsub < chapters/3.2.6-cache-and-tiles/cache_node.sh` (the other jobs are listed in `notes.md`), then `python3 chapters/3.2.6-cache-and-tiles/analyze.py` |
| 3.3 Steps in five minutes | `3.3-steps-in-five-minutes/` | final comparison of all versions | `bsub < chapters/3.3-steps-in-five-minutes/bench5_final.sh`, then `python3 chapters/3.3-steps-in-five-minutes/analyze.py` |
| 3.4 Large runs | `3.4-large-scale/` | two-level schemes with 100,000 stars (`bigN-runs/`) | `bsub < chapters/3.4-large-scale/BigNCompare.sh` |

## Good to know

- Job outputs are named after the LSF job id. For example, `bigN_30571654/` holds the data and `bigN_30571654.out` the log of one job.
- `other/` holds earlier work: first scaling tests, Gustafson scaling, pilot runs, the run with all stars and planning notes. The report does not use it.
