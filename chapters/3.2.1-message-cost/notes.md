# 3.2.1 What a message costs (C0)

Report: section 3.2.1. Communication alone, no physics: the time of one call against the message size and the number of ranks, fitted to `T = μ + s/B`. The fit predicts what each scheme of `../3-2-2-schemes-compared/` should cost.

## Layout

| File or folder | What it is |
|---|---|
| `comm_bench.py`, `analyse_bench.py` | the benchmark (`Allgatherv`, ring of `Sendrecv`, `Bcast` + `Allreduce`, ping-pong) and its analysis |
| `bench_1node.sh`, `bench_2nodes.sh` | the LSF jobs (one node, two nodes) |
| `out/` | the raw CSV of every job (`bench_<job>.csv`) and the analysis' `fits.csv` and `report.txt` (in git); `out/plots/` is made again by the analysis |
| `logs/` | LSF `.out`/`.err` of the cluster jobs (not in git) |

## Result

**Numbers from C0, written down before measuring the schemes** (one exchange per time step, single-call timing, median, jobs 30045015 and 30045016):

| N | 1 node, P = 24: Allgatherv / ring / 2D (µs) | 2 nodes, P = 48: Allgatherv / ring / 2D (µs) |
|---|---|---|
| 50 | 17 / 43 / 12 | 26 / 92 / 16 |
| 1 000 | 41 / 57 / 27 | 83 / 111 / 30 |
| 10 000 | 190 / 168 / 52 | 579 / 217 / 109 |


What these numbers predicted for the schemes, and what came of it: `../3-2-2-schemes-compared/README.md`.

## Running C0 and getting the results off the cluster

We cannot push from the cluster, so every job writes **one CSV file** that is copied to the laptop and committed there.

On the cluster, from the repository root:

```bash
git pull
bsub < chapters/3.2.1-message-cost/bench_1node.sh     # 24 ranks on one node, about 2 min
bsub < chapters/3.2.1-message-cost/bench_2nodes.sh    # 2 x 24 ranks on two nodes, about 3 min
bjobs                                        # PEND = waiting, RUN = running
ls chapters/3.2.1-message-cost/out/                        # bench_<jobid>.csv, one per job
```

On the laptop, from the repository root (user name and repository path on the cluster as yours):

```bash
scp <user>@<login node>:<repo on the cluster>/chapters/3.2.1-message-cost/out/bench_*.csv chapters/3.2.1-message-cost/out/
python3 chapters/3.2.1-message-cost/analyse_bench.py   # needs pandas and matplotlib
git add chapters/3.2.1-message-cost/out/bench_*.csv && git commit -m "C0 results"
```

The analysis writes the plots to `chapters/3.2.1-message-cost/out/plots/`: `pingpong` (latency and bandwidth with the fit T = μ + s/B), `schemes_N` and `schemes_P` (time of one exchange of each scheme against N and against P). `fits.csv` and `report.txt` go to `chapters/3.2.1-message-cost/out/`. The report also predicts the ring from the pingpong fit, (P − 1)(μ + b/B), next to the measured times: expectation against measurement.

What the benchmark does and how it times is described at the top of `comm_bench.py`. In short: warm-up calls first; every repeat starts after a `Barrier` and counts with the slowest rank's time (`time.perf_counter`); median and quartiles over the repeats. Collectives are timed one call per repeat (`timing_mode = single`, the main measure, as OSU times collectives) and, for comparison, back to back (`batched`). Back-to-back collectives overlap and look faster than in a time step, where computing separates two exchanges. Pingpong is only timed back to back, as usual. The job's `.err` file shows where the ranks were bound (`--report-bindings`).

The first C0 runs (jobs 30040944 and 30040946, 13 Nov 2026) timed the collectives only back to back. Their pingpong numbers are fine; their collective numbers are optimistic for small messages.

Laptop test, no cluster needed (pretends there are two nodes):

```bash
mpirun -np 4 python3 chapters/3.2.1-message-cost/comm_bench.py --fake-nodes 2 --sizes "50 1000" --target-s 0.02 --out /tmp/bench_test.csv
python3 chapters/3.2.1-message-cost/analyse_bench.py /tmp/bench_test.csv --out /tmp/bench_out
```
