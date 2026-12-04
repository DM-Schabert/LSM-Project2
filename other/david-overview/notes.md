# David's experiments, in the order of the report

Each folder is named after the part of the report it belongs to: `section-subsection-subsubsection-topic`. Its `README.md` has the question, the expectations written before measuring, the commands and the result.

| Report | Folder | Question | Jobs | Results |
|---|---|---|---|---|
| 2.3 Communication strategies | `2-3-2d-decomposition/` | How does the 2D scheme split the work and the messages? | — | `2d_decomposition.html` |
| 2.5 Correct before fast | `2-5-correctness/` | Does every scheme end in the same state as the serial program? (C1) | `validate.sh` | `out/validate_30082644.csv` |
| 3.1.1 Scaling (also 2.7 and 3.1.3) | `3-1-1-scaling-amdahl/` | Do more ranks give more time steps? Strong scaling and the Amdahl fit | `run_all.sh` starts one `amdahl_batch.sh` per N | rows `amdahl_*` in `../results.csv`, `launch_times.csv`, `results.html` |
| 3.1.2 What did not decide the time step | `3-1-2-memory/` | Is the memory size the limit? | `memory_batch.sh` | `out/`, `results.html` |
| 3.2.1 What a message costs | `3-2-1-message-cost/` | Latency and bandwidth of one call, without physics (C0) | `bench_1node.sh`, `bench_2nodes.sh` | `out/` |
| 3.2.2 Four strategies (also 3.2.5) | `3-2-2-schemes-compared/` | v1, ring and 2D on one and two nodes (C2, C3, C4) | `../3-1-1-scaling-amdahl/run_all.sh`, one campaign per scheme | `results.html` |
| 3.2.4 Overlap | `3-2-4-overlap/` | Does overlap help the ring? | `overlap_batch.sh` | `out/`, `results.html` |
| 3.2.6 How the strategy decides the cache | `3-2-6-cache/` | Why do the same pairs cost more on a full node? (K0 to K5) | `cache_node.sh`, `cache_node20k.sh`, `cache_bign.sh`, `cache_comm.sh`, `counters.sh` | `out/` |
| 3.3 Result | `3-3-steps-in-5-minutes/` | What did each change buy, in time steps per 5 minutes? | `bench5_measure.sh`, then `bench5_final.sh` | `out/` |

Not here: 3.2.3 (inside the collective) is Rasmus' `../allgather_node_balance/`.

Also in this folder:

| File | What it is |
|---|---|
| `presentation.html` | the slides; `make_presentation.py` copies the numbers of the results pages into it |
| `overview.html` | every results page of the project, with one line per finding |

## How a folder is laid out

```
<folder>/
  README.md      the question, the expectations, the commands, the result
  *.sh           LSF jobs; start them from the repository root:  bsub < david/<folder>/<job>.sh
  *.py           the benchmark programs, the analysis, make_page.py
  out/           results: CSVs and reports are in git; out/plots/ is made again by the analysis
  logs/          LSF output, not in git (3-1-2-memory/ and 3-2-4-overlap/ keep the logs of the one job they report)
  results.html   the results page, where there is one
```

- Files are named after their job: `<what>_<LSF job id>.csv`.
- Most jobs also run on a laptop with tiny sizes, as `LOCAL=1 bash david/<folder>/<job>.sh`. This only checks that the scripts run and is never a measurement. Its files carry `local` in their name and git ignores them.
- `3-1-1-scaling-amdahl/out/` is not in git: `amdahl_analysis.py` makes it again from `results.csv` and `launch_times.csv`.
