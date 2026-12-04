# 2.5 Correct before fast (C1)

Report: section 2.5. Every scheme is timed only once its final state matches the serial program for several N and P, including N not divisible by P and more ranks than stars.

## Layout

| File or folder | What it is |
|---|---|
| `validate.sh` | the LSF job: runs the serial program and every scheme, then compares |
| `compare_states.py` | compares the final states of the runs with the serial one |
| `out/validate_30082644.csv` | the result, one row per run |
| `logs/` | LSF `.out`/`.err` (not in git) |

## Running it

**C1, correctness first** (one job, about 10 min; result `chapters/2.6-validation/out/validate_<jobid>.csv`):

```bash
bsub < chapters/2.6-validation/validate.sh
```

It runs the serial program and every scheme (allgather, allgather tiled, ring overlap/blocking/tiled, 2d, 2d tiled, 2d with the other grid shape) for N = 5, 100, 1 000 at P = 1 … 24, and compares the final states. v1 must be bit-identical, the others within 1e-9 relative. On a laptop: `LOCAL=1 P_LIST="1 2 3 4 6" bash chapters/2.6-validation/validate.sh`.

## Result

C1 on the cluster (job 30082644, `out/validate_30082644.csv`): 228 runs, N = 5, 100, 1 000, P = 1 … 24, 20 steps, all passed. The positions agree exactly after 20 steps (they move too little to show a difference); the velocities carry the difference. At N = 1 000 every scheme that sums in a different order ends at the same 1.3e-13: rounding differences of about 1e-16 grow over the 20 steps, most likely through a close pair of stars, and the growth is the same whatever the summation order. That is four orders of magnitude below the tolerance.

| Scheme | Runs passed | Difference to the serial run |
|---|---|---|
| Allgather (v1) | 30 of 30 | bit-identical |
| Ring, blocking and overlap | 90 of 90 | ≤ 1.3e-13 relative |
| 2D | 78 of 78 | bit-identical for p_c = 1, else ≤ 1.3e-13 relative |
