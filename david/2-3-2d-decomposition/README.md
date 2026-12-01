# 2.3 Communication strategies: the 2D decomposition

Report: section 2.3. `2d_decomposition.html` explains the 2D scheme interactively, with pseudo code. Open it in a browser.

The code is `--decomposition 2d` in `../../ParallelImplementation.py` (class `Grid2D`):

- `MPI.Compute_dims` makes a p_r × p_c grid as square as possible (or `--grid-rows`), `Create_cart` and `Cartcomm.Sub` split it into a row and a column communicator (lecture 7).
- Every step: an `Allgatherv` of the positions within the column, the forces of one tile of the pair table, an `Allreduce` of the partial forces within the row.
- Merging is not implemented for 2D: it needs `--merge-radius 0`.

What each scheme sends and holds, and what we expected of it: `../3-2-2-schemes-compared/README.md`. Correctness: `../2-5-correctness/`.
