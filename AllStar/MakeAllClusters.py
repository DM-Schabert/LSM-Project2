"""Split ALL Gaia stars into C spatial clusters of (almost) equal size, for AllStarsRun.py.

MakeClusters.py picks C separate clusters of the n nearest stars around chosen
centres and leaves every other star out. This script instead puts EVERY star
of the catalogue into exactly one cluster, so the whole catalogue can be
simulated with the cluster decomposition (one cluster per MPI rank, monopole
far field between clusters).

How: recursive coordinate bisection (RCB). The set of stars is cut in two
along its longest axis (x, y or z), at the quantile that gives the two halves
stars in proportion to the clusters they still have to make (C = 7 -> 3 + 4).
Each half is cut again the same way until every part is one cluster. So:
    * every cluster has floor(N/C) or ceil(N/C) stars: equal work per rank;
    * every cluster is a box, compact where the stars are dense and large
      where they are sparse (far from the Sun);
    * clusters with consecutive numbers are neighbours in space.

Neighbouring clusters touch, so theta = (r_A + r_B) / |R_A - R_B| between
neighbours is around 1 or more, well above the 0.5 the far field is accurate
for. The monopole is then only a rough description of the neighbours' pull;
this is the price of fitting all stars into 10 000 steps. The report below
(and the centres file) says how many cluster pairs are above 0.5.

Output (in gaia_subsets/ by default):
    gaia_all_C<C>.csv          every original column, x_pc/y_pc/z_pc, `cluster`
                               (0 .. C-1) and `gaia_row` (row in the input
                               catalogue); rows sorted by cluster, and in
                               catalogue order within a cluster
    gaia_all_C<C>_centres.csv  per cluster: stars, mass, centre of mass, rms
                               radius, nearest cluster and theta to it

Usage (from the project root, on the login node, before AllStars.sh):
    python3 IO_Improvements/MakeAllClusters.py --clusters 144
    python3 IO_Improvements/MakeAllClusters.py --clusters 144 --csv /path/gaia_cleaned.csv
"""

import argparse
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH: Path = PROJECT_ROOT / "gaia_cleaned.csv"
DEFAULT_OUT_DIR: Path = PROJECT_ROOT / "gaia_subsets"
DEFAULT_MASS: float = 1.0      # as SerialImplementation.load_subset, for the report only
THETA_GOOD: float = 0.5        # the far field is accurate below this


def load_catalogue(csv_path: Path) -> pd.DataFrame:
    """The catalogue with x_pc, y_pc, z_pc: read directly if it has them, else as MakeClusters.py loads it."""
    if not csv_path.exists():
        raise SystemExit(f"Could not find {csv_path}; pass --csv <path to the cleaned Gaia CSV>")
    columns: List[str] = list(pd.read_csv(csv_path, nrows=0).columns)
    if {"x_pc", "y_pc", "z_pc"} <= set(columns):
        return pd.read_csv(csv_path)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from MakeClusters import load_gaia  # computes x_pc, y_pc, z_pc like the other subsets
    return load_gaia(csv_path)


def bisect(xyz: FloatArray, rows: IntArray, n_parts: int, out: List[IntArray]) -> None:
    """Append n_parts groups of rows to `out`, by recursive coordinate bisection."""
    if n_parts == 1:
        out.append(np.sort(rows))  # catalogue order within a cluster
        return
    left_parts: int = n_parts // 2
    points: FloatArray = xyz[rows]
    axis: int = int(np.argmax(points.max(axis=0) - points.min(axis=0)))  # longest side of the box
    n_left: int = int(round(len(rows) * left_parts / n_parts))
    order: IntArray = np.argsort(points[:, axis], kind="stable")
    bisect(xyz, rows[order[:n_left]], left_parts, out)
    bisect(xyz, rows[order[n_left:]], n_parts - left_parts, out)


def describe(xyz: FloatArray, masses: FloatArray, groups: List[IntArray]) -> pd.DataFrame:
    """Per cluster: size, mass, centre of mass, rms radius, nearest cluster and theta (as the simulation computes it)."""
    n: int = len(groups)
    total_mass: FloatArray = np.array([masses[g].sum() for g in groups])
    centres: FloatArray = np.array([masses[g] @ xyz[g] / masses[g].sum() for g in groups])
    rms: FloatArray = np.array([np.sqrt(max(masses[g] @ np.sum((xyz[g] - c) ** 2, axis=1) / masses[g].sum(), 0.0))
                                for g, c in zip(groups, centres)])
    distance: FloatArray = np.linalg.norm(centres[:, None] - centres[None], axis=2)
    np.fill_diagonal(distance, np.inf)
    theta: FloatArray = (rms[:, None] + rms[None]) / distance
    nearest: IntArray = np.argmin(distance, axis=1) if n > 1 else np.full(n, -1)
    return pd.DataFrame({
        "cluster": np.arange(n), "stars": [len(g) for g in groups], "mass_msun": total_mass,
        "x_pc": centres[:, 0], "y_pc": centres[:, 1], "z_pc": centres[:, 2], "rms_radius_pc": rms,
        "nearest_cluster": nearest,
        "nearest_distance_pc": distance[np.arange(n), nearest] if n > 1 else np.nan,
        "theta_nearest": theta[np.arange(n), nearest] if n > 1 else 0.0,
        "theta_max": theta.max(axis=1) if n > 1 else 0.0,
        "pairs_over_0_5": (theta > THETA_GOOD).sum(axis=1) if n > 1 else 0,
    })


def write_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp: Path = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)  # a half-written file is never picked up


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split every Gaia star into C equal spatial clusters (RCB).")
    parser.add_argument("--clusters", type=int, required=True, help="Number of clusters C (= MPI ranks)")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH,
                        help="Cleaned Gaia CSV (default: gaia_cleaned.csv in the project root)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR,
                        help="Output folder (default: gaia_subsets/ in the project root)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Use only the first N stars of the catalogue (for tests)")
    parser.add_argument("--force", action="store_true", help="Rewrite the files if they exist")
    args = parser.parse_args()
    if args.clusters < 1:
        parser.error("--clusters must be at least 1")
    return args


def main() -> None:
    args = parse_args()
    stem: str = f"gaia_all_C{args.clusters}" + (f"_first{args.limit}" if args.limit else "")
    out_path: Path = args.out / f"{stem}.csv"
    centres_path: Path = args.out / f"{stem}_centres.csv"
    if out_path.exists() and not args.force:
        print(f"{out_path} exists (use --force to rewrite it)")
        return

    start: float = time.perf_counter()
    data: pd.DataFrame = load_catalogue(args.csv)
    if args.limit:
        data = data.iloc[:args.limit]
    data = data.reset_index(drop=True)
    xyz: FloatArray = np.ascontiguousarray(data[["x_pc", "y_pc", "z_pc"]].to_numpy(dtype=np.float64))
    if args.clusters > len(data):
        raise SystemExit(f"{args.clusters} clusters is more than the {len(data):,} stars")
    if "Mass-Flame" in data.columns:
        masses: FloatArray = data["Mass-Flame"].to_numpy(dtype=np.float64, copy=True)
        masses[~np.isfinite(masses) | (masses <= 0)] = DEFAULT_MASS
    else:
        masses = np.full(len(data), DEFAULT_MASS)

    groups: List[IntArray] = []
    bisect(xyz, np.arange(len(data), dtype=np.int64), args.clusters, groups)
    order: IntArray = np.concatenate(groups)
    labels: IntArray = np.repeat(np.arange(args.clusters, dtype=np.int64), [len(g) for g in groups])
    out: pd.DataFrame = data.iloc[order].assign(cluster=labels, gaia_row=order).reset_index(drop=True)
    info: pd.DataFrame = describe(xyz, masses, groups)

    args.out.mkdir(parents=True, exist_ok=True)
    write_atomic(out, out_path)
    write_atomic(info, centres_path)

    sizes: IntArray = info["stars"].to_numpy()
    pairs_over: int = int(info["pairs_over_0_5"].sum()) // 2
    n_pairs: int = args.clusters * (args.clusters - 1) // 2
    print(f"{len(data):,} stars in {args.clusters} clusters of {sizes.min():,}-{sizes.max():,} stars")
    print(f"rms radius {info['rms_radius_pc'].min():.1f}-{info['rms_radius_pc'].max():.1f} pc "
          f"(median {info['rms_radius_pc'].median():.1f}); theta to the nearest cluster: median "
          f"{info['theta_nearest'].median():.2f}, max {info['theta_nearest'].max():.2f}")
    print(f"Cluster pairs with theta > {THETA_GOOD}: {pairs_over:,} of {n_pairs:,} "
          f"({100 * pairs_over / max(n_pairs, 1):.1f} %); for those the monopole far field is rough")
    print(f"Saved {out_path} and {centres_path} in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
