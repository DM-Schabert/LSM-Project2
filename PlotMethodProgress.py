"""Progress plots from results.csv: one figure per method, plus all of them side by side.

For each method, time per step against the number of stars N (log-log). Inside
a method panel, colour = number of MPI ranks (light = few, dark = many, the same
colour for a rank count in every panel) and line style + marker = the variant of
that method. Every MPI panel also shows the serial time as a grey dashed line,
and all panels share the same axes, so the panels can be compared directly:
the lower a line sits, the faster that method ran.

Methods, read from the `implementation` and `decomposition` columns. The
hierarchical versions are drawn with the strategy they organise by node:
    serial      implementation = serial
    allgather   allgather_block (v1), hier_none_v1 (v1 run inside
                HierarchicalImplementation.py), hier_allgather (two-level Allgatherv)
    ring        ring_overlap / ring_blocking (flat ring over ranks),
                hier_ring / hier_shm (ring over nodes, plain or shared memory)
    grid        the 2-D grid: any decomposition with "2d" or "grid" in its name
                (GRID_KEYS below; change them if the 2-D code writes another name)
    clusters    clusters_C<k> (not drawn unless asked for with --methods: with the
                far field it is an approximation, so it solves a different problem)
Tiled-kernel runs (kernel_tile_rows != 1) count as their own variant (", tiled").
The printout lists which decomposition went into which panel, and any that
matched none.

The 2-D grid does not merge stars, so its runs have merge radius 0. To compare
every method on the same physics, use --merge-radius 0 (and runs to match).

Every point is the median time per step over repeated runs of the same method,
variant, rank count and N. Runs with fewer than --min-steps steps are dropped.

Output (PNG for viewing, PDF for LaTeX), in --plots-dir:
    ProgressSerial, ProgressAllgather, ProgressRing, ProgressGrid2D
    (one per method; no titles, as in plot_results.py) and ProgressOverview
    (all methods in one figure, panels labelled (a), (b), ...).

Usage:
    python3 PlotMethodProgress.py
    python3 PlotMethodProgress.py --results results.csv --plots-dir Plots
    python3 PlotMethodProgress.py --merge-radius 0.001        # only runs with this merge radius
    python3 PlotMethodProgress.py --best-variant              # one line per rank count: the fastest variant
    python3 PlotMethodProgress.py --methods serial allgather ring grid clusters
"""

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # files only, works on the HPC too
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

# Same colours as plot_results.py: serial is always orange.
COLOUR_SERIAL: str = "#eb6834"
# Rank counts are ordered, so they get one hue from light to dark (blue steps
# 250 -> 700; 250 is the lightest that still stands out on white).
RANK_RAMP: List[str] = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
                        "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
INK: str = "#0b0b0b"
INK_SECONDARY: str = "#52514e"
GRID: str = "#e4e3df"
GUIDE: str = "#9a9893"
DASH: Tuple[int, Tuple[int, int]] = (0, (4, 3))
VARIANT_STYLES: List[Tuple[object, str]] = [("-", "o"), ((0, (5, 2)), "s"), ((0, (1, 1.5)), "^"),
                                            ((0, (6, 2, 1, 2)), "D"), ((0, (3, 1, 1, 1, 1, 1)), "v"),
                                            ((0, (8, 3)), "P"), ((0, (2, 2)), "X"), ((0, (8, 2, 2, 2)), "*")]

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": INK_SECONDARY,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.8,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.bbox": "tight",
})

METHODS: Dict[str, str] = {        # key -> name in the file name
    "serial": "Serial",
    "allgather": "Allgather",
    "ring": "Ring",
    "grid": "Grid2D",
    "clusters": "Clusters",
}
PANEL_NAMES: Dict[str, str] = {
    "serial": "Serial",
    "allgather": "Allgather",
    "ring": "Ring",
    "grid": "2D grid",
    "clusters": "Clusters",
}
VARIANT_NAMES: Dict[str, str] = {
    "allgather_block": "Allgatherv",
    "hier_none_v1": "Allgatherv (in the hierarchical program)",
    "hier_allgather": "two-level Allgatherv (by node)",
    "ring_overlap": "ring over ranks, overlap",
    "ring_blocking": "ring over ranks, blocking",
    "hier_ring": "ring over nodes",
    "hier_shm": "ring over nodes, shared memory",
}
ALLGATHER_NAMES: Tuple[str, ...] = ("", "allgather_block", "hier_none_v1", "hier_allgather")
RING_NAMES: Tuple[str, ...] = ("hier_ring", "hier_shm")  # plus everything starting with "ring"
GRID_KEYS: Tuple[str, ...] = ("2d", "grid")               # lower-case parts of the 2-D grid's name
DEFAULT_METHODS: List[str] = ["serial", "allgather", "ring", "grid"]


# ---------------------------------------------------------------- helpers

def thousands(x: float, _pos: Optional[int] = None) -> str:
    """1000 -> '1.000' (dots as thousands separators, as in the simulation output)."""
    return f"{x:,.0f}".replace(",", ".")


def number_formatter(x: float, _pos: Optional[int] = None) -> str:
    return thousands(x) if x >= 1 else f"{x:g}"


def nice_ticks(lo: float, hi: float) -> List[float]:
    """1-2-5 ticks between lo and hi, for log axes."""
    return [t for t in (10.0 ** k * m for k in range(-4, 8) for m in (1, 2, 5)) if lo <= t <= hi]


def save(fig: Figure, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"Saved {folder / name}.png and .pdf")


def column(runs: pd.DataFrame, name: str, default: object) -> pd.Series:
    """A column of results.csv, or `default` for files (or rows) from before it existed."""
    if name in runs:
        return runs[name].fillna(default)
    return pd.Series(default, index=runs.index)


# ---------------------------------------------------------------- data

def method_of(implementation: str, decomposition: str) -> str:
    if implementation == "serial":
        return "serial"
    if decomposition in ALLGATHER_NAMES:
        return "allgather"  # MPI rows without a decomposition are v1 (the only one then)
    if decomposition.startswith("ring") or decomposition in RING_NAMES:
        return "ring"
    if any(key in decomposition.lower() for key in GRID_KEYS):
        return "grid"
    if decomposition.startswith("clusters"):
        return "clusters"
    return "other"


def variant_of(decomposition: str, tile_rows: int, method: str) -> str:
    if method == "serial":
        return "serial"
    if method == "clusters":
        name: str = "C = " + decomposition.split("_C", 1)[-1]
    else:
        name = VARIANT_NAMES.get(decomposition, decomposition or "v1")
    return name + (", tiled" if tile_rows != 1 else "")


def load_runs(path: Path, min_steps: int, merge_radius: Optional[float]) -> pd.DataFrame:
    runs: pd.DataFrame = pd.read_csv(path, low_memory=False)
    runs = runs[runs["iterations"] >= min_steps].copy()
    if merge_radius is not None:
        runs = runs[np.isclose(runs["merge_radius_pc"].astype(float), merge_radius)]
    if runs.empty:
        raise SystemExit(f"No runs left in {path} after the filters (--min-steps, --merge-radius)")
    decomposition: pd.Series = column(runs, "decomposition", "").astype(str)
    tile_rows: pd.Series = column(runs, "kernel_tile_rows", 1).astype(int)
    runs["method"] = [method_of(i, d) for i, d in zip(runs["implementation"].astype(str), decomposition)]
    runs["variant"] = [variant_of(d, t, m) for d, t, m in zip(decomposition, tile_rows, runs["method"])]
    runs["n_ranks"] = runs["n_ranks"].astype(int)
    runs["step_ms"] = runs["step_time_mean_ms"].astype(float)
    return runs


def medians(runs: pd.DataFrame) -> pd.DataFrame:
    """Median time per step for each method, variant, rank count and N (over repeated runs)."""
    return (runs.groupby(["method", "variant", "n_ranks", "n_stars_start"], as_index=False)
            .agg(step_ms=("step_ms", "median"), repeats=("step_ms", "size")))


def keep_best_variant(points: pd.DataFrame) -> pd.DataFrame:
    """For each method, rank count and N, only the fastest variant."""
    best: pd.Series = points.groupby(["method", "n_ranks", "n_stars_start"])["step_ms"].idxmin()
    kept: pd.DataFrame = points.loc[best].copy()
    kept["variant"] = "fastest variant"
    return kept


# ---------------------------------------------------------------- drawing

class Styles:
    """Colour per rank count and style per variant, fixed for the whole run so every panel agrees."""

    def __init__(self, points: pd.DataFrame) -> None:
        ranks: List[int] = sorted(int(r) for r in points.loc[points["method"] != "serial", "n_ranks"].unique())
        if len(ranks) <= 1:
            picks: List[int] = [len(RANK_RAMP) // 2] * len(ranks)
        else:  # spread the rank counts evenly over the ramp
            picks = [round(i * (len(RANK_RAMP) - 1) / (len(ranks) - 1)) for i in range(len(ranks))]
        self.rank_colour: Dict[int, str] = {r: RANK_RAMP[p] for r, p in zip(ranks, picks)}
        self.ranks: List[int] = ranks

    @staticmethod
    def variant_style(variants: List[str], variant: str) -> Tuple[object, str]:
        return VARIANT_STYLES[variants.index(variant) % len(VARIANT_STYLES)]


def n_axis(ax: Axes, n_values: np.ndarray) -> None:
    ax.set_xscale("log")
    ax.set_xticks(n_values)
    ax.xaxis.set_major_formatter(FuncFormatter(thousands))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(n_values.min() * 0.75, n_values.max() * 1.35)
    if len(n_values) > 1 and np.min(np.diff(np.log10(n_values))) < 0.3:
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")


def time_axis(ax: Axes, lo: float, hi: float) -> None:
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(FixedLocator(nice_ticks(lo, hi)))
    ax.yaxis.set_major_formatter(FuncFormatter(number_formatter))
    ax.yaxis.set_minor_formatter(NullFormatter())


def draw_line(ax: Axes, rows: pd.DataFrame, colour: str, linestyle: object, marker: str, zorder: int = 3) -> None:
    rows = rows.sort_values("n_stars_start")
    ax.plot(rows["n_stars_start"], rows["step_ms"], color=colour, linewidth=2, linestyle=linestyle,
            marker=marker, markersize=7, markeredgecolor="white", markeredgewidth=1.5, zorder=zorder)


def draw_method(ax: Axes, method: str, points: pd.DataFrame, serial: pd.DataFrame, styles: Styles,
                n_values: np.ndarray, y_range: Tuple[float, float], legend: bool) -> None:
    """One method on one set of axes. Returns nothing; the legend explains this panel only."""
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    rows: pd.DataFrame = points[points["method"] == method]
    handles: List[Line2D] = []

    if method == "serial":
        draw_line(ax, rows, COLOUR_SERIAL, "-", "o")
        handles.append(Line2D([], [], color=COLOUR_SERIAL, linewidth=2, marker="o", markeredgecolor="white",
                              label="Serial"))
    else:
        if not serial.empty:  # the baseline every MPI panel is measured against
            s: pd.DataFrame = serial.sort_values("n_stars_start")
            ax.plot(s["n_stars_start"], s["step_ms"], color=GUIDE, linewidth=1.4, linestyle=DASH, zorder=2)
            handles.append(Line2D([], [], color=GUIDE, linewidth=1.4, linestyle=DASH, label="Serial (reference)"))
        variants: List[str] = sorted(rows["variant"].unique())
        for variant in variants:
            linestyle, marker = styles.variant_style(variants, variant)
            for ranks, line in rows[rows["variant"] == variant].groupby("n_ranks"):
                draw_line(ax, line, styles.rank_colour[int(ranks)], linestyle, marker)
        # legend: rank counts by colour, then variants by line style (only if there are several)
        for ranks in sorted(int(r) for r in rows["n_ranks"].unique()):
            handles.append(Line2D([], [], color=styles.rank_colour[ranks], linewidth=2, label=f"{ranks} ranks"))
        if len(variants) > 1:
            for variant in variants:
                linestyle, marker = styles.variant_style(variants, variant)
                handles.append(Line2D([], [], color=INK_SECONDARY, linewidth=1.5, linestyle=linestyle,
                                      marker=marker, markersize=6, markeredgecolor="white", label=variant))

    if rows.empty:
        ax.text(0.5, 0.5, "no runs of this method in results.csv", transform=ax.transAxes,
                ha="center", va="center", color=INK_SECONDARY)
    n_axis(ax, n_values)
    time_axis(ax, *y_range)
    ax.set_xlabel("Number of stars N")
    ax.set_ylabel("Time per step [ms]")
    if legend and handles:
        ax.legend(handles=handles, loc="upper left", fontsize=8.5, handlelength=2.6)


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description="One progress plot per method (time per step vs. N) "
                                                 "from results.csv")
    parser.add_argument("--results", type=Path, default=Path("results.csv"))
    parser.add_argument("--plots-dir", type=Path, default=Path("Plots"))
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=DEFAULT_METHODS,
                        help=f"Methods to plot, in this order (default: {' '.join(DEFAULT_METHODS)})")
    parser.add_argument("--min-steps", type=int, default=10,
                        help="Drop runs with fewer steps than this (default: 10)")
    parser.add_argument("--merge-radius", type=float, default=None,
                        help="Only use runs with this merge radius in pc (default: all runs)")
    parser.add_argument("--best-variant", action="store_true",
                        help="One line per rank count: the fastest variant at each N")
    args = parser.parse_args()

    runs: pd.DataFrame = load_runs(args.results, args.min_steps, args.merge_radius)
    found = (column(runs, "decomposition", "").astype(str).where(runs["implementation"] != "serial", "(serial)")
             .groupby(runs["method"]).unique())
    print("Panels and the decompositions in them:")
    for method, names in found.items():
        label: str = PANEL_NAMES.get(method, "NOT PLOTTED (no method matched; see GRID_KEYS)")
        print(f"  {label}: {', '.join(n or '(none)' for n in sorted(names))}")
    print()
    points: pd.DataFrame = medians(runs[runs["method"].isin(args.methods)])
    if points.empty:
        raise SystemExit(f"No runs of {', '.join(args.methods)} in {args.results}")
    if args.best_variant:
        points = keep_best_variant(points)
    serial: pd.DataFrame = points[points["method"] == "serial"]
    styles: Styles = Styles(points)

    # Shared axes, so every panel can be read against every other one
    n_values: np.ndarray = np.sort(points["n_stars_start"].unique()).astype(float)
    y_range: Tuple[float, float] = (float(points["step_ms"].min()) * 0.6, float(points["step_ms"].max()) * 1.8)

    print("Median time per step [ms] (repeats in brackets):")
    for method in args.methods:
        rows: pd.DataFrame = points[points["method"] == method]
        print(f"\n{PANEL_NAMES[method]}" + ("" if not rows.empty else ": no runs"))
        if not rows.empty:
            table = rows.assign(cell=[f"{t:.3f} ({r})" for t, r in zip(rows["step_ms"], rows["repeats"])])
            print(table.pivot_table(index=["variant", "n_ranks"], columns="n_stars_start", values="cell",
                                    aggfunc="first").fillna("-").to_string())
    print()

    # One figure per method
    for method in args.methods:
        fig, ax = plt.subplots(figsize=(6.0, 4.2))
        draw_method(ax, method, points, serial, styles, n_values, y_range, legend=True)
        save(fig, args.plots_dir, f"Progress{METHODS[method]}")

    # All methods side by side, two per row
    n_cols: int = 2 if len(args.methods) > 1 else 1
    n_rows: int = math.ceil(len(args.methods) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.6 * n_cols, 4.2 * n_rows), squeeze=False)
    for i, (ax, method) in enumerate(zip(axes.flat, args.methods)):
        draw_method(ax, method, points, serial, styles, n_values, y_range, legend=True)
        ax.set_title(f"({chr(ord('a') + i)}) {PANEL_NAMES[method]}", loc="left", fontsize=10, color=INK)
        if i % n_cols:            # inner panels: the left panel's y-label says it already
            ax.set_ylabel("")
        if i < len(args.methods) - n_cols:
            ax.set_xlabel("")
    for ax in list(axes.flat)[len(args.methods):]:
        ax.set_visible(False)
    fig.tight_layout()
    save(fig, args.plots_dir, "ProgressOverview")


if __name__ == "__main__":
    main()