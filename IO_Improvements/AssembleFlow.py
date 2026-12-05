"""Join the snapshots of an AllStars.sh run into the full flow of every star, and summarise the run's speed.

Reads <out>/snapshots (every --every steps), <out>/merges and <out>/segments
(written by AllStarsRun.py) and the LSF logs in <out>/logs, and writes:

    <out>/flow/flow.npy          float32 (frames, N, 3): the position [pc] of
                                 every ORIGINAL star in every frame. A star that
                                 merged into another has the position of the
                                 star it is now part of (as the serial code's
                                 `owner` map). Open it without loading it all:
                                 np.load("flow.npy", mmap_mode="r")
    <out>/flow/flow_meta.npz     steps, time_myr, and per original star:
                                 star_id (row in the cluster CSV), gaia_row (row
                                 in the catalogue, if --data is given), mass,
                                 cluster and class code at the start,
                                 merged_into (star_id it ended in, itself if it
                                 never merged) and merge_step (-1 = never)
    <out>/flow/frames.csv        per frame: stars, mass, centre of mass,
                                 momentum, kinetic energy, mean distance to the
                                 centre of mass, rms radius
    <out>/flow/performance_segments.csv   per segment: steps, time per step,
                                 IO, memory, load imbalance, LSF's memory/CPU
    <out>/flow/performance.png   step time over the run, and memory per rank
    <out>/flow/flow_preview.png  x-y paths of a sample of stars

Usage (from the project root; AllStars.sh runs it after the last segment):
    python3 IO_Improvements/AssembleFlow.py --out allstars --data gaia_subsets/gaia_all_C144.csv
    python3 IO_Improvements/AssembleFlow.py --out allstars --performance-only   # while it still runs
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

SNAPSHOT_MAGIC: float = 20261126.0
HEADER: int = 8
MYR_PER_TIME_UNIT: float = 0.9778  # as SerialImplementation.py
HEADER_KEYS: Tuple[str, ...] = ("magic", "version", "n_stars", "columns", "step", "sim_time", "n_clusters", "unused")


def read_snapshot(path: Path) -> Tuple[Dict[str, float], FloatArray]:
    raw: FloatArray = np.fromfile(path, dtype=np.float64)
    if raw.size < HEADER or raw[0] != SNAPSHOT_MAGIC:
        raise ValueError(f"{path} is not a snapshot file")
    header: Dict[str, float] = dict(zip(HEADER_KEYS, raw[:HEADER].tolist()))
    if header["version"] != 2.0:
        raise ValueError(f"{path} is a version {header['version']:g} snapshot; this script reads version 2 "
                         f"(AllStarsRun.py)")
    n, columns = int(header["n_stars"]), int(header["columns"])
    return header, raw[HEADER:HEADER + n * columns].reshape(n, columns)


def grid_snapshots(folder: Path, every: int) -> List[Tuple[int, Path]]:
    """(step, file) of the snapshots on the --every grid, in step order (checkpoints in between are skipped)."""
    found: List[Tuple[int, Path]] = []
    for path in sorted(folder.glob("step_*.bin")):
        step: int = int(path.stem.split("_")[1])
        if step % every == 0:
            found.append((step, path))
    if not found or found[0][0] != 0:
        raise SystemExit(f"No step-0 snapshot in {folder}; the flow starts from it")
    missing: List[int] = sorted(set(range(0, found[-1][0] + 1, every)) - {s for s, _ in found})
    if missing:
        print(f"WARNING: missing frames at steps {missing[:10]}{' ...' if len(missing) > 10 else ''}; "
              f"they are left out")
    return found


def read_merges(folder: Path) -> pd.DataFrame:
    """All merge logs, one row per absorbed star, in step order (duplicates from redone steps dropped)."""
    parts: List[pd.DataFrame] = [pd.read_csv(p) for p in sorted(folder.glob("cluster_*.csv"))]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame({"step": [], "star_id": [], "into_id": []}, dtype=np.int64)
    log: pd.DataFrame = pd.concat(parts, ignore_index=True).drop_duplicates()
    if log["star_id"].duplicated().any():
        raise SystemExit("A star is logged as merging twice with different partners; the merge logs are "
                         "inconsistent (were two runs written into the same folder?)")
    return log.sort_values(["step", "star_id"], kind="stable").reset_index(drop=True)


def resolve(parent: IntArray) -> IntArray:
    """Follow parent links to the end (pointer jumping): the star every original star is part of now."""
    root: IntArray = parent.copy()
    while True:
        nxt: IntArray = root[root]
        if np.array_equal(nxt, root):
            return root
        root = nxt


def frame_diagnostics(step: int, sim_time: float, rows: FloatArray) -> Dict[str, float]:
    m: FloatArray = rows[:, 6]
    r: FloatArray = rows[:, 0:3]
    v: FloatArray = rows[:, 3:6]
    total: float = float(m.sum())
    com: FloatArray = m @ r / total
    p: FloatArray = m @ v
    d: FloatArray = np.linalg.norm(r - com, axis=1)
    return {"step": step, "time_myr": sim_time * MYR_PER_TIME_UNIT, "stars": len(m), "mass_msun": total,
            "com_x_pc": com[0], "com_y_pc": com[1], "com_z_pc": com[2],
            "p_x": p[0], "p_y": p[1], "p_z": p[2], "p_norm": float(np.linalg.norm(p)),
            "kinetic_energy": float(0.5 * m @ np.sum(v ** 2, axis=1)),
            "mean_dist_com_pc": float(d.mean()), "rms_radius_pc": float(np.sqrt(m @ d ** 2 / total))}


def assemble(out: Path, every: int, data: Optional[Path], sample: int) -> None:
    frames: List[Tuple[int, Path]] = grid_snapshots(out / "snapshots", every)
    merges: pd.DataFrame = read_merges(out / "merges")
    header0, rows0 = read_snapshot(frames[0][1])
    n0: int = len(rows0)
    ids0: IntArray = np.rint(rows0[:, 8]).astype(np.int64)
    if not np.array_equal(np.sort(ids0), np.arange(n0)):
        raise SystemExit("The step-0 snapshot doesn't have star ids 0 .. N-1")
    order0: IntArray = np.argsort(ids0)  # snapshot row of every star id at step 0
    flow_dir: Path = out / "flow"
    flow_dir.mkdir(parents=True, exist_ok=True)
    flow: np.memmap = np.lib.format.open_memmap(flow_dir / "flow.npy", mode="w+", dtype=np.float32,
                                                shape=(len(frames), n0, 3))
    print(f"{n0:,} original stars, {len(frames)} frames (steps 0-{frames[-1][0]} every {every}), "
          f"{len(merges):,} merges logged; writing {flow.nbytes / 1e9:.2f} GB")

    parent: IntArray = np.arange(n0, dtype=np.int64)
    merge_step: IntArray = np.full(n0, -1, dtype=np.int64)
    applied: int = 0
    log_steps: IntArray = merges["step"].to_numpy(dtype=np.int64)
    log_from: IntArray = merges["star_id"].to_numpy(dtype=np.int64)
    log_into: IntArray = merges["into_id"].to_numpy(dtype=np.int64)
    diagnostics: List[Dict[str, float]] = []
    for k, (step, path) in enumerate(frames):
        header, rows = (header0, rows0) if k == 0 else read_snapshot(path)
        upto: int = int(np.searchsorted(log_steps, step, side="right"))  # merges in steps <= this frame
        parent[log_from[applied:upto]] = log_into[applied:upto]
        merge_step[log_from[applied:upto]] = log_steps[applied:upto]
        applied = upto
        root: IntArray = resolve(parent)
        position_of_id: FloatArray = np.full((n0, 3), np.nan)
        position_of_id[np.rint(rows[:, 8]).astype(np.int64)] = rows[:, 0:3]
        frame: FloatArray = position_of_id[root]
        lost: int = int(np.isnan(frame[:, 0]).sum())
        if lost:
            raise SystemExit(f"Step {step}: {lost:,} stars point to a star id that isn't in the snapshot; "
                             f"the merge log and the snapshots don't match")
        alive: int = len(np.unique(root))
        if alive != len(rows):
            raise SystemExit(f"Step {step}: the merge log leaves {alive:,} stars, the snapshot has {len(rows):,}")
        flow[k] = frame
        diagnostics.append(frame_diagnostics(step, header["sim_time"], rows))
        if k % 10 == 0 or k == len(frames) - 1:
            print(f"  frame {k + 1}/{len(frames)}: step {step}, {len(rows):,} stars")
    flow.flush()

    steps: IntArray = np.array([s for s, _ in frames], dtype=np.int64)
    times: FloatArray = np.array([d["time_myr"] for d in diagnostics])
    gaia_row: IntArray = np.full(n0, -1, dtype=np.int64)
    if data is not None and data.exists():
        columns: List[str] = list(pd.read_csv(data, nrows=0).columns)
        if "gaia_row" in columns:
            gaia_row = pd.read_csv(data, usecols=["gaia_row"])["gaia_row"].to_numpy(dtype=np.int64)
    np.savez(flow_dir / "flow_meta.npz", steps=steps, time_myr=times, star_id=np.arange(n0), gaia_row=gaia_row,
             mass_start=rows0[order0, 6], cluster_start=np.rint(rows0[order0, 7]).astype(np.int64),
             class_code_start=np.rint(rows0[order0, 10]).astype(np.int64),
             merged_into=resolve(parent), merge_step=merge_step)
    pd.DataFrame(diagnostics).to_csv(flow_dir / "frames.csv", index=False)
    first, last = diagnostics[0], diagnostics[-1]
    print(f"Saved {flow_dir / 'flow.npy'}, flow_meta.npz and frames.csv")
    print(f"Stars {first['stars']:,} -> {last['stars']:,}; mean distance to the centre of mass "
          f"{first['mean_dist_com_pc']:.2f} -> {last['mean_dist_com_pc']:.2f} pc; |p| at the end "
          f"{last['p_norm']:.3g} M_sun·km/s (0 at the start)")
    preview(flow, steps, times, flow_dir / "flow_preview.png", sample)


def preview(flow: np.memmap, steps: IntArray, times: FloatArray, path: Path, sample: int) -> None:
    """x-y paths of a random sample of stars, coloured by time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    rng = np.random.default_rng(0)
    pick: IntArray = np.sort(rng.choice(flow.shape[1], size=min(sample, flow.shape[1]), replace=False))
    paths: FloatArray = np.asarray(flow[:, pick, :2], dtype=np.float64)  # (frames, sample, 2)
    fig, ax = plt.subplots(figsize=(8, 8))
    if len(steps) > 1:
        segments = np.stack([paths[:-1], paths[1:]], axis=2).reshape(-1, 2, 2)  # (frames-1)*sample segments
        colours = np.repeat(times[1:], len(pick))
        lines = LineCollection(segments, array=colours, cmap="viridis", linewidths=0.6)
        ax.add_collection(lines)
        fig.colorbar(lines, ax=ax, label="time [Myr]")
    ax.scatter(paths[0, :, 0], paths[0, :, 1], s=1, c="grey", label="start")
    ax.scatter(paths[-1, :, 0], paths[-1, :, 1], s=2, c="crimson", label=f"step {steps[-1]}")
    ax.set_xlabel("x [pc]")
    ax.set_ylabel("y [pc]")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="upper right")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path} ({len(pick):,} stars)")


# ---------------------------------------------------------------- performance

def lsf_usage(logs: Path) -> Dict[str, Dict[str, float]]:
    """LSF's resource summary per job id, from <out>/logs/*.out (Max Memory, CPU time, Run time)."""
    usage: Dict[str, Dict[str, float]] = {}
    patterns: Dict[str, str] = {"lsf_max_memory_mb": r"Max Memory :\s+([\d.]+) MB",
                                "lsf_cpu_time_s": r"CPU time :\s+([\d.]+) sec",
                                "lsf_run_time_s": r"Run time :\s+([\d.]+) sec"}
    for path in sorted(logs.glob("*.out")) if logs.is_dir() else []:
        job: Optional[re.Match] = re.search(r"(\d+)\.out$", path.name)
        if job is None:
            continue
        text: str = path.read_text(errors="replace")
        found: Dict[str, float] = {}
        for key, pattern in patterns.items():
            m = re.search(pattern, text)
            if m:
                found[key] = float(m.group(1))
        if found:
            usage[job.group(1)] = found
    return usage


def performance(out: Path) -> None:
    files: List[Path] = sorted((out / "segments").glob("segment_*.npz"))
    if not files:
        print(f"No segment files in {out / 'segments'}")
        return
    usage: Dict[str, Dict[str, float]] = lsf_usage(out / "logs")
    rows: List[Dict[str, object]] = []
    all_steps: List[IntArray] = []
    all_times: List[FloatArray] = []
    memory: List[Tuple[int, FloatArray]] = []
    for path in files:
        z = np.load(path, allow_pickle=False)
        names: List[str] = [str(n) for n in z["rank_value_names"]]
        values: FloatArray = z["rank_values"]
        col: Dict[str, FloatArray] = {n: values[:, k] for k, n in enumerate(names)}
        step_times: FloatArray = z["step_time_s"]
        steps_n: int = int(z["end_step"]) - int(z["start_step"])
        job: str = str(z["job"])
        forces: FloatArray = col["forces_s"]
        row: Dict[str, object] = {
            "segment": path.stem, "job": job, "start_step": int(z["start_step"]), "end_step": int(z["end_step"]),
            "steps": steps_n, "stop_reason": str(z["stop_reason"]), "ranks": int(z["n_ranks"]),
            "hosts": len(set(str(h) for h in z["rank_host"])), "stars_start": int(z["stars_start"]),
            "stars_end": int(z["stars_end"]), "program_time_s": float(z["total_time_s"]),
            "load_s": float(z["load_s"]), "distribute_s": float(z["distribute_s"]),
            "step_time_sum_s": float(step_times.sum()),
            "ms_per_step_mean": float(step_times.mean() * 1000) if steps_n else np.nan,
            "ms_per_step_median": float(np.median(step_times) * 1000) if steps_n else np.nan,
            "ms_per_step_max": float(step_times.max() * 1000) if steps_n else np.nan,
            "forces_mean_s": float(forces.mean()), "load_imbalance": float(forces.max() / forces.mean())
            if forces.mean() > 0 else np.nan,
            "comm_max_s": float(col["communication_s"].max()), "sync_max_s": float(col["sync_s"].max()),
            "merge_max_s": float(col["merge_s"].max()), "far_field_max_s": float(col["far_field_s"].max()),
            "io_max_s": float(col["io_s"].max()),
            "io_share_pct": float(col["io_s"].max() / step_times.sum() * 100) if step_times.sum() > 0 else np.nan,
            "peak_memory_rank_max_mb": float(col["peak_memory_mb"].max()),
            "peak_memory_rank_mean_mb": float(col["peak_memory_mb"].mean()),
        }
        row.update(usage.get(job, {}))
        if "lsf_run_time_s" in row:
            row["node_hours"] = float(row["lsf_run_time_s"]) * int(row["hosts"]) / 3600
        rows.append(row)
        all_steps.append(z["steps"])
        all_times.append(step_times)
        memory.append((int(z["start_step"]), col["peak_memory_mb"]))

    table: pd.DataFrame = pd.DataFrame(rows).sort_values("start_step").reset_index(drop=True)
    flow_dir: Path = out / "flow"
    flow_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(flow_dir / "performance_segments.csv", index=False)
    shown: List[str] = ["start_step", "end_step", "steps", "stop_reason", "ms_per_step_median", "io_share_pct",
                        "peak_memory_rank_max_mb", "load_imbalance"] + \
                       [c for c in ("lsf_max_memory_mb", "lsf_run_time_s") if c in table.columns]
    print(table[shown].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    steps_total: int = int(table["steps"].sum())
    step_s: float = float(table["step_time_sum_s"].sum())
    print(f"Total: {steps_total:,} steps in {len(table)} segment(s); {step_s / 3600:.2f} h of steps "
          f"({step_s / max(steps_total, 1) * 1000:.1f} ms/step), {table['program_time_s'].sum() / 3600:.2f} h of "
          f"program time; IO {table['io_max_s'].sum():.1f} s "
          f"({table['io_max_s'].sum() / max(step_s, 1e-12) * 100:.2f} %); peak memory per rank up to "
          f"{table['peak_memory_rank_max_mb'].max():.0f} MB"
          + (f"; {table['node_hours'].sum():.1f} node-hours (LSF)" if "node_hours" in table.columns else ""))
    print(f"Saved {flow_dir / 'performance_segments.csv'}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7))
    for steps, times in zip(all_steps, all_times):
        top.plot(steps, times, lw=0.8)
    top.set_xlabel("step")
    top.set_ylabel("step time, slowest rank [s]")
    top.set_title("Time per step; one colour per segment (snapshot steps include the IO)")
    for start, mem in memory:
        bottom.plot(np.arange(len(mem)), mem, ".", ms=3, label=f"from step {start}")
    bottom.set_xlabel("rank")
    bottom.set_ylabel("peak memory [MB]")
    if len(memory) <= 12:
        bottom.legend(fontsize="small", ncol=3)
    fig.tight_layout()
    fig.savefig(flow_dir / "performance.png", dpi=150)
    plt.close(fig)
    print(f"Saved {flow_dir / 'performance.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Join AllStarsRun.py snapshots into the flow of every star.")
    parser.add_argument("--out", type=Path, default=Path("allstars"), help="The run's folder (default: allstars)")
    parser.add_argument("--every", type=int, default=100, help="Frame spacing in steps (default: 100)")
    parser.add_argument("--data", type=Path, default=None,
                        help="The cluster CSV, to store each star's row in the Gaia catalogue (gaia_row)")
    parser.add_argument("--sample", type=int, default=3000, help="Stars in the preview plot (default: 3000)")
    parser.add_argument("--performance-only", action="store_true", help="Only the speed/memory summary")
    args = parser.parse_args()
    performance(args.out)
    if not args.performance_only:
        assemble(args.out, args.every, args.data, args.sample)


if __name__ == "__main__":
    main()
