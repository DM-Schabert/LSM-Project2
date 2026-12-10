"""Cuts the small sample of the run with all stars that the closing slide animates.

The full flow (flow.npy, 715 MB: the position of every star at every 100th step, written by
other/all-stars-run/AssembleFlow.py) is not in the repository. This script reads it once and keeps,
for every 10th star that starts inside the view window, x and y at every 10th snapshot.
The stars of the sample that belong to the 5,000 nearest the median position (the subset of the
benchmarks) come first. No analysis: positions are only selected and rounded (16 bit over the window).

    python3 presentations/make_flow_sample.py <folder with flow.npy and flow_meta.npz>
    python3 presentations/build_talk.py
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "talk_src" / "flow_sample.json"
CX, CY, HALF_X, HALF_Y = 350.0, 450.0, 1354.0, 550.0     # view window: the dense core, seen along z [pc], as wide as a slide
RANGE_X, RANGE_Y = 1500.0, 700.0                         # 16 bit cover the centre +- range, so a star may leave the window a little
EVERY_STAR, EVERY_FRAME, BENCH = 10, 10, 5000

folder = Path(sys.argv[1])
flow = np.load(folder / "flow.npy", mmap_mode="r", allow_pickle=False)        # (frames, stars, 3) float32, pc
meta = np.load(folder / "flow_meta.npz", allow_pickle=False)
n_frames, n_stars, _ = flow.shape
assert len(meta["steps"]) == n_frames and len(meta["cluster_start"]) == n_stars

start3 = np.asarray(flow[0], dtype=np.float64)
start = start3[:, :2]
median = np.median(start3, axis=0)
dist = np.linalg.norm(start3 - median, axis=1)
bench_r = float(np.sort(dist)[BENCH - 1])                # the BENCH stars nearest the median position lie within this radius
inside = (np.abs(start[:, 0] - CX) < HALF_X) & (np.abs(start[:, 1] - CY) < HALF_Y)
stars = np.flatnonzero(inside)[::EVERY_STAR]
is_bench = dist[stars] <= bench_r
stars = np.concatenate([stars[is_bench], stars[~is_bench]])                  # the benchmark stars first
frames = np.arange(0, n_frames, EVERY_FRAME)
assert frames[-1] == n_frames - 1, "the last snapshot must be a key frame"

xy = np.stack([np.asarray(flow[f, :, :2], dtype=np.float64)[stars] for f in frames])       # (key frames, sample, 2)
q = np.clip(np.rint((xy - [CX, CY] + [RANGE_X, RANGE_Y]) / [2 * RANGE_X, 2 * RANGE_Y] * 65535), 0, 65535).astype("<u2")
sizes = np.bincount(meta["cluster_start"])

OUT.write_text(json.dumps({
    "source": f"flow.npy {flow.shape} {flow.dtype} and flow_meta.npz of the run with all stars (AssembleFlow.py)",
    "n_total": int(n_stars), "clusters": int(len(sizes)), "cluster_size": [int(sizes.min()), int(sizes.max())],
    "view": {"cx": CX, "cy": CY, "half_x": HALF_X, "half_y": HALF_Y, "range_x": RANGE_X, "range_y": RANGE_Y},
    "in_view": int(inside.sum()), "every": EVERY_STAR, "n": int(len(stars)),
    "bench": {"stars": BENCH, "n": int(is_bench.sum()), "x": round(float(median[0]), 1), "y": round(float(median[1]), 1), "r": round(bench_r, 1)},
    "frames": frames.tolist(), "steps": meta["steps"][frames].tolist(), "myr": meta["time_myr"][frames].tolist(),
    "xy": base64.b64encode(q.tobytes()).decode(),      # uint16, little endian, order [key frame][star][x, y]
}, separators=(",", ":")))
print(f"{OUT.name}: {len(stars)} of {int(inside.sum())} stars in the window ({inside.mean():.1%} of all), {int(is_bench.sum())} of them in the "
      f"benchmark subset (r = {bench_r:.1f} pc around {np.round(median, 1)}), {len(frames)} key frames, {OUT.stat().st_size // 1024} KB")
