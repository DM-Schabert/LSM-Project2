"""Where does the waiting come from? Analyse a --trace file from HierarchicalImplementation.py.

    python3 analyse_trace.py profile_<jobid>/trace.npz [--skip 5] [--plot trace.png]

A step ends when its slowest rank ends, so every step costs (roughly) the
slowest rank's force time, and the other ranks wait for it. This script
splits that waiting into two parts:

    systematic   some ranks are slower in EVERY step (a slower node or core):
                 max over ranks of the rank's mean force time - the mean over ranks
    step-to-step a DIFFERENT rank is the slowest in different steps (jitter):
                 the rest of mean_s(max_p F - mean_p F)

and checks whether slow steps hit whole nodes at once (node-wide events, e.g.
memory or the operating system) or single ranks. The first --skip steps are
left out (start-up, first allocations).

The plot: top, every rank's force time per step minus that step's average over
ranks (blue = faster, red = slower than average); bottom, each rank's mean force
time over the run. Ranks are grouped by node.
"""

import argparse
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("trace", type=Path)
ap.add_argument("--skip", type=int, default=5, help="Leave out the first K steps (default: 5)")
ap.add_argument("--plot", type=Path, default=None, help="PNG to save (default: next to the trace)")
a = ap.parse_args()

d = np.load(a.trace, allow_pickle=False)
cols = [str(c) for c in d["columns"]]
t = d["times"][:, a.skip:, :] * 1e3                       # (ranks, steps, columns), ms
hosts = np.array([str(h) for h in d["hosts"]])
P, S, _ = t.shape
if S < 2:
    raise SystemExit(f"Only {S} steps after --skip {a.skip}")
col = {c: i for i, c in enumerate(cols)}
F = t[:, :, col["forces"]]                                # force time, (P, S)
W = t[:, :, col["communication"]] + t[:, :, col["sync"]]  # time in MPI calls: transfer + waiting
step = t[:, :, col["wall"]].max(axis=0)                   # what a step really costs (stop check included)
node_names = list(dict.fromkeys(hosts))                   # in rank order
node_of = np.array([node_names.index(h) for h in hosts])

print(f"{a.trace}: {d['variant']} on {d['data']}, {P} ranks on {len(node_names)} node(s), "
      f"{S} steps after skipping {a.skip}, tile rows {int(d['tile_rows'])}")
print(f"step (slowest rank, incl. stop check): mean {step.mean():.1f} ms, median {np.median(step):.1f}, "
      f"min {step.min():.1f}, max {step.max():.1f}")
print(f"force time per rank and step: mean {F.mean():.1f} ms; time in MPI calls per rank and step: "
      f"mean {W.mean():.1f} ms, min over ranks {W.mean(axis=1).min():.1f} ms")

# ---- the split
excess = F.max(axis=0) - F.mean(axis=0)                   # per step: slowest rank minus the average
rank_mean = F.mean(axis=1)
systematic = rank_mean.max() - rank_mean.mean()
total_excess = excess.mean()
print("\nWaiting caused by the slowest rank, per step (forces only):")
print(f"  slowest minus average, mean over steps: {total_excess:6.1f} ms  "
      f"({100 * total_excess / step.mean():.1f} % of a step)")
print(f"  systematic (slowest rank's mean - all ranks' mean): {systematic:6.1f} ms")
print(f"  step-to-step (the rest): {total_excess - systematic:6.1f} ms")

# ---- per node
print("\nPer node: mean force time per step, and how often the step's slowest rank is there")
slowest = F.argmax(axis=0)
for k, name in enumerate(node_names):
    on = node_of == k
    share = np.mean(node_of[slowest] == k)
    print(f"  {name:14s} {on.sum():3d} ranks  forces {rank_mean[on].mean():8.1f} ms "
          f"(ranks {rank_mean[on].min():.1f}-{rank_mean[on].max():.1f})  "
          f"slowest rank there in {100 * share:5.1f} % of steps (fair share {100 * on.mean():.0f} %)")
counts = np.bincount(slowest, minlength=P)
top = np.argsort(counts)[::-1][:5]
print("  ranks most often the slowest: " +
      ", ".join(f"rank {r} ({hosts[r]}) {counts[r]}x" for r in top if counts[r] > 0))
print(f"  distinct ranks that were the slowest at least once: {np.count_nonzero(counts)} of {P}")

# ---- node-wide or single-rank events? correlate each rank's own deviations
dev = F - rank_mean[:, None]
std = dev.std(axis=1)
ok = std > 0
z = np.zeros_like(dev)
z[ok] = dev[ok] / std[ok, None]
corr = (z @ z.T) / S
same = node_of[:, None] == node_of[None, :]
off_diag = ~np.eye(P, dtype=bool)
same_node = corr[same & off_diag].mean() if (same & off_diag).any() else float("nan")
other_node = corr[~same].mean() if (~same).any() else float("nan")
print(f"\nCorrelation of slow steps between ranks: same node {same_node:+.2f}, different nodes {other_node:+.2f}")
print("  (near 0: each rank has its own hiccups; clearly > 0 on the same node: node-wide events)")

# ---- the worst steps
spike = np.argsort(excess)[::-1][:5]
print("\nWorst steps (slowest rank minus average):")
for s in spike:
    r = int(F[:, s].argmax())
    late = np.argsort(F[:, s])[::-1][:3]
    print(f"  step {s + a.skip:5d}: +{excess[s]:6.1f} ms, slowest rank {r} ({hosts[r]}), "
          f"top 3 ranks {list(map(int, late))}, step {step[s]:.1f} ms")
med, mad = np.median(excess), np.median(np.abs(excess - np.median(excess)))
n_spikes = int(np.sum(excess > med + 5 * max(mad, 1e-9)))
print(f"  steps more than 5 MAD above the median excess: {n_spikes} of {S}")

# ---- plot
out = a.plot or a.trace.with_suffix(".png")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
except ImportError:
    print("\nmatplotlib not available: no plot")
    raise SystemExit(0)

TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
diverging = LinearSegmentedColormap.from_list("blue_gray_red", ["#1757ac", "#efefef", "#ec4647"])
rel = F - F.mean(axis=0, keepdims=True)
lim = max(np.percentile(np.abs(rel), 99), 1e-6)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), height_ratios=[3, 1.3], constrained_layout=True)
im = ax1.imshow(rel, aspect="auto", interpolation="nearest", cmap=diverging,
                norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim),
                extent=(a.skip - 0.5, a.skip + S - 0.5, P - 0.5, -0.5))
bar = fig.colorbar(im, ax=ax1, pad=0.01)
bar.set_label("force time minus the step's average over ranks (ms)", color=TEXT2)
bar.outline.set_visible(False)
ax1.set_xlabel("step", color=TEXT2)
ax1.set_ylabel("rank", color=TEXT2)
ax1.set_title(f"Force time per rank and step, relative to the step's average: {d['variant']}, "
              f"{P} ranks", loc="left", color=TEXT, fontsize=11)
for k in range(1, len(node_names)):  # node boundaries
    edge = np.nonzero(node_of == k)[0].min() - 0.5
    ax1.axhline(edge, color=TEXT, linewidth=1)

# dots, not bars: the axis is zoomed in on the few-percent differences, and bars would have to start at 0
ax2.plot(np.arange(P), rank_mean, linestyle="none", marker="o", markersize=5, color="#257de0")
pad = 0.15 * max(rank_mean.max() - rank_mean.min(), 1e-6)
ax2.set_ylim(rank_mean.min() - pad, rank_mean.max() + 2 * pad)
ax2.set_xlim(-0.5, P - 0.5)
ax2.set_xlabel("rank", color=TEXT2)
ax2.set_ylabel("mean force time (ms)", color=TEXT2)
ax2.grid(axis="y", color=GRID, linewidth=0.8)
ax2.set_axisbelow(True)
for k, name in enumerate(node_names):
    ranks = np.nonzero(node_of == k)[0]
    ax2.text(ranks.mean(), ax2.get_ylim()[1], name, ha="center", va="bottom", color=TEXT2, fontsize=9)
    if k:
        ax2.axvline(ranks.min() - 0.5, color=TEXT, linewidth=1)
for ax in (ax1, ax2):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT2)
fig.savefig(out, dpi=150)
print(f"\nSaved {out}")