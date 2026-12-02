"""Deterministic check of how the Balancer measures speed (no MPI, no timing).

Synthetic windows of 20 steps for 48 ranks, each step 400 stars x 19 200
interactions at 0.85 s (a normal core). For each case, what speed each rank
gets and which gain the Balancer would predict, with --balance-measure total
and median:

    equal      every rank normal                          -> no move with either
    slow core  one rank 12 % slower in every step         -> both see ~11 % (move)
    turbo      24 ranks 11 % faster in every step         -> both see ~5 % (move)
    burst      one node's ranks: in each step one of them
               +280 ms (the HPC bursts, job 30521098)     -> total sees a gain, median none
    spiky      one rank 4x slower in a random quarter of
               its steps                                  -> total sees a big gain, median none

Run: python3 TestBalanceMeasure.py   (exit code 0 = all as expected)
"""
import argparse
import sys
from typing import Callable, Dict, Tuple

import numpy as np

import HierarchicalImplementation as hier

RANKS, STEPS, WORK, SECONDS = 48, 20, 400 * 19_200, 0.85
THRESHOLD = 0.02


def window(seconds: np.ndarray, measure: str) -> np.ndarray:
    """Every rank's _measure() row for a window with these per-step force times (ranks x steps)."""
    rows = []
    for rank_seconds in seconds:
        args = argparse.Namespace(balance="dynamic", balance_window=STEPS, balance_threshold=THRESHOLD,
                                  balance_min_seconds=0.0, balance_warmup=0, balance_measure=measure)
        b = hier.Balancer(args)
        b.samples = [(float(WORK), float(t)) for t in rank_seconds]
        rows.append(b._measure())
    return np.array(rows)


def gain(seconds: np.ndarray, measure: str) -> float:
    rate, step_work, step_seconds, _ = window(seconds, measure).T
    return hier.predicted_gain(rate, step_work, step_seconds)


def cases() -> Dict[str, Tuple[np.ndarray, bool, bool]]:
    """name -> (per-step seconds, should total move?, should median move?)"""
    rng = np.random.default_rng(1)
    base = SECONDS * (1 + 0.005 * rng.standard_normal((RANKS, STEPS)))   # 0.5 % jitter
    out: Dict[str, Tuple[np.ndarray, bool, bool]] = {"equal": (base, False, False)}
    slow = base.copy(); slow[9] *= 1.12
    out["slow core"] = (slow, True, True)
    turbo = base.copy(); turbo[:24] /= 1.11
    out["turbo"] = (turbo, True, True)
    burst = base.copy()
    for step in range(STEPS):
        burst[24 + rng.integers(24), step] += 0.28
    out["burst"] = (burst, True, False)
    spiky = base.copy()
    hits = rng.random(STEPS) < 0.25
    spiky[5, hits] *= 4
    out["spiky"] = (spiky, True, False)
    return out


def main() -> int:
    fails = 0
    print(f"{'case':<10} {'total':>8} {'median':>8}   (predicted gain; a move needs > {100 * THRESHOLD:g} %)")
    for name, (seconds, want_total, want_median) in cases().items():
        g_total, g_median = gain(seconds, "total"), gain(seconds, "median")
        ok = (g_total > THRESHOLD) == want_total and (g_median > THRESHOLD) == want_median
        fails += not ok
        print(f"{name:<10} {100 * g_total:7.1f}% {100 * g_median:7.1f}%   {'OK' if ok else 'UNEXPECTED'}")
    print("PASSED" if fails == 0 else f"FAILED ({fails})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
