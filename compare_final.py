"""Compare a --save-final CSV with a reference one (e.g. a v3 run against v1).

    python3 compare_final.py reference.csv other.csv [--tol 1e-9] [--exact]

Prints the largest relative difference in positions and velocities and checks
that the star count, the masses and merged_from are the same. --exact demands
bit-identical positions and velocities (v3a against v1). Exit code 0 = PASSED.
"""

import argparse
import sys

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("reference")
ap.add_argument("other")
ap.add_argument("--tol", type=float, default=1e-9)
ap.add_argument("--exact", action="store_true")
a = ap.parse_args()

# float_precision="round_trip": pandas' default parser can be one bit off in the last digit
ref = pd.read_csv(a.reference, float_precision="round_trip")
oth = pd.read_csv(a.other, float_precision="round_trip")
problems = []
if len(ref) != len(oth):
    print(f"FAILED: {len(ref)} stars in the reference, {len(oth)} in the other")
    sys.exit(1)
if not np.array_equal(ref["merged_from"].to_numpy(), oth["merged_from"].to_numpy()):
    problems.append("merged_from differs")
if not np.allclose(ref["mass_msun"].to_numpy(), oth["mass_msun"].to_numpy(), rtol=1e-12, atol=0):
    problems.append("masses differ")

worst = {}
for name, cols in (("position", ["x_pc", "y_pc", "z_pc"]), ("velocity", ["vx_kms", "vy_kms", "vz_kms"])):
    r, o = ref[cols].to_numpy(), oth[cols].to_numpy()
    scale = max(float(np.abs(r).max()), 1e-300)
    worst[name] = float(np.abs(r - o).max()) / scale
    if a.exact and not np.array_equal(r, o):
        problems.append(f"{name}s not bit-identical")
    elif worst[name] > a.tol:
        problems.append(f"{name} difference {worst[name]:.2e} > {a.tol:.0e}")

print(f"{len(ref)} stars; max relative difference: position {worst['position']:.2e}, "
      f"velocity {worst['velocity']:.2e}" + (" (bit-identical)" if max(worst.values()) == 0 else ""))
print("FAILED: " + "; ".join(problems) if problems else "PASSED")
sys.exit(1 if problems else 0)
