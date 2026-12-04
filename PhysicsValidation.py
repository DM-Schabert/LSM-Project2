"""Physics validation of the N-body code: does it solve the equations it claims to solve?

The MPI versions are already validated against the serial program (bit-identical
or within a tolerance; batch.sh MODE=validate, validate_hier.sh, compare_final.py).
This script closes the other half of the chain: it checks that the serial
physics itself is right. Together:

    physics correct (this script)  +  parallel == serial (validate scripts)
    =>  every parallel strategy is physically correct.

It uses the project's own kernel and time step, imported from
SerialImplementation.py (or the tiled kernel from ParallelImplementation.py
with --kernel tiled), so it validates the code that produced the timings, not a
re-implementation. It runs as ONE process, no mpirun needed: it works the same
on a laptop and on the HPC.

Tests (pick with --tests, default: all that can run):

  twobody  Two stars on a circular orbit, against the exact (Kepler) solution.
           The Poisson brief's "compare with the known solution". The softened
           force still has an exact circular orbit: omega^2 = G M / (a^2 + eps^2)^1.5.
           Runs several dt and measures the convergence ORDER (the integrator,
           semi-implicit/symplectic Euler, is first order: error ~ dt).
           Also: energy bounded, angular momentum and momentum conserved to
           round-off, and our integrator loop == SerialImplementation.step, bit for bit.

  plummer  A Plummer sphere in equilibrium (Aarseth, Henon & Wielen 1974
           sampling). Checks the sampled density against the analytic mass
           profile (Kolmogorov-Smirnov), then runs a few crossing times and
           checks that it STAYS in equilibrium: virial ratio 2K/|W| ~ 1,
           half-mass radius constant, density profile unchanged, energy conserved
           (and the energy error shrinks when dt is halved).

  merge    A collapsing cloud with a merge radius, run through the production
           SerialImplementation.step (merging included). Merges must conserve
           mass exactly, momentum and the centre-of-mass motion to round-off.
           Energy is NOT conserved by a merge (it is inelastic); it is reported.

  gaia     The real setup: a Gaia subset, cold start, merging off. Checks
           momentum, angular momentum and energy conservation over the run,
           with dt and dt/2, and reports how well dt resolves the tightest pair
           (steps per orbit). Skipped if the subset file does not exist.

  final    Conservation checks on final-state CSVs written by ANY
           implementation (--save-final from the serial, MPI, ring, 2D, hier
           programs), against the initial subset: --final FILE [FILE ...]
           --initial SUBSET.csv. Lets you check the parallel runs' physics directly.

Output (in --out, default PhysicsValidation/): a summary table
(PhysicsValidationSummary.md and .csv) with value, limit and PASS/FAIL per
check, and figures (PNG + PDF, no titles, for the report). Exit code 0 if
every check passed, 1 otherwise.

Usage (from the folder with SerialImplementation.py):
    python3 PhysicsValidation.py --quick                    # laptop, ~1 minute
    python3 PhysicsValidation.py                            # full, ~10-20 min on one HPC core
    python3 PhysicsValidation.py --tests twobody plummer
    python3 PhysicsValidation.py --gaia-data gaia_subsets/gaia_nearest_1000.csv --gaia-steps 2000
    python3 PhysicsValidation.py --tests final --initial gaia_subsets/gaia_nearest_1000.csv \\
            --final final_serial_123.csv final_mpi_123.csv --softening 0.01
    python3 PhysicsValidation.py --kernel tiled             # the tiled kernel (imports mpi4py)
On the HPC: bsub < chapters/2.6-validation/physics/PhysicsValidation.sh

Units as in SerialImplementation.py: pc, km/s, M_sun, time pc/(km/s) ~ 0.978 Myr.
"""

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")  # before SerialImplementation imports pyplot
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import SerialImplementation as serial  # noqa: E402

G: float = serial.G
FloatArray = np.ndarray
Kernel = Callable[[FloatArray, FloatArray], FloatArray]

# Categorical series colours, fixed order (blue, orange, aqua, yellow, magenta); grey for references
C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
SERIES = (C1, C2, C3, C4, C5)
REF = "#8a8a8a"
TINY: float = 1e-300


# ---------------------------------------------------------------- bookkeeping

@dataclass
class Check:
    test: str
    name: str
    value: float
    limit: str
    status: str   # PASS, FAIL, INFO, SKIP
    note: str = ""


CHECKS: List[Check] = []


def check(test: str, name: str, value: float, ok: Optional[bool], limit: str, note: str = "") -> None:
    """Record one check. ok=None means: reported, not judged (INFO)."""
    status = "INFO" if ok is None else ("PASS" if ok else "FAIL")
    CHECKS.append(Check(test, name, float(value), limit, status, note))
    print(f"  [{status}] {name}: {value:.3e}  (limit {limit}){'  - ' + note if note else ''}", flush=True)


def skip(test: str, reason: str) -> None:
    CHECKS.append(Check(test, "skipped", float("nan"), "", "SKIP", reason))
    print(f"  [SKIP] {reason}", flush=True)


# ---------------------------------------------------------------- the code under test

def make_kernel(kind: str, softening: float, tile_rows: int) -> Kernel:
    """Accelerations of all stars from all stars, with the project's kernel (merging off)."""
    if kind == "row":
        def row(pos: FloatArray, m: FloatArray) -> FloatArray:
            return serial.compute_accelerations(pos, m, softening, 0.0)[0]
        return row
    import ParallelImplementation as par  # imports mpi4py; only needed for the tiled kernel

    def tiled(pos: FloatArray, m: FloatArray) -> FloatArray:
        return par.block_accelerations(pos, 0, pos, m, 0, softening, 0.0, tile_rows)[0]
    return tiled


def advance(pos: FloatArray, vel: FloatArray, m: FloatArray, dt: float, steps: int, acc: Kernel,
            every: int = 0, observe: Optional[Callable[[int, FloatArray, FloatArray], None]] = None) -> None:
    """The production integrator (SerialImplementation.step with merging off), in place:
    kick v += a dt, then drift x += v dt. observe(k, pos, vel) after step k if k % every == 0."""
    for k in range(1, steps + 1):
        a = acc(pos, m)
        vel += a * dt
        pos += vel * dt
        if observe is not None and every and k % every == 0:
            observe(k, pos, vel)


def make_stars(pos: FloatArray, vel: FloatArray, m: FloatArray) -> "serial.Stars":
    n = len(m)
    return serial.Stars(positions=pos.copy(), velocities=vel.copy(), masses=m.copy(),
                        members=np.ones(n, dtype=np.int64), owner=np.arange(n, dtype=np.int64),
                        sptypes=np.full(n, "M", dtype="<U1"), sptype_guessed=np.zeros(n, dtype=bool))


# ---------------------------------------------------------------- diagnostics

def pair_chunks(n: int, budget: int = 1 << 21):
    """Row ranges so that one block of (rows x n) pairs stays around `budget` elements."""
    rows = max(1, budget // max(n, 1))
    for i0 in range(0, n, rows):
        yield i0, min(n, i0 + rows)


def potential_energy(pos: FloatArray, m: FloatArray, eps: float) -> float:
    """W = -G sum_{i<j} m_i m_j / sqrt(r_ij^2 + eps^2): the potential whose gradient is the code's force."""
    n = len(m)
    total = 0.0
    for i0, i1 in pair_chunks(n):
        d = pos[np.newaxis, :, :] - pos[i0:i1, np.newaxis, :]
        r2 = np.einsum("ijk,ijk->ij", d, d) + eps * eps
        inv = 1.0 / np.sqrt(r2)
        inv[np.arange(i1 - i0), np.arange(i0, i1)] = 0.0          # no self-energy
        total += float(m[i0:i1] @ (inv @ m))
    return -0.5 * G * total                                       # every pair counted twice


def kinetic_energy(vel: FloatArray, m: FloatArray) -> float:
    return 0.5 * float(np.sum(m * np.einsum("ij,ij->i", vel, vel)))


def momentum(vel: FloatArray, m: FloatArray) -> FloatArray:
    return np.sum(m[:, None] * vel, axis=0)


def angular_momentum(pos: FloatArray, vel: FloatArray, m: FloatArray) -> FloatArray:
    return np.sum(m[:, None] * np.cross(pos, vel), axis=0)


def momentum_scale(vel: FloatArray, m: FloatArray) -> float:
    """sum m |v|: what a momentum error is measured against (|P| itself is ~0)."""
    return float(np.sum(m * np.linalg.norm(vel, axis=1)))


def angular_scale(pos: FloatArray, vel: FloatArray, m: FloatArray) -> float:
    return float(np.sum(m * np.linalg.norm(pos, axis=1) * np.linalg.norm(vel, axis=1)))


def tightest_pair(pos: FloatArray, m: FloatArray, eps: float) -> Tuple[float, float, int, int]:
    """(separation, shortest softened dynamical time sqrt((r^2+eps^2)^1.5 / G(m_i+m_j)), i, j)."""
    n = len(m)
    best = (np.inf, np.inf, -1, -1)
    for i0, i1 in pair_chunks(n):
        d = pos[np.newaxis, :, :] - pos[i0:i1, np.newaxis, :]
        r2 = np.einsum("ijk,ijk->ij", d, d)
        r2[np.arange(i1 - i0), np.arange(i0, i1)] = np.inf
        t2 = (r2 + eps * eps) ** 1.5 / (G * (m[i0:i1, None] + m[None, :]))
        k = int(np.argmin(t2))
        a, b = divmod(k, n)
        if t2[a, b] < best[1] ** 2:
            best = (float(np.sqrt(r2[a, b])), float(np.sqrt(t2[a, b])), i0 + a, b)
    return best


def save(fig: plt.Figure, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure: {out / name}.png/.pdf", flush=True)


def style(ax: plt.Axes) -> None:
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def loglog_slope(x: Sequence[float], y: Sequence[float]) -> float:
    x, y = np.log(np.asarray(x)), np.log(np.maximum(np.asarray(y), TINY))
    return float(np.polyfit(x, y, 1)[0])


# ---------------------------------------------------------------- test 1: two-body vs Kepler

def test_twobody(args: argparse.Namespace, acc: Kernel, out: Path) -> None:
    print("\n== twobody: circular orbit against the exact solution", flush=True)
    m = np.array([args.tb_m1, args.tb_m2], dtype=np.float64)
    a, eps, M = args.tb_separation, args.softening, float(m.sum())
    omega = np.sqrt(G * M / (a * a + eps * eps) ** 1.5)
    period = 2 * np.pi / omega
    print(f"  m = {m[0]:g} + {m[1]:g} M_sun, a = {a:g} pc, eps = {eps:g} pc: period {period:.3f} "
          f"time units ({period * serial.MYR_PER_TIME_UNIT:.2f} Myr), {args.tb_orbits:g} orbit(s)")

    def initial() -> Tuple[FloatArray, FloatArray]:
        rel_r, rel_v = np.array([a, 0.0, 0.0]), np.array([0.0, omega * a, 0.0])
        pos = np.array([-m[1] / M * rel_r, m[0] / M * rel_r]) + 5.0   # off the origin: no help from symmetry
        vel = np.array([-m[1] / M * rel_v, m[0] / M * rel_v]) + np.array([0.3, -0.2, 0.1])  # moving COM
        return pos, vel

    # Our loop must be the production step, bit for bit (only checkable with the row kernel)
    if args.kernel == "row":
        pos, vel = initial()
        stars = make_stars(pos, vel, m)
        perf = serial.Perf()
        for _ in range(50):
            stars, _ = serial.step(stars, args.dt, eps, 0.0, perf)
        advance(pos, vel, m, args.dt, 50, acc)
        same = bool(np.array_equal(pos, stars.positions) and np.array_equal(vel, stars.velocities))
        check("twobody", "integrator loop == SerialImplementation.step (50 steps, bit for bit)",
              0.0 if same else 1.0, same, "bit-identical")

    dts = sorted({float(x) for x in args.tb_dts} | {args.dt}, reverse=True)
    rows = []
    traces: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
    for dt in dts:
        pos, vel = initial()
        steps = int(round(args.tb_orbits * period / dt))
        t_end = steps * dt
        E0 = kinetic_energy(vel, m) + potential_energy(pos, m, eps)
        L0 = angular_momentum(pos, vel, m)
        P0 = momentum(vel, m)
        Lscale, Pscale = angular_scale(pos - pos.mean(0), vel, m), momentum_scale(vel, m)
        rec_every = max(1, steps // 2000)
        ts, rel, dE = [], [], []
        worst = {"E": 0.0, "L": 0.0, "P": 0.0, "R": 0.0}

        def observe(k: int, p: FloatArray, v: FloatArray) -> None:
            r = p[1] - p[0]
            E = kinetic_energy(v, m) + potential_energy(p, m, eps)
            worst["E"] = max(worst["E"], abs(E - E0) / abs(E0))
            worst["L"] = max(worst["L"], float(np.linalg.norm(angular_momentum(p, v, m) - L0)) / Lscale)
            worst["P"] = max(worst["P"], float(np.linalg.norm(momentum(v, m) - P0)) / Pscale)
            worst["R"] = max(worst["R"], abs(float(np.linalg.norm(r)) - a) / a)
            t = k * dt
            ts.append(t)
            rel.append(float(np.linalg.norm(r - a * np.array([np.cos(omega * t), np.sin(omega * t), 0.0]))) / a)
            dE.append((E - E0) / abs(E0))

        t0 = time.perf_counter()
        advance(pos, vel, m, dt, steps, acc, every=rec_every, observe=observe)
        exact = a * np.array([np.cos(omega * t_end), np.sin(omega * t_end), 0.0])
        err = float(np.linalg.norm((pos[1] - pos[0]) - exact)) / a
        rows.append({"dt": dt, "steps": steps, "steps_per_orbit": period / dt, "position_error": err,
                     "max_energy_error": worst["E"], "max_radius_error": worst["R"],
                     "max_L_error": worst["L"], "max_P_error": worst["P"]})
        print(f"  dt = {dt:g}: {steps} steps ({period / dt:.0f} per orbit), position error {err:.3e} a, "
              f"max |dE/E| {worst['E']:.2e}, max |dr|/a {worst['R']:.2e}  [{time.perf_counter() - t0:.1f} s]",
              flush=True)
        traces[dt] = (np.array(ts) / period, np.array(rel))

    table = pd.DataFrame(rows)
    table.to_csv(out / "TwoBodyConvergence.csv", index=False)
    prod = table[table.dt == args.dt].iloc[0]
    order = loglog_slope(table.dt, table.position_error)
    e_order = loglog_slope(table.dt, table.max_energy_error)
    check("twobody", "convergence order of the position error (first-order integrator: ~1)",
          order, 0.8 <= order <= 1.3, "0.8 to 1.3")
    check("twobody", "convergence order of the max energy error (at least first order)", e_order, e_order >= 0.8,
          ">= 0.8", "2 on a circular orbit: there a is perpendicular to v")
    check("twobody", f"position error after {args.tb_orbits:g} orbit(s) at dt = {args.dt:g}, / a",
          prod.position_error, prod.position_error < 1e-2, "< 1e-2")
    check("twobody", f"max |dE/E| at dt = {args.dt:g} (bounded, not drifting)",
          prod.max_energy_error, prod.max_energy_error < 1e-3, "< 1e-3")
    check("twobody", "max angular momentum change, / sum m|r||v|", table.max_L_error.max(),
          table.max_L_error.max() < 1e-10, "< 1e-10", "exact for kick-drift with central forces: round-off only")
    check("twobody", "max momentum change, / sum m|v|", table.max_P_error.max(),
          table.max_P_error.max() < 1e-10, "< 1e-10", "round-off only")

    # Figures: the error along the orbit for every dt, and the convergence
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for (dt, (t, err)), col in zip(sorted(traces.items(), reverse=True), SERIES):
        ax.semilogy(t, np.maximum(err, 1e-17), color=col, linewidth=1.3, label=f"dt = {dt:g}")
    ax.set_xlabel("time [orbits]")
    ax.set_ylabel("|r$_{code}$ - r$_{exact}$| / a")
    ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
    style(ax)
    save(fig, out, "TwoBodyError")

    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.loglog(table.dt, table.position_error, "o-", color=C1, linewidth=1.5, markersize=6,
              label="position error / a")
    ax.loglog(table.dt, table.max_energy_error, "s-", color=C2, linewidth=1.5, markersize=6,
              label="max |ΔE/E|")
    ref = 0.3 * table.position_error.iloc[-1] * (table.dt / table.dt.iloc[-1])
    ax.loglog(table.dt, ref, color=REF, linestyle=":", linewidth=1.2, label="∝ dt (first order)")
    ax.axvline(args.dt, color=REF, linewidth=0.6)
    ax.text(args.dt, ax.get_ylim()[1], " production dt", color=REF, fontsize=8, va="top")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("time step dt [pc/(km/s)]")
    ax.set_ylabel("error after the run")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    style(ax)
    save(fig, out, "TwoBodyConvergence")


# ---------------------------------------------------------------- test 2: Plummer sphere

def plummer_sphere(n: int, a: float, m_star: float, rng: np.random.Generator,
                   mass_cut: float) -> Tuple[FloatArray, FloatArray, FloatArray]:
    """Aarseth, Henon & Wielen (1974): equal masses, isotropic, in virial equilibrium."""
    M = n * m_star

    def directions(k: int) -> FloatArray:
        z = rng.uniform(-1, 1, k)
        phi = rng.uniform(0, 2 * np.pi, k)
        s = np.sqrt(1 - z * z)
        return np.column_stack([s * np.cos(phi), s * np.sin(phi), z])

    x = rng.uniform(1e-12, mass_cut, n)                      # mass fraction inside r
    r = a / np.sqrt(x ** (-2.0 / 3.0) - 1.0)
    pos = r[:, None] * directions(n)
    q = np.empty(n)
    todo = np.arange(n)
    while todo.size:                                         # von Neumann: g(q) = q^2 (1 - q^2)^3.5
        x4, x5 = rng.uniform(0, 1, todo.size), rng.uniform(0, 1, todo.size)
        ok = 0.1 * x5 < x4 ** 2 * (1 - x4 ** 2) ** 3.5
        q[todo[ok]] = x4[ok]
        todo = todo[~ok]
    v_esc = np.sqrt(2 * G * M) * (r * r + a * a) ** -0.25
    vel = (q * v_esc)[:, None] * directions(n)
    m = np.full(n, m_star)
    pos -= np.average(pos, axis=0, weights=m)
    vel -= np.average(vel, axis=0, weights=m)
    return pos, vel, m


def plummer_cdf(r: FloatArray, a: float, mass_cut: float) -> FloatArray:
    return (r ** 3 / (r * r + a * a) ** 1.5) / mass_cut


def ks_distance(r: FloatArray, a: float, mass_cut: float) -> float:
    r = np.sort(r)
    n = len(r)
    F = plummer_cdf(r, a, mass_cut)
    i = np.arange(1, n + 1)
    return float(max(np.max(np.abs(F - i / n)), np.max(np.abs(F - (i - 1) / n))))


def ks_two_sample(x: FloatArray, y: FloatArray) -> float:
    """Largest gap between the empirical distribution functions of x and y."""
    x, y = np.sort(x), np.sort(y)
    grid = np.concatenate([x, y])
    fx = np.searchsorted(x, grid, side="right") / len(x)
    fy = np.searchsorted(y, grid, side="right") / len(y)
    return float(np.max(np.abs(fx - fy)))


def lagrangian_radii(pos: FloatArray, m: FloatArray, fractions: Sequence[float]) -> FloatArray:
    centre = np.average(pos, axis=0, weights=m)
    r = np.linalg.norm(pos - centre, axis=1)
    order = np.argsort(r)
    cum = np.cumsum(m[order]) / m.sum()
    return np.array([r[order][np.searchsorted(cum, f)] for f in fractions])


def test_plummer(args: argparse.Namespace, acc: Kernel, out: Path) -> None:
    print("\n== plummer: equilibrium sphere, against the analytic profile", flush=True)
    n, a, eps, cut = args.plummer_n, args.plummer_a, args.softening, 0.999
    M = n * 1.0
    E_th = -3 * np.pi * G * M * M / (64 * a)
    t_cr = G * M ** 2.5 / (2 * abs(E_th)) ** 1.5
    fractions = (0.1, 0.5, 0.9)
    exact_lr = a / np.sqrt(np.array(fractions) ** (-2.0 / 3.0) - 1.0)
    pos0, vel0, m = plummer_sphere(n, a, 1.0, np.random.default_rng(args.seed), cut)
    print(f"  N = {n}, a = {a:g} pc, eps = {eps:g} pc: crossing time {t_cr:.3f} time units "
          f"= {t_cr / args.dt:.0f} steps; running {args.plummer_tcr:g} crossing times")

    D_crit = 1.63 / np.sqrt(n)                               # KS, 1 % significance
    D0 = ks_distance(np.linalg.norm(pos0, axis=1), a, cut)
    check("plummer", "KS distance, initial radii vs analytic Plummer M(<r)", D0, D0 < D_crit,
          f"< {D_crit:.3f} (1 %)", "checks the sampling")

    def run(dt: float, record: bool) -> Dict[str, np.ndarray]:
        pos, vel = pos0.copy(), vel0.copy()
        steps = int(round(args.plummer_tcr * t_cr / dt))
        every = max(1, steps // 60)
        W0 = potential_energy(pos, m, eps)
        E0 = kinetic_energy(vel, m) + W0
        Pscale = momentum_scale(vel, m)
        rec: Dict[str, list] = {"t": [0.0], "Q": [2 * kinetic_energy(vel, m) / abs(W0)], "dE": [0.0],
                                "lr": [lagrangian_radii(pos, m, fractions)], "P": [0.0]}

        def observe(k: int, p: FloatArray, v: FloatArray) -> None:
            W = potential_energy(p, m, eps)
            K = kinetic_energy(v, m)
            rec["t"].append(k * dt)
            rec["Q"].append(2 * K / abs(W))
            rec["dE"].append((K + W - E0) / abs(E0))
            if record:
                rec["lr"].append(lagrangian_radii(p, m, fractions))
            rec["P"].append(float(np.linalg.norm(momentum(v, m))) / Pscale)

        t0 = time.perf_counter()
        advance(pos, vel, m, dt, steps, acc, every=every, observe=observe)
        print(f"  dt = {dt:g}: {steps} steps, max |dE/E| {np.max(np.abs(rec['dE'])):.2e}  "
              f"[{time.perf_counter() - t0:.1f} s]", flush=True)
        res = {k: np.array(v) for k, v in rec.items()}
        res["pos"], res["E0"] = pos, np.array(E0)
        return res

    main_run = run(args.dt, record=True)
    lr = main_run["lr"]
    check("plummer", "initial virial ratio 2K/|W|", main_run["Q"][0], abs(main_run["Q"][0] - 1) < 0.1,
          "1 ± 0.1")
    Qmean = float(np.mean(main_run["Q"][len(main_run["Q"]) // 2:]))
    check("plummer", "mean virial ratio, second half of the run", Qmean, abs(Qmean - 1) < 0.1, "1 ± 0.1",
          "stays in equilibrium")
    drift = float(abs(lr[-1, 1] / lr[0, 1] - 1))
    drift_lim = max(0.1, 2 / np.sqrt(n))                      # small N: sampling noise of r_50
    check("plummer", "half-mass radius change over the run", drift, drift < drift_lim, f"< {drift_lim:.2f}")
    r_start = np.linalg.norm(pos0 - pos0.mean(0), axis=1)
    r_end = np.linalg.norm(main_run["pos"] - main_run["pos"].mean(0), axis=1)
    D1 = ks_two_sample(r_start, r_end)
    D1_crit = 1.63 * np.sqrt(2.0 / n)                          # two-sample KS, 1 % significance
    check("plummer", "KS distance, final vs initial radii (two-sample)", D1, D1 < D1_crit,
          f"< {D1_crit:.3f} (1 %)", "the profile is kept")
    dE = float(np.max(np.abs(main_run["dE"])))
    check("plummer", f"max |dE/E| at dt = {args.dt:g}", dE, dE < 1e-2, "< 1e-2")
    check("plummer", "max |momentum| / sum m|v|", float(np.max(main_run["P"])),
          float(np.max(main_run["P"])) < 1e-10, "< 1e-10", "round-off only")
    half = None
    if not args.quick:
        half = run(args.dt / 2, record=False)
        dE2 = float(np.max(np.abs(half["dE"])))
        ratio = dE / max(dE2, TINY)
        check("plummer", "energy error ratio dt / (dt/2) (first order: ~2)", ratio, ratio > 1.4,
              "> 1.4", "the error shrinks with dt: it is a time-step error, not a bug")

    # Figures
    t = main_run["t"] / t_cr
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for k, (f, col) in enumerate(zip(fractions, (C1, C2, C3))):
        ax.plot(t, lr[:, k], color=col, linewidth=1.5)
        ax.axhline(exact_lr[k], color=REF, linestyle="--", linewidth=0.8)
        ax.text(t[-1] * 1.02, lr[-1, k], f"{int(f * 100)} %", color="#333333", fontsize=8, va="center")
    ax.set_xlim(0, t[-1] * 1.12)
    ax.set_xlabel("time [crossing times]")
    ax.set_ylabel("radius holding the mass fraction [pc]")
    ax.set_yscale("log")
    ax.text(0.02, 0.02, "dashed: analytic Plummer", color=REF, fontsize=8, va="bottom", transform=ax.transAxes)
    style(ax)
    save(fig, out, "PlummerLagrangianRadii")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    axes[0].plot(t, main_run["Q"], color=C1, linewidth=1.5)
    axes[0].axhline(1.0, color=REF, linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("time [crossing times]")
    axes[0].set_ylabel("virial ratio 2K/|W|")
    axes[1].semilogy(t[1:], np.maximum(np.abs(main_run["dE"][1:]), 1e-17), color=C1, linewidth=1.5,
                     label=f"dt = {args.dt:g}")
    if half is not None:
        axes[1].semilogy(half["t"][1:] / t_cr, np.maximum(np.abs(half["dE"][1:]), 1e-17), color=C2,
                         linewidth=1.5,
                         label=f"dt = {args.dt / 2:g}")
        axes[1].legend(frameon=False)
    axes[1].set_xlabel("time [crossing times]")
    axes[1].set_ylabel("|ΔE / E₀|")
    for ax in axes:
        style(ax)
    fig.tight_layout()
    save(fig, out, "PlummerVirialEnergy")

    fig, ax = plt.subplots(figsize=(5, 3.6))
    rr = np.logspace(np.log10(0.03 * a), np.log10(30 * a), 300)
    ax.semilogx(rr, plummer_cdf(rr, a, cut), color=REF, linestyle="--", linewidth=1.0, label="analytic")
    for p, col, lab in ((pos0, C1, "start"), (main_run["pos"], C2, "end")):
        r = np.sort(np.linalg.norm(p - p.mean(0), axis=1))
        ax.semilogx(r, np.arange(1, n + 1) / n, color=col, linewidth=1.3, label=lab)
    ax.set_xlabel("radius [pc]")
    ax.set_ylabel("mass fraction inside r")
    ax.legend(frameon=False, loc="upper left")
    style(ax)
    save(fig, out, "PlummerMassProfile")


# ---------------------------------------------------------------- test 3: merging

def test_merge(args: argparse.Namespace, out: Path) -> None:
    print("\n== merge: conservation through the production step with merging", flush=True)
    rng = np.random.default_rng(args.seed + 1)
    n, R = args.merge_n, 1.0
    u = rng.normal(size=(n, 3))
    pos = R * (u / np.linalg.norm(u, axis=1)[:, None]) * rng.uniform(0, 1, n)[:, None] ** (1 / 3) + 3.0
    vel = rng.normal(scale=0.3, size=(n, 3)) + np.array([0.2, 0.0, -0.1])
    m = rng.uniform(0.2, 2.0, n)
    stars = make_stars(pos, vel, m)
    M0, P0 = float(m.sum()), momentum(vel, m)
    X0, V0 = np.average(pos, axis=0, weights=m), P0 / M0
    E0 = kinetic_energy(vel, m) + potential_energy(pos, m, args.softening)
    Pscale = momentum_scale(vel, m)
    perf = serial.Perf()
    steps = args.merge_steps
    t0 = time.perf_counter()
    for _ in range(steps):
        stars, _ = serial.step(stars, args.dt, args.softening, args.merge_radius_test, perf)
    s = stars
    merged = n - s.count
    print(f"  {n} stars in a {R:g} pc ball, merge radius {args.merge_radius_test:g} pc, {steps} steps: "
          f"{merged} merged away, {s.count} left  [{time.perf_counter() - t0:.1f} s]")
    check("merge", "stars merged away (the test needs some)", merged, merged > 0, "> 0")
    check("merge", "total mass change, relative", abs(float(s.masses.sum()) - M0) / M0,
          abs(float(s.masses.sum()) - M0) / M0 < 1e-13, "< 1e-13")
    check("merge", "original stars accounted for (sum of members - N)", float(s.members.sum() - n),
          int(s.members.sum()) == n, "= 0")
    dP = float(np.linalg.norm(momentum(s.velocities, s.masses) - P0)) / Pscale
    check("merge", "momentum change / sum m|v|", dP, dP < 1e-10, "< 1e-10", "round-off only")
    t_end = steps * args.dt
    X = np.average(s.positions, axis=0, weights=s.masses)
    dX = float(np.linalg.norm(X - (X0 + V0 * t_end))) / R
    check("merge", "centre of mass vs X0 + V0 t, / R", dX, dX < 1e-10, "< 1e-10")
    E1 = kinetic_energy(s.velocities, s.masses) + potential_energy(s.positions, s.masses, args.softening)
    check("merge", "energy change (E1 - E0)/|E0| (merges are inelastic)", (E1 - E0) / abs(E0), None,
          "reported only")


# ---------------------------------------------------------------- test 4: the Gaia subset

def test_gaia(args: argparse.Namespace, acc: Kernel, out: Path) -> None:
    print(f"\n== gaia: conservation on {args.gaia_data}, cold start, merging off", flush=True)
    if not args.gaia_data.exists():
        skip("gaia", f"{args.gaia_data} not found (make it with GaiaSubsetSelection.py, or pass --gaia-data)")
        return
    stars = serial.load_subset(args.gaia_data, np.random.default_rng(args.seed))
    pos0, m = stars.positions.copy(), stars.masses.copy()
    if args.gaia_max_n and len(m) > args.gaia_max_n:
        pos0, m = pos0[: args.gaia_max_n].copy(), m[: args.gaia_max_n].copy()
    n, eps = len(m), args.softening
    sep, tdyn, i, j = tightest_pair(pos0, m, eps)
    per_orbit = 2 * np.pi * tdyn / args.dt
    print(f"  {n} stars. Tightest pair: stars {i} and {j}, {sep:.4f} pc apart; a circular orbit at that "
          f"distance takes {2 * np.pi * tdyn:.3f} time units = {per_orbit:.0f} steps of dt = {args.dt:g}")
    check("gaia", "steps per orbit of the tightest pair at dt", per_orbit, None, "reported only",
          "below ~50 that pair's orbit is poorly resolved (two-body test: 50 steps give a 10 % phase error)")

    def run(dt: float) -> Dict[str, np.ndarray]:
        pos, vel = pos0.copy(), np.zeros_like(pos0)
        steps = int(round(args.gaia_steps * args.dt / dt))     # same simulated time for every dt
        every = max(1, steps // 50)
        E0 = potential_energy(pos, m, eps)                    # at rest: E0 = W0
        rec: Dict[str, list] = {"t": [0.0], "dE": [0.0], "P": [0.0], "L": [0.0], "orbit_steps": [per_orbit]}

        def observe(k: int, p: FloatArray, v: FloatArray) -> None:
            E = kinetic_energy(v, m) + potential_energy(p, m, eps)
            rec["orbit_steps"].append(2 * np.pi * tightest_pair(p, m, eps)[1] / dt)  # pairs form while it collapses
            ps, ls = momentum_scale(v, m), angular_scale(p - np.average(p, 0, weights=m), v, m)
            rec["t"].append(k * dt)
            rec["dE"].append((E - E0) / abs(E0))
            rec["P"].append(float(np.linalg.norm(momentum(v, m))) / max(ps, TINY))
            rec["L"].append(float(np.linalg.norm(angular_momentum(p, v, m))) / max(ls, TINY))

        t0 = time.perf_counter()
        advance(pos, vel, m, dt, steps, acc, every=every, observe=observe)
        print(f"  dt = {dt:g}: {steps} steps ({steps * dt * serial.MYR_PER_TIME_UNIT:.1f} Myr), "
              f"max |dE/E| {np.max(np.abs(rec['dE'])):.2e}  [{time.perf_counter() - t0:.1f} s]", flush=True)
        return {k: np.array(v) for k, v in rec.items()}

    r1 = run(args.dt)
    dE = float(np.max(np.abs(r1["dE"])))
    worst = float(np.min(r1["orbit_steps"]))
    check("gaia", "fewest steps per orbit of the tightest pair during the run", worst, None, "reported only",
          "pairs form during the collapse; below ~50 their encounters are poorly resolved")
    check("gaia", f"max |dE/E| at dt = {args.dt:g}", dE, None, "reported only",
          "the accuracy of the production runs; whether it is a time-step error is the dt/2 check")
    check("gaia", "max |momentum| / sum m|v|", float(np.max(r1["P"][1:])), float(np.max(r1["P"][1:])) < 1e-10,
          "< 1e-10")
    check("gaia", "max |angular momentum| / sum m|r||v|", float(np.max(r1["L"][1:])),
          float(np.max(r1["L"][1:])) < 1e-10, "< 1e-10")
    r2 = None
    if not args.quick:
        r2 = run(args.dt / 2)
        dE2 = float(np.max(np.abs(r2["dE"])))
        ratio = dE / max(dE2, TINY)
        check("gaia", "energy error ratio dt / (dt/2) (>= 2 for a time-step error)", ratio,
              ratio > 1.4 if dE > 1e-12 else None, "> 1.4",
              "shrinks with dt: a time-step error, not a bug" if dE > 1e-12
              else "error at round-off level, ratio not meaningful")
    else:
        check("gaia", "energy error ratio dt / (dt/2)", float("nan"), None, "", "needs a full run (no --quick)")

    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.semilogy(r1["t"][1:] * serial.MYR_PER_TIME_UNIT, np.maximum(np.abs(r1["dE"][1:]), 1e-17), color=C1,
                linewidth=1.5, label=f"dt = {args.dt:g}")
    if r2 is not None:
        ax.semilogy(r2["t"][1:] * serial.MYR_PER_TIME_UNIT, np.maximum(np.abs(r2["dE"][1:]), 1e-17), color=C2,
                    linewidth=1.5, label=f"dt = {args.dt / 2:g}")
    ax.set_xlabel("simulated time [Myr]")
    ax.set_ylabel("|ΔE / E₀|")
    ax.legend(frameon=False)
    style(ax)
    save(fig, out, "GaiaEnergyConservation")


# ---------------------------------------------------------------- test 5: final states of any implementation

def test_final(args: argparse.Namespace) -> None:
    print("\n== final: conservation in final-state CSVs from any implementation", flush=True)
    if not args.final:
        skip("final", "no --final files given")
        return
    if args.initial is None or not args.initial.exists():
        skip("final", f"--initial subset not found: {args.initial}")
        return
    start = serial.load_subset(args.initial, np.random.default_rng(args.seed))
    m0, pos0 = start.masses, start.positions
    M0, N0 = float(m0.sum()), len(m0)
    W0 = potential_energy(pos0, m0, args.softening)            # cold start: E0 = W0, P0 = L0 = 0
    for path in args.final:
        name = Path(path).name
        if not Path(path).exists():
            skip("final", f"{name} not found")
            continue
        df = pd.read_csv(path)
        pos = df[["x_pc", "y_pc", "z_pc"]].to_numpy(np.float64)
        vel = df[["vx_kms", "vy_kms", "vz_kms"]].to_numpy(np.float64)
        m = df["mass_msun"].to_numpy(np.float64)
        members = df["merged_from"].to_numpy(np.int64) if "merged_from" in df else np.ones(len(m), np.int64)
        merges = N0 - len(m)
        print(f"  {name}: {len(m)} stars ({merges} merged away)")
        check("final", f"{name}: total mass change, relative", abs(float(m.sum()) - M0) / M0,
              abs(float(m.sum()) - M0) / M0 < 1e-13, "< 1e-13")
        check("final", f"{name}: original stars accounted for (sum members - N0)", float(members.sum() - N0),
              int(members.sum()) == N0, "= 0")
        dP = float(np.linalg.norm(momentum(vel, m))) / max(momentum_scale(vel, m), TINY)
        check("final", f"{name}: |momentum| / sum m|v| (starts at 0)", dP, dP < 1e-10, "< 1e-10")
        dL = float(np.linalg.norm(angular_momentum(pos, vel, m))) / max(
            angular_scale(pos - np.average(pos, 0, weights=m), vel, m), TINY)
        check("final", f"{name}: |angular momentum| / sum m|r||v| (starts at 0)", dL, dL < 1e-10, "< 1e-10")
        E = kinetic_energy(vel, m) + potential_energy(pos, m, args.softening)
        dE = (E - W0) / abs(W0)
        if merges == 0:
            check("final", f"{name}: energy change (E - E0)/|E0|", dE, None, "reported only",
                  f"time-step error (see the gaia test); should be the same for every implementation. "
                  f"Needs --softening = the run's ({args.softening:g})")
        else:
            check("final", f"{name}: energy change (E - E0)/|E0|", dE, None, "reported only",
                  "merges are inelastic, so energy is not conserved")


# ---------------------------------------------------------------- main

ALL_TESTS = ("twobody", "plummer", "merge", "gaia", "final")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="See the module docstring (top of this file) for what each test checks.")
    p.add_argument("--tests", nargs="+", choices=ALL_TESTS, default=list(ALL_TESTS),
                   help="Tests to run (default: all; 'final' only runs with --final)")
    p.add_argument("--quick", action="store_true",
                   help="Smaller and shorter (laptop check, about a minute); skips the dt/2 runs")
    p.add_argument("--out", type=Path, default=Path("PhysicsValidation"), help="Output folder")
    p.add_argument("--kernel", choices=("row", "tiled"), default="row",
                   help="row: SerialImplementation.compute_accelerations (default); "
                        "tiled: ParallelImplementation.block_accelerations (needs mpi4py)")
    p.add_argument("--tile-rows", type=int, default=0, help="--kernel tiled: rows per tile (0 = automatic)")
    p.add_argument("--dt", type=float, default=0.01, help="Production time step (default: 0.01, as the runs)")
    p.add_argument("--softening", type=float, default=0.01, help="Softening in pc (default: 0.01, as the runs)")
    p.add_argument("--seed", type=int, default=42)
    # two-body
    p.add_argument("--tb-m1", type=float, default=1.0)
    p.add_argument("--tb-m2", type=float, default=0.5)
    p.add_argument("--tb-separation", type=float, default=1.0, help="pc (default: 1)")
    p.add_argument("--tb-orbits", type=float, default=None, help="Orbits to run (default 2.25, quick 1.25)")
    p.add_argument("--tb-dts", type=float, nargs="+", default=None,
                   help="Time steps for the convergence study (default 0.08 0.04 0.02 0.01 0.005)")
    # Plummer
    p.add_argument("--plummer-n", type=int, default=None, help="Stars (default 1000, quick 300)")
    p.add_argument("--plummer-a", type=float, default=1.0, help="Plummer radius in pc (default: 1)")
    p.add_argument("--plummer-tcr", type=float, default=None, help="Crossing times to run (default 3, quick 2)")
    # merge
    p.add_argument("--merge-n", type=int, default=200)
    p.add_argument("--merge-steps", type=int, default=300)
    p.add_argument("--merge-radius-test", type=float, default=0.02, help="pc (default: 0.02)")
    # Gaia
    p.add_argument("--gaia-data", type=Path, default=Path("gaia_subsets/gaia_nearest_1000.csv"))
    p.add_argument("--gaia-steps", type=int, default=None, help="Steps at dt (default 1000, quick 200)")
    p.add_argument("--gaia-max-n", type=int, default=0, help="Use only the first N stars of the file (0 = all)")
    # final
    p.add_argument("--final", type=Path, nargs="+", default=None, help="Final-state CSVs (--save-final)")
    p.add_argument("--initial", type=Path, default=None, help="The subset CSV those runs started from")
    a = p.parse_args()
    # Not a whole number of orbits: after whole orbits the first-order error happens to cancel
    a.tb_orbits = a.tb_orbits or (1.25 if a.quick else 2.25)
    a.tb_dts = a.tb_dts or ([0.08, 0.04, 0.02, 0.01] if a.quick else [0.08, 0.04, 0.02, 0.01, 0.005])
    a.plummer_n = a.plummer_n or (300 if a.quick else 1000)
    a.plummer_tcr = a.plummer_tcr or (2.0 if a.quick else 3.0)
    a.gaia_steps = a.gaia_steps or (200 if a.quick else 1000)
    if a.final and "final" not in a.tests:
        a.tests.append("final")
    return a


def write_summary(out: Path, args: argparse.Namespace, seconds: float) -> bool:
    table = pd.DataFrame([c.__dict__ for c in CHECKS])
    table.to_csv(out / "PhysicsValidationSummary.csv", index=False)
    n_fail = int((table.status == "FAIL").sum()) if len(table) else 0
    lines = ["# Physics validation summary", "",
             f"Kernel: {args.kernel}; dt = {args.dt:g} pc/(km/s); softening = {args.softening:g} pc; "
             f"{'quick' if args.quick else 'full'} run; {seconds:.0f} s.", "",
             "| Test | Check | Value | Limit | Status | Note |", "|---|---|---|---|---|---|"]
    for c in CHECKS:
        value = "" if np.isnan(c.value) else f"{c.value:.3g}"
        cells = [c.test, c.name, value, c.limit, c.status, c.note]
        lines.append("| " + " | ".join(str(x).replace("|", "\\|") for x in cells) + " |")
    lines += ["", f"**{'ALL CHECKS PASSED' if n_fail == 0 else f'{n_fail} CHECK(S) FAILED'}**", ""]
    (out / "PhysicsValidationSummary.md").write_text("\n".join(lines))
    return n_fail == 0


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    acc = make_kernel(args.kernel, args.softening, args.tile_rows)
    print(f"Physics validation: kernel {args.kernel}, dt {args.dt:g}, softening {args.softening:g} pc, "
          f"tests {' '.join(args.tests)}{' (quick)' if args.quick else ''}")
    start = time.perf_counter()
    if "twobody" in args.tests:
        test_twobody(args, acc, args.out)
    if "plummer" in args.tests:
        test_plummer(args, acc, args.out)
    if "merge" in args.tests:
        test_merge(args, args.out)
    if "gaia" in args.tests:
        test_gaia(args, acc, args.out)
    if "final" in args.tests:
        test_final(args)
    ok = write_summary(args.out, args, time.perf_counter() - start)
    counts = pd.Series([c.status for c in CHECKS]).value_counts().to_dict()
    print(f"\n{', '.join(f'{v} {k}' for k, v in counts.items())} in {time.perf_counter() - start:.0f} s. "
          f"Summary: {args.out / 'PhysicsValidationSummary.md'}")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED: see the summary")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
