"""Builds the oral-exam deck talk.html: a single offline HTML file.

1. Reads the result files in the repository and checks every number the slides show against the value
   stated in the report (assert). Numbers that exist only in the report text are listed in REPORT below,
   with the place they come from. No new analysis.
2. Puts the parts in talk_src/ (styles, engine, scenes, slides) and the data into one file.

    python3 presentations/build_talk.py
    open presentations/talk.html
"""
import csv
import io
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SRC = HERE / "talk_src"
CH = ROOT / "chapters"
OUT_JSON = HERE / "talk.data.json"
OUT_HTML = HERE / "talk.html"

# Stated in the report, but without a result file in this repository (checked against the report PDF).
REPORT = {
    "stars_total": 626_016,          # 2.1 and A.1: 626 016 Gaia DR3 stars
    "all_hours": 12,                 # A.3 E1: "about 12 h per step" for the whole catalogue (the abstract says "about ten
                                     # hours"). The slide shows scal.all_hours: the same rule for the 589 993 usable stars.
    "pair_noise_pct": 5,             # figure 13a: +-5 % noise between node pairs (4.4: pairs differ by 3.5-5 %)
    "mem_x": 872,                    # A.5 E7: 872 times more stars fit in memory than the time budget allows
    "io_pct": 0.24,                  # A.5 E8: at most 0.24 % of a 300 s run
    "bal_faster": 13, "bal_cases": 14, "bal_mean_pct": -3.9,     # A.7 E21
    "cluster_ms": 34, "v1_ms": 83,   # A.9 E27, job 30350556
    "mono_err": "2.8·10⁻⁶", "nomono_err": "4.6·10⁻³", "mono_extra_pct": 2,   # A.9 E28
    "lean_from_ms": 4.82, "lean_to_ms": 0.25, "lean_x": 19,      # A.7 E18
    "comm_share": "0.1–0.6 %",       # A.6: from N = 4 800 up
    "tiled_x": 1.3, "tiled_keep_pct": 74,                        # A.8 E22
    "gb_per_s": 0.27,                # A.8: one rank streams about 0.27 GB/s
    "gflops": 0.2, "peak_gflops": 35.2, "peak_pct": 0.5,         # A.8 E26
    "tmp_bytes": 79,                 # A.1: 79 B of temporaries per pair
    "l3_mb": 30, "cores_per_socket": 12, "share_mb": 2.5,        # 2.7 and A.8 E23
    "hier_slower": "43–51 %",        # A.6 E14
    "energy_err": "2·10⁻⁶", "order": 0.98,                       # 2.6
    "vs_tiled_serial": "34–36×",     # 3.3
    "msg_big": {"bytes_x": 200, "small_us": 2.8, "big_us": 7, "time_x": "2–3×"},   # 3.2.1 and A.6: 48 B against 10 KB, between nodes
    "tiled_msg_pct": 0.3,            # A.8 E22: messages are 0.3 % of the time
    "ag_bare_us": 15.7, "ag_helper_us": [27.3, 31.0], "ag_lean_us": 18.4,   # A.6 E18: Allgatherv per call, 100 stars
    "step_ms_about": 870,            # 3.2.5: a step of about 870 ms (the trace gives 876.9 ms, checked below)
    "ring_slower": "20–24×", "hier_rel": "1.4–1.5×",         # A.6 E13: the ring step at small N on 48 ranks (checked below)
    "ram24_range": "33–36",          # A.8 E24: RAM bytes per pair on 24 ranks with 20 MB tiles
    "ring_5000": {"faster_pct": 8, "piece_mb": 0.9}, "ring_100k": "6–8 %",             # A.8 E25
    "alg_step_ms": 95,               # A.6 E15: about 0.3 ms of a 95 ms step (checked below)
    "place_rest_pct": 1.5,           # A.7 E20: from 22+10 on within 1.5 % (checked below)
}
def embedded(path, script_id):
    """JSON block <script id="..."> of one of the chapters' results.html pages."""
    text = (ROOT / path).read_text()
    m = re.search(r'<script[^>]*id="%s"[^>]*>(.*?)</script>' % script_id, text, re.S)
    assert m, (path, script_id)
    return json.loads(m.group(1))


def rows(csv_text):
    return list(csv.DictReader(io.StringIO(csv_text)))


def read_csv(path):
    with open(ROOT / path, newline="") as f:
        return list(csv.DictReader(f))


def near(x, target, tol):
    return abs(x - target) <= tol


r1 = lambda x: round(x, 1)
r3 = lambda x: round(x, 3)
r4 = lambda x: round(x, 4)

# ---------------------------------------------------------------- title, data
# gaia_cleaned.csv still holds 803 stars with a non-positive parallax; the notebook drops them
nb = (CH / "2.1-data-and-subsets/gaia_subset_selection.ipynb").read_text()
n_gaia = int(re.search(r"Valid 3D positions: ([\d,]+)", nb).group(1).replace(",", ""))
assert n_gaia == 589_993, n_gaia                      # report 2.1

# ---------------------------------------------------------------- 2.6 validation
val = read_csv("chapters/2.6-validation/out/validate_30082644.csv")
n_val = len(val)
n_pass = sum(r["passed"] == "True" for r in val)
max_rel = max(max(float(r["rel_diff_positions"]), float(r["rel_diff_velocities"])) for r in val)
assert n_val == 228 and n_pass == 228, (n_val, n_pass)   # report 2.6: 228 runs, all passed
assert near(max_rel, 1.3e-13, 0.05e-13), max_rel          # report 2.6: 1.3e-13
mant, ex = f"{max_rel:.1e}".split("e")
sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
max_rel_txt = f"{mant}\u00a0·\u00a010{str(int(ex)).translate(sup)}"

# ---------------------------------------------------------------- 3.1.1 strong and weak scaling
amd = embedded("chapters/3.1.1-scaling/results.html", "amdahl-data")
by_n = {int(r["n_stars"]): r for r in rows(amd["by_n"])}
eff = {n: float(by_n[n]["efficiency_pmax"]) for n in (50, 100, 1000, 5000)}
assert all(int(by_n[n]["p_max"]) == 24 for n in eff)
for n, pct in {50: 38, 100: 51, 1000: 91, 5000: 97}.items():   # report 3.1.1
    assert round(eff[n] * 100) == pct, (n, eff[n])
kf_first = float(by_n[50]["karp_flatt_first"])      # P = 4
kf_last = float(by_n[50]["karp_flatt_pmax"])        # P = 24
assert round(kf_first * 100) == 3 and round(kf_last * 100) == 7, (kf_first, kf_last)
serial_ms_100 = float(by_n[100]["serial_ms_per_step"])
assert near(serial_ms_100, 3.55, 0.01), serial_ms_100   # report 3.3: 3.55 ms

iso = embedded("isoeff/results.html", "isoeff-data")
cap = {int(r["P"]): int(r["N_max"]) for r in rows(iso["capacity"]) if r["label"] == "v1"}
assert cap[1] == 300 and cap[24] == 1697, cap          # report 3.1.1: 300 and about 1,700
weak_ratio = cap[24] / cap[1]
assert round(weak_ratio, 1) == 5.7, weak_ratio          # report: 5.7x
weak_expected = math.sqrt(24)                            # report: sqrt(24) = 4.9
assert round(weak_expected, 1) == 4.9

# ---------------------------------------------------------------- 3.1.3 lost time on 24 ranks
lost = {int(r["n_stars_start"]): r for r in rows(amd["lost"]) if int(r["n_ranks"]) == 24}
lost_rows = [{"n": n, "total": r4(float(lost[n]["lost_total_pct"]) / 100)} for n in (50, 100, 1000, 5000)]
l50 = lost[50]
lost50 = {k: r4(float(l50[f"lost_{k}_pct"]) / 100) for k in ("compute", "communication", "waiting", "total")}
assert round(lost50["total"] * 100) == 163                       # figure 6
assert (round(lost50["communication"] * 100), round(lost50["waiting"] * 100),
        round(lost50["compute"] * 100)) == (60, 75, 30), lost50  # report 3.1.3
assert round(float(lost[5000]["lost_total_pct"])) == 3

# ---------------------------------------------------------------- 3.2.1 message cost
# The report takes the latency as a message of 2 stars (48 B), between the measured 32 and 64 B.
# As in the report: median times at 32 and 64 B, averaged over the four C0 jobs that measured the pair.
JOBS = ("30040944", "30040946", "30045015", "30045016")
pp = {}
for j in JOBS:
    for r in read_csv(f"chapters/3.2.1-message-cost/out/bench_{j}.csv"):
        if r["pattern"] == "pingpong":
            pp.setdefault((r["pair"], int(r["message_bytes"])), []).append(float(r["t_median_us"]))
mean = lambda xs: sum(xs) / len(xs)
PAIRS = [("neighbouring core", "same socket"), ("other half of the node", "other socket"), ("other node", "other node")]
lat = {}
msg_rows = []
for key, label in PAIRS:
    small = mean(pp[(key, 32)] + pp[(key, 64)])
    big = mean(pp[(key, 8192)])
    lat[label] = small
    msg_rows.append({"label": label, "small": r3(small), "big": r3(big), "ratio": r3(big / small)})
assert [round(lat[l], 1) for _, l in PAIRS] == [1.2, 1.8, 2.8], lat   # report 3.2.1
assert all(2 <= m["ratio"] <= 3 for m in msg_rows), msg_rows          # report: 2 to 3 times as long

c0 = (CH / "3.2.1-message-cost/out/report.txt").read_text()
blk = re.search(r"P = 24, job 30045015, 1 node.*?\n\s+50\s+([\d.]+)\s+([\d.]+)", c0, re.S)
comm_only = {"allgather": float(blk.group(1)), "ring": float(blk.group(2))}
assert round(comm_only["allgather"]) == 17 and round(comm_only["ring"]) == 43, comm_only
ring_pred = 23 * round(lat["other socket"], 1)                         # report 3.2.2: 23 x 1.8 = 41
assert round(ring_pred) == 41
# The same exchange in the raw file: one turn of the ring on 24 ranks is 23 messages of 72 B (a block of 3 stars).
ring50 = [r for r in read_csv("chapters/3.2.1-message-cost/out/bench_30045015.csv")
          if r["pattern"] == "ring" and r["n_ranks"] == "24" and r["n_stars"] == "50" and r["timing_mode"] == "single"]
assert len(ring50) == 1 and near(float(ring50[0]["t_median_us"]), comm_only["ring"], 0.05), ring50
ring_bytes = int(ring50[0]["message_bytes"])
assert ring_bytes == 72 and "P - 1 shifts" in ring50[0]["timed"], ring50
many_x = comm_only["ring"] / msg_rows[1]["big"]                        # 23 small messages against one of 8 KB, across sockets
assert round(many_x) == 8, many_x

# ---------------------------------------------------------------- 3.2.2 rounds
comm = embedded("chapters/3.2.2-rounds/results.html", "comm-data")
c2 = {r["scheme"]: r for r in comm["runs"] if r["campaign"] == "C2" and r["N"] == 50 and r["P"] == 24}
ag, ringb, ringo, g2 = c2["v1-tile"], c2["v2-ringblk-tile"], c2["v2-ring-tile"], c2["v3-2d-tile"]
assert round(ag["step_us"]) == 163 and round(ag["forces_us"]) == 82 and round(ag["comm_us"]) == 37
assert 2250 <= ringb["step_us"] <= 2550 and 2250 <= ringo["step_us"] <= 2550     # "2,300 to 2,500"
assert max(ringb["comm_us"], ringo["comm_us"]) < 500                              # "less than 500"
per_call = mean([ringb["forces_us"], ringo["forces_us"]]) / 24      # as in the report: 24 calls per step
assert round(per_call) == 57, per_call
rounds = {
    "step": [{"label": "Allgather", "v": r1(ag["step_us"])}, {"label": "2D grid", "v": r1(g2["step_us"])},
             {"label": "Ring, blocking", "v": r1(ringb["step_us"])}, {"label": "Ring, overlap", "v": r1(ringo["step_us"])}],
    "ag_kernel": r1(ag["forces_us"]), "ag_comm": r1(ag["comm_us"]),
    "ring_kernel_lo": r1(min(ringb["forces_us"], ringo["forces_us"])),
    "ring_kernel_hi": r1(max(ringb["forces_us"], ringo["forces_us"])),
    "ring_comm_hi": r1(max(ringb["comm_us"], ringo["comm_us"])),
    "per_call": round(per_call),
}


def five_min(path):
    t = (ROOT / path).read_text()
    steps = int(re.search(r"stopped early: time_limit, (\d+) iterations", t).group(1))
    ms = float(re.search(r"Simulated [\d.]+ steps.*?\(([\d.]+) ms/step", t).group(1))
    return steps, ms


FM = "chapters/3.2.2-rounds/five-minute-runs/"
ag100, ag100_ms = five_min(FM + "steps300_parallel_n100_p48_30470370.out")
hr100, hr100_ms = five_min(FM + "steps300_hier_hier-ring_n100_p48_30470374.out")
rg100, rg100_ms = five_min(FM + "steps300_parallel_decomposition-ring_n100_p48_30470371.out")
assert (ag100, hr100, rg100) == (858_690, 585_411, 45_877)          # figure 12a
serial100 = 285 / (serial_ms_100 / 1000)     # report 3.3: calculated from its step time, 285 s jobs
assert near(serial100, 80_000, 1_000), serial100
hier_x = rg100_ms / hr100_ms
assert round(hier_x) == 14, hier_x                                    # report 3.2.2: about 14 times
rounds["five"] = [{"label": "Allgather · 1 round", "v": ag100}, {"label": "hierarchical ring · 2 rounds", "v": hr100},
                  {"label": "ring · 48 rounds", "v": rg100}, {"label": "serial (from step time)", "v": round(serial100, -3)}]
rounds["hier_x"] = r1(hier_x)
rounds["hier_ms"] = hr100_ms
rounds["ring_ms"] = rg100_ms

# ---------------------------------------------------------------- 3.2.3 a cheaper call
alg = {(r["split"], r["algorithm"]): float(r["median_us"]) for r in
       read_csv("chapters/3.2.5-waiting-and-balancing/allgather-node-balance/algorithm_study/out/summary_30455882.csv")}
alg_def, alg_ring = alg[("16+16", "system_default")], alg[("16+16", "ring")]
assert round(alg_def) == 380 and round(alg_ring) == 82 and round(alg_def / alg_ring, 1) == 4.6
app = {(r["split"], r["method"]): r for r in
       read_csv("chapters/3.2.5-waiting-and-balancing/allgather-node-balance/application_algorithm_study/out/application_summary_30456617.csv")}
a_def, a_ring = app[("16+16", "system_default")], app[("16+16", "tuned_ring")]
saved_ms = (float(a_def["comm_mean_us"]) - float(a_ring["comm_mean_us"])) / 1000
assert round(saved_ms, 1) == 0.3, saved_ms                           # report: about 0.3 ms
dt = read_csv("chapters/3.2.3-cheaper-calls/data-types/results/summary.csv")
faster = sorted(float(r["xyz_faster_pct"]) for r in dt)
outlier = -faster[0]
dt_more = -faster[1]           # most extra time without the outlier
dt_less = faster[-1]
assert round(outlier) == 23 and round(dt_more) == 4 and round(dt_less) == 3, faster   # report 3.2.3
ov_notes = (CH / "3.2.4-overlap/notes.md").read_text()
ov_max = float(re.search(r"overlap could have saved at most ([\d.]+) % of a step", ov_notes).group(1))
ov_2n = int(re.search(r"Two nodes: about (\d+) % is hidden", ov_notes).group(1))
assert ov_max == 0.57 and ov_2n == 40
cheap = {"alg_default": r1(alg_def), "alg_ring": r1(alg_ring), "alg_x": r1(alg_def / alg_ring),
         "step_def": r1(float(a_def["step_ms"])), "step_ring": r1(float(a_ring["step_ms"])),
         "comm_def": r3(float(a_def["comm_mean_us"]) / 1000), "comm_ring": r3(float(a_ring["comm_mean_us"]) / 1000),
         "saved_ms": r3(saved_ms),
         "dt_less": r4(dt_less / 100), "dt_more": r4(dt_more / 100), "dt_outlier": r4(outlier / 100),
         "ov_max": r4(ov_max / 100), "ov_2n": r4(ov_2n / 100)}

# ---------------------------------------------------------------- 3.2.5 waiting and balancing
BAL = CH / "3.2.5-waiting-and-balancing/balance-runs"


def balance_job(path):
    t = path.read_text()
    hosts = re.search(r"=== balance: 48 ranks on (.*)", t).group(1)
    med = {}
    for m in re.finditer(r"=== \S+/trace_(off|static|dynamic)_n(\d+)\.npz\n.*?\nstep \(slowest rank, incl\. stop check\): "
                         r"mean ([\d.]+) ms, median ([\d.]+)", t):
        med[(m.group(1), int(m.group(2)))] = float(m.group(4))
    wait = {}
    for m in re.finditer(r"=== \S+/trace_(off|static|dynamic)_n(\d+)\.npz\n(?:(?!===).*\n){1,8}?\s+slowest minus average, mean over steps:\s+([\d.]+) ms\s+\(([\d.]+) % of a step\)", t):
        wait[(m.group(1), int(m.group(2)))] = (float(m.group(3)), float(m.group(4)) / 100)
    forces = {}
    for m in re.finditer(r"^\s*(\d+)\s+(off|static|dynamic)\s+(.*)$", t, re.M):
        nums = re.findall(r"[-+]?\d+\.\d+", m.group(3))
        forces[(m.group(2), int(m.group(1)))] = [float(x) for x in nums[-3:]]   # min, mean, max force time
    return hosts, med, wait, forces


tests = []
fig8 = None
for job, slow_core in (("30504470", True), ("30520791", False), ("30541205", False)):
    hosts, med, wait, forces = balance_job(BAL / f"balance_{job}.out")
    assert "n-62-21-75" in hosts, hosts                 # the node with turbo (report 2.7, 3.2.5)
    for n in (19200, 9600):
        ch = med[("dynamic", n)] / med[("off", n)] - 1
        tests.append({"job": job, "n": n, "v": r4(ch), "slow": slow_core and n == 19200,
                      "off": med[("off", n)], "dyn": med[("dynamic", n)]})
    if job == "30541205":
        fig8 = {"off_min": forces[("off", 19200)][0], "off_max": forces[("off", 19200)][2],
                "dyn_min": forces[("dynamic", 19200)][0], "dyn_max": forces[("dynamic", 19200)][2],
                "wait_off_ms": wait[("off", 19200)][0], "wait_off": r4(wait[("off", 19200)][1]),
                "wait_dyn_ms": wait[("dynamic", 19200)][0], "wait_dyn": r4(wait[("dynamic", 19200)][1])}
assert round(fig8["off_max"]) == 858 and round(fig8["dyn_max"]) == 813, fig8      # figure 8
normal = [t for t in tests if not t["slow"]]
assert all(-0.065 <= t["v"] <= -0.03 for t in normal), normal     # report: 3 to 6 % in all six (but one)
assert round(-[t for t in tests if t["slow"]][0]["v"] * 100) == 14  # report: 14 % with a slow core
predicted = 2 / (1 + 1.11) - 1                                     # report 3.2.5: 2/(1+1.11) = 0.95
bal = {"tests": tests, "fig8": fig8, "predicted": r4(predicted),
       "best": r4(-max(t["v"] for t in normal)), "worst": r4(-min(t["v"] for t in normal)),
       "best_pct": round(-max(t["v"] for t in normal) * 100), "worst_pct": round(-min(t["v"] for t in normal) * 100)}

# ---------------------------------------------------------------- 3.2.6 cache and tiles
k1 = {(int(r["P"]), r["tile"]): r for r in read_csv("chapters/3.2.6-cache-and-tiles/out/k1_tiles.csv")
      if r["exp"] == "K1" and r["scheme"] == "allgather" and r["N"] == "5000"}
TILES = [("0", "20 MB tiles (automatic)"), ("8", "3.2 MB tiles"), ("2", "0.8 MB tiles")]
cache_rows = [{"label": lab, "a": r1(float(k1[(24, t)]["ns_per_pair"])), "b": r1(float(k1[(1, t)]["ns_per_pair"])),
               "mb": float(k1[(24, t)]["tile_MB"])} for t, lab in TILES]
assert [round(c["b"]) for c in cache_rows][0] == 90 and round(cache_rows[0]["a"]) == 124 and round(cache_rows[2]["a"]) == 97
step_big, step_small = float(k1[(24, "0")]["step_ms"]), float(k1[(24, "2")]["step_ms"])
shorter = 1 - step_small / step_big
assert round(shorter * 100) == 23, shorter                          # report: 23 % shorter
k5 = {r["label"]: r for r in read_csv("chapters/3.2.6-cache-and-tiles/out/k5_counters.csv")}
ram1, ram24, ram24s = (float(k5[l]["ram_B_per_pair"]) for l in ("tile_P1_c5000_k52", "tile_P24_c5000_k52", "tile_P24_c5000_k2"))
instr = [float(r["instr_per_pair"]) for l, r in k5.items() if l.startswith("tile_")]
assert round(ram1, 1) == 2.5 and round(ram24) == 33 and abs(ram24s) < 0.5, (ram1, ram24, ram24s)
assert 400 <= min(instr) and max(instr) <= 440, instr                # report: about 420 instructions
cache = {"rows": cache_rows, "step_big": r1(step_big), "step_small": r1(step_small), "shorter": r4(shorter),
         "ram1": r1(ram1), "ram24": round(ram24), "ram24s": r1(ram24s), "instr_lo": round(min(instr)), "instr_hi": round(max(instr))}

# ---------------------------------------------------------------- 3.3 steps in five minutes
s5 = {(int(r["N"]), r["label"]): r for r in read_csv("chapters/3.3-steps-in-five-minutes/out/steps5.csv")}
st = lambda n, lab: float(s5[(n, lab)]["steps_5min"])
ladder = [("Serial program", "serial"), ("Allgather, 24 ranks on one node", "v1-24"),
          ("+ tiled kernel, 20 MB tiles", "v1-tiles-24"), ("+ second node, 48 ranks", "v1-tiles-48"),
          ("+ small tiles, 0.8 MB", "v1-small-48")]
ladder_rows = [{"label": lab, "v": round(st(5000, key)), "x": round(st(5000, key) / st(5000, "serial"))} for lab, key in ladder]
assert [r["v"] for r in ladder_rows] == [119, 2542, 2490, 4221, 5247], ladder_rows   # figure 12b, and E29 for the tiled kernel
assert [r["x"] for r in ladder_rows] == [1, 21, 21, 35, 44], ladder_rows
BEST = [(1000, "2d-small-48", "2D grid, ≈ 1 MB tiles"), (5000, "v1-small-48", "Allgather, 2-row tiles"),
        (20000, "2d-48", "2D grid, automatic tiles"), (100000, "ring-small-48", "Ring, ≈ 1 MB pieces")]      # table 3
rep = (CH / "3.3-steps-in-five-minutes/out/report.txt").read_text()
real = {}
for block in re.split(r"\n(?=N = \d+\n)", rep):
    m_n, m_r = re.match(r"N = (\d+)\n", block), re.search(r"<- best\s+5-min run: (\d+) steps", block)
    if m_n and m_r:
        real[int(m_n.group(1))] = int(m_r.group(1))
table = []
for n, key, what in BEST:
    steps = st(n, key)
    ser = st(n, "serial") if (n, "serial") in s5 else None
    table.append({"n": n, "serial": None if ser is None else (round(ser) if ser > 100 else r1(ser)),
                  "best": what, "steps": round(steps), "x": None if ser is None else round(steps / ser),
                  "real": real.get(n)})
assert [t["steps"] for t in table] == [95368, 5247, 323, 14], table           # table 3
assert [t["x"] for t in table[:3]] == [44, 44, 47], table
assert real == {5000: 5244, 20000: 322, 100000: 14}, real                     # report 3.3
grid_vs_ag = st(1000, "2d-small-48") / st(1000, "v1-small-48") - 1
assert round(grid_vs_ag * 100) == 19, grid_vs_ag                              # report: 19 % more steps
result = {"ladder": ladder_rows, "table": table, "x": table[1]["x"], "grid_vs_ag": r4(grid_vs_ag)}

# ---------------------------------------------------------------- 3.2.6 the pieces of every scheme (figure 11, K3)
# One piece of kernel work = rows x columns pairs with 79 B of temporaries each. The scheme sets the columns:
# all N stars (Allgather), N / p_c (2D grid, 8 x 6 on 48 ranks), N / P (ring). Automatic tiles hold at most
# 2^18 pairs (TILE_TARGET_ELEMENTS in ParallelImplementation.py); a block of the ring has only N / P rows.
AUTO_PAIRS, P48, PC48 = 1 << 18, 48, 6
COLS = {"allgather": lambda n: n, "2d": lambda n: -(-n // PC48), "ring": lambda n: -(-n // P48)}


def piece(scheme, n, rows=0):
    cols = COLS[scheme](n)
    rows = rows or AUTO_PAIRS // cols
    if scheme == "ring":
        rows = min(rows, n // P48)
    return {"rows": rows, "cols": cols, "mb": rows * cols * REPORT["tmp_bytes"] / 1e6}


k3 = {(r["scheme"], r["tile"]): r for r in read_csv("chapters/3.2.6-cache-and-tiles/out/k3_bign.csv") if r["P"] == "48"}
for scheme in COLS:                                   # the rule reproduces the measured automatic tiles
    m, pc = k3[(scheme, "0")], piece(scheme, 100_000)
    assert (int(m["tile_rows"]), int(m["tile_cols"])) == (pc["rows"], pc["cols"]), (scheme, m, pc)
    assert near(float(m["tile_MB"]), pc["mb"], 0.01), (scheme, m, pc)
assert near(piece("allgather", 5000)["mb"], float(k1[(24, "0")]["tile_MB"]), 0.01)


def piece_row(name, scheme, n, label):
    row = s5[(n, label)]
    pc = piece(scheme, n, int(float(row["tile_rows"])))
    ms = float(row["step_s"]) * 1000
    return {"name": name, "rows": pc["rows"], "cols": pc["cols"], "mb": round(pc["mb"], 2), "ms": round(ms, 1),
            "t": f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"}


SCHEMES3 = [("Allgather", "allgather"), ("2D grid", "2d"), ("Ring", "ring")]
p5 = [piece_row(nm, sc, 5000, lab) for (nm, sc), lab in zip(SCHEMES3, ("v1-tiles-48", "2d-48", "ring-48"))]
p100 = [piece_row(nm, sc, 100_000, lab) for (nm, sc), lab in zip(SCHEMES3, ("v1-tiles-48", "2d-small-48", "ring-small-48"))]
assert round(p5[2]["mb"], 1) == REPORT["ring_5000"]["piece_mb"], p5[2]             # report: 0.9 MB
gain5, gain100 = 1 - p5[2]["ms"] / p5[0]["ms"], 1 - p100[2]["ms"] / p100[0]["ms"]
assert 0.07 <= gain5 <= 0.10, gain5                                                 # report: about 8 % faster
assert 0.06 <= gain100 <= 0.08, gain100                                             # report: 6 to 8 % faster
row_mb = piece("allgather", 100_000, 1)["mb"]
assert round(row_mb, 1) == 7.9, row_mb                                              # report: one row needs 7.9 MB
ag_small = float(s5[(5000, "v1-small-48")]["step_s"]) * 1000
assert ag_small < min(q["ms"] for q in p5), ag_small                               # with small tiles Allgather is ahead again
pieces = {"states": [{"n": 5000, "rows": p5, "gain": f"about {REPORT['ring_5000']['faster_pct']} % faster"},
                     {"n": 100_000, "rows": p100, "gain": REPORT["ring_100k"] + " faster"}],
          "row_mb": round(row_mb, 1), "ag_small_t": f"{ag_small:.0f} ms"}

# ================================================================ additions for the talk deck
# ---------------------------------------------------------------- stars for the map (real positions)
def star_rows(n):
    return read_csv(f"gaia_subsets/gaia_nearest_{n}.csv")


big = star_rows(20000)
P3 = np.array([[float(r["x_pc"]), float(r["y_pc"]), float(r["z_pc"])] for r in big])
ids = [r["Source"] for r in big]
c0 = np.array([[float(r["x_pc"]), float(r["y_pc"]), float(r["z_pc"])] for r in star_rows(10)]).mean(0)
# the subsets are nested: order the stars by the smallest subset they belong to, then by distance
TIERS = (10, 50, 100, 1000, 5000, 20000)
tier = {}
for n in reversed(TIERS):
    for r in star_rows(n):
        tier[r["Source"]] = n
dist = np.linalg.norm(P3 - c0, axis=1)
order = sorted(range(len(ids)), key=lambda i: (tier[ids[i]], dist[i]))
for n in TIERS[:-1]:
    assert {ids[i] for i in order[:n]} == {r["Source"] for r in star_rows(n)}, n
rel = np.round((P3[order] - c0) * 2).astype(int)          # half parsecs around the centre
sp = "".join((big[i]["SpType-ELS"].strip() or "G")[0] for i in order)
stars = {"n": len(order), "xyz": rel.flatten().tolist(), "sp": sp, "unit_pc": 0.5,
         "r_pc": {n: r1(float(max(dist[i] for i in order[:n]))) for n in (50, 100, 1000, 5000, 20000)}}

# ---------------------------------------------------------------- 3.1.1 speed-up lines per N
JOB_N = {"29992752": 50, "29992753": 100, "29992754": 1000, "29992755": 5000}
lines = {n: [] for n in JOB_N.values()}
for r in rows(amd["summary"]):
    if r["job"] in JOB_N and r["measure"] == "loop" and r["baseline"] == "serial":
        lines[JOB_N[r["job"]]].append([int(r["n_ranks"]), r3(float(r["speedup"]))])
for n in lines:
    lines[n].sort()
    assert [p for p, _ in lines[n]] == [1, 2, 4, 8, 12, 16, 24], lines[n]
    assert near(lines[n][-1][1] / 24, eff[n], 0.002), (n, lines[n][-1])      # same run as the efficiencies
s24 = {n: lines[n][-1][1] for n in lines}
assert [r1(s24[n]) for n in (50, 100, 1000, 5000)] == [9.1, 12.2, 21.9, 23.3], s24   # report 3.1.1
weak = [[int(r["P"]), int(r["N_max"])] for r in rows(iso["capacity"]) if r["label"] == "v1"]
weak.sort()
marg = [float(r["marginal_in"]) for r in rows(iso["capacity"]) if r["label"] == "v1" and r["marginal_in"] not in ("", "nan")]
marg = [m for m in marg if m == m]
assert round(min(marg) * 100) == 87 and round(max(marg) * 100) == 98, marg            # report: 87-98 %
t5000 = float(by_n[5000]["serial_ms_per_step"]) / 1000
serial_5000 = 2.85                                     # A.3 E1: 2.85 s in bench5 (2.50-2.91 s by node)
all_hours = serial_5000 * (n_gaia / 5000) ** 2 / 3600  # one serial step for all usable stars, scaled with N^2: 11.0 h
assert round(all_hours) == 11, all_hours
assert round(serial_5000 * (REPORT["stars_total"] / 5000) ** 2 / 3600) == REPORT["all_hours"]   # 626 016 stars: the report's 12 h
assert near(300 / st(5000, "serial"), 2.52, 0.01)      # bench5 serial: 119 steps -> 2.52 s per step
# NOTE for the team: the report gives both 2.85 s (job 29980070) and, through 119 steps, 2.52 s.

# ---------------------------------------------------------------- 3.1.2 merges (early experiment)
mg = (ROOT / "other/early-experiments/notes.md").read_text()
m_im = float(re.search(r"Immediate redistribution \|[^|]*\| ([\d.]+) s", mg).group(1))
m_re = float(re.search(r"Retained ownership \|[^|]*\| ([\d.]+) s", mg).group(1))
assert (round(m_im, 2), round(m_re, 2)) == (3.31, 3.51) and round((1 - m_im / m_re) * 100, 1) == 5.7

# ---------------------------------------------------------------- 3.2.5 waiting trace and placement
prof = (CH / "2.7-measurement-setup/profiles/profile_30499460.out").read_text()
w_step = float(re.search(r"step \(slowest rank, incl\. stop check\): mean ([\d.]+) ms", prof).group(1))
w_wait, w_pct = map(float, re.search(r"slowest minus average, mean over steps:\s+([\d.]+) ms\s+\(([\d.]+) % of a step\)", prof).groups())
w_sys = float(re.search(r"systematic .*?:\s+([\d.]+) ms", prof).group(1))
w_jit = float(re.search(r"step-to-step \(the rest\):\s+([\d.]+) ms", prof).group(1))
assert (w_wait, w_pct, w_sys, w_jit) == (63.6, 7.3, 53.1, 10.5), (w_wait, w_pct, w_sys, w_jit)   # report A.7 E19
assert near(w_step, 870, 10), w_step                    # report 3.2.5: a step of about 870 ms

pl = [r for r in read_csv("chapters/3.2.5-waiting-and-balancing/allgather-node-balance/out/summary.csv")
      if r["job"] == "30452953" and r["N"] == "5000"]
pl_ms = {r["split"]: float(r["step_us"]) / 1000 for r in pl}
place = [{"split": s, "v": r4(pl_ms[s] / pl_ms["16+16"] - 1)} for s in ("24+8", "23+9", "22+10", "20+12", "18+14", "16+16") if s in pl_ms]
assert round(place[0]["v"] * 100, 1) == 12.5, place     # report 3.2.5 and E20
assert all(abs(p["v"]) <= 0.016 for p in place[2:]), place   # from 22+10 on within 1.5 %

# per-rank force times of the profile job (the trace behind the 63.6 ms)
zp = np.load(CH / "2.7-measurement-setup/profiles/profile_30499460/trace.npz")
pc = [str(c) for c in zp["columns"]]
Fp = zp["times"][:, 5:, pc.index("forces")] * 1e3                 # the analysis skips 5 steps
assert near(float((Fp.max(0) - Fp.mean(0)).mean()), w_wait, 0.05)  # slowest minus average
assert near(float(Fp.mean(1).max() - Fp.mean(1).mean()), w_sys, 0.05)
prof_trace = {"f": [r1(float(x)) for x in Fp.mean(1)], "turbo": [str(h) == "n-62-21-75" for h in zp["hosts"]],
              "comm_ms": r1(float(zp["times"][:, 5:, pc.index("communication")].mean() * 1e3))}
assert round(prof_trace["comm_ms"]) == 1                           # report: sending is about 1 ms

tr = {}
for mode in ("off", "dynamic"):
    z = np.load(BAL / f"balance_30541205/trace_{mode}_n19200.npz")
    cols = [str(c) for c in z["columns"]]
    f_ms = z["times"][:, :, cols.index("forces")].mean(1) * 1e3          # mean force time per rank
    tr[mode] = {"f": [r1(float(x)) for x in f_ms],
                "stars": [int(x) for x in z["times"][:, -1, cols.index("stars")]]}
    turbo = [str(h) == "n-62-21-75" for h in z["hosts"]]
assert near(min(tr["off"]["f"]), fig8["off_min"], 0.2) and near(max(tr["off"]["f"]), fig8["off_max"], 0.2)
assert near(max(tr["dynamic"]["f"]), fig8["dyn_max"], 0.5), max(tr["dynamic"]["f"])
turbo_gain = np.mean([f for f, t in zip(tr["off"]["f"], turbo) if not t]) / np.mean([f for f, t in zip(tr["off"]["f"], turbo) if t]) - 1
assert 0.10 <= turbo_gain <= 0.125, turbo_gain          # report: the turbo node is about 11 % faster
t541 = [t for t in tests if t["job"] == "30541205" and t["n"] == 19200][0]
assert round(t541["v"] * 100, 1) == -5.1, t541          # report: -5.1 % next to the turbo node

# ---------------------------------------------------------------- 3.2.2 rounds on 48 ranks (C3)
c3 = {r["scheme"]: r for r in comm["runs"] if r["campaign"] == "C3" and r["N"] == 50 and r["P"] == 48}
c3_ag = [v for k, v in c3.items() if k.startswith("v1")][0]["step_us"]
c3_ring = sorted(v["step_us"] / c3_ag for k, v in c3.items() if k.startswith("v2-ring"))
assert 20 <= c3_ring[0] and c3_ring[-1] <= 24, c3_ring     # report: 20-24 times slower at small N
rounds["x48"] = [round(c3_ring[0]), round(c3_ring[-1])]
c3_2d = c3["v3-2d-tile"]["step_us"] / c3_ag                 # report table 2: 2D grid 0.9 at 50-100 stars
assert round(c3_2d, 1) == 0.9, c3_2d
rounds["grid_rel"] = round(c3_2d, 2)
# 3.4: hierarchical ring against one Allgatherv at N = 100 000, alternating in one job on the same node pair
big_n = (CH / "3.4-large-scale/bigN-runs/bigN_30571654.out").read_text()
per_step = {m.group(1): float(m.group(2)) for m in re.finditer(r"^\s*(hier_\w+):\s+([\d.]+) s/step", big_n, re.M)}
hier_100k = 1 - per_step["hier_ring"] / per_step["hier_none_v1"]
assert round(hier_100k * 100, 1) == 4.7, per_step                    # report 3.4: 4.7 % faster
rounds["hier_100k"] = r4(hier_100k)
assert 1.4 <= hr100_ms / ag100_ms <= 1.52, hr100_ms / ag100_ms   # report table 2: hierarchical ring (ring over nodes) 1.4-1.5
rounds["x24"] = [round(ringb["step_us"] / ag["step_us"]), round(ringo["step_us"] / ag["step_us"])]   # the bars on the slide
assert rounds["x24"] == [14, 16], rounds["x24"]
assert near(float(a_def["step_ms"]), REPORT["alg_step_ms"], 1.5), a_def["step_ms"]                   # "a 95 ms step"
rounds["ringb"] = {k: r1(ringb[k]) for k in ("step_us", "forces_us", "comm_us")}

# ---------------------------------------------------------------- 3.2.6 tile sizes, 3.3 extra rows
tile_mb = {t: float(k1[(24, t)]["tile_MB"]) for t, _ in TILES}
assert near(tile_mb["0"], 20.5, 0.1) and near(tile_mb["2"], 0.79, 0.01), tile_mb
more_steps = st(5000, "v1-small-48") / st(5000, "v1-tiles-48") - 1
assert round(more_steps * 100) == 24, more_steps        # report: 24 % more steps on 48 ranks
best_ms = {n: r1(float(s5[(n, key)]["step_s"]) * 1000) for n, key, _ in BEST}
assert round(best_ms[5000]) == 57 and round(best_ms[1000], 1) == 3.1 and round(best_ms[100000] / 1000, 1) == 20.8, best_ms
assert round(best_ms[20000] / 1000, 2) == 0.93, best_ms
assert round(ag100, -3) == 859_000

data = {
    "report": REPORT,
    "stars": stars,
    "n_gaia": n_gaia,
    "valid": {"runs": n_val, "passed": n_pass, "max_rel": max_rel_txt},
    "scal": {"lines": {str(n): v for n, v in lines.items()}, "eff": {str(n): r4(eff[n]) for n in eff},
             "kf": [r4(kf_first), r4(kf_last)], "weak": weak, "marg": [round(min(marg) * 100), round(max(marg) * 100)],
             "serial_5000": serial_5000, "all_hours": round(all_hours), "all_ratio": round(n_gaia / 5000)},
    "merge": {"im": m_im, "re": m_re, "pct": 5.7},
    "wait": {"step": w_step, "wait": w_wait, "pct": w_pct, "sys": w_sys, "jit": w_jit,
             "turbo_pct": round(turbo_gain * 100), "prof": prof_trace, "trace": tr, "turbo": turbo,
             "step_off": t541["off"], "step_dyn": t541["dyn"], "gain": t541["v"], "pred": r4(predicted),
             "wait_off_ms": fig8["wait_off_ms"], "wait_dyn_ms": fig8["wait_dyn_ms"], "place": place},
    "msg": {"rows": msg_rows, "lat": [r1(lat[l]) for _, l in PAIRS], "bytes_x": round(8192 / 48),
            "small_bytes": 48, "big_bytes": 8192, "big_kb": 8, "ring_n": 23, "ring_bytes": ring_bytes,
            "ring_kb": r1(23 * ring_bytes / 1024), "many_x": round(many_x),
            "comm_ag": r1(comm_only["allgather"]), "comm_ring": r1(comm_only["ring"]), "ring_pred": r1(ring_pred)},
    "rounds": rounds,
    "cheap": cheap,
    "pieces": pieces,
    "cache": dict(cache, tile_mb=[r1(tile_mb["0"]), r1(tile_mb["8"]), round(tile_mb["2"], 1)], more_steps=r4(more_steps),
                  big_label=20),      # the report calls the automatic 2^18-pair tile (20.5 MB here) "20 MB"
    "result": dict(result, best_ms=best_ms, max100=ag100),
}

# ---------------------------------------------------------------- the run with all stars (finished after the report)
# other/all-stars-run/flow/: the tables AssembleFlow.py wrote for the run (AllStars.sh, jobs 30593965 to 30662683).
# talk_src/flow_sample.json: the positions the slide animates, cut from flow.npy by make_flow_sample.py.
seg = read_csv("other/all-stars-run/flow/performance_segments.csv")
frames = read_csv("other/all-stars-run/flow/frames.csv")
flow = json.loads((SRC / "flow_sample.json").read_text())
assert int(frames[0]["stars"]) == n_gaia == flow["n_total"] and int(frames[-1]["step"]) == 10_000
assert len(seg) == 20 and sum(int(r["steps"]) for r in seg) == 10_000 and seg[-1]["stop_reason"] == "finished"
assert all(a["end_step"] == b["start_step"] for a, b in zip(seg, seg[1:]))            # no gap between the jobs
assert {r["ranks"] for r in seg} == {"48"} and {r["hosts"] for r in seg} == {"2"} and flow["clusters"] == 48
assert flow["steps"][-1] == 10_000 and flow["myr"][-1] == float(frames[-1]["time_myr"])
run_s = sum(float(r["program_time_s"]) for r in seg)           # run time of the program in the 20 jobs, start-up and snapshots included
full_step_s = run_s / 10_000                                   # so: run time / steps, not the "slowest rank" step time of the table
merged = n_gaia - int(frames[-1]["stars"])
assert round(full_step_s) == 26 and round(run_s / 3600) == 73 and merged == 18_858, (full_step_s, run_s, merged)
assert max(float(r["io_share_pct"]) for r in seg) < 0.5
assert all(20 < float(r["program_time_s"]) / int(r["steps"]) <= 30 for r in seg)       # the chart's axis ends at 30 s
data["full"] = {"ranks": 48, "nodes": 2, "clusters": flow["clusters"], "per_cluster": round(n_gaia / flow["clusters"], -2),
                "steps": 10_000, "myr": float(frames[-1]["time_myr"]), "step_s": r1(full_step_s), "total_h": r1(run_s / 3600),
                "jobs": len(seg), "merged": merged, "merged_pct": r4(merged / n_gaia), "stars_end": int(frames[-1]["stars"]),
                "seg": [[int(r["start_step"]), int(r["end_step"]), r1(float(r["program_time_s"]) / int(r["steps"]))] for r in seg],   # from, to, s per step
                "mem_mean": round(sum(float(r["peak_memory_rank_mean_mb"]) for r in seg) / len(seg)),    # peak memory per rank [MB], mean over ranks and jobs
                "mem_max": round(max(float(r["peak_memory_rank_max_mb"]) for r in seg)),
                "frame_step": [int(r["step"]) for r in frames], "frame_stars": [int(r["stars"]) for r in frames],
                "every": flow["every"]}
# the benchmark stars of the sample come first: each of them must be one of the 5,000 stars of the title slide
qxy = np.frombuffer(__import__("base64").b64decode(flow["xy"]), dtype="<u2").reshape(len(flow["frames"]), flow["n"], 2)[0, :flow["bench"]["n"]]
vw = flow["view"]
bench_xy = qxy / 65535 * [2 * vw["range_x"], 2 * vw["range_y"]] + [vw["cx"] - vw["range_x"], vw["cy"] - vw["range_y"]]
sub_xy = P3[order[:5000], :2]
gap = np.sqrt(((bench_xy[:, None, :] - sub_xy[None, :, :]) ** 2).sum(-1)).min(1)
assert flow["bench"]["stars"] == 5000 and 400 < flow["bench"]["n"] < 600 and gap.max() < 0.1, (flow["bench"], gap.max())
assert abs(flow["bench"]["r"] - stars["r_pc"][5000]) < 8      # the radius of the subset, around the median and around its ten nearest stars
OUT_JSON.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
print(f"data: {OUT_JSON.relative_to(ROOT)}  ({OUT_JSON.stat().st_size // 1024} KB)")

# ================================================================ assemble talk.html
def lookup(path):
    v = data
    for key in path.split("."):
        v = v[int(key)] if isinstance(v, list) or key not in v else v[key]
    return v


NB = " "                                    # no line break between a number and its unit


def num(x, d):
    return ("−" if x < 0 else "") + f"{abs(x):,.{d}f}"


def dur(ms):
    if ms >= 10_000:
        return f"{ms / 1000:.1f}{NB}s"
    if ms >= 500:
        return f"{ms / 1000:.2f}{NB}s"
    return f"{ms:.1f}{NB}ms" if ms < 10 else f"{round(ms)}{NB}ms"


FMT = {"": str, "int": lambda x: num(round(x), 0), "f1": lambda x: num(x, 1), "f2": lambda x: num(x, 2),
       "pct0": lambda x: f"{num(x * 100, 0)}{NB}%", "pct1": lambda x: f"{num(x * 100, 1)}{NB}%",
       "pct2": lambda x: f"{num(x * 100, 2)}{NB}%", "apct1": lambda x: f"{num(abs(x) * 100, 1)}{NB}%",
       "dur": dur, "k3": lambda x: num(round(x, -3), 0)}


def fill(m):
    path, _, f = m.group(1).partition("|")
    return FMT[f.strip()](lookup(path.strip()))


slides_html = re.sub(r"\{\{(.*?)\}\}", fill, (SRC / "slides.html").read_text())
slides_html = re.sub(r"(?<=\d) (?=(?:%|ms|µs|ns|s|h|MB|KB|GB/s|GFLOP/s|Myr|yr|pc)(?![\w/]))", NB, slides_html)   # keep units with their numbers
js = [SRC / "engine.js"] + sorted(SRC.glob("scenes-*.js"))
scripts = "\n".join(f"<script>\n{p.read_text()}\n</script>" for p in js)
payload = json.dumps(dict(data, flow=flow), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")   # the sample only in the deck
BLOCKS = "Problem|Design|Expected|Scaling|Waiting|Clusters|Communication|Cache|Result"
html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gaia N-body with MPI</title>
<style>
{(SRC / "engine.css").read_text()}
</style>
</head>
<body>
<div id="fit"><div id="stage">
<canvas id="cv" aria-hidden="true"></canvas>
{slides_html}
<nav id="rail" data-blocks="{BLOCKS}" aria-label="Sections"></nav>
<div id="ctl"><span class="dots"></span><span class="pos"></span>
<button id="b-prev" title="Back (←)" aria-label="Back">‹</button><button id="b-next" title="Next (→)" aria-label="Next">›</button>
<button id="b-theme" title="Light / dark (T)" aria-label="Theme">◐</button><button id="b-full" title="Full screen (F)" aria-label="Full screen">⤢</button></div>
</div></div>
<script>const DATA = {payload};</script>
{scripts}
<script>DECK.start(DATA);</script>
</body>
</html>
"""
assert not re.search(r"""(?:src|href)\s*=\s*["']https?:|url\(\s*["']?https?:|@import""", html), "the deck must not load anything from the network"
assert "{{" not in slides_html
OUT_HTML.write_text(html)
print(f"deck: {OUT_HTML.relative_to(ROOT)}  ({OUT_HTML.stat().st_size // 1024} KB, {slides_html.count('<section class=')} slides)")
