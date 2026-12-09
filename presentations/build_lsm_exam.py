"""Data for the oral-exam deck (lsm_exam.template.html).

Reads the result files in the repository, checks the numbers the report states, and writes
lsm_exam.data.json next to this script. No new analysis: values are read, rounded, put in order,
or combined the way the report itself combines them (noted where that happens).

    python3 presentations/build_lsm_exam.py
    python3 <skill>/scripts/inject_data.py presentations/lsm_exam.template.html \
            presentations/lsm_exam.data.json presentations/lsm_exam.html
"""
import csv
import io
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CH = ROOT / "chapters"
OUT = Path(__file__).resolve().parent / "lsm_exam.data.json"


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
rounds["five"] = [{"label": "Allgather · 1 round", "v": ag100}, {"label": "ring over nodes · 2 rounds", "v": hr100},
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
ladder = [("serial program", "serial"), ("24 ranks, one node", "v1-24"), ("48 ranks, two nodes", "v1-tiles-48"),
          ("48 ranks, small tiles", "v1-small-48")]
ladder_rows = [{"label": lab, "v": round(st(5000, key))} for lab, key in ladder]
assert [r["v"] for r in ladder_rows] == [119, 2542, 4221, 5247], ladder_rows   # figure 12b
BEST = [(1000, "2d-small-48", "2D grid, small tiles"), (5000, "v1-small-48", "Allgather, small tiles"),
        (20000, "2d-48", "2D grid, large tiles"), (100000, "ring-small-48", "Ring, small tiles")]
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

data = {
    "title": {"stars": n_gaia, "ranks": 48, "x": result["x"]},
    "valid": {"runs": n_val, "passed": n_pass, "max_rel": max_rel_txt},
    "scaling": {"eff": [{"n": n, "v": r4(eff[n])} for n in eff], "kf_first": r4(kf_first), "kf_last": r4(kf_last),
                "weak1": cap[1], "weak24": cap[24], "weak_ratio": r1(weak_ratio), "weak_expected": r1(weak_expected)},
    "lost": {"rows": lost_rows, "n50": lost50, "n5000": r4(float(lost[5000]["lost_total_pct"]) / 100)},
    "msg": {"rows": msg_rows, "lat": {k.replace(" ", "_"): r1(v) for k, v in lat.items()},
            "comm_ag": r1(comm_only["allgather"]), "bytes_x": round(8192 / 48),
            "ratio_lo": r1(min(m["ratio"] for m in msg_rows)), "ratio_hi": r1(max(m["ratio"] for m in msg_rows)), "comm_ring": r1(comm_only["ring"]), "ring_pred": r1(ring_pred)},
    "rounds": rounds,
    "cheap": cheap,
    "bal": bal,
    "cache": cache,
    "result": result,
}
OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1))
print(f"wrote {OUT.relative_to(ROOT)}")
