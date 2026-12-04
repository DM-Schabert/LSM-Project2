# v3 hierarchical ring: HPC results (2 nodes, 29–30 Nov 2026)

48 ranks on 2 whole nodes (Xeon E5-2650 v4), 300 s runs, tiled kernel (`--tile-rows 0`) unless stated, merge radius 0.001 pc, Gaia data (`gaia_clusters_C1_n<N>.csv`). `./baseline.sh hier` (N = 100, 480, 4 800) and `./baseline.sh big` (N = 9 600, 19 200), plus v2 with `--ring-comm blocking` and repeats of v1 and v3b at N = 19 200. Validation on real nodes (`validate_hier.sh`): **ALL PASSED** (v3a bit-identical to v1; v3b/v3c within 1e-9, same merges). Plan and reasoning: `Hierarchical_Ring_Plan_v1.md`.

## ms/step, ratio to v1 in brackets

| Variant | N = 100 | N = 480 | N = 4 800 | N = 9 600 | N = 19 200 |
|---|---|---|---|---|---|
| v1 allgather | **0.301** | **0.921** | 65.5 | **231.0** | 917.2 / 871.4 (repeat) |
| v1 path in the v3 program (`--hier none`) | 0.332 (1.10) | 1.025 (1.11) | 65.4 (1.00) | – | – |
| v3a two-level allgather | 0.301 (1.00) | 0.947 (1.03) | 64.7 (0.99) | 231.9 (1.00) | 919.8 |
| v3b ring over nodes | 0.455 (1.51) | 1.125 (1.22) | 71.4 (1.09) | 243.9 (1.06) | 888.8 / 919.9 (repeat) |
| v3c ring over nodes, shared memory | 0.430 (1.43) | 1.044 (1.13) | 70.0 (1.07) | 248.3 (1.07) | 884.8 |
| v1, tiles as small as v2's blocks (`--tile-rows N/2304`) | – | – | – | 243.9 (1.06) | 890.4 |
| v2 flat ring, overlap | 6.171 (20.5) | 8.203 (8.9) | **59.9 (0.92)** | 293.5 (1.27) | 1 155.2 (~1.29) |
| v2 flat ring, blocking (`Sendrecv`) | – | – | – | 305.0 (1.32) | 1 152.4 (~1.29) |

**Spread between runs** (same command, different node pairs): v1 917.2 vs 871.4 (5 %), v3b 888.8 vs 919.9 (3.5 %) at N = 19 200. Earlier, `--hier none` and v1 (the same code path) differed by 10 % at N = 100 and 480. **Differences below ~5–10 % are noise.** Point 9 says where that noise comes from.

v1's communication: 66 µs (N = 100), 0.4 ms (4 800), 0.7 ms (9 600), 1.1 ms (19 200) per step, i.e. 0.1–0.6 % of the step from N = 4 800 up.

## What it shows

1. **Small N: the flat ring (v2) collapses, and the kernel calls cost more than the messages.** 48 rounds per step = 48 kernel calls + 47 messages. At N = 100: ~95 µs per kernel call (forces 4 539 µs ÷ 48) and ~34 µs per round of communication (1 614 µs ÷ 47); at N = 480: ~114 µs and ~45 µs. The plan's model counted only the communication overhead per round; the fixed cost of a NumPy kernel call (~100 µs with 2–10 stars per block) is about 3× larger. **The number of rounds costs you in compute as well as in communication.**
2. **Fewer rounds fixes most of that.** v3b/v3c are 13.6–14.4× faster than v2 at N = 100 and 7.3–7.9× faster at N = 480.
3. **But one `Allgatherv` per step (v1) stays the fastest at small N.** The ring over nodes is 43–51 % slower at N = 100 and 13–22 % at N = 480, mostly from its second kernel call (+104–123 µs of forces per step).
4. **Large N: the network doesn't matter, and every variant except v2 is within the noise of v1.** At N = 19 200, v1, v3a, v3b, v3c and small-tile v1 range from 871 to 920 ms/step, and the two repeats alone span 871–917 (v1) and 889–920 (v3b). On 2 nodes, nothing beats one `Allgatherv` per step by more than the noise at any N.
5. **v3a (two-level allgather) = v1 everywhere:** splitting Open MPI's `Allgatherv` by node by hand gains nothing.
6. **Shared memory (v3c) vs v3b:** faster at small N (saves 20–60 µs of communication per step), no consistent difference at large N.
7. **The flat ring loses 26–32 % at large N because of its kernel's block shape, not its communication.**
   - Its kernel is the slow part: 284 vs 227 ms (N = 9 600) and 1 139 vs 871 ms (19 200).
   - **Not the messages in flight:** with `--ring-comm blocking` (nothing in flight during the kernel) the kernel is just as slow (279 and 1 140 ms).
   - **Reproduced without MPI** (laptop micro-benchmark of `block_accelerations`): square blocks run at ~19–22 M pairs/s (100 × 100, 200 × 200, 400 × 400), long rows at ~26 M pairs/s (400 × 19 200 for v1, 400 × 9 600 for v3b). Splitting a 400 × 400 block into 8-row tiles doesn't help (19.7 M/s), so it's the short j-length (each star's sum runs over only N/P stars), not the tile size or the cache. Likely cause: the kernel's reductions over j become many short loops.
   - The earlier cache explanation for v2's win at N = 4 800 is withdrawn; that win stays a single-run observation (the laptop doesn't reproduce it).
8. **Overlap barely helps the flat ring, and its "communication" at large N is waiting for neighbours, not transfer.**
   - Overlap vs blocking: 293.5 vs 305.0 ms at N = 9 600 (4 % gain), 1 155 vs 1 152 ms at 19 200 (none).
   - Blocking exposes 67 ms (9 600) and 167 ms (19 200) per step: 1.4 and 3.5 ms per round for 5–10 KB messages that take microseconds to send. In a ring, each rank waits for its left neighbour to finish, so per-rank speed differences are passed around the ring and show up as `comm`.
9. **Waiting for the slowest rank is the largest non-kernel cost at large N, and it has two sources** (from `results.csv`, 30 Nov; `load_imbalance` = max / mean of the per-rank forces time over the whole run).
   - **The systematic imbalance is small:** `load_imbalance` is 1.02–1.05 in most runs at N ≥ 9 600, with the same number of stars on every rank. v1 at N = 19 200 spends ~61 ms/step (mean over ranks) in sync against 855 ms of forces.
   - **Source 1, one node differs in speed.** Over the 28 two-node runs with N ≥ 480, runs that include node **n-62-21-75** have a median `load_imbalance` of **1.086** (8 runs, max 1.25), against **1.036** without it. In those runs the per-rank forces time spreads by 110–180 ms/step at N = 19 200 (e.g. v1 repeat: min 755, mean 807, max 865 ms). The two v1 runs at N = 19 200 land on different node pairs (with and without n-62-21-75), which fits the 5 % difference between them. Evidence from 8 runs, not a proof.
   - **Source 2, step-to-step variation.** In 3 runs at N = 19 200 (v1 and v3a on n-62-21-46/47/48, v3b on n-62-21-48/75), even the rank that waits least spends 37–47 ms per step in sync, although the per-rank forces totals agree within 2–4 %. So a different rank is the slowest in each step, and every step waits for that step's slowest rank. Cause unknown (OS or memory jitter?). It doesn't show at N = 9 600 (sync min ≤ 5 ms).
   - In the ring variants part of the same waiting shows up as `comm` instead of `sync` (point 8).
10. **Per-step trace (job 30499460, 1 Dec): with n-62-21-75 in the job, the waiting is almost all systematic, and n-62-21-75 is the FAST node.** v1 path (`--hier none --trace`), N = 19 200, 48 ranks on n-62-21-75 + n-62-21-48, 145 steps after skipping 5 (`code/profile_job.sh`, `code/analyse_trace.py`).
    - Step: 876.9 ms on average. Force time per step: **767.7 ms on every rank of n-62-21-75** (761–775) against **855.7 ms on n-62-21-48** (846–865), i.e. n-62-21-75 runs the same kernel on the same number of stars ~11 % faster. The other nodes measured so far (n-62-21-46/47/48/76/77) are all around 855 ms, so n-62-21-75 is the odd one out, and it's fast, not slow.
    - The slowest rank of every step is on n-62-21-48 (100 % of steps; only 12 of 48 ranks were ever the slowest). Every rank on n-62-21-75 waits ~90 ms per step.
    - Waiting caused by the slowest rank: 63.6 ms per step (7.3 % of a step) = **53.1 ms systematic** (node speed) + **10.5 ms step-to-step** (jitter). Slow steps are only weakly shared within a node (correlation +0.21 between ranks on the same node, −0.02 across nodes).
    - Steps 7–9 are one-off slow starts (+245 to +665 ms on a few ranks), not part of the steady state.
    - **Still open:** the earlier runs WITHOUT n-62-21-75 (n-62-21-46/47 and 46/48) where every rank waited 37–47 ms per step. This trace has much less step-to-step jitter (10.5 ms), so a trace on a pair without n-62-21-75 is needed to explain those.
    - **Repeat with cProfile, mpiP and a CPU check (job 30499810, n-62-21-75 + n-62-21-46):**
      - **Why n-62-21-75 is fast: Turbo Boost.** Same CPU on both nodes (E5-2650 v4, stepping 1, max 2.9 GHz, governor `performance`), but n-62-21-75's cores ran at 2 494–2 900 MHz and n-62-21-46's at 2 195–2 200 MHz (base clock). All-core turbo ~2.5 GHz / 2.2 GHz = 1.14, against a measured kernel ratio of 857.7 / 766.5 ms = 1.12. The clocks are a snapshot from just before the run, not under load.
      - **A single slow core.** In the trace run, rank 33 (n-62-21-46, core 9) took 972 ms per step against ~850 ms for its neighbours, was the slowest in 143 of 145 steps, and paced the whole job (980 ms/step; systematic waiting 159.7 ms per step, 17 %). In the cProfile run minutes later on the same nodes, rank 33 was normal and the run took 878 ms/step (mpiP run: 943 ms/step). Most likely something else used that core for a while. This is the run-to-run noise seen earlier, caught in the act.
      - **Where the waiting lands (cProfile):** in the merge-check `Allreduce`, the first collective after the kernel: 14–18 s per rank over the run on n-62-21-75 against 1–5 s on n-62-21-46. The `Allgatherv` itself: 0.15 s per rank (1 ms per step). mpiP agrees: MPI% 16–20 % on n-62-21-75, 8–10 % on n-62-21-46, dominated by the `Allreduce` call sites (300 calls per rank: merge check + stop check), 9.6 KB per rank per `Allgatherv`.
      - **What the kernel time consists of** (tottime summed over 48 ranks): array arithmetic in `block_accelerations` ~57 %, `np.sum` reductions ~25 %, `einsum` ~13 %, close-pair search (`nonzero`) ~4 %, although nothing merges at N = 19 200.
    - The cProfile and mpiP parts of the first job (30499460) gave no usable per-rank data: on 2 nodes Open MPI 5's `--output dir=` failed (PMIX_ERR_EXISTS) and mixed the 48 reports into stdout, and the mpiP report ends in `.mpiP`, not `.mpip`. Both fixed in `profile_job.sh` (per-rank `-o rank_N.prof`, read by `summarize_profiles.py`).

## Conclusion for the report (draft)

On 2 nodes, a ring is limited by per-round fixed costs at small N (one NumPy kernel call plus one MPI exchange per round), not by the network. Going from rounds over ranks to rounds over nodes removes most of that cost (up to 14× faster than the flat ring), but a single `Allgatherv` per step is never beaten by more than the run-to-run noise (~5–10 %), from N = 100 to 19 200. At large N communication is 0.1–0.3 % of the step, so the decompositions only differ through the kernel and through waiting for the slowest rank. The flat ring is 26–32 % slower at large N because its blocks make the kernel's sums short (N/P stars instead of N), which costs ~25 % in pairs per second with or without MPI; overlapping its messages changes little, because what it exposes is waiting for neighbours rather than transfer. The waiting itself (3–13 % of a step at N = 19 200) comes from nodes that differ in speed and from step-to-step variation, not from the decomposition. The ring's real advantage is memory per rank, which doesn't show up as speed at these N on 2 nodes.

## Possible next steps

- **For cleaner comparisons:** keep n-62-21-75 out of timing jobs (`#BSUB -R "select[hname!='n-62-21-75']"` in `time.sh`), and run each point 3 times and report the median.
- **Speed-weighted load balancing (as proposed in the assignment):** measure each rank's force time over the first few steps, then give faster ranks proportionally more stars. With n-62-21-75 + one normal node the step would drop from ~877 ms towards the average of the two nodes (~812 ms), i.e. ~7 % faster, faster even than two normal nodes (~855–870 ms). Without such a node the gain is at most the 2–4 % systematic imbalance.
- **Dynamic load balancing** (re-measure every K steps) handles both causes found in point 10: a node with turbo (static) and a core that slows down for a while (transient). In job 30499810 it would have taken the step from ~980 ms towards ~810 ms.
  - **Implemented (1 Dec):** `--balance off|static|dynamic` in `HierarchicalImplementation.py` (works with every `--hier` variant). Speed = pair interactions per second of force time; after `--balance-warmup` (10) steps, every `--balance-window` (10) steps, one `Allgather` of the speeds, a prediction of the balanced step time, and a re-split (two `Allgatherv`, as in a merge) only if it saves more than `--balance-threshold` (2 %). Against noise: a decision needs ≥ `--balance-min-seconds` (0.2 s) of force time per rank in the window, and dynamic mode averages each new speed with the previous one. Merges keep the weights. The time it costs is inside the step clock.
  - **Local tests:** with balancing forced every window (28 cases, 2–16 moves each, merges, N < P, tiled): `--hier none` and `allgather` stay bit-identical to v1, `ring` and `shm` within 1.3e-11, same merges. With one rank made 2× slower: off 64.6 ms/step, static 38.9, dynamic 38.7 (4 ranks on a 2-core laptop, so noisy). Equal ranks at small N: ~2 % overhead, 3 moves in 400 steps.
  - **HPC:** `bsub < chapters/3.2.5-waiting-and-balancing/balance_job.sh` compares off / static / dynamic on the SAME node pair at N = 19 200 and 9 600, with traces; submit 2–3 times, since the gain depends on the node pair. `validate_hier.sh` now also checks forced balancing on real nodes.
  - **Validation on real nodes (job 30500619, n-62-21-46 + n-62-21-75): ALL PASSED**, including forced balancing (14 moves): `--hier none` bit-identical to v1, `ring` within 3.2e-16.
  - **First balance run (job 30500628), two NORMAL nodes (n-62-21-48 + n-62-21-46, no turbo node):**

    | N | balance | ms/step mean | median | vs off | systematic | step-to-step | moves |
    |---|---|---|---|---|---|---|---|
    | 19 200 | off | 880.9 | 879.0 | – | 19.6 ms | 1.7 ms | – |
    | 19 200 | static | 916.2 | 874.9 | +4.0 % | 20.5 ms | 39.9 ms | 1 |
    | 19 200 | dynamic | 872.9 | 869.7 | −0.9 % | 5.3 ms | 11.8 ms | 2 of 19 checks |
    | 9 600 | off | 232.2 | 228.4 | – | 4.2 ms | 4.2 ms | – |
    | 9 600 | static | 235.9 | 232.8 | +1.6 % | 10.6 ms | 2.3 ms | 1 |
    | 9 600 | dynamic | 231.2 | 227.8 | −0.4 % | 0.5 ms | 7.8 ms | 27 of 59 checks |

    - On equal nodes there is almost nothing to gain: the systematic waiting is ~2 % of a step. Dynamic removes most of it (19.6 → 5.3 ms, 4.2 → 0.5 ms), but adds step-to-step variation, so the net gain is < 1 %, inside single-run noise.
    - **Static can hurt:** one 10-step measurement on equal nodes is mostly noise, and static keeps that split for the whole run. At 9 600 the systematic waiting doubled (4.2 → 10.6 ms; n-62-21-46 held the slowest rank in 94 % of steps). At 19 200 the +4 % mean comes from a burst of slow steps (30–46, up to 1.9 s); its median is the lowest of the three. One run can't tell whether that burst is linked to the move at step 20.
    - **Dynamic chases noise a little:** 27 moves in 59 checks at 9 600, with predicted gains just above the 2 % threshold.
  - **Three more balance runs (1 Dec): 30500630 (n-62-21-46 + 76), 30500631 (46 + 77), 30504470 (46 + 75, the turbo pair).** Steady state = steps after 30. Medians, because single slow steps (up to 2.3 s) distort the means:

    | pair | N | off median | static | dynamic | systematic waiting off / static / dynamic | dynamic moves |
    |---|---|---|---|---|---|---|
    | 48 + 46 (30500628) | 19 200 | 879.0 | −0.5 % | −1.1 % | 19.6 / 20.5 / 5.3 ms | 2 of 19 |
    | 46 + 76 | 19 200 | 865.6 | +0.4 % (0 moves) | −0.2 % | 32.2 / 15.1 / 9.1 ms | 4 of 19 |
    | 46 + 77 | 19 200 | 956.5 | −8.9 % | −9.8 % | 102.7 / 23.9 / 10.5 ms | 2 of 19 |
    | 46 + 75 (turbo) | 19 200 | 957.8 | −6.8 % | **−14.3 %** | 143.5 / 83.2 / 10.3 ms | 2 of 19 |
    | 48 + 46 (30500628) | 9 600 | 228.4 | +1.9 % | −0.3 % | 4.2 / 10.6 / 0.5 ms | 27 of 59 |
    | 46 + 76 | 9 600 | 231.9 | −0.1 % | −2.3 % | 10.1 / 9.9 / 0.3 ms | 36 of 59 |
    | 46 + 77 | 9 600 | 227.4 | +0.1 % | −1.5 % | 4.3 / 6.3 / 2.1 ms | 5 of 59 |
    | 46 + 75 (turbo) | 9 600 | 227.7 | −4.4 % | −4.6 % | 15.5 / 7.5 / 0.7 ms | 44 of 59 |

    - **Dynamic is never worse than off (8 of 8 cases, −0.2 to −14.3 %), static is worse in 3 of 8.** The robust within-run measure is the systematic waiting (slowest rank's mean − all ranks' mean): dynamic brings it to ~10 ms (~1.2 % of a step) at 19 200 and ≤ 2 ms at 9 600 in every run, whatever the nodes do. Mean force time per rank is the same in all three modes (~850 ms / ~220 ms on normal nodes), so uneven blocks don't slow the kernel.
    - **Turbo pair: dynamic reaches the ideal.** Off: n-62-21-46 at 859 ms, n-62-21-75 at 768 ms per step (11–12 % faster, as in point 10). Perfect balance by speed would give 2 / (1/859 + 1/768) = **811 ms**; dynamic's slowest rank averages 818 ms (mean 807). At 9 600: ideal 210.4 ms, dynamic 210.4 mean / 211.1 slowest rank.
    - **The single slow core is common, and it's the bigger effect at 19 200.** One rank ~10–12 % slower than its neighbours for the whole run: rank 9 (46+77 off, 956 ms vs ~850), rank 21 (46+75 off, 957 ms), rank 41 on n-62-21-75 (46+75 static, 892 ms vs ~807), earlier rank 33 (job 30499460). Milder cases (+4 %): rank 0 (46+76 off, 19 200) and rank 15 (46+76 off, 9 600). It appears on different nodes and cores and is absent in other runs, so it's not tied to a core. Likely cause: another process sharing that core (LSF reports 56 processes for 48 ranks). Not proven. It's why off varies 865–958 ms between runs at 19 200 and why the 46+77 gains (−9 %) are as large as the turbo pair's static gain.
    - **Why static fails:** it measures once (steps 11–20). (a) A core that slows down *after* that is never corrected: rank 41 in the turbo-pair static run paced every step (83 ms systematic waiting), so static got −6.8 % where dynamic got −14.3 %. (b) A core that was slow *during* the measurement keeps a small block after it recovers: rank 31 in 46+77 static kept 359 stars and finished ~100 ms early every step. Finishing early doesn't slow the step, but its share goes to the others (~0.2 %). On 46+76 static made no move (predicted gain 1.6 % < 2 %); its +0.4 % is run-to-run noise.
    - **Cost of dynamic: churn at N = 9 600.** 36 and 44 moves in 59 checks on two pairs (1 589 stars moved on the turbo pair), with predicted gains just above 2 %. The traces show blocks of ranks going blue/red for 10–30 steps after each noisy re-split, and the step-to-step waiting rises from ~3 ms (off) to 5–9 ms. At 19 200 (8.5 s of force time per window) there are only 2–4 moves and no visible churn. So the noise comes from short windows (10 steps = ~2.2 s at 9 600), not from the threshold.
    - **Decision:** use `--balance dynamic` for `--hier none` timing runs (results stay bit-identical to v1, so it costs no accuracy). Drop static except as a comparison. Instead of a 3 % threshold (it would forgo the 1.5–2.3 % gains on normal pairs at 9 600, whose predicted gains are 2.0–2.4 %), make the window time-based with the existing option: `--balance-min-seconds 4` → ~20-step windows at 9 600, unchanged at 19 200. Test: off vs dynamic vs dynamic with `--balance-min-seconds 4` at N = 9 600 on one pair.
    - **Benchmarking consequence:** single-run comparisons of v1-type runs at N = 19 200 carry ±5–10 % from whether a slow core or the turbo node shows up. Report medians, on the same node pair, or with dynamic balancing on (it removes most of that noise).
- Skip the close-pair search when nothing can merge (test `(raw < r²).any()` before building the pair mask): up to ~4 % of the kernel at large N.
- Check the clocks of the other nodes (`PARTS=cpu`) to know which ones have turbo. (From the balance traces: n-62-21-46, 48, 76 and 77 all run the kernel at the same speed; only n-62-21-75 is fast.)
- If the flat ring is to be kept: compute against two or more received blocks at once (longer j-sums), at the price of more memory per rank.
