# Physics validation summary

Kernel: row; dt = 0.01 pc/(km/s); softening = 0.01 pc; quick run; 84 s.

| Test | Check | Value | Limit | Status | Note |
|---|---|---|---|---|---|
| twobody | integrator loop == SerialImplementation.step (50 steps, bit for bit) | 0 | bit-identical | PASS |  |
| twobody | convergence order of the position error (first-order integrator: ~1) | 0.989 | 0.8 to 1.3 | PASS |  |
| twobody | convergence order of the max energy error (at least first order) | 2 | >= 0.8 | PASS | 2 on a circular orbit: there a is perpendicular to v |
| twobody | position error after 1.25 orbit(s) at dt = 0.01, / a | 0.000896 | < 1e-2 | PASS |  |
| twobody | max \|dE/E\| at dt = 0.01 (bounded, not drifting) | 6.67e-09 | < 1e-3 | PASS |  |
| twobody | max angular momentum change, / sum m\|r\|\|v\| | 5.23e-12 | < 1e-10 | PASS | exact for kick-drift with central forces: round-off only |
| twobody | max momentum change, / sum m\|v\| | 4.54e-15 | < 1e-10 | PASS | round-off only |
| plummer | KS distance, initial radii vs analytic Plummer M(<r) | 0.0319 | < 0.094 (1 %) | PASS | checks the sampling |
| plummer | initial virial ratio 2K/\|W\| | 0.939 | 1 ± 0.1 | PASS |  |
| plummer | mean virial ratio, second half of the run | 1.02 | 1 ± 0.1 | PASS | stays in equilibrium |
| plummer | half-mass radius change over the run | 0.0949 | < 0.12 | PASS |  |
| plummer | KS distance, final vs initial radii (two-sample) | 0.08 | < 0.133 (1 %) | PASS | the profile is kept |
| plummer | max \|dE/E\| at dt = 0.01 | 0.00554 | < 1e-2 | PASS |  |
| plummer | max \|momentum\| / sum m\|v\| | 1.22e-16 | < 1e-10 | PASS | round-off only |
| merge | stars merged away (the test needs some) | 124 | > 0 | PASS |  |
| merge | total mass change, relative | 1.29e-16 | < 1e-13 | PASS |  |
| merge | original stars accounted for (sum of members - N) | 0 | = 0 | PASS |  |
| merge | momentum change / sum m\|v\| | 6.66e-16 | < 1e-10 | PASS | round-off only |
| merge | centre of mass vs X0 + V0 t, / R | 6.28e-16 | < 1e-10 | PASS |  |
| merge | energy change (E1 - E0)/\|E0\| (merges are inelastic) | -0.0754 | reported only | INFO |  |
| gaia | steps per orbit of the tightest pair at dt | 7.74e+03 | reported only | INFO | below ~50 that pair's orbit is poorly resolved (two-body test: 50 steps give a 10 % phase error) |
| gaia | fewest steps per orbit of the tightest pair during the run | 7.58e+03 | reported only | INFO | pairs form during the collapse; below ~50 their encounters are poorly resolved |
| gaia | max \|dE/E\| at dt = 0.01 | 3.52e-07 | reported only | INFO | the accuracy of the production runs; whether it is a time-step error is the dt/2 check |
| gaia | max \|momentum\| / sum m\|v\| | 2.19e-16 | < 1e-10 | PASS |  |
| gaia | max \|angular momentum\| / sum m\|r\|\|v\| | 3.65e-15 | < 1e-10 | PASS |  |
| gaia | energy error ratio dt / (dt/2) |  |  | INFO | needs a full run (no --quick) |
| final | skipped |  |  | SKIP | no --final files given |

**ALL CHECKS PASSED**
