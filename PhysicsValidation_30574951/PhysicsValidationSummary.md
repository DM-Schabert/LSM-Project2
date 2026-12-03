# Physics validation summary

Kernel: row; dt = 0.01 pc/(km/s); softening = 0.01 pc; full run; 757 s.

| Test | Check | Value | Limit | Status | Note |
|---|---|---|---|---|---|
| twobody | integrator loop == SerialImplementation.step (50 steps, bit for bit) | 0 | bit-identical | PASS |  |
| twobody | convergence order of the position error (first-order integrator: ~1) | 0.984 | 0.8 to 1.3 | PASS |  |
| twobody | convergence order of the max energy error (at least first order) | 2 | >= 0.8 | PASS | 2 on a circular orbit: there a is perpendicular to v |
| twobody | position error after 2.25 orbit(s) at dt = 0.01, / a | 0.000894 | < 1e-2 | PASS |  |
| twobody | max \|dE/E\| at dt = 0.01 (bounded, not drifting) | 6.67e-09 | < 1e-3 | PASS |  |
| twobody | max angular momentum change, / sum m\|r\|\|v\| | 1.56e-11 | < 1e-10 | PASS | exact for kick-drift with central forces: round-off only |
| twobody | max momentum change, / sum m\|v\| | 7.49e-15 | < 1e-10 | PASS | round-off only |
| plummer | KS distance, initial radii vs analytic Plummer M(<r) | 0.0164 | < 0.052 (1 %) | PASS | checks the sampling |
| plummer | initial virial ratio 2K/\|W\| | 0.979 | 1 ± 0.1 | PASS |  |
| plummer | mean virial ratio, second half of the run | 0.995 | 1 ± 0.1 | PASS | stays in equilibrium |
| plummer | half-mass radius change over the run | 0.0204 | < 0.10 | PASS |  |
| plummer | KS distance, final vs initial radii (two-sample) | 0.043 | < 0.073 (1 %) | PASS | the profile is kept |
| plummer | max \|dE/E\| at dt = 0.01 | 0.0036 | < 1e-2 | PASS |  |
| plummer | max \|momentum\| / sum m\|v\| | 7.47e-17 | < 1e-10 | PASS | round-off only |
| plummer | energy error ratio dt / (dt/2) (first order: ~2) | 5.22 | > 1.4 | PASS | the error shrinks with dt: it is a time-step error, not a bug |
| merge | stars merged away (the test needs some) | 124 | > 0 | PASS |  |
| merge | total mass change, relative | 1.29e-16 | < 1e-13 | PASS |  |
| merge | original stars accounted for (sum of members - N) | 0 | = 0 | PASS |  |
| merge | momentum change / sum m\|v\| | 6.66e-16 | < 1e-10 | PASS | round-off only |
| merge | centre of mass vs X0 + V0 t, / R | 6.28e-16 | < 1e-10 | PASS |  |
| merge | energy change (E1 - E0)/\|E0\| (merges are inelastic) | -0.0754 | reported only | INFO |  |
| gaia | steps per orbit of the tightest pair at dt | 7.74e+03 | reported only | INFO | below ~50 that pair's orbit is poorly resolved (two-body test: 50 steps give a 10 % phase error) |
| gaia | fewest steps per orbit of the tightest pair during the run | 3.71e+03 | reported only | INFO | pairs form during the collapse; below ~50 their encounters are poorly resolved |
| gaia | max \|dE/E\| at dt = 0.01 | 1.97e-06 | reported only | INFO | the accuracy of the production runs; whether it is a time-step error is the dt/2 check |
| gaia | max \|momentum\| / sum m\|v\| | 1.82e-16 | < 1e-10 | PASS |  |
| gaia | max \|angular momentum\| / sum m\|r\|\|v\| | 2.77e-15 | < 1e-10 | PASS |  |
| gaia | energy error ratio dt / (dt/2) (>= 2 for a time-step error) | 2 | > 1.4 | PASS | shrinks with dt: a time-step error, not a bug |

**ALL CHECKS PASSED**
