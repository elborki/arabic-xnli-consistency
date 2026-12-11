# Matched adaptation arm: sym_kl

Same seed-specific starting checkpoint, selected subset, schedule, trainer convention, and English-validation selection as the historical consistency run. Arabic test accuracy below.

| Seed | Baseline | English-only | Consistency | Arm | Arm - consistency |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.7218 | 0.7190 | 0.7451 | 0.7503 | +0.0052 |
| 13 | 0.7066 | 0.7062 | 0.7309 | 0.7387 | +0.0078 |
| 100 | 0.7210 | 0.7261 | 0.7511 | 0.7455 | -0.0056 |
| 7 | 0.7220 | 0.7210 | 0.7553 | 0.7523 | -0.0030 |
| 21 | 0.7184 | 0.7172 | 0.7461 | 0.7533 | +0.0072 |

## Aggregate paired differences (accuracy)

- Arm minus baseline: +0.030100 ± 0.003897
- Arm minus english_control: +0.030140 ± 0.006337
- Arm minus parallel_consistency: +0.002315 ± 0.006176

Values are mean ± sample SD across seeds when more than one seed is present. No significance claim is made by this summary.
