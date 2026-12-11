# Matched adaptation arm: bi_ce

Same seed-specific starting checkpoint, selected subset, schedule, trainer convention, and English-validation selection as the historical consistency run. Arabic test accuracy below.

| Seed | Baseline | English-only | Consistency | Arm | Arm - consistency |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.7218 | 0.7190 | 0.7451 | 0.7429 | -0.0022 |
| 13 | 0.7066 | 0.7062 | 0.7309 | 0.7329 | +0.0020 |
| 100 | 0.7210 | 0.7261 | 0.7511 | 0.7431 | -0.0080 |
| 7 | 0.7220 | 0.7210 | 0.7553 | 0.7527 | -0.0026 |
| 21 | 0.7184 | 0.7172 | 0.7461 | 0.7513 | +0.0052 |

## Aggregate paired differences (accuracy)

- Arm minus baseline: +0.026667 ± 0.005164
- Arm minus english_control: +0.026707 ± 0.006762
- Arm minus parallel_consistency: -0.001118 ± 0.004999

Values are mean ± sample SD across seeds when more than one seed is present. No significance claim is made by this summary.
