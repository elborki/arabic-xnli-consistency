# Matched adaptation arm: shuffled_kl

Same seed-specific starting checkpoint, selected subset, schedule, trainer convention, and English-validation selection as the historical consistency run. Arabic test accuracy below.

| Seed | Baseline | English-only | Consistency | Arm | Arm - consistency |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.7218 | 0.7190 | 0.7451 | 0.7451 | +0.0000 |
| 13 | 0.7066 | 0.7062 | 0.7309 | 0.7186 | -0.0124 |
| 100 | 0.7210 | 0.7261 | 0.7511 | 0.7435 | -0.0076 |
| 7 | 0.7220 | 0.7210 | 0.7553 | 0.7459 | -0.0094 |
| 21 | 0.7184 | 0.7172 | 0.7461 | 0.7403 | -0.0058 |

## Aggregate paired differences (accuracy)

- Arm minus baseline: +0.020758 ± 0.004968
- Arm minus english_control: +0.020798 ± 0.005791
- Arm minus parallel_consistency: -0.007026 ± 0.004620

Values are mean ± sample SD across seeds when more than one seed is present. No significance claim is made by this summary.
