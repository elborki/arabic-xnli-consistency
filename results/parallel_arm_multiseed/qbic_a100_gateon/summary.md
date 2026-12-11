# Matched adaptation arm: qbic_a100_gateon

Same seed-specific starting checkpoint, selected subset, schedule, trainer convention, and English-validation selection as the historical consistency run. Arabic test accuracy below.

| Seed | Baseline | English-only | Consistency | Arm | Arm - consistency |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.7218 | 0.7190 | 0.7451 | 0.7435 | -0.0016 |

## Aggregate paired differences (accuracy)

- Arm minus baseline: +0.021756 (one seed; sample SD not estimated)
- Arm minus english_control: +0.024551 (one seed; sample SD not estimated)
- Arm minus parallel_consistency: -0.001597 (one seed; sample SD not estimated)

Values are mean ± sample SD across seeds when more than one seed is present. No significance claim is made by this summary.
