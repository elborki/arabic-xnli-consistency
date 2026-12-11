# Matched adaptation arm: qbic_a050_gateoff

Same seed-specific starting checkpoint, selected subset, schedule, trainer convention, and English-validation selection as the historical consistency run. Arabic test accuracy below.

| Seed | Baseline | English-only | Consistency | Arm | Arm - consistency |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.7218 | 0.7190 | 0.7451 | 0.7429 | -0.0022 |

## Aggregate paired differences (accuracy)

- Arm minus baseline: +0.021158 (one seed; sample SD not estimated)
- Arm minus english_control: +0.023952 (one seed; sample SD not estimated)
- Arm minus parallel_consistency: -0.002196 (one seed; sample SD not estimated)

Values are mean ± sample SD across seeds when more than one seed is present. No significance claim is made by this summary.
