# Matched adaptation arm: qbic_a100_gateoff

Same seed-specific starting checkpoint, selected subset, schedule, trainer convention, and English-validation selection as the historical consistency run. Arabic test accuracy below.

| Seed | Baseline | English-only | Consistency | Arm | Arm - consistency |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.7218 | 0.7190 | 0.7451 | 0.7439 | -0.0012 |

## Aggregate paired differences (accuracy)

- Arm minus baseline: +0.022156 (one seed; sample SD not estimated)
- Arm minus english_control: +0.024950 (one seed; sample SD not estimated)
- Arm minus parallel_consistency: -0.001198 (one seed; sample SD not estimated)

Values are mean ± sample SD across seeds when more than one seed is present. No significance claim is made by this summary.
