# Matched English-only control

The control reconstructs the bilingual run's deterministic subset and matches its configured initialization, optimization schedule, and English validation selection. It removes the Arabic forward pass and the KL term. It is update-matched, not compute-matched. Historical index-only predictions are aligned by index and canonical gold order; their text identity cannot be re-proved from that CSV alone.

| Seed | Baseline Acc. | English-only Acc. | Consistency Acc. | Consistency - English-only |
|---:|---:|---:|---:|---:|
| 42 | 0.7218 | 0.7190 | 0.7451 | +0.0261 |
| 13 | 0.7066 | 0.7062 | 0.7309 | +0.0248 |
| 100 | 0.7210 | 0.7261 | 0.7511 | +0.0250 |
| 7 | 0.7220 | 0.7210 | 0.7553 | +0.0343 |
| 21 | 0.7184 | 0.7172 | 0.7461 | +0.0289 |

## Aggregate paired differences

- Consistency minus English-only accuracy: +0.027824 ± 0.004003
- Consistency minus English-only Macro-F1: +0.028429 ± 0.003949

When multiple seeds are present, values are mean ± sample SD. No significance claim is made by this summary.
