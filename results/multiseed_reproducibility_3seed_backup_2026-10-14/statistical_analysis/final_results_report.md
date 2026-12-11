# Multi-seed Arabic XNLI final analysis

## Main result

| Method | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|
| Strict zero-shot baseline | 71.64 ± 0.85 | 71.54 ± 0.88 | 71.54 ± 0.88 |
| Parallel consistency | 74.24 ± 1.04 | 74.21 ± 1.06 | 74.21 ± 1.06 |
| Paired improvement | +2.59 ± 0.37 | +2.67 ± 0.38 | +2.67 ± 0.38 |

Values are mean ± sample SD over matched seeds 42, 13, and 100. Paired differences were calculated within each seed.

Accuracy improved in every run: seed 42 +2.34 pp, seed 13 +2.44 pp, seed 100 +3.01 pp.

## Per-seed paired results

| Seed | Baseline Acc. | Parallel Acc. | Δ Acc. (95% CI) | Baseline Macro-F1 | Parallel Macro-F1 | Δ Macro-F1 (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 72.18 | 74.51 | +2.34 [+1.58, +3.11] | 72.11 | 74.50 | +2.39 [+1.62, +3.18] |
| 13 | 70.66 | 73.09 | +2.44 [+1.64, +3.23] | 70.53 | 73.04 | +2.51 [+1.69, +3.33] |
| 100 | 72.10 | 75.11 | +3.01 [+2.18, +3.83] | 71.99 | 75.09 | +3.10 [+2.25, +3.93] |

### Paired tests within each seed

| Seed | Baseline-only correct | Parallel-only correct | McNemar p (Holm) | Macro-F1 randomization p (Holm) |
|---:|---:|---:|---:|---:|
| 42 | 140 | 257 | 9.07146e-09 | 0.000149993 |
| 13 | 163 | 285 | 9.07146e-09 | 0.000149993 |
| 100 | 149 | 300 | 2.67607e-12 | 0.000149993 |

## Inference scope

The gold-stratified item-clustered analysis resamples each Arabic test item once within its gold class and reuses that sampled item across all three seed pairs. It therefore conditions on the fixed balanced class mix and preserves dependence created by evaluating every seed on the same 5,010 examples; the 15,030 seed-item predictions are not treated as independent.

- Conditional mean accuracy gain: +2.59 pp; 95% item-clustered CI [+2.04, +3.14]; paired-randomization Holm-adjusted p=9.9995e-05.
- Conditional mean Macro-F1 gain: +2.67 pp; 95% item-clustered CI [+2.10, +3.22]; paired-randomization Holm-adjusted p=9.9995e-05.

These item-level results are conditional on the three trained seed pairs. Across training seeds, all three gains were positive, but the two-sided exact sign-test p-value is 0.25. With n=3, seed-level uncertainty is therefore reported descriptively; we do not claim distribution-free statistical significance across seeds.

This is a post-hoc analysis and its intervals and p-values do not adjust for the earlier family of method and threshold experiments. Seed 42 was the initial development result; seeds 13 and 100 are fixed-configuration robustness replications. This distinction limits confirmatory claims but does not change the reported fixed-model paired effects.

## Report-ready wording

Across three matched training seeds (42, 13, and 100), the strict zero-shot baseline achieved 71.64 ± 0.85% accuracy and 71.54 ± 0.88% Macro-F1. Parallel consistency improved performance to 74.24 ± 1.04% accuracy and 74.21 ± 1.06% Macro-F1. Computing differences within each matched seed yielded average gains of +2.59 ± 0.37 percentage points in accuracy and +2.67 ± 0.38 points in Macro-F1. Performance improved for every evaluated seed. Arabic labels were not used for training or checkpoint selection; checkpoints were selected using labeled English validation data. Because only three seeds were evaluated, seed-to-seed uncertainty is interpreted descriptively.

## Analysis settings

- Stratified paired-bootstrap resamples: 10,000
- Paired-randomization samples: 20,000
- Analysis RNG seed: 2026
- Accuracy test per seed: exact McNemar, Holm-adjusted across 3 seeds
- Macro-F1 test per seed: paired randomization, Holm-adjusted across 3 seeds
- Confidence intervals: percentile paired bootstrap stratified by gold class
