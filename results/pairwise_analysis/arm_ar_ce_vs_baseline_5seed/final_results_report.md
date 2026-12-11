# Multi-seed Arabic XNLI final analysis

## Main result

| Method | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|
| Strict zero-shot baseline | 71.79 ± 0.65 | 71.70 ± 0.67 | 71.70 ± 0.67 |
| Arm ar_ce | 74.30 ± 0.49 | 74.27 ± 0.49 | 74.27 ± 0.49 |
| Paired difference | +2.51 ± 0.18 | +2.56 ± 0.20 | +2.56 ± 0.20 |

Values are mean ± sample SD over matched seeds 42, 13, 100, 7, and 21. Paired differences were calculated within each seed. Reference: Strict zero-shot baseline; candidate: Arm ar_ce.

The candidate had higher accuracy in 5 of 5 seeds (candidate − reference): seed 42 +2.30 pp, seed 13 +2.77 pp, seed 100 +2.50 pp, seed 7 +2.40 pp, seed 21 +2.57 pp.

## Per-seed paired results

| Seed | Reference Acc. | Candidate Acc. | Δ Acc. (95% CI) | Reference Macro-F1 | Candidate Macro-F1 | Δ Macro-F1 (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 72.18 | 74.47 | +2.30 [+1.50, +3.11] | 72.11 | 74.45 | +2.34 [+1.52, +3.16] |
| 13 | 70.66 | 73.43 | +2.77 [+1.96, +3.61] | 70.53 | 73.41 | +2.88 [+2.04, +3.72] |
| 100 | 72.10 | 74.59 | +2.50 [+1.64, +3.37] | 71.99 | 74.51 | +2.52 [+1.64, +3.40] |
| 7 | 72.20 | 74.59 | +2.40 [+1.58, +3.23] | 72.10 | 74.59 | +2.49 [+1.66, +3.33] |
| 21 | 71.84 | 74.41 | +2.57 [+1.74, +3.41] | 71.79 | 74.37 | +2.58 [+1.75, +3.42] |

### Paired tests within each seed

| Seed | Reference-only correct | Candidate-only correct | McNemar p (Holm) | Macro-F1 randomization p (Holm) |
|---:|---:|---:|---:|---:|
| 42 | 164 | 279 | 5.56992e-08 | 0.000249988 |
| 13 | 163 | 302 | 5.70635e-10 | 0.000249988 |
| 100 | 183 | 308 | 5.5485e-08 | 0.000249988 |
| 7 | 172 | 292 | 5.56992e-08 | 0.000249988 |
| 21 | 164 | 293 | 6.6911e-09 | 0.000249988 |

## Inference scope

The gold-stratified item-clustered analysis resamples each Arabic test item once within its gold class and reuses that sampled item across all 5 seed pairs. It therefore conditions on the fixed balanced class mix and preserves dependence created by evaluating every seed on the same 5,010 examples; the 25,050 seed-item predictions are not treated as independent.

- Conditional mean accuracy difference (candidate − reference): +2.51 pp; 95% item-clustered CI [+2.02, +2.99]; paired-randomization Holm-adjusted p=9.9995e-05.
- Conditional mean Macro-F1 difference (candidate − reference): +2.56 pp; 95% item-clustered CI [+2.07, +3.06]; paired-randomization Holm-adjusted p=9.9995e-05.

These item-level results are conditional on the 5 trained seed pairs. Across training seeds, 5 of 5 nonzero accuracy differences were positive; the two-sided exact sign-test p-value is 0.0625 (the smallest value attainable with n=5 is 0.0625). The seed-level paired t analysis gives t=30.68, p=6.72e-06, 95% CI [+2.28, +2.73] pp; it assumes approximately normal seed-level differences.

This is a post-hoc analysis and its intervals and p-values do not adjust for the earlier family of method and threshold experiments. Seed 42 was the initial development result; the other seeds are fixed-configuration replications (seeds 7 and 21 were declared before their results were seen). This distinction limits confirmatory claims but does not change the reported fixed-model paired effects.

## Report-ready wording

Across 5 matched training seeds (42, 13, 100, 7, and 21), Strict zero-shot baseline achieved 71.79 ± 0.65% accuracy and 71.70 ± 0.67% Macro-F1, and Arm ar_ce achieved 74.30 ± 0.49% accuracy and 74.27 ± 0.49% Macro-F1. Computing differences within each matched seed yielded an average difference of +2.51 ± 0.18 percentage points in accuracy and +2.56 ± 0.20 points in Macro-F1. Arabic labels were not used for training or checkpoint selection; checkpoints were selected using labeled English validation data.

## Analysis settings

- Stratified paired-bootstrap resamples: 10,000
- Paired-randomization samples: 20,000
- Analysis RNG seed: 2026
- Accuracy test per seed: exact McNemar, Holm-adjusted across 5 seeds
- Macro-F1 test per seed: paired randomization, Holm-adjusted across 5 seeds
- Confidence intervals: percentile paired bootstrap stratified by gold class
