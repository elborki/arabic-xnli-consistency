# Multi-seed Arabic XNLI final analysis

## Main result

| Method | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|
| Parallel consistency | 74.57 ± 0.92 | 74.55 ± 0.93 | 74.55 ± 0.93 |
| Arm shuffled_kl | 73.87 ± 1.14 | 73.83 ± 1.17 | 73.83 ± 1.17 |
| Paired difference | -0.70 ± 0.46 | -0.72 ± 0.48 | -0.72 ± 0.48 |

Values are mean ± sample SD over matched seeds 42, 13, 100, 7, and 21. Paired differences were calculated within each seed. Reference: Parallel consistency; candidate: Arm shuffled_kl.

The candidate had higher accuracy in 0 of 5 seeds (candidate − reference): seed 42 +0.00 pp, seed 13 -1.24 pp, seed 100 -0.76 pp, seed 7 -0.94 pp, seed 21 -0.58 pp.

## Per-seed paired results

| Seed | Reference Acc. | Candidate Acc. | Δ Acc. (95% CI) | Reference Macro-F1 | Candidate Macro-F1 | Δ Macro-F1 (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 74.51 | 74.51 | +0.00 [-0.66, +0.64] | 74.50 | 74.52 | +0.02 [-0.64, +0.67] |
| 13 | 73.09 | 71.86 | -1.24 [-2.04, -0.48] | 73.04 | 71.78 | -1.26 [-2.07, -0.49] |
| 100 | 75.11 | 74.35 | -0.76 [-1.42, -0.10] | 75.09 | 74.32 | -0.77 [-1.44, -0.11] |
| 7 | 75.53 | 74.59 | -0.94 [-1.54, -0.32] | 75.51 | 74.53 | -0.98 [-1.58, -0.35] |
| 21 | 74.61 | 74.03 | -0.58 [-1.22, +0.04] | 74.58 | 73.99 | -0.59 [-1.22, +0.04] |

### Paired tests within each seed

| Seed | Reference-only correct | Candidate-only correct | McNemar p (Holm) | Macro-F1 randomization p (Holm) |
|---:|---:|---:|---:|---:|
| 42 | 139 | 139 | 1 | 0.957752 |
| 13 | 237 | 175 | 0.0130549 | 0.00749963 |
| 100 | 166 | 128 | 0.0922875 | 0.0695965 |
| 7 | 146 | 99 | 0.0130549 | 0.00749963 |
| 21 | 143 | 114 | 0.161013 | 0.135593 |

## Inference scope

The gold-stratified item-clustered analysis resamples each Arabic test item once within its gold class and reuses that sampled item across all 5 seed pairs. It therefore conditions on the fixed balanced class mix and preserves dependence created by evaluating every seed on the same 5,010 examples; the 25,050 seed-item predictions are not treated as independent.

- Conditional mean accuracy difference (candidate − reference): -0.70 pp; 95% item-clustered CI [-1.04, -0.36]; paired-randomization Holm-adjusted p=9.9995e-05.
- Conditional mean Macro-F1 difference (candidate − reference): -0.72 pp; 95% item-clustered CI [-1.06, -0.38]; paired-randomization Holm-adjusted p=9.9995e-05.

These item-level results are conditional on the 5 trained seed pairs. Across training seeds, 0 of 4 nonzero accuracy differences were positive; the two-sided exact sign-test p-value is 0.1250 (the smallest value attainable with n=5 is 0.0625). The seed-level paired t analysis gives t=-3.40, p=0.0273, 95% CI [-1.28, -0.13] pp; it assumes approximately normal seed-level differences.

This is a post-hoc analysis and its intervals and p-values do not adjust for the earlier family of method and threshold experiments. Seed 42 was the initial development result; the other seeds are fixed-configuration replications (seeds 7 and 21 were declared before their results were seen). This distinction limits confirmatory claims but does not change the reported fixed-model paired effects.

## Report-ready wording

Across 5 matched training seeds (42, 13, 100, 7, and 21), Parallel consistency achieved 74.57 ± 0.92% accuracy and 74.55 ± 0.93% Macro-F1, and Arm shuffled_kl achieved 73.87 ± 1.14% accuracy and 73.83 ± 1.17% Macro-F1. Computing differences within each matched seed yielded an average difference of -0.70 ± 0.46 percentage points in accuracy and -0.72 ± 0.48 points in Macro-F1. Arabic labels were not used for training or checkpoint selection; checkpoints were selected using labeled English validation data.

## Analysis settings

- Stratified paired-bootstrap resamples: 10,000
- Paired-randomization samples: 20,000
- Analysis RNG seed: 2026
- Accuracy test per seed: exact McNemar, Holm-adjusted across 5 seeds
- Macro-F1 test per seed: paired randomization, Holm-adjusted across 5 seeds
- Confidence intervals: percentile paired bootstrap stratified by gold class
