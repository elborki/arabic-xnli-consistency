# Multi-seed Arabic XNLI final analysis

## Main result

| Method | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|
| Parallel consistency | 74.57 ± 0.92 | 74.55 ± 0.93 | 74.55 ± 0.93 |
| Arm bi_ce | 74.46 ± 0.79 | 74.42 ± 0.81 | 74.42 ± 0.81 |
| Paired difference | -0.11 ± 0.50 | -0.12 ± 0.53 | -0.12 ± 0.53 |

Values are mean ± sample SD over matched seeds 42, 13, 100, 7, and 21. Paired differences were calculated within each seed. Reference: Parallel consistency; candidate: Arm bi_ce.

The candidate had higher accuracy in 2 of 5 seeds (candidate − reference): seed 42 -0.22 pp, seed 13 +0.20 pp, seed 100 -0.80 pp, seed 7 -0.26 pp, seed 21 +0.52 pp.

## Per-seed paired results

| Seed | Reference Acc. | Candidate Acc. | Δ Acc. (95% CI) | Reference Macro-F1 | Candidate Macro-F1 | Δ Macro-F1 (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 74.51 | 74.29 | -0.22 [-0.62, +0.18] | 74.50 | 74.26 | -0.23 [-0.64, +0.17] |
| 13 | 73.09 | 73.29 | +0.20 [-0.32, +0.72] | 73.04 | 73.25 | +0.21 [-0.31, +0.73] |
| 100 | 75.11 | 74.31 | -0.80 [-1.36, -0.24] | 75.09 | 74.23 | -0.86 [-1.43, -0.31] |
| 7 | 75.53 | 75.27 | -0.26 [-0.70, +0.16] | 75.51 | 75.26 | -0.26 [-0.69, +0.18] |
| 21 | 74.61 | 75.13 | +0.52 [-0.06, +1.10] | 74.58 | 75.11 | +0.53 [-0.05, +1.13] |

### Paired tests within each seed

| Seed | Reference-only correct | Candidate-only correct | McNemar p (Holm) | Macro-F1 randomization p (Holm) |
|---:|---:|---:|---:|---:|
| 42 | 59 | 48 | 0.813745 | 0.727014 |
| 13 | 83 | 93 | 0.813745 | 0.727014 |
| 100 | 122 | 82 | 0.030922 | 0.0109995 |
| 7 | 66 | 53 | 0.813745 | 0.727014 |
| 21 | 99 | 125 | 0.378494 | 0.301185 |

## Inference scope

The gold-stratified item-clustered analysis resamples each Arabic test item once within its gold class and reuses that sampled item across all 5 seed pairs. It therefore conditions on the fixed balanced class mix and preserves dependence created by evaluating every seed on the same 5,010 examples; the 25,050 seed-item predictions are not treated as independent.

- Conditional mean accuracy difference (candidate − reference): -0.11 pp; 95% item-clustered CI [-0.35, +0.12]; paired-randomization Holm-adjusted p=0.642068.
- Conditional mean Macro-F1 difference (candidate − reference): -0.12 pp; 95% item-clustered CI [-0.36, +0.11]; paired-randomization Holm-adjusted p=0.642068.

These item-level results are conditional on the 5 trained seed pairs. Across training seeds, 2 of 5 nonzero accuracy differences were positive; the two-sided exact sign-test p-value is 1.0000 (the smallest value attainable with n=5 is 0.0625). The seed-level paired t analysis gives t=-0.50, p=0.643, 95% CI [-0.73, +0.51] pp; it assumes approximately normal seed-level differences.

This is a post-hoc analysis and its intervals and p-values do not adjust for the earlier family of method and threshold experiments. Seed 42 was the initial development result; the other seeds are fixed-configuration replications (seeds 7 and 21 were declared before their results were seen). This distinction limits confirmatory claims but does not change the reported fixed-model paired effects.

## Report-ready wording

Across 5 matched training seeds (42, 13, 100, 7, and 21), Parallel consistency achieved 74.57 ± 0.92% accuracy and 74.55 ± 0.93% Macro-F1, and Arm bi_ce achieved 74.46 ± 0.79% accuracy and 74.42 ± 0.81% Macro-F1. Computing differences within each matched seed yielded an average difference of -0.11 ± 0.50 percentage points in accuracy and -0.12 ± 0.53 points in Macro-F1. Arabic labels were not used for training or checkpoint selection; checkpoints were selected using labeled English validation data.

## Analysis settings

- Stratified paired-bootstrap resamples: 10,000
- Paired-randomization samples: 20,000
- Analysis RNG seed: 2026
- Accuracy test per seed: exact McNemar, Holm-adjusted across 5 seeds
- Macro-F1 test per seed: paired randomization, Holm-adjusted across 5 seeds
- Confidence intervals: percentile paired bootstrap stratified by gold class
