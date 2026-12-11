# Multi-seed Arabic XNLI final analysis

## Main result

| Method | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|
| Strict zero-shot baseline | 71.79 ± 0.65 | 71.70 ± 0.67 | 71.70 ± 0.67 |
| English-only control | 71.79 ± 0.74 | 71.70 ± 0.78 | 71.70 ± 0.78 |
| Paired difference | -0.00 ± 0.31 | -0.00 ± 0.33 | -0.00 ± 0.33 |

Values are mean ± sample SD over matched seeds 42, 13, 100, 7, and 21. Paired differences were calculated within each seed. Reference: Strict zero-shot baseline; candidate: English-only control.

The candidate had higher accuracy in 1 of 5 seeds (candidate − reference): seed 42 -0.28 pp, seed 13 -0.04 pp, seed 100 +0.52 pp, seed 7 -0.10 pp, seed 21 -0.12 pp.

## Per-seed paired results

| Seed | Reference Acc. | Candidate Acc. | Δ Acc. (95% CI) | Reference Macro-F1 | Candidate Macro-F1 | Δ Macro-F1 (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 72.18 | 71.90 | -0.28 [-0.86, +0.30] | 72.11 | 71.83 | -0.27 [-0.86, +0.30] |
| 13 | 70.66 | 70.62 | -0.04 [-0.72, +0.64] | 70.53 | 70.45 | -0.08 [-0.78, +0.60] |
| 100 | 72.10 | 72.61 | +0.52 [-0.10, +1.14] | 71.99 | 72.56 | +0.57 [-0.06, +1.20] |
| 7 | 72.20 | 72.10 | -0.10 [-0.66, +0.48] | 72.10 | 72.02 | -0.09 [-0.67, +0.51] |
| 21 | 71.84 | 71.72 | -0.12 [-0.76, +0.50] | 71.79 | 71.66 | -0.13 [-0.77, +0.50] |

### Paired tests within each seed

| Seed | Reference-only correct | Candidate-only correct | McNemar p (Holm) | Macro-F1 randomization p (Holm) |
|---:|---:|---:|---:|---:|
| 42 | 114 | 100 | 1 | 1 |
| 13 | 150 | 148 | 1 | 1 |
| 100 | 115 | 141 | 0.589989 | 0.388981 |
| 7 | 110 | 105 | 1 | 1 |
| 21 | 134 | 128 | 1 | 1 |

## Inference scope

The gold-stratified item-clustered analysis resamples each Arabic test item once within its gold class and reuses that sampled item across all 5 seed pairs. It therefore conditions on the fixed balanced class mix and preserves dependence created by evaluating every seed on the same 5,010 examples; the 25,050 seed-item predictions are not treated as independent.

- Conditional mean accuracy difference (candidate − reference): -0.00 pp; 95% item-clustered CI [-0.29, +0.29]; paired-randomization Holm-adjusted p=1.
- Conditional mean Macro-F1 difference (candidate − reference): -0.00 pp; 95% item-clustered CI [-0.29, +0.29]; paired-randomization Holm-adjusted p=1.

These item-level results are conditional on the 5 trained seed pairs. Across training seeds, 1 of 5 nonzero accuracy differences were positive; the two-sided exact sign-test p-value is 0.3750 (the smallest value attainable with n=5 is 0.0625). The seed-level paired t analysis gives t=-0.03, p=0.978, 95% CI [-0.38, +0.38] pp; it assumes approximately normal seed-level differences.

This is a post-hoc analysis and its intervals and p-values do not adjust for the earlier family of method and threshold experiments. Seed 42 was the initial development result; the other seeds are fixed-configuration replications (seeds 7 and 21 were declared before their results were seen). This distinction limits confirmatory claims but does not change the reported fixed-model paired effects.

## Report-ready wording

Across 5 matched training seeds (42, 13, 100, 7, and 21), Strict zero-shot baseline achieved 71.79 ± 0.65% accuracy and 71.70 ± 0.67% Macro-F1, and English-only control achieved 71.79 ± 0.74% accuracy and 71.70 ± 0.78% Macro-F1. Computing differences within each matched seed yielded an average difference of -0.00 ± 0.31 percentage points in accuracy and -0.00 ± 0.33 points in Macro-F1. Arabic labels were not used for training or checkpoint selection; checkpoints were selected using labeled English validation data.

## Analysis settings

- Stratified paired-bootstrap resamples: 10,000
- Paired-randomization samples: 20,000
- Analysis RNG seed: 2026
- Accuracy test per seed: exact McNemar, Holm-adjusted across 5 seeds
- Macro-F1 test per seed: paired randomization, Holm-adjusted across 5 seeds
- Confidence intervals: percentile paired bootstrap stratified by gold class
