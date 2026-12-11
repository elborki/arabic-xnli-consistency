# Multi-seed Arabic XNLI final analysis

## Main result

| Method | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|
| English-only control | 71.79 ± 0.74 | 71.70 ± 0.78 | 71.70 ± 0.78 |
| Parallel consistency | 74.57 ± 0.92 | 74.55 ± 0.93 | 74.55 ± 0.93 |
| Paired difference | +2.78 ± 0.40 | +2.84 ± 0.39 | +2.84 ± 0.39 |

Values are mean ± sample SD over matched seeds 42, 13, 100, 7, and 21. Paired differences were calculated within each seed. Reference: English-only control; candidate: Parallel consistency.

The candidate had higher accuracy in 5 of 5 seeds (candidate − reference): seed 42 +2.61 pp, seed 13 +2.48 pp, seed 100 +2.50 pp, seed 7 +3.43 pp, seed 21 +2.89 pp.

## Per-seed paired results

| Seed | Reference Acc. | Candidate Acc. | Δ Acc. (95% CI) | Reference Macro-F1 | Candidate Macro-F1 | Δ Macro-F1 (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 71.90 | 74.51 | +2.61 [+1.82, +3.43] | 71.83 | 74.50 | +2.67 [+1.86, +3.48] |
| 13 | 70.62 | 73.09 | +2.48 [+1.66, +3.31] | 70.45 | 73.04 | +2.60 [+1.76, +3.45] |
| 100 | 72.61 | 75.11 | +2.50 [+1.66, +3.33] | 72.56 | 75.09 | +2.53 [+1.70, +3.37] |
| 7 | 72.10 | 75.53 | +3.43 [+2.67, +4.23] | 72.02 | 75.51 | +3.50 [+2.74, +4.30] |
| 21 | 71.72 | 74.61 | +2.89 [+2.02, +3.77] | 71.66 | 74.58 | +2.92 [+2.04, +3.81] |

### Paired tests within each seed

| Seed | Reference-only correct | Candidate-only correct | McNemar p (Holm) | Macro-F1 randomization p (Holm) |
|---:|---:|---:|---:|---:|
| 42 | 148 | 279 | 6.88535e-10 | 0.000249988 |
| 13 | 169 | 293 | 8.60708e-09 | 0.000249988 |
| 100 | 159 | 284 | 6.06327e-09 | 0.000249988 |
| 7 | 112 | 284 | 1.22274e-17 | 0.000249988 |
| 21 | 181 | 326 | 4.82708e-10 | 0.000249988 |

## Inference scope

The gold-stratified item-clustered analysis resamples each Arabic test item once within its gold class and reuses that sampled item across all 5 seed pairs. It therefore conditions on the fixed balanced class mix and preserves dependence created by evaluating every seed on the same 5,010 examples; the 25,050 seed-item predictions are not treated as independent.

- Conditional mean accuracy difference (candidate − reference): +2.78 pp; 95% item-clustered CI [+2.30, +3.29]; paired-randomization Holm-adjusted p=9.9995e-05.
- Conditional mean Macro-F1 difference (candidate − reference): +2.84 pp; 95% item-clustered CI [+2.35, +3.35]; paired-randomization Holm-adjusted p=9.9995e-05.

These item-level results are conditional on the 5 trained seed pairs. Across training seeds, 5 of 5 nonzero accuracy differences were positive; the two-sided exact sign-test p-value is 0.0625 (the smallest value attainable with n=5 is 0.0625). The seed-level paired t analysis gives t=15.54, p=0.0001, 95% CI [+2.29, +3.28] pp; it assumes approximately normal seed-level differences.

This is a post-hoc analysis and its intervals and p-values do not adjust for the earlier family of method and threshold experiments. Seed 42 was the initial development result; the other seeds are fixed-configuration replications (seeds 7 and 21 were declared before their results were seen). This distinction limits confirmatory claims but does not change the reported fixed-model paired effects.

## Report-ready wording

Across 5 matched training seeds (42, 13, 100, 7, and 21), English-only control achieved 71.79 ± 0.74% accuracy and 71.70 ± 0.78% Macro-F1, and Parallel consistency achieved 74.57 ± 0.92% accuracy and 74.55 ± 0.93% Macro-F1. Computing differences within each matched seed yielded an average difference of +2.78 ± 0.40 percentage points in accuracy and +2.84 ± 0.39 points in Macro-F1. Arabic labels were not used for training or checkpoint selection; checkpoints were selected using labeled English validation data.

## Analysis settings

- Stratified paired-bootstrap resamples: 10,000
- Paired-randomization samples: 20,000
- Analysis RNG seed: 2026
- Accuracy test per seed: exact McNemar, Holm-adjusted across 5 seeds
- Macro-F1 test per seed: paired randomization, Holm-adjusted across 5 seeds
- Confidence intervals: percentile paired bootstrap stratified by gold class
