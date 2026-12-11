# Multi-seed Arabic XNLI final analysis

## Main result

| Method | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|
| Strict zero-shot baseline | 71.79 ± 0.65 | 71.70 ± 0.67 | 71.70 ± 0.67 |
| Parallel consistency | 74.57 ± 0.92 | 74.55 ± 0.93 | 74.55 ± 0.93 |
| Paired difference | +2.78 ± 0.41 | +2.84 ± 0.42 | +2.84 ± 0.42 |

Values are mean ± sample SD over matched seeds 42, 13, 100, 7, and 21. Paired differences were calculated within each seed. Reference: Strict zero-shot baseline; candidate: Parallel consistency.

The candidate had higher accuracy in 5 of 5 seeds (candidate − reference): seed 42 +2.34 pp, seed 13 +2.44 pp, seed 100 +3.01 pp, seed 7 +3.33 pp, seed 21 +2.77 pp.

## Per-seed paired results

| Seed | Reference Acc. | Candidate Acc. | Δ Acc. (95% CI) | Reference Macro-F1 | Candidate Macro-F1 | Δ Macro-F1 (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 72.18 | 74.51 | +2.34 [+1.58, +3.11] | 72.11 | 74.50 | +2.39 [+1.62, +3.18] |
| 13 | 70.66 | 73.09 | +2.44 [+1.64, +3.23] | 70.53 | 73.04 | +2.51 [+1.69, +3.33] |
| 100 | 72.10 | 75.11 | +3.01 [+2.18, +3.83] | 71.99 | 75.09 | +3.10 [+2.25, +3.93] |
| 7 | 72.20 | 75.53 | +3.33 [+2.55, +4.15] | 72.10 | 75.51 | +3.41 [+2.63, +4.24] |
| 21 | 71.84 | 74.61 | +2.77 [+1.94, +3.61] | 71.79 | 74.58 | +2.79 [+1.94, +3.64] |

### Paired tests within each seed

| Seed | Reference-only correct | Candidate-only correct | McNemar p (Holm) | Macro-F1 randomization p (Holm) |
|---:|---:|---:|---:|---:|
| 42 | 140 | 257 | 9.07146e-09 | 0.000249988 |
| 13 | 163 | 285 | 9.07146e-09 | 0.000249988 |
| 100 | 149 | 300 | 3.5681e-12 | 0.000249988 |
| 7 | 134 | 301 | 3.82889e-15 | 0.000249988 |
| 21 | 172 | 311 | 7.73948e-10 | 0.000249988 |

## Inference scope

The gold-stratified item-clustered analysis resamples each Arabic test item once within its gold class and reuses that sampled item across all 5 seed pairs. It therefore conditions on the fixed balanced class mix and preserves dependence created by evaluating every seed on the same 5,010 examples; the 25,050 seed-item predictions are not treated as independent.

- Conditional mean accuracy difference (candidate − reference): +2.78 pp; 95% item-clustered CI [+2.29, +3.28]; paired-randomization Holm-adjusted p=9.9995e-05.
- Conditional mean Macro-F1 difference (candidate − reference): +2.84 pp; 95% item-clustered CI [+2.35, +3.35]; paired-randomization Holm-adjusted p=9.9995e-05.

These item-level results are conditional on the 5 trained seed pairs. Across training seeds, 5 of 5 nonzero accuracy differences were positive; the two-sided exact sign-test p-value is 0.0625 (the smallest value attainable with n=5 is 0.0625). The seed-level paired t analysis gives t=15.09, p=0.000112, 95% CI [+2.27, +3.29] pp; it assumes approximately normal seed-level differences.

This is a post-hoc analysis and its intervals and p-values do not adjust for the earlier family of method and threshold experiments. Seed 42 was the initial development result; the other seeds are fixed-configuration replications (seeds 7 and 21 were declared before their results were seen). This distinction limits confirmatory claims but does not change the reported fixed-model paired effects.

## Report-ready wording

Across 5 matched training seeds (42, 13, 100, 7, and 21), Strict zero-shot baseline achieved 71.79 ± 0.65% accuracy and 71.70 ± 0.67% Macro-F1, and Parallel consistency achieved 74.57 ± 0.92% accuracy and 74.55 ± 0.93% Macro-F1. Computing differences within each matched seed yielded an average difference of +2.78 ± 0.41 percentage points in accuracy and +2.84 ± 0.42 points in Macro-F1. Arabic labels were not used for training or checkpoint selection; checkpoints were selected using labeled English validation data.

## Analysis settings

- Stratified paired-bootstrap resamples: 10,000
- Paired-randomization samples: 20,000
- Analysis RNG seed: 2026
- Accuracy test per seed: exact McNemar, Holm-adjusted across 5 seeds
- Macro-F1 test per seed: paired randomization, Holm-adjusted across 5 seeds
- Confidence intervals: percentile paired bootstrap stratified by gold class
