# Multi-seed Arabic XNLI final analysis

## Main result

| Method | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|
| Parallel consistency | 74.57 ± 0.92 | 74.55 ± 0.93 | 74.55 ± 0.93 |
| Arm sym_kl | 74.80 ± 0.60 | 74.80 ± 0.61 | 74.80 ± 0.61 |
| Paired difference | +0.23 ± 0.62 | +0.25 ± 0.64 | +0.25 ± 0.64 |

Values are mean ± sample SD over matched seeds 42, 13, 100, 7, and 21. Paired differences were calculated within each seed. Reference: Parallel consistency; candidate: Arm sym_kl.

The candidate had higher accuracy in 3 of 5 seeds (candidate − reference): seed 42 +0.52 pp, seed 13 +0.78 pp, seed 100 -0.56 pp, seed 7 -0.30 pp, seed 21 +0.72 pp.

## Per-seed paired results

| Seed | Reference Acc. | Candidate Acc. | Δ Acc. (95% CI) | Reference Macro-F1 | Candidate Macro-F1 | Δ Macro-F1 (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 74.51 | 75.03 | +0.52 [+0.00, +1.04] | 74.50 | 75.05 | +0.55 [+0.02, +1.07] |
| 13 | 73.09 | 73.87 | +0.78 [+0.28, +1.30] | 73.04 | 73.86 | +0.82 [+0.31, +1.33] |
| 100 | 75.11 | 74.55 | -0.56 [-1.10, +0.00] | 75.09 | 74.52 | -0.58 [-1.13, -0.02] |
| 7 | 75.53 | 75.23 | -0.30 [-0.76, +0.16] | 75.51 | 75.23 | -0.28 [-0.74, +0.18] |
| 21 | 74.61 | 75.33 | +0.72 [+0.10, +1.32] | 74.58 | 75.34 | +0.76 [+0.13, +1.37] |

### Paired tests within each seed

| Seed | Reference-only correct | Candidate-only correct | McNemar p (Holm) | Macro-F1 randomization p (Holm) |
|---:|---:|---:|---:|---:|
| 42 | 79 | 105 | 0.153194 | 0.109345 |
| 13 | 67 | 106 | 0.0186886 | 0.0109995 |
| 100 | 110 | 82 | 0.153194 | 0.109345 |
| 7 | 77 | 62 | 0.234932 | 0.233038 |
| 21 | 106 | 142 | 0.104201 | 0.0831958 |

## Inference scope

The gold-stratified item-clustered analysis resamples each Arabic test item once within its gold class and reuses that sampled item across all 5 seed pairs. It therefore conditions on the fixed balanced class mix and preserves dependence created by evaluating every seed on the same 5,010 examples; the 25,050 seed-item predictions are not treated as independent.

- Conditional mean accuracy difference (candidate − reference): +0.23 pp; 95% item-clustered CI [-0.05, +0.51]; paired-randomization Holm-adjusted p=0.166192.
- Conditional mean Macro-F1 difference (candidate − reference): +0.25 pp; 95% item-clustered CI [-0.03, +0.54]; paired-randomization Holm-adjusted p=0.166192.

These item-level results are conditional on the 5 trained seed pairs. Across training seeds, 3 of 5 nonzero accuracy differences were positive; the two-sided exact sign-test p-value is 1.0000 (the smallest value attainable with n=5 is 0.0625). The seed-level paired t analysis gives t=0.84, p=0.449, 95% CI [-0.54, +1.00] pp; it assumes approximately normal seed-level differences.

This is a post-hoc analysis and its intervals and p-values do not adjust for the earlier family of method and threshold experiments. Seed 42 was the initial development result; the other seeds are fixed-configuration replications (seeds 7 and 21 were declared before their results were seen). This distinction limits confirmatory claims but does not change the reported fixed-model paired effects.

## Report-ready wording

Across 5 matched training seeds (42, 13, 100, 7, and 21), Parallel consistency achieved 74.57 ± 0.92% accuracy and 74.55 ± 0.93% Macro-F1, and Arm sym_kl achieved 74.80 ± 0.60% accuracy and 74.80 ± 0.61% Macro-F1. Computing differences within each matched seed yielded an average difference of +0.23 ± 0.62 percentage points in accuracy and +0.25 ± 0.64 points in Macro-F1. Arabic labels were not used for training or checkpoint selection; checkpoints were selected using labeled English validation data.

## Analysis settings

- Stratified paired-bootstrap resamples: 10,000
- Paired-randomization samples: 20,000
- Analysis RNG seed: 2026
- Accuracy test per seed: exact McNemar, Holm-adjusted across 5 seeds
- Macro-F1 test per seed: paired randomization, Holm-adjusted across 5 seeds
- Confidence intervals: percentile paired bootstrap stratified by gold class
