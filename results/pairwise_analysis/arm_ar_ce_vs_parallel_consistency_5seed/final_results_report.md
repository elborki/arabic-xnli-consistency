# Multi-seed Arabic XNLI final analysis

## Main result

| Method | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|
| Parallel consistency | 74.57 ± 0.92 | 74.55 ± 0.93 | 74.55 ± 0.93 |
| Arm ar_ce | 74.30 ± 0.49 | 74.27 ± 0.49 | 74.27 ± 0.49 |
| Paired difference | -0.27 ± 0.48 | -0.28 ± 0.49 | -0.28 ± 0.49 |

Values are mean ± sample SD over matched seeds 42, 13, 100, 7, and 21. Paired differences were calculated within each seed. Reference: Parallel consistency; candidate: Arm ar_ce.

The candidate had higher accuracy in 1 of 5 seeds (candidate − reference): seed 42 -0.04 pp, seed 13 +0.34 pp, seed 100 -0.52 pp, seed 7 -0.94 pp, seed 21 -0.20 pp.

## Per-seed paired results

| Seed | Reference Acc. | Candidate Acc. | Δ Acc. (95% CI) | Reference Macro-F1 | Candidate Macro-F1 | Δ Macro-F1 (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 74.51 | 74.47 | -0.04 [-0.64, +0.56] | 74.50 | 74.45 | -0.05 [-0.65, +0.55] |
| 13 | 73.09 | 73.43 | +0.34 [-0.28, +0.96] | 73.04 | 73.41 | +0.37 [-0.27, +0.99] |
| 100 | 75.11 | 74.59 | -0.52 [-1.16, +0.14] | 75.09 | 74.51 | -0.58 [-1.21, +0.07] |
| 7 | 75.53 | 74.59 | -0.94 [-1.60, -0.28] | 75.51 | 74.59 | -0.92 [-1.57, -0.26] |
| 21 | 74.61 | 74.41 | -0.20 [-0.88, +0.48] | 74.58 | 74.37 | -0.21 [-0.90, +0.48] |

### Paired tests within each seed

| Seed | Reference-only correct | Candidate-only correct | McNemar p (Holm) | Macro-F1 randomization p (Holm) |
|---:|---:|---:|---:|---:|
| 42 | 118 | 116 | 1 | 1 |
| 13 | 116 | 133 | 0.931796 | 0.762262 |
| 100 | 149 | 123 | 0.517622 | 0.309785 |
| 7 | 165 | 118 | 0.0307495 | 0.0354982 |
| 21 | 159 | 149 | 1 | 1 |

## Inference scope

The gold-stratified item-clustered analysis resamples each Arabic test item once within its gold class and reuses that sampled item across all 5 seed pairs. It therefore conditions on the fixed balanced class mix and preserves dependence created by evaluating every seed on the same 5,010 examples; the 25,050 seed-item predictions are not treated as independent.

- Conditional mean accuracy difference (candidate − reference): -0.27 pp; 95% item-clustered CI [-0.55, +0.02]; paired-randomization Holm-adjusted p=0.117394.
- Conditional mean Macro-F1 difference (candidate − reference): -0.28 pp; 95% item-clustered CI [-0.57, +0.01]; paired-randomization Holm-adjusted p=0.117394.

These item-level results are conditional on the 5 trained seed pairs. Across training seeds, 1 of 5 nonzero accuracy differences were positive; the two-sided exact sign-test p-value is 0.3750 (the smallest value attainable with n=5 is 0.0625). The seed-level paired t analysis gives t=-1.25, p=0.278, 95% CI [-0.87, +0.33] pp; it assumes approximately normal seed-level differences.

This is a post-hoc analysis and its intervals and p-values do not adjust for the earlier family of method and threshold experiments. Seed 42 was the initial development result; the other seeds are fixed-configuration replications (seeds 7 and 21 were declared before their results were seen). This distinction limits confirmatory claims but does not change the reported fixed-model paired effects.

## Report-ready wording

Across 5 matched training seeds (42, 13, 100, 7, and 21), Parallel consistency achieved 74.57 ± 0.92% accuracy and 74.55 ± 0.93% Macro-F1, and Arm ar_ce achieved 74.30 ± 0.49% accuracy and 74.27 ± 0.49% Macro-F1. Computing differences within each matched seed yielded an average difference of -0.27 ± 0.48 percentage points in accuracy and -0.28 ± 0.49 points in Macro-F1. Arabic labels were not used for training or checkpoint selection; checkpoints were selected using labeled English validation data.

## Analysis settings

- Stratified paired-bootstrap resamples: 10,000
- Paired-randomization samples: 20,000
- Analysis RNG seed: 2026
- Accuracy test per seed: exact McNemar, Holm-adjusted across 5 seeds
- Macro-F1 test per seed: paired randomization, Holm-adjusted across 5 seeds
- Confidence intervals: percentile paired bootstrap stratified by gold class
