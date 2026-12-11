# Second wave: second encoder and data-size curve

Updated 2026-11-22T15:18:13.203512+00:00. Arabic XNLI test accuracy (%); mean +/- SD over completed seeds; difference = method minus consistency, paired within seed.

## Second encoder: mBERT (Arabic)

| Method | Seeds | Accuracy | Per seed (42 / 13 / 100) | Minus consistency |
|---|---:|---:|---|---:|
| Zero-shot baseline | 3 | 65.14 +/- 0.43 | 65.27 / 64.65 / 65.49 | -3.19 (0/3 seeds up) |
| Consistency (CE+KL) | 3 | 68.33 +/- 1.27 | 69.28 / 66.89 / 68.82 |  |
| Translate-train (Arabic CE) | 3 | 69.04 +/- 0.57 | 69.54 / 68.42 / 69.14 | +0.71 (3/3 seeds up) |
| Bilingual CE | 3 | 68.14 +/- 1.51 | 69.64 / 66.63 / 68.14 | -0.19 (1/3 seeds up) |
| Shuffled partner | 3 | 68.01 +/- 0.65 | 68.76 / 67.70 / 67.56 | -0.32 (1/3 seeds up) |

## Data-size curve: XLM-R, Arabic, 6,606 steps at every size

| Pairs | Method | Seeds | Accuracy | Per seed (42 / 13 / 100) | Minus consistency |
|---:|---|---:|---:|---|---:|
| 13,212 | Consistency (CE+KL) | 3 | 73.23 +/- 0.66 | 73.91 / 72.59 / 73.17 |  |
| 13,212 | Translate-train (Arabic CE) | 3 | 73.20 +/- 0.63 | 73.47 / 72.48 / 73.65 | -0.03 (1/3 seeds up) |
| 26,424 | Consistency (CE+KL) | 3 | 73.77 +/- 0.72 | 73.97 / 72.97 / 74.37 |  |
| 26,424 | Translate-train (Arabic CE) | 3 | 73.85 +/- 0.76 | 74.27 / 72.97 / 74.31 | +0.08 (1/3 seeds up) |
| 52,848 | Consistency (CE+KL) | 3 | 73.79 +/- 0.89 | 73.87 / 72.85 / 74.63 |  |
| 52,848 | Translate-train (Arabic CE) | 3 | 73.79 +/- 0.71 | 74.27 / 72.97 / 74.11 | +0.00 (2/3 seeds up) |
| 105,696 | Consistency (CE+KL) | 2 | 74.10 +/- 1.43 | - / 73.09 / 75.11 |  |
| 105,696 | Translate-train (Arabic CE) | 3 | 74.17 +/- 0.64 | 74.47 / 73.43 / 74.59 | -0.09 (1/2 seeds up) |

## Baseline (teacher) on the 105,696 training pairs

| Model | English acc | Arabic acc | EN-AR agreement | EN mean max prob | EN wrong |
|---|---:|---:|---:|---:|---:|
| mbert_baseline_seed100 | 85.85 | 63.76 | 67.43 | 0.874 | 14.15 |
| mbert_baseline_seed13 | 89.31 | 64.07 | 66.93 | 0.895 | 10.69 |
| mbert_baseline | 89.47 | 63.77 | 66.71 | 0.897 | 10.53 |
| xlmr_baseline_seed100 | 89.46 | 72.53 | 76.17 | 0.905 | 10.54 |
| xlmr_baseline_seed13 | 86.96 | 71.82 | 75.74 | 0.885 | 13.04 |
| xlmr_baseline | 89.42 | 72.72 | 76.47 | 0.904 | 10.58 |

Consistency = qbic alpha 1, gate off (identical loss). The 105,696-pair rows are the existing main Arabic runs (consistency = historical script).
Free disk: 44.3 GB
