# Matched-budget study across XNLI languages

Accuracy (%) on each language's XNLI test; mean +/- SD over completed seeds; differences are paired within seed (method - consistency).

## ar

| Method | Seeds | Accuracy | Per seed | Minus consistency | paired t p |
|---|---:|---:|---|---:|---:|
| Zero-shot baseline | 3 | 71.64 +/- 0.85 | 72.18 / 70.66 / 72.10 | -2.59 +/- 0.37 | 0.007 |
| English-only control | 3 | 71.71 +/- 1.01 | 71.90 / 70.62 / 72.61 | -2.53 +/- 0.08 | 0.000 |
| Consistency (CE+KL) | 3 | 74.24 +/- 1.04 | 74.51 / 73.09 / 75.11 |  |  |
| Translate-train (target CE) | 3 | 74.17 +/- 0.64 | 74.47 / 73.43 / 74.59 | -0.07 +/- 0.43 | 0.796 |
| Bilingual CE | 3 | 73.97 +/- 0.58 | 74.29 / 73.29 / 74.31 | -0.27 +/- 0.50 | 0.445 |
| Consistency, shuffled partner | 3 | 73.57 +/- 1.49 | 74.51 / 71.86 / 74.35 | -0.67 +/- 0.62 | 0.206 |

## sw

| Method | Seeds | Accuracy | Per seed | Minus consistency | paired t p |
|---|---:|---:|---|---:|---:|
| Zero-shot baseline | 3 | 64.15 +/- 0.74 | 64.91 / 64.09 / 63.43 | -4.55 +/- 1.00 | 0.016 |
| English-only control | 3 | 64.20 +/- 0.38 | 64.63 / 64.03 / 63.93 | -4.50 +/- 0.60 | 0.006 |
| Consistency (CE+KL) | 3 | 68.70 +/- 0.45 | 68.74 / 68.22 / 69.12 |  |  |
| Translate-train (target CE) | 3 | 68.31 +/- 0.54 | 68.90 / 67.84 / 68.18 | -0.39 +/- 0.55 | 0.348 |
| Bilingual CE | 3 | 67.69 +/- 0.90 | 67.88 / 66.71 / 68.48 | -1.00 +/- 0.46 | 0.063 |
| Consistency, shuffled partner | 3 | 68.13 +/- 0.64 | 68.66 / 67.43 / 68.30 | -0.57 +/- 0.42 | 0.145 |

## hi

| Method | Seeds | Accuracy | Per seed | Minus consistency | paired t p |
|---|---:|---:|---|---:|---:|
| Zero-shot baseline | 3 | 69.36 +/- 0.27 | 69.66 / 69.12 / 69.30 | -2.46 +/- 0.28 | 0.004 |
| English-only control | 3 | 69.57 +/- 0.82 | 69.28 / 68.94 / 70.50 | -2.25 +/- 0.64 | 0.026 |
| Consistency (CE+KL) | 3 | 71.82 +/- 0.44 | 72.10 / 71.32 / 72.06 |  |  |
| Translate-train (target CE) | 3 | 71.79 +/- 0.93 | 72.67 / 71.88 / 70.82 | -0.03 +/- 1.04 | 0.961 |
| Bilingual CE | 3 | 71.82 +/- 0.53 | 72.32 / 71.26 / 71.90 | +0.00 +/- 0.20 | 1.000 |
| Consistency, shuffled partner | 3 | 71.98 +/- 0.30 | 72.00 / 71.68 / 72.28 | +0.16 +/- 0.24 | 0.361 |

## zh

| Method | Seeds | Accuracy | Per seed | Minus consistency | paired t p |
|---|---:|---:|---|---:|---:|
| Zero-shot baseline | 3 | 73.65 +/- 0.08 | 73.73 / 73.57 / 73.65 | -2.02 +/- 0.52 | 0.021 |
| English-only control | 3 | 73.51 +/- 0.57 | 73.47 / 72.95 / 74.09 | -2.16 +/- 0.72 | 0.035 |
| Consistency (CE+KL) | 3 | 75.67 +/- 0.60 | 76.33 / 75.17 / 75.51 |  |  |
| Translate-train (target CE) | 3 | 76.56 +/- 0.45 | 77.05 / 76.49 / 76.15 | +0.89 +/- 0.37 | 0.053 |
| Bilingual CE | 3 | 75.82 +/- 0.52 | 76.33 / 75.29 / 75.85 | +0.15 +/- 0.17 | 0.263 |
| Consistency, shuffled partner | 3 | 75.23 +/- 0.58 | 75.31 / 74.61 / 75.77 | -0.44 +/- 0.65 | 0.361 |

## de

| Method | Seeds | Accuracy | Per seed | Minus consistency | paired t p |
|---|---:|---:|---|---:|---:|
| Zero-shot baseline | 3 | 75.67 +/- 0.61 | 76.33 / 75.13 / 75.55 | -2.58 +/- 0.57 | 0.016 |
| English-only control | 3 | 75.78 +/- 0.74 | 75.77 / 75.05 / 76.53 | -2.47 +/- 0.22 | 0.003 |
| Consistency (CE+KL) | 3 | 78.25 +/- 0.63 | 78.44 / 77.54 / 78.76 |  |  |
| Translate-train (target CE) | 3 | 78.10 +/- 0.61 | 78.42 / 77.41 / 78.48 | -0.15 +/- 0.13 | 0.190 |
| Bilingual CE | 3 | 77.94 +/- 0.70 | 77.96 / 77.23 / 78.62 | -0.31 +/- 0.17 | 0.086 |
| Consistency, shuffled partner | 3 | 77.35 +/- 0.76 | 77.84 / 76.47 / 77.72 | -0.90 +/- 0.27 | 0.028 |

Arabic rows use the original Arabic runs (consistency = historical script). Other languages use consistency = qbic alpha 1, gate off (identical loss).
