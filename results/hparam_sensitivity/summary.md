# Hyperparameter sensitivity (matched protocol)

Selection uses English validation accuracy only; target test shown for reference.

## sw, seed 13

| Method | lambda | lr | English dev | Target test |
|---|---:|---:|---:|---:|
| consistency | 1 | 5e-6 | 83.86 | 68.22 |
| ar_ce | 1 | 5e-6 | 83.78 | 67.84 |
| consistency | 0.5 | 5e-6 | 83.73 | 67.58 |
| consistency | 2 | 5e-6 | 83.73 | 67.94 |
| consistency | 4 | 5e-6 | 83.90 | 68.14 |
| consistency | 1 | 1e-5 | 83.90 | 68.26 |
| ar_ce | 1 | 1e-5 | 83.21 | 68.22 |

Selected by English dev for consistency: lambda 4, lr 5e-6 -> target test 68.14

Selected by English dev for ar_ce: lambda 1, lr 5e-6 -> target test 67.84

## sw, seed 100

| Method | lambda | lr | English dev | Target test |
|---|---:|---:|---:|---:|
| consistency | 1 | 5e-6 | 83.78 | 69.12 |
| ar_ce | 1 | 5e-6 | 84.18 | 68.18 |
| consistency | 0.5 | 5e-6 | 83.69 | 68.86 |
| consistency | 2 | 5e-6 | 83.86 | 68.92 |
| consistency | 4 | 5e-6 | 83.86 | 69.08 |
| consistency | 1 | 1e-5 | 83.45 | 69.44 |
| ar_ce | 1 | 1e-5 | 83.57 | 68.76 |

Selected by English dev for consistency: lambda 2, lr 5e-6 -> target test 68.92

Selected by English dev for ar_ce: lambda 1, lr 5e-6 -> target test 68.18

