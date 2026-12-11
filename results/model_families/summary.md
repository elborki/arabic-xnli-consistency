# Model families on a frozen XLM-R base encoder

Selection by English validation accuracy; Arabic test evaluated once. Mean ± SD over seeds.

| Family | Regime | Seeds | Params | English val. acc. | Arabic test acc. | Arabic test macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| mlp | zero_shot | 1 | 1.84M | 63.69 | 53.19 | 51.46 |
| mlp | translate_train | 1 | 1.84M | 56.91 | 54.07 | 53.69 |
| cnn | zero_shot | 1 | 2.36M | 66.71 | 54.09 | 51.72 |
| cnn | translate_train | 1 | 2.36M | 59.84 | 55.51 | 54.02 |
| bilstm | zero_shot | 1 | 2.10M | 69.68 | 58.88 | 58.20 |
| bilstm | translate_train | 1 | 2.10M | 64.86 | 61.02 | 61.02 |

Fine-tuned XLM-R rows come from the main experiments (strict zero-shot baseline and the ar_ce arm), which train every encoder weight instead of a head on frozen features.
