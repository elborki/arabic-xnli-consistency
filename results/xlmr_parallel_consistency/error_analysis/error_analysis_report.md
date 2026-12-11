# Arabic XNLI Error Analysis: Baseline vs Parallel Consistency

This is a post-hoc analysis of the frozen Arabic test predictions. No test labels were used for training or checkpoint selection.

## Overall comparison

| Metric | Baseline | Parallel consistency | Change |
|---|---:|---:|---:|
| Accuracy | 0.7218 | 0.7451 | +0.0234 |
| Macro-F1 | 0.7211 | 0.7450 | +0.0239 |

## Per-class comparison

| Class | Baseline P | Parallel P | ΔP | Baseline R | Parallel R | ΔR | Baseline F1 | Parallel F1 | ΔF1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| entailment | 0.8150 | 0.8203 | +0.0054 | 0.6198 | 0.6671 | +0.0473 | 0.7041 | 0.7358 | +0.0317 |
| neutral | 0.6583 | 0.6835 | +0.0252 | 0.7719 | 0.7760 | +0.0042 | 0.7106 | 0.7269 | +0.0163 |
| contradiction | 0.7250 | 0.7534 | +0.0284 | 0.7737 | 0.7922 | +0.0186 | 0.7486 | 0.7723 | +0.0238 |

## Paired outcomes

- Both correct: 3476
- Both wrong: 1137
- Corrected by parallel consistency: 257
- Regressed from the baseline: 140
- Net additional correct predictions: +117

The accompanying CSV files contain every corrected and regressed example for qualitative inspection.

## Interpretation boundary

The analysis describes one trained seed on a previously examined test set. It supports error characterization, not further hyperparameter selection.
