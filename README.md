# Improving Arabic NLI with English–Arabic Parallel Data: Is Cross-Lingual Consistency Just Translate-Train?

**Ali Magdi Elborki** — King Fahd University of Petroleum and Minerals (KFUPM)
ICS 590-02, Special Topics in Deep Learning, Term 261 (Fall 2026)

A matched-budget study of how to use English–Arabic machine-translated training pairs for Arabic natural language inference (XNLI). We compare cross-lingual **consistency training** (cross-entropy on English + KL between the English and Arabic predictions) with plain **translate-train**, under identical data, steps and model selection, and propose **QBiC**, a quality-gated, gold-anchored variant.

![Model and training overview](docs/architecture.png)

## Main results (XLM-R base, Arabic XNLI test, mean of 5 seeds)

| Arm | Arabic accuracy (%) |
|---|---|
| Zero-shot baseline (English training only) | 71.79 |
| English-only control (same extra steps) | 71.79 |
| Consistency (CE + KL) | **74.57** |
| Translate-train (CE on Arabic) | 74.30 |
| Shuffled partner (wrong Arabic sentence) | 73.87 |

- Consistency improves over zero-shot by +2.78 points, but translate-train recovers about 90% of that gain; the difference between them (−0.27) is not significant.
- Pooled over 5 languages (ar, sw, hi, zh, de) the difference is +0.05, inside a ±0.5 equivalence margin.
- Any arm that sees Arabic text lowers calibration error (ECE) from 9.7 to about 3–4.
- Conclusion: the gain comes from seeing target-language text with a label, not from the agreement term.

## Repository layout

```
src/       data preparation, training, evaluation, statistics and label audit scripts
results/   run summaries and statistics (.json / .md) behind every number in the report
docs/      architecture figure
```

Model checkpoints and datasets are not included (about 1 GB per model). Data is downloaded from the Hugging Face Hub (`facebook/xnli`, `nyu-mll/multi_nli`).

## Environment

Python 3.11, PyTorch 2.x with CUDA, Hugging Face `transformers` and `datasets`, scikit-learn, SciPy. Experiments ran on one NVIDIA RTX 4070 Laptop GPU (8 GB).

```bash
pip install -r requirements.txt
```

## Pipeline

| Step | Script(s) |
|---|---|
| Data and aligned EN–AR pairs | `prepare_xnli.py`, `prepare_parallel_xnli.py`, `prepare_multilingual_xnli.py` |
| Stage 1: zero-shot baselines | `train_xlmr_zero_shot.py`, `train_mbert_zero_shot.py` |
| Stage 2: matched arms | `train_parallel_consistency.py`, `train_parallel_arm.py`, `run_parallel_arm_multiseed.py` |
| English-only control | `train_parallel_english_control.py` |
| Replications | `run_multilingual_matched.py`, `train_parallel_arm_datasize.py`, `run_hparam_sensitivity.py`, `run_second_wave.py` |
| MLP / CNN / BiLSTM heads | `train_model_families.py` |
| LaBSE quality scores (QBiC gate) | `score_translation_quality_labse.py` |
| Statistics (bootstrap, randomization, ECE) | `analyze_*.py` |
| Label-preservation audit | `label_audit.py` |

Stage-2 runs are configured with environment variables, for example:

```bash
# consistency arm: CE on English + KL(stop-grad English || Arabic)
EXPERIMENT_SEED=13 python src/train_parallel_consistency.py
# translate-train control (CE on Arabic only)
PARALLEL_ARM=ar_ce EXPERIMENT_SEED=13 python src/train_parallel_arm.py
# QBiC with the LaBSE gate
PARALLEL_ARM=qbic QBIC_ALPHA=0.5 QBIC_GATE=scores python src/train_parallel_arm.py
```

Other arms of `train_parallel_arm.py`: `bi_ce`, `kl_only`, `sym_kl`, `shuffled_kl`, `frozen_kl` (descriptions at the top of the script).

Early experiments that were superseded (pseudo-labels, R-Drop, source replay) are kept for completeness: `generate_calibrated_pseudolabels.py`, `select_balanced_pseudolabels.py`, `train_pseudo_adaptation_*.py`, `train_source_replay_confweighted.py`, `run_ce_threshold_085.py`.

## Reference model

XLM-R: Conneau et al., *Unsupervised Cross-lingual Representation Learning at Scale*, ACL 2020.
