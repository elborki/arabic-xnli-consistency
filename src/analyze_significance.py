import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


BASELINE_PREDICTIONS = Path(
    "results/xlmr_zero_shot_baseline/arabic_test_predictions.csv"
)
ADAPTED_PREDICTIONS = Path(
    "results/xlmr_pseudo_adaptation_ce_t090/arabic_test_predictions.csv"
)
OUTPUT_JSON = Path(
    "results/statistical_significance_baseline_vs_ce_t090.json"
)
OUTPUT_TEXT = Path(
    "results/statistical_significance_baseline_vs_ce_t090.txt"
)

LABEL_IDS = [0, 1, 2]
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 2026
CONFIDENCE_LEVEL = 0.95


def read_predictions(path):
    if not path.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    required = {
        "premise",
        "hypothesis",
        "gold_id",
        "predicted_id",
    }
    if not rows:
        raise RuntimeError(f"Prediction file is empty: {path}")
    missing = sorted(required.difference(rows[0]))
    if missing:
        raise RuntimeError(f"Missing columns in {path}: {missing}")
    return rows


def validate_alignment(baseline_rows, adapted_rows):
    if len(baseline_rows) != len(adapted_rows):
        raise RuntimeError(
            "Prediction files have different row counts: "
            f"{len(baseline_rows)} vs {len(adapted_rows)}"
        )

    for index, (baseline, adapted) in enumerate(
        zip(baseline_rows, adapted_rows)
    ):
        for column in ["premise", "hypothesis", "gold_id"]:
            if baseline[column] != adapted[column]:
                raise RuntimeError(
                    f"Files are not aligned at row {index + 2}, column {column}."
                )


def macro_f1(gold, predicted):
    class_scores = []
    for label_id in LABEL_IDS:
        true_positive = np.sum((gold == label_id) & (predicted == label_id))
        false_positive = np.sum((gold != label_id) & (predicted == label_id))
        false_negative = np.sum((gold == label_id) & (predicted != label_id))
        denominator = 2 * true_positive + false_positive + false_negative
        score = 0.0 if denominator == 0 else 2 * true_positive / denominator
        class_scores.append(score)
    return float(np.mean(class_scores))


def percentile_interval(values, confidence_level):
    tail = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(values, [tail, 1.0 - tail])
    return float(lower), float(upper)


def paired_bootstrap(gold, baseline_predictions, adapted_predictions):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample_count = len(gold)
    accuracy_differences = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    macro_f1_differences = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)

    baseline_correct = baseline_predictions == gold
    adapted_correct = adapted_predictions == gold
    for iteration in range(BOOTSTRAP_SAMPLES):
        indices = rng.integers(0, sample_count, size=sample_count)
        accuracy_differences[iteration] = (
            adapted_correct[indices].mean() - baseline_correct[indices].mean()
        )
        sampled_gold = gold[indices]
        macro_f1_differences[iteration] = macro_f1(
            sampled_gold, adapted_predictions[indices]
        ) - macro_f1(sampled_gold, baseline_predictions[indices])

    return accuracy_differences, macro_f1_differences


def bootstrap_summary(values):
    lower, upper = percentile_interval(values, CONFIDENCE_LEVEL)
    # Add-one correction avoids returning a misleading exact zero.
    probability_nonpositive = (
        np.count_nonzero(values <= 0.0) + 1
    ) / (len(values) + 1)
    probability_nonnegative = (
        np.count_nonzero(values >= 0.0) + 1
    ) / (len(values) + 1)
    two_sided_tail_probability = min(
        1.0,
        2.0 * min(probability_nonpositive, probability_nonnegative),
    )
    return {
        "mean_difference": float(values.mean()),
        "median_difference": float(np.median(values)),
        "confidence_level": CONFIDENCE_LEVEL,
        "ci_lower": lower,
        "ci_upper": upper,
        "bootstrap_two_sided_tail_probability": float(
            two_sided_tail_probability
        ),
    }


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def main():
    print("=== Paired significance analysis: Baseline vs CE threshold 0.90 ===")
    baseline_rows = read_predictions(BASELINE_PREDICTIONS)
    adapted_rows = read_predictions(ADAPTED_PREDICTIONS)
    validate_alignment(baseline_rows, adapted_rows)
    print(f"Aligned test examples: {len(baseline_rows)}")

    gold = np.asarray([int(row["gold_id"]) for row in baseline_rows])
    baseline_predictions = np.asarray(
        [int(row["predicted_id"]) for row in baseline_rows]
    )
    adapted_predictions = np.asarray(
        [int(row["predicted_id"]) for row in adapted_rows]
    )

    valid_labels = set(LABEL_IDS)
    for name, values in [
        ("gold", gold),
        ("baseline predictions", baseline_predictions),
        ("adapted predictions", adapted_predictions),
    ]:
        unexpected = sorted(set(values.tolist()).difference(valid_labels))
        if unexpected:
            raise RuntimeError(f"Unexpected label IDs in {name}: {unexpected}")

    baseline_correct = baseline_predictions == gold
    adapted_correct = adapted_predictions == gold
    both_correct = int(np.sum(baseline_correct & adapted_correct))
    both_wrong = int(np.sum(~baseline_correct & ~adapted_correct))
    baseline_only_correct = int(np.sum(baseline_correct & ~adapted_correct))
    adapted_only_correct = int(np.sum(~baseline_correct & adapted_correct))
    discordant = baseline_only_correct + adapted_only_correct

    if discordant == 0:
        mcnemar_p_value = 1.0
    else:
        mcnemar_p_value = float(
            binomtest(
                min(baseline_only_correct, adapted_only_correct),
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )

    baseline_accuracy = float(baseline_correct.mean())
    adapted_accuracy = float(adapted_correct.mean())
    baseline_macro_f1 = macro_f1(gold, baseline_predictions)
    adapted_macro_f1 = macro_f1(gold, adapted_predictions)

    print(f"Running {BOOTSTRAP_SAMPLES:,} paired bootstrap resamples...")
    accuracy_bootstrap, macro_f1_bootstrap = paired_bootstrap(
        gold, baseline_predictions, adapted_predictions
    )
    accuracy_summary = bootstrap_summary(accuracy_bootstrap)
    macro_f1_summary = bootstrap_summary(macro_f1_bootstrap)

    observed_accuracy_difference = adapted_accuracy - baseline_accuracy
    observed_macro_f1_difference = adapted_macro_f1 - baseline_macro_f1
    statistically_significant = mcnemar_p_value < 0.05

    results = {
        "comparison": "XLM-R baseline vs CE pseudo-label adaptation at threshold 0.90",
        "paired_examples": len(gold),
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "baseline": {
            "accuracy": baseline_accuracy,
            "macro_f1": baseline_macro_f1,
        },
        "adapted": {
            "accuracy": adapted_accuracy,
            "macro_f1": adapted_macro_f1,
        },
        "observed_difference": {
            "accuracy": observed_accuracy_difference,
            "macro_f1": observed_macro_f1_difference,
        },
        "paired_bootstrap": {
            "accuracy_difference": accuracy_summary,
            "macro_f1_difference": macro_f1_summary,
        },
        "mcnemar_exact": {
            "both_correct": both_correct,
            "both_wrong": both_wrong,
            "baseline_only_correct": baseline_only_correct,
            "adapted_only_correct": adapted_only_correct,
            "discordant_pairs": discordant,
            "p_value": mcnemar_p_value,
            "significant_at_0.05": statistically_significant,
        },
    }
    save_json(results, OUTPUT_JSON)

    accuracy_ci = accuracy_summary["ci_lower"], accuracy_summary["ci_upper"]
    macro_f1_ci = macro_f1_summary["ci_lower"], macro_f1_summary["ci_upper"]
    conclusion = (
        "The paired accuracy difference is statistically significant at "
        "alpha=0.05."
        if statistically_significant
        else "The paired accuracy difference is not statistically significant "
        "at alpha=0.05."
    )
    report_lines = [
        "Paired significance analysis: Baseline vs CE threshold 0.90",
        f"Examples: {len(gold)}",
        f"Baseline accuracy: {baseline_accuracy:.6f}",
        f"Adapted accuracy: {adapted_accuracy:.6f}",
        f"Accuracy difference: {observed_accuracy_difference:+.6f}",
        (
            f"Accuracy difference {CONFIDENCE_LEVEL:.0%} paired-bootstrap CI: "
            f"[{accuracy_ci[0]:+.6f}, {accuracy_ci[1]:+.6f}]"
        ),
        f"Baseline Macro-F1: {baseline_macro_f1:.6f}",
        f"Adapted Macro-F1: {adapted_macro_f1:.6f}",
        f"Macro-F1 difference: {observed_macro_f1_difference:+.6f}",
        (
            f"Macro-F1 difference {CONFIDENCE_LEVEL:.0%} paired-bootstrap CI: "
            f"[{macro_f1_ci[0]:+.6f}, {macro_f1_ci[1]:+.6f}]"
        ),
        f"Both correct: {both_correct}",
        f"Both wrong: {both_wrong}",
        f"Baseline only correct: {baseline_only_correct}",
        f"Adapted only correct: {adapted_only_correct}",
        f"McNemar exact p-value: {mcnemar_p_value:.8f}",
        conclusion,
    ]
    OUTPUT_TEXT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_TEXT, "w", encoding="utf-8") as file:
        file.write("\n".join(report_lines) + "\n")

    print("\n=== Statistical significance result ===")
    for line in report_lines[2:]:
        print(line)
    print(f"Saved JSON: {OUTPUT_JSON}")
    print(f"Saved text report: {OUTPUT_TEXT}")


if __name__ == "__main__":
    main()
