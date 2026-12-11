"""Paired significance tests for the parallel-consistency XNLI experiment.

Compares the final parallel-consistency model with (1) the strict zero-shot
baseline and (2) the strongest previous CE pseudo-label model.  The script
accepts both prediction CSV schemas used by this project and never retrains or
reevaluates a model.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest


PREDICTION_FILES = {
    "baseline": Path("results/xlmr_zero_shot_baseline/arabic_test_predictions.csv"),
    "ce_t090": Path(
        "results/xlmr_pseudo_adaptation_ce_t090/arabic_test_predictions.csv"
    ),
    "parallel_consistency": Path(
        "results/xlmr_parallel_consistency/arabic_test_predictions.csv"
    ),
}
OUTPUT_JSON = Path("results/statistical_significance_parallel_consistency.json")
OUTPUT_TEXT = Path("results/statistical_significance_parallel_consistency.txt")
ZERO_SHOT_DATA_PATH = Path("data/processed/xnli_zero_shot")

LABEL_IDS = (0, 1, 2)
EXPECTED_TEST_EXAMPLES = 5_010
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 2026
CONFIDENCE_LEVEL = 0.95
ALPHA = 0.05

GOLD_COLUMN_CANDIDATES = ("gold_id", "gold_label_id", "label")
PREDICTION_COLUMN_CANDIDATES = (
    "predicted_id",
    "predicted_label_id",
    "prediction",
)


def first_existing_column(fieldnames: list[str], candidates: tuple[str, ...]) -> str:
    for candidate in candidates:
        if candidate in fieldnames:
            return candidate
    raise RuntimeError(
        f"None of the expected columns {list(candidates)} exists. "
        f"Available columns: {fieldnames}"
    )


def read_predictions(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if not rows:
        raise RuntimeError(f"Prediction file is empty: {path}")
    if len(rows) != EXPECTED_TEST_EXAMPLES:
        raise RuntimeError(
            f"Expected {EXPECTED_TEST_EXAMPLES} predictions in {path}, got {len(rows)}."
        )

    gold_column = first_existing_column(fieldnames, GOLD_COLUMN_CANDIDATES)
    prediction_column = first_existing_column(
        fieldnames, PREDICTION_COLUMN_CANDIDATES
    )
    gold = np.asarray([int(row[gold_column]) for row in rows], dtype=np.int64)
    predicted = np.asarray(
        [int(row[prediction_column]) for row in rows], dtype=np.int64
    )

    valid_labels = set(LABEL_IDS)
    for description, values in (("gold labels", gold), ("predictions", predicted)):
        unexpected = sorted(set(values.tolist()).difference(valid_labels))
        if unexpected:
            raise RuntimeError(f"Unexpected {description} in {path}: {unexpected}")

    if "example_index" in fieldnames:
        indices = np.asarray(
            [int(row["example_index"]) for row in rows], dtype=np.int64
        )
        expected = np.arange(len(rows), dtype=np.int64)
        if not np.array_equal(indices, expected):
            raise RuntimeError(f"Non-sequential example_index values in {path}")

    return {
        "path": str(path),
        "row_count": len(rows),
        "gold_column": gold_column,
        "prediction_column": prediction_column,
        "gold": gold,
        "predicted": predicted,
        "premise": (
            [row["premise"] for row in rows] if "premise" in fieldnames else None
        ),
        "hypothesis": (
            [row["hypothesis"] for row in rows]
            if "hypothesis" in fieldnames
            else None
        ),
    }


def validate_alignment(prediction_sets: dict[str, dict[str, Any]]) -> np.ndarray:
    reference_name = next(iter(prediction_sets))
    reference = prediction_sets[reference_name]
    reference_gold = reference["gold"]

    for name, prediction_set in prediction_sets.items():
        if len(prediction_set["gold"]) != len(reference_gold):
            raise RuntimeError(
                f"Prediction row counts differ: {reference_name} has "
                f"{len(reference_gold)}, while {name} has "
                f"{len(prediction_set['gold'])}."
            )
        if not np.array_equal(prediction_set["gold"], reference_gold):
            mismatches = np.flatnonzero(prediction_set["gold"] != reference_gold)
            first = int(mismatches[0])
            raise RuntimeError(
                f"Gold-label order differs between {reference_name} and {name}; "
                f"first mismatch is at zero-based row {first}."
            )
    return reference_gold


def validate_against_canonical_test(
    prediction_sets: dict[str, dict[str, Any]], aligned_gold: np.ndarray
) -> None:
    from datasets import DatasetDict, load_from_disk

    if not ZERO_SHOT_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Canonical zero-shot dataset not found: {ZERO_SHOT_DATA_PATH}"
        )
    dataset = load_from_disk(str(ZERO_SHOT_DATA_PATH))
    if isinstance(dataset, DatasetDict):
        if "test" not in dataset:
            raise RuntimeError("Canonical zero-shot DatasetDict has no test split.")
        test = dataset["test"]
    else:
        raise RuntimeError("Canonical zero-shot data must be a DatasetDict.")
    if len(test) != EXPECTED_TEST_EXAMPLES:
        raise RuntimeError(
            f"Canonical test has {len(test)} examples, expected {EXPECTED_TEST_EXAMPLES}."
        )

    canonical_gold = np.asarray(test["label"], dtype=np.int64)
    if not np.array_equal(aligned_gold, canonical_gold):
        raise RuntimeError("Prediction gold labels do not match the canonical Arabic test.")

    canonical_premises = list(test["premise"])
    canonical_hypotheses = list(test["hypothesis"])
    for name, prediction_set in prediction_sets.items():
        premises = prediction_set["premise"]
        hypotheses = prediction_set["hypothesis"]
        if premises is not None and premises != canonical_premises:
            mismatch = next(
                index
                for index, (observed, expected) in enumerate(
                    zip(premises, canonical_premises)
                )
                if observed != expected
            )
            raise RuntimeError(
                f"{name} premise order differs from the canonical test at row {mismatch}."
            )
        if hypotheses is not None and hypotheses != canonical_hypotheses:
            mismatch = next(
                index
                for index, (observed, expected) in enumerate(
                    zip(hypotheses, canonical_hypotheses)
                )
                if observed != expected
            )
            raise RuntimeError(
                f"{name} hypothesis order differs from the canonical test at row {mismatch}."
            )


def macro_f1(gold: np.ndarray, predicted: np.ndarray) -> float:
    scores = []
    for label_id in LABEL_IDS:
        true_positive = np.sum((gold == label_id) & (predicted == label_id))
        false_positive = np.sum((gold != label_id) & (predicted == label_id))
        false_negative = np.sum((gold == label_id) & (predicted != label_id))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(scores))


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    tail = (1.0 - CONFIDENCE_LEVEL) / 2.0
    lower, upper = np.quantile(values, [tail, 1.0 - tail])
    return float(lower), float(upper)


def bootstrap_summary(values: np.ndarray) -> dict[str, float]:
    lower, upper = percentile_interval(values)
    probability_nonpositive = (np.count_nonzero(values <= 0.0) + 1) / (
        len(values) + 1
    )
    probability_nonnegative = (np.count_nonzero(values >= 0.0) + 1) / (
        len(values) + 1
    )
    two_sided_probability = min(
        1.0,
        2.0 * min(probability_nonpositive, probability_nonnegative),
    )
    return {
        "mean_difference": float(values.mean()),
        "median_difference": float(np.median(values)),
        "confidence_level": CONFIDENCE_LEVEL,
        "ci_lower": lower,
        "ci_upper": upper,
        "bootstrap_two_sided_tail_probability": float(two_sided_probability),
    }


def compare_models(
    gold: np.ndarray,
    reference_predictions: np.ndarray,
    candidate_predictions: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    reference_correct = reference_predictions == gold
    candidate_correct = candidate_predictions == gold

    both_correct = int(np.sum(reference_correct & candidate_correct))
    both_wrong = int(np.sum(~reference_correct & ~candidate_correct))
    reference_only_correct = int(np.sum(reference_correct & ~candidate_correct))
    candidate_only_correct = int(np.sum(~reference_correct & candidate_correct))
    discordant = reference_only_correct + candidate_only_correct
    mcnemar_p = (
        1.0
        if discordant == 0
        else float(
            binomtest(
                candidate_only_correct,
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
    )

    reference_accuracy = float(reference_correct.mean())
    candidate_accuracy = float(candidate_correct.mean())
    reference_macro_f1 = macro_f1(gold, reference_predictions)
    candidate_macro_f1 = macro_f1(gold, candidate_predictions)

    rng = np.random.default_rng(seed)
    sample_count = len(gold)
    accuracy_differences = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    macro_f1_differences = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    for iteration in range(BOOTSTRAP_SAMPLES):
        indices = rng.integers(0, sample_count, size=sample_count)
        accuracy_differences[iteration] = (
            candidate_correct[indices].mean() - reference_correct[indices].mean()
        )
        sampled_gold = gold[indices]
        macro_f1_differences[iteration] = macro_f1(
            sampled_gold, candidate_predictions[indices]
        ) - macro_f1(sampled_gold, reference_predictions[indices])

    return {
        "paired_examples": len(gold),
        "reference": {
            "accuracy": reference_accuracy,
            "macro_f1": reference_macro_f1,
        },
        "candidate": {
            "accuracy": candidate_accuracy,
            "macro_f1": candidate_macro_f1,
        },
        "observed_difference": {
            "accuracy": candidate_accuracy - reference_accuracy,
            "macro_f1": candidate_macro_f1 - reference_macro_f1,
        },
        "paired_bootstrap": {
            "samples": BOOTSTRAP_SAMPLES,
            "seed": seed,
            "accuracy_difference": bootstrap_summary(accuracy_differences),
            "macro_f1_difference": bootstrap_summary(macro_f1_differences),
        },
        "mcnemar_exact": {
            "both_correct": both_correct,
            "both_wrong": both_wrong,
            "reference_only_correct": reference_only_correct,
            "candidate_only_correct": candidate_only_correct,
            "discordant_pairs": discordant,
            "p_value": mcnemar_p,
            "significant_raw_at_0.05": mcnemar_p < ALPHA,
        },
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-adjust p-values while preserving the original comparison names."""
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    count = len(ordered)
    adjusted: dict[str, float] = {}
    running_maximum = 0.0
    for rank, (name, p_value) in enumerate(ordered):
        scaled = min(1.0, (count - rank) * p_value)
        running_maximum = max(running_maximum, scaled)
        adjusted[name] = running_maximum
    return adjusted


def format_comparison(name: str, result: dict[str, Any]) -> list[str]:
    accuracy_ci = result["paired_bootstrap"]["accuracy_difference"]
    macro_ci = result["paired_bootstrap"]["macro_f1_difference"]
    mcnemar = result["mcnemar_exact"]
    conclusion = (
        "Accuracy is significant after Holm correction at alpha=0.05."
        if mcnemar["significant_holm_at_0.05"]
        else "Accuracy is not significant after Holm correction at alpha=0.05."
    )
    macro_conclusion = (
        "Macro-F1 is significant after Holm correction at alpha=0.05."
        if result["paired_bootstrap"]["macro_f1_difference"][
            "significant_holm_at_0.05"
        ]
        else "Macro-F1 is not significant after Holm correction at alpha=0.05."
    )
    return [
        f"=== {name} ===",
        f"Reference accuracy: {result['reference']['accuracy']:.6f}",
        f"Parallel-consistency accuracy: {result['candidate']['accuracy']:.6f}",
        f"Accuracy difference: {result['observed_difference']['accuracy']:+.6f}",
        (
            f"Accuracy difference 95% paired-bootstrap CI: "
            f"[{accuracy_ci['ci_lower']:+.6f}, {accuracy_ci['ci_upper']:+.6f}]"
        ),
        f"Reference Macro-F1: {result['reference']['macro_f1']:.6f}",
        f"Parallel-consistency Macro-F1: {result['candidate']['macro_f1']:.6f}",
        f"Macro-F1 difference: {result['observed_difference']['macro_f1']:+.6f}",
        (
            f"Macro-F1 difference 95% paired-bootstrap CI: "
            f"[{macro_ci['ci_lower']:+.6f}, {macro_ci['ci_upper']:+.6f}]"
        ),
        f"Both correct: {mcnemar['both_correct']}",
        f"Both wrong: {mcnemar['both_wrong']}",
        f"Reference only correct: {mcnemar['reference_only_correct']}",
        f"Parallel consistency only correct: {mcnemar['candidate_only_correct']}",
        f"McNemar exact raw p-value: {mcnemar['p_value']:.8f}",
        f"McNemar Holm-adjusted p-value: {mcnemar['holm_adjusted_p_value']:.8f}",
        conclusion,
        (
            "Macro-F1 paired-bootstrap raw tail probability: "
            f"{macro_ci['bootstrap_two_sided_tail_probability']:.8f}"
        ),
        (
            "Macro-F1 Holm-adjusted tail probability: "
            f"{macro_ci['holm_adjusted_tail_probability']:.8f}"
        ),
        macro_conclusion,
    ]


def main() -> None:
    print("=== Paired significance analysis: parallel consistency ===")
    prediction_sets = {
        name: read_predictions(path) for name, path in PREDICTION_FILES.items()
    }
    gold = validate_alignment(prediction_sets)
    validate_against_canonical_test(prediction_sets, gold)
    print(f"Aligned Arabic test examples: {len(gold)}")
    print("Alignment verified against data/processed/xnli_zero_shot/test")
    for name, item in prediction_sets.items():
        print(
            f"{name}: gold={item['gold_column']}, "
            f"prediction={item['prediction_column']}"
        )

    comparisons = {
        "baseline_vs_parallel_consistency": compare_models(
            gold,
            prediction_sets["baseline"]["predicted"],
            prediction_sets["parallel_consistency"]["predicted"],
            BOOTSTRAP_SEED,
        ),
        "ce_t090_vs_parallel_consistency": compare_models(
            gold,
            prediction_sets["ce_t090"]["predicted"],
            prediction_sets["parallel_consistency"]["predicted"],
            BOOTSTRAP_SEED,
        ),
    }

    adjusted_accuracy = holm_adjust(
        {
            name: result["mcnemar_exact"]["p_value"]
            for name, result in comparisons.items()
        }
    )
    adjusted_macro_f1 = holm_adjust(
        {
            name: result["paired_bootstrap"]["macro_f1_difference"][
                "bootstrap_two_sided_tail_probability"
            ]
            for name, result in comparisons.items()
        }
    )
    for name, result in comparisons.items():
        adjusted_p = adjusted_accuracy[name]
        result["mcnemar_exact"]["holm_adjusted_p_value"] = adjusted_p
        result["mcnemar_exact"]["significant_holm_at_0.05"] = adjusted_p < ALPHA
        macro_summary = result["paired_bootstrap"]["macro_f1_difference"]
        macro_summary["holm_adjusted_tail_probability"] = adjusted_macro_f1[name]
        macro_summary["significant_holm_at_0.05"] = (
            adjusted_macro_f1[name] < ALPHA
        )

    output = {
        "method": "paired bootstrap plus exact McNemar tests",
        "candidate": "parallel_consistency",
        "confidence_level": CONFIDENCE_LEVEL,
        "familywise_alpha": ALPHA,
        "multiple_comparison_correction": "Holm for the two McNemar tests",
        "macro_f1_multiple_comparison_correction": (
            "Holm for the two paired-bootstrap tail probabilities"
        ),
        "inference_scope": (
            "Uncertainty across the fixed Arabic test examples for one training seed; "
            "does not measure training-seed variance."
        ),
        "prediction_files": {
            name: item["path"] for name, item in prediction_sets.items()
        },
        "comparisons": comparisons,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report_lines = [
        "Paired significance analysis: parallel consistency",
        f"Examples: {len(gold)}",
        f"Bootstrap resamples per comparison: {BOOTSTRAP_SAMPLES}",
        "McNemar multiplicity correction: Holm (two comparisons)",
        "",
    ]
    display_names = {
        "baseline_vs_parallel_consistency": "Baseline vs parallel consistency",
        "ce_t090_vs_parallel_consistency": "CE threshold 0.90 vs parallel consistency",
    }
    for name, result in comparisons.items():
        report_lines.extend(format_comparison(display_names[name], result))
        report_lines.append("")

    OUTPUT_TEXT.write_text("\n".join(report_lines).rstrip() + "\n", encoding="utf-8")
    print()
    for line in report_lines[4:]:
        print(line)
    print(f"Saved JSON: {OUTPUT_JSON}")
    print(f"Saved text report: {OUTPUT_TEXT}")


if __name__ == "__main__":
    main()
