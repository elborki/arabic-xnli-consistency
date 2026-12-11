"""Report-ready error analysis for Arabic XNLI parallel consistency.

This is a read-only post-hoc analysis. It compares the frozen zero-shot
baseline with the frozen parallel-consistency model on the canonical Arabic
test order and writes aggregate tables plus corrected/regressed examples.
It does not train, select, or modify any model.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from datasets import DatasetDict, load_from_disk
from sklearn.metrics import classification_report, confusion_matrix


LABEL_NAMES = ("entailment", "neutral", "contradiction")
LABEL_IDS = tuple(range(len(LABEL_NAMES)))
EXPECTED_TEST_EXAMPLES = 5_010
QUALITATIVE_SEED = 42
QUALITATIVE_EXAMPLES_PER_CLASS = 3

ZERO_SHOT_DATA_PATH = Path("data/processed/xnli_zero_shot")
BASELINE_PREDICTIONS = Path(
    "results/xlmr_zero_shot_baseline/arabic_test_predictions.csv"
)
PARALLEL_PREDICTIONS = Path(
    "results/xlmr_parallel_consistency/arabic_test_predictions.csv"
)
RESULTS_DIR = Path("results/xlmr_parallel_consistency/error_analysis")

GOLD_COLUMN_CANDIDATES = ("gold_id", "gold_label_id", "label")
PREDICTION_COLUMN_CANDIDATES = (
    "predicted_id",
    "predicted_label_id",
    "prediction",
)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def first_existing(fieldnames: list[str], candidates: tuple[str, ...]) -> str:
    for candidate in candidates:
        if candidate in fieldnames:
            return candidate
    raise RuntimeError(
        f"None of {list(candidates)} exists. Available columns: {fieldnames}"
    )


def read_predictions(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if len(rows) != EXPECTED_TEST_EXAMPLES:
        raise RuntimeError(
            f"Expected {EXPECTED_TEST_EXAMPLES} rows in {path}, got {len(rows)}."
        )

    gold_column = first_existing(fieldnames, GOLD_COLUMN_CANDIDATES)
    prediction_column = first_existing(fieldnames, PREDICTION_COLUMN_CANDIDATES)
    gold = np.asarray([int(row[gold_column]) for row in rows], dtype=np.int64)
    predicted = np.asarray(
        [int(row[prediction_column]) for row in rows], dtype=np.int64
    )
    valid = set(LABEL_IDS)
    for description, values in (("gold", gold), ("prediction", predicted)):
        unexpected = sorted(set(values.tolist()).difference(valid))
        if unexpected:
            raise RuntimeError(f"Unexpected {description} IDs in {path}: {unexpected}")

    if "example_index" in fieldnames:
        indices = np.asarray(
            [int(row["example_index"]) for row in rows], dtype=np.int64
        )
        if not np.array_equal(indices, np.arange(len(rows), dtype=np.int64)):
            raise RuntimeError(f"Non-sequential example_index values in {path}")

    return {
        "path": str(path),
        "gold": gold,
        "predicted": predicted,
        "rows": rows,
        "fieldnames": fieldnames,
    }


def load_canonical_test() -> Any:
    if not ZERO_SHOT_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {ZERO_SHOT_DATA_PATH}")
    dataset = load_from_disk(str(ZERO_SHOT_DATA_PATH))
    if not isinstance(dataset, DatasetDict) or "test" not in dataset:
        raise RuntimeError("xnli_zero_shot must be a DatasetDict with a test split.")
    test = dataset["test"]
    required = {"premise", "hypothesis", "label"}
    missing = sorted(required.difference(test.column_names))
    if missing:
        raise RuntimeError(f"Canonical test columns missing: {missing}")
    if len(test) != EXPECTED_TEST_EXAMPLES:
        raise RuntimeError(
            f"Expected {EXPECTED_TEST_EXAMPLES} canonical rows, got {len(test)}."
        )
    return test


def validate_alignment(
    test: Any,
    baseline: dict[str, Any],
    parallel: dict[str, Any],
) -> np.ndarray:
    canonical_gold = np.asarray(test["label"], dtype=np.int64)
    for name, prediction_set in (("baseline", baseline), ("parallel", parallel)):
        if not np.array_equal(prediction_set["gold"], canonical_gold):
            mismatches = np.flatnonzero(prediction_set["gold"] != canonical_gold)
            raise RuntimeError(
                f"{name} gold labels are misaligned; first mismatch: {int(mismatches[0])}."
            )

    # Older prediction CSVs contain text; verify it when available.
    for name, prediction_set in (("baseline", baseline), ("parallel", parallel)):
        fieldnames = prediction_set["fieldnames"]
        rows = prediction_set["rows"]
        if {"premise", "hypothesis"}.issubset(fieldnames):
            for index, row in enumerate(rows):
                if (
                    row["premise"] != test[index]["premise"]
                    or row["hypothesis"] != test[index]["hypothesis"]
                ):
                    raise RuntimeError(
                        f"{name} text order differs from canonical test at row {index}."
                    )
    return canonical_gold


def per_class_rows(
    baseline_report: dict[str, Any], parallel_report: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = []
    for label_name in LABEL_NAMES:
        baseline = baseline_report[label_name]
        parallel = parallel_report[label_name]
        rows.append(
            {
                "class": label_name,
                "support": int(baseline["support"]),
                "baseline_precision": float(baseline["precision"]),
                "parallel_precision": float(parallel["precision"]),
                "precision_change": float(
                    parallel["precision"] - baseline["precision"]
                ),
                "baseline_recall": float(baseline["recall"]),
                "parallel_recall": float(parallel["recall"]),
                "recall_change": float(parallel["recall"] - baseline["recall"]),
                "baseline_f1": float(baseline["f1-score"]),
                "parallel_f1": float(parallel["f1-score"]),
                "f1_change": float(parallel["f1-score"] - baseline["f1-score"]),
            }
        )
    return rows


def write_dict_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"Refusing to write an empty table: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def example_rows(
    indices: np.ndarray,
    test: Any,
    gold: np.ndarray,
    baseline_predictions: np.ndarray,
    parallel_predictions: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for index in indices.tolist():
        gold_id = int(gold[index])
        baseline_id = int(baseline_predictions[index])
        parallel_id = int(parallel_predictions[index])
        rows.append(
            {
                "example_index": index,
                "premise": test[index]["premise"],
                "hypothesis": test[index]["hypothesis"],
                "gold_id": gold_id,
                "gold_label": LABEL_NAMES[gold_id],
                "baseline_prediction_id": baseline_id,
                "baseline_prediction": LABEL_NAMES[baseline_id],
                "parallel_prediction_id": parallel_id,
                "parallel_prediction": LABEL_NAMES[parallel_id],
            }
        )
    return rows


def error_transition_counts(
    gold: np.ndarray, predicted: np.ndarray
) -> list[dict[str, Any]]:
    counter: Counter[tuple[int, int]] = Counter(
        (int(gold_id), int(predicted_id))
        for gold_id, predicted_id in zip(gold, predicted)
        if gold_id != predicted_id
    )
    rows = []
    for gold_id in LABEL_IDS:
        for predicted_id in LABEL_IDS:
            if gold_id == predicted_id:
                continue
            rows.append(
                {
                    "gold_label": LABEL_NAMES[gold_id],
                    "predicted_label": LABEL_NAMES[predicted_id],
                    "count": counter[(gold_id, predicted_id)],
                }
            )
    return rows


def matrix_rows(matrix: np.ndarray) -> list[dict[str, Any]]:
    return [
        {
            "gold_label": label_name,
            **{
                f"predicted_{predicted_name}": int(matrix[gold_id, predicted_id])
                for predicted_id, predicted_name in enumerate(LABEL_NAMES)
            },
        }
        for gold_id, label_name in enumerate(LABEL_NAMES)
    ]


def paired_transition_rows(
    gold: np.ndarray,
    baseline_predictions: np.ndarray,
    parallel_predictions: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for gold_id in LABEL_IDS:
        support = int(np.sum(gold == gold_id))
        for baseline_id in LABEL_IDS:
            for parallel_id in LABEL_IDS:
                count = int(
                    np.sum(
                        (gold == gold_id)
                        & (baseline_predictions == baseline_id)
                        & (parallel_predictions == parallel_id)
                    )
                )
                if count == 0:
                    continue
                rows.append(
                    {
                        "gold_label": LABEL_NAMES[gold_id],
                        "baseline_prediction": LABEL_NAMES[baseline_id],
                        "parallel_prediction": LABEL_NAMES[parallel_id],
                        "count": count,
                        "percent_of_gold_class": count / support,
                        "outcome": (
                            "corrected"
                            if baseline_id != gold_id and parallel_id == gold_id
                            else "regressed"
                            if baseline_id == gold_id and parallel_id != gold_id
                            else "both_correct"
                            if baseline_id == gold_id and parallel_id == gold_id
                            else "both_wrong_same"
                            if baseline_id == parallel_id
                            else "both_wrong_changed"
                        ),
                    }
                )
    return rows


def per_class_outcome_rows(
    gold: np.ndarray,
    baseline_correct: np.ndarray,
    parallel_correct: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for label_id, label_name in enumerate(LABEL_NAMES):
        class_mask = gold == label_id
        support = int(np.sum(class_mask))
        corrected = int(np.sum(class_mask & ~baseline_correct & parallel_correct))
        regressed = int(np.sum(class_mask & baseline_correct & ~parallel_correct))
        rows.append(
            {
                "class": label_name,
                "support": support,
                "corrected": corrected,
                "regressed": regressed,
                "net_additional_correct": corrected - regressed,
                "correction_rate": corrected / support,
                "regression_rate": regressed / support,
            }
        )
    return rows


def prediction_distribution_rows(
    baseline_predictions: np.ndarray, parallel_predictions: np.ndarray
) -> list[dict[str, Any]]:
    return [
        {
            "predicted_class": label_name,
            "baseline_count": int(np.sum(baseline_predictions == label_id)),
            "parallel_count": int(np.sum(parallel_predictions == label_id)),
            "count_change": int(
                np.sum(parallel_predictions == label_id)
                - np.sum(baseline_predictions == label_id)
            ),
        }
        for label_id, label_name in enumerate(LABEL_NAMES)
    ]


def qualitative_sample_rows(
    outcome_indices: dict[str, np.ndarray],
    test: Any,
    gold: np.ndarray,
    baseline_predictions: np.ndarray,
    parallel_predictions: np.ndarray,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(QUALITATIVE_SEED)
    sampled_rows = []
    for outcome, indices in outcome_indices.items():
        for label_id, label_name in enumerate(LABEL_NAMES):
            eligible = indices[gold[indices] == label_id]
            if len(eligible) == 0:
                continue
            sample_size = min(QUALITATIVE_EXAMPLES_PER_CLASS, len(eligible))
            selected = np.sort(rng.choice(eligible, size=sample_size, replace=False))
            for row in example_rows(
                selected, test, gold, baseline_predictions, parallel_predictions
            ):
                row["outcome"] = outcome
                row["sampling_policy"] = (
                    f"seed={QUALITATIVE_SEED}; up to "
                    f"{QUALITATIVE_EXAMPLES_PER_CLASS} per outcome and gold class"
                )
                sampled_rows.append(row)
    return sampled_rows


def render_markdown_report(summary: dict[str, Any], per_class: list[dict[str, Any]]) -> str:
    outcome = summary["paired_outcomes"]
    lines = [
        "# Arabic XNLI Error Analysis: Baseline vs Parallel Consistency",
        "",
        "This is a post-hoc analysis of the frozen Arabic test predictions. No test labels were used for training or checkpoint selection.",
        "",
        "## Overall comparison",
        "",
        "| Metric | Baseline | Parallel consistency | Change |",
        "|---|---:|---:|---:|",
        (
            f"| Accuracy | {summary['baseline']['accuracy']:.4f} | "
            f"{summary['parallel_consistency']['accuracy']:.4f} | "
            f"{summary['change']['accuracy']:+.4f} |"
        ),
        (
            f"| Macro-F1 | {summary['baseline']['macro_f1']:.4f} | "
            f"{summary['parallel_consistency']['macro_f1']:.4f} | "
            f"{summary['change']['macro_f1']:+.4f} |"
        ),
        "",
        "## Per-class comparison",
        "",
        "| Class | Baseline P | Parallel P | ΔP | Baseline R | Parallel R | ΔR | Baseline F1 | Parallel F1 | ΔF1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in per_class:
        lines.append(
            f"| {row['class']} | {row['baseline_precision']:.4f} | "
            f"{row['parallel_precision']:.4f} | {row['precision_change']:+.4f} | "
            f"{row['baseline_recall']:.4f} | {row['parallel_recall']:.4f} | "
            f"{row['recall_change']:+.4f} | {row['baseline_f1']:.4f} | "
            f"{row['parallel_f1']:.4f} | {row['f1_change']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Paired outcomes",
            "",
            f"- Both correct: {outcome['both_correct']}",
            f"- Both wrong: {outcome['both_wrong']}",
            f"- Corrected by parallel consistency: {outcome['parallel_only_correct']}",
            f"- Regressed from the baseline: {outcome['baseline_only_correct']}",
            f"- Net additional correct predictions: {outcome['net_additional_correct']:+d}",
            "",
            "The accompanying CSV files contain every corrected and regressed example for qualitative inspection.",
            "",
            "## Interpretation boundary",
            "",
            "The analysis describes one trained seed on a previously examined test set. It supports error characterization, not further hyperparameter selection.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    print("=== Arabic XNLI error analysis: baseline vs parallel consistency ===")
    test = load_canonical_test()
    baseline = read_predictions(BASELINE_PREDICTIONS)
    parallel = read_predictions(PARALLEL_PREDICTIONS)
    gold = validate_alignment(test, baseline, parallel)
    print(f"Canonical alignment verified for {len(gold)} test examples.")

    baseline_predictions = baseline["predicted"]
    parallel_predictions = parallel["predicted"]
    baseline_correct = baseline_predictions == gold
    parallel_correct = parallel_predictions == gold

    both_correct = np.flatnonzero(baseline_correct & parallel_correct)
    both_wrong = np.flatnonzero(~baseline_correct & ~parallel_correct)
    both_wrong_same = np.flatnonzero(
        ~baseline_correct
        & ~parallel_correct
        & (baseline_predictions == parallel_predictions)
    )
    both_wrong_changed = np.flatnonzero(
        ~baseline_correct
        & ~parallel_correct
        & (baseline_predictions != parallel_predictions)
    )
    baseline_only = np.flatnonzero(baseline_correct & ~parallel_correct)
    parallel_only = np.flatnonzero(~baseline_correct & parallel_correct)

    baseline_report = classification_report(
        gold,
        baseline_predictions,
        labels=list(LABEL_IDS),
        target_names=list(LABEL_NAMES),
        output_dict=True,
        zero_division=0,
    )
    parallel_report = classification_report(
        gold,
        parallel_predictions,
        labels=list(LABEL_IDS),
        target_names=list(LABEL_NAMES),
        output_dict=True,
        zero_division=0,
    )
    per_class = per_class_rows(baseline_report, parallel_report)

    baseline_accuracy = float(baseline_correct.mean())
    parallel_accuracy = float(parallel_correct.mean())
    baseline_macro_f1 = float(baseline_report["macro avg"]["f1-score"])
    parallel_macro_f1 = float(parallel_report["macro avg"]["f1-score"])
    summary = {
        "test_examples": len(gold),
        "alignment": "verified against data/processed/xnli_zero_shot/test",
        "baseline": {
            "accuracy": baseline_accuracy,
            "macro_f1": baseline_macro_f1,
        },
        "parallel_consistency": {
            "accuracy": parallel_accuracy,
            "macro_f1": parallel_macro_f1,
        },
        "change": {
            "accuracy": parallel_accuracy - baseline_accuracy,
            "macro_f1": parallel_macro_f1 - baseline_macro_f1,
        },
        "paired_outcomes": {
            "both_correct": int(len(both_correct)),
            "both_wrong": int(len(both_wrong)),
            "both_wrong_same_prediction": int(len(both_wrong_same)),
            "both_wrong_changed_prediction": int(len(both_wrong_changed)),
            "baseline_only_correct": int(len(baseline_only)),
            "parallel_only_correct": int(len(parallel_only)),
            "net_additional_correct": int(len(parallel_only) - len(baseline_only)),
        },
        "analysis_policy": (
            "Post-hoc characterization only; outputs must not be used for further "
            "hyperparameter or checkpoint selection on this test set."
        ),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_json(RESULTS_DIR / "error_analysis_summary.json", summary)
    write_json(RESULTS_DIR / "baseline_classification_report.json", baseline_report)
    write_json(RESULTS_DIR / "parallel_classification_report.json", parallel_report)
    write_dict_rows(RESULTS_DIR / "per_class_comparison.csv", per_class)
    write_dict_rows(
        RESULTS_DIR / "per_class_paired_outcomes.csv",
        per_class_outcome_rows(gold, baseline_correct, parallel_correct),
    )
    write_dict_rows(
        RESULTS_DIR / "prediction_distribution.csv",
        prediction_distribution_rows(baseline_predictions, parallel_predictions),
    )
    write_dict_rows(
        RESULTS_DIR / "paired_prediction_transitions.csv",
        paired_transition_rows(gold, baseline_predictions, parallel_predictions),
    )
    write_dict_rows(
        RESULTS_DIR / "baseline_confusion_matrix.csv",
        matrix_rows(
            confusion_matrix(gold, baseline_predictions, labels=list(LABEL_IDS))
        ),
    )
    write_dict_rows(
        RESULTS_DIR / "parallel_confusion_matrix.csv",
        matrix_rows(
            confusion_matrix(gold, parallel_predictions, labels=list(LABEL_IDS))
        ),
    )
    write_dict_rows(
        RESULTS_DIR / "baseline_error_transitions.csv",
        error_transition_counts(gold, baseline_predictions),
    )
    write_dict_rows(
        RESULTS_DIR / "parallel_error_transitions.csv",
        error_transition_counts(gold, parallel_predictions),
    )
    write_dict_rows(
        RESULTS_DIR / "corrected_examples.csv",
        example_rows(
            parallel_only, test, gold, baseline_predictions, parallel_predictions
        ),
    )
    write_dict_rows(
        RESULTS_DIR / "regressed_examples.csv",
        example_rows(
            baseline_only, test, gold, baseline_predictions, parallel_predictions
        ),
    )
    write_dict_rows(
        RESULTS_DIR / "qualitative_examples_fixed_sample.csv",
        qualitative_sample_rows(
            {
                "corrected": parallel_only,
                "regressed": baseline_only,
                "both_wrong_changed": both_wrong_changed,
            },
            test,
            gold,
            baseline_predictions,
            parallel_predictions,
        ),
    )
    report = render_markdown_report(summary, per_class)
    (RESULTS_DIR / "error_analysis_report.md").write_text(report, encoding="utf-8")

    print("\n=== Error-analysis summary ===")
    print(f"Baseline accuracy: {baseline_accuracy:.4f}")
    print(f"Parallel consistency accuracy: {parallel_accuracy:.4f}")
    print(f"Accuracy change: {parallel_accuracy - baseline_accuracy:+.4f}")
    print(f"Baseline Macro-F1: {baseline_macro_f1:.4f}")
    print(f"Parallel consistency Macro-F1: {parallel_macro_f1:.4f}")
    print(f"Macro-F1 change: {parallel_macro_f1 - baseline_macro_f1:+.4f}")
    print(f"Both correct: {len(both_correct)}")
    print(f"Both wrong: {len(both_wrong)}")
    print(f"  Same wrong prediction: {len(both_wrong_same)}")
    print(f"  Changed wrong prediction: {len(both_wrong_changed)}")
    print(f"Corrected by parallel consistency: {len(parallel_only)}")
    print(f"Regressed from baseline: {len(baseline_only)}")
    print(f"Net additional correct: {len(parallel_only) - len(baseline_only):+d}")
    print("\nPer-class F1 changes:")
    for row in per_class:
        print(
            f"- {row['class']}: {row['baseline_f1']:.4f} -> "
            f"{row['parallel_f1']:.4f} ({row['f1_change']:+.4f})"
        )
    print("Saved analysis:", RESULTS_DIR)


if __name__ == "__main__":
    main()
