"""Final multi-seed analysis for the Arabic XNLI parallel-consistency study.

This script is read-only with respect to trained models.  It validates and
recomputes results from the six saved Arabic-test prediction files for matched
seeds 42, 13, and 100, then creates publication-ready tables, figures, and a
report.  It never trains, tunes, or reevaluates a model.

The inferential scopes are deliberately separated:

* paired item-level inference is conditional on the trained seed pairs;
* across-seed uncertainty is descriptive because only three seeds exist.

Arabic labels are used here only for final, post-hoc evaluation.  They were not
used for training or checkpoint selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.stats import binomtest, t as student_t


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR

SEEDS = (42, 13, 100)
LABEL_IDS = (0, 1, 2)
LABEL_NAMES = ("entailment", "neutral", "contradiction")
EXPECTED_TEST_EXAMPLES = 5_010
METRICS = ("accuracy", "macro_f1", "weighted_f1")

CANONICAL_DATA = PROJECT_ROOT / "data/processed/xnli_zero_shot"
SUMMARY_FILE = PROJECT_ROOT / "results/multiseed_reproducibility/multiseed_summary.json"
OUTPUT_DIR = (
    PROJECT_ROOT / "results/multiseed_reproducibility/statistical_analysis"
)

GOLD_COLUMN_CANDIDATES = ("gold_id", "gold_label_id", "label")
PREDICTION_COLUMN_CANDIDATES = (
    "predicted_id",
    "predicted_label_id",
    "prediction",
)

CONFIDENCE_LEVEL = 0.95
ALPHA = 0.05
DEFAULT_BOOTSTRAP_SAMPLES = int(
    os.environ.get("MULTISEED_BOOTSTRAP_SAMPLES", "10000")
)
DEFAULT_PERMUTATION_SAMPLES = int(
    os.environ.get("MULTISEED_PERMUTATION_SAMPLES", "20000")
)
DEFAULT_RANDOM_SEED = int(os.environ.get("MULTISEED_ANALYSIS_SEED", "2026"))


def seed_suffix(seed: int) -> str:
    return "" if seed == 42 else f"_seed{seed}"


def result_paths(seed: int, method: str) -> dict[str, Path]:
    suffix = seed_suffix(seed)
    if method == "baseline":
        directory = PROJECT_ROOT / f"results/xlmr_zero_shot_baseline{suffix}"
    elif method == "parallel_consistency":
        directory = PROJECT_ROOT / f"results/xlmr_parallel_consistency{suffix}"
    else:
        raise ValueError(f"Unknown method: {method}")
    return {
        "directory": directory,
        "predictions": directory / "arabic_test_predictions.csv",
        "metrics": directory / "arabic_test_metrics.json",
    }


def first_existing_column(fieldnames: list[str], candidates: tuple[str, ...]) -> str:
    for candidate in candidates:
        if candidate in fieldnames:
            return candidate
    raise RuntimeError(
        f"None of the expected columns {list(candidates)} exists. "
        f"Available columns: {fieldnames}"
    )


def read_predictions(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if len(rows) != EXPECTED_TEST_EXAMPLES:
        raise RuntimeError(
            f"Expected {EXPECTED_TEST_EXAMPLES} rows in {path}, got {len(rows)}."
        )
    gold_column = first_existing_column(fieldnames, GOLD_COLUMN_CANDIDATES)
    prediction_column = first_existing_column(
        fieldnames, PREDICTION_COLUMN_CANDIDATES
    )
    try:
        gold = np.asarray([int(row[gold_column]) for row in rows], dtype=np.int8)
        predicted = np.asarray(
            [int(row[prediction_column]) for row in rows], dtype=np.int8
        )
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"Non-integer label in {path}") from error

    valid = set(LABEL_IDS)
    for description, values in (("gold labels", gold), ("predictions", predicted)):
        unexpected = sorted(set(values.tolist()).difference(valid))
        if unexpected:
            raise RuntimeError(f"Unexpected {description} in {path}: {unexpected}")

    if "example_index" in fieldnames:
        indices = np.asarray(
            [int(row["example_index"]) for row in rows], dtype=np.int64
        )
        if not np.array_equal(indices, np.arange(len(rows), dtype=np.int64)):
            raise RuntimeError(f"Non-sequential example_index values in {path}")

    return {
        "path": path,
        "fieldnames": fieldnames,
        "gold_column": gold_column,
        "prediction_column": prediction_column,
        "gold": gold,
        "predicted": predicted,
        "premise": [row["premise"] for row in rows] if "premise" in fieldnames else None,
        "hypothesis": (
            [row["hypothesis"] for row in rows]
            if "hypothesis" in fieldnames
            else None
        ),
    }


def load_all_predictions() -> dict[int, dict[str, dict[str, Any]]]:
    loaded: dict[int, dict[str, dict[str, Any]]] = {}
    for seed in SEEDS:
        loaded[seed] = {}
        for method in ("baseline", "parallel_consistency"):
            loaded[seed][method] = read_predictions(
                result_paths(seed, method)["predictions"]
            )
    return loaded


def validate_alignment(
    loaded: dict[int, dict[str, dict[str, Any]]]
) -> np.ndarray:
    reference = loaded[SEEDS[0]]["baseline"]["gold"]
    for seed in SEEDS:
        for method in ("baseline", "parallel_consistency"):
            item = loaded[seed][method]
            if not np.array_equal(item["gold"], reference):
                mismatches = np.flatnonzero(item["gold"] != reference)
                first = int(mismatches[0])
                raise RuntimeError(
                    f"Gold-label order mismatch for {method}, seed {seed}; "
                    f"first mismatch at zero-based row {first}."
                )
    return reference


def validate_against_canonical_test(
    loaded: dict[int, dict[str, dict[str, Any]]], aligned_gold: np.ndarray
) -> None:
    from datasets import DatasetDict, load_from_disk

    if not CANONICAL_DATA.exists():
        raise FileNotFoundError(f"Canonical dataset not found: {CANONICAL_DATA}")
    dataset = load_from_disk(str(CANONICAL_DATA))
    if not isinstance(dataset, DatasetDict) or "test" not in dataset:
        raise RuntimeError("Canonical data must be a DatasetDict with a test split.")
    test = dataset["test"]
    if len(test) != EXPECTED_TEST_EXAMPLES:
        raise RuntimeError(
            f"Canonical test contains {len(test)} rows, expected "
            f"{EXPECTED_TEST_EXAMPLES}."
        )

    canonical_gold = np.asarray(test["label"], dtype=np.int8)
    if not np.array_equal(aligned_gold, canonical_gold):
        raise RuntimeError("Prediction gold labels do not match the canonical test.")

    canonical_premises = list(test["premise"])
    canonical_hypotheses = list(test["hypothesis"])
    for seed in SEEDS:
        baseline = loaded[seed]["baseline"]
        if baseline["premise"] is None or baseline["hypothesis"] is None:
            raise RuntimeError(
                f"Baseline seed {seed} predictions must contain premise and "
                "hypothesis columns for canonical alignment."
            )
        if baseline["premise"] != canonical_premises:
            mismatch = next(
                index
                for index, (observed, expected) in enumerate(
                    zip(baseline["premise"], canonical_premises)
                )
                if observed != expected
            )
            raise RuntimeError(
                f"Baseline seed {seed} premise mismatch at row {mismatch}."
            )
        if baseline["hypothesis"] != canonical_hypotheses:
            mismatch = next(
                index
                for index, (observed, expected) in enumerate(
                    zip(baseline["hypothesis"], canonical_hypotheses)
                )
                if observed != expected
            )
            raise RuntimeError(
                f"Baseline seed {seed} hypothesis mismatch at row {mismatch}."
            )


def confusion_matrix(gold: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    encoded = gold.astype(np.int64) * len(LABEL_IDS) + predicted.astype(np.int64)
    return np.bincount(encoded, minlength=9).reshape(3, 3)


def metrics_from_confusions(confusions: np.ndarray) -> dict[str, np.ndarray]:
    """Compute metrics for arrays ending in [gold, predicted] axes."""
    matrices = np.asarray(confusions, dtype=np.float64)
    true_positive = np.diagonal(matrices, axis1=-2, axis2=-1)
    gold_support = matrices.sum(axis=-1)
    predicted_support = matrices.sum(axis=-2)
    denominator = 2.0 * true_positive + (predicted_support - true_positive) + (
        gold_support - true_positive
    )
    class_f1 = np.divide(
        2.0 * true_positive,
        denominator,
        out=np.zeros_like(true_positive),
        where=denominator != 0.0,
    )
    total = matrices.sum(axis=(-2, -1))
    accuracy = np.divide(
        true_positive.sum(axis=-1),
        total,
        out=np.zeros_like(total),
        where=total != 0.0,
    )
    macro_f1 = class_f1.mean(axis=-1)
    weighted_f1 = np.divide(
        (class_f1 * gold_support).sum(axis=-1),
        total,
        out=np.zeros_like(total),
        where=total != 0.0,
    )
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "class_f1": class_f1,
    }


def calculate_metrics(gold: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    matrix = confusion_matrix(gold, predicted)
    batch = metrics_from_confusions(matrix)
    return {
        "accuracy": float(batch["accuracy"]),
        "macro_f1": float(batch["macro_f1"]),
        "weighted_f1": float(batch["weighted_f1"]),
        "class_f1": [float(value) for value in batch["class_f1"]],
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def assert_close(observed: float, expected: float, description: str) -> None:
    if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-6):
        raise RuntimeError(
            f"Metric mismatch for {description}: recomputed={observed:.10f}, "
            f"saved={expected:.10f}."
        )


def validate_saved_metrics(
    seed: int, method: str, recomputed: dict[str, Any]
) -> None:
    path = result_paths(seed, method)["metrics"]
    if not path.is_file():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    saved = json.loads(path.read_text(encoding="utf-8"))
    for metric in METRICS:
        key = f"test_{metric}"
        if key not in saved:
            raise RuntimeError(f"Missing {key} in {path}")
        assert_close(recomputed[metric], float(saved[key]), f"{method} seed {seed} {metric}")
    if "experiment_seed" in saved and int(saved["experiment_seed"]) != seed:
        raise RuntimeError(
            f"Seed identity mismatch in {path}: {saved['experiment_seed']} != {seed}."
        )


def sample_summary(values: Iterable[float]) -> dict[str, float | int]:
    sequence = [float(value) for value in values]
    return {
        "n": len(sequence),
        "mean": statistics.fmean(sequence),
        "sample_std": statistics.stdev(sequence) if len(sequence) > 1 else 0.0,
        "minimum": min(sequence),
        "maximum": max(sequence),
    }


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    tail = (1.0 - CONFIDENCE_LEVEL) / 2.0
    lower, upper = np.quantile(values, [tail, 1.0 - tail])
    return float(lower), float(upper)


def bootstrap_summary(values: np.ndarray, observed: float) -> dict[str, float | int]:
    lower, upper = percentile_interval(values)
    return {
        "samples": int(len(values)),
        "observed_difference": float(observed),
        "bootstrap_mean_difference": float(values.mean()),
        "confidence_level": CONFIDENCE_LEVEL,
        "ci_lower": lower,
        "ci_upper": upper,
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    count = len(ordered)
    adjusted: dict[str, float] = {}
    running_maximum = 0.0
    for rank, (name, p_value) in enumerate(ordered):
        scaled = min(1.0, (count - rank) * float(p_value))
        running_maximum = max(running_maximum, scaled)
        adjusted[name] = running_maximum
    return adjusted


def paired_stratified_bootstrap(
    gold: np.ndarray,
    baseline: np.ndarray,
    candidate: np.ndarray,
    samples: int,
    random_seed: int,
) -> dict[str, np.ndarray]:
    """Paired bootstrap, stratified by gold class, using joint pattern counts."""
    rng = np.random.default_rng(random_seed)
    matrices = np.zeros((samples, 2, 3, 3), dtype=np.int32)
    pair_code = baseline.astype(np.int64) * 3 + candidate.astype(np.int64)
    for gold_id in LABEL_IDS:
        counts = np.bincount(pair_code[gold == gold_id], minlength=9)
        nonzero_codes = np.flatnonzero(counts)
        probabilities = counts[nonzero_codes] / counts.sum()
        draws = rng.multinomial(int(counts.sum()), probabilities, size=samples)
        for column, code in enumerate(nonzero_codes):
            baseline_id, candidate_id = divmod(int(code), 3)
            matrices[:, 0, gold_id, baseline_id] += draws[:, column]
            matrices[:, 1, gold_id, candidate_id] += draws[:, column]
    metrics = metrics_from_confusions(matrices)
    return {
        metric: metrics[metric][:, 1] - metrics[metric][:, 0]
        for metric in METRICS
    }


def paired_randomization(
    gold: np.ndarray,
    baseline: np.ndarray,
    candidate: np.ndarray,
    samples: int,
    random_seed: int,
) -> dict[str, np.ndarray]:
    """Swap paired predictions under the sharp null, aggregated by pattern."""
    rng = np.random.default_rng(random_seed)
    matrices = np.zeros((samples, 2, 3, 3), dtype=np.int32)
    pair_code = baseline.astype(np.int64) * 3 + candidate.astype(np.int64)
    for gold_id in LABEL_IDS:
        counts = np.bincount(pair_code[gold == gold_id], minlength=9)
        for code, count_value in enumerate(counts):
            count = int(count_value)
            if count == 0:
                continue
            baseline_id, candidate_id = divmod(code, 3)
            swapped = rng.binomial(count, 0.5, size=samples)
            retained = count - swapped
            matrices[:, 0, gold_id, baseline_id] += retained
            matrices[:, 0, gold_id, candidate_id] += swapped
            matrices[:, 1, gold_id, candidate_id] += retained
            matrices[:, 1, gold_id, baseline_id] += swapped
    metrics = metrics_from_confusions(matrices)
    return {
        metric: metrics[metric][:, 1] - metrics[metric][:, 0]
        for metric in METRICS
    }


def randomization_p_value(null_values: np.ndarray, observed: float) -> float:
    extreme = np.count_nonzero(
        np.abs(null_values) >= max(0.0, abs(observed) - 1e-15)
    )
    return float((extreme + 1) / (len(null_values) + 1))


def joint_pattern_groups(
    gold: np.ndarray, predictions: np.ndarray
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Return gold ID, prediction tuples, and counts for joint model patterns."""
    powers = (3 ** np.arange(predictions.shape[0], dtype=np.int64))[:, None]
    encoded = np.sum(predictions.astype(np.int64) * powers, axis=0)
    groups: list[tuple[int, np.ndarray, np.ndarray]] = []
    for gold_id in LABEL_IDS:
        codes, counts = np.unique(encoded[gold == gold_id], return_counts=True)
        decoded = np.empty((len(codes), predictions.shape[0]), dtype=np.int8)
        for column in range(predictions.shape[0]):
            decoded[:, column] = (codes // (3**column)) % 3
        groups.append((gold_id, decoded, counts.astype(np.int64)))
    return groups


def clustered_multiseed_bootstrap(
    gold: np.ndarray,
    baselines: np.ndarray,
    candidates: np.ndarray,
    samples: int,
    random_seed: int,
) -> dict[str, np.ndarray]:
    """Resample item IDs once and reuse each sampled item across all seeds."""
    rng = np.random.default_rng(random_seed)
    seed_count = baselines.shape[0]
    predictions = np.vstack((baselines, candidates))
    matrices = np.zeros((samples, 2 * seed_count, 3, 3), dtype=np.int32)
    for gold_id, patterns, counts in joint_pattern_groups(gold, predictions):
        probabilities = counts / counts.sum()
        draws = rng.multinomial(int(counts.sum()), probabilities, size=samples)
        for pattern_index, pattern in enumerate(patterns):
            pattern_draws = draws[:, pattern_index]
            for model_index, prediction in enumerate(pattern):
                matrices[:, model_index, gold_id, int(prediction)] += pattern_draws
    metrics = metrics_from_confusions(matrices)
    return {
        metric: (
            metrics[metric][:, seed_count:] - metrics[metric][:, :seed_count]
        ).mean(axis=1)
        for metric in METRICS
    }


def clustered_multiseed_randomization(
    gold: np.ndarray,
    baselines: np.ndarray,
    candidates: np.ndarray,
    samples: int,
    random_seed: int,
) -> dict[str, np.ndarray]:
    """Use one swap decision per test item, shared across all seed pairs."""
    rng = np.random.default_rng(random_seed)
    seed_count = baselines.shape[0]
    predictions = np.vstack((baselines, candidates))
    matrices = np.zeros((samples, 2 * seed_count, 3, 3), dtype=np.int32)
    for gold_id, patterns, counts in joint_pattern_groups(gold, predictions):
        for pattern, count_value in zip(patterns, counts):
            count = int(count_value)
            swapped = rng.binomial(count, 0.5, size=samples)
            retained = count - swapped
            for seed_index in range(seed_count):
                baseline_id = int(pattern[seed_index])
                candidate_id = int(pattern[seed_count + seed_index])
                matrices[:, seed_index, gold_id, baseline_id] += retained
                matrices[:, seed_index, gold_id, candidate_id] += swapped
                matrices[:, seed_count + seed_index, gold_id, candidate_id] += retained
                matrices[:, seed_count + seed_index, gold_id, baseline_id] += swapped
    metrics = metrics_from_confusions(matrices)
    return {
        metric: (
            metrics[metric][:, seed_count:] - metrics[metric][:, :seed_count]
        ).mean(axis=1)
        for metric in METRICS
    }


def exact_mcnemar(
    gold: np.ndarray, baseline: np.ndarray, candidate: np.ndarray
) -> dict[str, int | float]:
    baseline_correct = baseline == gold
    candidate_correct = candidate == gold
    baseline_only = int(np.sum(baseline_correct & ~candidate_correct))
    candidate_only = int(np.sum(~baseline_correct & candidate_correct))
    discordant = baseline_only + candidate_only
    p_value = (
        1.0
        if discordant == 0
        else float(
            binomtest(
                candidate_only,
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
    )
    return {
        "both_correct": int(np.sum(baseline_correct & candidate_correct)),
        "both_wrong": int(np.sum(~baseline_correct & ~candidate_correct)),
        "baseline_only_correct": baseline_only,
        "parallel_only_correct": candidate_only,
        "discordant_pairs": discordant,
        "raw_p_value": p_value,
    }


def seed_level_inference(values: list[float]) -> dict[str, Any]:
    summary = sample_summary(values)
    array = np.asarray(values, dtype=np.float64)
    nonzero = array[array != 0.0]
    positive = int(np.count_nonzero(nonzero > 0.0))
    sign_p = (
        1.0
        if len(nonzero) == 0
        else float(
            binomtest(positive, n=len(nonzero), p=0.5, alternative="two-sided").pvalue
        )
    )

    if len(array) > 1 and float(array.std(ddof=1)) > 0.0:
        degrees_freedom = len(array) - 1
        standard_error = float(array.std(ddof=1) / math.sqrt(len(array)))
        critical = float(student_t.ppf(0.975, degrees_freedom))
        t_statistic = float(array.mean() / standard_error)
        t_p_value = float(2.0 * student_t.sf(abs(t_statistic), degrees_freedom))
        t_interval = [
            float(array.mean() - critical * standard_error),
            float(array.mean() + critical * standard_error),
        ]
    else:
        degrees_freedom = max(0, len(array) - 1)
        standard_error = 0.0
        t_statistic = math.inf if array.mean() != 0.0 else 0.0
        t_p_value = 0.0 if array.mean() != 0.0 else 1.0
        t_interval = [float(array.mean()), float(array.mean())]

    return {
        **summary,
        "positive_seed_gains": positive,
        "nonzero_seed_gains": int(len(nonzero)),
        "exact_two_sided_sign_test_p": sign_p,
        "exploratory_parametric_sensitivity": {
            "warning": (
                "Only three seeds; the normality assumption cannot be checked. "
                "This t analysis is exploratory, not the primary inference."
            ),
            "degrees_of_freedom": degrees_freedom,
            "standard_error": standard_error,
            "t_statistic": t_statistic,
            "two_sided_p_value": t_p_value,
            "confidence_level": CONFIDENCE_LEVEL,
            "ci_lower": t_interval[0],
            "ci_upper": t_interval[1],
        },
    }


def paired_class_outcomes(
    seed: int,
    gold: np.ndarray,
    baseline: np.ndarray,
    candidate: np.ndarray,
    baseline_metrics: dict[str, Any],
    candidate_metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    baseline_correct = baseline == gold
    candidate_correct = candidate == gold
    rows = []
    for label_id, label_name in zip(LABEL_IDS, LABEL_NAMES):
        mask = gold == label_id
        support = int(mask.sum())
        corrected = int(np.sum(mask & ~baseline_correct & candidate_correct))
        regressed = int(np.sum(mask & baseline_correct & ~candidate_correct))
        rows.append(
            {
                "seed": seed,
                "class": label_name,
                "support": support,
                "baseline_f1": baseline_metrics["class_f1"][label_id],
                "parallel_f1": candidate_metrics["class_f1"][label_id],
                "f1_change": (
                    candidate_metrics["class_f1"][label_id]
                    - baseline_metrics["class_f1"][label_id]
                ),
                "corrected": corrected,
                "regressed": regressed,
                "net_additional_correct": corrected - regressed,
                "correction_rate": corrected / support,
                "regression_rate": regressed / support,
            }
        )
    return rows


def validate_existing_summary(
    individual_rows: list[dict[str, Any]], aggregate: dict[str, Any]
) -> str:
    if not SUMMARY_FILE.is_file():
        return "not found; analysis proceeded from prediction files"
    saved = json.loads(SUMMARY_FILE.read_text(encoding="utf-8"))
    if tuple(int(seed) for seed in saved.get("seeds", [])) != SEEDS:
        raise RuntimeError(
            f"Unexpected seed list in {SUMMARY_FILE}: {saved.get('seeds')}"
        )
    indexed = {
        (int(row["seed"]), str(row["method"])): row
        for row in saved.get("individual_runs", [])
    }
    for row in individual_rows:
        key = (row["seed"], row["method"])
        if key not in indexed:
            raise RuntimeError(f"Missing {key} in {SUMMARY_FILE}")
        for metric in METRICS:
            assert_close(
                row[metric],
                float(indexed[key][metric]),
                f"multiseed summary {key} {metric}",
            )
    saved_aggregate = saved.get("aggregate", {})
    for method in ("baseline", "parallel_consistency"):
        for metric in METRICS:
            for statistic in ("mean", "sample_std"):
                assert_close(
                    aggregate[method][metric][statistic],
                    float(saved_aggregate[method][metric][statistic]),
                    f"summary aggregate {method} {metric} {statistic}",
                )
    return "verified"


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_mean_sd(
    summary: dict[str, Any], scale: float = 100.0, signed: bool = False
) -> str:
    mean_format = "+.2f" if signed else ".2f"
    return (
        f"{scale * summary['mean']:{mean_format}} ± "
        f"{scale * summary['sample_std']:.2f}"
    )


def create_main_table_files(aggregate: dict[str, Any]) -> None:
    table_rows = []
    for method, display in (
        ("baseline", "Strict zero-shot baseline"),
        ("parallel_consistency", "Parallel consistency"),
        ("paired_change", "Paired improvement"),
    ):
        table_rows.append(
            {
                "method": display,
                **{
                    metric: format_mean_sd(
                        aggregate[method][metric], signed=method == "paired_change"
                    )
                    for metric in METRICS
                },
            }
        )
    write_csv(
        OUTPUT_DIR / "main_results_table.csv",
        table_rows,
        ["method", *METRICS],
    )

    latex_lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Method & Accuracy (\%) & Macro-F1 (\%) & Weighted-F1 (\%) \\",
        r"\midrule",
    ]
    for row in table_rows:
        values = [row[metric].replace("±", r"$\pm$") for metric in METRICS]
        latex_lines.append(
            f"{row['method']} & {values[0]} & {values[1]} & {values[2]} \\\\"
        )
    latex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            "% Mean $\\pm$ sample SD over matched seeds 42, 13, and 100.",
        ]
    )
    (OUTPUT_DIR / "main_results_table.tex").write_text(
        "\n".join(latex_lines) + "\n", encoding="utf-8"
    )


def create_figures(
    per_seed: list[dict[str, Any]],
    aggregate: dict[str, Any],
    aggregate_item_inference: dict[str, Any],
) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        return [f"Figures skipped because Matplotlib is unavailable: {error}"]

    colors = {42: "#0072B2", 13: "#E69F00", 100: "#009E73"}
    metric_titles = {"accuracy": "Accuracy", "macro_f1": "Macro-F1"}
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), constrained_layout=True)
    for axis, metric in zip(axes, ("accuracy", "macro_f1")):
        for row in per_seed:
            values = [100 * row[f"baseline_{metric}"], 100 * row[f"parallel_{metric}"]]
            axis.plot(
                [0, 1],
                values,
                marker="o",
                linewidth=1.8,
                markersize=6,
                color=colors[row["seed"]],
                alpha=0.9,
                label=f"Seed {row['seed']}",
            )
        means = [
            100 * aggregate["baseline"][metric]["mean"],
            100 * aggregate["parallel_consistency"][metric]["mean"],
        ]
        standard_deviations = [
            100 * aggregate["baseline"][metric]["sample_std"],
            100 * aggregate["parallel_consistency"][metric]["sample_std"],
        ]
        axis.plot(
            [0, 1], means, color="black", linewidth=2.6, linestyle="--", zorder=5
        )
        axis.errorbar(
            [0, 1],
            means,
            yerr=standard_deviations,
            fmt="D",
            color="black",
            capsize=5,
            markersize=7,
            linewidth=1.8,
            label="Mean ± sample SD",
            zorder=6,
        )
        axis.set_xticks([0, 1], ["Baseline", "Parallel\nconsistency"])
        axis.set_ylabel(f"{metric_titles[metric]} (%)")
        axis.set_title(metric_titles[metric])
        axis.grid(axis="y", alpha=0.25)
        for spine_name in ("top", "right"):
            axis.spines[spine_name].set_visible(False)
        gain = 100 * aggregate["paired_change"][metric]["mean"]
        axis.text(
            0.5,
            0.02,
            f"Mean paired gain: {gain:+.2f} pp",
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            fontsize=9.5,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    figure.suptitle("Arabic XNLI performance across matched training seeds", y=1.04)
    figure.savefig(OUTPUT_DIR / "paired_seed_results.png", dpi=300, bbox_inches="tight")
    figure.savefig(OUTPUT_DIR / "paired_seed_results.pdf", bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), constrained_layout=True)
    row_labels = [f"Seed {seed}" for seed in SEEDS] + ["Fixed-seed mean"]
    y_positions = np.arange(len(row_labels))[::-1]
    for axis, metric in zip(axes, ("accuracy", "macro_f1")):
        points = [100 * row[f"{metric}_change"] for row in per_seed]
        lowers = [100 * row[f"{metric}_ci_lower"] for row in per_seed]
        uppers = [100 * row[f"{metric}_ci_upper"] for row in per_seed]
        aggregate_item = aggregate_item_inference[metric]
        points.append(100 * aggregate_item["observed_difference"])
        lowers.append(100 * aggregate_item["ci_lower"])
        uppers.append(100 * aggregate_item["ci_upper"])
        for index, (point, lower, upper) in enumerate(zip(points, lowers, uppers)):
            color = "black" if index == len(points) - 1 else colors[SEEDS[index]]
            marker = "D" if index == len(points) - 1 else "o"
            axis.errorbar(
                point,
                y_positions[index],
                xerr=[[point - lower], [upper - point]],
                fmt=marker,
                color=color,
                capsize=4,
                markersize=7,
                linewidth=1.8,
            )
        axis.axvline(0.0, color="#666666", linewidth=1.2, linestyle=":")
        axis.set_yticks(y_positions, row_labels)
        axis.set_xlabel("Parallel consistency − baseline (percentage points)")
        axis.set_title(metric_titles[metric])
        axis.grid(axis="x", alpha=0.25)
        for spine_name in ("top", "right"):
            axis.spines[spine_name].set_visible(False)
    figure.suptitle(
        "Gold-stratified paired item-level 95% intervals (conditional on trained seeds)",
        y=1.03,
    )
    figure.savefig(OUTPUT_DIR / "paired_gain_intervals.png", dpi=300, bbox_inches="tight")
    figure.savefig(OUTPUT_DIR / "paired_gain_intervals.pdf", bbox_inches="tight")
    plt.close(figure)
    return []


def build_markdown_report(
    per_seed: list[dict[str, Any]],
    aggregate: dict[str, Any],
    aggregate_item_inference: dict[str, Any],
    analysis_settings: dict[str, Any],
) -> str:
    accuracy_change = aggregate["paired_change"]["accuracy"]
    macro_change = aggregate["paired_change"]["macro_f1"]
    lines = [
        "# Multi-seed Arabic XNLI final analysis",
        "",
        "## Main result",
        "",
        "| Method | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |",
        "|---|---:|---:|---:|",
    ]
    for method, display in (
        ("baseline", "Strict zero-shot baseline"),
        ("parallel_consistency", "Parallel consistency"),
        ("paired_change", "Paired improvement"),
    ):
        lines.append(
            "| "
            + display
            + " | "
            + " | ".join(
                format_mean_sd(
                    aggregate[method][metric], signed=method == "paired_change"
                )
                for metric in METRICS
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Values are mean ± sample SD over matched seeds 42, 13, and 100. "
            "Paired differences were calculated within each seed.",
            "",
            "Accuracy improved in every run: "
            + ", ".join(
                f"seed {row['seed']} {100 * row['accuracy_change']:+.2f} pp"
                for row in per_seed
            )
            + ".",
            "",
            "## Per-seed paired results",
            "",
            "| Seed | Baseline Acc. | Parallel Acc. | Δ Acc. (95% CI) | "
            "Baseline Macro-F1 | Parallel Macro-F1 | Δ Macro-F1 (95% CI) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in per_seed:
        lines.append(
            f"| {row['seed']} | {100 * row['baseline_accuracy']:.2f} | "
            f"{100 * row['parallel_accuracy']:.2f} | "
            f"{100 * row['accuracy_change']:+.2f} "
            f"[{100 * row['accuracy_ci_lower']:+.2f}, "
            f"{100 * row['accuracy_ci_upper']:+.2f}] | "
            f"{100 * row['baseline_macro_f1']:.2f} | "
            f"{100 * row['parallel_macro_f1']:.2f} | "
            f"{100 * row['macro_f1_change']:+.2f} "
            f"[{100 * row['macro_f1_ci_lower']:+.2f}, "
            f"{100 * row['macro_f1_ci_upper']:+.2f}] |"
        )

    lines.extend(
        [
            "",
            "### Paired tests within each seed",
            "",
            "| Seed | Baseline-only correct | Parallel-only correct | "
            "McNemar p (Holm) | Macro-F1 randomization p (Holm) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in per_seed:
        lines.append(
            f"| {row['seed']} | {row['baseline_only_correct']} | "
            f"{row['parallel_only_correct']} | {row['mcnemar_holm_p']:.6g} | "
            f"{row['macro_f1_randomization_holm_p']:.6g} |"
        )

    aggregate_accuracy = aggregate_item_inference["accuracy"]
    aggregate_macro = aggregate_item_inference["macro_f1"]
    lines.extend(
        [
            "",
            "## Inference scope",
            "",
            "The gold-stratified item-clustered analysis resamples each Arabic test "
            "item once within its gold class and reuses that sampled item across all "
            "three seed pairs. It therefore conditions on the fixed balanced class "
            "mix and "
            "preserves dependence created by evaluating every seed on the same "
            "5,010 examples; the 15,030 seed-item predictions are not treated as "
            "independent.",
            "",
            f"- Conditional mean accuracy gain: {100 * aggregate_accuracy['observed_difference']:+.2f} "
            f"pp; 95% item-clustered CI "
            f"[{100 * aggregate_accuracy['ci_lower']:+.2f}, "
            f"{100 * aggregate_accuracy['ci_upper']:+.2f}]; paired-randomization "
            f"Holm-adjusted p={aggregate_accuracy['randomization_holm_p_value']:.6g}.",
            f"- Conditional mean Macro-F1 gain: {100 * aggregate_macro['observed_difference']:+.2f} "
            f"pp; 95% item-clustered CI "
            f"[{100 * aggregate_macro['ci_lower']:+.2f}, "
            f"{100 * aggregate_macro['ci_upper']:+.2f}]; paired-randomization "
            f"Holm-adjusted p={aggregate_macro['randomization_holm_p_value']:.6g}.",
            "",
            "These item-level results are conditional on the three trained seed "
            "pairs. Across training seeds, all three gains were positive, but the "
            f"two-sided exact sign-test p-value is "
            f"{accuracy_change['seed_level_inference']['exact_two_sided_sign_test_p']:.2f}. "
            "With n=3, seed-level uncertainty is therefore reported descriptively; "
            "we do not claim distribution-free statistical significance across seeds.",
            "",
            "This is a post-hoc analysis and its intervals and p-values do not adjust "
            "for the earlier family of method and threshold experiments. Seed 42 was "
            "the initial development result; seeds 13 and 100 are fixed-configuration "
            "robustness replications. This distinction limits confirmatory claims but "
            "does not change the reported fixed-model paired effects.",
            "",
            "## Report-ready wording",
            "",
            (
                "Across three matched training seeds (42, 13, and 100), the strict "
                f"zero-shot baseline achieved {format_mean_sd(aggregate['baseline']['accuracy'])}% "
                f"accuracy and {format_mean_sd(aggregate['baseline']['macro_f1'])}% "
                "Macro-F1. Parallel consistency improved performance to "
                f"{format_mean_sd(aggregate['parallel_consistency']['accuracy'])}% "
                f"accuracy and {format_mean_sd(aggregate['parallel_consistency']['macro_f1'])}% "
                "Macro-F1. Computing differences within each matched seed yielded "
                f"average gains of {format_mean_sd(accuracy_change, signed=True)} "
                "percentage points in accuracy and "
                f"{format_mean_sd(macro_change, signed=True)} points in Macro-F1. "
                "Performance improved for every evaluated seed. Arabic labels were "
                "not used for training or checkpoint selection; checkpoints were "
                "selected using labeled English validation data. Because only three "
                "seeds were evaluated, seed-to-seed uncertainty is interpreted "
                "descriptively."
            ),
            "",
            "## Analysis settings",
            "",
            f"- Stratified paired-bootstrap resamples: {analysis_settings['bootstrap_samples']:,}",
            f"- Paired-randomization samples: {analysis_settings['permutation_samples']:,}",
            f"- Analysis RNG seed: {analysis_settings['random_seed']}",
            "- Accuracy test per seed: exact McNemar, Holm-adjusted across 3 seeds",
            "- Macro-F1 test per seed: paired randomization, Holm-adjusted across 3 seeds",
            "- Confidence intervals: percentile paired bootstrap stratified by gold class",
            "",
        ]
    )
    return "\n".join(lines)


def run_self_test() -> None:
    gold = np.asarray([0, 0, 1, 1, 2, 2] * 4, dtype=np.int8)
    baseline = np.asarray([0, 1, 1, 2, 2, 0] * 4, dtype=np.int8)
    candidate = np.asarray([0, 0, 1, 1, 2, 1] * 4, dtype=np.int8)
    baseline_metrics = calculate_metrics(gold, baseline)
    candidate_metrics = calculate_metrics(gold, candidate)
    assert candidate_metrics["accuracy"] > baseline_metrics["accuracy"]
    bootstrap = paired_stratified_bootstrap(gold, baseline, candidate, 200, 7)
    assert bootstrap["accuracy"].shape == (200,)
    permutation = paired_randomization(gold, baseline, candidate, 200, 7)
    assert permutation["macro_f1"].shape == (200,)
    baselines = np.vstack((baseline, np.roll(baseline, 1)))
    candidates = np.vstack((candidate, np.roll(candidate, 1)))
    clustered = clustered_multiseed_bootstrap(gold, baselines, candidates, 100, 9)
    assert clustered["accuracy"].shape == (100,)
    randomized = clustered_multiseed_randomization(
        gold, baselines, candidates, 100, 9
    )
    assert randomized["macro_f1"].shape == (100,)
    print("Self-test passed.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze the completed three-seed Arabic XNLI experiments."
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=DEFAULT_BOOTSTRAP_SAMPLES,
        help=f"Paired bootstrap samples (default: {DEFAULT_BOOTSTRAP_SAMPLES}).",
    )
    parser.add_argument(
        "--permutation-samples",
        type=int,
        default=DEFAULT_PERMUTATION_SAMPLES,
        help=f"Paired-randomization samples (default: {DEFAULT_PERMUTATION_SAMPLES}).",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Analysis RNG seed (default: {DEFAULT_RANDOM_SEED}).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run an internal synthetic-data test and exit.",
    )
    args = parser.parse_args()
    if args.bootstrap_samples < 1 or args.permutation_samples < 1:
        parser.error("Sample counts must be positive integers.")
    return args


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    print("=== Final multi-seed Arabic XNLI analysis ===")
    print("Seeds:", ", ".join(map(str, SEEDS)))
    print("Loading and validating six prediction files...")
    loaded = load_all_predictions()
    gold = validate_alignment(loaded)
    validate_against_canonical_test(loaded, gold)
    print(f"Canonical alignment verified for {len(gold)} Arabic test examples.")

    individual_rows: list[dict[str, Any]] = []
    calculated: dict[int, dict[str, dict[str, Any]]] = {}
    baselines = []
    candidates = []
    for seed in SEEDS:
        calculated[seed] = {}
        for method in ("baseline", "parallel_consistency"):
            prediction = loaded[seed][method]["predicted"]
            result = calculate_metrics(gold, prediction)
            validate_saved_metrics(seed, method, result)
            calculated[seed][method] = result
            individual_rows.append(
                {
                    "seed": seed,
                    "method": method,
                    **{metric: result[metric] for metric in METRICS},
                }
            )
        baselines.append(loaded[seed]["baseline"]["predicted"])
        candidates.append(loaded[seed]["parallel_consistency"]["predicted"])
    baseline_array = np.stack(baselines)
    candidate_array = np.stack(candidates)

    aggregate: dict[str, Any] = {}
    for method in ("baseline", "parallel_consistency"):
        aggregate[method] = {
            metric: sample_summary(
                row[metric] for row in individual_rows if row["method"] == method
            )
            for metric in METRICS
        }

    per_seed: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    raw_accuracy_p: dict[str, float] = {}
    raw_macro_p: dict[str, float] = {}
    print(
        f"Running {args.bootstrap_samples:,} stratified paired-bootstrap and "
        f"{args.permutation_samples:,} paired-randomization samples per seed..."
    )
    for position, seed in enumerate(SEEDS):
        baseline = baseline_array[position]
        candidate = candidate_array[position]
        baseline_metrics = calculated[seed]["baseline"]
        candidate_metrics = calculated[seed]["parallel_consistency"]
        observed = {
            metric: candidate_metrics[metric] - baseline_metrics[metric]
            for metric in METRICS
        }
        bootstrap = paired_stratified_bootstrap(
            gold,
            baseline,
            candidate,
            args.bootstrap_samples,
            args.random_seed + 100 * position,
        )
        randomization = paired_randomization(
            gold,
            baseline,
            candidate,
            args.permutation_samples,
            args.random_seed + 100 * position + 1,
        )
        mcnemar = exact_mcnemar(gold, baseline, candidate)
        raw_accuracy_p[str(seed)] = float(mcnemar["raw_p_value"])
        raw_macro_p[str(seed)] = randomization_p_value(
            randomization["macro_f1"], observed["macro_f1"]
        )
        bootstrap_summaries = {
            metric: bootstrap_summary(bootstrap[metric], observed[metric])
            for metric in METRICS
        }
        row = {
            "seed": seed,
            **{f"baseline_{metric}": baseline_metrics[metric] for metric in METRICS},
            **{f"parallel_{metric}": candidate_metrics[metric] for metric in METRICS},
            **{f"{metric}_change": observed[metric] for metric in METRICS},
            **{
                f"{metric}_ci_lower": bootstrap_summaries[metric]["ci_lower"]
                for metric in METRICS
            },
            **{
                f"{metric}_ci_upper": bootstrap_summaries[metric]["ci_upper"]
                for metric in METRICS
            },
            **mcnemar,
            "macro_f1_randomization_raw_p": raw_macro_p[str(seed)],
        }
        per_seed.append(row)
        class_rows.extend(
            paired_class_outcomes(
                seed,
                gold,
                baseline,
                candidate,
                baseline_metrics,
                candidate_metrics,
            )
        )
        print(
            f"  seed {seed}: accuracy {baseline_metrics['accuracy']:.4f} -> "
            f"{candidate_metrics['accuracy']:.4f} "
            f"({observed['accuracy']:+.4f})"
        )

    adjusted_accuracy_p = holm_adjust(raw_accuracy_p)
    adjusted_macro_p = holm_adjust(raw_macro_p)
    for row in per_seed:
        key = str(row["seed"])
        row["mcnemar_holm_p"] = adjusted_accuracy_p[key]
        row["mcnemar_significant_holm_0_05"] = adjusted_accuracy_p[key] <= ALPHA
        row["macro_f1_randomization_holm_p"] = adjusted_macro_p[key]
        row["macro_f1_significant_holm_0_05"] = adjusted_macro_p[key] <= ALPHA

    aggregate["paired_change"] = {}
    for metric in METRICS:
        values = [row[f"{metric}_change"] for row in per_seed]
        aggregate["paired_change"][metric] = {
            **sample_summary(values),
            "seed_level_inference": seed_level_inference(values),
        }

    print(
        f"Running fixed-three-seed item-clustered analysis with "
        f"{args.bootstrap_samples:,} bootstrap and "
        f"{args.permutation_samples:,} randomization samples..."
    )
    clustered_bootstrap = clustered_multiseed_bootstrap(
        gold,
        baseline_array,
        candidate_array,
        args.bootstrap_samples,
        args.random_seed + 1_000,
    )
    clustered_randomization = clustered_multiseed_randomization(
        gold,
        baseline_array,
        candidate_array,
        args.permutation_samples,
        args.random_seed + 1_001,
    )
    aggregate_item_inference: dict[str, Any] = {}
    for metric in METRICS:
        observed = aggregate["paired_change"][metric]["mean"]
        aggregate_item_inference[metric] = {
            **bootstrap_summary(clustered_bootstrap[metric], observed),
            "randomization_samples": args.permutation_samples,
            "randomization_p_value": randomization_p_value(
                clustered_randomization[metric], observed
            ),
        }
    aggregate_adjusted_p = holm_adjust(
        {
            metric: aggregate_item_inference[metric]["randomization_p_value"]
            for metric in ("accuracy", "macro_f1")
        }
    )
    for metric in ("accuracy", "macro_f1"):
        adjusted_p = aggregate_adjusted_p[metric]
        aggregate_item_inference[metric]["randomization_holm_p_value"] = adjusted_p
        aggregate_item_inference[metric]["significant_holm_0_05"] = (
            adjusted_p <= ALPHA
        )

    summary_validation = validate_existing_summary(individual_rows, aggregate)
    print("Existing multi-seed summary:", summary_validation)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis_settings = {
        "seeds": list(SEEDS),
        "test_examples": len(gold),
        "bootstrap_samples": args.bootstrap_samples,
        "permutation_samples": args.permutation_samples,
        "random_seed": args.random_seed,
        "confidence_level": CONFIDENCE_LEVEL,
        "familywise_alpha": ALPHA,
        "bootstrap": "paired and stratified by gold class",
        "aggregate_resampling": (
            "one resampled/swap decision per test item, shared across seed pairs"
        ),
        "aggregate_randomization_correction": (
            "Holm across the Accuracy and Macro-F1 aggregate outcomes"
        ),
    }
    output = {
        "analysis": "matched multi-seed baseline vs parallel consistency",
        "protocol": {
            "training_and_selection": (
                "Arabic labels were not used for training or checkpoint selection; "
                "checkpoint selection used labeled English validation data."
            ),
            "inference_scope": (
                "Item-level paired inference is conditional on seeds 42, 13, and "
                "100. Across-seed inference is descriptive because n=3."
            ),
            "post_hoc_scope": (
                "The analysis does not adjust for earlier method/threshold searches. "
                "Seed 42 was the initial development result; seeds 13 and 100 are "
                "fixed-configuration robustness replications."
            ),
            "independence_warning": (
                "The repeated 5,010-item test predictions across seeds were not "
                "treated as 15,030 independent observations."
            ),
        },
        "settings": analysis_settings,
        "alignment": {
            "status": "verified",
            "canonical_dataset": str(CANONICAL_DATA),
            "existing_summary": summary_validation,
        },
        "individual_runs": individual_rows,
        "per_seed_paired_analysis": per_seed,
        "aggregate": aggregate,
        "fixed_seed_item_clustered_inference": aggregate_item_inference,
        "per_seed_class_outcomes": class_rows,
    }
    (OUTPUT_DIR / "multiseed_statistical_analysis.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    per_seed_fields = [
        "seed",
        *[f"baseline_{metric}" for metric in METRICS],
        *[f"parallel_{metric}" for metric in METRICS],
        *[f"{metric}_change" for metric in METRICS],
        *[f"{metric}_ci_lower" for metric in METRICS],
        *[f"{metric}_ci_upper" for metric in METRICS],
        "both_correct",
        "both_wrong",
        "baseline_only_correct",
        "parallel_only_correct",
        "discordant_pairs",
        "raw_p_value",
        "mcnemar_holm_p",
        "mcnemar_significant_holm_0_05",
        "macro_f1_randomization_raw_p",
        "macro_f1_randomization_holm_p",
        "macro_f1_significant_holm_0_05",
    ]
    write_csv(OUTPUT_DIR / "per_seed_paired_tests.csv", per_seed, per_seed_fields)
    write_csv(
        OUTPUT_DIR / "per_seed_class_outcomes.csv",
        class_rows,
        [
            "seed",
            "class",
            "support",
            "baseline_f1",
            "parallel_f1",
            "f1_change",
            "corrected",
            "regressed",
            "net_additional_correct",
            "correction_rate",
            "regression_rate",
        ],
    )

    class_summary_rows = []
    for label_name in LABEL_NAMES:
        selected = [row for row in class_rows if row["class"] == label_name]
        summary_row: dict[str, Any] = {"class": label_name, "seeds": len(selected)}
        for key in (
            "baseline_f1",
            "parallel_f1",
            "f1_change",
            "corrected",
            "regressed",
            "net_additional_correct",
            "correction_rate",
            "regression_rate",
        ):
            item = sample_summary(row[key] for row in selected)
            summary_row[f"{key}_mean"] = item["mean"]
            summary_row[f"{key}_sample_std"] = item["sample_std"]
        class_summary_rows.append(summary_row)
    class_summary_fields = ["class", "seeds"]
    for key in (
        "baseline_f1",
        "parallel_f1",
        "f1_change",
        "corrected",
        "regressed",
        "net_additional_correct",
        "correction_rate",
        "regression_rate",
    ):
        class_summary_fields.extend((f"{key}_mean", f"{key}_sample_std"))
    write_csv(
        OUTPUT_DIR / "aggregate_per_class_summary.csv",
        class_summary_rows,
        class_summary_fields,
    )

    aggregate_rows = []
    for method in ("baseline", "parallel_consistency", "paired_change"):
        for metric in METRICS:
            item = aggregate[method][metric]
            aggregate_rows.append(
                {
                    "method_or_comparison": method,
                    "metric": metric,
                    "n_seeds": item["n"],
                    "mean": item["mean"],
                    "sample_std": item["sample_std"],
                    "minimum": item["minimum"],
                    "maximum": item["maximum"],
                }
            )
    write_csv(
        OUTPUT_DIR / "aggregate_results.csv",
        aggregate_rows,
        [
            "method_or_comparison",
            "metric",
            "n_seeds",
            "mean",
            "sample_std",
            "minimum",
            "maximum",
        ],
    )
    create_main_table_files(aggregate)
    figure_warnings = create_figures(per_seed, aggregate, aggregate_item_inference)
    report = build_markdown_report(
        per_seed, aggregate, aggregate_item_inference, analysis_settings
    )
    if figure_warnings:
        report += "\n## Figure warnings\n\n" + "\n".join(
            f"- {warning}" for warning in figure_warnings
        ) + "\n"
    (OUTPUT_DIR / "final_results_report.md").write_text(report, encoding="utf-8")
    plain_report = "\n".join(
        line.lstrip("#").lstrip() if line.startswith("#") else line
        for line in report.splitlines()
    )
    (OUTPUT_DIR / "multiseed_statistical_report.txt").write_text(
        plain_report.replace("**", "") + "\n",
        encoding="utf-8",
    )

    print("\n=== Final multi-seed result ===")
    for method, display in (
        ("baseline", "Baseline"),
        ("parallel_consistency", "Parallel consistency"),
    ):
        print(
            f"{display} accuracy: "
            f"{aggregate[method]['accuracy']['mean']:.6f} ± "
            f"{aggregate[method]['accuracy']['sample_std']:.6f}"
        )
        print(
            f"{display} Macro-F1: "
            f"{aggregate[method]['macro_f1']['mean']:.6f} ± "
            f"{aggregate[method]['macro_f1']['sample_std']:.6f}"
        )
    print(
        "Paired accuracy gain: "
        f"{aggregate['paired_change']['accuracy']['mean']:+.6f} ± "
        f"{aggregate['paired_change']['accuracy']['sample_std']:.6f}"
    )
    print(
        "Paired Macro-F1 gain: "
        f"{aggregate['paired_change']['macro_f1']['mean']:+.6f} ± "
        f"{aggregate['paired_change']['macro_f1']['sample_std']:.6f}"
    )
    print(
        "Seed-level exact sign-test p (accuracy): "
        f"{aggregate['paired_change']['accuracy']['seed_level_inference']['exact_two_sided_sign_test_p']:.6f}"
    )
    print(
        "Interpretation: all three matched seeds improved; n=3 supports a "
        "descriptive robustness claim, not distribution-free significance across seeds."
    )
    print("Saved analysis:", OUTPUT_DIR.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}")
        raise SystemExit(1)
