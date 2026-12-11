"""Run and summarize the matched English-only control for seeds 42, 13, 100."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
SRC_DIR = PROJECT_ROOT / "src"
if not (SRC_DIR / "train_parallel_english_control.py").is_file():
    SRC_DIR = SCRIPT_DIR
CONTROL_SCRIPT = SRC_DIR / "train_parallel_english_control.py"
SUMMARY_DIR = PROJECT_ROOT / "results/parallel_english_control_multiseed"
DEFAULT_SEEDS = (42, 13, 100)
_CANONICAL_TEST: list[dict[str, Any]] | None = None


def canonical_test() -> list[dict[str, Any]]:
    global _CANONICAL_TEST
    if _CANONICAL_TEST is None:
        from datasets import load_from_disk

        path = PROJECT_ROOT / "data/processed/xnli_zero_shot"
        data = load_from_disk(str(path))
        if "test" not in data or len(data["test"]) != 5_010:
            raise RuntimeError(f"Expected 5,010 canonical Arabic test rows: {path}")
        _CANONICAL_TEST = list(data["test"])
    return _CANONICAL_TEST


def parse_seeds() -> tuple[int, ...]:
    raw = os.environ.get("CONTROL_SEEDS", ",".join(map(str, DEFAULT_SEEDS)))
    try:
        seeds = tuple(int(value.strip()) for value in raw.split(",") if value.strip())
    except ValueError as error:
        raise ValueError("CONTROL_SEEDS must contain comma-separated integers.") from error
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"CONTROL_SEEDS must contain unique seeds: {seeds}")
    return seeds


def suffix(seed: int) -> str:
    return "" if seed == 42 else f"_seed{seed}"


def metric_path(seed: int, method: str) -> Path:
    run_suffix = suffix(seed)
    directories = {
        "baseline": f"xlmr_zero_shot_baseline{run_suffix}",
        "english_control": f"xlmr_parallel_english_control{run_suffix}",
        "parallel_consistency": f"xlmr_parallel_consistency{run_suffix}",
    }
    return PROJECT_ROOT / "results" / directories[method] / "arabic_test_metrics.json"


def result_dir(seed: int, method: str) -> Path:
    return metric_path(seed, method).parent


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing JSON artifact: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return payload


def validate_prediction_file(path: Path) -> tuple[list[int], list[int]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing prediction file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 5_010:
        raise RuntimeError(f"Expected 5,010 prediction rows in {path}; got {len(rows)}")
    gold_key = next((key for key in ("gold_label_id", "gold_id") if key in rows[0]), None)
    prediction_key = next(
        (key for key in ("predicted_label_id", "predicted_id") if key in rows[0]), None
    )
    if gold_key is None or prediction_key is None:
        raise RuntimeError(f"Prediction label columns missing in {path}")
    indexed = "example_index" in rows[0]
    has_text = {"premise", "hypothesis"}.issubset(rows[0])
    if not indexed and not has_text:
        raise RuntimeError(f"Need example_index or both text columns in {path}")
    indices = [int(row["example_index"]) for row in rows] if indexed else list(range(5_010))
    gold = [int(row[gold_key]) for row in rows]
    predicted = [int(row[prediction_key]) for row in rows]
    if indices != list(range(5_010)):
        raise RuntimeError(f"Non-canonical example order in {path}")
    if any(label not in (0, 1, 2) for label in gold + predicted):
        raise RuntimeError(f"Invalid labels in {path}")
    canonical = canonical_test()
    if gold != [int(row["label"]) for row in canonical]:
        raise RuntimeError(f"Gold-label order differs from the canonical test: {path}")
    if has_text:
        for index, (row, expected) in enumerate(zip(rows, canonical)):
            if any(row[key] != expected[key] for key in ("premise", "hypothesis")):
                raise RuntimeError(f"Canonical text mismatch at row {index}: {path}")
    # Historical index-only files cannot prove text identity; their verification
    # is limited to sequential IDs and canonical gold-label order.
    return gold, predicted


def verify_metrics_against_predictions(path: Path) -> None:
    from sklearn.metrics import accuracy_score, f1_score

    gold, predicted = validate_prediction_file(path.parent / "arabic_test_predictions.csv")
    expected = {
        "accuracy": float(accuracy_score(gold, predicted)),
        "macro_f1": float(f1_score(gold, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(gold, predicted, labels=[0, 1, 2], average="weighted", zero_division=0)),
    }
    recorded = load_metrics(path)
    for key in expected:
        if not math.isfinite(recorded[key]) or abs(expected[key] - recorded[key]) > 1e-6:
            raise RuntimeError(f"Saved {key} disagrees with predictions: {path}")


def validate_reference(seed: int, method: str) -> None:
    expected_methods = {
        "baseline": "strict_zero_shot_baseline",
        "parallel_consistency": "cross_lingual_consistency_distillation",
    }
    metrics_path = metric_path(seed, method)
    metrics = load_json(metrics_path)
    recorded_seed = metrics.get("experiment_seed")
    recorded_method = metrics.get("method")
    if recorded_seed is not None and int(recorded_seed) != seed:
        raise RuntimeError(f"Seed mismatch in {metrics_path}")
    if recorded_method is not None and recorded_method != expected_methods[method]:
        raise RuntimeError(f"Method mismatch in {metrics_path}")
    if seed != 42 and (recorded_seed is None or recorded_method is None):
        raise RuntimeError(
            f"Non-legacy seed {seed} lacks identity fields for {method}."
        )
    config = load_json(result_dir(seed, method) / "experiment_config.json")
    if "seed" in config and int(config["seed"]) != seed:
        raise RuntimeError(f"Reference configuration seed mismatch: {method}, {seed}")
    if method == "parallel_consistency" and int(config.get("data_selection_seed", 42)) != 42:
        raise RuntimeError(f"Reference selection seed is not 42: seed {seed}")
    verify_metrics_against_predictions(metrics_path)


def validate_control(seed: int) -> str:
    directory = result_dir(seed, "english_control")
    metrics_path = directory / "arabic_test_metrics.json"
    config_path = directory / "experiment_config.json"
    predictions_path = directory / "arabic_test_predictions.csv"
    marker_path = directory / "run_complete.json"
    manifest_path = (
        PROJECT_ROOT
        / "models"
        / f"xlmr_parallel_english_control{suffix(seed)}"
        / "run_manifest.json"
    )
    metrics = load_json(metrics_path)
    config = load_json(config_path)
    marker = load_json(marker_path)
    manifest = load_json(manifest_path)
    expected_method = "matched_english_only_continued_training"
    identities = (
        ("metrics", metrics, metrics.get("experiment_seed")),
        ("config", config, config.get("seed")),
        ("marker", marker, marker.get("seed")),
        ("manifest", manifest, manifest.get("seed")),
    )
    for name, payload, recorded_seed in identities:
        if payload.get("method") != expected_method:
            raise RuntimeError(f"Control method mismatch in {name}, seed {seed}")
        if recorded_seed is None or int(recorded_seed) != seed:
            raise RuntimeError(f"Control seed mismatch in {name}, seed {seed}")
    if int(config.get("data_selection_seed", -1)) != 42:
        raise RuntimeError(f"Control selection seed mismatch for seed {seed}")
    if int(marker.get("data_selection_seed", -1)) != 42:
        raise RuntimeError(f"Control marker selection seed mismatch for seed {seed}")
    if marker.get("run_manifest_sha256") != file_sha256(manifest_path):
        raise RuntimeError(f"Control manifest hash mismatch for seed {seed}")
    artifacts = marker.get("artifacts_sha256", {})
    for filename, path in (
        ("experiment_config.json", config_path),
        ("arabic_test_metrics.json", metrics_path),
        ("arabic_test_predictions.csv", predictions_path),
    ):
        if artifacts.get(filename) != file_sha256(path):
            raise RuntimeError(f"Control artifact hash mismatch: {path}")
    verify_metrics_against_predictions(metrics_path)
    subset_hash = config.get("selected_source_indices_sha256")
    if not isinstance(subset_hash, str) or len(subset_hash) != 64:
        raise RuntimeError(f"Missing selected-index fingerprint for seed {seed}")
    return subset_hash


def validate_alignment(seed: int) -> None:
    files = [
        result_dir(seed, method) / "arabic_test_predictions.csv"
        for method in ("baseline", "english_control", "parallel_consistency")
    ]
    sequences = [validate_prediction_file(path)[0] for path in files]
    if any(sequence != sequences[0] for sequence in sequences[1:]):
        raise RuntimeError(f"Prediction alignment mismatch for seed {seed}")


def load_metrics(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing metrics file: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))

    def require(*keys: str) -> float:
        for key in keys:
            if key in payload:
                return float(payload[key])
        raise KeyError(f"None of {keys} appears in {path}")

    return {
        "accuracy": require("test_accuracy", "accuracy", "eval_accuracy"),
        "macro_f1": require("test_macro_f1", "macro_f1", "eval_macro_f1"),
        "weighted_f1": require(
            "test_weighted_f1", "weighted_f1", "eval_weighted_f1"
        ),
    }


def mean_sd(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
    }


def format_mean_sd(value: dict[str, Any], signed: bool = False) -> str:
    mean = f"{value['mean']:+.6f}" if signed else f"{value['mean']:.6f}"
    if value["sample_sd"] is None:
        return mean + " (one seed; sample SD not estimated)"
    return mean + f" ± {value['sample_sd']:.6f}"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    seeds = parse_seeds()
    if not CONTROL_SCRIPT.is_file():
        raise FileNotFoundError(f"Control script not found: {CONTROL_SCRIPT}")

    print("=== Matched English-only control: multi-seed runner ===")
    print("Seeds:", ", ".join(map(str, seeds)))
    print("The existing baseline and bilingual-consistency runs are not retrained.")

    # Validate every requested reference before spending any GPU time.
    for seed in seeds:
        validate_reference(seed, "baseline")
        validate_reference(seed, "parallel_consistency")
        baseline_dir = PROJECT_ROOT / f"models/xlmr_zero_shot_baseline{suffix(seed)}/best_model"
        if not (baseline_dir / "config.json").is_file():
            raise FileNotFoundError(f"Baseline model not found: {baseline_dir}")
    if "--preflight" in sys.argv:
        print("Reference files and canonical alignment passed preflight; no training started.")
        return

    for seed in seeds:
        environment = os.environ.copy()
        environment["EXPERIMENT_SEED"] = str(seed)
        environment["DATA_SELECTION_SEED"] = "42"
        run_suffix = suffix(seed)
        environment["BASELINE_MODEL_PATH"] = str(
            PROJECT_ROOT / f"models/xlmr_zero_shot_baseline{run_suffix}/best_model"
        )
        environment["BASELINE_METRICS_PATH"] = str(
            PROJECT_ROOT
            / f"results/xlmr_zero_shot_baseline{run_suffix}/arabic_test_metrics.json"
        )
        environment["CONSISTENCY_METRICS_PATH"] = str(
            PROJECT_ROOT
            / f"results/xlmr_parallel_consistency{run_suffix}/arabic_test_metrics.json"
        )
        environment["PARALLEL_DATA_PATH"] = str(
            PROJECT_ROOT / "data/processed/xnli_en_ar_parallel"
        )
        environment["ZERO_SHOT_DATA_PATH"] = str(
            PROJECT_ROOT / "data/processed/xnli_zero_shot"
        )
        environment["ENGLISH_CONTROL_OUTPUT_DIR"] = str(
            PROJECT_ROOT / f"models/xlmr_parallel_english_control{run_suffix}"
        )
        environment["ENGLISH_CONTROL_RESULTS_DIR"] = str(
            PROJECT_ROOT / f"results/xlmr_parallel_english_control{run_suffix}"
        )
        environment["PYTHONUTF8"] = "1"
        environment["TOKENIZERS_PARALLELISM"] = "false"
        print("\n" + "=" * 78)
        print(f"Running matched English-only control, seed {seed}")
        subprocess.run(
            [sys.executable, str(CONTROL_SCRIPT)],
            cwd=str(PROJECT_ROOT),
            env=environment,
            check=True,
        )

    subset_hashes: dict[int, str] = {}
    records: list[dict[str, float | int]] = []
    for seed in seeds:
        validate_reference(seed, "baseline")
        validate_reference(seed, "parallel_consistency")
        subset_hashes[seed] = validate_control(seed)
        validate_alignment(seed)
        metrics = {
            method: load_metrics(metric_path(seed, method))
            for method in ("baseline", "english_control", "parallel_consistency")
        }
        row: dict[str, float | int] = {"seed": seed}
        for method, values in metrics.items():
            for metric_name, value in values.items():
                row[f"{method}_{metric_name}"] = value
        for metric_name in ("accuracy", "macro_f1", "weighted_f1"):
            row[f"english_control_minus_baseline_{metric_name}"] = (
                metrics["english_control"][metric_name]
                - metrics["baseline"][metric_name]
            )
            row[f"parallel_consistency_minus_english_control_{metric_name}"] = (
                metrics["parallel_consistency"][metric_name]
                - metrics["english_control"][metric_name]
            )
            row[f"parallel_consistency_minus_baseline_{metric_name}"] = (
                metrics["parallel_consistency"][metric_name]
                - metrics["baseline"][metric_name]
            )
        records.append(row)

    summary: dict[str, Any] = {
        "seeds": list(seeds),
        "purpose": (
            "separate the bilingual consistency effect from additional "
            "English-only continued training"
        ),
        "per_seed": records,
        "selected_source_indices_sha256_by_seed": {
            str(seed): subset_hash for seed, subset_hash in subset_hashes.items()
        },
        "aggregate": {},
    }
    if len(set(subset_hashes.values())) != 1:
        raise RuntimeError(
            "Matched controls did not use one identical selected subset across seeds."
        )
    numeric_keys = [key for key in records[0] if key != "seed"]
    for key in numeric_keys:
        summary["aggregate"][key] = mean_sd([float(row[key]) for row in records])

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    write_json(SUMMARY_DIR / "comparison_summary.json", summary)
    with (SUMMARY_DIR / "per_seed_comparison.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    lines = [
        "# Matched English-only control",
        "",
        "The control reconstructs the bilingual run's deterministic subset and "
        "matches its configured initialization, optimization schedule, and "
        "English validation selection. It removes the Arabic forward pass and "
        "the KL term. It is update-matched, not compute-matched. Historical "
        "index-only predictions are aligned by index and canonical gold order; "
        "their text identity cannot be re-proved from that CSV alone.",
        "",
        "| Seed | Baseline Acc. | English-only Acc. | Consistency Acc. | "
        "Consistency - English-only |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in records:
        lines.append(
            f"| {row['seed']} | {row['baseline_accuracy']:.4f} | "
            f"{row['english_control_accuracy']:.4f} | "
            f"{row['parallel_consistency_accuracy']:.4f} | "
            f"{row['parallel_consistency_minus_english_control_accuracy']:+.4f} |"
        )
    accuracy_gain = summary["aggregate"][
        "parallel_consistency_minus_english_control_accuracy"
    ]
    macro_gain = summary["aggregate"][
        "parallel_consistency_minus_english_control_macro_f1"
    ]
    lines.extend(
        [
            "",
            "## Aggregate paired differences",
            "",
            (
                "- Consistency minus English-only accuracy: "
                + format_mean_sd(accuracy_gain, signed=True)
            ),
            (
                "- Consistency minus English-only Macro-F1: "
                + format_mean_sd(macro_gain, signed=True)
            ),
            "",
            "When multiple seeds are present, values are mean ± sample SD. "
            "No significance claim is made by this summary.",
        ]
    )
    (SUMMARY_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 78)
    print("=== Multi-seed matched-control result ===")
    for row in records:
        print(
            f"seed {row['seed']}: baseline={row['baseline_accuracy']:.4f}, "
            f"English-only={row['english_control_accuracy']:.4f}, "
            f"consistency={row['parallel_consistency_accuracy']:.4f}, "
            "consistency-English-only="
            f"{row['parallel_consistency_minus_english_control_accuracy']:+.4f}"
        )
    print(
        "Mean consistency minus English-only accuracy: "
        + format_mean_sd(accuracy_gain, signed=True)
    )
    print("Saved summary:", SUMMARY_DIR)


if __name__ == "__main__":
    main()
