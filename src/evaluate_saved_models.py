"""Evaluate saved best_model checkpoints on fixed splits and keep the probabilities.

Training scripts are not touched and historical result folders are only read.
Everything is written under results/evaluation/.

Splits
  arabic_test               data/processed/xnli_zero_shot["test"]       5,010 (the reported test set)
  english_validation        data/processed/xnli_zero_shot["validation"] 2,490 (the model-selection set)
  english_test              data/processed/xnli_en_test                 5,010 (created once from
                            the cached facebook/xnli "en" test split; English retention)
  arabic_validation_sealed  data/processed/xnli_ar_clean["validation"]  2,490: predictions only.
                            Gold labels are not read and no metric is computed. The
                            predictions are hashed into sealed_manifest.json. Scoring
                            happens once, at the end, with --score-sealed (logged).

Methods: baseline, parallel_consistency, english_control, mbert_baseline, arm:<tag>,
or "auto" (all of these that have a best_model, including every arm).

For each labeled split: accuracy, macro-F1, weighted-F1, NLL, Brier, ECE (15 equal-
width bins), and mean confidence. A temperature fitted on English validation only
(no Arabic labels) is applied to the Arabic test logits as a calibration analysis.
Arabic-test predictions are compared with the training run's saved predictions
(agreement rate), using the same batch size, collator, and BF16 setting as the
original evaluation, so this also re-verifies the stored results.

Usage (PowerShell, from the project root, with the GPU free):
    & $py .\\src\\evaluate_saved_models.py
    & $py .\\src\\evaluate_saved_models.py --methods auto --splits arabic_test,english_validation,english_test
    & $py .\\src\\evaluate_saved_models.py --splits arabic_validation_sealed      # predictions only
    & $py .\\src\\evaluate_saved_models.py --score-sealed                        # once, at the very end
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
LABEL_NAMES = ["entailment", "neutral", "contradiction"]
DEFAULT_SEEDS = "42,13,100,7,21"
MAX_LENGTH = 128
EVAL_BATCH_SIZE = 16
ECE_BINS = 15
LABELED_SPLITS = ("arabic_test", "english_validation", "english_test")
SEALED_SPLIT = "arabic_validation_sealed"
ALL_SPLITS = LABELED_SPLITS + (SEALED_SPLIT,)
EXPECTED_ROWS = {
    "arabic_test": 5_010,
    "english_validation": 2_490,
    "english_test": 5_010,
    SEALED_SPLIT: 2_490,
}
HISTORICAL_METHODS = ("baseline", "parallel_consistency", "english_control", "mbert_baseline")
# Recipes from the original training scripts, so re-evaluation reproduces them:
# the zero-shot baseline script padded dynamically with TF32 on; the parallel
# scripts padded to a multiple of 8 with TF32 left at the PyTorch default (off).
BASELINE_RECIPE_METHODS = ("baseline", "mbert_baseline")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def suffix(seed: int) -> str:
    return "" if seed == 42 else f"_seed{seed}"


def model_folder_name(method: str, seed: int) -> str:
    if method == "baseline":
        return f"xlmr_zero_shot_baseline{suffix(seed)}"
    if method == "parallel_consistency":
        return f"xlmr_parallel_consistency{suffix(seed)}"
    if method == "english_control":
        return f"xlmr_parallel_english_control{suffix(seed)}"
    if method == "mbert_baseline":
        return f"mbert_zero_shot_baseline{suffix(seed)}"
    if method.startswith("arm:") and len(method) > 4:
        return f"xlmr_parallel_arm_{method[4:]}{suffix(seed)}"
    raise ValueError(f"Unknown method: {method}")


def discover_arm_methods() -> list[str]:
    tags: set[str] = set()
    for path in (PROJECT_ROOT / "models").glob("xlmr_parallel_arm_*"):
        if not (path / "best_model" / "config.json").is_file():
            continue
        name = path.name[len("xlmr_parallel_arm_"):]
        if "_seed" in name and name.rsplit("_seed", 1)[1].isdigit():
            name = name.rsplit("_seed", 1)[0]
        tags.add(name)
    return [f"arm:{tag}" for tag in sorted(tags)]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def records_sha256(dataset: Any, columns: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for row in dataset:
        encoded = json.dumps([row[column] for column in columns], ensure_ascii=False,
                             separators=(",", ":")).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def english_test_dataset() -> Any:
    from datasets import load_from_disk

    path = PROJECT_ROOT / "data/processed/xnli_en_test"
    if not path.exists():
        from datasets import load_dataset

        print("Creating data/processed/xnli_en_test from the facebook/xnli 'en' test split...")
        dataset = load_dataset("facebook/xnli", "en", split="test")
        dataset = dataset.select_columns(["premise", "hypothesis", "label"])
        if len(dataset) != EXPECTED_ROWS["english_test"]:
            raise RuntimeError(f"English test has {len(dataset)} rows; expected 5,010.")
        dataset.save_to_disk(str(path))
        write_json(
            path.parent / "xnli_en_test_provenance.json",
            {
                "source": "facebook/xnli, config en, split test",
                "created_utc": utc_now(),
                "rows": len(dataset),
                "content_sha256": records_sha256(dataset, ("premise", "hypothesis", "label")),
                "label_counts": {
                    name: int(sum(1 for value in dataset["label"] if value == index))
                    for index, name in enumerate(LABEL_NAMES)
                },
            },
        )
    return load_from_disk(str(path))


def load_split(split: str) -> Any:
    from datasets import load_from_disk

    if split in ("arabic_test", "english_validation"):
        zero_shot = load_from_disk(str(PROJECT_ROOT / "data/processed/xnli_zero_shot"))
        dataset = zero_shot["test" if split == "arabic_test" else "validation"]
    elif split == "english_test":
        dataset = english_test_dataset()
    elif split == SEALED_SPLIT:
        arabic = load_from_disk(str(PROJECT_ROOT / "data/processed/xnli_ar_clean"))
        # Only the text columns are kept; the gold labels are never read here.
        dataset = arabic["validation"].select_columns(["premise", "hypothesis"])
    else:
        raise ValueError(f"Unknown split: {split}")
    if len(dataset) != EXPECTED_ROWS[split]:
        raise RuntimeError(f"{split} has {len(dataset)} rows; expected {EXPECTED_ROWS[split]}.")
    return dataset


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits.astype(np.float64) / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def expected_calibration_error(probabilities: np.ndarray, gold: np.ndarray, bins: int = ECE_BINS) -> float:
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == gold
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lower) & (confidence <= upper)
        if lower == 0.0:
            in_bin |= confidence == 0.0
        if np.any(in_bin):
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def reliability_bins(probabilities: np.ndarray, gold: np.ndarray, bins: int = ECE_BINS) -> list[dict[str, float]]:
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == gold
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lower) & (confidence <= upper)
        rows.append({
            "lower": float(lower), "upper": float(upper), "count": int(in_bin.sum()),
            "accuracy": float(correct[in_bin].mean()) if in_bin.any() else None,
            "confidence": float(confidence[in_bin].mean()) if in_bin.any() else None,
        })
    return rows


def classification_metrics(logits: np.ndarray, gold: np.ndarray, temperature: float = 1.0) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, f1_score

    probabilities = softmax(logits, temperature)
    predicted = probabilities.argmax(axis=1)
    one_hot = np.eye(3)[gold]
    gold_probability = np.clip(probabilities[np.arange(len(gold)), gold], 1e-12, 1.0)
    return {
        "accuracy": float(accuracy_score(gold, predicted)),
        "macro_f1": float(f1_score(gold, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(gold, predicted, labels=[0, 1, 2], average="weighted", zero_division=0)),
        "nll": float(-np.log(gold_probability).mean()),
        "brier": float(((probabilities - one_hot) ** 2).sum(axis=1).mean()),
        "ece_15": expected_calibration_error(probabilities, gold),
        "mean_confidence": float(probabilities.max(axis=1).mean()),
        "per_class_recall": {
            name: float((predicted[gold == index] == index).mean()) for index, name in enumerate(LABEL_NAMES)
        },
    }


def fit_temperature(logits: np.ndarray, gold: np.ndarray) -> float:
    """Scalar temperature minimizing NLL (log-spaced grid, then golden-section refinement)."""
    def nll(log_t: float) -> float:
        probabilities = softmax(logits, math.exp(log_t))
        return float(-np.log(np.clip(probabilities[np.arange(len(gold)), gold], 1e-12, 1.0)).mean())

    grid = np.linspace(math.log(0.2), math.log(5.0), 121)
    best = float(grid[int(np.argmin([nll(value) for value in grid]))])
    low, high = best - 0.03, best + 0.03
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(40):
        a = high - ratio * (high - low)
        b = low + ratio * (high - low)
        if nll(a) < nll(b):
            high = b
        else:
            low = a
    return float(math.exp((low + high) / 2))


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


def predict_logits(model_dir: Path, method: str, datasets_by_split: dict[str, Any]) -> dict[str, np.ndarray]:
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()
    # Same collator and TF32 setting as each original evaluation.
    pad_multiple = None if method in BASELINE_RECIPE_METHODS else 8
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = method in BASELINE_RECIPE_METHODS
        torch.backends.cudnn.allow_tf32 = True
    arguments = TrainingArguments(
        output_dir=str(PROJECT_ROOT / "results/evaluation/_trainer_tmp"),
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        bf16=torch.cuda.is_available(),
        report_to="none",
        dataloader_num_workers=0,
        remove_unused_columns=True,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=pad_multiple),
        processing_class=tokenizer,
    )

    def tokenize(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        encoded = tokenizer(batch["premise"], batch["hypothesis"], truncation=True, max_length=MAX_LENGTH)
        if "label" in batch:
            encoded["labels"] = batch["label"]
        return encoded

    outputs: dict[str, np.ndarray] = {}
    for split, dataset in datasets_by_split.items():
        tokenized = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names,
                                desc=f"Tokenizing {split}")
        prediction = trainer.predict(tokenized)
        logits = prediction.predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        outputs[split] = np.asarray(logits, dtype=np.float32)
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outputs


def write_predictions(path: Path, logits: np.ndarray, gold: np.ndarray | None) -> None:
    probabilities = softmax(logits)
    predicted = probabilities.argmax(axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        header = ["example_index"]
        if gold is not None:
            header += ["gold_label_id"]
        header += ["predicted_label_id", "prob_entailment", "prob_neutral", "prob_contradiction",
                   "logit_entailment", "logit_neutral", "logit_contradiction"]
        if gold is not None:
            header += ["correct"]
        writer.writerow(header)
        for index in range(len(logits)):
            row: list[Any] = [index]
            if gold is not None:
                row.append(int(gold[index]))
            row += [int(predicted[index]), *[f"{value:.8f}" for value in probabilities[index]],
                    *[f"{value:.6f}" for value in logits[index]]]
            if gold is not None:
                row.append(int(predicted[index] == gold[index]))
            writer.writerow(row)


def read_logits(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return np.asarray(
        [[float(row["logit_entailment"]), float(row["logit_neutral"]), float(row["logit_contradiction"])]
         for row in rows],
        dtype=np.float64,
    )


def historical_agreement(method: str, seed: int, predicted: np.ndarray) -> dict[str, Any]:
    path = PROJECT_ROOT / "results" / model_folder_name(method, seed) / "arabic_test_predictions.csv"
    if not path.is_file():
        return {"available": False}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    key = "predicted_label_id" if "predicted_label_id" in rows[0] else "predicted_id"
    stored = np.asarray([int(row[key]) for row in rows])
    return {
        "available": True,
        "file": str(path.relative_to(PROJECT_ROOT)),
        "agreement": float((stored == predicted).mean()),
        "disagreements": int((stored != predicted).sum()),
    }


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------


def evaluate(methods: list[str], seeds: list[int], splits: list[str], force: bool) -> None:
    import torch
    import transformers

    output_root = PROJECT_ROOT / "results/evaluation"
    datasets_by_split = {split: load_split(split) for split in splits}
    gold_by_split = {
        split: np.asarray(datasets_by_split[split]["label"], dtype=np.int64)
        for split in splits if split != SEALED_SPLIT
    }
    content_hash = {
        split: records_sha256(datasets_by_split[split],
                              ("premise", "hypothesis") + (("label",) if split != SEALED_SPLIT else ()))
        for split in splits
    }
    sealed_manifest_path = output_root / "sealed_manifest.json"
    sealed_manifest = (json.loads(sealed_manifest_path.read_text(encoding="utf-8"))
                       if sealed_manifest_path.is_file() else {})

    for method in methods:
        for seed in seeds:
            folder = model_folder_name(method, seed)
            model_dir = PROJECT_ROOT / "models" / folder / "best_model"
            if not (model_dir / "config.json").is_file():
                print(f"[skip] {method} seed {seed}: no best_model at {model_dir.relative_to(PROJECT_ROOT)}")
                continue
            weights = sorted(model_dir.glob("*.safetensors")) or sorted(model_dir.glob("pytorch_model*.bin"))
            weight_hash = file_sha256(weights[0]) if weights else None
            destination = output_root / folder
            todo = []
            for split in splits:
                marker = destination / (f"{split}_metrics.json" if split != SEALED_SPLIT else f"{split}_predictions.json")
                if marker.is_file() and not force:
                    recorded = json.loads(marker.read_text(encoding="utf-8"))
                    if (recorded.get("model_weights_sha256") == weight_hash
                            and recorded.get("split_content_sha256") == content_hash[split]):
                        continue
                todo.append(split)
            if not todo:
                print(f"[done] {method} seed {seed}: all requested splits already evaluated")
                continue
            print(f"\n=== {method} | seed {seed} | {', '.join(todo)} ===", flush=True)
            logits_by_split = predict_logits(model_dir, method, {split: datasets_by_split[split] for split in todo})
            for split, logits in logits_by_split.items():
                predictions_path = destination / f"{split}_predictions.csv"
                common = {
                    "method": method,
                    "seed": seed,
                    "split": split,
                    "model_dir": str(model_dir.relative_to(PROJECT_ROOT)),
                    "model_weights_sha256": weight_hash,
                    "split_content_sha256": content_hash[split],
                    "rows": int(len(logits)),
                    "evaluated_utc": utc_now(),
                    "eval_batch_size": EVAL_BATCH_SIZE,
                    "max_length": MAX_LENGTH,
                    "bf16": bool(torch.cuda.is_available()),
                    "collator_pad_to_multiple_of": None if method in BASELINE_RECIPE_METHODS else 8,
                    "tf32_matmul": bool(torch.cuda.is_available() and method in BASELINE_RECIPE_METHODS),
                    "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                                "transformers": transformers.__version__},
                }
                if split == SEALED_SPLIT:
                    write_predictions(predictions_path, logits, None)
                    record = {**common, "predictions_sha256": file_sha256(predictions_path),
                              "note": "sealed: gold labels not read, no metrics computed"}
                    write_json(destination / f"{split}_predictions.json", record)
                    sealed_manifest[folder] = record
                    write_json(sealed_manifest_path, sealed_manifest)
                    print(f"  {split}: predictions written and hashed (sealed; no metrics)")
                    continue
                gold = gold_by_split[split]
                write_predictions(predictions_path, logits, gold)
                metrics = {**common, **classification_metrics(logits, gold),
                           "reliability_bins": reliability_bins(softmax(logits), gold),
                           "predictions_sha256": file_sha256(predictions_path)}
                if split == "arabic_test":
                    metrics["historical_prediction_check"] = historical_agreement(
                        method, seed, softmax(logits).argmax(axis=1))
                write_json(destination / f"{split}_metrics.json", metrics)
                check = metrics.get("historical_prediction_check", {})
                extra = (f", agreement with stored predictions {100 * check['agreement']:.2f}%"
                         if check.get("available") else "")
                print(f"  {split}: accuracy {metrics['accuracy']:.4f}, macro-F1 {metrics['macro_f1']:.4f}, "
                      f"NLL {metrics['nll']:.4f}, ECE {metrics['ece_15']:.4f}{extra}")
            add_temperature_analysis(destination)


def add_temperature_analysis(destination: Path) -> None:
    """Fit T on English validation only; report its effect on the Arabic test."""
    validation = destination / "english_validation_predictions.csv"
    arabic = destination / "arabic_test_predictions.csv"
    metrics_path = destination / "arabic_test_metrics.json"
    if not (validation.is_file() and arabic.is_file() and metrics_path.is_file()):
        return
    with validation.open("r", encoding="utf-8", newline="") as handle:
        validation_gold = np.asarray([int(row["gold_label_id"]) for row in csv.DictReader(handle)])
    with arabic.open("r", encoding="utf-8", newline="") as handle:
        arabic_gold = np.asarray([int(row["gold_label_id"]) for row in csv.DictReader(handle)])
    temperature = fit_temperature(read_logits(validation), validation_gold)
    scaled = classification_metrics(read_logits(arabic), arabic_gold, temperature)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["temperature_scaling"] = {
        "fitted_on": "english_validation (labeled English only)",
        "temperature": temperature,
        "arabic_test_nll": scaled["nll"],
        "arabic_test_ece_15": scaled["ece_15"],
        "arabic_test_brier": scaled["brier"],
        "arabic_test_mean_confidence": scaled["mean_confidence"],
    }
    write_json(metrics_path, metrics)


def score_sealed() -> None:
    """Score every sealed prediction file once its hash is verified, and log the access."""
    from datasets import load_from_disk

    output_root = PROJECT_ROOT / "results/evaluation"
    manifest_path = output_root / "sealed_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("No sealed predictions yet; run with --splits arabic_validation_sealed first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    arabic = load_from_disk(str(PROJECT_ROOT / "data/processed/xnli_ar_clean"))["validation"]
    gold = np.asarray(arabic["label"], dtype=np.int64)
    if len(gold) != EXPECTED_ROWS[SEALED_SPLIT]:
        raise RuntimeError("Unexpected Arabic validation size.")
    rows = []
    for folder, record in sorted(manifest.items()):
        predictions = output_root / folder / f"{SEALED_SPLIT}_predictions.csv"
        if file_sha256(predictions) != record["predictions_sha256"]:
            raise RuntimeError(f"Sealed predictions changed after hashing: {predictions}")
        metrics = classification_metrics(read_logits(predictions), gold)
        metrics.update({key: record[key] for key in ("method", "seed", "model_weights_sha256")})
        metrics["split"] = SEALED_SPLIT
        metrics["scored_utc"] = utc_now()
        write_json(output_root / folder / f"{SEALED_SPLIT}_metrics.json", metrics)
        rows.append(metrics)
        print(f"{record['method']:<28} seed {record['seed']:>3}: accuracy {metrics['accuracy']:.4f}, "
              f"macro-F1 {metrics['macro_f1']:.4f}")
    log_path = output_root / "SEALED_ACCESS_LOG.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else []
    log.append({"scored_utc": utc_now(), "models": sorted(manifest), "count": len(rows)})
    write_json(log_path, log)
    print(f"Sealed Arabic validation scored for {len(rows)} models; access logged in {log_path.name}.")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def summarize() -> None:
    output_root = PROJECT_ROOT / "results/evaluation"
    rows: list[dict[str, Any]] = []
    for path in sorted(output_root.glob("*/*_metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        row = {key: metrics.get(key) for key in ("method", "seed", "split", "accuracy", "macro_f1",
                                                    "weighted_f1", "nll", "brier", "ece_15", "mean_confidence")}
        temperature = metrics.get("temperature_scaling", {})
        row["temperature"] = temperature.get("temperature")
        row["ece_15_after_temperature"] = temperature.get("arabic_test_ece_15")
        row["nll_after_temperature"] = temperature.get("arabic_test_nll")
        check = metrics.get("historical_prediction_check", {})
        row["agreement_with_stored_predictions"] = check.get("agreement") if check.get("available") else None
        rows.append(row)
    if not rows:
        return
    fieldnames = list(rows[0])
    with (output_root / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    def fmt(values: list[float], scale: float = 100.0, digits: int = 2) -> str:
        values = [value for value in values if value is not None]
        if not values:
            return "–"
        mean = statistics.mean(values) * scale
        if len(values) == 1:
            return f"{mean:.{digits}f}"
        return f"{mean:.{digits}f} ± {statistics.stdev(values) * scale:.{digits}f}"

    lines = ["# Saved-model evaluation summary", "",
             "Mean ± sample SD across available seeds (n in brackets). Accuracy, F1 and ECE in %.", ""]
    for split in ("arabic_test", "english_test", "english_validation", SEALED_SPLIT):
        selected = [row for row in rows if row["split"] == split]
        if not selected:
            continue
        lines += [f"## {split}", "",
                  "| Method | n | Accuracy | Macro-F1 | NLL | ECE | ECE after T (English-fitted) | Agreement with stored |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for method in sorted({row["method"] for row in selected}):
            group = [row for row in selected if row["method"] == method]
            lines.append(
                f"| {method} | {len(group)} | {fmt([r['accuracy'] for r in group])} | "
                f"{fmt([r['macro_f1'] for r in group])} | {fmt([r['nll'] for r in group], 1.0, 4)} | "
                f"{fmt([r['ece_15'] for r in group])} | {fmt([r['ece_15_after_temperature'] for r in group])} | "
                f"{fmt([r['agreement_with_stored_predictions'] for r in group])} |"
            )
        lines.append("")
    (output_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved best_model checkpoints with probabilities.")
    parser.add_argument("--methods", default="auto",
                        help="Comma-separated: baseline, parallel_consistency, english_control, arm:<tag>, or auto.")
    parser.add_argument("--seeds", default=DEFAULT_SEEDS)
    parser.add_argument("--splits", default=",".join(LABELED_SPLITS),
                        help=f"Comma-separated subset of {', '.join(ALL_SPLITS)}.")
    parser.add_argument("--force", action="store_true", help="Re-evaluate even if outputs exist.")
    parser.add_argument("--score-sealed", action="store_true",
                        help="Score the sealed Arabic validation predictions (do this once, at the end).")
    parser.add_argument("--summary-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.score_sealed:
        score_sealed()
        summarize()
        return
    if not args.summary_only:
        if args.methods.strip() == "auto":
            methods = list(HISTORICAL_METHODS) + discover_arm_methods()
        else:
            methods = [value.strip() for value in args.methods.split(",") if value.strip()]
        for method in methods:
            model_folder_name(method, 42)
        seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
        splits = [value.strip() for value in args.splits.split(",") if value.strip()]
        unknown = [split for split in splits if split not in ALL_SPLITS]
        if unknown:
            raise ValueError(f"Unknown split(s): {unknown}")
        print("Methods:", ", ".join(methods))
        print("Seeds:", ", ".join(map(str, seeds)))
        print("Splits:", ", ".join(splits))
        evaluate(methods, seeds, splits, args.force)
    summarize()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
