"""Matched English-only control for the bilingual consistency experiment.

This control starts from the same seed-specific English XNLI baseline and uses
the exact balanced records selected by ``train_parallel_consistency.py``.  It
keeps only the English member of every aligned pair and optimizes ordinary
cross-entropy for the same number of epochs, batches, and optimizer steps.

The purpose is causal: it tests whether the bilingual method improves Arabic
because of its English-to-Arabic consistency loss, rather than merely because
the baseline received an additional epoch of English supervision.

Arabic test labels are used only once, after checkpoint selection on the
labeled English validation split.
"""

from __future__ import annotations

import csv
import importlib.metadata
import hashlib
import json
import math
import os
import platform
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import torch
import transformers
from datasets import load_from_disk
from sklearn.metrics import classification_report, confusion_matrix
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    TrainingArguments,
    set_seed,
)

import train_parallel_consistency as consistency


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR


def project_path(environment_name: str, default_relative_path: str) -> Path:
    configured = os.environ.get(environment_name)
    path = Path(configured) if configured else PROJECT_ROOT / default_relative_path
    return path if path.is_absolute() else PROJECT_ROOT / path


LABEL_NAMES = ["entailment", "neutral", "contradiction"]
METHOD_NAME = "matched_english_only_continued_training"
SEED = int(os.environ.get("EXPERIMENT_SEED", "42"))
DATA_SELECTION_SEED = int(os.environ.get("DATA_SELECTION_SEED", "42"))
RUN_SUFFIX = "" if SEED == 42 else f"_seed{SEED}"

# These values intentionally match train_parallel_consistency.py.
MAX_LENGTH = 128
SAMPLES_PER_CLASS = 35_232
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 4
NUM_EPOCHS = 1
LEARNING_RATE = 5e-6
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06
LOGGING_STEPS = 100
EVAL_STEPS = 1_000
MIN_MODEL_WEIGHT_BYTES = 100 * 1024 * 1024

BASELINE_MODEL_PATH = project_path(
    "BASELINE_MODEL_PATH",
    f"models/xlmr_zero_shot_baseline{RUN_SUFFIX}/best_model",
)
BASELINE_METRICS_PATH = project_path(
    "BASELINE_METRICS_PATH",
    f"results/xlmr_zero_shot_baseline{RUN_SUFFIX}/arabic_test_metrics.json",
)
CONSISTENCY_METRICS_PATH = project_path(
    "CONSISTENCY_METRICS_PATH",
    f"results/xlmr_parallel_consistency{RUN_SUFFIX}/arabic_test_metrics.json",
)
PARALLEL_DATA_PATH = project_path(
    "PARALLEL_DATA_PATH", "data/processed/xnli_en_ar_parallel"
)
ZERO_SHOT_DATA_PATH = project_path(
    "ZERO_SHOT_DATA_PATH", "data/processed/xnli_zero_shot"
)
OUTPUT_DIR = project_path(
    "ENGLISH_CONTROL_OUTPUT_DIR",
    f"models/xlmr_parallel_english_control{RUN_SUFFIX}",
)
BEST_MODEL_DIR = OUTPUT_DIR / "best_model"
RESULTS_DIR = project_path(
    "ENGLISH_CONTROL_RESULTS_DIR",
    f"results/xlmr_parallel_english_control{RUN_SUFFIX}",
)
RUN_MANIFEST = OUTPUT_DIR / "run_manifest.json"
SUCCESS_MARKER = RESULTS_DIR / "run_complete.json"


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_ready(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def integer_sequence_sha256(values: list[int]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(int(value).to_bytes(8, byteorder="little", signed=True))
    return digest.hexdigest()


def records_sha256(dataset: Any, columns: tuple[str, ...]) -> str:
    """Bind order and actual values, not only a cached Datasets fingerprint."""
    digest = hashlib.sha256()
    for row in dataset:
        values = json_ready([row[column] for column in columns])
        encoded = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def baseline_identity() -> dict[str, Any]:
    config_path = BASELINE_MODEL_PATH / "config.json"
    weight_files = sorted(
        [
            *BASELINE_MODEL_PATH.glob("*.safetensors"),
            *BASELINE_MODEL_PATH.glob("pytorch_model*.bin"),
        ],
        key=lambda path: path.name,
    )
    marker = BASELINE_METRICS_PATH.parent / "run_complete.json"
    return {
        "path": str(BASELINE_MODEL_PATH.resolve()),
        "config_sha256": file_sha256(config_path),
        "weight_files": [
            {
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
            for path in weight_files
        ],
        "baseline_success_marker_sha256": (
            file_sha256(marker) if marker.is_file() else None
        ),
    }


def expected_run_manifest(dataset_provenance: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "method": METHOD_NAME,
        "seed": SEED,
        "data_selection_seed": DATA_SELECTION_SEED,
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "selection_code_sha256": file_sha256(Path(consistency.__file__).resolve()),
        "baseline": baseline_identity(),
        "parallel_data_path": str(PARALLEL_DATA_PATH.resolve()),
        "zero_shot_data_path": str(ZERO_SHOT_DATA_PATH.resolve()),
        "dataset_provenance": dataset_provenance,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "accelerate": importlib.metadata.version("accelerate"),
        },
        "hyperparameters": {
            "max_length": MAX_LENGTH,
            "samples_per_class": SAMPLES_PER_CLASS,
            "train_batch_size": TRAIN_BATCH_SIZE,
            "eval_batch_size": EVAL_BATCH_SIZE,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "num_epochs": NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "eval_steps": EVAL_STEPS,
            "precision": "bf16",
            "objective": "English cross-entropy only",
        },
    }


def ensure_run_manifest(dataset_provenance: dict[str, Any]) -> None:
    expected = expected_run_manifest(dataset_provenance)
    if RUN_MANIFEST.is_file():
        try:
            existing = json.loads(RUN_MANIFEST.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Unreadable run manifest: {RUN_MANIFEST}") from error
        if existing != expected:
            raise RuntimeError(
                "Run manifest mismatch. Refusing to resume an incompatible "
                f"checkpoint directory: {OUTPUT_DIR}"
            )
        return
    temporary = RUN_MANIFEST.with_suffix(".tmp")
    write_json(temporary, expected)
    temporary.replace(RUN_MANIFEST)


def model_artifact_hashes() -> dict[str, str]:
    return {
        path.relative_to(BEST_MODEL_DIR).as_posix(): file_sha256(path)
        for path in sorted(BEST_MODEL_DIR.rglob("*"))
        if path.is_file()
    }


def validate_saved_model() -> None:
    for filename in ("config.json", "tokenizer_config.json"):
        json.loads((BEST_MODEL_DIR / filename).read_text(encoding="utf-8"))
    weights = [
        *BEST_MODEL_DIR.glob("*.safetensors"),
        *BEST_MODEL_DIR.glob("pytorch_model*.bin"),
    ]
    if not any(path.stat().st_size >= MIN_MODEL_WEIGHT_BYTES for path in weights):
        raise RuntimeError(f"Saved model weights are incomplete: {BEST_MODEL_DIR}")


def successful_result_exists() -> bool:
    required = {
        "experiment_config.json": RESULTS_DIR / "experiment_config.json",
        "arabic_test_metrics.json": RESULTS_DIR / "arabic_test_metrics.json",
        "arabic_test_predictions.csv": RESULTS_DIR / "arabic_test_predictions.csv",
    }
    if not SUCCESS_MARKER.is_file() or not RUN_MANIFEST.is_file():
        return False
    try:
        marker = json.loads(SUCCESS_MARKER.read_text(encoding="utf-8"))
        artifact_hashes = marker.get("artifacts_sha256", {})
        model_hashes = marker.get("model_artifacts_sha256", {})
        return (
            marker.get("schema_version") == 1
            and marker.get("method") == METHOD_NAME
            and marker.get("seed") == SEED
            and marker.get("data_selection_seed") == DATA_SELECTION_SEED
            and marker.get("run_manifest_sha256") == file_sha256(RUN_MANIFEST)
            and all(path.is_file() for path in required.values())
            and all(
                artifact_hashes.get(name) == file_sha256(path)
                for name, path in required.items()
            )
            and isinstance(model_hashes, dict)
            and bool(model_hashes)
            and all(
                (BEST_MODEL_DIR / name).is_file()
                and digest == file_sha256(BEST_MODEL_DIR / name)
                for name, digest in model_hashes.items()
            )
        )
    except (OSError, json.JSONDecodeError, AttributeError, TypeError):
        return False


def write_success_marker() -> None:
    validate_saved_model()
    artifact_names = (
        "experiment_config.json",
        "arabic_test_metrics.json",
        "arabic_test_predictions.csv",
    )
    payload = {
        "schema_version": 1,
        "method": METHOD_NAME,
        "seed": SEED,
        "data_selection_seed": DATA_SELECTION_SEED,
        "run_manifest_sha256": file_sha256(RUN_MANIFEST),
        "artifacts_sha256": {
            name: file_sha256(RESULTS_DIR / name) for name in artifact_names
        },
        "model_artifacts_sha256": model_artifact_hashes(),
    }
    temporary = SUCCESS_MARKER.with_suffix(".tmp")
    write_json(temporary, payload)
    temporary.replace(SUCCESS_MARKER)


def require_paths() -> None:
    required = (BASELINE_MODEL_PATH, PARALLEL_DATA_PATH, ZERO_SHOT_DATA_PATH)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Required path(s) missing: " + ", ".join(missing))


def validate_matched_hyperparameters() -> None:
    """Fail loudly if the frozen bilingual experiment and this control drift."""
    local_values = {
        "MAX_LENGTH": MAX_LENGTH,
        "SAMPLES_PER_CLASS": SAMPLES_PER_CLASS,
        "TRAIN_BATCH_SIZE": TRAIN_BATCH_SIZE,
        "EVAL_BATCH_SIZE": EVAL_BATCH_SIZE,
        "GRADIENT_ACCUMULATION_STEPS": GRADIENT_ACCUMULATION_STEPS,
        "NUM_EPOCHS": NUM_EPOCHS,
        "LEARNING_RATE": LEARNING_RATE,
        "WEIGHT_DECAY": WEIGHT_DECAY,
        "WARMUP_RATIO": WARMUP_RATIO,
        "LOGGING_STEPS": LOGGING_STEPS,
        "EVAL_STEPS": EVAL_STEPS,
        "DATA_SELECTION_SEED": DATA_SELECTION_SEED,
    }
    reference_values = {
        name: getattr(consistency, name) for name in local_values
    }
    if local_values != reference_values:
        differences = {
            name: {"control": local_values[name], "consistency": reference_values[name]}
            for name in local_values
            if local_values[name] != reference_values[name]
        }
        raise RuntimeError(
            "Matched-control hyperparameters drifted from the bilingual run: "
            f"{differences}"
        )


def load_metrics(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))

    def first(*keys: str) -> float | None:
        for key in keys:
            if key in payload:
                return float(payload[key])
        return None

    result: dict[str, float] = {}
    accuracy = first("test_accuracy", "accuracy", "eval_accuracy")
    macro_f1 = first("test_macro_f1", "macro_f1", "eval_macro_f1")
    if accuracy is not None:
        result["accuracy"] = accuracy
    if macro_f1 is not None:
        result["macro_f1"] = macro_f1
    return result


def save_predictions(
    path: Path,
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "example_index",
                "gold_label_id",
                "gold_label",
                "predicted_label_id",
                "predicted_label",
                "prob_entailment",
                "prob_neutral",
                "prob_contradiction",
                "correct",
            ]
        )
        for index, (gold, predicted, probs) in enumerate(
            zip(labels, predictions, probabilities)
        ):
            writer.writerow(
                [
                    index,
                    int(gold),
                    LABEL_NAMES[int(gold)],
                    int(predicted),
                    LABEL_NAMES[int(predicted)],
                    *[float(value) for value in probs],
                    int(gold == predicted),
                ]
            )


def main() -> None:
    set_seed(SEED)
    validate_matched_hyperparameters()
    require_paths()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    reference_manifest = PROJECT_ROOT / f"models/xlmr_parallel_consistency{RUN_SUFFIX}/run_manifest.json"
    if reference_manifest.is_file():
        reference = json.loads(reference_manifest.read_text(encoding="utf-8"))
        expected_runtime = reference.get("runtime", {})
        current_runtime = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "accelerate": importlib.metadata.version("accelerate"),
        }
        drift = {
            name: {"historical": recorded, "current": current_runtime.get(name)}
            for name, recorded in expected_runtime.items()
            if name in current_runtime and recorded != current_runtime[name]
        }
        if drift:
            raise RuntimeError(f"Historical runtime mismatch; do not silently compare: {drift}")
        if reference.get("script_sha256") != file_sha256(Path(consistency.__file__).resolve()):
            raise RuntimeError("The consistency script has changed since the historical run.")
    else:
        print("Historical manifest unavailable; recorded settings cannot be fully verified.")

    parallel = load_from_disk(str(PARALLEL_DATA_PATH))
    parallel_input_fingerprint = getattr(parallel, "_fingerprint", None)
    consistency.validate_parallel_schema(parallel)
    parallel = consistency.select_balanced_parallel_pairs(parallel)
    parallel_subset_fingerprint = getattr(parallel, "_fingerprint", None)
    selected_source_indices = [int(value) for value in parallel["source_index"]]
    selected_indices_hash = integer_sequence_sha256(selected_source_indices)

    expected_examples = SAMPLES_PER_CLASS * len(LABEL_NAMES)
    if len(parallel) != expected_examples:
        raise RuntimeError(
            f"Matched subset has {len(parallel)} rows; expected {expected_examples}."
        )
    if len(set(selected_source_indices)) != expected_examples:
        raise RuntimeError("Matched subset contains duplicate source_index values.")

    zero_shot = load_from_disk(str(ZERO_SHOT_DATA_PATH))
    if "validation" not in zero_shot or "test" not in zero_shot:
        raise ValueError("xnli_zero_shot must contain validation and test splits.")
    validation = zero_shot["validation"]
    arabic_test = zero_shot["test"]
    dataset_provenance = {
        "parallel_input_fingerprint": parallel_input_fingerprint,
        "parallel_subset_fingerprint": parallel_subset_fingerprint,
        "selected_source_indices_sha256": selected_indices_hash,
        "selected_examples": len(parallel),
        "selected_record_content_sha256": records_sha256(
            parallel,
            ("source_index", "source_label", "english_premise", "english_hypothesis",
             "arabic_premise", "arabic_hypothesis"),
        ),
        "english_validation_fingerprint": getattr(validation, "_fingerprint", None),
        "arabic_test_fingerprint": getattr(arabic_test, "_fingerprint", None),
        "english_validation_examples": len(validation),
        "arabic_test_examples": len(arabic_test),
        "english_validation_content_sha256": records_sha256(validation, ("premise", "hypothesis", "label")),
        "arabic_test_content_sha256": records_sha256(arabic_test, ("premise", "hypothesis", "label")),
    }
    ensure_run_manifest(dataset_provenance)
    if successful_result_exists():
        print(f"Completed matched control already verified for seed {SEED}.")
        return
    SUCCESS_MARKER.unlink(missing_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this training script.")

    print("=== Matched English-only continued-training control ===")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Starting model:", BASELINE_MODEL_PATH)
    print("Experiment seed:", SEED)
    print("Fixed data-selection seed:", DATA_SELECTION_SEED)
    print("Objective: English CE only; Arabic branch and KL are removed")
    print("Checkpoint selection: labeled English validation only")
    print("Final evaluation: Arabic test once after selection")

    labels = np.asarray(parallel["source_label"], dtype=np.int64)
    data_summary = {
        "english_control_train": len(parallel),
        "parallel_records_used": len(parallel),
        "parallel_class_counts": {
            name: int(np.sum(labels == label_id))
            for label_id, name in enumerate(LABEL_NAMES)
        },
        "selected_source_indices_sha256": selected_indices_hash,
        "dataset_provenance": dataset_provenance,
        "english_validation": len(validation),
        "arabic_test": len(arabic_test),
    }
    expected_counts = {name: SAMPLES_PER_CLASS for name in LABEL_NAMES}
    if data_summary["parallel_class_counts"] != expected_counts:
        raise RuntimeError(
            "Matched subset class counts differ from the bilingual run: "
            f"{data_summary['parallel_class_counts']}"
        )
    print(data_summary)
    write_json(RESULTS_DIR / "selected_source_indices.json", selected_source_indices)

    tokenizer = AutoTokenizer.from_pretrained(str(BASELINE_MODEL_PATH), use_fast=True)

    def tokenize_english(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        encoded = tokenizer(
            batch["english_premise"],
            batch["english_hypothesis"],
            truncation=True,
            max_length=MAX_LENGTH,
        )
        encoded["labels"] = batch["source_label"]
        return encoded

    def tokenize_standard(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        encoded = tokenizer(
            batch["premise"],
            batch["hypothesis"],
            truncation=True,
            max_length=MAX_LENGTH,
        )
        encoded["labels"] = batch["label"]
        return encoded

    print("Tokenizing matched English train, English validation, and Arabic test...")
    tokenized_train = parallel.map(
        tokenize_english,
        batched=True,
        remove_columns=parallel.column_names,
        desc="Tokenizing matched English-only train",
    )
    tokenized_validation = validation.map(
        tokenize_standard,
        batched=True,
        remove_columns=validation.column_names,
        desc="Tokenizing English validation",
    )
    tokenized_test = arabic_test.map(
        tokenize_standard,
        batched=True,
        remove_columns=arabic_test.column_names,
        desc="Tokenizing Arabic test",
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(BASELINE_MODEL_PATH),
        num_labels=len(LABEL_NAMES),
        id2label={index: name for index, name in enumerate(LABEL_NAMES)},
        label2id={name: index for index, name in enumerate(LABEL_NAMES)},
    )
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    effective_batch = TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
    optimizer_steps = math.ceil(len(tokenized_train) / effective_batch) * NUM_EPOCHS
    warmup_steps = round(optimizer_steps * WARMUP_RATIO)
    print("\n=== Matched-control training plan ===")
    print("English training records:", len(tokenized_train))
    print("Effective batch size:", effective_batch)
    print("Optimizer steps:", optimizer_steps)
    print("Warmup steps:", warmup_steps)

    training_arguments = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=warmup_steps,
        lr_scheduler_type="linear",
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_steps=EVAL_STEPS,
        logging_steps=LOGGING_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        save_total_limit=2,
        report_to="none",
        dataloader_num_workers=0,
        remove_unused_columns=False,
        seed=SEED,
        data_seed=SEED,
    )

    # Reuse the historical trainer's standard-input CE branch. A plain Trainer
    # can use a different num_items_in_batch/gradient-accumulation convention.
    # Do not repair loss scaling in just one arm of a matched comparison.
    trainer = consistency.CrossLingualConsistencyTrainer(
        model=model,
        args=training_arguments,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_validation,
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
        compute_metrics=consistency.compute_metrics,
        processing_class=tokenizer,
    )
    loss_runtime = {
        "trainer": "CrossLingualConsistencyTrainer (English-only standard-input branch)",
        "model_accepts_loss_kwargs": getattr(trainer, "model_accepts_loss_kwargs", None),
        "loss_is_scaled_for_ga": getattr(trainer, "loss_is_scaled_for_ga", None),
        "num_items_in_batch_policy": "ignored, matching historical consistency trainer",
        "accelerate": importlib.metadata.version("accelerate"),
    }
    print("Matched loss implementation:", loss_runtime)

    last_checkpoint = consistency.last_complete_checkpoint(OUTPUT_DIR)
    if last_checkpoint:
        print("Resuming automatically from:", last_checkpoint)
    else:
        print("Starting the matched English-only control from the baseline...")

    torch.cuda.reset_peak_memory_stats()
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)

    print("\nEvaluating the selected control once on Arabic test...")
    test_output = trainer.predict(tokenized_test, metric_key_prefix="test")
    logits = np.asarray(test_output.predictions)
    gold = np.asarray(test_output.label_ids, dtype=np.int64)
    predictions = np.argmax(logits, axis=-1)
    probabilities = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    peak_gpu_memory_gb = torch.cuda.max_memory_allocated() / (1024**3)

    report = classification_report(
        gold,
        predictions,
        labels=list(range(len(LABEL_NAMES))),
        target_names=LABEL_NAMES,
        output_dict=True,
        digits=6,
        zero_division=0,
    )
    matrix = confusion_matrix(gold, predictions, labels=list(range(len(LABEL_NAMES))))
    test_metrics = dict(test_output.metrics)
    test_metrics.update(
        {
            "method": METHOD_NAME,
            "experiment_seed": SEED,
            "data_selection_seed": DATA_SELECTION_SEED,
            "selected_source_indices_sha256": selected_indices_hash,
            "peak_gpu_memory_gb": peak_gpu_memory_gb,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_english_validation_accuracy": trainer.state.best_metric,
        }
    )

    trainer.save_model(str(BEST_MODEL_DIR))
    tokenizer.save_pretrained(str(BEST_MODEL_DIR))
    trainer.save_state()
    write_json(RESULTS_DIR / "arabic_test_metrics.json", test_metrics)
    write_json(RESULTS_DIR / "arabic_classification_report.json", report)
    write_json(RESULTS_DIR / "training_metrics.json", train_result.metrics)
    write_json(RESULTS_DIR / "trainer_log_history.json", trainer.state.log_history)
    write_json(RESULTS_DIR / "data_summary.json", data_summary)
    write_json(
        RESULTS_DIR / "experiment_config.json",
        {
            "method": METHOD_NAME,
            "purpose": "matched control for additional English supervision",
            "objective": "CE(source_label, English) only",
            "loss_runtime": loss_runtime,
            "removed_components": ["Arabic forward pass", "directional KL"],
            "matched_against": "cross_lingual_consistency_distillation",
            "seed": SEED,
            "data_selection_seed": DATA_SELECTION_SEED,
            "selected_source_indices_sha256": selected_indices_hash,
            "samples_per_class": SAMPLES_PER_CLASS,
            "max_length": MAX_LENGTH,
            "effective_batch_size": effective_batch,
            "optimizer_steps": optimizer_steps,
            "learning_rate": LEARNING_RATE,
            "epochs": NUM_EPOCHS,
            "model_selection": "English validation accuracy only",
            "final_evaluation": "Arabic test once after selection",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
    )
    save_predictions(
        RESULTS_DIR / "arabic_test_predictions.csv",
        gold,
        predictions,
        probabilities,
    )
    with (RESULTS_DIR / "arabic_confusion_matrix.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["gold/predicted", *LABEL_NAMES])
        for label_name, row in zip(LABEL_NAMES, matrix):
            writer.writerow([label_name, *row.tolist()])

    references = {
        "baseline_same_seed": load_metrics(BASELINE_METRICS_PATH),
        "parallel_consistency_same_seed": load_metrics(CONSISTENCY_METRICS_PATH),
    }
    control_accuracy = float(test_metrics["test_accuracy"])
    control_macro_f1 = float(test_metrics["test_macro_f1"])
    comparison: dict[str, dict[str, float]] = {}
    for name, metrics in references.items():
        if "accuracy" in metrics and "macro_f1" in metrics:
            comparison[name] = {
                "control_minus_reference_accuracy": (
                    control_accuracy - metrics["accuracy"]
                ),
                "control_minus_reference_macro_f1": (
                    control_macro_f1 - metrics["macro_f1"]
                ),
            }
    write_json(RESULTS_DIR / "reference_comparison.json", comparison)
    write_success_marker()

    print("\n=== Matched English-only control: final Arabic result ===")
    print(f"Control accuracy: {control_accuracy:.4f}")
    print(f"Control Macro-F1: {control_macro_f1:.4f}")
    for name, changes in comparison.items():
        print(
            f"Accuracy change vs {name}: "
            f"{changes['control_minus_reference_accuracy']:+.4f}"
        )
        print(
            f"Macro-F1 change vs {name}: "
            f"{changes['control_minus_reference_macro_f1']:+.4f}"
        )
    print(f"Best English validation accuracy: {float(trainer.state.best_metric):.4f}")
    print(f"Peak GPU memory: {peak_gpu_memory_gb:.2f} GB")
    print("Best checkpoint:", trainer.state.best_model_checkpoint)
    print("Saved model:", BEST_MODEL_DIR)
    print("Saved results:", RESULTS_DIR)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
