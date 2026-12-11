"""Cross-lingual consistency distillation for strict zero-shot Arabic XNLI.

Training uses aligned English-Arabic pairs.  Gold/source labels supervise only
the English member of each pair; Arabic receives a directional KL consistency
loss from the detached English prediction.  English validation selects the
checkpoint, and the Arabic test set is evaluated once after model selection.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import transformers
import datasets
from datasets import Dataset, load_from_disk
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.modeling_outputs import SequenceClassifierOutput


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR


def project_path(environment_name: str, default_relative_path: str) -> Path:
    configured = os.environ.get(environment_name)
    path = Path(configured) if configured else PROJECT_ROOT / default_relative_path
    return path if path.is_absolute() else PROJECT_ROOT / path


LABEL_NAMES = ["entailment", "neutral", "contradiction"]
METHOD_NAME = "cross_lingual_consistency_distillation"
SEED = int(os.environ.get("EXPERIMENT_SEED", "42"))
DATA_SELECTION_SEED = int(os.environ.get("DATA_SELECTION_SEED", "42"))
RUN_SUFFIX = "" if SEED == 42 else f"_seed{SEED}"
MAX_LENGTH = 128
SAMPLES_PER_CLASS = 35_232
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 4
NUM_EPOCHS = 1
LEARNING_RATE = 5e-6
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06
CONSISTENCY_WEIGHT = 1.0
DISTILLATION_TEMPERATURE = 1.0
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
PARALLEL_DATA_PATH = project_path(
    "PARALLEL_DATA_PATH", "data/processed/xnli_en_ar_parallel"
)
ZERO_SHOT_DATA_PATH = project_path(
    "ZERO_SHOT_DATA_PATH", "data/processed/xnli_zero_shot"
)
OUTPUT_DIR = project_path(
    "CONSISTENCY_OUTPUT_DIR",
    f"models/xlmr_parallel_consistency{RUN_SUFFIX}",
)
BEST_MODEL_DIR = OUTPUT_DIR / "best_model"
RESULTS_DIR = project_path(
    "CONSISTENCY_RESULTS_DIR",
    f"results/xlmr_parallel_consistency{RUN_SUFFIX}",
)
RUN_MANIFEST = OUTPUT_DIR / "run_manifest.json"
SUCCESS_MARKER = RESULTS_DIR / "run_complete.json"

REFERENCE_RESULTS = {
    "baseline_same_seed": BASELINE_METRICS_PATH,
    "ce_t090_seed42_fixed_reference": PROJECT_ROOT
    / "results/xlmr_pseudo_adaptation_ce_t090/arabic_test_metrics.json",
    "rdrop_t090_seed42_fixed_reference": PROJECT_ROOT
    / "results/xlmr_pseudo_adaptation_rdrop_t090/arabic_test_metrics.json",
    "source_replay_t090_seed42_fixed_reference": PROJECT_ROOT
    / (
        "results/xlmr_source_replay_confweighted_t090/"
        "arabic_test_metrics.json"
    ),
}


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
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


def model_artifact_hashes() -> dict[str, str]:
    return {
        path.relative_to(BEST_MODEL_DIR).as_posix(): file_sha256(path)
        for path in sorted(BEST_MODEL_DIR.rglob("*"))
        if path.is_file()
    }


def validate_saved_model_artifacts() -> None:
    for name in ("config.json", "tokenizer_config.json"):
        path = BEST_MODEL_DIR / name
        json.loads(path.read_text(encoding="utf-8"))
    weight_files = [
        *BEST_MODEL_DIR.glob("*.safetensors"),
        *BEST_MODEL_DIR.glob("pytorch_model*.bin"),
    ]
    if not any(path.stat().st_size >= MIN_MODEL_WEIGHT_BYTES for path in weight_files):
        raise RuntimeError(f"Saved model weights are missing or incomplete: {BEST_MODEL_DIR}")


def baseline_identity() -> dict[str, Any]:
    model_config = BASELINE_MODEL_PATH / "config.json"
    weight_files = sorted(
        [
            *BASELINE_MODEL_PATH.glob("*.safetensors"),
            *BASELINE_MODEL_PATH.glob("pytorch_model*.bin"),
        ],
        key=lambda path: path.name,
    )
    baseline_success_marker = BASELINE_METRICS_PATH.parent / "run_complete.json"
    return {
        "path": str(BASELINE_MODEL_PATH.resolve()),
        "config_sha256": file_sha256(model_config),
        "weight_files": [
            {"name": path.name, "size_bytes": path.stat().st_size}
            for path in weight_files
        ],
        "baseline_success_marker_sha256": (
            file_sha256(baseline_success_marker)
            if baseline_success_marker.is_file()
            else None
        ),
    }


def expected_run_manifest() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "method": METHOD_NAME,
        "seed": SEED,
        "data_selection_seed": DATA_SELECTION_SEED,
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "baseline": baseline_identity(),
        "parallel_data_path": str(PARALLEL_DATA_PATH.resolve()),
        "zero_shot_data_path": str(ZERO_SHOT_DATA_PATH.resolve()),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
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
            "consistency_weight": CONSISTENCY_WEIGHT,
            "distillation_temperature": DISTILLATION_TEMPERATURE,
            "eval_steps": EVAL_STEPS,
            "precision": "bf16",
        },
    }


def ensure_run_manifest() -> None:
    expected = expected_run_manifest()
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
    temporary_manifest = RUN_MANIFEST.with_suffix(".tmp")
    write_json(temporary_manifest, expected)
    temporary_manifest.replace(RUN_MANIFEST)


def successful_result_exists() -> bool:
    if not SUCCESS_MARKER.is_file() or not RUN_MANIFEST.is_file():
        return False
    artifacts = {
        "experiment_config.json": RESULTS_DIR / "experiment_config.json",
        "arabic_test_metrics.json": RESULTS_DIR / "arabic_test_metrics.json",
        "arabic_test_predictions.csv": RESULTS_DIR / "arabic_test_predictions.csv",
    }
    weight_files = [
        *BEST_MODEL_DIR.glob("*.safetensors"),
        *BEST_MODEL_DIR.glob("pytorch_model*.bin"),
    ]
    try:
        marker = json.loads(SUCCESS_MARKER.read_text(encoding="utf-8"))
        recorded_hashes = marker.get("artifacts_sha256", {})
        recorded_model_hashes = marker.get("model_artifacts_sha256", {})
        return (
            marker.get("schema_version") == 1
            and marker.get("method") == METHOD_NAME
            and marker.get("seed") == SEED
            and marker.get("data_selection_seed") == DATA_SELECTION_SEED
            and marker.get("run_manifest_sha256") == file_sha256(RUN_MANIFEST)
            and all(path.is_file() for path in artifacts.values())
            and all(
                recorded_hashes.get(name) == file_sha256(path)
                for name, path in artifacts.items()
            )
            and (BEST_MODEL_DIR / "config.json").is_file()
            and (BEST_MODEL_DIR / "tokenizer_config.json").is_file()
            and any(
                path.stat().st_size >= MIN_MODEL_WEIGHT_BYTES
                for path in weight_files
            )
            and isinstance(recorded_model_hashes, dict)
            and bool(recorded_model_hashes)
            and all(
                (BEST_MODEL_DIR / name).is_file()
                and recorded_hash == file_sha256(BEST_MODEL_DIR / name)
                for name, recorded_hash in recorded_model_hashes.items()
            )
        )
    except (OSError, json.JSONDecodeError, AttributeError, TypeError):
        return False


def write_success_marker() -> None:
    validate_saved_model_artifacts()
    artifact_names = (
        "experiment_config.json",
        "arabic_test_metrics.json",
        "arabic_test_predictions.csv",
    )
    marker = {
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
    temporary_marker = SUCCESS_MARKER.with_suffix(".tmp")
    write_json(temporary_marker, marker)
    temporary_marker.replace(SUCCESS_MARKER)


def last_complete_checkpoint(output_dir: Path) -> str | None:
    candidates: list[tuple[int, Path]] = []
    for path in output_dir.glob("checkpoint-*"):
        try:
            step = int(path.name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        if path.is_dir():
            candidates.append((step, path))

    skipped: list[str] = []
    for step, path in sorted(candidates, reverse=True):
        required = (
            path / "trainer_state.json",
            path / "optimizer.pt",
            path / "scheduler.pt",
            path / "training_args.bin",
        )
        rng_files = list(path.glob("rng_state*.pth"))
        weight_files = [
            *path.glob("*.safetensors"),
            *path.glob("pytorch_model*.bin"),
        ]
        try:
            state = json.loads(
                (path / "trainer_state.json").read_text(encoding="utf-8")
            )
            valid = (
                all(item.is_file() and item.stat().st_size > 0 for item in required)
                and any(item.stat().st_size > 0 for item in rng_files)
                and any(
                    item.stat().st_size >= MIN_MODEL_WEIGHT_BYTES
                    for item in weight_files
                )
                and int(state.get("global_step", -1)) == step
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            valid = False
        if valid:
            if skipped:
                print("Ignoring incomplete newer checkpoint(s):", ", ".join(skipped))
            return str(path)
        skipped.append(path.name)

    if skipped:
        print("No complete checkpoint found; ignored:", ", ".join(skipped))
    return None


def load_reference_metrics(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))

    def first_present(*keys: str) -> float | None:
        for key in keys:
            if key in data:
                return float(data[key])
        return None

    result: dict[str, float] = {}
    accuracy = first_present("test_accuracy", "accuracy", "eval_accuracy")
    macro_f1 = first_present("test_macro_f1", "macro_f1", "eval_macro_f1")
    if accuracy is not None:
        result["accuracy"] = accuracy
    if macro_f1 is not None:
        result["macro_f1"] = macro_f1
    return result


def require_paths() -> None:
    missing = [
        str(path)
        for path in (BASELINE_MODEL_PATH, PARALLEL_DATA_PATH, ZERO_SHOT_DATA_PATH)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError("Required path(s) missing: " + ", ".join(missing))


def validate_parallel_schema(dataset: Dataset) -> None:
    required = {
        "source_index",
        "english_premise",
        "english_hypothesis",
        "arabic_premise",
        "arabic_hypothesis",
        "source_label",
    }
    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(f"Parallel dataset is missing columns: {sorted(missing)}")
    forbidden = {"arabic_label", "target_label"}.intersection(dataset.column_names)
    if forbidden:
        raise ValueError(
            "Target-language labels must not be present during training: "
            f"{sorted(forbidden)}"
        )


def select_balanced_parallel_pairs(dataset: Dataset) -> Dataset:
    labels = np.asarray(dataset["source_label"], dtype=np.int64)
    rng = np.random.default_rng(DATA_SELECTION_SEED)
    selected: list[np.ndarray] = []
    available_counts: dict[str, int] = {}
    for label_id, label_name in enumerate(LABEL_NAMES):
        indices = np.flatnonzero(labels == label_id)
        available_counts[label_name] = int(len(indices))
        if len(indices) < SAMPLES_PER_CLASS:
            raise ValueError(
                f"Class {label_name!r} has only {len(indices)} examples; "
                f"{SAMPLES_PER_CLASS} are required."
            )
        selected.append(rng.permutation(indices)[:SAMPLES_PER_CLASS])

    chosen = np.concatenate(selected)
    chosen = rng.permutation(chosen)
    balanced = dataset.select(chosen.tolist())
    balanced_labels = np.asarray(balanced["source_label"], dtype=np.int64)
    final_counts = {
        name: int((balanced_labels == label_id).sum())
        for label_id, name in enumerate(LABEL_NAMES)
    }
    print("Available source-label counts:", available_counts)
    print("Selected source-label counts:", final_counts)
    return balanced


@dataclass
class ParallelDataCollator:
    tokenizer: Any

    def __post_init__(self) -> None:
        self.base_collator = DataCollatorWithPadding(
            tokenizer=self.tokenizer,
            pad_to_multiple_of=8,
        )

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if features and "en_input_ids" in features[0]:
            english = [
                {key[3:]: value for key, value in item.items() if key.startswith("en_")}
                for item in features
            ]
            arabic = [
                {key[3:]: value for key, value in item.items() if key.startswith("ar_")}
                for item in features
            ]
            en_batch = self.base_collator(english)
            ar_batch = self.base_collator(arabic)
            batch = {f"en_{key}": value for key, value in en_batch.items()}
            batch.update({f"ar_{key}": value for key, value in ar_batch.items()})
            batch["labels"] = torch.tensor(
                [int(item["labels"]) for item in features], dtype=torch.long
            )
            return batch
        return self.base_collator(features)


class CrossLingualConsistencyTrainer(Trainer):
    """English CE plus directional detached-teacher KL on aligned Arabic."""

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, SequenceClassifierOutput]:
        del num_items_in_batch
        labels = inputs.pop("labels")

        if "en_input_ids" not in inputs:
            outputs = model(**inputs, labels=labels)
            return (outputs.loss, outputs) if return_outputs else outputs.loss

        english_inputs = {
            key[3:]: value for key, value in inputs.items() if key.startswith("en_")
        }
        arabic_inputs = {
            key[3:]: value for key, value in inputs.items() if key.startswith("ar_")
        }

        english_outputs = model(**english_inputs)
        arabic_outputs = model(**arabic_inputs)
        english_ce = F.cross_entropy(english_outputs.logits, labels)

        temperature = DISTILLATION_TEMPERATURE
        teacher_probabilities = F.softmax(
            english_outputs.logits.detach() / temperature,
            dim=-1,
        )
        arabic_log_probabilities = F.log_softmax(
            arabic_outputs.logits / temperature,
            dim=-1,
        )
        directional_kl = F.kl_div(
            arabic_log_probabilities,
            teacher_probabilities,
            reduction="batchmean",
        ) * (temperature**2)
        loss = english_ce + CONSISTENCY_WEIGHT * directional_kl

        outputs = SequenceClassifierOutput(loss=loss, logits=arabic_outputs.logits)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_prediction: Any) -> dict[str, float]:
    predictions = np.argmax(eval_prediction.predictions, axis=-1)
    labels = eval_prediction.label_ids
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
        "weighted_f1": f1_score(labels, predictions, average="weighted"),
    }


def make_tokenizers(tokenizer: Any):
    def tokenize_parallel(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        english = tokenizer(
            batch["english_premise"],
            batch["english_hypothesis"],
            truncation=True,
            max_length=MAX_LENGTH,
        )
        arabic = tokenizer(
            batch["arabic_premise"],
            batch["arabic_hypothesis"],
            truncation=True,
            max_length=MAX_LENGTH,
        )
        encoded = {f"en_{key}": value for key, value in english.items()}
        encoded.update({f"ar_{key}": value for key, value in arabic.items()})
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

    return tokenize_parallel, tokenize_standard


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
    require_paths()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_run_manifest()
    if successful_result_exists():
        print(f"Completed run already verified for seed {SEED}; nothing to do.")
        return
    SUCCESS_MARKER.unlink(missing_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this training script.")

    print("=== Cross-lingual consistency distillation ===")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Starting model:", BASELINE_MODEL_PATH)
    print("Experiment seed:", SEED)
    print("Fixed parallel-data selection seed:", DATA_SELECTION_SEED)
    print("Output directory:", OUTPUT_DIR)
    print("Results directory:", RESULTS_DIR)
    print("Loss: English CE + 1.0 * KL(detached English || Arabic)")
    print("Arabic gold labels are never used during training or model selection.")
    print("Model selection data: labeled English validation only")
    print("Final evaluation data: Arabic test, used once after selection")

    parallel = load_from_disk(str(PARALLEL_DATA_PATH))
    validate_parallel_schema(parallel)
    parallel = select_balanced_parallel_pairs(parallel)

    zero_shot = load_from_disk(str(ZERO_SHOT_DATA_PATH))
    if "validation" not in zero_shot or "test" not in zero_shot:
        raise ValueError("xnli_zero_shot must contain validation and test splits.")
    validation = zero_shot["validation"]
    arabic_test = zero_shot["test"]

    data_summary = {
        "parallel_train": len(parallel),
        "parallel_class_counts": {
            name: int(np.sum(np.asarray(parallel["source_label"]) == label_id))
            for label_id, name in enumerate(LABEL_NAMES)
        },
        "english_validation": len(validation),
        "arabic_test": len(arabic_test),
    }
    print(data_summary)

    tokenizer = AutoTokenizer.from_pretrained(str(BASELINE_MODEL_PATH), use_fast=True)
    tokenize_parallel, tokenize_standard = make_tokenizers(tokenizer)

    print("Tokenizing balanced English-Arabic pairs, validation, and test...")
    tokenized_parallel = parallel.map(
        tokenize_parallel,
        batched=True,
        remove_columns=parallel.column_names,
        desc="Tokenizing aligned English-Arabic train",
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

    print("Loading the original zero-shot baseline...")
    model = AutoModelForSequenceClassification.from_pretrained(
        str(BASELINE_MODEL_PATH),
        num_labels=len(LABEL_NAMES),
        id2label={index: name for index, name in enumerate(LABEL_NAMES)},
        label2id={name: index for index, name in enumerate(LABEL_NAMES)},
    )
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    effective_batch = TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
    optimizer_steps = math.ceil(len(tokenized_parallel) / effective_batch) * NUM_EPOCHS
    warmup_steps = round(optimizer_steps * WARMUP_RATIO)
    print("\n=== Consistency training plan ===")
    print("Balanced aligned pairs:", len(tokenized_parallel))
    print("Effective batch size:", effective_batch)
    print("Optimizer steps:", optimizer_steps)
    print("Warmup steps:", warmup_steps)
    print("Consistency weight:", CONSISTENCY_WEIGHT)
    print("Distillation temperature:", DISTILLATION_TEMPERATURE)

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

    trainer = CrossLingualConsistencyTrainer(
        model=model,
        args=training_arguments,
        train_dataset=tokenized_parallel,
        eval_dataset=tokenized_validation,
        data_collator=ParallelDataCollator(tokenizer),
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )

    last_checkpoint = last_complete_checkpoint(OUTPUT_DIR)
    if last_checkpoint:
        print("Resuming automatically from:", last_checkpoint)
    else:
        print("Starting cross-lingual consistency training from the baseline...")

    torch.cuda.reset_peak_memory_stats()
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)

    print("\nEvaluating the selected model once on Arabic test...")
    test_output = trainer.predict(tokenized_test, metric_key_prefix="test")
    logits = np.asarray(test_output.predictions)
    labels = np.asarray(test_output.label_ids, dtype=np.int64)
    predictions = np.argmax(logits, axis=-1)
    probabilities = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    peak_gpu_memory_gb = torch.cuda.max_memory_allocated() / (1024**3)

    report = classification_report(
        labels,
        predictions,
        labels=list(range(len(LABEL_NAMES))),
        target_names=LABEL_NAMES,
        output_dict=True,
        digits=6,
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=list(range(len(LABEL_NAMES))))
    test_metrics = dict(test_output.metrics)
    test_metrics["method"] = METHOD_NAME
    test_metrics["experiment_seed"] = SEED
    test_metrics["peak_gpu_memory_gb"] = peak_gpu_memory_gb
    test_metrics["best_checkpoint"] = trainer.state.best_model_checkpoint
    test_metrics["best_english_validation_accuracy"] = trainer.state.best_metric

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
            "objective": "CE(source_label, English) + lambda * KL(stopgrad(English) || Arabic)",
            "consistency_weight": CONSISTENCY_WEIGHT,
            "distillation_temperature": DISTILLATION_TEMPERATURE,
            "samples_per_class": SAMPLES_PER_CLASS,
            "seed": SEED,
            "data_selection_seed": DATA_SELECTION_SEED,
            "max_length": MAX_LENGTH,
            "effective_batch_size": effective_batch,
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
        labels,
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
        name: load_reference_metrics(path) for name, path in REFERENCE_RESULTS.items()
    }
    accuracy = float(test_metrics["test_accuracy"])
    macro_f1 = float(test_metrics["test_macro_f1"])
    comparison = {
        name: {
            "accuracy_change": accuracy - metrics["accuracy"],
            "macro_f1_change": macro_f1 - metrics["macro_f1"],
        }
        for name, metrics in references.items()
        if "accuracy" in metrics and "macro_f1" in metrics
    }
    write_json(RESULTS_DIR / "reference_comparison.json", comparison)
    write_success_marker()

    print("\n=== Parallel consistency final Arabic result ===")
    for name, metrics in references.items():
        if "accuracy" in metrics:
            print(f"{name} accuracy: {metrics['accuracy']:.4f}")
    print(f"Parallel consistency accuracy: {accuracy:.4f}")
    for name, changes in comparison.items():
        print(f"Accuracy change vs {name}: {changes['accuracy_change']:+.4f}")
    for name, metrics in references.items():
        if "macro_f1" in metrics:
            print(f"{name} Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Parallel consistency Macro-F1: {macro_f1:.4f}")
    for name, changes in comparison.items():
        print(f"Macro-F1 change vs {name}: {changes['macro_f1_change']:+.4f}")
    print(f"Parallel consistency Weighted-F1: {test_metrics['test_weighted_f1']:.4f}")
    print(f"Best English validation accuracy: {float(trainer.state.best_metric):.4f}")
    print(f"Peak GPU memory: {peak_gpu_memory_gb:.2f} GB")
    print("Best checkpoint:", trainer.state.best_model_checkpoint)
    print("Saved model:", BEST_MODEL_DIR)
    print("Saved results:", RESULTS_DIR)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
