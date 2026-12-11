import csv
import hashlib
import json
import math
import os
import platform
from pathlib import Path

import datasets
import numpy as np
import sklearn
import torch
import transformers
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


# -----------------------------
# Reproducible experiment setup
# -----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR


def project_path(environment_name, default_relative_path):
    configured = os.environ.get(environment_name)
    path = Path(configured) if configured else PROJECT_ROOT / default_relative_path
    return path if path.is_absolute() else PROJECT_ROOT / path


MODEL_NAME = "FacebookAI/xlm-roberta-base"
DATA_PATH = project_path("ZERO_SHOT_DATA_PATH", "data/processed/xnli_zero_shot")
METHOD_NAME = "strict_zero_shot_baseline"

LABEL_NAMES = ["entailment", "neutral", "contradiction"]
SEED = int(os.environ.get("EXPERIMENT_SEED", "42"))
RUN_SUFFIX = "" if SEED == 42 else f"_seed{SEED}"
OUTPUT_DIR = project_path(
    "BASELINE_OUTPUT_DIR",
    f"models/xlmr_zero_shot_baseline{RUN_SUFFIX}",
)
RESULTS_DIR = project_path(
    "BASELINE_RESULTS_DIR",
    f"results/xlmr_zero_shot_baseline{RUN_SUFFIX}",
)
BEST_MODEL_DIR = OUTPUT_DIR / "best_model"
RUN_MANIFEST = OUTPUT_DIR / "run_manifest.json"
SUCCESS_MARKER = RESULTS_DIR / "run_complete.json"
MAX_LENGTH = 128
TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 2
NUM_EPOCHS = 2
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.06
EVAL_SAVE_STEPS = 4000
MIN_MODEL_WEIGHT_BYTES = 100 * 1024 * 1024


def to_jsonable(value):
    """Convert NumPy/Torch values into standard JSON-compatible objects."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return value


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(to_jsonable(data), file, ensure_ascii=False, indent=2)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_artifact_hashes():
    return {
        path.relative_to(BEST_MODEL_DIR).as_posix(): file_sha256(path)
        for path in sorted(BEST_MODEL_DIR.rglob("*"))
        if path.is_file()
    }


def validate_saved_model_artifacts():
    for name in ("config.json", "tokenizer_config.json"):
        path = BEST_MODEL_DIR / name
        json.loads(path.read_text(encoding="utf-8"))
    weight_files = [
        *BEST_MODEL_DIR.glob("*.safetensors"),
        *BEST_MODEL_DIR.glob("pytorch_model*.bin"),
    ]
    if not any(path.stat().st_size >= MIN_MODEL_WEIGHT_BYTES for path in weight_files):
        raise RuntimeError(f"Saved model weights are missing or incomplete: {BEST_MODEL_DIR}")


def expected_run_manifest():
    return {
        "schema_version": 1,
        "method": METHOD_NAME,
        "seed": SEED,
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "model_name": MODEL_NAME,
        "data_path": str(DATA_PATH.resolve()),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
        },
        "hyperparameters": {
            "max_length": MAX_LENGTH,
            "train_batch_size": TRAIN_BATCH_SIZE,
            "eval_batch_size": EVAL_BATCH_SIZE,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "num_epochs": NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "warmup_fraction": WARMUP_FRACTION,
            "eval_save_steps": EVAL_SAVE_STEPS,
            "precision": "bf16",
        },
    }


def ensure_run_manifest():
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
    save_json(expected, temporary_manifest)
    temporary_manifest.replace(RUN_MANIFEST)


def successful_result_exists():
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


def write_success_marker():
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
        "run_manifest_sha256": file_sha256(RUN_MANIFEST),
        "artifacts_sha256": {
            name: file_sha256(RESULTS_DIR / name) for name in artifact_names
        },
        "model_artifacts_sha256": model_artifact_hashes(),
    }
    temporary_marker = SUCCESS_MARKER.with_suffix(".tmp")
    save_json(marker, temporary_marker)
    temporary_marker.replace(SUCCESS_MARKER)


def last_complete_checkpoint(output_dir):
    candidates = []
    for path in output_dir.glob("checkpoint-*"):
        try:
            step = int(path.name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        if path.is_dir():
            candidates.append((step, path))

    skipped = []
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


def compute_metrics(eval_prediction):
    logits, labels = eval_prediction
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "weighted_f1": f1_score(
            labels, predictions, average="weighted", zero_division=0
        ),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_run_manifest()
    if successful_result_exists():
        print(f"Completed run already verified for seed {SEED}; nothing to do.")
        return
    SUCCESS_MARKER.unlink(missing_ok=True)
    set_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU was not detected. Stop before full training.")
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run prepare_zero_shot_xnli.py first."
        )

    print("=== Strict zero-shot XNLI baseline ===")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")
    print(f"Model: {MODEL_NAME}")
    print(f"Experiment seed: {SEED}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Results directory: {RESULTS_DIR}")
    print("Train/validation language: English")
    print("Final test language: Arabic")

    print("\nLoading prepared dataset...")
    raw_dataset = load_from_disk(str(DATA_PATH))
    raw_test = raw_dataset["test"]

    print({split: len(raw_dataset[split]) for split in raw_dataset})
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    def tokenize_batch(batch):
        return tokenizer(
            batch["premise"],
            batch["hypothesis"],
            truncation=True,
            max_length=MAX_LENGTH,
        )

    print("Tokenizing all splits...")
    tokenized = raw_dataset.rename_column("label", "labels").map(
        tokenize_batch,
        batched=True,
        remove_columns=["premise", "hypothesis"],
        desc="Tokenizing XNLI",
    )

    print("Loading XLM-R sequence-classification model...")
    id2label = {index: name for index, name in enumerate(LABEL_NAMES)}
    label2id = {name: index for index, name in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_NAMES),
        id2label=id2label,
        label2id=label2id,
    )
    model.config.use_cache = False

    effective_batch_size = TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
    optimizer_steps_per_epoch = math.ceil(len(tokenized["train"]) / effective_batch_size)
    total_optimizer_steps = math.ceil(optimizer_steps_per_epoch * NUM_EPOCHS)
    warmup_steps = round(total_optimizer_steps * WARMUP_FRACTION)

    experiment_config = {
        "method": METHOD_NAME,
        "protocol": {
            "train": "English XNLI train",
            "validation": "English XNLI validation",
            "test": "Arabic XNLI test",
            "arabic_labels_used_during_training_or_selection": False,
        },
        "model_name": MODEL_NAME,
        "seed": SEED,
        "max_length": MAX_LENGTH,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "effective_batch_size": effective_batch_size,
        "num_epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_steps": warmup_steps,
        "eval_save_steps": EVAL_SAVE_STEPS,
        "precision": "bf16",
        "gradient_checkpointing": True,
        "dataset_sizes": {split: len(raw_dataset[split]) for split in raw_dataset},
        "versions": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "scikit_learn": sklearn.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "operating_system": platform.platform(),
        },
    }
    save_json(experiment_config, RESULTS_DIR / "experiment_config.json")

    print("\n=== Training plan ===")
    print(f"Effective batch size: {effective_batch_size}")
    print(f"Optimizer steps per epoch: {optimizer_steps_per_epoch}")
    print(f"Total optimizer steps: {total_optimizer_steps}")
    print(f"Warmup steps: {warmup_steps}")

    training_arguments = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        seed=SEED,
        data_seed=SEED,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=warmup_steps,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        bf16=True,
        fp16=False,
        tf32=True,
        gradient_checkpointing=True,
        max_grad_norm=1.0,
        eval_strategy="steps",
        eval_steps=EVAL_SAVE_STEPS,
        save_strategy="steps",
        save_steps=EVAL_SAVE_STEPS,
        logging_strategy="steps",
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        save_total_limit=2,
        report_to="none",
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
    )

    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    torch.cuda.reset_peak_memory_stats()
    last_checkpoint = last_complete_checkpoint(OUTPUT_DIR)
    if last_checkpoint is not None:
        print(f"Resuming automatically from: {last_checkpoint}")
    print("\nStarting full English fine-tuning...")
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)

    print("\nEvaluating the selected model once on Arabic test...")
    test_output = trainer.predict(tokenized["test"], metric_key_prefix="test")
    predictions = np.argmax(test_output.predictions, axis=-1)
    gold_labels = np.asarray(raw_test["label"])

    peak_memory_gb = torch.cuda.max_memory_allocated() / (1024**3)
    final_metrics = dict(test_output.metrics)
    final_metrics["method"] = METHOD_NAME
    final_metrics["experiment_seed"] = SEED
    final_metrics["peak_gpu_memory_gb"] = peak_memory_gb
    final_metrics["best_checkpoint"] = trainer.state.best_model_checkpoint
    final_metrics["best_english_validation_accuracy"] = trainer.state.best_metric

    save_json(train_result.metrics, RESULTS_DIR / "train_metrics.json")
    save_json(final_metrics, RESULTS_DIR / "arabic_test_metrics.json")
    save_json(trainer.state.log_history, RESULTS_DIR / "training_history.json")

    report = classification_report(
        gold_labels,
        predictions,
        labels=[0, 1, 2],
        target_names=LABEL_NAMES,
        output_dict=True,
        digits=4,
        zero_division=0,
    )
    save_json(report, RESULTS_DIR / "arabic_classification_report.json")

    matrix = confusion_matrix(gold_labels, predictions, labels=[0, 1, 2])
    with open(
        RESULTS_DIR / "arabic_confusion_matrix.csv", "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["gold/predicted", *LABEL_NAMES])
        for label_name, row in zip(LABEL_NAMES, matrix):
            writer.writerow([label_name, *row.tolist()])

    with open(
        RESULTS_DIR / "arabic_test_predictions.csv", "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "premise",
                "hypothesis",
                "gold_id",
                "gold_label",
                "predicted_id",
                "predicted_label",
                "correct",
            ],
        )
        writer.writeheader()
        for example, gold, predicted in zip(raw_test, gold_labels, predictions):
            writer.writerow(
                {
                    "premise": example["premise"],
                    "hypothesis": example["hypothesis"],
                    "gold_id": int(gold),
                    "gold_label": LABEL_NAMES[int(gold)],
                    "predicted_id": int(predicted),
                    "predicted_label": LABEL_NAMES[int(predicted)],
                    "correct": int(gold == predicted),
                }
            )

    trainer.save_model(str(BEST_MODEL_DIR))
    tokenizer.save_pretrained(str(BEST_MODEL_DIR))
    write_success_marker()

    print("\n=== Final Arabic zero-shot result ===")
    print(f"Accuracy: {final_metrics['test_accuracy']:.4f}")
    print(f"Macro-F1: {final_metrics['test_macro_f1']:.4f}")
    print(f"Weighted-F1: {final_metrics['test_weighted_f1']:.4f}")
    print(f"Peak GPU memory: {peak_memory_gb:.2f} GB")
    print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    print(f"Saved model: {BEST_MODEL_DIR}")
    print(f"Saved results: {RESULTS_DIR}")


if __name__ == "__main__":
    # Avoid tokenizer subprocess warnings and keep Windows behavior predictable.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
