import csv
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
from datasets import DatasetDict, load_from_disk
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint


CONFIDENCE_THRESHOLD = float(os.environ.get("PSEUDO_CONFIDENCE_THRESHOLD", "0.85"))
ALLOWED_THRESHOLDS = {0.85, 0.90, 0.95}
if CONFIDENCE_THRESHOLD not in ALLOWED_THRESHOLDS:
    raise ValueError(
        "PSEUDO_CONFIDENCE_THRESHOLD must be one of: 0.85, 0.90, or 0.95"
    )
THRESHOLD_TAG = f"{int(round(CONFIDENCE_THRESHOLD * 100)):03d}"
THRESHOLD_TEXT = f"{CONFIDENCE_THRESHOLD:.2f}"

SCORED_DATA_PATH = Path("data/processed/xnli_ar_pseudo_scored")
SELECTED_DATA_PATH = Path(
    f"data/processed/xnli_ar_pseudo_balanced_t{THRESHOLD_TAG}"
)
SELECTION_SUMMARY_PATH = Path(
    f"results/pseudolabel_balanced_t{THRESHOLD_TAG}_summary.json"
)
ZERO_SHOT_DATA_PATH = Path("data/processed/xnli_zero_shot")
BASELINE_MODEL_PATH = Path("models/xlmr_zero_shot_baseline/best_model")

REFERENCE_METRICS = {
    "baseline": Path("results/xlmr_zero_shot_baseline/arabic_test_metrics.json"),
    "ce_t090": Path(
        "results/xlmr_pseudo_adaptation_ce_t090/arabic_test_metrics.json"
    ),
    "rdrop_t090": Path(
        "results/xlmr_pseudo_adaptation_rdrop_t090/arabic_test_metrics.json"
    ),
    "source_replay_t090": Path(
        "results/xlmr_source_replay_confweighted_t090/arabic_test_metrics.json"
    ),
}
if THRESHOLD_TAG != "085":
    REFERENCE_METRICS["ce_t085"] = Path(
        "results/xlmr_pseudo_adaptation_ce_t085/arabic_test_metrics.json"
    )

OUTPUT_DIR = Path(f"models/xlmr_pseudo_adaptation_ce_t{THRESHOLD_TAG}")
RESULTS_DIR = Path(f"results/xlmr_pseudo_adaptation_ce_t{THRESHOLD_TAG}")

LABEL_NAMES = ["entailment", "neutral", "contradiction"]
SEED = 42
MAX_LENGTH = 128
TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 2
NUM_EPOCHS = 1
LEARNING_RATE = 5e-6
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.06
EVAL_SAVE_STEPS = 1000


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return value


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(to_jsonable(data), file, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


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


def read_reference_metrics(path):
    if not path.exists():
        return {}
    metrics = load_json(path)
    return {
        "accuracy": metrics.get("test_accuracy"),
        "macro_f1": metrics.get("test_macro_f1"),
    }


def validate_selected_dataset(selected):
    required = {"premise", "hypothesis", "labels", "confidence"}
    missing = sorted(required.difference(selected.column_names))
    if missing:
        raise RuntimeError(f"Selected pseudo-data columns missing: {missing}")
    forbidden = {"label", "gold_label", "gold_id"}
    leaked = sorted(forbidden.intersection(selected.column_names))
    if leaked:
        raise RuntimeError(f"Arabic gold-label columns found: {leaked}")

    labels = np.asarray(selected["labels"], dtype=np.int64)
    confidences = np.asarray(selected["confidence"], dtype=np.float64)
    counts = {
        name: int((labels == label_id).sum())
        for label_id, name in enumerate(LABEL_NAMES)
    }
    if len(set(counts.values())) != 1:
        raise RuntimeError(f"Selected dataset is not class balanced: {counts}")
    if len(selected) == 0 or np.any(confidences < CONFIDENCE_THRESHOLD):
        raise RuntimeError("Selected data violates the confidence threshold.")
    return counts, confidences


def prepare_balanced_pseudolabels():
    if SELECTED_DATA_PATH.exists():
        print(f"Reusing existing balanced dataset: {SELECTED_DATA_PATH}")
        selected = load_from_disk(str(SELECTED_DATA_PATH))
        counts, confidences = validate_selected_dataset(selected)
        print(f"Existing class counts: {counts}")
        return selected

    print(
        f"\n=== Selecting balanced pseudo-labels at threshold {THRESHOLD_TEXT} ==="
    )
    loaded = load_from_disk(str(SCORED_DATA_PATH))
    if isinstance(loaded, DatasetDict):
        if "train" not in loaded:
            raise KeyError("Scored DatasetDict has no train split.")
        scored = loaded["train"]
    else:
        scored = loaded

    forbidden = {"label", "labels", "gold_label", "gold_id"}
    leaked = sorted(forbidden.intersection(scored.column_names))
    if leaked:
        raise RuntimeError(f"Gold-label columns found in scored Arabic data: {leaked}")
    required = {"premise", "hypothesis", "pseudo_label", "confidence", "margin"}
    missing = sorted(required.difference(scored.column_names))
    if missing:
        raise RuntimeError(f"Scored pseudo-data columns missing: {missing}")

    labels = np.asarray(scored["pseudo_label"], dtype=np.int64)
    confidences = np.asarray(scored["confidence"], dtype=np.float64)
    eligible = confidences >= CONFIDENCE_THRESHOLD
    eligible_indices = {}
    eligible_counts = {}
    for label_id, label_name in enumerate(LABEL_NAMES):
        indices = np.flatnonzero(eligible & (labels == label_id))
        ranking = np.argsort(-confidences[indices], kind="stable")
        eligible_indices[label_id] = indices[ranking]
        eligible_counts[label_name] = int(len(indices))

    samples_per_class = min(eligible_counts.values())
    if samples_per_class == 0:
        raise RuntimeError("At least one class has no eligible examples.")
    chosen_indices = []
    for label_id in range(len(LABEL_NAMES)):
        chosen_indices.extend(
            eligible_indices[label_id][:samples_per_class].tolist()
        )

    selected = scored.select(chosen_indices)
    selected = selected.add_column(
        "labels", [int(value) for value in selected["pseudo_label"]]
    )
    selected = selected.shuffle(seed=SEED)
    counts, selected_confidences = validate_selected_dataset(selected)
    selected.save_to_disk(str(SELECTED_DATA_PATH))

    summary = {
        "method": "calibrated confidence threshold plus equal top-k per class",
        "threshold": CONFIDENCE_THRESHOLD,
        "seed": SEED,
        "arabic_gold_labels_used": False,
        "input_samples": len(scored),
        "eligible_samples_before_balancing": int(eligible.sum()),
        "eligible_class_counts": eligible_counts,
        "samples_per_class": samples_per_class,
        "selected_samples": len(selected),
        "selected_class_counts": counts,
        "mean_confidence": float(selected_confidences.mean()),
        "minimum_confidence": float(selected_confidences.min()),
    }
    save_json(summary, SELECTION_SUMMARY_PATH)
    print(f"Eligible class counts: {eligible_counts}")
    print(f"Selected per class: {samples_per_class}")
    print(f"Total selected: {len(selected)}")
    print(f"Mean confidence: {selected_confidences.mean():.4f}")
    print(f"Saved dataset: {SELECTED_DATA_PATH}")
    return selected


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU was not detected.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is not supported on this GPU.")
    for required_path in [
        SCORED_DATA_PATH,
        ZERO_SHOT_DATA_PATH,
        BASELINE_MODEL_PATH,
    ]:
        if not required_path.exists():
            raise FileNotFoundError(f"Required path not found: {required_path}")

    print(
        "=== Threshold ablation: balanced CE adaptation at "
        f"{THRESHOLD_TEXT} ==="
    )
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Starting model: {BASELINE_MODEL_PATH}")
    print(f"Pseudo-label confidence threshold: {CONFIDENCE_THRESHOLD}")
    print("Model selection data: labeled English validation only")
    print("Final evaluation data: Arabic test, used once after selection")

    pseudo_train = prepare_balanced_pseudolabels()
    zero_shot = load_from_disk(str(ZERO_SHOT_DATA_PATH))
    english_validation = zero_shot["validation"]
    arabic_test = zero_shot["test"]
    class_counts, selected_confidences = validate_selected_dataset(pseudo_train)

    print(
        {
            "pseudo_train": len(pseudo_train),
            "class_counts": class_counts,
            "english_validation": len(english_validation),
            "arabic_test": len(arabic_test),
        }
    )

    tokenizer = AutoTokenizer.from_pretrained(str(BASELINE_MODEL_PATH), use_fast=True)

    def tokenize_pseudo_batch(batch):
        encoded = tokenizer(
            batch["premise"],
            batch["hypothesis"],
            truncation=True,
            max_length=MAX_LENGTH,
        )
        encoded["labels"] = batch["labels"]
        return encoded

    def tokenize_gold_batch(batch):
        encoded = tokenizer(
            batch["premise"],
            batch["hypothesis"],
            truncation=True,
            max_length=MAX_LENGTH,
        )
        encoded["labels"] = batch["label"]
        return encoded

    print(
        f"Tokenizing threshold-{THRESHOLD_TEXT} train, English validation, "
        "and Arabic test..."
    )
    tokenized_train = pseudo_train.map(
        tokenize_pseudo_batch,
        batched=True,
        remove_columns=pseudo_train.column_names,
        desc=f"Tokenizing t={THRESHOLD_TEXT} pseudo-label train",
    )
    tokenized_validation = english_validation.map(
        tokenize_gold_batch,
        batched=True,
        remove_columns=english_validation.column_names,
        desc="Tokenizing English validation",
    )
    tokenized_test = arabic_test.map(
        tokenize_gold_batch,
        batched=True,
        remove_columns=arabic_test.column_names,
        desc="Tokenizing Arabic test",
    )

    print("Loading the original zero-shot baseline...")
    model = AutoModelForSequenceClassification.from_pretrained(
        str(BASELINE_MODEL_PATH)
    )
    model.config.use_cache = False

    effective_batch_size = TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
    steps_per_epoch = math.ceil(len(tokenized_train) / effective_batch_size)
    total_steps = math.ceil(steps_per_epoch * NUM_EPOCHS)
    warmup_steps = round(total_steps * WARMUP_FRACTION)

    experiment_config = {
        "experiment": f"threshold_ablation_balanced_ce_t{THRESHOLD_TAG}",
        "starting_model": str(BASELINE_MODEL_PATH),
        "pseudo_data": str(SELECTED_DATA_PATH),
        "pseudo_confidence_threshold": CONFIDENCE_THRESHOLD,
        "pseudo_class_balancing": "equal top-k per predicted class",
        "loss": "standard cross-entropy on hard pseudo-labels",
        "arabic_gold_labels_used_for_training_or_selection": False,
        "model_selection": "English XNLI validation accuracy",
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
        "dataset_sizes": {
            "pseudo_train": len(pseudo_train),
            "english_validation": len(english_validation),
            "arabic_test": len(arabic_test),
        },
        "selected_class_counts": class_counts,
        "selected_mean_confidence": float(selected_confidences.mean()),
        "versions": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "scikit_learn": sklearn.__version__,
            "cuda_runtime": torch.version.cuda,
        },
    }
    save_json(experiment_config, RESULTS_DIR / "experiment_config.json")

    print(f"\n=== Threshold-{THRESHOLD_TEXT} training plan ===")
    print(f"Effective batch size: {effective_batch_size}")
    print(f"Optimizer steps: {total_steps}")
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
        train_dataset=tokenized_train,
        eval_dataset=tokenized_validation,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    torch.cuda.reset_peak_memory_stats()
    last_checkpoint = get_last_checkpoint(str(OUTPUT_DIR))
    if last_checkpoint is not None:
        print(f"Resuming automatically from: {last_checkpoint}")

    print(
        f"\nStarting balanced CE adaptation at threshold {THRESHOLD_TEXT}..."
    )
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)

    print("\nEvaluating the selected model once on Arabic test...")
    test_output = trainer.predict(tokenized_test, metric_key_prefix="test")
    predictions = np.argmax(test_output.predictions, axis=-1)
    gold_labels = np.asarray(arabic_test["label"], dtype=np.int64)

    peak_memory_gb = torch.cuda.max_memory_allocated() / (1024**3)
    final_metrics = dict(test_output.metrics)
    final_metrics["peak_gpu_memory_gb"] = peak_memory_gb
    final_metrics["best_checkpoint"] = trainer.state.best_model_checkpoint
    final_metrics["best_english_validation_accuracy"] = trainer.state.best_metric

    references = {
        name: read_reference_metrics(path)
        for name, path in REFERENCE_METRICS.items()
    }
    for name, reference in references.items():
        if reference.get("accuracy") is not None:
            final_metrics[f"accuracy_change_from_{name}"] = (
                final_metrics["test_accuracy"] - reference["accuracy"]
            )
        if reference.get("macro_f1") is not None:
            final_metrics[f"macro_f1_change_from_{name}"] = (
                final_metrics["test_macro_f1"] - reference["macro_f1"]
            )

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
        RESULTS_DIR / "arabic_test_predictions.csv",
        "w",
        encoding="utf-8-sig",
        newline="",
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
        for example, gold, predicted in zip(arabic_test, gold_labels, predictions):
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

    final_model_dir = OUTPUT_DIR / "best_model"
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    print(f"\n=== Threshold {THRESHOLD_TEXT} CE final Arabic result ===")
    display_names = {
        "baseline": "Baseline",
        "ce_t090": "CE threshold 0.90",
        "rdrop_t090": "R-Drop threshold 0.90",
        "source_replay_t090": "Source replay threshold 0.90",
        "ce_t085": "CE threshold 0.85",
    }
    for name, reference in references.items():
        if reference.get("accuracy") is not None:
            print(f"{display_names[name]} accuracy: {reference['accuracy']:.4f}")
    print(
        f"CE threshold {THRESHOLD_TEXT} accuracy: "
        f"{final_metrics['test_accuracy']:.4f}"
    )
    for name in references:
        key = f"accuracy_change_from_{name}"
        if key in final_metrics:
            print(f"Accuracy change vs {name}: {final_metrics[key]:+.4f}")

    for name, reference in references.items():
        if reference.get("macro_f1") is not None:
            print(f"{display_names[name]} Macro-F1: {reference['macro_f1']:.4f}")
    print(
        f"CE threshold {THRESHOLD_TEXT} Macro-F1: "
        f"{final_metrics['test_macro_f1']:.4f}"
    )
    for name in references:
        key = f"macro_f1_change_from_{name}"
        if key in final_metrics:
            print(f"Macro-F1 change vs {name}: {final_metrics[key]:+.4f}")

    print(
        f"CE threshold {THRESHOLD_TEXT} Weighted-F1: "
        f"{final_metrics['test_weighted_f1']:.4f}"
    )
    print(f"Best English validation accuracy: {trainer.state.best_metric:.4f}")
    print(f"Peak GPU memory: {peak_memory_gb:.2f} GB")
    print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    print(f"Saved model: {final_model_dir}")
    print(f"Saved results: {RESULTS_DIR}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
