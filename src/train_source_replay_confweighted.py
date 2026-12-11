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
import torch.nn.functional as F
import transformers
from datasets import concatenate_datasets, load_from_disk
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


BASELINE_MODEL_PATH = Path("models/xlmr_zero_shot_baseline/best_model")
PSEUDO_DATA_PATH = Path("data/processed/xnli_ar_pseudo_balanced_t090")
ZERO_SHOT_DATA_PATH = Path("data/processed/xnli_zero_shot")

BASELINE_METRICS_PATH = Path(
    "results/xlmr_zero_shot_baseline/arabic_test_metrics.json"
)
CE_METRICS_PATH = Path(
    "results/xlmr_pseudo_adaptation_ce_t090/arabic_test_metrics.json"
)
RDROP_METRICS_PATH = Path(
    "results/xlmr_pseudo_adaptation_rdrop_t090/arabic_test_metrics.json"
)

OUTPUT_DIR = Path("models/xlmr_source_replay_confweighted_t090")
RESULTS_DIR = Path("results/xlmr_source_replay_confweighted_t090")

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
SOURCE_LOSS_WEIGHT = 0.5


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


class WeightedDataCollator:
    """Pads text inputs while preserving scalar loss weights and domain IDs."""

    def __init__(self, tokenizer):
        self.base_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def __call__(self, features):
        copied = [dict(feature) for feature in features]
        sample_weights = [
            float(feature.pop("sample_weight", 1.0)) for feature in copied
        ]
        domain_ids = [int(feature.pop("domain_id", -1)) for feature in copied]
        batch = self.base_collator(copied)
        batch["sample_weight"] = torch.tensor(sample_weights, dtype=torch.float32)
        batch["domain_id"] = torch.tensor(domain_ids, dtype=torch.long)
        return batch


class ConfidenceWeightedTrainer(Trainer):
    """Cross-entropy weighted by calibrated confidence or replay weight."""

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        sample_weights = inputs.pop("sample_weight", None)
        inputs.pop("domain_id", None)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        per_example_loss = F.cross_entropy(
            outputs.logits,
            labels,
            reduction="none",
        )
        if sample_weights is None:
            sample_weights = torch.ones_like(per_example_loss)
        else:
            sample_weights = sample_weights.to(
                device=per_example_loss.device,
                dtype=per_example_loss.dtype,
            )
        loss = (per_example_loss * sample_weights).sum() / sample_weights.sum().clamp_min(
            1e-8
        )
        return (loss, outputs) if return_outputs else loss


def read_reference_metrics(path):
    if not path.exists():
        return {}
    metrics = load_json(path)
    return {
        "accuracy": metrics.get("test_accuracy"),
        "macro_f1": metrics.get("test_macro_f1"),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU was not detected.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is not supported on this GPU.")
    for required_path in [
        BASELINE_MODEL_PATH,
        PSEUDO_DATA_PATH,
        ZERO_SHOT_DATA_PATH,
    ]:
        if not required_path.exists():
            raise FileNotFoundError(f"Required path not found: {required_path}")

    print("=== Ablation 3: source replay + confidence-weighted adaptation ===")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Starting model: {BASELINE_MODEL_PATH}")
    print("Arabic loss weight: calibrated pseudo-label confidence")
    print(f"English replay loss weight: {SOURCE_LOSS_WEIGHT}")
    print("Replay ratio: one sampled English item per Arabic pseudo-labeled item")
    print("Model selection data: labeled English validation only")
    print("Final evaluation data: Arabic test, used once after selection")

    pseudo_train = load_from_disk(str(PSEUDO_DATA_PATH))
    zero_shot = load_from_disk(str(ZERO_SHOT_DATA_PATH))
    english_train_full = zero_shot["train"]
    english_validation = zero_shot["validation"]
    arabic_test = zero_shot["test"]

    forbidden_columns = {"label", "gold_label", "gold_id"}
    leaked_columns = sorted(forbidden_columns.intersection(pseudo_train.column_names))
    if leaked_columns:
        raise RuntimeError(f"Gold-label columns found in pseudo data: {leaked_columns}")
    required_pseudo_columns = {"premise", "hypothesis", "labels", "confidence"}
    missing_columns = sorted(
        required_pseudo_columns.difference(pseudo_train.column_names)
    )
    if missing_columns:
        raise RuntimeError(f"Required pseudo-data columns missing: {missing_columns}")
    if len(english_train_full) < len(pseudo_train):
        raise RuntimeError("English source train is smaller than the pseudo dataset.")

    confidences = np.asarray(pseudo_train["confidence"], dtype=np.float64)
    if not np.isfinite(confidences).all():
        raise RuntimeError("Pseudo-label confidence contains NaN or infinity.")
    if np.any((confidences < 0.0) | (confidences > 1.0)):
        raise RuntimeError("Pseudo-label confidence must be between zero and one.")

    # Fixed sampling makes the replay set exactly reproducible.
    english_replay = english_train_full.shuffle(seed=SEED).select(
        range(len(pseudo_train))
    )

    print(
        {
            "pseudo_train": len(pseudo_train),
            "english_replay": len(english_replay),
            "mixed_train": len(pseudo_train) + len(english_replay),
            "english_validation": len(english_validation),
            "arabic_test": len(arabic_test),
            "mean_pseudo_weight": float(confidences.mean()),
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
        encoded["sample_weight"] = [float(value) for value in batch["confidence"]]
        encoded["domain_id"] = [1] * len(batch["labels"])
        return encoded

    def tokenize_replay_batch(batch):
        encoded = tokenizer(
            batch["premise"],
            batch["hypothesis"],
            truncation=True,
            max_length=MAX_LENGTH,
        )
        encoded["labels"] = batch["label"]
        encoded["sample_weight"] = [SOURCE_LOSS_WEIGHT] * len(batch["label"])
        encoded["domain_id"] = [0] * len(batch["label"])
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

    print("Tokenizing Arabic pseudo-labels, English replay, validation, and test...")
    tokenized_pseudo = pseudo_train.map(
        tokenize_pseudo_batch,
        batched=True,
        remove_columns=pseudo_train.column_names,
        desc="Tokenizing confidence-weighted Arabic",
    )
    tokenized_replay = english_replay.map(
        tokenize_replay_batch,
        batched=True,
        remove_columns=english_replay.column_names,
        desc="Tokenizing English replay",
    )
    mixed_train = concatenate_datasets([tokenized_pseudo, tokenized_replay]).shuffle(
        seed=SEED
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
    optimizer_steps_per_epoch = math.ceil(len(mixed_train) / effective_batch_size)
    total_optimizer_steps = math.ceil(optimizer_steps_per_epoch * NUM_EPOCHS)
    warmup_steps = round(total_optimizer_steps * WARMUP_FRACTION)

    pseudo_weight_sum = float(confidences.sum())
    replay_weight_sum = float(len(english_replay) * SOURCE_LOSS_WEIGHT)
    expected_pseudo_loss_share = pseudo_weight_sum / (
        pseudo_weight_sum + replay_weight_sum
    )

    experiment_config = {
        "experiment": "ablation_3_source_replay_confidence_weighted",
        "starting_model": str(BASELINE_MODEL_PATH),
        "pseudo_data": str(PSEUDO_DATA_PATH),
        "pseudo_confidence_threshold": 0.90,
        "pseudo_class_balancing": "equal top-k per predicted class",
        "pseudo_loss_weight": "calibrated confidence for each item",
        "source_replay_sampling": "fixed random sample equal to pseudo set size",
        "source_loss_weight": SOURCE_LOSS_WEIGHT,
        "expected_pseudo_loss_share": expected_pseudo_loss_share,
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
            "english_replay": len(english_replay),
            "mixed_train": len(mixed_train),
            "english_validation": len(english_validation),
            "arabic_test": len(arabic_test),
        },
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

    print("\n=== Source-replay adaptation plan ===")
    print(f"Effective batch size: {effective_batch_size}")
    print(f"Optimizer steps: {total_optimizer_steps}")
    print(f"Warmup steps: {warmup_steps}")
    print(f"Expected Arabic share of weighted loss: {expected_pseudo_loss_share:.2%}")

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
        remove_unused_columns=False,
    )

    trainer = ConfidenceWeightedTrainer(
        model=model,
        args=training_arguments,
        train_dataset=mixed_train,
        eval_dataset=tokenized_validation,
        processing_class=tokenizer,
        data_collator=WeightedDataCollator(tokenizer),
        compute_metrics=compute_metrics,
    )

    torch.cuda.reset_peak_memory_stats()
    last_checkpoint = get_last_checkpoint(str(OUTPUT_DIR))
    if last_checkpoint is not None:
        print(f"Resuming automatically from: {last_checkpoint}")

    print("\nStarting source replay + confidence-weighted adaptation...")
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
        "baseline": read_reference_metrics(BASELINE_METRICS_PATH),
        "ce": read_reference_metrics(CE_METRICS_PATH),
        "rdrop": read_reference_metrics(RDROP_METRICS_PATH),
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

    print("\n=== Ablation 3 source-replay final Arabic result ===")
    for name, label in [
        ("baseline", "Baseline"),
        ("ce", "CE adaptation"),
        ("rdrop", "R-Drop adaptation"),
    ]:
        reference = references[name]
        if reference.get("accuracy") is not None:
            print(f"{label} accuracy: {reference['accuracy']:.4f}")
    print(f"Source-replay accuracy: {final_metrics['test_accuracy']:.4f}")
    for name in ["baseline", "ce", "rdrop"]:
        key = f"accuracy_change_from_{name}"
        if key in final_metrics:
            print(f"Accuracy change vs {name}: {final_metrics[key]:+.4f}")

    for name, label in [
        ("baseline", "Baseline"),
        ("ce", "CE adaptation"),
        ("rdrop", "R-Drop adaptation"),
    ]:
        reference = references[name]
        if reference.get("macro_f1") is not None:
            print(f"{label} Macro-F1: {reference['macro_f1']:.4f}")
    print(f"Source-replay Macro-F1: {final_metrics['test_macro_f1']:.4f}")
    for name in ["baseline", "ce", "rdrop"]:
        key = f"macro_f1_change_from_{name}"
        if key in final_metrics:
            print(f"Macro-F1 change vs {name}: {final_metrics[key]:+.4f}")

    print(f"Source-replay Weighted-F1: {final_metrics['test_weighted_f1']:.4f}")
    print(f"Best English validation accuracy: {trainer.state.best_metric:.4f}")
    print(f"Peak GPU memory: {peak_memory_gb:.2f} GB")
    print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    print(f"Saved model: {final_model_dir}")
    print(f"Saved results: {RESULTS_DIR}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
