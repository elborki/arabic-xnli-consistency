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
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    XLMRobertaForSequenceClassification,
    set_seed,
)
from transformers.modeling_outputs import SequenceClassifierOutput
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

OUTPUT_DIR = Path("models/xlmr_pseudo_adaptation_rdrop_t090")
RESULTS_DIR = Path("results/xlmr_pseudo_adaptation_rdrop_t090")

LABEL_NAMES = ["entailment", "neutral", "contradiction"]
SEED = 42
MAX_LENGTH = 128
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 4
NUM_EPOCHS = 1
LEARNING_RATE = 5e-6
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.06
EVAL_SAVE_STEPS = 1000
R_DROP_ALPHA = 0.5


class RDropXLMRobertaForSequenceClassification(XLMRobertaForSequenceClassification):
    """XLM-R classification with two dropout passes and symmetric KL loss."""

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        # During validation/inference use the ordinary single deterministic pass.
        if not self.training or labels is None:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                position_ids=position_ids,
                head_mask=head_mask,
                inputs_embeds=inputs_embeds,
                labels=labels,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

        use_return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )
        common_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "position_ids": position_ids,
            "head_mask": head_mask,
            "inputs_embeds": inputs_embeds,
            "labels": None,
            "output_attentions": output_attentions,
            "output_hidden_states": output_hidden_states,
            "return_dict": True,
        }

        first = super().forward(**common_inputs)
        second = super().forward(**common_inputs)
        logits_first = first.logits
        logits_second = second.logits

        labels_flat = labels.view(-1)
        ce_first = F.cross_entropy(
            logits_first.view(-1, self.config.num_labels), labels_flat
        )
        ce_second = F.cross_entropy(
            logits_second.view(-1, self.config.num_labels), labels_flat
        )
        ce_loss = 0.5 * (ce_first + ce_second)

        log_prob_first = F.log_softmax(logits_first, dim=-1)
        log_prob_second = F.log_softmax(logits_second, dim=-1)
        prob_first = log_prob_first.exp()
        prob_second = log_prob_second.exp()
        kl_second_to_first = F.kl_div(
            log_prob_first, prob_second, reduction="batchmean"
        )
        kl_first_to_second = F.kl_div(
            log_prob_second, prob_first, reduction="batchmean"
        )
        symmetric_kl = 0.5 * (kl_second_to_first + kl_first_to_second)
        loss = ce_loss + R_DROP_ALPHA * symmetric_kl
        averaged_logits = 0.5 * (logits_first + logits_second)

        if not use_return_dict:
            return (loss, averaged_logits)
        return SequenceClassifierOutput(
            loss=loss,
            logits=averaged_logits,
            hidden_states=first.hidden_states,
            attentions=first.attentions,
        )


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

    print("=== Ablation 2: calibrated balanced pseudo-label adaptation + R-Drop ===")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Starting model: {BASELINE_MODEL_PATH}")
    print(f"R-Drop alpha: {R_DROP_ALPHA}")
    print("Training data: same balanced Arabic pseudo-labels as Ablation 1")
    print("Model selection data: labeled English validation only")
    print("Final evaluation data: Arabic test, used once after selection")

    pseudo_train = load_from_disk(str(PSEUDO_DATA_PATH))
    zero_shot = load_from_disk(str(ZERO_SHOT_DATA_PATH))
    english_validation = zero_shot["validation"]
    arabic_test = zero_shot["test"]

    forbidden_columns = {"label", "gold_label", "gold_id"}
    leaked_columns = sorted(forbidden_columns.intersection(pseudo_train.column_names))
    if leaked_columns:
        raise RuntimeError(f"Gold-label columns found in pseudo data: {leaked_columns}")
    if "labels" not in pseudo_train.column_names:
        raise RuntimeError("Pseudo training data has no labels column.")

    print(
        {
            "pseudo_train": len(pseudo_train),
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

    print("Tokenizing pseudo-label train, English validation, and Arabic test...")
    tokenized_train = pseudo_train.map(
        tokenize_pseudo_batch,
        batched=True,
        remove_columns=pseudo_train.column_names,
        desc="Tokenizing R-Drop pseudo-label train",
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

    print("Loading the original zero-shot baseline into the R-Drop model...")
    model = RDropXLMRobertaForSequenceClassification.from_pretrained(
        str(BASELINE_MODEL_PATH)
    )
    model.config.use_cache = False

    effective_batch_size = TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
    optimizer_steps_per_epoch = math.ceil(len(tokenized_train) / effective_batch_size)
    total_optimizer_steps = math.ceil(optimizer_steps_per_epoch * NUM_EPOCHS)
    warmup_steps = round(total_optimizer_steps * WARMUP_FRACTION)

    experiment_config = {
        "experiment": "ablation_2_calibrated_balanced_pseudolabel_rdrop",
        "starting_model": str(BASELINE_MODEL_PATH),
        "pseudo_data": str(PSEUDO_DATA_PATH),
        "pseudo_confidence_threshold": 0.90,
        "pseudo_class_balancing": "equal top-k per predicted class",
        "loss": "mean of two pseudo-label CE losses plus symmetric KL",
        "rdrop_used": True,
        "rdrop_alpha": R_DROP_ALPHA,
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

    print("\n=== R-Drop adaptation plan ===")
    print(f"Effective batch size: {effective_batch_size}")
    print(f"Optimizer steps: {total_optimizer_steps}")
    print(f"Warmup steps: {warmup_steps}")
    print("Each training example performs two stochastic dropout forward passes.")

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

    print("\nStarting pseudo-label R-Drop adaptation...")
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)

    print("\nEvaluating the selected R-Drop model once on Arabic test...")
    test_output = trainer.predict(tokenized_test, metric_key_prefix="test")
    predictions = np.argmax(test_output.predictions, axis=-1)
    gold_labels = np.asarray(arabic_test["label"], dtype=np.int64)

    peak_memory_gb = torch.cuda.max_memory_allocated() / (1024**3)
    final_metrics = dict(test_output.metrics)
    final_metrics["peak_gpu_memory_gb"] = peak_memory_gb
    final_metrics["best_checkpoint"] = trainer.state.best_model_checkpoint
    final_metrics["best_english_validation_accuracy"] = trainer.state.best_metric

    baseline_accuracy = None
    baseline_macro_f1 = None
    ce_accuracy = None
    ce_macro_f1 = None
    if BASELINE_METRICS_PATH.exists():
        baseline_metrics = load_json(BASELINE_METRICS_PATH)
        baseline_accuracy = baseline_metrics.get("test_accuracy")
        baseline_macro_f1 = baseline_metrics.get("test_macro_f1")
    if CE_METRICS_PATH.exists():
        ce_metrics = load_json(CE_METRICS_PATH)
        ce_accuracy = ce_metrics.get("test_accuracy")
        ce_macro_f1 = ce_metrics.get("test_macro_f1")

    if baseline_accuracy is not None:
        final_metrics["accuracy_change_from_baseline"] = (
            final_metrics["test_accuracy"] - baseline_accuracy
        )
    if baseline_macro_f1 is not None:
        final_metrics["macro_f1_change_from_baseline"] = (
            final_metrics["test_macro_f1"] - baseline_macro_f1
        )
    if ce_accuracy is not None:
        final_metrics["accuracy_change_from_ce_adaptation"] = (
            final_metrics["test_accuracy"] - ce_accuracy
        )
    if ce_macro_f1 is not None:
        final_metrics["macro_f1_change_from_ce_adaptation"] = (
            final_metrics["test_macro_f1"] - ce_macro_f1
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

    print("\n=== Ablation 2 R-Drop final Arabic result ===")
    if baseline_accuracy is not None:
        print(f"Baseline accuracy: {baseline_accuracy:.4f}")
    if ce_accuracy is not None:
        print(f"CE adaptation accuracy: {ce_accuracy:.4f}")
    print(f"R-Drop accuracy: {final_metrics['test_accuracy']:.4f}")
    if "accuracy_change_from_baseline" in final_metrics:
        print(f"Accuracy change vs baseline: {final_metrics['accuracy_change_from_baseline']:+.4f}")
    if "accuracy_change_from_ce_adaptation" in final_metrics:
        print(f"Accuracy change vs CE: {final_metrics['accuracy_change_from_ce_adaptation']:+.4f}")
    if baseline_macro_f1 is not None:
        print(f"Baseline Macro-F1: {baseline_macro_f1:.4f}")
    if ce_macro_f1 is not None:
        print(f"CE adaptation Macro-F1: {ce_macro_f1:.4f}")
    print(f"R-Drop Macro-F1: {final_metrics['test_macro_f1']:.4f}")
    if "macro_f1_change_from_baseline" in final_metrics:
        print(f"Macro-F1 change vs baseline: {final_metrics['macro_f1_change_from_baseline']:+.4f}")
    if "macro_f1_change_from_ce_adaptation" in final_metrics:
        print(f"Macro-F1 change vs CE: {final_metrics['macro_f1_change_from_ce_adaptation']:+.4f}")
    print(f"R-Drop Weighted-F1: {final_metrics['test_weighted_f1']:.4f}")
    print(f"Best English validation accuracy: {trainer.state.best_metric:.4f}")
    print(f"Peak GPU memory: {peak_memory_gb:.2f} GB")
    print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    print(f"Saved model: {final_model_dir}")
    print(f"Saved results: {RESULTS_DIR}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
