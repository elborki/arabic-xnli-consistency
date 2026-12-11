from pathlib import Path
import json
import random

import numpy as np
import torch
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

# ==========================================
# Reproducibility and configuration
# ==========================================

SEED = 42
MODEL_NAME = "FacebookAI/xlm-roberta-base"
DATA_PATH = "data/processed/xnli_ar_clean"
OUTPUT_DIR = Path("models/xlmr_capacity_test")
RESULTS_DIR = Path("results")

MAX_LENGTH = 128
TRAIN_SAMPLE_SIZE = 512
VALIDATION_SAMPLE_SIZE = 300
NUM_LABELS = 3

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

RESULTS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# GPU check
# ==========================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. Training requires the NVIDIA GPU.")

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)

# ==========================================
# Load data
# ==========================================

print("\nLoading cleaned XNLI dataset...")
dataset = load_from_disk(DATA_PATH)

train_dataset = (
    dataset["train"]
    .shuffle(seed=SEED)
    .select(range(TRAIN_SAMPLE_SIZE))
)

validation_dataset = (
    dataset["validation"]
    .shuffle(seed=SEED)
    .select(range(VALIDATION_SAMPLE_SIZE))
)

label_names = dataset["train"].features["label"].names
id2label = {index: label for index, label in enumerate(label_names)}
label2id = {label: index for index, label in id2label.items()}

print("Smoke-test training samples:", len(train_dataset))
print("Smoke-test validation samples:", len(validation_dataset))
print("Labels:", label_names)

# ==========================================
# Tokenization
# ==========================================

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize_batch(batch):
    return tokenizer(
        list(batch["premise"]),
        list(batch["hypothesis"]),
        truncation=True,
        max_length=MAX_LENGTH,
    )


print("Tokenizing datasets...")

train_dataset = train_dataset.map(
    tokenize_batch,
    batched=True,
    remove_columns=["premise", "hypothesis"],
)

validation_dataset = validation_dataset.map(
    tokenize_batch,
    batched=True,
    remove_columns=["premise", "hypothesis"],
)

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer,
    pad_to_multiple_of=8,
)

# ==========================================
# Model
# ==========================================

print("\nLoading XLM-R base model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=id2label,
    label2id=label2id,
)

model.gradient_checkpointing_enable()
model.config.use_cache = False

# ==========================================
# Evaluation metrics
# ==========================================


def compute_metrics(evaluation_prediction):
    logits, labels = evaluation_prediction
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "weighted_f1": f1_score(
            labels,
            predictions,
            average="weighted",
            zero_division=0,
        ),
    }


# ==========================================
# Smoke-test training settings
# ==========================================

training_arguments = TrainingArguments(
    output_dir=str(OUTPUT_DIR),

    max_steps=20,
    learning_rate=2e-5,
    warmup_steps=2,
    weight_decay=0.01,

    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=2,
    gradient_checkpointing=True,
    fp16=False,
    bf16=True,

    eval_strategy="steps",
    eval_steps=10,
    save_strategy="steps",
    save_steps=10,
    logging_steps=5,

    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    greater_is_better=True,
    save_total_limit=1,

    seed=SEED,
    data_seed=SEED,
    dataloader_num_workers=0,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_arguments,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# ==========================================
# Train and evaluate
# ==========================================

print("\nStarting 20-step smoke test...")
training_result = trainer.train()

print("\nEvaluating smoke-test model...")
metrics = trainer.evaluate()

trainer.save_model(str(OUTPUT_DIR / "final_model"))
tokenizer.save_pretrained(str(OUTPUT_DIR / "final_model"))

serializable_metrics = {
    key: float(value) if isinstance(value, (np.floating, np.integer)) else value
    for key, value in metrics.items()
}

with open(
    RESULTS_DIR / "xlmr_capacity_test_metrics.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(serializable_metrics, file, indent=2)

print("\n=== Smoke-test results ===")
for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nPeak GPU memory:")
print(
    round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    "GB",
)

print("\nSmoke test completed successfully.")
print("Metrics saved to: results/xlmr_capacity_test_metrics.json")