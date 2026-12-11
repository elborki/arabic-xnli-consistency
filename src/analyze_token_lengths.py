from pathlib import Path
import json
import numpy as np

from datasets import load_from_disk
from transformers import AutoTokenizer

MODEL_NAME = "FacebookAI/xlm-roberta-base"
DATA_PATH = "data/processed/xnli_ar_clean"
RESULTS_PATH = Path("results/token_length_analysis.json")
SAMPLE_SIZE = 20000

print("Loading cleaned dataset...")
dataset = load_from_disk(DATA_PATH)
train = dataset["train"]

print("Loading XLM-R tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

sample_size = min(SAMPLE_SIZE, len(train))
sample = train.shuffle(seed=42).select(range(sample_size))

print(f"Tokenizing a random sample of {sample_size:,} training examples...")
encoded = tokenizer(
    list(sample["premise"]),
    list(sample["hypothesis"]),
    truncation=False,
    padding=False,
)

lengths = np.array([len(ids) for ids in encoded["input_ids"]])

analysis = {
    "model_tokenizer": MODEL_NAME,
    "sample_size": int(sample_size),
    "minimum_tokens": int(np.min(lengths)),
    "p50_tokens": int(np.percentile(lengths, 50)),
    "p90_tokens": int(np.percentile(lengths, 90)),
    "p95_tokens": int(np.percentile(lengths, 95)),
    "p99_tokens": int(np.percentile(lengths, 99)),
    "maximum_tokens": int(np.max(lengths)),
    "coverage_at_64": round(float(np.mean(lengths <= 64) * 100), 2),
    "coverage_at_128": round(float(np.mean(lengths <= 128) * 100), 2),
    "coverage_at_256": round(float(np.mean(lengths <= 256) * 100), 2),
}

print("\n=== Token length analysis ===")
for key, value in analysis.items():
    print(f"{key}: {value}")

with open(RESULTS_PATH, "w", encoding="utf-8") as file:
    json.dump(analysis, file, ensure_ascii=False, indent=2)

print(f"\nSaved: {RESULTS_PATH}")