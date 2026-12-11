from collections import Counter
from pathlib import Path
import csv
import json

from datasets import load_dataset

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

dataset = load_dataset("facebook/xnli", "ar")
label_names = dataset["train"].features["label"].names

summary = {}

for split_name, split in dataset.items():
    labels = Counter(split["label"])
    premises = split["premise"]
    hypotheses = split["hypothesis"]

    premise_words = [len(text.split()) for text in premises]
    hypothesis_words = [len(text.split()) for text in hypotheses]

    split_summary = {
        "samples": len(split),
        "missing_premises": sum(not text.strip() for text in premises),
        "missing_hypotheses": sum(not text.strip() for text in hypotheses),
        "label_counts": {
            label_names[label_id]: labels[label_id]
            for label_id in range(len(label_names))
        },
        "average_premise_words": round(sum(premise_words) / len(premise_words), 2),
        "average_hypothesis_words": round(sum(hypothesis_words) / len(hypothesis_words), 2),
        "max_premise_words": max(premise_words),
        "max_hypothesis_words": max(hypothesis_words),
    }

    summary[split_name] = split_summary

    print(f"\n=== {split_name.upper()} ===")
    print("Samples:", split_summary["samples"])
    print("Missing premises:", split_summary["missing_premises"])
    print("Missing hypotheses:", split_summary["missing_hypotheses"])
    print("Label distribution:", split_summary["label_counts"])
    print("Average premise words:", split_summary["average_premise_words"])
    print("Average hypothesis words:", split_summary["average_hypothesis_words"])
    print("Maximum premise words:", split_summary["max_premise_words"])
    print("Maximum hypothesis words:", split_summary["max_hypothesis_words"])

with open(RESULTS_DIR / "xnli_eda_summary.json", "w", encoding="utf-8") as file:
    json.dump(summary, file, ensure_ascii=False, indent=2)

with open(RESULTS_DIR / "xnli_label_distribution.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["split", "label", "count"])

    for split_name, split_summary in summary.items():
        for label, count in split_summary["label_counts"].items():
            writer.writerow([split_name, label, count])

print("\nFiles created:")
print("- results/xnli_eda_summary.json")
print("- results/xnli_label_distribution.csv")