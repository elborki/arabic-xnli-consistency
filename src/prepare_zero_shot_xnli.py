from collections import Counter
from pathlib import Path

from datasets import DatasetDict, load_dataset

OUTPUT_PATH = Path("data/processed/xnli_zero_shot")


def is_valid(example):
    premise = example["premise"]
    hypothesis = example["hypothesis"]
    label = example["label"]

    return (
        isinstance(premise, str)
        and isinstance(hypothesis, str)
        and premise.strip() != ""
        and hypothesis.strip() != ""
        and label in [0, 1, 2]
    )


print("Loading English XNLI...")
english = load_dataset("facebook/xnli", "en")

print("Loading Arabic XNLI...")
arabic = load_dataset("facebook/xnli", "ar")

print("\nPreparing strict zero-shot splits...")

train_before = len(english["train"])
validation_before = len(english["validation"])
test_before = len(arabic["test"])

train = english["train"].filter(is_valid)
validation = english["validation"].filter(is_valid)
test = arabic["test"].filter(is_valid)

zero_shot_dataset = DatasetDict({
    "train": train,
    "validation": validation,
    "test": test,
})

label_names = train.features["label"].names

print("\n=== Zero-shot protocol ===")
print("Train language: English")
print("Validation language: English")
print("Test language: Arabic")

for split_name, split in zero_shot_dataset.items():
    counts = Counter(split["label"])

    readable_counts = {
        label_names[label_id]: counts[label_id]
        for label_id in range(len(label_names))
    }

    print(f"\n{split_name.upper()}")
    print("Samples:", len(split))
    print("Label distribution:", readable_counts)

print("\n=== Removed invalid examples ===")
print("English train removed:", train_before - len(train))
print("English validation removed:", validation_before - len(validation))
print("Arabic test removed:", test_before - len(test))

print("\nSaving zero-shot dataset...")
zero_shot_dataset.save_to_disk(str(OUTPUT_PATH))

print("\nSaved successfully to:")
print(OUTPUT_PATH)