from pathlib import Path
from datasets import load_dataset, DatasetDict

OUTPUT_DIR = Path("data/processed/xnli_ar_clean")

print("Loading Arabic XNLI...")
dataset = load_dataset("facebook/xnli", "ar")

train_before = len(dataset["train"])

clean_train = dataset["train"].filter(
    lambda example: (
        example["premise"].strip() != ""
        and example["hypothesis"].strip() != ""
    )
)

clean_dataset = DatasetDict({
    "train": clean_train,
    "validation": dataset["validation"],
    "test": dataset["test"],
})

print("\n=== Cleaning summary ===")
print("Training examples before cleaning:", train_before)
print("Removed empty training examples:", train_before - len(clean_train))
print("Training examples after cleaning:", len(clean_train))
print("Validation examples unchanged:", len(clean_dataset["validation"]))
print("Test examples unchanged:", len(clean_dataset["test"]))

print("\nSaving processed dataset...")
clean_dataset.save_to_disk(str(OUTPUT_DIR))

print("\nSaved successfully to:")
print(OUTPUT_DIR)