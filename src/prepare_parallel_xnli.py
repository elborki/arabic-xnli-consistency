import json
from pathlib import Path

import numpy as np
from datasets import DatasetDict, load_dataset, load_from_disk


DATASET_NAME = "facebook/xnli"
DATASET_CONFIG = "all_languages"
OUTPUT_PATH = Path("data/processed/xnli_en_ar_parallel")
SUMMARY_PATH = Path("results/xnli_en_ar_parallel_summary.json")
EXPECTED_RAW_TRAIN_SIZE = 392_702
EXPECTED_EMPTY_ARABIC_ROWS = 2_000
LABEL_NAMES = ["entailment", "neutral", "contradiction"]


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def get_translation(value, language_code):
    """Handles both common representations of a Datasets Translation value."""
    if not isinstance(value, dict):
        raise TypeError(f"Expected a translation dictionary, got {type(value)}")

    # Fixed-language Translation features can decode directly as {"en": text, ...}.
    if language_code in value:
        return value[language_code]

    # Variable-language Translation features decode as parallel language/text lists.
    languages = value.get("language")
    translations = value.get("translation")
    if languages is None or translations is None:
        raise KeyError(
            "Translation value has neither language-code keys nor "
            "language/translation lists."
        )
    if len(languages) != len(translations):
        raise RuntimeError("Translation language and text lists have different sizes.")
    try:
        position = list(languages).index(language_code)
    except ValueError as error:
        raise KeyError(f"Language {language_code!r} is absent.") from error
    return translations[position]


def clean_text(value):
    if value is None:
        return ""
    return str(value).strip()


def class_counts(labels):
    values = np.asarray(labels, dtype=np.int64)
    return {
        label_name: int(np.sum(values == label_id))
        for label_id, label_name in enumerate(LABEL_NAMES)
    }


def validate_prepared(dataset):
    required_columns = {
        "source_index",
        "english_premise",
        "english_hypothesis",
        "arabic_premise",
        "arabic_hypothesis",
        "source_label",
    }
    missing = sorted(required_columns.difference(dataset.column_names))
    if missing:
        raise RuntimeError(f"Prepared parallel-data columns missing: {missing}")

    forbidden_columns = {"label", "arabic_label", "target_label"}
    leaked = sorted(forbidden_columns.intersection(dataset.column_names))
    if leaked:
        raise RuntimeError(f"Forbidden target-label columns found: {leaked}")

    labels = np.asarray(dataset["source_label"], dtype=np.int64)
    unexpected_labels = sorted(set(labels.tolist()).difference({0, 1, 2}))
    if unexpected_labels:
        raise RuntimeError(f"Unexpected source labels: {unexpected_labels}")

    for column in [
        "english_premise",
        "english_hypothesis",
        "arabic_premise",
        "arabic_hypothesis",
    ]:
        empty_count = sum(not clean_text(value) for value in dataset[column])
        if empty_count:
            raise RuntimeError(f"Prepared column {column} has {empty_count} empty rows.")


def main():
    print("=== Preparing index-safe English-Arabic XNLI parallel data ===")
    print(f"Dataset: {DATASET_NAME}, configuration: {DATASET_CONFIG}")
    print("The shared label is retained only as source_label for English supervision.")
    print("No separate Arabic-configuration label is loaded or compared.")

    if OUTPUT_PATH.exists():
        print(f"Reusing existing prepared data: {OUTPUT_PATH}")
        prepared = load_from_disk(str(OUTPUT_PATH))
        if isinstance(prepared, DatasetDict):
            if "train" not in prepared:
                raise KeyError("Existing prepared DatasetDict has no train split.")
            prepared = prepared["train"]
        validate_prepared(prepared)
        print(f"Validated examples: {len(prepared)}")
        print(f"Source-label distribution: {class_counts(prepared['source_label'])}")
        return

    print("Loading the official all-languages training split...")
    raw = load_dataset(DATASET_NAME, DATASET_CONFIG, split="train")
    if len(raw) != EXPECTED_RAW_TRAIN_SIZE:
        print(
            "Warning: raw train size differs from the recorded XNLI version: "
            f"{len(raw)} vs {EXPECTED_RAW_TRAIN_SIZE}."
        )

    required_raw_columns = {"premise", "hypothesis", "label"}
    missing_raw = sorted(required_raw_columns.difference(raw.column_names))
    if missing_raw:
        raise RuntimeError(f"Raw all-languages columns missing: {missing_raw}")

    def extract_parallel_batch(batch, indices):
        english_premises = []
        english_hypotheses = []
        arabic_premises = []
        arabic_hypotheses = []
        for premise, hypothesis in zip(batch["premise"], batch["hypothesis"]):
            english_premises.append(clean_text(get_translation(premise, "en")))
            english_hypotheses.append(clean_text(get_translation(hypothesis, "en")))
            arabic_premises.append(clean_text(get_translation(premise, "ar")))
            arabic_hypotheses.append(clean_text(get_translation(hypothesis, "ar")))
        return {
            "source_index": [int(index) for index in indices],
            "english_premise": english_premises,
            "english_hypothesis": english_hypotheses,
            "arabic_premise": arabic_premises,
            "arabic_hypothesis": arabic_hypotheses,
            "source_label": [int(value) for value in batch["label"]],
        }

    print("Extracting English and Arabic from each shared multilingual record...")
    paired = raw.map(
        extract_parallel_batch,
        batched=True,
        with_indices=True,
        remove_columns=raw.column_names,
        desc="Extracting aligned en-ar pairs",
    )

    def has_complete_pair(example):
        return all(
            clean_text(example[column])
            for column in [
                "english_premise",
                "english_hypothesis",
                "arabic_premise",
                "arabic_hypothesis",
            ]
        )

    print("Removing a row from both languages when either side is empty...")
    prepared = paired.filter(has_complete_pair, desc="Filtering incomplete pairs")
    removed_rows = len(paired) - len(prepared)
    validate_prepared(prepared)

    if removed_rows != EXPECTED_EMPTY_ARABIC_ROWS:
        print(
            "Warning: removed-row count differs from the earlier Arabic audit: "
            f"{removed_rows} vs {EXPECTED_EMPTY_ARABIC_ROWS}."
        )

    prepared.save_to_disk(str(OUTPUT_PATH))
    summary = {
        "dataset": DATASET_NAME,
        "configuration": DATASET_CONFIG,
        "alignment_method": (
            "English and Arabic extracted from the same all_languages record"
        ),
        "label_policy": (
            "single shared source label retained as source_label for English CE; "
            "no separate Arabic-configuration labels loaded or compared"
        ),
        "raw_train_examples": len(raw),
        "removed_incomplete_parallel_examples": removed_rows,
        "prepared_parallel_examples": len(prepared),
        "source_label_distribution": class_counts(prepared["source_label"]),
        "output_path": str(OUTPUT_PATH),
    }
    save_json(summary, SUMMARY_PATH)

    print("\n=== Parallel-data preparation result ===")
    print(f"Raw examples: {len(raw)}")
    print(f"Removed incomplete pairs: {removed_rows}")
    print(f"Prepared aligned pairs: {len(prepared)}")
    print(f"Source-label distribution: {summary['source_label_distribution']}")
    print(f"Saved dataset: {OUTPUT_PATH}")
    print(f"Saved summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
