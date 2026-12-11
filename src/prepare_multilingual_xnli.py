"""Prepare English-X parallel training data and zero-shot test sets for more XNLI languages.

Mirrors prepare_parallel_xnli.py (Arabic) exactly, so every language uses the
same source records:
  * English and language X are read from the same facebook/xnli "all_languages"
    record (official machine-translated training data), so alignment is by index.
  * A record is kept only if English, Arabic, AND language X are all non-empty.
    This keeps the record set identical to the Arabic study whenever X has no
    extra gaps, so the balanced 105,696-record subset (DATA_SELECTION_SEED = 42)
    is the same source pairs in every language and the English-only control and
    zero-shot baseline are shared across languages.
  * Only the English source label is kept (source_label). No target-language
    labels are loaded.

For compatibility with the unchanged training code, the target-language text is
stored in the columns named arabic_premise / arabic_hypothesis; the language is
recorded in the summary file. Outputs:
    data/processed/xnli_en_<x>_parallel          (training pairs)
    data/processed/xnli_zero_shot_<x>            (validation = English dev, test = X test)
    results/multilingual/<x>/data_summary.json

Usage (PowerShell, from the project root):
    & $py .\\src\\prepare_multilingual_xnli.py --languages sw,hi,zh,de
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
XNLI_LANGUAGES = ("fr", "es", "de", "el", "bg", "ru", "tr", "vi", "th", "zh", "hi", "sw", "ur")
LABEL_NAMES = ["entailment", "neutral", "contradiction"]
ARABIC_PARALLEL = PROJECT_ROOT / "data/processed/xnli_en_ar_parallel"


def clean_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def get_translation(value: Any, language_code: str) -> str:
    """Same logic as prepare_parallel_xnli.get_translation."""
    if not isinstance(value, dict):
        raise TypeError(f"Expected a translation dictionary, got {type(value)}")
    if language_code in value:
        return value[language_code]
    languages, translations = value.get("language"), value.get("translation")
    if languages is None or translations is None:
        raise KeyError("Translation value has neither language keys nor language/translation lists.")
    position = list(languages).index(language_code)
    return translations[position]


def integer_sequence_sha256(values: list[int]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(int(value).to_bytes(8, byteorder="little", signed=True))
    return digest.hexdigest()


def class_counts(labels: list[int]) -> dict[str, int]:
    array = np.asarray(labels, dtype=np.int64)
    return {name: int(np.sum(array == index)) for index, name in enumerate(LABEL_NAMES)}


def build_parallel(raw: Any, languages: list[str]) -> dict[str, Any]:
    """One pass over the multilingual records; returns one Dataset per language."""

    def extract(batch: dict[str, list[Any]], indices: list[int]) -> dict[str, list[Any]]:
        output: dict[str, list[Any]] = {"source_index": [int(i) for i in indices],
                                        "source_label": [int(v) for v in batch["label"]]}
        for code in ["en", "ar", *languages]:
            output[f"{code}_premise"] = [clean_text(get_translation(p, code)) for p in batch["premise"]]
            output[f"{code}_hypothesis"] = [clean_text(get_translation(h, code)) for h in batch["hypothesis"]]
        return output

    extracted = raw.map(extract, batched=True, with_indices=True, remove_columns=raw.column_names,
                        desc="Extracting aligned multilingual records")
    results = {}
    for code in languages:
        needed = ["en_premise", "en_hypothesis", "ar_premise", "ar_hypothesis",
                  f"{code}_premise", f"{code}_hypothesis"]
        complete = extracted.filter(lambda example: all(example[column] for column in needed),
                                    desc=f"Filtering complete en/ar/{code} records")
        parallel = complete.select_columns(["source_index", "en_premise", "en_hypothesis",
                                            f"{code}_premise", f"{code}_hypothesis", "source_label"])
        parallel = parallel.rename_columns({
            "en_premise": "english_premise", "en_hypothesis": "english_hypothesis",
            f"{code}_premise": "arabic_premise", f"{code}_hypothesis": "arabic_hypothesis",
        })
        results[code] = {"dataset": parallel, "removed": len(extracted) - len(complete)}
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare more XNLI languages for the matched study.")
    parser.add_argument("--languages", default="sw,hi,zh,de")
    args = parser.parse_args()
    languages = [code.strip().lower() for code in args.languages.split(",") if code.strip()]
    unknown = [code for code in languages if code not in XNLI_LANGUAGES]
    if unknown:
        raise ValueError(f"Not XNLI languages (or Arabic/English): {unknown}")

    from datasets import DatasetDict, load_dataset, load_from_disk

    arabic = load_from_disk(str(ARABIC_PARALLEL))
    arabic_indices = [int(value) for value in arabic["source_index"]]
    pending = [code for code in languages
               if not (PROJECT_ROOT / f"data/processed/xnli_en_{code}_parallel").exists()
               or not (PROJECT_ROOT / f"data/processed/xnli_zero_shot_{code}").exists()]
    if not pending:
        print("All requested languages are already prepared.")
    else:
        print("Loading facebook/xnli all_languages train split (cached after the first time)...")
        raw = load_dataset("facebook/xnli", "all_languages", split="train")
        built = build_parallel(raw, pending)
        english_validation = load_from_disk(str(PROJECT_ROOT / "data/processed/xnli_zero_shot"))["validation"]
        for code in pending:
            parallel = built[code]["dataset"]
            indices = [int(value) for value in parallel["source_index"]]
            same_records = indices == arabic_indices
            parallel.save_to_disk(str(PROJECT_ROOT / f"data/processed/xnli_en_{code}_parallel"))

            test = load_dataset("facebook/xnli", code, split="test")
            test = test.filter(lambda e: clean_text(e["premise"]) and clean_text(e["hypothesis"]) and e["label"] in (0, 1, 2))
            if len(test) != 5_010:
                raise RuntimeError(f"{code} test has {len(test)} rows; expected 5,010.")
            DatasetDict({"validation": english_validation, "test": test}).save_to_disk(
                str(PROJECT_ROOT / f"data/processed/xnli_zero_shot_{code}"))

            summary = {
                "target_language": code,
                "source": "facebook/xnli all_languages train (official MT) + facebook/xnli test",
                "column_note": "target-language text is stored in the arabic_* columns for code compatibility",
                "records_kept": len(parallel),
                "records_removed_incomplete": built[code]["removed"],
                "same_records_as_arabic_study": same_records,
                "source_indices_sha256": integer_sequence_sha256(indices),
                "source_label_distribution": class_counts(parallel["source_label"]),
                "test_rows": len(test),
                "test_label_distribution": class_counts(test["label"]),
            }
            out = PROJECT_ROOT / f"results/multilingual/{code}/data_summary.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[{code}] kept {len(parallel):,} records; same records as Arabic study: {same_records}; "
                  f"test {len(test):,}")
            if not same_records:
                print(f"  WARNING: {code} has extra empty translations; its balanced subset will differ "
                      "from the Arabic one (the run manifests record the exact subset).")
    for code in languages:
        sample = load_from_disk(str(PROJECT_ROOT / f"data/processed/xnli_en_{code}_parallel"))
        row = sample[0]
        print(f"[{code}] example: EN: {row['english_hypothesis'][:60]!r} | {code.upper()}: {row['arabic_hypothesis'][:60]!r}")


if __name__ == "__main__":
    main()
