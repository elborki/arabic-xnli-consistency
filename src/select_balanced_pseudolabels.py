import json
from pathlib import Path

import numpy as np
from datasets import DatasetDict, load_from_disk


INPUT_PATH = Path("data/processed/xnli_ar_pseudo_scored")
OUTPUT_PATH = Path("data/processed/xnli_ar_pseudo_balanced_t090")
SUMMARY_PATH = Path("results/pseudolabel_balanced_t090_summary.json")

LABEL_NAMES = ["entailment", "neutral", "contradiction"]
CONFIDENCE_THRESHOLD = 0.90
SEED = 42


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Scored pseudo-label dataset not found: {INPUT_PATH}"
        )
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_PATH}. Keep it, or rename it before rerunning."
        )

    print("=== Class-balanced pseudo-label selection ===")
    print(f"Input: {INPUT_PATH}")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD:.2f}")
    print("Arabic gold labels are absent from this dataset.")

    loaded = load_from_disk(str(INPUT_PATH))
    if isinstance(loaded, DatasetDict):
        if "train" not in loaded:
            raise KeyError("The input DatasetDict has no train split.")
        scored = loaded["train"]
    else:
        scored = loaded

    forbidden_columns = {"label", "gold_label", "gold_id"}
    leaked_columns = sorted(forbidden_columns.intersection(scored.column_names))
    if leaked_columns:
        raise RuntimeError(f"Gold-label columns were found: {leaked_columns}")

    required_columns = {
        "premise",
        "hypothesis",
        "pseudo_label",
        "confidence",
        "margin",
        "entropy",
    }
    missing_columns = sorted(required_columns.difference(scored.column_names))
    if missing_columns:
        raise RuntimeError(f"Required columns are missing: {missing_columns}")

    labels = np.asarray(scored["pseudo_label"], dtype=np.int64)
    confidences = np.asarray(scored["confidence"], dtype=np.float64)
    eligible = confidences >= CONFIDENCE_THRESHOLD

    eligible_indices_by_class = {}
    eligible_counts = {}
    for label_id, label_name in enumerate(LABEL_NAMES):
        indices = np.flatnonzero(eligible & (labels == label_id))
        # Highest-confidence items first; stable ordering makes selection reproducible.
        order = np.argsort(-confidences[indices], kind="stable")
        ranked_indices = indices[order]
        eligible_indices_by_class[label_id] = ranked_indices
        eligible_counts[label_name] = int(len(ranked_indices))

    samples_per_class = min(eligible_counts.values())
    if samples_per_class == 0:
        raise RuntimeError("At least one class has no examples at this threshold.")

    selected_indices = []
    for label_id in range(len(LABEL_NAMES)):
        selected_indices.extend(
            eligible_indices_by_class[label_id][:samples_per_class].tolist()
        )

    selected = scored.select(selected_indices)
    selected = selected.add_column(
        "labels", [int(value) for value in selected["pseudo_label"]]
    )
    selected = selected.shuffle(seed=SEED)

    selected_labels = np.asarray(selected["labels"], dtype=np.int64)
    selected_confidences = np.asarray(selected["confidence"], dtype=np.float64)
    selected_margins = np.asarray(selected["margin"], dtype=np.float64)

    final_counts = {
        label_name: int((selected_labels == label_id).sum())
        for label_id, label_name in enumerate(LABEL_NAMES)
    }
    if len(set(final_counts.values())) != 1:
        raise RuntimeError(f"Final dataset is not balanced: {final_counts}")

    selected.save_to_disk(str(OUTPUT_PATH))

    class_statistics = {}
    for label_id, label_name in enumerate(LABEL_NAMES):
        class_mask = selected_labels == label_id
        class_statistics[label_name] = {
            "samples": int(class_mask.sum()),
            "mean_confidence": float(selected_confidences[class_mask].mean()),
            "minimum_confidence": float(selected_confidences[class_mask].min()),
            "mean_margin": float(selected_margins[class_mask].mean()),
        }

    summary = {
        "method": "calibrated confidence threshold plus equal top-k per predicted class",
        "input_dataset": str(INPUT_PATH),
        "output_dataset": str(OUTPUT_PATH),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "seed": SEED,
        "arabic_gold_labels_used": False,
        "input_samples": int(len(scored)),
        "eligible_samples_before_balancing": int(eligible.sum()),
        "eligible_counts_before_balancing": eligible_counts,
        "samples_per_class": int(samples_per_class),
        "selected_samples": int(len(selected)),
        "selected_percent_of_full_pool": float(100.0 * len(selected) / len(scored)),
        "final_class_counts": final_counts,
        "mean_confidence": float(selected_confidences.mean()),
        "minimum_confidence": float(selected_confidences.min()),
        "mean_margin": float(selected_margins.mean()),
        "class_statistics": class_statistics,
    }
    save_json(summary, SUMMARY_PATH)

    print("\n=== Balanced selection result ===")
    print(f"Eligible before balancing: {int(eligible.sum())}")
    print(f"Eligible class counts: {eligible_counts}")
    print(f"Selected per class: {samples_per_class}")
    print(f"Total selected: {len(selected)}")
    print(f"Final class counts: {final_counts}")
    print(f"Mean calibrated confidence: {selected_confidences.mean():.4f}")
    print(f"Minimum calibrated confidence: {selected_confidences.min():.4f}")
    print(f"Mean probability margin: {selected_margins.mean():.4f}")
    print(f"Saved dataset: {OUTPUT_PATH}")
    print(f"Saved summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
