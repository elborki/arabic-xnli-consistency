"""Human audit: does machine translation preserve the NLI label? (Arabic)

Step 1 (export):  & $py .\\src\\label_audit.py export
  Writes results/label_audit/label_audit_sheet.csv (open in Excel) with 300 Arabic
  premise/hypothesis pairs in random order and no labels shown:
    * 240 machine-translated training pairs from the matched 105,696 subset,
      80 each from the lowest 10%, the 10-50% band, and the top 50% of LaBSE
      similarity (results/translation_quality/labse_pair_scores.csv);
    * 60 pairs from the human-translated Arabic XNLI test set, as a check on the
      annotator (their gold labels are known).
  The answer key (labels, English source, similarity) goes to a separate file
  that the annotator should not open: label_audit_key.csv.

  The annotator fills two columns for every row:
    label: E (entailment), N (neutral), C (contradiction)
    translation_problem: yes / no  (meaning lost, negation dropped, wrong word...)

Step 2 (score):   & $py .\\src\\label_audit.py score
  Reads the filled sheet and reports, per LaBSE band, how often the Arabic pair
  still carries the English source label, plus annotator agreement on the
  human-translated control items.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
OUT = PROJECT_ROOT / "results/label_audit"
SHEET = OUT / "label_audit_sheet.csv"
KEY = OUT / "label_audit_key.csv"
LABELS = ["E", "N", "C"]
SEED = 2026


def export() -> None:
    sys.path.insert(0, str(SCRIPT_DIR))
    import train_parallel_consistency as consistency
    from datasets import load_from_disk

    if SHEET.exists():
        raise FileExistsError(f"{SHEET} already exists; it may contain your annotations. Not overwriting.")
    parallel = consistency.select_balanced_parallel_pairs(
        load_from_disk(str(PROJECT_ROOT / "data/processed/xnli_en_ar_parallel")))
    scores = {}
    with (PROJECT_ROOT / "results/translation_quality/labse_pair_scores.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            scores[int(row["source_index"])] = float(row["similarity"])
    index = np.asarray(parallel["source_index"])
    similarity = np.asarray([scores[int(i)] for i in index])
    low, mid = np.percentile(similarity, [10, 50])
    bands = {"low_0_10": np.flatnonzero(similarity <= low),
             "mid_10_50": np.flatnonzero((similarity > low) & (similarity <= mid)),
             "high_50_100": np.flatnonzero(similarity > mid)}
    rng = np.random.default_rng(SEED)
    items = []
    for band, rows in bands.items():
        for row in rng.choice(rows, size=80, replace=False):
            record = parallel[int(row)]
            items.append({"source": "mt_train", "band": band, "source_index": int(record["source_index"]),
                          "gold_label": LABELS[int(record["source_label"])], "similarity": f"{similarity[row]:.4f}",
                          "arabic_premise": record["arabic_premise"], "arabic_hypothesis": record["arabic_hypothesis"],
                          "english_premise": record["english_premise"], "english_hypothesis": record["english_hypothesis"]})
    test = load_from_disk(str(PROJECT_ROOT / "data/processed/xnli_zero_shot"))["test"]
    for row in rng.choice(len(test), size=60, replace=False):
        record = test[int(row)]
        items.append({"source": "human_test", "band": "human_translated", "source_index": int(row),
                      "gold_label": LABELS[int(record["label"])], "similarity": "",
                      "arabic_premise": record["premise"], "arabic_hypothesis": record["hypothesis"],
                      "english_premise": "", "english_hypothesis": ""})
    order = rng.permutation(len(items))
    OUT.mkdir(parents=True, exist_ok=True)
    with SHEET.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item_id", "arabic_premise", "arabic_hypothesis", "label", "translation_problem", "notes"])
        for item_id, position in enumerate(order, start=1):
            item = items[position]
            writer.writerow([item_id, item["arabic_premise"], item["arabic_hypothesis"], "", "", ""])
    with KEY.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item_id", "source", "band", "source_index", "gold_label", "similarity",
                         "english_premise", "english_hypothesis"])
        for item_id, position in enumerate(order, start=1):
            item = items[position]
            writer.writerow([item_id, item["source"], item["band"], item["source_index"], item["gold_label"],
                             item["similarity"], item["english_premise"], item["english_hypothesis"]])
    (OUT / "thresholds.json").write_text(json.dumps({"p10": float(low), "p50": float(mid), "seed": SEED}, indent=2))
    print(f"Wrote {len(items)} items to {SHEET.relative_to(PROJECT_ROOT)} (answer key: {KEY.name}; do not open it while annotating).")


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = 1.96
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def score() -> None:
    with SHEET.open(encoding="utf-8-sig") as handle:
        sheet = {int(r["item_id"]): r for r in csv.DictReader(handle)}
    with KEY.open(encoding="utf-8-sig") as handle:
        key = {int(r["item_id"]): r for r in csv.DictReader(handle)}
    missing = [i for i, r in sheet.items() if r["label"].strip().upper()[:1] not in LABELS]
    if missing:
        print(f"Warning: {len(missing)} rows without a valid label (E/N/C), e.g. items {missing[:10]}")
    groups: dict[str, list[tuple[bool, bool]]] = {}
    for item_id, row in sheet.items():
        label = row["label"].strip().upper()[:1]
        if label not in LABELS:
            continue
        problem = row["translation_problem"].strip().lower().startswith(("y", "ن"))
        groups.setdefault(key[item_id]["band"], []).append((label == key[item_id]["gold_label"], problem))
    lines = ["# Label-preservation audit (Arabic)", "",
             "| Group | n | Agrees with English source / gold label | 95% CI | Flagged translation problem |",
             "|---|---:|---:|---:|---:|"]
    summary = {}
    for band in ("low_0_10", "mid_10_50", "high_50_100", "human_translated"):
        values = groups.get(band, [])
        n = len(values)
        agree = sum(a for a, _ in values)
        flagged = sum(p for _, p in values)
        lo, hi = wilson(agree, n)
        summary[band] = {"n": n, "agree": agree, "rate": agree / n if n else None, "ci": [lo, hi], "flagged": flagged}
        if n:
            lines.append(f"| {band} | {n} | {100 * agree / n:.1f}% | [{100 * lo:.1f}, {100 * hi:.1f}] | {100 * flagged / n:.1f}% |")
    lines += ["", "human_translated rows measure annotator agreement with the official XNLI labels; "
              "the mt_train bands measure how often machine translation keeps the source label."]
    (OUT / "audit_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["export", "score"])
    args = parser.parse_args()
    export() if args.step == "export" else score()
