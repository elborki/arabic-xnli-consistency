"""Save a zero-shot baseline's predictions on the 105,696 matched training pairs.

For every selected pair (same subset as all matched arms) the baseline model is run
on the English side and on the target-language side. The output is the raw material
for the mechanism analysis: how confident and how correct the English "teacher" is
on each training pair, and how often the target-language prediction already agrees.

Output: results/teacher_predictions/<name>.npz with arrays
    source_index (int64), label (int64), en_probs (float32, N x 3), tgt_probs (float32, N x 3)
and <name>_summary.json (accuracy, mean entropy, agreement, hashes).
The script refuses to overwrite an existing output.

Usage (PowerShell, from the project root; a few minutes on the GPU):
    & $py .\\src\\dump_teacher_predictions.py --model models\\xlmr_zero_shot_baseline\\best_model --name xlmr_baseline
Options: --parallel-data (default data/processed/xnli_en_ar_parallel), --batch-size 64.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
OUT_DIR = PROJECT_ROOT / "results/teacher_predictions"
MAX_LENGTH = 128


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


@torch.no_grad()
def predict(model, tokenizer, premises: list[str], hypotheses: list[str], batch_size: int, device) -> np.ndarray:
    rows = []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for start in range(0, len(premises), batch_size):
        encoded = tokenizer(premises[start:start + batch_size], hypotheses[start:start + batch_size],
                            truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt").to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(**encoded).logits
        rows.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        if (start // batch_size) % 200 == 0:
            print(f"  {start + len(rows[-1]):,} / {len(premises):,}", flush=True)
    return np.concatenate(rows).astype(np.float32)


def entropy(probs: np.ndarray) -> np.ndarray:
    return -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--parallel-data", default="data/processed/xnli_en_ar_parallel")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    sys.path.insert(0, str(SCRIPT_DIR))
    import train_parallel_consistency as consistency
    from datasets import load_from_disk
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if os.environ.get("ARM_SMOKE_TEST", "0") == "1":  # synthetic CPU test only
        consistency.SAMPLES_PER_CLASS = int(os.environ.get("ARM_SMOKE_SAMPLES_PER_CLASS", "8"))

    out = OUT_DIR / f"{args.name}.npz"
    summary_path = OUT_DIR / f"{args.name}_summary.json"
    if out.exists() or summary_path.exists():
        print(f"[done] {out.relative_to(PROJECT_ROOT)} already exists; not overwriting.")
        return
    model_dir = resolve(args.model)
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"No model at {model_dir}")

    parallel = consistency.select_balanced_parallel_pairs(load_from_disk(str(resolve(args.parallel_data))))
    labels = np.asarray(parallel["source_label"], dtype=np.int64)
    index = np.asarray(parallel["source_index"], dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device).eval()
    print(f"Model: {model_dir} | device: {device} | pairs: {len(parallel):,}")
    print("English side...")
    en = predict(model, tokenizer, list(parallel["english_premise"]), list(parallel["english_hypothesis"]), args.batch_size, device)
    print("Target-language side...")
    tgt = predict(model, tokenizer, list(parallel["arabic_premise"]), list(parallel["arabic_hypothesis"]), args.batch_size, device)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + "_tmp.npz")
    np.savez_compressed(tmp, source_index=index, label=labels, en_probs=en, tgt_probs=tgt)
    tmp.replace(out)
    en_pred, tgt_pred = en.argmax(1), tgt.argmax(1)
    en_ent = entropy(en)
    summary = {
        "model": str(model_dir), "name": args.name, "pairs": int(len(labels)),
        "parallel_data": str(resolve(args.parallel_data)),
        "english_accuracy_on_training_pairs": float((en_pred == labels).mean()),
        "target_accuracy_on_training_pairs": float((tgt_pred == labels).mean()),
        "english_target_agreement": float((en_pred == tgt_pred).mean()),
        "english_mean_entropy_nats": float(en_ent.mean()),
        "english_mean_max_prob": float(en.max(1).mean()),
        "share_english_wrong": float((en_pred != labels).mean()),
        "share_english_low_confidence_max_lt_0.6": float((en.max(1) < 0.6).mean()),
        "npz_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
