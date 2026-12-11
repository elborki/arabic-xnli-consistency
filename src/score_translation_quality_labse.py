"""Score English-Arabic translation quality of the matched parallel subset with LaBSE.

The QBiC gate in ``train_parallel_arm.py`` (QBIC_GATE=scores) reads the
``similarity`` column written here. The subset is reconstructed with the same
function and seed as every matched arm (``select_balanced_parallel_pairs``,
DATA_SELECTION_SEED = 42), and its index fingerprint is recorded so the scores
can be tied to the arms.

For each record:
    similarity_premise    = cos(LaBSE(english_premise),    LaBSE(arabic_premise))
    similarity_hypothesis = cos(LaBSE(english_hypothesis), LaBSE(arabic_hypothesis))
    similarity            = min of the two (default; --combine mean is available)

The minimum is the default because a projected label is only trustworthy when
both the premise and the hypothesis were translated faithfully. No NLI labels
are used, and no Arabic gold labels exist in this data.

Outputs (results/translation_quality/):
    labse_pair_scores.csv        source_index, source_label, similarity, components
    labse_summary.json           model, subset fingerprint, percentiles, gate thresholds,
                                 aligned vs. random-pair control, per-label means
    lowest_similarity_pairs.csv  the 200 lowest-scoring records with text, for
                                 manual inspection in the error analysis

Usage (PowerShell, from the project root; the GPU should be free):
    & $py .\\src\\score_translation_quality_labse.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from datasets import load_from_disk
from transformers import AutoModel, AutoTokenizer

import train_parallel_consistency as consistency

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
DEFAULT_MODEL = "setu4993/LaBSE"
PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)
GATE_LOW_PERCENTILE = 5.0
GATE_HIGH_PERCENTILE = 25.0
LABEL_NAMES = ["entailment", "neutral", "contradiction"]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def integer_sequence_sha256(values: list[int]) -> str:
    """Same fingerprint as train_parallel_arm.py / the English-only control."""
    digest = hashlib.sha256()
    for value in values:
        digest.update(int(value).to_bytes(8, byteorder="little", signed=True))
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=os.environ.get("LABSE_MODEL", DEFAULT_MODEL),
                        help="Hugging Face id or local folder of LaBSE (default: %(default)s).")
    parser.add_argument("--combine", choices=("min", "mean"), default="min",
                        help="How premise and hypothesis scores form `similarity`.")
    parser.add_argument("--scope", choices=("selected", "all"), default="selected",
                        help="Score only the matched 105,696-record subset (default) or every record.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--output-dir", default="results/translation_quality")
    parser.add_argument("--random-pairs", type=int, default=5_000,
                        help="Misaligned pairs used as a sanity control (default: %(default)s).")
    parser.add_argument("--smoke-samples-per-class", type=int, default=None,
                        help="Synthetic CPU tests only: shrink the matched subset.")
    return parser.parse_args()


@torch.inference_mode()
def encode_unique(
    texts: list[str], tokenizer: Any, model: Any, device: torch.device,
    batch_size: int, max_length: int, label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Embed each distinct text once (length-sorted batches); return (embeddings, inverse map)."""
    unique, inverse = np.unique(np.asarray(texts, dtype=object), return_inverse=True)
    order = np.argsort([len(text) for text in unique], kind="stable")
    embeddings = np.zeros((len(unique), model.config.hidden_size), dtype=np.float32)
    started = time.time()
    for start in range(0, len(order), batch_size):
        batch_ids = order[start : start + batch_size]
        encoded = tokenizer(
            [str(unique[i]) for i in batch_ids],
            padding=True, truncation=True, max_length=max_length, return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pooled = model(**encoded).pooler_output
        else:
            pooled = model(**encoded).pooler_output
        embeddings[batch_ids] = F.normalize(pooled.float(), p=2, dim=-1).cpu().numpy()
        if (start // batch_size) % 200 == 0:
            print(f"  {label}: {min(start + batch_size, len(order)):,}/{len(order):,} unique texts "
                  f"({time.time() - started:.0f}s)", flush=True)
    return embeddings, inverse


def describe(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        **{f"p{p}": float(np.percentile(values, p)) for p in PERCENTILES},
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "labse_pair_scores.csv"

    parallel_path = PROJECT_ROOT / "data/processed/xnli_en_ar_parallel"
    parallel = load_from_disk(str(parallel_path))
    consistency.validate_parallel_schema(parallel)
    full_count = len(parallel)
    if args.smoke_samples_per_class:
        print("SMOKE TEST: matched subset shrunk; scores are not usable for real runs.")
        consistency.SAMPLES_PER_CLASS = args.smoke_samples_per_class
    if args.scope == "selected":
        parallel = consistency.select_balanced_parallel_pairs(parallel)
    source_indices = [int(value) for value in parallel["source_index"]]
    if len(set(source_indices)) != len(source_indices):
        raise RuntimeError("Duplicate source_index values in the scored records.")
    labels = np.asarray(parallel["source_label"], dtype=np.int64)
    print(f"Scoring {len(parallel):,} of {full_count:,} parallel records ({args.scope}).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU (slow)")
    print("Model:", args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model)
    model.to(device)
    model.eval()
    revision = getattr(model.config, "_commit_hash", None)

    started = time.time()
    columns = {
        "english_premise": list(parallel["english_premise"]),
        "arabic_premise": list(parallel["arabic_premise"]),
        "english_hypothesis": list(parallel["english_hypothesis"]),
        "arabic_hypothesis": list(parallel["arabic_hypothesis"]),
    }
    vectors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, texts in columns.items():
        vectors[name] = encode_unique(
            texts, tokenizer, model, device, args.batch_size, args.max_length, name
        )

    def row_vectors(name: str) -> np.ndarray:
        embeddings, inverse = vectors[name]
        return embeddings[inverse]

    en_p, ar_p = row_vectors("english_premise"), row_vectors("arabic_premise")
    en_h, ar_h = row_vectors("english_hypothesis"), row_vectors("arabic_hypothesis")
    sim_premise = np.einsum("ij,ij->i", en_p, ar_p)
    sim_hypothesis = np.einsum("ij,ij->i", en_h, ar_h)
    sim_mean = (sim_premise + sim_hypothesis) / 2.0
    sim_min = np.minimum(sim_premise, sim_hypothesis)
    similarity = sim_min if args.combine == "min" else sim_mean

    rng = np.random.default_rng(2026)
    count = min(args.random_pairs, len(parallel))
    first = rng.choice(len(parallel), size=count, replace=False)
    second = (first + rng.integers(1, len(parallel), size=count)) % len(parallel)
    random_premise = np.einsum("ij,ij->i", en_p[first], ar_p[second])
    random_hypothesis = np.einsum("ij,ij->i", en_h[first], ar_h[second])
    random_similarity = (
        np.minimum(random_premise, random_hypothesis)
        if args.combine == "min"
        else (random_premise + random_hypothesis) / 2.0
    )

    with scores_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_index", "source_label", "similarity",
                         "similarity_premise", "similarity_hypothesis", "similarity_mean"])
        for index, label, score, premise, hypothesis, mean in zip(
            source_indices, labels, similarity, sim_premise, sim_hypothesis, sim_mean
        ):
            writer.writerow([index, int(label), f"{score:.6f}", f"{premise:.6f}",
                             f"{hypothesis:.6f}", f"{mean:.6f}"])

    lowest = np.argsort(similarity, kind="stable")[:200]
    with (output_dir / "lowest_similarity_pairs.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rank", "source_index", "source_label", "similarity",
                         "similarity_premise", "similarity_hypothesis",
                         "english_premise", "arabic_premise", "english_hypothesis", "arabic_hypothesis"])
        for rank, row in enumerate(lowest, start=1):
            writer.writerow([
                rank, source_indices[row], LABEL_NAMES[int(labels[row])], f"{similarity[row]:.4f}",
                f"{sim_premise[row]:.4f}", f"{sim_hypothesis[row]:.4f}",
                columns["english_premise"][row], columns["arabic_premise"][row],
                columns["english_hypothesis"][row], columns["arabic_hypothesis"][row],
            ])

    # The gate in train_parallel_arm.py reads the 6-decimal values from the CSV;
    # preview it on exactly those values.
    stored = np.round(similarity.astype(np.float64), 6)
    low = float(np.percentile(stored, GATE_LOW_PERCENTILE))
    high = float(np.percentile(stored, GATE_HIGH_PERCENTILE))
    weights = np.clip((stored - low) / (high - low), 0.0, 1.0) if high > low else np.ones_like(stored)
    summary = {
        "model": args.model,
        "model_revision": revision,
        "pooling": "pooler_output, L2-normalized (LaBSE model card)",
        "combine": args.combine,
        "scope": args.scope,
        "smoke_test": bool(args.smoke_samples_per_class),
        "samples_per_class": consistency.SAMPLES_PER_CLASS if args.scope == "selected" else None,
        "records_scored": len(parallel),
        "selected_source_indices_sha256": integer_sequence_sha256(source_indices),
        "data_selection_seed": consistency.DATA_SELECTION_SEED,
        "scores_csv": str(scores_path.relative_to(PROJECT_ROOT)),
        "scores_csv_sha256": file_sha256(scores_path),
        "unique_texts": {name: int(len(vectors[name][0])) for name in vectors},
        "similarity": describe(similarity),
        "similarity_premise": describe(sim_premise),
        "similarity_hypothesis": describe(sim_hypothesis),
        "random_pair_control": {"pairs": int(count), **describe(random_similarity)},
        "aligned_above_random_p99": float(np.mean(similarity > np.percentile(random_similarity, 99))),
        "per_label_mean_similarity": {
            LABEL_NAMES[label]: float(similarity[labels == label].mean()) for label in range(3)
        },
        "gate_preview": {
            "low_percentile": GATE_LOW_PERCENTILE,
            "high_percentile": GATE_HIGH_PERCENTILE,
            "low_threshold": low,
            "high_threshold": high,
            "mean_weight": float(weights.mean()),
            "zero_weight_records": int(np.sum(weights == 0.0)),
            "full_weight_records": int(np.sum(weights == 1.0)),
        },
        "runtime_seconds": round(time.time() - started, 1),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": importlib.metadata.version("datasets"),
        },
        "note": "No NLI labels or Arabic gold labels are used to compute these scores.",
    }
    (output_dir / "labse_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== LaBSE translation-quality scores ===")
    print(f"Records scored: {len(parallel):,} ({args.scope}); combine = {args.combine}")
    print("Subset fingerprint:", summary["selected_source_indices_sha256"])
    print(f"Aligned similarity: mean {summary['similarity']['mean']:.4f}, "
          f"p5 {summary['similarity']['p5']:.4f}, p25 {summary['similarity']['p25']:.4f}, "
          f"median {summary['similarity']['p50']:.4f}")
    print(f"Random-pair control: mean {summary['random_pair_control']['mean']:.4f}, "
          f"p99 {summary['random_pair_control']['p99']:.4f}")
    print(f"Aligned records above the random-pair p99: {100 * summary['aligned_above_random_p99']:.2f}%")
    print("Per-label mean similarity:", {k: round(v, 4) for k, v in summary["per_label_mean_similarity"].items()})
    print(f"Gate preview: zero weight for {summary['gate_preview']['zero_weight_records']:,} records, "
          f"full weight for {summary['gate_preview']['full_weight_records']:,}; "
          f"mean weight {summary['gate_preview']['mean_weight']:.3f}")
    print("Saved:", output_dir)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
