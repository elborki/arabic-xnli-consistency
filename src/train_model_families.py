"""Model-family baselines on a frozen XLM-R encoder (MLP, CNN, BiLSTM heads).

Purpose: the course rubric item "different models (MLP, CNN, transformer)". The
representation is held fixed and only the head changes, so the comparison
isolates the architecture of the classifier. The frozen encoder is the
pretrained FacebookAI/xlm-roberta-base (not fine-tuned on NLI).

Families
  mlp     InferSent features from separately encoded premise u and hypothesis v
          (mean-pooled last layer): [u; v; |u - v|; u * v] -> 512 -> 512 -> 3 (~1.8M params)
  cnn     Joint pair encoding -> token states -> Conv1d with kernel sizes 3, 4, 5
          (256 filters each) -> max-pool over time -> 3 classes (~2.4M params)
  bilstm  Joint pair token states -> 1-layer BiLSTM (256 per direction) -> max-pool
          -> 3 classes (~2.1M params)

Regimes (same 105,696 pair IDs as every matched arm, DATA_SELECTION_SEED = 42)
  zero_shot        train on the English side, with the English labels
  translate_train  train on the Arabic machine-translated side, with the projected
                   English source labels (no Arabic gold labels)

Model selection: best epoch by English validation accuracy (no Arabic labels).
Final evaluation: Arabic test once, with the selected epoch.

Outputs: results/model_families/<family>_<regime><suffix>/ with predictions (with
probabilities), metrics, history, config, and a success marker; plus
results/model_families/summary.csv and summary.md.

Usage (PowerShell, from the project root, GPU free):
    & $py .\\src\\train_model_families.py
    & $py .\\src\\train_model_families.py --families mlp --seeds 42,13,100
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModel, AutoTokenizer

import train_parallel_consistency as consistency

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
LABEL_NAMES = ["entailment", "neutral", "contradiction"]
FAMILIES = ("mlp", "cnn", "bilstm")
REGIMES = ("zero_shot", "translate_train")
MAX_LENGTH = 128
OUTPUT_ROOT = PROJECT_ROOT / "results/model_families"
CACHE_ROOT = PROJECT_ROOT / "models/model_families_feature_cache"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def integer_sequence_sha256(values: list[int]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(int(value).to_bytes(8, byteorder="little", signed=True))
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def suffix(seed: int) -> str:
    return "" if seed == 42 else f"_seed{seed}"


# ---------------------------------------------------------------------------
# Heads
# ---------------------------------------------------------------------------


class InferSentMLP(nn.Module):
    def __init__(self, hidden: int, width: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * hidden, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, 3),
        )

    def forward(self, premise: torch.Tensor, hypothesis: torch.Tensor) -> torch.Tensor:
        features = torch.cat([premise, hypothesis, (premise - hypothesis).abs(), premise * hypothesis], dim=-1)
        return self.net(features)


class TextCNN(nn.Module):
    def __init__(self, hidden: int, filters: int = 256, kernels: tuple[int, ...] = (3, 4, 5),
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(hidden, filters, kernel, padding=kernel // 2) for kernel in kernels)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(filters * len(kernels), 3)

    def forward(self, states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = states.transpose(1, 2)  # B x H x L
        pooled = []
        for conv in self.convs:
            y = F.relu(conv(x))[:, :, : states.shape[1]]
            y = y.masked_fill(~mask.bool().unsqueeze(1), float("-inf"))
            pooled.append(y.max(dim=2).values)
        return self.out(self.dropout(torch.cat(pooled, dim=-1)))


class BiLSTMHead(nn.Module):
    def __init__(self, hidden: int, size: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.lstm = nn.LSTM(hidden, size, num_layers=1, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(2 * size, 3)

    def forward(self, states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(states, lengths, batch_first=True, enforce_sorted=False)
        output, _ = self.lstm(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True, total_length=states.shape[1])
        output = output.masked_fill(~mask.bool().unsqueeze(-1), float("-inf"))
        return self.out(self.dropout(output.max(dim=1).values))


def count_parameters(module: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad))


# ---------------------------------------------------------------------------
# Frozen encoder utilities
# ---------------------------------------------------------------------------


class FrozenEncoder:
    def __init__(self, name: str, device: torch.device) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True)
        self.model = AutoModel.from_pretrained(name)
        self.model.to(device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.device = device
        self.hidden = int(self.model.config.hidden_size)
        self.name = name
        self.revision = getattr(self.model.config, "_commit_hash", None)

    @torch.no_grad()
    def states(self, input_ids: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        # no_grad (not inference_mode): the head is trained on these tensors.
        padded = self.tokenizer.pad({"input_ids": input_ids}, padding=True, pad_to_multiple_of=8,
                                    return_tensors="pt")
        ids = padded["input_ids"].to(self.device)
        mask = padded["attention_mask"].to(self.device)
        if self.device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
        else:
            hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
        return hidden.float(), mask

    def mean_pooled(self, texts: list[str], batch_size: int, label: str) -> np.ndarray:
        """Mean-pooled last-layer states of single sentences, each distinct text once."""
        unique, inverse = np.unique(np.asarray(texts, dtype=object), return_inverse=True)
        order = np.argsort([len(text) for text in unique], kind="stable")
        output = np.zeros((len(unique), self.hidden), dtype=np.float32)
        started = time.time()
        for start in range(0, len(order), batch_size):
            ids = order[start : start + batch_size]
            encoded = self.tokenizer([str(unique[i]) for i in ids], truncation=True, max_length=MAX_LENGTH)
            hidden, mask = self.states(encoded["input_ids"])
            weights = mask.unsqueeze(-1).float()
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
            output[ids] = pooled.cpu().numpy()
            if (start // batch_size) % 300 == 0:
                print(f"    {label}: {min(start + batch_size, len(order)):,}/{len(order):,} unique "
                      f"({time.time() - started:.0f}s)", flush=True)
        return output[inverse]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_data(smoke_samples_per_class: int | None) -> dict[str, Any]:
    parallel = load_from_disk(str(PROJECT_ROOT / "data/processed/xnli_en_ar_parallel"))
    consistency.validate_parallel_schema(parallel)
    if smoke_samples_per_class:
        print("SMOKE TEST: matched subset shrunk; results are not scientific.")
        consistency.SAMPLES_PER_CLASS = smoke_samples_per_class
    parallel = consistency.select_balanced_parallel_pairs(parallel)
    zero_shot = load_from_disk(str(PROJECT_ROOT / "data/processed/xnli_zero_shot"))
    validation, test = zero_shot["validation"], zero_shot["test"]
    if len(validation) != 2_490 or len(test) != 5_010:
        raise RuntimeError("Unexpected English validation or Arabic test size.")
    source_indices = [int(value) for value in parallel["source_index"]]
    return {
        "labels": np.asarray(parallel["source_label"], dtype=np.int64),
        "source_indices_sha256": integer_sequence_sha256(source_indices),
        "records": len(parallel),
        "train_text": {
            "zero_shot": (list(parallel["english_premise"]), list(parallel["english_hypothesis"])),
            "translate_train": (list(parallel["arabic_premise"]), list(parallel["arabic_hypothesis"])),
        },
        "validation": (list(validation["premise"]), list(validation["hypothesis"]),
                       np.asarray(validation["label"], dtype=np.int64)),
        "test": (list(test["premise"]), list(test["hypothesis"]), np.asarray(test["label"], dtype=np.int64)),
    }


def cached_sentence_features(encoder: FrozenEncoder, key: str, texts: list[str], batch_size: int,
                             fingerprint: str) -> np.ndarray:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    path = CACHE_ROOT / f"{key}.npy"
    meta_path = CACHE_ROOT / f"{key}.json"
    text_hash = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
    if path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("text_sha256") == text_hash and meta.get("encoder") == fingerprint:
            return np.load(path).astype(np.float32)
    features = encoder.mean_pooled(texts, batch_size, key)
    np.save(path, features.astype(np.float16))
    write_json(meta_path, {"text_sha256": text_hash, "encoder": fingerprint, "rows": len(texts),
                           "created_utc": utc_now()})
    return features.astype(np.float16).astype(np.float32)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def metrics_from_logits(logits: np.ndarray, gold: np.ndarray) -> dict[str, float]:
    predicted = logits.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(gold, predicted)),
        "macro_f1": float(f1_score(gold, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(gold, predicted, labels=[0, 1, 2], average="weighted", zero_division=0)),
    }


def train_mlp(features: dict[str, Any], labels: np.ndarray, args: argparse.Namespace, seed: int,
              device: torch.device, hidden: int) -> tuple[nn.Module, list[dict[str, Any]], int]:
    set_all_seeds(seed)
    head = InferSentMLP(hidden).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    premise = torch.tensor(features["train_premise"], device=device)
    hypothesis = torch.tensor(features["train_hypothesis"], device=device)
    targets = torch.tensor(labels, device=device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    history, best_state, best_accuracy, best_epoch = [], None, -1.0, 0
    for epoch in range(1, args.epochs_mlp + 1):
        head.train()
        order = torch.randperm(len(targets), generator=generator).to(device)
        total = 0.0
        for start in range(0, len(order), args.batch_size):
            batch = order[start : start + args.batch_size]
            loss = F.cross_entropy(head(premise[batch], hypothesis[batch]), targets[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss) * len(batch)
        validation_logits = mlp_logits(head, features["validation_premise"], features["validation_hypothesis"], device)
        validation = metrics_from_logits(validation_logits, features["validation_gold"])
        history.append({"epoch": epoch, "train_loss": total / len(targets), **{f"validation_{k}": v for k, v in validation.items()}})
        print(f"    epoch {epoch}: loss {total / len(targets):.4f}, English validation accuracy {validation['accuracy']:.4f}", flush=True)
        if validation["accuracy"] > best_accuracy:
            best_accuracy, best_epoch = validation["accuracy"], epoch
            best_state = {key: value.detach().clone() for key, value in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, history, best_epoch


@torch.no_grad()
def mlp_logits(head: nn.Module, premise: np.ndarray, hypothesis: np.ndarray, device: torch.device) -> np.ndarray:
    head.eval()
    outputs = []
    for start in range(0, len(premise), 1024):
        outputs.append(head(torch.tensor(premise[start:start + 1024], device=device),
                            torch.tensor(hypothesis[start:start + 1024], device=device)).float().cpu().numpy())
    return np.concatenate(outputs)


def tokenize_pairs(encoder: FrozenEncoder, premises: list[str], hypotheses: list[str]) -> list[list[int]]:
    encoded = encoder.tokenizer(premises, hypotheses, truncation=True, max_length=MAX_LENGTH)
    return encoded["input_ids"]


@torch.no_grad()
def sequence_logits(head: nn.Module, encoder: FrozenEncoder, input_ids: list[list[int]], batch_size: int) -> np.ndarray:
    head.eval()
    order = np.argsort([len(ids) for ids in input_ids], kind="stable")
    output = np.zeros((len(input_ids), 3), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        ids = order[start : start + batch_size]
        states, mask = encoder.states([input_ids[i] for i in ids])
        output[ids] = head(states, mask).float().cpu().numpy()
    return output


def train_sequence_head(family: str, train_ids: list[list[int]], labels: np.ndarray,
                        validation_ids: list[list[int]], validation_gold: np.ndarray,
                        encoder: FrozenEncoder, args: argparse.Namespace, seed: int,
                        device: torch.device) -> tuple[nn.Module, list[dict[str, Any]], int]:
    set_all_seeds(seed)
    head = (TextCNN(encoder.hidden) if family == "cnn" else BiLSTMHead(encoder.hidden)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    targets = torch.tensor(labels)
    history, best_state, best_accuracy, best_epoch = [], None, -1.0, 0
    steps_per_epoch = math.ceil(len(train_ids) / args.batch_size)
    for epoch in range(1, args.epochs_seq + 1):
        head.train()
        order = torch.randperm(len(train_ids), generator=generator).tolist()
        total, started = 0.0, time.time()
        for step, start in enumerate(range(0, len(order), args.batch_size), start=1):
            batch = order[start : start + args.batch_size]
            states, mask = encoder.states([train_ids[i] for i in batch])
            loss = F.cross_entropy(head(states, mask), targets[batch].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            total += float(loss) * len(batch)
            if step % 300 == 0:
                print(f"    epoch {epoch}: step {step}/{steps_per_epoch}, loss {total / min(start + len(batch), len(order)):.4f} "
                      f"({time.time() - started:.0f}s)", flush=True)
        validation = metrics_from_logits(sequence_logits(head, encoder, validation_ids, args.batch_size), validation_gold)
        history.append({"epoch": epoch, "train_loss": total / len(order), **{f"validation_{k}": v for k, v in validation.items()}})
        print(f"    epoch {epoch}: loss {total / len(order):.4f}, English validation accuracy {validation['accuracy']:.4f} "
              f"({time.time() - started:.0f}s)", flush=True)
        if validation["accuracy"] > best_accuracy:
            best_accuracy, best_epoch = validation["accuracy"], epoch
            best_state = {key: value.detach().clone() for key, value in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, history, best_epoch


def save_run(run_dir: Path, family: str, regime: str, seed: int, logits: np.ndarray, gold: np.ndarray,
             history: list[dict[str, Any]], best_epoch: int, parameters: int, config: dict[str, Any],
             head: nn.Module, runtime_seconds: float) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    probabilities = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1).numpy()
    predicted = probabilities.argmax(axis=1)
    with (run_dir / "arabic_test_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["example_index", "gold_label_id", "gold_label", "predicted_label_id", "predicted_label",
                         "prob_entailment", "prob_neutral", "prob_contradiction", "correct"])
        for index, (label, prediction, probs) in enumerate(zip(gold, predicted, probabilities)):
            writer.writerow([index, int(label), LABEL_NAMES[int(label)], int(prediction),
                             LABEL_NAMES[int(prediction)], *[float(value) for value in probs],
                             int(label == prediction)])
    metrics = metrics_from_logits(logits, gold)
    best = next(row for row in history if row["epoch"] == best_epoch)
    payload = {
        "test_accuracy": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"],
        "test_weighted_f1": metrics["weighted_f1"],
        "method": f"family_{family}_{regime}",
        "family": family,
        "regime": regime,
        "experiment_seed": seed,
        "best_epoch": best_epoch,
        "best_english_validation_accuracy": best["validation_accuracy"],
        "trainable_parameters": parameters,
        "runtime_seconds": round(runtime_seconds, 1),
        "peak_gpu_memory_gb": (torch.cuda.max_memory_allocated() / 1024**3) if torch.cuda.is_available() else 0.0,
    }
    write_json(run_dir / "arabic_test_metrics.json", payload)
    write_json(run_dir / "training_history.json", history)
    write_json(run_dir / "experiment_config.json", config)
    torch.save(head.state_dict(), run_dir / "head_state_dict.pt")
    write_json(run_dir / "run_complete.json", {
        "method": payload["method"], "seed": seed, "completed_utc": utc_now(),
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "artifacts_sha256": {name: file_sha256(run_dir / name) for name in
                             ("arabic_test_predictions.csv", "arabic_test_metrics.json", "experiment_config.json")},
    })
    return payload


def completed(run_dir: Path, config: dict[str, Any]) -> bool:
    marker = run_dir / "run_complete.json"
    if not marker.is_file():
        return False
    try:
        recorded = json.loads(marker.read_text(encoding="utf-8"))
        expected = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        return recorded.get("config_sha256") == expected and all(
            file_sha256(run_dir / name) == digest for name, digest in recorded["artifacts_sha256"].items()
        )
    except (OSError, KeyError, json.JSONDecodeError):
        return False


def write_summary() -> None:
    rows = []
    for path in sorted(OUTPUT_ROOT.glob("*/arabic_test_metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        rows.append({key: metrics.get(key) for key in (
            "family", "regime", "experiment_seed", "test_accuracy", "test_macro_f1",
            "best_english_validation_accuracy", "best_epoch", "trainable_parameters")})
    if not rows:
        return
    with (OUTPUT_ROOT / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def fmt(values: list[float]) -> str:
        if len(values) == 1:
            return f"{100 * values[0]:.2f}"
        return f"{100 * statistics.mean(values):.2f} ± {100 * statistics.stdev(values):.2f}"

    lines = ["# Model families on a frozen XLM-R base encoder", "",
             "Selection by English validation accuracy; Arabic test evaluated once. Mean ± SD over seeds.", "",
             "| Family | Regime | Seeds | Params | English val. acc. | Arabic test acc. | Arabic test macro-F1 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for family in FAMILIES:
        for regime in REGIMES:
            group = [row for row in rows if row["family"] == family and row["regime"] == regime]
            if group:
                lines.append(
                    f"| {family} | {regime} | {len(group)} | {group[0]['trainable_parameters'] / 1e6:.2f}M | "
                    f"{fmt([row['best_english_validation_accuracy'] for row in group])} | "
                    f"{fmt([row['test_accuracy'] for row in group])} | {fmt([row['test_macro_f1'] for row in group])} |"
                )
    lines += ["", "Fine-tuned XLM-R rows come from the main experiments (strict zero-shot baseline and the "
              "ar_ce arm), which train every encoder weight instead of a head on frozen features."]
    (OUTPUT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLP / CNN / BiLSTM heads on a frozen XLM-R encoder.")
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--regimes", default=",".join(REGIMES))
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--encoder", default="FacebookAI/xlm-roberta-base")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--encode-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs-mlp", type=int, default=10)
    parser.add_argument("--epochs-seq", type=int, default=3)
    parser.add_argument("--smoke-samples-per-class", type=int, default=None,
                        help="Synthetic CPU tests only.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    families = [value.strip() for value in args.families.split(",") if value.strip()]
    regimes = [value.strip() for value in args.regimes.split(",") if value.strip()]
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if set(families) - set(FAMILIES) or set(regimes) - set(REGIMES):
        raise ValueError(f"Families must be in {FAMILIES} and regimes in {REGIMES}.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.smoke_samples_per_class:
        raise RuntimeError("A CUDA GPU is required (use --smoke-samples-per-class only for CPU tests).")

    data = load_data(args.smoke_samples_per_class)
    print(f"Matched subset: {data['records']:,} records; fingerprint {data['source_indices_sha256']}")
    encoder = FrozenEncoder(args.encoder, device)
    encoder_fingerprint = f"{args.encoder}@{encoder.revision}"
    print("Frozen encoder:", encoder_fingerprint)
    validation_premise, validation_hypothesis, validation_gold = data["validation"]
    test_premise, test_hypothesis, test_gold = data["test"]

    for seed in seeds:
        for family in families:
            for regime in regimes:
                run_dir = OUTPUT_ROOT / f"{family}_{regime}{suffix(seed)}"
                config = {
                    "family": family, "regime": regime, "seed": seed, "encoder": encoder_fingerprint,
                    "frozen_encoder": True, "max_length": MAX_LENGTH, "batch_size": args.batch_size,
                    "learning_rate": args.lr, "optimizer": "AdamW(weight_decay=0.01)",
                    "epochs": args.epochs_mlp if family == "mlp" else args.epochs_seq,
                    "selection": "English validation accuracy", "final_evaluation": "Arabic test once",
                    "selected_source_indices_sha256": data["source_indices_sha256"],
                    "data_selection_seed": consistency.DATA_SELECTION_SEED,
                    "smoke_test": bool(args.smoke_samples_per_class),
                    "arabic_gold_labels_used_for_training_or_selection": False,
                    "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                                "transformers": transformers.__version__},
                }
                if completed(run_dir, config):
                    print(f"[done] {family} / {regime} / seed {seed}")
                    continue
                print(f"\n=== {family} | {regime} | seed {seed} ===", flush=True)
                started = time.time()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                train_premise, train_hypothesis = data["train_text"][regime]
                if family == "mlp":
                    language = "en" if regime == "zero_shot" else "ar"
                    features = {
                        "train_premise": cached_sentence_features(encoder, f"train_{language}_premise", train_premise, args.encode_batch_size, encoder_fingerprint),
                        "train_hypothesis": cached_sentence_features(encoder, f"train_{language}_hypothesis", train_hypothesis, args.encode_batch_size, encoder_fingerprint),
                        "validation_premise": cached_sentence_features(encoder, "validation_en_premise", validation_premise, args.encode_batch_size, encoder_fingerprint),
                        "validation_hypothesis": cached_sentence_features(encoder, "validation_en_hypothesis", validation_hypothesis, args.encode_batch_size, encoder_fingerprint),
                        "validation_gold": validation_gold,
                    }
                    head, history, best_epoch = train_mlp(features, data["labels"], args, seed, device, encoder.hidden)
                    test_logits = mlp_logits(
                        head,
                        cached_sentence_features(encoder, "test_ar_premise", test_premise, args.encode_batch_size, encoder_fingerprint),
                        cached_sentence_features(encoder, "test_ar_hypothesis", test_hypothesis, args.encode_batch_size, encoder_fingerprint),
                        device,
                    )
                else:
                    train_ids = tokenize_pairs(encoder, train_premise, train_hypothesis)
                    validation_ids = tokenize_pairs(encoder, validation_premise, validation_hypothesis)
                    head, history, best_epoch = train_sequence_head(
                        family, train_ids, data["labels"], validation_ids, validation_gold, encoder, args, seed, device)
                    test_ids = tokenize_pairs(encoder, test_premise, test_hypothesis)
                    test_logits = sequence_logits(head, encoder, test_ids, args.batch_size)
                payload = save_run(run_dir, family, regime, seed, test_logits, test_gold, history, best_epoch,
                                   count_parameters(head), config, head, time.time() - started)
                print(f"  -> Arabic test accuracy {payload['test_accuracy']:.4f}, macro-F1 {payload['test_macro_f1']:.4f} "
                      f"(best epoch {best_epoch}, English validation {payload['best_english_validation_accuracy']:.4f}, "
                      f"{payload['trainable_parameters'] / 1e6:.2f}M parameters)")
    write_summary()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
