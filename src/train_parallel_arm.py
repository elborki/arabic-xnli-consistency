"""Matched adaptation arms for the Arabic XNLI bilingual-consistency study.

Every arm starts from the same seed-specific English XNLI baseline, uses the
exact 105,696 balanced English-Arabic records selected by
``train_parallel_consistency.py``, and keeps that script's batch size,
gradient accumulation, learning rate, warmup, epoch count, evaluation schedule,
English-validation checkpoint selection, and trainer loss convention. Only the
training objective (or, for ``shuffled_kl``, the Arabic pairing) changes.

Arms (lambda = 1 and T = 1, as in the historical consistency run):

  ar_ce        CE(z_ar, y)                                 translate-train on the subset
  bi_ce        CE(z_en, y) + lambda * CE(z_ar, y)          bilingual hard-label CE
  kl_only      lambda * T^2 * KL(sg p_en || p_ar)          consistency without English CE
  sym_kl       CE(z_en, y) + lambda * T^2 * (KL(p_en||p_ar) + KL(p_ar||p_en)) / 2,
               no stop-gradient (xTune-style example consistency)
  shuffled_kl  the historical consistency loss, but each Arabic input comes from a
               different record with the same label (fixed within-class derangement)
  frozen_kl    CE(z_en, y) + lambda * T^2 * KL(q_frozen || p_ar), q_frozen from the
               frozen seed-specific baseline, precomputed once
  qbic         CE(z_en, y) + lambda * T^2 * sum_i g_i KL(t_i || p_ar,i) / sum_i g_i,
               t_i = (1 - alpha) * onehot(y_i) + alpha * sg p_en,i.
               alpha = 1 with g = 1 equals the historical consistency loss;
               alpha = 0 with g = 1 equals bi_ce.

Arabic gold labels are never loaded. The English source label is inherited by
the translated Arabic record, so every arm is "parallel-data adaptation with
projected source labels", exactly like the historical consistency run.
Checkpoints are selected on labeled English validation only, and the Arabic
test set is evaluated once after selection.

Configuration (environment variables):
  PARALLEL_ARM        required: ar_ce | bi_ce | kl_only | sym_kl | shuffled_kl |
                      frozen_kl | qbic
  EXPERIMENT_SEED     training seed (default 42)
  QBIC_ALPHA          qbic only, in [0, 1] (default 0.5)
  QBIC_GATE           qbic only: off | scores (default off)
  QBIC_GATE_SCORES    CSV with columns source_index,similarity (gate = scores)
  ARM_KEEP_CHECKPOINTS 1 keeps the checkpoint-* folders after success (default 0:
                      after the success marker is re-verified they are deleted,
                      because best_model holds the selected weights)
  ARM_KEEP_OPTIMIZER  with ARM_KEEP_CHECKPOINTS=1: 1 also keeps optimizer.pt
                      (default 0: optimizer.pt removed after verified success)
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from datasets import load_from_disk
from sklearn.metrics import classification_report, confusion_matrix
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    TrainingArguments,
    set_seed,
)
from transformers.modeling_outputs import SequenceClassifierOutput

import train_parallel_consistency as consistency


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR


def project_path(environment_name: str, default_relative_path: str) -> Path:
    configured = os.environ.get(environment_name)
    path = Path(configured) if configured else PROJECT_ROOT / default_relative_path
    return path if path.is_absolute() else PROJECT_ROOT / path


LABEL_NAMES = ["entailment", "neutral", "contradiction"]
ARM_DESCRIPTIONS = {
    "ar_ce": "CE(source_label, Arabic) only: translate-train on the matched subset",
    "bi_ce": "CE(source_label, English) + lambda * CE(source_label, Arabic)",
    "kl_only": "lambda * T^2 * KL(stopgrad(English) || Arabic); no English CE",
    "sym_kl": (
        "CE(source_label, English) + lambda * T^2 * symmetric KL between English "
        "and Arabic, no stop-gradient"
    ),
    "shuffled_kl": (
        "historical consistency loss with each Arabic input taken from a different "
        "record of the same label (fixed within-class derangement)"
    ),
    "frozen_kl": (
        "CE(source_label, English) + lambda * T^2 * KL(frozen baseline English "
        "distribution || Arabic)"
    ),
    "qbic": (
        "CE(source_label, English) + lambda * T^2 * gate-weighted "
        "KL(((1-alpha) onehot + alpha stopgrad(English)) || Arabic)"
    ),
}
ARMS_WITH_ENGLISH_FORWARD = {
    "bi_ce", "kl_only", "sym_kl", "shuffled_kl", "frozen_kl", "qbic"
}

ARM = os.environ.get("PARALLEL_ARM", "").strip().lower()
QBIC_ALPHA = float(os.environ.get("QBIC_ALPHA", "0.5"))
QBIC_GATE = os.environ.get("QBIC_GATE", "off").strip().lower()
QBIC_GATE_SCORES = project_path(
    "QBIC_GATE_SCORES", "results/translation_quality/labse_pair_scores.csv"
)
GATE_LOW_PERCENTILE = 5.0
GATE_HIGH_PERCENTILE = 25.0
KEEP_OPTIMIZER = os.environ.get("ARM_KEEP_OPTIMIZER", "0").strip() == "1"
KEEP_CHECKPOINTS = os.environ.get("ARM_KEEP_CHECKPOINTS", "0").strip() == "1"
SMOKE_TEST = os.environ.get("ARM_SMOKE_TEST", "0").strip() == "1"


def arm_tag(arm: str = ARM, alpha: float = QBIC_ALPHA, gate: str = QBIC_GATE) -> str:
    if arm == "qbic":
        gate_name = "on" if gate == "scores" else "off"
        return f"qbic_a{int(round(alpha * 100)):03d}_gate{gate_name}"
    return arm or "unset"


ARM_TAG = arm_tag()
METHOD_NAME = f"matched_arm_{ARM_TAG}"
SEED = int(os.environ.get("EXPERIMENT_SEED", "42"))
DATA_SELECTION_SEED = int(os.environ.get("DATA_SELECTION_SEED", "42"))
SHUFFLE_SEED = DATA_SELECTION_SEED + 1_000
RUN_SUFFIX = "" if SEED == 42 else f"_seed{SEED}"

# These values intentionally match train_parallel_consistency.py.
MAX_LENGTH = 128
SAMPLES_PER_CLASS = 35_232
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 4
NUM_EPOCHS = 1
LEARNING_RATE = 5e-6
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06
LOGGING_STEPS = 100
EVAL_STEPS = 1_000
CONSISTENCY_WEIGHT = 1.0
DISTILLATION_TEMPERATURE = 1.0
MIN_MODEL_WEIGHT_BYTES = 100 * 1024 * 1024
TEACHER_BATCH_SIZE = 64

if SMOKE_TEST:
    # Synthetic CPU test only: tiny subset, tiny model, frequent evaluation.
    SAMPLES_PER_CLASS = int(os.environ.get("ARM_SMOKE_SAMPLES_PER_CLASS", "8"))
    EVAL_STEPS = int(os.environ.get("ARM_SMOKE_EVAL_STEPS", "2"))
    LOGGING_STEPS = 1
    MIN_MODEL_WEIGHT_BYTES = 1
    consistency.SAMPLES_PER_CLASS = SAMPLES_PER_CLASS
    consistency.EVAL_STEPS = EVAL_STEPS
    consistency.LOGGING_STEPS = LOGGING_STEPS
    consistency.MIN_MODEL_WEIGHT_BYTES = MIN_MODEL_WEIGHT_BYTES

BASELINE_MODEL_PATH = project_path(
    "BASELINE_MODEL_PATH",
    f"models/xlmr_zero_shot_baseline{RUN_SUFFIX}/best_model",
)
BASELINE_METRICS_PATH = project_path(
    "BASELINE_METRICS_PATH",
    f"results/xlmr_zero_shot_baseline{RUN_SUFFIX}/arabic_test_metrics.json",
)
CONSISTENCY_METRICS_PATH = project_path(
    "CONSISTENCY_METRICS_PATH",
    f"results/xlmr_parallel_consistency{RUN_SUFFIX}/arabic_test_metrics.json",
)
CONTROL_METRICS_PATH = project_path(
    "CONTROL_METRICS_PATH",
    f"results/xlmr_parallel_english_control{RUN_SUFFIX}/arabic_test_metrics.json",
)
PARALLEL_DATA_PATH = project_path(
    "PARALLEL_DATA_PATH", "data/processed/xnli_en_ar_parallel"
)
ZERO_SHOT_DATA_PATH = project_path(
    "ZERO_SHOT_DATA_PATH", "data/processed/xnli_zero_shot"
)
OUTPUT_DIR = project_path(
    "ARM_OUTPUT_DIR", f"models/xlmr_parallel_arm_{ARM_TAG}{RUN_SUFFIX}"
)
BEST_MODEL_DIR = OUTPUT_DIR / "best_model"
RESULTS_DIR = project_path(
    "ARM_RESULTS_DIR", f"results/xlmr_parallel_arm_{ARM_TAG}{RUN_SUFFIX}"
)
RUN_MANIFEST = OUTPUT_DIR / "run_manifest.json"
SUCCESS_MARKER = RESULTS_DIR / "run_complete.json"


# ---------------------------------------------------------------------------
# Small utilities (same conventions as train_parallel_english_control.py)
# ---------------------------------------------------------------------------


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_ready(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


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


def records_sha256(dataset: Any, columns: tuple[str, ...]) -> str:
    """Bind order and actual values, not only a cached Datasets fingerprint."""
    digest = hashlib.sha256()
    for row in dataset:
        values = json_ready([row[column] for column in columns])
        encoded = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def float_rows_sha256(rows: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(rows, dtype=np.float32).tobytes())
    return digest.hexdigest()


def arm_configuration() -> dict[str, Any]:
    config: dict[str, Any] = {
        "arm": ARM,
        "arm_tag": ARM_TAG,
        "description": ARM_DESCRIPTIONS.get(ARM, "unknown"),
        "consistency_weight_lambda": CONSISTENCY_WEIGHT,
        "temperature": DISTILLATION_TEMPERATURE,
    }
    if ARM == "qbic":
        config.update(
            {
                "alpha": QBIC_ALPHA,
                "gate": QBIC_GATE,
                "gate_scores_path": str(QBIC_GATE_SCORES) if QBIC_GATE == "scores" else None,
                "gate_low_percentile": GATE_LOW_PERCENTILE,
                "gate_high_percentile": GATE_HIGH_PERCENTILE,
            }
        )
    if ARM == "shuffled_kl":
        config["shuffle_seed"] = SHUFFLE_SEED
    if ARM == "frozen_kl":
        config["teacher"] = "frozen seed-specific baseline, eval mode, precomputed once"
    return config


def validate_arm_configuration() -> None:
    if ARM not in ARM_DESCRIPTIONS:
        raise ValueError(
            "Set PARALLEL_ARM to one of: " + ", ".join(sorted(ARM_DESCRIPTIONS))
        )
    if ARM == "qbic":
        if not 0.0 <= QBIC_ALPHA <= 1.0:
            raise ValueError(f"QBIC_ALPHA must be in [0, 1]; got {QBIC_ALPHA}")
        if QBIC_GATE not in {"off", "scores"}:
            raise ValueError("QBIC_GATE must be 'off' or 'scores'.")
        if QBIC_GATE == "scores" and not QBIC_GATE_SCORES.is_file():
            raise FileNotFoundError(f"Gate scores not found: {QBIC_GATE_SCORES}")
    if DATA_SELECTION_SEED != 42:
        raise ValueError("DATA_SELECTION_SEED must stay 42 to match the historical subset.")


def validate_matched_hyperparameters() -> None:
    """Fail loudly if this script drifts from the historical bilingual run."""
    local_values = {
        "MAX_LENGTH": MAX_LENGTH,
        "SAMPLES_PER_CLASS": SAMPLES_PER_CLASS,
        "TRAIN_BATCH_SIZE": TRAIN_BATCH_SIZE,
        "EVAL_BATCH_SIZE": EVAL_BATCH_SIZE,
        "GRADIENT_ACCUMULATION_STEPS": GRADIENT_ACCUMULATION_STEPS,
        "NUM_EPOCHS": NUM_EPOCHS,
        "LEARNING_RATE": LEARNING_RATE,
        "WEIGHT_DECAY": WEIGHT_DECAY,
        "WARMUP_RATIO": WARMUP_RATIO,
        "LOGGING_STEPS": LOGGING_STEPS,
        "EVAL_STEPS": EVAL_STEPS,
        "DATA_SELECTION_SEED": DATA_SELECTION_SEED,
        "CONSISTENCY_WEIGHT": CONSISTENCY_WEIGHT,
        "DISTILLATION_TEMPERATURE": DISTILLATION_TEMPERATURE,
    }
    reference_values = {name: getattr(consistency, name) for name in local_values}
    if local_values != reference_values:
        differences = {
            name: {"arm": local_values[name], "consistency": reference_values[name]}
            for name in local_values
            if local_values[name] != reference_values[name]
        }
        raise RuntimeError(
            "Arm hyperparameters drifted from the bilingual run: " f"{differences}"
        )


def runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "accelerate": importlib.metadata.version("accelerate"),
    }


def check_historical_runtime() -> None:
    reference_manifest = (
        PROJECT_ROOT / f"models/xlmr_parallel_consistency{RUN_SUFFIX}/run_manifest.json"
    )
    if SMOKE_TEST:
        print("Smoke test: historical runtime check skipped.")
        return
    if not reference_manifest.is_file():
        print("Historical manifest unavailable; recorded settings cannot be fully verified.")
        return
    reference = json.loads(reference_manifest.read_text(encoding="utf-8"))
    expected_runtime = reference.get("runtime", {})
    current_runtime = runtime_versions()
    drift = {
        name: {"historical": recorded, "current": current_runtime.get(name)}
        for name, recorded in expected_runtime.items()
        if name in current_runtime and recorded != current_runtime[name]
    }
    if drift:
        raise RuntimeError(f"Historical runtime mismatch; do not silently compare: {drift}")
    if reference.get("script_sha256") != file_sha256(Path(consistency.__file__).resolve()):
        raise RuntimeError("The consistency script has changed since the historical run.")


def baseline_identity() -> dict[str, Any]:
    config_path = BASELINE_MODEL_PATH / "config.json"
    weight_files = sorted(
        [
            *BASELINE_MODEL_PATH.glob("*.safetensors"),
            *BASELINE_MODEL_PATH.glob("pytorch_model*.bin"),
        ],
        key=lambda path: path.name,
    )
    marker = BASELINE_METRICS_PATH.parent / "run_complete.json"
    return {
        "path": str(BASELINE_MODEL_PATH.resolve()),
        "config_sha256": file_sha256(config_path),
        "weight_files": [
            {
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
            for path in weight_files
        ],
        "baseline_success_marker_sha256": (
            file_sha256(marker) if marker.is_file() else None
        ),
    }


def expected_run_manifest(dataset_provenance: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "method": METHOD_NAME,
        "seed": SEED,
        "data_selection_seed": DATA_SELECTION_SEED,
        "smoke_test": SMOKE_TEST,
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "selection_code_sha256": file_sha256(Path(consistency.__file__).resolve()),
        "baseline": baseline_identity(),
        "parallel_data_path": str(PARALLEL_DATA_PATH.resolve()),
        "zero_shot_data_path": str(ZERO_SHOT_DATA_PATH.resolve()),
        "dataset_provenance": dataset_provenance,
        "arm": arm_configuration(),
        "runtime": runtime_versions(),
        "hyperparameters": {
            "max_length": MAX_LENGTH,
            "samples_per_class": SAMPLES_PER_CLASS,
            "train_batch_size": TRAIN_BATCH_SIZE,
            "eval_batch_size": EVAL_BATCH_SIZE,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "num_epochs": NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "eval_steps": EVAL_STEPS,
            "precision": "fp32 (smoke test)" if SMOKE_TEST else "bf16",
        },
    }


def ensure_run_manifest(dataset_provenance: dict[str, Any]) -> None:
    expected = expected_run_manifest(dataset_provenance)
    if RUN_MANIFEST.is_file():
        try:
            existing = json.loads(RUN_MANIFEST.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Unreadable run manifest: {RUN_MANIFEST}") from error
        if existing != expected:
            raise RuntimeError(
                "Run manifest mismatch. Refusing to resume an incompatible "
                f"checkpoint directory: {OUTPUT_DIR}"
            )
        return
    temporary = RUN_MANIFEST.with_suffix(".tmp")
    write_json(temporary, expected)
    temporary.replace(RUN_MANIFEST)


def model_artifact_hashes() -> dict[str, str]:
    return {
        path.relative_to(BEST_MODEL_DIR).as_posix(): file_sha256(path)
        for path in sorted(BEST_MODEL_DIR.rglob("*"))
        if path.is_file()
    }


def validate_saved_model() -> None:
    for filename in ("config.json", "tokenizer_config.json"):
        json.loads((BEST_MODEL_DIR / filename).read_text(encoding="utf-8"))
    weights = [
        *BEST_MODEL_DIR.glob("*.safetensors"),
        *BEST_MODEL_DIR.glob("pytorch_model*.bin"),
    ]
    if not any(path.stat().st_size >= MIN_MODEL_WEIGHT_BYTES for path in weights):
        raise RuntimeError(f"Saved model weights are incomplete: {BEST_MODEL_DIR}")


RESULT_ARTIFACTS = (
    "experiment_config.json",
    "arabic_test_metrics.json",
    "arabic_test_predictions.csv",
)


def successful_result_exists() -> bool:
    required = {name: RESULTS_DIR / name for name in RESULT_ARTIFACTS}
    if not SUCCESS_MARKER.is_file() or not RUN_MANIFEST.is_file():
        return False
    try:
        marker = json.loads(SUCCESS_MARKER.read_text(encoding="utf-8"))
        artifact_hashes = marker.get("artifacts_sha256", {})
        model_hashes = marker.get("model_artifacts_sha256", {})
        return (
            marker.get("schema_version") == 1
            and marker.get("method") == METHOD_NAME
            and marker.get("seed") == SEED
            and marker.get("data_selection_seed") == DATA_SELECTION_SEED
            and marker.get("run_manifest_sha256") == file_sha256(RUN_MANIFEST)
            and all(path.is_file() for path in required.values())
            and all(
                artifact_hashes.get(name) == file_sha256(path)
                for name, path in required.items()
            )
            and isinstance(model_hashes, dict)
            and bool(model_hashes)
            and all(
                (BEST_MODEL_DIR / name).is_file()
                and digest == file_sha256(BEST_MODEL_DIR / name)
                for name, digest in model_hashes.items()
            )
        )
    except (OSError, json.JSONDecodeError, AttributeError, TypeError):
        return False


def write_success_marker() -> None:
    validate_saved_model()
    payload = {
        "schema_version": 1,
        "method": METHOD_NAME,
        "seed": SEED,
        "data_selection_seed": DATA_SELECTION_SEED,
        "run_manifest_sha256": file_sha256(RUN_MANIFEST),
        "artifacts_sha256": {
            name: file_sha256(RESULTS_DIR / name) for name in RESULT_ARTIFACTS
        },
        "model_artifacts_sha256": model_artifact_hashes(),
    }
    temporary = SUCCESS_MARKER.with_suffix(".tmp")
    write_json(temporary, payload)
    temporary.replace(SUCCESS_MARKER)


def require_paths() -> None:
    required = (BASELINE_MODEL_PATH, PARALLEL_DATA_PATH, ZERO_SHOT_DATA_PATH)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Required path(s) missing: " + ", ".join(missing))


def load_metrics(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))

    def first(*keys: str) -> float | None:
        for key in keys:
            if key in payload:
                return float(payload[key])
        return None

    result: dict[str, float] = {}
    accuracy = first("test_accuracy", "accuracy", "eval_accuracy")
    macro_f1 = first("test_macro_f1", "macro_f1", "eval_macro_f1")
    if accuracy is not None:
        result["accuracy"] = accuracy
    if macro_f1 is not None:
        result["macro_f1"] = macro_f1
    return result


def save_predictions(
    path: Path,
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "example_index",
                "gold_label_id",
                "gold_label",
                "predicted_label_id",
                "predicted_label",
                "prob_entailment",
                "prob_neutral",
                "prob_contradiction",
                "correct",
            ]
        )
        for index, (gold, predicted, probs) in enumerate(
            zip(labels, predictions, probabilities)
        ):
            writer.writerow(
                [
                    index,
                    int(gold),
                    LABEL_NAMES[int(gold)],
                    int(predicted),
                    LABEL_NAMES[int(predicted)],
                    *[float(value) for value in probs],
                    int(gold == predicted),
                ]
            )


# ---------------------------------------------------------------------------
# Arm-specific data preparation
# ---------------------------------------------------------------------------


def within_class_derangement(labels: np.ndarray, seed: int) -> np.ndarray:
    """Map each row to a different row with the same label (no fixed points)."""
    rng = np.random.default_rng(seed)
    partner = np.empty(len(labels), dtype=np.int64)
    for label in np.unique(labels):
        positions = np.flatnonzero(labels == label)
        if len(positions) < 2:
            raise ValueError(f"Need at least two rows for label {label} to shuffle.")
        shuffled = rng.permutation(positions)
        partner[shuffled] = np.roll(shuffled, -1)
    if np.any(partner == np.arange(len(labels))):
        raise RuntimeError("Within-class derangement produced a fixed point.")
    if not np.array_equal(labels[partner], labels):
        raise RuntimeError("Within-class derangement crossed label boundaries.")
    return partner


def apply_within_class_shuffle(parallel: Any) -> tuple[Any, dict[str, Any]]:
    labels = np.asarray(parallel["source_label"], dtype=np.int64)
    partner = within_class_derangement(labels, SHUFFLE_SEED)
    arabic_premises = list(parallel["arabic_premise"])
    arabic_hypotheses = list(parallel["arabic_hypothesis"])
    source_indices = [int(value) for value in parallel["source_index"]]
    partner_list = partner.tolist()
    shuffled = parallel.remove_columns(["arabic_premise", "arabic_hypothesis"])
    shuffled = shuffled.add_column(
        "arabic_premise", [arabic_premises[index] for index in partner_list]
    )
    shuffled = shuffled.add_column(
        "arabic_hypothesis", [arabic_hypotheses[index] for index in partner_list]
    )
    partner_sources = [source_indices[index] for index in partner_list]
    shuffled = shuffled.add_column("arabic_partner_source_index", partner_sources)
    summary = {
        "shuffle_seed": SHUFFLE_SEED,
        "partner_source_indices_sha256": integer_sequence_sha256(partner_sources),
        "rows_with_own_arabic": int(np.sum(partner == np.arange(len(labels)))),
        "rows_with_same_label_partner": int(np.sum(labels[partner] == labels)),
    }
    return shuffled, summary


def load_gate_weights(source_indices: list[int]) -> tuple[np.ndarray, dict[str, Any]]:
    scores: dict[int, float] = {}
    with QBIC_GATE_SCORES.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            scores[int(row["source_index"])] = float(row["similarity"])
    missing = [index for index in source_indices if index not in scores]
    if missing:
        raise RuntimeError(
            f"Gate scores are missing for {len(missing)} selected records "
            f"(first: {missing[:5]})."
        )
    similarity = np.asarray([scores[index] for index in source_indices], dtype=np.float64)
    low = float(np.percentile(similarity, GATE_LOW_PERCENTILE))
    high = float(np.percentile(similarity, GATE_HIGH_PERCENTILE))
    if not high > low:
        raise RuntimeError("Gate percentiles collapsed; check the similarity scores.")
    weights = np.clip((similarity - low) / (high - low), 0.0, 1.0)
    summary = {
        "scores_sha256": file_sha256(QBIC_GATE_SCORES),
        "similarity_low_threshold": low,
        "similarity_high_threshold": high,
        "mean_weight": float(weights.mean()),
        "zero_weight_rows": int(np.sum(weights == 0.0)),
        "full_weight_rows": int(np.sum(weights == 1.0)),
    }
    return weights.astype(np.float32), summary


def frozen_teacher_probabilities(
    tokenizer: Any, english_premises: list[str], english_hypotheses: list[str]
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = AutoModelForSequenceClassification.from_pretrained(str(BASELINE_MODEL_PATH))
    teacher.to(device)
    teacher.eval()
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(english_premises), TEACHER_BATCH_SIZE):
            encoded = tokenizer(
                english_premises[start : start + TEACHER_BATCH_SIZE],
                english_hypotheses[start : start + TEACHER_BATCH_SIZE],
                truncation=True,
                max_length=MAX_LENGTH,
            )
            features = [
                {key: encoded[key][row] for key in encoded}
                for row in range(len(encoded["input_ids"]))
            ]
            batch = {key: value.to(device) for key, value in collator(features).items()}
            if device.type == "cuda" and not SMOKE_TEST:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = teacher(**batch).logits
            else:
                logits = teacher(**batch).logits
            probabilities = F.softmax(logits.float() / DISTILLATION_TEMPERATURE, dim=-1)
            outputs.append(probabilities.cpu().numpy())
            if (start // TEACHER_BATCH_SIZE) % 200 == 0:
                print(f"  frozen teacher: {start + len(features):,}/{len(english_premises):,}")
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(outputs, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Loss functions and trainer
# ---------------------------------------------------------------------------


def directional_kl(teacher_logits: torch.Tensor, student_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """KL(stopgrad softmax(teacher/T) || softmax(student/T)) * T^2, batch mean.

    Identical to the historical CrossLingualConsistencyTrainer computation.
    """
    teacher = F.softmax(teacher_logits.detach() / temperature, dim=-1)
    student = F.log_softmax(student_logits / temperature, dim=-1)
    return F.kl_div(student, teacher, reduction="batchmean") * (temperature**2)


def kl_from_probabilities(
    target_probabilities: torch.Tensor,
    student_logits: torch.Tensor,
    temperature: float,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-example KL(target || softmax(student/T)), optionally weight-averaged."""
    target = target_probabilities.to(torch.float32)
    log_student = F.log_softmax(student_logits.float() / temperature, dim=-1)
    per_example = (torch.xlogy(target, target) - target * log_student).sum(dim=-1)
    if weights is None:
        reduced = per_example.mean()
    else:
        weights = weights.to(per_example.dtype)
        total = weights.sum()
        reduced = (
            (weights * per_example).sum() / total
            if float(total) > 0.0
            else per_example.sum() * 0.0
        )
    return reduced * (temperature**2)


def symmetric_kl(english_logits: torch.Tensor, arabic_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    log_english = F.log_softmax(english_logits / temperature, dim=-1)
    log_arabic = F.log_softmax(arabic_logits / temperature, dim=-1)
    english_to_arabic = F.kl_div(log_arabic, log_english, log_target=True, reduction="batchmean")
    arabic_to_english = F.kl_div(log_english, log_arabic, log_target=True, reduction="batchmean")
    return 0.5 * (english_to_arabic + arabic_to_english) * (temperature**2)


def arm_loss(
    arm: str,
    labels: torch.Tensor,
    english_logits: torch.Tensor | None,
    arabic_logits: torch.Tensor,
    alpha: float = 0.5,
    weight: float = CONSISTENCY_WEIGHT,
    temperature: float = DISTILLATION_TEMPERATURE,
    teacher_probabilities: torch.Tensor | None = None,
    pair_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    if arm == "ar_ce":
        return F.cross_entropy(arabic_logits, labels)
    if english_logits is None:
        raise ValueError(f"Arm {arm} needs English logits.")
    if arm == "bi_ce":
        return F.cross_entropy(english_logits, labels) + weight * F.cross_entropy(
            arabic_logits, labels
        )
    if arm == "kl_only":
        return weight * directional_kl(english_logits, arabic_logits, temperature)
    if arm == "shuffled_kl":
        return F.cross_entropy(english_logits, labels) + weight * directional_kl(
            english_logits, arabic_logits, temperature
        )
    if arm == "sym_kl":
        return F.cross_entropy(english_logits, labels) + weight * symmetric_kl(
            english_logits, arabic_logits, temperature
        )
    if arm == "frozen_kl":
        if teacher_probabilities is None:
            raise ValueError("frozen_kl needs precomputed teacher probabilities.")
        return F.cross_entropy(english_logits, labels) + weight * kl_from_probabilities(
            teacher_probabilities, arabic_logits, temperature
        )
    if arm == "qbic":
        teacher = F.softmax(english_logits.detach().float() / temperature, dim=-1)
        one_hot = F.one_hot(labels, num_classes=teacher.shape[-1]).to(teacher.dtype)
        target = (1.0 - alpha) * one_hot + alpha * teacher
        return F.cross_entropy(english_logits, labels) + weight * kl_from_probabilities(
            target, arabic_logits, temperature, pair_weights
        )
    raise ValueError(f"Unknown arm: {arm}")


@dataclass
class ArmDataCollator:
    tokenizer: Any

    def __post_init__(self) -> None:
        self.parallel = consistency.ParallelDataCollator(self.tokenizer)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if not features or "en_input_ids" not in features[0]:
            return self.parallel(features)
        extras: dict[str, torch.Tensor] = {}
        if "teacher_probs" in features[0]:
            extras["teacher_probs"] = torch.tensor(
                [list(item["teacher_probs"]) for item in features], dtype=torch.float32
            )
        if "pair_weight" in features[0]:
            extras["pair_weight"] = torch.tensor(
                [float(item["pair_weight"]) for item in features], dtype=torch.float32
            )
        core = [
            {key: value for key, value in item.items() if key not in ("teacher_probs", "pair_weight")}
            for item in features
        ]
        batch = self.parallel(core)
        batch.update(extras)
        return batch


class ArmTrainer(consistency.CrossLingualConsistencyTrainer):
    """Same trainer conventions as the historical run; only the loss changes."""

    arm: str = "bi_ce"
    alpha: float = 0.5

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, SequenceClassifierOutput]:
        del num_items_in_batch
        if "en_input_ids" not in inputs:
            # English validation and Arabic test batches: standard CE branch.
            return super().compute_loss(model, inputs, return_outputs=return_outputs)

        labels = inputs.pop("labels")
        teacher_probabilities = inputs.pop("teacher_probs", None)
        pair_weights = inputs.pop("pair_weight", None)
        english_inputs = {
            key[3:]: value for key, value in inputs.items() if key.startswith("en_")
        }
        arabic_inputs = {
            key[3:]: value for key, value in inputs.items() if key.startswith("ar_")
        }

        english_logits = None
        if self.arm in ARMS_WITH_ENGLISH_FORWARD:
            if self.arm == "kl_only":
                with torch.no_grad():
                    english_logits = model(**english_inputs).logits
            else:
                english_logits = model(**english_inputs).logits
        arabic_logits = model(**arabic_inputs).logits

        loss = arm_loss(
            self.arm,
            labels,
            english_logits,
            arabic_logits,
            alpha=self.alpha,
            teacher_probabilities=teacher_probabilities,
            pair_weights=pair_weights,
        )
        outputs = SequenceClassifierOutput(loss=loss, logits=arabic_logits)
        return (loss, outputs) if return_outputs else loss


def remove_checkpoint_directories() -> float:
    """Delete this run's own checkpoint-<step> folders after a verified success.

    best_model holds the English-validation-selected weights; the checkpoints
    are only needed to resume an interrupted run.
    """
    if not successful_result_exists():
        print("Success marker could not be re-verified; checkpoints were kept.")
        return 0.0
    freed = 0
    output_root = OUTPUT_DIR.resolve()
    for path in sorted(OUTPUT_DIR.glob("checkpoint-*")):
        step = path.name.split("-", 1)[1]
        if not path.is_dir() or not step.isdigit() or path.resolve().parent != output_root:
            continue
        size = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
        try:
            shutil.rmtree(path)
            freed += size
        except OSError as error:
            print(f"Could not remove {path}: {error}")
    return freed / (1024**3)


def prune_optimizer_states() -> float:
    freed = 0
    for path in OUTPUT_DIR.glob("checkpoint-*/optimizer.pt"):
        try:
            freed += path.stat().st_size
            path.unlink()
        except OSError as error:
            print(f"Could not remove {path}: {error}")
    return freed / (1024**3)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    validate_arm_configuration()
    set_seed(SEED)
    validate_matched_hyperparameters()
    require_paths()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    check_historical_runtime()

    parallel = load_from_disk(str(PARALLEL_DATA_PATH))
    parallel_input_fingerprint = getattr(parallel, "_fingerprint", None)
    consistency.validate_parallel_schema(parallel)
    parallel = consistency.select_balanced_parallel_pairs(parallel)
    parallel_subset_fingerprint = getattr(parallel, "_fingerprint", None)
    selected_source_indices = [int(value) for value in parallel["source_index"]]
    selected_indices_hash = integer_sequence_sha256(selected_source_indices)

    expected_examples = SAMPLES_PER_CLASS * len(LABEL_NAMES)
    if len(parallel) != expected_examples:
        raise RuntimeError(
            f"Matched subset has {len(parallel)} rows; expected {expected_examples}."
        )
    if len(set(selected_source_indices)) != expected_examples:
        raise RuntimeError("Matched subset contains duplicate source_index values.")

    zero_shot = load_from_disk(str(ZERO_SHOT_DATA_PATH))
    if "validation" not in zero_shot or "test" not in zero_shot:
        raise ValueError("xnli_zero_shot must contain validation and test splits.")
    validation = zero_shot["validation"]
    arabic_test = zero_shot["test"]
    dataset_provenance = {
        "parallel_input_fingerprint": parallel_input_fingerprint,
        "parallel_subset_fingerprint": parallel_subset_fingerprint,
        "selected_source_indices_sha256": selected_indices_hash,
        "selected_examples": len(parallel),
        "selected_record_content_sha256": records_sha256(
            parallel,
            ("source_index", "source_label", "english_premise", "english_hypothesis",
             "arabic_premise", "arabic_hypothesis"),
        ),
        "english_validation_fingerprint": getattr(validation, "_fingerprint", None),
        "arabic_test_fingerprint": getattr(arabic_test, "_fingerprint", None),
        "english_validation_examples": len(validation),
        "arabic_test_examples": len(arabic_test),
        "english_validation_content_sha256": records_sha256(validation, ("premise", "hypothesis", "label")),
        "arabic_test_content_sha256": records_sha256(arabic_test, ("premise", "hypothesis", "label")),
    }
    ensure_run_manifest(dataset_provenance)
    if successful_result_exists():
        print(f"Completed arm {ARM_TAG} already verified for seed {SEED}.")
        return
    SUCCESS_MARKER.unlink(missing_ok=True)

    if not torch.cuda.is_available() and not SMOKE_TEST:
        raise RuntimeError("A CUDA GPU is required for this training script.")

    print(f"=== Matched adaptation arm: {ARM_TAG} ===")
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    if SMOKE_TEST:
        print("SMOKE TEST MODE: synthetic data, CPU allowed, results are not scientific.")
    print("Objective:", ARM_DESCRIPTIONS[ARM])
    print("Starting model:", BASELINE_MODEL_PATH)
    print("Experiment seed:", SEED)
    print("Fixed data-selection seed:", DATA_SELECTION_SEED)
    print("Checkpoint selection: labeled English validation only")
    print("Final evaluation: Arabic test once after selection")

    labels = np.asarray(parallel["source_label"], dtype=np.int64)
    class_counts = {
        name: int(np.sum(labels == label_id))
        for label_id, name in enumerate(LABEL_NAMES)
    }
    if class_counts != {name: SAMPLES_PER_CLASS for name in LABEL_NAMES}:
        raise RuntimeError(f"Matched subset class counts differ: {class_counts}")

    arm_data_summary: dict[str, Any] = {}
    if ARM == "shuffled_kl":
        parallel, arm_data_summary = apply_within_class_shuffle(parallel)
        print("Within-class Arabic shuffle:", arm_data_summary)

    tokenizer = AutoTokenizer.from_pretrained(str(BASELINE_MODEL_PATH), use_fast=True)

    if ARM == "frozen_kl":
        print("Precomputing frozen-baseline English teacher distributions...")
        teacher_rows = frozen_teacher_probabilities(
            tokenizer,
            list(parallel["english_premise"]),
            list(parallel["english_hypothesis"]),
        )
        teacher_correct = float(np.mean(np.argmax(teacher_rows, axis=1) == labels))
        arm_data_summary = {
            "teacher_probabilities_sha256": float_rows_sha256(teacher_rows),
            "teacher_training_accuracy": teacher_correct,
            "teacher_mean_max_probability": float(teacher_rows.max(axis=1).mean()),
        }
        print("Frozen teacher summary:", arm_data_summary)
        parallel = parallel.add_column("teacher_probs", teacher_rows.tolist())

    if ARM == "qbic" and QBIC_GATE == "scores":
        weights, arm_data_summary = load_gate_weights(selected_source_indices)
        print("Translation-quality gate:", arm_data_summary)
        parallel = parallel.add_column("pair_weight", weights.tolist())

    data_summary = {
        "arm_train_records": len(parallel),
        "parallel_class_counts": class_counts,
        "selected_source_indices_sha256": selected_indices_hash,
        "dataset_provenance": dataset_provenance,
        "arm_data_summary": arm_data_summary,
        "english_validation": len(validation),
        "arabic_test": len(arabic_test),
    }
    print({key: value for key, value in data_summary.items() if key != "dataset_provenance"})
    write_json(RESULTS_DIR / "selected_source_indices.json", selected_source_indices)

    extra_columns = [name for name in ("teacher_probs", "pair_weight") if name in parallel.column_names]

    def tokenize_parallel(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        english = tokenizer(
            batch["english_premise"],
            batch["english_hypothesis"],
            truncation=True,
            max_length=MAX_LENGTH,
        )
        arabic = tokenizer(
            batch["arabic_premise"],
            batch["arabic_hypothesis"],
            truncation=True,
            max_length=MAX_LENGTH,
        )
        encoded = {f"en_{key}": value for key, value in english.items()}
        encoded.update({f"ar_{key}": value for key, value in arabic.items()})
        encoded["labels"] = batch["source_label"]
        for name in extra_columns:
            encoded[name] = batch[name]
        return encoded

    def tokenize_standard(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        encoded = tokenizer(
            batch["premise"],
            batch["hypothesis"],
            truncation=True,
            max_length=MAX_LENGTH,
        )
        encoded["labels"] = batch["label"]
        return encoded

    print("Tokenizing aligned train, English validation, and Arabic test...")
    tokenized_train = parallel.map(
        tokenize_parallel,
        batched=True,
        remove_columns=parallel.column_names,
        desc=f"Tokenizing {ARM_TAG} train",
    )
    tokenized_validation = validation.map(
        tokenize_standard,
        batched=True,
        remove_columns=validation.column_names,
        desc="Tokenizing English validation",
    )
    tokenized_test = arabic_test.map(
        tokenize_standard,
        batched=True,
        remove_columns=arabic_test.column_names,
        desc="Tokenizing Arabic test",
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(BASELINE_MODEL_PATH),
        num_labels=len(LABEL_NAMES),
        id2label={index: name for index, name in enumerate(LABEL_NAMES)},
        label2id={name: index for index, name in enumerate(LABEL_NAMES)},
    )
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    effective_batch = TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
    optimizer_steps = math.ceil(len(tokenized_train) / effective_batch) * NUM_EPOCHS
    warmup_steps = round(optimizer_steps * WARMUP_RATIO)
    print(f"\n=== Arm {ARM_TAG} training plan ===")
    print("Aligned training records:", len(tokenized_train))
    print("Effective batch size:", effective_batch)
    print("Optimizer steps:", optimizer_steps)
    print("Warmup steps:", warmup_steps)

    training_arguments = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=warmup_steps,
        lr_scheduler_type="linear",
        max_grad_norm=1.0,
        bf16=not SMOKE_TEST,
        gradient_checkpointing=True,
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_steps=EVAL_STEPS,
        logging_steps=LOGGING_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        save_total_limit=2,
        report_to="none",
        dataloader_num_workers=0,
        remove_unused_columns=False,
        seed=SEED,
        data_seed=SEED,
    )

    trainer = ArmTrainer(
        model=model,
        args=training_arguments,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_validation,
        data_collator=ArmDataCollator(tokenizer),
        compute_metrics=consistency.compute_metrics,
        processing_class=tokenizer,
    )
    trainer.arm = ARM
    trainer.alpha = QBIC_ALPHA
    loss_runtime = {
        "trainer": "ArmTrainer(CrossLingualConsistencyTrainer)",
        "model_accepts_loss_kwargs": getattr(trainer, "model_accepts_loss_kwargs", None),
        "num_items_in_batch_policy": "ignored, matching historical consistency trainer",
        "accelerate": importlib.metadata.version("accelerate"),
    }
    print("Matched loss implementation:", loss_runtime)

    last_checkpoint = consistency.last_complete_checkpoint(OUTPUT_DIR)
    if last_checkpoint:
        print("Resuming automatically from:", last_checkpoint)
    else:
        print(f"Starting arm {ARM_TAG} from the baseline...")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)

    print("\nEvaluating the selected model once on Arabic test...")
    test_output = trainer.predict(tokenized_test, metric_key_prefix="test")
    logits = np.asarray(test_output.predictions)
    gold = np.asarray(test_output.label_ids, dtype=np.int64)
    predictions = np.argmax(logits, axis=-1)
    probabilities = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1).numpy()
    peak_gpu_memory_gb = (
        torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    )

    report = classification_report(
        gold,
        predictions,
        labels=list(range(len(LABEL_NAMES))),
        target_names=LABEL_NAMES,
        output_dict=True,
        digits=6,
        zero_division=0,
    )
    matrix = confusion_matrix(gold, predictions, labels=list(range(len(LABEL_NAMES))))
    test_metrics = dict(test_output.metrics)
    test_metrics.update(
        {
            "method": METHOD_NAME,
            "arm": ARM,
            "arm_tag": ARM_TAG,
            "experiment_seed": SEED,
            "data_selection_seed": DATA_SELECTION_SEED,
            "selected_source_indices_sha256": selected_indices_hash,
            "peak_gpu_memory_gb": peak_gpu_memory_gb,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_english_validation_accuracy": trainer.state.best_metric,
            "smoke_test": SMOKE_TEST,
        }
    )

    trainer.save_model(str(BEST_MODEL_DIR))
    tokenizer.save_pretrained(str(BEST_MODEL_DIR))
    trainer.save_state()
    write_json(RESULTS_DIR / "arabic_test_metrics.json", test_metrics)
    write_json(RESULTS_DIR / "arabic_classification_report.json", report)
    write_json(RESULTS_DIR / "training_metrics.json", train_result.metrics)
    write_json(RESULTS_DIR / "trainer_log_history.json", trainer.state.log_history)
    write_json(RESULTS_DIR / "data_summary.json", data_summary)
    write_json(
        RESULTS_DIR / "experiment_config.json",
        {
            "method": METHOD_NAME,
            "arm": arm_configuration(),
            "objective": ARM_DESCRIPTIONS[ARM],
            "loss_runtime": loss_runtime,
            "matched_against": "cross_lingual_consistency_distillation",
            "seed": SEED,
            "data_selection_seed": DATA_SELECTION_SEED,
            "selected_source_indices_sha256": selected_indices_hash,
            "samples_per_class": SAMPLES_PER_CLASS,
            "max_length": MAX_LENGTH,
            "effective_batch_size": effective_batch,
            "optimizer_steps": optimizer_steps,
            "learning_rate": LEARNING_RATE,
            "epochs": NUM_EPOCHS,
            "model_selection": "English validation accuracy only",
            "final_evaluation": "Arabic test once after selection",
            "arabic_gold_labels_loaded": False,
            "smoke_test": SMOKE_TEST,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
    )
    save_predictions(
        RESULTS_DIR / "arabic_test_predictions.csv",
        gold,
        predictions,
        probabilities,
    )
    with (RESULTS_DIR / "arabic_confusion_matrix.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["gold/predicted", *LABEL_NAMES])
        for label_name, row in zip(LABEL_NAMES, matrix):
            writer.writerow([label_name, *row.tolist()])

    references = {
        "baseline_same_seed": load_metrics(BASELINE_METRICS_PATH),
        "parallel_consistency_same_seed": load_metrics(CONSISTENCY_METRICS_PATH),
        "english_control_same_seed": load_metrics(CONTROL_METRICS_PATH),
    }
    arm_accuracy = float(test_metrics["test_accuracy"])
    arm_macro_f1 = float(test_metrics["test_macro_f1"])
    comparison: dict[str, dict[str, float]] = {}
    for name, metrics in references.items():
        if "accuracy" in metrics and "macro_f1" in metrics:
            comparison[name] = {
                "arm_minus_reference_accuracy": arm_accuracy - metrics["accuracy"],
                "arm_minus_reference_macro_f1": arm_macro_f1 - metrics["macro_f1"],
            }
    write_json(RESULTS_DIR / "reference_comparison.json", comparison)
    write_success_marker()

    if not KEEP_CHECKPOINTS:
        freed = remove_checkpoint_directories()
        if freed > 0:
            print(f"Removed redundant checkpoint folders after verification: {freed:.2f} GB")
    elif not KEEP_OPTIMIZER:
        freed = prune_optimizer_states()
        if freed > 0:
            print(f"Removed checkpoint optimizer states after verification: {freed:.2f} GB")

    print(f"\n=== Arm {ARM_TAG}: final Arabic result ===")
    print(f"Arm accuracy: {arm_accuracy:.4f}")
    print(f"Arm Macro-F1: {arm_macro_f1:.4f}")
    for name, changes in comparison.items():
        print(f"Accuracy change vs {name}: {changes['arm_minus_reference_accuracy']:+.4f}")
        print(f"Macro-F1 change vs {name}: {changes['arm_minus_reference_macro_f1']:+.4f}")
    print(f"Best English validation accuracy: {float(trainer.state.best_metric):.4f}")
    print(f"Peak GPU memory: {peak_gpu_memory_gb:.2f} GB")
    print("Best checkpoint:", trainer.state.best_model_checkpoint)
    print("Saved model:", BEST_MODEL_DIR)
    print("Saved results:", RESULTS_DIR)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
