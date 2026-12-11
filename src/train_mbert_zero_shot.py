"""Strict zero-shot mBERT baseline with exactly the historical XLM-R baseline recipe.

This wrapper imports the unchanged ``train_xlmr_zero_shot.py`` and only replaces
the model name, the method name, and the output folders. Everything else (data,
2 epochs on English XNLI train, lr 2e-5, batch 8 x 2, BF16, evaluation and saving
every 4,000 steps, selection by English validation accuracy, one Arabic test
evaluation, manifests, resume, and success marker) is the historical code path.

Published reference point: mBERT zero-shot Arabic XNLI = 64.3 (XTREME, Hu et al., 2020).

Usage (PowerShell, from the project root, GPU free; about 2 hours):
    & $py .\\src\\train_mbert_zero_shot.py
Environment: EXPERIMENT_SEED (default 42), MBERT_MODEL_NAME
(default google-bert/bert-base-multilingual-cased).
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import train_xlmr_zero_shot as baseline

MODEL_NAME = os.environ.get("MBERT_MODEL_NAME", "google-bert/bert-base-multilingual-cased")
METHOD_NAME = "strict_zero_shot_mbert"


def configure() -> None:
    run_suffix = baseline.RUN_SUFFIX
    baseline.MODEL_NAME = MODEL_NAME
    baseline.METHOD_NAME = METHOD_NAME
    baseline.OUTPUT_DIR = baseline.project_path("MBERT_OUTPUT_DIR", f"models/mbert_zero_shot_baseline{run_suffix}")
    baseline.RESULTS_DIR = baseline.project_path("MBERT_RESULTS_DIR", f"results/mbert_zero_shot_baseline{run_suffix}")
    baseline.BEST_MODEL_DIR = baseline.OUTPUT_DIR / "best_model"
    baseline.RUN_MANIFEST = baseline.OUTPUT_DIR / "run_manifest.json"
    baseline.SUCCESS_MARKER = baseline.RESULTS_DIR / "run_complete.json"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    configure()
    baseline.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    wrapper_record = {
        "wrapper": Path(__file__).name,
        "wrapper_sha256": file_sha256(Path(__file__).resolve()),
        "wrapped_script": Path(baseline.__file__).name,
        "wrapped_script_sha256": file_sha256(Path(baseline.__file__).resolve()),
        "model_name": MODEL_NAME,
        "method": METHOD_NAME,
        "seed": baseline.SEED,
        "recipe": "identical to the strict zero-shot XLM-R baseline except the model",
        "launched_utc": datetime.now(timezone.utc).isoformat(),
    }
    (baseline.RESULTS_DIR / "wrapper_provenance.json").write_text(
        json.dumps(wrapper_record, indent=2), encoding="utf-8"
    )
    print(f"mBERT zero-shot baseline: {MODEL_NAME} (historical XLM-R recipe)")
    baseline.main()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
