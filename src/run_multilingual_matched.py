"""Matched-budget study on more XNLI languages: queue, run, resume, and summarize.

For each language X (data from prepare_multilingual_xnli.py) and each seed:
  * zero-shot baseline (shared English model of that seed) evaluated on X test
  * English-only control (shared, when X uses the same records as Arabic) on X test
  * trained arms, all with the unchanged train_parallel_arm.py and the Arabic
    protocol (same start checkpoint, subset, schedule, selection on English dev):
      consistency  = PARALLEL_ARM=qbic, QBIC_ALPHA=1.0, QBIC_GATE=off
                     (identical loss to the historical CE + KL(stopgrad en || X))
      ar_ce        = CE on the X translation only (translate-train)
      bi_ce        = CE(en) + CE(X)
      shuffled_kl  = consistency with X partner from another same-label record
Runs are ordered seed-first, so after the first seed every language has one
complete row. Completed runs are verified and skipped; interrupted runs resume.

Outputs: models/multilingual/<x>/..., results/multilingual/<x>/...,
results/multilingual/summary.md and summary.csv (rewritten after every run).
Files keep the historical names (arabic_test_*.csv/json) for code compatibility;
in results/multilingual/<x>/ they hold language X test results.

Usage (PowerShell, from the project root):
    & $py .\\src\\run_multilingual_matched.py --preflight
    & $py .\\src\\run_multilingual_matched.py
    & $py .\\src\\run_multilingual_matched.py --summary-only
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any

import run_parallel_arm_multiseed as arm_runner

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
ARM_SCRIPT = SCRIPT_DIR / "train_parallel_arm.py"
LABEL_NAMES = ["entailment", "neutral", "contradiction"]
ARMS = {
    "consistency": {"PARALLEL_ARM": "qbic", "QBIC_ALPHA": "1.0", "QBIC_GATE": "off", "tag": "qbic_a100_gateoff"},
    "ar_ce": {"PARALLEL_ARM": "ar_ce", "tag": "ar_ce"},
    "bi_ce": {"PARALLEL_ARM": "bi_ce", "tag": "bi_ce"},
    "shuffled_kl": {"PARALLEL_ARM": "shuffled_kl", "tag": "shuffled_kl"},
}
DISPLAY = {
    "baseline": "Zero-shot baseline",
    "english_control": "English-only control",
    "consistency": "Consistency (CE+KL)",
    "ar_ce": "Translate-train (target CE)",
    "bi_ce": "Bilingual CE",
    "shuffled_kl": "Consistency, shuffled partner",
}


def suffix(seed: int) -> str:
    return "" if seed == 42 else f"_seed{seed}"


def language_root(code: str, kind: str) -> Path:
    return PROJECT_ROOT / kind / "multilingual" / code


def run_dir(code: str, method: str, seed: int) -> Path:
    if method == "baseline":
        name = f"xlmr_zero_shot_baseline{suffix(seed)}"
    elif method == "english_control":
        name = f"xlmr_parallel_english_control{suffix(seed)}"
    else:
        name = f"xlmr_parallel_arm_{ARMS[method]['tag']}{suffix(seed)}"
    return language_root(code, "results") / name


def data_summary(code: str) -> dict[str, Any]:
    path = language_root(code, "results") / "data_summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"Run prepare_multilingual_xnli.py first: {path} is missing.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_test(code: str) -> Any:
    from datasets import load_from_disk

    return load_from_disk(str(PROJECT_ROOT / f"data/processed/xnli_zero_shot_{code}"))["test"]


def evaluate_shared(code: str, method: str, seed: int) -> None:
    """Evaluate a shared English-trained model (baseline or control) on X test."""
    import evaluate_saved_models as evaluator

    destination = run_dir(code, method, seed)
    metrics_path = destination / "arabic_test_metrics.json"
    if metrics_path.is_file():
        return
    folder = ("xlmr_zero_shot_baseline" if method == "baseline" else "xlmr_parallel_english_control") + suffix(seed)
    model_dir = PROJECT_ROOT / "models" / folder / "best_model"
    if not (model_dir / "config.json").is_file():
        print(f"[skip] {method} seed {seed}: no model at {model_dir.relative_to(PROJECT_ROOT)}")
        return
    test = load_test(code)
    logits = evaluator.predict_logits(model_dir, method, {"test": test})["test"]
    gold = [int(value) for value in test["label"]]
    import numpy as np

    gold_array = np.asarray(gold)
    metrics = evaluator.classification_metrics(logits, gold_array)
    probabilities = evaluator.softmax(logits)
    predicted = probabilities.argmax(axis=1)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "arabic_test_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["example_index", "premise", "hypothesis", "gold_label_id", "predicted_label_id",
                         "prob_entailment", "prob_neutral", "prob_contradiction", "correct"])
        for index, (premise, hypothesis) in enumerate(zip(test["premise"], test["hypothesis"])):
            writer.writerow([index, premise, hypothesis, gold[index], int(predicted[index]),
                             *[float(value) for value in probabilities[index]], int(predicted[index] == gold[index])])
    payload = {
        "test_accuracy": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"],
        "test_weighted_f1": metrics["weighted_f1"],
        "test_nll": metrics["nll"],
        "test_ece_15": metrics["ece_15"],
        "method": "strict_zero_shot_baseline" if method == "baseline" else "matched_english_only_continued_training",
        "experiment_seed": seed,
        "test_language": code,
        "model_dir": str(model_dir.relative_to(PROJECT_ROOT)),
        "note": "shared English-trained model evaluated on this language's XNLI test",
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[{code}] {method} seed {seed}: accuracy {metrics['accuracy']:.4f}")


def train_arm(code: str, arm: str, seed: int) -> None:
    settings = ARMS[arm]
    environment = os.environ.copy()
    for key in ("QBIC_ALPHA", "QBIC_GATE"):
        environment.pop(key, None)
    environment.update({key: value for key, value in settings.items() if key != "tag"})
    output_dir = language_root(code, "models") / f"xlmr_parallel_arm_{settings['tag']}{suffix(seed)}"
    results_dir = run_dir(code, arm, seed)
    environment.update({
        "EXPERIMENT_SEED": str(seed),
        "DATA_SELECTION_SEED": "42",
        "BASELINE_MODEL_PATH": str(PROJECT_ROOT / f"models/xlmr_zero_shot_baseline{suffix(seed)}/best_model"),
        "BASELINE_METRICS_PATH": str(run_dir(code, "baseline", seed) / "arabic_test_metrics.json"),
        "CONSISTENCY_METRICS_PATH": str(run_dir(code, "consistency", seed) / "arabic_test_metrics.json"),
        "CONTROL_METRICS_PATH": str(run_dir(code, "english_control", seed) / "arabic_test_metrics.json"),
        "PARALLEL_DATA_PATH": str(PROJECT_ROOT / f"data/processed/xnli_en_{code}_parallel"),
        "ZERO_SHOT_DATA_PATH": str(PROJECT_ROOT / f"data/processed/xnli_zero_shot_{code}"),
        "ARM_OUTPUT_DIR": str(output_dir),
        "ARM_RESULTS_DIR": str(results_dir),
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    marker = results_dir / "run_complete.json"
    if marker.is_file():
        print(f"[done] {code} {arm} seed {seed}")
        return
    print("\n" + "=" * 78)
    print(f"Training {code} | {arm} | seed {seed}", flush=True)
    arm_runner.run_and_tee([sys.executable, str(ARM_SCRIPT)], environment,
                           results_dir / "console.log", f"lang={code} | arm={arm} | seed={seed}")


def read_accuracy(path: Path) -> float | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    value = payload.get("test_accuracy")
    return None if value is None else float(value)


def paired_t(differences: list[float]) -> tuple[float, float] | None:
    if len(differences) < 2:
        return None
    sd = statistics.stdev(differences)
    if sd == 0:
        return None
    t_value = statistics.mean(differences) / (sd / math.sqrt(len(differences)))
    try:
        from scipy.stats import t as student_t

        return t_value, float(2 * student_t.sf(abs(t_value), len(differences) - 1))
    except ImportError:
        return t_value, float("nan")


def write_summary(languages: list[str], seeds: list[int]) -> None:
    methods = ["baseline", "english_control", "consistency", "ar_ce", "bi_ce", "shuffled_kl"]
    rows = []
    lines = ["# Matched-budget study across XNLI languages", "",
             "Accuracy (%) on each language's XNLI test; mean +/- SD over completed seeds; "
             "differences are paired within seed (method - consistency).", ""]
    for code in ["ar", *languages]:
        lines += [f"## {code}", "", "| Method | Seeds | Accuracy | Per seed | Minus consistency | paired t p |",
                  "|---|---:|---:|---|---:|---:|"]
        per_method: dict[str, dict[int, float]] = {}
        for method in methods:
            values: dict[int, float] = {}
            for seed in seeds:
                if code == "ar":
                    folder = {
                        "baseline": f"xlmr_zero_shot_baseline{suffix(seed)}",
                        "english_control": f"xlmr_parallel_english_control{suffix(seed)}",
                        "consistency": f"xlmr_parallel_consistency{suffix(seed)}",
                    }.get(method, f"xlmr_parallel_arm_{ARMS.get(method, {}).get('tag', '')}{suffix(seed)}")
                    path = PROJECT_ROOT / "results" / folder / "arabic_test_metrics.json"
                    if method not in ("baseline", "english_control", "consistency") and not (
                        PROJECT_ROOT / "results" / folder / "run_complete.json").is_file():
                        continue
                else:
                    path = run_dir(code, method, seed) / "arabic_test_metrics.json"
                    if method in ARMS and not (run_dir(code, method, seed) / "run_complete.json").is_file():
                        continue
                accuracy = read_accuracy(path)
                if accuracy is not None:
                    values[seed] = accuracy
            per_method[method] = values
        reference = per_method.get("consistency", {})
        for method in methods:
            values = per_method[method]
            if not values:
                continue
            ordered = [values[s] for s in seeds if s in values]
            mean = statistics.mean(ordered)
            sd = statistics.stdev(ordered) if len(ordered) > 1 else 0.0
            common = [s for s in seeds if s in values and s in reference]
            diff_text, p_text = "", ""
            if method != "consistency" and common:
                differences = [values[s] - reference[s] for s in common]
                diff_mean = statistics.mean(differences)
                diff_text = f"{100 * diff_mean:+.2f}"
                if len(differences) > 1:
                    diff_text += f" +/- {100 * statistics.stdev(differences):.2f}"
                result = paired_t(differences)
                if result:
                    p_text = f"{result[1]:.3f}"
            per_seed = " / ".join(f"{100 * values[s]:.2f}" for s in seeds if s in values)
            lines.append(f"| {DISPLAY[method]} | {len(ordered)} | {100 * mean:.2f} +/- {100 * sd:.2f} | "
                         f"{per_seed} | {diff_text} | {p_text} |")
            rows.append({"language": code, "method": method, "seeds": len(ordered),
                         "mean_accuracy": mean, "sd": sd,
                         **{f"seed_{s}": values.get(s) for s in seeds}})
        lines.append("")
    lines.append("Arabic rows use the original Arabic runs (consistency = historical script). "
                 "Other languages use consistency = qbic alpha 1, gate off (identical loss).")
    root = PROJECT_ROOT / "results/multilingual"
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if rows:
        with (root / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Matched-budget study on more XNLI languages.")
    parser.add_argument("--languages", default="sw,hi,zh,de")
    parser.add_argument("--seeds", default="42,13,100")
    parser.add_argument("--arms", default="consistency,ar_ce,bi_ce,shuffled_kl")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    languages = [code.strip() for code in args.languages.split(",") if code.strip()]
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    arms = [value.strip() for value in args.arms.split(",") if value.strip()]
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        raise ValueError(f"Unknown arms: {unknown}; choose from {list(ARMS)}")
    if args.summary_only:
        write_summary(languages, seeds)
        return

    for code in languages:
        summary = data_summary(code)
        for name in (f"xnli_en_{code}_parallel", f"xnli_zero_shot_{code}"):
            if not (PROJECT_ROOT / "data/processed" / name).exists():
                raise FileNotFoundError(f"Missing data/processed/{name}; run prepare_multilingual_xnli.py.")
        print(f"[{code}] records {summary['records_kept']:,}; same records as Arabic: "
              f"{summary['same_records_as_arabic_study']}")
    for seed in seeds:
        if not (PROJECT_ROOT / f"models/xlmr_zero_shot_baseline{suffix(seed)}/best_model/config.json").is_file():
            raise FileNotFoundError(f"Baseline model for seed {seed} is missing.")
    total = len(languages) * len(seeds) * len(arms)
    print(f"Planned training runs: {total} ({len(languages)} languages x {len(seeds)} seeds x {len(arms)} arms)")
    if args.preflight:
        print("Preflight passed; no training started.")
        return

    print("\nEvaluating shared English-trained models on each language...")
    for code in languages:
        shared_control = data_summary(code)["same_records_as_arabic_study"]
        for seed in seeds:
            evaluate_shared(code, "baseline", seed)
            if shared_control:
                evaluate_shared(code, "english_control", seed)
    write_summary(languages, seeds)

    for seed in seeds:
        for code in languages:
            for arm in arms:
                train_arm(code, arm, seed)
                write_summary(languages, seeds)
    print("\nAll planned runs are complete.")


if __name__ == "__main__":
    main()
