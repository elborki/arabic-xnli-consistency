"""Hyperparameter sensitivity: is consistency just under-tuned relative to translate-train?

Runs, for each language and seed, extra configurations with the matched protocol
(train_parallel_arm_hparam.py). Default grid (seed 42, languages ar and sw):
    consistency: lambda in {0.5, 2, 4} at lr 5e-6, and lambda 1 at lr 1e-5
    translate-train (ar_ce): lr 1e-5
The default configurations (lambda 1, lr 5e-6) already exist from the main runs.
Selection rule for the paper: within each method, choose the configuration with
the best English-validation accuracy (no target-language labels), then compare
the selected methods on the target test.

Outputs: results/hparam_sensitivity/<lang>/<config>/ and
results/hparam_sensitivity/summary.md (rewritten after every run).

Usage (PowerShell, from the project root):
    & $py .\\src\\run_hparam_sensitivity.py
    & $py .\\src\\run_hparam_sensitivity.py --languages ar,sw,zh --seeds 42
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import run_parallel_arm_multiseed as arm_runner

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
WRAPPER = SCRIPT_DIR / "train_parallel_arm_hparam.py"
CONSISTENCY = {"PARALLEL_ARM": "qbic", "QBIC_ALPHA": "1.0", "QBIC_GATE": "off"}
TRANSLATE_TRAIN = {"PARALLEL_ARM": "ar_ce"}
GRID = [
    ("consistency", "0.5", "5e-6"),
    ("consistency", "2", "5e-6"),
    ("consistency", "4", "5e-6"),
    ("consistency", "1", "1e-5"),
    ("ar_ce", "1", "1e-5"),
]


def suffix(seed: int) -> str:
    return "" if seed == 42 else f"_seed{seed}"


def config_name(method: str, lam: str, lr: str) -> str:
    return f"{method}_lam{float(lam):g}_lr{float(lr):g}"


def data_paths(code: str) -> dict[str, str]:
    if code == "ar":
        return {"PARALLEL_DATA_PATH": str(PROJECT_ROOT / "data/processed/xnli_en_ar_parallel"),
                "ZERO_SHOT_DATA_PATH": str(PROJECT_ROOT / "data/processed/xnli_zero_shot")}
    return {"PARALLEL_DATA_PATH": str(PROJECT_ROOT / f"data/processed/xnli_en_{code}_parallel"),
            "ZERO_SHOT_DATA_PATH": str(PROJECT_ROOT / f"data/processed/xnli_zero_shot_{code}")}


def default_run(code: str, method: str, seed: int) -> Path:
    """Main-run results for the default configuration (lambda 1, lr 5e-6)."""
    if code == "ar":
        folder = (f"xlmr_parallel_consistency{suffix(seed)}" if method == "consistency"
                  else f"xlmr_parallel_arm_ar_ce{suffix(seed)}")
        return PROJECT_ROOT / "results" / folder
    tag = "qbic_a100_gateoff" if method == "consistency" else "ar_ce"
    return PROJECT_ROOT / "results/multilingual" / code / f"xlmr_parallel_arm_{tag}{suffix(seed)}"


def run(code: str, method: str, lam: str, lr: str, seed: int) -> None:
    name = config_name(method, lam, lr) + suffix(seed)
    results_dir = PROJECT_ROOT / "results/hparam_sensitivity" / code / name
    if (results_dir / "run_complete.json").is_file():
        print(f"[done] {code} {name}")
        return
    environment = os.environ.copy()
    for key in ("QBIC_ALPHA", "QBIC_GATE"):
        environment.pop(key, None)
    environment.update(CONSISTENCY if method == "consistency" else TRANSLATE_TRAIN)
    environment.update(data_paths(code))
    environment.update({
        "ARM_LAMBDA": lam,
        "ARM_LR": lr,
        "EXPERIMENT_SEED": str(seed),
        "DATA_SELECTION_SEED": "42",
        "BASELINE_MODEL_PATH": str(PROJECT_ROOT / f"models/xlmr_zero_shot_baseline{suffix(seed)}/best_model"),
        "BASELINE_METRICS_PATH": str(PROJECT_ROOT / "results/_none.json"),
        "CONSISTENCY_METRICS_PATH": str(default_run(code, "consistency", seed) / "arabic_test_metrics.json"),
        "CONTROL_METRICS_PATH": str(PROJECT_ROOT / "results/_none.json"),
        "ARM_OUTPUT_DIR": str(PROJECT_ROOT / "models/hparam_sensitivity" / code / name),
        "ARM_RESULTS_DIR": str(results_dir),
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    print("\n" + "=" * 78)
    print(f"Sensitivity {code} | {name}", flush=True)
    arm_runner.run_and_tee([sys.executable, str(WRAPPER)], environment, results_dir / "console.log",
                           f"lang={code} | {name}")


def read(path: Path) -> tuple[float, float] | None:
    metrics = path / "arabic_test_metrics.json"
    if not metrics.is_file():
        return None
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    return float(payload["test_accuracy"]), float(payload.get("best_english_validation_accuracy") or 0.0)


def write_summary(languages: list[str], seeds: list[int]) -> None:
    lines = ["# Hyperparameter sensitivity (matched protocol)", "",
             "Selection uses English validation accuracy only; target test shown for reference.", ""]
    for code in languages:
        for seed in seeds:
            lines += [f"## {code}, seed {seed}", "", "| Method | lambda | lr | English dev | Target test |",
                      "|---|---:|---:|---:|---:|"]
            entries = []
            for method in ("consistency", "ar_ce"):
                default = read(default_run(code, method, seed))
                if default:
                    entries.append((method, "1", "5e-6", *default[::-1]))
            for method, lam, lr in GRID:
                value = read(PROJECT_ROOT / "results/hparam_sensitivity" / code / (config_name(method, lam, lr) + suffix(seed)))
                if value:
                    entries.append((method, lam, lr, value[1], value[0]))
            for method, lam, lr, dev, test in entries:
                lines.append(f"| {method} | {lam} | {lr} | {100 * dev:.2f} | {100 * test:.2f} |")
            for method in ("consistency", "ar_ce"):
                candidates = [e for e in entries if e[0] == method]
                if candidates:
                    best = max(candidates, key=lambda e: e[3])
                    lines.append(f"\nSelected by English dev for {method}: lambda {best[1]}, lr {best[2]} "
                                 f"-> target test {100 * best[4]:.2f}")
            lines.append("")
    out = PROJECT_ROOT / "results/hparam_sensitivity/summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Hyperparameter sensitivity for consistency vs translate-train.")
    parser.add_argument("--languages", default="ar,sw")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    languages = [c.strip() for c in args.languages.split(",") if c.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not args.summary_only:
        for seed in seeds:
            for code in languages:
                for method, lam, lr in GRID:
                    run(code, method, lam, lr, seed)
                    write_summary(languages, seeds)
    write_summary(languages, seeds)


if __name__ == "__main__":
    main()
