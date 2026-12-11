"""Second wave for the paper: a second encoder (mBERT) and a data-size curve (XLM-R).

All training uses the unchanged train_parallel_arm.py (matched protocol: same start
checkpoint per seed, same pair subset, 6,606 optimizer steps, selection on English
dev, one Arabic test evaluation). Runs are queued by priority and seed-first, so
partial results are already usable; completed runs are verified and skipped, and an
interrupted run resumes from its last checkpoint when the queue is restarted.

Phase 1 (per seed): teacher predictions of the XLM-R baseline; mBERT zero-shot
         baseline (only if missing, same recipe as the existing seed-42 mBERT run);
         teacher predictions of the mBERT baseline; mBERT consistency and
         translate-train on Arabic.
Phase 2 (per seed): XLM-R data-size curve on Arabic, consistency and translate-train
         at 13,212 / 26,424 / 52,848 pairs with the same 6,606 steps (the
         105,696-pair point is the existing main runs).
Phase 3 (per seed): mBERT bilingual CE and shuffled-partner consistency.

Consistency = PARALLEL_ARM=qbic, QBIC_ALPHA=1.0, QBIC_GATE=off (identical loss to the
historical CE + KL(stopgrad en || ar)), as in the multilingual study.

Disk: data-size runs keep only predictions and metrics; their saved model is deleted
after the run is verified (use --keep-datasize-models to keep them). For mBERT
baselines trained by this queue, the two intermediate checkpoints are deleted after
verification (best_model is kept). Nothing else is ever deleted. A run is not started
when free disk is below 8 GB.

Outputs: results/second_encoder/mbert/, results/data_size/ar/, results/teacher_predictions/,
and results/second_wave/summary.md (rewritten after every run).

Usage (PowerShell, from the project root):
    & $py .\\src\\run_second_wave.py --preflight
    & $py .\\src\\run_second_wave.py
    & $py .\\src\\run_second_wave.py --summary-only
Options: --seeds 42,13,100  --phases 1,2,3  --sizes 13212,26424,52848  --keep-datasize-models
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import run_parallel_arm_multiseed as arm_runner

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
ARM_SCRIPT = SCRIPT_DIR / "train_parallel_arm.py"
DATASIZE_SCRIPT = SCRIPT_DIR / "train_parallel_arm_datasize.py"
MBERT_BASELINE_SCRIPT = Path(os.environ.get("SECOND_WAVE_MBERT_BASELINE_SCRIPT", SCRIPT_DIR / "train_mbert_zero_shot.py"))
TEACHER_SCRIPT = SCRIPT_DIR / "dump_teacher_predictions.py"
ARMS = {
    "consistency": {"PARALLEL_ARM": "qbic", "QBIC_ALPHA": "1.0", "QBIC_GATE": "off"},
    "ar_ce": {"PARALLEL_ARM": "ar_ce"},
    "bi_ce": {"PARALLEL_ARM": "bi_ce"},
    "shuffled_kl": {"PARALLEL_ARM": "shuffled_kl"},
}
DISPLAY = {"baseline": "Zero-shot baseline", "consistency": "Consistency (CE+KL)",
           "ar_ce": "Translate-train (Arabic CE)", "bi_ce": "Bilingual CE", "shuffled_kl": "Shuffled partner"}
FULL_PER_CLASS = 35_232
MIN_FREE_GB = 8.0
TEST_ROWS = int(os.environ.get("SECOND_WAVE_TEST_ROWS", "5010"))
SMOKE = os.environ.get("ARM_SMOKE_TEST", "0") == "1"
SUMMARY_DIR = PROJECT_ROOT / "results/second_wave"


def suffix(seed: int) -> str:
    return "" if seed == 42 else f"_seed{seed}"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def free_gb() -> float:
    return shutil.disk_usage(PROJECT_ROOT).free / 1024**3


def require_disk(label: str) -> None:
    if SMOKE:
        return
    free = free_gb()
    if free < MIN_FREE_GB:
        raise RuntimeError(f"Only {free:.1f} GB free before {label}; need at least {MIN_FREE_GB} GB. "
                           "Free some space and restart the queue (completed runs are skipped).")


def base_env() -> dict[str, str]:
    environment = os.environ.copy()
    for key in ("QBIC_ALPHA", "QBIC_GATE", "PARALLEL_ARM", "ARM_PAIRS_PER_CLASS"):
        environment.pop(key, None)
    environment.update({"DATA_SELECTION_SEED": "42", "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1",
                        "TOKENIZERS_PARALLELISM": "false"})
    return environment


# ---------------------------------------------------------------- paths
def xlmr_baseline_model(seed: int) -> Path:
    return PROJECT_ROOT / f"models/xlmr_zero_shot_baseline{suffix(seed)}/best_model"


def mbert_baseline_model(seed: int) -> Path:
    return PROJECT_ROOT / f"models/mbert_zero_shot_baseline{suffix(seed)}/best_model"


def mbert_baseline_results(seed: int) -> Path:
    return PROJECT_ROOT / f"results/mbert_zero_shot_baseline{suffix(seed)}"


def mbert_run(arm: str, seed: int, kind: str) -> Path:
    return PROJECT_ROOT / kind / "second_encoder/mbert" / f"{arm}{suffix(seed)}"


def size_run(arm: str, pairs: int, seed: int, kind: str) -> Path:
    return PROJECT_ROOT / kind / "data_size/ar" / f"{arm}_n{pairs}{suffix(seed)}"


def created_marker(name: str) -> Path:
    return SUMMARY_DIR / "created" / f"{name}.json"


# ---------------------------------------------------------------- verification
def predictions_ok(results_dir: Path) -> bool:
    path = results_dir / "arabic_test_predictions.csv"
    if not path.is_file():
        return False
    with path.open(encoding="utf-8-sig") as handle:
        return sum(1 for _ in handle) - 1 == TEST_ROWS


def run_ok(results_dir: Path) -> bool:
    return ((results_dir / "run_complete.json").is_file() and (results_dir / "arabic_test_metrics.json").is_file()
            and predictions_ok(results_dir))


def weights_ok(model_dir: Path) -> bool:
    minimum = 1 if SMOKE else 100 * 1024**2
    weights = [*model_dir.glob("*.safetensors"), *model_dir.glob("pytorch_model*.bin")]
    return (model_dir / "config.json").is_file() and any(p.stat().st_size >= minimum for p in weights)


# ---------------------------------------------------------------- steps
def teacher_dump(model_dir: Path, name: str) -> None:
    out = PROJECT_ROOT / "results/teacher_predictions" / f"{name}_summary.json"
    if out.is_file():
        print(f"[done] teacher predictions {name}")
        return
    if not weights_ok(model_dir):
        print(f"[skip] teacher predictions {name}: model not found at {model_dir}")
        return
    require_disk(f"teacher predictions {name}")
    print("\n" + "=" * 78 + f"\nTeacher predictions: {name}", flush=True)
    arm_runner.run_and_tee([sys.executable, str(TEACHER_SCRIPT), "--model", str(model_dir), "--name", name],
                           base_env(), PROJECT_ROOT / "results/teacher_predictions" / f"{name}_console.log",
                           f"teacher {name}")


def mbert_baseline(seed: int) -> None:
    results = mbert_baseline_results(seed)
    if (results / "run_complete.json").is_file() and weights_ok(mbert_baseline_model(seed)):
        print(f"[done] mBERT baseline seed {seed}")
    else:
        require_disk(f"mBERT baseline seed {seed}")
        marker = created_marker(f"mbert_baseline{suffix(seed)}")
        marker.parent.mkdir(parents=True, exist_ok=True)
        if not marker.is_file():
            marker.write_text(json.dumps({"created_by": "run_second_wave.py", "utc": utc_now()}), encoding="utf-8")
        environment = base_env()
        environment["EXPERIMENT_SEED"] = str(seed)
        print("\n" + "=" * 78 + f"\nmBERT zero-shot baseline | seed {seed}", flush=True)
        arm_runner.run_and_tee([sys.executable, str(MBERT_BASELINE_SCRIPT)], environment,
                               results / "console.log", f"mbert baseline seed={seed}")
        if not (results / "run_complete.json").is_file():
            raise RuntimeError(f"mBERT baseline seed {seed} finished without a success marker.")
    remove_baseline_checkpoints(seed)


def remove_baseline_checkpoints(seed: int) -> None:
    """Delete intermediate checkpoints only for baselines this queue trained, after verification."""
    if not created_marker(f"mbert_baseline{suffix(seed)}").is_file():
        return
    output = mbert_baseline_model(seed).parent
    if not ((mbert_baseline_results(seed) / "run_complete.json").is_file() and weights_ok(output / "best_model")):
        return
    freed = 0
    for checkpoint in sorted(output.glob("checkpoint-*")):
        if checkpoint.is_dir():
            freed += sum(p.stat().st_size for p in checkpoint.rglob("*") if p.is_file())
            shutil.rmtree(checkpoint)
    if freed:
        print(f"Removed verified mBERT baseline checkpoints (seed {seed}): {freed / 1024**3:.2f} GB")


def train(script: Path, arm: str, environment_extra: dict[str, str], results_dir: Path, label: str) -> None:
    if run_ok(results_dir):
        print(f"[done] {label}")
        return
    require_disk(label)
    environment = base_env()
    environment.update(ARMS[arm])
    environment.update(environment_extra)
    environment["ARM_RESULTS_DIR"] = str(results_dir)
    print("\n" + "=" * 78 + f"\nTraining {label}", flush=True)
    arm_runner.run_and_tee([sys.executable, str(script)], environment, results_dir / "console.log", label)
    if not run_ok(results_dir):
        raise RuntimeError(f"{label} finished but its results could not be verified in {results_dir}.")


def mbert_arm(arm: str, seed: int) -> None:
    baseline = mbert_baseline_model(seed)
    if not weights_ok(baseline):
        print(f"[skip] mBERT {arm} seed {seed}: mBERT baseline missing")
        return
    train(ARM_SCRIPT, arm, {
        "EXPERIMENT_SEED": str(seed),
        "BASELINE_MODEL_PATH": str(baseline),
        "BASELINE_METRICS_PATH": str(mbert_baseline_results(seed) / "arabic_test_metrics.json"),
        "CONSISTENCY_METRICS_PATH": str(mbert_run("consistency", seed, "results") / "arabic_test_metrics.json"),
        "CONTROL_METRICS_PATH": str(PROJECT_ROOT / "results/_none.json"),
        "PARALLEL_DATA_PATH": str(PROJECT_ROOT / "data/processed/xnli_en_ar_parallel"),
        "ZERO_SHOT_DATA_PATH": str(PROJECT_ROOT / "data/processed/xnli_zero_shot"),
        "ARM_OUTPUT_DIR": str(mbert_run(arm, seed, "models")),
    }, mbert_run(arm, seed, "results"), f"mBERT | {arm} | seed {seed}")


def size_arm(arm: str, pairs: int, seed: int, keep_models: bool, full_per_class: int) -> None:
    per_class = pairs // 3
    results = size_run(arm, pairs, seed, "results")
    train(DATASIZE_SCRIPT, arm, {
        "EXPERIMENT_SEED": str(seed),
        "ARM_PAIRS_PER_CLASS": str(per_class),
        "BASELINE_MODEL_PATH": str(xlmr_baseline_model(seed)),
        "BASELINE_METRICS_PATH": str(PROJECT_ROOT / f"results/xlmr_zero_shot_baseline{suffix(seed)}/arabic_test_metrics.json"),
        "CONSISTENCY_METRICS_PATH": str(size_run("consistency", pairs, seed, "results") / "arabic_test_metrics.json"),
        "CONTROL_METRICS_PATH": str(PROJECT_ROOT / "results/_none.json"),
        "PARALLEL_DATA_PATH": str(PROJECT_ROOT / "data/processed/xnli_en_ar_parallel"),
        "ZERO_SHOT_DATA_PATH": str(PROJECT_ROOT / "data/processed/xnli_zero_shot"),
        "ARM_OUTPUT_DIR": str(size_run(arm, pairs, seed, "models")),
    }, results, f"data size {pairs} | {arm} | seed {seed}")
    best = size_run(arm, pairs, seed, "models") / "best_model"
    if not keep_models and best.is_dir() and run_ok(results):
        size = sum(p.stat().st_size for p in best.rglob("*") if p.is_file())
        shutil.rmtree(best)
        print(f"Removed verified data-size model ({pairs}, {arm}, seed {seed}): {size / 1024**3:.2f} GB")


# ---------------------------------------------------------------- summary
def accuracy(results_dir: Path) -> float | None:
    path = results_dir / "arabic_test_metrics.json"
    if not path.is_file() or not (results_dir / "run_complete.json").is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    value = payload.get("test_accuracy", payload.get("accuracy"))
    return float(value) if value is not None else None


def fmt_row(name: str, values: dict[int, float], seeds: list[int], reference: dict[int, float] | None) -> str:
    ordered = [values[s] for s in seeds if s in values]
    if not ordered:
        return ""
    mean = statistics.mean(ordered)
    sd = statistics.stdev(ordered) if len(ordered) > 1 else 0.0
    per_seed = " / ".join(f"{100 * values[s]:.2f}" if s in values else "-" for s in seeds)
    diff = ""
    if reference is not None:
        common = [s for s in seeds if s in values and s in reference]
        if common:
            d = [values[s] - reference[s] for s in common]
            diff = f"{100 * statistics.mean(d):+.2f} ({sum(x > 0 for x in d)}/{len(d)} seeds up)"
    return f"| {name} | {len(ordered)} | {100 * mean:.2f} +/- {100 * sd:.2f} | {per_seed} | {diff} |"


def write_summary(seeds: list[int], sizes: list[int]) -> None:
    rows: list[dict[str, object]] = []
    lines = ["# Second wave: second encoder and data-size curve", "",
             f"Updated {utc_now()}. Arabic XNLI test accuracy (%); mean +/- SD over completed seeds; "
             "difference = method minus consistency, paired within seed.", "",
             "## Second encoder: mBERT (Arabic)", "",
             "| Method | Seeds | Accuracy | Per seed (" + " / ".join(map(str, seeds)) + ") | Minus consistency |",
             "|---|---:|---:|---|---:|"]
    values: dict[str, dict[int, float]] = {}
    for seed in seeds:
        acc = accuracy(mbert_baseline_results(seed))
        if acc is not None:
            values.setdefault("baseline", {})[seed] = acc
        for arm in ARMS:
            acc = accuracy(mbert_run(arm, seed, "results"))
            if acc is not None:
                values.setdefault(arm, {})[seed] = acc
    reference = values.get("consistency", {})
    for method in ["baseline", *ARMS]:
        if method in values:
            lines.append(fmt_row(DISPLAY[method], values[method], seeds,
                                 None if method == "consistency" else reference))
            rows += [{"study": "mbert", "method": method, "pairs": 105_696 if method != "baseline" else 0,
                      "seed": s, "accuracy": v} for s, v in values[method].items()]
    lines += ["", "## Data-size curve: XLM-R, Arabic, 6,606 steps at every size", "",
              "| Pairs | Method | Seeds | Accuracy | Per seed (" + " / ".join(map(str, seeds)) + ") | Minus consistency |",
              "|---:|---|---:|---:|---|---:|"]
    for pairs in [*sizes, 105_696]:
        per: dict[str, dict[int, float]] = {}
        for seed in seeds:
            for arm in ("consistency", "ar_ce"):
                if pairs == 105_696:
                    folder = (f"xlmr_parallel_consistency{suffix(seed)}" if arm == "consistency"
                              else f"xlmr_parallel_arm_ar_ce{suffix(seed)}")
                    acc = accuracy(PROJECT_ROOT / "results" / folder)
                else:
                    acc = accuracy(size_run(arm, pairs, seed, "results"))
                if acc is not None:
                    per.setdefault(arm, {})[seed] = acc
        for arm in ("consistency", "ar_ce"):
            if arm in per:
                row = fmt_row(DISPLAY[arm], per[arm], seeds, None if arm == "consistency" else per.get("consistency", {}))
                lines.append(row.replace("| ", f"| {pairs:,} | ", 1))
                rows += [{"study": "data_size", "method": arm, "pairs": pairs, "seed": s, "accuracy": v}
                         for s, v in per[arm].items()]
    teacher_dir = PROJECT_ROOT / "results/teacher_predictions"
    teacher_files = sorted(teacher_dir.glob("*_summary.json")) if teacher_dir.is_dir() else []
    if teacher_files:
        lines += ["", "## Baseline (teacher) on the 105,696 training pairs", "",
                  "| Model | English acc | Arabic acc | EN-AR agreement | EN mean max prob | EN wrong |",
                  "|---|---:|---:|---:|---:|---:|"]
        for path in teacher_files:
            t = json.loads(path.read_text(encoding="utf-8"))
            lines.append(f"| {t['name']} | {100 * t['english_accuracy_on_training_pairs']:.2f} | "
                         f"{100 * t['target_accuracy_on_training_pairs']:.2f} | {100 * t['english_target_agreement']:.2f} | "
                         f"{t['english_mean_max_prob']:.3f} | {100 * t['share_english_wrong']:.2f} |")
    lines += ["", "Consistency = qbic alpha 1, gate off (identical loss). The 105,696-pair rows are the "
              "existing main Arabic runs (consistency = historical script).", f"Free disk: {free_gb():.1f} GB"]
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    (SUMMARY_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if rows:
        with (SUMMARY_DIR / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["study", "method", "pairs", "seed", "accuracy"])
            writer.writeheader()
            writer.writerows(rows)
    print("\n".join(lines))


# ---------------------------------------------------------------- main
def preflight(seeds: list[int], phases: list[int], sizes: list[int]) -> None:
    problems = []
    for name in ("xnli_en_ar_parallel", "xnli_zero_shot"):
        if not (PROJECT_ROOT / "data/processed" / name).exists():
            problems.append(f"missing data/processed/{name}")
    for script in (ARM_SCRIPT, DATASIZE_SCRIPT, MBERT_BASELINE_SCRIPT, TEACHER_SCRIPT):
        if not script.is_file():
            problems.append(f"missing {script}")
    for seed in seeds:
        if not weights_ok(xlmr_baseline_model(seed)):
            problems.append(f"missing XLM-R baseline model for seed {seed}")
        if 2 in phases:
            for folder in (f"xlmr_parallel_consistency{suffix(seed)}", f"xlmr_parallel_arm_ar_ce{suffix(seed)}"):
                if accuracy(PROJECT_ROOT / "results" / folder) is None:
                    print(f"  note: 105,696-pair reference {folder} not found (curve will lack that point)")
    for pairs in sizes:
        if pairs % 3 or FULL_PER_CLASS % (pairs // 3):
            problems.append(f"size {pairs} is not 3 x a divisor of {FULL_PER_CLASS}")
    plan = []
    for seed in seeds:
        if 1 in phases:
            if not (mbert_baseline_results(seed) / "run_complete.json").is_file():
                plan.append(("mBERT baseline", seed, 4.8))
            plan += [("mBERT consistency", seed, 1.0), ("mBERT translate-train", seed, 0.6), ("teacher dumps", seed, 0.1)]
        if 2 in phases:
            for pairs in sizes:
                plan += [(f"size {pairs} consistency", seed, 1.0), (f"size {pairs} translate-train", seed, 0.55)]
        if 3 in phases:
            plan += [("mBERT bilingual CE", seed, 0.9), ("mBERT shuffled", seed, 0.9)]
    print(f"Free disk: {free_gb():.1f} GB (runs stop safely below {MIN_FREE_GB:.0f} GB)")
    print(f"Planned items: {len(plan)}; rough GPU time {sum(h for *_, h in plan):.0f} h "
          "(completed runs are skipped; mBERT times are estimates)")
    if free_gb() < 20:
        print("  warning: less than 20 GB free; mBERT runs keep their models (~0.7 GB each).")
    if problems:
        raise SystemExit("Preflight FAILED:\n  " + "\n  ".join(problems))
    print("Preflight passed; no training started.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Second encoder (mBERT) and data-size curve.")
    parser.add_argument("--seeds", default="42,13,100")
    parser.add_argument("--phases", default="1,2,3")
    parser.add_argument("--sizes", default="13212,26424,52848")
    parser.add_argument("--keep-datasize-models", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    seeds = [int(v) for v in args.seeds.split(",") if v.strip()]
    phases = [int(v) for v in args.phases.split(",") if v.strip()]
    sizes = [int(v) for v in args.sizes.split(",") if v.strip()]
    if args.summary_only:
        write_summary(seeds, sizes)
        return
    preflight(seeds, phases, sizes)
    if args.preflight:
        return
    full_per_class = int(os.environ.get("ARM_SMOKE_SAMPLES_PER_CLASS", "8")) if SMOKE else FULL_PER_CLASS
    if 1 in phases:
        for seed in seeds:
            teacher_dump(xlmr_baseline_model(seed), f"xlmr_baseline{suffix(seed)}")
            mbert_baseline(seed)
            write_summary(seeds, sizes)
            teacher_dump(mbert_baseline_model(seed), f"mbert_baseline{suffix(seed)}")
            for arm in ("consistency", "ar_ce"):
                mbert_arm(arm, seed)
                write_summary(seeds, sizes)
    if 2 in phases:
        for seed in seeds:
            for pairs in sizes:
                for arm in ("consistency", "ar_ce"):
                    size_arm(arm, pairs, seed, args.keep_datasize_models, full_per_class)
                    write_summary(seeds, sizes)
    if 3 in phases:
        for seed in seeds:
            for arm in ("bi_ce", "shuffled_kl"):
                mbert_arm(arm, seed)
                write_summary(seeds, sizes)
    write_summary(seeds, sizes)
    print("\nSecond wave complete.")


if __name__ == "__main__":
    main()
