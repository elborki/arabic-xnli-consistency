"""Run and summarize one matched adaptation arm across training seeds.

Usage (PowerShell, from the project root):
    $env:PARALLEL_ARM = "ar_ce"          # ar_ce | bi_ce | kl_only | sym_kl |
                                         # shuffled_kl | frozen_kl | qbic
    $env:ARM_SEEDS = "42"                # e.g. "42,13,100,7,21"
    python .\\src\\run_parallel_arm_multiseed.py --preflight
    python .\\src\\run_parallel_arm_multiseed.py

For qbic also set QBIC_ALPHA (default 0.5) and optionally QBIC_GATE=scores with
QBIC_GATE_SCORES. Completed seeds are verified and skipped; interrupted seeds
resume from their last complete checkpoint. Each run's console output is also
appended to results/xlmr_parallel_arm_<tag><suffix>/console.log.
"""

from __future__ import annotations

import csv
import os
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import run_parallel_english_control_multiseed as control_runner


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
SRC_DIR = PROJECT_ROOT / "src"
if not (SRC_DIR / "train_parallel_arm.py").is_file():
    SRC_DIR = SCRIPT_DIR
ARM_SCRIPT = SRC_DIR / "train_parallel_arm.py"
VALID_ARMS = ("ar_ce", "bi_ce", "kl_only", "sym_kl", "shuffled_kl", "frozen_kl", "qbic")


def arm_settings() -> tuple[str, str]:
    arm = os.environ.get("PARALLEL_ARM", "").strip().lower()
    if arm not in VALID_ARMS:
        raise ValueError("Set PARALLEL_ARM to one of: " + ", ".join(VALID_ARMS))
    if arm != "qbic":
        return arm, arm
    alpha = float(os.environ.get("QBIC_ALPHA", "0.5"))
    gate = os.environ.get("QBIC_GATE", "off").strip().lower()
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"QBIC_ALPHA must be in [0, 1]; got {alpha}")
    if gate not in {"off", "scores"}:
        raise ValueError("QBIC_GATE must be 'off' or 'scores'.")
    gate_name = "on" if gate == "scores" else "off"
    return arm, f"qbic_a{int(round(alpha * 100)):03d}_gate{gate_name}"


def parse_seeds() -> tuple[int, ...]:
    raw = os.environ.get("ARM_SEEDS", "42")
    try:
        seeds = tuple(int(value.strip()) for value in raw.split(",") if value.strip())
    except ValueError as error:
        raise ValueError("ARM_SEEDS must contain comma-separated integers.") from error
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"ARM_SEEDS must contain unique seeds: {seeds}")
    return seeds


def arm_result_dir(tag: str, seed: int) -> Path:
    return PROJECT_ROOT / "results" / f"xlmr_parallel_arm_{tag}{control_runner.suffix(seed)}"


def arm_model_dir(tag: str, seed: int) -> Path:
    return PROJECT_ROOT / "models" / f"xlmr_parallel_arm_{tag}{control_runner.suffix(seed)}"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_and_tee(command: list[str], environment: dict[str, str], log_path: Path, label: str) -> None:
    """Stream the child's output to the console and to console.log (historical pattern)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("Console log:", log_path.relative_to(PROJECT_ROOT), flush=True)
    with log_path.open("a", encoding="utf-8", newline="") as log:
        log.write(f"\n\n=== launch {utc_now()} | {label} ===\n")
        log.flush()
        process_group_options = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            **process_group_options,
        )
        assert process.stdout is not None
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        except KeyboardInterrupt:
            print("\nInterrupted. Asking the child process to stop safely...")
            try:
                try:
                    if os.name == "nt":
                        process.send_signal(signal.CTRL_BREAK_EVENT)
                    else:
                        os.killpg(process.pid, signal.SIGINT)
                except OSError:
                    process.terminate()
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
        finally:
            process.stdout.close()
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(
            f"{label} exited with code {return_code}. Re-run the same command; "
            "completed seeds are skipped and checkpoint resume is automatic."
        )


def control_available(seed: int) -> bool:
    directory = control_runner.result_dir(seed, "english_control")
    return (directory / "run_complete.json").is_file()


def validate_arm(tag: str, seed: int) -> str:
    directory = arm_result_dir(tag, seed)
    metrics_path = directory / "arabic_test_metrics.json"
    config_path = directory / "experiment_config.json"
    predictions_path = directory / "arabic_test_predictions.csv"
    marker_path = directory / "run_complete.json"
    manifest_path = arm_model_dir(tag, seed) / "run_manifest.json"
    metrics = control_runner.load_json(metrics_path)
    config = control_runner.load_json(config_path)
    marker = control_runner.load_json(marker_path)
    manifest = control_runner.load_json(manifest_path)
    expected_method = f"matched_arm_{tag}"
    identities = (
        ("metrics", metrics, metrics.get("experiment_seed")),
        ("config", config, config.get("seed")),
        ("marker", marker, marker.get("seed")),
        ("manifest", manifest, manifest.get("seed")),
    )
    for name, payload, recorded_seed in identities:
        if payload.get("method") != expected_method:
            raise RuntimeError(f"Arm method mismatch in {name}, seed {seed}")
        if recorded_seed is None or int(recorded_seed) != seed:
            raise RuntimeError(f"Arm seed mismatch in {name}, seed {seed}")
    if int(config.get("data_selection_seed", -1)) != 42:
        raise RuntimeError(f"Arm selection seed mismatch for seed {seed}")
    if config.get("arabic_gold_labels_loaded") is not False:
        raise RuntimeError(f"Arm configuration does not confirm label-free training: seed {seed}")
    if marker.get("run_manifest_sha256") != control_runner.file_sha256(manifest_path):
        raise RuntimeError(f"Arm manifest hash mismatch for seed {seed}")
    artifacts = marker.get("artifacts_sha256", {})
    for filename, path in (
        ("experiment_config.json", config_path),
        ("arabic_test_metrics.json", metrics_path),
        ("arabic_test_predictions.csv", predictions_path),
    ):
        if artifacts.get(filename) != control_runner.file_sha256(path):
            raise RuntimeError(f"Arm artifact hash mismatch: {path}")
    control_runner.verify_metrics_against_predictions(metrics_path)
    subset_hash = config.get("selected_source_indices_sha256")
    if not isinstance(subset_hash, str) or len(subset_hash) != 64:
        raise RuntimeError(f"Missing selected-index fingerprint for seed {seed}")
    return subset_hash


def main() -> None:
    arm, tag = arm_settings()
    seeds = parse_seeds()
    if not ARM_SCRIPT.is_file():
        raise FileNotFoundError(f"Arm script not found: {ARM_SCRIPT}")

    print(f"=== Matched adaptation arm runner: {tag} ===")
    print("Seeds:", ", ".join(map(str, seeds)))
    print("Existing baseline, consistency, and control runs are not retrained.")

    for seed in seeds:
        control_runner.validate_reference(seed, "baseline")
        control_runner.validate_reference(seed, "parallel_consistency")
        baseline_dir = PROJECT_ROOT / f"models/xlmr_zero_shot_baseline{control_runner.suffix(seed)}/best_model"
        if not (baseline_dir / "config.json").is_file():
            raise FileNotFoundError(f"Baseline model not found: {baseline_dir}")
        if control_available(seed):
            control_runner.validate_control(seed)
    if "--preflight" in sys.argv:
        print("Reference files and canonical alignment passed preflight; no training started.")
        return

    for seed in seeds:
        run_suffix = control_runner.suffix(seed)
        environment = os.environ.copy()
        environment.update(
            {
                "PARALLEL_ARM": arm,
                "EXPERIMENT_SEED": str(seed),
                "DATA_SELECTION_SEED": "42",
                "BASELINE_MODEL_PATH": str(
                    PROJECT_ROOT / f"models/xlmr_zero_shot_baseline{run_suffix}/best_model"
                ),
                "BASELINE_METRICS_PATH": str(
                    PROJECT_ROOT / f"results/xlmr_zero_shot_baseline{run_suffix}/arabic_test_metrics.json"
                ),
                "CONSISTENCY_METRICS_PATH": str(
                    PROJECT_ROOT / f"results/xlmr_parallel_consistency{run_suffix}/arabic_test_metrics.json"
                ),
                "CONTROL_METRICS_PATH": str(
                    PROJECT_ROOT / f"results/xlmr_parallel_english_control{run_suffix}/arabic_test_metrics.json"
                ),
                "PARALLEL_DATA_PATH": str(PROJECT_ROOT / "data/processed/xnli_en_ar_parallel"),
                "ZERO_SHOT_DATA_PATH": str(PROJECT_ROOT / "data/processed/xnli_zero_shot"),
                "ARM_OUTPUT_DIR": str(arm_model_dir(tag, seed)),
                "ARM_RESULTS_DIR": str(arm_result_dir(tag, seed)),
                "PYTHONUTF8": "1",
                "PYTHONUNBUFFERED": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        print("\n" + "=" * 78)
        print(f"Running matched arm {tag}, seed {seed}", flush=True)
        run_and_tee(
            [sys.executable, str(ARM_SCRIPT)],
            environment,
            arm_result_dir(tag, seed) / "console.log",
            f"arm={tag} | seed={seed}",
        )

    subset_hashes: dict[int, str] = {}
    records: list[dict[str, Any]] = []
    for seed in seeds:
        subset_hashes[seed] = validate_arm(tag, seed)
        arm_predictions = arm_result_dir(tag, seed) / "arabic_test_predictions.csv"
        arm_gold, _ = control_runner.validate_prediction_file(arm_predictions)
        baseline_gold, _ = control_runner.validate_prediction_file(
            control_runner.result_dir(seed, "baseline") / "arabic_test_predictions.csv"
        )
        if arm_gold != baseline_gold:
            raise RuntimeError(f"Prediction alignment mismatch for seed {seed}")
        metrics = {
            "baseline": control_runner.load_metrics(control_runner.metric_path(seed, "baseline")),
            "parallel_consistency": control_runner.load_metrics(
                control_runner.metric_path(seed, "parallel_consistency")
            ),
            "arm": control_runner.load_metrics(arm_result_dir(tag, seed) / "arabic_test_metrics.json"),
        }
        if control_available(seed):
            metrics["english_control"] = control_runner.load_metrics(
                control_runner.metric_path(seed, "english_control")
            )
        row: dict[str, Any] = {"seed": seed}
        for method, values in metrics.items():
            for metric_name, value in values.items():
                row[f"{method}_{metric_name}"] = value
        for metric_name in ("accuracy", "macro_f1", "weighted_f1"):
            for reference in ("baseline", "parallel_consistency", "english_control"):
                if reference in metrics:
                    row[f"arm_minus_{reference}_{metric_name}"] = (
                        metrics["arm"][metric_name] - metrics[reference][metric_name]
                    )
        records.append(row)

    if len(set(subset_hashes.values())) != 1:
        raise RuntimeError("Arm runs did not use one identical selected subset across seeds.")

    common_keys = [
        key for key in records[0] if key != "seed" and all(key in row for row in records)
    ]
    summary: dict[str, Any] = {
        "arm": arm,
        "arm_tag": tag,
        "seeds": list(seeds),
        "per_seed": records,
        "selected_source_indices_sha256": next(iter(subset_hashes.values())),
        "aggregate": {
            key: control_runner.mean_sd([float(row[key]) for row in records])
            for key in common_keys
        },
    }
    summary_dir = PROJECT_ROOT / "results" / "parallel_arm_multiseed" / tag
    summary_dir.mkdir(parents=True, exist_ok=True)
    control_runner.write_json(summary_dir / "comparison_summary.json", summary)
    fieldnames: list[str] = []
    for row in records:
        fieldnames.extend(key for key in row if key not in fieldnames)
    with (summary_dir / "per_seed_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(records)

    has_control = all("english_control_accuracy" in row for row in records)
    header = "| Seed | Baseline | " + ("English-only | " if has_control else "") + "Consistency | Arm | Arm - consistency |"
    lines = [
        f"# Matched adaptation arm: {tag}",
        "",
        "Same seed-specific starting checkpoint, selected subset, schedule, trainer "
        "convention, and English-validation selection as the historical consistency "
        "run. Arabic test accuracy below.",
        "",
        header,
        "|" + "---:|" * (header.count("|") - 1),
    ]
    for row in records:
        cells = [str(row["seed"]), f"{row['baseline_accuracy']:.4f}"]
        if has_control:
            cells.append(f"{row['english_control_accuracy']:.4f}")
        cells.extend(
            [
                f"{row['parallel_consistency_accuracy']:.4f}",
                f"{row['arm_accuracy']:.4f}",
                f"{row['arm_minus_parallel_consistency_accuracy']:+.4f}",
            ]
        )
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## Aggregate paired differences (accuracy)", ""])
    for reference in ("baseline", "english_control", "parallel_consistency"):
        key = f"arm_minus_{reference}_accuracy"
        if key in summary["aggregate"]:
            lines.append(
                f"- Arm minus {reference}: "
                + control_runner.format_mean_sd(summary["aggregate"][key], signed=True)
            )
    lines.extend(
        [
            "",
            "Values are mean ± sample SD across seeds when more than one seed is present. "
            "No significance claim is made by this summary.",
        ]
    )
    (summary_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"=== Multi-seed arm result: {tag} ===")
    for row in records:
        control_text = (
            f"English-only={row['english_control_accuracy']:.4f}, " if "english_control_accuracy" in row else ""
        )
        print(
            f"seed {row['seed']}: baseline={row['baseline_accuracy']:.4f}, {control_text}"
            f"consistency={row['parallel_consistency_accuracy']:.4f}, "
            f"arm={row['arm_accuracy']:.4f}, "
            f"arm-consistency={row['arm_minus_parallel_consistency_accuracy']:+.4f}"
        )
    for reference in ("baseline", "parallel_consistency"):
        key = f"arm_minus_{reference}_accuracy"
        print(
            f"Mean arm minus {reference} accuracy: "
            + control_runner.format_mean_sd(summary["aggregate"][key], signed=True)
        )
    print("Saved summary:", summary_dir)


if __name__ == "__main__":
    main()
