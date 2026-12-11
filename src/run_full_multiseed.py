"""Run and summarize the frozen multi-seed Arabic XNLI experiments.

The runner executes, for each requested seed:
  1. the strict English-trained zero-shot baseline;
  2. parallel-consistency adaptation initialized from that seed's baseline.

Existing completed runs are skipped. Interrupted training is resumed by the
underlying scripts from their latest checkpoint. Hyperparameters are not
changed, and the balanced parallel subset remains fixed with selection seed 42.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
SRC_DIR = PROJECT_ROOT / "src"
if not (SRC_DIR / "train_xlmr_zero_shot.py").is_file() and (
    SCRIPT_DIR / "train_xlmr_zero_shot.py"
).is_file():
    SRC_DIR = SCRIPT_DIR
BASELINE_SCRIPT = SRC_DIR / "train_xlmr_zero_shot.py"
CONSISTENCY_SCRIPT = SRC_DIR / "train_parallel_consistency.py"

DEFAULT_NEW_SEEDS = (13, 100)
REFERENCE_SEED = 42
DATA_SELECTION_SEED = 42
SUMMARY_DIR = PROJECT_ROOT / "results/multiseed_reproducibility"

METRIC_KEYS = ("accuracy", "macro_f1", "weighted_f1")
EXPECTED_ARABIC_TEST_EXAMPLES = 5_010
MIN_MODEL_WEIGHT_BYTES = 100 * 1024 * 1024
METHOD_NAMES = {
    "baseline": "strict_zero_shot_baseline",
    "parallel_consistency": "cross_lingual_consistency_distillation",
}
BASELINE_HYPERPARAMETERS = {
    "max_length": 128,
    "train_batch_size": 8,
    "eval_batch_size": 16,
    "gradient_accumulation_steps": 2,
    "num_epochs": 2,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "warmup_fraction": 0.06,
    "eval_save_steps": 4_000,
    "precision": "bf16",
}
CONSISTENCY_HYPERPARAMETERS = {
    "max_length": 128,
    "samples_per_class": 35_232,
    "train_batch_size": 4,
    "eval_batch_size": 16,
    "gradient_accumulation_steps": 4,
    "num_epochs": 1,
    "learning_rate": 5e-6,
    "weight_decay": 0.01,
    "warmup_ratio": 0.06,
    "consistency_weight": 1.0,
    "distillation_temperature": 1.0,
    "eval_steps": 1_000,
    "precision": "bf16",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_seed_list() -> tuple[int, ...]:
    default_seed_list = ",".join(map(str, DEFAULT_NEW_SEEDS))
    raw = os.environ.get("MULTISEED_SEEDS", default_seed_list)
    try:
        seeds = tuple(int(value.strip()) for value in raw.split(",") if value.strip())
    except ValueError as error:
        raise ValueError(
            "MULTISEED_SEEDS must be a comma-separated list of integers."
        ) from error
    if not seeds:
        raise ValueError("At least one seed is required.")
    if REFERENCE_SEED in seeds:
        raise ValueError(
            "Seed 42 is the completed reference run and must not be included in "
            "MULTISEED_SEEDS."
        )
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds are not allowed: {seeds}")
    return seeds


def suffix(seed: int) -> str:
    return "" if seed == REFERENCE_SEED else f"_seed{seed}"


def run_paths(seed: int, method: str) -> dict[str, Path]:
    run_suffix = suffix(seed)
    if method == "baseline":
        model_dir = PROJECT_ROOT / f"models/xlmr_zero_shot_baseline{run_suffix}"
        results_dir = PROJECT_ROOT / f"results/xlmr_zero_shot_baseline{run_suffix}"
    elif method == "parallel_consistency":
        model_dir = PROJECT_ROOT / f"models/xlmr_parallel_consistency{run_suffix}"
        results_dir = PROJECT_ROOT / f"results/xlmr_parallel_consistency{run_suffix}"
    else:
        raise ValueError(f"Unknown method: {method}")
    return {
        "model_dir": model_dir,
        "best_model_dir": model_dir / "best_model",
        "results_dir": results_dir,
        "metrics": results_dir / "arabic_test_metrics.json",
        "predictions": results_dir / "arabic_test_predictions.csv",
        "config": results_dir / "experiment_config.json",
        "manifest": model_dir / "run_manifest.json",
        "success_marker": results_dir / "run_complete.json",
    }


def current_model_file_sizes(best_model_dir: Path) -> list[dict[str, int | str]]:
    weight_files = sorted(
        [
            *best_model_dir.glob("*.safetensors"),
            *best_model_dir.glob("pytorch_model*.bin"),
        ],
        key=lambda path: path.name,
    )
    return [
        {"name": path.name, "size_bytes": path.stat().st_size}
        for path in weight_files
    ]


def valid_runtime_manifest(runtime: Any) -> bool:
    required = {"python", "torch", "transformers", "datasets"}
    return (
        isinstance(runtime, dict)
        and required.issubset(runtime)
        and all(isinstance(runtime[key], str) and runtime[key] for key in required)
    )


def valid_run_manifest(
    seed: int,
    method: str,
    manifest: Any,
) -> bool:
    if not isinstance(manifest, dict):
        return False
    expected_method = METHOD_NAMES[method]
    common_valid = (
        manifest.get("schema_version") == 1
        and manifest.get("method") == expected_method
        and manifest.get("seed") == seed
        and valid_runtime_manifest(manifest.get("runtime"))
    )
    if not common_valid:
        return False

    if method == "baseline":
        return (
            manifest.get("script_sha256") == file_sha256(BASELINE_SCRIPT)
            and manifest.get("model_name") == "FacebookAI/xlm-roberta-base"
            and manifest.get("data_path")
            == str((PROJECT_ROOT / "data/processed/xnli_zero_shot").resolve())
            and manifest.get("hyperparameters") == BASELINE_HYPERPARAMETERS
        )

    baseline_paths = run_paths(seed, "baseline")
    baseline_identity = manifest.get("baseline")
    if not isinstance(baseline_identity, dict):
        return False
    baseline_marker = baseline_paths["success_marker"]
    expected_baseline_marker_hash = (
        file_sha256(baseline_marker) if baseline_marker.is_file() else None
    )
    return (
        manifest.get("data_selection_seed") == DATA_SELECTION_SEED
        and manifest.get("script_sha256") == file_sha256(CONSISTENCY_SCRIPT)
        and manifest.get("parallel_data_path")
        == str((PROJECT_ROOT / "data/processed/xnli_en_ar_parallel").resolve())
        and manifest.get("zero_shot_data_path")
        == str((PROJECT_ROOT / "data/processed/xnli_zero_shot").resolve())
        and manifest.get("hyperparameters") == CONSISTENCY_HYPERPARAMETERS
        and baseline_identity.get("path")
        == str(baseline_paths["best_model_dir"].resolve())
        and baseline_identity.get("config_sha256")
        == file_sha256(baseline_paths["best_model_dir"] / "config.json")
        and baseline_identity.get("weight_files")
        == current_model_file_sizes(baseline_paths["best_model_dir"])
        and baseline_identity.get("baseline_success_marker_sha256")
        == expected_baseline_marker_hash
    )


def valid_recorded_model_hashes(marker: dict[str, Any], best_model_dir: Path) -> bool:
    recorded = marker.get("model_artifacts_sha256")
    if not isinstance(recorded, dict) or not recorded:
        return False
    required_names = {"config.json", "tokenizer_config.json"}
    if not required_names.issubset(recorded):
        return False
    has_weight_hash = any(
        name.endswith(".safetensors") or name.startswith("pytorch_model")
        for name in recorded
    )
    if not has_weight_hash:
        return False
    for name, expected_hash in recorded.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            return False
        artifact = best_model_dir / relative
        if not artifact.is_file() or file_sha256(artifact) != expected_hash:
            return False
    return True


def completed(seed: int, method: str) -> bool:
    paths = run_paths(seed, method)
    model_files = (
        paths["best_model_dir"] / "model.safetensors",
        paths["best_model_dir"] / "pytorch_model.bin",
    )
    required = [
        paths["metrics"],
        paths["predictions"],
        paths["config"],
        paths["best_model_dir"] / "config.json",
        paths["best_model_dir"] / "tokenizer_config.json",
    ]
    legacy_candidate = (
        seed == REFERENCE_SEED
        and not paths["manifest"].exists()
        and not paths["success_marker"].exists()
    )
    if not legacy_candidate:
        required.extend((paths["manifest"], paths["success_marker"]))
    if not all(path.is_file() for path in required) or not any(
        path.is_file() and path.stat().st_size >= MIN_MODEL_WEIGHT_BYTES
        for path in model_files
    ):
        return False
    try:
        metrics = json.loads(paths["metrics"].read_text(encoding="utf-8"))
        config = json.loads(paths["config"].read_text(encoding="utf-8"))
        manifest = (
            json.loads(paths["manifest"].read_text(encoding="utf-8"))
            if paths["manifest"].is_file()
            else None
        )
        marker = (
            json.loads(paths["success_marker"].read_text(encoding="utf-8"))
            if paths["success_marker"].is_file()
            else None
        )
        json.loads(
            (paths["best_model_dir"] / "config.json").read_text(encoding="utf-8")
        )
        json.loads(
            (paths["best_model_dir"] / "tokenizer_config.json").read_text(
                encoding="utf-8"
            )
        )
        with paths["predictions"].open(
            "r", encoding="utf-8-sig", newline=""
        ) as handle:
            reader = csv.DictReader(handle)
            expected_columns = (
                {"gold_id", "predicted_id"}
                if method == "baseline"
                else {"gold_label_id", "predicted_label_id"}
            )
            if not expected_columns.issubset(set(reader.fieldnames or ())):
                return False
            prediction_rows = sum(1 for _ in reader)
    except (OSError, json.JSONDecodeError, UnicodeError):
        return False
    if not isinstance(metrics, dict) or not isinstance(config, dict):
        return False
    legacy_reference = (
        legacy_candidate
        and "method" not in metrics
        and "experiment_seed" not in metrics
    )
    required_metric_fields = {
        *(f"test_{key}" for key in METRIC_KEYS),
        "best_english_validation_accuracy",
        "peak_gpu_memory_gb",
    }
    metric_values_are_valid = (
        all(
            type(metrics[field]) in (int, float)
            and math.isfinite(float(metrics[field]))
            for field in required_metric_fields
        )
        if required_metric_fields.issubset(metrics)
        else False
    )
    expected_method = METHOD_NAMES[method]
    method_config_is_valid = (
        config.get("method") == expected_method
        and (
            config.get("data_selection_seed") == DATA_SELECTION_SEED
            or (
                seed == REFERENCE_SEED
                and "data_selection_seed" not in config
            )
        )
        if method == "parallel_consistency"
        else (
            config.get("method") == expected_method
            or (legacy_reference and isinstance(config.get("protocol"), dict))
        )
    )
    metric_identity_is_valid = legacy_reference or (
        metrics.get("method") == expected_method
        and metrics.get("experiment_seed") == seed
    )
    try:
        manifest_is_valid = legacy_reference or valid_run_manifest(
            seed, method, manifest
        )
    except (OSError, AttributeError, TypeError):
        manifest_is_valid = False
    try:
        if marker is None:
            marker_is_valid = legacy_reference
        else:
            artifact_hashes = marker.get("artifacts_sha256", {})
            marker_is_valid = (
                marker.get("schema_version") == 1
                and marker.get("method") == expected_method
                and marker.get("seed") == seed
                and (
                    method != "parallel_consistency"
                    or marker.get("data_selection_seed") == DATA_SELECTION_SEED
                )
                and marker.get("run_manifest_sha256")
                == file_sha256(paths["manifest"])
                and artifact_hashes.get("experiment_config.json")
                == file_sha256(paths["config"])
                and artifact_hashes.get("arabic_test_metrics.json")
                == file_sha256(paths["metrics"])
                and artifact_hashes.get("arabic_test_predictions.csv")
                == file_sha256(paths["predictions"])
                and valid_recorded_model_hashes(
                    marker, paths["best_model_dir"]
                )
            )
    except (OSError, AttributeError, TypeError):
        marker_is_valid = False
    return (
        config.get("seed") == seed
        and method_config_is_valid
        and metric_identity_is_valid
        and manifest_is_valid
        and metric_values_are_valid
        and marker_is_valid
        and prediction_rows == EXPECTED_ARABIC_TEST_EXAMPLES
    )


def run_and_tee(script: Path, seed: int, method: str) -> None:
    if not script.is_file():
        raise FileNotFoundError(f"Training script not found: {script}")

    paths = run_paths(seed, method)
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    log_path = paths["results_dir"] / "console.log"
    environment = os.environ.copy()
    environment.update(
        {
            "EXPERIMENT_SEED": str(seed),
            "DATA_SELECTION_SEED": str(DATA_SELECTION_SEED),
            "BASELINE_OUTPUT_DIR": str(
                run_paths(seed, "baseline")["model_dir"]
            ),
            "BASELINE_RESULTS_DIR": str(
                run_paths(seed, "baseline")["results_dir"]
            ),
            "BASELINE_MODEL_PATH": str(
                run_paths(seed, "baseline")["best_model_dir"]
            ),
            "BASELINE_METRICS_PATH": str(
                run_paths(seed, "baseline")["metrics"]
            ),
            "CONSISTENCY_OUTPUT_DIR": str(
                run_paths(seed, "parallel_consistency")["model_dir"]
            ),
            "CONSISTENCY_RESULTS_DIR": str(
                run_paths(seed, "parallel_consistency")["results_dir"]
            ),
            "ZERO_SHOT_DATA_PATH": str(
                PROJECT_ROOT / "data/processed/xnli_zero_shot"
            ),
            "PARALLEL_DATA_PATH": str(
                PROJECT_ROOT / "data/processed/xnli_en_ar_parallel"
            ),
            "PYTHONUTF8": "1",
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )

    command = [sys.executable, str(script)]
    print("\n" + "=" * 78)
    print(f"Starting {method}, seed {seed}")
    print("Command:", " ".join(command))
    print("Console log:", log_path.relative_to(PROJECT_ROOT))
    print("=" * 78, flush=True)

    with log_path.open("a", encoding="utf-8", newline="") as log:
        log.write(f"\n\n=== launch {utc_now()} | method={method} | seed={seed} ===\n")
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
            f"{method} seed {seed} exited with code {return_code}. "
            "Re-run run_full_multiseed.py; checkpoint resume is automatic."
        )
    if not completed(seed, method):
        raise RuntimeError(
            f"{method} seed {seed} exited successfully but its final artifacts "
            "are incomplete. Re-run run_full_multiseed.py."
        )
    print(f"Completed {method}, seed {seed}.")


def read_metrics(seed: int, method: str) -> dict[str, Any]:
    paths = run_paths(seed, method)
    if not completed(seed, method):
        raise RuntimeError(f"Incomplete run: {method}, seed {seed}")
    metrics = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    return {
        "seed": seed,
        "method": method,
        **{key: float(metrics[f"test_{key}"]) for key in METRIC_KEYS},
        "best_english_validation_accuracy": float(
            metrics["best_english_validation_accuracy"]
        ),
        "peak_gpu_memory_gb": float(metrics["peak_gpu_memory_gb"]),
        "best_checkpoint": str(metrics.get("best_checkpoint", "")),
    }


def sample_summary(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "minimum": min(values),
        "maximum": max(values),
    }


def save_multiseed_summary(seeds: tuple[int, ...]) -> None:
    rows = []
    for seed in seeds:
        baseline = read_metrics(seed, "baseline")
        consistency = read_metrics(seed, "parallel_consistency")
        rows.extend((baseline, consistency))

    paired_rows = []
    for seed in seeds:
        baseline = next(
            row for row in rows if row["seed"] == seed and row["method"] == "baseline"
        )
        consistency = next(
            row
            for row in rows
            if row["seed"] == seed and row["method"] == "parallel_consistency"
        )
        paired_rows.append(
            {
                "seed": seed,
                **{
                    f"{metric}_change": consistency[metric] - baseline[metric]
                    for metric in METRIC_KEYS
                },
            }
        )

    aggregate: dict[str, Any] = {}
    for method in ("baseline", "parallel_consistency"):
        method_rows = [row for row in rows if row["method"] == method]
        aggregate[method] = {
            metric: sample_summary([row[metric] for row in method_rows])
            for metric in METRIC_KEYS
        }
    aggregate["paired_change_parallel_minus_baseline"] = {
        metric: sample_summary([row[f"{metric}_change"] for row in paired_rows])
        for metric in METRIC_KEYS
    }

    summary = {
        "created_utc": utc_now(),
        "seeds": list(seeds),
        "data_selection_seed": DATA_SELECTION_SEED,
        "frozen_protocol": {
            "baseline": "English train, English validation selection, Arabic test once",
            "parallel_consistency": (
                "Same-seed baseline initialization; fixed balanced aligned pairs; "
                "English validation selection; Arabic test once"
            ),
        },
        "individual_runs": rows,
        "paired_changes": paired_rows,
        "aggregate": aggregate,
    }

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    (SUMMARY_DIR / "multiseed_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    csv_fields = [
        "seed",
        "method",
        *METRIC_KEYS,
        "best_english_validation_accuracy",
        "peak_gpu_memory_gb",
        "best_checkpoint",
    ]
    with (SUMMARY_DIR / "individual_runs.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(rows)

    with (SUMMARY_DIR / "paired_changes.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "seed",
                *[f"{metric}_change" for metric in METRIC_KEYS],
            ],
        )
        writer.writeheader()
        writer.writerows(paired_rows)

    report_lines = [
        "Multi-seed reproducibility summary",
        f"Seeds: {', '.join(map(str, seeds))}",
        f"Fixed parallel-data selection seed: {DATA_SELECTION_SEED}",
        "",
    ]
    for method in ("baseline", "parallel_consistency"):
        report_lines.append(method)
        for metric in METRIC_KEYS:
            item = aggregate[method][metric]
            report_lines.append(
                f"  {metric}: {item['mean']:.6f} ± {item['sample_std']:.6f}"
            )
        report_lines.append("")
    report_lines.append("paired change: parallel consistency - baseline")
    for metric in METRIC_KEYS:
        item = aggregate["paired_change_parallel_minus_baseline"][metric]
        report_lines.append(
            f"  {metric}: {item['mean']:+.6f} ± {item['sample_std']:.6f}"
        )
    report_lines.extend(
        [
            "",
            "Individual paired accuracy changes:",
            *[
                f"  seed {row['seed']}: {row['accuracy_change']:+.6f}"
                for row in paired_rows
            ],
            "",
            "Scope: mean and sample standard deviation across training seeds;",
            "the fixed Arabic test was not used for hyperparameter selection.",
        ]
    )
    (SUMMARY_DIR / "multiseed_report.txt").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )

    print("\n" + "=" * 78)
    print("=== Multi-seed reproducibility result ===")
    for line in report_lines[4:]:
        print(line)
    print("Saved summary:", SUMMARY_DIR.relative_to(PROJECT_ROOT))


def main() -> None:
    new_seeds = parse_seed_list()
    all_seeds = (REFERENCE_SEED, *new_seeds)

    print("=== Frozen full multi-seed experiment ===")
    print("Project root:", PROJECT_ROOT)
    print("Existing reference seed:", REFERENCE_SEED)
    print("New seeds:", new_seeds)
    print("Fixed parallel-data selection seed:", DATA_SELECTION_SEED)
    print("Order per seed: baseline -> parallel consistency")
    print("Completed runs will be skipped; interrupted runs resume automatically.")
    print("Allow approximately 6 GPU-hours and at least 35 GB of free disk space.")

    if not completed(REFERENCE_SEED, "baseline"):
        raise RuntimeError(
            "The completed seed-42 baseline artifacts are missing. Restore them "
            "before starting the replication runs."
        )
    if not completed(REFERENCE_SEED, "parallel_consistency"):
        raise RuntimeError(
            "The completed seed-42 parallel-consistency artifacts are missing. "
            "Restore them before starting the replication runs."
        )

    for seed in new_seeds:
        if completed(seed, "baseline"):
            print(f"\nSkipping completed baseline, seed {seed}.")
        else:
            run_and_tee(BASELINE_SCRIPT, seed, "baseline")

        if completed(seed, "parallel_consistency"):
            print(f"Skipping completed parallel consistency, seed {seed}.")
        else:
            run_and_tee(CONSISTENCY_SCRIPT, seed, "parallel_consistency")

    save_multiseed_summary(all_seeds)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "\nStopped by the user. Re-run the same command to resume from the "
            "latest checkpoint."
        )
        raise SystemExit(130)
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
