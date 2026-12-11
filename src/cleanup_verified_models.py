"""Free disk by deleting saved models whose results are already verified (dry run by default).

Only these groups are considered, and only folders whose matching results folder has
run_complete.json, arabic_test_metrics.json and a complete 5,010-row predictions file:
  hparam        models/hparam_sensitivity/<lang>/<run>/best_model (and checkpoint-*)
  multilingual  models/multilingual/<lang>/<run>_seed13 and _seed100 (seed 42 is kept
                for later representation analysis)
Nothing else is touched: main Arabic models, baselines and mBERT are never deleted.
run_manifest.json files are kept. Results, predictions and logs are never deleted.

Usage (PowerShell, from the project root):
    & $py .\\src\\cleanup_verified_models.py                 (dry run: lists and sizes only)
    & $py .\\src\\cleanup_verified_models.py --apply         (deletes what the dry run listed)
Option: --groups hparam,multilingual
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "src" else SCRIPT_DIR
TEST_ROWS = 5010


def verified(results_dir: Path) -> bool:
    predictions = results_dir / "arabic_test_predictions.csv"
    if not ((results_dir / "run_complete.json").is_file() and (results_dir / "arabic_test_metrics.json").is_file()
            and predictions.is_file()):
        return False
    with predictions.open(encoding="utf-8-sig") as handle:
        return sum(1 for _ in handle) - 1 == TEST_ROWS


def size_of(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def candidates(groups: list[str]) -> list[tuple[Path, Path]]:
    found = []
    for group, root in (("hparam", "hparam_sensitivity"), ("multilingual", "multilingual")):
        if group not in groups:
            continue
        model_root = PROJECT_ROOT / "models" / root
        if not model_root.is_dir():
            continue
        for run in sorted(p for p in model_root.glob("*/*") if p.is_dir()):
            if group == "multilingual" and not run.name.endswith(("_seed13", "_seed100")):
                continue
            results = PROJECT_ROOT / "results" / root / run.parent.name / run.name
            targets = [d for d in [run / "best_model", *run.glob("checkpoint-*")] if d.is_dir()]
            for target in targets:
                found.append((target, results))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Delete saved models whose results are verified.")
    parser.add_argument("--groups", default="hparam,multilingual")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    total, skipped = 0, []
    plan = []
    for target, results in candidates(groups):
        if not verified(results):
            skipped.append(target)
            continue
        size = size_of(target)
        total += size
        plan.append((target, size))
        print(f"{'DELETE' if args.apply else 'would delete'} {target.relative_to(PROJECT_ROOT)}  ({size / 1024**3:.2f} GB)")
        if args.apply:
            shutil.rmtree(target)
    for target in skipped:
        print(f"KEEP (results not verified) {target.relative_to(PROJECT_ROOT)}")
    verb = "Freed" if args.apply else "Would free"
    print(f"\n{verb} {total / 1024**3:.1f} GB in {len(plan)} folders; kept {len(skipped)} unverified.")
    if not args.apply:
        print("Dry run only. Add --apply to delete.")
    print(f"Free disk now: {shutil.disk_usage(PROJECT_ROOT).free / 1024**3:.1f} GB")


if __name__ == "__main__":
    main()
