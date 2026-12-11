"""Hyperparameter-sensitivity wrapper around the unchanged train_parallel_arm.py.

Changes only the consistency weight lambda (ARM_LAMBDA) and/or the learning
rate (ARM_LR); everything else (data, schedule, trainer, selection on English
dev, outputs, manifests, resume) is the matched protocol. The run identity
(method name) records both values, so these runs never collide with the main
ones. ARM_OUTPUT_DIR and ARM_RESULTS_DIR must be set by the caller.

Environment: PARALLEL_ARM / QBIC_* / EXPERIMENT_SEED / data paths as for
train_parallel_arm.py, plus ARM_LAMBDA (default 1.0) and ARM_LR (default 5e-6).
"""

from __future__ import annotations

import functools
import os

import train_parallel_arm as arm
import train_parallel_consistency as consistency

LAMBDA = float(os.environ.get("ARM_LAMBDA", "1.0"))
LR = float(os.environ.get("ARM_LR", "5e-6"))


def configure() -> None:
    if "ARM_OUTPUT_DIR" not in os.environ or "ARM_RESULTS_DIR" not in os.environ:
        raise RuntimeError("Set ARM_OUTPUT_DIR and ARM_RESULTS_DIR for sensitivity runs.")
    if LAMBDA <= 0 or LR <= 0:
        raise ValueError("ARM_LAMBDA and ARM_LR must be positive.")
    # Keep the drift check meaningful: both modules see the same values.
    for module in (arm, consistency):
        module.CONSISTENCY_WEIGHT = LAMBDA
        module.LEARNING_RATE = LR
    # arm_loss binds its default weight at definition time; rebind it.
    arm.arm_loss = functools.partial(arm.arm_loss, weight=LAMBDA)
    suffix = f"_lam{LAMBDA:g}_lr{LR:g}"
    arm.ARM_TAG = arm.ARM_TAG + suffix
    arm.METHOD_NAME = arm.METHOD_NAME + suffix


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    configure()
    print(f"Sensitivity run: lambda = {LAMBDA:g}, learning rate = {LR:g}, tag = {arm.ARM_TAG}")
    arm.main()
