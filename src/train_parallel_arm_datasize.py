"""Data-size wrapper around the unchanged train_parallel_arm.py (matched compute).

Trains one arm on a smaller class-balanced subset of the historical 105,696 pairs
while keeping the optimizer budget fixed (6,606 steps): with n pairs per class the
subset is repeated 35,232 / n epochs. Subsets are nested: the selection code takes
the first n of the same per-class permutation (DATA_SELECTION_SEED 42), so the
13,212-pair subset is contained in the 26,424-pair one, and so on.

Everything else (start checkpoint, schedule shape, selection on English dev, one
target-test evaluation, manifests, resume, success marker) is the matched protocol.
The run identity records the size, so these runs never collide with the main ones.

Environment: as for train_parallel_arm.py, plus ARM_PAIRS_PER_CLASS (required; must
divide 35,232), and ARM_OUTPUT_DIR / ARM_RESULTS_DIR (required).
"""

from __future__ import annotations

import os

import train_parallel_arm as arm
import train_parallel_consistency as consistency


def configure() -> int:
    if "ARM_OUTPUT_DIR" not in os.environ or "ARM_RESULTS_DIR" not in os.environ:
        raise RuntimeError("Set ARM_OUTPUT_DIR and ARM_RESULTS_DIR for data-size runs.")
    if "ARM_PAIRS_PER_CLASS" not in os.environ:
        raise RuntimeError("Set ARM_PAIRS_PER_CLASS (e.g. 4404, 8808 or 17616).")
    per_class = int(os.environ["ARM_PAIRS_PER_CLASS"])
    full = arm.SAMPLES_PER_CLASS  # 35,232 (or the smoke-test size)
    if per_class <= 0 or per_class > full or full % per_class != 0:
        raise ValueError(f"ARM_PAIRS_PER_CLASS={per_class} must divide {full}.")
    epochs = full // per_class
    # Both modules see the same values, so the drift check stays meaningful.
    for module in (arm, consistency):
        module.SAMPLES_PER_CLASS = per_class
        module.NUM_EPOCHS = epochs
    suffix = f"_n{per_class * len(arm.LABEL_NAMES)}"
    arm.ARM_TAG = arm.ARM_TAG + suffix
    arm.METHOD_NAME = arm.METHOD_NAME + suffix
    return epochs


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    epochs = configure()
    print(f"Data-size run: {arm.SAMPLES_PER_CLASS} pairs per class "
          f"({arm.SAMPLES_PER_CLASS * 3} total), {epochs} epochs, tag = {arm.ARM_TAG}")
    arm.main()
