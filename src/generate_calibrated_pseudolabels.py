import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import DatasetDict, load_from_disk
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding


MODEL_PATH = Path("models/xlmr_zero_shot_baseline/best_model")
ZERO_SHOT_DATA_PATH = Path("data/processed/xnli_zero_shot")
ARABIC_DATA_PATH = Path("data/processed/xnli_ar_clean")
OUTPUT_DATA_PATH = Path("data/processed/xnli_ar_pseudo_scored")
SUMMARY_PATH = Path("results/pseudolabel_confidence_summary.json")

LABEL_NAMES = ["entailment", "neutral", "contradiction"]
MAX_LENGTH = 128
BATCH_SIZE = 32
ECE_BINS = 15
THRESHOLDS = [0.80, 0.85, 0.90, 0.95]


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def expected_calibration_error(probabilities, labels, number_of_bins=15):
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    accuracies = predictions == labels
    boundaries = np.linspace(0.0, 1.0, number_of_bins + 1)
    ece = 0.0

    for lower, upper in zip(boundaries[:-1], boundaries[1:]):
        in_bin = (confidences > lower) & (confidences <= upper)
        if in_bin.any():
            bin_accuracy = accuracies[in_bin].mean()
            bin_confidence = confidences[in_bin].mean()
            ece += in_bin.mean() * abs(bin_accuracy - bin_confidence)
    return float(ece)


def negative_log_likelihood(probabilities, labels):
    selected = probabilities[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(selected, 1e-12, 1.0)).mean())


class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(1))

    def forward(self, logits):
        temperature = self.log_temperature.exp().clamp(min=0.05, max=20.0)
        return logits / temperature

    @property
    def temperature(self):
        return float(self.log_temperature.exp().clamp(min=0.05, max=20.0).item())


def fit_temperature(logits, labels):
    logits_tensor = torch.tensor(logits, dtype=torch.float32)
    labels_tensor = torch.tensor(labels, dtype=torch.long)
    scaler = TemperatureScaler()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS(
        scaler.parameters(),
        lr=0.1,
        max_iter=50,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        loss = criterion(scaler(logits_tensor), labels_tensor)
        loss.backward()
        return loss

    optimizer.step(closure)
    return scaler.temperature


def extract_split(dataset_or_dict, split_name):
    if isinstance(dataset_or_dict, DatasetDict):
        if split_name not in dataset_or_dict:
            raise KeyError(f"Split '{split_name}' was not found.")
        return dataset_or_dict[split_name]
    return dataset_or_dict


def predict_logits(dataset, tokenizer, model, device, description):
    text_columns = [column for column in ["premise", "hypothesis"] if column in dataset.column_names]
    if len(text_columns) != 2:
        raise ValueError("The dataset must contain premise and hypothesis columns.")

    def tokenize_batch(batch):
        return tokenizer(
            batch["premise"],
            batch["hypothesis"],
            truncation=True,
            max_length=MAX_LENGTH,
        )

    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset.column_names,
        desc=f"Tokenizing {description}",
    )
    loader = DataLoader(
        tokenized,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt"),
    )

    all_logits = []
    model.eval()
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"Scoring {description}"):
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(**batch).logits
            all_logits.append(logits.float().cpu())
    return torch.cat(all_logits, dim=0).numpy()


def threshold_summary(confidences, predictions):
    summary = {}
    total = len(confidences)
    for threshold in THRESHOLDS:
        selected = confidences >= threshold
        selected_predictions = predictions[selected]
        counts = {
            label_name: int((selected_predictions == label_id).sum())
            for label_id, label_name in enumerate(LABEL_NAMES)
        }
        selected_count = int(selected.sum())
        summary[f"{threshold:.2f}"] = {
            "selected_count": selected_count,
            "selected_percent": round(100.0 * selected_count / total, 4),
            "mean_confidence": (
                float(confidences[selected].mean()) if selected_count else None
            ),
            "class_counts": counts,
            "smallest_class_count": min(counts.values()) if selected_count else 0,
        }
    return summary


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU was not detected.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is not supported on this GPU.")
    for required_path in [MODEL_PATH, ZERO_SHOT_DATA_PATH, ARABIC_DATA_PATH]:
        if not required_path.exists():
            raise FileNotFoundError(f"Required path not found: {required_path}")
    if OUTPUT_DATA_PATH.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_DATA_PATH}. Keep it, or rename it before rerunning."
        )

    device = torch.device("cuda")
    print("=== Calibrated Arabic pseudo-label generation ===")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Teacher model: {MODEL_PATH}")
    print("Arabic gold labels will not be used or copied.")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH), use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_PATH)).to(device)
    torch.cuda.reset_peak_memory_stats()

    zero_shot = load_from_disk(str(ZERO_SHOT_DATA_PATH))
    english_validation = extract_split(zero_shot, "validation")
    english_labels = np.asarray(english_validation["label"], dtype=np.int64)
    english_inputs = english_validation.remove_columns("label")

    print("\n1) Scoring labeled English validation for confidence calibration...")
    english_logits = predict_logits(
        english_inputs, tokenizer, model, device, "English validation"
    )
    uncalibrated_probabilities = F.softmax(
        torch.tensor(english_logits), dim=-1
    ).numpy()

    temperature = fit_temperature(english_logits, english_labels)
    calibrated_english_probabilities = F.softmax(
        torch.tensor(english_logits / temperature), dim=-1
    ).numpy()

    calibration = {
        "temperature": temperature,
        "english_validation_samples": int(len(english_labels)),
        "accuracy": float(
            (calibrated_english_probabilities.argmax(axis=1) == english_labels).mean()
        ),
        "nll_before": negative_log_likelihood(uncalibrated_probabilities, english_labels),
        "nll_after": negative_log_likelihood(calibrated_english_probabilities, english_labels),
        "ece_before": expected_calibration_error(
            uncalibrated_probabilities, english_labels, ECE_BINS
        ),
        "ece_after": expected_calibration_error(
            calibrated_english_probabilities, english_labels, ECE_BINS
        ),
    }
    print(f"Learned temperature: {temperature:.4f}")
    print(f"ECE before: {calibration['ece_before']:.4f}")
    print(f"ECE after:  {calibration['ece_after']:.4f}")

    print("\n2) Loading Arabic training pool and permanently masking its labels...")
    arabic_loaded = load_from_disk(str(ARABIC_DATA_PATH))
    arabic_train = extract_split(arabic_loaded, "train")
    label_columns = [
        column for column in ["label", "labels"] if column in arabic_train.column_names
    ]
    arabic_unlabeled = (
        arabic_train.remove_columns(label_columns) if label_columns else arabic_train
    )
    if "label" in arabic_unlabeled.column_names or "labels" in arabic_unlabeled.column_names:
        raise RuntimeError("Arabic labels were not successfully masked.")
    print(f"Unlabeled Arabic examples: {len(arabic_unlabeled)}")

    print("\n3) Generating calibrated Arabic pseudo-label scores...")
    arabic_logits = predict_logits(
        arabic_unlabeled, tokenizer, model, device, "unlabeled Arabic train"
    )
    probabilities = F.softmax(
        torch.tensor(arabic_logits / temperature), dim=-1
    ).numpy()
    predictions = probabilities.argmax(axis=1).astype(np.int64)
    sorted_probabilities = np.sort(probabilities, axis=1)
    confidences = sorted_probabilities[:, -1]
    margins = sorted_probabilities[:, -1] - sorted_probabilities[:, -2]
    entropies = -(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0))).sum(axis=1)

    scored_dataset = arabic_unlabeled
    scored_dataset = scored_dataset.add_column("pseudo_label", predictions.tolist())
    scored_dataset = scored_dataset.add_column(
        "pseudo_label_name", [LABEL_NAMES[index] for index in predictions]
    )
    scored_dataset = scored_dataset.add_column("confidence", confidences.tolist())
    scored_dataset = scored_dataset.add_column("margin", margins.tolist())
    scored_dataset = scored_dataset.add_column("entropy", entropies.tolist())
    for label_id, label_name in enumerate(LABEL_NAMES):
        scored_dataset = scored_dataset.add_column(
            f"prob_{label_name}", probabilities[:, label_id].tolist()
        )

    scored_dataset.save_to_disk(str(OUTPUT_DATA_PATH))

    overall_counts = {
        label_name: int((predictions == label_id).sum())
        for label_id, label_name in enumerate(LABEL_NAMES)
    }
    summary = {
        "protocol": {
            "teacher": str(MODEL_PATH),
            "calibration_data": "English XNLI validation labels only",
            "adaptation_pool": "Arabic translated XNLI train treated as unlabeled",
            "arabic_gold_labels_used": False,
        },
        "calibration": calibration,
        "arabic_pool_size": int(len(arabic_unlabeled)),
        "overall_pseudo_label_counts": overall_counts,
        "mean_confidence": float(confidences.mean()),
        "mean_margin": float(margins.mean()),
        "mean_entropy": float(entropies.mean()),
        "thresholds": threshold_summary(confidences, predictions),
        "peak_gpu_memory_gb": float(torch.cuda.max_memory_allocated() / (1024**3)),
        "output_dataset": str(OUTPUT_DATA_PATH),
    }
    save_json(summary, SUMMARY_PATH)

    print("\n=== Pseudo-label confidence summary ===")
    print(f"Overall predicted classes: {overall_counts}")
    for threshold, values in summary["thresholds"].items():
        print(
            f"Threshold {threshold}: {values['selected_count']} examples "
            f"({values['selected_percent']:.2f}%) | {values['class_counts']}"
        )
    print(f"Peak GPU memory: {summary['peak_gpu_memory_gb']:.2f} GB")
    print(f"Saved scored data: {OUTPUT_DATA_PATH}")
    print(f"Saved summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
