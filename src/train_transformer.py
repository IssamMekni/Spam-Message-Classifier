"""Fine-tune a compact Hugging Face encoder for SMS spam classification."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import MODEL_DIR, RANDOM_SEED, RESULTS_DIR
from src.data_loader import load_processed_dataset
from src.evaluation import calculate_metrics
from src.preprocessing import split_indices
from src.visualization import save_confusion_matrix, write_json

MODEL_ID = "google/bert_uncased_L-2_H-128_A-2"
TRANSFORMER_DIR = MODEL_DIR / "bert_tiny_sms_classifier"
LABEL2ID = {"ham": 0, "spam": 1}
ID2LABEL = {value: key for key, value in LABEL2ID.items()}


def train_transformer(
    frame: pd.DataFrame | None = None,
    epochs: int = 2,
    batch_size: int = 16,
    max_length: int = 128,
) -> dict[str, object]:
    """Fine-tune the small English BERT encoder and evaluate on the fixed test set."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    data = frame if frame is not None else load_processed_dataset()
    train_idx, test_idx = split_indices(data)
    train_all = data.iloc[train_idx].reset_index(drop=True)
    test = data.iloc[test_idx].reset_index(drop=True)
    fit_idx, validation_idx = split_indices(train_all, test_size=0.1)
    training = train_all.iloc[fit_idx].reset_index(drop=True)
    validation = train_all.iloc[validation_idx].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    class EncodedMessages(Dataset):
        def __init__(self, examples: pd.DataFrame) -> None:
            self.encodings = tokenizer(
                examples["text"].tolist(),
                truncation=True,
                padding="max_length",
                max_length=max_length,
            )
            self.labels = [LABEL2ID[label] for label in examples["label"]]

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            item = {key: torch.tensor(value[index]) for key, value in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
            return item

    train_loader = DataLoader(
        EncodedMessages(training), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(RANDOM_SEED),
    )
    validation_loader = DataLoader(EncodedMessages(validation), batch_size=batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    best_loss = float("inf")
    best_state: dict[str, Any] | None = None
    started = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()

        model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for batch in validation_loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                losses.append(float(model(**batch).loss.cpu()))
        validation_loss = float(np.mean(losses))
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
    training_seconds = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("Transformer training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)

    predictions: list[str] = []
    confidences: list[float] = []
    model.eval()
    test_messages = test["text"].tolist()
    inference_started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(test_messages), batch_size):
            batch_messages = test_messages[start : start + batch_size]
            encoded = tokenizer(
                batch_messages,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            probabilities = torch.softmax(model(**encoded).logits, dim=-1).cpu().numpy()
            predictions.extend(ID2LABEL[int(index)] for index in probabilities.argmax(axis=1))
            confidences.extend(float(row.max()) for row in probabilities)
    inference_seconds = time.perf_counter() - inference_started
    average_latency = inference_seconds / max(1, len(predictions))
    metrics = calculate_metrics(
        test["label"].tolist(), predictions, [average_latency] * len(predictions)
    )
    metrics.update(
        {
            "training_seconds": training_seconds,
            "model_identifier": MODEL_ID,
            "fine_tuned": True,
            "device": str(device),
            "epochs": epochs,
            "max_length": max_length,
            "best_validation_loss": best_loss,
            "test_sample_count": len(test),
        }
    )

    TRANSFORMER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(TRANSFORMER_DIR)
    tokenizer.save_pretrained(TRANSFORMER_DIR)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metric_file = RESULTS_DIR / "metrics.json"
    saved_metrics = json.loads(metric_file.read_text(encoding="utf-8")) if metric_file.exists() else {}
    saved_metrics["huggingface_transformer"] = metrics
    write_json(metric_file, saved_metrics)

    prediction_file = RESULTS_DIR / "predictions.csv"
    prediction_frame = pd.DataFrame(
        {
            "id": test["id"],
            "label": test["label"],
            "transformer_prediction": predictions,
            "transformer_confidence": confidences,
        }
    )
    if prediction_file.exists():
        existing_predictions = pd.read_csv(prediction_file)
        prediction_frame = existing_predictions.merge(prediction_frame, on=["id", "label"], how="outer")
    prediction_frame.to_csv(prediction_file, index=False)
    split_file = RESULTS_DIR / "split_indices.json"
    split_metadata = json.loads(split_file.read_text(encoding="utf-8")) if split_file.exists() else {}
    split_metadata["transformer_validation_ids"] = train_all.iloc[validation_idx]["id"].tolist()
    write_json(split_file, split_metadata)
    experiment_file = RESULTS_DIR / "experiment_metadata.json"
    experiment_metadata = (
        json.loads(experiment_file.read_text(encoding="utf-8")) if experiment_file.exists() else {}
    )
    experiment_metadata["models"] = experiment_metadata.get("models", {})
    experiment_metadata["models"]["huggingface_transformer"] = MODEL_ID
    experiment_metadata["transformer"] = {
        "fine_tuned": True,
        "device": str(device),
        "epochs": epochs,
        "batch_size": batch_size,
        "max_length": max_length,
        "validation_size": len(validation),
        "best_validation_loss": best_loss,
    }
    write_json(experiment_file, experiment_metadata)
    save_confusion_matrix(metrics["confusion_matrix"], "Hugging Face Transformer")
    return metrics


def load_transformer(path: Path = TRANSFORMER_DIR) -> tuple[Any, Any, Any]:
    """Load a fine-tuned model and tokenizer without downloading fallbacks."""
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Fine-tuned Transformer is missing at {path}; run python -m src.train_transformer.")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


def predict_transformer(
    message: str, loaded: tuple[Any, Any, Any] | None = None
) -> dict[str, object]:
    """Return a label and softmax score for one SMS."""
    import torch

    tokenizer, model, device = loaded or load_transformer()
    started = time.perf_counter()
    encoded = tokenizer(message, truncation=True, padding=True, max_length=128, return_tensors="pt").to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(**encoded).logits, dim=-1)[0].cpu().tolist()
    index = int(np.argmax(probabilities))
    return {
        "label": ID2LABEL[index],
        "confidence": float(probabilities[index]),
        "latency_seconds": time.perf_counter() - started,
        "model_identifier": MODEL_ID,
    }


def main() -> None:
    print(json.dumps(train_transformer(), indent=2))


if __name__ == "__main__":
    main()
