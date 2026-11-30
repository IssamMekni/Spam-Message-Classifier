"""Shared classification metrics and deterministic evaluation sampling."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from src.config import LABELS, RANDOM_SEED


def calculate_metrics(
    y_true: Sequence[str], y_pred: Sequence[str], latencies: Sequence[float] | None = None
) -> dict[str, object]:
    """Calculate classification metrics with spam as the positive class."""
    if len(y_true) == 0:
        raise ValueError("Cannot evaluate an empty set of predictions.")
    if len(y_true) != len(y_pred):
        raise ValueError("True and predicted labels must have equal lengths.")
    invalid = (set(y_true) | set(y_pred)) - set(LABELS)
    if invalid:
        raise ValueError(f"Invalid labels: {sorted(invalid)}")
    if latencies is not None and len(latencies) != len(y_true):
        raise ValueError("Latency values must align with predictions.")

    metrics: dict[str, object] = {
        "sample_count": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label="spam", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label="spam", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label="spam", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
        ),
    }
    if latencies is not None:
        if any(value < 0 for value in latencies):
            raise ValueError("Latency values cannot be negative.")
        metrics["total_inference_seconds"] = float(sum(latencies))
        metrics["average_latency_seconds"] = float(np.mean(latencies))
        metrics["median_latency_seconds"] = float(np.median(latencies))
    return metrics


def stratified_sample_indices(
    labels: Sequence[str], limit: int, random_state: int = RANDOM_SEED
) -> list[int]:
    """Select a reproducible class-stratified sample from an ordered label list."""
    if limit <= 0:
        raise ValueError("limit must be positive.")
    if not labels:
        return []
    if limit >= len(labels):
        return list(range(len(labels)))
    indices = np.arange(len(labels))
    selected, _ = train_test_split(
        indices,
        train_size=limit,
        stratify=np.asarray(labels),
        random_state=random_state,
    )
    return sorted(selected.tolist())
