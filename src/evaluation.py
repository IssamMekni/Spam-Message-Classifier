"""Shared classification metrics and deterministic evaluation sampling."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import json
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from src.config import FIGURE_DIR, LABELS, RANDOM_SEED, RESULTS_DIR
from src.visualization import (
    save_gemini_prompt_comparison,
    save_latency_comparison,
    save_metric_comparisons,
    write_json,
)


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


def run_evaluation() -> dict[str, object]:
    """Generate comparisons and error analysis using only saved real predictions."""
    metrics_path = RESULTS_DIR / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError("Run model training before evaluating saved predictions.")
    metrics: dict[str, dict[str, object]] = json.loads(metrics_path.read_text(encoding="utf-8"))
    local_metrics = {
        key: metrics[key]
        for key in ("logistic_regression", "huggingface_transformer")
        if key in metrics
    }
    if local_metrics:
        save_metric_comparisons(local_metrics)
        save_latency_comparison(local_metrics)

    gemini_subset: dict[str, dict[str, object]] = dict(
        metrics.get("gemini_subset_local_models", {})
    )
    gemini_subset.update(
        {
            key: value
            for key, value in metrics.items()
            if key in ("gemini_zero_shot", "gemini_few_shot", "gemini_strict")
        }
    )
    if gemini_subset:
        save_metric_comparisons(
            gemini_subset, prefix="gemini_subset_model_comparison"
        )
        save_latency_comparison(
            gemini_subset, output_dir=FIGURE_DIR, prefix="gemini_subset_latency_comparison"
        )
        save_gemini_prompt_comparison(metrics)

    from src.error_analysis import analyze_errors

    errors = analyze_errors()
    summary: dict[str, object] = {
        "full_test_set": local_metrics,
        "gemini_subset_comparison": gemini_subset,
        "error_counts": {
            model: {
                "false_positive_count": result["false_positive_count"],
                "false_negative_count": result["false_negative_count"],
            }
            for model, result in errors.items()
        },
        "figures_generated": sorted(path.name for path in FIGURE_DIR.glob("*.png")),
    }
    write_json(RESULTS_DIR / "evaluation_summary.json", summary)
    return summary


def main() -> None:
    print(json.dumps(run_evaluation(), indent=2))


if __name__ == "__main__":
    main()
