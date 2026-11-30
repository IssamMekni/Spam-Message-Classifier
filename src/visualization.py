"""Shared plotting helpers for evaluation results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.config import FIGURE_DIR, LABELS

sns.set_theme(style="whitegrid", context="notebook")


def save_confusion_matrix(
    matrix: list[list[int]], model_name: str, output_dir: Path = FIGURE_DIR
) -> Path:
    """Render a labeled confusion matrix and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        np.asarray(matrix),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
        cbar=False,
        ax=axis,
    )
    axis.set(title=f"Confusion matrix — {model_name}", xlabel="Predicted label", ylabel="True label")
    figure.tight_layout()
    path = output_dir / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def save_metric_comparisons(
    metrics: dict[str, dict[str, Any]], output_dir: Path = FIGURE_DIR
) -> list[Path]:
    """Create comparison charts only for metrics present in real model results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for metric in ("accuracy", "f1", "recall"):
        available = {
            model: float(values[metric])
            for model, values in metrics.items()
            if metric in values and values[metric] is not None
        }
        if not available:
            continue
        figure, axis = plt.subplots(figsize=(max(7, len(available) * 1.6), 5))
        sns.barplot(x=list(available), y=list(available.values()), hue=list(available), legend=False, ax=axis)
        axis.set(title=f"Model comparison — {metric.replace('_', ' ').title()}",
                 xlabel="Model", ylabel=metric.replace("_", " ").title(), ylim=(0, 1))
        axis.tick_params(axis="x", rotation=20)
        figure.tight_layout()
        path = output_dir / f"model_comparison_{metric}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)
    return paths


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON with stable formatting and create the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
