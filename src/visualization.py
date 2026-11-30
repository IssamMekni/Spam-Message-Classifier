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
    metrics: dict[str, dict[str, Any]],
    output_dir: Path = FIGURE_DIR,
    prefix: str = "model_comparison",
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
        path = output_dir / f"{prefix}_{metric}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)
    return paths


def save_latency_comparison(
    metrics: dict[str, dict[str, Any]],
    output_dir: Path = FIGURE_DIR,
    prefix: str = "inference_latency_comparison",
) -> Path | None:
    """Plot average per-message latency for models with measured values."""
    available = {
        model: float(values["average_latency_seconds"])
        for model, values in metrics.items()
        if values.get("average_latency_seconds") is not None
    }
    if not available:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(max(7, len(available) * 1.6), 5))
    sns.barplot(x=list(available), y=list(available.values()), hue=list(available), legend=False, ax=axis)
    axis.set(title="Average inference latency", xlabel="Model", ylabel="Seconds per message")
    axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    path = output_dir / f"{prefix}.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def save_gemini_prompt_comparison(
    metrics: dict[str, dict[str, Any]], output_dir: Path = FIGURE_DIR
) -> Path | None:
    """Plot prompt-strategy F1 only when actual Gemini predictions were evaluated."""
    available = {
        key.removeprefix("gemini_").replace("_", " ").title(): float(values["f1"])
        for key, values in metrics.items()
        if key.startswith("gemini_")
        and key != "gemini_subset_local_models"
        and values.get("f1") is not None
    }
    if not available:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    sns.barplot(x=list(available), y=list(available.values()), hue=list(available), legend=False, ax=axis)
    axis.set(title="Gemini prompting strategy comparison", xlabel="Prompt strategy", ylabel="Spam F1", ylim=(0, 1))
    figure.tight_layout()
    path = output_dir / "gemini_prompt_strategy_comparison.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON with stable formatting and create the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
