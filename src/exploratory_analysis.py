"""Exploratory analysis and publication-ready dataset figures."""

from __future__ import annotations

import json
import re
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURE_DIR, RESULTS_DIR
from src.data_loader import load_processed_dataset

sns.set_theme(style="whitegrid", context="notebook")
TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def run_eda(frame: pd.DataFrame) -> dict[str, object]:
    """Calculate dataset characteristics, save figures, and return summary values."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = frame.copy()
    data["character_count"] = data["text"].str.len()
    data["word_count"] = data["text"].str.findall(TOKEN_RE).str.len()
    counts = data["label"].value_counts().reindex(["ham", "spam"], fill_value=0)
    summary: dict[str, object] = {
        "total_messages": int(len(data)),
        "class_counts": {label: int(counts[label]) for label in counts.index},
        "class_percentages": {
            label: round(float(counts[label] / len(data) * 100), 3) for label in counts.index
        },
        "missing_values": {key: int(value) for key, value in data.isna().sum().items()},
        "exact_duplicate_text_rows": int(data["text"].duplicated(keep=False).sum()),
        "unique_message_texts": int(data["text"].nunique()),
        "message_length": {
            label: {
                "mean": round(float(group["character_count"].mean()), 2),
                "median": round(float(group["character_count"].median()), 2),
            }
            for label, group in data.groupby("label")
        },
        "word_count": {
            label: {
                "mean": round(float(group["word_count"].mean()), 2),
                "median": round(float(group["word_count"].median()), 2),
            }
            for label, group in data.groupby("label")
        },
    }

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, legend=False, ax=ax)
    ax.set(title="SMS messages by class", xlabel="Class", ylabel="Number of messages")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "class_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(
        data=data, x="character_count", hue="label", bins=50, element="step",
        stat="density", common_norm=False, ax=ax,
    )
    ax.set(title="SMS character length by class", xlabel="Characters per message", ylabel="Density")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "message_length_by_class.png", dpi=160)
    plt.close(fig)

    for column, title, filename, xlabel in (
        ("word_count", "Word count by class", "word_count_by_class.png", "Words per message"),
        ("character_count", "Character count by class", "character_count_by_class.png", "Characters per message"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(data=data, x="label", y=column, hue="label", legend=False, ax=ax)
        ax.set(title=title, xlabel="Class", ylabel=xlabel)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / filename, dpi=160)
        plt.close(fig)

    top_words: dict[str, list[dict[str, object]]] = {}
    for label in ("ham", "spam"):
        words = Counter(
            word.lower()
            for message in data.loc[data["label"] == label, "text"]
            for word in TOKEN_RE.findall(message)
            if len(word) > 1
        )
        top_words[label] = [{"word": word, "count": count} for word, count in words.most_common(15)]
    plot_words = pd.DataFrame(
        [{"class": label, **item} for label, items in top_words.items() for item in items]
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=plot_words, x="count", y="word", hue="class", ax=ax)
    ax.set(title="Most frequent message tokens by class", xlabel="Token count", ylabel="Token")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "frequent_words_by_class.png", dpi=160)
    plt.close(fig)

    summary["most_frequent_words"] = top_words
    (RESULTS_DIR / "eda_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    summary = run_eda(load_processed_dataset())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
