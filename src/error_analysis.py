"""Generate a privacy-conscious error analysis from actual held-out predictions."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PROCESSED_DATASET, RESULTS_DIR
from src.data_loader import load_processed_dataset
from src.visualization import write_json

URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(r"(?<!\w)\+?\d[\d\s()./-]{5,}\d(?!\w)")
LONG_DIGITS_PATTERN = re.compile(r"\b\d{7,}\b")
PERSON_CONTEXT_PATTERN = re.compile(
    r"\b(?:look for|ask for)\s+[A-Z][a-z]{2,}\b",
    re.IGNORECASE,
)


def redact_message(message: str, max_characters: int = 200) -> str:
    """Redact common direct identifiers and truncate a representative example."""
    redacted = URL_PATTERN.sub("[URL]", message)
    redacted = EMAIL_PATTERN.sub("[EMAIL]", redacted)
    redacted = PHONE_PATTERN.sub("[PHONE]", redacted)
    redacted = LONG_DIGITS_PATTERN.sub("[NUMBER]", redacted)
    redacted = PERSON_CONTEXT_PATTERN.sub("[PERSON]", redacted)
    return redacted[:max_characters] + ("..." if len(redacted) > max_characters else "")


def analyze_errors(
    frame: pd.DataFrame | None = None,
    predictions_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Count false positives/negatives and save redacted examples from model outputs."""
    data = frame if frame is not None else load_processed_dataset()
    path = predictions_path or RESULTS_DIR / "predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Prediction file is missing: {path}")
    predictions = pd.read_csv(path, dtype={"id": str})
    data = data.copy()
    data["id"] = data["id"].astype(str)
    merged = data[["id", "label", "text"]].merge(
        predictions, on=["id", "label"], how="inner", validate="one_to_one"
    )
    model_columns = {
        "logistic_regression": "logistic_regression_prediction",
        "huggingface_transformer": "transformer_prediction",
    }
    results: dict[str, Any] = {}
    for model_name, column in model_columns.items():
        if column not in merged:
            continue
        valid = merged[merged[column].notna()].copy()
        errors = valid[valid["label"] != valid[column]]
        false_positives = errors[(errors["label"] == "ham") & (errors[column] == "spam")]
        false_negatives = errors[(errors["label"] == "spam") & (errors[column] == "ham")]
        examples: list[dict[str, Any]] = []
        for error_type, group in (("false_positive", false_positives), ("false_negative", false_negatives)):
            for _, row in group.head(3).iterrows():
                examples.append(
                    {
                        "error_type": error_type,
                        "true_label": row["label"],
                        "predicted_label": row[column],
                        "message_redacted": redact_message(str(row["text"])),
                        "character_count": len(str(row["text"])),
                        "word_count": len(str(row["text"]).split()),
                    }
                )
        results[model_name] = {
            "evaluated_samples": int(len(valid)),
            "false_positive_count": int(len(false_positives)),
            "false_negative_count": int(len(false_negatives)),
            "median_false_positive_characters": (
                float(false_positives["text"].str.len().median()) if not false_positives.empty else None
            ),
            "median_false_negative_characters": (
                float(false_negatives["text"].str.len().median()) if not false_negatives.empty else None
            ),
            "representative_errors": examples,
        }

    output = output_path or RESULTS_DIR / "error_analysis.json"
    write_json(output, results)
    return results


def main() -> None:
    print(json.dumps(analyze_errors(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
