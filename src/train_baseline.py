"""Train, persist, and evaluate the TF-IDF Logistic Regression baseline."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import MODEL_DIR, RANDOM_SEED, RESULTS_DIR
from src.data_loader import load_processed_dataset
from src.evaluation import calculate_metrics
from src.preprocessing import split_indices
from src.visualization import save_confusion_matrix, write_json

MODEL_PATH = MODEL_DIR / "logistic_regression.joblib"
METRICS_PATH = RESULTS_DIR / "metrics.json"
PREDICTIONS_PATH = RESULTS_DIR / "predictions.csv"


def build_baseline() -> Pipeline:
    """Construct a sparse unigram/bigram TF-IDF classifier."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
            ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
        ]
    )


def predict_messages(model: Pipeline, messages: list[str]) -> tuple[list[str], list[float]]:
    """Predict labels and per-message wall-clock latency."""
    predictions: list[str] = []
    latencies: list[float] = []
    for message in messages:
        started = time.perf_counter()
        predictions.append(str(model.predict([message])[0]))
        latencies.append(time.perf_counter() - started)
    return predictions, latencies


def load_baseline(path: Path = MODEL_PATH) -> Pipeline:
    """Load a persisted baseline or raise an actionable missing-file error."""
    if not path.is_file():
        raise FileNotFoundError(f"Baseline model not found at {path}; run python -m src.train_baseline.")
    return joblib.load(path)


def train_and_evaluate(frame: pd.DataFrame | None = None) -> dict[str, object]:
    """Fit on the training partition, evaluate once on the held-out test partition."""
    data = frame if frame is not None else load_processed_dataset()
    train_idx, test_idx = split_indices(data)
    train = data.iloc[train_idx]
    test = data.iloc[test_idx]

    model = build_baseline()
    started = time.perf_counter()
    model.fit(train["text"], train["label"])
    training_seconds = time.perf_counter() - started

    messages = test["text"].tolist()
    predictions, latencies = predict_messages(model, messages)
    metrics = calculate_metrics(test["label"].tolist(), predictions, latencies)
    metrics["training_seconds"] = training_seconds
    metrics["model_identifier"] = "scikit-learn TF-IDF + LogisticRegression"
    metrics["test_sample_count"] = len(test)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    existing: dict[str, object] = {}
    if METRICS_PATH.exists():
        existing = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    existing["logistic_regression"] = metrics
    write_json(METRICS_PATH, existing)

    predictions_frame = pd.DataFrame(
        {
            "id": test["id"].tolist(),
            "label": test["label"].tolist(),
            "logistic_regression_prediction": predictions,
            "logistic_regression_latency_seconds": latencies,
        }
    )
    predictions_frame.to_csv(PREDICTIONS_PATH, index=False)
    write_json(
        RESULTS_DIR / "split_indices.json",
        {
            "random_seed": RANDOM_SEED,
            "train_ids": train["id"].tolist(),
            "test_ids": test["id"].tolist(),
        },
    )
    write_json(
        RESULTS_DIR / "experiment_metadata.json",
        {
            "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "dataset_size": len(data),
            "train_size": len(train),
            "test_size": len(test),
            "split_strategy": "StratifiedGroupKFold; exact duplicate SMS texts stay in one partition",
            "random_seed": RANDOM_SEED,
            "models": {"logistic_regression": metrics["model_identifier"]},
        },
    )
    save_confusion_matrix(metrics["confusion_matrix"], "Logistic Regression")
    return metrics


def main() -> None:
    print(json.dumps(train_and_evaluate(), indent=2))


if __name__ == "__main__":
    main()
