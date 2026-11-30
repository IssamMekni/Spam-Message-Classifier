"""Run controlled, optional Gemini prompt experiments on the held-out test subset."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Literal

import pandas as pd

from src.config import RANDOM_SEED, RESULTS_DIR
from src.data_loader import load_processed_dataset
from src.evaluation import calculate_metrics, stratified_sample_indices
from src.gemini_classifier import DEFAULT_MODEL, GeminiClassificationError, GeminiClassifier
from src.preprocessing import split_indices
from src.prompt_templates import select_few_shot_examples
from src.visualization import save_gemini_prompt_comparison, write_json

STRATEGIES: tuple[Literal["zero_shot", "few_shot", "strict"], ...] = (
    "zero_shot",
    "few_shot",
    "strict",
)


def _read_predictions() -> pd.DataFrame:
    path = RESULTS_DIR / "predictions.csv"
    if not path.exists():
        raise FileNotFoundError("Run local model experiments before Gemini for a fair comparison.")
    return pd.read_csv(path)


def _model_subset_metrics(
    predictions: pd.DataFrame, sample: pd.DataFrame
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    aligned = sample[["id", "label"]].merge(predictions, on=["id", "label"], how="left")
    for name in ("logistic_regression", "transformer"):
        column = f"{name}_prediction"
        if column in aligned and aligned[column].notna().all():
            latencies = aligned.get(f"{name}_latency_seconds")
            result[name] = calculate_metrics(
                aligned["label"].tolist(),
                aligned[column].tolist(),
                latencies.tolist() if latencies is not None and latencies.notna().all() else None,
            )
    return result


def run_experiments() -> dict[str, Any]:
    """Evaluate every available model and prompting strategy on the same deterministic sample."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_processed_dataset()
    train_idx, test_idx = split_indices(data)
    training = data.iloc[train_idx].reset_index(drop=True)
    test = data.iloc[test_idx].reset_index(drop=True)
    limit = max(1, int(os.getenv("GEMINI_EVAL_LIMIT", "100")))
    selected = stratified_sample_indices(test["label"].tolist(), min(limit, len(test)), RANDOM_SEED)
    sample = test.iloc[selected].reset_index(drop=True)
    sample_path = RESULTS_DIR / "gemini_eval_ids.json"
    write_json(
        sample_path,
        {
            "random_seed": RANDOM_SEED,
            "limit": limit,
            "sample_count": len(sample),
            "sample_ids": sample["id"].tolist(),
        },
    )

    metrics_path = RESULTS_DIR / "metrics.json"
    metrics: dict[str, Any] = (
        json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    )
    comparison = _model_subset_metrics(_read_predictions(), sample)
    metadata_path = RESULTS_DIR / "experiment_metadata.json"
    metadata: dict[str, Any] = (
        json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    )
    metadata["gemini_comparison"] = {
        "status": "unavailable",
        "model_identifier": os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
        "sample_count": len(sample),
        "sample_ids_file": sample_path.name,
        "evaluation_limit": limit,
        "random_seed": RANDOM_SEED,
        "strategies": list(STRATEGIES),
    }

    if not GeminiClassifier.is_configured():
        metadata["gemini_comparison"]["reason"] = "GEMINI_API_KEY is not configured."
        metadata["gemini_comparison"]["local_models_same_subset"] = comparison
        write_json(metadata_path, metadata)
        if comparison:
            metrics["gemini_subset_local_models"] = comparison
            write_json(metrics_path, metrics)
        return metadata["gemini_comparison"]

    classifier = GeminiClassifier()
    examples = select_few_shot_examples(training)
    predictions = _read_predictions()
    sample_metrics: dict[str, Any] = {}
    for strategy in STRATEGIES:
        labels: list[str] = []
        predicted: list[str] = []
        latencies: list[float] = []
        invalid_responses = 0
        api_failures = 0
        total_prompt_tokens = 0
        total_response_tokens = 0
        strategy_predictions: list[str | None] = []
        strategy_latencies: list[float | None] = []
        started = time.perf_counter()
        for message in sample["text"]:
            try:
                output = classifier.classify(
                    message,
                    strategy=strategy,
                    examples=examples if strategy == "few_shot" else None,
                )
                labels.append(output["label"])
                predicted.append(output["label"])
                latencies.append(float(output["latency_seconds"]))
                strategy_predictions.append(output["label"])
                strategy_latencies.append(float(output["latency_seconds"]))
                total_prompt_tokens += output.get("prompt_tokens") or 0
                total_response_tokens += output.get("response_tokens") or 0
            except GeminiClassificationError as exc:
                strategy_predictions.append(None)
                strategy_latencies.append(None)
                if "invalid classification response" in str(exc):
                    invalid_responses += 1
                else:
                    api_failures += 1
            else:
                labels[-1] = str(sample.iloc[len(strategy_predictions) - 1]["label"])

        attempts = len(sample)
        if predicted:
            valid_labels = [
                str(sample.iloc[index]["label"])
                for index, prediction in enumerate(strategy_predictions)
                if prediction is not None
            ]
            result = calculate_metrics(valid_labels, predicted, latencies)
        else:
            result = {"sample_count": 0}
        result.update(
            {
                "model_identifier": classifier.model,
                "prompt_version": strategy,
                "invalid_response_count": invalid_responses,
                "invalid_response_rate": invalid_responses / attempts if attempts else 0,
                "api_failure_count": api_failures,
                "api_failure_rate": api_failures / attempts if attempts else 0,
                "attempt_count": attempts,
                "experiment_duration_seconds": time.perf_counter() - started,
                "prompt_tokens_reported": total_prompt_tokens,
                "response_tokens_reported": total_response_tokens,
                "cost_estimate": None,
            }
        )
        sample_metrics[f"gemini_{strategy}"] = result
        predictions[f"gemini_{strategy}_prediction"] = predictions.get("id").map(
            dict(zip(sample["id"], strategy_predictions))
        )
        predictions[f"gemini_{strategy}_latency_seconds"] = predictions.get("id").map(
            dict(zip(sample["id"], strategy_latencies))
        )

    prediction_path = RESULTS_DIR / "predictions.csv"
    predictions.to_csv(prediction_path, index=False)
    metrics["gemini_subset_local_models"] = comparison
    metrics.update(sample_metrics)
    write_json(metrics_path, metrics)
    metadata["gemini_comparison"].update(
        {"status": "completed", "model_identifier": classifier.model, "results": sample_metrics}
    )
    metadata["gemini_comparison"]["local_models_same_subset"] = comparison
    write_json(metadata_path, metadata)
    save_gemini_prompt_comparison(sample_metrics)
    return metadata["gemini_comparison"]


def main() -> None:
    print(json.dumps(run_experiments(), indent=2))


if __name__ == "__main__":
    main()
