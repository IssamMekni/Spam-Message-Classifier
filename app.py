"""Streamlit interface for local and optional Gemini SMS classification."""

from __future__ import annotations

import io
import json
import os
import time
from typing import Any

import pandas as pd
import streamlit as st

from src.config import MODEL_DIR, RESULTS_DIR
from src.data_loader import load_processed_dataset
from src.gemini_classifier import GeminiClassificationError, GeminiClassifier
from src.preprocessing import split_indices
from src.prompt_templates import select_few_shot_examples
from src.train_baseline import MODEL_PATH, load_baseline
from src.train_transformer import TRANSFORMER_DIR, load_transformer, predict_transformer

MODEL_OPTIONS = {
    "Logistic Regression": "logistic_regression",
    "Hugging Face Transformer (BERT-Tiny)": "transformer",
    "Gemini — Zero-Shot": "gemini_zero_shot",
    "Gemini — Few-Shot": "gemini_few_shot",
    "Gemini — Strict System Prompt": "gemini_strict",
}


@st.cache_resource
def _baseline():
    return load_baseline()


@st.cache_resource
def _transformer():
    return load_transformer()


@st.cache_resource
def _gemini():
    return GeminiClassifier()


@st.cache_data
def _few_shot_examples() -> list[dict[str, str]]:
    data = load_processed_dataset()
    train_idx, _ = split_indices(data)
    return select_few_shot_examples(data.iloc[train_idx].reset_index(drop=True))


def available_models() -> list[str]:
    models: list[str] = []
    if MODEL_PATH.is_file():
        models.append("Logistic Regression")
    if (TRANSFORMER_DIR / "config.json").is_file():
        models.append("Hugging Face Transformer (BERT-Tiny)")
    if GeminiClassifier.is_configured():
        models.extend(
            ["Gemini — Zero-Shot", "Gemini — Few-Shot", "Gemini — Strict System Prompt"]
        )
    return models


def classify_message(model_name: str, message: str) -> dict[str, Any]:
    """Run one classification using a model that has been trained or configured."""
    if not message.strip():
        raise ValueError("Enter a non-empty SMS message.")
    if model_name == "Logistic Regression":
        started = time.perf_counter()
        label = str(_baseline().predict([message])[0])
        return {
            "label": label,
            "latency_seconds": time.perf_counter() - started,
            "model_identifier": "TF-IDF + Logistic Regression",
        }
    if model_name == "Hugging Face Transformer (BERT-Tiny)":
        return predict_transformer(message, _transformer())
    if model_name.startswith("Gemini"):
        strategy = {
            "Gemini — Zero-Shot": "zero_shot",
            "Gemini — Few-Shot": "few_shot",
            "Gemini — Strict System Prompt": "strict",
        }[model_name]
        result = _gemini().classify(
            message,
            strategy=strategy,
            examples=_few_shot_examples() if strategy == "few_shot" else None,
        )
        return result
    raise ValueError(f"Model is unavailable or unknown: {model_name}")


def classify_batch(
    frame: pd.DataFrame,
    text_column: str,
    model_name: str,
    max_messages: int | None = None,
    progress_callback: Any | None = None,
) -> pd.DataFrame:
    """Classify a CSV-derived frame, preserving source columns and row order."""
    if frame.empty or not len(frame.columns):
        raise ValueError("The CSV file has no records or columns.")
    if text_column not in frame.columns:
        raise ValueError(f"Text column does not exist: {text_column}")
    limit = len(frame) if max_messages is None else max_messages
    if limit <= 0:
        raise ValueError("max_messages must be positive.")
    limit = min(limit, len(frame))
    result = frame.iloc[:limit].copy()
    outputs: list[dict[str, Any]] = []
    for index, value in enumerate(result[text_column].tolist()):
        message = value if isinstance(value, str) else ""
        if not message.strip():
            outputs.append(
                {"label": None, "error": "Empty SMS message.", "latency_seconds": None}
            )
        else:
            try:
                outputs.append(classify_message(model_name, message))
            except (FileNotFoundError, GeminiClassificationError, ValueError) as exc:
                outputs.append({"label": None, "error": str(exc), "latency_seconds": None})
        if progress_callback is not None:
            progress_callback((index + 1) / limit)
    result["predicted_label"] = [row.get("label") for row in outputs]
    result["latency_seconds"] = [row.get("latency_seconds") for row in outputs]
    result["error"] = [row.get("error") for row in outputs]
    return result


def _show_classification(result: dict[str, Any]) -> None:
    if result["label"] == "spam":
        st.error("Predicted label: SPAM")
    else:
        st.success("Predicted label: HAM")
    if "confidence" in result:
        score_title = (
            "Gemini-reported confidence"
            if result.get("model_identifier", "").startswith("gemini")
            else "Transformer model score (uncalibrated)"
        )
        st.metric(score_title, f"{result['confidence']:.1%}")
    st.caption(
        f"Model: {result.get('model_identifier', 'unknown')} · "
        f"Latency: {result.get('latency_seconds', 0):.4f} s"
    )
    if result.get("explanation"):
        st.write(f"Short explanation: {result['explanation']}")
    st.caption("This is an experimental classifier, not a guaranteed fraud detector.")


def main() -> None:
    st.set_page_config(page_title="SMS Spam Detection", page_icon="SMS", layout="wide")
    st.title("SMS Spam Detection — Traditional ML vs Transformers vs Gemini")
    st.write("Compare a trained local baseline, a compact fine-tuned Transformer, and optional Gemini prompts.")
    if not GeminiClassifier.is_configured():
        st.warning("Gemini is not configured. Set GEMINI_API_KEY in a local .env file to enable it.")
    st.info("Messages classified with Gemini are sent to Google's API. Do not submit sensitive SMS content.")

    single, batch, dashboard, about = st.tabs(
        ["Single Message", "Batch CSV", "Model Comparison", "About & Methodology"]
    )

    with single:
        options = available_models()
        if not options:
            st.error("No trained model is available. Train the Logistic Regression model first.")
        else:
            chosen = st.selectbox("Classification model", options, key="single_model")
            message = st.text_area("SMS message", max_chars=5000, key="single_message")
            if st.button("Classify message", type="primary"):
                try:
                    _show_classification(classify_message(chosen, message))
                except (FileNotFoundError, GeminiClassificationError, ValueError) as exc:
                    st.error(str(exc))

    with batch:
        uploaded = st.file_uploader("Upload a CSV file", type=["csv"], max_upload_size=10)
        if uploaded is not None:
            try:
                frame = pd.read_csv(io.BytesIO(uploaded.getvalue()))
            except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
                st.error(f"Could not read the CSV file: {exc}")
            else:
                if frame.empty or not len(frame.columns):
                    st.error("The CSV file has no records or columns.")
                else:
                    text_column = st.selectbox("SMS text column", frame.columns.tolist())
                    options = available_models()
                    if options:
                        chosen = st.selectbox("Batch model", options, key="batch_model")
                        limit = len(frame)
                        if chosen.startswith("Gemini"):
                            limit = min(limit, max(1, int(os.getenv("GEMINI_EVAL_LIMIT", "100"))))
                            if len(frame) > limit:
                                st.warning(f"Gemini batch limited to the first {limit} rows by GEMINI_EVAL_LIMIT.")
                        if st.button("Classify CSV"):
                            progress = st.progress(0)
                            result = classify_batch(
                                frame,
                                text_column,
                                chosen,
                                max_messages=limit,
                                progress_callback=progress.progress,
                            )
                            st.dataframe(result, use_container_width=True)
                            st.download_button(
                                "Download classifications CSV",
                                result.to_csv(index=False).encode("utf-8"),
                                file_name="sms_classifications.csv",
                                mime="text/csv",
                            )
                    else:
                        st.error("No trained or configured model is available.")

    with dashboard:
        metrics_path = RESULTS_DIR / "metrics.json"
        if not metrics_path.exists():
            st.info("No evaluation results exist yet. Run the local experiments first.")
        else:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            def show_metric_group(title: str, entries: dict[str, dict[str, Any]]) -> None:
                if not entries:
                    return
                st.subheader(title)
                summary = pd.DataFrame(
                    [
                        {
                            "Model": name.replace("_", " ").title(),
                            "Samples": values.get("sample_count"),
                            "Accuracy": values.get("accuracy"),
                            "Precision (spam)": values.get("precision"),
                            "Recall (spam)": values.get("recall"),
                            "F1 (spam)": values.get("f1"),
                            "Macro F1": values.get("macro_f1"),
                            "Avg latency (s)": values.get("average_latency_seconds"),
                        }
                        for name, values in entries.items()
                    ]
                )
                st.dataframe(summary, use_container_width=True)
                for name, values in entries.items():
                    matrix = values.get("confusion_matrix")
                    if matrix:
                        st.caption(name.replace("_", " ").title())
                        st.write(
                            pd.DataFrame(
                                matrix,
                                index=["Actual ham", "Actual spam"],
                                columns=["Predicted ham", "Predicted spam"],
                            )
                        )

            full_test = {
                name: metrics[name]
                for name in ("logistic_regression", "huggingface_transformer")
                if name in metrics
            }
            show_metric_group("Full held-out test set", full_test)
            gemini_subset = dict(metrics.get("gemini_subset_local_models", {}))
            gemini_subset.update(
                {
                    name: metrics[name]
                    for name in ("gemini_zero_shot", "gemini_few_shot", "gemini_strict")
                    if name in metrics
                }
            )
            show_metric_group("Matching Gemini comparison subset", gemini_subset)
            if not full_test and not gemini_subset:
                st.info("No model metrics are available yet.")
            for figure_name in (
                "model_comparison_accuracy.png",
                "model_comparison_f1.png",
                "model_comparison_recall.png",
                "inference_latency_comparison.png",
                "gemini_prompt_strategy_comparison.png",
            ):
                figure_path = RESULTS_DIR.parent / "figures" / figure_name
                if figure_path.is_file():
                    st.image(str(figure_path), caption=figure_name.replace("_", " ").removesuffix(".png"))
            if not GeminiClassifier.is_configured():
                st.caption("Gemini metric panels appear only after a real API experiment has run.")

    with about:
        st.subheader("Objective")
        st.write("Classify incoming SMS messages as ham (legitimate) or spam (unsolicited or unwanted).")
        st.subheader("Dataset and models")
        st.write(
            "Experiments use the public UCI SMS Spam Collection. The local baseline combines TF-IDF "
            "features with Logistic Regression. The Transformer is a fine-tuned, compact English BERT "
            "encoder. Optional Gemini experiments compare zero-shot, few-shot, and strict structured-output prompts."
        )
        st.subheader("Evaluation and limitations")
        st.write(
            "A stratified held-out split keeps exact duplicate messages together. Spam recall matters because "
            "missed spam remains in the inbox; false positives can hide legitimate messages. This historic, "
            "English-language dataset may not represent current scams, languages, or user populations. "
            "API models add privacy, availability, latency, and cost concerns. Treat every prediction as a "
            "decision aid, not proof of fraud."
        )


if __name__ == "__main__":
    main()
