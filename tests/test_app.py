import pandas as pd
import pytest

import app


def test_available_models_only_reports_existing_artifacts_and_configured_api(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(app, "TRANSFORMER_DIR", tmp_path / "missing-transformer")
    monkeypatch.setattr(app.GeminiClassifier, "is_configured", staticmethod(lambda: False))

    assert app.available_models() == []


def test_available_models_shows_gemini_strategies_when_configured(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(app, "TRANSFORMER_DIR", tmp_path / "missing-transformer")
    monkeypatch.setattr(app.GeminiClassifier, "is_configured", staticmethod(lambda: True))

    assert app.available_models() == [
        "Gemini — Zero-Shot",
        "Gemini — Few-Shot",
        "Gemini — Strict System Prompt",
    ]


@pytest.mark.parametrize(
    ("model_name", "strategy"),
    [
        ("Gemini — Zero-Shot", "zero_shot"),
        ("Gemini — Few-Shot", "few_shot"),
        ("Gemini — Strict System Prompt", "strict"),
    ],
)
def test_gemini_model_selection_dispatches_strategy_without_network(
    monkeypatch, model_name, strategy
):
    class FakeClassifier:
        def __init__(self):
            self.arguments = None

        def classify(self, message, strategy, examples=None):
            self.arguments = (message, strategy, examples)
            return {"label": "spam", "model_identifier": "fake-gemini"}

    classifier = FakeClassifier()
    monkeypatch.setattr(app, "_gemini", lambda: classifier)
    monkeypatch.setattr(app, "_few_shot_examples", lambda: [{"text": "example", "label": "spam"}])

    result = app.classify_message(model_name, "test SMS")

    assert result["label"] == "spam"
    assert classifier.arguments[0:2] == ("test SMS", strategy)
    if strategy == "few_shot":
        assert classifier.arguments[2] == [{"text": "example", "label": "spam"}]
    else:
        assert classifier.arguments[2] is None


def test_batch_classification_preserves_rows_and_marks_empty_messages(monkeypatch):
    calls = []

    def fake_classify(model_name, message):
        calls.append((model_name, message))
        return {"label": "ham", "latency_seconds": 0.01}

    progress = []
    monkeypatch.setattr(app, "classify_message", fake_classify)
    frame = pd.DataFrame({"sms": ["hello", None, "goodbye"], "source": [1, 2, 3]})

    result = app.classify_batch(frame, "sms", "Logistic Regression", 2, progress.append)

    assert result["predicted_label"].iloc[0] == "ham"
    assert pd.isna(result["predicted_label"].iloc[1])
    assert result["error"].iloc[1] == "Empty SMS message."
    assert result["source"].tolist() == [1, 2]
    assert calls == [("Logistic Regression", "hello")]
    assert progress == [0.5, 1.0]


@pytest.mark.parametrize(
    ("text_column", "limit"),
    [("missing", None), ("sms", 0)],
)
def test_batch_classification_validates_column_and_limit(text_column, limit):
    frame = pd.DataFrame({"sms": ["hello"]})

    with pytest.raises(ValueError):
        app.classify_batch(frame, text_column, "Logistic Regression", limit)
