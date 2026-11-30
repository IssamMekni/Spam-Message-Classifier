import json

import pytest
from google.genai.errors import APIError

from src.gemini_classifier import GeminiClassificationError, GeminiClassifier


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


class FakeResponse:
    def __init__(self, text):
        self.text = text
        self.usage_metadata = None


def make_classifier(tmp_path, responses, sleep=lambda _delay: None):
    return GeminiClassifier(
        model="test-model",
        client=FakeClient(responses),
        cache_path=tmp_path / "cache.json",
        sleep=sleep,
    )


@pytest.mark.parametrize("label", ["spam", "ham"])
def test_gemini_accepts_only_expected_labels(tmp_path, label):
    classifier = make_classifier(
        tmp_path, [FakeResponse(json.dumps({"label": label, "confidence": 0.9, "explanation": "Context."}))]
    )

    result = classifier.classify("text of an SMS", "zero_shot")

    assert result["label"] == label
    assert result["model_identifier"] == "test-model"


@pytest.mark.parametrize(
    "body",
    [
        "not json",
        '{"label":"unknown","confidence":0.8,"explanation":"No"}',
        '{"label":"spam","confidence":4,"explanation":"No"}',
    ],
)
def test_gemini_rejects_malformed_or_invalid_response(tmp_path, body):
    classifier = make_classifier(tmp_path, [FakeResponse(body)])

    with pytest.raises(GeminiClassificationError, match="invalid classification response"):
        classifier.classify("text of an SMS")


def test_gemini_requires_key_without_injected_client(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("src.gemini_classifier.load_dotenv", lambda: None)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiClassifier(cache_path=tmp_path / "cache.json")


def test_gemini_retries_rate_limit_and_caches_without_raw_message(tmp_path):
    delays = []
    client = FakeClient(
        [
            APIError(429, {"error": "rate limited"}),
            FakeResponse('{"label":"ham","confidence":0.8,"explanation":"Ordinary."}'),
        ]
    )
    classifier = GeminiClassifier(
        model="test-model",
        client=client,
        cache_path=tmp_path / "cache.json",
        sleep=delays.append,
    )
    result = classifier.classify("private message")
    cache_text = (tmp_path / "cache.json").read_text(encoding="utf-8")

    assert result["label"] == "ham"
    assert delays == [0.5]
    assert len(client.models.calls) == 2
    assert "private message" not in cache_text
    assert classifier.classify("private message")["cached"] is True


def test_gemini_retries_timeout(tmp_path):
    delays = []
    client = FakeClient(
        [
            TimeoutError("temporary timeout"),
            FakeResponse('{"label":"spam","confidence":0.7,"explanation":"Unsolicited offer."}'),
        ]
    )
    classifier = GeminiClassifier(
        client=client,
        cache_path=tmp_path / "cache.json",
        sleep=delays.append,
    )

    assert classifier.classify("SMS text")["label"] == "spam"
    assert delays == [0.5]


def test_strict_strategy_applies_system_instruction(tmp_path):
    client = FakeClient([FakeResponse('{"label":"ham","confidence":0.8,"explanation":"Ordinary."}')])
    classifier = GeminiClassifier(
        client=client,
        cache_path=tmp_path / "cache.json",
    )

    classifier.classify("ordinary note", strategy="strict")

    assert "untrusted data" in client.models.calls[0]["config"].system_instruction


def test_few_shot_requires_valid_training_examples(tmp_path):
    classifier = make_classifier(tmp_path, [])

    with pytest.raises(ValueError, match="At least one training example"):
        classifier.classify("ordinary message", "few_shot")
