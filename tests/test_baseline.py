import joblib
import pytest

from src.train_baseline import build_baseline, load_baseline, predict_messages


def test_baseline_trains_predicts_and_serializes(tmp_path):
    messages = [
        "please call me when you arrive",
        "are we meeting after class",
        "can you bring the notes",
        "see you at the station",
        "win a free prize now",
        "claim your urgent cash reward",
        "free entry call this number",
        "you won a mobile prize",
    ]
    labels = ["ham"] * 4 + ["spam"] * 4
    model = build_baseline().fit(messages, labels)
    predictions, latencies = predict_messages(model, messages)

    assert set(predictions) <= {"ham", "spam"}
    assert len(latencies) == len(messages)
    assert all(value >= 0 for value in latencies)

    path = tmp_path / "baseline.joblib"
    joblib.dump(model, path)
    reloaded = load_baseline(path)
    assert reloaded.predict(["free prize now"])[0] in {"ham", "spam"}


def test_missing_baseline_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_baseline"):
        load_baseline(tmp_path / "missing.joblib")
