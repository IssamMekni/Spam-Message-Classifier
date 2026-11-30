import pytest

from src.train_transformer import ID2LABEL, LABEL2ID, load_transformer, predict_transformer


def test_transformer_label_mapping_is_explicit():
    assert LABEL2ID == {"ham": 0, "spam": 1}
    assert ID2LABEL == {0: "ham", 1: "spam"}


def test_missing_transformer_files_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_transformer"):
        load_transformer(tmp_path)


def test_prediction_interface_returns_valid_label_and_confidence():
    import torch
    from transformers import BatchEncoding

    class Tokenizer:
        def __call__(self, *_args, **_kwargs):
            return BatchEncoding({"input_ids": torch.tensor([[101, 102]])})

    class Model:
        def __call__(self, **_kwargs):
            return type("Output", (), {"logits": torch.tensor([[0.0, 3.0]])})()

    result = predict_transformer("claim your prize", (Tokenizer(), Model(), torch.device("cpu")))

    assert result["label"] == "spam"
    assert 0 <= result["confidence"] <= 1
    assert result["latency_seconds"] >= 0
