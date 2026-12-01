import pandas as pd
import pytest

from src.data_loader import load_processed_dataset, validate_dataset
from src.config import DATASET_FILE


def test_downloaded_dataset_is_valid_and_processed():
    frame = load_processed_dataset()

    assert DATASET_FILE.is_file()
    assert len(frame) == 5572
    assert set(frame["label"]) == {"ham", "spam"}
    assert {"id", "label", "text"}.issubset(frame.columns)
    assert frame["text"].str.strip().ne("").all()


def test_validation_rejects_unknown_labels(tmp_path):
    invalid = tmp_path / "invalid.tsv"
    invalid.write_text("ham\tordinary message\njunk\tother message\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid or missing labels"):
        validate_dataset(invalid)


def test_validation_rejects_empty_messages(tmp_path):
    invalid = tmp_path / "empty.tsv"
    invalid.write_text("ham\t\nspam\toffer\n", encoding="utf-8")

    with pytest.raises(ValueError, match="empty SMS"):
        validate_dataset(invalid)
