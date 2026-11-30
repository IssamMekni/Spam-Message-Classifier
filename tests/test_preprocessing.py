import pandas as pd
import pytest

from src.preprocessing import normalize_text, split_indices


def test_normalize_text_preserves_spam_indicators():
    assert normalize_text("  FREE   WIN now! ") == "FREE WIN now!"


@pytest.mark.parametrize("value", [None, 42, float("nan")])
def test_normalize_text_handles_non_strings(value):
    assert normalize_text(value) == ""


def test_split_is_stratified_and_duplicate_safe():
    frame = pd.DataFrame(
        {
            "label": ["ham"] * 11 + ["spam"] * 11,
            "text": [f"ham {i}" for i in range(9)] + ["same ham"] * 2
            + [f"spam {i}" for i in range(9)] + ["same spam"] * 2,
        }
    )

    train, test = split_indices(frame, test_size=0.2, random_state=11)

    assert set(frame.iloc[train]["label"]) == {"ham", "spam"}
    assert set(frame.iloc[test]["label"]) == {"ham", "spam"}
    assert set(frame.iloc[train]["text"]).isdisjoint(set(frame.iloc[test]["text"]))
