"""Text normalization and deterministic dataset splitting."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import RANDOM_SEED

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9']+")


def normalize_text(text: Any) -> str:
    """Convert valid text to a whitespace-normalized string."""
    if not isinstance(text, str):
        return ""
    return " ".join(text.split())


def split_indices(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_SEED,
) -> tuple[list[int], list[int]]:
    """Create a stratified split that keeps exact duplicate texts together."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if frame.empty or frame["label"].nunique() != 2:
        raise ValueError("A non-empty dataset with both labels is required.")

    n_splits = round(1 / test_size)
    if n_splits < 2:
        raise ValueError("test_size results in an invalid number of folds.")
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    train_idx, test_idx = next(
        splitter.split(frame, frame["label"], groups=frame["text"])
    )
    return train_idx.tolist(), test_idx.tolist()
