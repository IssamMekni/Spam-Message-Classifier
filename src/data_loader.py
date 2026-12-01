"""Acquisition, validation, and processing for the UCI SMS Spam Collection."""

from __future__ import annotations

import hashlib
import logging
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from src.config import (
    DATASET_ARCHIVE,
    DATASET_FILE,
    DATASET_URL,
    LABELS,
    PROCESSED_DATASET,
    RAW_DIR,
)
from src.preprocessing import normalize_text

LOGGER = logging.getLogger(__name__)


def download_dataset() -> Path:
    """Download and extract UCI data only when a valid local dataset is absent."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if DATASET_FILE.exists() and DATASET_FILE.stat().st_size:
        validate_dataset(DATASET_FILE)
        return DATASET_FILE

    if not DATASET_ARCHIVE.exists():
        try:
            urllib.request.urlretrieve(DATASET_URL, DATASET_ARCHIVE)
        except (OSError, TimeoutError) as exc:
            raise RuntimeError(f"Unable to download the dataset from {DATASET_URL}") from exc

    if not zipfile.is_zipfile(DATASET_ARCHIVE):
        raise ValueError(f"Downloaded archive is not a valid ZIP file: {DATASET_ARCHIVE}")
    try:
        with zipfile.ZipFile(DATASET_ARCHIVE) as archive:
            member = next(
                (name for name in archive.namelist() if Path(name).name == DATASET_FILE.name),
                None,
            )
            if member is None:
                raise FileNotFoundError(f"{DATASET_FILE.name} is missing from the archive.")
            DATASET_FILE.write_bytes(archive.read(member))
    except (OSError, zipfile.BadZipFile) as exc:
        raise RuntimeError("Unable to extract the UCI dataset archive.") from exc
    validate_dataset(DATASET_FILE)
    return DATASET_FILE


def validate_dataset(path: Path = DATASET_FILE) -> pd.DataFrame:
    """Load and validate the raw tab-separated data."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    frame = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        dtype=str,
        keep_default_na=False,
        on_bad_lines="error",
    )
    if frame.empty or frame.columns.tolist() != ["label", "text"]:
        raise ValueError("Dataset must contain non-empty label and text columns.")
    unexpected = sorted(set(frame["label"]) - set(LABELS))
    if unexpected or not set(LABELS).issubset(set(frame["label"])):
        raise ValueError(f"Dataset contains invalid or missing labels: {unexpected}")
    if (frame["text"].str.strip() == "").any():
        raise ValueError("Dataset contains empty SMS messages.")
    return frame


def load_processed_dataset(force: bool = False) -> pd.DataFrame:
    """Return processed records, building the CSV from the original dataset if needed."""
    if PROCESSED_DATASET.exists() and not force:
        frame = pd.read_csv(PROCESSED_DATASET, dtype={"id": str, "label": str, "text": str})
        if {"id", "label", "text"}.issubset(frame.columns) and not frame.empty:
            if not set(frame["label"]).issubset(LABELS):
                raise ValueError("Processed dataset contains invalid labels.")
            return frame

    raw = validate_dataset(download_dataset())
    raw["text"] = raw["text"].map(normalize_text)
    raw["id"] = [
        hashlib.sha256(f"{i}\0{label}\0{text}".encode("utf-8")).hexdigest()[:16]
        for i, (label, text) in enumerate(zip(raw["label"], raw["text"]))
    ]
    frame = raw[["id", "label", "text"]]
    PROCESSED_DATASET.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(PROCESSED_DATASET, index=False)
    return frame


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    frame = load_processed_dataset()
    LOGGER.info("Validated %d SMS records to %s", len(frame), PROCESSED_DATASET)


if __name__ == "__main__":
    main()
