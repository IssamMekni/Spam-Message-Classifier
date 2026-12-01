"""Shared paths and reproducibility settings."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"
FIGURE_DIR = ROOT_DIR / "reports" / "figures"
RESULTS_DIR = ROOT_DIR / "reports" / "results"

DATASET_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DATASET_ARCHIVE = RAW_DIR / "sms+spam+collection.zip"
DATASET_FILE = RAW_DIR / "SMSSpamCollection"
PROCESSED_DATASET = PROCESSED_DIR / "sms_spam.csv"
RANDOM_SEED = 42
LABELS = ("ham", "spam")
