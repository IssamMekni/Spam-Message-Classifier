# SMS Spam Detection — Traditional ML vs Transformers vs Gemini

An academic text-classification project for identifying unsolicited SMS messages (`spam`) versus ordinary messages (`ham`). It compares a TF-IDF / Logistic Regression baseline, a fine-tuned Hugging Face Transformer, and three optional Google Gemini prompting strategies.

This classifier is an experimental decision aid, not a guaranteed fraud detector.

## Features

- Automated acquisition and validation of the public UCI SMS Spam Collection.
- Exploratory statistics and readable figures.
- Duplicate-safe stratified training and test partitions.
- Trainable TF-IDF / Logistic Regression and compact English BERT-Tiny models.
- Optional Gemini Zero-Shot, Few-Shot, and Strict System Prompt classification using the Google Gen AI Python SDK.
- Held-out metrics, deterministic API-budget subset, confusion matrices, latency, and redacted error analysis.
- Streamlit single-message and CSV workflows, plus a results dashboard.
- Notebook, Master's-level report, and 15-minute slide presentation.

## Architecture

Reusable implementation is under `src/`. Dataset acquisition and EDA, model training, prompts, API integration, evaluation, and error analysis are separated into dedicated modules. `app.py` provides the interactive interface. The baseline uses word unigrams and bigrams with TF-IDF and Logistic Regression. The Transformer uses Hugging Face `AutoTokenizer` and `AutoModelForSequenceClassification` to fine-tune `google/bert_uncased_L-2_H-128_A-2` (English, 2 layers, 128 hidden units). Gemini is optional and is never needed to run local models or the app.

## Dataset

- Source: [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
- Download archive: `https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip`.
- Access date for this project: 2026-11-30.
- The downloaded file contained 5,572 valid records: 4,825 ham and 747 spam.
- Raw and processed data are locally generated and ignored by Git. The loader reuses a valid existing copy and otherwise downloads and validates the archive.

## Project structure

```text
.
├── app.py
├── data/
│   ├── raw/                 # downloaded archive and original text (git-ignored)
│   └── processed/           # validated CSV (git-ignored)
├── models/                  # local trained artifacts and cache (git-ignored)
├── notebooks/experiments.ipynb
├── presentation/
│   ├── presentation.pptx
│   └── speaker_notes.md
├── reports/
│   ├── figures/
│   ├── results/
│   └── report.md
├── src/
├── tests/
├── PROJECT_STATUS.md
└── requirements.txt
```

## Installation

Python 3.14.2 and CPU-only PyTorch were used for the verified run. Create a virtual environment if desired, then install:

```bash
python -m pip install -r requirements.txt
```

The requirements file selects the PyTorch CPU wheel index so a CUDA-enabled build is not installed unnecessarily. A GPU is detected automatically when available; the verified run used CPU.

## Reproduce the local experiments

Run these commands from the repository root:

```bash
python -m src.data_loader
python -m src.exploratory_analysis
python -m src.train_baseline
python -m src.train_transformer
python -m src.evaluation
```

The Transformer downloads its small pretrained checkpoint on its first run, then fine-tunes for two CPU-friendly epochs. Model weights and joblib files remain local under `models/` and are not committed. Saved metrics, split IDs, predictions, evaluation metadata, and figures are under `reports/results/` and `reports/figures/`.

The fixed seed is `42`. Exact duplicate message text is grouped into a single split partition to avoid identical messages crossing the train/test boundary. Spam is the positive class for precision, recall, and F1. See `reports/results/metrics.json` for actual held-out results.

## Gemini API configuration and experiments

Gemini is optional. Copy `.env.example` to `.env`, add a valid Google AI Studio key locally, and keep `.env` untracked:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.8-flash
GEMINI_EVAL_LIMIT=100
```

The default model identifier is documented as stable by the [official Gemini models documentation](https://ai.google.dev/gemini-api/docs/models). A configured model may be selected with `GEMINI_MODEL`. To run the three prompting experiments:

```bash
python -m src.run_gemini_experiments
```

By default, the script evaluates a reproducible 100-message stratified subset per strategy, uses few-shot examples from training records only, and caches validated responses by message hash rather than saving raw SMS in the cache. Set `GEMINI_EVAL_LIMIT` to change the request budget. Costs depend on the configured model and account; the project does not fabricate a cost estimate. API failures, malformed responses, and missing keys are reported without exposing credentials. Messages sent to Gemini are processed by Google's service; do not submit sensitive content.

When no key is configured, the script records Gemini as unavailable and evaluates both local models on the same saved subset. The current checked-in experiment has no live Gemini predictions or metrics.

## Streamlit application

```bash
python -m streamlit run app.py
```

The app only lists local models whose artifacts exist and lists Gemini strategies only when configured. It supports a single SMS, CSV upload with a selectable text column, empty-row handling, CSV export, model metrics, confusion matrices, and methodology. Gemini batch requests respect `GEMINI_EVAL_LIMIT`. The app warns that submitted Gemini messages leave the local environment.

## Notebook

Open `notebooks/experiments.ipynb` in VS Code or Jupyter and run cells in order. It loads the reusable functions, trains the local models, skips real Gemini requests when no API key is set, and displays saved metrics, figures, and redacted error examples. Transformer training takes a few minutes on CPU.

## Tests

```bash
pytest -q
```

Tests cover data validation and splitting, preprocessing, baseline serialization and predictions, evaluation metrics, Transformer interfaces, mocked Gemini success/failure/retries/cache behavior, prompt separation, redaction, and CSV workflows. Tests do not make real Gemini requests or retrain the Transformer.

## Current observed results

On the shared held-out test set of 1,114 messages:

| Model | Accuracy | Spam precision | Spam recall | Spam F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.9623 | 1.0000 | 0.7181 | 0.8359 | 0.9073 |
| Fine-tuned BERT-Tiny | 0.9820 | 0.9778 | 0.8859 | 0.9296 | 0.9596 |

These are results from one historical dataset and one fixed split, not a guarantee of current real-world performance. The dataset is English-language, imbalanced, and old. A false negative leaves spam in the inbox; a false positive can hide legitimate communication. Short, ambiguous, misspelled, slang-heavy, or context-dependent messages remain difficult. Model scores are not calibrated probabilities.

## References

- Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results*. [UCI dataset page](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
- Turc, I. et al. (2019). *Well-Read Students Learn Better: On the Importance of Pre-training Compact Models*. [arXiv:1908.08962](https://arxiv.org/abs/1908.08962).
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/index).
- [Google Gen AI Python SDK](https://github.com/googleapis/python-genai) and [Gemini API documentation](https://ai.google.dev/gemini-api/docs).
- [scikit-learn documentation](https://scikit-learn.org/stable/).
- [Streamlit documentation](https://docs.streamlit.io/).

The MIT license in `LICENSE` covers this project's source code only. The UCI dataset and pretrained checkpoint retain their own licenses and terms.
