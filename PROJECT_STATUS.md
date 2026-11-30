# Project Status

## Current milestone
Milestone 9 — Final quality assurance (complete).

## Completed milestones
- Repository inspected; created branch `feat/llm-sms-spam-classifier`.
- Project structure, dependency manifest, environment template, and ignore rules initialized.
- UCI archive downloaded and retained locally; raw data validated and processed into 5,572 records.
- EDA completed; class distribution is 4,825 ham (86.594%) and 747 spam (13.406%); 703 rows belong to repeated exact-text groups.
- Five analytical figures and `reports/results/eda_summary.json` generated. Duplicate messages will remain together during splitting.
- TF-IDF (unigram/bigram) + Logistic Regression trained and persisted locally; held-out evaluation completed on 1,114 messages.
- Baseline held-out metrics: accuracy 0.9623, spam precision 1.0000, spam recall 0.7181, spam F1 0.8359, macro F1 0.9073.
- Verified and fine-tuned Google BERT-Tiny (`google/bert_uncased_L-2_H-128_A-2`; 2 layers, 128 hidden units) using Hugging Face Transformers on CPU for 2 epochs.
- Transformer held-out metrics on the same 1,114 samples: accuracy 0.9820, spam precision 0.9778, spam recall 0.8859, spam F1 0.9296, macro F1 0.9596.
- Official Google Gen AI SDK integration, strict JSON schema validation, bounded retries, privacy-conscious hashed cache, and distinct zero-shot/few-shot/strict strategies implemented.
- Gemini default set to the documented stable `gemini-3.8-flash`; the ignored local `.env` now has API configuration, but no live calls or Gemini metrics have been produced.
- Deterministic 100-message stratified Gemini comparison subset saved; local models evaluated on those exact same messages (logistic regression accuracy 0.9700 / spam recall 0.7692; Transformer accuracy 0.9800 / spam recall 0.8462).
- Shared evaluation utilities, held-out/subset comparison charts, inference latency chart, and an actual redacted error analysis generated.
- False negatives/positives on the 1,114-message full test set: Logistic Regression 42/0; Transformer 17/3.
- Streamlit sections implemented for single-message classification, CSV batch classification/export, fair results dashboard, and methodology; startup works without Gemini credentials.
- Notebook created and executed top-to-bottom successfully; all 8 code cells completed without errors.
- Academic report drafted from actual saved metrics and redacted errors; 14-slide PowerPoint and timed presenter notes generated.
- Final saved metrics were recomputed from predictions and matched exactly; train/test and validation IDs were checked for leakage.
- Real local CSV batch inference and CSV export passed; report images, notebook, presentation slides, notes, and saved results were validated.
- With the user's local `.env` configured, the Streamlit app lists all 3 Gemini strategies; the app script rendered through `AppTest` without exceptions and the server health/root endpoints returned `ok` / HTTP 200.
- Added offline tests for Gemini strategy selection and few-shot example routing from the Streamlit app. Updated deprecated Streamlit dataframe width arguments.

## Pending milestones
- None.

## Commands executed
- `git status --short --branch`
- `git --no-pager log -5 --oneline`
- `python --version` — Python 3.14.2.
- Resource probe — 2 CPU cores, approximately 5.7 GiB available memory; no installed PyTorch or GPU.
- UCI archive HTTP header check — reachable.
- `python -m pip install -r requirements.txt` — succeeded, including CPU-only PyTorch 2.15.0.
- `python -m src.data_loader` — succeeded; processed 5,572 records.
- `python -m src.exploratory_analysis` — succeeded; generated actual EDA figures.
- `pytest -q tests/test_data_loader.py tests/test_preprocessing.py` — 8 passed.
- `pytest -q tests/test_data_loader.py tests/test_preprocessing.py tests/test_baseline.py tests/test_evaluation.py` — 15 passed.
- `python -m src.train_baseline` — succeeded; 1,114 held-out predictions saved.
- Hugging Face model-card/config inspection — verified English BERT-Tiny, 2 layers and 128 hidden units.
- `python -m src.train_transformer` — succeeded; fine-tuned on CPU for 2 epochs.
- Transformer artifact load and live local prediction check — succeeded; train/test IDs are disjoint.
- `pytest -q` — 29 passed.
- `pytest -q` — 31 passed, including mocked Gemini success, invalid response, missing key, timeout, rate limit, retry, and cache tests.
- `python -m src.run_gemini_experiments` — completed with `GEMINI_API_KEY` unset; recorded API-unavailable status and matching local subset metrics without external calls.
- `python -m src.evaluation` — generated local and same-subset comparison figures plus redacted error analysis.
- `pytest -q` after evaluation changes — 33 passed.
- `pytest -q` after Streamlit tests — 37 passed.
- App model-discovery and single-message smoke test — both local models loaded and returned valid labels.
- `python -m streamlit run app.py --server.headless true --server.port 8501` — started; `/` returned HTTP 200 and health endpoint returned `ok`.
- `python -m jupyter nbconvert --to notebook --execute notebooks/experiments.ipynb --output experiments.executed.ipynb --output-dir /tmp --ExecutePreprocessor.timeout=900` — all 8 code cells succeeded.
- `python -m src.create_presentation` — generated 14-slide PowerPoint with 3 actual project figures; file reopened and slide count/metrics verified.
- `pytest -q` — 37 passed after notebook execution.
- Final `pytest -q` — 37 passed.
- `pytest -q` after Gemini app-path coverage — 41 passed.
- `streamlit.testing.v1.AppTest` — app rendered without exceptions and exposed the three configured Gemini strategies.
- Streamlit server smoke test — health endpoint `ok`; root returned HTTP 200.
- Google Gen AI SDK structured-output configuration constructed successfully without network calls.
- After adding a local `.env`, the missing-key unit test initially loaded that file and failed; isolated dotenv loading in that test, then `pytest -q tests/test_gemini.py tests/test_prompt_templates.py` — 13 passed and full `pytest -q` — 37 passed.
- Final metric/prediction consistency check — passed; train/test and validation memberships verified.
- Real Logistic Regression CSV batch + export smoke test — passed.
- Final report/notebook/presentation artifact checks — passed; 14 slides and 15-minute notes confirmed.

## Test results
- Full suite: 41 passed.
- Notebook: valid nbformat; all code cells executed with no errors.
- Streamlit startup, app shell, health endpoint, local model discovery, and single-message prediction paths verified.
- Gemini client and app routing are verified using mocked responses; no live Google API call was made.
- Saved local evaluation metrics match recomputation from the 1,114 persisted predictions.

## Models trained
- TF-IDF + Logistic Regression, fitted on the training partition and saved under ignored `models/`.
- Fine-tuned Hugging Face BERT-Tiny, saved locally under ignored `models/`.

## Experiments executed
- UCI data validation and EDA on 5,572 observed records.
- TF-IDF / Logistic Regression and fine-tuned BERT-Tiny on the same 1,114-message held-out set.
- Gemini comparison subset selected (100 stratified held-out messages); both local models evaluated on those same IDs.
- Gemini API experiments not run; environment API key is absent.

## Known issues and important decisions
- Gemini credentials are configured only in the ignored local `.env`; no live API request was made during this validation, so actual key acceptance, endpoint/model access, live prompt metrics, latency, token usage, and costs remain unverified.
- A credential appeared in the user-provided task specification; it was not used, copied, logged, or committed and should be revoked/rotated.
- Python 3.14 and CPU-only compute were handled with CPU-compatible dependencies and a compact fine-tuned encoder.

## Latest Git commit
- `fix: validate configured Gemini paths in Streamlit app`.
