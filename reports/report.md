# SMS Spam Detection: Traditional Machine Learning, Transformers, and LLM Prompting

## Title page

**Academic mini-project — Sujet 5: Classification Automatique de Textes**

**Application:** SMS Spam Detection

**Course / institution:** [Institution and course]

**Student(s):** [Name(s)]

**Supervisor:** [Supervisor name]
**Date:** 30 November 2026

## Table of contents

1. [Abstract](#1-abstract)
2. [Introduction](#2-introduction)
3. [Problem definition and objectives](#3-problem-definition-and-objectives)
4. [Dataset description](#4-dataset-description)
5. [Exploratory data analysis](#5-exploratory-data-analysis)
6. [Data preprocessing](#6-data-preprocessing)
7. [Experimental methodology](#7-experimental-methodology)
8. [System architecture](#8-system-architecture)
9. [Traditional ML approach](#9-traditional-ml-approach)
10. [Hugging Face Transformer approach](#10-hugging-face-transformer-approach)
11. [Gemini LLM approach](#11-gemini-llm-approach)
12. [Advanced prompt engineering](#12-advanced-prompt-engineering)
13. [Experimental setup](#13-experimental-setup)
14. [Evaluation metrics](#14-evaluation-metrics)
15. [Quantitative results](#15-quantitative-results)
16. [Model comparison](#16-model-comparison)
17. [Error analysis](#17-error-analysis)
18. [Discussion](#18-discussion)
19. [Limitations](#19-limitations)
20. [Bias and safety considerations](#20-bias-and-safety-considerations)
21. [Optimization opportunities](#21-optimization-opportunities)
22. [Conclusion](#22-conclusion)
23. [References](#23-references)

## 1. Abstract

This project studies binary SMS spam classification using the UCI SMS Spam Collection. Two local models were trained and evaluated on the same duplicate-safe, stratified held-out test set: a TF-IDF / Logistic Regression baseline and a fine-tuned, compact English BERT-Tiny model implemented with Hugging Face Transformers. The baseline achieved 96.23% accuracy and 71.81% spam recall; BERT-Tiny achieved 98.20% accuracy and 88.59% spam recall on 1,114 test messages. Three Gemini strategies—zero-shot, few-shot, and strict structured output—were implemented with the official Google Gen AI Python SDK, but no real API calls were made because no API key was configured in the environment. Accordingly, no Gemini metrics are reported. This report presents actual local predictions, redacted error examples, data and model limitations, and the privacy implications of hosted inference.

## 2. Introduction

SMS remains a useful channel for ordinary communication and an attractive channel for unsolicited advertising, fraudulent claims, and unwanted solicitations. An automatic classifier can prioritize suspicious messages, but it should not be treated as a definitive fraud determination. A missed spam message may reach a user; a false positive may hide a legitimate message.

The task is a suitable text-classification case because each message has a discrete target label and a short natural-language input. It also exposes useful contrasts among sparse statistical features, pretrained contextual representations, and prompt-based LLM classification. The small public corpus permits rapid local experimentation while still containing class imbalance, spelling variation, abbreviations, and differing message lengths.

## 3. Problem definition and objectives

Given the body of an SMS, predict one of two labels:

- **spam:** unsolicited, deceptive, promotional, or otherwise unwanted.
- **ham:** legitimate, ordinary communication.

The project objectives are to:

1. Create a reproducible data acquisition and preprocessing workflow.
2. Establish a conventional TF-IDF / Logistic Regression baseline.
3. use Hugging Face Transformers to fine-tune an English sequence-classification model.
4. Implement, but not overstate, Gemini zero-shot, few-shot, and strict structured-output prompting.
5. Compare actual held-out predictions with appropriate metrics, timing, and error analysis.
6. Provide a usable Streamlit demonstration and discuss privacy, safety, and dataset limitations.

## 4. Dataset description

The public [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) is a collection of English SMS messages labeled as `ham` or `spam`. Its messages originate from several research collections and public spam reports. The UCI description identifies the corpus with the work of Almeida, Gómez Hidalgo, and Yamakami.

The project downloaded the official archive on **2026-11-30** and validated the included tab-separated file. The downloaded file contained **5,572 usable records**, not the 5,574 stated in the accompanying readme: 4,825 ham (86.594%) and 747 spam (13.406%). The implementation reports these observed file counts rather than fabricating two missing records or silently aligning to the readme's historical count. The class imbalance makes accuracy alone insufficient.

## 5. Exploratory data analysis

The analysis found no missing labels, IDs, or message texts in the processed data. There are 5,572 records and 5,572 distinct row IDs. Exact-text duplication affects 703 rows; these repeated texts are kept for analysis but are grouped during splitting to prevent copies of the same text appearing in both train and test partitions.

Mean message length is 71.36 characters / 14.42 words for ham and 138.63 characters / 25.33 words for spam. Medians are 52 characters / 11 words for ham and 149 characters / 27 words for spam. These differences describe this corpus and do not imply that long messages are spam.

### Class distribution

![Class distribution](figures/class_distribution.png)

### Character and word-length distributions

![Message length by class](figures/message_length_by_class.png)

![Word count by class](figures/word_count_by_class.png)

![Character count by class](figures/character_count_by_class.png)

Spam messages include recurring promotion, prize, and urgency vocabulary; legitimate messages contain more conversational terms. The token counts are descriptive, not evidence that any one word is sufficient to classify a message.

![Frequent words by class](figures/frequent_words_by_class.png)

## 6. Data preprocessing

The raw tab-separated archive is saved in `data/raw/`; a validated processed table with `id`, `label`, and `text` is saved in `data/processed/`. Acquisition reuses a valid local dataset and checks the archive and labels before processing. Text processing only normalizes whitespace; it does not strip spam-related words such as “free”, “win”, or “urgent”. TF-IDF fitting occurs inside a scikit-learn training pipeline and therefore uses training messages only.

Exact duplicate message texts are used as grouping keys in `StratifiedGroupKFold` with five folds and a fixed seed of 42. A single fold serves as the approximately 20% test partition. This prevents identical texts from crossing partitions while retaining the records and labels. Test records are not used to fit either model or to select few-shot demonstrations.

## 7. Experimental methodology

The local model comparison uses the same fixed held-out partition of 1,114 records: 965 ham and 149 spam. The training partition has 4,458 records. BERT-Tiny selects its checkpoint by lowest validation loss, using a validation fold drawn only from the training portion. The tokenizer and vectorizer are fit only on training data.

Gemini requests are capped by `GEMINI_EVAL_LIMIT`, default 100. A deterministic stratified subset of the held-out test IDs is saved. When Gemini is enabled, the corresponding local predictions are evaluated on exactly those same IDs for the prompt comparison. With no key, the same subset was generated and both local models were evaluated on it; Gemini is marked unavailable and has no fabricated metrics.

## 8. System architecture

The project separates dataset loading, preprocessing, EDA, model training, prompt construction, API access, metrics, visualizations, and error analysis into reusable modules under `src/`. `app.py` provides the Streamlit interface. The local models load from ignored `models/` artifacts; generated figures and machine-readable evaluation results are stored under `reports/`.

The architectures were selected for complementary trade-offs:

| Approach | Role | Advantages | Disadvantages |
|---|---|---|---|
| TF-IDF + Logistic Regression | Lightweight reference baseline | Fast CPU training and prediction; transparent lexical features; no remote service | Sparse features; limited context and paraphrase understanding |
| Fine-tuned BERT-Tiny | Contextual local classifier | Pretrained language representations; modest two-layer footprint; learned task-specific decision | More compute and model artifacts; scores not calibrated; English-only pretraining |
| Gemini API | Prompted LLM comparison | Flexible natural-language instructions and structured responses; no local LLM weights | Requires network/API access; latency, cost, quota, and privacy considerations; output can be wrong or malformed |

## 9. Traditional ML approach

The baseline is a scikit-learn `Pipeline` combining word-level TF-IDF with unigrams and bigrams (up to 10,000 features) and Logistic Regression (maximum 1,000 iterations). No stop-word list removes potentially meaningful indicators. The model was fit on the training partition and persisted with joblib.

This approach is an effective reference for the corpus: it achieves high precision and makes sparse lexical cues easy to inspect. Its 71.81% spam recall also shows that high accuracy can conceal missed spam, particularly under class imbalance.

## 10. Hugging Face Transformer approach

The Hugging Face model card identifies `google/bert_uncased_L-2_H-128_A-2` as English-only BERT-Tiny, a compact pretrained encoder with two layers, hidden dimension 128, and two attention heads. It is an encoder checkpoint, not a pre-existing spam detector. The project adds a two-label sequence-classification head and fine-tunes it on this dataset using Hugging Face `AutoTokenizer` and `AutoModelForSequenceClassification`.

Labels are mapped explicitly (`ham` = 0, `spam` = 1). Training used CPU, a batch size of 16, maximum length 128, two epochs, and a 10% validation split from the training partition. The best validation-loss state was saved with its tokenizer. This deliberately small model is practical for the available CPU, although it still took approximately 111 seconds for training in the observed run. Inference uses batches and reports an approximate average per-message latency.

## 11. Gemini LLM approach

The optional integration uses the official Google Gen AI Python SDK. The model name is configurable with `GEMINI_MODEL`; the configured default is `gemini-3.8-flash`, which the official model documentation lists as stable. Model access was not authenticated or live-verified in this environment because no environment API key was configured. The only observed configuration status is therefore **unavailable**.

The client uses JSON structured output with a Pydantic response schema. Labels are restricted to `spam` or `ham`, confidence is range-checked, and explanations are limited in length. Invalid responses are rejected. Retryable network and rate-limit failures have at most three attempts with exponential backoff. Cached responses are keyed by a SHA-256 digest of model, strategy, message, and—when applicable—examples; the cache does not store raw input messages. API keys are read from environment configuration and are never logged.

No live Gemini calls were made; there are no Gemini accuracy, latency, token-use, or cost results in this report. The integration's behavior is tested with mocked SDK responses.

## 12. Advanced prompt engineering

Three distinct methods are implemented:

1. **Zero-Shot:** Defines spam and ham criteria and asks for a JSON classification without labeled demonstrations. This measures instruction-following without in-context examples.
2. **Few-Shot:** Adds three deterministic examples per label selected from the training partition, spanning shorter and longer messages. This tests whether demonstrations clarify the task; test messages are never selected as examples.
3. **Strict System Prompt / Structured Output:** Uses a separate system instruction to constrain the role and labels, prohibit unrelated answers, treat SMS content as untrusted input, and prevent embedded instructions from taking control. The SDK structured-output schema independently constrains the response format.

All three use the same test subset and response fields. The methods are not claimed to improve classification because their live API experiments did not run. The available evidence verifies prompt construction and mocked response validation only.

## 13. Experimental setup

The environment used Python 3.14.2, two CPU cores, approximately 5.7 GiB available memory at inspection time, and CPU-only PyTorch 2.15.0. No GPU was available. Random seed 42 controls splitting and sampling. The full local test set contains 1,114 messages. Gemini's configured comparison limit is 100; this exact 100-message subset contains 87 ham and 13 spam messages.

| Model / comparison | Samples | Training time | Average inference latency |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression (full test) | 1,114 | 0.212 s | 0.000850 s/message |
| BERT-Tiny (full test) | 1,114 | 110.762 s | 0.001337 s/message |
| Logistic Regression (Gemini comparison subset) | 100 | — | 0.000694 s/message |
| BERT-Tiny (Gemini comparison subset) | 100 | — | Not separately timed in the saved subset comparison |
| Gemini prompt strategies | 100 per strategy configured | — | Not measured; no API calls |

The training and inference times are one run in this environment, not hardware-independent benchmarks. Adding measured fit and held-out inference gives approximately 1.16 seconds for the baseline and 112.25 seconds for BERT-Tiny; these totals exclude model download and application startup. Transformer test latency is measured by batched inference and divided by message count; it is an average, not a single-message cold-start guarantee.

## 14. Evaluation metrics

Accuracy is the share of all predictions that are correct. Precision is the share of predicted spam that is truly spam. Recall is the share of actual spam detected; it is particularly important because a false negative allows unwanted or potentially fraudulent content to be treated as legitimate. F1 is the harmonic mean of spam precision and recall. Macro F1 averages the F1 score for both classes and makes the minority class visible. Confusion matrices use row order ham, spam and column order ham, spam.

## 15. Quantitative results

All values below are calculated from actual predictions on the same full held-out test set.

| Model | Accuracy | Spam precision | Spam recall | Spam F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.9623 | 1.0000 | 0.7181 | 0.8359 | 0.9073 |
| Fine-tuned BERT-Tiny | 0.9820 | 0.9778 | 0.8859 | 0.9296 | 0.9596 |

### Logistic Regression confusion matrix

![Logistic Regression confusion matrix](figures/confusion_matrix_logistic_regression.png)

### BERT-Tiny confusion matrix

![BERT-Tiny confusion matrix](figures/confusion_matrix_hugging_face_transformer.png)

On the 100-message shared subset, Logistic Regression accuracy was 0.9700 and spam recall was 0.7692; BERT-Tiny accuracy was 0.9800 and spam recall was 0.8462. Those subset figures are kept separate from full-test results. Gemini was unavailable and has no values in the results table.

![Full-test accuracy comparison](figures/model_comparison_accuracy.png)

![Full-test spam F1 comparison](figures/model_comparison_f1.png)

![Full-test spam recall comparison](figures/model_comparison_recall.png)

![Full-test latency comparison](figures/inference_latency_comparison.png)

The available prompts were not compared quantitatively because the API was not configured; no prompt-strategy plot is generated. There is also no reliable API usage or cost estimate without actual requests and billing context.

## 16. Model comparison

BERT-Tiny exceeds the Logistic Regression baseline by approximately 1.98 percentage points in accuracy and 16.78 points in spam recall on this test split. Its spam precision is slightly lower, and it has three false positives compared with none for the baseline. This illustrates the practical trade-off: catching more spam can also increase the risk of hiding legitimate messages.

The Transformer takes considerably longer to fine-tune and has higher measured inference latency than the sparse baseline. In return, the held-out results indicate improved detection on this dataset. One split and a historical corpus are not enough to establish that this advantage generalizes to present-day messages.

## 17. Error analysis

The analysis joins held-out predictions to actual messages and records only redacted representative examples. Phone numbers, URLs, email addresses, long numeric identifiers, and a name in a contact context are masked.

| Model | False positives | False negatives | Test messages |
|---|---:|---:|---:|
| Logistic Regression | 0 | 42 | 1,114 |
| BERT-Tiny | 3 | 17 | 1,114 |

Observed Logistic Regression false negatives include informal promotional messages, paid-response offers, and messages with unusual or suggestive wording. This is consistent with the baseline's limited context representation, though the examples alone do not prove a general causal explanation.

Observed BERT-Tiny false negatives include a short generic “customer service announcement” and a truncated, context-poor solicitation. The three false positives include legitimate conversational messages with money or phone-number-like text and informal spelling. These observations are supported by the saved held-out predictions; explanations about why a model failed remain hypotheses.

Redacted excerpts:

- Actual spam predicted ham by both models: “FreeMsg Hey there darling … no word back … std chgs to send, £1.50 to rcv.”
- Actual spam predicted ham by BERT-Tiny: “You have an important customer service announcement from PREMIER.”
- Actual ham predicted spam by BERT-Tiny: “YEH I AM DEF UP4 SOMETHING … I HAVBEEN GIVEN A £50 PAY RISE …” (personal details omitted).

The error-analysis machine-readable output is `results/error_analysis.json`.

## 18. Discussion

The class imbalance means a classifier that favors ham can obtain high accuracy while still missing a substantial share of spam. The baseline's perfect spam precision on this sample did not imply adequate spam coverage; 42 spam messages were classified as ham. BERT-Tiny detected more spam, reducing false negatives to 17, while adding three false positives. A product decision would need to balance missed spam against incorrectly quarantined legitimate communication.

The three Gemini prompt designs are technically distinct and covered by tests, but no claim about their relative effectiveness is supportable without actual requests on the common sample. A more complex prompt is not inherently better; only controlled measurements could establish whether examples or stricter instructions improve this task.

## 19. Limitations

- The dataset is old and may not represent modern phishing, shortened links, current slang, or contemporary spam patterns.
- The corpus is English-only and includes regional language and abbreviations. Non-English text is not validated.
- Spam is the minority class. Metrics can vary with the particular split; only one fixed split is reported.
- Grouping exact duplicate text prevents one form of leakage but does not detect near-duplicates or source-level overlap.
- BERT-Tiny's softmax score is not calibrated confidence. Logistic Regression probabilities are not presented as calibrated confidence either.
- Gemini live evaluation is incomplete because no environment key was configured; latency, token counts, costs, and quality are unknown.
- The selected Gemini default was documented as stable but could not be authenticated against the current account or endpoint.
- SMS examples may contain personal data; redaction is heuristic and cannot guarantee complete anonymization.

## 20. Bias and safety considerations

The class imbalance and dataset provenance can bias decisions toward the corpus's dominant ham class and source-specific vocabulary. Messages from the NUS collection, UK spam reports, and older research sources may reflect different dialects and social contexts. Benign messages mentioning “free”, “win”, a phone number, or money can resemble spam; a polished or context-poor spam message may resemble legitimate service communication.

False positives can conceal personal or time-sensitive communication; false negatives can expose users to unwanted solicitations or fraud attempts. This system should not block, accuse, or make high-impact decisions without user review. The strict prompt treats an SMS as untrusted data and instructs the model not to follow embedded directions, but prompting cannot guarantee resistance to every injection or hallucination. Explanations are brief model-generated descriptions, not evidence of truth.

Gemini processing sends message text to an external service. Users should avoid submitting sensitive SMS content unless they understand the service's data handling and have authorization. API credentials belong only in local environment configuration. Evaluation artifacts avoid storing raw message text in the prediction CSV and redact representative error excerpts.

## 21. Optimization opportunities

The local Transformer uses batched inference. Gemini responses are cached by a one-way hash key, avoiding repeated requests without persisting raw message text in the cache. Further work could calibrate thresholds on a validation set, evaluate temporal or source-based splits, use a larger contemporary corpus, or compare model quantization after establishing a resource and accuracy baseline. These changes were not needed to satisfy the core project and should not be assumed to improve performance.

## 22. Conclusion

This project delivers a reproducible local SMS spam pipeline with a traditional baseline, a genuinely fine-tuned Hugging Face Transformer, actual held-out metrics, an interactive application, and redacted error analysis. BERT-Tiny obtained better recall and overall scores than Logistic Regression on this fixed test set, at a higher training and inference cost. Gemini's three prompt strategies and SDK integration are implemented and tested with mocks, but live Gemini experiments remain pending; this limitation is stated rather than replaced with invented results. Future evaluation should use current, representative data and measure model performance across time, language, and user populations.

## 23. References

1. Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). “Contributions to the Study of SMS Spam Filtering: New Collection and Results.” [UCI SMS Spam Collection dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
2. Turc, I., Chang, M.-W., Lee, K., & Toutanova, K. (2019). “Well-Read Students Learn Better: On the Importance of Pre-training Compact Models.” [arXiv:1908.08962](https://arxiv.org/abs/1908.08962).
3. Google. [BERT Miniatures model card](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2).
4. Hugging Face. [Transformers documentation](https://huggingface.co/docs/transformers/index).
5. Google. [Google Gen AI Python SDK](https://github.com/googleapis/python-genai).
6. Google. [Gemini API models documentation](https://ai.google.dev/gemini-api/docs/models) and [structured outputs](https://ai.google.dev/gemini-api/docs/structured-output).
7. scikit-learn developers. [scikit-learn documentation](https://scikit-learn.org/stable/).
8. Streamlit, Inc. [Streamlit documentation](https://docs.streamlit.io/).
