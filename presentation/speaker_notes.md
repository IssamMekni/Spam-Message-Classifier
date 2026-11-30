# Presenter Notes — 15-minute presentation

The deck has 14 slides. Timing totals **15:00**. Replace the student, institution, and supervisor placeholders before presenting. The Gemini section explicitly states that no live API requests were made.

| Slide | Suggested time |
|---|---:|
| 1. Title | 0:30 |
| 2. Motivation | 1:00 |
| 3. Problem and objectives | 1:00 |
| 4. Dataset and EDA | 1:15 |
| 5. Architecture | 1:00 |
| 6. Traditional baseline | 1:10 |
| 7. Hugging Face Transformer | 1:10 |
| 8. Gemini and prompts | 1:20 |
| 9. Methodology | 1:00 |
| 10. Quantitative results | 1:30 |
| 11. Error analysis | 1:20 |
| 12. Limitations and safety | 1:15 |
| 13. Live demonstration | 1:00 |
| 14. Conclusion | 0:30 |
| **Total** | **15:00** |

## Slide 1 — Title (0:30)

Introduce the project as an automatic text-classification mini-project on SMS spam detection. Fill in the placeholders with the actual team and institution; do not invent affiliation details.

## Slide 2 — Motivation (1:00)

Explain that short messages can be legitimate conversations or unwanted promotional and fraudulent solicitations. Stress the two asymmetric failure modes: spam reaching the user and a legitimate message being hidden. Position the tool as a review aid rather than an autonomous fraud verdict.

## Slide 3 — Problem and objectives (1:00)

Define `ham` as legitimate communication and `spam` as unsolicited or unwanted messages. Outline the three families of approaches. Mention that the objective is not only to maximize overall accuracy, but also to study spam recall, false positives, latency, and privacy.

## Slide 4 — Dataset and EDA (1:15)

Identify the public UCI SMS Spam Collection. State the observed downloaded-file count: 5,572 rows, with 4,825 ham and 747 spam. The companion readme advertises a different count; this experiment reports the validated file rather than inventing missing records. The class chart highlights imbalance; the length figure shows different distributions, not a reliable decision rule by itself.

## Slide 5 — Architecture (1:00)

Walk from validated UCI text through grouped stratified splitting into the local baseline, fine-tuned Transformer, and optional Gemini endpoint. Explain that all predictions feed reusable evaluation and the Streamlit app. Exact repeated texts are kept in one partition to limit leakage.

## Slide 6 — Traditional baseline (1:10)

Describe the word-level TF-IDF unigram/bigram features and Logistic Regression classifier. It is fast to fit and predicts, and the score is easy to interpret at the feature level. Report the full-test accuracy of 0.962 and spam recall of 0.718. Despite 100% measured spam precision on this sample, it misses 42 of 149 spam test messages.

## Slide 7 — Hugging Face Transformer (1:10)

Explain that BERT-Tiny is a compact English pretrained encoder, not a pre-existing spam classifier. The project adds a binary head and fine-tunes it through `AutoTokenizer` and `AutoModelForSequenceClassification`. It was trained on CPU for two epochs. Report accuracy 0.982 and spam recall 0.886; note the approximately 111-second training time and that this one split is not a broad generalization guarantee.

## Slide 8 — Gemini and prompts (1:20)

Contrast zero-shot instructions, few-shot examples drawn only from the training partition, and a strict system prompt with structured JSON output. Describe schema validation, bounded retries, and hashed caching. Be explicit: the environment had no configured API key, so no Gemini calls, prompt metrics, latency, or cost data exist. The demo must not imply otherwise.

## Slide 9 — Methodology (1:00)

Describe the fixed seed, approximately 80/20 split, and grouped stratification for duplicates. All local models use the same 1,114 held-out messages. The 100-message Gemini budget subset is deterministic and stratified; the local subset metrics are reported separately and are calculated on the same IDs.

## Slide 10 — Quantitative results (1:30)

Read the table rather than only the accuracy plot. BERT-Tiny improved spam recall from 0.718 to 0.886 and spam F1 from 0.836 to 0.930. Logistic Regression had no false positives in this sample but more false negatives. BERT-Tiny traded three false positives for 25 fewer false negatives. Do not infer Gemini performance from the implementation alone.

## Slide 11 — Error analysis (1:20)

Discuss the real held-out errors: 42 false negatives and no false positives for Logistic Regression; 17 false negatives and three false positives for BERT-Tiny. Examples include informal paid-response language, short context-poor messages, and legitimate conversation containing amounts or phone-number-like strings. Point out that these examples illustrate possible failure modes but do not establish causal feature explanations.

## Slide 12 — Limitations and safety (1:15)

The corpus is old, English-only, and imbalanced. Spelling, slang, context, and evolving scam patterns are not fully represented. A false positive can hide important communication; a false negative may expose the recipient to spam. Gemini sends SMS text to an external service and introduces cost, latency, quota, and privacy considerations. Neither label nor explanation is proof.

## Slide 13 — Live demonstration (1:00)

Open the app, show a single-message prediction, then select a CSV text column and export a batch. If demonstrating the dashboard, identify the sample counts shown. Gemini options should remain absent unless a valid key has been configured; if enabled, remind viewers that their text is sent to Google's API.

## Slide 14 — Conclusion (0:30)

Conclude that both local approaches work and the compact Transformer improved test recall at greater training cost. The API prompt comparison remains a planned measurement, not a result. Recommend newer representative data and human review before deployment.
