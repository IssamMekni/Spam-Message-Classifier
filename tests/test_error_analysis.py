import pandas as pd

from src.error_analysis import analyze_errors, redact_message


def test_redaction_masks_urls_emails_and_phone_numbers():
    message = "Call +44 7700 900123 or mail test@example.org at https://example.org"

    redacted = redact_message(message)

    assert "[PHONE]" in redacted
    assert "[EMAIL]" in redacted
    assert "[URL]" in redacted
    assert "900123" not in redacted
    assert "[PERSON]" in redact_message("please look for Irene tomorrow")


def test_error_analysis_counts_and_redacts_actual_predictions(tmp_path):
    frame = pd.DataFrame(
        {
            "id": ["1", "2", "3", "4"],
            "label": ["ham", "spam", "ham", "spam"],
            "text": [
                "ordinary call +447700900123",
                "claim prize at https://example.org",
                "normal note",
                "unwanted email person@example.org",
            ],
        }
    )
    predictions = pd.DataFrame(
        {
            "id": ["1", "2", "3", "4"],
            "label": ["ham", "spam", "ham", "spam"],
            "logistic_regression_prediction": ["spam", "ham", "ham", "spam"],
        }
    )
    prediction_path = tmp_path / "predictions.csv"
    predictions.to_csv(prediction_path, index=False)
    output_path = tmp_path / "errors.json"

    result = analyze_errors(frame, prediction_path, output_path)

    baseline = result["logistic_regression"]
    assert baseline["false_positive_count"] == 1
    assert baseline["false_negative_count"] == 1
    assert len(baseline["representative_errors"]) == 2
    assert "[PHONE]" in baseline["representative_errors"][0]["message_redacted"]
    assert "[URL]" in baseline["representative_errors"][1]["message_redacted"]
    assert output_path.is_file()
