import pytest

from src.evaluation import calculate_metrics, stratified_sample_indices


def test_metrics_use_spam_as_positive_class():
    result = calculate_metrics(
        ["spam", "spam", "ham", "ham"],
        ["spam", "ham", "spam", "ham"],
        [0.1, 0.2, 0.3, 0.4],
    )

    assert result["accuracy"] == 0.5
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1"] == 0.5
    assert len(result["confusion_matrix"]) == 2
    assert result["average_latency_seconds"] == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("truth", "predicted"),
    [([], []), (["ham"], ["unknown"]), (["ham"], ["ham", "spam"])],
)
def test_metrics_reject_empty_or_invalid_predictions(truth, predicted):
    with pytest.raises(ValueError):
        calculate_metrics(truth, predicted)


def test_stratified_sample_is_deterministic_and_preserves_classes():
    labels = ["ham"] * 80 + ["spam"] * 20
    first = stratified_sample_indices(labels, 20)
    second = stratified_sample_indices(labels, 20)

    assert first == second
    assert {labels[index] for index in first} == {"ham", "spam"}
