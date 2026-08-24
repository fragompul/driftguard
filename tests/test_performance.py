import pytest

from driftguard.performance import accuracy, auc, detect_performance_drift


def test_auc_perfect_separation_is_one():
    labels = [0, 0, 0, 1, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    assert auc(labels, scores) == 1.0


def test_auc_inverted_separation_is_zero():
    labels = [0, 0, 0, 1, 1, 1]
    scores = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]
    assert auc(labels, scores) == 0.0


def test_auc_textbook_example():
    # A widely-used worked example: AUC = 0.75.
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.4, 0.35, 0.8]
    assert auc(labels, scores) == pytest.approx(0.75)


def test_auc_requires_both_classes():
    with pytest.raises(ValueError, match="at least one positive and one negative"):
        auc([1, 1, 1], [0.1, 0.2, 0.3])


def test_auc_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one sample"):
        auc([], [])


def test_auc_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        auc([0, 1], [0.5, 0.6, 0.7])


def test_accuracy_counts_correct_predictions():
    labels = [1, 0, 1, 0]
    scores = [0.9, 0.1, 0.4, 0.6]  # 3rd and 4th predictions wrong at threshold 0.5
    assert accuracy(labels, scores) == 0.5


def test_accuracy_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one sample"):
        accuracy([], [])


def test_accuracy_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        accuracy([0, 1], [0.5])


def test_detect_performance_drift_flags_degradation():
    reference_labels = [0, 0, 0, 1, 1, 1] * 20
    reference_scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9] * 20
    # Same labels, but scores no longer separate the classes -> AUC craters.
    current_scores = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5] * 20

    result = detect_performance_drift(
        reference_labels, reference_scores, reference_labels, current_scores, metric="auc"
    )

    assert result.degraded is True
    assert result.delta < 0


def test_detect_performance_drift_no_degradation_for_identical_scores():
    labels = [0, 0, 0, 1, 1, 1] * 20
    scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9] * 20

    result = detect_performance_drift(labels, scores, labels, scores, metric="auc")

    assert result.degraded is False
    assert result.delta == 0.0


def test_detect_performance_drift_rejects_unknown_metric():
    with pytest.raises(ValueError, match="Unknown metric"):
        detect_performance_drift([1, 0], [0.9, 0.1], [1, 0], [0.9, 0.1], metric="f1")
