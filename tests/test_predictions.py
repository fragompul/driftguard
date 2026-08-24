import random

import pytest

from driftguard.predictions import detect_prediction_drift


def test_detect_prediction_drift_flags_shifted_scores():
    rng = random.Random(0)
    reference_scores = [rng.uniform(0, 1) for _ in range(500)]
    current_scores = [min(1.0, rng.uniform(0, 1) + 0.5) for _ in range(500)]

    result = detect_prediction_drift(reference_scores, current_scores)

    assert result.drifted is True
    assert result.psi > 0
    assert result.ks_statistic > 0.3


def test_detect_prediction_drift_no_drift_for_identical_distribution():
    rng = random.Random(0)
    reference_scores = [rng.uniform(0, 1) for _ in range(500)]
    current_scores = [rng.uniform(0, 1) for _ in range(500)]

    result = detect_prediction_drift(reference_scores, current_scores)

    assert result.drifted is False
    assert result.psi < 0.1
    assert result.ks_p_value > 0.05


def test_detect_prediction_drift_custom_thresholds():
    rng = random.Random(42)
    reference = [rng.gauss(0.5, 0.1) for _ in range(300)]
    current = [rng.gauss(0.55, 0.1) for _ in range(300)]

    # With very strict alpha, slight shift is flagged as drift
    strict_result = detect_prediction_drift(reference, current, alpha=0.5, psi_threshold=0.5)
    assert strict_result.drifted is True

    # With lenient alpha and high psi threshold, it is not flagged
    lenient_result = detect_prediction_drift(reference, current, alpha=1e-10, psi_threshold=1.0)
    assert lenient_result.drifted is False


def test_detect_prediction_drift_rejects_empty_inputs():
    with pytest.raises(ValueError):
        detect_prediction_drift([], [0.5, 0.6])
    with pytest.raises(ValueError):
        detect_prediction_drift([0.5, 0.6], [])
