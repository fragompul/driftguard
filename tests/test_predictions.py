import random

from driftguard.predictions import detect_prediction_drift


def test_detect_prediction_drift_flags_shifted_scores():
    rng = random.Random(0)
    reference_scores = [rng.uniform(0, 1) for _ in range(500)]
    current_scores = [min(1.0, rng.uniform(0, 1) + 0.5) for _ in range(500)]

    result = detect_prediction_drift(reference_scores, current_scores)

    assert result.drifted is True
    assert result.psi > 0


def test_detect_prediction_drift_no_drift_for_identical_distribution():
    rng = random.Random(0)
    reference_scores = [rng.uniform(0, 1) for _ in range(500)]
    current_scores = [rng.uniform(0, 1) for _ in range(500)]

    result = detect_prediction_drift(reference_scores, current_scores)

    assert result.drifted is False
