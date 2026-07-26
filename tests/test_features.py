import random

from driftguard.features import detect_feature_drift


def test_detect_feature_drift_flags_shifted_feature_only():
    rng = random.Random(0)
    reference = {
        "stable": [rng.gauss(0, 1) for _ in range(500)],
        "shifted": [rng.gauss(0, 1) for _ in range(500)],
    }
    current = {
        "stable": [rng.gauss(0, 1) for _ in range(500)],
        "shifted": [rng.gauss(4, 1) for _ in range(500)],
    }

    results = detect_feature_drift(reference, current)
    by_name = {r.feature: r for r in results}

    assert by_name["stable"].drifted is False
    assert by_name["shifted"].drifted is True


def test_detect_feature_drift_only_considers_shared_features():
    reference = {"a": [1.0, 2.0, 3.0], "only_in_reference": [1.0, 2.0, 3.0]}
    current = {"a": [1.0, 2.0, 3.0], "only_in_current": [1.0, 2.0, 3.0]}

    results = detect_feature_drift(reference, current)

    assert [r.feature for r in results] == ["a"]


def test_detect_feature_drift_empty_input_returns_empty_list():
    assert detect_feature_drift({}, {}) == []
