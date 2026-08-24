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
    assert by_name["shifted"].psi > 0.25
    assert by_name["shifted"].ks_p_value < 0.01


def test_detect_feature_drift_only_considers_shared_features():
    reference = {"a": [1.0, 2.0, 3.0], "only_in_reference": [1.0, 2.0, 3.0]}
    current = {"a": [1.0, 2.0, 3.0], "only_in_current": [1.0, 2.0, 3.0]}

    results = detect_feature_drift(reference, current)

    assert [r.feature for r in results] == ["a"]


def test_detect_feature_drift_empty_input_returns_empty_list():
    assert detect_feature_drift({}, {}) == []


def test_detect_feature_drift_custom_thresholds():
    rng = random.Random(42)
    reference = {"feat": [rng.gauss(0, 1) for _ in range(200)]}
    current = {"feat": [rng.gauss(0.2, 1) for _ in range(200)]}

    # Strict thresholds detect mild drift
    strict = detect_feature_drift(reference, current, alpha=0.5, psi_threshold=0.01)
    assert strict[0].drifted is True

    # Relaxed thresholds ignore mild drift
    relaxed = detect_feature_drift(reference, current, alpha=1e-10, psi_threshold=1.0)
    assert relaxed[0].drifted is False
