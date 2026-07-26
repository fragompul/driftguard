from driftguard.alerts import AlertManager, InMemoryChannel
from driftguard.dataset import generate_credit_dataset, simulate_model_scores
from driftguard.monitor import DriftMonitor


def test_monitor_detects_no_drift_on_identical_reference_and_current():
    features, labels = generate_credit_dataset(500, seed=1, drift=False)
    scores = simulate_model_scores(features)
    channel = InMemoryChannel()
    monitor = DriftMonitor(alert_manager=AlertManager([channel]))

    report = monitor.run(
        features, features, reference_scores=scores, current_scores=scores,
        reference_labels=labels, current_labels=labels,
    )

    assert report.has_drift is False
    assert channel.sent == []


def test_monitor_detects_drift_and_dispatches_alerts():
    reference_features, reference_labels = generate_credit_dataset(1000, seed=1, drift=False)
    current_features, current_labels = generate_credit_dataset(1000, seed=2, drift=True)
    reference_scores = simulate_model_scores(reference_features)
    current_scores = simulate_model_scores(current_features)

    channel = InMemoryChannel()
    monitor = DriftMonitor(alert_manager=AlertManager([channel]))
    report = monitor.run(
        reference_features,
        current_features,
        reference_scores=reference_scores,
        current_scores=current_scores,
        reference_labels=reference_labels,
        current_labels=current_labels,
    )

    assert report.has_drift is True
    assert len(report.drifted_features) > 0
    assert len(channel.sent) > 0
    assert any(alert.severity == "critical" for alert in channel.sent)


def test_monitor_feature_only_mode_skips_prediction_and_performance():
    features, _ = generate_credit_dataset(200, seed=1, drift=False)
    monitor = DriftMonitor(alert_manager=AlertManager([InMemoryChannel()]))

    report = monitor.run(features, features)

    assert report.prediction_result is None
    assert report.performance_result is None
    assert report.has_drift is False
