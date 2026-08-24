from driftguard.alerts import AlertManager, InMemoryChannel
from driftguard.dataset import generate_credit_dataset, simulate_model_scores
from driftguard.monitor import DriftMonitor, MonitoringReport
from driftguard.performance import PerformanceDriftResult
from driftguard.predictions import PredictionDriftResult


def test_monitor_detects_no_drift_on_identical_reference_and_current():
    features, labels = generate_credit_dataset(500, seed=1, drift=False)
    scores = simulate_model_scores(features)
    channel = InMemoryChannel()
    monitor = DriftMonitor(alert_manager=AlertManager([channel]))

    report = monitor.run(
        features,
        features,
        reference_scores=scores,
        current_scores=scores,
        reference_labels=labels,
        current_labels=labels,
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


def test_has_drift_true_when_only_prediction_drifts():
    """has_drift returns True when prediction drifts even if features are stable."""
    # Build a report directly with a drifted prediction result but no feature drift.
    report = MonitoringReport(
        feature_results=[],
        prediction_result=PredictionDriftResult(
            ks_statistic=0.9, ks_p_value=0.0001, psi=0.5, drifted=True
        ),
        performance_result=None,
    )

    assert report.has_drift is True


def test_has_drift_true_when_only_performance_degrades():
    """has_drift returns True when performance is degraded even if no feature/prediction drift."""
    report = MonitoringReport(
        feature_results=[],
        prediction_result=None,
        performance_result=PerformanceDriftResult(
            metric="auc",
            reference_value=0.85,
            current_value=0.75,
            delta=-0.10,
            degraded=True,
        ),
    )

    assert report.has_drift is True


def test_monitor_dispatches_performance_degradation_alert():
    """A performance alert with severity 'critical' is dispatched when AUC drops."""
    reference_features, reference_labels = generate_credit_dataset(1000, seed=1, drift=False)
    current_features, current_labels = generate_credit_dataset(1000, seed=2, drift=True)
    reference_scores = simulate_model_scores(reference_features)
    current_scores = simulate_model_scores(current_features)

    channel = InMemoryChannel()
    # Use a very small performance_drop_threshold so the degradation is definitely flagged.
    monitor = DriftMonitor(
        alert_manager=AlertManager([channel]),
        performance_drop_threshold=0.001,
    )
    monitor.run(
        reference_features,
        current_features,
        reference_scores=reference_scores,
        current_scores=current_scores,
        reference_labels=reference_labels,
        current_labels=current_labels,
    )

    perf_alerts = [a for a in channel.sent if "performance" in a.title.lower()]
    assert len(perf_alerts) >= 1
    assert perf_alerts[0].severity == "critical"
