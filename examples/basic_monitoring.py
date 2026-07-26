"""End-to-end monitoring run on synthetic credit-risk data: feature
drift, prediction drift, and performance drift, with alerts dispatched
to an in-memory channel for inspection.

Run with: python examples/basic_monitoring.py
"""

from driftguard.alerts import AlertManager, InMemoryChannel
from driftguard.dataset import generate_credit_dataset, simulate_model_scores
from driftguard.monitor import DriftMonitor, MonitoringReport


def main() -> MonitoringReport:
    reference_features, reference_labels = generate_credit_dataset(2000, seed=1, drift=False)
    current_features, current_labels = generate_credit_dataset(2000, seed=2, drift=True)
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

    for result in report.feature_results:
        status = "DRIFTED" if result.drifted else "ok"
        print(
            f"{result.feature:<20} psi={result.psi:.4f}  "
            f"ks_p={result.ks_p_value:.6f}  [{status}]"
        )

    if report.performance_result:
        r = report.performance_result
        print(
            f"\nModel AUC: {r.reference_value:.4f} -> {r.current_value:.4f} "
            f"(degraded={r.degraded})"
        )

    print(f"\n{len(channel.sent)} alert(s) dispatched:")
    for alert in channel.sent:
        print(f"  [{alert.severity}] {alert.title}")

    return report


if __name__ == "__main__":
    main()
