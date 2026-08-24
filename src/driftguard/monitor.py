"""DriftMonitor: orchestrates feature/prediction/performance drift checks
and turns the results into alerts.
"""

from __future__ import annotations

from dataclasses import dataclass

from driftguard.alerts import Alert, AlertManager
from driftguard.features import FeatureDriftResult, detect_feature_drift
from driftguard.performance import PerformanceDriftResult, detect_performance_drift
from driftguard.predictions import PredictionDriftResult, detect_prediction_drift


@dataclass
class MonitoringReport:
    feature_results: list[FeatureDriftResult]
    prediction_result: PredictionDriftResult | None = None
    performance_result: PerformanceDriftResult | None = None

    @property
    def drifted_features(self) -> list[FeatureDriftResult]:
        return [r for r in self.feature_results if r.drifted]

    @property
    def has_drift(self) -> bool:
        if self.drifted_features:
            return True
        if self.prediction_result is not None and self.prediction_result.drifted:
            return True
        return bool(self.performance_result is not None and self.performance_result.degraded)


class DriftMonitor:
    def __init__(
        self,
        alert_manager: AlertManager | None = None,
        alpha: float = 0.01,
        psi_threshold: float = 0.2,
        performance_drop_threshold: float = 0.05,
    ) -> None:
        self.alert_manager = alert_manager or AlertManager()
        self.alpha = alpha
        self.psi_threshold = psi_threshold
        self.performance_drop_threshold = performance_drop_threshold

    def run(
        self,
        reference_features: dict[str, list[float]],
        current_features: dict[str, list[float]],
        reference_scores: list[float] | None = None,
        current_scores: list[float] | None = None,
        reference_labels: list[int] | None = None,
        current_labels: list[int] | None = None,
        performance_metric: str = "auc",
    ) -> MonitoringReport:
        feature_results = detect_feature_drift(
            reference_features, current_features, alpha=self.alpha, psi_threshold=self.psi_threshold
        )

        prediction_result: PredictionDriftResult | None = None
        if reference_scores is not None and current_scores is not None:
            prediction_result = detect_prediction_drift(
                reference_scores, current_scores, alpha=self.alpha, psi_threshold=self.psi_threshold
            )

        performance_result: PerformanceDriftResult | None = None
        if (
            reference_labels is not None
            and current_labels is not None
            and reference_scores is not None
            and current_scores is not None
        ):
            performance_result = detect_performance_drift(
                reference_labels,
                reference_scores,
                current_labels,
                current_scores,
                metric=performance_metric,
                threshold_drop=self.performance_drop_threshold,
            )

        report = MonitoringReport(
            feature_results=feature_results,
            prediction_result=prediction_result,
            performance_result=performance_result,
        )
        self._dispatch_alerts(report)
        return report

    def _dispatch_alerts(self, report: MonitoringReport) -> None:
        from driftguard.alerts import Severity

        for result in report.drifted_features:
            severity: Severity = "critical" if result.psi >= 2 * self.psi_threshold else "warning"
            self.alert_manager.dispatch(
                Alert(
                    title=f"Feature drift detected: {result.feature}",
                    severity=severity,
                    details={
                        "psi": round(result.psi, 4),
                        "ks_statistic": round(result.ks_statistic, 4),
                        "ks_p_value": round(result.ks_p_value, 6),
                    },
                )
            )

        if report.prediction_result is not None and report.prediction_result.drifted:
            self.alert_manager.dispatch(
                Alert(
                    title="Prediction distribution drift detected",
                    severity="warning",
                    details={
                        "psi": round(report.prediction_result.psi, 4),
                        "ks_p_value": round(report.prediction_result.ks_p_value, 6),
                    },
                )
            )

        if report.performance_result is not None and report.performance_result.degraded:
            perf_result = report.performance_result
            self.alert_manager.dispatch(
                Alert(
                    title=f"Model performance degraded ({perf_result.metric})",
                    severity="critical",
                    details={
                        "reference": round(perf_result.reference_value, 4),
                        "current": round(perf_result.current_value, 4),
                        "delta": round(perf_result.delta, 4),
                    },
                )
            )
