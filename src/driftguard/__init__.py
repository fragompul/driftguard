"""driftguard: production data/model drift monitoring for ML systems."""

from driftguard.alerts import (
    Alert,
    AlertManager,
    ConsoleChannel,
    InMemoryChannel,
    NotificationChannel,
)
from driftguard.dataset import generate_credit_dataset, simulate_model_scores
from driftguard.features import FeatureDriftResult, detect_feature_drift
from driftguard.monitor import DriftMonitor, MonitoringReport
from driftguard.performance import PerformanceDriftResult, accuracy, auc, detect_performance_drift
from driftguard.predictions import PredictionDriftResult, detect_prediction_drift
from driftguard.stats import KSResult, ks_2sample, population_stability_index

__version__ = "0.1.0"

__all__ = [
    "Alert",
    "AlertManager",
    "ConsoleChannel",
    "InMemoryChannel",
    "NotificationChannel",
    "generate_credit_dataset",
    "simulate_model_scores",
    "FeatureDriftResult",
    "detect_feature_drift",
    "PredictionDriftResult",
    "detect_prediction_drift",
    "PerformanceDriftResult",
    "detect_performance_drift",
    "accuracy",
    "auc",
    "DriftMonitor",
    "MonitoringReport",
    "KSResult",
    "ks_2sample",
    "population_stability_index",
]
