"""Prediction drift: monitors the model's *output* distribution.

This is the cheapest drift signal to compute in production, because it
needs no ground-truth labels -- only the scores the model already
produces at inference time. It doesn't tell you the model is wrong, but
a shift in the predicted-probability distribution is often the earliest
available warning that *something* upstream (a feature pipeline bug, a
population shift) has changed.
"""

from __future__ import annotations

from dataclasses import dataclass

from driftguard.stats import ks_2sample, population_stability_index


@dataclass
class PredictionDriftResult:
    ks_statistic: float
    ks_p_value: float
    psi: float
    drifted: bool


def detect_prediction_drift(
    reference_scores: list[float],
    current_scores: list[float],
    alpha: float = 0.01,
    psi_threshold: float = 0.2,
    bins: int = 10,
) -> PredictionDriftResult:
    ks = ks_2sample(reference_scores, current_scores)
    psi = population_stability_index(reference_scores, current_scores, bins=bins)
    drifted = ks.p_value < alpha or psi >= psi_threshold
    return PredictionDriftResult(
        ks_statistic=ks.statistic, ks_p_value=ks.p_value, psi=psi, drifted=drifted
    )
