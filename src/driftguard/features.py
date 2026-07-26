"""Feature-level drift detection: compares each feature's reference and
current distributions with both KS and PSI, since they catch different
things (KS: "is this different at all, statistically"; PSI: "how large
is the shift, on the scale practitioners already use for thresholds").
"""

from __future__ import annotations

from dataclasses import dataclass

from driftguard.stats import ks_2sample, population_stability_index


@dataclass
class FeatureDriftResult:
    feature: str
    ks_statistic: float
    ks_p_value: float
    psi: float
    drifted: bool


def detect_feature_drift(
    reference: dict[str, list[float]],
    current: dict[str, list[float]],
    alpha: float = 0.01,
    psi_threshold: float = 0.2,
    bins: int = 10,
) -> list[FeatureDriftResult]:
    """Run drift tests for every feature present in both datasets.

    A feature is flagged as drifted if the KS test rejects the "same
    distribution" null hypothesis at ``alpha``, OR the PSI exceeds
    ``psi_threshold`` (the conventional "significant shift" cutoff).
    """

    results = []
    shared_features = [f for f in reference if f in current]
    for feature in shared_features:
        ks = ks_2sample(reference[feature], current[feature])
        psi = population_stability_index(reference[feature], current[feature], bins=bins)
        drifted = ks.p_value < alpha or psi >= psi_threshold
        results.append(
            FeatureDriftResult(
                feature=feature,
                ks_statistic=ks.statistic,
                ks_p_value=ks.p_value,
                psi=psi,
                drifted=drifted,
            )
        )
    return results
