"""Statistical two-sample tests for drift detection, implemented without a
scipy/numpy dependency.

Two complementary tests are provided because they catch different shapes
of drift: the KS test is sensitive to any distributional difference
(shift, spread, shape) and gives a p-value; PSI is the industry-standard
metric in credit risk / fraud modeling for reporting *how much* a
feature's binned distribution has shifted, with well-known threshold
conventions (< 0.1 stable, 0.1-0.25 moderate, > 0.25 significant).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class KSResult:
    statistic: float
    p_value: float


def _ecdf_at_points(sorted_sample: list[float], points: list[float]) -> list[float]:
    n = len(sorted_sample)
    result = []
    for point in points:
        # Number of sample values <= point, via binary search.
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if sorted_sample[mid] <= point:
                lo = mid + 1
            else:
                hi = mid
        result.append(lo / n)
    return result


def _kolmogorov_p_value(statistic: float, n1: int, n2: int) -> float:
    """Asymptotic two-sided p-value for the two-sample KS statistic
    (the standard Kolmogorov distribution approximation)."""

    n_eff = n1 * n2 / (n1 + n2)
    en = math.sqrt(n_eff)
    lam = (en + 0.12 + 0.11 / en) * statistic

    if lam < 1e-9:
        # Statistic is (numerically) zero -- the series below doesn't
        # converge at lambda=0, but a zero statistic trivially means "no
        # evidence of a distribution difference", i.e. p-value 1.
        return 1.0

    total = 0.0
    for k in range(1, 101):
        term = 2 * (-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam)
        total += term
        if abs(term) < 1e-10:
            break
    return min(max(total, 0.0), 1.0)


def ks_2sample(sample1: list[float], sample2: list[float]) -> KSResult:
    """Two-sample Kolmogorov-Smirnov test: the maximum absolute difference
    between the two samples' empirical CDFs, with an asymptotic p-value.

    A small p-value indicates the two samples likely come from different
    distributions -- i.e. the feature has drifted.
    """

    if not sample1 or not sample2:
        raise ValueError("ks_2sample requires two non-empty samples")

    sorted1 = sorted(sample1)
    sorted2 = sorted(sample2)
    all_points = sorted1 + sorted2

    cdf1 = _ecdf_at_points(sorted1, all_points)
    cdf2 = _ecdf_at_points(sorted2, all_points)
    statistic = max(abs(a - b) for a, b in zip(cdf1, cdf2, strict=True))

    p_value = _kolmogorov_p_value(statistic, len(sample1), len(sample2))
    return KSResult(statistic=statistic, p_value=p_value)


def population_stability_index(
    reference: list[float], current: list[float], bins: int = 10
) -> float:
    """Population Stability Index between a reference and current sample.

    Bin edges are computed from the *reference* sample's quantiles (the
    standard convention -- reference defines the bins, current is
    measured against them), so a currently-empty bin in the reference
    doesn't distort the score.
    """

    if not reference or not current:
        raise ValueError("population_stability_index requires two non-empty samples")

    sorted_ref = sorted(reference)
    edges = _quantile_edges(sorted_ref, bins)

    ref_counts = _bin_counts(reference, edges)
    cur_counts = _bin_counts(current, edges)

    ref_total = len(reference)
    cur_total = len(current)
    epsilon = 1e-6

    psi = 0.0
    for ref_count, cur_count in zip(ref_counts, cur_counts, strict=True):
        ref_pct = max(ref_count / ref_total, epsilon)
        cur_pct = max(cur_count / cur_total, epsilon)
        psi += (cur_pct - ref_pct) * math.log(cur_pct / ref_pct)
    return psi


def _quantile_edges(sorted_values: list[float], bins: int) -> list[float]:
    n = len(sorted_values)
    edges = []
    for i in range(1, bins):
        idx = min(int(round(i / bins * (n - 1))), n - 1)
        edges.append(sorted_values[idx])
    return edges


def _bin_counts(values: list[float], edges: list[float]) -> list[int]:
    counts = [0] * (len(edges) + 1)
    for value in values:
        lo, hi = 0, len(edges)
        while lo < hi:
            mid = (lo + hi) // 2
            if edges[mid] < value:
                lo = mid + 1
            else:
                hi = mid
        counts[lo] += 1
    return counts
