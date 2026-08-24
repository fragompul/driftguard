"""Performance drift: did the model's actual predictive accuracy drop?

This is the metric that matters most, but it's also the slowest to get
-- it requires ground-truth labels, which in production often arrive
days or weeks after the prediction (loan default, customer churn,
fraud confirmed). Feature and prediction drift exist precisely to give
an earlier signal while performance drift catches up.

Accuracy and AUC are implemented from scratch (rank-based Mann-Whitney U
for AUC) to keep this package dependency-free.
"""

from __future__ import annotations

from dataclasses import dataclass


def _binarize(scores: list[float], threshold: float = 0.5) -> list[int]:
    return [1 if s >= threshold else 0 for s in scores]


def accuracy(labels: list[int], scores: list[float], threshold: float = 0.5) -> float:
    if not labels:
        raise ValueError("accuracy requires at least one sample")
    if len(labels) != len(scores):
        raise ValueError(
            f"labels and scores must have the same length ({len(labels)} vs {len(scores)})"
        )
    predictions = _binarize(scores, threshold)
    correct = sum(1 for label, pred in zip(labels, predictions, strict=True) if label == pred)
    return correct / len(labels)


def auc(labels: list[int], scores: list[float]) -> float:
    """AUC via the rank-sum (Mann-Whitney U) identity -- no external
    dependency required.
    """

    if not labels:
        raise ValueError("auc requires at least one sample")
    if len(labels) != len(scores):
        raise ValueError(
            f"labels and scores must have the same length ({len(labels)} vs {len(scores)})"
        )

    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("auc requires at least one positive and one negative label")

    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2 + 1  # 1-indexed average rank for ties
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    rank_sum_pos = sum(rank for rank, label in zip(ranks, labels, strict=True) if label == 1)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


_METRICS = {"accuracy": accuracy, "auc": auc}


@dataclass
class PerformanceDriftResult:
    metric: str
    reference_value: float
    current_value: float
    delta: float
    degraded: bool


def detect_performance_drift(
    reference_labels: list[int],
    reference_scores: list[float],
    current_labels: list[int],
    current_scores: list[float],
    metric: str = "auc",
    threshold_drop: float = 0.05,
) -> PerformanceDriftResult:
    if metric not in _METRICS:
        raise ValueError(f"Unknown metric '{metric}'. Available: {list(_METRICS)}")

    metric_fn = _METRICS[metric]
    reference_value = metric_fn(reference_labels, reference_scores)
    current_value = metric_fn(current_labels, current_scores)
    delta = current_value - reference_value

    return PerformanceDriftResult(
        metric=metric,
        reference_value=reference_value,
        current_value=current_value,
        delta=delta,
        degraded=delta < -threshold_drop,
    )
