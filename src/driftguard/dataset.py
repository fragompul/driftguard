"""A synthetic credit-risk dataset generator.

Lets the whole monitoring pipeline -- feature drift, prediction drift,
performance drift, alerting -- be demonstrated and tested end-to-end
without a real dataset or network access. ``drift=True`` shifts the
applicant population (lower income, higher credit utilization, more
late payments) the way a real portfolio might shift during an economic
downturn, plus a higher baseline default rate (label/concept drift).
"""

from __future__ import annotations

import math
import random


def generate_credit_dataset(
    n: int, seed: int = 42, drift: bool = False
) -> tuple[dict[str, list[float]], list[int]]:
    """Generate synthetic applicant features and default labels.

    Returns ``(features, labels)`` where ``features`` maps feature name
    to a list of ``n`` values and ``labels`` is a list of ``n`` binary
    default indicators (1 = defaulted).
    """

    rng = random.Random(seed)

    income_mean = 35_000.0 if drift else 50_000.0
    utilization_mean = 0.55 if drift else 0.30
    late_payments_mean = 3.0 if drift else 1.0

    age = [max(18.0, rng.gauss(40, 10)) for _ in range(n)]
    income = [max(0.0, rng.gauss(income_mean, 12_000)) for _ in range(n)]
    credit_utilization = [min(max(rng.gauss(utilization_mean, 0.15), 0.0), 1.0) for _ in range(n)]
    num_late_payments = [float(max(0, round(rng.gauss(late_payments_mean, 1.0)))) for _ in range(n)]

    features = {
        "age": age,
        "income": income,
        "credit_utilization": credit_utilization,
        "num_late_payments": num_late_payments,
    }

    concept_shift = 0.7 if drift else 0.0
    labels = []
    for i in range(n):
        risk = (
            -income[i] / 50_000
            + credit_utilization[i] * 2.5
            + num_late_payments[i] * 0.3
            + concept_shift
        )
        prob_default = 1 / (1 + math.exp(-(risk - 2.0)))
        labels.append(1 if rng.random() < prob_default else 0)

    return features, labels


def simulate_model_scores(
    features: dict[str, list[float]], seed: int = 123, noise: float = 0.08
) -> list[float]:
    """Simulate a fixed, already-trained model's predicted probability of
    default, using the *reference*-population risk function -- so that
    scoring a drifted population with this fixed model produces the kind
    of performance degradation a real static production model would show.
    """

    rng = random.Random(seed)
    n = len(next(iter(features.values())))
    scores = []
    for i in range(n):
        risk = (
            -features["income"][i] / 50_000
            + features["credit_utilization"][i] * 2.5
            + features["num_late_payments"][i] * 0.3
        )
        score = 1 / (1 + math.exp(-(risk - 2.0))) + rng.gauss(0, noise)
        scores.append(min(max(score, 0.0), 1.0))
    return scores
