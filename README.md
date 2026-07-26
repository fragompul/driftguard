# driftguard

[![CI](https://github.com/fragompul/driftguard/actions/workflows/ci.yml/badge.svg)](https://github.com/fragompul/driftguard/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-informational)](https://github.com/astral-sh/ruff)

Production data/model drift monitoring for ML systems: statistical
**feature drift** (KS test + PSI), **prediction drift** (on model output
scores, no labels required), **performance drift** (AUC/accuracy decay
once labels arrive), and a pluggable **alerting** engine — all with zero
required third-party dependencies.

## The problem

A model that scored well at training time doesn't stay accurate forever.
In production, three things silently break it:

- **The input population shifts** — a credit portfolio skews toward
  lower-income applicants during a downturn, a fraud model sees a new
  attack pattern, a recommender's user base changes composition.
- **The model's own output distribution shifts** — often the first
  visible symptom, and the cheapest one to monitor: it needs no
  ground-truth labels, just the scores already being produced.
- **Actual predictive performance degrades** — the metric that matters
  most, but the slowest to observe, because ground truth (default,
  churn, fraud confirmation) often arrives days or weeks after the
  prediction.

`driftguard` monitors all three layers and turns the result into alerts,
so degradation is caught via feature/prediction drift long before enough
labels accumulate to measure the performance hit directly.

## Architecture

```mermaid
flowchart LR
    RefFeat["Reference data"] --> FD["Feature drift\n(KS + PSI)"]
    CurFeat["Current data"] --> FD
    RefScores["Reference scores"] --> PD["Prediction drift"]
    CurScores["Current scores"] --> PD
    Labels["Labels (delayed)"] --> PerfD["Performance drift\n(AUC/accuracy)"]
    FD --> Report["MonitoringReport"]
    PD --> Report
    PerfD --> Report
    Report --> Alerts["AlertManager"] --> Channels["Console / Slack / PagerDuty..."]
```

See [`docs/architecture.md`](docs/architecture.md) for the full pipeline
diagram and design rationale.

## Installation

```bash
pip install -e ".[dev]"
```

## Quickstart

```python
from driftguard import DriftMonitor, generate_credit_dataset, simulate_model_scores

reference_features, reference_labels = generate_credit_dataset(2000, seed=1, drift=False)
current_features, current_labels = generate_credit_dataset(2000, seed=2, drift=True)
reference_scores = simulate_model_scores(reference_features)
current_scores = simulate_model_scores(current_features)

monitor = DriftMonitor()
report = monitor.run(
    reference_features, current_features,
    reference_scores=reference_scores, current_scores=current_scores,
    reference_labels=reference_labels, current_labels=current_labels,
)

print(report.has_drift, [r.feature for r in report.drifted_features])
```

### Custom alert channels

```python
from driftguard import AlertManager, NotificationChannel

class SlackChannel(NotificationChannel):
    def send(self, alert):
        post_to_slack(f"[{alert.severity}] {alert.title}: {alert.details}")

monitor = DriftMonitor(alert_manager=AlertManager([SlackChannel()]))
```

### CLI

```bash
driftguard demo --n 2000                       # synthetic end-to-end demo
driftguard check reference.csv current.csv     # compare two feature tables
```

Full runnable examples in [`examples/`](examples/):

```bash
python examples/basic_monitoring.py       # full feature+prediction+performance run
python examples/custom_alert_channel.py   # wiring in a custom notification channel
python examples/csv_drift_check.py        # loading feature tables from CSV
```

## Key design decisions

- **Two statistical tests per feature** — KS for statistical rigor (a
  p-value), PSI for the operational convention the credit-risk/fraud
  industry already uses for thresholds (< 0.1 stable, > 0.25 significant).
- **PSI bins are computed from the reference sample** — the reference
  distribution defines "normal"; current data is measured against fixed
  bins, making the score directional and comparable across runs.
- **AUC and accuracy are implemented from scratch** (rank-based
  Mann-Whitney U for AUC) — zero scikit-learn/numpy dependency.
- **Alerting is a one-method interface** (`NotificationChannel`) — adding
  Slack, PagerDuty, or an internal incident system needs a new class, not
  changes to `DriftMonitor`.

## Why this matters

The failure mode I've seen repeatedly in production ML is a model that
was validated once at launch and never checked again — degradation is
discovered only when someone downstream notices the business metric is
off, weeks after it started. Feature and prediction drift give a signal
before that: they need no ground truth, only the data and scores already
flowing through the system, which is exactly what makes them cheap enough
to run continuously in CI or a scheduled job rather than as a one-time
launch check.

## Development

```bash
pip install -e ".[dev]"
ruff check src tests examples
mypy src
pytest --cov=driftguard --cov-report=term-missing
```

## License

[MIT](LICENSE)

## Author

**Francisco Javier Gómez Pulido**

*AI Lead @ AAPEX | Double Degree in Mathematics & Computer Science | Master's in Artificial Intelligence*

📫 **Let's connect:**
* **LinkedIn:** [linkedin.com/in/frangomezpulido](https://www.linkedin.com/in/frangomezpulido)
* **GitHub:** [github.com/fragompul](https://github.com/fragompul)
* **Email:** [frangomezpulido2002@gmail.com](mailto:frangomezpulido2002@gmail.com)

---
*If you find this repository interesting or useful, feel free to ⭐ star it!*
