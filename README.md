# driftguard

[![CI](https://github.com/fragompul/driftguard/actions/workflows/ci.yml/badge.svg)](https://github.com/fragompul/driftguard/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-informational)](https://github.com/astral-sh/ruff)

Production data and model drift monitoring for ML systems: statistical
**feature drift** (two-sample KS test + PSI), **prediction drift** (on model output
distributions with zero label dependencies), **performance drift** (AUC/accuracy decay
once ground-truth labels arrive), and a pluggable **alerting engine** — built with zero
required third-party runtime dependencies.

---

## The Problem

A machine learning model that scored well during offline validation rarely stays accurate indefinitely in production. Real-world systems degrade across three sequential layers:

1. **Input population shifts (Data Drift)**: A credit portfolio skews toward lower-income applicants during an economic downturn, a fraud model encounters novel attack patterns, or user behavior evolves.
2. **Model prediction shifts (Prediction Drift)**: The model's output score distribution shifts. This is the earliest, lowest-cost warning sign to monitor: it requires **no ground-truth labels**, only the inference probabilities already being generated.
3. **True predictive degradation (Concept / Performance Drift)**: The metric that matters most (e.g. AUC, accuracy). However, ground-truth outcomes (loan default, churn, confirmed fraud) often lag inference by days, weeks, or months.

`driftguard` monitors all three tiers simultaneously and triggers structured alerts, enabling ML teams to detect distribution shifts weeks before downstream business metrics are impacted.

```mermaid
flowchart LR
    A["1. Feature Drift\n(Immediate, Unlabeled)"] --> B["2. Prediction Drift\n(Immediate, Unlabeled)"]
    B --> C["3. Performance Drift\n(Delayed Ground Truth)"]
    style A fill:#e8f5e9,stroke:#2e7d32
    style B fill:#fff8e1,stroke:#f57f17
    style C fill:#ffebee,stroke:#c62828
```

---

## Architecture

```mermaid
flowchart LR
    RefFeat["Reference features"] --> FD["Feature drift\n(KS test + PSI)"]
    CurFeat["Current features"] --> FD
    RefScores["Reference scores"] --> PD["Prediction drift\n(KS test + PSI)"]
    CurScores["Current scores"] --> PD
    Labels["Ground truth (delayed)"] --> PerfD["Performance drift\n(AUC / Accuracy decay)"]
    FD --> Report["MonitoringReport"]
    PD --> Report
    PerfD --> Report
    Report --> Alerts["AlertManager"] --> Channels["Console / Slack / PagerDuty / Webhooks"]
```

See [`docs/architecture.md`](docs/architecture.md) for full design rationale and component specifications.

---

## Key Design Decisions

- **Complementary Dual Statistical Tests**:
  - **Kolmogorov-Smirnov (KS) Test**: Non-parametric two-sample test sensitive to differences in shape, spread, and location; computes an exact asymptotic p-value.
  - **Population Stability Index (PSI)**: Industry standard in credit risk and fraud systems with standardized operational thresholds (`< 0.1` stable, `0.1 - 0.25` moderate shift, `> 0.25` significant drift).
- **Reference-Anchored PSI Quantile Bins**: Quantile bin edges are computed strictly from the *reference* distribution. Current inference data is projected onto these fixed bins, ensuring directional consistency across evaluation windows.
- **Zero Runtime Dependencies**: Core statistical routines, empirical CDF search, Mann-Whitney U AUC calculation, and CSV parsing are implemented from scratch in pure Python 3.11+ standard library.
- **Decoupled Pluggable Alerting**: Alert dispatching adheres to the Open-Closed Principle via the `NotificationChannel` interface (`ConsoleChannel`, `InMemoryChannel`, custom webhooks).

---

## Project Structure

```
driftguard/
├── .github/
│   └── workflows/
│       └── ci.yml               # Multi-version Python CI (lint, format, mypy, pytest, docker)
├── docs/
│   └── architecture.md          # Technical design & statistical rationale
├── examples/
│   ├── basic_monitoring.py      # End-to-end 3-tier monitoring pipeline
│   ├── custom_alert_channel.py  # Slack-style custom webhook channel implementation
│   └── csv_drift_check.py       # File-based CSV monitoring workflow
├── src/
│   └── driftguard/
│       ├── __init__.py          # Public API exports
│       ├── alerts.py            # Notification channels & AlertManager
│       ├── cli.py               # Command-line interface (`driftguard check`, `demo`)
│       ├── dataset.py           # Synthetic credit-risk data generator & score simulator
│       ├── features.py          # Feature distribution drift detection
│       ├── io.py                # Header-validated CSV parser
│       ├── monitor.py           # DriftMonitor pipeline orchestrator
│       ├── performance.py       # Mann-Whitney U AUC, accuracy, & performance decay
│       ├── predictions.py       # Inference score drift detection
│       └── stats.py             # Dependency-free 2-sample KS test & PSI
├── tests/                       # Unit, integration, and example verification tests
├── Dockerfile                   # Minimal containerized runtime
└── pyproject.toml               # Package metadata and strict tooling configs
```

---

## Installation

```bash
# Clone repository
git clone https://github.com/fragompul/driftguard.git
cd driftguard

# Install in editable mode with development dependencies
pip install -e ".[dev]"
```

---

## Quickstart

```python
from driftguard import DriftMonitor, generate_credit_dataset, simulate_model_scores

# 1. Generate synthetic baseline (reference) and drifted (production) datasets
reference_features, reference_labels = generate_credit_dataset(2000, seed=1, drift=False)
current_features, current_labels = generate_credit_dataset(2000, seed=2, drift=True)

# 2. Simulate inference scores from a fixed model
reference_scores = simulate_model_scores(reference_features)
current_scores = simulate_model_scores(current_features)

# 3. Execute monitoring pipeline
monitor = DriftMonitor()
report = monitor.run(
    reference_features,
    current_features,
    reference_scores=reference_scores,
    current_scores=current_scores,
    reference_labels=reference_labels,
    current_labels=current_labels,
)

print(f"Drift detected: {report.has_drift}")
for result in report.drifted_features:
    print(f" - {result.feature}: PSI={result.psi:.4f}, KS p-val={result.ks_p_value:.6f}")
```

### Custom Notification Channels

```python
from driftguard import Alert, AlertManager, DriftMonitor, NotificationChannel

class SlackChannel(NotificationChannel):
    def send(self, alert: Alert) -> None:
        payload = {
            "text": f"[{alert.severity.upper()}] {alert.title}",
            "details": alert.details,
            "timestamp": alert.timestamp,
        }
        # post_to_webhook(url, json=payload)
        print(f"Dispatched to Slack: {payload}")

monitor = DriftMonitor(alert_manager=AlertManager([SlackChannel()]))
```

---

## Command Line Interface (CLI)

```bash
# Run self-contained end-to-end synthetic demo
driftguard demo --n 2000

# Compare two CSV feature tables
driftguard check baseline_features.csv production_features.csv --alpha 0.01 --psi-threshold 0.2
```

### Runnable Examples

```bash
python examples/basic_monitoring.py       # Full 3-layer monitoring run
python examples/custom_alert_channel.py   # Custom alert channel implementation
python examples/csv_drift_check.py        # File-based CSV drift check
```

---

## Development & Verification

```bash
# Format code
ruff format src tests examples

# Lint checks
ruff check src tests examples

# Strict static type checking
mypy src

# Run test suite with full branch coverage
pytest --cov=driftguard --cov-report=term-missing
```

---

## License

[MIT](LICENSE)

---

## Author

**Francisco Javier Gómez Pulido**

*AI Lead @ AAPEX | Double Degree in Mathematics & Computer Science | Master's in Artificial Intelligence*

📫 **Let's connect:**
* **LinkedIn:** [linkedin.com/in/frangomezpulido](https://www.linkedin.com/in/frangomezpulido)
* **GitHub:** [github.com/fragompul](https://github.com/fragompul)
* **Email:** [frangomezpulido2002@gmail.com](mailto:frangomezpulido2002@gmail.com)

---
*If you find this repository interesting or useful, feel free to ⭐ star it!*
