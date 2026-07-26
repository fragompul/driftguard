# Architecture

## Monitoring pipeline

```mermaid
flowchart TB
    RefFeat["Reference features"] --> FD["detect_feature_drift()\n(KS + PSI per feature)"]
    CurFeat["Current features"] --> FD

    RefScores["Reference scores"] --> PD["detect_prediction_drift()\n(KS + PSI on scores)"]
    CurScores["Current scores"] --> PD

    RefLabels["Reference labels"] --> PerfD["detect_performance_drift()\n(AUC / accuracy delta)"]
    CurLabels["Current labels"] --> PerfD
    RefScores --> PerfD
    CurScores --> PerfD

    FD --> Report["MonitoringReport"]
    PD --> Report
    PerfD --> Report

    Report --> AM["AlertManager"]
    AM --> Console["ConsoleChannel"]
    AM --> Custom["Custom channel\n(Slack, PagerDuty, ...)"]
```

## Why three layers of drift detection

```mermaid
flowchart LR
    A["Feature drift\n(available immediately,\nno labels needed)"] --> B["Prediction drift\n(available immediately,\nno labels needed)"]
    B --> C["Performance drift\n(needs ground-truth labels,\noften delayed days/weeks)"]
    style A fill:#e8f5e9
    style B fill:#fff8e1
    style C fill:#ffebee
```

Feature and prediction drift are the earliest, cheapest signals — they
need no ground truth, just the data and scores already flowing through
the system. Performance drift is the metric that actually matters, but
it's the slowest to obtain, because confirmed outcomes (loan default,
churn, fraud confirmation) lag the prediction. Monitoring all three
means catching a problem via feature/prediction drift days or weeks
before enough labels arrive to measure the performance hit directly.

## Design decisions

- **Two statistical tests per feature, not one.** The Kolmogorov-Smirnov
  test answers "is this distribution different at all, statistically" and
  produces a p-value; PSI answers "how large is the shift" on the scale
  the credit-risk/fraud industry already uses for alert thresholds
  (< 0.1 stable, 0.1-0.25 moderate, > 0.25 significant). Relying on only
  one under-serves either the statistical rigor or the operational
  convention.
- **PSI bins are computed from the reference sample's quantiles**, not
  the current sample's — the reference distribution defines what
  "normal" looks like; the current sample is measured against those
  fixed bins, which is what makes PSI directional and comparable across
  runs.
- **AUC and accuracy are implemented from scratch** (rank-based
  Mann-Whitney U for AUC) to keep the package free of a scikit-learn/numpy
  dependency, matching the "hardened but minimal" philosophy used across
  this portfolio's other projects.
- **Alerting is a small interface (`NotificationChannel`), not a fixed
  set of integrations.** `DriftMonitor` only ever depends on `.send()`;
  adding a Slack, PagerDuty, or internal-incident channel is a class with
  one method, with zero changes to the monitoring pipeline itself.
- **The synthetic dataset generator exists so the whole pipeline —
  feature drift, prediction drift, performance drift, alerting — can be
  demonstrated and tested end-to-end without a real dataset**, while
  still modeling a realistic drift scenario: a fixed production model
  scored against a population that has shifted (lower income, higher
  credit utilization, more late payments) — the standard way a static
  model degrades in production without anyone touching its code.
