"""Command-line interface: run a drift check against two CSV files, or a
self-contained synthetic demo.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from driftguard.alerts import AlertManager, ConsoleChannel
from driftguard.dataset import generate_credit_dataset, simulate_model_scores
from driftguard.io import load_features_csv
from driftguard.monitor import DriftMonitor, MonitoringReport


def _print_report(report: MonitoringReport) -> None:
    print("=== Feature drift ===")
    for result in report.feature_results:
        flag = "DRIFTED" if result.drifted else "ok"
        print(f"  {result.feature:<20} psi={result.psi:.4f} ks_p={result.ks_p_value:.6f} [{flag}]")

    if report.prediction_result is not None:
        flag = "DRIFTED" if report.prediction_result.drifted else "ok"
        print(f"=== Prediction drift: psi={report.prediction_result.psi:.4f} [{flag}] ===")

    if report.performance_result is not None:
        r = report.performance_result
        flag = "DEGRADED" if r.degraded else "ok"
        print(
            f"=== Performance ({r.metric}): {r.reference_value:.4f} -> "
            f"{r.current_value:.4f} [{flag}] ==="
        )

    print(f"\nOverall: {'DRIFT DETECTED' if report.has_drift else 'no drift detected'}")


def cmd_check(args: argparse.Namespace) -> None:
    try:
        reference = load_features_csv(args.reference)
        current = load_features_csv(args.current)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)

    monitor = DriftMonitor(psi_threshold=args.psi_threshold, alpha=args.alpha)
    report = monitor.run(reference, current)
    _print_report(report)
    if report.has_drift:
        sys.exit(1)


def cmd_demo(args: argparse.Namespace) -> None:
    reference_features, reference_labels = generate_credit_dataset(args.n, seed=1, drift=False)
    current_features, current_labels = generate_credit_dataset(args.n, seed=2, drift=True)
    reference_scores = simulate_model_scores(reference_features)
    current_scores = simulate_model_scores(current_features)

    monitor = DriftMonitor(alert_manager=AlertManager([ConsoleChannel()]))
    report = monitor.run(
        reference_features,
        current_features,
        reference_scores=reference_scores,
        current_scores=current_scores,
        reference_labels=reference_labels,
        current_labels=current_labels,
    )
    print()
    _print_report(report)
    if report.has_drift:
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="driftguard",
        description="Production data/model drift monitoring for ML systems",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check_p = sub.add_parser("check", help="Compare two CSV feature tables for drift")
    check_p.add_argument("reference", help="Path to the reference (baseline) CSV")
    check_p.add_argument("current", help="Path to the current (production) CSV")
    check_p.add_argument("--alpha", type=float, default=0.01, help="Significance level for KS test")
    check_p.add_argument(
        "--psi-threshold",
        type=float,
        default=0.2,
        help="PSI threshold for drift (default: 0.2)",
    )
    check_p.set_defaults(func=cmd_check)

    demo_p = sub.add_parser("demo", help="Run a full monitoring demo on synthetic credit data")
    demo_p.add_argument(
        "--n", type=int, default=2000, help="Number of synthetic samples (default: 2000)"
    )
    demo_p.set_defaults(func=cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
