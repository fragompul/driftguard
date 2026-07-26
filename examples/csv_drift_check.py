"""Write two CSV feature tables to disk and check them for drift the way
`driftguard check reference.csv current.csv` would from the CLI.

Run with: python examples/csv_drift_check.py
"""

import csv
import tempfile
from pathlib import Path

from driftguard.dataset import generate_credit_dataset
from driftguard.features import FeatureDriftResult
from driftguard.io import load_features_csv
from driftguard.monitor import DriftMonitor


def _write_csv(path: Path, features: dict[str, list[float]]) -> None:
    columns = list(features)
    rows = zip(*[features[c] for c in columns], strict=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def main() -> list[FeatureDriftResult]:
    reference_features, _ = generate_credit_dataset(500, seed=1, drift=False)
    current_features, _ = generate_credit_dataset(500, seed=2, drift=True)

    with tempfile.TemporaryDirectory() as tmp:
        reference_path = Path(tmp) / "reference.csv"
        current_path = Path(tmp) / "current.csv"
        _write_csv(reference_path, reference_features)
        _write_csv(current_path, current_features)

        reference = load_features_csv(reference_path)
        current = load_features_csv(current_path)

    report = DriftMonitor().run(reference, current)
    for result in report.feature_results:
        print(f"{result.feature}: psi={result.psi:.4f} drifted={result.drifted}")
    return report.feature_results


if __name__ == "__main__":
    main()
