"""Minimal CSV loading for feature data -- keeps the CLI dependency-free
(no pandas required to load a simple numeric feature table)."""

from __future__ import annotations

import csv
from pathlib import Path


def load_features_csv(path: str | Path) -> dict[str, list[float]]:
    """Load a CSV with a header row into ``{column: [values...]}``, with
    every column parsed as float. Raises ``ValueError`` with the offending
    column name if a value isn't numeric.
    """

    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header row")

        columns: dict[str, list[float]] = {name: [] for name in reader.fieldnames}
        for row in reader:
            for name, raw_value in row.items():
                try:
                    columns[name].append(float(raw_value))
                except ValueError as exc:
                    raise ValueError(
                        f"Non-numeric value {raw_value!r} in column '{name}' of {path}"
                    ) from exc
    return columns
