"""Minimal CSV loading for feature data -- keeps the CLI dependency-free
(no pandas required to load a simple numeric feature table)."""

from __future__ import annotations

import csv
from pathlib import Path


def load_features_csv(path: str | Path) -> dict[str, list[float]]:
    """Load a CSV with a header row into ``{column: [values...]}``, with
    every column parsed as float.

    Raises:
        ValueError: If the file has no header row, contains no data rows,
            or a value in any column cannot be parsed as float.
    """

    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header row")

        columns: dict[str, list[float]] = {name: [] for name in reader.fieldnames}
        row_count = 0
        for row in reader:
            row_count += 1
            for name, raw_value in row.items():
                try:
                    columns[name].append(float(raw_value))
                except ValueError as exc:
                    raise ValueError(
                        f"Non-numeric value {raw_value!r} in column '{name}' of {path}"
                    ) from exc

        if row_count == 0:
            raise ValueError(f"{path} contains a header but no data rows")

    return columns
