"""Shared export and missing-value rules for the TYNDP hydro preparation."""
from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, object]]) -> int:
    """Write rows in the declared column order and return the exported count."""
    row_count = 0
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            row_count += 1
    return row_count


def sum_optional(left: float | None, right: float | None) -> float | None:
    """Sum known values, keeping a fully missing observation missing."""
    if left is None:
        return right
    if right is None:
        return left
    return left + right
