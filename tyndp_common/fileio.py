"""Delimiter detection, CSV reading and JSON writing shared by all modules."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

DEFAULT_DELIMITERS = (";", "\t", ",")


def require_existing_file(path: Path | None, setting_name: str, hint: str) -> Path:
    """Check an explicitly configured input and retain the workflow's repair hint.

    Access failures on a network share are reported separately from missing
    settings. Callers retain their existing names by importing this function.
    """
    if path is None:
        raise ValueError(f"{setting_name} is required. {hint}")
    try:
        exists = path.exists()
    except OSError as exc:
        raise FileNotFoundError(f"Could not access configured {setting_name}: {path}. {hint}") from exc
    if not exists:
        raise FileNotFoundError(f"Configured {setting_name} does not exist: {path}. {hint}")
    return path


def windows_io_path(path: str | os.PathLike[str]) -> Path:
    """Keep derived output names usable when Windows long paths are disabled."""
    path = Path(path)
    if os.name != "nt":
        return path
    absolute = os.path.abspath(path)
    if absolute.startswith("\\\\?\\"):
        return Path(absolute)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def detect_delimiter(
    path: str | os.PathLike[str],
    fallback: str = ";",
    *,
    candidates: tuple[str, ...] = DEFAULT_DELIMITERS,
) -> str:
    """Return the most frequent header delimiter; ties go to the earlier candidate.

    Only the header is read, even for multi-gigabyte profile tables.
    """
    with Path(path).open("r", encoding="utf-8-sig", errors="replace") as handle:
        header = handle.readline()
    counts = {separator: header.count(separator) for separator in candidates}
    separator, count = max(counts.items(), key=lambda item: item[1])
    return separator if count else fallback


def read_csv_auto(path: str | os.PathLike[str], io_path: bool = False) -> pd.DataFrame:
    """Read a CSV with detected delimiter and stripped column names.

    ``io_path`` reads through :func:`windows_io_path` for long derived paths.
    """
    import pandas as pd

    path = windows_io_path(path) if io_path else Path(path)
    return pd.read_csv(path, sep=detect_delimiter(path), low_memory=False).rename(columns=str.strip)


def write_json(path: str | os.PathLike[str], payload: Mapping[str, Any], *, io_path: bool = False) -> None:
    """Write indented UTF-8 JSON; non-JSON values such as paths become strings."""
    path = windows_io_path(path) if io_path else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def write_csv(path: str | os.PathLike[str], frame: pd.DataFrame) -> None:
    """Write a semicolon CSV without index, through :func:`windows_io_path`."""
    path = windows_io_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, sep=";")


def join_unique(values: Iterable[object]) -> str:
    """Join the distinct non-empty values for one CSV cell, e.g. ``a|b``."""
    import pandas as pd

    unique = sorted({str(value) for value in values if pd.notna(value) and str(value)})
    return "|".join(unique)
