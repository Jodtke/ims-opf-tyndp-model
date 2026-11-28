"""Target-year validation and inference for TYNDP 2024 inputs and network cases."""

from __future__ import annotations

import os
import re
from typing import Any

from .constants import TYNDP_TARGET_YEARS

TYNDP_YEAR_PATTERN = re.compile(r"(?<!\d)(?:" + "|".join(str(year) for year in TYNDP_TARGET_YEARS) + r")(?!\d)")
NETWORK_YEAR_PATTERN = re.compile(r"target_year_(\d{4})")


def validate_tyndp_target_year(year: Any, *, label: str = "target year") -> int:
    """Return ``year`` as int if TYNDP 2024 publishes it."""
    value = int(year)
    if value not in TYNDP_TARGET_YEARS:
        raise ValueError(
            f"Unsupported TYNDP {label} {value}. Expected one of: "
            + ", ".join(str(item) for item in TYNDP_TARGET_YEARS)
        )
    return value


def years_in_path(path: str | os.PathLike[str]) -> set[int]:
    """Return the TYNDP target years named anywhere in ``path``."""
    return {int(match.group(0)) for match in TYNDP_YEAR_PATTERN.finditer(str(path))}


def validate_path_target_year(
    path: str | os.PathLike[str],
    target_year: Any,
    *,
    context: str = "Input",
    allow_unlabelled: bool = False,
    hint: str = "",
) -> None:
    """Check that a table without year column belongs to ``target_year`` by its path.

    ``allow_unlabelled`` accepts paths that name no TYNDP year at all.
    """
    year = validate_tyndp_target_year(target_year)
    path_years = years_in_path(path)
    if not path_years:
        if allow_unlabelled:
            return
        raise ValueError(
            f"{context} has no target-year column and its path does not contain one of "
            f"{list(TYNDP_TARGET_YEARS)}: {path}{hint}"
        )
    if path_years != {year}:
        raise ValueError(
            f"{context} path points to TYNDP year(s) {sorted(path_years)}, but target_year is {year}: {path}"
        )


def infer_target_year(
    network_dir: str | os.PathLike[str] | None,
    explicit: Any = None,
    *,
    required: bool = False,
) -> int | None:
    """Return ``explicit`` or the year of a ``target_year_<year>`` network path.

    Without a result, ``required`` raises instead of returning ``None``.
    """
    if explicit is not None:
        return int(explicit)
    match = NETWORK_YEAR_PATTERN.search(str(network_dir)) if network_dir is not None else None
    if match:
        return int(match.group(1))
    if required:
        raise ValueError(f"target_year is required or must be inferable from network_dir={network_dir}.")
    return None
