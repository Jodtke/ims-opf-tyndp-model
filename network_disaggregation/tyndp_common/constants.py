"""Years, scenario and region identifiers shared by the TYNDP 2024 workflows."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

# Scenario years published by TYNDP 2024; source tables are validated against them.
TYNDP_TARGET_YEARS = (2030, 2040, 2050)
# Target years of the downstream models (FCUC and future Maintenance Model cases).
MODEL_TARGET_YEARS = (2030, 2040)
# Reduced-grid years; 2025 is the actual-2025 Maintenance Model grid.
GRID_YEARS = (2025, 2030, 2040)
WEATHER_YEAR_START = 1982
WEATHER_YEAR_END = 2016
WEATHER_YEARS = tuple(range(WEATHER_YEAR_START, WEATHER_YEAR_END + 1))

TYNDP_SCENARIO = "NationalTrends"

# Synthetic model regions of the reduced grids. They are identifiers, not ISO
# codes, and keep their separators so that they still match the grid.
SYNTHETIC_REGION_CODES = ("IE_NOIE", "NORDICS", "A2", "A4")

# Smallest generic TYNDP thermal unit: groups of at least this capacity whose
# reported units are smaller are merged into fewer units of at least this size.
MIN_UNIT_MW_TYNDP = 100.0


def scenario_key(value: Any) -> str:
    """Return a case- and whitespace-insensitive scenario label."""
    return re.sub(r"\s+", "", str(value)).casefold()


def scenario_mask(series: pd.Series, scenario: Any) -> pd.Series:
    """Mark rows of ``series`` that name ``scenario`` (``National Trends`` == ``NationalTrends``)."""
    return series.astype(str).str.replace(r"\s+", "", regex=True).str.casefold().eq(scenario_key(scenario))
