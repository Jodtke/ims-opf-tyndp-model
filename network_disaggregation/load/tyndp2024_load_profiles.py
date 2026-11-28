"""Read hourly TYNDP 2024 load profiles.

TYNDP 2024 exports one load file per market node. Callers sum the returned
profiles to model countries; the market node is only returned to detect
duplicate sources.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from timeseries.export_tyndp2024_timeseries import frame_to_cube, repair_negative_country_load
from tyndp_common.countries import normalize_model_country
from tyndp_common.sources import normalize_market_node, unspecified_corsica_scenario, validate_corsica_target_year

LOG = logging.getLogger(__name__)


def hourly_load_profile(
    path: Path,
    *,
    target_year: int,
    weather_years: list[int],
    scenario: str,
    recover_export_metadata: bool = False,
) -> tuple[str, str, np.ndarray, dict[str, Any] | None] | None:
    """Return ``(country, market_node, profile, correction)`` for one TYNDP load export.

    ``profile`` has one row of hourly values per weather year. ``None`` is
    returned if the file holds no rows for the requested scenario and year.
    """
    frame = pd.read_csv(path, sep=";", low_memory=False)
    required = {"country", "zone", "scenario", "target_year", "Date", "Hour", "Year", "Demand"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"{path} is missing columns: {sorted(missing)}")
    scenario_key = frame["scenario"].astype(str).str.replace(" ", "", regex=False).str.casefold()
    recovery = {}
    if recover_export_metadata:
        if not path.name.endswith(f"_{target_year}.csv"):
            raise ValueError(f"Cannot recover target year from non-canonical export filename: {path}")
        for column, value in (("target_year", target_year), ("scenario", scenario)):
            missing_value = frame[column].isna() | frame[column].astype(str).str.strip().eq("")
            if missing_value.any():
                recovery[column] = {"rows": int(missing_value.sum()), "value": value}
                if column == "scenario":
                    frame[column] = frame[column].astype("object")
                frame.loc[missing_value, column] = value
        if recovery:
            LOG.warning(
                "%s: recovering missing source metadata from target-year export and configured scenario: %s",
                path,
                recovery,
            )
        scenario_key = frame["scenario"].astype(str).str.replace(" ", "", regex=False).str.casefold()
    # Only missing years may be recovered from the explicit, per-year export name.
    if path.name == f"tyndp2024_load_FR15_{target_year}.csv":
        missing_year = frame.target_year.isna() & frame.zone.map(normalize_market_node).eq("FR15")
        if missing_year.any():
            LOG.warning("%s: filling missing FR15 target_year from the explicit export filename", path)
            frame.loc[missing_year, "target_year"] = target_year
    validate_corsica_target_year(frame, target_year, "target_year", path)
    frame = frame.loc[
        scenario_key.eq(scenario.replace(" ", "").casefold()) | unspecified_corsica_scenario(frame)
    ].copy()
    frame = frame.loc[pd.to_numeric(frame["target_year"], errors="coerce").eq(target_year)].copy()
    if frame.empty:
        return None

    if frame[["country", "zone"]].drop_duplicates().shape[0] != 1:
        raise ValueError(f"Expected exactly one source market node in {path}")

    country = normalize_model_country(frame["country"].iloc[0])
    market_node = normalize_market_node(frame["zone"].iloc[0])
    profile = frame_to_cube(
        frame,
        years=weather_years,
        year_column="Year",
        date_column="Date",
        hour_column="Hour",
        value_column="Demand",
        hour_base=0,
        missing_full_year_policy="hourly_mean",
        profile_label=path.name,
    )
    correction = repair_negative_country_load(profile, weather_years)
    if recovery:
        correction = {**(correction or {}), "source_metadata_recovery": recovery}
    return country, market_node, profile, correction
