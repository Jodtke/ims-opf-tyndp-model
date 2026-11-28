"""National hourly TYNDP load and PECD renewable generation per model country.

Both are aggregated from market-node files while reading, so all 35 weather
years fit in memory. Hours use the existing calendar without 29 February.
Raw PECD RES has a different leap-year convention: its March--December labels
are normalized once at ingestion, with missing December 31 repeated from
December 30. Load and downstream Atlite profiles are not shifted.

These are source calendar years. chronology.py later assembles seasonal
planning periods from adjacent files. Renewable generation is already in MW
after multiplication by target-year NT capacity; callers must not scale it a
second time when forming residual load or annual calibration targets.
For Italian PV in 2030/2040 the shared, explicitly prepared Atlite chronology
replaces PECD's hourly shape while preserving its national annual energy.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from planning.common import HOURS_PER_YEAR, model_country, read_table
from tyndp_common.sources import italian_pv_path, normalize_market_node, normalize_pecd_calendar, read_italian_pv

LOG = logging.getLogger(__name__)

MONTH_OFFSETS = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])
# PECD column per capacity type of the TYNDP capacity tables.
PECD_COLUMNS = {
    "pv": "solar_utility",
    "pv_rooftop": "solar_rooftop",
    "onwind": "wind_onshore",
    "offwind": "wind_offshore",
}
SOLAR_CAPACITY_TYPES = {"solar_pv": "pv", "solar_rooftop": "pv_rooftop"}
WIND_CAPACITY_TYPES = {"onshore": "onwind", "offshore": "offwind"}


def hour_position(dates: pd.Series, hours: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Hour-of-year position and a mask that drops 29 February."""
    parts = dates.astype(str).str.strip().str.strip(".").str.split(".", expand=True)
    day = parts[0].astype(int).to_numpy()
    month = parts[1].astype(int).to_numpy()
    keep = ~((month == 2) & (day == 29))
    hour = pd.to_numeric(hours, errors="coerce").to_numpy(int)
    hour = hour - hour.min()
    position = (MONTH_OFFSETS[month - 1] + day - 1) * 24 + hour
    return position, keep


def zone_capacities(solar_csv, wind_csv, year: int) -> pd.DataFrame:
    """MW per market node and planning technology (incl. rooftop PV)."""
    solar = read_table(solar_csv)
    solar = solar[pd.to_numeric(solar.get("year"), errors="coerce").eq(year) | solar.get("year").isna()]
    solar = solar[solar["solar_type"].astype(str).str.strip().isin(SOLAR_CAPACITY_TYPES)].copy()
    factor = solar["unit"].astype(str).str.upper().map({"GW": 1000.0, "MW": 1.0}).fillna(1000.0)
    solar["capacity_mw"] = pd.to_numeric(solar["capacity"], errors="coerce").fillna(0.0) * factor
    solar["technology"] = solar["solar_type"].astype(str).str.strip().map(SOLAR_CAPACITY_TYPES)
    wind = read_table(wind_csv)
    wind = wind[pd.to_numeric(wind.get("year"), errors="coerce").eq(year) | wind.get("year").isna()]
    wind = wind[wind["wind_type"].astype(str).str.strip().str.lower().isin(WIND_CAPACITY_TYPES)].copy()
    wind["capacity_mw"] = pd.to_numeric(wind["installed_capacity_GW"], errors="coerce").fillna(0.0) * 1000.0
    wind["technology"] = wind["wind_type"].astype(str).str.strip().str.lower().map(WIND_CAPACITY_TYPES)
    frame = pd.concat([solar, wind], ignore_index=True)
    frame["zone"] = frame["market_node"].map(normalize_market_node)
    frame = frame.groupby(["country", "zone", "technology"], as_index=False)["capacity_mw"].sum()
    return frame[frame["capacity_mw"] > 0.0].reset_index(drop=True)


def national_load(load_dir: Path, year: int, cluster_map, weather_years: list[int]) -> dict[int, pd.DataFrame]:
    """Hourly load (MW) per weather year: 8760 rows x model countries."""
    out: dict[int, dict[str, np.ndarray]] = {wy: {} for wy in weather_years}
    for path in sorted(Path(load_dir).glob(f"tyndp2024_load_*_{year}*.csv")):
        frame = read_table(path, usecols=lambda c: c in {"country", "zone", "Date", "Hour", "Year", "Demand"})
        if frame.empty:
            continue
        country = model_country(frame["country"].iloc[0], frame["zone"].iloc[0], cluster_map)
        frame = frame[pd.to_numeric(frame["Year"], errors="coerce").isin(weather_years)]
        _accumulate(out, frame, "Year", "Demand", country, source=path.name)
    return {wy: pd.DataFrame(columns).fillna(0.0) for wy, columns in out.items()}


def national_res_generation(
    pecd_dir: Path, capacities: pd.DataFrame, cluster_map, weather_years: list[int],
    *, apply_italian_pv: bool = True,
) -> dict[str, dict[int, pd.DataFrame]]:
    """Hourly PECD generation (MW) per technology and weather year, per model country.

    PV types without an own profile (``solar_utility`` or ``solar_rooftop`` all
    zero) use the generic ``solar`` column, as the time-series export does.
    Capacity of zones without any profile for a technology gets the mean
    profile of the other zones of its model country; a country without any
    profile has no PECD generation for that technology.
    The canonical Italian correction is applied after raw aggregation, without
    shifting its already physical calendar or multiplying capacity a second time.
    """
    capacities = capacities.copy()
    capacities["model_country"] = [
        model_country(country, zone, cluster_map) for country, zone in zip(capacities["country"], capacities["zone"])
    ]
    by_zone = {zone: group for zone, group in capacities.groupby("zone")}
    out: dict[str, dict[int, dict[str, np.ndarray]]] = {tech: {wy: {} for wy in weather_years} for tech in PECD_COLUMNS}
    covered: dict[tuple[str, int, str], float] = {}
    for path in sorted(Path(pecd_dir).glob("tyndp2024_res_*.csv")):
        frame = read_table(path)
        if frame.empty:
            continue
        zone = normalize_market_node(frame["zone"].iloc[0])
        group = by_zone.get(zone)
        if group is None:
            continue
        years = pd.to_numeric(frame["climate_year"], errors="coerce")
        for wy in weather_years:
            year_frame = frame[years.eq(wy)]
            if year_frame.empty:
                continue
            for row in group.itertuples(index=False):
                profile = _profile(year_frame, row.technology)
                if profile is None:
                    continue
                scaled = year_frame.assign(_value=profile * row.capacity_mw)
                _accumulate(out[row.technology], scaled, "climate_year", "_value", row.model_country,
                            source=path.name, raw_pecd_res=True)
                key = (row.technology, int(wy), row.model_country)
                covered[key] = covered.get(key, 0.0) + float(row.capacity_mw)
    totals = capacities.groupby(["technology", "model_country"])["capacity_mw"].sum()
    result: dict[str, dict[int, pd.DataFrame]] = {}
    for tech, per_year in out.items():
        result[tech] = {}
        for wy, columns in per_year.items():
            scaled = {
                country: series * float(totals.get((tech, country), 0.0)) / covered[(tech, int(wy), country)]
                for country, series in columns.items()
                if covered.get((tech, int(wy), country), 0.0) > 0.0
            }
            result[tech][wy] = pd.DataFrame(scaled).fillna(0.0)
    italian = capacities.loc[capacities.country.eq("IT") & capacities.technology.isin(("pv", "pv_rooftop"))]
    if apply_italian_pv and not italian.empty:
        directory = Path(pecd_dir)
        if directory.name in ("2030", "2040"):
            corrected = read_italian_pv(italian_pv_path(directory.parents[3], int(directory.name)), weather_years)
            model_countries = italian.model_country.unique()
            if len(model_countries) != 1:
                raise ValueError("Italian PV chronology requires one national model-country mapping")
            country = model_countries[0]
            if capacities.loc[capacities.model_country.eq(country), "country"].ne("IT").any():
                raise ValueError("Italian PV cannot replace an aggregate containing other source countries")
            for tech, values in corrected.items():
                for index, wy in enumerate(weather_years):
                    result[tech][wy][country] = values[index]
    return result


def _profile(frame: pd.DataFrame, technology: str) -> np.ndarray | None:
    for column in (PECD_COLUMNS[technology], "solar" if technology in {"pv", "pv_rooftop"} else None):
        if column and column in frame:
            values = pd.to_numeric(frame[column], errors="coerce").fillna(0.0).to_numpy(float)
            if values.sum() > 0.0:
                return values
    return None


def national_capacity(capacities: pd.DataFrame, cluster_map) -> pd.DataFrame:
    """NT capacity per model country and technology."""
    frame = capacities.copy()
    frame["model_country"] = [
        model_country(country, zone, cluster_map) for country, zone in zip(frame["country"], frame["zone"])
    ]
    return frame.groupby(["model_country", "technology"], as_index=False)["capacity_mw"].sum()


def _accumulate(
    target: dict, frame: pd.DataFrame, year_column: str, value_column: str, country: str, *,
    source: str = "", raw_pecd_res: bool = False,
) -> None:
    """Add one source file's hourly series to its model country.

    Different files of one country (market nodes) are added; one file holds one
    series, so a repeated hour inside a file means several series share a label
    and is rejected instead of being summed.
    """
    if frame.empty:
        return
    position, keep = hour_position(frame["Date"], frame["Hour"])
    years = pd.to_numeric(frame[year_column], errors="coerce").to_numpy(int)
    values = pd.to_numeric(frame[value_column], errors="coerce").fillna(0.0).to_numpy(float)
    for wy in np.unique(years[keep]):
        mask = keep & (years == wy)
        series = np.zeros(HOURS_PER_YEAR)
        valid = mask & (position < HOURS_PER_YEAR)
        hours, counts = np.unique(position[valid], return_counts=True)
        if bool((counts > 1).any()):
            raise ValueError(
                f"{source or 'source file'} repeats {int((counts > 1).sum())} hours of weather year {int(wy)} "
                f"(e.g. hour-of-year {hours[counts > 1][:5].tolist()}): several series share one label. "
                "Repair the export (load/repair_tyndp2024_load_exports.py for TYNDP load files)."
            )
        series[position[valid]] = values[valid]
        if raw_pecd_res:
            if len(hours) != HOURS_PER_YEAR or not np.array_equal(hours, np.arange(HOURS_PER_YEAR)):
                raise ValueError(f"{source or 'PECD source'} has an incomplete RES weather year {int(wy)}")
            # Only this raw-RES call path normalizes PECD. National generation,
            # calibration and Otero consume the resulting calendar unchanged.
            series = normalize_pecd_calendar(series, int(wy))
        store = target.setdefault(int(wy), {})
        store[country] = store.get(country, 0.0) + series
