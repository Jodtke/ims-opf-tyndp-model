"""Build direct OPF maintenance inputs from actual 2025 plant/load data.

The existing OPF preprocessing can already consume "direct" bus-level inputs:
thermal_units.csv, disaggregated load, bus-level RES generation, hydro weekly
constraints, and other-resource capacity/availability files.  This script
creates those files from the consolidated JRC/PPM plant list plus ENTSO-E raw
load, aggregated generation by production type, and aggregated installed
capacity data.

The script is intentionally conservative: it writes diagnostics for every
fallback, keeps the existing reduced-network topology, and avoids changing the
solver data contract.

Inputs written by ``network_disaggregation/grid/run_requested_pipeline.py``
for the 2025 grid (2030 TYNDP only as spatial proxy) are required:

* ``load/target_year_2025/<case>/disaggregated_load_country_bus_shares_load_pop40_gdp60.csv``,
* ``renewables/target_year_2025/<case>/res_wdpa/`` with
  ``res_bus_cap_preprocessed/{res_capacity_cells.nc,res_bus_lookup.csv,
  res_capacity_country_summary.csv}`` and
  ``disaggregated/disaggregated_res_country_bus.csv``.

Weekly hydro and other-resource availability profiles come from the TYNDP
maintenance case of ``--profile-source-year`` (default 2030, same case name).
Prepared historical profiles can instead be supplied in a separate,
immutable ``--profile-source-root`` for the target year.

``--prepare-spatial-basis`` instead builds load shares, technical potentials
and week/UTC-hour RES climatology from the observed-2025 inputs. It requires a fresh RES case directory and reads no future
RES capacity targets; the country-labelled paper grids use it directly.
"""

# Source roles and dataset links are listed in docs/methods.md. The ENTSO-E
# inputs are Installed Generation Capacity [14.1.A], Actual Generation by Type
# [16.1.B&C], and Actual Total Load [6.1.A]. The local merged JRC/PPM inventory
# and storage inventory are inputs; their merging algorithms are not run here.

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from data_roots import ENTSOE_RAW_ROOT, MAINTENANCE_INPUT_ROOT, PROJECT_ROOT
from load_blocks import (
    DEFAULT_LOAD_BLOCK_SHARES,
    LOAD_BLOCK_DIRNAME,
    block_of_each_hour,
    nominal_block_hours,
    normalize_block_shares,
    select_block_hours,
)
from matrix_common import load_block_manifest_path, thermal_units_file_stem
from network_reduction import (
    DEFAULT_NETWORK_REDUCTION_VARIANT,
    model_names_for_variant,
)
from thermal_cost_classes import (
    CLASS_RANKINGS,
    DEFAULT_ERAA_CLASS_TABLE,
    DEFAULT_TYNDP_CLASS_CAPACITY,
    DEFAULT_TYNDP_FUEL_PRICES,
    ThermalCostClassInputs,
    add_class_costs,
    assign_cost_classes,
    capacity_weighted_mean_year,
    load_thermal_cost_class_inputs,
)

DEFAULT_INPUT_ROOT = MAINTENANCE_INPUT_ROOT
DEFAULT_PLANTS_CSV = DEFAULT_INPUT_ROOT / "plants_jrc_ppm.csv"
DEFAULT_LOAD_ROOT = ENTSOE_RAW_ROOT / "ActualTotalLoad_6.1.A_r3"
DEFAULT_AGGREGATED_GENERATION_ROOT = ENTSOE_RAW_ROOT / "AggregatedGenerationPerType_16.1.B_C_r3"
DEFAULT_INSTALLED_CAPACITY_AGGREGATED = (
    ENTSOE_RAW_ROOT
    / "InstalledGenerationCapacityAggregated_14.1.A_r3"
    / "InstalledGenerationCapacityAggregated_14.1.A_r3.csv"
)
DEFAULT_BESS_STORAGE_CSV = PROJECT_ROOT / "bess" / "jrc_storage_inventory_062026.csv"
DEFAULT_MODEL_NAMES = tuple(model_names_for_variant(DEFAULT_NETWORK_REDUCTION_VARIANT).values())
DEFAULT_PROFILE_SOURCE_YEAR = 2030
DEFAULT_SCENARIO = "NationalTrends"
LOAD_SHARES_FILENAME = "disaggregated_load_country_bus_shares_load_pop40_gdp60.csv"
# Output folder of this script below renewables/target_year_<year>/<case>.
ACTUAL_RES_DIRNAME = "jrc_entsoe_actual_2025"


def _windows_io_path(path: Path) -> Path:
    """Support long local and UNC output paths on Windows."""
    if os.name != "nt":
        return path
    absolute = os.path.abspath(path)
    if absolute.startswith("\\\\?\\"):
        return Path(absolute)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


COUNTRY_AGGREGATION = {
    "DE": "A2",
    "LU": "A2",
    "RS": "A4",
    "XK": "A4",
}

ENTSOE_AREA_CANDIDATES: dict[str, list[list[str]]] = {
    "A2": [["DE_LU"], ["DE", "LU"]],
    "A4": [["RS", "XK"]],
    "GB": [["UK"], ["GB"]],
    "NI": [["NIE"], ["IE_SEM"]],
    "DK": [["DK"], ["DK1", "DK2"]],
    "NO": [["NO"], ["NO1", "NO2", "NO3", "NO4", "NO5"]],
    "SE": [["SE"], ["SE1", "SE2", "SE3", "SE4"]],
}
# ENTSO-E reported mainland GB until 14 June 2021 (last value 09:00 UTC). Later
# values under GB (from 21 October 2021) or UK (from 2024) describe Northern
# Ireland only and equal NIE, which belongs to the model country NI; they are
# dropped for every GB code, for load and generation alike.
ENTSOE_UK_MAINLAND_END = pd.Timestamp("2021-06-14 10:00", tz="UTC")
ENTSOE_AREA_VALID_BEFORE: dict[str, pd.Timestamp] = {"GB": ENTSOE_UK_MAINLAND_END, "UK": ENTSOE_UK_MAINLAND_END}
# Load of model country GB is mainland GB only (code GB); NI is its own model
# country. After the end above it is the hour-of-year mean of the complete
# mainland years among the weather years (2016-2020 for 2016-2025).
ENTSOE_LOAD_AREA_CANDIDATES: dict[str, list[list[str]]] = {**ENTSOE_AREA_CANDIDATES, "GB": [["GB"]]}
COMPLETE_YEAR_MIN_COVERAGE = 0.99
# Reduced grids keep the DC converter terminals (e.g. SACOI) as buses; they never
# host plants, storage or RES potential.
DC_FLAG_VALUES = frozenset({"t", "true", "1", "yes", "y"})

THERMAL_FUEL_CODES = {"B02", "B03", "B04", "B05", "B06", "B07", "B08", "B14"}
OTHER_RES_FUEL_CODES = {"B01", "B09", "B13", "B17"}
RES_TECH_BY_FUEL = {"B16": "pv", "B19": "onwind", "B18": "offwind"}
# ENTSO-E reports utility-scale PV, rooftop PV and CSP as one "Solar" type;
# the RES technologies follow network_disaggregation.
RES_TECHS_BY_PRODUCTION_TYPE = {
    "Solar": ("pv", "pv_rooftop", "csp"),
    "Wind Onshore": ("onwind",),
    "Wind Offshore": ("offwind",),
}
RES_ZERO_CAPACITY_OVERRIDES = {
    ("SE", "Wind Offshore"),
}
# ENTSO-E hydro production types and the plant type of the hydro input files.
HYDRO_PLANT_TYPE_BY_PRODUCTION_TYPE = {
    "Hydro Water Reservoir": "wr",
    "Hydro Run-of-river and poundage": "ror",
    "Hydro Pumped Storage": "phs",
}
HYDRO_CONSTRAINTS_FILE_NAME = "disaggregated_hydro_bus_constraints_weekly.csv"
# Share of the hours of a load block that must be observed for its mean hydro output to count.
HYDRO_BLOCK_MIN_COVERAGE = 0.5
BESS_TECHNOLOGY_IDS = {11, 23, 24, 31, 32}
PUMPED_HYDRO_STORAGE_TECHNOLOGY_ID = 29
ISO_NUMERIC_COUNTRY = {
    8: "AL",
    40: "AT",
    56: "BE",
    70: "BA",
    100: "BG",
    191: "HR",
    196: "CY",
    203: "CZ",
    208: "DK",
    233: "EE",
    246: "FI",
    250: "FR",
    276: "DE",
    300: "GR",
    348: "HU",
    372: "IE",
    380: "IT",
    383: "XK",
    428: "LV",
    440: "LT",
    442: "LU",
    470: "MT",
    498: "MD",
    499: "ME",
    528: "NL",
    578: "NO",
    616: "PL",
    620: "PT",
    642: "RO",
    688: "RS",
    703: "SK",
    705: "SI",
    724: "ES",
    752: "SE",
    756: "CH",
    792: "TR",
    804: "UA",
    807: "MK",
    826: "GB",
}
MARGINAL_COST_EUR_MWH = {
    "B01": 70.0,
    "B02": 45.0,
    "B03": 80.0,
    "B04": 90.0,
    "B05": 75.0,
    "B06": 160.0,
    "B07": 65.0,
    "B08": 65.0,
    "B09": 20.0,
    "B14": 15.0,
    "B17": 35.0,
    "B20": 120.0,
}
# "flat" uses the table above for every unit; "eraa_age_classes" replaces it by
# the class-based cost of thermal_cost_classes.py where a fuel has ERAA classes.
THERMAL_COST_MODELS = ("flat", "eraa_age_classes")
ONLY_MODES = ("all", "thermal-units", "load-blocks")
LOAD_FILE_NAME = "disaggregated_load_country_bus_load_pop40_gdp60.csv"
THERMAL_CLASS_COLUMNS = ["year_commissioned", "eraa_class", "efficiency"]
FORCED_THERMAL_EXCLUSION_RULES = (
    {
        "country": "A2",
        "fuel_code": "B14",
        "tech_norm": "NUCLEAR",
        "reason": "de_lu_nuclear_phaseout_2025",
    },
)


@dataclass(frozen=True)
class WeekPeriod:
    """Time bounds of one source week used to aggregate historical observations."""
    year: int
    week: int
    start: pd.Timestamp
    end: pd.Timestamp


def _norm_country(value: Any) -> str:
    raw = str(value or "").strip().upper()
    if raw == "UK":
        return "GB"
    return raw


def _model_country(source_country: Any) -> str:
    country = _norm_country(source_country)
    return COUNTRY_AGGREGATION.get(country, country)


def _forced_thermal_exclusion_mask(
    df: pd.DataFrame,
    *,
    country_col: str = "country",
    fuel_col: str = "fuel_code",
    tech_col: str = "tech_norm",
) -> pd.Series:
    if df.empty:
        return pd.Series(False, index=df.index)
    country = df[country_col].map(_norm_country) if country_col in df.columns else pd.Series("", index=df.index)
    fuel = df[fuel_col].astype(str).str.strip().str.upper() if fuel_col in df.columns else pd.Series("", index=df.index)
    tech = df[tech_col].astype(str).str.strip().str.upper() if tech_col in df.columns else pd.Series("", index=df.index)
    mask = pd.Series(False, index=df.index)
    for rule in FORCED_THERMAL_EXCLUSION_RULES:
        rule_country = str(rule.get("country", "")).strip().upper()
        rule_fuel = str(rule.get("fuel_code", "")).strip().upper()
        rule_tech = str(rule.get("tech_norm", "")).strip().upper()
        mask |= country.eq(rule_country) & (fuel.eq(rule_fuel) | tech.eq(rule_tech))
    return mask


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(out):
        return float(default)
    return out


def _country_from_iso_numeric(value: Any) -> str:
    number = _safe_float(value, default=np.nan)
    if not math.isfinite(number):
        return ""
    return ISO_NUMERIC_COUNTRY.get(int(number), "")


def _strip_column_name(value: Any) -> str:
    return str(value).strip().lstrip("\ufeff")


def _read_csv_auto(path: Path, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(path, sep=None, engine="python", **kwargs).rename(columns=_strip_column_name)


def _week_periods(year: int, num_weeks: int = 52) -> list[WeekPeriod]:
    start_year = pd.Timestamp(year=int(year), month=1, day=1, tz="UTC")
    next_year = pd.Timestamp(year=int(year) + 1, month=1, day=1, tz="UTC")
    periods: list[WeekPeriod] = []
    for week in range(1, int(num_weeks) + 1):
        start = start_year + pd.Timedelta(days=7 * (week - 1))
        end = min(start + pd.Timedelta(days=7), next_year)
        if week == int(num_weeks):
            end = next_year
        periods.append(WeekPeriod(year=int(year), week=week, start=start, end=end))
    return periods


def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0088
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(0.0, 1.0 - a)))


def _fuel_code_from_text(fuel_type: Any, fuel_type_code: Any = None) -> str:
    code = str(fuel_type_code or "").strip().upper()
    if code and code != "NAN":
        return code
    text = str(fuel_type or "").strip().upper()
    if "LIGNITE" in text or "BROWN COAL" in text:
        return "B02"
    if "COAL-DERIVED" in text:
        return "B03"
    if "GAS" in text:
        return "B04"
    if "HARD COAL" in text or text == "COAL":
        return "B05"
    if "OIL SHALE" in text:
        return "B07"
    if "OIL" in text:
        return "B06"
    if "PEAT" in text:
        return "B08"
    if "NUCLEAR" in text:
        return "B14"
    if "BIOMASS" in text or "BIO" in text:
        return "B01"
    if "GEOTHERM" in text:
        return "B09"
    if "WASTE" in text:
        return "B17"
    if "SOLAR" in text:
        return "B16"
    if "OFFSHORE" in text:
        return "B18"
    if "WIND" in text:
        return "B19"
    if "MARINE" in text:
        return "B13"
    if "PUMP" in text:
        return "B10"
    if "RUN-OF-RIVER" in text or "RUN OF RIVER" in text:
        return "B11"
    if "RESERVOIR" in text or "HYDRO" in text:
        return "B12"
    return "B20"


def _thermal_tech(fuel_code: str, technology: Any) -> str:
    tech = str(technology or "").strip().upper()
    if str(fuel_code).upper() == "B14" or "NUCLEAR" in tech:
        return "NUCLEAR"
    if "CCGT" in tech or "COMBINED" in tech:
        return "CCGT"
    if "OCGT" in tech or "OPEN CYCLE" in tech:
        return "OCGT"
    if "STEAM" in tech or str(fuel_code).upper() in {"B02", "B03", "B05", "B06", "B07", "B08"}:
        return "STEAM"
    if str(fuel_code).upper() == "B04" and not tech:
        return "CCGT"
    return "OTHERS"


def _res_tech(fuel_code: str, technology: str) -> str:
    """Return the RES technology of a listed plant.

    The plant list contains plants, not rooftops, so solar plants are
    utility-scale PV unless they are concentrated solar power.
    """
    tech = technology.upper()
    if fuel_code == "B16" and ("CSP" in tech or "CONCENTRAT" in tech or "SOLAR THERMAL" in tech):
        return "csp"
    return RES_TECH_BY_FUEL[fuel_code]


def _categorize_row(row: Mapping[str, Any]) -> dict[str, Any]:
    fuel_code = _fuel_code_from_text(row.get("fuel_type"), row.get("fuel_type_code"))
    technology = str(row.get("technology") or "").strip()
    set_name = str(row.get("set") or "").strip()
    fuel_text = str(row.get("fuel_type") or "").strip()
    chp = "CHP" in set_name.upper() or "CHP" in technology.upper()

    if fuel_code in RES_TECH_BY_FUEL:
        res_tech = _res_tech(fuel_code, technology)
        return {
            "resource": "res",
            "fuel_code": fuel_code,
            "tech_norm": res_tech.upper(),
            "res_tech": res_tech,
            "hydro_plant_type": "",
            "hydro_technology": "",
            "chp": False,
        }

    hydro_text = f"{fuel_text} {technology} {set_name}".upper()
    if fuel_code in {"B10", "B11", "B12"} or "HYDRO" in hydro_text:
        if fuel_code == "B10" or "PUMP" in hydro_text:
            plant_type = "phs"
            hydro_technology = "closed_loop" if "CLOSED" in hydro_text else "open_loop"
        elif fuel_code == "B11" or "RUN-OF-RIVER" in hydro_text or "RUN OF RIVER" in hydro_text:
            plant_type = "ror"
            hydro_technology = "open_loop"
        else:
            plant_type = "wr"
            hydro_technology = "open_loop"
        return {
            "resource": "hydro",
            "fuel_code": fuel_code,
            "tech_norm": plant_type.upper(),
            "res_tech": "",
            "hydro_plant_type": plant_type,
            "hydro_technology": hydro_technology,
            "chp": False,
        }

    if fuel_code in THERMAL_FUEL_CODES:
        return {
            "resource": "thermal",
            "fuel_code": fuel_code,
            "tech_norm": _thermal_tech(fuel_code, technology),
            "res_tech": "",
            "hydro_plant_type": "",
            "hydro_technology": "",
            "chp": chp,
        }

    if fuel_code in OTHER_RES_FUEL_CODES:
        return {
            "resource": "other_res",
            "fuel_code": fuel_code,
            "tech_norm": "OTHERS",
            "res_tech": "",
            "hydro_plant_type": "",
            "hydro_technology": "",
            "chp": chp,
        }

    return {
        "resource": "other_nonres",
        "fuel_code": fuel_code if fuel_code else "B20",
        "tech_norm": _thermal_tech(fuel_code, technology),
        "res_tech": "",
        "hydro_plant_type": "",
        "hydro_technology": "",
        "chp": chp,
    }


def _categorize_frame(df: pd.DataFrame) -> pd.DataFrame:
    cats = pd.DataFrame([_categorize_row(row) for row in df.to_dict("records")], index=df.index)
    return pd.concat([df, cats], axis=1)


def _dc_mask(frame: pd.DataFrame, *, flag_column: str = "dc", id_column: str = "bus_id") -> pd.Series:
    """True for DC buses: a truthy DC flag or a ``cl_dc`` converter-node ID (as in network_disaggregation)."""
    flag = frame[flag_column] if flag_column in frame.columns else pd.Series(False, index=frame.index)
    is_dc = flag.astype(str).str.strip().str.lower().isin(DC_FLAG_VALUES)
    return is_dc | frame[id_column].astype(str).str.strip().str.lower().str.startswith("cl_dc")


def _grid_dc_bus_ids(input_root: Path, grid_year: int, model_name: str) -> set[str]:
    path = input_root / "grid" / f"target_year_{int(grid_year)}" / model_name / "buses.csv"
    if not path.exists():
        return set()
    buses = pd.read_csv(path, sep=";", low_memory=False).rename(columns=_strip_column_name)
    return set(buses.loc[_dc_mask(buses), "bus_id"].astype(str))


def _load_model_buses(input_root: Path, grid_year: int, model_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    grid_dir = input_root / "grid" / f"target_year_{int(grid_year)}" / model_name
    buses = pd.read_csv(grid_dir / "buses.csv", sep=";", low_memory=False)
    clusters = pd.read_csv(grid_dir / "buses_with_clusters.csv", sep=";", low_memory=False)
    buses = buses.rename(columns=_strip_column_name).copy()
    clusters = clusters.rename(columns=_strip_column_name).copy()
    # Plants, storage and RES go to AC buses only. A DC terminal at an AC bus's
    # location (Lucciana and the Corsican AC equivalent) would otherwise take
    # them, and the OPF importer drops assets on DC buses.
    dc_buses = _dc_mask(buses)
    if dc_buses.any():
        print(
            f"[actual-2025] Excluding {int(dc_buses.sum())} DC buses from asset allocation: "
            f"{sorted(buses.loc[dc_buses, 'bus_id'].astype(str))}",
            flush=True,
        )
    buses = buses.loc[~dc_buses].copy()
    clusters = clusters.loc[~_dc_mask(clusters, flag_column="dc_bool")].copy()
    buses["country"] = buses["country"].map(_norm_country)
    buses["country_model"] = buses["country"].map(_model_country)
    clusters["source_country"] = clusters["country"].map(_norm_country)
    clusters["cluster_id"] = clusters["cluster_id"].astype(str)
    # The model country follows the reduced bus: original buses in Northern
    # Ireland are listed as GB, but their bus belongs to the model country NI.
    bus_country = dict(zip(buses["bus_id"].astype(str), buses["country_model"]))
    clusters["country_model"] = clusters["cluster_id"].map(bus_country)
    clusters["lat"] = pd.to_numeric(clusters["lat"], errors="coerce")
    clusters["lon"] = pd.to_numeric(clusters["lon"], errors="coerce")
    buses["lat"] = pd.to_numeric(buses["lat"], errors="coerce")
    buses["lon"] = pd.to_numeric(buses["lon"], errors="coerce")
    # The cluster map can name DC targets that the reduced grid no longer exports.
    eligible = clusters["cluster_id"].isin(buses["bus_id"].astype(str))
    if not eligible.all():
        print(
            f"[actual-2025] Ignoring {int((~eligible).sum())} original bus mappings "
            f"whose targets are absent from the exported network: {model_name}",
            flush=True,
        )
    clusters = clusters.loc[eligible].copy()
    return buses, clusters


def _load_excluded_countries(input_root: Path, grid_year: int, model_name: str) -> set[str]:
    path = input_root / "grid" / f"target_year_{int(grid_year)}" / model_name / "excluded_countries.csv"
    if not path.exists():
        return set()
    df = _read_csv_auto(path)
    col = "source_country" if "source_country" in df.columns else df.columns[0]
    return {_norm_country(value) for value in df[col].dropna().tolist()}


def _load_clean_jrc(plants_csv: Path, *, target_year: int, model_countries: set[str], excluded_sources: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select eligible plant records for the target year and report their installed capacity by category."""
    df = pd.read_csv(plants_csv, sep=";", low_memory=False).rename(columns=_strip_column_name)
    df = df.copy()
    df["source_country"] = df["country"].map(_norm_country)
    df["country"] = df["source_country"].map(_model_country)
    df["unit_installed_capacity"] = pd.to_numeric(df["unit_installed_capacity"], errors="coerce").fillna(0.0)
    df["year_commissioned"] = pd.to_numeric(df["year_commissioned"], errors="coerce")
    df["year_decommissioned"] = pd.to_numeric(df["year_decommissioned"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    status = df["status"].astype(str).str.strip().str.upper()
    active = (
        df["unit_installed_capacity"].gt(0.0)
        & (df["year_commissioned"].isna() | df["year_commissioned"].le(int(target_year)))
        & (df["year_decommissioned"].isna() | df["year_decommissioned"].ge(int(target_year)))
        & ~((status.isin({"DECOMMISSIONED", "RETIRED", "CLOSED", "SHUTDOWN"})) & df["year_decommissioned"].isna())
        & ~status.isin({"CONSTRUCTION"})
    )
    in_model = df["country"].isin(model_countries) & ~df["source_country"].isin(excluded_sources)
    df["keep_active_2025"] = active
    df["keep_model_country"] = in_model
    clean = df[active & in_model].copy()
    clean = _categorize_frame(clean)
    clean = clean.loc[~_forced_thermal_exclusion_mask(clean)].copy()

    diagnostics = (
        df.assign(capacity_mw=df["unit_installed_capacity"])
        .groupby(["source_country", "country", "keep_active_2025", "keep_model_country"], dropna=False)["capacity_mw"]
        .agg(["count", "sum"])
        .reset_index()
        .rename(columns={"count": "rows", "sum": "capacity_mw"})
    )
    return clean, diagnostics


def _network_basis(input_root: Path, grid_year: int, model_name: str) -> pd.DataFrame:
    path = input_root / "grid" / f"target_year_{int(grid_year)}" / model_name / "plants.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, sep=";", low_memory=False).rename(columns=_strip_column_name)
    if df.empty:
        return pd.DataFrame()
    work = df.rename(
        columns={
            "Fueltype": "fuel_type",
            "Technology": "technology",
            "Set": "set",
            "Capacity": "capacity_mw",
        }
    ).copy()
    work["source_country"] = work.get("original_country", work.get("country", "")).map(_norm_country)
    work["country"] = work.get("country", "").map(_norm_country).map(_model_country)
    work["capacity_mw"] = pd.to_numeric(work["capacity_mw"], errors="coerce").fillna(0.0)
    work = _categorize_frame(work)
    return work[work["capacity_mw"].gt(0.0)].copy()


ALLOCATION_KEYS = [
    "country",
    "resource",
    "fuel_code",
    "tech_norm",
    "res_tech",
    "hydro_plant_type",
    "hydro_technology",
    "chp",
]


def _assign_coordinate_buses(plants: pd.DataFrame, clusters: pd.DataFrame) -> pd.DataFrame:
    """Map located assets to the nearest original bus of their source country.

    The asset takes the model country of that bus, so Northern Irish assets
    listed as GB count for NI.
    """
    out = plants.copy()
    out["bus_id"] = ""
    out["mapping_rule"] = "unmapped"
    out["distance_km"] = np.nan
    valid = out["lat"].notna() & out["lon"].notna()
    cluster_valid = clusters.dropna(subset=["lat", "lon", "cluster_id"]).copy()
    for source_country, idx in out[valid].groupby("source_country").groups.items():
        group_idx = list(idx)
        group = out.loc[group_idx]
        candidates = cluster_valid[cluster_valid["source_country"].eq(source_country)].copy()
        if candidates.empty:
            target = str(group["country"].iloc[0])
            candidates = cluster_valid[cluster_valid["country_model"].eq(target)].copy()
        if candidates.empty:
            continue
        cand_lat = candidates["lat"].to_numpy(dtype=float)
        cand_lon = candidates["lon"].to_numpy(dtype=float)
        cand_bus = candidates["cluster_id"].astype(str).to_numpy()
        cand_country = candidates["country_model"].astype(str).to_numpy()
        for row_idx, row in group.iterrows():
            distances = _haversine_km(
                np.array([float(row["lat"])]),
                np.array([float(row["lon"])]),
                cand_lat,
                cand_lon,
            )
            pos = int(np.nanargmin(distances))
            out.at[row_idx, "bus_id"] = str(cand_bus[pos])
            out.at[row_idx, "country"] = str(cand_country[pos])
            out.at[row_idx, "mapping_rule"] = "nearest_original_bus_same_country"
            out.at[row_idx, "distance_km"] = float(distances[pos])
    return out


def _load_load_shares(input_root: Path, grid_year: int, model_name: str, buses: pd.DataFrame) -> pd.DataFrame:
    """Return the producer's bus load shares of every model country on this grid."""
    path = input_root / "load" / f"target_year_{int(grid_year)}" / model_name / LOAD_SHARES_FILENAME
    if not path.exists():
        raise FileNotFoundError(
            f"Missing bus load shares {path}. They come from network_disaggregation "
            "(grid/run_requested_pipeline.py, maintenance load stage of this grid year)."
        )
    shares = _read_csv_auto(path)
    country_col = "country_model" if "country_model" in shares.columns else "country"
    bus_col = "bus" if "bus" in shares.columns else "bus_id"
    share_col = "load_share" if "load_share" in shares.columns else "share"
    out = shares[[country_col, bus_col, share_col]].rename(
        columns={country_col: "country", bus_col: "bus_id", share_col: "share"}
    )
    out["country"] = out["country"].map(_norm_country)
    out["bus_id"] = out["bus_id"].astype(str)
    out["share"] = pd.to_numeric(out["share"], errors="coerce").fillna(0.0)
    out = out[out["share"].gt(0.0)].copy()
    unknown_buses = sorted(set(out["bus_id"]) - set(buses["bus_id"].astype(str)))
    if unknown_buses:
        raise ValueError(f"{path} refers to buses absent from the {model_name} grid: {unknown_buses[:10]}")
    missing_countries = sorted(set(buses["country"].map(_norm_country)) - set(out["country"]))
    if missing_countries:
        raise ValueError(f"{path} has no bus load shares for model countries {missing_countries}")
    return out


def _allocate_missing_to_buses(
    *,
    missing: pd.DataFrame,
    known_alloc: pd.DataFrame,
    basis: pd.DataFrame,
    load_shares: pd.DataFrame,
    buses: pd.DataFrame,
    keep_commissioning_year: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if missing.empty:
        return pd.DataFrame(rows)

    # The units of a category are pooled before they are spread over buses, so
    # a bus share can only carry the mean year of its pool.
    pool_year: dict[tuple[Any, ...], float] = {}
    if keep_commissioning_year:
        for key, pool in missing.groupby(ALLOCATION_KEYS, dropna=False):
            pool_year[tuple(key)] = capacity_weighted_mean_year(
                pool["year_commissioned"], pool["unit_installed_capacity"]
            )

    exact_basis = (
        basis.groupby([*ALLOCATION_KEYS, "bus_id"], as_index=False)["capacity_mw"].sum()
        if not basis.empty
        else pd.DataFrame()
    )
    known_basis = (
        known_alloc.groupby([*ALLOCATION_KEYS, "bus_id"], as_index=False)["capacity_mw"].sum()
        if not known_alloc.empty
        else pd.DataFrame()
    )
    country_buses = {
        country: group["bus_id"].astype(str).tolist()
        for country, group in buses.groupby("country")
    }

    grouped_missing = missing.groupby(ALLOCATION_KEYS, dropna=False)["unit_installed_capacity"].sum().reset_index()
    for row in grouped_missing.to_dict("records"):
        cap = float(row["unit_installed_capacity"])
        if cap <= 0.0:
            continue
        country = str(row["country"])
        shares_source = "network_same_category"
        if exact_basis.empty:
            source = pd.DataFrame(columns=["country", "bus_id", "value"])
        else:
            filters = np.ones(len(exact_basis), dtype=bool)
            for key in ALLOCATION_KEYS:
                filters &= exact_basis[key].astype(str).eq(str(row[key])).to_numpy()
            source = exact_basis.loc[filters, ["country", "bus_id", "capacity_mw"]].rename(columns={"capacity_mw": "value"})
        if source.empty and not known_basis.empty:
            filters = np.ones(len(known_basis), dtype=bool)
            for key in ALLOCATION_KEYS:
                filters &= known_basis[key].astype(str).eq(str(row[key])).to_numpy()
            source = known_basis.loc[filters, ["country", "bus_id", "capacity_mw"]].rename(columns={"capacity_mw": "value"})
            shares_source = "mapped_same_category"
        if source.empty:
            source = load_shares[load_shares["country"].eq(country)][["country", "bus_id", "share"]].copy()
            source["value"] = source["share"]
            shares_source = "load_share"
        if source.empty:
            bus_ids = country_buses.get(country, [])
            if not bus_ids:
                continue
            source = pd.DataFrame({"country": country, "bus_id": bus_ids, "value": 1.0 / len(bus_ids)})
            shares_source = "uniform_country_buses"

        source = source.groupby(["country", "bus_id"], as_index=False)["value"].sum()
        total = float(source["value"].sum())
        if total <= 0.0:
            continue
        source["share"] = source["value"] / total
        for item in source.itertuples(index=False):
            alloc = dict(row)
            alloc.update(
                {
                    "source_country": "",
                    "source_id": f"missing_coord|{country}|{row['resource']}|{row['fuel_code']}|{row['tech_norm']}|{item.bus_id}",
                    "unit_installed_capacity": cap * float(item.share),
                    "bus_id": str(item.bus_id),
                    "mapping_rule": shares_source,
                    "distance_km": np.nan,
                }
            )
            if keep_commissioning_year:
                alloc["year_commissioned"] = pool_year.get(tuple(row[key] for key in ALLOCATION_KEYS), np.nan)
            rows.append(alloc)
    return pd.DataFrame(rows)


def build_plant_allocations(
    *,
    plants: pd.DataFrame,
    input_root: Path,
    grid_year: int,
    model_name: str,
    buses: pd.DataFrame,
    clusters: pd.DataFrame,
    load_shares: pd.DataFrame,
    keep_commissioning_year: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Allocate the plants to buses.

    ``keep_commissioning_year`` adds the column ``year_commissioned``, which the
    class-based thermal cost needs; without it the table is unchanged.
    """
    mapped = _assign_coordinate_buses(plants, clusters)
    mapped["capacity_mw"] = mapped["unit_installed_capacity"].astype(float)
    known = mapped[mapped["bus_id"].astype(str).ne("")].copy()
    missing = mapped[mapped["bus_id"].astype(str).eq("")].copy()
    basis = _network_basis(input_root, grid_year, model_name)
    if not basis.empty:
        basis["bus_id"] = basis["bus_id"].astype(str)
    missing_alloc = _allocate_missing_to_buses(
        missing=missing,
        known_alloc=known,
        basis=basis,
        load_shares=load_shares,
        buses=buses,
        keep_commissioning_year=keep_commissioning_year,
    )
    known_rows = known[
        [
            "source_id",
            "source_country",
            "country",
            "resource",
            "fuel_code",
            "tech_norm",
            "res_tech",
            "hydro_plant_type",
            "hydro_technology",
            "chp",
            "fuel_type",
            "technology",
            "set",
            "unit_installed_capacity",
            "storage_capacity_mwh",
            "duration_h",
            "pumping_mw",
            "avg_annual_generation_gwh",
            "bus_id",
            "mapping_rule",
            "distance_km",
        ]
    ].copy()
    if keep_commissioning_year:
        known_rows["year_commissioned"] = known["year_commissioned"]
    if not missing_alloc.empty:
        for col in known_rows.columns:
            if col not in missing_alloc.columns:
                missing_alloc[col] = np.nan if col in {"distance_km"} else ""
        allocations = pd.concat([known_rows, missing_alloc[known_rows.columns]], ignore_index=True)
    else:
        allocations = known_rows
    allocations["capacity_mw"] = pd.to_numeric(allocations["unit_installed_capacity"], errors="coerce").fillna(0.0)
    diag = (
        allocations.groupby(["country", "resource", "mapping_rule"], dropna=False)["capacity_mw"]
        .agg(["count", "sum"])
        .reset_index()
        .rename(columns={"count": "rows", "sum": "capacity_mw"})
    )
    return allocations, diag


def _aggregate_unit_rows(
    group: pd.DataFrame,
    *,
    min_unit_mw: float,
    id_prefix: str,
    counter_start: int,
    class_based_cost: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Return the unit rows of one group; units below ``min_unit_mw`` are merged into equal units.

    ``class_based_cost`` expects a group of one ERAA class with the columns of
    ``add_class_costs`` and adds ``THERMAL_CLASS_COLUMNS`` to every row.
    """
    work = group.copy()
    work["capacity_mw"] = pd.to_numeric(work["capacity_mw"], errors="coerce").fillna(0.0)
    work = work[work["capacity_mw"].gt(0.0)].copy()
    if work.empty:
        return [], counter_start
    min_unit = max(0.0, float(min_unit_mw))

    rows: list[dict[str, Any]] = []
    counter = counter_start

    def _base_row(
        source: pd.Series, *, unit_cap: float, stage: str, year_commissioned: float = np.nan
    ) -> dict[str, Any]:
        nonlocal counter
        counter += 1
        row = {
            "plant_id": (
                f"{id_prefix}|{source['country']}|{source['bus_id']}|"
                f"{source['fuel_code']}|{source['tech_norm']}|{counter:06d}"
            ),
            "country": source["country"],
            "bus_id": source["bus_id"],
            "fuel_code": source["fuel_code"],
            "tech_norm": source["tech_norm"],
            "raw_fuel_type": source.get("fuel_type", source["fuel_code"]),
            "raw_plant_type": source.get("technology", source["tech_norm"]),
            "installed_capacity_mw": float(unit_cap),
            "chp": bool(source.get("chp", False)),
            "fallback_stage": stage,
            "inertia_h": np.nan,
            "marginal_cost_eur_mwh": float(MARGINAL_COST_EUR_MWH.get(str(source["fuel_code"]), 120.0)),
        }
        if class_based_cost:
            eraa_class = str(source["eraa_class"])
            # Fuels without ERAA classes keep the flat cost set above.
            if eraa_class:
                row["marginal_cost_eur_mwh"] = float(source["class_marginal_cost_eur_mwh"])
            row["year_commissioned"] = float(year_commissioned)
            row["eraa_class"] = eraa_class
            row["efficiency"] = float(source["efficiency"])
        return row

    if min_unit > 0.0:
        direct = work[work["capacity_mw"].ge(min_unit)].copy()
        small = work[work["capacity_mw"].lt(min_unit)].copy()
    else:
        direct = work
        small = work.iloc[0:0].copy()

    sort_cols = [col for col in ["source_id", "capacity_mw"] if col in direct.columns]
    if sort_cols:
        direct = direct.sort_values(sort_cols)
    for _, item in direct.iterrows():
        rows.append(
            _base_row(
                item,
                unit_cap=float(item["capacity_mw"]),
                stage="jrc_actual_2025_direct_unit",
                year_commissioned=item.get("year_commissioned", np.nan),
            )
        )

    small_total = float(small["capacity_mw"].sum())
    if small_total > 0.0:
        n_units = 1 if min_unit <= 0.0 or small_total < min_unit else max(1, math.floor(small_total / min_unit))
        unit_cap = small_total / float(n_units)
        first = small.iloc[0]
        small_year = np.nan
        if class_based_cost:
            small_year = capacity_weighted_mean_year(small["year_commissioned"], small["capacity_mw"])
        for _ in range(n_units):
            rows.append(
                _base_row(
                    first,
                    unit_cap=unit_cap,
                    stage="jrc_actual_2025_small_unit_aggregation",
                    year_commissioned=small_year,
                )
            )
    return rows, counter


def write_thermal_units(
    allocations: pd.DataFrame,
    output_dir: Path,
    *,
    min_unit_mw: float,
    maintain_other_nonres: bool,
    cost_classes: ThermalCostClassInputs | None = None,
    class_share_countries: Iterable[str] | None = None,
    class_ranking: str = "europe",
    file_stem: str = "thermal_units",
) -> pd.DataFrame:
    """Write ``<file_stem>.csv`` and its summary.

    Without ``cost_classes`` every unit has the flat marginal cost of its fuel.
    With them, units of the ERAA plant families get the cost of their age class
    and the file gains ``THERMAL_CLASS_COLUMNS``; ``class_share_countries`` are
    the countries whose TYNDP class shares are used and ``class_ranking`` is the
    ranking of ``assign_cost_classes``.
    """
    class_based_cost = cost_classes is not None
    resources = {"thermal"}
    if maintain_other_nonres:
        resources.add("other_nonres")
    work = allocations[allocations["resource"].isin(resources)].copy()
    if not work.empty:
        work = work.loc[~_forced_thermal_exclusion_mask(work)].copy()
    if work.empty:
        units = pd.DataFrame(
            columns=[
                "plant_id",
                "country",
                "bus_id",
                "fuel_code",
                "tech_norm",
                "raw_fuel_type",
                "raw_plant_type",
                "installed_capacity_mw",
                "chp",
                "fallback_stage",
                "inertia_h",
                "marginal_cost_eur_mwh",
            ]
        )
        if class_based_cost:
            units = units.reindex(columns=[*units.columns, *THERMAL_CLASS_COLUMNS])
    else:
        rows: list[dict[str, Any]] = []
        counter = 0
        group_cols = ["country", "bus_id", "fuel_code", "tech_norm", "chp"]
        if cost_classes is not None:
            # The classes are assigned to the allocated units, before small
            # units are merged, and the class joins the grouping. A merged unit
            # is then of one class and has that class's exact cost; assigning
            # after the merge would rank blocks of mixed age by their mean year
            # and give units of different classes one cost.
            work = assign_cost_classes(
                work,
                class_capacity=cost_classes.class_capacity,
                share_countries=class_share_countries,
                tie_break_columns=("source_id", "bus_id"),
                ranking=class_ranking,
            )
            work = add_class_costs(
                work,
                class_table=cost_classes.class_table,
                fuel_prices=cost_classes.fuel_prices,
            )
            group_cols = [*group_cols, "eraa_class"]
        for _, group in work.groupby(group_cols, dropna=False, sort=True):
            new_rows, counter = _aggregate_unit_rows(
                group,
                min_unit_mw=min_unit_mw,
                id_prefix="jrc",
                counter_start=counter,
                class_based_cost=class_based_cost,
            )
            rows.extend(new_rows)
        units = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    units.to_csv(output_dir / f"{file_stem}.csv", sep=";", index=False)
    summary = (
        units.groupby(["country", "bus_id", "fuel_code", "tech_norm", "chp"], as_index=False)
        .agg(n_units=("plant_id", "count"), capacity_mw=("installed_capacity_mw", "sum"))
        if not units.empty
        else pd.DataFrame()
    )
    summary.to_csv(output_dir / f"{file_stem}_summary.csv", sep=";", index=False)
    return units


def write_country_bus_capacity(
    allocations: pd.DataFrame,
    output_dir: Path,
    *,
    target_year: int,
    scenario: str,
    resource: str,
) -> pd.DataFrame:
    """Export installed MW by resource, country and reduced-grid bus, including the schema for an empty fleet."""
    work = allocations[allocations["resource"].eq(resource)].copy()
    if work.empty:
        cap = pd.DataFrame(columns=["target_year", "scenario", "country", "bus_id", "capacity_mw", "technology"])
    else:
        cap = (
            work.groupby(["country", "bus_id"], as_index=False)["capacity_mw"]
            .sum()
            .sort_values(["country", "bus_id"])
            .reset_index(drop=True)
        )
        cap.insert(0, "scenario", str(scenario))
        cap.insert(0, "target_year", int(target_year))
        cap["technology"] = resource
    output_dir.mkdir(parents=True, exist_ok=True)
    cap.to_csv(output_dir / f"{resource}_capacity_country_bus.csv", sep=";", index=False)
    return cap


def write_static_availability(
    capacity: pd.DataFrame,
    output_dir: Path,
    *,
    target_year: int,
    weather_years: list[int],
    resource: str,
    num_weeks: int = 52,
) -> None:
    """Repeat installed MW across the requested weather years and weeks for an always-available resource."""
    rows: list[dict[str, Any]] = []
    for row in capacity.itertuples(index=False):
        cap = float(getattr(row, "capacity_mw", 0.0))
        for weather_year in weather_years:
            for week in range(1, int(num_weeks) + 1):
                rows.append(
                    {
                        "ref_year": int(target_year),
                        "weather_year": int(weather_year),
                        "country": str(row.country),
                        "bus_id": str(row.bus_id),
                        "week": int(week),
                        "available_capacity_mw": cap,
                        "capacity_mw": cap,
                    }
                )
    out = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_dir / f"{resource}_availability_country_bus_weekly.csv", sep=";", index=False)


def _source_availability_path(input_root: Path, profile_source_year: int, model_name: str, resource: str) -> Path:
    return (
        input_root
        / "powerplants"
        / f"target_year_{int(profile_source_year)}"
        / model_name
        / resource
        / f"{resource}_availability_country_bus_weekly.csv"
    )


def write_mean_source_availability(
    capacity: pd.DataFrame,
    output_dir: Path,
    *,
    input_root: Path,
    profile_source_year: int,
    model_name: str,
    target_year: int,
    weather_years: list[int],
    resource: str,
    num_weeks: int = 52,
) -> None:
    """Write weather-independent weekly availability from source TYNDP profiles.

    The source case lies on another grid year, so every bus gets the weekly
    mean availability factor of its country.
    """
    source_path = _source_availability_path(input_root, profile_source_year, model_name, resource)
    if capacity.empty:
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            columns=["ref_year", "weather_year", "country", "bus_id", "week", "available_capacity_mw", "capacity_mw"]
        ).to_csv(output_dir / f"{resource}_availability_country_bus_weekly.csv", sep=";", index=False)
        return
    if not source_path.exists():
        write_static_availability(
            capacity,
            output_dir,
            target_year=target_year,
            weather_years=weather_years,
            resource=resource,
            num_weeks=num_weeks,
        )
        return

    usecols = None
    sample = pd.read_csv(source_path, sep=None, engine="python", nrows=0)
    bus_col = "bus_id" if "bus_id" in sample.columns else "bus"
    avail_col = "available_capacity_mw" if "available_capacity_mw" in sample.columns else None
    cap_col = "bus_capacity_mw" if "bus_capacity_mw" in sample.columns else "capacity_mw"
    required = {"country", bus_col, "week", avail_col, cap_col}
    if avail_col is None or any(col not in sample.columns for col in required if col is not None):
        write_static_availability(
            capacity,
            output_dir,
            target_year=target_year,
            weather_years=weather_years,
            resource=resource,
            num_weeks=num_weeks,
        )
        return
    usecols = [col for col in ["country", bus_col, "week", avail_col, cap_col] if col in sample.columns]
    partials: list[pd.DataFrame] = []
    for chunk in pd.read_csv(source_path, sep=None, engine="python", usecols=usecols, chunksize=500_000):
        chunk = chunk.rename(columns={bus_col: "bus_id", avail_col: "available_capacity_mw", cap_col: "capacity_mw"})
        chunk["country"] = chunk["country"].map(_norm_country)
        chunk["bus_id"] = chunk["bus_id"].astype(str)
        chunk["week"] = pd.to_numeric(chunk["week"], errors="coerce")
        chunk["available_capacity_mw"] = pd.to_numeric(chunk["available_capacity_mw"], errors="coerce").fillna(0.0)
        chunk["capacity_mw"] = pd.to_numeric(chunk["capacity_mw"], errors="coerce").fillna(0.0)
        chunk = chunk.dropna(subset=["week"]).copy()
        if chunk.empty:
            continue
        partials.append(
            chunk.groupby(["country", "bus_id", "week"], as_index=False)[["available_capacity_mw", "capacity_mw"]].sum()
        )
    if not partials:
        write_static_availability(
            capacity,
            output_dir,
            target_year=target_year,
            weather_years=weather_years,
            resource=resource,
            num_weeks=num_weeks,
        )
        return
    factors = pd.concat(partials, ignore_index=True)
    factors = factors.groupby(["country", "bus_id", "week"], as_index=False)[["available_capacity_mw", "capacity_mw"]].sum()
    factors["availability_factor"] = np.divide(
        factors["available_capacity_mw"],
        factors["capacity_mw"],
        out=np.ones(len(factors), dtype=float),
        where=factors["capacity_mw"].to_numpy(dtype=float) > 0.0,
    )
    factors["availability_factor"] = factors["availability_factor"].clip(lower=0.0, upper=1.0)
    country_week = (
        factors.groupby(["country", "week"], as_index=False)["availability_factor"].mean()
        if not factors.empty
        else pd.DataFrame()
    )
    country_week_lookup = {
        (str(row.country), int(row.week)): float(row.availability_factor)
        for row in country_week.itertuples(index=False)
    }

    rows: list[dict[str, Any]] = []
    for cap in capacity.itertuples(index=False):
        cap_mw = float(getattr(cap, "capacity_mw", 0.0))
        country = str(cap.country)
        bus_id = str(cap.bus_id)
        for weather_year in weather_years:
            for week in range(1, int(num_weeks) + 1):
                factor = country_week_lookup.get((country, week), 1.0)
                rows.append(
                    {
                        "ref_year": int(target_year),
                        "weather_year": int(weather_year),
                        "country": country,
                        "bus_id": bus_id,
                        "week": int(week),
                        "availability_factor": float(factor),
                        "available_capacity_mw": cap_mw * float(factor),
                        "capacity_mw": cap_mw,
                    }
                )
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / f"{resource}_availability_country_bus_weekly.csv", sep=";", index=False)


def write_empty_country_bus_resource(output_dir: Path, *, resource: str) -> None:
    """Create the expected capacity and weekly availability headers for an absent resource."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=["target_year", "scenario", "country", "bus_id", "capacity_mw", "technology"]).to_csv(
        output_dir / f"{resource}_capacity_country_bus.csv",
        sep=";",
        index=False,
    )
    pd.DataFrame(
        columns=["ref_year", "weather_year", "country", "bus_id", "week", "available_capacity_mw", "capacity_mw"]
    ).to_csv(output_dir / f"{resource}_availability_country_bus_weekly.csv", sep=";", index=False)


def write_empty_dsr_inputs(output_dir: Path, *, target_year: int, scenario: str) -> None:
    """Record the absence of observed demand-response capacity in the 2025 input tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=["target_year", "scenario", "country", "bus_id", "capacity_mw", "technology"]).to_csv(
        output_dir / "dsr_capacity_country_bus.csv",
        sep=";",
        index=False,
    )
    pd.DataFrame(
        columns=[
            "ref_year",
            "weather_year",
            "country",
            "bus_id",
            "week",
            "available_capacity_mw",
            "capacity_mw",
            "technology",
        ]
    ).to_csv(output_dir / "dsr_availability_country_bus_weekly.csv", sep=";", index=False)
    pd.DataFrame(
        [
            {
                "target_year": int(target_year),
                "scenario": str(scenario),
                "source": "none",
                "note": "No actual 2025 DSR source configured; direct DSR inputs are intentionally empty.",
            }
        ]
    ).to_csv(output_dir / "dsr_actual_2025_manifest.csv", sep=";", index=False)


def _load_clean_jrc_bess(
    storage_csv: Path,
    *,
    target_year: int,
    model_countries: set[str],
    excluded_sources: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    diag_rows: list[dict[str, Any]] = []
    if storage_csv is None or not Path(storage_csv).exists():
        return pd.DataFrame(), pd.DataFrame(
            [
                {
                    "stage": "source_file_missing",
                    "rows": 0,
                    "discharging_power_mw": 0.0,
                    "effective_capacity_mw": 0.0,
                    "capacity_mwh": 0.0,
                }
            ]
        )

    raw = _read_csv_auto(Path(storage_csv))
    diag_rows.append(
        {
            "stage": "raw",
            "rows": len(raw),
            "discharging_power_mw": float(pd.to_numeric(raw.get("project_power_MW"), errors="coerce").fillna(0.0).sum()),
            "effective_capacity_mw": 0.0,
            "capacity_mwh": float(pd.to_numeric(raw.get("project_capacity"), errors="coerce").fillna(0.0).sum()),
        }
    )
    required = {
        "project_id",
        "technology_id",
        "facility_country",
        "commissioning_year",
        "decommissioning_year",
        "project_power_MW",
        "project_power_MW_2",
        "charge_efficiency",
        "discharge_efficiency",
        "project_capacity",
        "facility_longitude",
        "facility_latitude",
        "grid_connected",
    }
    missing = required - set(raw.columns)
    if missing:
        raise KeyError(f"{Path(storage_csv).name} missing columns: {sorted(missing)}")

    work = raw.copy()
    work["technology_id"] = pd.to_numeric(work["technology_id"], errors="coerce")
    work = work[work["technology_id"].isin(BESS_TECHNOLOGY_IDS)].copy()
    work["commissioning_year"] = pd.to_numeric(work["commissioning_year"], errors="coerce")
    work["decommissioning_year"] = pd.to_numeric(work["decommissioning_year"], errors="coerce")
    work["grid_connected"] = pd.to_numeric(work["grid_connected"], errors="coerce").fillna(0).astype(int)
    work = work[
        work["commissioning_year"].le(int(target_year))
        & (work["decommissioning_year"].isna() | work["decommissioning_year"].gt(int(target_year)))
        & work["grid_connected"].eq(1)
    ].copy()
    work["source_country"] = work["facility_country"].map(_country_from_iso_numeric)
    work["country"] = work["source_country"].map(_model_country)
    work = work[
        work["source_country"].ne("")
        & ~work["source_country"].isin(set(excluded_sources))
        & work["country"].isin(set(model_countries))
    ].copy()

    for col in (
        "project_power_MW",
        "project_power_MW_2",
        "charge_efficiency",
        "discharge_efficiency",
        "project_capacity",
        "facility_longitude",
        "facility_latitude",
    ):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work["discharging_power_mw"] = work["project_power_MW"].fillna(0.0).clip(lower=0.0)
    work["charging_power_mw"] = work["project_power_MW_2"].fillna(work["project_power_MW"]).fillna(0.0).clip(lower=0.0)
    work["capacity_mwh"] = work["project_capacity"].fillna(0.0).clip(lower=0.0)
    work["eff"] = work["discharge_efficiency"].fillna(1.0).clip(lower=0.0, upper=1.0)
    work["charge_eff"] = work["charge_efficiency"].fillna(1.0).clip(lower=0.0, upper=1.0)
    work["effective_capacity_mw"] = work["discharging_power_mw"] * work["eff"]
    work = work[work["effective_capacity_mw"].gt(0.0)].copy()
    work["source_id"] = "jrc_storage|" + work["project_id"].astype(str)
    work["lat"] = work["facility_latitude"]
    work["lon"] = work["facility_longitude"]
    work["resource"] = "bess"
    work["tech_norm"] = "battery"

    diag_rows.append(
        {
            "stage": "active_grid_connected_battery_2025_in_model_countries",
            "rows": len(work),
            "discharging_power_mw": float(work["discharging_power_mw"].sum()) if not work.empty else 0.0,
            "effective_capacity_mw": float(work["effective_capacity_mw"].sum()) if not work.empty else 0.0,
            "capacity_mwh": float(work["capacity_mwh"].sum()) if not work.empty else 0.0,
        }
    )
    return work.reset_index(drop=True), pd.DataFrame(diag_rows)


def write_bess_inputs(
    *,
    storage_csv: Path,
    output_dir: Path,
    target_year: int,
    scenario: str,
    model_countries: set[str],
    excluded_sources: set[str],
    clusters: pd.DataFrame,
    load_shares: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map cleaned JRC battery records to the reduced grid and export the allocation diagnostics."""
    bess, clean_diag = _load_clean_jrc_bess(
        storage_csv,
        target_year=target_year,
        model_countries=model_countries,
        excluded_sources=excluded_sources,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if bess.empty:
        pd.DataFrame(
            columns=[
                "target_year",
                "scenario",
                "country",
                "bus_id",
                "capacity_share",
                "discharging_power_mw",
                "charging_power_mw",
                "capacity_mwh",
                "eff",
                "charge_eff",
                "effective_capacity_mw",
                "capacity_mw",
                "technology",
                "n_projects",
                "unit_id",
            ]
        ).to_csv(output_dir / "bess_capacity_country_bus.csv", sep=";", index=False)
        clean_diag.to_csv(output_dir / "bess_jrc_cleaning_summary.csv", sep=";", index=False)
        return pd.DataFrame(), clean_diag

    mapped = _assign_coordinate_buses(bess, clusters)
    known = mapped[mapped["bus_id"].astype(str).ne("")].copy()
    missing = mapped[mapped["bus_id"].astype(str).eq("")].copy()
    fallback_rows: list[dict[str, Any]] = []
    if not missing.empty:
        for row in missing.itertuples(index=False):
            shares = load_shares[load_shares["country"].eq(str(row.country))].copy()
            total_share = float(shares["share"].sum()) if not shares.empty else 0.0
            if total_share <= 0.0:
                continue
            for share_row in shares.itertuples(index=False):
                share = float(share_row.share) / total_share
                item = row._asdict()
                item["bus_id"] = str(share_row.bus_id)
                item["mapping_rule"] = "load_share_missing_bess_coordinates"
                item["distance_km"] = np.nan
                for col in ("discharging_power_mw", "charging_power_mw", "capacity_mwh", "effective_capacity_mw"):
                    item[col] = float(item[col]) * share
                fallback_rows.append(item)
    if fallback_rows:
        known = pd.concat([known, pd.DataFrame(fallback_rows)], ignore_index=True)
    known = known[known["bus_id"].astype(str).ne("")].copy()

    grouped = (
        known.groupby(["country", "bus_id"], as_index=False)
        .agg(
            discharging_power_mw=("discharging_power_mw", "sum"),
            charging_power_mw=("charging_power_mw", "sum"),
            capacity_mwh=("capacity_mwh", "sum"),
            effective_capacity_mw=("effective_capacity_mw", "sum"),
            charge_eff=("charge_eff", "mean"),
            eff=("eff", "mean"),
            n_projects=("project_id", "count"),
        )
        .sort_values(["country", "bus_id"])
        .reset_index(drop=True)
    )
    totals = grouped.groupby("country")["effective_capacity_mw"].transform("sum")
    grouped["capacity_share"] = np.divide(
        grouped["effective_capacity_mw"],
        totals,
        out=np.zeros(len(grouped), dtype=float),
        where=totals.to_numpy(dtype=float) > 0.0,
    )
    grouped["target_year"] = int(target_year)
    grouped["scenario"] = str(scenario)
    grouped["capacity_mw"] = grouped["effective_capacity_mw"]
    grouped["technology"] = "battery"
    grouped["unit_id"] = "battery|" + grouped["country"].astype(str) + "|" + grouped["bus_id"].astype(str)
    out_cols = [
        "target_year",
        "scenario",
        "country",
        "bus_id",
        "capacity_share",
        "discharging_power_mw",
        "charging_power_mw",
        "capacity_mwh",
        "eff",
        "charge_eff",
        "effective_capacity_mw",
        "capacity_mw",
        "technology",
        "n_projects",
        "unit_id",
    ]
    grouped[out_cols].to_csv(output_dir / "bess_capacity_country_bus.csv", sep=";", index=False)
    (
        grouped.groupby("country", as_index=False)
        .agg(
            discharging_power_mw=("discharging_power_mw", "sum"),
            effective_capacity_mw=("effective_capacity_mw", "sum"),
            capacity_mwh=("capacity_mwh", "sum"),
            n_buses=("bus_id", "nunique"),
            n_projects=("n_projects", "sum"),
        )
        .assign(target_year=int(target_year), scenario=str(scenario))
        .to_csv(output_dir / "bess_country_targets.csv", sep=";", index=False)
    )
    mapping_diag = (
        known.groupby(["country", "mapping_rule"], dropna=False)
        .agg(
            rows=("project_id", "count"),
            discharging_power_mw=("discharging_power_mw", "sum"),
            effective_capacity_mw=("effective_capacity_mw", "sum"),
            capacity_mwh=("capacity_mwh", "sum"),
            mean_distance_km=("distance_km", "mean"),
        )
        .reset_index()
    )
    clean_diag.to_csv(output_dir / "bess_jrc_cleaning_summary.csv", sep=";", index=False)
    mapping_diag.to_csv(output_dir / "bess_mapping_diagnostics.csv", sep=";", index=False)
    return grouped[out_cols], clean_diag


def _load_clean_jrc_storage_phs(
    storage_csv: Path,
    *,
    target_year: int,
    model_countries: set[str],
    excluded_sources: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    diag_rows: list[dict[str, Any]] = []
    if storage_csv is None or not Path(storage_csv).exists():
        return pd.DataFrame(), pd.DataFrame(
            [
                {
                    "stage": "source_file_missing",
                    "rows": 0,
                    "turbine_power_mw": 0.0,
                    "pump_power_mw": 0.0,
                    "storage_capacity_mwh": 0.0,
                }
            ]
        )

    raw = _read_csv_auto(Path(storage_csv))
    required = {
        "project_id",
        "technology_id",
        "facility_country",
        "commissioning_year",
        "decommissioning_year",
        "project_power_MW",
        "project_power_MW_2",
        "project_capacity",
        "facility_longitude",
        "facility_latitude",
        "grid_connected",
    }
    missing = required - set(raw.columns)
    if missing:
        raise KeyError(f"{Path(storage_csv).name} missing columns: {sorted(missing)}")

    raw_power = pd.to_numeric(raw.get("project_power_MW"), errors="coerce").fillna(0.0)
    raw_pump = pd.to_numeric(raw.get("project_power_MW_2"), errors="coerce").fillna(raw_power).fillna(0.0)
    raw_energy = pd.to_numeric(raw.get("project_capacity"), errors="coerce").fillna(0.0)
    diag_rows.append(
        {
            "stage": "raw",
            "rows": len(raw),
            "turbine_power_mw": float(raw_power.sum()),
            "pump_power_mw": float(raw_pump.sum()),
            "storage_capacity_mwh": float(raw_energy.sum()),
        }
    )

    work = raw.copy()
    work["technology_id"] = pd.to_numeric(work["technology_id"], errors="coerce")
    work = work[work["technology_id"].eq(PUMPED_HYDRO_STORAGE_TECHNOLOGY_ID)].copy()
    work["commissioning_year"] = pd.to_numeric(work["commissioning_year"], errors="coerce")
    work["decommissioning_year"] = pd.to_numeric(work["decommissioning_year"], errors="coerce")
    work["grid_connected"] = pd.to_numeric(work["grid_connected"], errors="coerce").fillna(0).astype(int)
    work = work[
        work["commissioning_year"].le(int(target_year))
        & (work["decommissioning_year"].isna() | work["decommissioning_year"].gt(int(target_year)))
        & work["grid_connected"].eq(1)
    ].copy()
    work["source_country"] = work["facility_country"].map(_country_from_iso_numeric)
    work["country"] = work["source_country"].map(_model_country)
    work = work[
        work["source_country"].ne("")
        & ~work["source_country"].isin(set(excluded_sources))
        & work["country"].isin(set(model_countries))
    ].copy()

    for col in (
        "project_power_MW",
        "project_power_MW_2",
        "project_capacity",
        "facility_longitude",
        "facility_latitude",
    ):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work["turbine_power_mw"] = work["project_power_MW"].fillna(0.0).clip(lower=0.0)
    work["pump_power_mw"] = work["project_power_MW_2"].fillna(work["project_power_MW"]).fillna(0.0).clip(lower=0.0)
    work["storage_capacity_mwh"] = work["project_capacity"].fillna(0.0).clip(lower=0.0)
    work = work[work["turbine_power_mw"].gt(0.0)].copy()
    work["source_id"] = "jrc_storage_phs|" + work["project_id"].astype(str)
    work["lat"] = work["facility_latitude"]
    work["lon"] = work["facility_longitude"]
    work["resource"] = "hydro"
    work["tech_norm"] = "PHS"
    work["fuel_code"] = "B10"
    work["res_tech"] = ""
    work["hydro_plant_type"] = "phs"
    work["hydro_technology"] = "open_loop"
    work["chp"] = False
    work["fuel_type"] = "Pumped hydro storage"
    work["technology"] = "Pumped storage"
    work["set"] = ""
    work["avg_annual_generation_gwh"] = 0.0
    work["duration_h"] = np.divide(
        work["storage_capacity_mwh"].to_numpy(dtype=float),
        work["turbine_power_mw"].to_numpy(dtype=float),
        out=np.zeros(len(work), dtype=float),
        where=work["turbine_power_mw"].to_numpy(dtype=float) > 0.0,
    )

    diag_rows.append(
        {
            "stage": "active_grid_connected_phs_2025_in_model_countries",
            "rows": len(work),
            "turbine_power_mw": float(work["turbine_power_mw"].sum()) if not work.empty else 0.0,
            "pump_power_mw": float(work["pump_power_mw"].sum()) if not work.empty else 0.0,
            "storage_capacity_mwh": float(work["storage_capacity_mwh"].sum()) if not work.empty else 0.0,
        }
    )
    return work.reset_index(drop=True), pd.DataFrame(diag_rows)


def reconcile_storage_phs_allocations(
    *,
    allocations: pd.DataFrame,
    storage_csv: Path,
    target_year: int,
    model_countries: set[str],
    excluded_sources: set[str],
    clusters: pd.DataFrame,
    load_shares: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reconcile pumped hydro in the storage register with the existing bus allocations before adding capacity."""
    storage_phs, clean_diag = _load_clean_jrc_storage_phs(
        storage_csv,
        target_year=target_year,
        model_countries=model_countries,
        excluded_sources=excluded_sources,
    )
    empty_country = pd.DataFrame(
        columns=[
            "country",
            "storage_turbine_mw",
            "storage_pump_mw",
            "storage_capacity_mwh",
            "existing_ppm_phs_mw",
            "added_turbine_mw",
            "added_pump_mw",
            "added_storage_mwh",
            "storage_projects",
        ]
    )
    empty_bus = pd.DataFrame(
        columns=[
            "country",
            "bus_id",
            "storage_turbine_mw",
            "storage_pump_mw",
            "storage_capacity_mwh",
            "existing_ppm_phs_mw",
            "bus_gap_mw",
            "added_turbine_mw",
            "added_pump_mw",
            "added_storage_mwh",
            "storage_projects",
            "mapping_rule",
            "mean_distance_km",
        ]
    )
    if storage_phs.empty:
        return allocations, clean_diag, empty_country, empty_bus

    mapped = _assign_coordinate_buses(storage_phs, clusters)
    known = mapped[mapped["bus_id"].astype(str).ne("")].copy()
    missing = mapped[mapped["bus_id"].astype(str).eq("")].copy()
    fallback_rows: list[dict[str, Any]] = []
    if not missing.empty:
        for row in missing.itertuples(index=False):
            shares = load_shares[load_shares["country"].eq(str(row.country))].copy()
            total_share = float(shares["share"].sum()) if not shares.empty else 0.0
            if total_share <= 0.0:
                continue
            for share_row in shares.itertuples(index=False):
                share = float(share_row.share) / total_share
                item = row._asdict()
                item["bus_id"] = str(share_row.bus_id)
                item["mapping_rule"] = "load_share_missing_storage_phs_coordinates"
                item["distance_km"] = np.nan
                for col in ("turbine_power_mw", "pump_power_mw", "storage_capacity_mwh"):
                    item[col] = float(item[col]) * share
                fallback_rows.append(item)
    if fallback_rows:
        known = pd.concat([known, pd.DataFrame(fallback_rows)], ignore_index=True)
    known = known[known["bus_id"].astype(str).ne("")].copy()
    if known.empty:
        return allocations, clean_diag, empty_country, empty_bus

    storage_bus = (
        known.groupby(["country", "bus_id"], as_index=False)
        .agg(
            storage_turbine_mw=("turbine_power_mw", "sum"),
            storage_pump_mw=("pump_power_mw", "sum"),
            storage_capacity_mwh=("storage_capacity_mwh", "sum"),
            storage_projects=("project_id", "count"),
            mapping_rule=("mapping_rule", lambda s: ",".join(sorted({str(x) for x in s if str(x)}))),
            mean_distance_km=("distance_km", "mean"),
        )
        .reset_index(drop=True)
    )
    existing_phs = allocations[
        allocations["resource"].astype(str).eq("hydro")
        & allocations["hydro_plant_type"].astype(str).eq("phs")
    ].copy()
    existing_bus = (
        existing_phs.groupby(["country", "bus_id"], as_index=False)["capacity_mw"].sum()
        if not existing_phs.empty
        else pd.DataFrame(columns=["country", "bus_id", "capacity_mw"])
    ).rename(columns={"capacity_mw": "existing_ppm_phs_mw"})
    bus_diag = storage_bus.merge(existing_bus, on=["country", "bus_id"], how="left")
    bus_diag["existing_ppm_phs_mw"] = pd.to_numeric(bus_diag["existing_ppm_phs_mw"], errors="coerce").fillna(0.0)
    bus_diag["bus_gap_mw"] = (bus_diag["storage_turbine_mw"] - bus_diag["existing_ppm_phs_mw"]).clip(lower=0.0)

    storage_country = (
        storage_bus.groupby("country", as_index=False)
        .agg(
            storage_turbine_mw=("storage_turbine_mw", "sum"),
            storage_pump_mw=("storage_pump_mw", "sum"),
            storage_capacity_mwh=("storage_capacity_mwh", "sum"),
            storage_projects=("storage_projects", "sum"),
        )
    )
    existing_country = (
        existing_phs.groupby("country", as_index=False)["capacity_mw"].sum()
        if not existing_phs.empty
        else pd.DataFrame(columns=["country", "capacity_mw"])
    ).rename(columns={"capacity_mw": "existing_ppm_phs_mw"})
    country_diag = storage_country.merge(existing_country, on="country", how="left")
    country_diag["existing_ppm_phs_mw"] = pd.to_numeric(country_diag["existing_ppm_phs_mw"], errors="coerce").fillna(0.0)
    country_diag["added_turbine_mw"] = (
        country_diag["storage_turbine_mw"] - country_diag["existing_ppm_phs_mw"]
    ).clip(lower=0.0)

    additions: list[dict[str, Any]] = []
    bus_added_frames: list[pd.DataFrame] = []
    for country_row in country_diag.itertuples(index=False):
        country = str(country_row.country)
        country_gap = float(country_row.added_turbine_mw)
        if country_gap <= 1.0e-9:
            continue
        bus_rows = bus_diag[bus_diag["country"].eq(country)].copy()
        if bus_rows.empty:
            continue
        positive = bus_rows["bus_gap_mw"].clip(lower=0.0)
        if float(positive.sum()) <= 1.0e-9:
            positive = bus_rows["storage_turbine_mw"].clip(lower=0.0)
        if float(positive.sum()) <= 1.0e-9:
            continue
        bus_rows["added_turbine_mw"] = country_gap * positive / float(positive.sum())
        bus_rows["added_turbine_mw"] = np.minimum(
            bus_rows["added_turbine_mw"].to_numpy(dtype=float),
            bus_rows["storage_turbine_mw"].to_numpy(dtype=float),
        )
        added_total = float(bus_rows["added_turbine_mw"].sum())
        if added_total > country_gap + 1.0e-9:
            bus_rows["added_turbine_mw"] *= country_gap / added_total
        bus_rows["added_pump_mw"] = np.divide(
            bus_rows["added_turbine_mw"].to_numpy(dtype=float) * bus_rows["storage_pump_mw"].to_numpy(dtype=float),
            bus_rows["storage_turbine_mw"].to_numpy(dtype=float),
            out=np.zeros(len(bus_rows), dtype=float),
            where=bus_rows["storage_turbine_mw"].to_numpy(dtype=float) > 0.0,
        )
        bus_rows["added_storage_mwh"] = np.divide(
            bus_rows["added_turbine_mw"].to_numpy(dtype=float)
            * bus_rows["storage_capacity_mwh"].to_numpy(dtype=float),
            bus_rows["storage_turbine_mw"].to_numpy(dtype=float),
            out=np.zeros(len(bus_rows), dtype=float),
            where=bus_rows["storage_turbine_mw"].to_numpy(dtype=float) > 0.0,
        )
        bus_added_frames.append(bus_rows)
        for item in bus_rows[bus_rows["added_turbine_mw"].gt(1.0e-9)].itertuples(index=False):
            additions.append(
                {
                    "source_id": f"jrc_storage_phs_reconcile|{country}|{item.bus_id}",
                    "source_country": country,
                    "country": country,
                    "resource": "hydro",
                    "fuel_code": "B10",
                    "tech_norm": "PHS",
                    "res_tech": "",
                    "hydro_plant_type": "phs",
                    "hydro_technology": "open_loop",
                    "chp": False,
                    "fuel_type": "Pumped hydro storage",
                    "technology": "Pumped storage",
                    "set": "",
                    "unit_installed_capacity": float(item.added_turbine_mw),
                    "storage_capacity_mwh": float(item.added_storage_mwh),
                    "duration_h": (
                        float(item.added_storage_mwh) / float(item.added_turbine_mw)
                        if float(item.added_turbine_mw) > 0.0
                        else 0.0
                    ),
                    "pumping_mw": float(item.added_pump_mw),
                    "avg_annual_generation_gwh": 0.0,
                    "bus_id": str(item.bus_id),
                    "mapping_rule": "jrc_storage_phs_country_gap_bus_reconcile",
                    "distance_km": float(item.mean_distance_km) if math.isfinite(float(item.mean_distance_km)) else np.nan,
                    "capacity_mw": float(item.added_turbine_mw),
                }
            )

    if bus_added_frames:
        bus_added = pd.concat(bus_added_frames, ignore_index=True)
        bus_diag = bus_diag.merge(
            bus_added[["country", "bus_id", "added_turbine_mw", "added_pump_mw", "added_storage_mwh"]],
            on=["country", "bus_id"],
            how="left",
        )
    else:
        bus_diag["added_turbine_mw"] = 0.0
        bus_diag["added_pump_mw"] = 0.0
        bus_diag["added_storage_mwh"] = 0.0
    for col in ("added_turbine_mw", "added_pump_mw", "added_storage_mwh"):
        bus_diag[col] = pd.to_numeric(bus_diag[col], errors="coerce").fillna(0.0)
    added_country = (
        bus_diag.groupby("country", as_index=False)[["added_turbine_mw", "added_pump_mw", "added_storage_mwh"]].sum()
        if not bus_diag.empty
        else pd.DataFrame(columns=["country", "added_turbine_mw", "added_pump_mw", "added_storage_mwh"])
    )
    country_diag = country_diag.drop(columns=["added_turbine_mw"]).merge(added_country, on="country", how="left")
    for col in ("added_turbine_mw", "added_pump_mw", "added_storage_mwh"):
        country_diag[col] = pd.to_numeric(country_diag[col], errors="coerce").fillna(0.0)

    if additions:
        allocations = pd.concat([allocations, pd.DataFrame(additions)], ignore_index=True)
    return allocations, clean_diag, country_diag.sort_values("country"), bus_diag.sort_values(["country", "bus_id"])


def _source_hydro_profile_path(input_root: Path, profile_source_year: int, model_name: str) -> Path:
    return (
        input_root
        / "hydro"
        / f"target_year_{int(profile_source_year)}"
        / model_name
        / "disaggregated_hydro_bus_constraints_weekly.csv"
    )


def _source_hydro_profile(input_root: Path, profile_source_year: int, model_name: str) -> pd.DataFrame:
    columns = ["country", "plant_type", "technology", "week", "max_turb_pu"]
    path = _source_hydro_profile_path(input_root, profile_source_year, model_name)
    if not path.exists():
        return pd.DataFrame(columns=columns)
    df = _read_csv_auto(path)
    req = {"country", "plant_type", "technology", "week", "installed_turb_mw", "max_turb_mw"}
    if df.empty or not req.issubset(df.columns):
        return pd.DataFrame(columns=columns)
    df = df.copy()
    df["country"] = df["country"].map(_norm_country)
    for col in ("installed_turb_mw", "max_turb_mw", "week"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    grouped = (
        df.dropna(subset=["week"])
        .groupby(["country", "plant_type", "technology", "week"], as_index=False)[["installed_turb_mw", "max_turb_mw"]]
        .sum()
    )
    grouped["max_turb_pu"] = np.divide(
        grouped["max_turb_mw"],
        grouped["installed_turb_mw"],
        out=np.ones(len(grouped), dtype=float),
        where=grouped["installed_turb_mw"].to_numpy(dtype=float) > 0.0,
    )
    grouped["max_turb_pu"] = grouped["max_turb_pu"].clip(lower=0.0, upper=1.5)
    return grouped[columns]


def write_hydro_inputs(
    allocations: pd.DataFrame,
    output_dir: Path,
    *,
    target_year: int,
    profile_source_year: int,
    model_name: str,
    input_root: Path,
    num_weeks: int = 52,
) -> None:
    """Export hydro capacities per bus and scale the weekly operating bounds from the source profiles."""
    hydro = allocations[allocations["resource"].eq("hydro")].copy()
    output_dir.mkdir(parents=True, exist_ok=True)
    if hydro.empty:
        pd.DataFrame().to_csv(output_dir / "disaggregated_hydro_bus_capacities.csv", index=False)
        pd.DataFrame().to_csv(output_dir / "disaggregated_hydro_bus_constraints_weekly.csv", index=False)
        return

    hydro["storage_capacity_mwh"] = pd.to_numeric(hydro["storage_capacity_mwh"], errors="coerce").fillna(0.0)
    hydro["duration_h"] = pd.to_numeric(hydro["duration_h"], errors="coerce").fillna(0.0)
    if "pumping_mw" in hydro.columns:
        hydro["pumping_mw"] = pd.to_numeric(hydro["pumping_mw"], errors="coerce").fillna(0.0)
    else:
        hydro["pumping_mw"] = 0.0
    hydro.loc[
        hydro["hydro_plant_type"].astype(str).eq("phs") & hydro["pumping_mw"].le(0.0),
        "pumping_mw",
    ] = hydro.loc[
        hydro["hydro_plant_type"].astype(str).eq("phs") & hydro["pumping_mw"].le(0.0),
        "capacity_mw",
    ]
    hydro["target_storage_mwh"] = np.where(
        hydro["storage_capacity_mwh"].gt(0.0),
        hydro["storage_capacity_mwh"],
        hydro["duration_h"].clip(lower=0.0) * hydro["capacity_mw"],
    )
    caps = (
        hydro.groupby(["country", "bus_id", "hydro_plant_type", "hydro_technology"], as_index=False)
        .agg(
            target_turb_mw=("capacity_mw", "sum"),
            target_pump_mw=("pumping_mw", "sum"),
            target_storage_mwh=("target_storage_mwh", "sum"),
        )
        .rename(columns={"bus_id": "bus", "hydro_plant_type": "plant_type", "hydro_technology": "technology"})
        .sort_values(["country", "bus", "plant_type", "technology"])
    )
    caps["ref_year"] = int(target_year)
    caps.to_csv(output_dir / "disaggregated_hydro_bus_capacities.csv", index=False)

    profile = _source_hydro_profile(input_root, profile_source_year, model_name)
    if profile.empty:
        print(
            f"[WARN] No usable source hydro weekly profile for {profile_source_year}/{model_name}; "
            "using the existing full turbine availability fallback.",
            flush=True,
        )
    rows: list[dict[str, Any]] = []
    for cap in caps.itertuples(index=False):
        country = str(cap.country)
        plant_type = str(cap.plant_type)
        tech = str(cap.technology)
        prof = profile[
            profile["country"].eq(country)
            & profile["plant_type"].astype(str).eq(plant_type)
            & profile["technology"].astype(str).eq(tech)
        ]
        has_source_profile = not prof.empty
        if prof.empty:
            prof = pd.DataFrame({"week": range(1, int(num_weeks) + 1), "max_turb_pu": 1.0})
        for week in range(1, int(num_weeks) + 1):
            pu = float(prof.loc[prof["week"].astype(int).eq(week), "max_turb_pu"].mean())
            if not math.isfinite(pu):
                pu = 1.0
            max_turb = float(cap.target_turb_mw) * max(0.0, pu)
            rows.append(
                {
                    "country": country,
                    "country_model": country,
                    "country_label": country,
                    "bus": str(cap.bus),
                    "ref_year": int(target_year),
                    "plant_type": plant_type,
                    "technology": tech,
                    "temporal_resolution": "weekly",
                    "week": int(week),
                    "installed_turb_mw": float(cap.target_turb_mw),
                    "installed_pump_mw": float(cap.target_pump_mw),
                    "installed_storage_mwh": float(cap.target_storage_mwh),
                    "min_turb_mw": 0.0,
                    "max_turb_mw": max_turb,
                    "min_turb_pu": 0.0,
                    "max_turb_pu": max(0.0, pu),
                    "allocation_rule": (
                        "jrc_actual_2025_scaled_source_weekly_profile"
                        if has_source_profile
                        else "jrc_actual_2025_full_availability_fallback"
                    ),
                }
            )
    pd.DataFrame(rows).to_csv(output_dir / "disaggregated_hydro_bus_constraints_weekly.csv", index=False)


def _candidate_area_sets(country: str) -> list[list[str]]:
    c = _norm_country(country)
    return ENTSOE_AREA_CANDIDATES.get(c, [[c]])


def _choose_area_set_from_values(
    values: pd.DataFrame,
    *,
    country: str,
    value_col: str,
    production_type: str | None = None,
) -> list[str]:
    best: list[str] | None = None
    best_total = -1.0
    for candidate in _candidate_area_sets(country):
        work = values[values["AreaMapCode"].astype(str).isin(candidate)].copy()
        if production_type is not None and "ProductionType" in work.columns:
            work = work[work["ProductionType"].astype(str).eq(str(production_type))].copy()
        total = float(pd.to_numeric(work.get(value_col), errors="coerce").fillna(0.0).sum()) if not work.empty else 0.0
        if total > best_total:
            best = list(candidate)
            best_total = total
    return best or [_norm_country(country)]


def _read_entsoe_hourly(
    root: Path,
    *,
    years: list[int],
    file_token: str,
    value_col: str,
    areas: set[str],
    production_types: set[str] | None = None,
    consumption_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hourly means of ``value_col`` per area (and production type).

    ``consumption_col`` adds a ``consumption`` column. ENTSO-E reports the
    pumping of a storage type in rows of their own, without a generation
    value, so a row is then kept if either value is present.
    """
    frames: list[pd.DataFrame] = []
    diagnostics: list[dict[str, Any]] = []
    usecols = ["DateTime(UTC)", "AreaMapCode", value_col]
    if production_types is not None:
        usecols.append("ProductionType")
    value_names = ["value"]
    if consumption_col is not None:
        usecols.append(consumption_col)
        value_names.append("consumption")

    for year in years:
        for path in sorted(root.glob(f"{int(year):04d}_*_{file_token}.csv")):
            try:
                reader = pd.read_csv(path, sep="\t", usecols=usecols, chunksize=400_000, low_memory=False)
            except ValueError:
                continue
            file_rows = 0
            kept_rows = 0
            for chunk in reader:
                file_rows += len(chunk)
                chunk = chunk[chunk["AreaMapCode"].astype(str).isin(areas)].copy()
                if production_types is not None:
                    chunk = chunk[chunk["ProductionType"].astype(str).isin(production_types)].copy()
                if chunk.empty:
                    continue
                chunk["dt"] = pd.to_datetime(chunk["DateTime(UTC)"], errors="coerce", utc=True).dt.floor("h")
                chunk["value"] = pd.to_numeric(chunk[value_col], errors="coerce")
                if consumption_col is not None:
                    chunk["consumption"] = pd.to_numeric(chunk[consumption_col], errors="coerce")
                chunk = chunk.dropna(subset=["dt"]).dropna(subset=value_names, how="all").copy()
                if production_types is None:
                    grouped = chunk.groupby(["AreaMapCode", "dt"], as_index=False)[value_names].mean()
                else:
                    grouped = chunk.groupby(["AreaMapCode", "ProductionType", "dt"], as_index=False)[value_names].mean()
                frames.append(grouped)
                kept_rows += len(chunk)
            diagnostics.append({"file": path.name, "raw_rows": file_rows, "kept_rows": kept_rows})

    if frames:
        data = pd.concat(frames, ignore_index=True)
        group_cols = ["AreaMapCode", "dt"] if production_types is None else ["AreaMapCode", "ProductionType", "dt"]
        data = data.groupby(group_cols, as_index=False)[value_names].mean()
        # Drop values that no longer describe the model country of their code
        # (GB/UK after the end of mainland GB reporting are Northern Ireland only).
        valid_before = pd.to_datetime(data["AreaMapCode"].astype(str).map(ENTSOE_AREA_VALID_BEFORE), utc=True)
        stale = valid_before.notna() & (data["dt"] >= valid_before)
        if bool(stale.any()):
            for area, count in data.loc[stale, "AreaMapCode"].astype(str).value_counts().items():
                diagnostics.append(
                    {"file": f"dropped {area} values from {ENTSOE_AREA_VALID_BEFORE[area].isoformat()} (NI only)",
                     "raw_rows": int(count), "kept_rows": 0}
                )
            data = data.loc[~stale].reset_index(drop=True)
    else:
        data = pd.DataFrame(columns=["AreaMapCode", "dt", "value"])
    return data, pd.DataFrame(diagnostics)


def _fill_hourly_series(raw: pd.Series, full_index: pd.DatetimeIndex) -> tuple[pd.Series, int, int]:
    series = raw.sort_index()
    series = series[~series.index.duplicated(keep="last")]
    series = series.reindex(full_index)
    missing_before = int(series.isna().sum())
    if missing_before:
        profile = series.groupby([series.index.month, series.index.dayofweek, series.index.hour]).transform("median")
        series = series.fillna(profile)
        series = series.interpolate(method="time", limit_direction="both")
        series = series.ffill().bfill()
    missing_after = int(series.isna().sum())
    return series.fillna(0.0), missing_before, missing_after


def _historical_generation_series(
    hourly_by_key: dict[tuple[str, str], pd.Series],
    country: str,
    production_type: str,
    full_index: pd.DatetimeIndex,
) -> tuple[pd.Series, pd.Series, int]:
    """Join reporting areas before filling gaps, independently of capacity year.

    DE_LU starts during 2018; earlier DE/LU observations must not be discarded
    because 2025 installed capacity uses DE_LU. At each hour use one complete
    area set in declared priority order, never the sum of overlapping sets.
    If only a component reports (e.g. DE without LU), retain that observation
    and count it explicitly as partial coverage rather than inventing LU data.
    """
    combined = pd.Series(np.nan, index=full_index, dtype=float)
    sources = pd.Series("", index=full_index, dtype=object)
    candidates = []
    for areas in _candidate_area_sets(country):
        values = pd.DataFrame({
            area: hourly_by_key.get((area, production_type), pd.Series(dtype=float)).reindex(full_index)
            for area in areas
        }, index=full_index)
        candidates.append(values)
        use = combined.isna() & values.notna().all(axis=1)
        combined.loc[use] = values.loc[use].sum(axis=1)
        sources.loc[use] = ",".join(areas)
    partial_hours = 0
    for values in candidates:
        use = combined.isna() & values.notna().any(axis=1)
        if not bool(use.any()):
            continue
        combined.loc[use] = values.loc[use].sum(axis=1, min_count=1)
        sources.loc[use] = values.loc[use].notna().apply(
            lambda row: ",".join(row.index[row]), axis=1)
        partial_hours += int(use.sum())
    return combined, sources, partial_hours


def _full_hourly_index(year: int) -> pd.DatetimeIndex:
    return pd.date_range(
        f"{int(year)}-01-01 00:00:00Z",
        f"{int(year)}-12-31 23:00:00Z",
        freq="1h",
    )


def _hourly_mean_profile_from_years(
    area: str,
    *,
    hourly_by_area: dict[str, pd.Series],
    weather_years: list[int],
    min_coverage: float = 0.0,
) -> dict[str, Any] | None:
    """Hour-of-year mean of the weather years observed for ``area``.

    ``min_coverage`` keeps only years with at least that share of observed
    hours, so a partly reported year cannot enter with its interpolated gaps.
    """
    raw = hourly_by_area.get(area, pd.Series(dtype=float))
    if raw.empty:
        return None

    frames: list[pd.DataFrame] = []
    for year in weather_years:
        full_index = _full_hourly_index(int(year))
        filled, missing_before, _missing_after = _fill_hourly_series(raw, full_index)
        observed_hours = len(full_index) - int(missing_before)
        if observed_hours <= 0 or float(filled.max()) <= 0.0:
            continue
        if observed_hours < float(min_coverage) * len(full_index):
            continue
        frames.append(
            pd.DataFrame(
                {
                    "month": full_index.month,
                    "day": full_index.day,
                    "hour": full_index.hour,
                    "value": filled.to_numpy(dtype=float),
                }
            )
        )
    if not frames:
        return None

    profile = pd.concat(frames, ignore_index=True)
    return {
        "exact": profile.groupby(["month", "day", "hour"])["value"].mean(),
        "month_hour": profile.groupby(["month", "hour"])["value"].mean(),
        "hour": profile.groupby("hour")["value"].mean(),
        "global": float(profile["value"].mean()),
    }


def _series_from_hourly_mean_profile(profile: dict[str, Any], full_index: pd.DatetimeIndex) -> pd.Series:
    exact_index = pd.MultiIndex.from_arrays(
        [full_index.month, full_index.day, full_index.hour],
        names=["month", "day", "hour"],
    )
    values = pd.Series(profile["exact"].reindex(exact_index).to_numpy(dtype=float), index=full_index)

    missing = values.isna()
    if missing.any():
        month_hour_index = pd.MultiIndex.from_arrays(
            [full_index[missing].month, full_index[missing].hour],
            names=["month", "hour"],
        )
        values.loc[missing] = profile["month_hour"].reindex(month_hour_index).to_numpy(dtype=float)

    missing = values.isna()
    if missing.any():
        values.loc[missing] = profile["hour"].reindex(full_index[missing].hour).to_numpy(dtype=float)

    return values.fillna(float(profile.get("global", 0.0))).clip(lower=0.0)


def _load_candidate_area_sets(country: str) -> list[list[str]]:
    c = _norm_country(country)
    return ENTSOE_LOAD_AREA_CANDIDATES.get(c, [[c]])


def _fill_area_year(
    area: str,
    full_index: pd.DatetimeIndex,
    *,
    hourly_by_area: dict[str, pd.Series],
    weather_years: list[int],
    profile_cache: dict[str, dict[str, Any] | None],
) -> tuple[pd.Series, int, int, bool]:
    """Hourly series of one area and year: ``(values, missing_before, missing_after, cross_year_filled)``.

    Hours after the end of an area's valid reporting (mainland GB from
    14 June 2021) come from the hour-of-year mean of its complete years; a
    year without any observation is filled the same way.
    """
    raw = hourly_by_area.get(area, pd.Series(dtype=float))
    end = ENTSOE_AREA_VALID_BEFORE.get(area)

    def profile() -> dict[str, Any] | None:
        if area not in profile_cache:
            profile_cache[area] = _hourly_mean_profile_from_years(
                area,
                hourly_by_area=hourly_by_area,
                weather_years=weather_years,
                min_coverage=COMPLETE_YEAR_MIN_COVERAGE if end is not None else 0.0,
            )
        return profile_cache[area]

    if end is not None and full_index[-1] >= end:
        post = np.asarray(full_index >= end)
        values = pd.Series(np.nan, index=full_index)
        missing_before = int(post.sum())
        missing_after = 0
        if (~post).any():
            pre, pre_before, pre_after = _fill_hourly_series(raw, full_index[~post])
            values.loc[~post] = pre.to_numpy(dtype=float)
            missing_before += pre_before
            missing_after += pre_after
        shape = profile()
        if shape is None:
            raise ValueError(
                f"No complete {area} year among the weather years {weather_years} to fill the hours "
                f"from {end.isoformat()} on"
            )
        values.loc[post] = _series_from_hourly_mean_profile(shape, full_index[post]).to_numpy(dtype=float)
        return values, missing_before, missing_after, True

    filled, missing_before, missing_after = _fill_hourly_series(raw, full_index)
    observed_hours = len(full_index) - int(missing_before)
    if observed_hours <= 0 or (int(missing_after) >= len(full_index) and float(filled.max()) <= 0.0):
        shape = profile()
        if shape is not None:
            return _series_from_hourly_mean_profile(shape, full_index), missing_before, 0, True
    return filled, missing_before, missing_after, False


def _system_hourly_load(country_series: dict[str, tuple[pd.Series, list[str]]]) -> pd.Series:
    return pd.concat({country: values[0] for country, values in country_series.items()}, axis=1).sum(axis=1)


def _common_peak_load_rows(
    country_series: dict[str, tuple[pd.Series, list[str]]],
    load_shares: pd.DataFrame,
    year: int,
    timestamps: Mapping[int, pd.Timestamp] | None = None,
) -> list[dict[str, Any]]:
    """Sample all countries at one common hour per week.

    The hour is the weekly system-peak hour, or ``timestamps[week]`` where a
    caller has chosen the hours itself (load blocks).
    """
    total = _system_hourly_load(country_series)
    rows: list[dict[str, Any]] = []
    for period in _week_periods(year):
        window = total[(total.index >= period.start) & (total.index < period.end)]
        if timestamps is not None:
            peak_ts = timestamps[int(period.week)]
        else:
            peak_ts = period.start if window.empty else window.idxmax()
        for country, (series, selected) in country_series.items():
            value = float(series.get(peak_ts, 0.0))
            for share in load_shares[load_shares.country.eq(country)].itertuples(index=False):
                rows.append({
                    "country": country, "country_model": country, "country_label": country,
                    "source_countries": ",".join(selected), "bus": str(share.bus_id),
                    "timestamp": peak_ts.isoformat().replace("+00:00", "Z"),
                    "weather_year": int(year), "week": int(period.week),
                    "national_peak_load_mw": value, "allocated_load_mw": value * float(share.share),
                    "load_share": float(share.share),
                })
    return rows


def _hourly_country_load(
    *,
    load_root: Path,
    weather_years: list[int],
    model_countries: list[str],
    load_shares: pd.DataFrame,
) -> tuple[dict[int, dict[str, tuple[pd.Series, list[str]]]], list[dict[str, Any]], pd.DataFrame]:
    """Gap-filled hourly load per weather year and country.

    Returns the series with their source areas, the quality rows and the read
    diagnostics. Countries without load shares get no load rows and are left
    out here as well.
    """
    needed_areas = {
        area for country in model_countries for candidate in _load_candidate_area_sets(country) for area in candidate
    }
    hourly, read_diag = _read_entsoe_hourly(
        load_root,
        years=weather_years,
        file_token="ActualTotalLoad_6.1.A_r3",
        value_col="TotalLoad[MW]",
        areas=needed_areas,
    )
    hourly_by_area = {str(area): group.set_index("dt")["value"].sort_index() for area, group in hourly.groupby("AreaMapCode")}
    area_profile_cache: dict[str, dict[str, Any] | None] = {}
    series_by_year: dict[int, dict[str, tuple[pd.Series, list[str]]]] = {}
    quality_rows: list[dict[str, Any]] = []
    for year in weather_years:
        full_index = _full_hourly_index(int(year))
        area_cache: dict[str, tuple[pd.Series, int, int]] = {}
        country_series: dict[str, tuple[pd.Series, list[str]]] = {}
        for country in model_countries:
            selected: list[str] | None = None
            best_coverage = -1
            for candidate in _load_candidate_area_sets(country):
                coverage = 0
                for area in candidate:
                    raw = hourly_by_area.get(area, pd.Series(dtype=float))
                    coverage += int(raw.reindex(full_index).notna().sum()) if not raw.empty else 0
                if coverage > best_coverage:
                    selected = list(candidate)
                    best_coverage = coverage
            selected = selected or [country]
            combined = pd.Series(0.0, index=full_index)
            miss_before_total = 0
            miss_after_total = 0
            cross_year_filled_areas: list[str] = []
            for area in selected:
                if area not in area_cache:
                    filled, miss_before, miss_after, cross_year = _fill_area_year(
                        area,
                        full_index,
                        hourly_by_area=hourly_by_area,
                        weather_years=weather_years,
                        profile_cache=area_profile_cache,
                    )
                    if cross_year:
                        cross_year_filled_areas.append(area)
                    area_cache[area] = (filled, miss_before, miss_after)
                filled, miss_before, miss_after = area_cache[area]
                combined = combined.add(filled, fill_value=0.0)
                miss_before_total += miss_before
                miss_after_total += miss_after
            if load_shares[load_shares["country"].eq(country)].empty:
                continue
            country_series[country] = (combined, selected)
            quality_rows.append(
                {
                    "weather_year": int(year),
                    "country": country,
                    "source_areas": ",".join(selected),
                    "hours_expected_per_area": len(full_index),
                    "missing_hours_before_fill": miss_before_total,
                    "missing_hours_after_fill": miss_after_total,
                    "cross_year_profile_filled_areas": ",".join(cross_year_filled_areas),
                    "annual_peak_load_mw": float(combined.max()),
                }
            )
        series_by_year[int(year)] = country_series
    return series_by_year, quality_rows, read_diag


def build_load_outputs(
    *,
    load_root: Path,
    weather_years: list[int],
    model_countries: list[str],
    load_shares: pd.DataFrame,
    output_dir: Path,
    common_system_peak_hours: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Allocate observed demand to buses for the selected weekly snapshots and export data-quality diagnostics."""
    series_by_year, quality_rows, read_diag = _hourly_country_load(
        load_root=load_root,
        weather_years=weather_years,
        model_countries=model_countries,
        load_shares=load_shares,
    )
    load_rows: list[dict[str, Any]] = []
    for year in weather_years:
        country_series = series_by_year[int(year)]
        if common_system_peak_hours:
            load_rows.extend(_common_peak_load_rows(country_series, load_shares, int(year)))
            continue
        for country, (combined, selected) in country_series.items():
            country_shares = load_shares[load_shares["country"].eq(country)].copy()
            for period in _week_periods(year):
                window = combined[(combined.index >= period.start) & (combined.index < period.end)]
                if window.empty:
                    peak_ts = period.start
                    peak_load = 0.0
                else:
                    peak_ts = window.idxmax()
                    peak_load = float(window.loc[peak_ts])
                for share in country_shares.itertuples(index=False):
                    load_rows.append(
                        {
                            "country": country,
                            "country_model": country,
                            "country_label": country,
                            "source_countries": ",".join(selected),
                            "bus": str(share.bus_id),
                            "timestamp": peak_ts.isoformat().replace("+00:00", "Z"),
                            "weather_year": int(year),
                            "week": int(period.week),
                            "national_peak_load_mw": peak_load,
                            "allocated_load_mw": peak_load * float(share.share),
                            "load_share": float(share.share),
                        }
                    )
    out = pd.DataFrame(load_rows)
    quality = pd.DataFrame(quality_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    # The bus shares stay as network_disaggregation wrote them next to this file.
    out.to_csv(output_dir / LOAD_FILE_NAME, index=False)
    quality.to_csv(output_dir / "entsoe_load_quality.csv", sep=";", index=False)
    read_diag.to_csv(output_dir / "entsoe_load_read_diagnostics.csv", sep=";", index=False)
    return out, quality


def _producer_res_file(input_root: Path, grid_year: int, model_name: str, filename: str) -> Path:
    """Return one file of the network_disaggregation RES basis on this grid."""
    source_dir = input_root / "renewables" / f"target_year_{int(grid_year)}" / model_name
    # Rebuilds must not consume this script's previous output as an atlite source.
    candidates = sorted(
        path
        for path in (source_dir.rglob(filename) if source_dir.exists() else ())
        if ACTUAL_RES_DIRNAME not in path.relative_to(source_dir).parts
    )
    if not candidates:
        raise FileNotFoundError(
            f"Missing RES basis {filename} below {source_dir}. It comes from network_disaggregation "
            "(grid/run_requested_pipeline.py, maintenance RES stage of this grid year)."
        )
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous RES basis {filename} below {source_dir}: {[str(path) for path in candidates]}")
    return candidates[0]


def _load_historical_bus_cf_basis(input_root: Path, grid_year: int, model_name: str) -> pd.DataFrame:
    """Return mean bus CF by technology/country/bus/week from existing atlite-derived inputs."""
    path = _producer_res_file(input_root, grid_year, model_name, "disaggregated_res_country_bus.csv")
    usecols = ["technology", "country", "bus", "week", "bus_cf"]
    keys = ["technology", "country", "bus", "week"]
    if "hour" in pd.read_csv(path, nrows=0).columns:
        usecols.append("hour")
        keys.append("hour")
    partials: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=700_000, low_memory=False):
        chunk["bus_cf"] = pd.to_numeric(chunk["bus_cf"], errors="coerce")
        chunk["week"] = pd.to_numeric(chunk["week"], errors="coerce")
        chunk = chunk.dropna(subset=["bus_cf", "week"]).copy()
        if chunk.empty:
            continue
        chunk["country"] = chunk["country"].map(_norm_country)
        chunk["technology"] = chunk["technology"].astype(str)
        chunk["bus"] = chunk["bus"].astype(str)
        chunk["_bus_cf_sum"] = chunk["bus_cf"]
        chunk["_bus_cf_count"] = 1.0
        partials.append(
            chunk.groupby(keys, as_index=False).agg(
                sum=("_bus_cf_sum", "sum"),
                count=("_bus_cf_count", "sum"),
            )
        )
    if not partials:
        return pd.DataFrame(columns=["technology", "country", "bus", "week", "basis_bus_cf"])
    grouped = pd.concat(partials, ignore_index=True)
    grouped = grouped.groupby(keys, as_index=False)[["sum", "count"]].sum()
    grouped["basis_bus_cf"] = np.divide(
        grouped["sum"],
        grouped["count"],
        out=np.zeros(len(grouped), dtype=float),
        where=grouped["count"].to_numpy(dtype=float) > 0.0,
    )
    grouped["week"] = grouped["week"].astype(int)
    return grouped[[*keys, "basis_bus_cf"]]


def _load_entsoe_res_capacity_targets(
    capacity_csv: Path,
    *,
    target_year: int,
    countries: Iterable[str],
) -> pd.DataFrame:
    if not Path(capacity_csv).exists():
        raise FileNotFoundError(f"Missing ENTSO-E installed capacity table: {capacity_csv}")
    df = pd.read_csv(capacity_csv, sep="\t", low_memory=False)
    req = {"Year", "AreaMapCode", "ProductionType", "AggregatedInstalledCapacity[MW]"}
    missing = req - set(df.columns)
    if missing:
        raise KeyError(f"{Path(capacity_csv).name} missing columns: {sorted(missing)}")
    df = df.copy()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").fillna(-1).astype(int)
    df = df[df["Year"].eq(int(target_year)) & df["ProductionType"].isin(set(RES_TECHS_BY_PRODUCTION_TYPE))].copy()
    df["AggregatedInstalledCapacity[MW]"] = pd.to_numeric(df["AggregatedInstalledCapacity[MW]"], errors="coerce").fillna(0.0)
    rows: list[dict[str, Any]] = []
    for country in sorted({_norm_country(c) for c in countries}):
        for prod_type in RES_TECHS_BY_PRODUCTION_TYPE:
            source_areas = _choose_area_set_from_values(
                df,
                country=country,
                production_type=prod_type,
                value_col="AggregatedInstalledCapacity[MW]",
            )
            value = float(
                df[
                    df["AreaMapCode"].astype(str).isin(source_areas)
                    & df["ProductionType"].astype(str).eq(prod_type)
                ]["AggregatedInstalledCapacity[MW]"].sum()
            )
            rows.append(
                {
                    "country": country,
                    "production_type": prod_type,
                    "entsoe_capacity_mw": value,
                    "source_areas": ",".join(source_areas),
                }
            )
    return pd.DataFrame(rows, columns=["country", "production_type", "entsoe_capacity_mw", "source_areas"])


def _empty_res_potential_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "country",
            "bus_id",
            "technology",
            "cell_id",
            "bus_index",
            "p_nom_max_mw",
            "resource_class",
            "source_cells_nc",
        ]
    )


def _ncdump_shape(path: Path) -> tuple[int, int]:
    if shutil.which("ncdump") is None:
        raise FileNotFoundError(f"Reading {path} needs the netCDF command-line tool ncdump on PATH.")
    proc = subprocess.run(["ncdump", "-h", str(path)], check=True, capture_output=True, text=True)
    y_match = re.search(r"\by\s*=\s*(\d+)\s*;", proc.stdout)
    x_match = re.search(r"\bx\s*=\s*(\d+)\s*;", proc.stdout)
    if not y_match or not x_match:
        raise ValueError(f"Could not parse y/x dimensions from {path}")
    return int(y_match.group(1)), int(x_match.group(1))


def _ncdump_2d_array(path: Path, variable: str, shape: tuple[int, int]) -> np.ndarray:
    proc = subprocess.run(["ncdump", "-v", variable, str(path)], check=True, capture_output=True, text=True)
    marker = f"{variable} ="
    start = proc.stdout.find(marker)
    if start < 0:
        raise KeyError(f"Variable {variable!r} not found in {path}")
    body = proc.stdout[start + len(marker) :]
    end = body.rfind(";")
    if end >= 0:
        body = body[:end]
    tokens = re.findall(r"_|[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|NaNf?|nan", body)
    expected = int(shape[0]) * int(shape[1])
    if len(tokens) != expected:
        raise ValueError(f"Variable {variable!r} in {path} has {len(tokens)} values, expected {expected}")
    values = [np.nan if token == "_" or token.lower().startswith("nan") else float(token) for token in tokens]
    return np.asarray(values, dtype=float).reshape(shape)


def _load_source_res_capacity_basis(input_root: Path, grid_year: int, model_name: str) -> pd.DataFrame:
    basis = _read_source_res_capacity_basis(input_root, grid_year, model_name)
    dc_ids = _grid_dc_bus_ids(input_root, grid_year, model_name)
    on_dc = basis["bus_id"].astype(str).isin(dc_ids) if not basis.empty else pd.Series(dtype=bool)
    if bool(on_dc.any()):
        summary = basis.loc[on_dc].groupby(["bus_id", "technology"])["p_nom_max_mw"].sum().round(1).to_dict()
        raise ValueError(
            f"The RES potential basis of {model_name} assigns cells to DC buses (potential MW: {summary}). "
            "Rerun the network_disaggregation RES preprocessing of this grid, which now uses AC buses only."
        )
    return basis


def _read_source_res_capacity_basis(input_root: Path, grid_year: int, model_name: str) -> pd.DataFrame:
    prepared = list(
        (input_root / "renewables" / f"target_year_{int(grid_year)}" / model_name).rglob("res_capacity_basis.csv")
    )
    if len(prepared) > 1:
        raise ValueError("Multiple prepared RES capacity bases found")
    if prepared:
        basis = pd.read_csv(prepared[0])
        required = set(_empty_res_potential_frame().columns)
        if not required.issubset(basis.columns):
            raise ValueError(f"Prepared RES basis missing columns: {sorted(required - set(basis.columns))}")
        return basis
    cells_path = _producer_res_file(input_root, grid_year, model_name, "res_capacity_cells.nc")
    lookup_path = cells_path.with_name("res_bus_lookup.csv")
    if not lookup_path.exists():
        raise FileNotFoundError(f"Missing RES bus lookup next to {cells_path}: {lookup_path}")
    lookup = pd.read_csv(lookup_path)
    req = {"bus_index", "bus_id", "country"}
    if req - set(lookup.columns):
        raise KeyError(f"{lookup_path} missing columns: {sorted(req - set(lookup.columns))}")
    lookup = lookup[["bus_index", "bus_id", "country"]].copy()
    lookup["bus_index"] = pd.to_numeric(lookup["bus_index"], errors="coerce").astype("Int64")
    lookup = lookup.dropna(subset=["bus_index"]).copy()
    lookup["bus_index"] = lookup["bus_index"].astype(int)
    lookup["bus_id"] = lookup["bus_id"].astype(str)
    lookup["country"] = lookup["country"].map(_norm_country)

    shape = _ncdump_shape(cells_path)
    bus_vars = {"pv": "onshore_bus_index", "onwind": "onshore_bus_index", "offwind": "offshore_bus_index"}
    rows: list[pd.DataFrame] = []
    flat_index = np.arange(int(shape[0]) * int(shape[1]), dtype=int)
    for technology, bus_var in bus_vars.items():
        bus_index = _ncdump_2d_array(cells_path, bus_var, shape).reshape(-1)
        p_nom = _ncdump_2d_array(cells_path, f"{technology}_p_nom_max_mw", shape).reshape(-1)
        resource_class = _ncdump_2d_array(cells_path, f"{technology}_resource_class", shape).reshape(-1)
        mask = (
            np.isfinite(bus_index)
            & (bus_index >= 0)
            & np.isfinite(p_nom)
            & (p_nom > 0.0)
            & np.isfinite(resource_class)
            & (resource_class >= 0.0)
        )
        if not mask.any():
            continue
        tech = pd.DataFrame(
            {
                "technology": technology,
                "cell_id": flat_index[mask],
                "bus_index": bus_index[mask].astype(int),
                "p_nom_max_mw": p_nom[mask].astype(float),
                "resource_class": resource_class[mask].astype(float),
                "source_cells_nc": str(cells_path),
            }
        )
        tech = tech.merge(lookup, on="bus_index", how="left")
        tech = tech.dropna(subset=["bus_id", "country"]).copy()
        rows.append(tech)
    if not rows:
        return _empty_res_potential_frame()
    return pd.concat(rows, ignore_index=True)[
        ["country", "bus_id", "technology", "cell_id", "bus_index", "p_nom_max_mw", "resource_class", "source_cells_nc"]
    ]


def _load_tyndp_rooftop_shares(input_root: Path, grid_year: int, model_name: str) -> dict[str, float]:
    """Return the rooftop share of PV capacity by model country.

    The share comes from the TYNDP targets of the producer's RES basis on this
    grid, i.e. from the TYNDP year that serves as spatial proxy.
    """
    path = _producer_res_file(input_root, grid_year, model_name, "res_capacity_country_summary.csv")
    summary = _read_csv_auto(path)
    req = {"technology", "country_model", "target_capacity_mw"}
    if req - set(summary.columns):
        raise KeyError(f"{path} missing columns: {sorted(req - set(summary.columns))}")
    if not summary["technology"].astype(str).eq("pv_rooftop").any():
        raise ValueError(f"{path} predates the pv/pv_rooftop split; rerun the network_disaggregation RES stage.")
    pv = summary[summary["technology"].astype(str).isin({"pv", "pv_rooftop"})].copy()
    pv["country"] = pv["country_model"].map(_norm_country).map(_model_country)
    pv["target_capacity_mw"] = pd.to_numeric(pv["target_capacity_mw"], errors="coerce").fillna(0.0)
    totals = pv.pivot_table(
        index="country", columns="technology", values="target_capacity_mw", aggfunc="sum", fill_value=0.0
    ).reindex(columns=["pv", "pv_rooftop"], fill_value=0.0)
    pv_total = totals.sum(axis=1)
    return {
        str(country): float(totals.at[country, "pv_rooftop"] / pv_total[country]) if pv_total[country] > 0.0 else 0.0
        for country in totals.index
    }


def _potential_share_basis(
    source_basis: pd.DataFrame,
    *,
    country: str,
    technology: str,
) -> tuple[pd.DataFrame, str]:
    basis = source_basis[source_basis["country"].eq(country) & source_basis["technology"].eq(technology)].copy()
    if basis.empty:
        return basis, "none"
    work = (
        basis.groupby(["country", "bus_id", "technology"], as_index=False)["p_nom_max_mw"]
        .sum()
        .rename(columns={"p_nom_max_mw": "basis_capacity_mw"})
    )
    work = work[work["basis_capacity_mw"].gt(0.0)].copy()
    return work, "atlite_p_nom_max_share"


def _allocate_delta_by_atlite_resource_class(
    source_basis: pd.DataFrame,
    jrc_res_cap: pd.DataFrame,
    *,
    country: str,
    technology: str,
    delta_mw: float,
) -> tuple[pd.DataFrame, str, float]:
    basis = source_basis[source_basis["country"].eq(country) & source_basis["technology"].eq(technology)].copy()
    if basis.empty or float(delta_mw) <= 0.0:
        return pd.DataFrame(columns=["country", "bus_id", "technology", "basis_capacity_mw"]), "none", float(max(delta_mw, 0.0))

    current = (
        jrc_res_cap[jrc_res_cap["country"].eq(country) & jrc_res_cap["technology"].eq(technology)]
        .groupby("bus_id", as_index=False)["bus_installed_capacity_mw"]
        .sum()
        .rename(columns={"bus_installed_capacity_mw": "bus_current_capacity_mw"})
    )
    cells = basis.merge(current, on="bus_id", how="left")
    cells["bus_current_capacity_mw"] = pd.to_numeric(cells["bus_current_capacity_mw"], errors="coerce").fillna(0.0)
    cells["p_nom_max_mw"] = pd.to_numeric(cells["p_nom_max_mw"], errors="coerce").fillna(0.0)
    cells["resource_class"] = pd.to_numeric(cells["resource_class"], errors="coerce")
    bus_potential = cells.groupby("bus_id")["p_nom_max_mw"].transform("sum")
    bus_count = cells.groupby("bus_id")["bus_id"].transform("count").clip(lower=1)
    cells["current_cell_capacity_mw"] = np.where(
        bus_potential > 0.0,
        cells["bus_current_capacity_mw"] * cells["p_nom_max_mw"] / bus_potential,
        cells["bus_current_capacity_mw"] / bus_count,
    )
    cells["headroom_mw"] = (cells["p_nom_max_mw"] - cells["current_cell_capacity_mw"]).clip(lower=0.0)
    cells["addition_mw"] = 0.0
    remaining = float(max(delta_mw, 0.0))
    class_values = sorted(
        {
            int(value)
            for value in cells["resource_class"].dropna().to_numpy(dtype=float)
            if math.isfinite(float(value)) and float(value) >= 0.0
        },
        reverse=True,
    )
    for class_value in class_values:
        if remaining <= 1.0e-9:
            break
        while remaining > 1.0e-9:
            mask = cells["resource_class"].fillna(-1).astype(int).eq(int(class_value)) & cells["headroom_mw"].gt(1.0e-9)
            if not bool(mask.any()):
                break
            share = remaining / float(mask.sum())
            increment = np.minimum(np.full(int(mask.sum()), share), cells.loc[mask, "headroom_mw"].to_numpy(dtype=float))
            if float(increment.sum()) <= 1.0e-12:
                break
            cells.loc[mask, "addition_mw"] = cells.loc[mask, "addition_mw"].to_numpy(dtype=float) + increment
            cells.loc[mask, "headroom_mw"] = cells.loc[mask, "headroom_mw"].to_numpy(dtype=float) - increment
            remaining -= float(increment.sum())

    allocated = (
        cells.groupby(["country", "bus_id", "technology"], as_index=False)["addition_mw"]
        .sum()
        .rename(columns={"addition_mw": "basis_capacity_mw"})
    )
    allocated = allocated[allocated["basis_capacity_mw"].gt(1.0e-9)].copy()
    return allocated, "atlite_resource_class_headroom", float(max(remaining, 0.0))


def _allocate_generation_capped(raw_values: list[float], capacities: list[float], target_mw: float) -> list[float]:
    caps = np.asarray([max(0.0, float(value)) for value in capacities], dtype=float)
    weights = np.asarray([max(0.0, float(value)) for value in raw_values], dtype=float)
    target = max(0.0, min(float(target_mw), float(caps.sum())))
    result = np.zeros(len(caps), dtype=float)
    if len(caps) == 0 or target <= 0.0:
        return result.tolist()
    remaining = target
    active = caps > 1.0e-9
    while remaining > 1.0e-9 and bool(active.any()):
        active_weights = np.where(active, weights, 0.0)
        if float(active_weights.sum()) <= 1.0e-12:
            active_weights = np.where(active, caps - result, 0.0)
        weight_total = float(active_weights.sum())
        if weight_total <= 1.0e-12:
            break
        increment = remaining * active_weights / weight_total
        headroom = np.maximum(caps - result, 0.0)
        applied = np.minimum(increment, headroom)
        if float(applied.sum()) <= 1.0e-12:
            break
        result += applied
        remaining -= float(applied.sum())
        active = (caps - result) > 1.0e-9
    return result.tolist()


def _technology_targets(
    production_type: str,
    total_cap: float,
    jrc_caps: Mapping[str, float],
    rooftop_share: float,
) -> dict[str, float]:
    """Split the national capacity of one ENTSO-E production type by technology.

    ENTSO-E reports one solar type. The plant list holds CSP and utility-scale
    PV plants but no rooftops: CSP keeps its listed plants, the remaining PV
    follows the TYNDP rooftop share, and utility PV never drops below its
    listed plants.
    """
    technologies = RES_TECHS_BY_PRODUCTION_TYPE[production_type]
    if len(technologies) == 1:
        return {technologies[0]: total_cap}
    csp = min(float(jrc_caps.get("csp", 0.0)), total_cap)
    pv_total = total_cap - csp
    utility = min(max(pv_total * (1.0 - rooftop_share), float(jrc_caps.get("pv", 0.0))), pv_total)
    return {"pv": utility, "pv_rooftop": pv_total - utility, "csp": csp}


def _load_share_basis(load_shares: pd.DataFrame, *, country: str, technology: str) -> pd.DataFrame:
    basis = load_shares[load_shares["country"].eq(country)][["country", "bus_id", "share"]].copy()
    basis["technology"] = technology
    basis["basis_capacity_mw"] = basis["share"]
    return basis


def _apply_entsoe_res_capacity_targets(
    *,
    jrc_res_cap: pd.DataFrame,
    entsoe_targets: pd.DataFrame,
    source_basis: pd.DataFrame,
    load_shares: pd.DataFrame,
    allocation_mode: str,
    rooftop_shares: Mapping[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconcile installed bus-level renewable capacities with reported national totals."""
    if jrc_res_cap.empty:
        jrc_res_cap = pd.DataFrame(columns=["country", "bus_id", "technology", "bus_installed_capacity_mw"])
    work = jrc_res_cap.copy()
    work["capacity_source"] = "jrc_ppm"
    additions: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    jrc_totals = (
        work.groupby(["country", "technology"])["bus_installed_capacity_mw"].sum().to_dict()
        if not work.empty
        else {}
    )
    for target in entsoe_targets.itertuples(index=False):
        country = str(target.country)
        production_type = str(target.production_type)
        entsoe_cap = float(target.entsoe_capacity_mw)
        technologies = RES_TECHS_BY_PRODUCTION_TYPE[production_type]
        jrc_caps = {technology: float(jrc_totals.get((country, technology), 0.0)) for technology in technologies}
        force_zero_capacity = (country, production_type) in RES_ZERO_CAPACITY_OVERRIDES
        total_cap = 0.0 if force_zero_capacity else max(sum(jrc_caps.values()), entsoe_cap)
        rooftop_share = float(rooftop_shares.get(country, 0.0))
        technology_targets = _technology_targets(production_type, total_cap, jrc_caps, rooftop_share)
        for technology in technologies:
            final_cap = technology_targets[technology]
            jrc_cap_raw = jrc_caps[technology]
            extra = max(0.0, final_cap - jrc_cap_raw)
            allocation_source = "none"
            unallocated_extra = 0.0
            if final_cap <= 1.0e-6:
                work = work[~(work["country"].eq(country) & work["technology"].eq(technology))].copy()
            elif technology == "pv_rooftop":
                # Roofs follow population and economic activity, as in network_disaggregation.
                basis = _load_share_basis(load_shares, country=country, technology=technology)
                allocation_source = "load_share_rooftop"
                total = float(basis["basis_capacity_mw"].sum()) if not basis.empty else 0.0
                if total <= 0.0:
                    unallocated_extra = extra
                for item in basis.itertuples(index=False):
                    additions.append(
                        {
                            "country": country,
                            "bus_id": str(item.bus_id),
                            "technology": technology,
                            "bus_installed_capacity_mw": extra * float(item.basis_capacity_mw) / total,
                            "capacity_source": f"entsoe_2025_{allocation_source}",
                        }
                    )
            elif allocation_mode == "source-shares":
                basis, allocation_source = _potential_share_basis(
                    source_basis,
                    country=country,
                    technology=technology,
                )
                if basis.empty:
                    basis = work[work["country"].eq(country) & work["technology"].eq(technology)][
                        ["country", "bus_id", "technology", "bus_installed_capacity_mw"]
                    ].rename(columns={"bus_installed_capacity_mw": "basis_capacity_mw"})
                    allocation_source = "jrc_res_bus_capacity_full_target"
                if basis.empty:
                    basis = _load_share_basis(load_shares, country=country, technology=technology)
                    allocation_source = "load_share_full_target"
                total = float(basis["basis_capacity_mw"].sum()) if not basis.empty else 0.0
                if total > 0.0:
                    work = work[~(work["country"].eq(country) & work["technology"].eq(technology))].copy()
                    for item in basis.itertuples(index=False):
                        additions.append(
                            {
                                "country": country,
                                "bus_id": str(item.bus_id),
                                "technology": technology,
                                "bus_installed_capacity_mw": final_cap * float(item.basis_capacity_mw) / total,
                                "capacity_source": f"actual_2025_target_{allocation_source}",
                            }
                        )
            elif extra > 1.0e-6:
                basis, allocation_source, unallocated_extra = _allocate_delta_by_atlite_resource_class(
                    source_basis,
                    work,
                    country=country,
                    technology=technology,
                    delta_mw=extra,
                )
                if basis.empty:
                    basis = work[work["country"].eq(country) & work["technology"].eq(technology)][
                        ["country", "bus_id", "technology", "bus_installed_capacity_mw"]
                    ].rename(columns={"bus_installed_capacity_mw": "basis_capacity_mw"})
                    allocation_source = "jrc_res_bus_capacity_extra"
                if basis.empty:
                    basis = _load_share_basis(load_shares, country=country, technology=technology)
                    allocation_source = "load_share_extra"
                total = float(basis["basis_capacity_mw"].sum()) if not basis.empty else 0.0
                if total > 0.0:
                    if allocation_source != "atlite_resource_class_headroom":
                        unallocated_extra = 0.0
                    for item in basis.itertuples(index=False):
                        if allocation_source == "atlite_resource_class_headroom":
                            capacity_mw = float(item.basis_capacity_mw)
                        else:
                            capacity_mw = extra * float(item.basis_capacity_mw) / total
                        additions.append(
                            {
                                "country": country,
                                "bus_id": str(item.bus_id),
                                "technology": technology,
                                "bus_installed_capacity_mw": capacity_mw,
                                "capacity_source": f"entsoe_2025_{allocation_source}",
                            }
                        )
            diag_rows.append(
                {
                    "country": country,
                    "technology": technology,
                    "production_type": production_type,
                    "jrc_capacity_mw": jrc_cap_raw,
                    "entsoe_capacity_mw": entsoe_cap,
                    "production_type_final_capacity_mw": total_cap,
                    "rooftop_share": rooftop_share if technology in {"pv", "pv_rooftop"} else np.nan,
                    "final_capacity_mw": final_cap,
                    "added_capacity_mw": extra,
                    "unallocated_added_capacity_mw": unallocated_extra,
                    "realized_final_capacity_mw": final_cap - unallocated_extra,
                    "entsoe_source_areas": str(target.source_areas),
                    "additional_capacity_allocation_source": (
                        "explicit_zero_capacity_override" if force_zero_capacity else allocation_source
                    ),
                    "res_capacity_allocation_mode": str(allocation_mode),
                }
            )
    if additions:
        work = pd.concat([work, pd.DataFrame(additions)], ignore_index=True)
    final = (
        work.groupby(["country", "bus_id", "technology"], as_index=False)
        .agg(
            bus_installed_capacity_mw=("bus_installed_capacity_mw", "sum"),
            capacity_source=("capacity_source", lambda s: ",".join(sorted({str(x) for x in s if str(x)}))),
        )
        .sort_values(["country", "technology", "bus_id"])
        .reset_index(drop=True)
    )
    return final, pd.DataFrame(diag_rows)


def _read_entsoe_res_generation(
    aggregated_generation_root: Path,
    *,
    weather_years: list[int],
    countries: Iterable[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hourly ENTSO-E wind and solar generation of the areas that can report for ``countries``."""
    needed_areas = {area for country in countries for candidate in _candidate_area_sets(country) for area in candidate}
    return _read_entsoe_hourly(
        aggregated_generation_root,
        years=weather_years,
        file_token="AggregatedGenerationPerType_16.1.B_C_r3",
        value_col="ActualGenerationOutput[MW]",
        areas=needed_areas,
        production_types=set(RES_TECHS_BY_PRODUCTION_TYPE),
    )


def _system_hourly_res_generation(
    hourly: pd.DataFrame,
    *,
    weather_years: list[int],
    countries: Iterable[str],
) -> dict[int, pd.Series]:
    """Gap-filled wind and solar generation summed over ``countries``, per weather year."""
    hourly_by_key = {
        (str(area), str(ptype)): group.set_index("dt")["value"].sort_index()
        for (area, ptype), group in hourly.groupby(["AreaMapCode", "ProductionType"])
    }
    countries = list(countries)
    totals: dict[int, pd.Series] = {}
    for year in weather_years:
        full_index = _full_hourly_index(int(year))
        total = pd.Series(0.0, index=full_index)
        for country in countries:
            for production_type in RES_TECHS_BY_PRODUCTION_TYPE:
                raw_generation, _sources, _partial = _historical_generation_series(
                    hourly_by_key, country, production_type, full_index
                )
                if int(raw_generation.notna().sum()) == 0:
                    continue
                filled, _missing_before, _missing_after = _fill_hourly_series(raw_generation, full_index)
                total = total.add(filled.clip(lower=0.0), fill_value=0.0)
        totals[int(year)] = total
    return totals


def _read_entsoe_block_generation(
    aggregated_generation_root: Path,
    *,
    weather_years: list[int],
    countries: Iterable[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hourly ENTSO-E wind, solar and hydro generation with storage pumping, in one read."""
    needed_areas = {area for country in countries for candidate in _candidate_area_sets(country) for area in candidate}
    return _read_entsoe_hourly(
        aggregated_generation_root,
        years=weather_years,
        file_token="AggregatedGenerationPerType_16.1.B_C_r3",
        value_col="ActualGenerationOutput[MW]",
        areas=needed_areas,
        production_types=set(RES_TECHS_BY_PRODUCTION_TYPE) | set(HYDRO_PLANT_TYPE_BY_PRODUCTION_TYPE),
        consumption_col="ActualConsumption[MW]",
    )


def _read_hydro_constraints(path: Path) -> pd.DataFrame:
    """Weekly hydro constraint table of a case, empty if the case has none."""
    required = {"country", "bus", "week", "plant_type", "max_turb_mw"}
    try:
        table = pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()
    if table.empty or not required <= set(table.columns):
        return pd.DataFrame()
    table = table.copy()
    table["country"] = table["country"].astype(str).str.strip()
    table["plant_type"] = table["plant_type"].astype(str).str.strip().str.lower()
    table["week"] = pd.to_numeric(table["week"], errors="coerce").astype("Int64")
    table = table.dropna(subset=["week"]).astype({"week": int})
    table["max_turb_mw"] = pd.to_numeric(table["max_turb_mw"], errors="coerce").fillna(0.0).clip(lower=0.0)
    return table.reset_index(drop=True)


def _hydro_block_mean_generation(
    hourly: pd.DataFrame,
    *,
    weather_years: list[int],
    countries: Iterable[str],
    block_of_hour: Mapping[int, pd.DataFrame],
    min_coverage: float = HYDRO_BLOCK_MIN_COVERAGE,
) -> pd.DataFrame:
    """Observed national hydro output per weather year, week, block and plant type [MW].

    ``block_of_hour[year]`` gives ``week`` and ``block`` of every hour. The
    value is the mean over the observed hours of a block; pumped storage is
    net of its pumping and can be negative. A block with less than
    ``min_coverage`` observed hours takes the mean of the other weather years
    for the same week and block. A plant type that a country never reports
    has no rows.
    """
    columns = ["country", "plant_type", "weather_year", "week", "block", "generation_mw", "observed_share", "source"]
    generation_by_key: dict[tuple[str, str], pd.Series] = {}
    pumping_by_key: dict[tuple[str, str], pd.Series] = {}
    if not hourly.empty:
        for (area, production_type), group in hourly.groupby(["AreaMapCode", "ProductionType"]):
            indexed = group.set_index("dt").sort_index()
            generation_by_key[(str(area), str(production_type))] = indexed["value"].dropna()
            if "consumption" in indexed.columns:
                pumping_by_key[(str(area), str(production_type))] = indexed["consumption"].dropna()

    frames: list[pd.DataFrame] = []
    for country in countries:
        for production_type, plant_type in HYDRO_PLANT_TYPE_BY_PRODUCTION_TYPE.items():
            by_year: dict[int, pd.DataFrame] = {}
            for year in weather_years:
                membership = block_of_hour[int(year)]
                full_index = _full_hourly_index(int(year))
                generation, _sources, _partial = _historical_generation_series(
                    generation_by_key, country, production_type, full_index
                )
                observed = generation.notna()
                output = generation.clip(lower=0.0).fillna(0.0)
                if plant_type == "phs":
                    pumping, _sources, _partial = _historical_generation_series(
                        pumping_by_key, country, production_type, full_index
                    )
                    observed = observed | pumping.notna()
                    output = output - pumping.clip(lower=0.0).fillna(0.0)
                values = membership.assign(output=output.where(observed).reindex(membership.index))
                grouped = values.groupby(["week", "block"])["output"].agg(["mean", "count", "size"])
                grouped["observed_share"] = grouped["count"] / grouped["size"]
                grouped["generation_mw"] = grouped["mean"].where(grouped["observed_share"] >= float(min_coverage))
                by_year[int(year)] = grouped[["generation_mw", "observed_share"]]
            table = pd.concat(by_year, names=["weather_year"])
            if not bool(table["generation_mw"].notna().any()):
                continue
            other_years = table["generation_mw"].groupby(level=["week", "block"]).transform("mean")
            table["source"] = np.where(table["generation_mw"].notna(), "observed", "other_weather_years")
            table["generation_mw"] = table["generation_mw"].fillna(other_years)
            table = table.dropna(subset=["generation_mw"]).reset_index()
            table.insert(0, "plant_type", plant_type)
            table.insert(0, "country", country)
            frames.append(table[columns])
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)


def _hydro_block_limits(
    base: pd.DataFrame,
    observed: pd.DataFrame,
    *,
    weather_years: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turbine limits of one off-peak block from the observed output of that block.

    ``base`` is the weekly hydro constraint table of the case and ``observed``
    the national block means of one block. Each plant type of a country is
    limited to its observed output, shared among its buses by turbine
    capacity. Observed output that a type cannot host (no capacity of that
    type, or more output than capacity) goes to the remaining capacity of the
    other types. Where a country does not report a type it has capacity for,
    its types are pooled: the total observed output is shared by total
    capacity. A country that reports no hydro output takes the capacity
    factor of the reporting countries for the same type, weather year and
    week. Returns the constraint rows per weather year and the national
    diagnostics.
    """
    key_columns = ["country", "plant_type", "week"]
    capacity = (
        base.groupby(key_columns, as_index=False)["max_turb_mw"].sum().rename(columns={"max_turb_mw": "capacity_mw"})
    )
    years = pd.DataFrame({"weather_year": [int(year) for year in weather_years]})
    output = observed.assign(output_mw=observed["generation_mw"].clip(lower=0.0))[
        ["country", "plant_type", "weather_year", "week", "output_mw", "source"]
    ]
    # Outer join: observed output of a type without capacity is still shared out.
    table = capacity.merge(years, how="cross").merge(
        output, on=["country", "plant_type", "weather_year", "week"], how="outer"
    )
    table["capacity_mw"] = table["capacity_mw"].fillna(0.0)
    slot = [table["country"], table["weather_year"], table["week"]]

    def per_slot(values: pd.Series, how: str) -> pd.Series:
        return values.groupby(slot).transform(how)

    def ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
        """Quotient that is zero where the denominator is zero."""
        return (numerator / denominator.where(denominator > 0.0)).fillna(0.0)

    capacity_mw = table["capacity_mw"]
    reported = table["output_mw"].notna()
    output_mw = table["output_mw"].fillna(0.0)
    country_reports = reported.groupby(table["country"]).transform("any")
    pooled = country_reports & per_slot(capacity_mw.gt(0.0) & ~reported, "any")

    # By type: output within the capacity of its type, the rest on the free capacity of the other types.
    hosted = np.minimum(capacity_mw, output_mw)
    headroom = capacity_mw - hosted
    moved = np.minimum(per_slot(output_mw - hosted, "sum"), per_slot(headroom, "sum"))
    by_type = hosted + moved * ratio(headroom, per_slot(headroom, "sum"))
    # Pooled: total output on total capacity.
    by_country = capacity_mw * np.minimum(1.0, ratio(per_slot(output_mw, "sum"), per_slot(capacity_mw, "sum")))
    table["limit_mw"] = np.where(pooled, by_country, by_type)
    table["limit_source"] = np.where(pooled, "pooled_country_output", "observed_type_output")

    # Countries without any report: capacity factor of the reporting ones, else turbine capacity.
    reference = table[country_reports].groupby(["plant_type", "weather_year", "week"])[["limit_mw", "capacity_mw"]].sum()
    reference_factor = (reference["limit_mw"] / reference["capacity_mw"].where(reference["capacity_mw"] > 0.0)).rename(
        "reference_factor"
    )
    table = table.join(reference_factor, on=["plant_type", "weather_year", "week"])
    with_reference = ~country_reports & table["reference_factor"].notna()
    without_reference = ~country_reports & table["reference_factor"].isna()
    table.loc[with_reference, "limit_mw"] = (table["capacity_mw"] * table["reference_factor"])[with_reference]
    table.loc[with_reference, "limit_source"] = "capacity_factor_of_reporting_countries"
    table.loc[without_reference, "limit_mw"] = table.loc[without_reference, "capacity_mw"]
    table.loc[without_reference, "limit_source"] = "turbine_capacity"
    table["factor"] = ratio(table["limit_mw"], table["capacity_mw"]).clip(lower=0.0, upper=1.0)

    limits = base.merge(
        table[["country", "plant_type", "weather_year", "week", "factor", "limit_source"]],
        on=key_columns,
        how="inner",
    )
    limits["max_turb_mw"] = limits["max_turb_mw"] * limits["factor"]
    if "installed_turb_mw" in limits.columns and "max_turb_pu" in limits.columns:
        installed = pd.to_numeric(limits["installed_turb_mw"], errors="coerce").fillna(0.0)
        limits["max_turb_pu"] = ratio(limits["max_turb_mw"], installed)
    limits["allocation_rule"] = "entsoe_block_mean_" + limits["limit_source"].astype(str)
    limits["weather_year"] = limits["weather_year"].astype(int)
    limits = limits.drop(columns=["factor", "limit_source"])

    diagnostics = (
        table.rename(columns={"output_mw": "observed_output_mw", "source": "observation"})[
            [
                "country",
                "plant_type",
                "weather_year",
                "week",
                "capacity_mw",
                "observed_output_mw",
                "observation",
                "limit_mw",
                "limit_source",
            ]
        ]
        .sort_values(["country", "plant_type", "weather_year", "week"])
        .reset_index(drop=True)
    )
    return limits, diagnostics


def write_load_block_inputs(
    *,
    input_root: Path,
    target_year: int,
    model_name: str,
    load_root: Path,
    aggregated_generation_root: Path,
    weather_years: list[int],
    model_countries: list[str],
    load_shares: pd.DataFrame,
    shares: Sequence[float],
    res_generation_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Write load and renewable inputs at the representative hours of the load blocks.

    Each week is ranked by system residual load (load minus wind and solar)
    and cut into blocks by ``shares``; ``load_blocks.select_block_hours``
    picks one hour per block. Block 1 is the adequacy block: it keeps the
    weekly snapshot the case was prepared with, so its files are not written
    again and single-snapshot results stay comparable. Blocks 2.. get their
    own load and renewable files and are listed in the manifest that the
    solver driver reads.
    """
    shares = normalize_block_shares(shares)
    if len(shares) < 2:
        raise ValueError("Load blocks need at least two shares; one block is the single-snapshot case.")
    year_tag = f"target_year_{int(target_year)}"
    load_dir = input_root / "load" / year_tag / model_name
    prepared = pd.read_csv(load_dir / LOAD_FILE_NAME, usecols=["weather_year", "week", "timestamp"]).drop_duplicates()
    if prepared.duplicated(["weather_year", "week"]).any():
        raise ValueError(
            "Load blocks need one common snapshot hour per week, but the prepared load file samples the "
            "countries at different hours. Prepare the case with --common-system-peak-hours first."
        )
    adequacy_hour = {
        (int(row.weather_year), int(row.week)): pd.Timestamp(row.timestamp).tz_convert("UTC").floor("h")
        for row in prepared.itertuples(index=False)
    }

    series_by_year, _quality_rows, _read_diag = _hourly_country_load(
        load_root=load_root,
        weather_years=weather_years,
        model_countries=model_countries,
        load_shares=load_shares,
    )
    generation, generation_diag = _read_entsoe_block_generation(
        aggregated_generation_root, weather_years=weather_years, countries=model_countries
    )
    if generation.empty:
        res_hourly = hydro_hourly = generation
    else:
        is_res = generation["ProductionType"].astype(str).isin(set(RES_TECHS_BY_PRODUCTION_TYPE))
        res_hourly = (
            generation.loc[is_res & generation["value"].notna()]
            .drop(columns="consumption", errors="ignore")
            .reset_index(drop=True)
        )
        hydro_hourly = generation.loc[~is_res].reset_index(drop=True)
    entsoe_hourly = (res_hourly, generation_diag)
    system_res = _system_hourly_res_generation(res_hourly, weather_years=weather_years, countries=model_countries)

    schedule_rows: list[dict[str, Any]] = []
    block_hours: dict[int, dict[int, dict[int, pd.Timestamp]]] = {
        block: {int(year): {} for year in weather_years} for block in range(2, len(shares) + 1)
    }
    block_of_hour: dict[int, pd.DataFrame] = {}
    for year in weather_years:
        system_load = _system_hourly_load(series_by_year[int(year)])
        residual = system_load.sub(system_res[int(year)], fill_value=0.0)
        memberships: list[pd.DataFrame] = []
        for period in _week_periods(int(year)):
            window = residual[(residual.index >= period.start) & (residual.index < period.end)]
            memberships.append(block_of_each_hour(window, shares=shares).to_frame("block").assign(week=int(period.week)))
            for chosen in select_block_hours(window, shares=shares):
                timestamp = pd.Timestamp(chosen.timestamp)
                representative = "block hour"
                if chosen.block == 1:
                    timestamp = adequacy_hour.get((int(year), int(period.week)), timestamp)
                    representative = "prepared weekly snapshot"
                else:
                    block_hours[chosen.block][int(year)][int(period.week)] = timestamp
                schedule_rows.append(
                    {
                        "weather_year": int(year),
                        "week": int(period.week),
                        "block": int(chosen.block),
                        "timestamp": timestamp.isoformat().replace("+00:00", "Z"),
                        "representative": representative,
                        "hours_in_week": int(chosen.hours),
                        "system_load_mw": float(system_load.get(timestamp, np.nan)),
                        "system_residual_load_mw": float(residual.get(timestamp, np.nan)),
                        "block_mean_residual_load_mw": float(chosen.block_mean_residual_load),
                    }
                )
        block_of_hour[int(year)] = pd.concat(memberships)

    hydro_dir = input_root / "hydro" / year_tag / model_name
    hydro_base = _read_hydro_constraints(hydro_dir / HYDRO_CONSTRAINTS_FILE_NAME)
    if hydro_base.empty:
        print(
            f"[WARN] No hydro constraint table in {hydro_dir}; the load blocks get no hydro limits "
            "and hydro stays at turbine capacity in every block.",
            flush=True,
        )
        hydro_observed = pd.DataFrame()
    else:
        hydro_observed = _hydro_block_mean_generation(
            hydro_hourly, weather_years=weather_years, countries=model_countries, block_of_hour=block_of_hour
        )
    hydro_diagnostics: list[pd.DataFrame] = []
    if not hydro_base.empty:
        # The adequacy block keeps turbine capacity; its observed output is listed for comparison only.
        _unused, peak_diagnostics = _hydro_block_limits(
            hydro_base, hydro_observed[hydro_observed["block"].eq(1)], weather_years=weather_years
        )
        hydro_diagnostics.append(
            peak_diagnostics.assign(
                limit_mw=peak_diagnostics["capacity_mw"], limit_source="adequacy_block_turbine_capacity", block=1
            )
        )

    manifest_path = input_root / load_block_manifest_path(year=int(target_year), model_name=model_name)
    block_root = manifest_path.parent
    block_root.mkdir(parents=True, exist_ok=True)
    nominal_hours = nominal_block_hours(shares)
    blocks: list[dict[str, Any]] = [
        {"block": 1, "hours": float(nominal_hours[0]), "representative": "prepared weekly snapshot", "files": {}}
    ]
    for block in range(2, len(shares) + 1):
        load_rows: list[dict[str, Any]] = []
        for year in weather_years:
            load_rows.extend(
                _common_peak_load_rows(
                    series_by_year[int(year)], load_shares, int(year), timestamps=block_hours[block][int(year)]
                )
            )
        block_load = pd.DataFrame(load_rows)
        block_load_dir = block_root / f"block_{block:02d}"
        block_load_dir.mkdir(parents=True, exist_ok=True)
        block_load.to_csv(block_load_dir / LOAD_FILE_NAME, index=False)
        block_res_dir = (
            input_root / "renewables" / year_tag / model_name / ACTUAL_RES_DIRNAME / LOAD_BLOCK_DIRNAME / f"block_{block:02d}"
        )
        write_res_generation(
            load_output=block_load,
            output_dir=block_res_dir,
            input_root=input_root,
            model_name=model_name,
            aggregated_generation_root=aggregated_generation_root,
            weather_years=weather_years,
            load_shares=load_shares,
            target_year=int(target_year),
            entsoe_hourly=entsoe_hourly,
            **res_generation_kwargs,
        )
        block_files = {
            "DIRECT_LOAD": (block_load_dir / LOAD_FILE_NAME).relative_to(input_root).as_posix(),
            "DIRECT_RES": (block_res_dir / "disaggregated_res_country_bus.csv").relative_to(input_root).as_posix(),
        }
        if not hydro_base.empty:
            hydro_limits, diagnostics = _hydro_block_limits(
                hydro_base,
                hydro_observed[hydro_observed["block"].eq(block)],
                weather_years=weather_years,
            )
            block_hydro_dir = hydro_dir / LOAD_BLOCK_DIRNAME / f"block_{block:02d}"
            block_hydro_dir.mkdir(parents=True, exist_ok=True)
            hydro_limits.to_csv(block_hydro_dir / HYDRO_CONSTRAINTS_FILE_NAME, index=False)
            hydro_diagnostics.append(diagnostics.assign(block=int(block)))
            block_files["DIRECT_HYDRO_CONSTRAINTS"] = (
                (block_hydro_dir / HYDRO_CONSTRAINTS_FILE_NAME).relative_to(input_root).as_posix()
            )
        blocks.append(
            {
                "block": block,
                "hours": float(nominal_hours[block - 1]),
                "representative": "hour closest to the block mean of system residual load",
                "files": block_files,
            }
        )
    pd.DataFrame(schedule_rows).to_csv(block_root / "load_block_hours.csv", sep=";", index=False)
    if hydro_diagnostics:
        pd.concat(hydro_diagnostics, ignore_index=True).to_csv(block_root / "hydro_block_output.csv", sep=";", index=False)
    manifest = {
        "schema_version": 1,
        "target_year": int(target_year),
        "model_name": model_name,
        "weather_years": [int(year) for year in weather_years],
        "shares": [float(share) for share in shares],
        "ranking": "system residual load: ENTSO-E actual total load minus actual wind and solar generation",
        "hydro_limits": (
            "blocks 2..: ENTSO-E actual hydro generation, mean over the hours of the block, pumped storage net of pumping"
            if not hydro_base.empty
            else "none: turbine capacity in every block"
        ),
        "adequacy_block": 1,
        "blocks": blocks,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def write_res_generation(
    *,
    allocations: pd.DataFrame,
    load_output: pd.DataFrame,
    output_dir: Path,
    input_root: Path,
    model_name: str,
    aggregated_generation_root: Path,
    installed_capacity_csv: Path,
    weather_years: list[int],
    use_cf_source: bool,
    load_shares: pd.DataFrame,
    target_year: int,
    res_capacity_allocation_mode: str,
    entsoe_hourly: tuple[pd.DataFrame, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Write renewable generation per bus at the hours of ``load_output``.

    ``entsoe_hourly`` passes an earlier ``_read_entsoe_res_generation`` result;
    the load-block writer samples several hours from one read.
    """
    jrc_res_cap = (
        allocations[allocations["resource"].eq("res")]
        .groupby(["country", "bus_id", "res_tech"], as_index=False)["capacity_mw"]
        .sum()
        .rename(columns={"res_tech": "technology", "capacity_mw": "bus_installed_capacity_mw"})
    )
    if jrc_res_cap.empty:
        out = pd.DataFrame()
        output_dir.mkdir(parents=True, exist_ok=True)
        out.to_csv(output_dir / "disaggregated_res_country_bus.csv", index=False)
        return out

    countries = sorted(set(jrc_res_cap["country"].astype(str)) | set(load_shares["country"].astype(str)))
    entsoe_targets = _load_entsoe_res_capacity_targets(
        installed_capacity_csv,
        target_year=int(target_year),
        countries=countries,
    )
    source_capacity_basis = _load_source_res_capacity_basis(input_root, target_year, model_name)
    res_cap, capacity_diag = _apply_entsoe_res_capacity_targets(
        jrc_res_cap=jrc_res_cap,
        entsoe_targets=entsoe_targets,
        source_basis=source_capacity_basis,
        load_shares=load_shares,
        allocation_mode=str(res_capacity_allocation_mode),
        rooftop_shares=_load_tyndp_rooftop_shares(input_root, target_year, model_name),
    )
    countries = sorted(res_cap["country"].unique())
    hourly, read_diag = entsoe_hourly or _read_entsoe_res_generation(
        aggregated_generation_root, weather_years=weather_years, countries=countries
    )
    hourly_by_key = {
        (str(area), str(ptype)): group.set_index("dt")["value"].sort_index()
        for (area, ptype), group in hourly.groupby(["AreaMapCode", "ProductionType"])
    }
    cf_source = _load_historical_bus_cf_basis(input_root, target_year, model_name) if use_cf_source else pd.DataFrame()
    hourly_basis = "hour" in cf_source.columns
    cf_lookup: dict[tuple[str, str, str, int, int], float] = {}
    country_week_cf_lookup: dict[tuple[str, str, int, int], float] = {}
    technology_week_cf_lookup: dict[tuple[str, int, int], float] = {}
    if not cf_source.empty:
        if not hourly_basis:
            cf_source = cf_source.assign(hour=-1)
        cf_lookup = {
            (str(row.technology), str(row.country), str(row.bus), int(row.week), int(row.hour)): float(row.basis_bus_cf)
            for row in cf_source.itertuples(index=False)
        }
        country_week_cf_lookup = {
            (str(row.technology), str(row.country), int(row.week), int(row.hour)): float(row.basis_bus_cf)
            for row in cf_source.groupby(["technology", "country", "week", "hour"], as_index=False)["basis_bus_cf"].mean().itertuples(index=False)
        }
        technology_week_cf_lookup = {
            (str(row.technology), int(row.week), int(row.hour)): float(row.basis_bus_cf)
            for row in cf_source.groupby(["technology", "week", "hour"], as_index=False)["basis_bus_cf"].mean().itertuples(index=False)
        }

    load_peaks = (
        load_output[["country", "weather_year", "week", "timestamp"]]
        .drop_duplicates()
        .assign(timestamp=lambda df: pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dt.floor("h"))
    )
    rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    for year in weather_years:
        full_index = pd.date_range(f"{int(year)}-01-01 00:00:00Z", f"{int(year)}-12-31 23:00:00Z", freq="1h")
        for country in countries:
            for prod_type, technologies in RES_TECHS_BY_PRODUCTION_TYPE.items():
                # All technologies of one ENTSO-E type share its national generation.
                tech_caps = res_cap[res_cap["country"].eq(country) & res_cap["technology"].isin(technologies)].copy()
                if tech_caps.empty:
                    continue
                total_cap = float(tech_caps["bus_installed_capacity_mw"].sum())
                if total_cap <= 0.0:
                    continue
                raw_generation, generation_sources, partial_hours = _historical_generation_series(
                    hourly_by_key, country, prod_type, full_index)
                selected = sorted({area for item in generation_sources if item for area in item.split(",")})
                observed_hours = int(raw_generation.notna().sum())
                combined, missing_before, missing_after = _fill_hourly_series(raw_generation, full_index)
                has_observed_generation = observed_hours > 0
                peaks = load_peaks[
                    load_peaks["country"].eq(country)
                    & load_peaks["weather_year"].eq(int(year))
                ].copy()
                for peak in peaks.itertuples(index=False):
                    week = int(peak.week)
                    ts = peak.timestamp
                    hour_key = int(ts.hour) if hourly_basis and pd.notna(ts) else -1
                    actual_national_gen = float(combined.get(ts, 0.0)) if pd.notna(ts) else 0.0
                    actual_national_gen = max(0.0, min(actual_national_gen, total_cap))
                    raw_values: list[float] = []
                    n_bus_basis = 0
                    n_basis = 0
                    for cap in tech_caps.itertuples(index=False):
                        cap_mw = float(cap.bus_installed_capacity_mw)
                        technology = str(cap.technology)
                        cf = cf_lookup.get((technology, country, str(cap.bus_id), week, hour_key))
                        has_bus_basis = cf is not None and math.isfinite(float(cf))
                        if not has_bus_basis:
                            cf = country_week_cf_lookup.get((technology, country, week, hour_key))
                        if cf is None or not math.isfinite(float(cf)):
                            cf = technology_week_cf_lookup.get((technology, week, hour_key))
                        if cf is None or not math.isfinite(cf):
                            raw_values.append(cap_mw if has_observed_generation else 0.0)
                        else:
                            raw_values.append(max(0.0, float(cf)) * cap_mw)
                            n_basis += 1
                            if has_bus_basis:
                                n_bus_basis += 1
                    raw_total = float(sum(raw_values))
                    if has_observed_generation:
                        national_gen = actual_national_gen
                        distribution_mode = (
                            "historical_1982_2016_bus_cf_mean_scaled_to_entsoe_actual"
                            if n_basis > 0
                            else "capacity_share_entsoe_actual"
                        )
                    else:
                        national_gen = max(0.0, min(raw_total, total_cap))
                        distribution_mode = (
                            "historical_1982_2016_bus_cf_mean_no_entsoe_actual_generation"
                            if n_basis > 0
                            else "zero_no_entsoe_actual_generation_no_historical_basis"
                        )
                    if raw_total <= 0.0:
                        raw_values = tech_caps["bus_installed_capacity_mw"].astype(float).tolist()
                        raw_total = float(sum(raw_values))
                    capacities = tech_caps["bus_installed_capacity_mw"].astype(float).tolist()
                    scaled_values = _allocate_generation_capped(raw_values, capacities, national_gen)
                    for cap, raw, scaled in zip(tech_caps.itertuples(index=False), raw_values, scaled_values):
                        bus_cf = scaled / float(cap.bus_installed_capacity_mw) if float(cap.bus_installed_capacity_mw) > 0.0 else 0.0
                        rows.append(
                            {
                                "technology": str(cap.technology),
                                "country": country,
                                "country_label": country,
                                "source_countries": str(generation_sources.get(ts, "")) or ",".join(selected),
                                "bus": str(cap.bus_id),
                                "timestamp": ts.isoformat().replace("+00:00", "Z") if pd.notna(ts) else "",
                                "weather_year": int(year),
                                "week": week,
                                "national_generation_mw": national_gen,
                                "bus_installed_capacity_mw": float(cap.bus_installed_capacity_mw),
                                "capacity_source": str(getattr(cap, "capacity_source", "")),
                                "bus_cf": bus_cf,
                                "raw_bus_generation_mw": raw,
                                "scale_factor": scaled / raw if float(raw) > 0.0 else 0.0,
                                "scaled_bus_generation_mw": scaled,
                                "fallback_required": n_bus_basis < len(tech_caps),
                                "entsoe_generation_observed": bool(has_observed_generation),
                                "distribution_mode": distribution_mode,
                            }
                        )
                diag_rows.append(
                    {
                        "weather_year": int(year),
                        "country": country,
                        "production_type": prod_type,
                        "technology": ",".join(sorted(set(tech_caps["technology"].astype(str)))),
                        "source_areas": ",".join(selected),
                        "missing_hours_before_fill": missing_before,
                        "missing_hours_after_fill": missing_after,
                        "observed_generation_hours": observed_hours,
                        "partial_area_coverage_hours": partial_hours,
                        "generation_area_selection": "hourly_observations_before_gap_fill",
                        "generation_source_hours": json.dumps(generation_sources[generation_sources.ne("")].value_counts().to_dict(), sort_keys=True),
                        "installed_capacity_mw": total_cap,
                        "historical_basis_bus_count": int(
                            sum(
                                1
                                for cap in tech_caps.itertuples(index=False)
                                if (str(cap.technology), country, str(cap.bus_id), 1) in cf_lookup
                            )
                        ),
                    }
                )
    out = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_dir / "disaggregated_res_country_bus.csv", index=False)
    res_cap.to_csv(output_dir / "res_capacity_country_bus_actual_2025.csv", sep=";", index=False)
    capacity_diag.to_csv(output_dir / "res_capacity_entsoe_jrc_comparison.csv", sep=";", index=False)
    pd.DataFrame(diag_rows).to_csv(output_dir / "res_generation_scaling_diagnostics.csv", sep=";", index=False)
    read_diag.to_csv(output_dir / "entsoe_aggregated_generation_read_diagnostics.csv", sep=";", index=False)
    return out


def write_weather_weights(input_root: Path, target_year: int, weather_years: list[int]) -> Path:
    """Assign equal probability to the historical weather years in the observed case."""
    out_dir = (
        input_root
        / "weather_year_reduction"
        / f"target_year_{int(target_year)}"
        / f"historical_{min(weather_years)}_{max(weather_years)}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    weight = 1.0 / float(len(weather_years)) if weather_years else 0.0
    out = pd.DataFrame({"year": [int(y) for y in weather_years], "weight": [weight] * len(weather_years)})
    path = out_dir / f"weatherYears_weights_actual_load_{min(weather_years)}_{max(weather_years)}.csv"
    if path.exists():
        try:
            has_utf8_bom = path.read_bytes()[:3] == b"\xef\xbb\xbf"
            existing = pd.read_csv(path, sep=";")
            original_columns = [str(col) for col in existing.columns]
            existing = existing.rename(columns=_strip_column_name)
            existing_years = sorted(pd.to_numeric(existing.get("year"), errors="coerce").dropna().astype(int).tolist())
            normalized_columns = [str(col) for col in existing.columns]
            if (
                existing_years == sorted(int(y) for y in weather_years)
                and original_columns == normalized_columns
                and not has_utf8_bom
            ):
                return path
        except (OSError, UnicodeError, pd.errors.ParserError, TypeError, ValueError) as exc:
            print(f"[WARN] Rewriting unreadable weather-year weights file {path}: {exc}", flush=True)
    tmp = path.with_name(f"{path.name}.tmp")
    out.to_csv(tmp, sep=";", index=False, encoding="utf-8")
    tmp.replace(path)
    return path


def write_frequency_reserves(
    input_root: Path,
    target_year: int,
    countries: Iterable[str],
    scenario: str,
    *,
    mode: str,
    source_year: int,
) -> Path:
    """Write the country reserve requirements used alongside demand in the observed case."""
    path = input_root / f"frequency_reserves_{int(target_year)}_tyndp2024.csv"
    model_countries = sorted({_norm_country(country) for country in countries})
    if str(mode) == "tyndp-source-year":
        source_path = input_root / f"frequency_reserves_{int(source_year)}_tyndp2024.csv"
        if not source_path.exists():
            raise FileNotFoundError(f"Missing source-year frequency reserve file: {source_path}")
        source = _read_csv_auto(source_path)
        req = {"country", "fr"}
        missing = req - set(source.columns)
        if missing:
            raise KeyError(f"{source_path.name} missing columns: {sorted(missing)}")
        source = source.copy()
        source["country"] = source["country"].map(_model_country)
        if "scenario" in source.columns:
            source = source[source["scenario"].astype(str).eq(str(scenario))].copy()
        source["scenario"] = str(scenario)
        source["year"] = int(target_year)
        for col in ["fcr_mw", "frr_mw", "fr"]:
            if col in source.columns:
                source[col] = pd.to_numeric(source[col], errors="coerce").fillna(0.0)
        agg_cols = [col for col in ["fcr_mw", "frr_mw", "fr"] if col in source.columns]
        out = source.groupby(["country", "year", "scenario"], as_index=False)[agg_cols].sum()
        missing_rows = [
            {"country": country, "year": int(target_year), "scenario": str(scenario), **{col: 0.0 for col in agg_cols}}
            for country in model_countries
            if country not in set(out["country"].astype(str))
        ]
        if missing_rows:
            out = pd.concat([out, pd.DataFrame(missing_rows)], ignore_index=True)
        out = out[out["country"].isin(model_countries)].sort_values("country")
    else:
        out = pd.DataFrame(
            [{"country": country, "year": int(target_year), "scenario": scenario, "fr": 0.0} for country in model_countries]
        )
    out.to_csv(path, sep=";", index=False)
    return path


def _profile_source_paths(args: argparse.Namespace, model_name: str) -> dict[str, Path]:
    """Return the immutable inputs whose weekly profiles this script reuses."""
    input_root = Path(getattr(args, "profile_source_root", None) or args.input_root)
    year = int(args.profile_source_year)
    paths = {
        "hydro": _source_hydro_profile_path(input_root, year, model_name),
        "other_res": _source_availability_path(input_root, year, model_name, "other_res"),
    }
    if args.other_nonres_mode == "availability":
        paths["other_nonres"] = _source_availability_path(input_root, year, model_name, "other_nonres")
    return paths


def _load_block_shares(args: argparse.Namespace) -> tuple[float, ...]:
    """Block shares of a run: explicit shares, or the default for three blocks."""
    n_blocks = int(getattr(args, "load_blocks", 0) or 0)
    shares = getattr(args, "load_block_shares", None)
    if shares is None:
        if n_blocks != len(DEFAULT_LOAD_BLOCK_SHARES):
            raise ValueError(
                f"--load-blocks {n_blocks} needs --load-block-shares; only "
                f"{len(DEFAULT_LOAD_BLOCK_SHARES)} blocks have default shares."
            )
        return tuple(DEFAULT_LOAD_BLOCK_SHARES)
    if len(shares) != n_blocks:
        raise ValueError(f"--load-block-shares gives {len(shares)} shares for --load-blocks {n_blocks}.")
    return normalize_block_shares(shares)


def build_for_model(args: argparse.Namespace, model_name: str, weights_path: Path) -> dict[str, Any]:
    """Prepare the requested input domains on one specific reduced 2025 network."""
    input_root = Path(args.input_root)
    profile_input_root = Path(getattr(args, "profile_source_root", None) or input_root)
    buses, clusters = _load_model_buses(input_root, args.target_year, model_name)
    model_countries = sorted(buses["country"].map(_norm_country).unique())
    excluded_sources = _load_excluded_countries(input_root, args.target_year, model_name)
    plants, clean_diag = _load_clean_jrc(
        Path(args.plants_csv),
        target_year=args.target_year,
        model_countries=set(model_countries),
        excluded_sources=excluded_sources,
    )
    load_shares = _load_load_shares(input_root, args.target_year, model_name, buses)
    thermal_cost_model = str(getattr(args, "thermal_cost_model", "flat"))
    if thermal_cost_model not in THERMAL_COST_MODELS:
        raise ValueError(f"Unknown thermal cost model {thermal_cost_model!r}; use one of {THERMAL_COST_MODELS}.")
    cost_classes: ThermalCostClassInputs | None = None
    if thermal_cost_model == "eraa_age_classes":
        # Read here, so that a missing source table fails before any output is written.
        cost_classes = load_thermal_cost_class_inputs(
            eraa_class_table=Path(args.eraa_class_table),
            tyndp_class_capacity=Path(args.tyndp_class_capacity),
            tyndp_fuel_prices=Path(args.tyndp_fuel_prices),
            model_country=_model_country,
        )
    allocations, mapping_diag = build_plant_allocations(
        plants=plants,
        input_root=input_root,
        grid_year=args.target_year,
        model_name=model_name,
        buses=buses,
        clusters=clusters,
        load_shares=load_shares,
        keep_commissioning_year=cost_classes is not None,
    )
    allocations, phs_clean_diag, phs_country_diag, phs_bus_diag = reconcile_storage_phs_allocations(
        allocations=allocations,
        storage_csv=Path(args.bess_storage_csv),
        target_year=args.target_year,
        model_countries=set(model_countries),
        excluded_sources=excluded_sources,
        clusters=clusters,
        load_shares=load_shares,
    )
    unknown_buses = sorted(set(allocations["bus_id"].astype(str)) - set(buses["bus_id"].astype(str)))
    if unknown_buses:
        raise ValueError(f"Plant allocations reference buses absent from the exported network: {unknown_buses}")
    powerplants_base = input_root / "powerplants" / f"target_year_{int(args.target_year)}" / model_name
    thermal_file_stem = thermal_units_file_stem(thermal_cost_model)

    def write_model_thermal_units() -> pd.DataFrame:
        return write_thermal_units(
            allocations,
            powerplants_base / "thermal",
            min_unit_mw=float(args.min_unit_mw),
            maintain_other_nonres=args.other_nonres_mode == "maintenance",
            cost_classes=cost_classes,
            # Class shares of the model's own countries; the TYNDP table also lists non-European nodes.
            class_share_countries=model_countries,
            class_ranking=str(getattr(args, "thermal_class_ranking", "europe")),
            file_stem=thermal_file_stem,
        )

    def write_model_load_blocks() -> dict[str, Any]:
        return write_load_block_inputs(
            input_root=input_root,
            target_year=int(args.target_year),
            model_name=model_name,
            load_root=Path(args.load_root),
            aggregated_generation_root=Path(args.aggregated_generation_root),
            weather_years=args.weather_years,
            model_countries=model_countries,
            load_shares=load_shares,
            shares=_load_block_shares(args),
            res_generation_kwargs={
                "allocations": allocations,
                "installed_capacity_csv": Path(args.installed_capacity_csv),
                "use_cf_source": not args.disable_res_cf_source,
                "res_capacity_allocation_mode": str(args.res_capacity_allocation_mode),
            },
        )

    if str(getattr(args, "only", "all")) == "load-blocks":
        # Adds the block files to a prepared case; block 1 is the prepared snapshot.
        block_manifest = write_model_load_blocks()
        return {
            "model_name": model_name,
            "only": "load-blocks",
            "summary": {
                "load_blocks": len(block_manifest["blocks"]),
                "block_hours": [block["hours"] for block in block_manifest["blocks"]],
            },
        }
    if str(getattr(args, "only", "all")) == "thermal-units":
        # Leaves every other input of the case as it is on disk.
        thermal_units = write_model_thermal_units()
        return {
            "model_name": model_name,
            "only": "thermal-units",
            "thermal_units_file": str(powerplants_base / "thermal" / f"{thermal_file_stem}.csv"),
            "summary": {
                "thermal_units": int(len(thermal_units)),
                "thermal_cost_model": thermal_cost_model,
                "distinct_marginal_costs": int(thermal_units["marginal_cost_eur_mwh"].round(4).nunique())
                if not thermal_units.empty
                else 0,
            },
        }
    profile_sources = _profile_source_paths(args, model_name)
    missing_profiles = [str(path) for path in profile_sources.values() if not path.exists()]
    if missing_profiles:
        raise FileNotFoundError(
            f"Missing weekly profiles of the {args.profile_source_year} maintenance case {model_name}: "
            f"{missing_profiles}. Run the network_disaggregation maintenance allocations of that year "
            "first or choose another --profile-source-year."
        )
    # Fail on a missing RES basis before any output is written.
    res_basis_files = ["res_capacity_cells.nc", "res_capacity_country_summary.csv"]
    if not args.disable_res_cf_source:
        res_basis_files.append("disaggregated_res_country_bus.csv")
    for filename in res_basis_files:
        _producer_res_file(input_root, args.target_year, model_name, filename)

    bess_dir = input_root / "bess" / f"target_year_{int(args.target_year)}" / model_name
    bess_cap, _ = write_bess_inputs(
        storage_csv=Path(args.bess_storage_csv) if not args.disable_bess else Path("__disabled_bess_source__"),
        output_dir=bess_dir,
        target_year=args.target_year,
        scenario=args.scenario,
        model_countries=set(model_countries),
        excluded_sources=excluded_sources,
        clusters=clusters,
        load_shares=load_shares,
    )

    dsr_dir = input_root / "dsr" / f"target_year_{int(args.target_year)}" / model_name
    write_empty_dsr_inputs(dsr_dir, target_year=args.target_year, scenario=args.scenario)

    thermal_units = write_model_thermal_units()
    other_res_cap = write_country_bus_capacity(
        allocations,
        powerplants_base / "other_res",
        target_year=args.target_year,
        scenario=args.scenario,
        resource="other_res",
    )
    write_mean_source_availability(
        other_res_cap,
        powerplants_base / "other_res",
        input_root=profile_input_root,
        profile_source_year=args.profile_source_year,
        model_name=model_name,
        target_year=args.target_year,
        weather_years=args.weather_years,
        resource="other_res",
    )
    if args.other_nonres_mode == "availability":
        other_nonres_cap = write_country_bus_capacity(
            allocations,
            powerplants_base / "other_nonres",
            target_year=args.target_year,
            scenario=args.scenario,
            resource="other_nonres",
        )
        write_mean_source_availability(
            other_nonres_cap,
            powerplants_base / "other_nonres",
            input_root=profile_input_root,
            profile_source_year=args.profile_source_year,
            model_name=model_name,
            target_year=args.target_year,
            weather_years=args.weather_years,
            resource="other_nonres",
        )
    else:
        other_nonres_cap = pd.DataFrame()
        write_empty_country_bus_resource(
            powerplants_base / "other_nonres",
            resource="other_nonres",
        )

    hydro_dir = input_root / "hydro" / f"target_year_{int(args.target_year)}" / model_name
    write_hydro_inputs(
        allocations,
        hydro_dir,
        target_year=args.target_year,
        profile_source_year=args.profile_source_year,
        model_name=model_name,
        input_root=profile_input_root,
    )

    load_dir = input_root / "load" / f"target_year_{int(args.target_year)}" / model_name
    load_output, load_quality = build_load_outputs(
        load_root=Path(args.load_root),
        weather_years=args.weather_years,
        model_countries=model_countries,
        load_shares=load_shares,
        output_dir=load_dir,
        common_system_peak_hours=bool(getattr(args, "common_system_peak_hours", False)),
    )

    res_dir = (
        input_root
        / "renewables"
        / f"target_year_{int(args.target_year)}"
        / model_name
        / ACTUAL_RES_DIRNAME
        / "disaggregated"
    )
    res_output = write_res_generation(
        allocations=allocations,
        load_output=load_output,
        output_dir=res_dir,
        input_root=input_root,
        model_name=model_name,
        aggregated_generation_root=Path(args.aggregated_generation_root),
        installed_capacity_csv=Path(args.installed_capacity_csv),
        weather_years=args.weather_years,
        use_cf_source=not args.disable_res_cf_source,
        load_shares=load_shares,
        target_year=args.target_year,
        res_capacity_allocation_mode=str(args.res_capacity_allocation_mode),
    )
    if int(getattr(args, "load_blocks", 0) or 0) > 0:
        write_model_load_blocks()

    diag_dir = input_root / "diagnostics" / f"actual_{int(args.target_year)}" / model_name
    diag_dir.mkdir(parents=True, exist_ok=True)
    clean_diag.to_csv(diag_dir / "jrc_cleaning_summary.csv", sep=";", index=False)
    allocations.to_csv(diag_dir / "jrc_bus_allocations.csv", sep=";", index=False)
    mapping_diag.to_csv(diag_dir / "jrc_mapping_summary.csv", sep=";", index=False)
    phs_clean_diag.to_csv(diag_dir / "jrc_storage_phs_cleaning_summary.csv", sep=";", index=False)
    phs_country_diag.to_csv(diag_dir / "jrc_storage_phs_reconcile_country.csv", sep=";", index=False)
    phs_bus_diag.to_csv(diag_dir / "jrc_storage_phs_reconcile_bus.csv", sep=";", index=False)
    (
        allocations.groupby(["country", "resource", "fuel_code", "tech_norm"], dropna=False)["capacity_mw"]
        .agg(["count", "sum"])
        .reset_index()
        .rename(columns={"count": "rows", "sum": "capacity_mw"})
        .to_csv(diag_dir / "jrc_category_capacity_summary.csv", sep=";", index=False)
    )
    manifest = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "target_year": int(args.target_year),
        "profile_source_year": int(args.profile_source_year),
        "profile_source_root": str(profile_input_root),
        "model_name": model_name,
        "weather_years": [int(y) for y in args.weather_years],
        "plants_csv": str(args.plants_csv),
        "load_root": str(args.load_root),
        "aggregated_generation_root": str(args.aggregated_generation_root),
        "installed_capacity_csv": str(args.installed_capacity_csv),
        "load_shares_csv": str(load_dir / LOAD_SHARES_FILENAME),
        "res_capacity_cells_nc": str(
            _producer_res_file(input_root, args.target_year, model_name, "res_capacity_cells.nc")
        ),
        "profile_sources": {key: str(path) for key, path in profile_sources.items()},
        "bess_storage_csv": "" if args.disable_bess else str(args.bess_storage_csv),
        "weights_file": str(weights_path),
        "fr_file": str(input_root / f"frequency_reserves_{int(args.target_year)}_tyndp2024.csv"),
        "settings": {
            "min_unit_mw": float(args.min_unit_mw),
            "other_nonres_mode": str(args.other_nonres_mode),
            "frequency_reserve_mode": str(args.frequency_reserve_mode),
            "res_capacity_allocation_mode": str(args.res_capacity_allocation_mode),
            "disable_res_cf_source": bool(args.disable_res_cf_source),
            "disable_bess": bool(args.disable_bess),
            "common_system_peak_hours": bool(getattr(args, "common_system_peak_hours", False)),
        },
        "outputs": {
            "bess": str(bess_dir / "bess_capacity_country_bus.csv"),
            "dsr_capacity": str(dsr_dir / "dsr_capacity_country_bus.csv"),
            "dsr_availability": str(dsr_dir / "dsr_availability_country_bus_weekly.csv"),
            "thermal_units": str(powerplants_base / "thermal" / f"{thermal_file_stem}.csv"),
            "other_res_capacity": str(powerplants_base / "other_res" / "other_res_capacity_country_bus.csv"),
            "other_nonres_capacity": str(powerplants_base / "other_nonres" / "other_nonres_capacity_country_bus.csv"),
            "load": str(load_dir / "disaggregated_load_country_bus_load_pop40_gdp60.csv"),
            "res": str(res_dir / "disaggregated_res_country_bus.csv"),
            "hydro_capacities": str(hydro_dir / "disaggregated_hydro_bus_capacities.csv"),
            "hydro_constraints": str(hydro_dir / "disaggregated_hydro_bus_constraints_weekly.csv"),
            "jrc_storage_phs_reconcile_country": str(diag_dir / "jrc_storage_phs_reconcile_country.csv"),
            "jrc_storage_phs_reconcile_bus": str(diag_dir / "jrc_storage_phs_reconcile_bus.csv"),
        },
        "summary": {
            "jrc_active_capacity_mw": float(allocations["capacity_mw"].sum()),
            "storage_phs_added_turbine_mw": float(phs_country_diag["added_turbine_mw"].sum()) if not phs_country_diag.empty else 0.0,
            "storage_phs_added_pump_mw": float(phs_country_diag["added_pump_mw"].sum()) if not phs_country_diag.empty else 0.0,
            "storage_phs_added_storage_mwh": float(phs_country_diag["added_storage_mwh"].sum()) if not phs_country_diag.empty else 0.0,
            "thermal_units": len(thermal_units),
            "thermal_capacity_mw": float(thermal_units["installed_capacity_mw"].sum()) if not thermal_units.empty else 0.0,
            "other_res_capacity_mw": float(other_res_cap["capacity_mw"].sum()) if not other_res_cap.empty else 0.0,
            "other_nonres_capacity_mw": float(other_nonres_cap["capacity_mw"].sum()) if not other_nonres_cap.empty else 0.0,
            "bess_rows": len(bess_cap),
            "bess_effective_capacity_mw": float(bess_cap["effective_capacity_mw"].sum()) if not bess_cap.empty else 0.0,
            "bess_capacity_mwh": float(bess_cap["capacity_mwh"].sum()) if not bess_cap.empty else 0.0,
            "dsr_capacity_mw": 0.0,
            "load_rows": len(load_output),
            "res_rows": len(res_output),
            "load_missing_hours_before_fill": int(load_quality["missing_hours_before_fill"].sum()) if not load_quality.empty else 0,
            "load_missing_hours_after_fill": int(load_quality["missing_hours_after_fill"].sum()) if not load_quality.empty else 0,
        },
    }
    if cost_classes is not None:
        # Only for the class-based cost: the manifest of the default flat cost keeps its content.
        manifest["settings"]["thermal_cost_model"] = thermal_cost_model
        manifest["settings"]["thermal_class_ranking"] = str(getattr(args, "thermal_class_ranking", "europe"))
        manifest["thermal_cost_sources"] = {
            "eraa_class_table": str(args.eraa_class_table),
            "tyndp_class_capacity": str(args.tyndp_class_capacity),
            "tyndp_fuel_prices": str(args.tyndp_fuel_prices),
        }
    (diag_dir / "actual_2025_pipeline_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--prepare-spatial-basis", action="store_true",
                        help="Build observed-2025 potentials, load shares and week/UTC-hour RES climatology first.")
    parser.add_argument("--network-repo", type=Path,
                        default=Path(__file__).resolve().parents[2] / "network_disaggregation")
    parser.add_argument("--weather-root", type=Path,
                        default=PROJECT_ROOT / "renewables/atlite_copy/corine_luisa_wdpa_onoff_acdc")
    parser.add_argument("--plants-csv", type=Path, default=DEFAULT_PLANTS_CSV)
    parser.add_argument("--load-root", type=Path, default=DEFAULT_LOAD_ROOT)
    parser.add_argument("--aggregated-generation-root", type=Path, default=DEFAULT_AGGREGATED_GENERATION_ROOT)
    parser.add_argument("--installed-capacity-csv", type=Path, default=DEFAULT_INSTALLED_CAPACITY_AGGREGATED)
    parser.add_argument("--bess-storage-csv", type=Path, default=DEFAULT_BESS_STORAGE_CSV)
    parser.add_argument(
        "--source-grid-year",
        type=int,
        default=None,
        help=(
            "Year of the reduced grids; must equal --target-year. Kept because "
            "network_disaggregation/grid/run_requested_pipeline.py passes it."
        ),
    )
    parser.add_argument(
        "--profile-source-year",
        type=int,
        default=DEFAULT_PROFILE_SOURCE_YEAR,
        help=(
            "TYNDP maintenance case (same model name) providing the weekly hydro and other-resource "
            "availability profiles and, with --frequency-reserve-mode tyndp-source-year, the reserves. "
            f"Default: {DEFAULT_PROFILE_SOURCE_YEAR}."
        ),
    )
    parser.add_argument("--target-year", type=int, default=2025)
    parser.add_argument(
        "--profile-source-root", type=Path, default=None,
        help="Separate root for immutable weekly hydro and other-resource profiles; defaults to --input-root.",
    )
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO)
    parser.add_argument("--weather-years", type=int, nargs="+", default=list(range(2016, 2026)))
    parser.add_argument("--model-name", action="append", dest="model_names", default=None)
    parser.add_argument("--min-unit-mw", type=float, default=100.0)
    parser.add_argument(
        "--only",
        choices=ONLY_MODES,
        default="all",
        help=(
            "Write only part of the inputs of an already prepared case and leave everything else on disk: "
            "thermal-units writes the thermal unit table of --thermal-cost-model; load-blocks writes load and "
            "renewables at the block hours of --load-blocks."
        ),
    )
    parser.add_argument(
        "--load-blocks",
        type=int,
        default=0,
        help=(
            "Number of load blocks per week (0: peak snapshot only). Block 1 keeps the prepared snapshot; the "
            "other blocks get load and renewables at one representative hour of system residual load."
        ),
    )
    parser.add_argument(
        "--load-block-shares",
        type=float,
        nargs="+",
        default=None,
        help=(
            "Shares of the weekly hours per block, highest residual load first. "
            f"Default for three blocks: {' '.join(str(share) for share in DEFAULT_LOAD_BLOCK_SHARES)}."
        ),
    )
    parser.add_argument(
        "--thermal-cost-model",
        choices=THERMAL_COST_MODELS,
        default="flat",
        help=(
            "Marginal cost of thermal units. flat: one value per fuel code. eraa_age_classes: ERAA 2024 "
            "age classes assigned by commissioning year with 2025 fuel and CO2 prices. "
            "The class-based table is written to thermal_units_eraa_age_classes.csv."
        ),
    )
    parser.add_argument(
        "--thermal-class-ranking",
        choices=CLASS_RANKINGS,
        default="europe",
        help=(
            "How units are ranked by commissioning year before they are assigned to the ERAA classes. "
            "europe: one ranking per plant family over all countries with the TYNDP class shares. "
            "country: per country against its own TYNDP 2030 class capacities."
        ),
    )
    parser.add_argument(
        "--eraa-class-table", type=Path, default=DEFAULT_ERAA_CLASS_TABLE,
        help="ERAA 2024 thermal class parameters; read with --thermal-cost-model eraa_age_classes only.",
    )
    parser.add_argument(
        "--tyndp-class-capacity", type=Path, default=DEFAULT_TYNDP_CLASS_CAPACITY,
        help="TYNDP 2024 thermal capacity per market node and class in 2030; eraa_age_classes only.",
    )
    parser.add_argument(
        "--tyndp-fuel-prices", type=Path, default=DEFAULT_TYNDP_FUEL_PRICES,
        help="TYNDP 2024 country prices of nuclear fuel, lignite and oil shale; eraa_age_classes only.",
    )
    parser.add_argument("--other-nonres-mode", choices=("availability", "maintenance", "exclude"), default="availability")
    parser.add_argument("--frequency-reserve-mode", choices=("zero", "tyndp-source-year"), default="zero")
    parser.add_argument(
        "--res-capacity-allocation-mode",
        choices=("source-shares", "jrc-plus-entsoe-extra"),
        default="jrc-plus-entsoe-extra",
    )
    parser.add_argument("--disable-res-cf-source", action="store_true")
    parser.add_argument("--disable-bess", action="store_true")
    parser.add_argument("--common-system-peak-hours", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="No effect, outputs are always rewritten. Kept because run_requested_pipeline.py passes it.",
    )
    args = parser.parse_args()
    if args.prepare_spatial_basis and args.target_year != 2025:
        parser.error("--prepare-spatial-basis supports the observed 2025 grid only")
    if args.source_grid_year not in (None, args.target_year):
        parser.error("--source-grid-year must equal --target-year; the inputs are built on the target-year grid")
    if args.profile_source_year == args.target_year and (
        args.profile_source_root is None or args.profile_source_root.resolve() == args.input_root.resolve()
    ):
        parser.error("--profile-source-year must differ from --target-year; this script writes those inputs itself")
    return args


def main() -> None:
    args = parse_args()
    args.input_root = _windows_io_path(args.input_root)
    args.weather_years = sorted({int(year) for year in args.weather_years})
    model_names = args.model_names or list(DEFAULT_MODEL_NAMES)
    only_mode = str(getattr(args, "only", "all"))
    weights_path = (
        write_weather_weights(Path(args.input_root), int(args.target_year), args.weather_years)
        if only_mode == "all"
        else None
    )
    manifests = []
    fr_countries: set[str] = set()
    for model_name in model_names:
        if getattr(args, "prepare_spatial_basis", False):
            # Allocate observed resources to the country-labelled paper grid.
            from prepare_observed_spatial import prepare_spatial
            prepare_spatial({"work_input": str(args.input_root), "case": model_name,
                           "network_repo": str(args.network_repo), "project_root": str(PROJECT_ROOT),
                           "weather_root": str(args.weather_root)})
        manifest = build_for_model(args, model_name, weights_path)
        if only_mode != "all":
            manifests.append(manifest)
            print(f"[actual-2025] {model_name}: only={only_mode}, {manifest['summary']}", flush=True)
            continue
        fr_countries.update(
            _load_model_buses(Path(args.input_root), int(args.target_year), model_name)[0]["country"].map(_norm_country).unique()
        )
        manifests.append(manifest)
        print(
            f"[actual-2025] {model_name}: thermal_units={manifest['summary']['thermal_units']}, "
            f"load_rows={manifest['summary']['load_rows']}, res_rows={manifest['summary']['res_rows']}",
            flush=True,
        )
    if only_mode != "all":
        # A partial run adds files to a prepared case; the case summary stays.
        return
    write_frequency_reserves(
        Path(args.input_root),
        int(args.target_year),
        fr_countries,
        args.scenario,
        mode=str(args.frequency_reserve_mode),
        source_year=int(args.profile_source_year),
    )
    summary_path = Path(args.input_root) / "diagnostics" / f"actual_{int(args.target_year)}" / "actual_2025_pipeline_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({"models": manifests}, indent=2), encoding="utf-8")
    print(f"[actual-2025] summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
