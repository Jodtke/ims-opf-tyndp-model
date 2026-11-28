"""Prepare one target-year data set for the stochastic maintenance OPF model.

This module is the data interface between the raw TYNDP/ENTSO-E/network inputs
and the mathematical optimization model. It resolves input files, harmonizes
country aggregations, maps assets to the reduced grid, builds weekly stochastic
time series, derives maintenance durations, and returns a single nested data
dictionary consumed by ``solve_tyndp_opf.py`` and the heuristic.

All power values can be scaled from MW to GW. The solver is agnostic to the
unit, but the scaling improves numerical conditioning for large European
instances and keeps objective terms in a comparable range.
"""

# Network reduction is performed upstream. The selected input variant and its
# manifests identify its provenance; this reader does not implement that reduction.
# Inertia factors and maintenance durations are external inputs, not reproduced
# frequency-response or asset-reliability algorithms. See docs/methods.md.

from __future__ import annotations

import fnmatch
import os
import re
import sys
import time
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from load_blocks import LOAD_BLOCK_DIRNAME
from maintenance_year import (
    DEFAULT_MAINTENANCE_YEAR_PROFILE,
    get_maintenance_year_profile,
    maintenance_year_week_mapping,
    required_source_weather_years,
    source_weather_slot,
    validate_weather_years,
)
from network_build import (
    AC_NETWORK_PARAMETERIZATION_ID,
    _as_float as _safe_float,
    _opf_log,
    build_reduced_network_topology,
    read_reduced_network_csvs,
)


def _log_step_done(label: str, started_at: float) -> None:
    _opf_log(f"{label} complete in {time.perf_counter() - started_at:.3f}s")


POWER_MW_TO_GW = 1.0e-3
POWER_ZERO_TOL_GW = 1.0e-4
MAX_LONG_REV_DUR_NON_NUCLEAR_WEEKS = 16
DEFAULT_AC_LINE_MAINTENANCE_FREQUENCY_PER_YEAR = 2
DEFAULT_AC_LINE_MAINTENANCE_DURATION_WEEKS = 1
DEFAULT_DC_LINK_MAINTENANCE_FREQUENCY_PER_YEAR = 1
DEFAULT_DC_LINK_MAINTENANCE_DURATION_WEEKS = 2
DEFAULT_EXEMPT_SINGLE_AC_CONNECTIONS_FROM_MAINTENANCE = True
DEFAULT_SCENARIO = "NationalTrends"
TYNDP_TARGET_YEARS = (2030, 2040, 2050)
TYNDP_YEAR_PATTERN = re.compile(r"(?<!\d)(2030|2040|2050)(?!\d)")
TYNDP_YEAR_COLUMNS = (
    "target_year",
    "ref_year",
    "reference_year",
    "scenario_year",
    "year",
)
_DEFAULT_STD_REV_DUR_BY_TECH = {
    "NUCLEAR": 4,
    "CCGT": 4,
    "STEAM": 2,
    "OCGT": 1,
    "CHP": 2,
    "CCS": 1,
    "OTHERS": 1,
}
_DEFAULT_LONG_REV_DUR_BY_TECH = {
    "NUCLEAR": 24,
    "CCGT": 8,
    "STEAM": 4,
    "OCGT": 2,
    "CHP": 4,
    "CCS": 2,
    "OTHERS": 2,
}


class InputDiscoverySpec(NamedTuple):
    """Declarative rule for finding one input file in the TYNDP input tree."""

    key: str
    domain: str
    patterns: tuple[str, ...]
    prefer_contains: tuple[str, ...] = ()


def _build_ac_maintenance_requirements(
    ac_corr: pd.DataFrame,
    *,
    frequency_per_year: int,
    exempt_single_connections: bool,
) -> tuple[dict[str, int], pd.DataFrame]:
    """Assign AC maintenance frequencies using physical circuits per bus pair."""
    base_frequency = max(0, int(frequency_per_year))
    parent_units: dict[str, int] = defaultdict(int)
    rows = list(ac_corr.itertuples(index=False))
    for row in rows:
        parent = str(getattr(row, "parent_corr_id", row.corr_id))
        parent_units[parent] += max(1, int(getattr(row, "n_parallel", 1)))

    frequencies: dict[str, int] = {}
    diagnostics: list[dict[str, Any]] = []
    for row in rows:
        corridor_id = str(row.corr_id)
        parent = str(getattr(row, "parent_corr_id", corridor_id))
        model_units = max(1, int(getattr(row, "n_parallel", 1)))
        units_between_buses = int(parent_units[parent])
        exempt = bool(exempt_single_connections and units_between_buses == 1)
        required_frequency = 0 if exempt else base_frequency
        frequencies[corridor_id] = required_frequency
        diagnostics.append(
            {
                "corridor_id": corridor_id,
                "parent_corridor_id": parent,
                "source_ac_id": str(getattr(row, "source_ac_id", "")),
                "branch_type": str(getattr(row, "branch_type", "line")),
                "bus_from": str(row.n_from),
                "bus_to": str(row.n_to),
                "nominal_capacity_mw": float(row.fmax_sum),
                "series_beta_mw_per_rad": float(
                    getattr(
                        row,
                        "series_beta_sum_mw_per_rad",
                        getattr(row, "b_sum", np.nan),
                    )
                ),
                "shunt_susceptance_s": float(
                    getattr(row, "b_shunt_sum_s", np.nan)
                ),
                "physical_units_in_model_element": model_units,
                "physical_units_between_buses": units_between_buses,
                "base_frequency_per_year": base_frequency,
                "required_frequency_per_year": required_frequency,
                "required_maintenance_starts_per_year": required_frequency * model_units,
                "exempt_single_ac_connection": int(exempt),
            }
        )

    columns = [
        "corridor_id",
        "parent_corridor_id",
        "source_ac_id",
        "branch_type",
        "bus_from",
        "bus_to",
        "nominal_capacity_mw",
        "series_beta_mw_per_rad",
        "shunt_susceptance_s",
        "physical_units_in_model_element",
        "physical_units_between_buses",
        "base_frequency_per_year",
        "required_frequency_per_year",
        "required_maintenance_starts_per_year",
        "exempt_single_ac_connection",
    ]
    return frequencies, pd.DataFrame(diagnostics, columns=columns)


SINGLE_YEAR_INPUT_DISCOVERY_SPECS = (
    InputDiscoverySpec("NETWORK_BUSES", "grid", ("buses.csv",)),
    InputDiscoverySpec("NETWORK_PLANTS", "grid", ("plants.csv",)),
    InputDiscoverySpec("NETWORK_LINES", "grid", ("lines.csv",)),
    InputDiscoverySpec("NETWORK_TRANSFORMERS", "grid", ("transformers.csv",)),
    InputDiscoverySpec("NETWORK_LINKS", "grid", ("links.csv",)),
    InputDiscoverySpec("NETWORK_CONVERTERS", "grid", ("converters.csv",)),
    InputDiscoverySpec("NETWORK_BUSES_WITH_CLUSTERS", "grid", ("buses_with_clusters.csv",)),
    InputDiscoverySpec("DIRECT_LOAD", "load", ("disaggregated_load_country_bus_load_pop40_gdp60.csv",)),
    InputDiscoverySpec("DIRECT_BESS", "bess", ("bess_capacity_country_bus.csv",)),
    InputDiscoverySpec("DIRECT_NTC", "transmission", ("ntc_tyndp2024.csv",)),
    InputDiscoverySpec("DIRECT_HYDRO_CAPACITIES", "hydro", ("disaggregated_hydro_bus_capacities.csv",)),
    InputDiscoverySpec("DIRECT_HYDRO_CONSTRAINTS", "hydro", ("disaggregated_hydro_bus_constraints_weekly.csv",)),
    InputDiscoverySpec(
        "DIRECT_RES",
        "renewables",
        ("disaggregated_res_country_bus.csv",),
        ("res_wdpa", "disaggregated"),
    ),
    InputDiscoverySpec("DIRECT_THERMAL_UNITS", "powerplants", ("thermal_units.csv",)),
    InputDiscoverySpec("DIRECT_OTHER_RES", "powerplants", ("other_res_capacity_country_bus.csv",)),
    InputDiscoverySpec("DIRECT_OTHER_NONRES", "powerplants", ("other_nonres_capacity_country_bus.csv",)),
    InputDiscoverySpec(
        "DIRECT_OTHER_RES_AVAILABILITY",
        "powerplants",
        ("other_res_availability_country_bus_weekly.csv",),
    ),
    InputDiscoverySpec(
        "DIRECT_OTHER_NONRES_AVAILABILITY",
        "powerplants",
        ("other_nonres_availability_country_bus_weekly.csv",),
    ),
    InputDiscoverySpec("DIRECT_DSR_CAPACITY", "dsr", ("dsr_capacity_country_bus.csv",)),
    InputDiscoverySpec("DIRECT_DSR_AVAILABILITY", "dsr", ("dsr_availability_country_bus_weekly.csv",)),
    InputDiscoverySpec(
        "COUNTRY_AGGREGATION_MAP",
        "transmission",
        (
            "country_aggregation_map_{ref_year}_tyndp2024.csv",
            "country_aggregation_map_{ref_year}_*.csv",
            "country_aggregation_map_*.csv",
        ),
        ("aggregation",),
    ),
)

POWER_DATA_KEYS_TO_SCALE = {
    "peak_load_week",
    "peak_load_bus",
    "peak_load_country_bus",
    "res_avail",
    "res_avail_bus",
    "res_avail_country_bus",
    "bess",
    "bess_cap_bus",
    "bess_cap_country_bus",
    "other_res",
    "other_nonres",
    "other_res_cap_bus",
    "other_res_cap_country_bus",
    "other_nonres_cap_bus",
    "other_nonres_cap_country_bus",
    "dsr",
    "dsr_cap_bus",
    "dsr_cap_country_bus",
    "hydro_turb_stor",
    "hydro_turb_ror",
    "hydro_turb_stor_bus",
    "hydro_turb_stor_country_bus",
    "hydro_ror_bus",
    "hydro_ror_country_bus",
    "installed_capacity",
    "cap_unit_mw",
    "cap_total_mw",
    "fr_req",
    "ntc",
    "ac_fmax",
    "dc_pmax",
}

# AC series coefficients have power-per-radian units. They need the same
# MW-to-GW factor as power data, but clipping them would alter network physics.
POWER_COEFFICIENT_KEYS_TO_SCALE = {
    "ac_b",
}


def _is_numeric_leaf(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _scale_numeric_leaves(value: Any, factor: float, zero_tol: float | None = None) -> Any:
    if isinstance(value, Mapping):
        return {key: _scale_numeric_leaves(item, factor, zero_tol) for key, item in value.items()}
    if isinstance(value, list):
        return [_scale_numeric_leaves(item, factor, zero_tol) for item in value]
    if isinstance(value, tuple):
        return tuple(_scale_numeric_leaves(item, factor, zero_tol) for item in value)
    if _is_numeric_leaf(value):
        scaled = float(value) * float(factor)
        if zero_tol is not None and abs(scaled) < float(zero_tol):
            return 0.0
        return scaled
    return value


def _count_numeric_leaves(value: Any) -> int:
    if isinstance(value, Mapping):
        return sum(_count_numeric_leaves(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_count_numeric_leaves(item) for item in value)
    return int(_is_numeric_leaf(value))


def scale_power_data_to_gw(data: dict[str, Any], *, power_zero_tol_gw: float = POWER_ZERO_TOL_GW) -> dict[str, Any]:
    """Return a copy of solver data with model power quantities in GW.

    The optimization model is linear, so changing the power unit does not change
    the physical problem. It does, however, improve numerical conditioning
    because European system-wide loads and capacities are otherwise represented
    by large MW values in many constraints and objective terms.
    """
    scaled = dict(data)
    zero_tol_gw = float(power_zero_tol_gw)
    scaled_counts: dict[str, int] = {}
    for key in sorted(POWER_DATA_KEYS_TO_SCALE):
        if key not in scaled:
            continue
        scaled_counts[key] = _count_numeric_leaves(scaled[key])
        scaled[key] = _scale_numeric_leaves(scaled[key], POWER_MW_TO_GW, zero_tol_gw)

    for key in sorted(POWER_COEFFICIENT_KEYS_TO_SCALE):
        if key not in scaled:
            continue
        scaled_counts[key] = _count_numeric_leaves(scaled[key])
        scaled[key] = _scale_numeric_leaves(scaled[key], POWER_MW_TO_GW)

    scaled["power_unit"] = "GW"
    scaled["power_scaling_applied"] = True
    scaled["power_scale_from_mw"] = float(POWER_MW_TO_GW)
    scaled["power_scale_to_mw"] = float(1.0 / POWER_MW_TO_GW)
    scaled["power_zero_tol_gw"] = zero_tol_gw
    scaled["power_scaled_keys"] = scaled_counts
    return scaled


NON_THERMAL_FUEL_TOKENS = (
    "BATTERY",
    "HYDRO",
    "SOLAR",
    "WIND",
    "HEAT STORAGE",
    "MECHANICAL STORAGE",
)

DEFAULT_THERMAL_INERTIA_H_BY_FUEL = {
    "B01": 4.0,   # biomass
    "B02": 5.5,   # lignite
    "B04": 4.5,   # gas, overridden by tech where available
    "B05": 5.5,   # hard coal
    "B06": 5.0,   # oil
    "B07": 5.0,   # oil shale
    "B09": 4.0,   # geothermal
    "B14": 6.0,   # nuclear
    "B17": 4.0,   # waste
    "B20": 4.0,   # others
}

DEFAULT_GAS_INERTIA_H_BY_TECH = {
    "CCGT": 5.0,
    "OCGT": 4.0,
    "OTHERS": 4.5,
}

DEFAULT_HYDRO_STORAGE_INERTIA_H = 4.0
DEFAULT_HYDRO_ROR_INERTIA_H = 3.0
DEFAULT_OTHER_NONRES_INERTIA_H = 0.0
HIGH_MARGINAL_COST_FALLBACK_EUR_MWH = 500.0
FORCED_THERMAL_EXCLUSION_RULES = (
    {
        "country": "A2",
        "fuel_code": "B14",
        "tech_norm": "NUCLEAR",
        "reason": "de_lu_nuclear_phaseout_2025",
    },
)


def _load_inertia_factor_table(path: Path | None) -> tuple[dict[str, float], dict[str, float]]:
    if path is None or not Path(path).exists():
        return {}, {}
    frame = pd.read_csv(path, sep=None, engine="python").rename(columns=str.strip)
    required = {"plant_type_code", "H_s", "loading_factor"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"{Path(path).name} missing inertia columns: {sorted(missing)}")
    frame = frame.copy()
    frame["plant_type_code"] = frame["plant_type_code"].astype(str).str.strip().str.upper()
    frame["H_s"] = pd.to_numeric(frame["H_s"], errors="coerce")
    frame["loading_factor"] = pd.to_numeric(frame["loading_factor"], errors="coerce")
    frame = frame.dropna(subset=["plant_type_code", "H_s", "loading_factor"])
    inertia_h = {
        str(row.plant_type_code): max(0.0, float(row.H_s))
        for row in frame.itertuples(index=False)
    }
    loading_factor = {
        str(row.plant_type_code): min(1.0, max(0.0, float(row.loading_factor)))
        for row in frame.itertuples(index=False)
    }
    return inertia_h, loading_factor


def _lookup_thermal_inertia_h(
    fuel_code: Any,
    tech_norm: Any,
    inertia_h_by_fuel: Mapping[str, float] | None = None,
) -> float:
    fuel = str(fuel_code or "").strip().upper()
    tech = str(tech_norm or "").strip().upper()
    if inertia_h_by_fuel and fuel in inertia_h_by_fuel:
        return float(inertia_h_by_fuel[fuel])
    if fuel == "B04":
        return float(DEFAULT_GAS_INERTIA_H_BY_TECH.get(tech, DEFAULT_THERMAL_INERTIA_H_BY_FUEL["B04"]))
    return float(DEFAULT_THERMAL_INERTIA_H_BY_FUEL.get(fuel, 0.0))


def _attach_thermal_inertia_factors(
    thermal_data: dict[str, Any],
    *,
    inertia_h_by_fuel: Mapping[str, float] | None = None,
    inertia_loading_factor_by_fuel: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    inertia_h_by_fuel = {
        str(key).strip().upper(): float(value)
        for key, value in (inertia_h_by_fuel or {}).items()
    }
    inertia_loading_factor_by_fuel = {
        str(key).strip().upper(): min(1.0, max(0.0, float(value)))
        for key, value in (inertia_loading_factor_by_fuel or {}).items()
    }
    groups_df = thermal_data.get("_groups_df")
    if isinstance(groups_df, pd.DataFrame) and not groups_df.empty and "inertia_h" in groups_df.columns:
        group_inertia_h = {
            str(row.group_id): (
                _lookup_thermal_inertia_h(
                    getattr(row, "fuel_code", ""),
                    getattr(row, "tech_norm", ""),
                    inertia_h_by_fuel,
                )
                if str(getattr(row, "fuel_code", "")).strip().upper() in inertia_h_by_fuel
                else (
                    float(row.inertia_h)
                    if pd.notna(getattr(row, "inertia_h", np.nan))
                    else _lookup_thermal_inertia_h(
                        getattr(row, "fuel_code", ""),
                        getattr(row, "tech_norm", ""),
                        inertia_h_by_fuel,
                    )
                )
            )
            for row in groups_df.itertuples(index=False)
        }
    else:
        group_inertia_h = {
            str(group_id): _lookup_thermal_inertia_h(
                thermal_data["group_fuel"].get(group_id, ""),
                thermal_data["group_tech"].get(group_id, ""),
                inertia_h_by_fuel,
            )
            for group_id in thermal_data.get("groups", [])
        }
    group_inertia_loading_factor = {
        str(group_id): float(
            inertia_loading_factor_by_fuel.get(
                str(thermal_data.get("group_fuel", {}).get(group_id, "")).strip().upper(),
                1.0,
            )
        )
        for group_id in thermal_data.get("groups", [])
    }

    units_df = thermal_data.get("_units_df")
    if isinstance(units_df, pd.DataFrame) and not units_df.empty and "inertia_h" in units_df.columns:
        plant_inertia_h = {
            str(row.plant_id): (
                float(group_inertia_h.get(str(thermal_data.get("plant_group", {}).get(str(row.plant_id), "")), 0.0))
                if inertia_h_by_fuel
                else (
                    float(row.inertia_h)
                    if pd.notna(getattr(row, "inertia_h", np.nan))
                    else float(
                        group_inertia_h.get(
                            str(thermal_data.get("plant_group", {}).get(str(row.plant_id), "")),
                            0.0,
                        )
                    )
                )
            )
            for row in units_df.itertuples(index=False)
        }
    else:
        plant_inertia_h = {
            str(plant_id): float(group_inertia_h.get(str(group_id), 0.0))
            for plant_id, group_id in thermal_data.get("plant_group", {}).items()
        }

    if isinstance(groups_df, pd.DataFrame) and not groups_df.empty:
        groups_df = groups_df.copy()
        groups_df["inertia_h"] = groups_df.apply(
            lambda row: float(
                group_inertia_h.get(
                    str(row["group_id"]),
                    _lookup_thermal_inertia_h(row["fuel_code"], row["tech_norm"], inertia_h_by_fuel),
                )
            ),
            axis=1,
        )
        groups_df["inertia_loading_factor"] = groups_df["group_id"].map(
            lambda group_id: float(group_inertia_loading_factor.get(str(group_id), 1.0))
        )
        thermal_data["_groups_df"] = groups_df

    if isinstance(units_df, pd.DataFrame) and not units_df.empty:
        units_df = units_df.copy()
        units_df["inertia_h"] = units_df["plant_id"].map(lambda plant_id: float(plant_inertia_h.get(str(plant_id), 0.0)))
        thermal_data["_units_df"] = units_df

    thermal_data["group_inertia_h"] = group_inertia_h
    thermal_data["group_inertia_loading_factor"] = group_inertia_loading_factor
    thermal_data["plant_inertia_h"] = plant_inertia_h
    return thermal_data


def _build_sync_area_inertia_data(
    *,
    buses_red: pd.DataFrame,
    ac_corr: pd.DataFrame,
) -> dict[str, Any]:
    if "is_dc" in buses_red:
        buses_red = buses_red.loc[~buses_red.is_dc.astype(bool)].copy()
    buses = sorted(buses_red["bus_id"].astype(str).tolist())
    bus_country = {
        str(row.bus_id): _norm_country(row.country)
        for row in buses_red[["bus_id", "country"]].itertuples(index=False)
    }
    ac_endpoints = {
        str(row.corr_id): (str(row.n_from), str(row.n_to))
        for row in ac_corr.itertuples(index=False)
    }

    adjacency = {bus: set() for bus in buses}
    for (bus0, bus1) in ac_endpoints.values():
        adjacency.setdefault(bus0, set()).add(bus1)
        adjacency.setdefault(bus1, set()).add(bus0)

    components: list[list[str]] = []
    seen: set[str] = set()
    for bus in buses:
        if bus in seen:
            continue
        stack = [bus]
        comp: list[str] = []
        seen.add(bus)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adjacency.get(cur, set()):
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        components.append(sorted(comp))

    sync_areas: list[str] = []
    bus_sync_area: dict[str, str] = {}
    sync_area_buses: dict[str, list[str]] = {}
    sync_area_countries: dict[str, list[str]] = {}
    inertia_proximity: dict[tuple[str, str], float] = {}
    area_rows: list[dict[str, Any]] = []
    prox_rows: list[dict[str, Any]] = []

    for idx, component in enumerate(sorted(components, key=lambda comp: comp[0] if comp else "")):
        if not component:
            continue
        area_id = f"sync_area_{idx + 1:03d}"
        countries = sorted({bus_country.get(bus, "") for bus in component if bus_country.get(bus, "")})

        sync_areas.append(area_id)
        sync_area_buses[area_id] = list(component)
        sync_area_countries[area_id] = list(countries)
        for bus in component:
            bus_sync_area[bus] = area_id
            area_rows.append(
                {
                    "sync_area": area_id,
                    "bus_id": bus,
                    "physical_country": bus_country.get(bus, ""),
                    "countries_in_area": ",".join(countries),
                    "n_buses_in_area": len(component),
                }
            )

        if len(component) == 1:
            inertia_proximity[(component[0], component[0])] = 1.0
            prox_rows.append(
                {
                    "sync_area": area_id,
                    "bus_i": component[0],
                    "bus_k": component[0],
                    "proximity": 1.0,
                }
            )
            continue

        component_set = set(component)
        for bus_i in component:
            distances = {bus_i: 0}
            queue: deque[str] = deque([bus_i])
            while queue:
                cur = queue.popleft()
                for nb in sorted(adjacency.get(cur, set()) & component_set):
                    if nb in distances:
                        continue
                    distances[nb] = int(distances[cur]) + 1
                    queue.append(nb)

            for bus_k in component:
                distance = distances.get(bus_k)
                value = 0.0 if distance is None else 1.0 / float(1 + int(distance))
                inertia_proximity[(bus_i, bus_k)] = value
                prox_rows.append(
                    {
                        "sync_area": area_id,
                        "bus_i": bus_i,
                        "bus_k": bus_k,
                        "proximity": value,
                    }
                )

    area_df = (
        pd.DataFrame(area_rows).sort_values(["sync_area", "bus_id"]).reset_index(drop=True)
        if area_rows
        else pd.DataFrame(columns=["sync_area", "bus_id", "physical_country", "countries_in_area", "n_buses_in_area"])
    )
    prox_df = (
        pd.DataFrame(prox_rows).sort_values(["sync_area", "bus_i", "bus_k"]).reset_index(drop=True)
        if prox_rows
        else pd.DataFrame(columns=["sync_area", "bus_i", "bus_k", "proximity"])
    )

    return {
        "sync_areas": sync_areas,
        "bus_sync_area": bus_sync_area,
        "sync_area_buses": sync_area_buses,
        "sync_area_countries": sync_area_countries,
        "inertia_proximity": inertia_proximity,
        "sync_area_df": area_df,
        "inertia_proximity_df": prox_df,
    }


def _strip_column_name(value: Any) -> str:
    return str(value).strip().lstrip("\ufeff")


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep=";", low_memory=False).rename(columns=_strip_column_name)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _read_csv_auto(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep=None, engine="python").rename(columns=_strip_column_name)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _resolve_path(base_dir: Path, value: str | Path | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def _resolve_path_for_ref_year(base_dir: Path, value: str | Path | None, ref_year: int) -> Path | None:
    if value is None:
        return None
    raw = str(value)
    if "{ref_year}" in raw:
        raw = raw.format(ref_year=int(ref_year))
    return _resolve_path(base_dir, raw)


def _resolve_config_input_raw_path(
    base_dir: Path,
    files: Mapping[str, Any],
    key: str,
    *,
    ref_year: int | None = None,
) -> Path | None:
    value = files.get(key)
    if value is None:
        return None
    if ref_year is None:
        return _resolve_path(base_dir, value)
    return _resolve_path_for_ref_year(base_dir, value, int(ref_year))


def _resolve_config_input_path(
    base_dir: Path,
    files: Mapping[str, Any],
    key: str,
    *,
    ref_year: int | None = None,
) -> Path | None:
    return _path_if_exists(_resolve_config_input_raw_path(base_dir, files, key, ref_year=ref_year))


def _path_if_exists(path: Path | None) -> Path | None:
    if path is None:
        return None
    return path if path.exists() else None


def _input_paths_frame(
    path_by_key: Mapping[str, Path | None],
    *,
    required_keys: Iterable[str] = (),
    active_keys: Iterable[str] | None = None,
) -> pd.DataFrame:
    required = {str(key) for key in required_keys}
    active = None if active_keys is None else {str(key) for key in active_keys}
    rows = []
    for key in sorted(path_by_key):
        path = path_by_key[key]
        exists = bool(path is not None and path.exists())
        rows.append(
            {
                "input_key": str(key),
                "path": "" if path is None else str(path),
                "exists": int(exists),
                "required": int(str(key) in required),
                "active": int(active is None or str(key) in active),
            }
        )
    return pd.DataFrame(rows)


def _is_archived_input_dir(name: str) -> bool:
    """Exclude failed, superseded and archived input directories from discovery."""
    name = name.casefold()
    return name in {"__pycache__", "archive", "archives", "old"} or any(
        marker in name for marker in (".stale_", ".failed_", ".pre_", ".archive_")
    )


def _discover_first_matching_file(
    root: Path | None,
    *,
    patterns: Iterable[str],
    prefer_contains: Iterable[str] | None = None,
) -> Path | None:
    if root is None or not root.exists():
        return None

    tokens = [str(token).lower() for token in (prefer_contains or []) if str(token).strip()]
    candidates: list[Path] = []
    seen: set[str] = set()
    pattern_list = tuple(str(pattern) for pattern in patterns)
    for current_root, dirnames, filenames in os.walk(root, topdown=True):
        # Block inputs carry the names of the single-snapshot files; the block
        # manifest selects them, discovery must not.
        dirnames[:] = [
            dirname
            for dirname in dirnames
            if not _is_archived_input_dir(dirname) and dirname != LOAD_BLOCK_DIRNAME
        ]
        current_path = Path(current_root)
        for pattern in pattern_list:
            for filename in fnmatch.filter(filenames, pattern):
                path = current_path / filename
                if not path.is_file():
                    continue
                key = str(path.resolve())
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(path)

    if not candidates:
        return None

    def _score(path: Path) -> tuple[int, int, str]:
        text = str(path).lower()
        matched = [idx for idx, token in enumerate(tokens) if token in text]
        matched_weight = sum(len(tokens) - idx for idx in matched)
        return (-matched_weight, -len(matched), text)

    candidates.sort(key=_score)
    return candidates[0]


def _discover_single_year_input_paths(
    base_input_dir: Path,
    ref_year: int,
    input_model_name: str,
    files: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Find the inputs of one network case below ``<domain>/target_year_<year>/<case>``."""
    model_subdirectory = str(input_model_name).strip()
    if not model_subdirectory:
        raise ValueError("Input discovery needs the network case name (input_model_name).")
    year_tag = f"target_year_{int(ref_year)}"
    out: dict[str, Path] = {}

    for spec in SINGLE_YEAR_INPUT_DISCOVERY_SPECS:
        configured_value = (files or {}).get(spec.key)
        if configured_value is not None:
            configured = _resolve_config_input_raw_path(
                base_input_dir,
                files or {},
                spec.key,
                ref_year=ref_year,
            )
            if configured is not None:
                out[spec.key] = configured
            continue
        patterns = tuple(pattern.format(ref_year=int(ref_year)) for pattern in spec.patterns)
        path = _discover_first_matching_file(
            base_input_dir / spec.domain / year_tag / model_subdirectory,
            patterns=patterns,
            prefer_contains=spec.prefer_contains,
        )
        if path is not None:
            out[spec.key] = path
    return out


def _load_country_aggregation_map(mapping_csv: Path | None) -> dict[str, Any]:
    empty_df = pd.DataFrame(columns=["source_country", "target_country", "target_label"])
    if mapping_csv is None or not mapping_csv.exists():
        return {
            "mapping_df": empty_df,
            "source_to_target": {},
            "target_to_sources": {},
            "target_labels": {},
        }

    df = _read_csv(mapping_csv)
    req = {"source_country", "target_country"}
    missing = req - set(df.columns)
    if missing:
        raise KeyError(f"Missing columns in {mapping_csv}: {sorted(missing)}")

    df = df.copy()
    df["source_country"] = df["source_country"].map(_norm_country)
    df["target_country"] = df["target_country"].map(_norm_country)
    if "target_label" not in df.columns:
        df["target_label"] = ""
    df["target_label"] = df["target_label"].fillna("").astype(str).str.strip()
    df = df[
        (df["source_country"] != "")
        & (df["target_country"] != "")
    ].drop_duplicates(subset=["source_country", "target_country"])

    source_counts = df.groupby("source_country")["target_country"].nunique()
    ambiguous_sources = source_counts[source_counts > 1]
    if not ambiguous_sources.empty:
        raise ValueError(
            f"Country aggregation map contains multiple targets for sources: {sorted(ambiguous_sources.index.tolist())}"
        )

    source_to_target = {
        str(row.source_country): str(row.target_country)
        for row in df[["source_country", "target_country"]].drop_duplicates().itertuples(index=False)
    }
    target_to_sources: dict[str, list[str]] = {}
    for row in df.itertuples(index=False):
        target = str(row.target_country)
        source = str(row.source_country)
        bucket = target_to_sources.setdefault(target, [])
        if source not in bucket:
            bucket.append(source)
    target_labels = {
        str(target): str(group["target_label"].dropna().astype(str).str.strip().replace("", np.nan).dropna().iloc[0])
        for target, group in df.groupby("target_country")
        if not group["target_label"].dropna().astype(str).str.strip().replace("", np.nan).dropna().empty
    }

    return {
        "mapping_df": df.sort_values(["target_country", "source_country"]).reset_index(drop=True),
        "source_to_target": source_to_target,
        "target_to_sources": target_to_sources,
        "target_labels": target_labels,
    }


def _validate_tyndp_target_year(year: int) -> int:
    target_year = int(year)
    if target_year not in TYNDP_TARGET_YEARS:
        allowed = ", ".join(str(item) for item in TYNDP_TARGET_YEARS)
        raise ValueError(f"TYNDP target year must be one of {allowed}; got {target_year}.")
    return target_year


def _detect_tyndp_years_in_path(path: Path) -> list[int]:
    return sorted({int(match.group(1)) for match in TYNDP_YEAR_PATTERN.finditer(str(path))})


def _find_tyndp_year_column(df: pd.DataFrame) -> str | None:
    lookup = {str(column).strip().lower(): str(column) for column in df.columns}
    for name in TYNDP_YEAR_COLUMNS:
        column = lookup.get(name)
        if column is not None:
            return column
    return None


def _filter_ntc_to_ref_year(df: pd.DataFrame, ntc_path: Path, ref_year: int | None) -> pd.DataFrame:
    if ref_year is None:
        return df

    target_year = int(ref_year)
    year_column = _find_tyndp_year_column(df)
    if year_column is not None:
        target_year = _validate_tyndp_target_year(ref_year)
        years = pd.to_numeric(df[year_column], errors="coerce")
        filtered = df.loc[years == target_year].copy()
        if filtered.empty:
            available = sorted({int(year) for year in years.dropna().unique()})
            raise ValueError(
                f"NTC file {ntc_path} contains no rows for ref_year={target_year}; available years: {available}"
            )
        return filtered

    years_in_path = _detect_tyndp_years_in_path(ntc_path)
    if not years_in_path:
        return df.copy()
    target_year = _validate_tyndp_target_year(ref_year)
    if years_in_path == [target_year]:
        return df
    raise ValueError(
        f"NTC file {ntc_path} identifies TYNDP year(s) {years_in_path}, but the OPF ref_year is {target_year}."
    )


def _canonicalize_ntc_columns(df: pd.DataFrame) -> pd.DataFrame:
    lookup = {str(column).strip().lower(): str(column) for column in df.columns}
    rename: dict[str, str] = {}
    for canonical in ("country_from", "country_to", "ntc_to", "ntc_from", "ntc", "type"):
        column = lookup.get(canonical)
        if column is not None and column != canonical:
            rename[column] = canonical
    return df.rename(columns=rename) if rename else df


def _load_ntc_zonal(
    ntc_path: Path,
    *,
    zones_use: Iterable[str],
    aggregate: str = "sum",
    ref_year: int | None = None,
    country_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Aggregate directed transfer capacities for the selected planning year and model zones."""
    df = _read_csv(ntc_path)
    df = _filter_ntc_to_ref_year(df, ntc_path, ref_year)
    df = _canonicalize_ntc_columns(df)

    req = {"country_from", "country_to", "type"}
    missing = req - set(df.columns)
    if missing:
        raise KeyError(f"NTC file missing columns: {sorted(missing)}")
    has_bidirectional_ntc = {"ntc_to", "ntc_from"}.issubset(df.columns)
    has_directed_ntc = "ntc" in df.columns
    if not has_bidirectional_ntc and not has_directed_ntc:
        raise KeyError(
            "NTC file missing capacity columns: expected either ['ntc_to', 'ntc_from'] "
            "or directed column ['ntc']."
        )

    use = sorted({_norm_country(zone) for zone in zones_use if _norm_country(zone)})
    use_set = set(use)
    zone_map = {
        _norm_country(source): _norm_country(target)
        for source, target in (country_map or {}).items()
        if _norm_country(source) and _norm_country(target)
    }

    df = df.copy()
    df["country_from_raw"] = df["country_from"].map(_norm_country)
    df["country_to_raw"] = df["country_to"].map(_norm_country)
    df["country_from"] = df["country_from_raw"].map(lambda zone: zone_map.get(zone, zone))
    df["country_to"] = df["country_to_raw"].map(lambda zone: zone_map.get(zone, zone))
    df["type"] = df["type"].fillna("").astype(str).str.strip().str.lower()
    capacity_columns = ["ntc_to", "ntc_from"] if has_bidirectional_ntc else ["ntc"]
    for column in capacity_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["country_from", "country_to", *capacity_columns]).copy()
    df = df[df["country_from"].isin(use_set) & df["country_to"].isin(use_set)].copy()
    df = df[df["country_from"] != df["country_to"]].copy()

    directed_rows: list[tuple[str, str, float, str]] = []
    for row in df.itertuples(index=False):
        zone_from = str(row.country_from)
        zone_to = str(row.country_to)
        line_type = str(row.type).lower()
        if has_bidirectional_ntc:
            directed_rows.append((zone_from, zone_to, max(0.0, float(row.ntc_to)), line_type))
            directed_rows.append((zone_to, zone_from, max(0.0, float(row.ntc_from)), line_type))
        else:
            directed_rows.append((zone_from, zone_to, max(0.0, float(row.ntc)), line_type))

    ddf = pd.DataFrame(directed_rows, columns=["i", "j", "ntc", "type"])
    if ddf.empty:
        agg = pd.DataFrame(columns=["i", "j", "ntc", "type"])
    elif aggregate == "sum":
        agg = ddf.groupby(["i", "j"], as_index=False).agg({"ntc": "sum", "type": "first"})
    elif aggregate == "max":
        agg = ddf.groupby(["i", "j"], as_index=False).agg({"ntc": "max", "type": "first"})
    else:
        raise ValueError("aggregate must be 'sum' or 'max'")

    ntc: dict[tuple[str, str], float] = {}
    line_type: dict[tuple[str, str], str] = {}
    arcs: list[tuple[str, str]] = []
    for row in agg.itertuples(index=False):
        key = (str(row.i), str(row.j))
        cap = float(row.ntc)
        ntc[key] = cap
        line_type[key] = str(row.type).lower()
        if cap > 0.0:
            arcs.append(key)

    pairs = sorted({tuple(sorted((i, j))) for i, j in arcs if i != j})
    return {
        "ntc": ntc,
        "arcs": arcs,
        "pairs": pairs,
        "line_type": line_type,
        "zones": use,
        "_ntc_df": df,
        "_ntc_dir_agg": agg,
    }


def _norm_country(value: Any) -> str:
    country = str(value or "").strip().upper()
    if country == "UK":
        return "GB"
    if country == "EL":
        return "GR"
    return country


def _column_as_series(frame: pd.DataFrame, column: str, default: Any = "") -> pd.Series:
    if column not in frame.columns:
        return pd.Series([default] * len(frame), index=frame.index)
    values = frame[column]
    if isinstance(values, pd.DataFrame):
        return values.iloc[:, 0]
    return values


def _country_fallback_series(frame: pd.DataFrame) -> pd.Series:
    if "country" in frame.columns:
        return _column_as_series(frame, "country")
    if "source_country" in frame.columns:
        return _column_as_series(frame, "source_country")
    return _column_as_series(frame, "country", "")


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if pd.isna(value):
            return int(default)
        return round(float(value))
    except (TypeError, ValueError):
        return int(default)


def _norm_fuel_code(value: Any) -> str:
    return str(value or "").strip().upper()


def _norm_revision_tech(value: Any, fuel_code: str) -> str:
    fuel = _norm_fuel_code(fuel_code)
    tech = str(value or "").strip().upper()
    if tech in {"", "NAN", "NA", "NONE", "OTHER", "OTH"}:
        tech = "OTHERS"
    if fuel == "B14":
        return "NUCLEAR"
    if tech == "CCS":
        return "OTHERS"
    return tech or "OTHERS"


def _forced_thermal_exclusion_mask(
    df: pd.DataFrame,
    *,
    country_col: str = "country",
    fuel_col: str = "fuel_code",
    tech_col: str = "tech_norm",
) -> pd.Series:
    if df.empty:
        return pd.Series(False, index=df.index)
    country = _column_as_series(df, country_col, "").map(_norm_country)
    fuel = _column_as_series(df, fuel_col, "").map(_norm_fuel_code)
    raw_tech = _column_as_series(df, tech_col, "").astype(str).str.strip().str.upper()
    tech = pd.Series(
        [_norm_revision_tech(value, fuel_code) for value, fuel_code in zip(raw_tech, fuel)],
        index=df.index,
    )
    mask = pd.Series(False, index=df.index)
    for rule in FORCED_THERMAL_EXCLUSION_RULES:
        rule_country = str(rule.get("country", "")).strip().upper()
        rule_fuel = str(rule.get("fuel_code", "")).strip().upper()
        rule_tech = str(rule.get("tech_norm", "")).strip().upper()
        mask |= country.eq(rule_country) & (fuel.eq(rule_fuel) | raw_tech.eq(rule_tech) | tech.eq(rule_tech))
    return mask


def _is_nuclear_revision_category(*, fuel_code: Any, tech: Any) -> bool:
    fuel = _norm_fuel_code(fuel_code)
    raw_tech = str(tech or "").strip().upper()
    tech_norm = _norm_revision_tech(raw_tech, fuel)
    return fuel == "B14" or "NUCLEAR" in fuel or "NUCLEAR" in raw_tech or tech_norm == "NUCLEAR"


def _cap_non_nuclear_long_revision_duration(*, duration: Any, fuel_code: Any, tech: Any) -> int:
    duration_int = max(1, _safe_int(duration, 1))
    if _is_nuclear_revision_category(fuel_code=fuel_code, tech=tech):
        return duration_int
    return min(duration_int, MAX_LONG_REV_DUR_NON_NUCLEAR_WEEKS)


def lookup_rev_duration(
    *,
    country: str,
    fuel_code: str,
    tech: str,
    dur_map: Mapping[tuple[str, str, str], int],
    default_by_tech: Mapping[str, int] | None = None,
    default_fallback: int = 1,
) -> int:
    """Look up revision weeks by country, fuel and technology, with technology and scalar fallbacks."""
    key = (_norm_country(country), _norm_fuel_code(fuel_code), _norm_revision_tech(tech, fuel_code))
    if key in dur_map:
        return int(dur_map[key])
    if default_by_tech is None:
        return int(default_fallback)
    return int(default_by_tech.get(key[2], default_by_tech.get("OTHERS", default_fallback)))


def load_year_weights(csv_path: Path, wy_min: int, wy_max: int) -> dict[int, float]:
    """Read the supplied scenario weights for the inclusive range of weather years."""
    if csv_path is None or not Path(csv_path).exists():
        raise FileNotFoundError(f"Missing weather-year weights file: {csv_path}")
    df = _read_csv_auto(Path(csv_path))
    req = {"year", "weight"}
    missing = req - set(df.columns)
    if missing:
        raise KeyError(f"{Path(csv_path).name} missing columns: {sorted(missing)}")
    df = df.copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    df = df.dropna(subset=["year", "weight"]).copy()
    df["year"] = df["year"].astype(int)
    df = df[(df["year"] >= int(wy_min)) & (df["year"] <= int(wy_max))].copy()
    return {int(row.year): float(row.weight) for row in df.itertuples(index=False)}


def load_fr_requirement(
    fr_path: Path,
    *,
    ref_year: int,
    scenario: str,
    countries_use: list[str],
) -> dict[str, float]:
    """Sum the selected reserve requirements by model country for a target year and scenario."""
    if fr_path is None or not Path(fr_path).exists():
        raise FileNotFoundError(f"Missing frequency-reserve input file: {fr_path}")
    df = _read_csv_auto(Path(fr_path))
    req = {"country", "year", "scenario", "fr"}
    missing = req - set(df.columns)
    if missing:
        raise KeyError(f"{Path(fr_path).name} missing columns: {sorted(missing)}")
    df = df.copy()
    df["country"] = df["country"].map(_norm_country)
    df["scenario"] = df["scenario"].astype(str).str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["fr"] = pd.to_numeric(df["fr"], errors="coerce")
    use = [_norm_country(country) for country in countries_use]
    df = df[df["scenario"].eq(str(scenario)) & df["year"].eq(int(ref_year)) & df["country"].isin(set(use))].copy()
    s = df.dropna(subset=["fr"]).groupby("country")["fr"].sum()
    return {country: float(s.get(country, 0.0)) for country in use}


def _load_max_maintenance_country_with_aggregation(
    csv_path: Path | None,
    *,
    countries_use: Iterable[str],
    target_to_sources: Mapping[str, Iterable[str]] | None = None,
    default_val: int = 15,
) -> dict[str, int]:
    """Combine concurrency limits for source countries that share one model zone."""
    requested = sorted({_norm_country(country) for country in countries_use if _norm_country(country)})
    if not requested:
        return {}

    if csv_path is None or not csv_path.exists():
        return {country: int(default_val) for country in requested}

    df = _read_csv(csv_path)
    req = {"country", "median_max_maintenance", "mean_max_maintenance"}
    missing = req - set(df.columns)
    if missing:
        raise KeyError(f"{csv_path.name} missing columns: {sorted(missing)}")

    df = df.copy()
    df["country"] = df["country"].map(_norm_country)
    df["median_max_maintenance"] = pd.to_numeric(df["median_max_maintenance"], errors="coerce")
    df["mean_max_maintenance"] = pd.to_numeric(df["mean_max_maintenance"], errors="coerce")

    base_values: dict[str, int] = {}
    for row in df.itertuples(index=False):
        country = _norm_country(getattr(row, "country", ""))
        if not country:
            continue
        value = getattr(row, "median_max_maintenance", np.nan)
        if pd.isna(value) or float(value) == 0.0:
            value = getattr(row, "mean_max_maintenance", np.nan)
        if country == "BE":
            value = 5
        if pd.isna(value) or float(value) == 0.0:
            base_values[country] = int(default_val)
        else:
            base_values[country] = _safe_int(value, default_val)

    sources_by_target = {
        _norm_country(target): [_norm_country(source) for source in sources if _norm_country(source)]
        for target, sources in (target_to_sources or {}).items()
    }

    out: dict[str, int] = {}
    for country in requested:
        sources = list(sources_by_target.get(country, []))
        if len(sources) >= 2:
            out[country] = int(sum(int(base_values.get(source, default_val)) for source in sources))
        else:
            out[country] = int(base_values.get(country, default_val))
    return out


def _load_revision_durations_by_country_fuel_tech_with_aggregation(
    csv_path: Path | None,
    *,
    countries_use: Iterable[str],
    target_to_sources: Mapping[str, Iterable[str]] | None = None,
) -> dict[tuple[str, str, str], int]:
    if csv_path is None or not csv_path.exists():
        return {}

    df = _read_csv(csv_path)
    req = {"country_final", "fuel_type_code", "technology", "revision_duration_weeks"}
    missing = req - set(df.columns)
    if missing:
        raise KeyError(f"{csv_path.name} missing columns: {sorted(missing)}")

    requested = sorted({_norm_country(country) for country in countries_use if _norm_country(country)})
    if not requested:
        return {}

    df = df.copy()
    df["country_final"] = df["country_final"].map(_norm_country)
    df["fuel_type_code"] = df["fuel_type_code"].map(_norm_fuel_code)
    df["revision_duration_weeks"] = pd.to_numeric(df["revision_duration_weeks"], errors="coerce")
    df = df.dropna(subset=["country_final", "fuel_type_code", "revision_duration_weeks"]).copy()
    if df.empty:
        return {}

    df["technology_norm"] = df.apply(
        lambda row: _norm_revision_tech(row["technology"], row["fuel_type_code"]),
        axis=1,
    )
    grouped = (
        df.groupby(["country_final", "fuel_type_code", "technology_norm"], as_index=False)["revision_duration_weeks"]
        .median()
        .sort_values(["country_final", "fuel_type_code", "technology_norm"])
        .reset_index(drop=True)
    )

    exact_by_country: dict[str, dict[tuple[str, str], int]] = defaultdict(dict)
    for row in grouped.itertuples(index=False):
        country = _norm_country(row.country_final)
        fuel_code = _norm_fuel_code(row.fuel_type_code)
        tech = _norm_revision_tech(row.technology_norm, fuel_code)
        exact_by_country[country][(fuel_code, tech)] = _safe_int(row.revision_duration_weeks, 1)

    sources_by_target = {
        _norm_country(target): [_norm_country(source) for source in sources if _norm_country(source)]
        for target, sources in (target_to_sources or {}).items()
    }

    out: dict[tuple[str, str, str], int] = {}
    for country in requested:
        merged_values: dict[tuple[str, str], int] = {}
        for key, value in exact_by_country.get(country, {}).items():
            merged_values[key] = int(value)

        for source in sources_by_target.get(country, []):
            for key, value in exact_by_country.get(source, {}).items():
                if key not in merged_values:
                    merged_values[key] = int(value)

        for (fuel_code, tech), duration in merged_values.items():
            out[(country, fuel_code, tech)] = int(duration)

    return out


def _init_country_week_values(years: list[int], countries: list[str], num_weeks: int) -> dict[int, dict[str, dict[int, float]]]:
    return {
        int(y): {
            str(c): {int(w): 0.0 for w in range(int(num_weeks))}
            for c in countries
        }
        for y in years
    }


def _build_mean_bus_share_diag(
    grouped: pd.DataFrame,
    *,
    value_col: str,
    source_label: str,
    mean_value_label: str,
) -> pd.DataFrame:
    if grouped.empty:
        return pd.DataFrame(columns=["country", "bus_id", mean_value_label, "share", "source"])

    diag = (
        grouped.groupby(["country", "bus_id"], as_index=False)[value_col]
        .mean()
        .rename(columns={value_col: mean_value_label})
    )
    totals = diag.groupby("country")[mean_value_label].transform("sum")
    diag["share"] = np.divide(
        diag[mean_value_label],
        totals,
        out=np.zeros(len(diag), dtype=float),
        where=totals.to_numpy(dtype=float) > 0.0,
    )
    diag["source"] = str(source_label)
    return diag.sort_values(["country", "bus_id"]).reset_index(drop=True)


def _load_source_weather_week_schedule(path: Path) -> pd.DataFrame:
    schedule = _read_csv_auto(path)
    required = {"source_weather_year", "source_week", "peak_timestamp"}
    missing = required - set(schedule.columns)
    if missing:
        raise KeyError(f"{path.name} missing columns: {sorted(missing)}")
    schedule = schedule[["source_weather_year", "source_week", "peak_timestamp"]].copy()
    schedule["source_weather_year"] = pd.to_numeric(
        schedule["source_weather_year"], errors="coerce"
    ).astype("Int64")
    schedule["source_week"] = pd.to_numeric(schedule["source_week"], errors="coerce").astype("Int64")
    schedule["_peak_timestamp_key"] = pd.to_datetime(
        schedule["peak_timestamp"], errors="coerce", utc=True
    )
    schedule = schedule.dropna(
        subset=["source_weather_year", "source_week", "_peak_timestamp_key"]
    ).copy()
    schedule["source_weather_year"] = schedule["source_weather_year"].astype(int)
    schedule["source_week"] = schedule["source_week"].astype(int)
    duplicates = schedule.duplicated(["source_weather_year", "source_week"], keep=False)
    if duplicates.any():
        raise ValueError(
            f"{path.name} contains duplicate source slots: "
            f"{schedule.loc[duplicates, ['source_weather_year', 'source_week']].head(10).to_dict('records')}"
        )
    duplicate_timestamps = schedule.duplicated("_peak_timestamp_key", keep=False)
    if duplicate_timestamps.any():
        raise ValueError(
            f"{path.name} assigns one peak timestamp to multiple source slots: "
            f"{schedule.loc[duplicate_timestamps, ['source_weather_year', 'source_week']].head(10).to_dict('records')}"
        )
    return schedule.drop(columns=["peak_timestamp"])


def _reindex_direct_frame_with_source_schedule(
    frame: pd.DataFrame,
    *,
    timestamp_col: str,
    source_schedule: pd.DataFrame | None,
) -> pd.DataFrame:
    if source_schedule is None:
        return frame
    if timestamp_col not in frame.columns:
        raise KeyError(f"Direct weather data missing timestamp column {timestamp_col!r}.")
    work = frame.copy()
    work["_peak_timestamp_key"] = pd.to_datetime(work[timestamp_col], errors="coerce", utc=True)
    work = work.dropna(subset=["_peak_timestamp_key"]).copy()
    work = work.drop(columns=[column for column in ("weather_year", "week") if column in work.columns])
    work = work.merge(
        source_schedule,
        on="_peak_timestamp_key",
        how="inner",
        validate="many_to_one",
    )
    work = work.rename(
        columns={
            "source_weather_year": "weather_year",
            "source_week": "week",
        }
    )
    return work.drop(columns=["_peak_timestamp_key"])


def _load_direct_bus_load_from_membership(
    *,
    load_csv: Path,
    bus_country_membership: pd.DataFrame,
    countries: list[str],
    years: list[int],
    num_weeks: int,
    source_week_schedule: pd.DataFrame | None = None,
) -> tuple[dict[int, dict[str, dict[int, float]]], dict[tuple[int, str, str, int], float], dict[tuple[int, str, int], float], pd.DataFrame, pd.DataFrame]:
    df = _read_csv_auto(load_csv)
    required = {"bus", "allocated_load_mw"}
    required.update({"timestamp"} if source_week_schedule is not None else {"weather_year", "week"})
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"{load_csv.name} missing columns: {sorted(missing)}")
    df = _reindex_direct_frame_with_source_schedule(
        df,
        timestamp_col="timestamp",
        source_schedule=source_week_schedule,
    )

    membership = (
        bus_country_membership[["bus_id", "country", "membership_share"]]
        .drop_duplicates()
        .rename(columns={"country": "physical_country"})
    )

    df = df.copy()
    df["bus"] = df["bus"].astype(str).str.strip()
    df["weather_year"] = pd.to_numeric(df["weather_year"], errors="coerce").fillna(-1).astype(int)
    df["week"] = pd.to_numeric(df["week"], errors="coerce").fillna(-1).astype(int)
    df["allocated_load_mw"] = pd.to_numeric(df["allocated_load_mw"], errors="coerce").fillna(0.0)
    df = df.merge(membership, how="left", left_on="bus", right_on="bus_id", validate="many_to_many")
    df["physical_country"] = df["physical_country"].map(_norm_country)
    df["membership_share"] = pd.to_numeric(df["membership_share"], errors="coerce").fillna(1.0)
    df["country_bus_load_mw"] = df["allocated_load_mw"] * df["membership_share"]
    df = df[
        df["physical_country"].isin(set(countries))
        & df["weather_year"].isin({int(y) for y in years})
        & df["week"].between(1, int(num_weeks))
    ].copy()
    if source_week_schedule is not None:
        expected_slots = {(int(year), week) for year in years for week in range(1, int(num_weeks) + 1)}
        actual_slots = set(zip(df["weather_year"].astype(int), df["week"].astype(int)))
        missing_slots = sorted(expected_slots - actual_slots)
        if missing_slots:
            raise ValueError(f"{load_csv.name} is missing scheduled source slots: {missing_slots[:10]}")
    df["week_model"] = df["week"] - 1

    grouped = (
        df.groupby(["weather_year", "physical_country", "bus", "week_model"], as_index=False)["country_bus_load_mw"]
        .sum()
        .rename(columns={"weather_year": "year", "physical_country": "country", "bus": "bus_id"})
    )

    peak_load_country_bus = {
        (int(row.year), str(row.country), str(row.bus_id), int(row.week_model)): float(row.country_bus_load_mw)
        for row in grouped.itertuples(index=False)
    }
    grouped_bus = grouped.groupby(["year", "bus_id", "week_model"], as_index=False)["country_bus_load_mw"].sum()
    peak_load_bus = {
        (int(row.year), str(row.bus_id), int(row.week_model)): float(row.country_bus_load_mw)
        for row in grouped_bus.itertuples(index=False)
    }

    peak_load = _init_country_week_values(years=years, countries=countries, num_weeks=num_weeks)
    grouped_country = grouped.groupby(["year", "country", "week_model"], as_index=False)["country_bus_load_mw"].sum()
    for row in grouped_country.itertuples(index=False):
        peak_load[int(row.year)][str(row.country)][int(row.week_model)] = float(row.country_bus_load_mw)

    load_diag = _build_mean_bus_share_diag(
        grouped,
        value_col="country_bus_load_mw",
        source_label="direct_disaggregated",
        mean_value_label="mean_bus_load_mw",
    )
    return peak_load, peak_load_country_bus, peak_load_bus, grouped, load_diag


def _load_direct_res_availability(
    *,
    res_csv: Path,
    bus_country_membership: pd.DataFrame,
    countries: list[str],
    years: list[int],
    num_weeks: int,
    source_week_schedule: pd.DataFrame | None = None,
) -> tuple[dict[int, dict[str, dict[int, float]]], dict[tuple[int, str, str, int], float], dict[tuple[int, str, int], float], pd.DataFrame]:
    df = _read_csv_auto(res_csv)
    required = {"bus"}
    required.update({"timestamp"} if source_week_schedule is not None else {"weather_year", "week"})
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"{res_csv.name} missing columns: {sorted(missing)}")
    df = _reindex_direct_frame_with_source_schedule(
        df,
        timestamp_col="timestamp",
        source_schedule=source_week_schedule,
    )

    value_col = "scaled_bus_generation_mw" if "scaled_bus_generation_mw" in df.columns else "raw_bus_generation_mw"
    if value_col not in df.columns:
        raise KeyError(f"{res_csv.name} missing generation column: expected 'scaled_bus_generation_mw' or 'raw_bus_generation_mw'")

    membership = (
        bus_country_membership[["bus_id", "country", "membership_share"]]
        .drop_duplicates()
        .rename(columns={"country": "physical_country"})
    )

    df = df.copy()
    df["bus"] = df["bus"].astype(str).str.strip()
    df["weather_year"] = pd.to_numeric(df["weather_year"], errors="coerce").fillna(-1).astype(int)
    df["week"] = pd.to_numeric(df["week"], errors="coerce").fillna(-1).astype(int)
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce").fillna(0.0)
    df = df.merge(membership, how="left", left_on="bus", right_on="bus_id", validate="many_to_many")
    df["physical_country"] = df["physical_country"].map(_norm_country)
    df["membership_share"] = pd.to_numeric(df["membership_share"], errors="coerce").fillna(1.0)
    df["country_bus_generation_mw"] = df[value_col] * df["membership_share"]
    df = df[
        df["physical_country"].isin(set(countries))
        & df["weather_year"].isin({int(y) for y in years})
        & df["week"].between(1, int(num_weeks))
    ].copy()
    if source_week_schedule is not None:
        expected_slots = {(int(year), week) for year in years for week in range(1, int(num_weeks) + 1)}
        actual_slots = set(zip(df["weather_year"].astype(int), df["week"].astype(int)))
        missing_slots = sorted(expected_slots - actual_slots)
        if missing_slots:
            raise ValueError(f"{res_csv.name} is missing scheduled source slots: {missing_slots[:10]}")
    df["week_model"] = df["week"] - 1

    grouped = (
        df.groupby(["weather_year", "physical_country", "bus", "week_model"], as_index=False)["country_bus_generation_mw"]
        .sum()
        .rename(columns={"weather_year": "year", "physical_country": "country", "bus": "bus_id"})
    )

    res_avail_country_bus = {
        (int(row.year), str(row.country), str(row.bus_id), int(row.week_model)): float(row.country_bus_generation_mw)
        for row in grouped.itertuples(index=False)
    }
    grouped_bus = grouped.groupby(["year", "bus_id", "week_model"], as_index=False)["country_bus_generation_mw"].sum()
    res_avail_bus = {
        (int(row.year), str(row.bus_id), int(row.week_model)): float(row.country_bus_generation_mw)
        for row in grouped_bus.itertuples(index=False)
    }

    res_avail = _init_country_week_values(years=years, countries=countries, num_weeks=num_weeks)
    grouped_country = grouped.groupby(["year", "country", "week_model"], as_index=False)["country_bus_generation_mw"].sum()
    for row in grouped_country.itertuples(index=False):
        res_avail[int(row.year)][str(row.country)][int(row.week_model)] = float(row.country_bus_generation_mw)

    res_diag = _build_mean_bus_share_diag(
        grouped,
        value_col="country_bus_generation_mw",
        source_label="direct_disaggregated",
        mean_value_label="mean_bus_res_generation_mw",
    )
    return res_avail, res_avail_country_bus, res_avail_bus, res_diag


def _map_direct_hydro_tech(plant_type: Any, technology: Any) -> str | None:
    plant = str(plant_type or "").strip().lower()
    tech = str(technology or "").strip().lower()
    if plant == "ror":
        return "ror"
    if plant == "wr":
        return "wr"
    if plant == "phs":
        return "ps_cl" if "closed" in tech else "ps_ol"
    if plant in {"ps_cl", "ps_ol"}:
        return plant
    return None


def _load_direct_hydro_data(
    *,
    constraints_csv: Path,
    capacities_csv: Path | None,
    countries: list[str],
    years: list[int],
    num_weeks: int,
) -> dict[str, Any]:
    """Weekly hydro turbine limits per weather year.

    The limits of a week apply to every weather year, unless the table has a
    ``weather_year`` column: then each weather year takes its own rows and a
    year without rows is an error. The load-block inputs use that column for
    the hydro output observed in the hours of a block.
    """
    cons = _read_csv_auto(constraints_csv)
    required = {"country", "bus", "week", "plant_type", "technology", "max_turb_mw"}
    missing = required - set(cons.columns)
    if missing:
        raise KeyError(f"{constraints_csv.name} missing columns: {sorted(missing)}")

    cons = cons.copy()
    by_weather_year = "weather_year" in cons.columns
    year_keys = ["weather_year"] if by_weather_year else []
    if by_weather_year:
        cons["weather_year"] = pd.to_numeric(cons["weather_year"], errors="coerce")
        missing_years = sorted({int(year) for year in years} - set(cons["weather_year"].dropna().astype(int)))
        if missing_years:
            raise ValueError(f"{constraints_csv.name} has no hydro limits for the weather years {missing_years}.")
        cons = cons[cons["weather_year"].isin([int(year) for year in years])].copy()
        cons["weather_year"] = cons["weather_year"].astype(int)
    cons["country"] = cons["country"].map(_norm_country)
    cons["bus"] = cons["bus"].astype(str).str.strip()
    cons["week"] = pd.to_numeric(cons["week"], errors="coerce").fillna(-1).astype(int)
    cons["max_turb_mw"] = pd.to_numeric(cons["max_turb_mw"], errors="coerce").fillna(0.0)
    cons["tech_key"] = cons.apply(lambda row: _map_direct_hydro_tech(row["plant_type"], row["technology"]), axis=1)
    cons = cons[
        cons["country"].isin(set(countries))
        & cons["week"].between(1, int(num_weeks))
        & cons["tech_key"].notna()
    ].copy()
    cons["week_model"] = cons["week"] - 1

    stor_grouped = (
        cons[cons["tech_key"].ne("ror")]
        .groupby([*year_keys, "country", "tech_key", "week_model"], as_index=False)["max_turb_mw"]
        .sum()
    )
    ror_grouped = (
        cons[cons["tech_key"].eq("ror")]
        .groupby([*year_keys, "country", "week_model"], as_index=False)["max_turb_mw"]
        .sum()
    )
    stor_cn_bus_grouped = (
        cons[cons["tech_key"].ne("ror")]
        .groupby([*year_keys, "country", "bus", "week_model"], as_index=False)["max_turb_mw"]
        .sum()
        .rename(columns={"bus": "bus_id"})
    )
    ror_cn_bus_grouped = (
        cons[cons["tech_key"].eq("ror")]
        .groupby([*year_keys, "country", "bus", "week_model"], as_index=False)["max_turb_mw"]
        .sum()
        .rename(columns={"bus": "bus_id"})
    )

    def rows_of(grouped: pd.DataFrame, year: int) -> pd.DataFrame:
        return grouped[grouped["weather_year"].eq(int(year))] if by_weather_year else grouped

    hydro_turb_stor: dict[tuple[int, str, str, int], float] = {}
    hydro_turb_ror: dict[tuple[int, str, int], float] = {}
    hydro_turb_stor_country_bus: dict[tuple[int, str, str, int], float] = {}
    hydro_ror_country_bus: dict[tuple[int, str, str, int], float] = {}
    hydro_turb_stor_bus: dict[tuple[int, str, int], float] = defaultdict(float)
    hydro_ror_bus: dict[tuple[int, str, int], float] = defaultdict(float)

    for year in years:
        for row in rows_of(stor_grouped, year).itertuples(index=False):
            hydro_turb_stor[(int(year), str(row.country), str(row.tech_key), int(row.week_model))] = float(row.max_turb_mw)
        for row in rows_of(ror_grouped, year).itertuples(index=False):
            hydro_turb_ror[(int(year), str(row.country), int(row.week_model))] = float(row.max_turb_mw)
        for row in rows_of(stor_cn_bus_grouped, year).itertuples(index=False):
            value = float(row.max_turb_mw)
            hydro_turb_stor_country_bus[(int(year), str(row.country), str(row.bus_id), int(row.week_model))] = value
            hydro_turb_stor_bus[(int(year), str(row.bus_id), int(row.week_model))] += value
        for row in rows_of(ror_cn_bus_grouped, year).itertuples(index=False):
            value = float(row.max_turb_mw)
            hydro_ror_country_bus[(int(year), str(row.country), str(row.bus_id), int(row.week_model))] = value
            hydro_ror_bus[(int(year), str(row.bus_id), int(row.week_model))] += value

    hydro_diag = pd.DataFrame(columns=["country", "bus_id", "tech_key", "target_turb_mw", "target_storage_mwh", "source"])
    hydro_stor_pairs: list[tuple[str, str]] = []
    if capacities_csv is not None and capacities_csv.exists():
        caps = _read_csv_auto(capacities_csv)
        if not caps.empty:
            caps = caps.copy()
            caps["country"] = caps["country"].map(_norm_country)
            bus_col = "bus" if "bus" in caps.columns else "bus_id"
            caps[bus_col] = caps[bus_col].astype(str).str.strip()
            caps["tech_key"] = caps.apply(lambda row: _map_direct_hydro_tech(row.get("plant_type"), row.get("technology")), axis=1)
            for col in ("target_turb_mw", "target_storage_mwh", "current_turb_mw", "current_storage_mwh"):
                if col in caps.columns:
                    caps[col] = pd.to_numeric(caps[col], errors="coerce").fillna(0.0)
                else:
                    caps[col] = 0.0
            caps = caps[caps["country"].isin(set(countries)) & caps["tech_key"].notna()].copy()
            if not caps.empty:
                hydro_diag = (
                    caps.groupby(["country", bus_col, "tech_key"], as_index=False)[["target_turb_mw", "target_storage_mwh"]]
                    .sum()
                    .rename(columns={bus_col: "bus_id"})
                )
                hydro_diag["source"] = "direct_disaggregated"
                hydro_stor_pairs = sorted(
                    {
                        (str(row.country), str(row.tech_key))
                        for row in hydro_diag.itertuples(index=False)
                        if str(row.tech_key) != "ror"
                    }
                )

    return {
        "hydro_turb_stor": hydro_turb_stor,
        "hydro_turb_ror": hydro_turb_ror,
        "hydro_stor_pairs": hydro_stor_pairs,
        "hydro_turb_stor_bus": dict(hydro_turb_stor_bus),
        "hydro_turb_stor_country_bus": hydro_turb_stor_country_bus,
        "hydro_ror_bus": dict(hydro_ror_bus),
        "hydro_ror_country_bus": hydro_ror_country_bus,
        "hydro_diag": hydro_diag.sort_values(["country", "bus_id", "tech_key"]).reset_index(drop=True),
    }


def _load_direct_country_bus_capacities(
    *,
    csv_path: Path | None,
    bus_country_membership: pd.DataFrame,
    countries: list[str],
    ref_year: int,
    scenario: str,
) -> tuple[pd.DataFrame, dict[str, float]]:
    if csv_path is None or not csv_path.exists():
        return pd.DataFrame(columns=["country", "bus_id", "capacity_mw"]), {}

    df = _read_csv_auto(csv_path)
    if df.empty:
        return pd.DataFrame(columns=["country", "bus_id", "capacity_mw"]), {}

    bus_col = "bus_id" if "bus_id" in df.columns else "bus"
    capacity_col = "capacity_mw" if "capacity_mw" in df.columns else "installed_capacity_mw"
    required = {bus_col, capacity_col}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"{csv_path.name} missing columns: {sorted(missing)}")

    df = df.copy()
    if "target_year" in df.columns:
        df["target_year"] = pd.to_numeric(df["target_year"], errors="coerce")
        df = df[df["target_year"].eq(int(ref_year))].copy()
    elif "ref_year" in df.columns:
        df["ref_year"] = pd.to_numeric(df["ref_year"], errors="coerce")
        df = df[df["ref_year"].eq(int(ref_year))].copy()
    elif "year" in df.columns:
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        df = df[df["year"].eq(int(ref_year))].copy()
    if "scenario" in df.columns:
        df["scenario"] = df["scenario"].fillna("").astype(str).str.strip()
        scenario_matches = df["scenario"].eq(str(scenario))
        if "market_node" in df.columns:
            # PEMMDB Corsica capacity can be scenario-independent, but not year-independent.
            scenario_matches |= (
                df["market_node"].astype(str).str.strip().str.upper().eq("FR15")
                & df["scenario"].str.casefold().isin(["", "nan", "none"])
            )
        df = df[scenario_matches].copy()

    membership = (
        bus_country_membership[["bus_id", "country", "membership_share"]]
        .drop_duplicates()
        .rename(columns={"country": "membership_country"})
    )
    df[bus_col] = df[bus_col].astype(str).str.strip()
    df["capacity_mw"] = pd.to_numeric(df[capacity_col], errors="coerce").fillna(0.0)
    df = df.merge(membership, how="left", left_on=bus_col, right_on="bus_id", validate="many_to_many")
    country_fallback = _country_fallback_series(df)
    df["country"] = df["membership_country"].fillna(country_fallback).map(_norm_country)
    df["membership_share"] = pd.to_numeric(df["membership_share"], errors="coerce").fillna(1.0)
    df["capacity_country_bus_mw"] = df["capacity_mw"] * df["membership_share"]
    df = df[df["country"].isin(set(countries))].copy()
    if df.empty:
        return pd.DataFrame(columns=["country", "bus_id", "capacity_mw"]), {}

    grouped = (
        df.groupby(["country", bus_col], as_index=False)["capacity_country_bus_mw"]
        .sum()
        .rename(columns={bus_col: "bus_id", "capacity_country_bus_mw": "capacity_mw"})
        .sort_values(["country", "bus_id"])
        .reset_index(drop=True)
    )
    totals = {
        str(row.country): float(row.capacity_mw)
        for row in grouped.groupby("country", as_index=False)["capacity_mw"].sum().itertuples(index=False)
    }
    return grouped, totals


def _load_direct_country_bus_marginal_costs(
    *,
    csv_path: Path | None,
    bus_country_membership: pd.DataFrame,
    countries: list[str],
    ref_year: int,
    scenario: str,
) -> dict[tuple[str, str], float]:
    if csv_path is None or not csv_path.exists():
        return {}

    df = _read_csv_auto(csv_path)
    if df.empty:
        return {}

    bus_col = "bus_id" if "bus_id" in df.columns else "bus"
    cost_col = next(
        (
            candidate
            for candidate in ("marginal_cost_eur_mwh", "total_cost_eur_mwh", "variable_cost_eur_mwh")
            if candidate in df.columns
        ),
        None,
    )
    if cost_col is None or bus_col not in df.columns:
        return {}

    capacity_col = "capacity_mw" if "capacity_mw" in df.columns else "installed_capacity_mw"
    df = df.copy()
    if "target_year" in df.columns:
        df["target_year"] = pd.to_numeric(df["target_year"], errors="coerce")
        df = df[df["target_year"].eq(int(ref_year))].copy()
    elif "ref_year" in df.columns:
        df["ref_year"] = pd.to_numeric(df["ref_year"], errors="coerce")
        df = df[df["ref_year"].eq(int(ref_year))].copy()
    if "scenario" in df.columns:
        df["scenario"] = df["scenario"].astype(str).str.strip()
        df = df[df["scenario"].eq(str(scenario))].copy()
    if df.empty:
        return {}

    membership = (
        bus_country_membership[["bus_id", "country", "membership_share"]]
        .drop_duplicates()
        .rename(columns={"country": "membership_country"})
    )
    df[bus_col] = df[bus_col].astype(str).str.strip()
    df["_cost"] = pd.to_numeric(df[cost_col], errors="coerce")
    df["_capacity_weight"] = (
        pd.to_numeric(df[capacity_col], errors="coerce").fillna(0.0)
        if capacity_col in df.columns
        else 1.0
    )
    df = df.dropna(subset=["_cost"]).copy()
    if df.empty:
        return {}

    df = df.merge(membership, how="left", left_on=bus_col, right_on="bus_id", validate="many_to_many")
    country_fallback = _country_fallback_series(df)
    df["country"] = df["membership_country"].fillna(country_fallback).map(_norm_country)
    df["membership_share"] = pd.to_numeric(df["membership_share"], errors="coerce").fillna(1.0)
    df["_weight"] = pd.to_numeric(df["_capacity_weight"], errors="coerce").fillna(0.0) * df["membership_share"]
    df.loc[df["_weight"] <= 0.0, "_weight"] = 1.0
    df = df[df["country"].isin(set(countries))].copy()
    if df.empty:
        return {}

    grouped = (
        df.assign(_weighted_cost=df["_cost"] * df["_weight"])
        .groupby(["country", bus_col], as_index=False)
        .agg(weighted_cost=("_weighted_cost", "sum"), weight=("_weight", "sum"))
    )
    grouped["cost"] = grouped["weighted_cost"] / grouped["weight"].replace(0.0, np.nan)
    grouped["cost"] = grouped["cost"].fillna(float(HIGH_MARGINAL_COST_FALLBACK_EUR_MWH))
    return {
        (str(row.country), str(getattr(row, bus_col))): float(row.cost)
        for row in grouped.itertuples(index=False)
    }


def _load_weekly_country_bus_availability(
    *,
    csv_path: Path | None,
    bus_country_membership: pd.DataFrame,
    countries: list[str],
    years: list[int],
    weeks: list[int],
    ref_year: int,
    scenario: str,
    resource_label: str,
) -> tuple[dict[tuple[int, str, str, int], float], dict[tuple[int, str, int], float], pd.DataFrame]:
    empty_diag = pd.DataFrame(
        columns=[
            "resource",
            "country",
            "bus_id",
            "mean_available_capacity_mw",
            "max_available_capacity_mw",
            "n_weeks",
            "source",
        ]
    )
    if csv_path is None or not csv_path.exists():
        return {}, {}, empty_diag

    df = _read_csv_auto(csv_path)
    if df.empty:
        return {}, {}, empty_diag

    bus_col = "bus_id" if "bus_id" in df.columns else "bus"
    required = {bus_col, "week"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"{csv_path.name} missing columns: {sorted(missing)}")

    df = df.copy()
    if "ref_year" in df.columns:
        df["ref_year"] = pd.to_numeric(df["ref_year"], errors="coerce")
        df = df[df["ref_year"].eq(int(ref_year))].copy()
    elif "target_year" in df.columns:
        df["target_year"] = pd.to_numeric(df["target_year"], errors="coerce")
        df = df[df["target_year"].eq(int(ref_year))].copy()
    if "scenario" in df.columns:
        df["scenario"] = df["scenario"].astype(str).str.strip()
        df = df[df["scenario"].eq(str(scenario))].copy()
    if df.empty:
        return {}, {}, empty_diag

    value_col = None
    for candidate in (
        "available_capacity_mw",
        "country_available_capacity_mw_mean",
        "available_capacity_mw_mean",
        "capacity_mw",
    ):
        if candidate in df.columns:
            value_col = candidate
            break
    if value_col is not None:
        df["_available_capacity_mw"] = pd.to_numeric(df[value_col], errors="coerce").fillna(0.0)
    else:
        capacity_col = None
        for candidate in ("installed_capacity_mw", "country_installed_capacity_mw", "capacity_mw"):
            if candidate in df.columns:
                capacity_col = candidate
                break
        if capacity_col is None or "availability_factor" not in df.columns:
            raise KeyError(
                f"{csv_path.name} needs one of available_capacity_mw/country_available_capacity_mw_mean "
                "or capacity plus availability_factor columns."
            )
        df["_available_capacity_mw"] = (
            pd.to_numeric(df[capacity_col], errors="coerce").fillna(0.0)
            * pd.to_numeric(df["availability_factor"], errors="coerce").fillna(0.0)
        )

    df[bus_col] = df[bus_col].astype(str).str.strip()
    df["week"] = pd.to_numeric(df["week"], errors="coerce").fillna(-1).astype(int)
    min_week = int(df["week"].min()) if not df.empty else 0
    df["week_model"] = df["week"] if min_week == 0 else df["week"] - 1
    df = df[df["week_model"].isin({int(w) for w in weeks})].copy()
    has_weather_year = "weather_year" in df.columns
    if has_weather_year:
        df["weather_year"] = pd.to_numeric(df["weather_year"], errors="coerce").fillna(-1).astype(int)
        df = df[df["weather_year"].isin({int(y) for y in years})].copy()
    if df.empty:
        return {}, {}, empty_diag

    membership = (
        bus_country_membership[["bus_id", "country", "membership_share"]]
        .drop_duplicates()
        .rename(columns={"country": "membership_country"})
    )
    df = df.merge(membership, how="left", left_on=bus_col, right_on="bus_id", validate="many_to_many")
    country_fallback = _country_fallback_series(df)
    df["country"] = df["membership_country"].fillna(country_fallback).map(_norm_country)
    df["membership_share"] = pd.to_numeric(df["membership_share"], errors="coerce").fillna(1.0)
    df["_available_capacity_country_bus_mw"] = df["_available_capacity_mw"] * df["membership_share"]
    df = df[df["country"].isin(set(countries))].copy()
    if df.empty:
        return {}, {}, empty_diag

    group_cols = ["country", bus_col, "week_model"]
    if has_weather_year:
        group_cols = ["weather_year", *group_cols]
    grouped = (
        df.groupby(group_cols, as_index=False)["_available_capacity_country_bus_mw"]
        .sum()
        .rename(columns={bus_col: "bus_id", "_available_capacity_country_bus_mw": "available_capacity_mw"})
    )
    country_bus: dict[tuple[int, str, str, int], float] = {}
    bus_values: dict[tuple[int, str, int], float] = defaultdict(float)
    years_use = [int(y) for y in years]
    for row in grouped.itertuples(index=False):
        country = str(row.country)
        bus_id = str(row.bus_id)
        week = int(row.week_model)
        value = float(row.available_capacity_mw)
        if has_weather_year:
            year = int(row.weather_year)
            if year in years_use:
                country_bus[(year, country, bus_id, week)] = value
                bus_values[(year, bus_id, week)] += value
        else:
            for year in years_use:
                country_bus[(year, country, bus_id, week)] = value
                bus_values[(year, bus_id, week)] += value

    diag = (
        grouped.groupby(["country", "bus_id"], as_index=False)["available_capacity_mw"]
        .agg(["mean", "max", "count"])
        .reset_index()
        .rename(
            columns={
                "mean": "mean_available_capacity_mw",
                "max": "max_available_capacity_mw",
                "count": "n_weeks",
            }
        )
    )
    diag["resource"] = str(resource_label)
    diag["source"] = "direct_weekly_availability"
    diag = diag[
        [
            "resource",
            "country",
            "bus_id",
            "mean_available_capacity_mw",
            "max_available_capacity_mw",
            "n_weeks",
            "source",
        ]
    ].sort_values(["country", "bus_id"]).reset_index(drop=True)
    return country_bus, dict(bus_values), diag


def _parse_bool(value: Any) -> bool:
    text = str(value or "").strip().lower()
    return text in {"1", "true", "t", "yes", "y"}


def _assign_direct_bus_units_to_countries(
    *,
    units_on_bus: pd.DataFrame,
    bus_membership: pd.DataFrame,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    if units_on_bus.empty:
        return {}, []

    bus_id = str(units_on_bus.iloc[0]["bus_id"])
    memberships = bus_membership[["country", "membership_share"]].drop_duplicates().copy()
    memberships["country"] = memberships["country"].map(_norm_country)
    memberships["membership_share"] = pd.to_numeric(memberships["membership_share"], errors="coerce").fillna(0.0)
    memberships = memberships[memberships["country"].ne("")].copy()
    memberships = memberships.sort_values(["membership_share", "country"], ascending=[False, True]).reset_index(drop=True)

    if memberships.empty:
        fallback_country = _norm_country(units_on_bus.iloc[0].get("country", ""))
        memberships = pd.DataFrame([{"country": fallback_country, "membership_share": 1.0}])

    total_cap = float(units_on_bus["installed_capacity_mw"].sum())
    assigned_cap = {str(row.country): 0.0 for row in memberships.itertuples(index=False)}
    plant_country: dict[str, str] = {}

    if len(memberships) == 1:
        country = str(memberships.iloc[0]["country"])
        for row in units_on_bus.itertuples(index=False):
            plant_country[str(row.plant_id)] = country
            assigned_cap[country] += float(row.installed_capacity_mw)
    else:
        targets = {
            str(row.country): float(total_cap) * float(row.membership_share)
            for row in memberships.itertuples(index=False)
        }
        unit_order = units_on_bus.sort_values(["installed_capacity_mw", "plant_id"], ascending=[False, True])
        share_lookup = {str(row.country): float(row.membership_share) for row in memberships.itertuples(index=False)}
        for row in unit_order.itertuples(index=False):
            ranked = sorted(
                targets.keys(),
                key=lambda country: (
                    targets[country] - assigned_cap[country],
                    share_lookup.get(country, 0.0),
                    country,
                ),
                reverse=True,
            )
            country = ranked[0]
            plant_country[str(row.plant_id)] = country
            assigned_cap[country] += float(row.installed_capacity_mw)

    diag_rows = []
    for row in memberships.itertuples(index=False):
        country = str(row.country)
        assigned_units = int(sum(1 for pid, assigned_country in plant_country.items() if assigned_country == country))
        diag_rows.append(
            {
                "bus_id": bus_id,
                "country": country,
                "membership_share": float(row.membership_share),
                "target_cap_mw": float(total_cap) * float(row.membership_share),
                "assigned_cap_mw": float(assigned_cap.get(country, 0.0)),
                "assigned_units": assigned_units,
                "assignment_rule": "capacity_greedy_membership",
            }
        )
    return plant_country, diag_rows


def _load_direct_thermal_data(
    *,
    units_csv: Path,
    bus_country_membership: pd.DataFrame,
    countries: list[str],
    dur_map_std: dict[tuple[str, str, str], int],
    dur_map_long: dict[tuple[str, str, str], int],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Load already disaggregated thermal units and build grouped model inputs.

    This path is used when unit-level thermal data have already been assigned to
    reduced grid buses. Units are later grouped by country, bus, fuel, technology,
    CHP flag, and maintenance-duration class so that the MIP does not need one
    binary maintenance decision per physical unit. Where the units carry an
    ERAA cost class (``eraa_class``), it is part of the grouping as well.
    """
    units = _read_csv(units_csv)
    required = {"plant_id", "bus_id", "fuel_code", "tech_norm", "installed_capacity_mw", "chp"}
    missing = required - set(units.columns)
    if missing:
        raise KeyError(f"{units_csv.name} missing columns: {sorted(missing)}")
    if units.empty:
        return (
            {
                "plants": [],
                "plant_country": {},
                "plant_fuel": {},
                "plant_tech": {},
                "plant_raw_fuel_type": {},
                "plant_raw_plant_type": {},
                "installed_capacity": {},
                "plant_bus": {},
                "plant_chp": {},
                "dur_rev_plant": {},
                "dur_rev_plant_long": {},
                "_units_df": pd.DataFrame(),
                "groups": [],
                "group_country": {},
                "group_bus": {},
                "group_fuel": {},
                "group_tech": {},
                "group_chp": {},
                "group_raw_fuel_type": {},
                "group_raw_plant_type": {},
                "n_units": {},
                "cap_unit_mw": {},
                "cap_total_mw": {},
                "dur_rev_group": {},
                "dur_rev_group_long": {},
                "group_members": {},
                "plant_group": {},
                "_groups_df": pd.DataFrame(),
                "group_marginal_cost_eur_mwh": {},
                "plant_marginal_cost_eur_mwh": {},
            },
            pd.DataFrame(),
            pd.DataFrame(),
        )

    units = units.copy()
    units["plant_id"] = units["plant_id"].astype(str).str.strip()
    units["bus_id"] = units["bus_id"].astype(str).str.strip()
    units["fuel_code"] = units["fuel_code"].astype(str).str.strip().str.upper()
    units["tech_norm"] = units["tech_norm"].astype(str).str.strip().str.upper()
    units["installed_capacity_mw"] = pd.to_numeric(units["installed_capacity_mw"], errors="coerce").fillna(0.0)
    if "marginal_cost_eur_mwh" in units.columns:
        units["marginal_cost_eur_mwh"] = pd.to_numeric(units["marginal_cost_eur_mwh"], errors="coerce")
    else:
        units["marginal_cost_eur_mwh"] = np.nan
    if "inertia_h" in units.columns:
        units["inertia_h"] = pd.to_numeric(units["inertia_h"], errors="coerce")
    else:
        units["inertia_h"] = np.nan
    units = units[units["installed_capacity_mw"] > 0.0].copy()

    membership_lookup = {
        str(bus_id): group[["country", "membership_share"]].copy()
        for bus_id, group in bus_country_membership.groupby("bus_id")
    }
    plant_country: dict[str, str] = {}
    alloc_diag_rows: list[dict[str, Any]] = []
    for bus_id, bus_units in units.groupby("bus_id", sort=False):
        assigned, diag_rows = _assign_direct_bus_units_to_countries(
            units_on_bus=bus_units,
            bus_membership=membership_lookup.get(str(bus_id), pd.DataFrame(columns=["country", "membership_share"])),
        )
        plant_country.update(assigned)
        alloc_diag_rows.extend(diag_rows)

    units["plant_country"] = units["plant_id"].map(plant_country).map(_norm_country)
    units = units[units["plant_country"].isin(set(countries))].copy()
    forced_exclusion = _forced_thermal_exclusion_mask(
        units,
        country_col="plant_country",
        fuel_col="fuel_code",
        tech_col="tech_norm",
    )
    if "country" in units.columns:
        forced_exclusion |= _forced_thermal_exclusion_mask(
            units,
            country_col="country",
            fuel_col="fuel_code",
            tech_col="tech_norm",
        )
    forced_excluded_units = units.loc[forced_exclusion].copy()
    if not forced_excluded_units.empty:
        units = units.drop(index=forced_excluded_units.index).copy()
    units["plant_fuel"] = units["fuel_code"]
    units["plant_tech"] = units["tech_norm"]
    units["raw_fuel_type"] = units["raw_fuel_type"].fillna(units["fuel_code"]).astype(str) if "raw_fuel_type" in units.columns else units["fuel_code"]
    units["raw_plant_type"] = units["raw_plant_type"].fillna(units["tech_norm"]).astype(str) if "raw_plant_type" in units.columns else units["tech_norm"]
    units["installed_capacity"] = units["installed_capacity_mw"].astype(float)
    units["plant_bus"] = units["bus_id"]
    units["plant_chp"] = units["chp"].map(_parse_bool)
    units["dur_rev_plant"] = units.apply(
        lambda row: _safe_int(row.get("dur_rev_std_weeks"), 0) if _safe_int(row.get("dur_rev_std_weeks"), 0) > 0 else lookup_rev_duration(
            country=row["plant_country"],
            fuel_code=row["plant_fuel"],
            tech=row["plant_tech"],
            dur_map=dur_map_std,
            default_by_tech=_DEFAULT_STD_REV_DUR_BY_TECH,
            default_fallback=2,
        ),
        axis=1,
    )
    units["dur_rev_plant_long"] = units.apply(
        lambda row: _cap_non_nuclear_long_revision_duration(
            duration=(
                _safe_int(row.get("dur_rev_long_weeks"), 0)
                if _safe_int(row.get("dur_rev_long_weeks"), 0) > 0
                else lookup_rev_duration(
                    country=row["plant_country"],
                    fuel_code=row["plant_fuel"],
                    tech=row["plant_tech"],
                    dur_map=dur_map_long,
                    default_by_tech=_DEFAULT_LONG_REV_DUR_BY_TECH,
                    default_fallback=4,
                )
            ),
            fuel_code=row["plant_fuel"],
            tech=row["plant_tech"],
        ),
        axis=1,
    )
    units["fallback_stage"] = "direct_input"
    units["chp_reference_stage"] = "direct_input"

    units_df = units[
        [
            "plant_id",
            "plant_country",
            "plant_fuel",
            "plant_tech",
            "raw_fuel_type",
            "raw_plant_type",
            "installed_capacity",
            "plant_bus",
            "plant_chp",
            "dur_rev_plant",
            "dur_rev_plant_long",
            "fallback_stage",
            "chp_reference_stage",
            "inertia_h",
            "marginal_cost_eur_mwh",
        ]
    ].copy()
    if _has_cost_classes(units):
        # Only inputs with ERAA cost classes carry the column, so all others keep their unit table.
        units_df["eraa_class"] = units["eraa_class"].fillna("").astype(str).str.strip()
    group_data = _build_thermal_groups(units_df)
    group_df = group_data.get("_groups_df", pd.DataFrame()).copy()

    detail_df = (
        group_df.groupby(["country", "fuel_code", "tech_norm"], as_index=False)
        .agg(
            target_cap_mw=("cap_total_mw", "sum"),
            target_n_units=("n_units", "sum"),
        )
        .assign(
            candidate_rows=lambda df: df["target_n_units"].astype(int),
            basis_cap_mw=lambda df: df["target_cap_mw"].astype(float),
            basis_n_units=lambda df: df["target_n_units"].astype(float),
            fallback_stage="direct_input",
            chp_reference_stage="direct_input",
            chp_assigned_units=0,
            matched=True,
        )
        if not group_df.empty
        else pd.DataFrame()
    )
    if not forced_excluded_units.empty:
        excluded_detail = (
            forced_excluded_units.groupby(["plant_country", "fuel_code", "tech_norm"], as_index=False)
            .agg(
                target_cap_mw=("installed_capacity_mw", "sum"),
                target_n_units=("plant_id", "count"),
            )
            .rename(columns={"plant_country": "country"})
            .assign(
                candidate_rows=0,
                basis_cap_mw=0.0,
                basis_n_units=0.0,
                fallback_stage="forced_policy_exclusion",
                chp_reference_stage="forced_policy_exclusion",
                chp_assigned_units=0,
                matched=False,
                exclusion_reason="de_lu_nuclear_phaseout_2025",
            )
        )
        detail_df = pd.concat([detail_df, excluded_detail], ignore_index=True, sort=False)

    alloc_df = (
        units_df.groupby(["plant_country", "plant_fuel", "plant_tech", "plant_bus"], as_index=False)
        .agg(
            assigned_units=("plant_id", "count"),
            assigned_cap_mw=("installed_capacity", "sum"),
        )
        .rename(
            columns={
                "plant_country": "country",
                "plant_fuel": "fuel_code",
                "plant_tech": "tech_norm",
                "plant_bus": "bus_id",
            }
        )
        .assign(fallback_stage="direct_input", bus_rank=0)
        if not units_df.empty
        else pd.DataFrame(columns=["country", "fuel_code", "tech_norm", "bus_id", "assigned_units", "assigned_cap_mw", "fallback_stage", "bus_rank"])
    )

    thermal_data = {
        "plants": units_df["plant_id"].astype(str).tolist() if not units_df.empty else [],
        "plant_country": dict(zip(units_df["plant_id"], units_df["plant_country"])) if not units_df.empty else {},
        "plant_fuel": dict(zip(units_df["plant_id"], units_df["plant_fuel"])) if not units_df.empty else {},
        "plant_tech": dict(zip(units_df["plant_id"], units_df["plant_tech"])) if not units_df.empty else {},
        "plant_raw_fuel_type": dict(zip(units_df["plant_id"], units_df["raw_fuel_type"])) if not units_df.empty else {},
        "plant_raw_plant_type": dict(zip(units_df["plant_id"], units_df["raw_plant_type"])) if not units_df.empty else {},
        "installed_capacity": dict(zip(units_df["plant_id"], units_df["installed_capacity"])) if not units_df.empty else {},
        "plant_bus": dict(zip(units_df["plant_id"], units_df["plant_bus"])) if not units_df.empty else {},
        "plant_chp": dict(zip(units_df["plant_id"], units_df["plant_chp"])) if not units_df.empty else {},
        "dur_rev_plant": dict(zip(units_df["plant_id"], units_df["dur_rev_plant"])) if not units_df.empty else {},
        "dur_rev_plant_long": dict(zip(units_df["plant_id"], units_df["dur_rev_plant_long"])) if not units_df.empty else {},
        "_units_df": units_df,
        **group_data,
    }
    thermal_data["group_marginal_cost_eur_mwh"] = {
        str(row.group_id): float(row.marginal_cost_eur_mwh)
        for row in group_df.itertuples(index=False)
        if pd.notna(getattr(row, "marginal_cost_eur_mwh", np.nan))
    } if not group_df.empty and "marginal_cost_eur_mwh" in group_df.columns else {}
    thermal_data["plant_marginal_cost_eur_mwh"] = {
        str(row.plant_id): float(row.marginal_cost_eur_mwh)
        for row in units_df.itertuples(index=False)
        if pd.notna(getattr(row, "marginal_cost_eur_mwh", np.nan))
    } if not units_df.empty else {}

    if alloc_diag_rows:
        alloc_membership_df = pd.DataFrame(alloc_diag_rows)
        alloc_df = alloc_df.merge(
            alloc_membership_df[["bus_id", "country", "assignment_rule"]],
            how="left",
            on=["bus_id", "country"],
        )

    return thermal_data, detail_df, alloc_df


def _norm_scenario_key(value: Any) -> str:
    return str(value or "").strip().casefold()


def _load_disaggregated_bess_capacity(
    *,
    bess_csv: Path,
    ref_year: int,
    scenario: str,
    countries: list[str],
    years: list[int],
    weeks: list[int],
    bus_country_membership: pd.DataFrame,
) -> tuple[dict[str, float], dict[tuple[int, str, int], float], dict[tuple[int, str, str, int], float], pd.DataFrame]:
    df = _read_csv_auto(bess_csv)
    bus_col = "bus_id" if "bus_id" in df.columns else "bus"
    required = {bus_col}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"{bess_csv.name} missing columns: {sorted(missing)}")

    work = df.copy()
    if "technology" in work.columns:
        tech = work["technology"].astype(str).str.strip().str.lower()
        if tech.eq("battery").any():
            work = work[tech.eq("battery")].copy()

    year_col = "target_year" if "target_year" in work.columns else ("year" if "year" in work.columns else None)
    if year_col is not None:
        work["_year"] = pd.to_numeric(work[year_col], errors="coerce").fillna(-1).astype(int)
        work = work[work["_year"].eq(int(ref_year))].copy()
    if "scenario" in work.columns:
        requested = _norm_scenario_key(scenario)
        work["_scenario"] = work["scenario"].map(_norm_scenario_key)
        if requested and work["_scenario"].eq(requested).any():
            work = work[work["_scenario"].eq(requested)].copy()

    work["bus_id"] = work[bus_col].astype(str).str.strip()
    work = work[work["bus_id"].ne("")].copy()

    if "effective_capacity_mw" in work.columns:
        work["effective_capacity_mw"] = pd.to_numeric(work["effective_capacity_mw"], errors="coerce").fillna(0.0)
    elif "capacity_mw" in work.columns:
        work["effective_capacity_mw"] = pd.to_numeric(work["capacity_mw"], errors="coerce").fillna(0.0)
    elif "discharging_power_mw" in work.columns:
        work["discharging_power_mw"] = pd.to_numeric(work["discharging_power_mw"], errors="coerce").fillna(0.0)
        eff = pd.to_numeric(work["eff"], errors="coerce").fillna(1.0) if "eff" in work.columns else 1.0
        work["effective_capacity_mw"] = work["discharging_power_mw"] * eff
    else:
        raise KeyError(f"{bess_csv.name} must contain effective_capacity_mw, capacity_mw, or discharging_power_mw.")
    work = work[work["effective_capacity_mw"] > 0.0].copy()

    membership = (
        bus_country_membership[["bus_id", "country", "membership_share"]]
        .drop_duplicates()
        .rename(columns={"country": "physical_country"})
    )
    work = work.merge(membership, how="left", on="bus_id", validate="many_to_many")
    work["physical_country"] = work["physical_country"].map(_norm_country)
    work["membership_share"] = pd.to_numeric(work["membership_share"], errors="coerce").fillna(1.0)
    work["effective_capacity_country_mw"] = work["effective_capacity_mw"] * work["membership_share"]
    work = work[work["physical_country"].isin(set(countries))].copy()

    week_col = "week" if "week" in work.columns else None
    if week_col is not None:
        work["week_input"] = pd.to_numeric(work["week"], errors="coerce").fillna(-1).astype(int)
        work = work[work["week_input"].between(1, len(weeks))].copy()
        work["week"] = work["week_input"] - 1

    if work.empty:
        empty_diag = pd.DataFrame(columns=["country", "group_key", "target_capacity_mw", "basis_capacity_mw", "fallback_mode", "n_buses"])
        return {country: 0.0 for country in countries}, {}, {}, empty_diag

    grouped_cols = ["physical_country", "bus_id"] + (["week"] if week_col is not None else [])
    work = (
        work.groupby(grouped_cols, as_index=False)["effective_capacity_country_mw"]
        .sum()
        .rename(columns={"physical_country": "country", "effective_capacity_country_mw": "effective_capacity_mw"})
    )

    bess_cap_country_bus: dict[tuple[int, str, str, int], float] = {}
    bess_cap_bus: dict[tuple[int, str, int], float] = defaultdict(float)
    if week_col is not None:
        for y in years:
            for row in work.itertuples(index=False):
                value = float(row.effective_capacity_mw)
                bess_cap_country_bus[(y, str(row.country), str(row.bus_id), int(row.week))] = value
                bess_cap_bus[(y, str(row.bus_id), int(row.week))] += value
        country_totals = (
            work.groupby(["country", "week"], as_index=False)["effective_capacity_mw"]
            .sum()
            .groupby("country", as_index=False)["effective_capacity_mw"]
            .max()
        )
    else:
        for y in years:
            for row in work.itertuples(index=False):
                value = float(row.effective_capacity_mw)
                for w in weeks:
                    bess_cap_country_bus[(y, str(row.country), str(row.bus_id), int(w))] = value
                    bess_cap_bus[(y, str(row.bus_id), int(w))] += value
        country_totals = work.groupby("country", as_index=False)["effective_capacity_mw"].sum()

    bess = {country: 0.0 for country in countries}
    for row in country_totals.itertuples(index=False):
        bess[str(row.country)] = float(row.effective_capacity_mw)

    diag = country_totals.rename(columns={"effective_capacity_mw": "target_capacity_mw"}).copy()
    diag = diag.merge(
        work.groupby("country", as_index=False)["bus_id"].nunique().rename(columns={"bus_id": "n_buses"}),
        how="left",
        on="country",
    )
    diag = diag.sort_values("country").reset_index(drop=True)
    diag["group_key"] = "battery"
    diag["basis_capacity_mw"] = diag["target_capacity_mw"]
    diag["fallback_mode"] = "pre_disaggregated_bess"
    diag = diag[["country", "group_key", "target_capacity_mw", "basis_capacity_mw", "fallback_mode", "n_buses"]]
    return bess, dict(bess_cap_bus), dict(bess_cap_country_bus), diag


def _resolve_countries(countries_use: Iterable[str]) -> list[str]:
    countries = [_norm_country(c) for c in countries_use if str(c).strip()]
    if any(country in {"ALL", "*"} for country in countries):
        return []
    seen: set[str] = set()
    out: list[str] = []
    for country in countries:
        if country not in seen:
            seen.add(country)
            out.append(country)
    return out


def _expand_excluded_countries(
    countries_exclude: Iterable[str] | None,
    country_aggregation: Mapping[str, Any],
) -> set[str]:
    excluded = set(_resolve_countries(countries_exclude or []))
    if not excluded:
        return set()

    source_to_target = {
        _norm_country(source): _norm_country(target)
        for source, target in dict(country_aggregation.get("source_to_target", {})).items()
    }
    target_to_sources = {
        _norm_country(target): [_norm_country(source) for source in sources if _norm_country(source)]
        for target, sources in dict(country_aggregation.get("target_to_sources", {})).items()
    }

    changed = True
    while changed:
        changed = False
        for country in list(excluded):
            target = source_to_target.get(country)
            if target and target not in excluded:
                excluded.add(target)
                changed = True
            for source in target_to_sources.get(country, []):
                if source and source not in excluded:
                    excluded.add(source)
                    changed = True
    return excluded


def _is_thermal_row(raw_fuel: Any, raw_set: Any) -> bool:
    fuel_norm = str(raw_fuel or "").strip().upper()
    set_norm = str(raw_set or "").strip().upper()
    if "STORE" in set_norm:
        return False
    return not any(token in fuel_norm for token in NON_THERMAL_FUEL_TOKENS)


def _build_cluster_country_weights(buses_with_clusters_csv: Path) -> pd.DataFrame:
    df = _read_csv(buses_with_clusters_csv)
    req = {"cluster_id", "country"}
    missing = req - set(df.columns)
    if missing:
        raise KeyError(f"Missing columns in {buses_with_clusters_csv}: {sorted(missing)}")

    df["cluster_id"] = df["cluster_id"].astype(str)
    df["country"] = df["country"].map(_norm_country)

    weights = (
        df.groupby(["cluster_id", "country"], as_index=False)
        .size()
        .rename(columns={"size": "member_buses"})
    )
    weights["cluster_total_buses"] = weights.groupby("cluster_id")["member_buses"].transform("sum")
    weights["country_share"] = weights["member_buses"] / weights["cluster_total_buses"]
    return weights


def _build_bus_country_membership(
    *,
    buses_csv: Path,
    cluster_weights: pd.DataFrame,
    country_allocation_mode: str,
) -> pd.DataFrame:
    buses = _read_csv(buses_csv)
    if "dc" in buses:
        buses = buses.loc[~buses.dc.astype(str).str.lower().isin(["t", "true", "1"])].copy()
    req = {"bus_id", "country"}
    missing = req - set(buses.columns)
    if missing:
        raise KeyError(f"Missing columns in {buses_csv}: {sorted(missing)}")

    cluster_map = {
        cluster_id: group[["country", "country_share"]].to_dict("records")
        for cluster_id, group in cluster_weights.groupby("cluster_id")
    }

    rows: list[dict[str, Any]] = []
    for row in buses.itertuples(index=False):
        bus_id = str(row.bus_id)
        physical_country = _norm_country(getattr(row, "country", ""))
        allocations = [{"country": physical_country, "share": 1.0, "country_source": "bus_country"}]
        if country_allocation_mode == "split_cluster_members":
            candidates = cluster_map.get(bus_id, [])
            if candidates:
                allocations = [
                    {
                        "country": _norm_country(item["country"]),
                        "share": float(item["country_share"]),
                        "country_source": "split_cluster_members",
                    }
                    for item in candidates
                ]

        for alloc in allocations:
            rows.append(
                {
                    "bus_id": bus_id,
                    "country": alloc["country"],
                    "membership_share": float(alloc["share"]),
                    "physical_country": physical_country,
                    "country_source": alloc["country_source"],
                    "lat": _safe_float(getattr(row, "lat", np.nan), np.nan),
                    "lon": _safe_float(getattr(row, "lon", np.nan), np.nan),
                }
            )

    return pd.DataFrame(rows).drop_duplicates(subset=["bus_id", "country"])


def _load_network_plant_rows(
    *,
    plants_csv: Path,
    buses_csv: Path,
    bus_country_membership: pd.DataFrame,
) -> pd.DataFrame:
    plants = _read_csv(plants_csv)
    buses = _read_csv(buses_csv)
    req_plants = {"bus_id", "Fueltype", "Technology", "Set", "Capacity", "n_plants"}
    req_buses = {"bus_id", "country"}
    missing_plants = req_plants - set(plants.columns)
    missing_buses = req_buses - set(buses.columns)
    if missing_plants:
        raise KeyError(f"Missing columns in {plants_csv}: {sorted(missing_plants)}")
    if missing_buses:
        raise KeyError(f"Missing columns in {buses_csv}: {sorted(missing_buses)}")

    plants = plants.copy()
    if "country" in plants.columns:
        plants = plants.rename(columns={"country": "plant_country"})

    buses = buses[["bus_id", "country"]].copy()
    buses["physical_country"] = buses["country"].map(_norm_country)
    merged = plants.merge(buses[["bus_id", "physical_country"]], how="left", on="bus_id", validate="many_to_one")
    membership = bus_country_membership[["bus_id", "country", "membership_share", "country_source"]].rename(
        columns={"country": "membership_country"}
    )
    merged = merged.merge(
        membership,
        how="left",
        on="bus_id",
        validate="many_to_many",
    )
    country_fallback = merged["physical_country"]
    if "plant_country" in merged.columns:
        country_fallback = merged["plant_country"].fillna(country_fallback)
    merged["country"] = merged["membership_country"].fillna(country_fallback).map(_norm_country)
    merged["membership_share"] = pd.to_numeric(merged["membership_share"], errors="coerce").fillna(1.0)

    rows: list[dict[str, Any]] = []
    for row in merged.itertuples(index=False):
        cap = _safe_float(row.Capacity)
        units = _safe_float(row.n_plants)
        if cap <= 0.0:
            continue
        share = max(0.0, _safe_float(getattr(row, "membership_share", 1.0), 1.0))
        rows.append(
            {
                "bus_id": str(row.bus_id),
                "country": _norm_country(getattr(row, "country", "")),
                "physical_country": _norm_country(getattr(row, "physical_country", "")),
                "country_source": getattr(row, "country_source", "bus_country"),
                "fueltype": str(row.Fueltype or "").strip(),
                "technology": str(row.Technology or "").strip(),
                "set_name": str(getattr(row, "Set", "") or "").strip(),
                "capacity_mw": cap * share,
                "n_plants": units * share,
            }
        )

    return pd.DataFrame(rows)


def _has_cost_classes(units: pd.DataFrame) -> bool:
    """True if at least one unit has an ERAA cost class (``eraa_class`` present and not empty)."""
    if "eraa_class" not in units.columns:
        return False
    return bool(units["eraa_class"].fillna("").astype(str).str.strip().ne("").any())


def _build_thermal_groups(units_df: pd.DataFrame) -> dict[str, Any]:
    """Group compatible thermal units while retaining their plant membership, capacities and operating costs."""
    if units_df.empty:
        return {
            "groups": [],
            "group_country": {},
            "group_bus": {},
            "group_fuel": {},
            "group_tech": {},
            "group_chp": {},
            "group_raw_fuel_type": {},
            "group_raw_plant_type": {},
            "n_units": {},
            "cap_unit_mw": {},
            "cap_total_mw": {},
            "dur_rev_group": {},
            "dur_rev_group_long": {},
            "group_members": {},
            "plant_group": {},
            "_groups_df": pd.DataFrame(),
        }

    work = units_df.copy()
    work["plant_chp"] = work["plant_chp"].fillna(False).astype(bool)
    work["installed_capacity_key"] = work["installed_capacity"].round(6)
    if "inertia_h" not in work.columns:
        work["inertia_h"] = np.nan
    if "marginal_cost_eur_mwh" not in work.columns:
        work["marginal_cost_eur_mwh"] = np.nan

    group_cols = [
        "plant_country",
        "plant_bus",
        "plant_fuel",
        "plant_tech",
        "plant_chp",
        "dur_rev_plant",
        "dur_rev_plant_long",
        "installed_capacity_key",
    ]
    # Units of different ERAA cost classes differ in marginal cost, which a
    # common group would average. The class therefore joins the key, but only
    # where the input has classes: all other inputs keep their groups, group
    # ids and group order.
    class_cols: list[str] = []
    if _has_cost_classes(work):
        work["eraa_class"] = work["eraa_class"].fillna("").astype(str).str.strip()
        class_cols = ["eraa_class"]
    grouped = (
        work.groupby([*group_cols, *class_cols], as_index=False)
        .agg(
            n_units=("plant_id", "count"),
            cap_total_mw=("installed_capacity", "sum"),
            raw_fuel_type=("raw_fuel_type", "first"),
            raw_plant_type=("raw_plant_type", "first"),
            fallback_stage=("fallback_stage", "first"),
            chp_reference_stage=("chp_reference_stage", "first"),
            chp_assigned_units=("plant_chp", "sum"),
            inertia_h=("inertia_h", "mean"),
            marginal_cost_eur_mwh=("marginal_cost_eur_mwh", "mean"),
        )
        .rename(
            columns={
                "plant_country": "country",
                "plant_bus": "bus_id",
                "plant_fuel": "fuel_code",
                "plant_tech": "tech_norm",
                "plant_chp": "chp_flag",
                "dur_rev_plant": "dur_rev_group",
                "dur_rev_plant_long": "dur_rev_group_long",
            }
        )
    )
    grouped["cap_unit_mw"] = grouped["installed_capacity_key"].astype(float)
    grouped = grouped.drop(columns=["installed_capacity_key"])
    grouped = grouped.sort_values(
        ["country", "bus_id", "fuel_code", "tech_norm", "chp_flag", "cap_unit_mw", *class_cols]
    ).reset_index(drop=True)
    grouped["group_id"] = [
        f"grp|{row.country}|{row.bus_id}|{row.fuel_code}|{row.tech_norm}|{int(bool(row.chp_flag))}|{idx + 1:06d}"
        for idx, row in enumerate(grouped.itertuples(index=False))
    ]

    members = (
        work.merge(
            grouped[
                [
                    "group_id",
                    "country",
                    "bus_id",
                    "fuel_code",
                    "tech_norm",
                    "chp_flag",
                    "dur_rev_group",
                    "dur_rev_group_long",
                    "cap_unit_mw",
                    *class_cols,
                ]
            ],
            how="left",
            left_on=[
                "plant_country",
                "plant_bus",
                "plant_fuel",
                "plant_tech",
                "plant_chp",
                "dur_rev_plant",
                "dur_rev_plant_long",
                "installed_capacity_key",
                *class_cols,
            ],
            right_on=[
                "country",
                "bus_id",
                "fuel_code",
                "tech_norm",
                "chp_flag",
                "dur_rev_group",
                "dur_rev_group_long",
                "cap_unit_mw",
                *class_cols,
            ],
            validate="many_to_one",
        )
        .groupby("group_id")["plant_id"]
        .apply(list)
        .to_dict()
    )
    plant_group = {
        str(row.plant_id): str(row.group_id)
        for row in work.merge(
            grouped[
                [
                    "group_id",
                    "country",
                    "bus_id",
                    "fuel_code",
                    "tech_norm",
                    "chp_flag",
                    "dur_rev_group",
                    "dur_rev_group_long",
                    "cap_unit_mw",
                    *class_cols,
                ]
            ],
            how="left",
            left_on=[
                "plant_country",
                "plant_bus",
                "plant_fuel",
                "plant_tech",
                "plant_chp",
                "dur_rev_plant",
                "dur_rev_plant_long",
                "installed_capacity_key",
                *class_cols,
            ],
            right_on=[
                "country",
                "bus_id",
                "fuel_code",
                "tech_norm",
                "chp_flag",
                "dur_rev_group",
                "dur_rev_group_long",
                "cap_unit_mw",
                *class_cols,
            ],
            validate="many_to_one",
        ).itertuples(index=False)
    }

    return {
        "groups": grouped["group_id"].astype(str).tolist(),
        "group_country": dict(zip(grouped["group_id"], grouped["country"])),
        "group_bus": dict(zip(grouped["group_id"], grouped["bus_id"])),
        "group_fuel": dict(zip(grouped["group_id"], grouped["fuel_code"])),
        "group_tech": dict(zip(grouped["group_id"], grouped["tech_norm"])),
        "group_chp": dict(zip(grouped["group_id"], grouped["chp_flag"].astype(bool))),
        "group_raw_fuel_type": dict(zip(grouped["group_id"], grouped["raw_fuel_type"].fillna("").astype(str))),
        "group_raw_plant_type": dict(zip(grouped["group_id"], grouped["raw_plant_type"].fillna("").astype(str))),
        "n_units": dict(zip(grouped["group_id"], grouped["n_units"].astype(int))),
        "cap_unit_mw": dict(zip(grouped["group_id"], grouped["cap_unit_mw"].astype(float))),
        "cap_total_mw": dict(zip(grouped["group_id"], grouped["cap_total_mw"].astype(float))),
        "dur_rev_group": dict(zip(grouped["group_id"], grouped["dur_rev_group"].astype(int))),
        "dur_rev_group_long": dict(zip(grouped["group_id"], grouped["dur_rev_group_long"].astype(int))),
        "group_members": {str(k): [str(v) for v in vals] for k, vals in members.items()},
        "plant_group": plant_group,
        "_groups_df": grouped,
        "group_marginal_cost_eur_mwh": {
            str(row.group_id): float(row.marginal_cost_eur_mwh)
            for row in grouped.itertuples(index=False)
            if pd.notna(getattr(row, "marginal_cost_eur_mwh", np.nan))
        },
    }


def _norm_hydro_basis_kind(raw_fuel: Any, raw_tech: Any) -> str | None:
    if str(raw_fuel or "").strip().upper() != "HYDRO":
        return None
    tech = str(raw_tech or "").strip().upper()
    if tech == "PUMPED STORAGE":
        return "ps"
    if tech == "RESERVOIR":
        return "wr"
    if tech == "RUN-OF-RIVER":
        return "ror+p"
    return None


def _norm_wind_kind(raw_tech: Any) -> str:
    tech = str(raw_tech or "").strip().upper()
    return "offshore" if tech == "OFFSHORE" else "onshore"


def _classify_primary_basis_usage(row: pd.Series) -> str:
    fuel = str(row.get("fueltype", "") or "")
    tech = str(row.get("technology", "") or "")
    set_name = str(row.get("set_name", "") or "")
    fuel_upper = fuel.strip().upper()
    if _is_thermal_row(fuel, set_name):
        return "thermal_basis"
    if fuel_upper == "BATTERY":
        return "battery_basis"
    hydro_kind = _norm_hydro_basis_kind(fuel, tech)
    if hydro_kind is not None:
        return f"hydro_{hydro_kind}_basis"
    if fuel_upper == "SOLAR":
        return "solar_basis"
    if fuel_upper == "WIND":
        return f"wind_{_norm_wind_kind(tech)}_basis"
    return "residual_candidate"


_NESTED_COUNTRY_WEEK_KEYS = (
    "peak_load_week",
    "res_avail",
)

_TUPLE_WEATHER_WEEK_POSITIONS = {
    "peak_load_bus": 2,
    "peak_load_country_bus": 3,
    "res_avail_bus": 2,
    "res_avail_country_bus": 3,
    "bess_cap_bus": 2,
    "bess_cap_country_bus": 3,
    "other_res_cap_bus": 2,
    "other_res_cap_country_bus": 3,
    "other_nonres_cap_bus": 2,
    "other_nonres_cap_country_bus": 3,
    "dsr_cap_bus": 2,
    "dsr_cap_country_bus": 3,
    "hydro_turb_stor": 3,
    "hydro_turb_ror": 2,
    "hydro_turb_stor_bus": 2,
    "hydro_turb_stor_country_bus": 3,
    "hydro_ror_bus": 2,
    "hydro_ror_country_bus": 3,
}


def _remap_nested_country_week_values(
    values: Mapping[int, Mapping[str, Mapping[int, float]]],
    *,
    scenario_years: list[int],
    countries: list[str],
    start_week: int,
    num_weeks: int,
) -> dict[int, dict[str, dict[int, float]]]:
    remapped: dict[int, dict[str, dict[int, float]]] = {}
    for scenario_year in scenario_years:
        remapped[int(scenario_year)] = {}
        for country in countries:
            remapped[int(scenario_year)][str(country)] = {}
            for model_week in range(int(num_weeks)):
                source_year, source_week = source_weather_slot(
                    int(scenario_year),
                    model_week,
                    start_week=int(start_week),
                    num_weeks=int(num_weeks),
                )
                try:
                    value = values[int(source_year)][str(country)][int(source_week)]
                except KeyError as exc:
                    raise KeyError(
                        "Missing source weather slot while building maintenance year: "
                        f"scenario_year={scenario_year}, model_week={model_week}, "
                        f"source_year={source_year}, source_week={source_week}, country={country}."
                    ) from exc
                remapped[int(scenario_year)][str(country)][int(model_week)] = float(value)
    return remapped


def _remap_tuple_weather_week_values(
    values: Mapping[tuple[Any, ...], Any],
    *,
    scenario_years: list[int],
    start_week: int,
    num_weeks: int,
    week_position: int,
) -> dict[tuple[Any, ...], Any]:
    values_by_slot: dict[tuple[int, int], list[tuple[tuple[Any, ...], Any]]] = defaultdict(list)
    for raw_key, value in values.items():
        key = tuple(raw_key)
        values_by_slot[(int(key[0]), int(key[int(week_position)]))].append((key, value))

    remapped: dict[tuple[Any, ...], Any] = {}
    for scenario_year in scenario_years:
        for model_week in range(int(num_weeks)):
            source_year, source_week = source_weather_slot(
                int(scenario_year),
                model_week,
                start_week=int(start_week),
                num_weeks=int(num_weeks),
            )
            for source_key, value in values_by_slot.get((int(source_year), int(source_week)), []):
                target_key = list(source_key)
                target_key[0] = int(scenario_year)
                target_key[int(week_position)] = int(model_week)
                remapped[tuple(target_key)] = value
    return remapped


def _apply_maintenance_year_profile(
    data: dict[str, Any],
    *,
    profile_key: str,
    scenario_years: list[int],
    source_years: list[int],
    start_week: int,
    num_weeks: int,
) -> dict[str, Any]:
    """Reindex the weekly inputs from source calendar years onto the selected maintenance horizons."""
    countries = [str(country) for country in data.get("countries", [])]
    for key in _NESTED_COUNTRY_WEEK_KEYS:
        data[key] = _remap_nested_country_week_values(
            data[key],
            scenario_years=scenario_years,
            countries=countries,
            start_week=int(start_week),
            num_weeks=int(num_weeks),
        )
    for key, week_position in _TUPLE_WEATHER_WEEK_POSITIONS.items():
        data[key] = _remap_tuple_weather_week_values(
            data.get(key, {}),
            scenario_years=scenario_years,
            start_week=int(start_week),
            num_weeks=int(num_weeks),
            week_position=int(week_position),
        )

    data["years"] = list(scenario_years)
    data["weeks"] = list(range(int(num_weeks)))
    data["maintenance_year_profile"] = str(profile_key)
    data["maintenance_year_start_week"] = int(start_week)
    data["maintenance_year_source_weather_years"] = list(source_years)
    data["maintenance_year_week_mapping"] = maintenance_year_week_mapping(
        scenario_years,
        start_week=int(start_week),
        num_weeks=int(num_weeks),
    )
    return data

def prepare_year_inputs(
    *,
    base_input_dir: Path,
    base_output_dir: Path,
    ref_year: int,
    num_weeks: int,
    countries_use: list[str],
    weather_years: list[int],
    files: Mapping[str, str],
    countries_exclude: list[str] | None = None,
    scenario: str = DEFAULT_SCENARIO,
    network_country_allocation_mode: str = "split_cluster_members",
    input_model_name: str,
    load_ntc: bool = True,
    include_other_res: bool = False,
    include_other_nonres: bool = False,
    scale_power_to_gw: bool = False,
    power_zero_tol_gw: float = POWER_ZERO_TOL_GW,
    revision_duration_source: str = "historical",
    ac_line_maintenance_frequency_per_year: int = DEFAULT_AC_LINE_MAINTENANCE_FREQUENCY_PER_YEAR,
    ac_line_maintenance_duration_weeks: int = DEFAULT_AC_LINE_MAINTENANCE_DURATION_WEEKS,
    dc_link_maintenance_frequency_per_year: int = DEFAULT_DC_LINK_MAINTENANCE_FREQUENCY_PER_YEAR,
    dc_link_maintenance_duration_weeks: int = DEFAULT_DC_LINK_MAINTENANCE_DURATION_WEEKS,
    disaggregate_parallel_ac_lines: bool = False,
    exempt_single_ac_connections_from_maintenance: bool = DEFAULT_EXEMPT_SINGLE_AC_CONNECTIONS_FROM_MAINTENANCE,
    maintenance_year_profile: str = DEFAULT_MAINTENANCE_YEAR_PROFILE,
    maintenance_year_first_weather_year: int | None = None,
    maintenance_year_last_weather_year: int | None = None,
) -> dict[str, Any]:
    """Build the complete solver input dictionary for one TYNDP target year.

    The returned dictionary contains all indexed sets, time series, asset
    parameters, maintenance durations, grid topology, and diagnostic metadata
    required by the optimization and heuristic. The function is intentionally
    strict about input discovery and target-year filtering, because silent mixing
    of 2030/2040/2050 assumptions would invalidate the paper experiments.
    All resource inputs are the direct bus allocations of network_disaggregation
    (or of prepare_actual_2025_opf_inputs.py); a missing file is an error.
    """
    total_start = time.perf_counter()
    maintenance_profile = get_maintenance_year_profile(maintenance_year_profile)
    scenario_weather_years = validate_weather_years(
        weather_years,
        profile=maintenance_profile,
        first_weather_year=maintenance_year_first_weather_year,
        last_weather_year=maintenance_year_last_weather_year,
    )
    source_weather_years = required_source_weather_years(
        scenario_weather_years,
        start_week=int(maintenance_profile.start_week),
        num_weeks=int(num_weeks),
    )
    _opf_log(
        f"Preprocessing started for ref_year={ref_year}, scale_power_to_gw={scale_power_to_gw}, "
        f"input_model_name={input_model_name}, "
        f"disaggregate_parallel_ac_lines={bool(disaggregate_parallel_ac_lines)}, "
        f"exempt_single_ac_connections_from_maintenance="
        f"{bool(exempt_single_ac_connections_from_maintenance)}, "
        f"maintenance_year_profile={maintenance_profile.key}, "
        f"maintenance_year_start_week={maintenance_profile.start_week}"
    )
    requested_countries = _resolve_countries(countries_use)
    scenario_wy_min = int(scenario_weather_years[0])
    scenario_wy_max = int(scenario_weather_years[-1])

    output_dir = Path(base_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    discovered_paths = _discover_single_year_input_paths(
        base_input_dir,
        ref_year,
        input_model_name=input_model_name,
        files=files,
    )
    _opf_log(
        "Input discovery complete: "
        f"keys={sorted(discovered_paths.keys())}"
    )

    if load_ntc:
        p_ntc = discovered_paths.get("DIRECT_NTC") or _resolve_config_input_path(base_input_dir, files, "NTC")
    else:
        p_ntc = None
    p_disagg_load = discovered_paths.get("DIRECT_LOAD")
    p_fr = _resolve_config_input_path(base_input_dir, files, "FR")
    p_bess_disagg = discovered_paths.get("DIRECT_BESS")
    p_country_aggregation_map = discovered_paths.get("COUNTRY_AGGREGATION_MAP")
    p_weights = _resolve_config_input_path(base_input_dir, files, "WEATHER_WEIGHTS")
    p_weather_week_schedule = _resolve_config_input_path(base_input_dir, files, "WEATHER_WEEK_SCHEDULE")
    p_maxrev = _resolve_config_input_path(base_input_dir, files, "MAX_REV_PLANTS")
    raw_p_dur_std = _resolve_config_input_raw_path(base_input_dir, files, "REV_DUR_STD", ref_year=ref_year)
    raw_p_dur_long = _resolve_config_input_raw_path(base_input_dir, files, "REV_DUR_LONG", ref_year=ref_year)
    p_dur_std = _path_if_exists(raw_p_dur_std)
    p_dur_long = _path_if_exists(raw_p_dur_long)
    p_inertia_factors = _resolve_config_input_path(base_input_dir, files, "INERTIA_FACTORS")

    p_direct_hydro_caps = discovered_paths.get("DIRECT_HYDRO_CAPACITIES")
    p_direct_hydro_cons = discovered_paths.get("DIRECT_HYDRO_CONSTRAINTS")
    p_direct_res = discovered_paths.get("DIRECT_RES")
    p_direct_thermal_units = discovered_paths.get("DIRECT_THERMAL_UNITS")
    p_direct_other_res = discovered_paths.get("DIRECT_OTHER_RES")
    p_direct_other_nonres = discovered_paths.get("DIRECT_OTHER_NONRES")
    p_direct_other_res_availability = discovered_paths.get("DIRECT_OTHER_RES_AVAILABILITY")
    p_direct_other_nonres_availability = discovered_paths.get("DIRECT_OTHER_NONRES_AVAILABILITY")
    p_direct_dsr_capacity = discovered_paths.get("DIRECT_DSR_CAPACITY")
    p_direct_dsr_availability = discovered_paths.get("DIRECT_DSR_AVAILABILITY")

    p_network_buses = discovered_paths.get("NETWORK_BUSES") or _resolve_config_input_path(base_input_dir, files, "NETWORK_BUSES")
    p_network_plants = discovered_paths.get("NETWORK_PLANTS") or _resolve_config_input_path(base_input_dir, files, "NETWORK_PLANTS")
    p_network_lines = discovered_paths.get("NETWORK_LINES") or _resolve_config_input_path(base_input_dir, files, "NETWORK_LINES")
    p_network_transformers = discovered_paths.get("NETWORK_TRANSFORMERS") or _resolve_config_input_path(base_input_dir, files, "NETWORK_TRANSFORMERS")
    p_network_links = discovered_paths.get("NETWORK_LINKS") or _resolve_config_input_path(base_input_dir, files, "NETWORK_LINKS")
    p_network_converters = discovered_paths.get("NETWORK_CONVERTERS") or _resolve_config_input_path(base_input_dir, files, "NETWORK_CONVERTERS")
    p_network_clusters = discovered_paths.get("NETWORK_BUSES_WITH_CLUSTERS") or _resolve_config_input_path(base_input_dir, files, "NETWORK_BUSES_WITH_CLUSTERS")
    resolved_input_paths: dict[str, Path | None] = {
        "NTC": p_ntc,
        "DIRECT_LOAD": p_disagg_load,
        "FR": p_fr,
        "DIRECT_BESS": p_bess_disagg,
        "COUNTRY_AGGREGATION_MAP": p_country_aggregation_map,
        "WEATHER_WEIGHTS": p_weights,
        "WEATHER_WEEK_SCHEDULE": p_weather_week_schedule,
        "MAX_REV_PLANTS": p_maxrev,
        "REV_DUR_STD": p_dur_std,
        "REV_DUR_LONG": p_dur_long,
        "INERTIA_FACTORS": p_inertia_factors,
        "DIRECT_HYDRO_CAPACITIES": p_direct_hydro_caps,
        "DIRECT_HYDRO_CONSTRAINTS": p_direct_hydro_cons,
        "DIRECT_RES": p_direct_res,
        "DIRECT_THERMAL_UNITS": p_direct_thermal_units,
        "DIRECT_OTHER_RES": p_direct_other_res,
        "DIRECT_OTHER_NONRES": p_direct_other_nonres,
        "DIRECT_OTHER_RES_AVAILABILITY": p_direct_other_res_availability,
        "DIRECT_OTHER_NONRES_AVAILABILITY": p_direct_other_nonres_availability,
        "DIRECT_DSR_CAPACITY": p_direct_dsr_capacity,
        "DIRECT_DSR_AVAILABILITY": p_direct_dsr_availability,
        "NETWORK_BUSES": p_network_buses,
        "NETWORK_PLANTS": p_network_plants,
        "NETWORK_LINES": p_network_lines,
        "NETWORK_TRANSFORMERS": p_network_transformers,
        "NETWORK_LINKS": p_network_links,
        "NETWORK_CONVERTERS": p_network_converters,
        "NETWORK_BUSES_WITH_CLUSTERS": p_network_clusters,
    }
    required_input_keys = {
        "WEATHER_WEIGHTS",
        "FR",
        "DIRECT_LOAD",
        "DIRECT_BESS",
        "DIRECT_HYDRO_CONSTRAINTS",
        "DIRECT_RES",
        "DIRECT_THERMAL_UNITS",
        "NETWORK_BUSES",
        "NETWORK_PLANTS",
        "NETWORK_LINES",
        "NETWORK_TRANSFORMERS",
        "NETWORK_LINKS",
        "NETWORK_BUSES_WITH_CLUSTERS",
    }
    if load_ntc:
        required_input_keys.add("NTC")
    active_input_keys = {
        "COUNTRY_AGGREGATION_MAP",
        "WEATHER_WEIGHTS",
        "MAX_REV_PLANTS",
        "REV_DUR_STD",
        "REV_DUR_LONG",
        "FR",
        "DIRECT_LOAD",
        "DIRECT_BESS",
        "DIRECT_HYDRO_CAPACITIES",
        "DIRECT_HYDRO_CONSTRAINTS",
        "DIRECT_RES",
        "DIRECT_THERMAL_UNITS",
        "DIRECT_DSR_CAPACITY",
        "DIRECT_DSR_AVAILABILITY",
        "NETWORK_BUSES",
        "NETWORK_PLANTS",
        "NETWORK_LINES",
        "NETWORK_TRANSFORMERS",
        "NETWORK_LINKS",
        "NETWORK_CONVERTERS",
        "NETWORK_BUSES_WITH_CLUSTERS",
    }
    if load_ntc:
        active_input_keys.add("NTC")
    if p_weather_week_schedule is not None:
        active_input_keys.add("WEATHER_WEEK_SCHEDULE")
    if include_other_res:
        active_input_keys.update({"DIRECT_OTHER_RES", "DIRECT_OTHER_RES_AVAILABILITY"})
    if include_other_nonres:
        active_input_keys.update({"DIRECT_OTHER_NONRES", "DIRECT_OTHER_NONRES_AVAILABILITY"})
    _input_paths_frame(
        resolved_input_paths,
        required_keys=required_input_keys,
        active_keys=active_input_keys,
    ).to_csv(
        output_dir / "opf_input_paths.csv",
        index=False,
        sep=";",
    )

    missing_duration_files = [
        f"{key}={path}"
        for key, path, resolved in (
            ("REV_DUR_STD", raw_p_dur_std, p_dur_std),
            ("REV_DUR_LONG", raw_p_dur_long, p_dur_long),
        )
        if files.get(key) is not None and (resolved is None or not resolved.exists())
    ]
    if missing_duration_files:
        raise FileNotFoundError(
            f"Missing revision-duration input files for ref_year={ref_year}: {missing_duration_files}"
        )

    missing_required = [
        key
        for key in sorted(required_input_keys - {"NETWORK_BUSES", "NETWORK_PLANTS", "NETWORK_LINES", "NETWORK_TRANSFORMERS", "NETWORK_LINKS", "NETWORK_BUSES_WITH_CLUSTERS"})
        if resolved_input_paths.get(key) is None or not resolved_input_paths[key].exists()
    ]
    if missing_required:
        raise FileNotFoundError(f"Missing required scenario input files for ref_year={ref_year}: {missing_required}")

    source_week_schedule = (
        _load_source_weather_week_schedule(p_weather_week_schedule)
        if p_weather_week_schedule is not None and p_weather_week_schedule.exists()
        else None
    )

    country_aggregation = _load_country_aggregation_map(p_country_aggregation_map)
    excluded_countries = _expand_excluded_countries(countries_exclude, country_aggregation)

    missing_network = [
        name
        for name, path in {
            "NETWORK_BUSES": p_network_buses,
            "NETWORK_PLANTS": p_network_plants,
            "NETWORK_LINES": p_network_lines,
            "NETWORK_TRANSFORMERS": p_network_transformers,
            "NETWORK_LINKS": p_network_links,
            "NETWORK_BUSES_WITH_CLUSTERS": p_network_clusters,
        }.items()
        if path is None or not path.exists()
    ]
    if missing_network:
        raise FileNotFoundError(f"Missing reduced-network input files for ref_year={ref_year}: {missing_network}")

    step_start = time.perf_counter()
    _opf_log("Building country and bus membership mapping")
    cluster_weights = _build_cluster_country_weights(p_network_clusters)
    bus_country_membership = _build_bus_country_membership(
        buses_csv=p_network_buses,
        cluster_weights=cluster_weights,
        country_allocation_mode=network_country_allocation_mode,
    )
    if excluded_countries:
        before_memberships = len(bus_country_membership)
        bus_country_membership = bus_country_membership[
            ~bus_country_membership["country"].map(_norm_country).isin(excluded_countries)
            & ~bus_country_membership["physical_country"].map(_norm_country).isin(excluded_countries)
        ].copy()
        _opf_log(
            "Country exclusion applied to bus memberships: "
            f"excluded={sorted(excluded_countries)}, "
            f"removed_memberships={before_memberships - len(bus_country_membership)}"
        )
    network_countries = sorted({_norm_country(country) for country in bus_country_membership["country"].tolist() if _norm_country(country)})
    if requested_countries:
        requested_set = set(requested_countries)
        countries = [country for country in network_countries if country in requested_set]
    else:
        countries = list(network_countries)
    years = list(source_weather_years)
    weeks = list(range(int(num_weeks)))
    if not countries:
        raise ValueError(f"No physical countries found in reduced network for ref_year={ref_year}.")
    _log_step_done(
        f"Country and bus membership mapping: countries={len(countries)}, "
        f"network_countries={len(network_countries)}, memberships={len(bus_country_membership)}",
        step_start,
    )

    step_start = time.perf_counter()
    _opf_log("Loading network plant rows")
    plant_rows = _load_network_plant_rows(
        plants_csv=p_network_plants,
        buses_csv=p_network_buses,
        bus_country_membership=bus_country_membership,
    )
    if excluded_countries:
        before_plants = len(plant_rows)
        kept_membership_buses = set(bus_country_membership["bus_id"].astype(str))
        plant_rows = plant_rows[
            plant_rows["bus_id"].astype(str).isin(kept_membership_buses)
            & ~plant_rows["country"].map(_norm_country).isin(excluded_countries)
            & ~plant_rows["physical_country"].map(_norm_country).isin(excluded_countries)
        ].copy()
        _opf_log(
            "Country exclusion applied to network plant rows: "
            f"removed_rows={before_plants - len(plant_rows)}"
        )
    _log_step_done(f"Network plant rows loaded: rows={len(plant_rows)}", step_start)

    step_start = time.perf_counter()
    _opf_log("Reading and building reduced network topology")
    df_buses, df_ac_raw, df_dc_raw = read_reduced_network_csvs(
        buses_csv=p_network_buses,
        lines_csv=p_network_lines,
        transformers_csv=p_network_transformers,
        links_csv=p_network_links,
        converters_csv=p_network_converters,
        min_voltage_kv=220,
    )
    if excluded_countries:
        before_buses = len(df_buses)
        before_ac = len(df_ac_raw)
        before_dc = len(df_dc_raw)
        df_buses = df_buses[~df_buses["country"].map(_norm_country).isin(excluded_countries)].copy()
        kept_network_buses = set(df_buses["bus_id"].astype(str))
        df_ac_raw = df_ac_raw[
            df_ac_raw["bus0"].astype(str).isin(kept_network_buses)
            & df_ac_raw["bus1"].astype(str).isin(kept_network_buses)
        ].copy()
        df_dc_raw = df_dc_raw[
            df_dc_raw["bus0"].astype(str).isin(kept_network_buses)
            & df_dc_raw["bus1"].astype(str).isin(kept_network_buses)
        ].copy()
        _opf_log(
            "Country exclusion applied to network topology inputs: "
            f"removed_buses={before_buses - len(df_buses)}, "
            f"removed_ac_edges={before_ac - len(df_ac_raw)}, "
            f"removed_dc_links={before_dc - len(df_dc_raw)}"
        )
    buses_red, ac_corr, dc_links, _line_to_corr = build_reduced_network_topology(
        df_buses=df_buses,
        df_ac=df_ac_raw,
        df_dc=df_dc_raw,
        disaggregate_parallel_ac=bool(disaggregate_parallel_ac_lines),
    )
    sync_area_data = _build_sync_area_inertia_data(
        buses_red=buses_red,
        ac_corr=ac_corr,
    )
    _log_step_done(
        f"Reduced network topology: buses={len(buses_red)}, "
        f"ac_corridors={len(ac_corr)}, dc_links={len(dc_links)}",
        step_start,
    )
    model_countries = sorted({_norm_country(country) for country in buses_red["country"].astype(str).tolist() if _norm_country(country)})

    step_start = time.perf_counter()
    _opf_log("Loading scenario parameters: NTC, weather weights, FR and maintenance")
    ntc_data = (
        _load_ntc_zonal(
            p_ntc,
            zones_use=model_countries,
            aggregate="sum",
            ref_year=ref_year,
            country_map=country_aggregation["source_to_target"],
        )
        if p_ntc is not None and p_ntc.exists()
        else {"ntc": {}, "arcs": [], "pairs": [], "line_type": {}, "zones": model_countries}
    )
    weather_weights = load_year_weights(
        p_weights,
        wy_min=scenario_wy_min,
        wy_max=scenario_wy_max,
    )
    fr_req = load_fr_requirement(p_fr, ref_year=ref_year, scenario=scenario, countries_use=countries)
    max_rev_plants = _load_max_maintenance_country_with_aggregation(
        p_maxrev,
        countries_use=countries,
        target_to_sources=country_aggregation["target_to_sources"],
        default_val=15,
    )
    dur_map_std = _load_revision_durations_by_country_fuel_tech_with_aggregation(
        p_dur_std,
        countries_use=countries,
        target_to_sources=country_aggregation["target_to_sources"],
    )
    dur_map_long = (
        _load_revision_durations_by_country_fuel_tech_with_aggregation(
            p_dur_long,
            countries_use=countries,
            target_to_sources=country_aggregation["target_to_sources"],
        )
        if p_dur_long is not None and p_dur_long.exists()
        else dict(dur_map_std)
    )
    revision_duration_inputs = {
        "source": str(revision_duration_source),
        "standard": {
            "path": "" if p_dur_std is None else str(p_dur_std),
            "exists": bool(p_dur_std is not None and p_dur_std.exists()),
            "entries_loaded": len(dur_map_std),
            "fallback_from_standard": False,
        },
        "long": {
            "path": "" if p_dur_long is None else str(p_dur_long),
            "exists": bool(p_dur_long is not None and p_dur_long.exists()),
            "entries_loaded": len(dur_map_long),
            "fallback_from_standard": bool(p_dur_long is None or not p_dur_long.exists()),
        },
    }
    pd.DataFrame(
        [
            {
                "ref_year": int(ref_year),
                "revision_duration_source": str(revision_duration_source),
                "variant": variant,
                "path": values["path"],
                "exists": int(bool(values["exists"])),
                "entries_loaded": int(values["entries_loaded"]),
                "fallback_from_standard": int(bool(values["fallback_from_standard"])),
            }
            for variant, values in (
                ("standard", revision_duration_inputs["standard"]),
                ("long", revision_duration_inputs["long"]),
            )
        ]
    ).to_csv(output_dir / "opf_revision_duration_inputs.csv", index=False, sep=";")
    _log_step_done(
        f"Scenario parameters loaded: weather_years={len(weather_weights)}, "
        f"fr_countries={len(fr_req)}, max_rev_countries={len(max_rev_plants)}, "
        f"revision_duration_source={revision_duration_source}",
        step_start,
    )
    step_start = time.perf_counter()
    _opf_log("Loading direct BESS bus capacities")
    bess, bess_cap_bus, bess_cap_country_bus, bess_diag = _load_disaggregated_bess_capacity(
        bess_csv=p_bess_disagg,
        ref_year=ref_year,
        scenario=scenario,
        countries=countries,
        years=years,
        weeks=weeks,
        bus_country_membership=bus_country_membership,
    )
    _log_step_done(
        f"Direct BESS bus capacities loaded: country_bus_entries={len(bess_cap_country_bus)}",
        step_start,
    )
    step_start = time.perf_counter()
    _opf_log("Loading direct hydro bus constraints")
    direct_hydro_data = _load_direct_hydro_data(
        constraints_csv=p_direct_hydro_cons,
        capacities_csv=p_direct_hydro_caps,
        countries=countries,
        years=years,
        num_weeks=int(num_weeks),
    )
    hydro_diag = direct_hydro_data.get(
        "hydro_diag",
        pd.DataFrame(columns=["country", "bus_id", "tech_key", "target_turb_mw", "target_storage_mwh", "source"]),
    )
    _log_step_done(f"Direct hydro bus constraints loaded: rows={len(hydro_diag)}", step_start)

    step_start = time.perf_counter()
    _opf_log("Loading direct thermal units")
    thermal_data, thermal_group_diag, thermal_alloc_diag = _load_direct_thermal_data(
        units_csv=p_direct_thermal_units,
        bus_country_membership=bus_country_membership,
        countries=countries,
        dur_map_std=dur_map_std,
        dur_map_long=dur_map_long,
    )
    inertia_h_by_fuel, inertia_loading_factor_by_fuel = _load_inertia_factor_table(p_inertia_factors)
    thermal_data = _attach_thermal_inertia_factors(
        thermal_data,
        inertia_h_by_fuel=inertia_h_by_fuel,
        inertia_loading_factor_by_fuel=inertia_loading_factor_by_fuel,
    )
    _log_step_done(
        f"Thermal mapping complete: plants={len(thermal_data.get('plants', []))}, "
        f"groups={len(thermal_data.get('groups', []))}",
        step_start,
    )

    step_start = time.perf_counter()
    _opf_log("Loading direct bus load")
    peak_load, peak_load_country_bus, peak_load_bus, disagg_load_diag, load_diag = _load_direct_bus_load_from_membership(
        load_csv=p_disagg_load,
        bus_country_membership=bus_country_membership,
        countries=countries,
        years=years,
        num_weeks=int(num_weeks),
        source_week_schedule=source_week_schedule,
    )
    if not load_diag.empty:
        load_diag["load_share_source"] = "direct_disaggregated"
    _log_step_done(f"Direct bus load loaded: direct_rows={len(disagg_load_diag)}", step_start)

    step_start = time.perf_counter()
    _opf_log("Loading direct RES bus availability")
    res_avail, res_avail_country_bus, res_avail_bus, res_diag = _load_direct_res_availability(
        res_csv=p_direct_res,
        bus_country_membership=bus_country_membership,
        countries=countries,
        years=years,
        num_weeks=int(num_weeks),
        source_week_schedule=source_week_schedule,
    )
    _log_step_done(
        f"Direct RES bus availability loaded: bus_entries={len(res_avail_bus)}, "
        f"country_bus_entries={len(res_avail_country_bus)}",
        step_start,
    )

    basis_class = plant_rows.copy()
    basis_class["primary_basis_usage"] = basis_class.apply(_classify_primary_basis_usage, axis=1)
    basis_class["is_thermal_basis"] = basis_class["primary_basis_usage"].eq("thermal_basis")
    basis_class["is_battery_basis"] = basis_class["primary_basis_usage"].eq("battery_basis")
    basis_class["is_hydro_basis"] = basis_class["primary_basis_usage"].astype(str).str.startswith("hydro_")
    basis_class["is_res_basis"] = basis_class["primary_basis_usage"].astype(str).isin(
        {"solar_basis", "wind_onshore_basis", "wind_offshore_basis"}
    )
    basis_class["is_residual_candidate"] = basis_class["primary_basis_usage"].eq("residual_candidate")

    direct_other_res_basis, direct_other_res_totals = _load_direct_country_bus_capacities(
        csv_path=p_direct_other_res,
        bus_country_membership=bus_country_membership,
        countries=countries,
        ref_year=ref_year,
        scenario=scenario,
    )
    direct_other_nonres_basis, direct_other_nonres_totals = _load_direct_country_bus_capacities(
        csv_path=p_direct_other_nonres,
        bus_country_membership=bus_country_membership,
        countries=countries,
        ref_year=ref_year,
        scenario=scenario,
    )
    other_nonres_marginal_cost_country_bus = _load_direct_country_bus_marginal_costs(
        csv_path=p_direct_other_nonres,
        bus_country_membership=bus_country_membership,
        countries=countries,
        ref_year=ref_year,
        scenario=scenario,
    )
    direct_dsr_basis, direct_dsr_totals = _load_direct_country_bus_capacities(
        csv_path=p_direct_dsr_capacity,
        bus_country_membership=bus_country_membership,
        countries=countries,
        ref_year=ref_year,
        scenario=scenario,
    )
    weekly_other_res_cap_country_bus, weekly_other_res_cap_bus, other_res_weekly_diag = _load_weekly_country_bus_availability(
        csv_path=p_direct_other_res_availability if include_other_res else None,
        bus_country_membership=bus_country_membership,
        countries=countries,
        years=years,
        weeks=weeks,
        ref_year=ref_year,
        scenario=scenario,
        resource_label="other_res",
    )
    weekly_other_nonres_cap_country_bus, weekly_other_nonres_cap_bus, other_nonres_weekly_diag = _load_weekly_country_bus_availability(
        csv_path=p_direct_other_nonres_availability if include_other_nonres else None,
        bus_country_membership=bus_country_membership,
        countries=countries,
        years=years,
        weeks=weeks,
        ref_year=ref_year,
        scenario=scenario,
        resource_label="other_nonres",
    )
    dsr_cap_country_bus, dsr_cap_bus, dsr_weekly_diag = _load_weekly_country_bus_availability(
        csv_path=p_direct_dsr_availability,
        bus_country_membership=bus_country_membership,
        countries=countries,
        years=years,
        weeks=weeks,
        ref_year=ref_year,
        scenario=scenario,
        resource_label="dsr",
    )
    other_res_targets: dict[str, float] = dict(direct_other_res_totals) if include_other_res else {}
    other_res_targets_df = (
        pd.DataFrame(
            [{"country": country, "target_capacity_mw": float(target)} for country, target in sorted(other_res_targets.items())]
        )
        if other_res_targets
        else pd.DataFrame(columns=["country", "target_capacity_mw"])
    )
    other_nonres_targets: dict[str, float] = dict(direct_other_nonres_totals) if include_other_nonres else {}
    other_nonres_targets_df = (
        pd.DataFrame(
            [{"country": country, "target_capacity_mw": float(target)} for country, target in sorted(other_nonres_targets.items())]
        )
        if other_nonres_targets
        else pd.DataFrame(columns=["country", "target_capacity_mw"])
    )
    dsr_targets: dict[str, float] = dict(direct_dsr_totals)
    dsr_targets_df = (
        pd.DataFrame(
            [{"country": country, "target_capacity_mw": float(target)} for country, target in sorted(dsr_targets.items())]
        )
        if dsr_targets
        else pd.DataFrame(columns=["country", "target_capacity_mw"])
    )

    if include_other_res and not direct_other_res_basis.empty:
        other_res_shares = direct_other_res_basis.rename(columns={"capacity_mw": "scaled_capacity_mw"}).copy()
        other_res_shares["basis_capacity_mw"] = other_res_shares["scaled_capacity_mw"]
        other_res_shares["share"] = other_res_shares.groupby("country")["scaled_capacity_mw"].transform(
            lambda s: s / s.sum() if float(s.sum()) > 0.0 else 0.0
        )
        other_res_shares["group_key"] = "other_res"
        other_res_shares["fallback_mode"] = "direct_disaggregated"
        other_res_diag = (
            other_res_shares.groupby("country", as_index=False)[["scaled_capacity_mw"]]
            .sum()
            .rename(columns={"scaled_capacity_mw": "target_capacity_mw"})
        )
        other_res_diag["basis_capacity_mw"] = other_res_diag["target_capacity_mw"]
        other_res_diag["group_key"] = "other_res"
        other_res_diag["fallback_mode"] = "direct_disaggregated"
        other_res_diag["n_buses"] = other_res_shares.groupby("country")["bus_id"].nunique().reindex(other_res_diag["country"]).fillna(0).astype(int).to_numpy()
    else:
        other_res_shares = pd.DataFrame(columns=["country", "bus_id", "basis_capacity_mw", "share", "scaled_capacity_mw", "group_key", "fallback_mode"])
        other_res_diag = pd.DataFrame(columns=["country", "group_key", "target_capacity_mw", "basis_capacity_mw", "fallback_mode", "n_buses"])

    if include_other_nonres and not direct_other_nonres_basis.empty:
        other_nonres_shares = direct_other_nonres_basis.rename(columns={"capacity_mw": "scaled_capacity_mw"}).copy()
        other_nonres_shares["basis_capacity_mw"] = other_nonres_shares["scaled_capacity_mw"]
        other_nonres_shares["share"] = other_nonres_shares.groupby("country")["scaled_capacity_mw"].transform(
            lambda s: s / s.sum() if float(s.sum()) > 0.0 else 0.0
        )
        other_nonres_shares["group_key"] = "other_nonres"
        other_nonres_shares["fallback_mode"] = "direct_disaggregated"
        other_nonres_diag = (
            other_nonres_shares.groupby("country", as_index=False)[["scaled_capacity_mw"]]
            .sum()
            .rename(columns={"scaled_capacity_mw": "target_capacity_mw"})
        )
        other_nonres_diag["basis_capacity_mw"] = other_nonres_diag["target_capacity_mw"]
        other_nonres_diag["group_key"] = "other_nonres"
        other_nonres_diag["fallback_mode"] = "direct_disaggregated"
        other_nonres_diag["n_buses"] = other_nonres_shares.groupby("country")["bus_id"].nunique().reindex(other_nonres_diag["country"]).fillna(0).astype(int).to_numpy()
    else:
        other_nonres_shares = pd.DataFrame(columns=["country", "bus_id", "basis_capacity_mw", "share", "scaled_capacity_mw", "group_key", "fallback_mode"])
        other_nonres_diag = pd.DataFrame(columns=["country", "group_key", "target_capacity_mw", "basis_capacity_mw", "fallback_mode", "n_buses"])
    hydro_turb_stor_repeated = dict(direct_hydro_data.get("hydro_turb_stor", {}))
    hydro_turb_ror_repeated = dict(direct_hydro_data.get("hydro_turb_ror", {}))
    hydro_turb_stor_country_bus = defaultdict(float, direct_hydro_data.get("hydro_turb_stor_country_bus", {}))
    hydro_ror_country_bus = defaultdict(float, direct_hydro_data.get("hydro_ror_country_bus", {}))
    hydro_turb_stor_bus = defaultdict(float, direct_hydro_data.get("hydro_turb_stor_bus", {}))
    hydro_ror_bus = defaultdict(float, direct_hydro_data.get("hydro_ror_bus", {}))
    hydro_stor_pairs = list(direct_hydro_data.get("hydro_stor_pairs", []))

    other_res_rows_by_country = {
        country: [(str(row.bus_id), float(row.scaled_capacity_mw)) for row in group.itertuples(index=False)]
        for country, group in other_res_shares.groupby("country")
    } if not other_res_shares.empty else {}
    other_nonres_rows_by_country = {
        country: [(str(row.bus_id), float(row.scaled_capacity_mw)) for row in group.itertuples(index=False)]
        for country, group in other_nonres_shares.groupby("country")
    } if not other_nonres_shares.empty else {}

    def _repeat_static_country_bus(
        rows_by_country: Mapping[str, list[tuple[str, float]]],
    ) -> tuple[dict[tuple[int, str, str, int], float], dict[tuple[int, str, int], float]]:
        country_bus: dict[tuple[int, str, str, int], float] = {}
        bus_values: dict[tuple[int, str, int], float] = defaultdict(float)
        for y in years:
            for c in countries:
                for w in weeks:
                    for bus_id, value in rows_by_country.get(c, []):
                        country_bus[(y, c, bus_id, w)] = float(value)
                        bus_values[(y, bus_id, w)] += float(value)
        return country_bus, dict(bus_values)

    if weekly_other_res_cap_country_bus:
        other_res_cap_country_bus = dict(weekly_other_res_cap_country_bus)
        other_res_cap_bus = dict(weekly_other_res_cap_bus)
    else:
        other_res_cap_country_bus, other_res_cap_bus = _repeat_static_country_bus(other_res_rows_by_country)

    if weekly_other_nonres_cap_country_bus:
        other_nonres_cap_country_bus = dict(weekly_other_nonres_cap_country_bus)
        other_nonres_cap_bus = dict(weekly_other_nonres_cap_bus)
    else:
        other_nonres_cap_country_bus, other_nonres_cap_bus = _repeat_static_country_bus(other_nonres_rows_by_country)

    if not dsr_cap_country_bus and not direct_dsr_basis.empty:
        dsr_rows_by_country = {
            country: [(str(row.bus_id), float(row.capacity_mw)) for row in group.itertuples(index=False)]
            for country, group in direct_dsr_basis.groupby("country")
        }
        dsr_cap_country_bus, dsr_cap_bus = _repeat_static_country_bus(dsr_rows_by_country)
    else:
        dsr_cap_country_bus = dict(dsr_cap_country_bus)
        dsr_cap_bus = dict(dsr_cap_bus)

    _opf_log(
        "Bus-level resource dictionaries built: "
        f"load_bus={len(peak_load_bus)}, bess_bus={len(bess_cap_bus)}, "
        f"hydro_storage_bus={len(hydro_turb_stor_bus)}, hydro_ror_bus={len(hydro_ror_bus)}, "
        f"res_bus={len(res_avail_bus)}, other_res_bus={len(other_res_cap_bus)}, "
        f"other_nonres_bus={len(other_nonres_cap_bus)}, dsr_bus={len(dsr_cap_bus)}"
    )

    basis_usage_summary = (
        basis_class.groupby(
            ["country", "bus_id", "primary_basis_usage", "fueltype", "technology", "set_name"],
            as_index=False,
        )[["capacity_mw", "n_plants"]]
        .sum()
        .sort_values(["country", "bus_id", "primary_basis_usage", "fueltype", "technology", "set_name"])
        .reset_index(drop=True)
    )
    residual_candidates_summary = (
        basis_usage_summary[basis_usage_summary["primary_basis_usage"] == "residual_candidate"]
        .copy()
        .reset_index(drop=True)
    )

    thermal_group_diag.to_csv(output_dir / "opf_thermal_mapping_groups.csv", index=False, sep=";")
    thermal_alloc_diag.to_csv(output_dir / "opf_thermal_mapping_bus_allocations.csv", index=False, sep=";")
    thermal_data["_units_df"].to_csv(output_dir / "opf_thermal_units.csv", index=False, sep=";")
    thermal_data["_groups_df"].to_csv(output_dir / "opf_thermal_groups.csv", index=False, sep=";")
    load_diag.to_csv(output_dir / "opf_load_bus_shares.csv", index=False, sep=";")
    bess_diag.to_csv(output_dir / "opf_bess_bus_scaling.csv", index=False, sep=";")
    hydro_diag.to_csv(output_dir / "opf_hydro_bus_scaling.csv", index=False, sep=";")
    res_diag.to_csv(output_dir / "opf_res_bus_scaling.csv", index=False, sep=";")
    basis_class.to_csv(output_dir / "opf_plants_primary_usage.csv", index=False, sep=";")
    basis_usage_summary.to_csv(output_dir / "opf_plants_primary_usage_summary.csv", index=False, sep=";")
    residual_candidates_summary.to_csv(output_dir / "opf_plants_residual_candidates.csv", index=False, sep=";")
    if not other_res_diag.empty:
        other_res_diag.to_csv(output_dir / "opf_other_res_bus_scaling.csv", index=False, sep=";")
    if not other_nonres_diag.empty:
        other_nonres_diag.to_csv(output_dir / "opf_other_nonres_bus_scaling.csv", index=False, sep=";")
    if not other_res_weekly_diag.empty:
        other_res_weekly_diag.to_csv(output_dir / "opf_other_res_weekly_availability.csv", index=False, sep=";")
    if not other_nonres_weekly_diag.empty:
        other_nonres_weekly_diag.to_csv(output_dir / "opf_other_nonres_weekly_availability.csv", index=False, sep=";")
    if not dsr_weekly_diag.empty:
        dsr_weekly_diag.to_csv(output_dir / "opf_dsr_weekly_availability.csv", index=False, sep=";")
    if not other_res_targets_df.empty:
        other_res_targets_df.to_csv(output_dir / "opf_other_res_country_targets.csv", index=False, sep=";")
    if not other_nonres_targets_df.empty:
        other_nonres_targets_df.to_csv(output_dir / "opf_other_nonres_country_targets.csv", index=False, sep=";")
    if not dsr_targets_df.empty:
        dsr_targets_df.to_csv(output_dir / "opf_dsr_country_targets.csv", index=False, sep=";")
    if not disagg_load_diag.empty:
        disagg_load_diag.to_csv(output_dir / "opf_disaggregated_load_country_bus.csv", index=False, sep=";")
    sync_area_data["sync_area_df"].to_csv(output_dir / "opf_sync_areas.csv", index=False, sep=";")
    sync_area_data["inertia_proximity_df"].to_csv(output_dir / "opf_inertia_proximity.csv", index=False, sep=";")
    if not country_aggregation["mapping_df"].empty:
        country_aggregation["mapping_df"].to_csv(output_dir / "opf_country_aggregation_map.csv", index=False, sep=";")
    pd.DataFrame(
        [
            {"category": "thermal_fuel", "key": key, "value": value}
            for key, value in sorted(
                (inertia_h_by_fuel or DEFAULT_THERMAL_INERTIA_H_BY_FUEL).items()
            )
        ]
        + [
            {"category": "loading_factor", "key": key, "value": value}
            for key, value in sorted(inertia_loading_factor_by_fuel.items())
        ]
        + [
            {"category": "gas_tech_override", "key": key, "value": value}
            for key, value in sorted(DEFAULT_GAS_INERTIA_H_BY_TECH.items())
        ]
        + [
            {
                "category": "hydro",
                "key": "storage",
                "value": inertia_h_by_fuel.get(
                    "B10", inertia_h_by_fuel.get("B12", DEFAULT_HYDRO_STORAGE_INERTIA_H)
                ),
            },
            {
                "category": "hydro",
                "key": "ror",
                "value": inertia_h_by_fuel.get("B11", DEFAULT_HYDRO_ROR_INERTIA_H),
            },
            {"category": "other_nonres", "key": "default", "value": DEFAULT_OTHER_NONRES_INERTIA_H},
        ]
    ).to_csv(output_dir / "opf_inertia_factor_defaults.csv", index=False, sep=";")

    bus_country = {str(bus): _norm_country(country) for bus, country in zip(buses_red["bus_id"], buses_red["country"])}
    ac_maint_frequency = max(0, int(ac_line_maintenance_frequency_per_year))
    ac_maint_duration = max(1, int(ac_line_maintenance_duration_weeks))
    dc_maint_frequency = max(0, int(dc_link_maintenance_frequency_per_year))
    dc_maint_duration = max(1, int(dc_link_maintenance_duration_weeks))
    freq_rev_corridor, ac_maintenance_requirements = _build_ac_maintenance_requirements(
        ac_corr,
        frequency_per_year=ac_maint_frequency,
        exempt_single_connections=bool(exempt_single_ac_connections_from_maintenance),
    )
    ac_maintenance_requirements.to_csv(
        output_dir / "opf_ac_maintenance_requirements.csv",
        index=False,
        sep=";",
    )
    exempt_ac_elements = int(ac_maintenance_requirements["exempt_single_ac_connection"].sum())
    exempt_ac_parent_corridors = int(
        ac_maintenance_requirements.loc[
            ac_maintenance_requirements["exempt_single_ac_connection"] == 1,
            "parent_corridor_id",
        ].nunique()
    )
    _opf_log(
        "AC maintenance requirements built: "
        f"model_elements={len(ac_maintenance_requirements)}, "
        f"exempt_single_connections={exempt_ac_parent_corridors}, "
        f"exempt_model_elements={exempt_ac_elements}"
    )
    dur_rev_corridor = {str(row.corr_id): ac_maint_duration for row in ac_corr.itertuples(index=False)}
    dc_branch_type = {
        str(row.dc_id): str(getattr(row, "branch_type", "link")).strip().lower()
        for row in dc_links.itertuples(index=False)
    }
    converter_associated_dc_links: dict[str, list[str]] = {}
    non_converter_rows = [
        row for row in dc_links.itertuples(index=False)
        if dc_branch_type[str(row.dc_id)] != "converter"
    ]
    dc_bus_ids = set(
        buses_red.loc[buses_red.get("is_dc", False).astype(bool), "bus_id"].astype(str)
        if "is_dc" in buses_red.columns
        else []
    )
    for row in dc_links.itertuples(index=False):
        converter_id = str(row.dc_id)
        if dc_branch_type[converter_id] != "converter":
            continue
        terminals = {str(row.n_from), str(row.n_to)} & dc_bus_ids
        associated = sorted(
            str(link.dc_id)
            for link in non_converter_rows
            if terminals & {str(link.n_from), str(link.n_to)}
        )
        if not associated:
            raise ValueError(
                f"Converter {converter_id} has no DC link connected to its DC terminal."
            )
        converter_associated_dc_links[converter_id] = associated
    freq_rev_dc = {
        str(row.dc_id): (
            0 if dc_branch_type[str(row.dc_id)] == "converter" else dc_maint_frequency
        )
        for row in dc_links.itertuples(index=False)
    }
    dur_rev_dc = {str(row.dc_id): dc_maint_duration for row in dc_links.itertuples(index=False)}
    ac_parent_corridor = {
        str(row.corr_id): str(getattr(row, "parent_corr_id", row.corr_id))
        for row in ac_corr.itertuples(index=False)
    }
    ac_source_id = {
        str(row.corr_id): str(getattr(row, "source_ac_id", ""))
        for row in ac_corr.itertuples(index=False)
    }
    data = {
        "ac_network_parameterization": AC_NETWORK_PARAMETERIZATION_ID,
        "years": years,
        "weeks": weeks,
        "countries": countries,
        "countries_exclude_requested": list(countries_exclude or []),
        "countries_excluded": sorted(excluded_countries),
        "weather_year_weights": weather_weights,
        "peak_load_week": peak_load,
        "peak_load_bus": dict(peak_load_bus),
        "peak_load_country_bus": peak_load_country_bus,
        "res_avail": res_avail,
        "res_avail_bus": dict(res_avail_bus),
        "res_avail_country_bus": res_avail_country_bus,
        "bess": bess,
        "bess_cap_bus": dict(bess_cap_bus),
        "bess_cap_country_bus": bess_cap_country_bus,
        "other_res": other_res_targets if include_other_res else {c: 0.0 for c in countries},
        "other_nonres": other_nonres_targets if include_other_nonres else {c: 0.0 for c in countries},
        "other_res_cap_bus": dict(other_res_cap_bus),
        "other_res_cap_country_bus": other_res_cap_country_bus,
        "other_nonres_cap_bus": dict(other_nonres_cap_bus),
        "other_nonres_cap_country_bus": other_nonres_cap_country_bus,
        "other_nonres_marginal_cost_country_bus": other_nonres_marginal_cost_country_bus,
        "dsr": dsr_targets,
        "dsr_cap_bus": dict(dsr_cap_bus),
        "dsr_cap_country_bus": dsr_cap_country_bus,
        "hydro_turb_stor": hydro_turb_stor_repeated,
        "hydro_turb_ror": hydro_turb_ror_repeated,
        "hydro_stor_pairs": hydro_stor_pairs,
        "hydro_turb_stor_bus": dict(hydro_turb_stor_bus),
        "hydro_turb_stor_country_bus": dict(hydro_turb_stor_country_bus),
        "hydro_ror_bus": dict(hydro_ror_bus),
        "hydro_ror_country_bus": dict(hydro_ror_country_bus),
        "plants": thermal_data["plants"],
        "plant_country": thermal_data["plant_country"],
        "plant_fuel": thermal_data["plant_fuel"],
        "plant_tech": thermal_data["plant_tech"],
        "plant_raw_fuel_type": thermal_data.get("plant_raw_fuel_type", {}),
        "plant_raw_plant_type": thermal_data.get("plant_raw_plant_type", {}),
        "installed_capacity": thermal_data["installed_capacity"],
        "plant_bus": thermal_data["plant_bus"],
        "plant_chp": thermal_data["plant_chp"],
        "dur_rev_plant": thermal_data["dur_rev_plant"],
        "dur_rev_plant_long": thermal_data["dur_rev_plant_long"],
        "groups": thermal_data["groups"],
        "group_country": thermal_data["group_country"],
        "group_bus": thermal_data["group_bus"],
        "group_fuel": thermal_data["group_fuel"],
        "group_tech": thermal_data["group_tech"],
        "group_chp": thermal_data["group_chp"],
        "group_raw_fuel_type": thermal_data.get("group_raw_fuel_type", {}),
        "group_raw_plant_type": thermal_data.get("group_raw_plant_type", {}),
        "n_units": thermal_data["n_units"],
        "cap_unit_mw": thermal_data["cap_unit_mw"],
        "cap_total_mw": thermal_data["cap_total_mw"],
        "dur_rev_group": thermal_data["dur_rev_group"],
        "dur_rev_group_long": thermal_data["dur_rev_group_long"],
        "group_members": thermal_data["group_members"],
        "plant_group": thermal_data["plant_group"],
        "group_inertia_h": thermal_data["group_inertia_h"],
        "group_inertia_loading_factor": thermal_data["group_inertia_loading_factor"],
        "plant_inertia_h": thermal_data["plant_inertia_h"],
        "group_marginal_cost_eur_mwh": thermal_data.get("group_marginal_cost_eur_mwh", {}),
        "plant_marginal_cost_eur_mwh": thermal_data.get("plant_marginal_cost_eur_mwh", {}),
        "max_rev_plants": max_rev_plants,
        "fr_req": fr_req,
        "ntc": ntc_data["ntc"],
        "ntc_zones": model_countries,
        "buses": buses_red["bus_id"].astype(str).tolist(),
        "bus_country": bus_country,
        "bus_country_membership": {
            (str(row.bus_id), str(row.country)): float(row.membership_share)
            for row in bus_country_membership.itertuples(index=False)
        },
        "country_aggregation_target_by_source": country_aggregation["source_to_target"],
        "country_aggregation_sources_by_target": country_aggregation["target_to_sources"],
        "country_aggregation_labels": country_aggregation["target_labels"],
        "input_model_name": str(input_model_name),
        "input_discovered_paths": {str(key): str(path) for key, path in sorted(discovered_paths.items())},
        "input_resolved_paths": {str(key): "" if path is None else str(path) for key, path in sorted(resolved_input_paths.items())},
        "revision_duration_source": str(revision_duration_source),
        "revision_duration_inputs": revision_duration_inputs,
        "sync_areas": sync_area_data["sync_areas"],
        "bus_sync_area": sync_area_data["bus_sync_area"],
        "sync_area_buses": sync_area_data["sync_area_buses"],
        "sync_area_countries": sync_area_data["sync_area_countries"],
        "inertia_proximity": sync_area_data["inertia_proximity"],
        "hydro_stor_inertia_h": float(
            inertia_h_by_fuel.get("B10", inertia_h_by_fuel.get("B12", DEFAULT_HYDRO_STORAGE_INERTIA_H))
        ),
        "hydro_ror_inertia_h": float(inertia_h_by_fuel.get("B11", DEFAULT_HYDRO_ROR_INERTIA_H)),
        "other_nonres_inertia_h": float(DEFAULT_OTHER_NONRES_INERTIA_H),
        "disaggregate_parallel_ac_lines": bool(disaggregate_parallel_ac_lines),
        "ac_corridors": ac_corr["corr_id"].astype(str).tolist(),
        "ac_parent_corridor": ac_parent_corridor,
        "ac_source_id": ac_source_id,
        "ac_maintenance_exempt_single_connection": {
            str(row.corridor_id): bool(row.exempt_single_ac_connection)
            for row in ac_maintenance_requirements.itertuples(index=False)
        },
        "ac_parent_physical_circuits": {
            str(row.parent_corridor_id): int(row.physical_units_between_buses)
            for row in ac_maintenance_requirements.drop_duplicates("parent_corridor_id").itertuples(index=False)
        },
        "ac_endpoints": {str(row.corr_id): (str(row.n_from), str(row.n_to)) for row in ac_corr.itertuples(index=False)},
        "ac_b": {str(row.corr_id): float(row.b_sum) for row in ac_corr.itertuples(index=False)},
        "ac_fmax": {str(row.corr_id): float(row.fmax_sum) for row in ac_corr.itertuples(index=False)},
        "ac_nparallel": {str(row.corr_id): int(row.n_parallel) for row in ac_corr.itertuples(index=False)},
        "dc_links": dc_links["dc_id"].astype(str).tolist(),
        "dc_endpoints": {str(row.dc_id): (str(row.n_from), str(row.n_to)) for row in dc_links.itertuples(index=False)},
        "dc_pmax": {str(row.dc_id): float(row.pmax) for row in dc_links.itertuples(index=False)},
        "dc_poles": {str(row.dc_id): int(getattr(row, "n_parallel", 1)) for row in dc_links.itertuples(index=False)},
        "dc_branch_type": dc_branch_type,
        "converter_associated_dc_links": converter_associated_dc_links,
        "freq_rev_corridor": freq_rev_corridor,
        "dur_rev_corridor": dur_rev_corridor,
        "freq_rev_dc": freq_rev_dc,
        "dur_rev_dc": dur_rev_dc,
        "line_maintenance_parameters": {
            "ac_frequency_per_year": ac_maint_frequency,
            "ac_duration_weeks": ac_maint_duration,
            "exempt_single_ac_connections_from_maintenance": bool(
                exempt_single_ac_connections_from_maintenance
            ),
            "ac_exempt_single_connection_parent_corridors": exempt_ac_parent_corridors,
            "ac_exempt_single_connection_model_elements": exempt_ac_elements,
            "dc_frequency_per_year": dc_maint_frequency,
            "dc_duration_weeks": dc_maint_duration,
        },
    }

    data = _apply_maintenance_year_profile(
        data,
        profile_key=maintenance_profile.key,
        scenario_years=scenario_weather_years,
        source_years=source_weather_years,
        start_week=int(maintenance_profile.start_week),
        num_weeks=int(num_weeks),
    )
    pd.DataFrame(data["maintenance_year_week_mapping"]).to_csv(
        output_dir / "opf_maintenance_year_week_mapping.csv",
        index=False,
        sep=";",
    )
    _opf_log(
        "Maintenance-year mapping applied: "
        f"profile={maintenance_profile.key}, start_week={maintenance_profile.start_week}, "
        f"scenario_years={len(scenario_weather_years)}, source_years={source_weather_years}"
    )

    if scale_power_to_gw:
        scale_start = time.perf_counter()
        _opf_log("Scaling model power data from MW to GW")
        data = scale_power_data_to_gw(data, power_zero_tol_gw=power_zero_tol_gw)
        scaled_counts = data.get("power_scaled_keys", {})
        pd.DataFrame(
            [
                {
                    "source_unit": "MW",
                    "model_unit": "GW",
                    "scale_factor": float(data["power_scale_from_mw"]),
                    "zero_tolerance_gw": float(data["power_zero_tol_gw"]),
                    "key": str(key),
                    "numeric_values_scaled": int(count),
                }
                for key, count in sorted(scaled_counts.items())
            ]
        ).to_csv(output_dir / "opf_power_scaling.csv", index=False, sep=";")
        _log_step_done(
            f"Power data scaled to GW: keys={len(scaled_counts)}, "
            f"values={sum(int(v) for v in scaled_counts.values())}",
            scale_start,
        )
    else:
        data["power_unit"] = "MW"
        data["power_scaling_applied"] = False
        data["power_scale_from_mw"] = 1.0
        data["power_scale_to_mw"] = 1.0
        data["power_zero_tol_gw"] = 0.0
        data["power_scaled_keys"] = {}

    _opf_log(
        f"Preprocessing complete for ref_year={ref_year}: "
        f"countries={len(countries)}, buses={len(buses_red)}, groups={len(thermal_data['groups'])}, "
        f"power_unit={data['power_unit']}, runtime={time.perf_counter() - total_start:.3f}s"
    )
    return data
