"""Disaggregate national TYNDP renewable generation to reduced-grid buses.

Bus-level renewable generation is derived from raster capacity factors and the
scenario capacity allocation created in ``res_capacity_preprocessing``. For each
weather year and hour, the local raw output is scaled to the corresponding
national TYNDP generation total. This preserves the scenario energy balance
while retaining the spatial and temporal heterogeneity of the self-generated
resource profiles.

Fallbacks are intentionally conservative and configurable. If a profile is
missing but scenario capacity exists, generation is distributed by installed
bus capacity and flagged in the diagnostics. A valid but spatially zero profile
can either remain zero or use the same capacity fallback.
"""

# Method and data references
# - hofmann2021: Hofmann et al. (2021), atlite; raw bus profiles.
# - entso-e2025: ENTSO-E and ENTSOG (2025), TYNDP 2024 National Trends; national
#   generation the profiles are scaled to.
# - jahnke2026b: Jahnke (2026), regionalisation of the European grid inputs.
# Related work (not implemented here):
# - andresen2015: Andresen et al. (2015), validation of wind time series from a global
#   renewable data set.
# - pena-sanchez2026: Pena-Sanchez et al. (2026), validated open global wind power time
#   series.

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from grid.pipeline_config import load_yaml_like as load_yaml_config
from renewables.res_common import (
    DEFAULT_END_YEAR,
    DEFAULT_PROJECT_ROOT,
    DEFAULT_START_YEAR,
    build_simulation_case_dir,
    ensure_dir,
    map_country_code,
    normalize_cf_dataarray,
    read_excluded_countries,
    res_cell_weight_arrays,
    resolve_cli_path,
    resolve_path,
    resolve_weather_cf_path,
)
from tyndp_common.constants import TYNDP_TARGET_YEARS
from tyndp_common.countries import normalize_country_name_or_code
from tyndp_common.country_clusters import (
    derive_network_country_map,
    label_for_country,
    merge_country_cluster_maps,
    read_country_cluster_map,
    sources_for_country,
)
from tyndp_common.fileio import detect_delimiter, write_json
from tyndp_common.settings import ATLITE_PROFILE_DIR
from tyndp_common.sources import ITALIAN_PV_POLICY, PECD_CALENDAR_POLICY, PECD_CALENDAR_VERSION
from tyndp_common.years import infer_target_year, validate_path_target_year, validate_tyndp_target_year

LOG = logging.getLogger(__name__)
DEFAULT_ATLITE_CASE_DIR = ATLITE_PROFILE_DIR

# Rooftop PV and CSP reuse the PV capacity factors for their bus split; their
# national generation comes from their own TYNDP profiles.
TECH_CONFIG = {
    "pv": {
        "column": "solar_utility_gen",
        "weather_subdir": "pv",
        "prefix": "pv_cf_",
        "bus_index_var": "onshore_bus_index",
        "weight_var": "pv_scenario_capacity_mw",
    },
    "pv_rooftop": {
        "column": "solar_rooftop_gen",
        "weather_subdir": "pv",
        "prefix": "pv_cf_",
        "bus_index_var": "onshore_bus_index",
        "weight_var": "pv_rooftop_scenario_capacity_mw",
    },
    "csp": {
        "column": "solar_thermal_gen",
        "weather_subdir": "pv",
        "prefix": "pv_cf_",
        "bus_index_var": "onshore_bus_index",
        "weight_var": "csp_scenario_capacity_mw",
    },
    "onwind": {
        "column": "wind_onshore_gen",
        "weather_subdir": "onwind",
        "prefix": "onwind_cf_",
        "bus_index_var": "onshore_bus_index",
        "weight_var": "onwind_scenario_capacity_mw",
    },
    "offwind": {
        "column": "wind_offshore_gen",
        "weather_subdir": "offwind",
        "prefix": "offwind_cf_",
        "bus_index_var": "offshore_bus_index",
        "weight_var": "offwind_scenario_capacity_mw",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Disaggregate national RES generation to reduced network buses.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--network-dir", type=Path, default=None)
    parser.add_argument("--simulation-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--atlite-case-dir", type=Path, default=None)
    parser.add_argument("--capacity-output-dir", type=Path, default=None)
    parser.add_argument("--cells-nc", type=Path, default=None)
    parser.add_argument("--bus-lookup-csv", type=Path, default=None)
    parser.add_argument("--bus-capacity-csv", type=Path, default=None)
    parser.add_argument("--country-clusters-csv", type=Path, default=None)
    parser.add_argument("--excluded-countries-csv", type=Path, default=None)
    parser.add_argument("--generation-long-csv", type=Path, default=None)
    parser.add_argument("--weather-root", type=Path, default=None)
    parser.add_argument("--buses-csv", type=Path, default=None)
    parser.add_argument("--target-year", type=int, default=None)
    parser.add_argument("--start-year", type=int, default=None)
    parser.add_argument("--end-year", type=int, default=None)
    parser.add_argument(
        "--zero-profile-fallback-mode",
        choices=("none", "capacity"),
        default=None,
    )
    return parser.parse_args()


def default_settings() -> dict[str, Any]:
    return {
        "scenario_name": "res_generation_disaggregation",
        "project_root": str(DEFAULT_PROJECT_ROOT),
        "network_dir": None,
        "simulation_dir": None,
        "output_dir": None,
        "atlite_case_dir": str(DEFAULT_ATLITE_CASE_DIR),
        "capacity_output_dir": None,
        "cells_nc": None,
        "bus_lookup_csv": None,
        "bus_capacity_csv": None,
        "country_clusters_csv": None,
        "excluded_countries_csv": None,
        "generation_long_csv": None,
        "weather_root": None,
        "buses_csv": None,
        "target_year": None,
        "start_year": DEFAULT_START_YEAR,
        "end_year": DEFAULT_END_YEAR,
        "zero_profile_fallback_mode": "none",
    }


def resolve_settings(args: argparse.Namespace) -> dict[str, Any]:
    settings = default_settings()
    config_dir = None
    if args.config is not None:
        cfg_path = resolve_cli_path(args.config)
        assert cfg_path is not None
        settings.update(load_yaml_config(cfg_path))
        config_dir = cfg_path.parent

    overrides = {
        "project_root": resolve_cli_path(args.project_root),
        "network_dir": resolve_cli_path(args.network_dir),
        "simulation_dir": resolve_cli_path(args.simulation_dir),
        "output_dir": resolve_cli_path(args.output_dir),
        "atlite_case_dir": resolve_cli_path(args.atlite_case_dir),
        "capacity_output_dir": resolve_cli_path(args.capacity_output_dir),
        "cells_nc": resolve_cli_path(args.cells_nc),
        "bus_lookup_csv": resolve_cli_path(args.bus_lookup_csv),
        "bus_capacity_csv": resolve_cli_path(args.bus_capacity_csv),
        "country_clusters_csv": resolve_cli_path(args.country_clusters_csv),
        "excluded_countries_csv": resolve_cli_path(args.excluded_countries_csv),
        "generation_long_csv": resolve_cli_path(args.generation_long_csv),
        "weather_root": resolve_cli_path(args.weather_root),
        "buses_csv": resolve_cli_path(args.buses_csv),
        "target_year": args.target_year,
        "start_year": args.start_year,
        "end_year": args.end_year,
        "zero_profile_fallback_mode": getattr(args, "zero_profile_fallback_mode", None),
    }
    for key, value in overrides.items():
        if value is not None:
            settings[key] = value

    project_root = resolve_path(settings["project_root"], base_dir=config_dir) or DEFAULT_PROJECT_ROOT
    settings["project_root"] = project_root
    settings["network_dir"] = resolve_path(settings["network_dir"], base_dir=project_root)
    if settings["network_dir"] is None:
        raise ValueError("network_dir is required.")
    settings["target_year"] = infer_target_year(settings["network_dir"], settings.get("target_year"))
    if settings["target_year"] is None:
        raise ValueError("Could not infer target year. Provide target_year explicitly.")
    settings["target_year"] = validate_tyndp_target_year(settings["target_year"])
    settings["atlite_case_dir"] = resolve_path(settings.get("atlite_case_dir"), base_dir=project_root)
    if settings.get("simulation_dir") is not None:
        settings["simulation_dir"] = resolve_path(settings["simulation_dir"], base_dir=project_root)
    else:
        settings["simulation_dir"] = settings["project_root"] / "renewables"

    capacity_output_dir = resolve_path(settings.get("capacity_output_dir"), base_dir=project_root)
    if capacity_output_dir is None:
        capacity_output_dir = (
            build_simulation_case_dir(
                settings["simulation_dir"],
                settings["network_dir"],
                settings["atlite_case_dir"],
            )
            / "res_bus_cap_preprocessed"
        )
    settings["capacity_output_dir"] = capacity_output_dir
    settings["cells_nc"] = resolve_path(settings.get("cells_nc"), base_dir=project_root) or (
        capacity_output_dir / "res_capacity_cells.nc"
    )
    settings["bus_lookup_csv"] = resolve_path(settings.get("bus_lookup_csv"), base_dir=project_root) or (
        capacity_output_dir / "res_bus_lookup.csv"
    )
    settings["bus_capacity_csv"] = resolve_path(settings.get("bus_capacity_csv"), base_dir=project_root) or (
        capacity_output_dir / "res_capacity_bus.csv"
    )
    settings["country_clusters_csv"] = resolve_path(settings.get("country_clusters_csv"), base_dir=project_root) or (
        settings["network_dir"] / "cesa_country_clusters.csv"
    )
    settings["excluded_countries_csv"] = resolve_path(settings.get("excluded_countries_csv"), base_dir=project_root)
    if settings["excluded_countries_csv"] is None:
        candidate = settings["network_dir"] / "excluded_countries.csv"
        settings["excluded_countries_csv"] = candidate if candidate.exists() else None
    settings["buses_csv"] = resolve_path(settings.get("buses_csv"), base_dir=project_root) or (
        settings["network_dir"] / "buses.csv"
    )
    if settings["weather_root"] is not None:
        settings["weather_root"] = resolve_path(settings["weather_root"], base_dir=project_root)
    else:
        settings["weather_root"] = settings["atlite_case_dir"]
    if settings.get("generation_long_csv") is None:
        settings["generation_long_csv"] = (
            settings["project_root"]
            / "renewables"
            / "country_source"
            / f"res_generation_country_weekly_peak_{settings['target_year']}_tyndp2024.csv"
        )
    else:
        settings["generation_long_csv"] = resolve_path(settings["generation_long_csv"], base_dir=project_root)

    if settings.get("output_dir") is None:
        settings["output_dir"] = (
            build_simulation_case_dir(
                settings["simulation_dir"],
                settings["network_dir"],
                settings["atlite_case_dir"],
            )
            / "disaggregated"
        )
    else:
        settings["output_dir"] = resolve_path(settings["output_dir"], base_dir=project_root)
    if settings["weather_root"] is None:
        raise ValueError("weather_root or atlite_case_dir is required.")
    return settings


def output_paths(output_dir: Path) -> dict[str, Path]:
    ensure_dir(output_dir)
    return {
        "generation_csv": output_dir / "disaggregated_res_country_bus.csv",
        "diagnostics_csv": output_dir / "res_generation_scaling_diagnostics.csv",
        "manifest_json": output_dir / "res_generation_disaggregation_manifest.json",
    }


def allocate_capped_weighted_generation(
    amount_mw: float,
    scores: np.ndarray,
    capacities_mw: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Water-fill generation by nonnegative scores without exceeding capacity."""
    score = np.nan_to_num(np.asarray(scores, dtype=float), nan=0.0)
    capacity = np.nan_to_num(np.asarray(capacities_mw, dtype=float), nan=0.0)
    score = np.clip(score, 0.0, None)
    capacity = np.clip(capacity, 0.0, None)
    allocation = np.zeros(len(score), dtype=float)
    remaining = max(float(amount_mw), 0.0)

    while remaining > 1e-9:
        headroom = capacity - allocation
        active = (score > 0.0) & (headroom > 1e-9)
        if not bool(active.any()):
            break
        active_scores = score[active]
        proposal = remaining * active_scores / float(active_scores.sum())
        accepted = np.minimum(proposal, headroom[active])
        accepted_total = float(accepted.sum())
        if accepted_total <= 1e-12:
            break
        allocation[active] += accepted
        remaining = max(remaining - accepted_total, 0.0)

    if remaining <= 1e-6:
        remaining = 0.0
    return allocation, remaining


def read_cluster_map(settings: dict[str, Any]):
    network_map = derive_network_country_map(settings["buses_csv"])
    external_map = read_country_cluster_map(settings["country_clusters_csv"])
    return merge_country_cluster_maps(network_map, external_map)


def target_year_column(columns: list[str]) -> str | None:
    by_lower = {column.lower(): column for column in columns}
    for key in ("target_year", "ref_year", "reference_year", "scenario_year"):
        column = by_lower.get(key)
        if column is not None:
            return column
    return None


def filter_generation_to_target_year(df: pd.DataFrame, path: Path, target_year: int) -> pd.DataFrame:
    year = validate_tyndp_target_year(target_year)
    year_col = target_year_column(list(df.columns))
    if year_col is None:
        validate_path_target_year(path, year, context="RES generation table")
        return df.copy()

    years = pd.to_numeric(df[year_col], errors="coerce").round()
    mask = years.eq(year)
    if not bool(mask.any()):
        available_years = sorted(
            {int(value) for value in years.dropna().astype(int).tolist() if int(value) in TYNDP_TARGET_YEARS}
        )
        raise ValueError(
            f"{path} has column '{year_col}' but no rows for target_year={year}. "
            f"Available TYNDP years: {available_years or 'none'}."
        )
    return df[mask].copy()


def load_generation_rows(
    path: Path,
    cluster_map,
    start_year: int,
    end_year: int,
    target_year: int,
    excluded_source_countries: set[str] | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(path, sep=detect_delimiter(path))
    df = filter_generation_to_target_year(df, path, target_year)
    country_col = "Country" if "Country" in df.columns else "country"
    required = {country_col, "weather_year", "week", "peak_timestamp"}
    required.update(cfg["column"] for cfg in TECH_CONFIG.values())
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    df = df.copy()
    df["source_country"] = df[country_col].map(normalize_country_name_or_code)
    if excluded_source_countries:
        df = df[~df["source_country"].isin(excluded_source_countries)].copy()
    df["country_model"] = df["source_country"].map(lambda value: map_country_code(value, cluster_map))
    df["weather_year"] = pd.to_numeric(df["weather_year"], errors="coerce").astype("Int64")
    df = df[df["weather_year"].between(start_year, end_year, inclusive="both")]
    df = df[df["country_model"].astype(bool)].copy()
    df["week"] = df["week"].astype(str)
    df["peak_timestamp"] = pd.to_datetime(df["peak_timestamp"], utc=True).dt.tz_convert(None)

    group_keys = ["country_model", "weather_year", "week", "peak_timestamp"]
    grouped = df.groupby(group_keys, as_index=False)[[cfg["column"] for cfg in TECH_CONFIG.values()]].sum()
    source_map = (
        df.groupby(group_keys)["source_country"].agg(lambda values: ",".join(sorted(set(values)))).reset_index()
    )
    return grouped.merge(source_map, on=group_keys, how="left")


def load_capacity_outputs(settings: dict[str, Any]) -> tuple[xr.Dataset, pd.DataFrame, pd.DataFrame]:
    ds = xr.open_dataset(settings["cells_nc"])
    bus_lookup = pd.read_csv(settings["bus_lookup_csv"])
    bus_capacity = pd.read_csv(settings["bus_capacity_csv"])
    return ds, bus_lookup, bus_capacity


def precompute_cell_weights(ds: xr.Dataset, bus_lookup: pd.DataFrame) -> dict[str, dict[str, Any]]:
    n_buses = len(bus_lookup)
    outputs: dict[str, dict[str, Any]] = {}
    for technology, cfg in TECH_CONFIG.items():
        # Store only valid raster cells once. The hourly profile loop can then use
        # vectorised bincounts instead of repeatedly scanning the full grid.
        row_ix, col_ix, bus_ids, weight_values = res_cell_weight_arrays(
            ds, technology, cfg["bus_index_var"], cfg["weight_var"],
        )
        denom = np.bincount(bus_ids, weights=weight_values, minlength=n_buses)
        outputs[technology] = {
            "row_ix": row_ix.astype(int),
            "col_ix": col_ix.astype(int),
            "bus_index": bus_ids,
            "cell_capacity_weights": weight_values,
            "bus_capacity_sum": denom,
        }
    return outputs


def timestamp_to_hour_index(timestamp: pd.Timestamp, weather_year: int) -> int:
    year_start = pd.Timestamp(year=weather_year, month=1, day=1)
    # TYNDP's common system-peak schedule can place ISO week 1 in December of
    # the preceding calendar year.  CF files are indexed by the logical
    # weather year, so retain the calendar fields but use that file's year.
    profile_timestamp = timestamp.replace(year=weather_year)
    delta = profile_timestamp - year_start
    return int(delta.total_seconds() // 3600)


def load_cf_block(cf: xr.DataArray, positions: list[int]) -> np.ndarray:
    if not positions:
        return np.empty((0, int(cf.sizes["y"]), int(cf.sizes["x"])), dtype=np.float32)

    requested = np.asarray(positions, dtype=int)
    preferred_chunks = cf.encoding.get("preferred_chunks") or {}
    time_chunk = int(preferred_chunks.get("time") or 0)
    if time_chunk <= 0:
        return np.asarray(cf.isel(time=requested).transpose("time", "y", "x").values, dtype=np.float32)

    total_time = int(cf.sizes["time"])
    chunk_ids = requested // time_chunk
    total_chunks = int(np.ceil(total_time / time_chunk))
    if len(np.unique(chunk_ids)) == total_chunks:
        full_year = np.asarray(cf.isel(time=slice(0, total_time)).transpose("time", "y", "x").values, dtype=np.float32)
        return full_year[requested]

    output = np.empty(
        (len(requested), int(cf.sizes["y"]), int(cf.sizes["x"])),
        dtype=np.float32,
    )
    for chunk_id in np.unique(chunk_ids):
        output_rows = np.flatnonzero(chunk_ids == chunk_id)
        chunk_positions = requested[output_rows]
        if len(chunk_positions) == 1:
            output[output_rows] = np.asarray(
                cf.isel(time=chunk_positions).transpose("time", "y", "x").values,
                dtype=np.float32,
            )
            continue

        start = int(chunk_id * time_chunk)
        stop = min(start + time_chunk, total_time)
        # NetCDF compression operates on complete chunks. Reading the time slice
        # once avoids repeatedly decompressing the same chunk for fancy indices.
        chunk = np.asarray(cf.isel(time=slice(start, stop)).transpose("time", "y", "x").values, dtype=np.float32)
        output[output_rows] = chunk[chunk_positions - start]
    return output


def compute_bus_cf(
    cf_slice: np.ndarray,
    tech_data: dict[str, Any],
    n_buses: int,
) -> tuple[np.ndarray, np.ndarray]:
    bus_index = tech_data["bus_index"]
    weights = tech_data["cell_capacity_weights"]
    values = cf_slice[tech_data["row_ix"], tech_data["col_ix"]]
    finite = np.isfinite(values)
    # Bus capacity factors are technical-potential-weighted means over all
    # eligible raster cells assigned to the reduced bus.
    numer = np.bincount(
        bus_index[finite],
        weights=values[finite] * weights[finite],
        minlength=n_buses,
    )
    if bool(finite.all()):
        valid_weight_sum = tech_data["bus_capacity_sum"]
    else:
        valid_weight_sum = np.bincount(
            bus_index[finite],
            weights=weights[finite],
            minlength=n_buses,
        )
    cf_bus = np.full(n_buses, np.nan, dtype=float)
    valid = valid_weight_sum > 0.0
    cf_bus[valid] = numer[valid] / valid_weight_sum[valid]
    return cf_bus, valid_weight_sum


def capacity_fallback_generation(
    national_generation: float,
    country_indices: np.ndarray,
    scenario_capacity: np.ndarray,
    cap_at_installed_capacity: bool = False,
) -> tuple[np.ndarray, bool]:
    bus_generation = np.zeros(len(country_indices), dtype=float)
    if national_generation <= 0.0 or len(country_indices) == 0:
        return bus_generation, False

    country_capacity = scenario_capacity[country_indices]
    active = country_capacity > 0.0
    if not active.any():
        return bus_generation, False

    active_capacity = country_capacity[active]
    total_capacity = float(active_capacity.sum())
    if total_capacity <= 0.0:
        return bus_generation, False

    allocated_generation = (
        min(national_generation, total_capacity) if cap_at_installed_capacity else national_generation
    )
    bus_generation[active] = allocated_generation * (active_capacity / total_capacity)
    return bus_generation, True


def build_country_bus_indices(bus_lookup: pd.DataFrame) -> dict[str, np.ndarray]:
    bus_country = bus_lookup.set_index("bus_index")["country"]
    return {str(country): group.index.to_numpy(int) for country, group in bus_country.groupby(bus_country, sort=False)}


def scenario_bus_capacity(bus_capacity: pd.DataFrame, bus_lookup: pd.DataFrame) -> pd.DataFrame:
    merged = bus_capacity.merge(bus_lookup[["bus_id", "bus_index"]], on="bus_id", how="left")
    merged["scenario_capacity_mw"] = pd.to_numeric(merged["scenario_capacity_mw"], errors="coerce").fillna(0.0)
    merged = merged[merged["bus_index"].notna()].copy()
    merged["bus_index"] = merged["bus_index"].astype(int)
    return merged


def generation_for_technology(
    technology: str,
    generation_rows: pd.DataFrame,
    cf_root: Path,
    tech_data: dict[str, Any],
    bus_capacity: pd.DataFrame,
    bus_lookup: pd.DataFrame,
    cluster_map,
    zero_profile_fallback_mode: str = "none",
    cf_cache: dict | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cfg = TECH_CONFIG[technology]
    n_buses = len(bus_lookup)
    if generation_rows.empty:
        return [], []

    scenario_bus = bus_capacity[bus_capacity["technology"] == technology]
    bus_country = bus_lookup.set_index("bus_index")["country"]
    bus_ids = bus_lookup.set_index("bus_index")["bus_id"]
    scenario_capacity = np.zeros(n_buses, dtype=float)
    if not scenario_bus.empty:
        totals = scenario_bus.groupby("bus_index")["scenario_capacity_mw"].sum()
        scenario_capacity[totals.index.to_numpy(int)] = totals.to_numpy(float)

    country_bus_indices = build_country_bus_indices(bus_lookup)
    country_capacity_sum = {
        country: float(scenario_capacity[indices].sum()) for country, indices in country_bus_indices.items()
    }
    generation_records: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []

    for weather_year, group in generation_rows.groupby("weather_year", sort=True):
        group = group.copy()
        group["technology_generation_mw_tmp"] = pd.to_numeric(group[cfg["column"]], errors="coerce").fillna(0.0)
        group["technology_capacity_mw_tmp"] = group["country_model"].map(country_capacity_sum).fillna(0.0)
        group["needs_profile_tmp"] = group["technology_generation_mw_tmp"].gt(0.0) & group[
            "technology_capacity_mw_tmp"
        ].gt(0.0)
        profile_group = group[group["needs_profile_tmp"]]
        positions_by_timestamp: dict[pd.Timestamp, int] = {}
        raw_generation_by_time: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        cf_path = cf_root / cfg["weather_subdir"] / f"{cfg['prefix']}{int(weather_year)}.nc"
        resolved_cf_path = resolve_weather_cf_path(cf_path, logger=LOG) if not profile_group.empty else None
        if not profile_group.empty and resolved_cf_path is None:
            raise FileNotFoundError(
                f"Required CF file for {technology} {weather_year} is missing, empty, or unreadable: {cf_path}. "
                "Refusing to omit the weather year from generation outputs."
            )

        if not profile_group.empty:
            requested = tuple(sorted(pd.to_datetime(group["peak_timestamp"]).unique()))
            key = (str(resolved_cf_path), requested)
            cached = None if cf_cache is None else cf_cache.get(key)
            if cached is None:
                with xr.open_dataset(resolved_cf_path) as ds:
                    normalize_cf_dataarray(ds["cf"], resolved_cf_path)  # Validate; retain native backend dimension order.
                    cf = ds["cf"]
                    max_time_index = int(cf.sizes["time"])
                    for timestamp in requested:
                        ts = pd.Timestamp(timestamp)
                        time_pos = timestamp_to_hour_index(ts, int(weather_year))
                        if 0 <= time_pos < max_time_index:
                            positions_by_timestamp[ts] = time_pos
                    unique_positions = sorted(set(positions_by_timestamp.values()))
                    cf_block = load_cf_block(cf, unique_positions)
                cached = (positions_by_timestamp, unique_positions, cf_block)
                if cf_cache is not None:
                    cf_cache[key] = cached
            positions_by_timestamp, unique_positions, cf_block = cached
            for idx, time_pos in enumerate(unique_positions):
                cf_bus, valid_weight_sum = compute_bus_cf(cf_block[idx], tech_data, n_buses)
                raw_generation = np.zeros(n_buses, dtype=float)
                valid_profile = valid_weight_sum > 0.0
                raw_generation[valid_profile] = cf_bus[valid_profile] * valid_weight_sum[valid_profile]
                raw_generation_by_time[time_pos] = (cf_bus, raw_generation, valid_profile)
        LOG.info(
            "processed %s weather_year=%s rows=%s profile_rows=%s timestamps=%s",
            technology,
            int(weather_year),
            len(group),
            len(profile_group),
            len(raw_generation_by_time),
        )

        for row in group.itertuples(index=False):
            timestamp = pd.Timestamp(row.peak_timestamp)
            model_country = str(row.country_model)
            country_indices = country_bus_indices.get(model_country, np.array([], dtype=int))
            if bool(row.needs_profile_tmp):
                time_pos = positions_by_timestamp.get(timestamp)
                if time_pos is None:
                    LOG.warning("timestamp %s not found in %s", timestamp, resolved_cf_path)
                    continue
                cf_bus, raw_generation, valid_profile = raw_generation_by_time[time_pos]
            else:
                cf_bus = np.full(n_buses, np.nan, dtype=float)
                raw_generation = np.zeros(n_buses, dtype=float)
                valid_profile = np.zeros(n_buses, dtype=bool)

            national_generation = float(row.technology_generation_mw_tmp)
            country_profile_available = bool(valid_profile[country_indices].any())
            country_raw_total = float(raw_generation[country_indices].sum()) if country_profile_available else 0.0
            if country_profile_available and country_raw_total > 0.0:
                # Preserve the TYNDP national generation level and use the
                # self-generated raster profile only for the nodal distribution.
                scale_factor = national_generation / country_raw_total
                fallback_required = False
                distribution_mode = "cf_scaled"
                scaled_country_generation = raw_generation[country_indices] * scale_factor
                country_bus_capacity = scenario_capacity[country_indices]
                if bool((scaled_country_generation > country_bus_capacity + 1e-6).any()):
                    scaled_country_generation, unallocated = allocate_capped_weighted_generation(
                        national_generation,
                        raw_generation[country_indices],
                        country_bus_capacity,
                    )
                    distribution_mode = "cf_scaled_capacity_shortfall" if unallocated > 1e-6 else "cf_scaled_capped"
            elif national_generation == 0.0:
                scale_factor = 0.0
                fallback_required = False
                distribution_mode = "zero_national_generation"
                scaled_country_generation = np.zeros(len(country_indices), dtype=float)
            elif country_profile_available and zero_profile_fallback_mode == "capacity":
                scale_factor = np.nan
                scaled_country_generation, fallback_required = capacity_fallback_generation(
                    national_generation,
                    country_indices,
                    scenario_capacity,
                    cap_at_installed_capacity=True,
                )
                if fallback_required:
                    unallocated = national_generation - float(scaled_country_generation.sum())
                    distribution_mode = (
                        "capacity_fallback_zero_profile_capped"
                        if unallocated > 1e-6
                        else "capacity_fallback_zero_profile"
                    )
                else:
                    distribution_mode = "zero_profile_no_capacity"
            elif country_profile_available:
                scale_factor = np.nan
                fallback_required = False
                distribution_mode = "profile_zero_no_fallback"
                scaled_country_generation = np.zeros(len(country_indices), dtype=float)
            else:
                scale_factor = np.nan
                # This branch is deliberately conservative: without a usable
                # profile, generation is spread by installed capacity rather than
                # inventing weather structure.
                scaled_country_generation, fallback_required = capacity_fallback_generation(
                    national_generation,
                    country_indices,
                    scenario_capacity,
                )
                distribution_mode = "capacity_fallback" if fallback_required else "no_profile_no_capacity"

            country_label = label_for_country(model_country, cluster_map)
            source_countries = ",".join(sources_for_country(model_country, cluster_map))
            active_bus_count = len(country_indices)
            unallocated_generation_mw = max(
                national_generation - float(scaled_country_generation.sum()),
                0.0,
            )
            if unallocated_generation_mw <= 1e-6:
                unallocated_generation_mw = 0.0
            for local_index, bus_index in enumerate(country_indices):
                bus_generation_raw = float(raw_generation[bus_index])
                scaled_generation = float(scaled_country_generation[local_index])
                recipient_country = str(bus_country.loc[bus_index])
                generation_records.append(
                    {
                        "technology": technology,
                        "country": recipient_country,
                        "country_label": label_for_country(recipient_country, cluster_map),
                        "source_countries": source_countries,
                        "bus": bus_ids[bus_index],
                        "timestamp": timestamp.isoformat(),
                        "weather_year": int(weather_year),
                        "week": row.week,
                        "national_generation_mw": national_generation,
                        "bus_installed_capacity_mw": float(scenario_capacity[bus_index]),
                        "bus_cf": float(cf_bus[bus_index]) if np.isfinite(cf_bus[bus_index]) else np.nan,
                        "raw_bus_generation_mw": bus_generation_raw,
                        "scale_factor": float(scale_factor) if np.isfinite(scale_factor) else np.nan,
                        "scaled_bus_generation_mw": scaled_generation,
                        "fallback_required": fallback_required,
                        "distribution_mode": distribution_mode,
                    }
                )

            diagnostics.append(
                {
                    "technology": technology,
                    "country": model_country,
                    "country_label": country_label,
                    "source_countries": source_countries,
                    "timestamp": timestamp.isoformat(),
                    "weather_year": int(weather_year),
                    "week": row.week,
                    "national_generation_mw": national_generation,
                    "raw_country_generation_mw": country_raw_total,
                    "scale_factor": float(scale_factor) if np.isfinite(scale_factor) else np.nan,
                    "fallback_required": fallback_required,
                    "country_profile_available": country_profile_available,
                    "distribution_mode": distribution_mode,
                    "unallocated_generation_mw": unallocated_generation_mw,
                    "active_buses": active_bus_count,
                    "total_bus_capacity_mw": float(scenario_capacity[country_indices].sum()),
                }
            )

    return generation_records, diagnostics


def generation_source_calendar(source_csv: Path, weather_years: range) -> dict[str, Any]:
    """Verify the national producer's calendar before consuming its generation.

    Copy its provenance rather than claiming that an arbitrary input CSV was
    normalized. The final source manifest is published after all source tables.
    """
    source_manifest = source_csv.with_suffix(".manifest.json")
    if not source_manifest.is_file():
        raise ValueError(f"Rebuild national RES sources: missing calendar manifest {source_manifest}")
    calendar_metadata = json.loads(source_manifest.read_text(encoding="utf-8")).get("res_source_calendar", {})
    if (calendar_metadata.get("version") != PECD_CALENDAR_VERSION
            or calendar_metadata.get("policy") != PECD_CALENDAR_POLICY
            or not set(weather_years).issubset(calendar_metadata.get("weather_years", []))
            or source_csv.stat().st_mtime_ns > source_manifest.stat().st_mtime_ns):
        raise ValueError(f"Rebuild national RES sources: stale or incompatible calendar manifest {source_manifest}")
    return calendar_metadata


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = resolve_settings(parse_args())
    source_calendar = generation_source_calendar(
        settings["generation_long_csv"], range(int(settings["start_year"]), int(settings["end_year"]) + 1)
    )
    out_paths = output_paths(settings["output_dir"])
    cluster_map = read_cluster_map(settings)
    excluded_source_countries = read_excluded_countries(settings.get("excluded_countries_csv"))
    generation_rows = load_generation_rows(
        settings["generation_long_csv"],
        cluster_map,
        int(settings["start_year"]),
        int(settings["end_year"]),
        int(settings["target_year"]),
        excluded_source_countries,
    )
    source_metadata = json.loads(settings["generation_long_csv"].with_suffix(".manifest.json").read_text(encoding="utf-8"))
    pv_chronology = source_metadata.get("italian_pv_chronology")
    if (int(settings["target_year"]) in (2030, 2040)
            and generation_rows.country_model.eq("IT").any()
            and (not pv_chronology or pv_chronology.get("policy") != ITALIAN_PV_POLICY)):
        raise ValueError("Rebuild national sources with the current Italian PV chronology before spatial generation")
    ds, bus_lookup, bus_capacity = load_capacity_outputs(settings)
    tech_data = precompute_cell_weights(ds, bus_lookup)
    bus_capacity = scenario_bus_capacity(bus_capacity, bus_lookup)

    generation_records: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for weather_year, year_rows in generation_rows.groupby("weather_year", sort=True):
        # PV, rooftop PV and CSP share weather. Keep only this year's sampled
        # slices in memory; never reread the same compressed file per technology.
        cf_cache = {}
        for technology in TECH_CONFIG:
            LOG.info("starting generation disaggregation for %s/%s", technology, weather_year)
            tech_records, tech_diag = generation_for_technology(
                technology, year_rows, settings["weather_root"], tech_data[technology],
                bus_capacity, bus_lookup, cluster_map,
                str(settings.get("zero_profile_fallback_mode", "none")), cf_cache=cf_cache,
            )
            generation_records.extend(tech_records)
            diagnostics.extend(tech_diag)

    pd.DataFrame(generation_records).to_csv(out_paths["generation_csv"], index=False)
    pd.DataFrame(diagnostics).to_csv(out_paths["diagnostics_csv"], index=False)
    manifest = {
        "scenario_name": settings["scenario_name"],
        "project_root": str(settings["project_root"]),
        "network_dir": str(settings["network_dir"]),
        "simulation_dir": str(settings["simulation_dir"]) if settings.get("simulation_dir") is not None else None,
        "target_year": settings["target_year"],
        "start_year": settings["start_year"],
        "end_year": settings["end_year"],
        "atlite_case_dir": str(settings["atlite_case_dir"]) if settings.get("atlite_case_dir") is not None else None,
        "generation_long_csv": str(settings["generation_long_csv"]),
        "excluded_countries_csv": str(settings["excluded_countries_csv"])
        if settings.get("excluded_countries_csv")
        else None,
        "excluded_source_countries": sorted(excluded_source_countries),
        "zero_profile_fallback_mode": settings.get("zero_profile_fallback_mode"),
        "weather_root": str(settings["weather_root"]),
        "capacity_output_dir": str(settings["capacity_output_dir"]),
        "capacity_schema_version": int(ds.attrs.get("capacity_schema_version", 1)),
        # National generation is already normalized by its raw PECD reader;
        # record that convention here without shifting the values a second time.
        "res_source_calendar": source_calendar,
        "italian_pv_chronology": pv_chronology,
        "generation_source_manifest": str(settings["generation_long_csv"].with_suffix(".manifest.json")),
        "cells_nc": str(settings["cells_nc"]),
        "bus_lookup_csv": str(settings["bus_lookup_csv"]),
        "bus_capacity_csv": str(settings["bus_capacity_csv"]),
        "outputs": {key: str(value) for key, value in out_paths.items()},
    }
    write_json(out_paths["manifest_json"], manifest)
    LOG.info("done")


if __name__ == "__main__":
    main()
