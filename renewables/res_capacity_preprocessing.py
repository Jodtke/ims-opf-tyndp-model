"""Prepare renewable capacity potentials and bus-level scenario capacities.

The script links three data layers that are kept separate upstream: raster
potentials from the Atlite-like preprocessing, current renewable sites from the
plant database, and national TYNDP capacity targets. Current capacity is first
placed back into eligible raster cells assigned to each bus. Additional scenario
capacity is then filled by investment resource class, which gives preference to
better weather-resource cells without hard-coding a single best-cell ranking.

Solar is split into utility-scale PV (`pv`), rooftop PV (`pv_rooftop`) and
concentrated solar power (`csp`). Rooftop PV follows bus load shares instead of
land potential. CSP expands existing CSP sites and otherwise uses the best PV
cells that utility-scale PV leaves free.

The resulting files contain cell and bus capacities, diagnostics on saturated
potentials, and the capacity basis later used to scale renewable generation
profiles to TYNDP weather-year generation.
"""

# Method and data references
# - hofmann2021: Hofmann et al. (2021), atlite; resource potentials and capacity factors
#   behind the classes.
# - gotzens2019: Gotzens et al. (2019), powerplantmatching; current renewable sites.
# - entso-e2025: ENTSO-E and ENTSOG (2025), TYNDP 2024 National Trends; national
#   capacity targets.
# - jahnke2026b: Jahnke (2026), regionalisation of the European grid inputs.

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from res_common import (
    DEFAULT_END_YEAR,
    DEFAULT_PROJECT_ROOT,
    DEFAULT_START_YEAR,
    ac_buses,
    aggregate_current_capacity_by_bus,
    apply_offshore_distance_filter,
    assign_points_to_polygons,
    build_bus_lookup,
    build_onshore_voronoi,
    build_simulation_case_dir,
    convert_capacity_series_to_mw,
    dc_bus_mask,
    ensure_dir,
    load_plants,
    load_reduced_buses,
    map_country_code,
    normalize_cf_dataarray,
    onshore_voronoi_is_current,
    onshore_voronoi_signature,
    parse_optional_float,
    parse_threshold_value,
    read_excluded_countries,
    resolve_cli_path,
    resolve_path,
    resolve_weather_cf_path,
    write_onshore_voronoi,
)

from grid.pipeline_config import load_yaml_like as load_yaml_config
from tyndp_common.constants import TYNDP_SCENARIO, TYNDP_TARGET_YEARS, scenario_mask
from tyndp_common.countries import normalize_country_name_or_code
from tyndp_common.country_clusters import (
    CountryClusterMap,
    derive_network_country_map,
    label_for_country,
    merge_country_cluster_maps,
    read_country_cluster_map,
)
from tyndp_common.fileio import detect_delimiter, write_json
from tyndp_common.market_nodes import source_countries
from tyndp_common.settings import ATLITE_PROFILE_DIR
from tyndp_common.sources import prepare_corsica_target_year, unspecified_corsica_scenario
from tyndp_common.years import infer_target_year, validate_path_target_year, validate_tyndp_target_year

LOG = logging.getLogger(__name__)
DEFAULT_ATLITE_CASE_DIR = ATLITE_PROFILE_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build scenario-specific RES raster and bus capacities from global Atlite outputs."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--network-dir", type=Path, default=None)
    parser.add_argument("--simulation-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--atlite-case-dir", type=Path, default=None)
    parser.add_argument("--availability-onshore-nc", type=Path, default=None)
    parser.add_argument("--availability-offshore-nc", type=Path, default=None)
    parser.add_argument("--target-capacity-csv", type=Path, default=None)
    parser.add_argument("--pv-power-csv", type=Path, default=None)
    parser.add_argument("--onwind-power-csv", type=Path, default=None)
    parser.add_argument("--offwind-power-csv", type=Path, default=None)
    parser.add_argument("--weather-root", type=Path, default=None)
    parser.add_argument("--buses-csv", type=Path, default=None)
    parser.add_argument("--plants-csv", type=Path, default=None)
    parser.add_argument("--country-clusters-csv", type=Path, default=None)
    parser.add_argument("--excluded-countries-csv", type=Path, default=None)
    parser.add_argument("--onshore-voronoi-geojson", type=Path, default=None)
    parser.add_argument("--generated-onshore-voronoi-geojson", type=Path, default=None)
    parser.add_argument("--offshore-eez-geojson", type=Path, default=None)
    parser.add_argument("--onshore-mask-geojson", action="append", default=None)
    parser.add_argument("--target-year", type=int, default=None)
    parser.add_argument("--start-year", type=int, default=None)
    parser.add_argument("--end-year", type=int, default=None)
    parser.add_argument("--tyndp-scenario", default=None)
    parser.add_argument("--tyndp-capacity-unit", default=None)
    parser.add_argument("--min-p-max-pu", default=None)
    parser.add_argument("--min-p-nom-max", default=None)
    parser.add_argument("--min-distance-offshore-km", type=float, default=None)
    parser.add_argument("--max-distance-offshore-km", type=float, default=None)
    parser.add_argument(
        "--load-shares-csv",
        type=Path,
        default=None,
        help="Bus load shares used to site rooftop PV.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def default_settings() -> dict[str, Any]:
    return {
        "scenario_name": "res_capacity_preprocessing",
        "project_root": str(DEFAULT_PROJECT_ROOT),
        "network_dir": None,
        "simulation_dir": None,
        "output_dir": None,
        "atlite_case_dir": str(DEFAULT_ATLITE_CASE_DIR),
        "availability_onshore_nc": None,
        "availability_offshore_nc": None,
        "target_capacity_csv": None,
        "pv_power_csv": None,
        "onwind_power_csv": None,
        "offwind_power_csv": None,
        "weather_root": None,
        "buses_csv": None,
        "plants_csv": None,
        "country_clusters_csv": None,
        "excluded_countries_csv": None,
        "onshore_voronoi_geojson": None,
        "generated_onshore_voronoi_geojson": None,
        "offshore_eez_geojson": str(
            DEFAULT_PROJECT_ROOT / "datashapes" / "eez_offshore_eu27_uk_no_europe_only.geojson"
        ),
        "onshore_mask_geojsons": [str(DEFAULT_PROJECT_ROOT / "datashapes" / "europe_shape.geojson")],
        "target_year": None,
        "start_year": DEFAULT_START_YEAR,
        "end_year": DEFAULT_END_YEAR,
        "tyndp_scenario": TYNDP_SCENARIO,
        "tyndp_capacity_unit": "GW",
        "min_p_max_pu": 0.0,
        "min_p_nom_max": 0.0,
        "min_distance_offshore_km": None,
        "max_distance_offshore_km": None,
        "load_shares_csv": None,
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
        "availability_onshore_nc": resolve_cli_path(args.availability_onshore_nc),
        "availability_offshore_nc": resolve_cli_path(args.availability_offshore_nc),
        "target_capacity_csv": resolve_cli_path(args.target_capacity_csv),
        "pv_power_csv": resolve_cli_path(args.pv_power_csv),
        "onwind_power_csv": resolve_cli_path(args.onwind_power_csv),
        "offwind_power_csv": resolve_cli_path(args.offwind_power_csv),
        "weather_root": resolve_cli_path(args.weather_root),
        "buses_csv": resolve_cli_path(args.buses_csv),
        "plants_csv": resolve_cli_path(args.plants_csv),
        "country_clusters_csv": resolve_cli_path(args.country_clusters_csv),
        "excluded_countries_csv": resolve_cli_path(args.excluded_countries_csv),
        "onshore_voronoi_geojson": resolve_cli_path(args.onshore_voronoi_geojson),
        "generated_onshore_voronoi_geojson": resolve_cli_path(args.generated_onshore_voronoi_geojson),
        "offshore_eez_geojson": resolve_cli_path(args.offshore_eez_geojson),
        "target_year": args.target_year,
        "start_year": args.start_year,
        "end_year": args.end_year,
        "tyndp_scenario": args.tyndp_scenario,
        "tyndp_capacity_unit": args.tyndp_capacity_unit,
        "min_p_max_pu": args.min_p_max_pu,
        "min_p_nom_max": args.min_p_nom_max,
        "min_distance_offshore_km": args.min_distance_offshore_km,
        "max_distance_offshore_km": args.max_distance_offshore_km,
        "load_shares_csv": resolve_cli_path(getattr(args, "load_shares_csv", None)),
    }
    for key, value in overrides.items():
        if value is not None:
            settings[key] = value
    if args.onshore_mask_geojson:
        settings["onshore_mask_geojsons"] = [resolve_cli_path(path) for path in args.onshore_mask_geojson]
    for threshold_key in ("min_p_max_pu", "min_p_nom_max"):
        settings[threshold_key] = parse_threshold_value(settings.get(threshold_key))
    settings["min_distance_offshore_km"] = parse_optional_float(
        settings.get("min_distance_offshore_km"),
        "min_distance_offshore_km",
    )
    settings["max_distance_offshore_km"] = parse_optional_float(
        settings.get("max_distance_offshore_km"),
        "max_distance_offshore_km",
    )
    if (
        settings["min_distance_offshore_km"] is not None
        and settings["max_distance_offshore_km"] is not None
        and settings["min_distance_offshore_km"] > settings["max_distance_offshore_km"]
    ):
        raise ValueError("min_distance_offshore_km must be <= max_distance_offshore_km.")
    settings["overwrite"] = args.overwrite or bool(settings.get("overwrite", False))

    project_root = resolve_path(settings.get("project_root"), base_dir=config_dir) or DEFAULT_PROJECT_ROOT
    settings["project_root"] = project_root

    network_dir = resolve_path(settings.get("network_dir"), base_dir=project_root)
    if network_dir is None:
        raise ValueError("network_dir is required.")
    settings["network_dir"] = network_dir
    settings["target_year"] = infer_target_year(network_dir, settings.get("target_year"))
    if settings["target_year"] is None:
        raise ValueError("Could not infer target year. Provide target_year explicitly.")
    settings["target_year"] = validate_tyndp_target_year(settings["target_year"])
    settings["atlite_case_dir"] = resolve_path(settings.get("atlite_case_dir"), base_dir=project_root)
    if settings.get("simulation_dir") is not None:
        settings["simulation_dir"] = resolve_path(settings["simulation_dir"], base_dir=project_root)
    else:
        settings["simulation_dir"] = settings["project_root"] / "renewables"

    settings["buses_csv"] = resolve_path(settings.get("buses_csv"), base_dir=project_root) or (
        network_dir / "buses.csv"
    )
    settings["plants_csv"] = resolve_path(settings.get("plants_csv"), base_dir=project_root) or (
        network_dir / "plants.csv"
    )
    settings["country_clusters_csv"] = resolve_path(settings.get("country_clusters_csv"), base_dir=project_root) or (
        network_dir / "cesa_country_clusters.csv"
    )
    settings["excluded_countries_csv"] = resolve_path(settings.get("excluded_countries_csv"), base_dir=project_root)
    if settings["excluded_countries_csv"] is None:
        candidate = network_dir / "excluded_countries.csv"
        settings["excluded_countries_csv"] = candidate if candidate.exists() else None
    if settings["availability_onshore_nc"] is not None:
        settings["availability_onshore_nc"] = resolve_path(settings["availability_onshore_nc"], base_dir=project_root)
    elif settings["atlite_case_dir"] is not None:
        settings["availability_onshore_nc"] = settings["atlite_case_dir"] / "availability_onshore.nc"
    else:
        settings["availability_onshore_nc"] = DEFAULT_ATLITE_CASE_DIR / "availability_onshore.nc"
    if settings["availability_offshore_nc"] is not None:
        settings["availability_offshore_nc"] = resolve_path(settings["availability_offshore_nc"], base_dir=project_root)
    elif settings["atlite_case_dir"] is not None:
        settings["availability_offshore_nc"] = settings["atlite_case_dir"] / "availability_offshore.nc"
    else:
        settings["availability_offshore_nc"] = DEFAULT_ATLITE_CASE_DIR / "availability_offshore.nc"
    if settings.get("weather_root") is not None:
        settings["weather_root"] = resolve_path(settings["weather_root"], base_dir=project_root)
    else:
        settings["weather_root"] = settings["atlite_case_dir"]
    settings["offshore_eez_geojson"] = resolve_path(settings["offshore_eez_geojson"], base_dir=project_root)
    settings["onshore_voronoi_geojson"] = resolve_path(settings.get("onshore_voronoi_geojson"), base_dir=project_root)
    generated_default = (
        settings["project_root"]
        / "datashapes"
        / "generated_regions"
        / f"{settings['network_dir'].parent.name}_{settings['network_dir'].name}_onshore_voronoi.geojson"
    )
    settings["generated_onshore_voronoi_geojson"] = (
        resolve_path(
            settings.get("generated_onshore_voronoi_geojson"),
            base_dir=project_root,
        )
        or generated_default
    )
    settings["load_shares_csv"] = resolve_path(settings.get("load_shares_csv"), base_dir=project_root) or (
        project_root
        / "load"
        / network_dir.parent.name
        / network_dir.name
        / "disaggregated_load_country_bus_shares_load_pop40_gdp60.csv"
    )

    if settings.get("output_dir") is None:
        settings["output_dir"] = (
            build_simulation_case_dir(
                settings["simulation_dir"],
                settings["network_dir"],
                settings["atlite_case_dir"],
            )
            / "res_bus_cap_preprocessed"
        )
    else:
        settings["output_dir"] = resolve_path(settings["output_dir"], base_dir=project_root)

    target_year = settings["target_year"]
    project_root = settings["project_root"]
    if settings.get("target_capacity_csv") is None:
        settings["target_capacity_csv"] = (
            project_root / "renewables" / f"res_generation_mapping_diag_{target_year}_tyndp2024.csv"
        )
    else:
        settings["target_capacity_csv"] = resolve_path(settings["target_capacity_csv"], base_dir=project_root)
    if settings.get("pv_power_csv") is None:
        settings["pv_power_csv"] = project_root / "renewables" / f"pv_power_{target_year}_tyndp2024.csv"
    else:
        settings["pv_power_csv"] = resolve_path(settings["pv_power_csv"], base_dir=project_root)
    if settings.get("onwind_power_csv") is None:
        settings["onwind_power_csv"] = project_root / "renewables" / f"won_power_{target_year}_tyndp2024.csv"
    else:
        settings["onwind_power_csv"] = resolve_path(settings["onwind_power_csv"], base_dir=project_root)
    if settings.get("offwind_power_csv") is None:
        settings["offwind_power_csv"] = project_root / "renewables" / f"woff_power_{target_year}_tyndp2024.csv"
    else:
        settings["offwind_power_csv"] = resolve_path(settings["offwind_power_csv"], base_dir=project_root)

    settings["onshore_mask_geojsons"] = [
        resolve_path(path, base_dir=project_root) for path in settings.get("onshore_mask_geojsons", [])
    ]
    for required in ("availability_onshore_nc", "availability_offshore_nc", "offshore_eez_geojson"):
        if settings.get(required) is None:
            raise ValueError(f"{required} is required.")
    return settings


def resolve_onshore_voronoi(settings: dict[str, Any], buses: pd.DataFrame) -> Path:
    """Return the onshore Voronoi regions for the current network.

    An explicit ``onshore_voronoi_geojson`` other than the generated path is used
    as given. The generated file is named after the network case only, and case
    names stay the same when a grid is recomputed, so it is reused only while its
    stored signature still matches the current buses and onshore masks.
    """
    generated = Path(settings["generated_onshore_voronoi_geojson"])
    explicit = settings.get("onshore_voronoi_geojson")
    if explicit is not None and Path(explicit) != generated and Path(explicit).exists():
        return Path(explicit)

    masks = settings["onshore_mask_geojsons"]
    signature = onshore_voronoi_signature(buses, masks)
    if not settings.get("overwrite") and onshore_voronoi_is_current(generated, signature):
        LOG.info("reusing onshore Voronoi %s", generated)
        return generated
    LOG.info("building onshore Voronoi for %s", settings["network_dir"])
    write_onshore_voronoi(generated, build_onshore_voronoi(buses, masks), signature=signature)
    return generated


def read_cluster_map(settings: dict[str, Any]) -> CountryClusterMap:
    network_map = derive_network_country_map(settings["buses_csv"])
    external_map = read_country_cluster_map(settings["country_clusters_csv"])
    return merge_country_cluster_maps(network_map, external_map)


# `pv` is utility-scale PV only; rooftop PV and concentrated solar power (CSP)
# are carried as their own technologies because they differ in siting and in
# their ability to provide inertia or synthetic inertia.
TARGET_CAPACITY_TECH_MAP = {
    "pv": {"pv", "solar_pv"},
    "pv_rooftop": {"pv_rooftop", "solar_rooftop"},
    "csp": {"csp", "solar_thermal", "solar_thermal_with_storage"},
    "onwind": {"onwind", "wind_onshore"},
    "offwind": {"offwind", "wind_offshore", "offwind_ac", "offwind_dc", "wind_offshore_ac", "wind_offshore_dc"},
}
RES_TECHNOLOGIES = tuple(TARGET_CAPACITY_TECH_MAP)
SOLAR_SUBTYPE_TECHNOLOGIES = ("pv_rooftop", "csp")
POWER_CSV_SETTING = {
    "pv": "pv_power_csv",
    "pv_rooftop": "pv_power_csv",
    "csp": "pv_power_csv",
    "onwind": "onwind_power_csv",
    "offwind": "offwind_power_csv",
}


def parse_numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def target_year_column(lower_cols: dict[str, str]) -> str | None:
    for key in ("target_year", "ref_year", "reference_year", "year"):
        column = lower_cols.get(key)
        if column is not None:
            return column
    return None


def filter_to_tyndp_target_year(
    df: pd.DataFrame,
    path: Path,
    settings: dict[str, Any],
    lower_cols: dict[str, str],
    *,
    require_column: bool,
) -> pd.DataFrame:
    year = validate_tyndp_target_year(int(settings["target_year"]))
    year_col = target_year_column(lower_cols)
    if year_col is None:
        hint = (
            ". Regenerate the file with year/target_year/ref_year metadata, or include the target year in the file name."
            if require_column
            else ""
        )
        validate_path_target_year(path, year, context="RES target table", hint=hint)
        return df.copy()

    df = prepare_corsica_target_year(df, year, year_col, path)
    years = parse_numeric_series(df[year_col]).round()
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


def filter_to_tyndp_scenario(df: pd.DataFrame, settings: dict[str, Any], lower_cols: dict[str, str]) -> pd.DataFrame:
    scenario_col = lower_cols.get("scenario")
    if scenario_col is None:
        return df
    requested = str(settings["tyndp_scenario"]).strip()
    if not requested:
        return df
    return df[scenario_mask(df[scenario_col], requested) | unspecified_corsica_scenario(df, scenario_col)].copy()


TECH_WEATHER_CONFIG = {
    "pv": {"weather_subdir": "pv", "prefix": "pv_cf_"},
    "onwind": {"weather_subdir": "onwind", "prefix": "onwind_cf_"},
    "offwind": {"weather_subdir": "offwind", "prefix": "offwind_cf_"},
}


def threshold_for_technology(value: Any, technology: str) -> float:
    raw_value = value
    if isinstance(value, dict):
        raw_value = value.get(technology, value.get("default", 0.0))
    if raw_value in (None, ""):
        return 0.0
    try:
        return float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid threshold value for {technology}: {raw_value!r}") from exc


def compute_mean_cell_cf(
    cells: pd.DataFrame,
    weather_root: Path,
    technology: str,
    start_year: int,
    end_year: int,
) -> np.ndarray:
    if cells.empty:
        return np.array([], dtype=float)

    row_ix = cells["row_ix"].to_numpy(int)
    col_ix = cells["col_ix"].to_numpy(int)
    sums = np.zeros(len(cells), dtype=float)
    counts = np.zeros(len(cells), dtype=np.int64)
    found_any = False
    cfg = TECH_WEATHER_CONFIG[technology]

    for weather_year in range(start_year, end_year + 1):
        cf_path = weather_root / cfg["weather_subdir"] / f"{cfg['prefix']}{weather_year}.nc"
        resolved_cf_path = resolve_weather_cf_path(cf_path, logger=LOG)
        if resolved_cf_path is None:
            LOG.warning("missing CF file for %s %s during cell filtering", technology, weather_year)
            continue
        found_any = True
        with xr.open_dataset(resolved_cf_path) as ds:
            cf = normalize_cf_dataarray(ds["cf"], resolved_cf_path)
            mean_cf = np.asarray(cf.mean(dim="time", skipna=True).values, dtype=np.float64)
            cell_values = mean_cf[row_ix, col_ix]
            valid = np.isfinite(cell_values)
            sums += np.where(valid, cell_values, 0.0)
            counts += valid.astype(np.int64)

    if not found_any:
        raise FileNotFoundError(
            f"No CF files found for {technology} in {weather_root} for years {start_year}-{end_year}."
        )

    return np.divide(
        sums,
        counts,
        out=np.full(len(cells), np.nan, dtype=float),
        where=counts > 0,
    )


def apply_cell_threshold_filters(
    cells: pd.DataFrame,
    technology: str,
    settings: dict[str, Any],
) -> pd.DataFrame:
    if cells.empty:
        return cells

    min_p_nom_max = threshold_for_technology(settings.get("min_p_nom_max"), technology)
    min_p_max_pu = threshold_for_technology(settings.get("min_p_max_pu"), technology)
    filtered = cells.copy()

    if min_p_nom_max > 0.0:
        before_cells = len(filtered)
        before_buses = filtered["bus_id"].nunique()
        filtered = filtered[filtered["p_nom_max_mw"] >= min_p_nom_max].copy()
        after_cells = len(filtered)
        after_buses = filtered["bus_id"].nunique()
        LOG.info(
            "applied min_p_nom_max=%.4f for %s at cell level: kept %d/%d cells across %d/%d buses",
            min_p_nom_max,
            technology,
            after_cells,
            before_cells,
            after_buses,
            before_buses,
        )

    if min_p_max_pu > 0.0 and not filtered.empty:
        weather_root = settings.get("weather_root")
        if weather_root is None:
            raise ValueError("min_p_max_pu requires weather_root or atlite_case_dir.")
        filtered["mean_cell_cf"] = compute_mean_cell_cf(
            filtered,
            weather_root,
            technology,
            int(settings["start_year"]),
            int(settings["end_year"]),
        )
        valid_cf = filtered[np.isfinite(filtered["mean_cell_cf"])].copy()
        if valid_cf.empty:
            LOG.warning("no valid mean CF values found for %s during cell filtering", technology)
            return filtered.iloc[0:0].copy()
        before_cells = len(filtered)
        before_buses = filtered["bus_id"].nunique()
        filtered = valid_cf[valid_cf["mean_cell_cf"] >= min_p_max_pu].copy()
        after_cells = len(filtered)
        after_buses = filtered["bus_id"].nunique()
        LOG.info(
            "applied min_p_max_pu=%.4f for %s at cell level: kept %d/%d cells across %d/%d buses",
            min_p_max_pu,
            technology,
            after_cells,
            before_cells,
            after_buses,
            before_buses,
        )
        filtered = filtered.drop(columns=["mean_cell_cf"], errors="ignore")

    return filtered


def load_target_capacity(
    path: Path,
    settings: dict[str, Any],
    cluster_map: CountryClusterMap,
    technology: str | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(path, sep=detect_delimiter(path))
    lower_cols = {column.lower(): column for column in df.columns}
    excluded_source_countries = set(settings.get("excluded_source_countries") or [])

    raw_solar = {"solar_type", "capacity", "market_node"}.issubset(lower_cols)
    raw_wind = {"wind_type", "installed_capacity_gw", "market_node"}.issubset(lower_cols)
    if raw_solar or raw_wind:
        if technology is None:
            raise ValueError("technology is required for zonal TYNDP RES targets.")
        df = filter_to_tyndp_target_year(df, path, settings, lower_cols, require_column=False)
        df = filter_to_tyndp_scenario(df, settings, lower_cols)
        country_col = lower_cols["country"]
        if raw_solar:
            type_col = lower_cols["solar_type"]
            df["technology_key"] = df[type_col].astype(str).str.strip().str.lower()
            df = df[df["technology_key"].isin(TARGET_CAPACITY_TECH_MAP[technology])].copy()
            values = parse_numeric_series(df[lower_cols["capacity"]]).fillna(0.0)
            if "unit" in lower_cols:
                units = df[lower_cols["unit"]].astype(str).str.strip().str.upper()
                factors = units.map({"GW": 1000.0, "MW": 1.0}).fillna(1.0)
                df["target_capacity_mw"] = values * factors
            else:
                df["target_capacity_mw"] = values * 1000.0
        else:
            type_col = lower_cols["wind_type"]
            wanted = "onshore" if technology == "onwind" else "offshore"
            df = df[df[type_col].astype(str).str.strip().str.lower().eq(wanted)].copy()
            df["target_capacity_mw"] = (
                parse_numeric_series(df[lower_cols["installed_capacity_gw"]]).fillna(0.0) * 1000.0
            )
        # TYNDP reports these targets per market node; the node names the source
        # country (UKNI -> NI) before the targets are summed to the model country.
        df["source_country"] = source_countries(
            df,
            normalize=normalize_country_name_or_code,
            country_column=country_col,
            node_column=lower_cols["market_node"],
        )
        if excluded_source_countries:
            df = df[~df["source_country"].isin(excluded_source_countries)].copy()
        df["model_country"] = df["source_country"].map(lambda value: map_country_code(value, cluster_map))
        df = df[df["model_country"].astype(bool)]
        return df.groupby("model_country", as_index=False)["target_capacity_mw"].sum()

    if {"tech", "total_cap_mw"}.issubset(lower_cols):
        if technology is None:
            raise ValueError("technology is required when loading target-capacity mapping diagnostics.")
        country_col = lower_cols.get("country")
        tech_col = lower_cols["tech"]
        value_col = lower_cols["total_cap_mw"]
        if country_col is None:
            raise ValueError(f"{path} is missing a country column.")

        try:
            df = filter_to_tyndp_target_year(df, path, settings, lower_cols, require_column=True)
        except ValueError as exc:
            fallback_key = POWER_CSV_SETTING.get(technology)
            fallback_path = Path(settings[fallback_key]) if fallback_key and settings.get(fallback_key) else None
            if fallback_path is not None and fallback_path.exists():
                LOG.warning(
                    "target_capacity_csv %s cannot be filtered to target_year=%s; using %s instead",
                    path,
                    settings["target_year"],
                    fallback_path,
                )
                return load_target_capacity(fallback_path, settings, cluster_map, technology=technology)
            raise ValueError(
                f"{path} cannot be filtered to target_year={settings['target_year']}. "
                "Regenerate the mapping diagnostics with year metadata or provide pv_power_csv/onwind_power_csv/offwind_power_csv."
            ) from exc
        df = filter_to_tyndp_scenario(df, settings, lower_cols)
        df["technology_key"] = df[tech_col].astype(str).str.strip().str.lower()
        allowed = TARGET_CAPACITY_TECH_MAP[technology]
        ignored = sorted(set(df["technology_key"].dropna()) - set().union(*TARGET_CAPACITY_TECH_MAP.values()))
        if ignored:
            LOG.warning("ignoring unsupported target-capacity technologies in %s: %s", path.name, ", ".join(ignored))
        df = df[df["technology_key"].isin(allowed)].copy()
        df["source_country"] = df[country_col].map(normalize_country_name_or_code)
        if excluded_source_countries:
            df = df[~df["source_country"].isin(excluded_source_countries)].copy()
        df["model_country"] = df["source_country"].map(lambda value: map_country_code(value, cluster_map))
        df["target_capacity_mw"] = parse_numeric_series(df[value_col]).fillna(0.0)
        df = df[df["model_country"].astype(bool)]
        return df.groupby("model_country", as_index=False)["target_capacity_mw"].sum()

    expected = {"country", "cap"}
    missing = sorted(expected - set(lower_cols))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    if technology in SOLAR_SUBTYPE_TECHNOLOGIES:
        # Aggregated country totals cannot be split by solar type; they stay
        # with utility-scale PV.
        LOG.warning("%s has no solar type column; no %s target is read from it", path.name, technology)
        return pd.DataFrame(columns=["model_country", "target_capacity_mw"])
    country_col = lower_cols["country"]
    cap_col = lower_cols["cap"]
    df = filter_to_tyndp_target_year(df, path, settings, lower_cols, require_column=False)
    df = filter_to_tyndp_scenario(df, settings, lower_cols)
    df["source_country"] = df[country_col].map(normalize_country_name_or_code)
    if excluded_source_countries:
        df = df[~df["source_country"].isin(excluded_source_countries)].copy()
    df["model_country"] = df["source_country"].map(lambda value: map_country_code(value, cluster_map))
    df["target_capacity_mw"] = convert_capacity_series_to_mw(
        parse_numeric_series(df[cap_col]).fillna(0.0),
        settings["tyndp_capacity_unit"],
    )
    df = df[df["model_country"].astype(bool)]
    return df.groupby("model_country", as_index=False)["target_capacity_mw"].sum()


def base_cell_table(ds: xr.Dataset, mask: np.ndarray) -> pd.DataFrame:
    row_idx, col_idx = np.where(mask)
    lat_values = np.asarray(ds["lat"].values)
    lon_values = np.asarray(ds["lon"].values)
    if lat_values.ndim == 1 and lon_values.ndim == 1:
        lon_grid, lat_grid = np.meshgrid(lon_values, lat_values)
    else:
        lat_grid = lat_values
        lon_grid = lon_values
    lat = lat_grid[row_idx, col_idx]
    lon = lon_grid[row_idx, col_idx]
    area = np.asarray(ds["area_km2"].values)[row_idx, col_idx]
    return pd.DataFrame(
        {
            "row_ix": row_idx.astype(int),
            "col_ix": col_idx.astype(int),
            "lat": lat.astype(float),
            "lon": lon.astype(float),
            "area_km2": area.astype(float),
        }
    )


def build_onshore_assignment(
    ds_onshore: xr.Dataset, voronoi_path: Path, allowed_bus_ids: set[str] | None = None
) -> pd.DataFrame:
    """Assign every onshore cell to exactly one Voronoi region (one AC bus).

    ``allowed_bus_ids`` rejects regions of other buses, e.g. an explicitly
    configured Voronoi file that was built with DC terminal buses as seeds.
    """
    mask = (
        np.isfinite(np.asarray(ds_onshore["p_nom_max_pv"].values)) & (np.asarray(ds_onshore["p_nom_max_pv"].values) > 0)
    ) | (
        np.isfinite(np.asarray(ds_onshore["p_nom_max_onwind"].values))
        & (np.asarray(ds_onshore["p_nom_max_onwind"].values) > 0)
    )
    cells = base_cell_table(ds_onshore, mask)
    points = gpd.GeoDataFrame(
        cells,
        geometry=gpd.points_from_xy(cells["lon"], cells["lat"]),
        crs="EPSG:4326",
    )
    regions = gpd.read_file(voronoi_path).to_crs("EPSG:4326")
    if allowed_bus_ids is not None:
        foreign = sorted(set(regions["name"].astype(str)) - set(allowed_bus_ids))
        if foreign:
            raise ValueError(
                f"{voronoi_path} has regions of buses that may not hold RES cells (DC or unknown): {foreign[:10]}. "
                "Rebuild the Voronoi from the AC buses of this network."
            )
    assigned = assign_points_to_polygons(points, regions, ["name", "country"])
    assigned = assigned.rename(columns={"name": "bus_id", "country": "model_country"})
    repeated = assigned.duplicated(["row_ix", "col_ix"], keep=False)
    if bool(repeated.any()):
        # Overlapping regions would count the potential of these cells twice.
        buses = sorted(assigned.loc[repeated, "bus_id"].astype(str).unique())
        raise ValueError(
            f"{int(repeated.sum())} cell rows of {voronoi_path} fall into several Voronoi regions (buses {buses[:10]})"
        )
    return pd.DataFrame(assigned.drop(columns="geometry"))


def extract_eez_country(row: pd.Series) -> str:
    for field in ("country", "Country", "ISO2", "iso2", "ISO_SOV1", "ISO_TER1", "SOVEREIGN1", "TERRITORY1"):
        value = row.get(field)
        if value not in (None, "", np.nan):
            country = normalize_country_name_or_code(value)
            if country:
                return country
    return ""


def haversine_matrix(lat: np.ndarray, lon: np.ndarray, ref_lat: np.ndarray, ref_lon: np.ndarray) -> np.ndarray:
    lat1 = np.radians(lat)[:, None]
    lon1 = np.radians(lon)[:, None]
    lat2 = np.radians(ref_lat)[None, :]
    lon2 = np.radians(ref_lon)[None, :]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def assign_nearest_buses_by_country(cells: pd.DataFrame, bus_lookup: pd.DataFrame) -> pd.DataFrame:
    outputs: list[pd.DataFrame] = []
    for country, group in cells.groupby("model_country", sort=False):
        candidates = bus_lookup[bus_lookup["country"] == country]
        group = group.copy()
        if candidates.empty:
            group["bus_id"] = ""
            outputs.append(group)
            continue
        distances = haversine_matrix(
            group["lat"].to_numpy(float),
            group["lon"].to_numpy(float),
            candidates["lat"].to_numpy(float),
            candidates["lon"].to_numpy(float),
        )
        nearest = distances.argmin(axis=1)
        group["bus_id"] = candidates.iloc[nearest]["bus_id"].to_numpy()
        outputs.append(group)
    return pd.concat(outputs, ignore_index=True) if outputs else cells


def build_offshore_assignment(
    ds_offshore: xr.Dataset,
    eez_path: Path,
    bus_lookup: pd.DataFrame,
    cluster_map: CountryClusterMap,
    offshore_distance_shape_paths: list[Path] | None = None,
    min_distance_offshore_km: float | None = None,
    max_distance_offshore_km: float | None = None,
) -> pd.DataFrame:
    mask = np.isfinite(np.asarray(ds_offshore["p_nom_max_offwind"].values)) & (
        np.asarray(ds_offshore["p_nom_max_offwind"].values) > 0
    )
    cells = base_cell_table(ds_offshore, mask)
    cells = apply_offshore_distance_filter(
        cells,
        offshore_distance_shape_paths or [],
        min_distance_km=min_distance_offshore_km,
        max_distance_km=max_distance_offshore_km,
    )
    if cells.empty:
        cells["source_country"] = []
        cells["model_country"] = []
        cells["bus_id"] = []
        return cells
    points = gpd.GeoDataFrame(
        cells,
        geometry=gpd.points_from_xy(cells["lon"], cells["lat"]),
        crs="EPSG:4326",
    )
    eez = gpd.read_file(eez_path).to_crs("EPSG:4326")
    country_columns = [
        column
        for column in ("country", "Country", "ISO2", "iso2", "ISO_SOV1", "ISO_TER1", "SOVEREIGN1", "TERRITORY1")
        if column in eez.columns
    ]
    if not country_columns:
        raise ValueError(
            f"Offshore EEZ file {eez_path} must contain a country column "
            "(for example country, ISO2, ISO_SOV1, ISO_TER1, SOVEREIGN1, or TERRITORY1)."
        )
    assigned = assign_points_to_polygons(points, eez, country_columns)
    assigned = pd.DataFrame(assigned.drop(columns="geometry"))
    assigned["source_country"] = assigned.apply(extract_eez_country, axis=1)
    assigned["model_country"] = assigned["source_country"].map(lambda value: map_country_code(value, cluster_map))
    assigned = assign_nearest_buses_by_country(assigned, bus_lookup)
    return assigned


def allocate_current_capacity_to_cells(cells: pd.DataFrame, current_by_bus: pd.DataFrame) -> pd.DataFrame:
    if cells.empty:
        cells["current_capacity_mw"] = []
        return cells
    # Existing installations reserve part of the technical potential before new
    # TYNDP capacity is added. Within a bus region the split follows cell
    # potential, with an equal split only when the raster potential is absent.
    merged = cells.merge(
        current_by_bus.groupby("bus_id", as_index=False).Capacity.sum().rename(columns={"Capacity": "bus_current_capacity_mw"}),
        on="bus_id",
        how="left",
    )
    merged["bus_current_capacity_mw"] = merged["bus_current_capacity_mw"].fillna(0.0)
    merged["weight"] = merged["p_nom_max_mw"].clip(lower=0.0).fillna(0.0)
    group_weight = merged.groupby("bus_id")["weight"].transform("sum")
    cell_count = merged.groupby("bus_id")["weight"].transform("count")
    weighted_share = np.divide(
        merged["weight"],
        group_weight,
        out=np.zeros(len(merged), dtype=float),
        where=group_weight.to_numpy(dtype=float) > 0.0,
    )
    merged["alloc_share"] = np.where(group_weight > 0.0, weighted_share, 1.0 / cell_count)
    merged["current_capacity_mw"] = merged["bus_current_capacity_mw"] * merged["alloc_share"]
    return merged.drop(columns=["alloc_share", "weight", "bus_current_capacity_mw"])


def preserve_brownfield_without_cells(
    cells: pd.DataFrame, current_by_bus: pd.DataFrame, bus_lookup: pd.DataFrame, technology: str,
) -> pd.DataFrame:
    """Keep existing AC installations even when a coarse raster misses their bus.

    The nearest eligible cell in the same model country supplies weather only.
    Its potential and geographic assignment remain unchanged. A separate proxy
    row at the original bus has zero expansion headroom and is stored outside
    the ordinary raster, which can only assign each pixel to one bus.
    """
    cells = cells.copy()
    cells["is_brownfield_proxy"] = False
    cells["brownfield_proxy_distance_km"] = np.nan
    existing = current_by_bus.loc[current_by_bus.technology.eq(technology)].groupby("bus_id").Capacity.sum()
    missing = existing[(existing > 0) & ~existing.index.isin(cells.bus_id)]
    if missing.empty:
        return cells
    buses = bus_lookup.set_index("bus_id")
    proxies = []
    for bus_id, capacity in missing.items():
        if bus_id not in buses.index:
            raise ValueError(f"Existing {technology} capacity {capacity} MW has no eligible AC bus: {bus_id}")
        bus = buses.loc[bus_id]
        candidates = cells.loc[cells.model_country.eq(bus.country)]
        if candidates.empty:
            raise ValueError(
                f"Existing {technology} capacity at {bus_id} has no weather-proxy cell in model country {bus.country}"
            )
        distances = haversine_matrix(
            np.array([float(bus.lat)]), np.array([float(bus.lon)]),
            candidates.lat.to_numpy(float), candidates.lon.to_numpy(float),
        )[0]
        position = int(np.argmin(distances))
        proxy = candidates.iloc[position].copy()
        proxy["bus_id"] = bus_id
        proxy["p_nom_max_mw"] = 0.0
        proxy["availability"] = 0.0
        proxy["resource_class"] = -1
        proxy["is_brownfield_proxy"] = True
        proxy["brownfield_proxy_distance_km"] = float(distances[position])
        proxies.append(proxy)
    return pd.concat([cells, pd.DataFrame(proxies)], ignore_index=True)


def allocate_delta_by_class(group: pd.DataFrame, delta_mw: float) -> tuple[np.ndarray, float]:
    additions = np.zeros(len(group), dtype=float)
    remaining = float(max(delta_mw, 0.0))
    if remaining <= 0.0:
        return additions, 0.0

    headroom = np.maximum(group["p_nom_max_mw"].to_numpy(float) - group["current_capacity_mw"].to_numpy(float), 0.0)
    resource_class = group["resource_class"].to_numpy(float)

    valid_class_mask = np.isfinite(resource_class) & (resource_class >= 0.0)
    class_values = sorted(set(resource_class[valid_class_mask].astype(int)), reverse=True)
    # New capacity fills the best resource classes first. Cells in the same class
    # receive equal increments until their local headroom is exhausted.
    for class_value in class_values:
        class_mask = valid_class_mask & (resource_class.astype(int) == class_value) & (headroom > 0.0)
        if not class_mask.any():
            continue
        while remaining > 1e-9 and class_mask.any():
            share = remaining / class_mask.sum()
            increment = np.minimum(np.full(class_mask.sum(), share), headroom[class_mask])
            if float(increment.sum()) <= 1e-12:
                break
            additions[class_mask] += increment
            headroom[class_mask] -= increment
            remaining -= float(increment.sum())
            class_mask = valid_class_mask & (resource_class.astype(int) == class_value) & (headroom > 0.0)
    return additions, remaining


DeltaAllocator = Callable[[pd.DataFrame, float, str], tuple[np.ndarray, float, str]]


def class_delta_allocator(group: pd.DataFrame, delta_mw: float, country: str) -> tuple[np.ndarray, float, str]:
    additions, unallocated = allocate_delta_by_class(group, delta_mw)
    return additions, unallocated, ""


def allocate_delta_by_bus_weight(
    group: pd.DataFrame, delta_mw: float, bus_weights: Mapping[str, float]
) -> tuple[np.ndarray, float, str]:
    """Split a delta across buses by an external weight and within each bus by cell area."""
    additions = np.zeros(len(group), dtype=float)
    remaining = float(max(delta_mw, 0.0))
    if remaining <= 0.0 or group.empty:
        return additions, 0.0, ""
    bus_ids = group["bus_id"].astype(str).to_numpy()
    present = set(bus_ids)
    weights = {bus: max(float(bus_weights.get(bus, 0.0)), 0.0) for bus in present}
    total = sum(weights.values())
    if total <= 0.0:
        return additions, remaining, "no_bus_weight_in_scope"
    # Buses without raster cells cannot hold capacity, so their weight is
    # spread over the remaining buses of the country and reported.
    without_cells = sum(max(float(value), 0.0) for bus, value in bus_weights.items() if bus not in present)
    note = f"weight_share_without_cells={without_cells / (without_cells + total):.4f}" if without_cells > 0.0 else ""
    area = pd.Series(group["area_km2"].to_numpy(float), index=group.index).clip(lower=0.0).fillna(0.0)
    area_sum = area.groupby(bus_ids).transform("sum").to_numpy(float)
    cell_count = pd.Series(1.0, index=group.index).groupby(bus_ids).transform("sum").to_numpy(float)
    within_bus = np.divide(area.to_numpy(float), area_sum, out=1.0 / cell_count, where=area_sum > 0.0)
    bus_share = np.array([weights[bus] / total for bus in bus_ids], dtype=float)
    return remaining * bus_share * within_bus, 0.0, note


def load_rooftop_bus_weights(settings: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Return load-based bus weights by model country."""
    by_country: dict[str, dict[str, float]] = {}
    path = settings.get("load_shares_csv")
    if path is not None and Path(path).exists():
        shares = pd.read_csv(path, sep=detect_delimiter(Path(path)))
        bus_column = "bus_id" if "bus_id" in shares.columns else "bus"
        shares["load_share"] = pd.to_numeric(shares["load_share"], errors="coerce").fillna(0.0)
        for country, rows in shares.groupby(shares["country"].astype(str).str.strip(), sort=False):
            by_country[country] = rows.groupby(rows[bus_column].astype(str))["load_share"].sum().to_dict()
    return by_country


def rooftop_delta_allocator(by_country: Mapping[str, Mapping[str, float]]) -> DeltaAllocator:
    """Site rooftop PV by load share, as roofs follow population and economic activity."""

    def allocate(group: pd.DataFrame, delta_mw: float, country: str) -> tuple[np.ndarray, float, str]:
        weights = by_country.get(str(country))
        if not weights:
            # Without a load key the delta is unallocated rather than moved onto
            # land potential, which would contradict the rooftop siting rule.
            return np.zeros(len(group), dtype=float), float(max(delta_mw, 0.0)), "no_load_shares_for_scope"
        return allocate_delta_by_bus_weight(group, delta_mw, weights)

    return allocate


def csp_delta_allocator(group: pd.DataFrame, delta_mw: float, country: str) -> tuple[np.ndarray, float, str]:
    """Expand existing CSP sites; without them use the best remaining PV land."""
    remaining = float(max(delta_mw, 0.0))
    if remaining <= 0.0:
        return np.zeros(len(group), dtype=float), 0.0, ""
    existing = group["current_capacity_mw"].to_numpy(float).clip(min=0.0)
    if float(existing.sum()) > 0.0:
        return remaining * existing / float(existing.sum()), 0.0, "existing_csp_sites"
    additions, unallocated = allocate_delta_by_class(group, remaining)
    return additions, unallocated, "best_pv_resource_cells"


def raster_cells(
    base_assignment: pd.DataFrame,
    ds: xr.Dataset,
    *,
    technology: str,
    availability_var: str,
    p_nom_var: str,
    resource_class_var: str,
    settings: dict[str, Any],
) -> pd.DataFrame:
    cells = base_assignment.copy()
    availability = np.asarray(ds[availability_var].values)
    p_nom_max = np.asarray(ds[p_nom_var].values)
    resource_class = np.asarray(ds[resource_class_var].values)

    cells["availability"] = availability[cells["row_ix"], cells["col_ix"]]
    cells["p_nom_max_mw"] = p_nom_max[cells["row_ix"], cells["col_ix"]]
    cells["resource_class"] = resource_class[cells["row_ix"], cells["col_ix"]]
    cells = cells[np.isfinite(cells["availability"]) & np.isfinite(cells["p_nom_max_mw"])].copy()
    cells = cells[cells["availability"] > 0.0].copy()
    cells["technology"] = technology
    cells = apply_cell_threshold_filters(cells, technology, settings)
    return cells.reset_index(drop=True)


def derived_pv_cells(pv_frame: pd.DataFrame, technology: str) -> pd.DataFrame:
    """Reuse the utility PV raster cells for rooftop PV and CSP.

    Rooftop PV is not limited by land potential, so its potential is left
    empty. CSP competes with utility PV for land and only sees the potential
    utility PV leaves unused.
    """
    # Weather-only brownfield proxies supply no land or rooftop expansion sites.
    if "is_brownfield_proxy" in pv_frame:
        pv_frame = pv_frame.loc[~pv_frame.is_brownfield_proxy].copy()
    columns = [
        column
        for column in pv_frame.columns
        if column
        not in {
            "current_capacity_mw",
            "added_capacity_mw",
            "scenario_capacity_mw",
            "relative_installed",
            "current_exceeds_p_nom_max",
            "country_target_capacity_mw",
        }
    ]
    cells = pv_frame[columns].copy()
    cells["technology"] = technology
    if technology == "pv_rooftop":
        cells["p_nom_max_mw"] = np.nan
    else:
        cells["p_nom_max_mw"] = np.maximum(
            pv_frame["p_nom_max_mw"].to_numpy(float) - pv_frame["scenario_capacity_mw"].to_numpy(float),
            0.0,
        )
    return cells.reset_index(drop=True)


def build_technology_frame(
    cells: pd.DataFrame,
    *,
    technology: str,
    current_by_bus: pd.DataFrame,
    target_by_country: pd.DataFrame,
    delta_allocator: DeltaAllocator = class_delta_allocator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    current_rows = current_by_bus[current_by_bus["technology"] == technology]
    cells = allocate_current_capacity_to_cells(cells.copy(), current_rows)

    additions = np.zeros(len(cells), dtype=float)
    summary_rows: list[dict[str, Any]] = []
    targets = target_by_country.rename(columns={"target_capacity_mw": "country_target_capacity_mw"})
    cells = cells.merge(targets[["model_country", "country_target_capacity_mw"]], on="model_country", how="left")
    cells["country_target_capacity_mw"] = cells["country_target_capacity_mw"].fillna(0.0)
    for country, group in cells.groupby("model_country", sort=False):
        country_current = float(group["current_capacity_mw"].sum())
        target_capacity = float(group["country_target_capacity_mw"].iloc[0])
        positive_delta = max(target_capacity - country_current, 0.0)
        proxy_mask = group.get("is_brownfield_proxy", pd.Series(False, index=group.index)).to_numpy(bool)
        group_additions = np.zeros(len(group), dtype=float)
        if (~proxy_mask).any():
            eligible_additions, unallocated, note = delta_allocator(group.loc[~proxy_mask], positive_delta, str(country))
            group_additions[~proxy_mask] = eligible_additions
        else:
            unallocated, note = positive_delta, "existing capacity only; no expansion cells"
        additions[group.index.to_numpy()] = group_additions
        headroom = float(np.maximum(group["p_nom_max_mw"] - group["current_capacity_mw"], 0.0).sum())
        summary_rows.append(
            {
                "technology": technology,
                "country_model": country,
                "current_capacity_mw": country_current,
                "target_capacity_mw": target_capacity,
                "positive_delta_mw": positive_delta,
                "added_capacity_mw": float(group_additions.sum()),
                "unallocated_delta_mw": float(unallocated),
                "available_headroom_mw": headroom,
                "allocation_note": note,
            }
        )

    cells["added_capacity_mw"] = additions
    cells["scenario_capacity_mw"] = cells["current_capacity_mw"] + cells["added_capacity_mw"]
    cells["relative_installed"] = np.where(
        cells["p_nom_max_mw"] > 0.0,
        cells["current_capacity_mw"] / cells["p_nom_max_mw"],
        np.nan,
    )
    cells["current_exceeds_p_nom_max"] = cells["current_capacity_mw"] > cells["p_nom_max_mw"]
    return cells, pd.DataFrame(summary_rows)


def fill_array(
    shape: tuple[int, int], frame: pd.DataFrame, value_column: str, *, dtype=float, fill_value=np.nan
) -> np.ndarray:
    """Scatter cell values, retaining the integer sentinel for unmatched cells."""
    array = np.full(shape, fill_value, dtype=dtype)
    if frame.empty:
        return array
    if np.issubdtype(np.dtype(dtype), np.integer):
        # A left join can leave an offshore cell without a bus index. Casting
        # NaN to int produces int64.min instead of the declared -1 sentinel.
        frame = frame.loc[frame[value_column].notna()]
    array[frame["row_ix"].to_numpy(int), frame["col_ix"].to_numpy(int)] = frame[value_column].to_numpy(dtype)
    return array


def output_paths(output_dir: Path) -> dict[str, Path]:
    ensure_dir(output_dir)
    return {
        "cells_nc": output_dir / "res_capacity_cells.nc",
        "bus_lookup_csv": output_dir / "res_bus_lookup.csv",
        "bus_capacity_csv": output_dir / "res_capacity_bus.csv",
        "country_summary_csv": output_dir / "res_capacity_country_summary.csv",
        "manifest_json": output_dir / "res_capacity_preprocessing_manifest.json",
    }


def write_dataset_atomic(dataset: xr.Dataset, path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    dataset.to_netcdf(tmp_path)
    tmp_path.replace(path)


def build_output_dataset(
    ds_onshore: xr.Dataset,
    bus_lookup: pd.DataFrame,
    onshore_assignment: pd.DataFrame,
    offshore_assignment: pd.DataFrame,
    tech_frames: dict[str, pd.DataFrame],
) -> xr.Dataset:
    shape = np.asarray(ds_onshore["area_km2"].values).shape
    onshore_idx = onshore_assignment.merge(bus_lookup[["bus_id", "bus_index"]], on="bus_id", how="left")
    offshore_idx = offshore_assignment.merge(bus_lookup[["bus_id", "bus_index"]], on="bus_id", how="left")

    ds = xr.Dataset(
        coords={
            "y": ds_onshore["y"],
            "x": ds_onshore["x"],
            "lat": ds_onshore["lat"],
            "lon": ds_onshore["lon"],
        }
    )
    ds.attrs["capacity_schema_version"] = 2
    ds["area_km2"] = ds_onshore["area_km2"]
    ds["onshore_bus_index"] = (("y", "x"), fill_array(shape, onshore_idx, "bus_index", dtype=int, fill_value=-1))
    ds["offshore_bus_index"] = (("y", "x"), fill_array(shape, offshore_idx, "bus_index", dtype=int, fill_value=-1))

    for technology, frame in tech_frames.items():
        if "is_brownfield_proxy" in frame:
            proxies = frame.loc[frame.is_brownfield_proxy].copy()
            frame = frame.loc[~frame.is_brownfield_proxy]
            if not proxies.empty:
                proxies["bus_index"] = proxies.bus_id.map(bus_lookup.set_index("bus_id").bus_index)
                dimension = f"{technology}_brownfield_proxy"
                for column in ("row_ix", "col_ix", "bus_index", "current_capacity_mw", "added_capacity_mw",
                               "scenario_capacity_mw", "p_nom_max_mw", "brownfield_proxy_distance_km"):
                    values = proxies[column].to_numpy(int if column in {"row_ix", "col_ix", "bus_index"} else float)
                    ds[f"{technology}_brownfield_proxy_{column}"] = ((dimension,), values)
                ds.attrs["brownfield_proxy_policy"] = "Existing capacity at original AC bus; nearest same-model-country weather cell; zero new potential"
        ds[f"{technology}_availability"] = (("y", "x"), fill_array(shape, frame, "availability"))
        ds[f"{technology}_p_nom_max_mw"] = (("y", "x"), fill_array(shape, frame, "p_nom_max_mw"))
        ds[f"{technology}_resource_class"] = (("y", "x"), fill_array(shape, frame, "resource_class"))
        ds[f"{technology}_current_capacity_mw"] = (("y", "x"), fill_array(shape, frame, "current_capacity_mw"))
        ds[f"{technology}_added_capacity_mw"] = (("y", "x"), fill_array(shape, frame, "added_capacity_mw"))
        ds[f"{technology}_scenario_capacity_mw"] = (("y", "x"), fill_array(shape, frame, "scenario_capacity_mw"))
        ds[f"{technology}_relative_installed"] = (("y", "x"), fill_array(shape, frame, "relative_installed"))
        if "offshore_distance_km" in frame.columns:
            ds[f"{technology}_offshore_distance_km"] = (
                ("y", "x"),
                fill_array(shape, frame, "offshore_distance_km"),
            )
        ds[f"{technology}_current_exceeds_p_nom_max"] = (
            ("y", "x"),
            fill_array(shape, frame, "current_exceeds_p_nom_max", dtype=bool, fill_value=False),
        )
    return ds


def bus_capacity_summary(tech_frames: dict[str, pd.DataFrame], bus_lookup: pd.DataFrame) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for technology, frame in tech_frames.items():
        if frame.empty:
            continue
        summary = (
            frame.groupby(["bus_id", "model_country"], as_index=False)[
                ["current_capacity_mw", "added_capacity_mw", "scenario_capacity_mw"]
            ]
            .sum()
            .rename(columns={"model_country": "country"})
        )
        summary["technology"] = technology
        frames.append(summary)
    if not frames:
        return pd.DataFrame(
            columns=[
                "bus_id",
                "country",
                "technology",
                "current_capacity_mw",
                "added_capacity_mw",
                "scenario_capacity_mw",
            ]
        )
    out = pd.concat(frames, ignore_index=True)
    out = out[out["bus_id"].astype(str).str.strip().astype(bool)].copy()
    return out.merge(bus_lookup[["bus_id", "country_label"]], on="bus_id", how="left")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = resolve_settings(parse_args())
    out_paths = output_paths(settings["output_dir"])

    LOG.info("loading network inputs")
    buses = load_reduced_buses(settings["buses_csv"])
    plants = load_plants(settings["plants_csv"])
    cluster_map = read_cluster_map(settings)
    settings["excluded_source_countries"] = sorted(read_excluded_countries(settings.get("excluded_countries_csv")))
    # DC terminal buses (e.g. the SACOI converters) carry no generation: cells,
    # Voronoi seeds and offshore nearest-bus candidates are AC buses only.
    excluded_dc_buses = sorted(buses.loc[dc_bus_mask(buses), "bus_id"].astype(str))
    candidate_buses = ac_buses(buses)
    if excluded_dc_buses:
        LOG.info("RES cells go to AC buses only; excluded DC buses: %s", excluded_dc_buses)
    bus_lookup = build_bus_lookup(candidate_buses)

    settings["onshore_voronoi_geojson"] = resolve_onshore_voronoi(settings, candidate_buses)

    LOG.info("loading global availability datasets")
    ds_onshore = xr.open_dataset(settings["availability_onshore_nc"])
    ds_offshore = xr.open_dataset(settings["availability_offshore_nc"])

    LOG.info("building cell-to-bus assignments")
    onshore_assignment = build_onshore_assignment(
        ds_onshore, settings["onshore_voronoi_geojson"], allowed_bus_ids=set(bus_lookup["bus_id"])
    )
    offshore_assignment = build_offshore_assignment(
        ds_offshore,
        settings["offshore_eez_geojson"],
        bus_lookup,
        cluster_map,
        settings["onshore_mask_geojsons"],
        settings.get("min_distance_offshore_km"),
        settings.get("max_distance_offshore_km"),
    )

    current_by_bus = aggregate_current_capacity_by_bus(plants)
    on_dc = current_by_bus["bus_id"].isin(excluded_dc_buses) & current_by_bus["Capacity"].gt(0.0)
    stranded = current_by_bus[on_dc]
    if not stranded.empty:
        raise ValueError(
            "Existing RES plants are assigned to DC buses and would lose their capacity: "
            f"{stranded.to_dict('records')}. Fix the plant-to-bus mapping of the reduced grid."
        )

    LOG.info("loading TYNDP target capacities")
    target_capacity_csv = settings.get("target_capacity_csv")
    targets: dict[str, pd.DataFrame] = {}
    for technology in RES_TECHNOLOGIES:
        power_csv = settings[POWER_CSV_SETTING[technology]]
        if target_capacity_csv is not None and Path(target_capacity_csv).exists():
            targets[technology] = load_target_capacity(
                Path(target_capacity_csv), settings, cluster_map, technology=technology
            )
        else:
            targets[technology] = load_target_capacity(power_csv, settings, cluster_map, technology=technology)

    LOG.info("allocating current and target capacity to raster cells")
    raster_specs = {
        "pv": (onshore_assignment, ds_onshore),
        "onwind": (onshore_assignment, ds_onshore),
        "offwind": (offshore_assignment, ds_offshore),
    }
    rooftop_weights = load_rooftop_bus_weights(settings)
    tech_frames: dict[str, pd.DataFrame] = {}
    summaries: list[pd.DataFrame] = []
    for technology in RES_TECHNOLOGIES:
        delta_allocator: DeltaAllocator = class_delta_allocator
        if technology in raster_specs:
            assignment, dataset = raster_specs[technology]
            cells = raster_cells(
                assignment,
                dataset,
                technology=technology,
                availability_var=f"availability_{technology}",
                p_nom_var=f"p_nom_max_{technology}",
                resource_class_var=f"resource_class_{technology}",
                settings=settings,
            )
        else:
            # Rooftop PV and CSP sit on the utility PV cells, so utility PV is
            # always allocated first.
            cells = derived_pv_cells(tech_frames["pv"], technology)
            delta_allocator = (
                rooftop_delta_allocator(rooftop_weights) if technology == "pv_rooftop" else csp_delta_allocator
            )
        cells = preserve_brownfield_without_cells(cells, current_by_bus, bus_lookup, technology)
        tech_frames[technology], summary = build_technology_frame(
            cells,
            technology=technology,
            current_by_bus=current_by_bus,
            target_by_country=targets[technology],
            delta_allocator=delta_allocator,
        )
        expected = current_by_bus.loc[current_by_bus.technology.eq(technology)].groupby("bus_id").Capacity.sum()
        observed = tech_frames[technology].groupby("bus_id").current_capacity_mw.sum().reindex(expected.index, fill_value=0)
        difference = (expected - observed).abs()
        if (difference > 0.01).any():
            raise ValueError(f"Existing {technology} capacity was not preserved at its AC bus: {difference[difference > 0.01].to_dict()}")
        summaries.append(summary)

    LOG.info("writing outputs")
    dataset = build_output_dataset(ds_onshore, bus_lookup, onshore_assignment, offshore_assignment, tech_frames)
    write_dataset_atomic(dataset, out_paths["cells_nc"])
    bus_lookup.to_csv(out_paths["bus_lookup_csv"], index=False)
    bus_capacity_summary(tech_frames, bus_lookup).to_csv(out_paths["bus_capacity_csv"], index=False)

    country_summary = pd.concat(summaries, ignore_index=True)
    country_summary["country_label"] = country_summary["country_model"].map(
        lambda value: label_for_country(value, cluster_map)
    )
    country_summary.to_csv(out_paths["country_summary_csv"], index=False)

    target_capacity_mw = float(country_summary["target_capacity_mw"].sum())
    positive_delta_mw = float(country_summary["positive_delta_mw"].sum())
    added_capacity_mw = float(country_summary["added_capacity_mw"].sum())
    unallocated_delta_mw = float(country_summary["unallocated_delta_mw"].sum())

    manifest = {
        "scenario_name": settings["scenario_name"],
        "project_root": str(settings["project_root"]),
        "network_dir": str(settings["network_dir"]),
        "simulation_dir": str(settings["simulation_dir"]) if settings.get("simulation_dir") is not None else None,
        "target_year": settings["target_year"],
        "start_year": settings["start_year"],
        "end_year": settings["end_year"],
        "atlite_case_dir": str(settings["atlite_case_dir"]) if settings.get("atlite_case_dir") is not None else None,
        "availability_onshore_nc": str(settings["availability_onshore_nc"]),
        "availability_offshore_nc": str(settings["availability_offshore_nc"]),
        "target_capacity_csv": str(settings["target_capacity_csv"]) if settings.get("target_capacity_csv") else None,
        "load_shares_csv": str(settings["load_shares_csv"]) if settings.get("load_shares_csv") else None,
        "technologies": list(RES_TECHNOLOGIES),
        "excluded_countries_csv": str(settings["excluded_countries_csv"])
        if settings.get("excluded_countries_csv")
        else None,
        "excluded_source_countries": settings.get("excluded_source_countries", []),
        "pv_power_csv": str(settings["pv_power_csv"]),
        "onwind_power_csv": str(settings["onwind_power_csv"]),
        "offwind_power_csv": str(settings["offwind_power_csv"]),
        "weather_root": str(settings["weather_root"]) if settings.get("weather_root") is not None else None,
        "min_p_max_pu": settings.get("min_p_max_pu"),
        "min_p_nom_max": settings.get("min_p_nom_max"),
        "min_distance_offshore_km": settings.get("min_distance_offshore_km"),
        "max_distance_offshore_km": settings.get("max_distance_offshore_km"),
        "onshore_voronoi_geojson": str(settings["onshore_voronoi_geojson"]),
        "candidate_buses": "AC only",
        "capacity_schema_version": 2,
        "brownfield_weather_proxies": [
            {"technology": technology, **record}
            for technology, frame in tech_frames.items()
            for record in frame.loc[frame.is_brownfield_proxy, [
                "bus_id", "model_country", "row_ix", "col_ix", "current_capacity_mw", "added_capacity_mw",
                "p_nom_max_mw", "brownfield_proxy_distance_km",
            ]].to_dict("records")
        ],
        "excluded_dc_buses": excluded_dc_buses,
        "offshore_eez_geojson": str(settings["offshore_eez_geojson"]),
        "output_dir": str(settings["output_dir"]),
        "target_capacity_mw": target_capacity_mw,
        "positive_delta_mw": positive_delta_mw,
        "added_capacity_mw": added_capacity_mw,
        "unallocated_delta_mw": unallocated_delta_mw,
        "positive_delta_coverage_pct": (
            100.0 * added_capacity_mw / positive_delta_mw if positive_delta_mw > 0.0 else 100.0
        ),
        "outputs": {key: str(value) for key, value in out_paths.items()},
    }
    write_json(out_paths["manifest_json"], manifest)
    LOG.info("done")


if __name__ == "__main__":
    main()
