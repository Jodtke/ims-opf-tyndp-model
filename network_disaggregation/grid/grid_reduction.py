# -*- coding: utf-8 -*-
"""Build reduced European AC network representations for scenario regionalisation.

The reduction starts from a PyPSA-style grid, optionally adds selected
TYNDP expansion projects, and maps the full bus set to a smaller set of
AC clusters. The reduced grid is not meant to be a purely geographic
aggregation: cluster budgets are distributed by country or country aggregate,
weighted by target-year generation and load, and the actual clustering can use
electrical similarities based on inverse reactance or DC-effective distance.

DC buses and converter terminals are treated as boundary objects. They are not
clustered as independent AC nodes; instead, their AC terminal assignment follows
the reduced AC cluster map, after which HVDC links are either rerouted between
clusters or removed if both terminals collapse into the same reduced AC node.
The outputs are the reduced buses, equivalent AC corridors, HVDC links or
AC-link substitutes, and diagnostics used by the downstream disaggregation
modules.
"""

# Method and data references
# - xiong2025: Xiong et al. (2025), OSM-based European high-voltage grid; raw grid and
#   bundle convention of the line parameters.
# - xiong2026: Xiong et al. (2026), prebuilt PyPSA-Eur network on Zenodo; data set of
#   the raw grid.
# - horsch2018a: Hoersch et al. (2018), PyPSA-Eur; 380-kV simplification and HVDC links
#   as in PyPSA-Eur.
# - entso-eundentsog2020: ENTSO-E and ENTSOG (2020), TYNDP 2020; expansion projects
#   added up to the target year.
# - entso-e2025: ENTSO-E and ENTSOG (2025), TYNDP 2024 National Trends; country weights
#   of the cluster budget.
# - frysztacki2022a: Frysztacki et al. (2022), comparison of spatial clustering methods;
#   motivates Ward on RES features (res_ward) as default.
# - entso-etransparencyplatform2026a: ENTSO-E Transparency Platform (2026), Actual Total
#   Load [6.1.A]; country mean load read here.
# - jahnke2026b: Jahnke (2026), regionalisation of the European grid inputs.
# Related work (not implemented here):
# - biener2020: Biener and Garcia Rosas (2020), grid reduction for energy system
#   analysis.
# - gebrekiros2015: Gebrekiros et al. (2015), PTDF-based aggregation schemes.

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Iterable, Sequence

import networkx as nx
import numpy as np
import pandas as pd
import pycountry
import sklearn.cluster._kmeans as sklearn_kmeans
import sklearn.utils.parallel as sklearn_parallel
import yaml
from cmcrameri import cm as cmc
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Point, box
from shapely.ops import nearest_points
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.neighbors import BallTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from grid import diagnose_tyndp2020_integration as tyndp2020  # noqa: E402
from grid.clustering_methods import (
    cnm_admittance_labels,
    connected_spectral_partition,
    electrical_feature_gram,
    feature_affinity,
    hybrid_gram,
    ward_labels,
)
from grid.corsica import (
    CORSICA_AC,
    add_corsica,
    enforce_corsica_plant_assignment,
    island_regions,
    mark_fixed_islands,
)

# The project matcher and grid builder must interpret the same raw CSV values.
from grid.diagnose_tyndp2020_integration import _to_numeric_loose, read_net_csv  # noqa: E402
from grid.pipeline_config import (
    DEFAULT_METHOD,
    METHODS,
    NON_SPECTRAL_METHODS,
    RES_METHODS,
    VARIANT_BUDGETS,
    build_grid_config,
    canonical_network_case_name,
    deep_merge,
    ensure_list,
    load_yaml_like,
    resolve_path,
)
from grid.radial_preprocessing import contract_radial
from grid.res_clustering_features import build_res_grams
from grid.synchronous_areas import resolve_danish_ac_areas
from tyndp_common.constants import MODEL_TARGET_YEARS, TYNDP_SCENARIO, WEATHER_YEARS, scenario_mask
from tyndp_common.countries import normalize_source_country
from tyndp_common.fileio import detect_delimiter
from tyndp_common.settings import EXTERNAL_DATA_ROOT, MAINTENANCE_RESULTS_ROOT, PROJECT_ROOT
from tyndp_common.sources import prepare_corsica_target_year, unspecified_corsica_scenario

REDUCTION_MODEL_VERSION = "xiong_bundle_metre_tyndp_country_weights_danish_ac_hvdc_hub_v5"
AGGREGATION_MODES = ("line_equivalent", "location_based")
# Mean load density increases linearly from 0 to the common upper bound.
LOAD_HEATMAP_CMAP = cmc.batlow_r

TYNDP_CAPACITY_SOURCES = {
    "thermal": ("thermal/tyndp2024/thermal_parameters_{year}_tyndp2024.csv", "year", "net_capacity_MW", 1.0),
    "solar": ("res/tyndp2024/solar_power_{year}_tyndp2024.csv", "year", "capacity", None),
    "wind": ("res/tyndp2024/wind_power_{year}_tyndp2024.csv", "year", "installed_capacity_GW", 1000.0),
    "hydro": ("hydro/tyndp2024/hydro_power_capacity_{year}_tyndp2024.csv", "reference_year", "power_mw", 1.0),
    "other_res": ("others/tyndp2024/other_res_capacity_{year}_tyndp2024.csv", "year", "installed_capacity_MW", 1.0),
    "other_nonres": (
        "others/tyndp2024/other_nonres_capacity_{year}_tyndp2024.csv",
        "year",
        "installed_capacity_MW",
        1.0,
    ),
}


def tyndp_weight_source_paths(settings: dict[str, Any]) -> list[Path]:
    year = int(settings["target_year"])
    raw = Path(settings["tyndp_data_root"]) / "raw"
    capacities = [raw / spec[0].format(year=year) for spec in TYNDP_CAPACITY_SOURCES.values()]
    loads = sorted((raw / "load/tyndp2024" / str(year)).glob(f"tyndp2024_load_*_{year}*.csv"))
    if not loads:
        raise FileNotFoundError(f"No TYNDP load profiles for {year} below {raw}")
    return capacities + loads


def read_tyndp_country_generation(data_root: Path, year: int) -> pd.DataFrame:
    """National generation MW, including hydro turbines but not pumps/BESS/DSR."""
    from timeseries.export_tyndp2024_timeseries import SOLAR_TECHS

    parts = {}
    for technology, (relative, year_column, value_column, factor) in TYNDP_CAPACITY_SOURCES.items():
        path = data_root / "raw" / relative.format(year=year)
        frame = prepare_corsica_target_year(pd.read_csv(path, sep=";"), year, year_column, path)
        frame = frame.loc[
            pd.to_numeric(frame[year_column], errors="coerce").eq(year)
            & (scenario_mask(frame["scenario"], TYNDP_SCENARIO) | unspecified_corsica_scenario(frame))
        ].copy()
        if frame.empty:
            raise ValueError(f"No National Trends capacity rows for {year}: {path}")
        if technology == "solar":
            frame = frame.loc[frame["solar_type"].isin(SOLAR_TECHS)].copy()
            factor = frame["unit"].str.upper().map({"GW": 1000.0, "MW": 1.0})
        elif technology == "hydro":
            frame = frame.loc[frame["power_type"].str.casefold().eq("turbine")].copy()
        # Empty technology cells are unpopulated source categories, as in the
        # downstream capacity loaders. Malformed or negative numbers still fail.
        populated = frame[value_column].notna()
        frame = frame.loc[populated].copy()
        if isinstance(factor, pd.Series):
            factor = factor.loc[populated]
        values = pd.to_numeric(frame[value_column], errors="coerce") * factor
        if not np.isfinite(values).all() or values.lt(0).any():
            raise ValueError(f"Invalid capacity values/units in {path}")
        # net_capacity_MW is a group total, never multiply it by number_of_units.
        zone_column = "market_node" if "market_node" in frame else "zone"
        countries = pd.Series(
            [normalize_source_country(country, zone) for country, zone in zip(frame["country"], frame[zone_column])],
            index=frame.index,
        ).replace({"NI": "GB"})
        # Raw-grid country budgets use GB including Northern Ireland. Its
        # separate synchronous area is retained by the within-country groups.
        if countries.isin(["", "NAN"]).any():
            raise ValueError(f"Missing country for populated generation capacity in {path}")
        parts[f"generation_{technology}_mw"] = values.groupby(countries).sum()
    result = pd.DataFrame(parts).fillna(0.0)
    result["country_generation_mw"] = result.sum(axis=1)
    result.index.name = "country"
    return result


def prepare_tyndp_country_weights(settings: dict[str, Any]) -> pd.DataFrame:
    """Prepare year-specific national budgets before any spatial disaggregation."""
    from load.tyndp2024_load_profiles import hourly_load_profile

    year = int(settings["target_year"])
    years = settings["country_weight_weather_years"]
    sources = tyndp_weight_source_paths(settings)
    signature = {
        "schema": 2,
        "target_year": year,
        "scenario": TYNDP_SCENARIO,
        "weather_years": years,
        "sources": [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in sources],
        "corsica_policy_sha256": hashlib.sha256(
            (REPO_ROOT / "pipeline_configs/corsica_assumptions.json").read_bytes()
        ).hexdigest(),
    }
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    cache = Path(settings["project_root"]) / "grid/cache/country_weights" / f"country_weights_{year}_tyndp2024.csv"
    manifest = cache.with_suffix(".json")
    if cache.is_file() and manifest.is_file():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if (
            previous.get("input_signature") == digest
            and previous.get("csv_sha256") == hashlib.sha256(cache.read_bytes()).hexdigest()
        ):
            return pd.read_csv(cache, sep=";").set_index("country")
    generation = read_tyndp_country_generation(Path(settings["tyndp_data_root"]), year)
    load_parts, zones, corrections, excluded_sources = defaultdict(float), set(), [], []
    for path in sources[len(TYNDP_CAPACITY_SOURCES) :]:
        source = hourly_load_profile(
            path, target_year=year, weather_years=years, scenario="National Trends", recover_export_metadata=True
        )
        if source is None:
            excluded_sources.append(str(path))
            continue
        country, zone, profile, correction = source
        if zone in zones:
            raise ValueError(f"Duplicate load source for market node {zone}: {path}")
        zones.add(zone)
        load_parts[country] += float(np.mean(profile))
        if correction is not None:
            corrections.append({"market_node": zone, **correction})
    if not load_parts:
        raise ValueError(f"No matching National Trends load profiles for {year}")
    result = generation.join(pd.Series(load_parts, name="country_load_mean_mw"), how="outer")
    result["target_year"] = year
    result["scenario"] = TYNDP_SCENARIO
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(f".{os.getpid()}.tmp")
    result.sort_index().to_csv(temporary, sep=";", index_label="country")
    os.replace(temporary, cache)
    audit = {
        **signature,
        "input_signature": digest,
        "csv_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
        "load_aggregation": "mean of 8760 hourly values; equal weight per selected weather year; sum market nodes by country",
        "missing_weather_year_policy": "hour-of-year mean over available complete years",
        "load_corrections": corrections,
        "excluded_load_sources_wrong_year_or_scenario": excluded_sources,
        "missing_source_metadata_policy": "missing year from canonical export filename; missing scenario from configured NationalTrends; explicit values never overwritten",
        "generation_scope": "thermal + solar + wind + hydro turbines + other RES + other non-RES; excludes pumps, BESS, DSR, electrolysis",
        "country_convention": "GB includes UKNI, as in raw-grid country budgets; synchronous groups stay separate",
    }
    temporary = manifest.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    os.replace(temporary, manifest)
    return result


class _NoThreadpoolController:
    def info(self) -> list[object]:
        return []

    def limit(self, *args: object, **kwargs: object) -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()


def _disable_sklearn_threadpool_probe() -> None:
    """Avoid threadpoolctl crashes during scikit-learn threadpool diagnostics."""

    def _noop_check(self: object, X: object, n_samples: object) -> None:
        return None

    for cls in (KMeans, MiniBatchKMeans):
        if hasattr(cls, "_check_mkl_vcomp"):
            cls._check_mkl_vcomp = _noop_check

    def _controller_factory() -> _NoThreadpoolController:
        return _NoThreadpoolController()

    sklearn_kmeans._get_threadpool_controller = _controller_factory
    sklearn_parallel._get_threadpool_controller = _controller_factory


_disable_sklearn_threadpool_probe()
# Unordered fuel and grid types use the original categorical batlowS order.
FUEL_TYPES = (
    "Hydro", "Hard Coal", "Natural Gas", "Lignite", "Oil", "Wind",
    "Solid Biomass", "Waste", "Solar", "Geothermal", "Battery", "Heat Storage",
    "Nuclear", "Other", "Biogas", "Mechanical Storage", "Hydrogen Storage",
)
FUEL_COLORS = {fuel: cmc.batlowS.colors[i] for i, fuel in enumerate(FUEL_TYPES)}
AC_COLOR, HVDC_COLOR, CONVERTER_COLOR, TRANSFORMER_COLOR = cmc.batlowS.colors[:4]


def voltage_color(kv):
    """Colour AC voltage by its position on a fixed linear 110–750 kV scale."""
    return cmc.batlow(np.clip((kv - 110) / (750 - 110), 0, 1))


EARTH_R_KM = 6371.0088

DEFAULT_PROJECT_ROOT = PROJECT_ROOT
DEFAULT_COUNTRIES_URL = EXTERNAL_DATA_ROOT / "Natural Earth" / "110m_cultural" / "ne_110m_admin_0_countries.shp"
DEFAULT_ENTSOE_LOAD_DIR = EXTERNAL_DATA_ROOT / "ENTSOE" / "ftp_server" / "load" / "ActualTotalLoad_6.1.A"
# Header delimiters of the grid inputs: ties prefer tabs, files without one are comma-separated.
GRID_DELIMITERS = ("\t", ";", ",")
COUNTRIES_URL = str(DEFAULT_COUNTRIES_URL)
GRID_SOURCE_BASE = "base"
GRID_SOURCE_TYNDP_NEW = "tyndp2020_new"
GRID_SOURCE_TYNDP_UPGRADE = "tyndp2020_upgrade"
DEFAULT_BBOX = (-12.0, 35.0, 35.0, 72.0)
DEFAULT_CESA_COUNTRY_CLUSTER_CODES = ["A3", "A4"]
ENTSOE_LOAD_EXCLUDED_MAP_CODES = (
    "DE_50HZT",
    "DE_AMPRION",
    "DE_LU",
    "DE_TENNET_GER",
    "DE_TRANSNETBW",
    "DK1",
    "DK2",
    "SE1",
    "SE2",
    "SE3",
    "SE4",
    "NO1",
    "NO2",
    "NO3",
    "NO4",
    "NO5",
    "IT-CALABRIA",
    "IT-CNORTH",
    "IT-CSOUTH",
    "IT-NORTH",
    "IT-SARDINIA",
    "IT-SICILY",
    "IT-SOUTH",
)


# ============================================================
# I/O
# ============================================================
def read_plants_csv(path: Path) -> pd.DataFrame:
    out = pd.read_csv(path, sep=detect_delimiter(path, ",", candidates=GRID_DELIMITERS), engine="python")
    unnamed_cols = [col for col in out.columns if str(col).startswith("Unnamed:")]
    if "id" not in out.columns and unnamed_cols:
        out = out.rename(columns={unnamed_cols[0]: "id"})
    return out


def _find_existing_column(columns: Sequence[str], candidates: Sequence[str], *, context: str) -> str:
    by_lower = {str(c).strip().lower(): str(c) for c in columns}
    for cand in candidates:
        match = by_lower.get(str(cand).strip().lower())
        if match is not None:
            return match
    raise KeyError(f"Could not find {context} column. Available columns: {list(columns)}")


def _sum_min_count_one(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.sum(min_count=1)


def _aggregate_reduced_plants(
    plants: pd.DataFrame,
    *,
    storage_capacity_col: str | None,
) -> pd.DataFrame:
    plant_aggs: dict[str, tuple[str, str | Callable[[pd.Series], float]]] = {
        "Capacity": ("Capacity", "sum"),
        "n_plants": ("id", "count"),
    }
    if storage_capacity_col is not None:
        plant_aggs["StorageCapacity_MWh"] = (
            storage_capacity_col,
            _sum_min_count_one,
        )

    # Missing technology metadata is common in distributed generation data.
    # It must not make installed capacity disappear during aggregation.
    return (
        plants.groupby(
            ["bus_red", "country", "country_label", "original_country", "Fueltype", "Technology", "Set"],
            as_index=False,
            dropna=False,
        )
        .agg(**plant_aggs)
        .rename(columns={"bus_red": "bus_id"})
    )


def _resolution_code_to_hours(code: Any) -> float:
    match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?", str(code).strip().upper())
    if match is None:
        return np.nan

    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    total_hours = hours + minutes / 60.0
    return total_hours if total_hours > 0 else np.nan


def read_entsoe_load_rows(
    load_dir: str | Path,
    *,
    year: int = 2025,
    excluded_map_codes: Sequence[str] | None = None,
    target_countries: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Read ENTSOE monthly ActualTotalLoad files of one year as one row per map code
    and UTC timestamp (``country_code``, ``timestamp``, ``load_mw``,
    ``resolution_hours``). Several rows of one code and timestamp (e.g. BZN/CTY
    duplicates) are averaged.

    Months exist in two export formats (``..._6.1.A.csv`` and the republished
    ``..._6.1.A_r3.csv``, from mid-2025 only the latter). Both are read; a
    timestamp present in both counts once, from the r3 file. Reading only the
    first format limited the 2025 means to January-June.
    """
    load_dir = Path(load_dir)
    if not load_dir.exists():
        raise FileNotFoundError(f"ENTSOE load directory does not exist: {load_dir}")

    excluded = {
        str(code).strip().upper()
        for code in (excluded_map_codes if excluded_map_codes is not None else ENTSOE_LOAD_EXCLUDED_MAP_CODES)
    }

    target_idx: pd.Index | None = None
    if target_countries is not None:
        target_idx = pd.Index(
            pd.Series(list(target_countries), dtype="object").dropna().astype(str).str.upper().unique()
        )

    files = sorted(load_dir.glob(f"{year}_*_ActualTotalLoad_6.1.A*.csv"))
    if not files:
        files = sorted(load_dir.glob(f"{year}_*.csv"))
    if not files:
        raise FileNotFoundError(f"No ENTSOE load files found for {year} in {load_dir}")

    parts: list[pd.DataFrame] = []

    for path in files:
        sep = detect_delimiter(path, ",", candidates=GRID_DELIMITERS)
        header = pd.read_csv(path, sep=sep, nrows=0, encoding="utf-8-sig", engine="python")

        dt_col = _find_existing_column(header.columns, ["DateTime(UTC)", "DateTime"], context="datetime")
        map_col = _find_existing_column(header.columns, ["AreaMapCode", "MapCode"], context="area map code")
        load_col = _find_existing_column(header.columns, ["TotalLoad[MW]", "TotalLoadValue"], context="load")
        res_col = _find_existing_column(header.columns, ["ResolutionCode"], context="resolution")

        df = pd.read_csv(
            path,
            sep=sep,
            usecols=[dt_col, map_col, load_col, res_col],
            encoding="utf-8-sig",
            engine="python",
        ).rename(
            columns={
                dt_col: "timestamp",
                map_col: "country_code",
                load_col: "load_mw",
                res_col: "resolution_code",
            }
        )

        df["country_code"] = df["country_code"].astype(str).str.strip().str.upper()
        df = df.loc[~df["country_code"].isin(excluded)].copy()

        if target_idx is not None:
            df = df.loc[df["country_code"].isin(target_idx)].copy()

        if df.empty:
            continue

        ts_raw = df["timestamp"].astype(str).str.strip()
        iso_mask = ts_raw.str.match(r"^\d{4}-\d{2}-\d{2}")
        ts = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")

        if iso_mask.any():
            ts.loc[iso_mask] = pd.to_datetime(
                ts_raw.loc[iso_mask],
                errors="coerce",
                utc=True,
            )
        if (~iso_mask).any():
            ts.loc[~iso_mask] = pd.to_datetime(
                ts_raw.loc[~iso_mask],
                errors="coerce",
                utc=True,
                dayfirst=True,
            )

        df = df.loc[ts.dt.year.eq(year)].copy()
        if df.empty:
            continue

        df["timestamp"] = ts.loc[df.index].dt.strftime("%Y-%m-%d %H:%M:%S")
        df["load_mw"] = _to_numeric_loose(df["load_mw"])
        df["resolution_hours"] = df["resolution_code"].map(_resolution_code_to_hours).fillna(1.0)
        df = df.dropna(subset=["timestamp", "country_code", "load_mw"])
        df = df.loc[df["resolution_hours"] > 0].copy()

        if df.empty:
            continue

        dedup = df.groupby(["country_code", "timestamp"], as_index=False).agg(
            load_mw=("load_mw", "mean"),
            resolution_hours=("resolution_hours", "max"),
        )
        # The republished r3 export wins where both formats cover a month.
        dedup["format_rank"] = 0 if path.stem.lower().endswith("_r3") else 1
        parts.append(dedup)

    columns = ["country_code", "timestamp", "load_mw", "resolution_hours"]
    if not parts:
        return pd.DataFrame(columns=columns)
    return (
        pd.concat(parts, ignore_index=True)
        .sort_values(["country_code", "timestamp", "format_rank"])
        .drop_duplicates(["country_code", "timestamp"], keep="first")[columns]
        .reset_index(drop=True)
    )


def read_entsoe_country_mean_load(
    load_dir: str | Path,
    *,
    year: int = 2025,
    excluded_map_codes: Sequence[str] | None = None,
    target_countries: Sequence[str] | None = None,
) -> pd.Series:
    """
    Read ENTSOE monthly ActualTotalLoad files and return the mean load per country
    for the given year in MW (see :func:`read_entsoe_load_rows`). Requested codes
    without data get 0.
    """
    target_idx: pd.Index | None = None
    if target_countries is not None:
        target_idx = pd.Index(
            pd.Series(list(target_countries), dtype="object").dropna().astype(str).str.upper().unique()
        )
    rows = read_entsoe_load_rows(
        load_dir, year=year, excluded_map_codes=excluded_map_codes, target_countries=target_countries
    )
    load_numerator: dict[str, float] = defaultdict(float)
    load_hours: dict[str, float] = defaultdict(float)
    if not rows.empty:
        rows = rows.assign(weighted_load_mwh=rows["load_mw"] * rows["resolution_hours"])
        by_country = rows.groupby("country_code", as_index=False).agg(
            weighted_load_mwh=("weighted_load_mwh", "sum"),
            total_hours=("resolution_hours", "sum"),
        )
        for row in by_country.itertuples(index=False):
            load_numerator[str(row.country_code)] += float(row.weighted_load_mwh)
            load_hours[str(row.country_code)] += float(row.total_hours)

    if target_idx is None:
        index = pd.Index(sorted(load_numerator.keys()), dtype="object")
    else:
        index = target_idx

    if len(index) == 0:
        return pd.Series(dtype=float, name=f"mean_load_mw_{year}")

    values = []
    for country in index:
        hours = float(load_hours.get(str(country), 0.0))
        if hours > 0:
            values.append(float(load_numerator.get(str(country), 0.0)) / hours)
        else:
            values.append(0.0)

    out = pd.Series(values, index=index, dtype=float, name=f"mean_load_mw_{year}")
    out.index = out.index.astype(str)
    return out


def read_historical_country_load_means(
    path: str | Path,
    country_clusters: pd.DataFrame | None = None,
    *,
    network_countries: Iterable[str] = (),
) -> pd.Series:
    """Historical (2025) national mean loads keyed by the model countries of a reduction.

    Members of the configured country clusters are added (e.g. DE + LU -> A2);
    a cache that already holds the cluster code is used as is. Northern Ireland
    is listed separately as NI and added to GB, because the raw grid labels NI
    buses GB and the NI synchronous area is a group within that country, as in
    the 2030/2040 TYNDP weights. A GB entry without NI is the legacy cache: since
    mid-2021 ENTSO-E reports only Northern Ireland under GB/UK, so that GB value
    lacks mainland GB and is rejected for grids with GB buses.
    """
    path = Path(path)
    frame = pd.read_csv(path, sep=";")
    if not {"country", "country_load_mean_mw"}.issubset(frame):
        raise ValueError("country_load_mean_csv requires country and country_load_mean_mw")
    frame["country"] = frame["country"].astype(str).str.strip().str.upper()
    grouped = frame.groupby("country")["country_load_mean_mw"]
    if (grouped.nunique() > 1).any():
        raise ValueError("Conflicting country mean-load values in cached allocation weights")
    means = pd.to_numeric(grouped.first(), errors="coerce")
    if not np.isfinite(means).all() or (means < 0).any():
        raise ValueError("Invalid cached country load weights")
    if "GB" in {str(country).upper() for country in network_countries} and "GB" in means and "NI" not in means:
        raise ValueError(
            f"{path} has no separate NI entry, so its GB value ({means['GB']:.0f} MW) is the post-Brexit "
            "ENTSO-E observation of Northern Ireland only, without mainland GB. Build the 2025 means with "
            "grid/build_country_load_mean_2025.py (GB mainland from historical hourly means, NI separate)."
        )
    member_to_cluster: dict[str, str] = {}
    if country_clusters is not None and not country_clusters.empty:
        # Normalised clusters list one source_country per row; raw definitions
        # list member_countries per cluster.
        for row in country_clusters.to_dict("records"):
            members = (
                [row["source_country"]] if "source_country" in row else _parse_country_members(row["member_countries"])
            )
            for member in members:
                member_to_cluster[str(member).strip().upper()] = str(row["target_country"]).strip().upper()
    both = sorted({cluster for member, cluster in member_to_cluster.items() if member in means and cluster in means})
    if both:
        raise ValueError(f"{path} lists both the country clusters {both} and their members")
    means = means.rename(index=lambda country: member_to_cluster.get(country, country)).groupby(level=0).sum()
    if "NI" in means:
        means.loc["GB"] = float(means.get("GB", 0.0)) + float(means.pop("NI"))
    means.attrs["source"] = str(path)
    return means


def read_country_reductions_csv(
    path: str | Path,
    *,
    selected_codes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Read country reduction definitions from CSV and return them in the
    target_country / target_label / member_countries format expected by the
    CESA country-cluster normalization.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Country reductions CSV does not exist: {path}")

    sep = detect_delimiter(path, ",", candidates=GRID_DELIMITERS)
    header = pd.read_csv(path, sep=sep, nrows=0, encoding="utf-8-sig", engine="python")

    code_col = _find_existing_column(
        header.columns,
        ["country_code", "target_country", "code"],
        context="country reduction code",
    )
    label_col = _find_existing_column(
        header.columns,
        ["country_label", "target_label", "label"],
        context="country reduction label",
    )
    members_col = _find_existing_column(
        header.columns,
        ["member_countries", "source_countries", "countries"],
        context="member countries",
    )

    out = pd.read_csv(
        path,
        sep=sep,
        usecols=[code_col, label_col, members_col],
        encoding="utf-8-sig",
        engine="python",
    ).rename(
        columns={
            code_col: "target_country",
            label_col: "target_label",
            members_col: "member_countries",
        }
    )

    out["target_country"] = out["target_country"].astype(str).str.strip().str.upper()
    out["target_label"] = out["target_label"].astype(str).str.strip()
    out["member_countries"] = out["member_countries"].apply(lambda x: ", ".join(_parse_country_members(x)))
    out = out.loc[out["target_country"].ne("") & out["target_label"].ne("") & out["member_countries"].ne("")].copy()

    if selected_codes is None:
        return out.reset_index(drop=True)

    if isinstance(selected_codes, str):
        selected_codes = [selected_codes]

    selected_idx = pd.Index(
        pd.Series(list(selected_codes), dtype="object").dropna().astype(str).str.strip().str.upper()
    ).drop_duplicates()

    if len(selected_idx) == 0:
        return pd.DataFrame(columns=["target_country", "target_label", "member_countries"])

    out_idx = out.set_index("target_country", drop=False)
    missing = selected_idx.difference(out_idx.index)
    if not missing.empty:
        raise ValueError(f"Requested country reduction codes are missing in CSV: {list(missing)}")

    return out_idx.loc[selected_idx].reset_index(drop=True)


def filter_plants_in_operation(
    plants: pd.DataFrame,
    *,
    target_year: int,
    date_in_col: str = "DateIn",
    date_out_col: str = "DateOut",
) -> pd.DataFrame:
    """
    Keep plants whose commissioning interval contains the target year.

    Rule:
      - DateIn is inclusive: missing or DateIn <= target_year
      - DateOut is exclusive: missing or DateOut > target_year

    Missing columns are treated like entirely missing dates. This keeps source
    files without commissioning or retirement information usable while still
    applying whichever boundary is available.
    """
    out = plants.copy()
    keep = pd.Series(True, index=out.index, dtype=bool)

    if date_in_col in out.columns:
        date_in = _to_numeric_loose(out[date_in_col])
        keep &= date_in.isna() | date_in.le(float(target_year))

    if date_out_col in out.columns:
        date_out = _to_numeric_loose(out[date_out_col])
        keep &= date_out.isna() | date_out.gt(float(target_year))

    return out.loc[keep].copy()


def _parse_country_members(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []

    if isinstance(value, str):
        txt = value.strip()
        if not txt:
            return []
        txt = txt.strip("[](){}")
        parts = re.split(r"[;,]", txt)
    elif isinstance(value, (list, tuple, set, pd.Series, np.ndarray)):
        parts = list(value)
    else:
        parts = [value]

    out: list[str] = []
    for item in parts:
        val = str(item).strip().strip("'\"").upper()
        if val:
            out.append(val)
    return out


def _normalize_country_token(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    upper = text.upper()
    aliases = {
        "UK": "GB",
        "GBR": "GB",
        "UNITED KINGDOM": "GB",
        "GREAT BRITAIN": "GB",
        "NORTHERN IRELAND": "NI",
        "NIR": "NI",
        "UKRAINE": "UA",
        "UKR": "UA",
        "MOLDOVA": "MD",
        "REPUBLIC OF MOLDOVA": "MD",
        "MDA": "MD",
        "EL": "GR",
        "KV": "XK",
        "KO": "XK",
        "KOSOVO": "XK",
    }
    if upper in aliases:
        return aliases[upper]
    try:
        match = pycountry.countries.lookup(text)
    except LookupError:
        compact = re.sub(r"[^A-Z0-9]+", "", upper)
        return aliases.get(compact, upper)
    return str(match.alpha_2).upper()


def _normalize_cesa_country_clusters(country_clusters: pd.DataFrame | None) -> pd.DataFrame:
    cols = ["source_country", "target_country", "target_label"]
    empty = pd.DataFrame(columns=cols)

    if country_clusters is None:
        return empty

    D = country_clusters.copy()
    if D.empty:
        return empty

    if {"source_country", "target_country"}.issubset(D.columns):
        out = D.copy()
        if "target_label" not in out.columns:
            out["target_label"] = out["target_country"]
        out = out[cols].copy()

    elif {"member_countries", "target_country"}.issubset(D.columns):
        rows: list[dict[str, str]] = []
        for row in D.to_dict(orient="records"):
            target_country = str(row["target_country"]).strip().upper()
            target_label = str(row.get("target_label", target_country)).strip()
            members = _parse_country_members(row["member_countries"])

            for source_country in members:
                rows.append(
                    {
                        "source_country": source_country,
                        "target_country": target_country,
                        "target_label": target_label if target_label else target_country,
                    }
                )

        out = pd.DataFrame(rows, columns=cols)
    else:
        raise ValueError(
            "cesa_country_clusters must contain either "
            "('source_country', 'target_country') or ('member_countries', 'target_country')."
        )

    if out.empty:
        return empty

    out["source_country"] = out["source_country"].astype(str).str.strip().str.upper()
    out["target_country"] = out["target_country"].astype(str).str.strip().str.upper()
    out["target_label"] = out["target_label"].astype(str).str.strip()
    out = out[(out["source_country"] != "") & (out["target_country"] != "")].copy()

    if out.empty:
        return empty

    conflict = out.groupby("source_country")["target_country"].nunique()
    conflict = conflict[conflict > 1]
    if not conflict.empty:
        raise ValueError(
            f"Each source country may only map to one target country. Conflicts found for: {list(conflict.index)}"
        )

    out = (
        out.drop_duplicates(subset=["source_country", "target_country"])
        .sort_values(["target_country", "source_country"])
        .reset_index(drop=True)
    )
    return out


def build_excluded_country_rows(
    country_reductions: pd.DataFrame,
    *,
    excluded_country_cluster_codes: Sequence[Any] | None,
    excluded_countries: Sequence[Any] | None,
) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    excluded_codes = {
        str(value).strip().upper() for value in ensure_list(excluded_country_cluster_codes) if str(value).strip()
    }

    if excluded_codes and country_reductions is not None and not country_reductions.empty:
        reductions_raw = country_reductions.copy()
        if "target_country" not in reductions_raw.columns:
            raise ValueError("Country reductions for excluded cluster codes require a target_country column.")
        reductions_raw = reductions_raw[
            reductions_raw["target_country"].astype(str).str.strip().str.upper().isin(excluded_codes)
        ].copy()
        reductions = _normalize_cesa_country_clusters(reductions_raw)
        for row in reductions.itertuples(index=False):
            target = str(row.target_country).strip().upper()
            if target not in excluded_codes:
                continue
            rows.append(
                {
                    "source_country": _normalize_country_token(row.source_country),
                    "exclusion_code": target,
                    "exclusion_label": str(row.target_label or target).strip() or target,
                    "exclusion_source": "country_cluster_code",
                }
            )

    for value in ensure_list(excluded_countries):
        country = _normalize_country_token(value)
        if not country:
            continue
        rows.append(
            {
                "source_country": country,
                "exclusion_code": country,
                "exclusion_label": country,
                "exclusion_source": "country",
            }
        )

    if not rows:
        return pd.DataFrame(columns=["source_country", "exclusion_code", "exclusion_label", "exclusion_source"])

    out = pd.DataFrame(rows)
    out = out[out["source_country"].astype(str).str.strip().ne("")]
    return (
        out.drop_duplicates(subset=["source_country", "exclusion_code", "exclusion_source"])
        .sort_values(["exclusion_code", "source_country", "exclusion_source"])
        .reset_index(drop=True)
    )


def filter_country_clusters_for_exclusions(
    country_clusters: pd.DataFrame,
    excluded_country_rows: pd.DataFrame,
    excluded_country_cluster_codes: Sequence[Any] | None,
) -> pd.DataFrame:
    out = _normalize_cesa_country_clusters(country_clusters)
    if out.empty:
        return out

    excluded_sources = set(excluded_country_rows.get("source_country", pd.Series(dtype="object")).astype(str))
    excluded_codes = {
        str(value).strip().upper() for value in ensure_list(excluded_country_cluster_codes) if str(value).strip()
    }
    keep = pd.Series(True, index=out.index)
    if excluded_sources:
        keep &= ~out["source_country"].astype(str).isin(excluded_sources)
    if excluded_codes:
        keep &= ~out["target_country"].astype(str).isin(excluded_codes)
    return out.loc[keep].reset_index(drop=True)


def _collapse_country_codes(values: pd.Series, source_to_target: pd.Series) -> pd.Series:
    out = values.astype(str).str.strip().str.upper()
    return out.map(source_to_target).fillna(out)


def _collapse_country_series(country_values: pd.Series | None, source_to_target: pd.Series) -> pd.Series | None:
    if country_values is None:
        return None

    out = _to_numeric_loose(country_values).fillna(0.0).astype(float).copy()
    if out.empty:
        return out

    idx = pd.Series(out.index.astype(str), index=out.index, dtype="object")
    out.index = _collapse_country_codes(idx, source_to_target).values
    out = out.groupby(level=0).sum().sort_index()
    return out


def _apply_cesa_country_clusters_to_buses(
    buses: pd.DataFrame,
    country_clusters: pd.DataFrame,
) -> pd.DataFrame:
    out = buses.copy()
    out["country_original_raw"] = out["country"].astype(str).str.strip().str.upper()
    out["country"] = out["country_original_raw"]

    if country_clusters.empty:
        out["country_group_label"] = out["country"]
        return out

    source_to_target = (
        country_clusters.drop_duplicates(subset=["source_country"])
        .set_index("source_country")["target_country"]
        .astype(str)
    )
    target_to_label = (
        country_clusters.drop_duplicates(subset=["target_country"])
        .set_index("target_country")["target_label"]
        .astype(str)
    )

    mask = out["sync_area"].astype(str).eq("CESA")
    out.loc[mask, "country"] = _collapse_country_codes(out.loc[mask, "country"], source_to_target).values
    out["country_group_label"] = out["country"].map(target_to_label).fillna(out["country"])
    return out


def _apply_profile_region_aliases(buses: pd.DataFrame, aliases: dict | None) -> pd.DataFrame:
    """Map network country codes to the codes used by weather-region shapes."""
    if aliases in (None, {}):
        return buses
    if not isinstance(aliases, dict):
        raise ValueError("res_profiles.profile_region_aliases must be a mapping")
    normalized = {}
    for source, target in aliases.items():
        source_code = str(source).strip().upper()
        target_code = str(target).strip().upper()
        if not source_code or not target_code:
            raise ValueError("res_profiles.profile_region_aliases must contain non-empty country codes")
        normalized[source_code] = target_code
    out = buses.copy()
    out["profile_region"] = out["profile_region"].astype(str).str.strip().str.upper().replace(normalized)
    return out


# ============================================================
# Plant -> bus assignment
# ============================================================
def _country_to_alpha2(name: str) -> str | None:
    try:
        return pycountry.countries.lookup(name).alpha_2
    except Exception:
        return None


def assign_plants_to_buses(
    plants: pd.DataFrame,
    buses: pd.DataFrame,
    *,
    bus_lat_col: str = "y",
    bus_lon_col: str = "x",
    plant_lat_col: str = "lat",
    plant_lon_col: str = "lon",
    plant_country_col: str = "Country",
    bus_country_col: str = "country",
    bus_dc_col: str = "dc",
) -> pd.DataFrame:
    buses = buses.copy()
    buses["lat"] = pd.to_numeric(buses[bus_lat_col], errors="coerce")
    buses["lon"] = pd.to_numeric(buses[bus_lon_col], errors="coerce")
    buses["dc_bool"] = buses[bus_dc_col].astype(str).str.lower().isin(["t", "true", "1", "yes", "y"])
    buses = buses.dropna(subset=["lat", "lon"])

    # AC buses only as candidates
    buses = buses.loc[~buses["dc_bool"]].copy()

    uniq = plants[plant_country_col].astype(str).unique()
    c_map = {c: _country_to_alpha2(c) for c in uniq}
    c_map["Kosovo"] = "XK"

    plants = plants.copy().reset_index(drop=True)
    plants["country_code"] = plants[plant_country_col].map(c_map)
    plants["lat"] = pd.to_numeric(plants[plant_lat_col], errors="coerce")
    plants["lon"] = pd.to_numeric(plants[plant_lon_col], errors="coerce")

    groups: dict[str, tuple[BallTree, np.ndarray]] = {}
    for code, g in buses.groupby(buses[bus_country_col].astype(str)):
        coords = np.deg2rad(np.c_[g["lat"].values, g["lon"].values])
        groups[str(code)] = (
            BallTree(coords, metric="haversine"),
            g["bus_id"].astype(str).values,
        )

    coords_all = np.deg2rad(np.c_[buses["lat"].values, buses["lon"].values])
    tree_all = BallTree(coords_all, metric="haversine")
    ids_all = buses["bus_id"].astype(str).values

    valid = plants["lat"].notna() & plants["lon"].notna()
    assigned = np.full(len(plants), None, dtype=object)
    dist_km = np.full(len(plants), np.nan)

    idx_by_cc: dict[str | None, list[int]] = defaultdict(list)
    for i in np.where(valid.values)[0]:
        idx_by_cc[plants.at[i, "country_code"]].append(int(i))

    for cc, idxs in idx_by_cc.items():
        coords = np.deg2rad(np.c_[plants.loc[idxs, "lat"].values, plants.loc[idxs, "lon"].values])
        if cc in groups:
            tree, bus_ids = groups[str(cc)]
            d, ind = tree.query(coords, k=1)
            assigned[idxs] = bus_ids[ind[:, 0]]
            dist_km[idxs] = d[:, 0] * EARTH_R_KM
        else:
            d, ind = tree_all.query(coords, k=1)
            assigned[idxs] = ids_all[ind[:, 0]]
            dist_km[idxs] = d[:, 0] * EARTH_R_KM

    plants["assigned_bus"] = assigned
    plants["dist_km"] = dist_km
    return plants


def _drop_existing_plant_bus_metadata(plants: pd.DataFrame) -> pd.DataFrame:
    return plants.drop(columns=["sync_area", "sync_node", "sync_area_bus", "sync_node_bus"], errors="ignore")


def _drop_edges_touching_buses(edges: pd.DataFrame, removed_bus_ids: set[str]) -> pd.DataFrame:
    if edges.empty or not removed_bus_ids or not {"bus0", "bus1"}.issubset(edges.columns):
        return edges.copy()
    out = edges.copy()
    keep = ~out["bus0"].astype(str).isin(removed_bus_ids) & ~out["bus1"].astype(str).isin(removed_bus_ids)
    return out.loc[keep].reset_index(drop=True)


def _filter_plants_by_excluded_countries(plants: pd.DataFrame, excluded_countries: set[str]) -> pd.DataFrame:
    if plants.empty or not excluded_countries:
        return plants.copy()
    country_col = next(
        (col for col in ("country_code", "Country", "country", "country_iso") if col in plants.columns), None
    )
    if country_col is None:
        return plants.copy()
    out = plants.copy()
    normalized = out[country_col].map(_normalize_country_token)
    return out.loc[~normalized.isin(excluded_countries)].reset_index(drop=True)


def apply_country_exclusions_to_raw_network(
    *,
    buses: pd.DataFrame,
    lines: pd.DataFrame,
    links: pd.DataFrame,
    converters: pd.DataFrame,
    transformers: pd.DataFrame,
    plants: pd.DataFrame,
    excluded_country_rows: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    excluded_countries = set(excluded_country_rows.get("source_country", pd.Series(dtype="object")).astype(str))
    if not excluded_countries:
        return (
            buses,
            lines,
            links,
            converters,
            transformers,
            plants,
            {
                "excluded_countries": [],
                "removed_buses": 0,
                "removed_lines": 0,
                "removed_links": 0,
                "removed_converters": 0,
                "removed_transformers": 0,
                "removed_plants": 0,
            },
        )

    if "country" not in buses.columns or "bus_id" not in buses.columns:
        raise ValueError("Country exclusion requires buses.csv columns 'bus_id' and 'country'.")

    bus_country = buses["country"].map(_normalize_country_token)
    removed_bus_ids = set(buses.loc[bus_country.isin(excluded_countries), "bus_id"].astype(str))
    buses_out = buses.loc[~buses["bus_id"].astype(str).isin(removed_bus_ids)].reset_index(drop=True)

    lines_out = _drop_edges_touching_buses(lines, removed_bus_ids)
    links_out = _drop_edges_touching_buses(links, removed_bus_ids)
    converters_out = _drop_edges_touching_buses(converters, removed_bus_ids)
    transformers_out = _drop_edges_touching_buses(transformers, removed_bus_ids)
    plants_out = _filter_plants_by_excluded_countries(plants, excluded_countries)

    summary = {
        "excluded_countries": sorted(excluded_countries),
        "removed_buses": int(len(buses) - len(buses_out)),
        "removed_lines": int(len(lines) - len(lines_out)),
        "removed_links": int(len(links) - len(links_out)),
        "removed_converters": int(len(converters) - len(converters_out)),
        "removed_transformers": int(len(transformers) - len(transformers_out)),
        "removed_plants": int(len(plants) - len(plants_out)),
    }
    return buses_out, lines_out, links_out, converters_out, transformers_out, plants_out, summary


# ============================================================
# Preprocessing
# ============================================================
def _prep_buses(buses: pd.DataFrame) -> pd.DataFrame:
    b = buses.copy()
    b["bus_id"] = b["bus_id"].astype(str)

    if "y" in b.columns:
        b["lat"] = pd.to_numeric(b["y"], errors="coerce")
    else:
        b["lat"] = pd.to_numeric(b["lat"], errors="coerce")

    if "x" in b.columns:
        b["lon"] = pd.to_numeric(b["x"], errors="coerce")
    else:
        b["lon"] = pd.to_numeric(b["lon"], errors="coerce")

    b["voltage"] = pd.to_numeric(b["voltage"], errors="coerce").astype("Int64")
    b["dc_bool"] = b["dc"].astype(str).str.lower().isin(["t", "true", "1", "yes", "y"])
    b = b.dropna(subset=["lat", "lon", "voltage"])
    b["voltage"] = b["voltage"].astype(int)
    b["country"] = b["country"].astype(str).str.upper()
    return b


def _prep_lines(lines: pd.DataFrame) -> pd.DataFrame:
    L = lines.copy()
    if "line_id" not in L.columns:
        L["line_id"] = [f"line_{i}" for i in range(len(L))]
    L["line_id"] = L["line_id"].astype(str)
    L["bus0"] = L["bus0"].astype(str)
    L["bus1"] = L["bus1"].astype(str)

    for c in ["r", "x", "b", "s_nom", "circuits", "length", "voltage"]:
        if c in L.columns:
            L[c] = pd.to_numeric(L[c], errors="coerce")

    if "circuits" not in L.columns:
        L["circuits"] = 1.0
    L["circuits"] = L["circuits"].fillna(1.0)
    return L


def _prep_transformers(transformers: pd.DataFrame) -> pd.DataFrame:
    T = transformers.copy()
    if "transformer_id" not in T.columns:
        T["transformer_id"] = [f"trafo_{i}" for i in range(len(T))]
    T["transformer_id"] = T["transformer_id"].astype(str)
    T["bus0"] = T["bus0"].astype(str)
    T["bus1"] = T["bus1"].astype(str)

    for c in ["voltage_bus0", "voltage_bus1", "s_nom"]:
        if c in T.columns:
            T[c] = pd.to_numeric(T[c], errors="coerce")
    return T


def _prep_edge_table(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    D = df.copy()
    if id_col not in D.columns:
        D[id_col] = [f"{id_col}_{i}" for i in range(len(D))]
    D[id_col] = D[id_col].astype(str)
    D["bus0"] = D["bus0"].astype(str)
    D["bus1"] = D["bus1"].astype(str)
    return D


# ============================================================
# Synchronous areas
# ============================================================
def add_sync_area_to_buses(
    buses0: pd.DataFrame,
    *,
    country_col: str = "country",
    lon_col: str = "lon",
    lat_col: str = "lat",
    override_bus_to_area: dict[str, str] | None = None,
    lines: pd.DataFrame | None = None,
    transformers: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Label synchronous areas, resolving Danish AC buses by actual connectivity.

    Longitude remains a display convention for Danish DC terminals only.
    AC assignments require lines/transformers or explicit component anchors.
    """
    b = buses0.copy()
    b["bus_id"] = b["bus_id"].astype(str)

    country = b[country_col].astype(str).str.upper()
    c = country.copy()

    dk_mask = c.eq("DK")
    if dk_mask.any():
        lon = pd.to_numeric(b[lon_col], errors="coerce")
        c = c.where(~dk_mask, np.where(lon >= 10.95, "DK2", "DK1"))

    is_gb = c.eq("GB") | c.eq("UK")
    lon = pd.to_numeric(b[lon_col], errors="coerce")
    lat = pd.to_numeric(b[lat_col], errors="coerce")
    ni_box = is_gb & lon.between(-8.5, -5.0) & lat.between(54.0, 55.6)
    c = c.where(~ni_box, "NIR")

    area = pd.Series("CESA", index=b.index, dtype="object")
    area.loc[c.isin(["GB", "UK"])] = "GB"
    area.loc[c.isin(["IE", "NIR"])] = "IE_NOIE"
    area.loc[c.isin(["NO", "SE", "FI", "DK2"])] = "NORDICS"
    if b["bus_id"].eq(CORSICA_AC).any():
        island = (c.eq("IT") & lon.between(8.0, 10.0) & lat.between(38.8, 41.4)) | b["bus_id"].eq(CORSICA_AC)
        area.loc[island] = "SARDINIA_CORSICA"

    if override_bus_to_area:
        for bus_id, a in override_bus_to_area.items():
            m = b["bus_id"].eq(str(bus_id))
            area.loc[m] = a

    if "fixed_island" not in b:
        b["fixed_island"] = ""
    fixed = b["fixed_island"].fillna("").ne("")
    area.loc[fixed] = b.loc[fixed, "fixed_island"]

    explicit = set(str(bus_id) for bus_id in (override_bus_to_area or {}))
    explicit.update(b.loc[fixed, "bus_id"])
    area = resolve_danish_ac_areas(
        b,
        area,
        country=country,
        lines=lines,
        transformers=transformers,
        explicit_bus_ids=explicit,
    )

    b["sync_area"] = area
    b["sync_area_source"] = "country_geography"
    dc = b.get("dc_bool", b.get("dc", pd.Series(False, index=b.index)))
    dc = dc.astype(str).str.lower().isin(["t", "true", "1", "yes", "y"])
    b.loc[dk_mask & dc, "sync_area_source"] = "dc_terminal_geography"
    b.loc[dk_mask & ~dc, "sync_area_source"] = "danish_ac_component"
    b.loc[b["bus_id"].isin(override_bus_to_area or {}), "sync_area_source"] = "explicit_override"
    b.loc[fixed, "sync_area_source"] = "fixed_island"

    b["sync_node"] = pd.Series(pd.NA, index=b.index, dtype="object")
    b.loc[b["sync_area"].eq("GB"), "sync_node"] = "SYNC_GB"
    b.loc[b["sync_area"].eq("IE_NOIE"), "sync_node"] = "SYNC_IE"
    b.loc[b["sync_area"].eq("NORDICS"), "sync_node"] = "SYNC_NORD"
    b.loc[fixed, "sync_node"] = "ISLAND_" + b.loc[fixed, "fixed_island"].astype(str)

    return b


def _sub_network_prefix(sync_area: str) -> str:
    area = str(sync_area).strip().upper()
    if area == "CESA":
        return "sn"

    safe = re.sub(r"[^0-9A-Za-z]+", "_", area).strip("_").lower()
    return f"{safe or 'sync'}_sn"


def _fill_missing_ac_sub_networks(
    buses: pd.DataFrame,
    lines: pd.DataFrame,
) -> pd.DataFrame:
    out = buses.copy()
    if "sub_network" not in out.columns:
        out["sub_network"] = pd.Series(pd.NA, index=out.index, dtype="object")

    missing_mask = (~out["dc_bool"]) & out["sub_network"].isna()
    if not missing_mask.any():
        return out

    L = lines.copy()
    if not L.empty:
        L["bus0"] = L["bus0"].astype(str)
        L["bus1"] = L["bus1"].astype(str)

    sync_areas = out.loc[missing_mask, "sync_area"].dropna().astype(str).drop_duplicates().tolist()

    for sync_area in sync_areas:
        area_mask = out["sync_area"].astype(str).eq(sync_area) & (~out["dc_bool"]) & out["sub_network"].isna()
        bus_ids = out.loc[area_mask, "bus_id"].astype(str).to_numpy()
        if len(bus_ids) == 0:
            continue

        idx = {bus_id: i for i, bus_id in enumerate(bus_ids)}
        rows: list[int] = []
        cols: list[int] = []

        if not L.empty:
            area_lines = L.loc[L["bus0"].isin(bus_ids) & L["bus1"].isin(bus_ids), ["bus0", "bus1"]]
            for u, v in area_lines.itertuples(index=False, name=None):
                if u in idx and v in idx and u != v:
                    i, j = idx[str(u)], idx[str(v)]
                    rows.extend([i, j])
                    cols.extend([j, i])

        adjacency = sparse.csr_matrix(
            (np.ones(len(rows)), (rows, cols)),
            shape=(len(bus_ids), len(bus_ids)),
        )
        _, labels = connected_components(adjacency, directed=False, return_labels=True)
        prefix = _sub_network_prefix(sync_area)
        sn_map = {bus_ids[i]: f"{prefix}_{labels[i]}" for i in range(len(bus_ids))}

        out.loc[area_mask, "sub_network"] = out.loc[area_mask, "bus_id"].astype(str).map(sn_map)

    still_missing = (~out["dc_bool"]) & out["sub_network"].isna()
    if still_missing.any():
        fallback_prefix = out.loc[still_missing, "sync_area"].astype(str).map(_sub_network_prefix)
        out.loc[still_missing, "sub_network"] = (
            fallback_prefix + "_single_" + out.loc[still_missing, "bus_id"].astype(str)
        )

    return out


# ============================================================
# Helpers
# ============================================================
def _as_group_tuple(key: Any) -> tuple[Any, ...]:
    return key if isinstance(key, tuple) else (key,)


def _group_key_to_str_tuple(key: Any) -> tuple[str, ...]:
    return tuple(str(x) for x in _as_group_tuple(key))


def _group_key_to_label(key: Any) -> str:
    vals = _group_key_to_str_tuple(key)
    out = []
    for v in vals:
        v = v.replace(" ", "")
        v = v.replace("/", "-")
        v = v.replace("\\", "-")
        out.append(v)
    return "_".join(out)


def _group_index_from_frame(df: pd.DataFrame, group_cols: Sequence[str]) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(df.loc[:, list(group_cols)].astype(str))


def _grouping_mode_name(group_cols: Sequence[str]) -> str:
    return "x".join(group_cols)


def _resolve_mapping_once(mapping: pd.Series) -> pd.Series:
    out = mapping.copy()
    while True:
        new = out.map(out).fillna(out)
        if new.equals(out):
            return out
        out = new


def _deduplicate_mapping_index(mapping: pd.Series, *, name: str) -> pd.Series:
    out = mapping.copy()
    out.index = pd.Index(out.index.astype(str), dtype="object")

    if not out.index.has_duplicates:
        return out

    def _collapse(group: pd.Series) -> Any:
        vals = pd.Index(group.dropna().astype(str))
        uniq = pd.unique(vals)
        if len(uniq) == 0:
            return pd.NA
        if len(uniq) > 1:
            warnings.warn(
                f"{name} has duplicate index label '{group.name}' with conflicting mappings {list(uniq)}; keeping the first value.",
                stacklevel=2,
            )
        return str(uniq[0])

    return out.groupby(level=0, sort=False).agg(_collapse)


def _haversine_array(lat1, lon1, lat2, lon2) -> np.ndarray:
    R = 6371.0088
    lat1r = np.deg2rad(np.asarray(lat1, dtype=float))
    lon1r = np.deg2rad(np.asarray(lon1, dtype=float))
    lat2r = np.deg2rad(np.asarray(lat2, dtype=float))
    lon2r = np.deg2rad(np.asarray(lon2, dtype=float))
    dlat = lat2r - lat1r
    dlon = lon2r - lon1r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2.0) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.minimum(1.0, a)))


def _allocate_integer_budget(
    sizes: np.ndarray,
    k_total: int,
    *,
    weights: np.ndarray | None = None,
    min_per_nonempty: int = 1,
) -> np.ndarray:
    sizes = np.asarray(sizes, dtype=int)
    if np.any(sizes < 0):
        raise ValueError("sizes must be non-negative")
    if k_total <= 0:
        raise ValueError("k_total must be positive")

    nonempty = sizes > 0
    out = np.zeros_like(sizes)
    out[nonempty] = min_per_nonempty
    out = np.minimum(out, sizes)

    min_needed = int(out.sum())
    if k_total < min_needed:
        warnings.warn(
            f"k_total={k_total} is smaller than the minimum feasible allocation ({min_needed}); returning minimum.",
            stacklevel=2,
        )
        return out

    remaining = int(k_total - out.sum())
    if remaining == 0:
        return out

    if weights is None:
        base = sizes.astype(float)
    else:
        base = np.asarray(weights, dtype=float)
        if base.shape != sizes.shape:
            raise ValueError("weights must have same shape as sizes")
        base = np.where(np.isfinite(base) & (base > 0), base, 0.0)

    if base.sum() <= 0:
        base = sizes.astype(float)
    if base.sum() <= 0:
        return out

    cap_left = sizes - out
    ideal = remaining * base / base.sum()

    add = np.floor(ideal).astype(int)
    add = np.minimum(add, cap_left)
    out += add

    remaining = int(k_total - out.sum())
    if remaining == 0:
        return out

    frac = ideal - np.floor(ideal)
    score = frac + 1e-12 * sizes.astype(float)

    order = np.argsort(-score)
    for idx in order:
        if remaining == 0:
            break
        if out[idx] < sizes[idx]:
            out[idx] += 1
            remaining -= 1

    if remaining > 0:
        order = np.argsort(-(sizes - out))
        for idx in order:
            if remaining == 0:
                break
            while out[idx] < sizes[idx] and remaining > 0:
                out[idx] += 1
                remaining -= 1

    return out


def _allocate_k_across_components(comp_sizes: np.ndarray, k_total: int) -> np.ndarray:
    return _allocate_integer_budget(
        np.asarray(comp_sizes, dtype=int),
        k_total=k_total,
        weights=np.asarray(comp_sizes, dtype=float),
        min_per_nonempty=1,
    )


def _unique_sorted_join(s: pd.Series, sep: str = ",") -> str:
    vals = sorted(pd.unique(s.dropna().astype(str)))
    return sep.join(vals) if len(vals) else ""


def _infer_line_voltage_base_kv(
    lines: pd.DataFrame,
    buses: pd.DataFrame,
) -> pd.Series:
    """
    Determine the voltage base [kV] for each AC line.

    Priority:
      1) explicit line["voltage"], if available and > 0
      2) max(bus0.voltage, bus1.voltage)

    Returns:
      pd.Series indexed like lines, with v_base_kv
    """
    L = lines.copy()
    L["bus0"] = L["bus0"].astype(str)
    L["bus1"] = L["bus1"].astype(str)

    B = buses[["bus_id", "voltage"]].copy()
    B["bus_id"] = B["bus_id"].astype(str)
    B["voltage"] = pd.to_numeric(B["voltage"], errors="coerce")
    bus_v = B.set_index("bus_id")["voltage"]

    if "voltage" in L.columns:
        v_line = pd.to_numeric(L["voltage"], errors="coerce")
    else:
        v_line = pd.Series(np.nan, index=L.index, dtype=float)

    v0 = pd.to_numeric(L["bus0"].map(bus_v), errors="coerce")
    v1 = pd.to_numeric(L["bus1"].map(bus_v), errors="coerce")
    v_bus = pd.Series(np.fmax(v0.values, v1.values), index=L.index, dtype=float)

    v_base = np.where(
        np.isfinite(v_line.values) & (v_line.values > 0),
        v_line.values,
        v_bus.values,
    )

    return pd.Series(v_base, index=L.index, name="v_base_kv")


def _convert_lines_physical_to_internal_pu(
    lines: pd.DataFrame,
    buses: pd.DataFrame,
    *,
    s_base_mva: float = 100.0,
) -> pd.DataFrame:
    """
    Build an internal per-unit copy from physical AC line parameters.

    Assumptions:
      - r, x in Ohm
      - b in Siemens
      - s_nom in MVA
      - voltage in kV

    Formulas:
      Z_base [Ohm] = V_base[kV]^2 / S_base[MVA]
      Y_base [S]   = 1 / Z_base

      r_pu = r / Z_base
      x_pu = x / Z_base
      b_pu = b / Y_base = b * Z_base
      s_nom_pu = s_nom / S_base
    """
    if s_base_mva <= 0:
        raise ValueError("s_base_mva must be positive")

    L = _prep_lines(lines).copy()
    v_base = _infer_line_voltage_base_kv(L, buses)

    z_base = (v_base.astype(float) ** 2) / float(s_base_mva)  # Ohm
    y_base = 1.0 / z_base  # Siemens

    out = L.copy()

    # Preserve original values
    for c in ["r", "x", "b", "s_nom", "voltage"]:
        if c in out.columns and f"{c}_phys" not in out.columns:
            out[f"{c}_phys"] = out[c]

    out["v_base_kv_internal"] = v_base.astype(float)
    out["s_base_mva_internal"] = float(s_base_mva)
    out["internal_units"] = f"pu_on_{float(s_base_mva):g}MVA"

    if "r" in out.columns:
        out["r"] = pd.to_numeric(out["r"], errors="coerce") / z_base
    if "x" in out.columns:
        out["x"] = pd.to_numeric(out["x"], errors="coerce") / z_base
    if "b" in out.columns:
        out["b"] = pd.to_numeric(out["b"], errors="coerce") / y_base
    if "s_nom" in out.columns:
        out["s_nom"] = pd.to_numeric(out["s_nom"], errors="coerce") / float(s_base_mva)

    return out


def _prepare_internal_line_table(
    lines_physical: pd.DataFrame,
    buses_work: pd.DataFrame,
    *,
    voltage_mode: str,
    s_base_mva: float,
) -> pd.DataFrame:
    """
    Return the AC line table used for internal electrical calculations.

    - standard       -> physical values
    - simplify_380   -> physical values of the 380-kV equivalent network
    - per_unit       -> per-unit copy on a common base
    """
    if voltage_mode == "per_unit":
        return _convert_lines_physical_to_internal_pu(
            lines_physical,
            buses_work,
            s_base_mva=s_base_mva,
        )
    return lines_physical.copy()


# ============================================================
# TYNDP 2020 transmission expansion integration
# ============================================================
def _ensure_grid_source(df: pd.DataFrame, *, default_source: str) -> pd.DataFrame:
    out = df.copy()
    if "grid_source" not in out.columns:
        out["grid_source"] = default_source
    else:
        mask = out["grid_source"].isna() | out["grid_source"].astype(str).str.strip().eq("")
        out.loc[mask, "grid_source"] = default_source
    return out


def _resolve_tyndp_dataset_path(base_data: Path, dataset_path: Path) -> Path:
    dataset_path = Path(*PureWindowsPath(str(dataset_path)).parts)
    primary = base_data / dataset_path
    if primary.exists():
        return primary
    flat = base_data / dataset_path.name
    if flat.exists():
        return flat
    return primary


def _sanitize_tyndp_id(value: Any, *, fallback: str) -> str:
    txt = str(value).strip()
    if not txt or txt.lower() in {"nan", "<na>"}:
        txt = fallback
    txt = re.sub(r"[^A-Za-z0-9._-]+", "_", txt)
    txt = txt.strip("_")
    return txt if txt else fallback


def _bool_to_tf(value: Any) -> str:
    if pd.isna(value):
        return "f"
    return "t" if bool(value) else "f"


def _source_label_from_variant(project_variant: str) -> str:
    return GRID_SOURCE_TYNDP_NEW if str(project_variant).strip().lower() == "new" else GRID_SOURCE_TYNDP_UPGRADE


def _build_tyndp_linestring(x0: Any, y0: Any, x1: Any, y1: Any) -> Any:
    vals = pd.to_numeric(pd.Series([x0, y0, x1, y1]), errors="coerce")
    if vals.isna().any():
        return pd.NA
    return f"LINESTRING ({vals.iloc[0]} {vals.iloc[1]}, {vals.iloc[2]} {vals.iloc[3]})"


def _maybe_build_bus_snapper(buses: pd.DataFrame) -> tyndp2020.BusSnapper | None:
    if buses.empty:
        return None
    return tyndp2020.build_bus_snapper(buses)


def _resnap_tyndp_line_projects_to_matching_voltage(
    line_diag: pd.DataFrame,
    buses_prepped: pd.DataFrame,
) -> pd.DataFrame:
    out = line_diag.copy()

    for src, dst in [
        ("snap_ac_bus0", "build_bus0"),
        ("snap_ac_bus1", "build_bus1"),
        ("snap_ac_voltage0_kv", "build_voltage0_kv"),
        ("snap_ac_voltage1_kv", "build_voltage1_kv"),
        ("snap_ac_distance0_km", "build_distance0_km"),
        ("snap_ac_distance1_km", "build_distance1_km"),
        ("snap_ac_lat0", "build_lat0"),
        ("snap_ac_lat1", "build_lat1"),
        ("snap_ac_lon0", "build_lon0"),
        ("snap_ac_lon1", "build_lon1"),
    ]:
        out[dst] = out[src]

    out["build_resnapped_to_voltage"] = False

    ac_buses = buses_prepped.loc[~buses_prepped["dc_bool"]].copy()
    if ac_buses.empty:
        return out

    ac_buses["voltage_class"] = ac_buses["voltage"].map(tyndp2020._normalize_voltage_class)
    snap_v0 = out["snap_ac_voltage0_kv"].map(tyndp2020._normalize_voltage_class)
    snap_v1 = out["snap_ac_voltage1_kv"].map(tyndp2020._normalize_voltage_class)

    include_mask = out["recommended_action"].isin(["include_new_line", "include_as_upgrade"])
    mismatch_mask = include_mask & (snap_v0.ne(out["project_voltage_class"]) | snap_v1.ne(out["project_voltage_class"]))

    for voltage_class in pd.unique(out.loc[mismatch_mask, "project_voltage_class"].dropna()):
        buses_v = ac_buses.loc[ac_buses["voltage_class"].eq(voltage_class)].copy()
        snapper_v = _maybe_build_bus_snapper(buses_v)
        if snapper_v is None:
            continue

        mask_v = mismatch_mask & out["project_voltage_class"].eq(voltage_class)
        if not mask_v.any():
            continue

        resnapped = tyndp2020.snap_project_endpoints(
            out.loc[mask_v, ["x0", "y0", "x1", "y1"]].copy(),
            snapper_v,
            prefix="snap_vclass",
        )

        out.loc[mask_v, "build_bus0"] = resnapped["snap_vclass_bus0"].values
        out.loc[mask_v, "build_bus1"] = resnapped["snap_vclass_bus1"].values
        out.loc[mask_v, "build_voltage0_kv"] = resnapped["snap_vclass_voltage0_kv"].values
        out.loc[mask_v, "build_voltage1_kv"] = resnapped["snap_vclass_voltage1_kv"].values
        out.loc[mask_v, "build_distance0_km"] = resnapped["snap_vclass_distance0_km"].values
        out.loc[mask_v, "build_distance1_km"] = resnapped["snap_vclass_distance1_km"].values
        out.loc[mask_v, "build_lat0"] = resnapped["snap_vclass_lat0"].values
        out.loc[mask_v, "build_lat1"] = resnapped["snap_vclass_lat1"].values
        out.loc[mask_v, "build_lon0"] = resnapped["snap_vclass_lon0"].values
        out.loc[mask_v, "build_lon1"] = resnapped["snap_vclass_lon1"].values
        out.loc[mask_v, "build_resnapped_to_voltage"] = True

    return out


def _build_tyndp_line_assets(
    line_diag: pd.DataFrame,
    buses_prepped: pd.DataFrame,
) -> pd.DataFrame:
    if line_diag.empty:
        return pd.DataFrame()

    work = _resnap_tyndp_line_projects_to_matching_voltage(line_diag, buses_prepped)
    include_mask = work["recommended_action"].isin(["include_new_line", "include_as_upgrade"])
    include_mask &= work["template_available"].fillna(False)

    rows: list[dict[str, Any]] = []
    for i, row in work.loc[include_mask].iterrows():
        bus0 = str(row["build_bus0"]) if pd.notna(row["build_bus0"]) else ""
        bus1 = str(row["build_bus1"]) if pd.notna(row["build_bus1"]) else ""
        if not bus0 or not bus1 or bus0 == bus1:
            continue

        circuits = pd.to_numeric(pd.Series([row["project_num_parallel"]]), errors="coerce").iloc[0]
        if not np.isfinite(circuits) or circuits <= 0:
            circuits = pd.to_numeric(pd.Series([row["template_circuits_mode"]]), errors="coerce").iloc[0]
        circuits = float(max(1.0, round(float(circuits)))) if np.isfinite(circuits) else 1.0

        length_m = pd.to_numeric(pd.Series([row["length_m"]]), errors="coerce").iloc[0]
        if not np.isfinite(length_m) or length_m <= 0:
            lat0 = pd.to_numeric(pd.Series([row["build_lat0"]]), errors="coerce").iloc[0]
            lon0 = pd.to_numeric(pd.Series([row["build_lon0"]]), errors="coerce").iloc[0]
            lat1 = pd.to_numeric(pd.Series([row["build_lat1"]]), errors="coerce").iloc[0]
            lon1 = pd.to_numeric(pd.Series([row["build_lon1"]]), errors="coerce").iloc[0]
            if np.isfinite(lat0) and np.isfinite(lon0) and np.isfinite(lat1) and np.isfinite(lon1):
                length_m = float(_haversine_array([lat0], [lon0], [lat1], [lon1])[0] * 1000.0)

        voltage = pd.to_numeric(pd.Series([row["project_voltage_kv"]]), errors="coerce").iloc[0]
        i_nom = pd.to_numeric(pd.Series([row["template_i_nom_mode_ka"]]), errors="coerce").iloc[0]
        s_nom_per_circuit = pd.to_numeric(
            pd.Series([row["template_s_nom_per_circuit_mva_median"]]),
            errors="coerce",
        ).iloc[0]

        if (not np.isfinite(s_nom_per_circuit)) and np.isfinite(i_nom) and np.isfinite(voltage):
            s_nom_per_circuit = np.sqrt(3.0) * float(voltage) * float(i_nom)

        r_spec = pd.to_numeric(pd.Series([row["template_r_per_km_median"]]), errors="coerce").iloc[0]
        x_spec = pd.to_numeric(pd.Series([row["template_x_per_km_median"]]), errors="coerce").iloc[0]
        b_spec = pd.to_numeric(pd.Series([row["template_b_per_km_median"]]), errors="coerce").iloc[0]

        length_for_impedance = length_m if np.isfinite(length_m) and length_m > 0 else np.nan
        r_total = (
            float(r_spec * length_for_impedance / circuits)
            if np.isfinite(r_spec) and np.isfinite(length_for_impedance)
            else np.nan
        )
        x_total = (
            float(x_spec * length_for_impedance / circuits)
            if np.isfinite(x_spec) and np.isfinite(length_for_impedance)
            else np.nan
        )
        b_total = (
            float(b_spec * length_for_impedance * circuits)
            if np.isfinite(b_spec) and np.isfinite(length_for_impedance)
            else np.nan
        )

        source_label = _source_label_from_variant(str(row["project_variant"]))
        project_id_safe = _sanitize_tyndp_id(row["project_id"], fallback=f"line_{i}")
        build_year = pd.to_numeric(pd.Series([row["build_year"]]), errors="coerce").astype("Int64").iloc[0]
        tags = (
            f"tyndp_project_id={row['project_id']};"
            f"build_year={build_year if pd.notna(build_year) else ''};"
            f"status={row['project_status']};"
            f"recommended_action={row['recommended_action']};"
            f"detailed_recommendation={row['detailed_recommendation']}"
        )

        rows.append(
            {
                "line_id": f"{source_label}_line_{project_id_safe}",
                "bus0": bus0,
                "bus1": bus1,
                "voltage": float(voltage) if np.isfinite(voltage) else np.nan,
                "i_nom": float(i_nom) if np.isfinite(i_nom) else np.nan,
                "circuits": circuits,
                "s_nom": float(s_nom_per_circuit * circuits) if np.isfinite(s_nom_per_circuit) else np.nan,
                "r": r_total,
                "x": x_total,
                "b": b_total,
                "length": float(length_m) if np.isfinite(length_m) else np.nan,
                "underground": _bool_to_tf(row["underground_bool"]),
                "under_construction": "f",
                "type": str(row["project_line_type"]).strip(),
                "tags": tags,
                "geometry": _build_tyndp_linestring(row["x0"], row["y0"], row["x1"], row["y1"]),
                "grid_source": source_label,
            }
        )

    return pd.DataFrame(rows)


def _build_tyndp_link_assets(link_diag: pd.DataFrame) -> pd.DataFrame:
    if link_diag.empty:
        return pd.DataFrame()

    include_mask = link_diag["recommended_action"].isin(
        ["include_new_link_reuse_dc", "include_new_link_to_nearest_ac", "include_as_upgrade"]
    )

    rows: list[dict[str, Any]] = []
    for i, row in link_diag.loc[include_mask].iterrows():
        use_dc = False
        if row["recommended_action"] == "include_new_link_reuse_dc":
            use_dc = True
        elif row["recommended_action"] == "include_as_upgrade":
            bus0_dc = str(row["snap_dc_bus0"]) if pd.notna(row["snap_dc_bus0"]) else ""
            bus1_dc = str(row["snap_dc_bus1"]) if pd.notna(row["snap_dc_bus1"]) else ""
            use_dc = bool(bus0_dc and bus1_dc and bus0_dc != bus1_dc)

        if use_dc:
            bus0 = str(row["snap_dc_bus0"]) if pd.notna(row["snap_dc_bus0"]) else ""
            bus1 = str(row["snap_dc_bus1"]) if pd.notna(row["snap_dc_bus1"]) else ""
            lat0, lon0 = row["snap_dc_lat0"], row["snap_dc_lon0"]
            lat1, lon1 = row["snap_dc_lat1"], row["snap_dc_lon1"]
            link_model = "tyndp_reuse_dc_terminals"
        else:
            bus0 = str(row["snap_ac_bus0"]) if pd.notna(row["snap_ac_bus0"]) else ""
            bus1 = str(row["snap_ac_bus1"]) if pd.notna(row["snap_ac_bus1"]) else ""
            lat0, lon0 = row["snap_ac_lat0"], row["snap_ac_lon0"]
            lat1, lon1 = row["snap_ac_lat1"], row["snap_ac_lon1"]
            link_model = "tyndp_direct_ac"

        if not bus0 or not bus1 or bus0 == bus1:
            continue

        length_m = pd.to_numeric(pd.Series([row["length_m"]]), errors="coerce").iloc[0]
        if not np.isfinite(length_m) or length_m <= 0:
            lat0 = pd.to_numeric(pd.Series([lat0]), errors="coerce").iloc[0]
            lon0 = pd.to_numeric(pd.Series([lon0]), errors="coerce").iloc[0]
            lat1 = pd.to_numeric(pd.Series([lat1]), errors="coerce").iloc[0]
            lon1 = pd.to_numeric(pd.Series([lon1]), errors="coerce").iloc[0]
            if np.isfinite(lat0) and np.isfinite(lon0) and np.isfinite(lat1) and np.isfinite(lon1):
                length_m = float(_haversine_array([lat0], [lon0], [lat1], [lon1])[0] * 1000.0)

        voltage = pd.to_numeric(pd.Series([row["inferred_voltage_selected_kv"]]), errors="coerce").iloc[0]
        p_nom = pd.to_numeric(pd.Series([row["project_p_nom_mw"]]), errors="coerce").iloc[0]

        source_label = _source_label_from_variant(str(row["project_variant"]))
        project_id_safe = _sanitize_tyndp_id(row["project_id"], fallback=f"link_{i}")
        build_year = pd.to_numeric(pd.Series([row["build_year"]]), errors="coerce").astype("Int64").iloc[0]
        tags = (
            f"tyndp_project_id={row['project_id']};"
            f"build_year={build_year if pd.notna(build_year) else ''};"
            f"status={row['project_status']};"
            f"recommended_action={row['recommended_action']};"
            f"detailed_recommendation={row['detailed_recommendation']};"
            f"voltage_source={row['inferred_voltage_source']}"
        )

        rows.append(
            {
                "link_id": f"{source_label}_link_{project_id_safe}",
                "bus0": bus0,
                "bus1": bus1,
                "voltage": float(voltage) if np.isfinite(voltage) else np.nan,
                "p_nom": float(p_nom) if np.isfinite(p_nom) else np.nan,
                "length": float(length_m) if np.isfinite(length_m) else np.nan,
                "underground": _bool_to_tf(row["underground_bool"]),
                "under_construction": "f",
                "tags": tags,
                "geometry": _build_tyndp_linestring(row["x0"], row["y0"], row["x1"], row["y1"]),
                "grid_source": source_label,
                "carrier": "HVDC",
                "link_model": link_model,
            }
        )

    return pd.DataFrame(rows)


def integrate_tyndp2020_projects(
    buses: pd.DataFrame,
    lines: pd.DataFrame,
    links: pd.DataFrame,
    *,
    base_data: str | Path,
    target_year: int,
    base_snapshot_year: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_data = Path(base_data)

    buses_prepped = tyndp2020.prep_buses(buses)
    lines_prepped = tyndp2020.prep_lines(lines)
    links_prepped = tyndp2020.prep_links(links)

    ac_buses = buses_prepped.loc[~buses_prepped["dc_bool"]].copy()
    dc_buses = buses_prepped.loc[buses_prepped["dc_bool"]].copy()

    ac_snapper = tyndp2020.build_bus_snapper(ac_buses)
    dc_snapper = _maybe_build_bus_snapper(dc_buses)

    line_lookup = tyndp2020.build_line_lookup(lines_prepped)
    line_templates = tyndp2020.build_line_parameter_templates(lines_prepped)
    link_pair_lookup, link_country_pair_lookup, global_link_voltage_mode = tyndp2020.build_link_lookup(
        links_prepped, buses_prepped
    )

    new_lines = tyndp2020.read_tyndp_line_projects(
        _resolve_tyndp_dataset_path(base_data, tyndp2020.TYNDP_DATASETS["new_lines"]),
        dataset="new_lines",
    )
    upgraded_lines = tyndp2020.read_tyndp_line_projects(
        _resolve_tyndp_dataset_path(base_data, tyndp2020.TYNDP_DATASETS["upgraded_lines"]),
        dataset="upgraded_lines",
    )
    new_links = tyndp2020.read_tyndp_link_projects(
        _resolve_tyndp_dataset_path(base_data, tyndp2020.TYNDP_DATASETS["new_links"]),
        dataset="new_links",
    )
    upgraded_links = tyndp2020.read_tyndp_link_projects(
        _resolve_tyndp_dataset_path(base_data, tyndp2020.TYNDP_DATASETS["upgraded_links"]),
        dataset="upgraded_links",
    )

    diag_lines = pd.concat(
        [
            tyndp2020.diagnose_line_projects(
                new_lines,
                ac_snapper=ac_snapper,
                line_lookup=line_lookup,
                line_templates=line_templates,
                target_year=target_year,
                base_snapshot_year=base_snapshot_year,
            ),
            tyndp2020.diagnose_line_projects(
                upgraded_lines,
                ac_snapper=ac_snapper,
                line_lookup=line_lookup,
                line_templates=line_templates,
                target_year=target_year,
                base_snapshot_year=base_snapshot_year,
            ),
        ],
        ignore_index=True,
        sort=False,
    )

    diag_links = pd.concat(
        [
            tyndp2020.diagnose_link_projects(
                new_links,
                dc_snapper=dc_snapper if dc_snapper is not None else ac_snapper,
                ac_snapper=ac_snapper,
                link_pair_lookup=link_pair_lookup,
                link_country_pair_lookup=link_country_pair_lookup,
                global_link_voltage_mode=global_link_voltage_mode,
                target_year=target_year,
                base_snapshot_year=base_snapshot_year,
            ),
            tyndp2020.diagnose_link_projects(
                upgraded_links,
                dc_snapper=dc_snapper if dc_snapper is not None else ac_snapper,
                ac_snapper=ac_snapper,
                link_pair_lookup=link_pair_lookup,
                link_country_pair_lookup=link_country_pair_lookup,
                global_link_voltage_mode=global_link_voltage_mode,
                target_year=target_year,
                base_snapshot_year=base_snapshot_year,
            ),
        ],
        ignore_index=True,
        sort=False,
    )
    hub_links = tyndp2020.hub_equivalent_links(diag_links)
    if not hub_links.empty:
        diag_links = pd.concat([diag_links, hub_links], ignore_index=True, sort=False)

    lines_added = _build_tyndp_line_assets(diag_lines, buses_prepped)
    links_added = _build_tyndp_link_assets(diag_links)

    lines_base = _ensure_grid_source(lines, default_source=GRID_SOURCE_BASE)
    links_base = _ensure_grid_source(links, default_source=GRID_SOURCE_BASE)

    if not lines_added.empty:
        lines_all = pd.concat([lines_base, lines_added], ignore_index=True, sort=False)
    else:
        lines_all = lines_base

    if not links_added.empty:
        links_all = pd.concat([links_base, links_added], ignore_index=True, sort=False)
    else:
        links_all = links_base

    return lines_all.reset_index(drop=True), links_all.reset_index(drop=True)


# ============================================================
# 380-kV equivalent simplification
# ============================================================
def simplify_network_to_380_equivalent(
    buses0: pd.DataFrame,
    lines: pd.DataFrame,
    links: pd.DataFrame,
    converters: pd.DataFrame,
    transformers: pd.DataFrame,
    plants_assigned: pd.DataFrame,
    *,
    rescale_impedances: bool = False,
) -> dict[str, Any]:
    """
    CSV-native approximation of PyPSA-Eur's 380-kV simplification.

    For AC buses within the same synchronous area:
      - lower-voltage buses are mapped via domestic transformers to representative higher-voltage buses
      - internal AC lines of a synchronous area are mapped onto a single 380-kV layer
      - transformers that collapse to self-maps disappear
    """
    B = buses0.copy()
    L = _prep_lines(lines)
    T = _prep_transformers(transformers)
    LK = _prep_edge_table(links, "link_id")
    CV = _prep_edge_table(converters, "converter_id")
    P = plants_assigned.copy()
    P["assigned_bus"] = P["assigned_bus"].astype(str)

    bus_country = B.set_index("bus_id")["country"]
    bus_dc = B.set_index("bus_id")["dc_bool"]
    bus_sync = B.set_index("bus_id")["sync_area"]
    bus_voltage = B.set_index("bus_id")["voltage"]

    T["country0"] = T["bus0"].map(bus_country)
    T["country1"] = T["bus1"].map(bus_country)
    T["dc0"] = T["bus0"].map(bus_dc)
    T["dc1"] = T["bus1"].map(bus_dc)
    T["sync0"] = T["bus0"].map(bus_sync)
    T["sync1"] = T["bus1"].map(bus_sync)
    T["v0"] = T["bus0"].map(bus_voltage)
    T["v1"] = T["bus1"].map(bus_voltage)

    # Only domestic AC transformers inside the same synchronous area participate
    # in the single-layer simplification.
    tsel = T[
        T["country0"].notna()
        & T["country0"].eq(T["country1"])
        & T["sync0"].notna()
        & T["sync0"].eq(T["sync1"])
        & T["dc0"].eq(False)
        & T["dc1"].eq(False)
    ].copy()

    if not tsel.empty:
        drop_bus = np.where(tsel["v0"].fillna(-1) <= tsel["v1"].fillna(-1), tsel["bus0"], tsel["bus1"])
        keep_bus = np.where(tsel["v0"].fillna(-1) <= tsel["v1"].fillna(-1), tsel["bus1"], tsel["bus0"])
        trafo_map = pd.Series(keep_bus, index=pd.Index(drop_bus, dtype="object")).astype(str)
        trafo_map = trafo_map[~trafo_map.index.duplicated(keep="first")]
        trafo_map = _resolve_mapping_once(trafo_map)
    else:
        trafo_map = pd.Series(dtype=object)

    bus_ids_380 = B["bus_id"].astype(str).to_numpy(copy=True)
    busmap_380 = pd.Series(
        bus_ids_380.copy(),
        index=pd.Index(bus_ids_380.copy(), dtype="object"),
        dtype="object",
    )
    intersect = busmap_380.index.intersection(trafo_map.index)
    busmap_380.loc[intersect] = trafo_map.loc[intersect]
    busmap_380 = _resolve_mapping_once(busmap_380)

    B["bus_id_380"] = B["bus_id"].map(busmap_380).fillna(B["bus_id"])

    def mode(s: pd.Series):
        s = s.dropna()
        return s.value_counts().idxmax() if len(s) else np.nan

    buses_380 = (
        B.groupby("bus_id_380", as_index=False)
        .agg(
            lat=("lat", "mean"),
            lon=("lon", "mean"),
            country=("country", mode),
            sync_area=("sync_area", mode),
            fixed_island=("fixed_island", mode),
            dc_bool=("dc_bool", "first"),
            voltage_max_orig=("voltage", "max"),
            voltage_min_orig=("voltage", "min"),
            n_buses_merged=("bus_id", "count"),
        )
        .rename(columns={"bus_id_380": "bus_id"})
    )

    buses_380["voltage"] = np.where(
        ~buses_380["dc_bool"],
        380,
        buses_380["voltage_max_orig"],
    ).astype(int)
    buses_380["dc"] = np.where(buses_380["dc_bool"], "t", "f")

    # Aggregation must retain the original topological assignment; applying a
    # longitude boundary to the aggregated centroids would reintroduce the bug.
    buses_380 = add_sync_area_to_buses(
        buses_380,
        override_bus_to_area=buses_380.set_index("bus_id")["sync_area"].to_dict(),
    )
    buses_380_idx = buses_380.set_index("bus_id")

    # -----------------------------
    # Lines
    # -----------------------------
    L["bus0"] = L["bus0"].map(busmap_380).fillna(L["bus0"])
    L["bus1"] = L["bus1"].map(busmap_380).fillna(L["bus1"])
    L = L.dropna(subset=["bus0", "bus1"]).copy()
    L = L[L["bus0"] != L["bus1"]].copy()

    L["sync0"] = L["bus0"].map(buses_380_idx["sync_area"])
    L["sync1"] = L["bus1"].map(buses_380_idx["sync_area"])
    L["dc0"] = L["bus0"].map(buses_380_idx["dc_bool"])
    L["dc1"] = L["bus1"].map(buses_380_idx["dc_bool"])

    # keep only AC branches in the line table
    L = L[L["dc0"].eq(False) & L["dc1"].eq(False)].copy()

    # Lift internal AC branches of the same synchronous area to the common
    # 380-kV representation.
    lift = L["sync0"].notna() & L["sync0"].eq(L["sync1"])
    if rescale_impedances:
        original_voltage = pd.to_numeric(L["voltage"], errors="coerce")
        if (lift & (~np.isfinite(original_voltage) | (original_voltage <= 0))).any():
            raise ValueError("380-kV impedance conversion requires positive original line voltages")
        factor = (380.0 / original_voltage).pow(2).where(lift, 1.0)
        L["voltage_original_kv"] = original_voltage
        for column in ("r", "x"):
            L[column] = pd.to_numeric(L[column], errors="coerce") * factor
        if "b" in L:
            L["b"] = pd.to_numeric(L["b"], errors="coerce") / factor
    L["voltage"] = np.where(
        lift,
        380,
        pd.to_numeric(L["voltage"], errors="coerce").fillna(380),
    )

    L = L.drop(columns=[c for c in ["sync0", "sync1", "dc0", "dc1"] if c in L.columns])

    # -----------------------------
    # Transformers
    # -----------------------------
    T["bus0"] = T["bus0"].map(busmap_380).fillna(T["bus0"])
    T["bus1"] = T["bus1"].map(busmap_380).fillna(T["bus1"])
    T = T.dropna(subset=["bus0", "bus1"]).copy()
    T = T[T["bus0"] != T["bus1"]].copy()

    # -----------------------------
    # Links / Converter
    # -----------------------------
    for D in [LK, CV]:
        D["bus0"] = D["bus0"].map(busmap_380).fillna(D["bus0"])
        D["bus1"] = D["bus1"].map(busmap_380).fillna(D["bus1"])
        D.dropna(subset=["bus0", "bus1"], inplace=True)
        D.drop(D.index[D["bus0"].eq(D["bus1"])], inplace=True)

    # -----------------------------
    # Plants
    # -----------------------------
    P["assigned_bus_380"] = P["assigned_bus"].map(busmap_380).fillna(P["assigned_bus"])

    # Derive AC sub-networks for all synchronous areas. CESA keeps the historical
    # `sn_*` naming, external areas get area-specific prefixes when they are not collapsed.
    buses_380 = _fill_missing_ac_sub_networks(buses_380, L)

    return {
        "busmap_380": busmap_380.rename("bus_id_380"),
        "buses": buses_380,
        "lines": L.reset_index(drop=True),
        "links": LK.reset_index(drop=True),
        "converters": CV.reset_index(drop=True),
        "transformers": T.reset_index(drop=True),
        "plants": P.reset_index(drop=True),
    }


# ============================================================
# nominal capacity (s nom) imputation
# ============================================================
def impute_zero_s_nom_by_country_voltage(
    lines: pd.DataFrame,
    buses0: pd.DataFrame,
    *,
    s_nom_col: str = "s_nom",
    voltage_col: str = "voltage",
) -> pd.DataFrame:
    """
    Impute lines with s_nom <= 0 (or NaN) by median of (country, voltage).

    Country for a line:
      - if both endpoints are in same country -> that country
      - else cross-border:
          * average of both country-voltage medians, if available
          * else one side's country-voltage median
          * else voltage-level median
          * else global positive median
    """
    L = lines.copy()

    # -----------------------------
    # Make function idempotent
    # -----------------------------
    helper_cols = [
        "country0",
        "country1",
        "line_country",
        "s_nom_original",
        "s_nom_imputed",
        "s_nom_impute_source",
    ]
    L = L.drop(columns=[c for c in helper_cols if c in L.columns], errors="ignore")

    for c in [s_nom_col, voltage_col]:
        if c in L.columns:
            L[c] = pd.to_numeric(L[c], errors="coerce")
        else:
            raise KeyError(f"Missing required line column: {c}")

    B = buses0[["bus_id", "country"]].copy()
    B["bus_id"] = B["bus_id"].astype(str)
    B["country"] = B["country"].astype(str)

    L["bus0"] = L["bus0"].astype(str)
    L["bus1"] = L["bus1"].astype(str)

    b0 = B.rename(columns={"bus_id": "bus0", "country": "country0"})
    b1 = B.rename(columns={"bus_id": "bus1", "country": "country1"})
    L = L.merge(b0, on="bus0", how="left").merge(b1, on="bus1", how="left")

    L["line_country"] = np.where(
        L["country0"].notna() & L["country1"].notna() & L["country0"].eq(L["country1"]),
        L["country0"],
        pd.NA,
    )

    positive = L[s_nom_col].notna() & (L[s_nom_col] > 0)

    med_country_voltage = (
        L.loc[positive & L["line_country"].notna()].groupby(["line_country", voltage_col])[s_nom_col].median()
    )

    med_voltage = L.loc[positive].groupby(voltage_col)[s_nom_col].median()
    med_global = float(L.loc[positive, s_nom_col].median()) if positive.any() else np.nan

    L["s_nom_original"] = L[s_nom_col]
    L["s_nom_imputed"] = False
    L["s_nom_impute_source"] = pd.Series(pd.NA, index=L.index, dtype="object")

    need = L[s_nom_col].isna() | (L[s_nom_col] <= 0)

    def _cv(country: str | None, voltage: float | int | None) -> float | None:
        if country is None or pd.isna(country) or pd.isna(voltage):
            return None
        key = (str(country), voltage)
        return float(med_country_voltage.loc[key]) if key in med_country_voltage.index else None

    for i in L.index[need]:
        c0 = L.at[i, "country0"]
        c1 = L.at[i, "country1"]
        v = L.at[i, voltage_col]
        lc = L.at[i, "line_country"]

        fill = None
        source = None

        if pd.notna(lc):
            fill = _cv(str(lc), v)
            source = "country_voltage"
        else:
            m0 = _cv(str(c0), v) if pd.notna(c0) else None
            m1 = _cv(str(c1), v) if pd.notna(c1) else None
            vals = [x for x in [m0, m1] if x is not None and np.isfinite(x)]

            if len(vals) == 2:
                fill = float(np.mean(vals))
                source = "crossborder_mean_country_voltage"
            elif len(vals) == 1:
                fill = float(vals[0])
                source = "crossborder_single_country_voltage"

        if (fill is None or not np.isfinite(fill)) and (v in med_voltage.index):
            fill = float(med_voltage.loc[v])
            source = "voltage"

        if fill is None or not np.isfinite(fill):
            fill = med_global
            source = "global"

        if fill is None or not np.isfinite(fill) or fill <= 0:
            fill = 1.0
            source = "fallback_1mw"

        L.at[i, s_nom_col] = float(fill)
        L.at[i, "s_nom_imputed"] = True
        L.at[i, "s_nom_impute_source"] = source

    return L


# ============================================================
# k allocation by group with country-level generation+load weighting
# ============================================================
def _normalize_positive_series(values: pd.Series) -> pd.Series:
    out = pd.to_numeric(values, errors="coerce").fillna(0.0).astype(float)
    out = out.where(out > 0.0, 0.0)
    total = float(out.sum())
    if total <= 0:
        return pd.Series(0.0, index=out.index, dtype=float)
    return out / total


def _group_generation_weights(
    plants_assigned_s: pd.DataFrame,
    buses_s: pd.DataFrame,
    groups_df: pd.DataFrame,
    *,
    group_cols: Sequence[str],
    plant_bus_col: str = "assigned_bus_380",
) -> pd.Series:
    idx = _group_index_from_frame(groups_df, group_cols)

    if plants_assigned_s.empty:
        return pd.Series(0.0, index=idx, name="generation_mw")

    if plant_bus_col not in plants_assigned_s.columns:
        return pd.Series(0.0, index=idx, name="generation_mw")

    P = plants_assigned_s.copy()
    P[plant_bus_col] = P[plant_bus_col].astype(str)
    P["Capacity"] = pd.to_numeric(P.get("Capacity", 0.0), errors="coerce").fillna(0.0)

    meta_cols = ["bus_id", *group_cols]
    meta = buses_s[meta_cols].copy()
    meta["bus_id"] = meta["bus_id"].astype(str)
    for c in group_cols:
        meta[c] = meta[c].astype(str)

    P = P.merge(meta, left_on=plant_bus_col, right_on="bus_id", how="left")

    if P.empty:
        return pd.Series(0.0, index=idx, name="generation_mw")

    for c in group_cols:
        P[c] = P[c].astype(str)

    g = P.groupby(list(group_cols))["Capacity"].sum()

    out = g.reindex(idx).fillna(0.0).astype(float)
    out.name = "generation_mw"
    return out


def _allocate_k_to_groups_from_generation(
    buses_cluster: pd.DataFrame,
    plants_assigned_s: pd.DataFrame,
    *,
    k_total: int,
    group_cols: Sequence[str],
    plant_bus_col: str = "assigned_bus_380",
    country_load_mean: pd.Series | None = None,
    country_generation_capacity: pd.Series | None = None,
    generation_country_weight: float = 1.0,
    load_country_weight: float = 0.0,
) -> pd.DataFrame:
    if generation_country_weight < 0 or load_country_weight < 0:
        raise ValueError("generation_country_weight and load_country_weight must be non-negative")

    groups = (
        buses_cluster.groupby(list(group_cols))["bus_id"]
        .count()
        .reset_index(name="n_buses")
        .sort_values(list(group_cols))
        .reset_index(drop=True)
    )

    gen_weights = _group_generation_weights(
        plants_assigned_s,
        buses_cluster,
        groups,
        group_cols=group_cols,
        plant_bus_col=plant_bus_col,
    )

    groups["generation_weight_mw"] = gen_weights.values

    if "country" in group_cols:
        country_load = pd.Series(dtype=float) if country_load_mean is None else country_load_mean.copy()
        country_load.index = country_load.index.astype(str)
        country_load = _to_numeric_loose(country_load).fillna(0.0)

        # The country budget fixes the spatial scale before clustering starts.
        # Existing sites only distribute the target-year budget within a country.
        country_generation = groups.groupby("country")["generation_weight_mw"].sum().astype(float)
        if country_generation_capacity is not None:
            countries = country_generation.index
            country_generation = country_generation_capacity.reindex(countries)
            if country_generation.isna().any() or country_load.reindex(countries).isna().any():
                raise ValueError("Missing target-year generation/load weights for clustered countries")
            if not np.isfinite(country_generation).all() or (country_generation < 0).any():
                raise ValueError("Invalid target-year country generation capacities")
            if not np.isfinite(country_load.reindex(countries)).all() or country_load.reindex(countries).lt(0).any():
                raise ValueError("Invalid target-year country load weights")
        country_bus_counts = groups.groupby("country")["n_buses"].sum().astype(float)
        country_load = country_load.reindex(country_generation.index).fillna(0.0).astype(float)

        gen_country_share = _normalize_positive_series(country_generation)
        load_country_share = _normalize_positive_series(country_load)
        bus_country_share = _normalize_positive_series(country_bus_counts)

        combined_country_share = (
            float(generation_country_weight) * gen_country_share + float(load_country_weight) * load_country_share
        )
        combined_country_share = _normalize_positive_series(combined_country_share)
        if float(combined_country_share.sum()) <= 0:
            combined_country_share = bus_country_share

        groups["country_generation_mw"] = groups["country"].map(country_generation).fillna(0.0)
        groups["country_load_mean_mw"] = groups["country"].map(country_load).fillna(0.0)
        groups["country_generation_share"] = groups["country"].map(gen_country_share).fillna(0.0)
        groups["country_load_share"] = groups["country"].map(load_country_share).fillna(0.0)
        groups["country_combined_share"] = groups["country"].map(combined_country_share).fillna(0.0)

        groups["group_share_within_country"] = 0.0
        # Within each country aggregate, plant capacity distributes the assigned
        # clusters over synchronous areas. Bus counts are used only when there is
        # no meaningful generation basis in the input data.
        for idxs in groups.groupby("country").groups.values():
            idxs = list(idxs)
            base = groups.loc[idxs, "generation_weight_mw"].astype(float)
            if float(np.nansum(base.values)) <= 0:
                base = groups.loc[idxs, "n_buses"].astype(float)

            base_share = _normalize_positive_series(pd.Series(base.values, index=groups.index[idxs]))
            groups.loc[idxs, "group_share_within_country"] = base_share.values

        groups["allocation_weight"] = groups["country_combined_share"].astype(float) * groups[
            "group_share_within_country"
        ].astype(float)
    else:
        groups["country_generation_mw"] = 0.0
        groups["country_load_mean_mw"] = 0.0
        groups["country_generation_share"] = 0.0
        groups["country_load_share"] = 0.0
        groups["country_combined_share"] = 0.0
        groups["group_share_within_country"] = 0.0
        groups["allocation_weight"] = gen_weights.values.astype(float)

    weights = groups["allocation_weight"].values.astype(float)
    if np.nansum(weights) <= 0:
        weights = groups["n_buses"].values.astype(float)

    k_alloc = _allocate_integer_budget(
        groups["n_buses"].values,
        k_total=k_total,
        weights=weights,
        min_per_nonempty=1,
    )

    groups["k_group"] = k_alloc
    groups["grouping_mode"] = _grouping_mode_name(group_cols)
    return groups


# ============================================================
# Graph helpers
# ============================================================
def _subset_lines_for_bus_ids(lines: pd.DataFrame, bus_ids: np.ndarray) -> pd.DataFrame:
    ids = set(pd.Index(bus_ids).astype(str))
    L = lines.copy()
    L["bus0"] = L["bus0"].astype(str)
    L["bus1"] = L["bus1"].astype(str)
    return L[L["bus0"].isin(ids) & L["bus1"].isin(ids)].copy()


def _build_unweighted_topology(bus_ids: np.ndarray, lines_g: pd.DataFrame) -> sparse.csr_matrix:
    idx = {bid: i for i, bid in enumerate(pd.Index(bus_ids).astype(str))}
    rows = []
    cols = []
    for u, v in zip(lines_g["bus0"].astype(str).values, lines_g["bus1"].astype(str).values):
        if u in idx and v in idx and u != v:
            i, j = idx[u], idx[v]
            rows.extend([i, j])
            cols.extend([j, i])

    n = len(bus_ids)
    if not rows:
        return sparse.csr_matrix((n, n))

    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    A.sum_duplicates()
    A.data[:] = 1.0
    return A


def _coords_feature_matrix(bg: pd.DataFrame, bus_ids_subset: np.ndarray) -> np.ndarray:
    sub = (
        bg.loc[bg["bus_id"].isin(bus_ids_subset), ["bus_id", "lat", "lon"]]
        .drop_duplicates("bus_id")
        .set_index("bus_id")
        .loc[pd.Index(bus_ids_subset).astype(str)]
    )
    lat = sub["lat"].values.astype(float)
    lon = sub["lon"].values.astype(float)
    lat0 = np.deg2rad(np.nanmean(lat))
    return np.c_[lon * np.cos(lat0), lat]


def _edge_weights(
    lines_g: pd.DataFrame,
    buses_g: pd.DataFrame,
    *,
    similarity: str = "electrical",  # electrical | geographical
    electrical_weight_mode: str = "b",  # b | b*s_nom
) -> pd.DataFrame:
    L = lines_g.copy()
    if L.empty:
        return pd.DataFrame(columns=["bus0", "bus1", "weight"])

    if similarity == "electrical":
        x = pd.to_numeric(L["x"], errors="coerce")
        ok = x.notna() & (x.abs() > 1e-9)
        L = L.loc[ok].copy()
        if L.empty:
            return pd.DataFrame(columns=["bus0", "bus1", "weight"])

        w = 1.0 / np.abs(pd.to_numeric(L["x"], errors="coerce").values.astype(float))
        if electrical_weight_mode == "b*s_nom":
            s = pd.to_numeric(L["s_nom"], errors="coerce").fillna(0.0).values.astype(float)
            w = w * np.maximum(s, 0.0)
        elif electrical_weight_mode != "b":
            raise ValueError("electrical_weight_mode must be 'b' or 'b*s_nom'")

    elif similarity == "geographical":
        bxy = buses_g[["bus_id", "lat", "lon"]].drop_duplicates("bus_id").set_index("bus_id")
        coords0 = bxy.loc[L["bus0"].astype(str), ["lat", "lon"]].values
        coords1 = bxy.loc[L["bus1"].astype(str), ["lat", "lon"]].values
        dist_km = _haversine_array(coords0[:, 0], coords0[:, 1], coords1[:, 0], coords1[:, 1])
        w = 1.0 / np.maximum(dist_km, 1e-3)

    else:
        raise ValueError("similarity must be 'electrical' or 'geographical'")

    out = pd.DataFrame(
        {
            "bus0": L["bus0"].astype(str).values,
            "bus1": L["bus1"].astype(str).values,
            "weight": w.astype(float),
        }
    )
    out["u"] = np.minimum(out["bus0"].values, out["bus1"].values)
    out["v"] = np.maximum(out["bus0"].values, out["bus1"].values)
    out = out.groupby(["u", "v"], as_index=False)["weight"].sum()
    return out.rename(columns={"u": "bus0", "v": "bus1"})


def _build_sparse_weighted_adjacency(bus_ids: np.ndarray, edges: pd.DataFrame) -> sparse.csr_matrix:
    idx = {bid: i for i, bid in enumerate(pd.Index(bus_ids).astype(str))}
    rows = []
    cols = []
    data = []

    for u, v, w in zip(edges["bus0"].astype(str).values, edges["bus1"].astype(str).values, edges["weight"].values):
        if u in idx and v in idx and u != v and np.isfinite(w) and w > 0:
            i, j = idx[u], idx[v]
            rows.extend([i, j])
            cols.extend([j, i])
            data.extend([float(w), float(w)])

    n = len(bus_ids)
    if not rows:
        return sparse.csr_matrix((n, n))

    W = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    W.sum_duplicates()
    return W


def _dense_symmetric_eigenvectors(
    matrix: sparse.spmatrix,
    n_vecs: int,
    *,
    largest: bool,
) -> np.ndarray:
    dense = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    vals, vecs = np.linalg.eigh(dense)
    order = np.argsort(vals)
    if largest:
        order = order[::-1]
    return vecs[:, order[:n_vecs]]


def _safe_symmetric_eigenvectors(
    matrix: sparse.spmatrix,
    n_vecs: int,
    *,
    largest: bool,
    dense_max_n: int = 2500,
) -> np.ndarray:
    """Return selected eigenvectors without SciPy sparse eigensolvers.

    ARPACK and LOBPCG have shown native crashes on some Windows/SciPy builds
    for the larger 256-node reduction. The dense path is safe for the country
    and subnetwork blocks used here; oversized blocks fall back to coordinate
    clustering through the caller's normal exception handling.
    """
    n = int(matrix.shape[0])
    n_vecs = max(1, min(int(n_vecs), max(1, n - 1)))
    if n <= 1:
        return np.ones((n, 1), dtype=float)

    if n > dense_max_n:
        raise ValueError(f"Spectral block with {n} nodes exceeds dense fallback limit ({dense_max_n}).")

    vecs = _dense_symmetric_eigenvectors(matrix, n_vecs, largest=largest)
    if not np.isfinite(vecs).all():
        raise ValueError("Dense eigensolver returned non-finite eigenvectors.")
    return vecs


def _kmeans_labels(
    X: np.ndarray,
    n_clusters: int,
    *,
    random_state: int = 0,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    n = int(X.shape[0])
    k = max(1, min(int(n_clusters), n))
    if n == 0:
        return np.zeros(0, dtype=int)
    if k <= 1:
        return np.zeros(n, dtype=int)
    if n <= k:
        return np.arange(n, dtype=int)

    finite = np.isfinite(X)
    if not finite.all():
        col_means = np.divide(
            np.where(finite, X, 0.0).sum(axis=0),
            finite.sum(axis=0),
            out=np.zeros(X.shape[1], dtype=float),
            where=finite.sum(axis=0) > 0,
        )
        X = np.where(finite, X, col_means)

    rng = np.random.default_rng(random_state)
    first = int(rng.integers(n))
    centers = np.empty((k, X.shape[1]), dtype=float)
    centers[0] = X[first]
    chosen = {first}
    closest = np.sum((X - centers[0]) ** 2, axis=1)
    for j in range(1, k):
        idx = int(np.argmax(closest))
        if closest[idx] <= 0.0 or idx in chosen:
            remaining = [i for i in range(n) if i not in chosen]
            idx = remaining[0]
        centers[j] = X[idx]
        chosen.add(idx)
        closest = np.minimum(closest, np.sum((X - centers[j]) ** 2, axis=1))

    labels = np.full(n, -1, dtype=int)
    for _ in range(max_iter):
        dist2 = np.empty((n, k), dtype=float)
        for j in range(k):
            delta = X - centers[j]
            dist2[:, j] = np.sum(delta * delta, axis=1)

        new_labels = np.argmin(dist2, axis=1).astype(int)
        counts = np.bincount(new_labels, minlength=k)
        empty = np.where(counts == 0)[0]
        if empty.size:
            assigned_dist = dist2[np.arange(n), new_labels]
            for j in empty:
                for idx in np.argsort(assigned_dist)[::-1]:
                    src = new_labels[idx]
                    if counts[src] > 1:
                        counts[src] -= 1
                        new_labels[idx] = int(j)
                        counts[j] += 1
                        assigned_dist[idx] = 0.0
                        break

        new_centers = centers.copy()
        for j in range(k):
            members = X[new_labels == j]
            if len(members):
                new_centers[j] = members.mean(axis=0)

        movement = float(np.max(np.sum((new_centers - centers) ** 2, axis=1)))
        if np.array_equal(labels, new_labels) and movement <= tol:
            labels = new_labels
            centers = new_centers
            break
        labels = new_labels
        centers = new_centers

    return labels


def _spectral_labels(W: sparse.csr_matrix, k: int, *, random_state: int = 0) -> np.ndarray:
    n = W.shape[0]
    if k <= 1 or n <= 1:
        return np.zeros(n, dtype=int)
    if n <= k:
        return np.arange(n, dtype=int)

    d = np.asarray(W.sum(axis=1)).ravel()
    d = np.maximum(d, 1e-12)
    D_inv_sqrt = sparse.diags(1.0 / np.sqrt(d))
    Lsym = sparse.eye(n, format="csr") - D_inv_sqrt @ W @ D_inv_sqrt

    nev = min(k, n - 1)
    vecs = _safe_symmetric_eigenvectors(
        Lsym,
        n_vecs=nev,
        largest=False,
    )
    rn = np.linalg.norm(vecs, axis=1)
    rn[rn == 0] = 1.0
    X = vecs / rn[:, None]
    return _kmeans_labels(X, n_clusters=k, random_state=random_state)


def _build_dc_susceptance_laplacian(
    bus_ids: np.ndarray,
    lines_g: pd.DataFrame,
) -> sparse.csr_matrix:
    """
    Build DC susceptance Laplacian Bbus for one connected AC component.

    Uses:
        b_ij = 1 / |x| (Xiong bundle reactance already includes circuits)
    and then
        Bbus = diag(sum b_ij) - W

    Notes
    -----
    - This is intentionally based on susceptance only, not s_nom.
    - For the intended 'effective reactance distance' backend, this is the
      cleanest DC analogue to an admittance-based electrical proximity.
    """
    ids = pd.Index(bus_ids).astype(str)
    idx = {bid: i for i, bid in enumerate(ids)}

    L = lines_g.copy()
    L["bus0"] = L["bus0"].astype(str)
    L["bus1"] = L["bus1"].astype(str)

    x = pd.to_numeric(L["x"], errors="coerce")
    ok = x.notna() & (x.abs() > 1e-9)
    L = L.loc[ok].copy()

    if L.empty:
        return sparse.csr_matrix((len(ids), len(ids)))

    xabs = np.abs(pd.to_numeric(L["x"], errors="coerce").values.astype(float))
    bij = 1.0 / xabs

    rows = []
    cols = []
    data = []

    for u, v, b in zip(L["bus0"].values, L["bus1"].values, bij):
        if u in idx and v in idx and u != v and np.isfinite(b) and b > 0:
            i, j = idx[u], idx[v]
            rows.extend([i, j])
            cols.extend([j, i])
            data.extend([float(b), float(b)])

    n = len(ids)
    if not rows:
        return sparse.csr_matrix((n, n))

    W = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    W.sum_duplicates()

    d = np.asarray(W.sum(axis=1)).ravel()
    Bbus = sparse.diags(d) - W
    return Bbus.tocsr()


def _effective_reactance_distance_dense(
    bus_ids: np.ndarray,
    lines_g: pd.DataFrame,
) -> np.ndarray:
    """
    Pairwise DC effective-reactance distance matrix for one connected component.

    For a connected weighted graph with Laplacian L = Bbus,
    the distance is

        d_ij = L^+_ii + L^+_jj - 2 L^+_ij

    where L^+ is the Moore-Penrose pseudoinverse.

    Returns
    -------
    D : (n, n) ndarray
        Symmetric nonnegative distance matrix with zeros on the diagonal.
    """
    n = len(bus_ids)
    if n <= 1:
        return np.zeros((n, n), dtype=float)

    Bbus = _build_dc_susceptance_laplacian(bus_ids, lines_g)

    if Bbus.nnz == 0:
        return np.zeros((n, n), dtype=float)

    # exact dense pseudoinverse; acceptable because we apply it component-wise
    Ldense = Bbus.toarray().astype(float)
    Ldag = np.linalg.pinv(Ldense, hermitian=True)

    diag = np.diag(Ldag)
    D = diag[:, None] + diag[None, :] - 2.0 * Ldag
    D = np.maximum(D, 0.0)

    # symmetrize numerically + clean diagonal
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return D


def _distance_matrix_to_similarity_edges(
    bus_ids: np.ndarray,
    D: np.ndarray,
    *,
    k_nearest: int | None = 12,
    kernel: str = "exp",  # "exp" | "reciprocal"
    tau_scale: float = 1.0,
) -> pd.DataFrame:
    """
    Convert a dense pairwise distance matrix into a sparse similarity edge list.

    Similarity:
        exp(-d/tau)     if kernel == "exp"
        1/(eps + d)     if kernel == "reciprocal"

    Sparsification:
        keep k nearest neighbours per node (if k_nearest is not None)

    Returns
    -------
    DataFrame with columns: bus0, bus1, weight
    """
    ids = pd.Index(bus_ids).astype(str)
    n = len(ids)

    if n <= 1:
        return pd.DataFrame(columns=["bus0", "bus1", "weight"])

    D = np.asarray(D, dtype=float).copy()
    D[~np.isfinite(D)] = np.inf
    np.fill_diagonal(D, np.inf)

    pos = D[np.isfinite(D)]
    pos = pos[pos > 0]

    if pos.size == 0:
        return pd.DataFrame(columns=["bus0", "bus1", "weight"])

    tau = float(np.median(pos)) * float(tau_scale)
    if not np.isfinite(tau) or tau <= 0:
        tau = 1.0

    if kernel == "exp":
        S = np.exp(-D / tau)
    elif kernel == "reciprocal":
        S = 1.0 / np.maximum(D, 1e-9)
    else:
        raise ValueError("kernel must be 'exp' or 'reciprocal'")

    S[~np.isfinite(S)] = 0.0
    np.fill_diagonal(S, 0.0)

    if k_nearest is None or k_nearest >= n - 1:
        keep = np.ones_like(S, dtype=bool)
        np.fill_diagonal(keep, False)
    else:
        # Effective-reactance distances are dense by construction. Keeping only a
        # symmetric nearest-neighbour graph retains electrical proximity without
        # letting very weak long-range similarities dominate the spectral step.
        keep = np.zeros_like(S, dtype=bool)
        kk = max(1, int(k_nearest))
        for i in range(n):
            order = np.argsort(D[i, :])
            nbrs = [j for j in order[:kk] if np.isfinite(D[i, j])]
            keep[i, nbrs] = True

        # symmetrize neighbourhood
        keep = keep | keep.T

    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            if keep[i, j] and S[i, j] > 0:
                rows.append((ids[i], ids[j], float(S[i, j])))

    if not rows:
        return pd.DataFrame(columns=["bus0", "bus1", "weight"])

    return pd.DataFrame(rows, columns=["bus0", "bus1", "weight"])


def _similarity_edges_for_component(
    bus_ids_c: np.ndarray,
    lines_c: pd.DataFrame,
    buses_c: pd.DataFrame,
    *,
    similarity: str,
    electrical_weight_mode: str = "b",
    effrx_k_nearest: int | None = 12,
    effrx_kernel: str = "exp",
    effrx_tau_scale: float = 1.0,
) -> pd.DataFrame:
    """
    Unified similarity-edge builder for one connected component.

    Supported similarity modes:
      - "electrical"
      - "geographical"
      - "dc_effective_reactance"
    """
    if similarity in {"electrical", "geographical"}:
        return _edge_weights(
            lines_c,
            buses_c[["bus_id", "lat", "lon"]],
            similarity=similarity,
            electrical_weight_mode=electrical_weight_mode,
        )

    if similarity == "dc_effective_reactance":
        # This backend uses the DC Laplacian as a network-distance model first
        # and converts distances to graph similarities only afterwards.
        D = _effective_reactance_distance_dense(bus_ids_c, lines_c)
        return _distance_matrix_to_similarity_edges(
            bus_ids_c,
            D,
            k_nearest=effrx_k_nearest,
            kernel=effrx_kernel,
            tau_scale=effrx_tau_scale,
        )

    raise ValueError("similarity must be one of 'electrical', 'geographical', 'dc_effective_reactance'")


# ============================================================
# Clustering methods
# ============================================================


def cluster_electrical_spectral(
    buses_s: pd.DataFrame,
    lines_s: pd.DataFrame,
    *,
    k_by_group: dict[tuple[str, ...], int],
    group_cols: Sequence[str],
    similarity: str = "electrical",  # electrical | geographical | dc_effective_reactance
    electrical_weight_mode: str = "b",
    effrx_k_nearest: int | None = 12,
    effrx_kernel: str = "exp",
    effrx_tau_scale: float = 1.0,
    random_state: int = 0,
) -> pd.Series:
    out = pd.Series(index=buses_s.index, dtype="object")

    for gkey_raw, bg in buses_s.groupby(list(group_cols)):
        gkey = _group_key_to_str_tuple(gkey_raw)
        glabel = _group_key_to_label(gkey)

        bus_ids_all = bg["bus_id"].astype(str).values
        k_group = int(k_by_group.get(gkey, 1))
        k_group = max(1, min(k_group, len(bus_ids_all)))

        lg = _subset_lines_for_bus_ids(lines_s, bus_ids_all)
        A = _build_unweighted_topology(bus_ids_all, lg)
        n_comp, labels_cc = connected_components(A, directed=False, return_labels=True)
        comp_sizes = np.bincount(labels_cc, minlength=n_comp)
        k_by_comp = _allocate_k_across_components(comp_sizes, k_group)

        for c in range(n_comp):
            idx_c = np.where(labels_cc == c)[0]
            bus_ids_c = bus_ids_all[idx_c]
            if len(idx_c) == 0:
                continue

            k_c = int(k_by_comp[c])
            if len(idx_c) <= 1 or k_c <= 1:
                lab = np.zeros(len(idx_c), dtype=int)
            else:
                lgc = _subset_lines_for_bus_ids(lg, bus_ids_c)

                edges_c = _similarity_edges_for_component(
                    bus_ids_c,
                    lgc,
                    bg.loc[bg["bus_id"].isin(bus_ids_c)],
                    similarity=similarity,
                    electrical_weight_mode=electrical_weight_mode,
                    effrx_k_nearest=effrx_k_nearest,
                    effrx_kernel=effrx_kernel,
                    effrx_tau_scale=effrx_tau_scale,
                )

                Wc = _build_sparse_weighted_adjacency(bus_ids_c, edges_c)

                if Wc.nnz == 0:
                    Xc = _coords_feature_matrix(bg, bus_ids_c)
                    lab = _kmeans_labels(
                        Xc,
                        n_clusters=min(k_c, len(bus_ids_c)),
                        random_state=random_state,
                    )
                else:
                    try:
                        lab = _spectral_labels(Wc, k=k_c, random_state=random_state)
                    except Exception:
                        Xc = _coords_feature_matrix(bg, bus_ids_c)
                        lab = _kmeans_labels(
                            Xc,
                            n_clusters=min(k_c, len(bus_ids_c)),
                            random_state=random_state,
                        )

            for local in np.unique(lab):
                members = bus_ids_c[lab == local]
                rows = bg.index[bg["bus_id"].isin(members)]
                out.loc[rows] = f"cl_ac_{glabel}_spec_{c}_{int(local)}"

    return out


def cluster_modern(
    buses_s,
    lines_s,
    *,
    k_by_group,
    group_cols,
    method,
    res_profiles=None,
    hybrid_electrical_weight=0.5,
    spectral_tau_scale=1.0,
    all_ac_bus_ids=None,
):
    """Apply the new methods within connected country/component groups."""
    components = []
    for key, bg in buses_s.groupby(list(group_cols), dropna=False):
        key = _group_key_to_str_tuple(key)
        ids = bg.bus_id.astype(str).to_numpy()
        topology = _build_unweighted_topology(ids, _subset_lines_for_bus_ids(lines_s, ids))
        count, labels = connected_components(topology, directed=False)
        budgets = _allocate_k_across_components(np.bincount(labels, minlength=count), k_by_group.get(key, 1))
        for component in range(count):
            positions = np.flatnonzero(labels == component)
            components.append(
                (key, component, ids[positions].tolist(), topology[positions][:, positions], int(budgets[component]))
            )
    groups = [item[2] for item in components]
    grams = [None] * len(groups)
    if method in RES_METHODS:
        if not res_profiles:
            raise ValueError(f"{method} requires res_profiles settings")
        active = [i for i, item in enumerate(components) if 1 < item[4] < len(item[2])]
        if active:
            required_ids = {bus for i in active for bus in groups[i]}
            region_column = "profile_region" if "profile_region" in buses_s else "country"
            regions = set(buses_s.loc[buses_s.bus_id.astype(str).isin(required_ids), region_column])
            feature_buses = buses_s.loc[buses_s[region_column].isin(regions)]
            computed = build_res_grams(feature_buses, [groups[i] for i in active], res_profiles)
            for index, gram in zip(active, computed):
                grams[index] = gram
    out = pd.Series(index=buses_s.index, dtype="object")
    for (key, component, ids, topology, budget), gram in zip(components, grams):
        budget = max(1, min(budget, len(ids)))
        if budget == 1:
            labels = np.zeros(len(ids), dtype=int)
        elif budget == len(ids):
            labels = np.arange(len(ids))
        elif method == "cnm_admittance":
            labels = cnm_admittance_labels(ids, _subset_lines_for_bus_ids(lines_s, ids), budget)
        else:
            if method in {"hybrid_ward", "hybrid_spectral"}:
                gram = hybrid_gram(
                    gram,
                    electrical_feature_gram(all_ac_bus_ids or buses_s.bus_id.astype(str).tolist(), lines_s, ids),
                    hybrid_electrical_weight,
                )
            if method in {"res_spectral", "hybrid_spectral"}:
                affinity = feature_affinity(gram, topology, tau_scale=spectral_tau_scale)
                # Use the safe dense eigensolver, without a geographic fallback.
                labels = connected_spectral_partition(_spectral_labels(affinity, budget), affinity, budget)
            else:
                labels = ward_labels(gram, topology, budget)
        mapping = {
            bus: f"cl_ac_{_group_key_to_label(key)}_{method}_{component}_{label}" for bus, label in zip(ids, labels)
        }
        rows = buses_s.bus_id.astype(str).isin(ids)
        out.loc[rows] = buses_s.loc[rows, "bus_id"].astype(str).map(mapping)
    return out


# ============================================================
# Line aggregation
# ============================================================
def _aggregate_lines_line_equivalent(lines_work: pd.DataFrame) -> pd.DataFrame:
    L = lines_work.copy()

    for col in ["r", "x", "b", "s_nom", "circuits", "length", "voltage"]:
        if col in L.columns:
            L[col] = pd.to_numeric(L[col], errors="coerce")

    u = np.minimum(L["bus0_red"].values, L["bus1_red"].values)
    v = np.maximum(L["bus0_red"].values, L["bus1_red"].values)
    L["u"], L["v"] = u, v

    mask = L["r"].notna() & L["x"].notna() & ~((L["r"] == 0) & (L["x"] == 0))
    y = np.full(len(L), np.nan + 1j * np.nan, dtype=complex)
    y[mask.values] = 1.0 / (L.loc[mask, "r"].values + 1j * L.loc[mask, "x"].values)
    L["y_real"], L["y_imag"] = np.real(y), np.imag(y)

    def wmean(a: pd.Series, w: np.ndarray):
        a = a.values.astype(float)
        m = np.isfinite(a) & np.isfinite(w) & (w > 0)
        return float(np.sum(a[m] * w[m]) / np.sum(w[m])) if np.any(m) else np.nan

    agg_kwargs = dict(
        s_nom=("s_nom", "sum"),
        circuits=("circuits", "sum"),
        b=("b", "sum"),
        y_real=("y_real", "sum"),
        y_imag=("y_imag", "sum"),
        n_lines=("line_id", "count"),
        n_lines_imputed=("s_nom_imputed", "sum"),
        length=("length", lambda s: wmean(s, L.loc[s.index, "s_nom"].fillna(1.0).values)),
    )
    if "grid_source" in L.columns:
        agg_kwargs["grid_source"] = ("grid_source", _unique_sorted_join)

    lines_red = L.groupby(["u", "v", "voltage"], as_index=False).agg(**agg_kwargs)

    ysum = lines_red["y_real"].values + 1j * lines_red["y_imag"].values
    zeq = np.where(np.abs(ysum) > 0, 1.0 / ysum, np.nan + 1j * np.nan)
    lines_red["r_eq"], lines_red["x_eq"] = np.real(zeq), np.imag(zeq)
    lines_red["line_id"] = [f"eq_{i}" for i in range(len(lines_red))]

    cols = [
        "line_id",
        "u",
        "v",
        "voltage",
        "s_nom",
        "circuits",
        "r_eq",
        "x_eq",
        "b",
        "length",
        "n_lines",
        "n_lines_imputed",
    ]
    if "grid_source" in lines_red.columns:
        cols.append("grid_source")
    return lines_red[cols]


def _aggregate_lines_location_based(
    lines_work: pd.DataFrame,
    buses_red: pd.DataFrame,
    *,
    length_factor: float = 1.0,
) -> pd.DataFrame:
    L = lines_work.copy()
    B = buses_red[["bus_id", "lat", "lon"]].copy().set_index("bus_id")

    for col in ["r", "x", "b", "s_nom", "circuits", "length", "voltage"]:
        if col in L.columns:
            L[col] = pd.to_numeric(L[col], errors="coerce")

    u = np.minimum(L["bus0_red"].values, L["bus1_red"].values)
    v = np.maximum(L["bus0_red"].values, L["bus1_red"].values)
    L["u"], L["v"] = u, v

    len0 = pd.to_numeric(L["length"], errors="coerce").astype(float).values
    len0 = np.where(np.isfinite(len0) & (len0 > 1e-6), len0, np.nan)

    # Sum bundle admittances at a common relocated length, in raw Xiong metres.
    impedance = L["r"].to_numpy(dtype=float) + 1j * L["x"].to_numpy(dtype=float)
    if np.any(~np.isfinite(impedance) | (np.abs(impedance) == 0) | ~np.isfinite(len0)):
        raise ValueError("location-based aggregation requires finite impedance and positive length")
    admittance_per_inverse_length = len0 / impedance
    L["y_spec_real"] = np.real(admittance_per_inverse_length)
    L["y_spec_imag"] = np.imag(admittance_per_inverse_length)
    L["b_spec"] = pd.to_numeric(L["b"], errors="coerce").astype(float).values / len0

    agg_kwargs = dict(
        s_nom=("s_nom", "sum"),
        circuits=("circuits", "sum"),
        n_lines=("line_id", "count"),
        n_lines_imputed=("s_nom_imputed", "sum"),
        y_spec_real=("y_spec_real", "sum"),
        y_spec_imag=("y_spec_imag", "sum"),
        b_spec=("b_spec", "sum"),
    )
    if "grid_source" in L.columns:
        agg_kwargs["grid_source"] = ("grid_source", _unique_sorted_join)

    grouped = L.groupby(["u", "v", "voltage"], as_index=False).agg(**agg_kwargs)

    coords_u = B.loc[grouped["u"].values, ["lat", "lon"]].values
    coords_v = B.loc[grouped["v"].values, ["lat", "lon"]].values
    new_len = (
        _haversine_array(coords_u[:, 0], coords_u[:, 1], coords_v[:, 0], coords_v[:, 1]) * 1000.0 * float(length_factor)
    )
    if np.any(new_len <= 0) or not np.isfinite(new_len).all():
        raise ValueError("relocated line length must be finite and positive")

    grouped["length"] = new_len
    zeq = new_len / (grouped["y_spec_real"].to_numpy() + 1j * grouped["y_spec_imag"].to_numpy())
    grouped["r_eq"], grouped["x_eq"] = np.real(zeq), np.imag(zeq)
    grouped["b"] = grouped["b_spec"] * grouped["length"]
    grouped["line_id"] = [f"loc_{i}" for i in range(len(grouped))]

    cols = [
        "line_id",
        "u",
        "v",
        "voltage",
        "s_nom",
        "circuits",
        "r_eq",
        "x_eq",
        "b",
        "length",
        "n_lines",
        "n_lines_imputed",
    ]
    if "grid_source" in grouped.columns:
        cols.append("grid_source")
    return grouped[cols]


def _weighted_mean(values: pd.Series, weights: pd.Series | np.ndarray | None = None) -> float:
    x = pd.to_numeric(values, errors="coerce").astype(float)
    if weights is None:
        x = x[np.isfinite(x)]
        return float(x.mean()) if len(x) else np.nan

    w = pd.to_numeric(pd.Series(weights, index=values.index), errors="coerce").astype(float)
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not np.any(m):
        x = x[np.isfinite(x)]
        return float(x.mean()) if len(x) else np.nan
    return float(np.sum(x[m] * w[m]) / np.sum(w[m]))


def _is_simple_dc_path_component(dc_links: pd.DataFrame) -> bool:
    if dc_links.empty:
        return False

    edges = dc_links[["bus0", "bus1"]].astype(str).copy()
    edges["u"] = np.minimum(edges["bus0"].values, edges["bus1"].values)
    edges["v"] = np.maximum(edges["bus0"].values, edges["bus1"].values)
    edges = edges[["u", "v"]].drop_duplicates()

    if len(edges) != len(dc_links):
        return False

    G = nx.Graph()
    G.add_edges_from(edges.itertuples(index=False, name=None))

    if G.number_of_nodes() < 3:
        return False
    if G.number_of_edges() != G.number_of_nodes() - 1:
        return False

    degrees = dict(G.degree())
    if not degrees:
        return False
    if max(degrees.values()) > 2:
        return False

    n_endpoints = sum(1 for degree in degrees.values() if degree == 1)
    return n_endpoints == 2


def _dc_terminal_projection_context(
    buses_red: pd.DataFrame,
    conv_red: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame, dict[str, str]]:
    """Return DC status, normalized converters, and unique DC-to-AC anchors."""

    B = buses_red.copy()
    B["bus_id"] = B["bus_id"].astype(str)

    if "dc" in B.columns:
        B["is_dc"] = B["dc"].astype(str).str.lower().isin(["t", "true", "1", "yes", "y"])
    elif "dc_bool" in B.columns:
        B["is_dc"] = B["dc_bool"].astype(bool)
    else:
        B["is_dc"] = False

    bus_is_dc = B.set_index("bus_id")["is_dc"]
    C_all = conv_red.copy()
    if C_all.empty:
        return bus_is_dc, C_all, {}

    C_all["bus0"] = C_all["bus0"].astype(str)
    C_all["bus1"] = C_all["bus1"].astype(str)
    c0_dc = C_all["bus0"].map(bus_is_dc)
    c1_dc = C_all["bus1"].map(bus_is_dc)
    mask_valid = c0_dc.notna() & c1_dc.notna() & (c0_dc != c1_dc)
    C_all = C_all.loc[mask_valid].copy()
    c0_dc = c0_dc.loc[mask_valid]
    C_all["dc_bus"] = np.where(c0_dc.values, C_all["bus0"].values, C_all["bus1"].values)
    C_all["ac_bus"] = np.where(c0_dc.values, C_all["bus1"].values, C_all["bus0"].values)

    anchors: dict[str, str] = {}
    for dc_bus, group in C_all.groupby("dc_bus"):
        ac_buses = sorted(pd.unique(group["ac_bus"].astype(str)))
        if len(ac_buses) == 1:
            anchors[str(dc_bus)] = ac_buses[0]

    return bus_is_dc, C_all, anchors


def _project_tyndp_reused_dc_links_to_ac_links(
    links_red: pd.DataFrame,
    conv_red: pd.DataFrame,
    buses_red: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Detach new TYNDP projects from reused legacy DC terminals.

    A TYNDP link represents a complete project including its own converter
    equipment. If both reused DC terminals have one unambiguous AC anchor, the
    project is therefore represented directly between those AC buses. Existing
    converters remain available for the legacy DC links that originally used
    them.
    """

    if links_red.empty or "link_model" not in links_red.columns:
        return links_red.reset_index(drop=True), conv_red.reset_index(drop=True)

    bus_is_dc, _, anchors = _dc_terminal_projection_context(buses_red, conv_red)
    if not anchors:
        return links_red.reset_index(drop=True), conv_red.reset_index(drop=True)

    target = links_red["link_model"].astype(str).eq("tyndp_reuse_dc_terminals")
    if not target.any():
        return links_red.reset_index(drop=True), conv_red.reset_index(drop=True)

    projected_idx: set[Any] = set()
    projected_rows: list[dict[str, Any]] = []

    for idx, row in links_red.loc[target].iterrows():
        bus0 = str(row["bus0"])
        bus1 = str(row["bus1"])
        bus0_is_dc = bool(bus_is_dc.get(bus0, False))
        bus1_is_dc = bool(bus_is_dc.get(bus1, False))
        ac0 = anchors.get(bus0) if bus0_is_dc else bus0
        ac1 = anchors.get(bus1) if bus1_is_dc else bus1

        if not ac0 or not ac1:
            continue

        projected_idx.add(idx)
        if ac0 == ac1:
            continue

        projected = row.to_dict()
        projected["bus0"] = ac0
        projected["bus1"] = ac1
        projected["carrier"] = "HVDC"
        projected["link_model"] = "tyndp_direct_ac_projected"
        projected["collapse_case"] = "tyndp_reused_dc_terminals_to_ac"
        projected["n_dc_links"] = 1
        projected["n_converters"] = int(bus0_is_dc) + int(bus1_is_dc)
        projected_rows.append(projected)

    if not projected_idx:
        return links_red.reset_index(drop=True), conv_red.reset_index(drop=True)

    links_keep = links_red.drop(index=list(projected_idx), errors="ignore").copy()
    links_out = pd.concat([links_keep, pd.DataFrame(projected_rows)], ignore_index=True, sort=False)
    return links_out.reset_index(drop=True), conv_red.reset_index(drop=True)


def _project_capacity_redundant_dc_components_to_ac_links(
    links_red: pd.DataFrame,
    conv_red: pd.DataFrame,
    buses_red: pd.DataFrame,
    plants_red: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Project residual DC components whose converter constraints are redundant.

    Each DC terminal must have exactly one AC anchor. Projection is only allowed
    if the aggregate converter capacity at every DC terminal covers the sum of
    all incident DC-link capacities. The converter constraints can then not
    tighten the feasible transfer set, so every DC link can safely become an
    individual controllable AC-to-AC HVDC link.
    """

    if links_red.empty or conv_red.empty or buses_red.empty:
        return links_red.reset_index(drop=True), conv_red.reset_index(drop=True)

    bus_is_dc, C_all, anchors = _dc_terminal_projection_context(buses_red, conv_red)
    dc_nodes = set(bus_is_dc.index[bus_is_dc].astype(str))
    if not dc_nodes or C_all.empty or not anchors:
        return links_red.reset_index(drop=True), conv_red.reset_index(drop=True)

    L_all = links_red.copy()
    L_all["bus0"] = L_all["bus0"].astype(str)
    L_all["bus1"] = L_all["bus1"].astype(str)
    L_all["bus0_is_dc"] = L_all["bus0"].isin(dc_nodes)
    L_all["bus1_is_dc"] = L_all["bus1"].isin(dc_nodes)
    L_touch = L_all.loc[L_all["bus0_is_dc"] | L_all["bus1_is_dc"]].copy()
    if L_touch.empty:
        return links_red.reset_index(drop=True), conv_red.reset_index(drop=True)

    link_caps = pd.to_numeric(L_touch.get("p_nom"), errors="coerce")
    L_touch["p_nom_numeric"] = link_caps

    Gdc = nx.Graph()
    Gdc.add_nodes_from(
        pd.unique(pd.concat([L_touch.loc[L_touch["bus0_is_dc"], "bus0"], L_touch.loc[L_touch["bus1_is_dc"], "bus1"]]))
    )
    L_dd = L_touch.loc[L_touch["bus0_is_dc"] & L_touch["bus1_is_dc"]]
    Gdc.add_edges_from(L_dd[["bus0", "bus1"]].itertuples(index=False, name=None))

    plants_on_dc: set[str] = set()
    if not plants_red.empty and "bus_id" in plants_red.columns:
        plants_on_dc = set(plants_red["bus_id"].astype(str)).intersection(dc_nodes)

    used_link_idx: set[Any] = set()
    used_conv_idx: set[Any] = set()
    projected_rows: list[dict[str, Any]] = []

    for comp_raw in nx.connected_components(Gdc):
        comp = set(str(x) for x in comp_raw)
        if not comp or plants_on_dc.intersection(comp):
            continue

        Lc = L_touch.loc[
            (L_touch["bus0"].isin(comp) | L_touch["bus1"].isin(comp)) & (L_touch["bus0_is_dc"] | L_touch["bus1_is_dc"])
        ].copy()
        if Lc.empty or Lc["p_nom_numeric"].isna().any() or (Lc["p_nom_numeric"] < 0).any():
            continue

        link_dc_nodes = set(Lc.loc[Lc["bus0_is_dc"], "bus0"].astype(str))
        link_dc_nodes.update(Lc.loc[Lc["bus1_is_dc"], "bus1"].astype(str))
        if not link_dc_nodes or any(node not in anchors for node in link_dc_nodes):
            continue

        Cc = C_all.loc[C_all["dc_bus"].isin(comp)].copy()
        converter_caps = pd.to_numeric(Cc.get("p_nom"), errors="coerce")
        if Cc.empty or converter_caps.isna().any() or (converter_caps < 0).any():
            continue
        Cc["p_nom_numeric"] = converter_caps
        converter_capacity = Cc.groupby("dc_bus")["p_nom_numeric"].sum().to_dict()

        incident_capacity = {node: 0.0 for node in link_dc_nodes}
        for _, link in Lc.iterrows():
            capacity = float(link["p_nom_numeric"])
            if bool(link["bus0_is_dc"]):
                incident_capacity[str(link["bus0"])] += capacity
            if bool(link["bus1_is_dc"]):
                incident_capacity[str(link["bus1"])] += capacity

        if any(
            float(converter_capacity.get(node, 0.0)) + 1e-9 < capacity for node, capacity in incident_capacity.items()
        ):
            continue

        for idx, link in Lc.iterrows():
            bus0 = str(link["bus0"])
            bus1 = str(link["bus1"])
            ac0 = anchors[bus0] if bool(link["bus0_is_dc"]) else bus0
            ac1 = anchors[bus1] if bool(link["bus1_is_dc"]) else bus1
            used_link_idx.add(idx)

            if ac0 == ac1:
                continue

            projected = links_red.loc[idx].to_dict()
            projected["bus0"] = ac0
            projected["bus1"] = ac1
            projected["carrier"] = "HVDC"
            projected["link_model"] = "collapsed_hvdc_ac"
            projected["collapse_case"] = "unique_dc_terminal_projection"
            projected["n_dc_links"] = 1
            projected["n_converters"] = int(bool(link["bus0_is_dc"])) + int(bool(link["bus1_is_dc"]))
            projected_rows.append(projected)

        used_conv_idx.update(Cc.index.tolist())

    if not used_link_idx:
        return links_red.reset_index(drop=True), conv_red.reset_index(drop=True)

    links_keep = links_red.drop(index=list(used_link_idx), errors="ignore").copy()
    conv_keep = conv_red.drop(index=list(used_conv_idx), errors="ignore").copy()
    links_out = pd.concat([links_keep, pd.DataFrame(projected_rows)], ignore_index=True, sort=False)
    return links_out.reset_index(drop=True), conv_keep.reset_index(drop=True)


def _collapse_point_to_point_hvdc_to_ac_links(
    links_red: pd.DataFrame,
    conv_red: pd.DataFrame,
    buses_red: pd.DataFrame,
    *,
    fallback_length_factor: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Collapse standard HVDC topologies into direct AC-AC links.

    Supported cases:
      A: AC -- converter -- DC -- link -- DC -- converter -- AC
      A2: AC -- converter -- DC -- link -- ... -- link -- DC -- converter -- AC
      B: AC -- converter -- DC -- link -- AC
      C: AC -- link -- DC -- converter -- AC

    Typical case B/C appears after a true 1-node collapse of external synchronous areas.
    """

    if links_red.empty:
        return links_red.reset_index(drop=True), conv_red.reset_index(drop=True)

    B = buses_red.copy()
    B["bus_id"] = B["bus_id"].astype(str)

    if "dc" in B.columns:
        B["is_dc"] = B["dc"].astype(str).str.lower().isin(["t", "true", "1", "yes", "y"])
    elif "dc_bool" in B.columns:
        B["is_dc"] = B["dc_bool"].astype(bool)
    else:
        B["is_dc"] = False

    bus_is_dc = B.set_index("bus_id")["is_dc"]
    bus_coords = B.set_index("bus_id")[["lat", "lon"]]

    # AC clustering may leave auxiliary DC buses in simple converter-link chains.
    # For PyPSA-style OPF inputs these chains are represented more robustly as
    # direct controllable links between the adjacent reduced AC buses.
    L_all = links_red.copy()
    L_all["bus0"] = L_all["bus0"].astype(str)
    L_all["bus1"] = L_all["bus1"].astype(str)
    L_all["bus0_is_dc"] = L_all["bus0"].map(bus_is_dc).fillna(False)
    L_all["bus1_is_dc"] = L_all["bus1"].map(bus_is_dc).fillna(False)

    C_all = conv_red.copy()
    if not C_all.empty:
        C_all["bus0"] = C_all["bus0"].astype(str)
        C_all["bus1"] = C_all["bus1"].astype(str)
        c0_dc = C_all["bus0"].map(bus_is_dc)
        c1_dc = C_all["bus1"].map(bus_is_dc)
        mask_valid = c0_dc.notna() & c1_dc.notna() & (c0_dc != c1_dc)
        C_all = C_all.loc[mask_valid].copy()
        c0_dc = c0_dc.loc[mask_valid]
        c1_dc = c1_dc.loc[mask_valid]
        C_all["dc_bus"] = np.where(c0_dc.values, C_all["bus0"].values, C_all["bus1"].values)
        C_all["ac_bus"] = np.where(c0_dc.values, C_all["bus1"].values, C_all["bus0"].values)

    used_link_idx = set()
    used_conv_idx = set()
    new_links = []
    existing_link_ids = set(L_all.get("link_id", pd.Series(dtype="object")).dropna().astype(str))
    existing_numbers = []
    for link_id in existing_link_ids:
        match = re.fullmatch(r"hvdc_ac_(\d+)", link_id)
        if match:
            existing_numbers.append(int(match.group(1)))
    new_id = max(existing_numbers, default=-1) + 1

    # ---------------------------------------------------------
    # Case A: DC-DC link + 2 converter
    # ---------------------------------------------------------
    L_dd = L_all.loc[L_all["bus0_is_dc"] & L_all["bus1_is_dc"]].copy()

    if not L_dd.empty and not C_all.empty:
        dc_nodes = pd.unique(pd.concat([L_dd["bus0"], L_dd["bus1"], C_all["dc_bus"]], ignore_index=True))
        Gdc = nx.Graph()
        Gdc.add_nodes_from(dc_nodes.astype(str))
        Gdc.add_edges_from(L_dd[["bus0", "bus1"]].astype(str).itertuples(index=False, name=None))

        for comp in nx.connected_components(Gdc):
            comp = set(str(x) for x in comp)

            Lc = L_dd.loc[L_dd["bus0"].isin(comp) & L_dd["bus1"].isin(comp)].copy()
            Cc = C_all.loc[C_all["dc_bus"].isin(comp)].copy()

            dc_buses = sorted(comp)
            ac_buses = sorted(pd.unique(Cc["ac_bus"].astype(str)))

            if len(ac_buses) != 2:
                continue

            ac0, ac1 = sorted(ac_buses)
            if ac0 == ac1:
                continue

            is_parallel_two_terminal = len(dc_buses) == 2
            is_simple_chain = _is_simple_dc_path_component(Lc)

            if not (is_parallel_two_terminal or is_simple_chain):
                continue

            caps = []
            if "p_nom" in Cc.columns:
                p_side = pd.to_numeric(Cc["p_nom"], errors="coerce").fillna(0.0).groupby(Cc["ac_bus"]).sum()
                for val in p_side.values:
                    if val > 0:
                        caps.append(float(val))
            if "p_nom" in Lc.columns:
                link_caps = pd.to_numeric(Lc["p_nom"], errors="coerce")
                link_caps = link_caps[link_caps > 0]
                if len(link_caps):
                    if is_parallel_two_terminal:
                        caps.append(float(link_caps.sum()))
                    else:
                        caps.append(float(link_caps.min()))
            p_nom = min(caps) if caps else np.nan

            length = np.nan
            if "length" in Lc.columns:
                ll = pd.to_numeric(Lc["length"], errors="coerce")
                ll = ll[ll > 0]
                if len(ll):
                    if is_parallel_two_terminal and "p_nom" in Lc.columns:
                        length = _weighted_mean(
                            Lc.loc[ll.index, "length"], pd.to_numeric(Lc.loc[ll.index, "p_nom"], errors="coerce")
                        )
                    elif is_parallel_two_terminal:
                        length = float(ll.mean())
                    else:
                        length = float(ll.sum())

            if not np.isfinite(length) and ac0 in bus_coords.index and ac1 in bus_coords.index:
                length = float(
                    _haversine_array(
                        [bus_coords.at[ac0, "lat"]],
                        [bus_coords.at[ac0, "lon"]],
                        [bus_coords.at[ac1, "lat"]],
                        [bus_coords.at[ac1, "lon"]],
                    )[0]
                ) * float(fallback_length_factor)

            voltage = np.nan
            if "voltage" in Lc.columns:
                vv = pd.to_numeric(Lc["voltage"], errors="coerce")
                vv = vv[np.isfinite(vv)]
                if len(vv):
                    voltage = float(vv.max())

            new_links.append(
                {
                    "link_id": f"hvdc_ac_{new_id}",
                    "bus0": ac0,
                    "bus1": ac1,
                    "p_nom": p_nom,
                    "voltage": voltage,
                    "length": length,
                    "carrier": "HVDC",
                    "link_model": "collapsed_hvdc_ac",
                    "collapse_case": "dc_dc_plus_2conv" if is_parallel_two_terminal else "dc_path_plus_converters",
                    "n_dc_links": int(len(Lc)),
                    "n_converters": int(len(Cc)),
                    "grid_source": _unique_sorted_join(Lc["grid_source"]) if "grid_source" in Lc.columns else pd.NA,
                }
            )
            new_id += 1
            used_link_idx.update(Lc.index.tolist())
            used_conv_idx.update(Cc.index.tolist())

    # ---------------------------------------------------------
    # Case B/C: mixed AC-DC link + 1 converter
    # ---------------------------------------------------------
    L_mixed = L_all.loc[L_all["bus0_is_dc"] ^ L_all["bus1_is_dc"]].copy()

    if not L_mixed.empty and not C_all.empty:
        for idx, row in L_mixed.iterrows():
            if idx in used_link_idx:
                continue

            if row["bus0_is_dc"] and (not row["bus1_is_dc"]):
                dc_bus = str(row["bus0"])
                ac_bus_direct = str(row["bus1"])
            elif row["bus1_is_dc"] and (not row["bus0_is_dc"]):
                dc_bus = str(row["bus1"])
                ac_bus_direct = str(row["bus0"])
            else:
                continue

            Cc = C_all.loc[C_all["dc_bus"].astype(str).eq(dc_bus)].copy()

            # Only exactly one matching converter -> classic edge case
            if len(Cc) != 1:
                continue

            c_row = Cc.iloc[0]
            ac_bus_other = str(c_row["ac_bus"])

            if ac_bus_direct == ac_bus_other:
                continue

            bus0, bus1 = sorted([ac_bus_direct, ac_bus_other])

            caps = []
            if "p_nom" in row.index:
                x = pd.to_numeric(pd.Series([row["p_nom"]]), errors="coerce").fillna(0.0).iloc[0]
                if x > 0:
                    caps.append(float(x))
            if "p_nom" in c_row.index:
                x = pd.to_numeric(pd.Series([c_row["p_nom"]]), errors="coerce").fillna(0.0).iloc[0]
                if x > 0:
                    caps.append(float(x))
            p_nom = min(caps) if caps else np.nan

            length = np.nan
            if "length" in row.index:
                x = pd.to_numeric(pd.Series([row["length"]]), errors="coerce").iloc[0]
                if np.isfinite(x) and x > 0:
                    length = float(x)

            if not np.isfinite(length) and bus0 in bus_coords.index and bus1 in bus_coords.index:
                length = float(
                    _haversine_array(
                        [bus_coords.at[bus0, "lat"]],
                        [bus_coords.at[bus0, "lon"]],
                        [bus_coords.at[bus1, "lat"]],
                        [bus_coords.at[bus1, "lon"]],
                    )[0]
                ) * float(fallback_length_factor)

            voltage = np.nan
            vals = []
            if "voltage" in row.index:
                vals.append(pd.to_numeric(pd.Series([row["voltage"]]), errors="coerce").iloc[0])
            if "voltage" in c_row.index:
                vals.append(pd.to_numeric(pd.Series([c_row["voltage"]]), errors="coerce").iloc[0])
            vals = [v for v in vals if np.isfinite(v)]
            if vals:
                voltage = float(max(vals))

            new_links.append(
                {
                    "link_id": f"hvdc_ac_{new_id}",
                    "bus0": bus0,
                    "bus1": bus1,
                    "p_nom": p_nom,
                    "voltage": voltage,
                    "length": length,
                    "carrier": "HVDC",
                    "link_model": "collapsed_hvdc_ac",
                    "collapse_case": "mixed_link_plus_1conv",
                    "n_dc_links": 1,
                    "n_converters": 1,
                    "grid_source": str(row["grid_source"])
                    if "grid_source" in row.index and pd.notna(row["grid_source"])
                    else pd.NA,
                }
            )
            new_id += 1
            used_link_idx.add(idx)
            used_conv_idx.add(Cc.index[0])

    L_keep = links_red.drop(index=list(used_link_idx), errors="ignore").copy()
    C_keep = conv_red.drop(index=list(used_conv_idx), errors="ignore").copy()

    if not L_keep.empty:
        if "link_model" not in L_keep.columns:
            L_keep["link_model"] = "explicit_dc"
        else:
            L_keep["link_model"] = L_keep["link_model"].fillna("explicit_dc")

    new_links_df = pd.DataFrame(new_links)
    out_links = pd.concat([L_keep, new_links_df], ignore_index=True, sort=False)

    return out_links.reset_index(drop=True), C_keep.reset_index(drop=True)


def _prune_unanchored_dc_leaf_branches(
    links_red: pd.DataFrame,
    conv_red: pd.DataFrame,
    buses_red: pd.DataFrame,
    plants_red: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove electrically inert DC branches without an AC-side terminal.

    A DC leaf without a converter, a mixed AC/DC link, or an attached plant
    cannot exchange power with the represented system. Its incident branch
    therefore carries no net transfer. Pruning is iterative because removing
    one incomplete terminal can expose another unanchored leaf in the same
    residual DC component.
    """

    if links_red.empty or buses_red.empty:
        return links_red.reset_index(drop=True), conv_red.reset_index(drop=True)

    B = buses_red.copy()
    B["bus_id"] = B["bus_id"].astype(str)
    if "dc" in B.columns:
        B["is_dc"] = B["dc"].astype(str).str.lower().isin(["t", "true", "1", "yes", "y"])
    elif "dc_bool" in B.columns:
        B["is_dc"] = B["dc_bool"].astype(bool)
    else:
        B["is_dc"] = False

    dc_nodes = set(B.loc[B["is_dc"], "bus_id"].astype(str))
    if not dc_nodes:
        return links_red.reset_index(drop=True), conv_red.reset_index(drop=True)

    L = links_red.copy()
    L["bus0"] = L["bus0"].astype(str)
    L["bus1"] = L["bus1"].astype(str)
    L["bus0_is_dc"] = L["bus0"].isin(dc_nodes)
    L["bus1_is_dc"] = L["bus1"].isin(dc_nodes)

    protected_dc_nodes: set[str] = set()
    if not conv_red.empty:
        C = conv_red.copy()
        C["bus0"] = C["bus0"].astype(str)
        C["bus1"] = C["bus1"].astype(str)
        protected_dc_nodes.update(C.loc[C["bus0"].isin(dc_nodes), "bus0"])
        protected_dc_nodes.update(C.loc[C["bus1"].isin(dc_nodes), "bus1"])

    mixed = L.loc[L["bus0_is_dc"] ^ L["bus1_is_dc"]]
    if not mixed.empty:
        mixed_dc = np.where(mixed["bus0_is_dc"].values, mixed["bus0"].values, mixed["bus1"].values)
        protected_dc_nodes.update(str(node) for node in mixed_dc)

    if not plants_red.empty and "bus_id" in plants_red.columns:
        protected_dc_nodes.update(set(plants_red["bus_id"].astype(str)).intersection(dc_nodes))

    prune_idx: set[Any] = set()
    while True:
        active = L.drop(index=list(prune_idx), errors="ignore")
        dc_links = active.loc[active["bus0_is_dc"] & active["bus1_is_dc"]]
        if dc_links.empty:
            break

        neighbors: dict[str, set[str]] = defaultdict(set)
        for bus0, bus1 in dc_links[["bus0", "bus1"]].itertuples(index=False, name=None):
            bus0 = str(bus0)
            bus1 = str(bus1)
            neighbors[bus0].add(bus1)
            neighbors[bus1].add(bus0)

        leaf_nodes = {
            node for node, adjacent in neighbors.items() if len(adjacent) == 1 and node not in protected_dc_nodes
        }
        if not leaf_nodes:
            break

        newly_pruned = set(dc_links.index[dc_links["bus0"].isin(leaf_nodes) | dc_links["bus1"].isin(leaf_nodes)])
        newly_pruned.difference_update(prune_idx)
        if not newly_pruned:
            break
        prune_idx.update(newly_pruned)

    return L.drop(index=list(prune_idx), errors="ignore").drop(columns=["bus0_is_dc", "bus1_is_dc"]).reset_index(
        drop=True
    ), conv_red.reset_index(drop=True)


def _prune_one_sided_dc_components(
    links_red: pd.DataFrame,
    conv_red: pd.DataFrame,
    buses_red: pd.DataFrame,
    plants_red: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove residual explicit DC components that do not connect two distinct AC buses.

    These are one-sided stubs or internal DC remnants with at most one unique AC
    endpoint in the reduced model. Multi-terminal structures with two or more AC
    endpoints are kept explicit.
    """

    if buses_red.empty or (links_red.empty and conv_red.empty):
        return links_red.reset_index(drop=True), conv_red.reset_index(drop=True)

    B = buses_red.copy()
    B["bus_id"] = B["bus_id"].astype(str)

    if "dc" in B.columns:
        B["is_dc"] = B["dc"].astype(str).str.lower().isin(["t", "true", "1", "yes", "y"])
    elif "dc_bool" in B.columns:
        B["is_dc"] = B["dc_bool"].astype(bool)
    else:
        B["is_dc"] = False

    dc_nodes = set(B.loc[B["is_dc"], "bus_id"].astype(str))
    if not dc_nodes:
        return links_red.reset_index(drop=True), conv_red.reset_index(drop=True)

    L_all = links_red.copy()
    if not L_all.empty:
        L_all["bus0"] = L_all["bus0"].astype(str)
        L_all["bus1"] = L_all["bus1"].astype(str)
        L_all["bus0_is_dc"] = L_all["bus0"].isin(dc_nodes)
        L_all["bus1_is_dc"] = L_all["bus1"].isin(dc_nodes)
    else:
        L_all = pd.DataFrame(columns=["bus0", "bus1", "bus0_is_dc", "bus1_is_dc"])

    C_all = conv_red.copy()
    if not C_all.empty:
        C_all["bus0"] = C_all["bus0"].astype(str)
        C_all["bus1"] = C_all["bus1"].astype(str)
        c0_dc = C_all["bus0"].isin(dc_nodes)
        c1_dc = C_all["bus1"].isin(dc_nodes)
        mask_valid = c0_dc != c1_dc
        C_all = C_all.loc[mask_valid].copy()
        c0_dc = c0_dc.loc[mask_valid]
        C_all["dc_bus"] = np.where(c0_dc.values, C_all["bus0"].values, C_all["bus1"].values)
        C_all["ac_bus"] = np.where(c0_dc.values, C_all["bus1"].values, C_all["bus0"].values)
    else:
        C_all = pd.DataFrame(columns=["dc_bus", "ac_bus"])

    Gdc = nx.Graph()
    Gdc.add_nodes_from(dc_nodes)

    if not L_all.empty:
        L_dd = L_all.loc[L_all["bus0_is_dc"] & L_all["bus1_is_dc"], ["bus0", "bus1"]].copy()
        if not L_dd.empty:
            Gdc.add_edges_from(L_dd.itertuples(index=False, name=None))

        L_mixed = L_all.loc[L_all["bus0_is_dc"] ^ L_all["bus1_is_dc"]].copy()
        if not L_mixed.empty:
            dc_mixed_nodes = np.where(L_mixed["bus0_is_dc"].values, L_mixed["bus0"].values, L_mixed["bus1"].values)
            Gdc.add_nodes_from(dc_mixed_nodes.tolist())

    if not C_all.empty:
        Gdc.add_nodes_from(C_all["dc_bus"].astype(str).tolist())

    plants_on_dc = set()
    if not plants_red.empty and "bus_id" in plants_red.columns:
        plants_on_dc = set(plants_red["bus_id"].astype(str)).intersection(dc_nodes)

    prune_link_idx = set()
    prune_conv_idx = set()

    for comp in nx.connected_components(Gdc):
        comp = set(str(x) for x in comp)
        if not comp:
            continue

        if plants_on_dc.intersection(comp):
            continue

        Cc = C_all.loc[C_all["dc_bus"].isin(comp)].copy()
        Lc = L_all.loc[
            (L_all["bus0"].isin(comp) | L_all["bus1"].isin(comp)) & (L_all["bus0_is_dc"] | L_all["bus1_is_dc"])
        ].copy()

        ac_endpoints = set(Cc["ac_bus"].astype(str).tolist())
        if not Lc.empty:
            mixed = Lc.loc[Lc["bus0_is_dc"] ^ Lc["bus1_is_dc"]].copy()
            if not mixed.empty:
                ac_mixed = np.where(mixed["bus0_is_dc"].values, mixed["bus1"].values, mixed["bus0"].values)
                ac_endpoints.update(str(x) for x in ac_mixed)

        if len(ac_endpoints) > 1:
            continue

        prune_link_idx.update(Lc.index.tolist())
        prune_conv_idx.update(Cc.index.tolist())

    L_keep = links_red.drop(index=list(prune_link_idx), errors="ignore").copy()
    C_keep = conv_red.drop(index=list(prune_conv_idx), errors="ignore").copy()
    return L_keep.reset_index(drop=True), C_keep.reset_index(drop=True)


def _representative_cluster_positions(
    buses_clustered: pd.DataFrame,
    *,
    mode: str = "mean",
) -> pd.DataFrame:
    mode_norm = str(mode).strip().lower()
    if mode_norm not in {"mean", "medoid"}:
        raise ValueError("plot_bus_position_mode must be 'mean' or 'medoid'")

    B = buses_clustered[["cluster_id", "lat", "lon"]].copy()
    B["cluster_id"] = B["cluster_id"].astype(str)
    B["lat"] = pd.to_numeric(B["lat"], errors="coerce")
    B["lon"] = pd.to_numeric(B["lon"], errors="coerce")

    rows = []
    for cluster_id, bg in B.groupby("cluster_id", sort=False):
        coords = bg[["lat", "lon"]].dropna().to_numpy(dtype=float)
        if len(coords) == 0:
            rows.append({"cluster_id": cluster_id, "lat": np.nan, "lon": np.nan})
            continue

        if mode_norm == "mean" or len(coords) == 1:
            lat, lon = float(coords[:, 0].mean()), float(coords[:, 1].mean())
        else:
            lat_rad = np.radians(coords[:, 0])[:, None]
            lon_rad = np.radians(coords[:, 1])[:, None]
            dlat = lat_rad - lat_rad.T
            dlon = lon_rad - lon_rad.T
            a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_rad) * np.cos(lat_rad.T) * np.sin(dlon / 2.0) ** 2
            a = np.clip(a, 0.0, 1.0)
            dist = 6371.0 * 2.0 * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(1.0 - a, 0.0)))
            idx = int(np.argmin(dist.sum(axis=1)))
            lat, lon = float(coords[idx, 0]), float(coords[idx, 1])

        rows.append({"cluster_id": cluster_id, "lat": lat, "lon": lon})

    return pd.DataFrame(rows)


def _contract_tiny_ac_leaf_nodes(
    buses_red: pd.DataFrame,
    lines_red: pd.DataFrame,
    links_red: pd.DataFrame,
    conv_red: pd.DataFrame,
    tr_red: pd.DataFrame,
    plants_red: pd.DataFrame,
    *,
    merge_mode: str = "same_country",
    max_member_buses: int = 2,
    max_total_capacity_mw: float = 300.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Contract very small reduced AC leaf nodes into their only AC neighbor.

    This is intentionally conservative:
      - only AC nodes
      - only one AC neighbor via lines/transformers
      - no incident links/converters
      - same sync area and sub-network as the neighbor
      - either same-country or cross-border, depending on merge_mode
      - small original member count and small total generation capacity
    """

    merge_mode_norm = str(merge_mode).strip().lower()
    if merge_mode_norm not in {"same_country", "cross_border"}:
        raise ValueError("merge_mode must be 'same_country' or 'cross_border'")

    if buses_red.empty:
        return buses_red, lines_red, links_red, conv_red, tr_red, plants_red

    B = buses_red.copy()
    B["bus_id"] = B["bus_id"].astype(str)
    if "dc" in B.columns:
        B["dc_bool"] = B["dc"].astype(str).str.lower().isin(["t", "true", "1", "yes", "y"])
    elif "dc_bool" in B.columns:
        B["dc_bool"] = B["dc_bool"].astype(bool)
    else:
        B["dc_bool"] = False

    B["n_buses_simplified"] = pd.to_numeric(B.get("n_buses_simplified", 0), errors="coerce").fillna(0).astype(int)
    bus_meta = B.set_index("bus_id")
    ac_bus_ids = set(B.loc[~B["dc_bool"], "bus_id"].astype(str))
    country_counts = (
        B.loc[~B["dc_bool"]].assign(country=B["country"].astype(str)).groupby("country")["bus_id"].nunique().to_dict()
    )

    plant_cap = pd.Series(dtype=float)
    if not plants_red.empty and "bus_id" in plants_red.columns and "Capacity" in plants_red.columns:
        plant_cap = (
            plants_red.assign(
                bus_id=plants_red["bus_id"].astype(str),
                Capacity=pd.to_numeric(plants_red["Capacity"], errors="coerce").fillna(0.0),
            )
            .groupby("bus_id")["Capacity"]
            .sum()
        )

    neighbors: dict[str, set[str]] = {bus_id: set() for bus_id in ac_bus_ids}
    incident_branch_count: dict[str, int] = {bus_id: 0 for bus_id in ac_bus_ids}

    def _add_ac_edge(u: str, v: str) -> None:
        if u == v or u not in ac_bus_ids or v not in ac_bus_ids:
            return
        neighbors[u].add(v)
        neighbors[v].add(u)
        incident_branch_count[u] += 1
        incident_branch_count[v] += 1

    if not lines_red.empty:
        b0 = "bus0" if "bus0" in lines_red.columns else "u"
        b1 = "bus1" if "bus1" in lines_red.columns else "v"
        for u, v in lines_red[[b0, b1]].astype(str).itertuples(index=False, name=None):
            _add_ac_edge(str(u), str(v))

    if not tr_red.empty:
        b0 = "bus0_red" if "bus0_red" in tr_red.columns else "bus0"
        b1 = "bus1_red" if "bus1_red" in tr_red.columns else "bus1"
        for u, v in tr_red[[b0, b1]].astype(str).itertuples(index=False, name=None):
            _add_ac_edge(str(u), str(v))

    blocked_buses = set()
    if not links_red.empty:
        blocked_buses.update(links_red["bus0"].astype(str).tolist())
        blocked_buses.update(links_red["bus1"].astype(str).tolist())
    if not conv_red.empty:
        blocked_buses.update(conv_red["bus0"].astype(str).tolist())
        blocked_buses.update(conv_red["bus1"].astype(str).tolist())

    prelim_map: dict[str, str] = {}
    planned_country_merges: defaultdict[str, int] = defaultdict(int)
    for bus_id in ac_bus_ids:
        if bus_id not in bus_meta.index:
            continue
        if bus_id in blocked_buses:
            continue
        if int(bus_meta.at[bus_id, "n_buses_simplified"]) > int(max_member_buses):
            continue
        if float(plant_cap.get(bus_id, 0.0)) > float(max_total_capacity_mw):
            continue
        if incident_branch_count.get(bus_id, 0) != 1:
            continue
        neigh = sorted(neighbors.get(bus_id, set()))
        if len(neigh) != 1:
            continue
        dst = neigh[0]
        if dst not in bus_meta.index:
            continue
        if bool(bus_meta.at[dst, "dc_bool"]):
            continue
        same_country = str(bus_meta.at[bus_id, "country"]) == str(bus_meta.at[dst, "country"])
        same_sync = str(bus_meta.at[bus_id, "sync_area"]) == str(bus_meta.at[dst, "sync_area"])
        same_subnet = str(bus_meta.at[bus_id, "sub_network"]) == str(bus_meta.at[dst, "sub_network"])
        if not (same_sync and same_subnet):
            continue
        if merge_mode_norm == "same_country":
            if not same_country:
                continue
        else:
            if same_country:
                continue
            src_country = str(bus_meta.at[bus_id, "country"])
            if int(country_counts.get(src_country, 0)) - int(planned_country_merges[src_country]) <= 1:
                continue
        prelim_map[bus_id] = dst
        if merge_mode_norm == "cross_border":
            planned_country_merges[str(bus_meta.at[bus_id, "country"])] += 1

    merge_map = {src: dst for src, dst in prelim_map.items() if dst not in prelim_map}
    if not merge_map:
        return buses_red, lines_red, links_red, conv_red, tr_red, plants_red

    buses_out = B.copy()
    for src, dst in merge_map.items():
        if src not in buses_out["bus_id"].values or dst not in buses_out["bus_id"].values:
            continue
        src_idx = buses_out.index[buses_out["bus_id"].astype(str).eq(src)]
        dst_idx = buses_out.index[buses_out["bus_id"].astype(str).eq(dst)]
        if len(src_idx) != 1 or len(dst_idx) != 1:
            continue
        src_idx = src_idx[0]
        dst_idx = dst_idx[0]
        buses_out.at[dst_idx, "voltage"] = max(
            pd.to_numeric(pd.Series([buses_out.at[dst_idx, "voltage"]]), errors="coerce").fillna(0.0).iloc[0],
            pd.to_numeric(pd.Series([buses_out.at[src_idx, "voltage"]]), errors="coerce").fillna(0.0).iloc[0],
        )
        buses_out.at[dst_idx, "voltage_min"] = min(
            pd.to_numeric(pd.Series([buses_out.at[dst_idx, "voltage_min"]]), errors="coerce").fillna(np.inf).iloc[0],
            pd.to_numeric(pd.Series([buses_out.at[src_idx, "voltage_min"]]), errors="coerce").fillna(np.inf).iloc[0],
        )
        buses_out.at[dst_idx, "voltage_max"] = max(
            pd.to_numeric(pd.Series([buses_out.at[dst_idx, "voltage_max"]]), errors="coerce").fillna(0.0).iloc[0],
            pd.to_numeric(pd.Series([buses_out.at[src_idx, "voltage_max"]]), errors="coerce").fillna(0.0).iloc[0],
        )
        buses_out.at[dst_idx, "n_voltage_levels"] = max(
            int(
                pd.to_numeric(pd.Series([buses_out.at[dst_idx, "n_voltage_levels"]]), errors="coerce").fillna(1).iloc[0]
            ),
            int(
                pd.to_numeric(pd.Series([buses_out.at[src_idx, "n_voltage_levels"]]), errors="coerce").fillna(1).iloc[0]
            ),
        )
        buses_out.at[dst_idx, "n_buses_simplified"] = int(buses_out.at[dst_idx, "n_buses_simplified"]) + int(
            buses_out.at[src_idx, "n_buses_simplified"]
        )
        if "original_country" in buses_out.columns:
            src_orig = pd.Series([buses_out.at[src_idx, "original_country"]], dtype="object")
            dst_orig = pd.Series([buses_out.at[dst_idx, "original_country"]], dtype="object")
            buses_out.at[dst_idx, "original_country"] = _unique_sorted_join(
                pd.concat([dst_orig, src_orig], ignore_index=True)
            )
        if "n_original_countries" in buses_out.columns and "original_country" in buses_out.columns:
            orig_vals = [
                x for x in str(buses_out.at[dst_idx, "original_country"]).split(",") if x and x.lower() != "nan"
            ]
            buses_out.at[dst_idx, "n_original_countries"] = len(sorted(set(orig_vals)))

    buses_out = buses_out.loc[~buses_out["bus_id"].astype(str).isin(merge_map.keys())].copy().reset_index(drop=True)

    def _map_bus_id(value: Any) -> str:
        key = str(value)
        return merge_map.get(key, key)

    lines_out = lines_red.copy()
    if not lines_out.empty:
        b0 = "bus0" if "bus0" in lines_out.columns else "u"
        b1 = "bus1" if "bus1" in lines_out.columns else "v"
        lines_out[b0] = lines_out[b0].astype(str).map(_map_bus_id)
        lines_out[b1] = lines_out[b1].astype(str).map(_map_bus_id)
        lines_out = lines_out.loc[lines_out[b0] != lines_out[b1]].copy().reset_index(drop=True)

    links_out = links_red.copy()
    if not links_out.empty:
        links_out["bus0"] = links_out["bus0"].astype(str).map(_map_bus_id)
        links_out["bus1"] = links_out["bus1"].astype(str).map(_map_bus_id)
        links_out = links_out.loc[links_out["bus0"] != links_out["bus1"]].copy().reset_index(drop=True)

    conv_out = conv_red.copy()
    if not conv_out.empty:
        conv_out["bus0"] = conv_out["bus0"].astype(str).map(_map_bus_id)
        conv_out["bus1"] = conv_out["bus1"].astype(str).map(_map_bus_id)
        conv_out = conv_out.loc[conv_out["bus0"] != conv_out["bus1"]].copy().reset_index(drop=True)

    tr_out = tr_red.copy()
    if not tr_out.empty:
        b0 = "bus0_red" if "bus0_red" in tr_out.columns else "bus0"
        b1 = "bus1_red" if "bus1_red" in tr_out.columns else "bus1"
        tr_out[b0] = tr_out[b0].astype(str).map(_map_bus_id)
        tr_out[b1] = tr_out[b1].astype(str).map(_map_bus_id)
        tr_out = tr_out.loc[tr_out[b0] != tr_out[b1]].copy().reset_index(drop=True)

    plants_out = plants_red.copy()
    if not plants_out.empty and "bus_id" in plants_out.columns:
        plants_out["bus_id"] = plants_out["bus_id"].astype(str).map(_map_bus_id)
        bus_country_out = buses_out.set_index("bus_id")["country"].to_dict()
        bus_country_label_out = buses_out.set_index("bus_id")["country_label"].to_dict()
        if "country" in plants_out.columns:
            plants_out["country"] = plants_out["bus_id"].astype(str).map(bus_country_out)
        if "country_label" in plants_out.columns:
            plants_out["country_label"] = plants_out["bus_id"].astype(str).map(bus_country_label_out)

        group_cols = [
            col
            for col in ["bus_id", "country", "country_label", "original_country", "Fueltype", "Technology", "Set"]
            if col in plants_out.columns
        ]
        agg_cols = {}
        if "Capacity" in plants_out.columns:
            agg_cols["Capacity"] = ("Capacity", "sum")
        if "n_plants" in plants_out.columns:
            agg_cols["n_plants"] = ("n_plants", "sum")
        plants_out = plants_out.groupby(group_cols, as_index=False).agg(**agg_cols)

    return buses_out, lines_out, links_out, conv_out, tr_out, plants_out


def _pre_prune_tiny_ac_leaf_nodes(
    buses_w: pd.DataFrame,
    lines_w: pd.DataFrame,
    links_w: pd.DataFrame,
    conv_w: pd.DataFrame,
    trafo_w: pd.DataFrame,
    plants_w: pd.DataFrame,
    busmap_precluster: pd.Series,
    *,
    merge_mode: str = "same_country",
    plant_bus_col: str = "assigned_bus_380",
    member_count_col: str = "n_buses_merged",
    max_member_buses: int = 2,
    max_total_capacity_mw: float = 300.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Contract tiny AC leaf buses before k-allocation and clustering.

    This changes the candidate clustering topology itself, so removed leaf buses do
    not consume any k-budget. The logic is intentionally conservative and mirrors
    the reduced-network leaf pruning as closely as possible.
    """

    merge_mode_norm = str(merge_mode).strip().lower()
    if merge_mode_norm not in {"same_country", "cross_border"}:
        raise ValueError("merge_mode must be 'same_country' or 'cross_border'")

    if buses_w.empty:
        return buses_w, lines_w, links_w, conv_w, trafo_w, plants_w, busmap_precluster

    B = buses_w.copy()
    B["bus_id"] = B["bus_id"].astype(str)
    if "dc" in B.columns:
        B["dc_bool"] = B["dc"].astype(str).str.lower().isin(["t", "true", "1", "yes", "y"])
    elif "dc_bool" in B.columns:
        B["dc_bool"] = B["dc_bool"].astype(bool)
    else:
        B["dc_bool"] = False

    if member_count_col in B.columns:
        B[member_count_col] = pd.to_numeric(B[member_count_col], errors="coerce").fillna(1).astype(int)
    else:
        B[member_count_col] = 1

    bus_meta = B.set_index("bus_id")
    ac_bus_ids = set(B.loc[~B["dc_bool"], "bus_id"].astype(str))
    country_counts = (
        B.loc[~B["dc_bool"]]
        .assign(country=B.loc[~B["dc_bool"], "country"].astype(str))
        .groupby("country")["bus_id"]
        .nunique()
        .to_dict()
    )

    plant_cap = pd.Series(dtype=float)
    if (not plants_w.empty) and (plant_bus_col in plants_w.columns):
        plant_cap = (
            plants_w.assign(
                _plant_bus=plants_w[plant_bus_col].astype(str),
                Capacity=pd.to_numeric(plants_w.get("Capacity", 0.0), errors="coerce").fillna(0.0),
            )
            .groupby("_plant_bus")["Capacity"]
            .sum()
        )

    neighbors: dict[str, set[str]] = {bus_id: set() for bus_id in ac_bus_ids}
    incident_branch_count: dict[str, int] = {bus_id: 0 for bus_id in ac_bus_ids}

    def _add_ac_edge(u: str, v: str) -> None:
        if u == v or u not in ac_bus_ids or v not in ac_bus_ids:
            return
        neighbors[u].add(v)
        neighbors[v].add(u)
        incident_branch_count[u] += 1
        incident_branch_count[v] += 1

    if not lines_w.empty:
        for u, v in lines_w[["bus0", "bus1"]].astype(str).itertuples(index=False, name=None):
            _add_ac_edge(str(u), str(v))

    if not trafo_w.empty:
        for u, v in trafo_w[["bus0", "bus1"]].astype(str).itertuples(index=False, name=None):
            _add_ac_edge(str(u), str(v))

    blocked_buses = set()
    if not links_w.empty:
        blocked_buses.update(links_w["bus0"].astype(str).tolist())
        blocked_buses.update(links_w["bus1"].astype(str).tolist())
    if not conv_w.empty:
        blocked_buses.update(conv_w["bus0"].astype(str).tolist())
        blocked_buses.update(conv_w["bus1"].astype(str).tolist())

    prelim_map: dict[str, str] = {}
    planned_country_merges: defaultdict[str, int] = defaultdict(int)
    for bus_id in ac_bus_ids:
        if bus_id not in bus_meta.index:
            continue
        if bus_id in blocked_buses:
            continue
        if int(bus_meta.at[bus_id, member_count_col]) > int(max_member_buses):
            continue
        if float(plant_cap.get(bus_id, 0.0)) > float(max_total_capacity_mw):
            continue
        if incident_branch_count.get(bus_id, 0) != 1:
            continue
        neigh = sorted(neighbors.get(bus_id, set()))
        if len(neigh) != 1:
            continue
        dst = neigh[0]
        if dst not in bus_meta.index:
            continue
        if bool(bus_meta.at[dst, "dc_bool"]):
            continue

        same_country = str(bus_meta.at[bus_id, "country"]) == str(bus_meta.at[dst, "country"])
        same_sync = str(bus_meta.at[bus_id, "sync_area"]) == str(bus_meta.at[dst, "sync_area"])
        same_subnet = str(bus_meta.at[bus_id, "sub_network"]) == str(bus_meta.at[dst, "sub_network"])
        if not (same_sync and same_subnet):
            continue

        if merge_mode_norm == "same_country":
            if not same_country:
                continue
        else:
            if same_country:
                continue
            src_country = str(bus_meta.at[bus_id, "country"])
            if int(country_counts.get(src_country, 0)) - int(planned_country_merges[src_country]) <= 1:
                continue

        prelim_map[bus_id] = dst
        if merge_mode_norm == "cross_border":
            planned_country_merges[str(bus_meta.at[bus_id, "country"])] += 1

    merge_map = {src: dst for src, dst in prelim_map.items() if dst not in prelim_map}
    if not merge_map:
        return buses_w, lines_w, links_w, conv_w, trafo_w, plants_w, busmap_precluster

    B_out = B.copy()
    for src, dst in merge_map.items():
        if src not in B_out["bus_id"].values or dst not in B_out["bus_id"].values:
            continue
        src_idx = B_out.index[B_out["bus_id"].astype(str).eq(src)]
        dst_idx = B_out.index[B_out["bus_id"].astype(str).eq(dst)]
        if len(src_idx) != 1 or len(dst_idx) != 1:
            continue
        src_idx = src_idx[0]
        dst_idx = dst_idx[0]

        if member_count_col in B_out.columns:
            B_out.at[dst_idx, member_count_col] = int(B_out.at[dst_idx, member_count_col]) + int(
                B_out.at[src_idx, member_count_col]
            )
        for col in ["voltage", "voltage_max_orig"]:
            if col in B_out.columns:
                B_out.at[dst_idx, col] = max(
                    pd.to_numeric(pd.Series([B_out.at[dst_idx, col]]), errors="coerce").fillna(0.0).iloc[0],
                    pd.to_numeric(pd.Series([B_out.at[src_idx, col]]), errors="coerce").fillna(0.0).iloc[0],
                )
        for col in ["voltage_min_orig"]:
            if col in B_out.columns:
                B_out.at[dst_idx, col] = min(
                    pd.to_numeric(pd.Series([B_out.at[dst_idx, col]]), errors="coerce").fillna(np.inf).iloc[0],
                    pd.to_numeric(pd.Series([B_out.at[src_idx, col]]), errors="coerce").fillna(np.inf).iloc[0],
                )
        if "country_original_raw" in B_out.columns:
            src_orig = pd.Series([B_out.at[src_idx, "country_original_raw"]], dtype="object")
            dst_orig = pd.Series([B_out.at[dst_idx, "country_original_raw"]], dtype="object")
            B_out.at[dst_idx, "country_original_raw"] = _unique_sorted_join(
                pd.concat([dst_orig, src_orig], ignore_index=True)
            )

    B_out = B_out.loc[~B_out["bus_id"].astype(str).isin(merge_map.keys())].copy().reset_index(drop=True)

    def _map_bus(value: Any) -> str:
        key = str(value)
        return merge_map.get(key, key)

    L_out = lines_w.copy()
    if not L_out.empty:
        L_out["bus0"] = L_out["bus0"].astype(str).map(_map_bus)
        L_out["bus1"] = L_out["bus1"].astype(str).map(_map_bus)
        L_out = L_out.loc[L_out["bus0"] != L_out["bus1"]].copy().reset_index(drop=True)

    LK_out = links_w.copy()
    if not LK_out.empty:
        LK_out["bus0"] = LK_out["bus0"].astype(str).map(_map_bus)
        LK_out["bus1"] = LK_out["bus1"].astype(str).map(_map_bus)
        LK_out = LK_out.loc[LK_out["bus0"] != LK_out["bus1"]].copy().reset_index(drop=True)

    CV_out = conv_w.copy()
    if not CV_out.empty:
        CV_out["bus0"] = CV_out["bus0"].astype(str).map(_map_bus)
        CV_out["bus1"] = CV_out["bus1"].astype(str).map(_map_bus)
        CV_out = CV_out.loc[CV_out["bus0"] != CV_out["bus1"]].copy().reset_index(drop=True)

    T_out = trafo_w.copy()
    if not T_out.empty:
        T_out["bus0"] = T_out["bus0"].astype(str).map(_map_bus)
        T_out["bus1"] = T_out["bus1"].astype(str).map(_map_bus)
        T_out = T_out.loc[T_out["bus0"] != T_out["bus1"]].copy().reset_index(drop=True)

    P_out = plants_w.copy()
    if (not P_out.empty) and (plant_bus_col in P_out.columns):
        P_out[plant_bus_col] = P_out[plant_bus_col].astype(str).map(_map_bus)

    busmap_df = pd.DataFrame(
        {
            "orig_bus_id": pd.Index(
                pd.Series(busmap_precluster.index, dtype="object").astype(str).values, dtype="object"
            ),
            "mapped_bus_id": pd.Series(busmap_precluster, copy=False, dtype="object").astype(str).map(_map_bus).values,
        }
    )
    busmap_out = pd.Series(
        busmap_df["mapped_bus_id"].to_numpy(),
        index=pd.Index(busmap_df["orig_bus_id"].to_numpy(), dtype="object"),
        name=busmap_precluster.name,
        dtype="object",
    )

    return B_out, L_out, LK_out, CV_out, T_out, P_out, busmap_out


def _prune_unused_buses(
    buses_red: pd.DataFrame,
    *,
    lines_red: pd.DataFrame,
    links_red: pd.DataFrame,
    conv_red: pd.DataFrame,
    tr_red: pd.DataFrame,
    plants_red: pd.DataFrame,
) -> pd.DataFrame:
    used = set()

    if not lines_red.empty:
        b0 = "bus0" if "bus0" in lines_red.columns else "u"
        b1 = "bus1" if "bus1" in lines_red.columns else "v"
        used.update(lines_red[b0].astype(str).tolist())
        used.update(lines_red[b1].astype(str).tolist())

    if not links_red.empty:
        used.update(links_red["bus0"].astype(str).tolist())
        used.update(links_red["bus1"].astype(str).tolist())

    if not conv_red.empty:
        used.update(conv_red["bus0"].astype(str).tolist())
        used.update(conv_red["bus1"].astype(str).tolist())

    if not tr_red.empty:
        b0 = "bus0_red" if "bus0_red" in tr_red.columns else "bus0"
        b1 = "bus1_red" if "bus1_red" in tr_red.columns else "bus1"
        used.update(tr_red[b0].astype(str).tolist())
        used.update(tr_red[b1].astype(str).tolist())

    if not plants_red.empty:
        used.update(plants_red["bus_id"].astype(str).tolist())

    out = buses_red.copy()
    out["bus_id"] = out["bus_id"].astype(str)
    out = out.loc[out["bus_id"].isin(used)].copy().reset_index(drop=True)
    return out


# ============================================================
# Full workflow
# ============================================================
def reduce_network(
    buses: pd.DataFrame,
    lines: pd.DataFrame,
    links: pd.DataFrame,
    converters: pd.DataFrame,
    transformers: pd.DataFrame,
    plants_assigned: pd.DataFrame,
    *,
    k_total: int = 256,
    method: str = "electrical_spectral",
    sync_collapse: bool = True,
    voltage_mode: str = "simplify_380",  # standard | simplify_380 | per_unit
    s_base_mva: float = 100.0,  # voltage_mode="per_unit"
    similarity: str = "electrical",  # electrical | geographical | dc_effective_reactance
    electrical_weight_mode: str = "b",  # b | b*s_nom
    aggregation_mode: str = "line_equivalent",  # line_equivalent | location_based
    line_length_factor: float = 1.0,
    effrx_k_nearest: int | None = 12,
    effrx_kernel: str = "exp",
    effrx_tau_scale: float = 1.0,
    hvdc_model: str = "pypsa_ac_links",  # explicit_dc | pypsa_ac_links
    country_load_mean: pd.Series | None = None,
    country_generation_capacity: pd.Series | None = None,
    generation_country_weight: float = 1.0,
    load_country_weight: float = 0.0,
    cesa_country_clusters: pd.DataFrame | None = None,
    plot_bus_position_mode: str = "medoid",
    pre_prune_tiny_ac_leaf_nodes: bool = True,
    pre_prune_tiny_cross_border_leaf_nodes: bool = True,
    prune_tiny_ac_leaf_nodes: bool = True,
    prune_tiny_cross_border_leaf_nodes: bool = True,
    tiny_ac_leaf_max_member_buses: int = 2,
    tiny_ac_leaf_max_capacity_mw: float = 300.0,
    res_profiles: dict | None = None,
    hybrid_electrical_weight: float = 0.5,
    spectral_tau_scale: float = 1.0,
    radial_preprocessing: dict | None = None,
    rescale_380_impedances: bool = False,
    fixed_islands: dict | None = None,
) -> dict[str, pd.DataFrame]:
    if voltage_mode not in {"standard", "simplify_380", "per_unit"}:
        raise ValueError("voltage_mode must be 'standard', 'simplify_380' or 'per_unit'")

    do_simplify_380 = voltage_mode == "simplify_380"
    cesa_country_clusters_n = _normalize_cesa_country_clusters(cesa_country_clusters)

    if cesa_country_clusters_n.empty:
        source_to_target = pd.Series(dtype="object")
        target_to_label = pd.Series(dtype="object")
    else:
        source_to_target = (
            cesa_country_clusters_n.drop_duplicates(subset=["source_country"])
            .set_index("source_country")["target_country"]
            .astype(str)
        )
        target_to_label = (
            cesa_country_clusters_n.drop_duplicates(subset=["target_country"])
            .set_index("target_country")["target_label"]
            .astype(str)
        )

    # Normalise the electrical input first, then apply country aggregates. The
    # reduced buses therefore inherit a clean AC topology and a traceable mapping
    # back to the source countries used for data regionalisation.
    island_options = fixed_islands or {}
    buses0 = add_sync_area_to_buses(
        mark_fixed_islands(_prep_buses(buses), lines, transformers, island_options),
        lines=lines,
        transformers=transformers,
    )
    lines0 = impute_zero_s_nom_by_country_voltage(_prep_lines(lines), buses0)
    links0 = _prep_edge_table(links, "link_id")
    conv0 = _prep_edge_table(converters, "converter_id")
    trafo0 = _prep_transformers(transformers)

    P0 = _drop_existing_plant_bus_metadata(plants_assigned.copy())
    P0["assigned_bus"] = P0["assigned_bus"].astype(str)
    P0 = P0.merge(
        buses0[["bus_id", "sync_area", "sync_node"]],
        left_on="assigned_bus",
        right_on="bus_id",
        how="left",
        suffixes=("", "_bus"),
    ).drop(columns=["bus_id"])

    if do_simplify_380:
        simp = simplify_network_to_380_equivalent(
            buses0,
            lines0,
            links0,
            conv0,
            trafo0,
            P0.rename(columns={"assigned_bus": "assigned_bus"}),
            rescale_impedances=rescale_380_impedances,
        )
        buses_w = simp["buses"].copy()
        lines_tmp = _prep_lines(simp["lines"]).drop(
            columns=["country0", "country1", "line_country", "s_nom_original", "s_nom_imputed", "s_nom_impute_source"],
            errors="ignore",
        )
        lines_w = impute_zero_s_nom_by_country_voltage(lines_tmp, buses_w)
        links_w = _prep_edge_table(simp["links"], "link_id")
        conv_w = _prep_edge_table(simp["converters"], "converter_id")
        trafo_w = _prep_transformers(simp["transformers"])
        plants_w = simp["plants"].copy()
        busmap_precluster = simp["busmap_380"].copy()
    else:
        buses_w = buses0.copy()
        buses_w["sub_network"] = np.where(
            buses_w["sync_area"].eq("CESA") & (~buses_w["dc_bool"]),
            "sn_0",
            np.nan,
        )
        lines_w = lines0.copy()
        links_w = links0.copy()
        conv_w = conv0.copy()
        trafo_w = trafo0.copy()
        plants_w = P0.copy()
        plants_w["assigned_bus_380"] = plants_w["assigned_bus"]
        bus_ids_precluster = buses0["bus_id"].astype(str).to_numpy(copy=True)
        busmap_precluster = pd.Series(
            bus_ids_precluster.copy(),
            index=pd.Index(bus_ids_precluster.copy(), dtype="object"),
            name="bus_id_380",
            dtype="object",
        )

    buses_w = _fill_missing_ac_sub_networks(buses_w, lines_w)
    buses_w["profile_region"] = buses_w["country"].astype(str)
    corsica_mask = buses_w["bus_id"].astype(str).str.contains("corsica", case=False)
    buses_w.loc[corsica_mask, "profile_region"] = "FR15"
    buses_w = _apply_profile_region_aliases(buses_w, (res_profiles or {}).get("profile_region_aliases"))
    buses_w = _apply_cesa_country_clusters_to_buses(buses_w, cesa_country_clusters_n)
    if country_generation_capacity is not None:
        # Validate coverage on the configured aggregates (e.g. RS/XK), without
        # turning absent target-year data into a zero-weight national input.
        country_generation_capacity = country_generation_capacity.dropna()
        country_load_mean = None if country_load_mean is None else country_load_mean.dropna()
    country_load_mean_work = _collapse_country_series(country_load_mean, source_to_target)
    country_generation_work = _collapse_country_series(country_generation_capacity, source_to_target)

    radial_options = radial_preprocessing or {}
    buses_w, lines_w, links_w, conv_w, trafo_w, plants_w, busmap_precluster, radial_audit = contract_radial(
        buses_w,
        lines_w,
        links_w,
        conv_w,
        trafo_w,
        plants_w,
        busmap_precluster,
        radial_options,
    )
    if radial_options.get("enabled", False):
        pre_prune_tiny_ac_leaf_nodes = False
        pre_prune_tiny_cross_border_leaf_nodes = False
        prune_tiny_ac_leaf_nodes = False
        prune_tiny_cross_border_leaf_nodes = False

    if pre_prune_tiny_ac_leaf_nodes:
        buses_w, lines_w, links_w, conv_w, trafo_w, plants_w, busmap_precluster = _pre_prune_tiny_ac_leaf_nodes(
            buses_w,
            lines_w,
            links_w,
            conv_w,
            trafo_w,
            plants_w,
            busmap_precluster,
            merge_mode="same_country",
            max_member_buses=tiny_ac_leaf_max_member_buses,
            max_total_capacity_mw=tiny_ac_leaf_max_capacity_mw,
        )

    if pre_prune_tiny_cross_border_leaf_nodes:
        buses_w, lines_w, links_w, conv_w, trafo_w, plants_w, busmap_precluster = _pre_prune_tiny_ac_leaf_nodes(
            buses_w,
            lines_w,
            links_w,
            conv_w,
            trafo_w,
            plants_w,
            busmap_precluster,
            merge_mode="cross_border",
            max_member_buses=tiny_ac_leaf_max_member_buses,
            max_total_capacity_mw=tiny_ac_leaf_max_capacity_mw,
        )

    # --------------------------------------------------------
    # AC-line table for internal electrical calculations
    # --------------------------------------------------------
    lines_cluster = _prepare_internal_line_table(
        lines_w,
        buses_w,
        voltage_mode=voltage_mode,
        s_base_mva=s_base_mva,
    )
    lines_output = lines_w.copy()

    # --------------------------------------------------------
    # Grouping logic:
    #   with 380-kV simplification  -> country x sub_network
    #   without simplification      -> country x voltage
    # --------------------------------------------------------
    if do_simplify_380:
        group_cols = ("country", "sub_network")
        grouping_mode = "country_x_subnetwork"
        plant_bus_col_for_alloc = "assigned_bus_380"
    else:
        group_cols = ("country", "voltage")
        grouping_mode = "country_x_voltage"
        plant_bus_col_for_alloc = "assigned_bus_380"  # equals assigned_bus in the non-380 case

    fixed_island_mask = buses_w["fixed_island"].fillna("").ne("") & ~buses_w["dc_bool"]
    mask_cluster_ac = (
        (~buses_w["dc_bool"])
        & ~fixed_island_mask
        & (buses_w["sync_area"].isin(["CESA", "SARDINIA_CORSICA"]) | (not sync_collapse))
    )
    buses_cluster = buses_w.loc[mask_cluster_ac].copy()
    if buses_cluster.empty:
        raise ValueError("No AC buses found for clustering after preprocessing/simplification.")

    alloc_df = _allocate_k_to_groups_from_generation(
        buses_cluster[["bus_id", *group_cols]],
        plants_w,
        k_total=k_total,
        group_cols=group_cols,
        plant_bus_col=plant_bus_col_for_alloc,
        country_load_mean=country_load_mean_work,
        country_generation_capacity=country_generation_work,
        generation_country_weight=generation_country_weight,
        load_country_weight=load_country_weight,
    )
    if "country" in alloc_df.columns:
        alloc_df["country_label"] = (
            alloc_df["country"].astype(str).map(target_to_label).fillna(alloc_df["country"].astype(str))
        )

    k_by_group = {}
    for _, row in alloc_df.iterrows():
        key = tuple(str(row[c]) for c in group_cols)
        k_by_group[key] = int(row["k_group"])

    if method == "electrical_spectral":
        cluster_s = cluster_electrical_spectral(
            buses_cluster,
            lines_cluster,
            k_by_group=k_by_group,
            group_cols=group_cols,
            similarity=similarity,
            electrical_weight_mode=electrical_weight_mode,
            random_state=0,
            effrx_k_nearest=effrx_k_nearest,
            effrx_kernel=effrx_kernel,
            effrx_tau_scale=effrx_tau_scale,
        )

    elif method in NON_SPECTRAL_METHODS:
        feature_options = dict(res_profiles or {})
        feature_options["excluded_island_regions"] = island_regions(island_options)
        cluster_s = cluster_modern(
            buses_cluster,
            lines_cluster,
            k_by_group=k_by_group,
            group_cols=group_cols,
            method=method,
            res_profiles=feature_options,
            hybrid_electrical_weight=hybrid_electrical_weight,
            spectral_tau_scale=spectral_tau_scale,
            all_ac_bus_ids=buses_w.loc[~buses_w.dc_bool, "bus_id"].astype(str).tolist(),
        )

    else:
        raise ValueError(f"method must be one of: {', '.join(METHODS)}")

    cluster_w = pd.Series(index=buses_w.index, dtype="object")

    if sync_collapse:
        mask_sync_all = buses_w["sync_node"].notna() & (~buses_w["sync_area"].eq("CESA"))
        # Keep explicit DC terminals separate from the equivalent AC node.
        mask_sync_all &= ~buses_w["dc_bool"]
        cluster_w.loc[mask_sync_all] = buses_w.loc[mask_sync_all, "sync_node"].values
    cluster_w.loc[fixed_island_mask] = buses_w.loc[fixed_island_mask, "sync_node"].values

    dc_keep_mask = buses_w["dc_bool"] & cluster_w.isna()
    cluster_w.loc[dc_keep_mask] = buses_w.loc[dc_keep_mask, "bus_id"].map(lambda x: f"cl_dc_keep_{x}")

    cluster_w.update(cluster_s)

    if cluster_w.isna().any():
        raise ValueError("Some simplified buses have no cluster assignment.")

    buses_w = buses_w.copy()
    buses_w["cluster_id"] = cluster_w.values
    bus_map_work = buses_w.set_index("bus_id")["cluster_id"].to_dict()

    # ---------------------------------------------------------
    # Country output label:
    # - For collapsed external sync areas use the sync-area label
    # - keep original country separately
    # ---------------------------------------------------------
    collapsed_sync_area_labels = {"GB", "IE_NOIE", "NORDICS"}
    collapsed_sync_mask = bool(sync_collapse) & buses_w["sync_area"].astype(str).isin(collapsed_sync_area_labels)
    ni_noncollapsed_mask = (
        (not bool(sync_collapse))
        & buses_w["sync_area"].astype(str).eq("IE_NOIE")
        & buses_w["country"].astype(str).isin(["GB", "UK"])
    )

    buses_w["original_country"] = buses_w["country_original_raw"].astype(str)
    buses_w["country_out"] = np.where(
        collapsed_sync_mask,
        buses_w["sync_area"].astype(str),
        np.where(
            ni_noncollapsed_mask,
            "NI",
            buses_w["country"].astype(str),
        ),
    )
    buses_w["country_label_out"] = np.where(
        collapsed_sync_mask,
        buses_w["sync_area"].astype(str),
        np.where(
            ni_noncollapsed_mask,
            "NI",
            buses_w["country_group_label"].astype(str),
        ),
    )

    busmap_precluster = _deduplicate_mapping_index(busmap_precluster, name="busmap_precluster")
    bus_map_final = busmap_precluster.map(pd.Series(bus_map_work)).rename("bus_id_red")
    bus_map_final = bus_map_final.reindex(pd.Index(buses0["bus_id"].astype(str).values, dtype="object"))

    buses0_clusters = buses0.copy()
    buses0_clusters["cluster_id"] = buses0_clusters["bus_id"].map(bus_map_final)
    if buses0_clusters["cluster_id"].isna().any():
        raise ValueError("Some original buses have no final cluster assignment.")

    def mode(s: pd.Series):
        s = s.dropna()
        return s.value_counts().idxmax() if len(s) else np.nan

    cluster_pos = _representative_cluster_positions(
        buses_w,
        mode=plot_bus_position_mode,
    )

    buses_red = buses_w.groupby("cluster_id", as_index=False).agg(
        voltage=("voltage", "max"),
        voltage_min=("voltage", "min"),
        voltage_max=("voltage", "max"),
        n_voltage_levels=("voltage", "nunique"),
        dc_bool=("dc_bool", "all"),
        country=("country_out", mode),
        country_label=("country_label_out", mode),
        original_country=("original_country", _unique_sorted_join),
        n_original_countries=("original_country", "nunique"),
        sync_area=("sync_area", mode),
        sub_network=("sub_network", mode),
        n_buses_simplified=("bus_id", "count"),
    )
    buses_red = buses_red.merge(cluster_pos, on="cluster_id", how="left")
    protected_zones = buses_w.loc[buses_w.bus_id.eq(CORSICA_AC), ["cluster_id"]].copy()
    buses_red["market_node"] = np.where(buses_red.cluster_id.isin(protected_zones.cluster_id), "FR15", "")
    buses_red["dc"] = buses_red["dc_bool"].map({True: "t", False: "f"})
    buses_red["bus_id"] = buses_red["cluster_id"]
    buses_red = buses_red[
        [
            "bus_id",
            "voltage",
            "voltage_min",
            "voltage_max",
            "n_voltage_levels",
            "dc",
            "lat",
            "lon",
            "country",
            "country_label",
            "market_node",
            "original_country",
            "n_original_countries",
            "sync_area",
            "sub_network",
            "n_buses_simplified",
        ]
    ]

    lines_work = lines_output.copy()

    lines_work["bus0_red"] = lines_work["bus0"].astype(str).map(bus_map_work)
    lines_work["bus1_red"] = lines_work["bus1"].astype(str).map(bus_map_work)
    lines_work = lines_work.dropna(subset=["bus0_red", "bus1_red"])
    lines_work = lines_work[lines_work["bus0_red"] != lines_work["bus1_red"]].copy()

    if aggregation_mode == "line_equivalent":
        lines_red = _aggregate_lines_line_equivalent(lines_work)
    elif aggregation_mode == "location_based":
        lines_red = _aggregate_lines_location_based(
            lines_work,
            buses_red,
            length_factor=line_length_factor,
        )
    else:
        raise ValueError("aggregation_mode must be 'line_equivalent' or 'location_based'")

    def keep_edge_individual(df: pd.DataFrame, cap_col: str | None = None, volt_col: str | None = None):
        D = df.copy()
        D["bus0"] = D["bus0"].astype(str).map(bus_map_work)
        D["bus1"] = D["bus1"].astype(str).map(bus_map_work)
        D = D.dropna(subset=["bus0", "bus1"])
        D = D[D["bus0"] != D["bus1"]].copy()
        if cap_col is not None and cap_col in D.columns:
            D[cap_col] = pd.to_numeric(D[cap_col], errors="coerce")
        if volt_col is not None and volt_col in D.columns:
            D[volt_col] = pd.to_numeric(D[volt_col], errors="coerce")
        return D.reset_index(drop=True)

    links_red = keep_edge_individual(links_w, cap_col="p_nom", volt_col="voltage")
    conv_red = keep_edge_individual(conv_w, cap_col="p_nom", volt_col="voltage")

    if hvdc_model not in {"explicit_dc", "pypsa_ac_links"}:
        raise ValueError("hvdc_model must be 'explicit_dc' or 'pypsa_ac_links'")

    if hvdc_model == "pypsa_ac_links":
        links_red, conv_red = _project_tyndp_reused_dc_links_to_ac_links(
            links_red,
            conv_red,
            buses_red,
        )
        links_red, conv_red = _collapse_point_to_point_hvdc_to_ac_links(
            links_red, conv_red, buses_red, fallback_length_factor=line_length_factor
        )

    T = trafo_w.copy()
    T["bus0_red"] = T["bus0"].astype(str).map(bus_map_work)
    T["bus1_red"] = T["bus1"].astype(str).map(bus_map_work)
    T = T.dropna(subset=["bus0_red", "bus1_red"])
    T = T[T["bus0_red"] != T["bus1_red"]].copy()
    for side in ("0", "1"):
        column = f"voltage_bus{side}"
        if column not in T:
            T[column] = T[f"bus{side}"].map(buses_w.set_index("bus_id")["voltage"])

    for c in ["voltage_bus0", "voltage_bus1", "s_nom"]:
        if c in T.columns:
            T[c] = pd.to_numeric(T[c], errors="coerce")

    tr_red = T.groupby(["bus0_red", "bus1_red", "voltage_bus0", "voltage_bus1"], as_index=False, dropna=False).agg(
        s_nom=("s_nom", "sum"), n_tr=("transformer_id", "count")
    )
    tr_red["transformer_id"] = [f"tr_{i}" for i in range(len(tr_red))]
    tr_red = tr_red[["transformer_id", "bus0_red", "bus1_red", "voltage_bus0", "voltage_bus1", "s_nom", "n_tr"]]

    P = plants_w.copy()
    P["bus_red"] = P["assigned_bus_380"].astype(str).map(bus_map_work)
    P = P.dropna(subset=["bus_red"]).copy()
    P["Capacity"] = pd.to_numeric(P.get("Capacity", 0.0), errors="coerce").fillna(0.0)
    storage_capacity_col = None
    for candidate in ("StorageCapacity_MWh", "storage_capacity_mwh", "storagecapacity_mwh"):
        if candidate in P.columns:
            storage_capacity_col = candidate
            break
    if storage_capacity_col is not None:
        P[storage_capacity_col] = pd.to_numeric(P[storage_capacity_col], errors="coerce")

    if "country_code" in P.columns:
        P["original_country"] = P["country_code"].astype(str)
    elif "Country" in P.columns:
        P["original_country"] = P["Country"].astype(str)
    elif "country" in P.columns:
        P["original_country"] = P["country"].astype(str)
    else:
        P["original_country"] = pd.NA

    bus_country_out = buses_red.set_index("bus_id")["country"].to_dict()
    bus_country_label_out = buses_red.set_index("bus_id")["country_label"].to_dict()
    P["country"] = P["bus_red"].astype(str).map(bus_country_out)
    P["country_label"] = P["bus_red"].astype(str).map(bus_country_label_out)

    plants_red = _aggregate_reduced_plants(
        P,
        storage_capacity_col=storage_capacity_col,
    )

    if hvdc_model == "pypsa_ac_links":
        links_red, conv_red = _prune_unanchored_dc_leaf_branches(
            links_red,
            conv_red,
            buses_red,
            plants_red,
        )
        links_red, conv_red = _collapse_point_to_point_hvdc_to_ac_links(
            links_red, conv_red, buses_red, fallback_length_factor=line_length_factor
        )
        links_red, conv_red = _project_capacity_redundant_dc_components_to_ac_links(
            links_red,
            conv_red,
            buses_red,
            plants_red,
        )
        links_red, conv_red = _prune_one_sided_dc_components(
            links_red,
            conv_red,
            buses_red,
            plants_red,
        )

    if prune_tiny_ac_leaf_nodes:
        buses_red, lines_red, links_red, conv_red, tr_red, plants_red = _contract_tiny_ac_leaf_nodes(
            buses_red,
            lines_red,
            links_red,
            conv_red,
            tr_red,
            plants_red,
            merge_mode="same_country",
            max_member_buses=tiny_ac_leaf_max_member_buses,
            max_total_capacity_mw=tiny_ac_leaf_max_capacity_mw,
        )

    if prune_tiny_cross_border_leaf_nodes:
        buses_red, lines_red, links_red, conv_red, tr_red, plants_red = _contract_tiny_ac_leaf_nodes(
            buses_red,
            lines_red,
            links_red,
            conv_red,
            tr_red,
            plants_red,
            merge_mode="cross_border",
            max_member_buses=tiny_ac_leaf_max_member_buses,
            max_total_capacity_mw=tiny_ac_leaf_max_capacity_mw,
        )

    # Remove unused (dc) buses
    buses_red = _prune_unused_buses(
        buses_red,
        lines_red=lines_red,
        links_red=links_red,
        conv_red=conv_red,
        tr_red=tr_red,
        plants_red=plants_red,
    )

    return {
        "country_group_allocation": alloc_df,
        "fixed_node_allocation": buses_w.loc[
            (~buses_w.dc_bool) & ~mask_cluster_ac,
            ["bus_id", "cluster_id", "country", "sync_area", "fixed_island"],
        ].assign(allocation_policy="outside_variable_k_total"),
        "node_budget_summary": pd.DataFrame(
            [
                {
                    "requested_variable_ac_nodes": int(k_total),
                    "allocated_variable_ac_nodes": int(cluster_s.nunique()),
                    "fixed_island_ac_nodes": int(buses_w.loc[fixed_island_mask, "cluster_id"].nunique()),
                    "fixed_external_ac_nodes": int(
                        buses_w.loc[(~buses_w.dc_bool) & ~mask_cluster_ac & ~fixed_island_mask, "cluster_id"].nunique()
                    ),
                    "output_ac_nodes": int(buses_red.dc.eq("f").sum()),
                    "output_dc_nodes": int(buses_red.dc.eq("t").sum()),
                }
            ]
        ),
        "busmap_380": busmap_precluster.reset_index().rename(columns={"index": "bus_id", "bus_id_380": "bus_id_380"}),
        "radial_contractions": radial_audit,
        "bus_map": pd.DataFrame({"bus_id": bus_map_final.index.astype(str), "bus_id_red": bus_map_final.values}),
        "buses_with_clusters": buses0_clusters[
            ["bus_id", "voltage", "dc_bool", "cluster_id", "lat", "lon", "country", "sync_area"]
        ],
        "buses_simplified_380": buses_w[
            [
                "bus_id",
                "voltage",
                "dc_bool",
                "country_out",
                "country_label_out",
                "original_country",
                "sync_area",
                "sub_network",
                "cluster_id",
                "lat",
                "lon",
            ]
        ].rename(columns={"country_out": "country", "country_label_out": "country_label"}),
        "buses": buses_red,
        "lines": lines_red,
        "links": links_red,
        "converters": conv_red,
        "transformers": tr_red,
        "plants": plants_red,
        "cesa_country_clusters": cesa_country_clusters_n,
        "grouping_mode": pd.DataFrame({"grouping_mode": [grouping_mode]}),
        "group_columns": pd.DataFrame({"group_col": list(group_cols)}),
        "hvdc_model": pd.DataFrame({"hvdc_model": [hvdc_model]}),
        "voltage_mode": pd.DataFrame(
            {"voltage_mode": [voltage_mode], "s_base_mva": [s_base_mva if voltage_mode == "per_unit" else np.nan]}
        ),
    }


# ============================================================
# Plot helpers
# ============================================================
def _country_plot_path(countries_path: str | Path | None) -> Path | None:
    raw_path = countries_path if countries_path is not None else COUNTRIES_URL
    if raw_path in (None, "", "None"):
        return None

    path = Path(raw_path)
    if not path.exists():
        return None
    if path.suffix.lower() == ".shp" and not path.with_suffix(".shx").exists():
        return None
    return path


def _try_plot_countries(
    ax,
    bbox=None,
    countries_path: str | Path | None = None,
    *,
    land_color: str = "#eeeeee",
    water_color: str = "white",
):
    ax.set_facecolor(water_color)
    ax.figure.set_facecolor(water_color)

    try:
        import geopandas as gpd

        plot_path = _country_plot_path(countries_path)
        if plot_path is None:
            return
        world = gpd.read_file(plot_path)

        if world.crs is not None and world.crs.to_string() != "EPSG:4326":
            world = world.to_crs("EPSG:4326")

        if bbox is not None:
            xmin, xmax, ymin, ymax = bbox
            world = world.cx[xmin:xmax, ymin:ymax]
            clip_geom = box(xmin, ymin, xmax, ymax)
            world = world.clip(clip_geom)

        world.plot(ax=ax, color=land_color, edgecolor="none", alpha=0.95, zorder=-5)
        world.boundary.plot(ax=ax, linewidth=0.6, color="black", alpha=0.8, zorder=0)

    except Exception as e:
        warnings.warn(f"Could not plot country boundaries: {e}", stacklevel=2)


def _snap_plot_points_to_land(
    plot_xy: pd.DataFrame,
    *,
    bbox=None,
    countries_path: str | Path | None = None,
    max_snap_distance_km: float = 20.0,
) -> pd.DataFrame:
    if plot_xy.empty:
        return plot_xy

    out = plot_xy.copy()
    try:
        import geopandas as gpd

        plot_path = _country_plot_path(countries_path)
        if plot_path is None:
            return out
        world = gpd.read_file(plot_path)

        if world.crs is not None and world.crs.to_string() != "EPSG:4326":
            world = world.to_crs("EPSG:4326")

        if bbox is not None:
            xmin, xmax, ymin, ymax = bbox
            world = world.cx[xmin:xmax, ymin:ymax]
            clip_geom = box(xmin, ymin, xmax, ymax)
            world = world.clip(clip_geom)

        if world.empty:
            return out

        land_geom = world.geometry.union_all() if hasattr(world.geometry, "union_all") else world.geometry.unary_union
        if land_geom.is_empty:
            return out

        for idx, row in out[["x", "y"]].dropna().iterrows():
            point = Point(float(row["x"]), float(row["y"]))
            if land_geom.covers(point):
                continue
            snapped, _ = nearest_points(land_geom, point)
            dist_km = float(
                _haversine_array(
                    [float(row["y"])],
                    [float(row["x"])],
                    [float(snapped.y)],
                    [float(snapped.x)],
                )[0]
            )
            if dist_km > float(max_snap_distance_km):
                continue
            out.at[idx, "x"] = float(snapped.x)
            out.at[idx, "y"] = float(snapped.y)

    except Exception as e:
        warnings.warn(f"Could not snap plot points to land: {e}", stacklevel=2)

    return out


def _bus_xy(buses: pd.DataFrame, *, buses_are_latlon: bool) -> pd.DataFrame:
    b = buses.copy()
    b["bus_id"] = b["bus_id"].astype(str)

    if buses_are_latlon:
        b["x"] = pd.to_numeric(b["lon"], errors="coerce")
        b["y"] = pd.to_numeric(b["lat"], errors="coerce")
    else:
        b["x"] = pd.to_numeric(b.get("x", b.get("lon")), errors="coerce")
        b["y"] = pd.to_numeric(b.get("y", b.get("lat")), errors="coerce")

    b = b.dropna(subset=["x", "y"])
    return b


def _attach_plot_xy(df: pd.DataFrame, bxy: pd.DataFrame, *, bus_col: str = "bus_id") -> pd.DataFrame:
    out = df.copy()
    for col in ["x", "y"]:
        if col in out.columns:
            out = out.drop(columns=col)

    out[bus_col] = out[bus_col].astype(str)
    return out.merge(
        bxy[["bus_id", "x", "y"]].rename(columns={"bus_id": bus_col}),
        on=bus_col,
        how="left",
    )


def _segments_from_edges(edges: pd.DataFrame, bxy: pd.DataFrame, bus0: str, bus1: str) -> np.ndarray:
    e = edges[[bus0, bus1]].copy()
    e[bus0] = e[bus0].astype(str)
    e[bus1] = e[bus1].astype(str)

    tmp0 = bxy.rename(columns={"bus_id": bus0, "x": "x0", "y": "y0"})[[bus0, "x0", "y0"]]
    tmp1 = bxy.rename(columns={"bus_id": bus1, "x": "x1", "y": "y1"})[[bus1, "x1", "y1"]]

    e = e.merge(tmp0, on=bus0, how="left").merge(tmp1, on=bus1, how="left")
    e = e.dropna(subset=["x0", "y0", "x1", "y1"])

    if e.empty:
        return np.zeros((0, 2, 2))
    return np.stack([e[["x0", "y0"]].values, e[["x1", "y1"]].values], axis=1)


def _capacity_to_marker_size(cap_mw: float, *, pie: bool = False) -> float:
    """
    Scatter size (points^2) derived from installed capacity [MW].
    For pie=True, use a slightly larger minimum size so pie charts stay readable.
    """
    cap_mw = max(float(cap_mw), 0.0)
    if pie:
        s = np.sqrt(cap_mw) * 0.9
        return float(np.clip(s, 20, 600))
    else:
        s = np.sqrt(cap_mw) * 0.8
        return float(np.clip(s, 6, 220))


def _transmission_linewidth(capacities_mw) -> np.ndarray:
    """One fixed square-root scale in points for AC, DC and their legend."""
    caps = np.asarray(capacities_mw, dtype=float)
    caps = np.where(np.isfinite(caps) & (caps > 0), caps, 0.0)
    return np.maximum(0.2, 0.6 * np.sqrt(caps / 1000.0))


def _transmission_segments(
    edges: pd.DataFrame, bxy: pd.DataFrame, *, capacity_col: str
) -> tuple[np.ndarray, np.ndarray]:
    """Sum parallel ratings per undirected corridor, for plotting only.

    AC s_nom is treated as active-power capacity in the DC approximation;
    it already includes circuits and must not be multiplied by them again.
    """
    if edges.empty:
        return np.zeros((0, 2, 2)), np.zeros(0)
    bus0, bus1 = ("bus0", "bus1") if "bus0" in edges else ("u", "v")
    pairs = np.sort(edges[[bus0, bus1]].astype(str).to_numpy(), axis=1)
    caps = pd.to_numeric(edges[capacity_col], errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(caps) & (caps >= 0)).all():
        raise ValueError(f"Invalid transmission capacity in {capacity_col}")
    corridors = pd.DataFrame({"bus0": pairs[:, 0], "bus1": pairs[:, 1], "capacity": caps})
    corridors = corridors.loc[corridors.bus0.ne(corridors.bus1)]
    corridors = corridors.groupby(["bus0", "bus1"], as_index=False)["capacity"].sum()
    for end in (0, 1):
        xy = bxy[["bus_id", "x", "y"]].rename(columns={"bus_id": f"bus{end}", "x": f"x{end}", "y": f"y{end}"})
        corridors = corridors.merge(xy, on=f"bus{end}", how="left", validate="many_to_one")
    corridors = corridors.loc[np.isfinite(corridors[["x0", "y0", "x1", "y1"]]).all(axis=1)]
    segments = np.stack([corridors[["x0", "y0"]].to_numpy(), corridors[["x1", "y1"]].to_numpy()], axis=1)
    return segments, corridors["capacity"].to_numpy()


def _format_capacity_label(cap_mw: float) -> str:
    cap_mw = float(cap_mw)
    if cap_mw >= 1000:
        return f"{cap_mw / 1000:.0f} GW"
    return f"{cap_mw:.0f} MW"


def _capacity_legend_values(capacities: np.ndarray | list[float]) -> list[float]:
    caps = np.asarray(capacities, dtype=float)
    caps = caps[np.isfinite(caps) & (caps > 0)]

    if caps.size == 0:
        return [1000, 5000, 10000]

    q = np.quantile(caps, [0.25, 0.7, 0.95])
    vals = []
    for x in q:
        if x < 1000:
            vals.append(max(100, round(x / 100) * 100))
        else:
            vals.append(max(1000, round(x / 1000) * 1000))

    vals = sorted(set(vals))
    while len(vals) < 3:
        vals.append(vals[-1] * 2)

    return vals[:3]


def _scatter_pie(
    ax,
    x: float,
    y: float,
    ratios: np.ndarray,
    colors: list[str],
    size: float,
    *,
    edgecolor: str = "white",
    linewidth: float = 0.25,
    outline_color: str = "#333333",
    outline_width: float = 0.35,
    alpha: float = 0.95,
    zorder: int = 5,
):
    """
    Draw a pie chart marker at position (x, y).
    size follows the same points^2 convention as ax.scatter.
    """
    ratios = np.asarray(ratios, dtype=float)
    ratios = ratios[np.isfinite(ratios)]
    if ratios.size == 0 or ratios.sum() <= 0:
        return

    ratios = ratios / ratios.sum()

    start = 0.0
    for frac, col in zip(ratios, colors):
        if frac <= 0:
            continue

        theta = np.linspace(2 * np.pi * start, 2 * np.pi * (start + frac), 40)
        verts = np.column_stack(
            [
                np.r_[0.0, np.cos(theta), 0.0],
                np.r_[0.0, np.sin(theta), 0.0],
            ]
        )

        ax.scatter(
            [x],
            [y],
            marker=verts,
            s=size,
            facecolor=col,
            edgecolors=edgecolor,
            linewidths=linewidth,
            alpha=alpha,
            zorder=zorder,
        )
        start += frac

    # Outer ring for better readability
    ax.scatter(
        [x],
        [y],
        marker="o",
        s=size,
        facecolors="none",
        edgecolors=outline_color,
        linewidths=outline_width,
        zorder=zorder + 0.1,
    )


def _add_plant_map_legends(
    ax,
    *,
    capacities_mw: np.ndarray | list[float],
    fuels_present: list[str],
    transmission_capacities_mw: np.ndarray | None = None,
):
    # --- Branch / bus legend ---
    branch_handles = [
        Line2D([0], [0], color=AC_COLOR, lw=1.5, linestyle="-", label="AC line"),
        Line2D([0], [0], color=HVDC_COLOR, lw=1.8, linestyle="--", label="HVDC link"),
        Line2D([0], [0], color=CONVERTER_COLOR, lw=1.5, linestyle="-.", label="Converter"),
        Line2D([0], [0], color=TRANSFORMER_COLOR, lw=1.2, linestyle=":", label="Transformer"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=AC_COLOR,
            markeredgecolor=AC_COLOR,
            markersize=5,
            label="AC bus",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=HVDC_COLOR,
            markeredgecolor="#444444",
            markersize=6,
            label="DC terminal",
        ),
    ]
    leg1 = ax.legend(
        handles=branch_handles,
        title="Grid elements",
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        borderaxespad=0,
        borderpad=0,
        frameon=False,
        fontsize=8,
        title_fontsize=9,
    )
    ax.add_artist(leg1)

    # --- Generation capacity legend ---
    cap_vals = _capacity_legend_values(capacities_mw)
    cap_handles = []
    for c in cap_vals:
        s = _capacity_to_marker_size(c, pie=True)
        cap_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                markerfacecolor="none",
                markeredgecolor="#333333",
                markersize=np.sqrt(s),
                label=_format_capacity_label(c),
            )
        )

    leg2 = ax.legend(
        handles=cap_handles,
        title="Generation capacity",
        loc="upper left",
        borderaxespad=0,
        borderpad=0,
        frameon=False,
        fontsize=8,
        title_fontsize=9,
    )
    ax.add_artist(leg2)

    # --- Fuel / technology legend ---
    fuel_handles = [Patch(facecolor=FUEL_COLORS.get(f, "#999999"), edgecolor="none", label=f) for f in fuels_present]
    fuel_columns = max(1, (len(fuel_handles) + 1) // 2)
    # Matplotlib fills columns first; interleave rows to preserve reading order.
    fuel_handles = [
        fuel_handles[index]
        for column in range(fuel_columns)
        for index in (column, column + fuel_columns)
        if index < len(fuel_handles)
    ]
    leg3 = ax.legend(
        handles=fuel_handles,
        title="Generation / Storage",
        loc="upper left",
        borderaxespad=0,
        borderpad=0,
        frameon=False,
        fontsize=8,
        title_fontsize=9,
        ncol=fuel_columns,
        labelspacing=0.3,
        columnspacing=0.8,
        handlelength=1.2,
        handletextpad=0.4,
    )
    legends = [leg1, leg2]

    if transmission_capacities_mw is not None:
        ax.add_artist(leg3)
        transmission_handles = [
            Line2D(
                [0],
                [0],
                color=AC_COLOR,
                lw=float(_transmission_linewidth(c)),
                label=_format_capacity_label(c),
            )
            for c in _capacity_legend_values(transmission_capacities_mw)
        ]
        leg4 = ax.legend(
            handles=transmission_handles,
            title="Transmission capacity",
            loc="upper left",
            borderaxespad=0,
            borderpad=0,
            frameon=False,
            fontsize=8,
            title_fontsize=9,
        )
        legends.append(leg4)

    # Place the short legends first; the fuel legend follows below the colourbar.
    ax.apply_aspect()
    fig = ax.figure
    gap_px = 8.0 * fig.dpi / 72.0
    map_bounds = ax.get_window_extent()
    left_px = map_bounds.x0
    top_px = map_bounds.y0 - gap_px
    x, top = fig.transFigure.inverted().transform((left_px, top_px))
    for legend in legends:
        legend.set_bbox_to_anchor((x, top), transform=fig.transFigure)
        bounds = legend.get_window_extent()
        x = fig.transFigure.inverted().transform((bounds.x1 + gap_px, bounds.y1))[0]
    return legends, leg3


def _add_voltage_map_legends(
    ax,
    *,
    voltages_present: list[int],
):
    # AC voltage levels
    voltage_handles = [
        Line2D(
            [0],
            [0],
            color=voltage_color(int(v)),
            lw=2.0,
            linestyle="-",
            label=f"AC {int(v)} kV",
        )
        for v in voltages_present
    ]

    other_handles = [
        Line2D([0], [0], color=HVDC_COLOR, lw=2.0, linestyle="--", label="HVDC link"),
        Line2D([0], [0], color=CONVERTER_COLOR, lw=1.6, linestyle="-.", label="Converter"),
        Line2D([0], [0], color=TRANSFORMER_COLOR, lw=1.4, linestyle=":", label="Transformer"),
    ]

    leg1 = ax.legend(
        handles=voltage_handles + other_handles,
        title="Lines / branches",
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        frameon=False,
        fontsize=8,
        title_fontsize=9,
    )
    ax.add_artist(leg1)

    bus_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=AC_COLOR,
            markeredgecolor=AC_COLOR,
            markersize=5,
            label="AC bus",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=HVDC_COLOR,
            markeredgecolor="#444444",
            markersize=6,
            label="DC terminal",
        ),
    ]

    leg2 = ax.legend(
        handles=bus_handles,
        title="Buses",
        loc="upper left",
        bbox_to_anchor=(0.20, 0.99),
        frameon=False,
        fontsize=8,
        title_fontsize=9,
    )
    ax.add_artist(leg2)


def _allocate_plot_mean_load(shares: pd.DataFrame, country_means: pd.Series) -> pd.DataFrame:
    """Convert within-country shares to whole-system mean-load weights."""
    result = shares[["country", "bus", "load_share"]].copy()
    means = pd.to_numeric(country_means, errors="raise")
    if means.index.has_duplicates or not np.isfinite(means).all() or means.lt(0).any():
        raise ValueError("Invalid or duplicate country mean loads")
    if not np.isfinite(result.load_share).all() or result.load_share.lt(0).any():
        raise ValueError("Invalid within-country load shares")
    if not np.allclose(result.groupby("country").load_share.sum(), 1.0, rtol=0, atol=1e-8):
        raise ValueError("Within-country load shares must sum to one")
    result["country_mean_load_mw"] = result.country.map(means)
    if result.country_mean_load_mw.isna().any():
        missing = sorted(result.loc[result.country_mean_load_mw.isna(), "country"].unique())
        raise ValueError(f"Missing mean load for heatmap countries: {missing}")
    result["mean_load_mw"] = result.load_share * result.country_mean_load_mw
    total = float(result.mean_load_mw.sum())
    if total <= 0:
        raise ValueError("The heatmap requires positive modeled system load")
    result["system_load_share"] = result.mean_load_mw / total
    return result.rename(columns={"bus": "bus_id", "load_share": "within_country_load_share"})


def _historical_plot_load_means(settings: dict[str, Any]) -> pd.Series:
    """Read complete plot weights, with an explicit legacy-cache compatibility path."""
    from timeseries.export_tyndp2024_timeseries import frame_to_cube, repair_negative_country_load

    def read_means(path):
        frame = pd.read_csv(path, sep=";")
        if frame.groupby("country").country_load_mean_mw.nunique(dropna=False).gt(1).any():
            raise ValueError(f"Conflicting country mean loads: {path}")
        return frame.groupby("country").country_load_mean_mw.first()

    override = settings.get("load_heatmap_country_mean_csv")
    if override:
        config = settings.get("config_path")
        path = resolve_path(override, base_dir=Path(config).parent if config else None)
        means = read_means(path)
        means.attrs["sources"] = [str(path)]
        return means
    path = settings.get("country_load_mean_csv")
    if not path:
        means = read_entsoe_country_mean_load(settings["entsoe_load_dir"], year=settings["load_year"])
        means.attrs["sources"] = [str(settings["entsoe_load_dir"])]
        return means
    path = Path(path)
    means = read_means(path)
    sources = [str(path)]
    legacy = path.name == "country_load_mean_maintenance.csv"
    if legacy:
        if "NI" in means:
            raise ValueError("Legacy load-cache convention changed; set load_heatmap_country_mean_csv explicitly")
        # These recovered caches label the post-Brexit UK/NI-only observation GB.
        means = means.rename(index={"GB": "NI"})
        if not settings.get("load_heatmap_2025_gb_eraa", False):
            raise ValueError(
                "Legacy 2025 weights lack mainland GB load. Set load_heatmap_2025_gb_eraa: true "
                "to use ERAA-2023 target-2025 GB demand, or provide load_heatmap_country_mean_csv (GB and NI separate)."
            )
        source = Path(settings["tyndp_data_root"]) / "raw/load/eraa2023/2025/eraa2023_load_UK00_2025.csv"
        frame = pd.read_csv(source, sep=";")
        if set(frame.Zone.unique()) != {"UK00"}:
            raise ValueError(f"Unexpected ERAA market node in {source}")
        profile = frame_to_cube(
            frame,
            years=settings["country_weight_weather_years"],
            year_column="Year",
            date_column="Date",
            hour_column="Hour",
            value_column="Demand",
            hour_base=1,
            missing_full_year_policy="hourly_mean",
            profile_label=source.name,
        )
        repair_negative_country_load(profile, settings["country_weight_weather_years"])
        means.loc["GB"] = float(profile.mean())
        sources.append(str(source))
    means.attrs["sources"] = sources
    means.attrs["mainland_gb_eraa_target_2025_fallback"] = legacy
    if legacy:
        means.attrs["mainland_gb_weather_years"] = settings["country_weight_weather_years"]
    return means


def plant_map_load_weights(out_dir: Path, settings: dict[str, Any]) -> pd.DataFrame:
    """Common country-based comparison baseline, independent of capacity variant."""
    from load import load_disaggregation_runner as load
    from load.tyndp2024_load_profiles import hourly_load_profile

    bus_path = out_dir / "buses.csv"
    original_path = out_dir / "buses_with_clusters.csv"
    cluster_map = load.merge_country_cluster_maps(
        load.derive_network_country_map(bus_path),
        load.read_country_cluster_map(out_dir / "cesa_country_clusters.csv"),
    )
    original = load.load_original_buses(original_path, load.load_target_bus_ids(bus_path), cluster_map)
    proxy_path = Path(settings["project_root"]) / "datashapes/nuts3_shapes_pop2021_gdp2024.geojson"
    proxies = load.load_nuts3_proxies(proxy_path, cluster_map)
    shares = load.compute_cluster_shares(original, proxies, population_weight=0.4, gdp_weight=0.6, distance_alpha=1.0)
    frame = pd.DataFrame([row for rows in shares.values() for row in rows])
    original_frame = pd.read_csv(original_path, sep=";", keep_default_na=False)
    mainland_gb = (
        original_frame.country.eq("GB")
        & original_frame.sync_area.ne("IE_NOIE")
        & original_frame.cluster_id.astype(str).isin(load.load_target_bus_ids(bus_path))
    ).any()
    year = int(settings["target_year"])
    if year > 2025:
        means = prepare_tyndp_country_weights(settings)["country_load_mean_mw"].dropna().copy()
        # Grid budgets include UKNI in GB; the load allocation keeps it separate.
        ni_path = Path(settings["tyndp_data_root"]) / f"raw/load/tyndp2024/{year}/tyndp2024_load_UKNI_{year}.csv"
        source = hourly_load_profile(
            ni_path,
            target_year=year,
            weather_years=settings["country_weight_weather_years"],
            scenario="National Trends",
            recover_export_metadata=True,
        )
        if source is None:
            raise ValueError(f"Missing Northern Ireland mean load: {ni_path}")
        means.loc["NI"] = float(np.mean(source[2]))
        means.loc["GB"] -= means.loc["NI"]
        if not mainland_gb:
            means = means.drop("GB")
    else:
        means = _historical_plot_load_means(settings)
        # If only Northern Ireland is modeled, retain the historical GB-labelled load there.
        if not mainland_gb and "GB" in means:
            means = means.drop("GB") if "NI" in means else means.rename(index={"GB": "NI"})
    source_audit = dict(means.attrs)
    if means.index.has_duplicates or not np.isfinite(means).all() or means.lt(0).any():
        raise ValueError("Invalid or duplicate source country mean loads")
    means.index = means.index.map(lambda country: load.map_country_code(country, cluster_map))
    means = means.groupby(level=0).sum(min_count=1)
    result = _allocate_plot_mean_load(frame, means)
    result.attrs["proxy_path"] = str(proxy_path)
    result.attrs["fallback_proxy_countries"] = sorted(set(original) - set(proxies))
    result.attrs["load_sources"] = source_audit
    return result


def _weighted_load_density(
    node_xy_km: np.ndarray,
    weights: np.ndarray,
    x_km: np.ndarray,
    y_km: np.ndarray,
    land_mask: np.ndarray,
    *,
    bandwidth_km: float = 75.0,
    cell_area_km2: float = 100.0,
) -> np.ndarray:
    """Add fixed-bandwidth Gaussian kernels, conserving each weight on land."""
    xy, weights = np.asarray(node_xy_km, dtype=float), np.asarray(weights, dtype=float)
    if (
        xy.shape != (len(weights), 2)
        or not np.isfinite(xy).all()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
    ):
        raise ValueError("Invalid load heatmap coordinates or weights")
    if not np.isfinite([bandwidth_km, cell_area_km2]).all() or min(bandwidth_km, cell_area_km2) <= 0:
        raise ValueError("Heatmap bandwidth and cell area must be positive and finite")
    density = np.zeros_like(x_km, dtype=float)
    for (x, y), weight in zip(xy, weights / weights.sum()):
        if weight == 0:
            continue
        kernel = np.exp(-0.5 * (((x_km - x) / bandwidth_km) ** 2 + ((y_km - y) / bandwidth_km) ** 2))
        kernel[~land_mask] = 0.0
        mass = float(kernel.sum())
        if mass <= 0:
            raise ValueError("No land cells within reach of a positive-load node")
        density += weight * kernel / mass
    # Percent of system mean load per 10,000 square kilometres (not per pixel).
    return density * (100.0 * 10000.0 / cell_area_km2)


def _add_load_heatmap(ax, bxy, mean_load_mw, *, bbox, countries_path, bandwidth_km, vmax):
    import geopandas as gpd
    from matplotlib.colors import Normalize
    from matplotlib.path import Path as PlotPath
    from pyproj import Transformer
    from shapely import contains_xy
    from shapely.geometry.polygon import orient

    if not np.isfinite(vmax) or vmax <= 0:
        raise ValueError("Heatmap color maximum must be positive and finite")
    land = gpd.read_file(_country_plot_path(countries_path)).to_crs(4326)
    extent = bbox if bbox is not None else DEFAULT_BBOX
    xmin, xmax, ymin, ymax = map(float, extent)
    geometry = land.geometry.union_all().intersection(box(xmin, ymin, xmax, ymax))
    if geometry.is_empty:
        raise ValueError("No country geometry in the load heatmap extent")
    to_metric = Transformer.from_crs(4326, 3035, always_xy=True)
    to_lonlat = Transformer.from_crs(3035, 4326, always_xy=True)
    metric_land = gpd.GeoSeries([geometry], crs=4326).to_crs(3035).iloc[0]
    left, bottom, right, top = np.asarray(metric_land.bounds) / 1000.0
    step = 10.0
    xe = np.arange(np.floor(left / step) * step, np.ceil(right / step) * step + step, step)
    ye = np.arange(np.floor(bottom / step) * step, np.ceil(top / step) * step + step, step)
    x, y = np.meshgrid((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2)
    mask = contains_xy(metric_land, x * 1000, y * 1000)
    weights = pd.Series(mean_load_mw, dtype=float).copy()
    weights.index = weights.index.astype(str)
    if weights.index.has_duplicates or not np.isfinite(weights).all() or weights.lt(0).any():
        raise ValueError("Invalid nodal mean loads")
    nodes = bxy.set_index("bus_id").reindex(weights.index)
    if not np.isfinite(nodes[["x", "y"]].to_numpy()).all():
        raise ValueError("Missing coordinates for load heatmap nodes")
    positive = weights.gt(0)
    if not (nodes.loc[positive, "x"].between(xmin, xmax) & nodes.loc[positive, "y"].between(ymin, ymax)).all():
        raise ValueError("Heatmap extent excludes positive-load nodes")
    nx_m, ny_m = to_metric.transform(nodes.x.to_numpy(), nodes.y.to_numpy())
    density = _weighted_load_density(
        np.column_stack([nx_m, ny_m]) / 1000,
        weights.to_numpy(),
        x,
        y,
        mask,
        bandwidth_km=bandwidth_km,
        cell_area_km2=step**2,
    )
    ex, ey = np.meshgrid(xe * 1000, ye * 1000)
    lon, lat = to_lonlat.transform(ex, ey)
    mesh = ax.pcolormesh(
        lon,
        lat,
        np.ma.masked_where(~mask, density),
        cmap=LOAD_HEATMAP_CMAP,
        norm=Normalize(0, vmax),
        shading="flat",
        rasterized=True,
        edgecolors="none",
        zorder=-4,
    )
    # Clip the raster's coastal cells to the exact land outline as well.
    polygons = [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)
    rings = [ring for polygon in polygons for ring in (orient(polygon).exterior, *orient(polygon).interiors)]
    clip = PlotPath.make_compound_path(*[PlotPath(np.asarray(ring.coords)) for ring in rings])
    mesh.set_clip_path(clip, ax.transData)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    return mesh, float(density.max())


def plot_reduced_plants_maps(out_dir: Path, settings: dict[str, Any], *, allow_missing_load: bool = False) -> None:
    """Write both map variants without rerunning reduction or disaggregation."""
    tables = {
        name: pd.read_csv(out_dir / f"{name}.csv", sep=";", dtype={"bus_id": str}, keep_default_na=False)
        for name in ("buses", "lines", "links", "plants", "converters", "transformers")
    }
    options = dict(
        title="",
        scale_transmission_capacity=True,
        **tables,
        buses_are_latlon=True,
        plant_bus_col="bus_id",
        bbox=settings["bbox"],
        countries_path=settings["countries_shapefile"],
        snap_plot_positions_to_land=settings["snap_plot_positions_to_land"],
        snap_plot_max_distance_km=settings["snap_plot_max_distance_km"],
    )
    try:
        weights = plant_map_load_weights(out_dir, settings)
    except (FileNotFoundError, ValueError) as exc:
        if not allow_missing_load:
            raise
        warnings.warn(f"Load heatmap unavailable for {out_dir.name}: {exc}", stacklevel=2)
        weights = None
    bandwidth = float(settings.get("load_heatmap_bandwidth_km", 75.0))
    vmax = float(settings.get("load_heatmap_vmax", 2.0))
    variants = [("reduced_plants_map", {})]
    if weights is not None:
        means = weights.groupby("bus_id").mean_load_mw.sum()
        variants.append(
            (
                "reduced_plants_map_load_share",
                dict(
                    mean_load_mw=means,
                    load_heatmap_bandwidth_km=bandwidth,
                    load_heatmap_vmax=vmax,
                ),
            )
        )
    for name, extra in variants:
        temporary = out_dir / f"{name}.{os.getpid()}.tmp.svg"
        try:
            plot_plants_map(out_svg=temporary, **options, **extra)
            os.replace(temporary, out_dir / f"{name}.svg")
        finally:
            temporary.unlink(missing_ok=True)
    if weights is None:
        return
    weights.to_csv(out_dir / "reduced_plants_map_load_weights.csv", sep=";", index=False)
    audit = {
        "target_year": int(settings["target_year"]),
        "mean_system_load_mw": float(means.sum()),
        "allocation": "Common grid-comparison baseline: country mean loads, 40% population / 60% GDP, distance alpha 1; not market-zone-specific downstream loads",
        "load_source": str(settings["country_load_mean_csv"])
        if int(settings["target_year"]) == 2025
        else str(Path(settings["tyndp_data_root"]) / f"raw/load/tyndp2024/{settings['target_year']}"),
        "weather_years": settings["country_weight_weather_years"]
        if int(settings["target_year"]) > 2025
        else [settings["load_year"]],
        "spatial_proxy": {key: value for key, value in weights.attrs.items() if key != "load_sources"},
        "load_source_details": weights.attrs.get("load_sources", {}),
        "crs": "EPSG:3035",
        "cell_km": 10,
        "gaussian_sigma_km": bandwidth,
        "coastal_normalization": "Each kernel is normalized on land inside the displayed extent; numerical integral is 100%",
        "color_units": "% of modeled system mean load per 10000 km2",
        "color_limits": [0, vmax],
        "colormap": f"cmcrameri.{LOAD_HEATMAP_CMAP.name}",
        "colormap_source": "https://www.fabiocrameri.ch/colourmaps/",
        "color_direction": "low load density: light; high load density: dark",
        "colors": [to_hex(LOAD_HEATMAP_CMAP(value)) for value in (0.0, 0.5, 1.0)],
    }
    (out_dir / "reduced_plants_map_load_share.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


def plot_plants_map(
    *,
    out_svg: Path,
    title: str,
    buses_are_latlon: bool,
    plant_bus_col: str,
    plant_fuel_col: str = "Fueltype",
    plant_cap_col: str = "Capacity",
    buses: pd.DataFrame,
    lines: pd.DataFrame,
    plants: pd.DataFrame,
    links: pd.DataFrame | None = None,
    transformers: pd.DataFrame | None = None,
    converters: pd.DataFrame | None = None,
    bbox=None,
    countries_path: str | Path | None = None,
    snap_plot_positions_to_land: bool = False,
    snap_plot_max_distance_km: float = 20.0,
    downsample_lines: int | None = None,
    downsample_links: int | None = None,
    downsample_transformers: int | None = None,
    downsample_converters: int | None = None,
    scale_transmission_capacity: bool = False,
    mean_load_mw: pd.Series | None = None,
    load_heatmap_bandwidth_km: float = 75.0,
    load_heatmap_vmax: float = 2.0,
):
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    bxy = _bus_xy(buses, buses_are_latlon=buses_are_latlon)
    if snap_plot_positions_to_land:
        bxy = _snap_plot_points_to_land(
            bxy,
            bbox=bbox,
            countries_path=countries_path,
            max_snap_distance_km=snap_plot_max_distance_km,
        )

    fig, ax = plt.subplots(figsize=(14, 11), dpi=140)
    ax.set_title(title)
    ax.set_axis_off()
    _try_plot_countries(
        ax,
        bbox=bbox,
        countries_path=countries_path,
        water_color="white",
        land_color=to_hex(LOAD_HEATMAP_CMAP(0.0)) if mean_load_mw is not None else "#eeeeee",
    )
    heatmap = None
    if mean_load_mw is not None:
        heatmap, heatmap_max = _add_load_heatmap(
            ax,
            bxy,
            mean_load_mw,
            bbox=bbox,
            countries_path=countries_path,
            bandwidth_km=load_heatmap_bandwidth_km,
            vmax=load_heatmap_vmax,
        )

    # --- AC lines ---
    transmission_caps = []
    if scale_transmission_capacity:
        seg, ac_caps = _transmission_segments(lines, bxy, capacity_col="s_nom")
        transmission_caps.extend(ac_caps)
        ac_widths = _transmission_linewidth(ac_caps)
    else:
        seg = _segments_from_edges(
            lines,
            bxy,
            bus0=("bus0" if "bus0" in lines.columns else "u"),
            bus1=("bus1" if "bus1" in lines.columns else "v"),
        )
        ac_widths = np.full(len(seg), 0.25)

    if downsample_lines is not None and len(seg) > downsample_lines:
        rng = np.random.default_rng(0)
        sample = rng.choice(len(seg), size=downsample_lines, replace=False)
        seg, ac_widths = seg[sample], ac_widths[sample]

    if len(seg) > 0:
        ax.add_collection(
            LineCollection(
                seg,
                linewidths=ac_widths,
                alpha=0.7 if scale_transmission_capacity else 0.35,
                color=AC_COLOR,
            )
        )

    # --- HVDC links ---
    if links is not None and len(links) > 0:
        D = links.copy()
        b0 = "bus0" if "bus0" in D.columns else ("u" if "u" in D.columns else None)
        b1 = "bus1" if "bus1" in D.columns else ("v" if "v" in D.columns else None)

        if b0 is not None and b1 is not None:
            if scale_transmission_capacity:
                seg_dc, dc_caps = _transmission_segments(D, bxy, capacity_col="p_nom")
                transmission_caps.extend(dc_caps)
                dc_widths = _transmission_linewidth(dc_caps)
            else:
                seg_dc = _segments_from_edges(D, bxy, bus0=b0, bus1=b1)
                dc_widths = np.full(len(seg_dc), 1.0)
            if downsample_links is not None and len(seg_dc) > downsample_links:
                rng = np.random.default_rng(10)
                sample = rng.choice(len(seg_dc), size=downsample_links, replace=False)
                seg_dc, dc_widths = seg_dc[sample], dc_widths[sample]
            if len(seg_dc) > 0:
                ax.add_collection(
                    LineCollection(seg_dc, linewidths=dc_widths, alpha=0.7, color=HVDC_COLOR, linestyles="dashed")
                )

    # --- Converters ---
    if converters is not None and len(converters) > 0:
        C = converters.copy()

        b0 = "bus0" if "bus0" in C.columns else ("u" if "u" in C.columns else None)
        b1 = "bus1" if "bus1" in C.columns else ("v" if "v" in C.columns else None)

        if b0 is not None and b1 is not None:
            seg_cv = _segments_from_edges(C, bxy, bus0=b0, bus1=b1)

            if downsample_converters is not None and len(seg_cv) > downsample_converters:
                rng = np.random.default_rng(30)
                seg_cv = seg_cv[rng.choice(len(seg_cv), size=downsample_converters, replace=False)]

            if len(seg_cv) > 0:
                ax.add_collection(
                    LineCollection(
                        seg_cv,
                        linewidths=0.7,
                        alpha=0.75,
                        color=CONVERTER_COLOR,
                        linestyles="dashdot",
                    )
                )

    # --- Transformers ---
    if transformers is not None and len(transformers) > 0:
        T = transformers.copy()

        b0 = "bus0_red" if "bus0_red" in T.columns else ("bus0" if "bus0" in T.columns else None)
        b1 = "bus1_red" if "bus1_red" in T.columns else ("bus1" if "bus1" in T.columns else None)

        if b0 is not None and b1 is not None:
            seg_tr = _segments_from_edges(T, bxy, bus0=b0, bus1=b1)

            if downsample_transformers is not None and len(seg_tr) > downsample_transformers:
                rng = np.random.default_rng(20)
                seg_tr = seg_tr[rng.choice(len(seg_tr), size=downsample_transformers, replace=False)]

            if len(seg_tr) > 0:
                ax.add_collection(
                    LineCollection(
                        seg_tr,
                        linewidths=0.5,
                        alpha=0.5,
                        color=TRANSFORMER_COLOR,
                        linestyles="dotted",
                    )
                )

    bplot = _attach_plot_xy(buses, bxy).dropna(subset=["x", "y"])

    if "dc" in bplot.columns:
        dc_mask = bplot["dc"].astype(str).str.lower().isin(["t", "true", "1", "yes", "y"])
    elif "dc_bool" in bplot.columns:
        dc_mask = bplot["dc_bool"].astype(bool)
    else:
        dc_mask = pd.Series(False, index=bplot.index)

    # AC buses
    ax.scatter(
        bplot.loc[~dc_mask, "x"].values,
        bplot.loc[~dc_mask, "y"].values,
        s=1.0,
        alpha=0.25,
        color=AC_COLOR,
        zorder=2,
    )

    # DC buses
    ax.scatter(
        bplot.loc[dc_mask, "x"].values,
        bplot.loc[dc_mask, "y"].values,
        s=8.0,
        alpha=0.9,
        color=HVDC_COLOR,
        edgecolors="#444444",
        marker="s",
        zorder=3,
    )

    # --- Plants ---
    P = plants.copy()
    P[plant_bus_col] = P[plant_bus_col].astype(str)
    P[plant_fuel_col] = P[plant_fuel_col].astype(str)
    P[plant_cap_col] = pd.to_numeric(P[plant_cap_col], errors="coerce").fillna(0.0)

    Pagg = (
        P.groupby([plant_bus_col, plant_fuel_col], as_index=False)
        .agg(**{plant_cap_col: (plant_cap_col, "sum")})
        .rename(columns={plant_bus_col: "bus_id"})
    )

    Pagg = _attach_plot_xy(Pagg, bxy).dropna(subset=["x", "y"])

    fuels_present = []
    capacities_mw = np.array([])

    if not Pagg.empty:
        fuel_order = list(FUEL_COLORS.keys())
        Pagg["_fuel_order"] = pd.Categorical(
            Pagg[plant_fuel_col],
            categories=fuel_order,
            ordered=True,
        )
        Pagg = Pagg.sort_values(["bus_id", "_fuel_order", plant_fuel_col])

        total_by_bus = (
            Pagg.groupby("bus_id", as_index=False)[plant_cap_col].sum().rename(columns={plant_cap_col: "total_cap_mw"})
        )

        Pagg = Pagg.merge(total_by_bus, on="bus_id", how="left")

        for _bus_id, g in Pagg.groupby("bus_id", sort=False):
            x = g["x"].iloc[0]
            y = g["y"].iloc[0]
            total_cap = float(g["total_cap_mw"].iloc[0])

            vals = g[plant_cap_col].values.astype(float)
            ratios = vals / vals.sum() if vals.sum() > 0 else np.ones_like(vals) / len(vals)
            colors = [FUEL_COLORS.get(f, "#999999") for f in g[plant_fuel_col].values]
            size = _capacity_to_marker_size(total_cap, pie=True)

            _scatter_pie(
                ax,
                x=x,
                y=y,
                ratios=ratios,
                colors=colors,
                size=size,
                zorder=5,
            )

        fuels_present = sorted(
            Pagg[plant_fuel_col].dropna().astype(str).unique().tolist(),
            key=lambda f: (list(FUEL_COLORS.keys()).index(f) if f in FUEL_COLORS else 999, f),
        )

        capacities_mw = total_by_bus["total_cap_mw"].values

    if bbox is not None:
        # Keep the same frame in both variants; masked heatmap cells extend beyond it.
        xmin, xmax, ymin, ymax = bbox
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
    else:
        ax.autoscale()
    ax.set_aspect("equal", adjustable="box")
    fig.subplots_adjust(left=0.03, right=0.99, bottom=0.135, top=0.985)
    footer_legends, fuel_legend = _add_plant_map_legends(
        ax,
        capacities_mw=capacities_mw,
        fuels_present=fuels_present,
        transmission_capacities_mw=np.asarray(transmission_caps) if scale_transmission_capacity else None,
    )
    map_bounds = ax.get_window_extent()
    points_to_pixels = fig.dpi / 72.0
    footer_right = max(legend.get_window_extent().x1 for legend in footer_legends)
    colorbar_left_px = footer_right + 16.0 * points_to_pixels
    # Reserve the same colourbar space in the variant without a heatmap.
    fuel_top_px = map_bounds.y0 - 48.0 * points_to_pixels
    if heatmap is not None:
        fig.canvas.draw()
        reference_title = footer_legends[0].get_title()
        bar_top_px = reference_title.get_window_extent().y0 - 4.0 * points_to_pixels
        points_to_axes = points_to_pixels / map_bounds.height
        colorbar_left = (colorbar_left_px - map_bounds.x0) / map_bounds.width
        colorbar_bottom = (bar_top_px - map_bounds.y0) / map_bounds.height - 6.0 * points_to_axes
        cax = ax.inset_axes([colorbar_left, colorbar_bottom, 1.0 - colorbar_left, 6.0 * points_to_axes])
        colorbar = fig.colorbar(
            heatmap,
            cax=cax,
            orientation="horizontal",
            extend="max" if heatmap_max > load_heatmap_vmax else "neither",
        )
        colorbar.set_label(
            r"Mean load density [% of system load / 10,000 km$^2$]",
            fontsize=reference_title.get_fontsize(),
        )
        colorbar.ax.xaxis.set_label_position("top")
        colorbar.ax.xaxis.label.set_verticalalignment("baseline")
        # Share the legend-title baseline across raster and SVG rendering.
        colorbar.ax.xaxis.set_label_coords(
            (colorbar_left_px + map_bounds.x1) / (2.0 * fig.bbox.width),
            reference_title.get_position()[1],
            transform=blended_transform_factory(fig.transFigure, reference_title.get_transform()),
        )
        colorbar.ax.tick_params(labelsize=8, length=2)
        colorbar.outline.set_linewidth(0.5)
        fig.canvas.draw()
        fuel_top_px = min(
            fuel_top_px,
            cax.get_tightbbox(fig.canvas.get_renderer()).y0 - 8.0 * points_to_pixels,
        )
    fuel_width = fuel_legend.get_window_extent().width
    fuel_left_px = (colorbar_left_px + map_bounds.x1 - fuel_width) / 2.0
    # Narrow map extents can make the wide fuel legend reach beneath a short legend.
    for legend in footer_legends:
        bounds = legend.get_window_extent()
        if fuel_left_px < bounds.x1 and fuel_left_px + fuel_width > bounds.x0:
            fuel_top_px = min(fuel_top_px, bounds.y0 - 8.0 * points_to_pixels)
    fuel_legend.set_bbox_to_anchor(
        fig.transFigure.inverted().transform((fuel_left_px, fuel_top_px)),
        transform=fig.transFigure,
    )
    fig.savefig(out_svg, format="svg")
    plt.close(fig)


def plot_voltage_map(
    *,
    out_svg: Path,
    title: str,
    buses: pd.DataFrame,
    lines: pd.DataFrame,
    links: pd.DataFrame | None,
    buses_are_latlon: bool,
    converters: pd.DataFrame | None = None,
    transformers: pd.DataFrame | None = None,
    bbox=None,
    countries_path: str | Path | None = None,
    snap_plot_positions_to_land: bool = False,
    snap_plot_max_distance_km: float = 20.0,
    downsample_lines: int | None = None,
    downsample_links: int | None = None,
    downsample_converters: int | None = None,
    downsample_transformers: int | None = None,
):
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    bxy = _bus_xy(buses, buses_are_latlon=buses_are_latlon)
    if snap_plot_positions_to_land:
        bxy = _snap_plot_points_to_land(
            bxy,
            bbox=bbox,
            countries_path=countries_path,
            max_snap_distance_km=snap_plot_max_distance_km,
        )

    fig, ax = plt.subplots(figsize=(14, 10), dpi=140)
    ax.set_title(title)
    ax.set_axis_off()
    _try_plot_countries(ax, bbox=bbox, countries_path=countries_path)

    # --- AC lines by voltage ---
    L = lines.copy()
    if "voltage" in L.columns:
        L["voltage"] = pd.to_numeric(L["voltage"], errors="coerce").astype("Int64")
    else:
        L["voltage"] = pd.NA

    bus0 = "bus0" if "bus0" in L.columns else "u"
    bus1 = "bus1" if "bus1" in L.columns else "v"

    if downsample_lines is not None and len(L) > downsample_lines:
        rng = np.random.default_rng(1)
        L = L.iloc[rng.choice(len(L), size=downsample_lines, replace=False)].copy()

    for v in sorted([vv for vv in pd.unique(L["voltage"]) if pd.notna(vv)]):
        Lv = L[L["voltage"] == v]
        if Lv.empty:
            continue
        seg = _segments_from_edges(Lv, bxy, bus0=bus0, bus1=bus1)
        if len(seg) == 0:
            continue
        col = voltage_color(int(v))
        lw = 0.6 if int(v) >= 380 else 0.45
        ax.add_collection(LineCollection(seg, linewidths=lw, alpha=0.8, color=col))

    # --- HVDC links ---
    if links is not None and len(links) > 0:
        D = links.copy()
        b0 = "bus0" if "bus0" in D.columns else ("u" if "u" in D.columns else None)
        b1 = "bus1" if "bus1" in D.columns else ("v" if "v" in D.columns else None)
        if b0 is not None and b1 is not None:
            seg = _segments_from_edges(D, bxy, bus0=b0, bus1=b1)
            if downsample_links is not None and len(seg) > downsample_links:
                rng = np.random.default_rng(11)
                seg = seg[rng.choice(len(seg), size=downsample_links, replace=False)]
            if len(seg) > 0:
                ax.add_collection(
                    LineCollection(
                        seg,
                        linewidths=1.2,
                        alpha=0.85,
                        color=HVDC_COLOR,
                        linestyles="dashed",
                    )
                )

    # --- Converters ---
    if converters is not None and len(converters) > 0:
        C = converters.copy()
        b0 = "bus0" if "bus0" in C.columns else ("u" if "u" in C.columns else None)
        b1 = "bus1" if "bus1" in C.columns else ("v" if "v" in C.columns else None)

        if b0 is not None and b1 is not None:
            seg_cv = _segments_from_edges(C, bxy, bus0=b0, bus1=b1)

            if downsample_converters is not None and len(seg_cv) > downsample_converters:
                rng = np.random.default_rng(31)
                seg_cv = seg_cv[rng.choice(len(seg_cv), size=downsample_converters, replace=False)]

            if len(seg_cv) > 0:
                ax.add_collection(
                    LineCollection(
                        seg_cv,
                        linewidths=0.7,
                        alpha=0.8,
                        color=CONVERTER_COLOR,
                        linestyles="dashdot",
                    )
                )

    # --- Transformers ---
    if transformers is not None and len(transformers) > 0:
        T = transformers.copy()
        b0 = "bus0_red" if "bus0_red" in T.columns else ("bus0" if "bus0" in T.columns else None)
        b1 = "bus1_red" if "bus1_red" in T.columns else ("bus1" if "bus1" in T.columns else None)

        if b0 is not None and b1 is not None:
            seg_tr = _segments_from_edges(T, bxy, bus0=b0, bus1=b1)

            if downsample_transformers is not None and len(seg_tr) > downsample_transformers:
                rng = np.random.default_rng(21)
                seg_tr = seg_tr[rng.choice(len(seg_tr), size=downsample_transformers, replace=False)]

            if len(seg_tr) > 0:
                ax.add_collection(
                    LineCollection(
                        seg_tr,
                        linewidths=0.5,
                        alpha=0.5,
                        color=TRANSFORMER_COLOR,
                        linestyles="dotted",
                    )
                )

    # --- AC/DC buses ---
    bplot = _attach_plot_xy(buses, bxy).dropna(subset=["x", "y"])

    if "dc" in bplot.columns:
        dc_mask = bplot["dc"].astype(str).str.lower().isin(["t", "true", "1", "yes", "y"])
    elif "dc_bool" in bplot.columns:
        dc_mask = bplot["dc_bool"].astype(bool)
    else:
        dc_mask = pd.Series(False, index=bplot.index)

    ax.scatter(
        bplot.loc[~dc_mask, "x"].values,
        bplot.loc[~dc_mask, "y"].values,
        s=1.0,
        alpha=0.25,
        color=AC_COLOR,
        zorder=2,
    )

    ax.scatter(
        bplot.loc[dc_mask, "x"].values,
        bplot.loc[dc_mask, "y"].values,
        s=8.0,
        alpha=0.9,
        color=HVDC_COLOR,
        edgecolors="#444444",
        marker="s",
        zorder=3,
    )

    voltages_present = sorted([int(v) for v in pd.unique(lines["voltage"]) if pd.notna(v)])

    _add_voltage_map_legends(
        ax,
        voltages_present=voltages_present,
    )

    ax.autoscale()
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(out_svg, format="svg")
    plt.close(fig)


# ============================================================
# Diagnostics
# ============================================================
def diagnose_reduced_network(red: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """
    Diagnostics for the reduced network.

    Checks in particular:
    - isolated buses in the full graph
    - plants on DC buses
    - plants on isolated buses
    - remaining explicit DC buses / converters
    - mixed AC/DC links
    - DC components
    """
    buses = red["buses"].copy()
    lines = red.get("lines", pd.DataFrame()).copy()
    links = red.get("links", pd.DataFrame()).copy()
    converters = red.get("converters", pd.DataFrame()).copy()
    transformers = red.get("transformers", pd.DataFrame()).copy()
    plants = red.get("plants", pd.DataFrame()).copy()

    buses["bus_id"] = buses["bus_id"].astype(str)

    if "dc" in buses.columns:
        buses["is_dc"] = buses["dc"].astype(str).str.lower().isin(["t", "true", "1", "yes", "y"])
    elif "dc_bool" in buses.columns:
        buses["is_dc"] = buses["dc_bool"].astype(bool)
    else:
        buses["is_dc"] = False

    bus_is_dc = buses.set_index("bus_id")["is_dc"].to_dict()

    # ---------------------------------------------------------
    # Overall graph assembled from all branch types
    # ---------------------------------------------------------
    G = nx.Graph()
    G.add_nodes_from(buses["bus_id"].tolist())

    def _add_edges(df: pd.DataFrame, b0_candidates: tuple[str, ...], b1_candidates: tuple[str, ...], edge_type: str):
        if df is None or df.empty:
            return

        D = df.copy()
        b0 = next((c for c in b0_candidates if c in D.columns), None)
        b1 = next((c for c in b1_candidates if c in D.columns), None)
        if b0 is None or b1 is None:
            return

        D[b0] = D[b0].astype(str)
        D[b1] = D[b1].astype(str)
        D = D.dropna(subset=[b0, b1])
        D = D.loc[D[b0] != D[b1], [b0, b1]].copy()

        for u, v in D.itertuples(index=False, name=None):
            G.add_edge(str(u), str(v), edge_type=edge_type)

    _add_edges(lines, ("bus0", "u"), ("bus1", "v"), "line")
    _add_edges(links, ("bus0", "u"), ("bus1", "v"), "link")
    _add_edges(converters, ("bus0", "u"), ("bus1", "v"), "converter")
    _add_edges(transformers, ("bus0_red", "bus0"), ("bus1_red", "bus1"), "transformer")

    degree = pd.Series(dict(G.degree()), name="degree")
    buses_diag = buses.copy()
    buses_diag["degree"] = buses_diag["bus_id"].map(degree).fillna(0).astype(int)

    isolated_buses = buses_diag.loc[buses_diag["degree"] == 0].copy()

    # ---------------------------------------------------------
    # Plant
    # ---------------------------------------------------------
    plants_diag = plants.copy()
    if not plants_diag.empty:
        plants_diag["bus_id"] = plants_diag["bus_id"].astype(str)
        plants_diag = plants_diag.merge(
            buses_diag[["bus_id", "is_dc", "degree", "country", "sync_area"]], on="bus_id", how="left"
        )
    else:
        plants_diag = pd.DataFrame()

    plants_on_dc = (
        plants_diag.loc[plants_diag["is_dc"].fillna(False)].copy() if not plants_diag.empty else pd.DataFrame()
    )
    plants_on_isolated = (
        plants_diag.loc[plants_diag["degree"].fillna(0).astype(int) == 0].copy()
        if not plants_diag.empty
        else pd.DataFrame()
    )

    # ---------------------------------------------------------
    # Link
    # ---------------------------------------------------------
    links_diag = links.copy()
    if not links_diag.empty:
        links_diag["bus0"] = links_diag["bus0"].astype(str)
        links_diag["bus1"] = links_diag["bus1"].astype(str)
        links_diag["bus0_is_dc"] = links_diag["bus0"].map(bus_is_dc)
        links_diag["bus1_is_dc"] = links_diag["bus1"].map(bus_is_dc)

        links_diag["link_topology"] = np.select(
            [
                links_diag["bus0_is_dc"].fillna(False) & links_diag["bus1_is_dc"].fillna(False),
                (~links_diag["bus0_is_dc"].fillna(False)) & (~links_diag["bus1_is_dc"].fillna(False)),
            ],
            [
                "dc_dc",
                "ac_ac",
            ],
            default="ac_dc_mixed",
        )
    else:
        links_diag = pd.DataFrame()

    mixed_links = (
        links_diag.loc[links_diag["link_topology"] == "ac_dc_mixed"].copy() if not links_diag.empty else pd.DataFrame()
    )
    dc_dc_links = (
        links_diag.loc[links_diag["link_topology"] == "dc_dc"].copy() if not links_diag.empty else pd.DataFrame()
    )
    ac_ac_links = (
        links_diag.loc[links_diag["link_topology"] == "ac_ac"].copy() if not links_diag.empty else pd.DataFrame()
    )

    # ---------------------------------------------------------
    # Converter
    # ---------------------------------------------------------
    conv_diag = converters.copy()
    if not conv_diag.empty:
        conv_diag["bus0"] = conv_diag["bus0"].astype(str)
        conv_diag["bus1"] = conv_diag["bus1"].astype(str)
        conv_diag["bus0_is_dc"] = conv_diag["bus0"].map(bus_is_dc)
        conv_diag["bus1_is_dc"] = conv_diag["bus1"].map(bus_is_dc)

        conv_diag["converter_topology"] = np.select(
            [
                conv_diag["bus0_is_dc"].fillna(False) & conv_diag["bus1_is_dc"].fillna(False),
                (~conv_diag["bus0_is_dc"].fillna(False)) & (~conv_diag["bus1_is_dc"].fillna(False)),
            ],
            [
                "dc_dc",
                "ac_ac",
            ],
            default="ac_dc_mixed",
        )
    else:
        conv_diag = pd.DataFrame()

    strange_converters = (
        conv_diag.loc[conv_diag["converter_topology"] != "ac_dc_mixed"].copy()
        if not conv_diag.empty
        else pd.DataFrame()
    )

    # ---------------------------------------------------------
    # DC
    # ---------------------------------------------------------
    dc_nodes = set(buses_diag.loc[buses_diag["is_dc"], "bus_id"].astype(str))
    Gdc = nx.Graph()
    Gdc.add_nodes_from(dc_nodes)

    # only links/converters/transformers/lines whose both endpoints are DC
    for D, b0c, b1c in [
        (links, ("bus0", "u"), ("bus1", "v")),
        (converters, ("bus0", "u"), ("bus1", "v")),
        (transformers, ("bus0_red", "bus0"), ("bus1_red", "bus1")),
        (lines, ("bus0", "u"), ("bus1", "v")),
    ]:
        if D is None or D.empty:
            continue
        X = D.copy()
        b0 = next((c for c in b0c if c in X.columns), None)
        b1 = next((c for c in b1c if c in X.columns), None)
        if b0 is None or b1 is None:
            continue
        X[b0] = X[b0].astype(str)
        X[b1] = X[b1].astype(str)
        for u, v in X[[b0, b1]].dropna().itertuples(index=False, name=None):
            if (u in dc_nodes) and (v in dc_nodes) and (u != v):
                Gdc.add_edge(u, v)

    dc_components = []
    for cid, comp in enumerate(nx.connected_components(Gdc)):
        comp = sorted(comp)
        dc_components.append(
            {
                "dc_component_id": cid,
                "n_buses": len(comp),
                "buses": ",".join(comp),
            }
        )
    dc_components_df = pd.DataFrame(dc_components)

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------
    summary = pd.DataFrame(
        {
            "metric": [
                "n_buses",
                "n_isolated_buses",
                "n_dc_buses",
                "n_plants",
                "n_plants_on_dc",
                "n_plants_on_isolated",
                "n_links",
                "n_links_ac_ac",
                "n_links_dc_dc",
                "n_links_ac_dc_mixed",
                "n_converters",
                "n_strange_converters",
                "n_dc_components",
            ],
            "value": [
                len(buses_diag),
                len(isolated_buses),
                int(buses_diag["is_dc"].sum()),
                len(plants_diag),
                len(plants_on_dc),
                len(plants_on_isolated),
                len(links_diag),
                len(ac_ac_links),
                len(dc_dc_links),
                len(mixed_links),
                len(conv_diag),
                len(strange_converters),
                len(dc_components_df),
            ],
        }
    )

    return {
        "summary": summary,
        "buses_with_degree": buses_diag,
        "isolated_buses": isolated_buses,
        "plants_diagnostic": plants_diag,
        "plants_on_dc_buses": plants_on_dc,
        "plants_on_isolated_buses": plants_on_isolated,
        "links_diagnostic": links_diag,
        "mixed_ac_dc_links": mixed_links,
        "dc_dc_links": dc_dc_links,
        "ac_ac_links": ac_ac_links,
        "converters_diagnostic": conv_diag,
        "strange_converters": strange_converters,
        "dc_components": dc_components_df,
    }


# ============================================================
# MAIN
# ============================================================
def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reduced-grid scenarios from a YAML config.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML scenario config (a flattened suite case or a raw-export template). Without it, built-in defaults that differ from the study cases are used.",
    )
    parser.add_argument("--target-year", type=int, choices=[2025, 2030, 2040], default=None)
    parser.add_argument("--check", action="store_true", help="Check inputs without reducing the grid")
    return parser.parse_args(argv)


def _coerce_config_bool(value: Any, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, np.integer)):
        return bool(value)
    txt = str(value).strip().lower()
    if txt in {"true", "t", "yes", "y", "on", "1"}:
        return True
    if txt in {"false", "f", "no", "n", "off", "0", ""}:
        return False
    raise ValueError(f"{name} must be a boolean-like value, got: {value!r}")


def default_grid_settings() -> dict[str, Any]:
    project_root = DEFAULT_PROJECT_ROOT
    return {
        "scenario_name": "default_grid_reduction",
        "project_root": str(project_root),
        "countries_shapefile": str(DEFAULT_COUNTRIES_URL),
        "entsoe_load_dir": str(DEFAULT_ENTSOE_LOAD_DIR),
        "country_load_mean_csv": None,
        "country_load_mean_csv_2025": None,
        "tyndp_data_root": None,
        "country_weight_weather_years": list(WEATHER_YEARS),
        "country_reductions_csv": str(project_root / "country_reductions.csv"),
        "base_data_dir": str(project_root / "grid"),
        "output_root": None,
        "sync_collapse": True,
        "include_tyndp2020": True,
        "target_year": 2030,
        "tyndp_base_snapshot_year": 2025,
        "k_total": 128,
        "load_year": 2025,
        "generation_country_weight": 0.5,
        "load_country_weight": 0.5,
        "voltage_mode": "simplify_380",
        "s_base_mva": 100.0,
        "hvdc_model": "pypsa_ac_links",
        "write_raw_outputs": False,
        "raw_only": False,
        "raw_output_case_name": "raw_tyndp2020_network",
        "raw_output_dir": None,
        "network_case_prefix": "",
        "network_case_suffix": "",
        "snap_plot_positions_to_land": True,
        "snap_plot_max_distance_km": 20.0,
        "plot_bus_position_mode": "medoid",
        "pre_prune_tiny_ac_leaf_nodes": True,
        "pre_prune_tiny_cross_border_leaf_nodes": True,
        "prune_tiny_ac_leaf_nodes": True,
        "prune_tiny_cross_border_leaf_nodes": True,
        "tiny_ac_leaf_max_member_buses": 2,
        "tiny_ac_leaf_max_capacity_mw": 300.0,
        "aggregation_modes": ["line_equivalent"],
        "similarities": ["dc_effective_reactance"],
        "methods": [DEFAULT_METHOD],
        "res_profiles": {},
        "hybrid_electrical_weight": 0.5,
        "spectral_tau_scale": 1.0,
        "radial_preprocessing": {"enabled": False},
        "rescale_380_impedances": False,
        "corsica": {"enabled": False},
        "fixed_islands": {"enabled": False},
        "selected_country_cluster_codes": list(DEFAULT_CESA_COUNTRY_CLUSTER_CODES),
        "excluded_country_cluster_codes": [],
        "excluded_countries": [],
        "bbox": list(DEFAULT_BBOX),
        "paths": {
            "plants": str(project_root / "grid" / "sources" / "xiong2025_v07" / "plants_with_bus.csv"),
            "lines": str(project_root / "grid" / "sources" / "xiong2025_v07" / "lines.csv"),
            "links": str(project_root / "grid" / "sources" / "xiong2025_v07" / "links.csv"),
            "buses": str(project_root / "grid" / "sources" / "xiong2025_v07" / "buses.csv"),
            "converters": str(project_root / "grid" / "sources" / "xiong2025_v07" / "converters.csv"),
            "transformers": str(project_root / "grid" / "sources" / "xiong2025_v07" / "transformers.csv"),
        },
    }


def resolve_grid_settings(args: argparse.Namespace) -> dict[str, Any]:
    settings = default_grid_settings()
    config_path = Path(args.config).resolve() if args.config is not None else None

    if config_path is not None:
        settings = deep_merge(settings, load_yaml_like(config_path))
    if getattr(args, "target_year", None) is not None:
        settings["target_year"] = args.target_year
    for key in ("output_root", "country_load_mean_csv", "raw_output_dir"):
        if settings.get(key):
            settings[key] = str(settings[key]).format(target_year=settings["target_year"])

    base_dir = config_path.parent if config_path is not None else None
    project_root = resolve_path(settings["project_root"], base_dir=base_dir)
    if project_root is None:
        raise ValueError("project_root could not be resolved.")

    settings["project_root"] = project_root
    settings["config_path"] = config_path
    settings["scenario_name"] = str(
        settings.get("scenario_name") or (config_path.stem if config_path is not None else "default_grid_reduction")
    )
    settings["countries_shapefile"] = resolve_path(settings["countries_shapefile"], base_dir=base_dir)
    settings["entsoe_load_dir"] = resolve_path(settings["entsoe_load_dir"], base_dir=base_dir)
    settings["country_load_mean_csv"] = resolve_path(settings.get("country_load_mean_csv"), base_dir=base_dir)
    settings["tyndp_data_root"] = (
        resolve_path(settings.get("tyndp_data_root"), base_dir=base_dir) or project_root.parent
    )
    settings["country_weight_weather_years"] = sorted(set(map(int, settings["country_weight_weather_years"])))
    if not settings["country_weight_weather_years"]:
        raise ValueError("country_weight_weather_years must not be empty")
    if int(settings["target_year"]) == 2025:
        settings["country_load_mean_csv"] = settings["country_load_mean_csv"] or resolve_path(
            settings.get("country_load_mean_csv_2025"), base_dir=base_dir
        )
    elif settings["country_load_mean_csv"] is not None:
        raise ValueError(
            "country_load_mean_csv is historical (2025 only); regenerate future-year configs for TYNDP weights"
        )
    if int(settings["target_year"]) > 2025:
        settings["load_year"] = int(settings["target_year"])
    settings["country_reductions_csv"] = resolve_path(settings["country_reductions_csv"], base_dir=base_dir)
    settings["base_data_dir"] = resolve_path(settings["base_data_dir"], base_dir=base_dir)

    settings["output_root"] = resolve_path(settings.get("output_root"), base_dir=base_dir)
    settings["raw_output_dir"] = (resolve_path(settings.get("raw_output_dir"), base_dir=base_dir)
                                  or project_root / "grid/raw" / str(settings["target_year"]))
    if settings["output_root"] is None:
        if settings["include_tyndp2020"]:
            settings["output_root"] = project_root / "modified" / f"target_year_{settings['target_year']}"
        else:
            settings["output_root"] = project_root / "modified"
    settings["write_raw_outputs"] = _coerce_config_bool(
        settings.get("write_raw_outputs", False),
        name="write_raw_outputs",
    )
    settings["raw_only"] = _coerce_config_bool(
        settings.get("raw_only", False),
        name="raw_only",
    )
    if settings["raw_only"] and not settings["write_raw_outputs"]:
        raise ValueError("raw_only requires write_raw_outputs: true")
    settings["raw_output_case_name"] = str(settings.get("raw_output_case_name") or "raw_tyndp2020_network").strip()
    if not settings["raw_output_case_name"]:
        raise ValueError("raw_output_case_name must not be empty")
    for key in ("network_case_prefix", "network_case_suffix"):
        settings[key] = str(settings.get(key) or "").strip()
        if settings[key] and not re.fullmatch(r"[A-Za-z0-9_.-]+", settings[key]):
            raise ValueError(f"{key} may only contain letters, numbers, '_', '-' and '.'.")
    settings["snap_plot_positions_to_land"] = _coerce_config_bool(
        settings.get("snap_plot_positions_to_land", True),
        name="snap_plot_positions_to_land",
    )
    settings["snap_plot_max_distance_km"] = float(settings.get("snap_plot_max_distance_km", 20.0))
    if settings["snap_plot_max_distance_km"] < 0:
        raise ValueError("snap_plot_max_distance_km must be non-negative")
    settings["prune_tiny_ac_leaf_nodes"] = _coerce_config_bool(
        settings.get("prune_tiny_ac_leaf_nodes", True),
        name="prune_tiny_ac_leaf_nodes",
    )
    settings["prune_tiny_cross_border_leaf_nodes"] = _coerce_config_bool(
        settings.get("prune_tiny_cross_border_leaf_nodes", True),
        name="prune_tiny_cross_border_leaf_nodes",
    )
    settings["plot_bus_position_mode"] = str(settings.get("plot_bus_position_mode", "medoid")).strip().lower()
    if settings["plot_bus_position_mode"] not in {"mean", "medoid"}:
        raise ValueError("plot_bus_position_mode must be 'mean' or 'medoid'")
    settings["pre_prune_tiny_ac_leaf_nodes"] = _coerce_config_bool(
        settings.get("pre_prune_tiny_ac_leaf_nodes", True),
        name="pre_prune_tiny_ac_leaf_nodes",
    )
    settings["pre_prune_tiny_cross_border_leaf_nodes"] = _coerce_config_bool(
        settings.get("pre_prune_tiny_cross_border_leaf_nodes", True),
        name="pre_prune_tiny_cross_border_leaf_nodes",
    )
    settings["tiny_ac_leaf_max_member_buses"] = int(settings.get("tiny_ac_leaf_max_member_buses", 2))
    settings["tiny_ac_leaf_max_capacity_mw"] = float(settings.get("tiny_ac_leaf_max_capacity_mw", 300.0))

    resolved_paths: dict[str, Path] = {}
    for key, value in settings["paths"].items():
        path = resolve_path(value, base_dir=base_dir)
        if path is None:
            raise ValueError(f"Could not resolve input path for '{key}'.")
        resolved_paths[key] = path
    settings["paths"] = resolved_paths

    settings["aggregation_modes"] = [str(value).strip() for value in ensure_list(settings["aggregation_modes"])]
    # Case names do not encode the aggregation mode; several modes would share one output directory.
    if len(settings["aggregation_modes"]) != 1 or settings["aggregation_modes"][0] not in AGGREGATION_MODES:
        raise ValueError(f"aggregation_modes must contain exactly one of {list(AGGREGATION_MODES)}")
    settings["similarities"] = [str(value).strip() for value in ensure_list(settings["similarities"])]
    settings["methods"] = [str(value).strip() for value in ensure_list(settings["methods"])]
    allowed_methods = set(METHODS)
    if not settings["methods"] or set(settings["methods"]) - allowed_methods:
        raise ValueError(f"methods must be selected from {sorted(allowed_methods)}")
    if len(settings["similarities"]) != 1 and set(settings["methods"]) != {"electrical_spectral"}:
        raise ValueError("Only electrical_spectral case names encode the similarity; select one similarity")
    alpha = float(settings["hybrid_electrical_weight"])
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("hybrid_electrical_weight must be in [0, 1]")
    settings["hybrid_electrical_weight"] = alpha
    tau_scale = float(settings["spectral_tau_scale"])
    if not np.isfinite(tau_scale) or tau_scale <= 0:
        raise ValueError("spectral_tau_scale must be finite and positive")
    settings["spectral_tau_scale"] = tau_scale
    settings["rescale_380_impedances"] = _coerce_config_bool(
        settings.get("rescale_380_impedances", False), name="rescale_380_impedances"
    )
    settings["sync_collapse"] = _coerce_config_bool(settings["sync_collapse"], name="sync_collapse")
    island_regions(settings["fixed_islands"])
    for key in ("profile_root", "cache_dir", "country_shapes", "offshore_shapes"):
        if key in settings["res_profiles"]:
            settings["res_profiles"][key] = str(resolve_path(settings["res_profiles"][key], base_dir=base_dir))
    settings["selected_country_cluster_codes"] = [
        str(value).strip().upper()
        for value in ensure_list(settings["selected_country_cluster_codes"])
        if str(value).strip()
    ]
    settings["excluded_country_cluster_codes"] = [
        str(value).strip().upper()
        for value in ensure_list(settings.get("excluded_country_cluster_codes"))
        if str(value).strip()
    ]
    settings["excluded_countries"] = [
        str(value).strip() for value in ensure_list(settings.get("excluded_countries")) if str(value).strip()
    ]
    bbox = tuple(float(value) for value in ensure_list(settings["bbox"]))
    if len(bbox) != 4:
        raise ValueError("bbox must contain exactly four numbers.")
    settings["bbox"] = bbox
    return settings


def build_methods_for_similarity(
    similarity: str,
    *,
    methods: Sequence[str] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Resolve the supported methods without retaining legacy HAC options."""
    electrical_weight_mode = None if similarity == "dc_effective_reactance" else "b"
    available = {
        "electrical_spectral": dict(
            similarity=similarity,
            electrical_weight_mode=electrical_weight_mode,
            effrx_k_nearest=12,
            effrx_kernel="exp",
            effrx_tau_scale=1.0,
        )
    }
    requested = [DEFAULT_METHOD] if methods is None else list(methods)
    available.update({name: {"similarity": similarity} for name in NON_SPECTRAL_METHODS})
    unknown = set(requested) - set(available)
    if unknown:
        raise ValueError(f"Unknown clustering methods: {sorted(unknown)}")
    return [(name, available[name]) for name in requested]


def write_raw_grid_outputs(
    *,
    out_dir: Path,
    settings: dict[str, Any],
    excluded_country_rows: pd.DataFrame,
    exclusion_summary: dict[str, Any],
    bbox: tuple[float, float, float, float],
    countries_path: str | Path | None,
    snap_plot_positions_to_land: bool,
    snap_plot_max_distance_km: float,
    buses: pd.DataFrame,
    lines: pd.DataFrame,
    links: pd.DataFrame,
    converters: pd.DataFrame,
    transformers: pd.DataFrame,
    plants_assigned: pd.DataFrame,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    buses_out = _raw_network_buses_for_disaggregation(buses, lines, transformers)
    buses_with_clusters = _raw_network_buses_with_clusters(buses_out)
    bus_map = pd.DataFrame(
        {
            "bus_id": buses_out["bus_id"].astype(str),
            "bus_id_red": buses_out["bus_id"].astype(str),
        }
    )

    buses_out.to_csv(out_dir / "buses.csv", sep=";", index=False)
    buses_with_clusters.to_csv(out_dir / "buses_with_clusters.csv", sep=";", index=False)
    bus_map.to_csv(out_dir / "bus_map.csv", sep=";", index=False)
    _ensure_grid_source(lines, default_source=GRID_SOURCE_BASE).to_csv(out_dir / "lines.csv", sep=";", index=False)
    _ensure_grid_source(links, default_source=GRID_SOURCE_BASE).to_csv(out_dir / "links.csv", sep=";", index=False)
    converters.to_csv(out_dir / "converters.csv", sep=";", index=False)
    transformers.to_csv(out_dir / "transformers.csv", sep=";", index=False)
    plants_assigned.to_csv(out_dir / "plants.csv", sep=";", index=False)
    plants_assigned.to_csv(out_dir / "plants_with_bus.csv", sep=";", index=False)
    excluded_country_rows.to_csv(out_dir / "excluded_countries.csv", sep=";", index=False)

    raw_manifest = {
        "scenario_name": settings["scenario_name"],
        "config_path": str(settings["config_path"]) if settings["config_path"] is not None else None,
        "network_case": settings["raw_output_case_name"],
        "network_kind": "raw_target_year_network",
        "target_year": int(settings["target_year"]),
        "include_tyndp2020": bool(settings["include_tyndp2020"]),
        "raw_only": bool(settings["raw_only"]),
        "tyndp_base_snapshot_year": int(settings["tyndp_base_snapshot_year"]),
        "excluded_country_cluster_codes": settings["excluded_country_cluster_codes"],
        "excluded_countries": settings["excluded_countries"],
        "country_exclusion_summary": exclusion_summary,
        "source_grid_paths": {key: str(value) for key, value in settings["paths"].items()},
        "notes": [
            "Each raw bus is its own disaggregation target.",
            "buses_with_clusters.csv uses cluster_id = bus_id for compatibility with existing disaggregation workflows.",
            "No country-cluster mapping is written; model countries remain physical bus countries.",
        ],
        "outputs": {
            "buses": str(out_dir / "buses.csv"),
            "buses_with_clusters": str(out_dir / "buses_with_clusters.csv"),
            "bus_map": str(out_dir / "bus_map.csv"),
            "lines": str(out_dir / "lines.csv"),
            "links": str(out_dir / "links.csv"),
            "converters": str(out_dir / "converters.csv"),
            "transformers": str(out_dir / "transformers.csv"),
            "plants": str(out_dir / "plants.csv"),
            "excluded_countries": str(out_dir / "excluded_countries.csv"),
        },
    }
    (out_dir / "scenario_manifest.json").write_text(
        json.dumps(raw_manifest, indent=2),
        encoding="utf-8",
    )

    plot_plants_map(
        out_svg=out_dir / "raw_plants_map.svg",
        title="Raw Plants Map (network + plants)",
        buses=buses,
        lines=lines,
        links=links,
        plants=plants_assigned,
        converters=converters,
        transformers=transformers,
        buses_are_latlon=False,
        plant_bus_col="assigned_bus",
        bbox=bbox,
        countries_path=countries_path,
        snap_plot_positions_to_land=snap_plot_positions_to_land,
        snap_plot_max_distance_km=snap_plot_max_distance_km,
        downsample_lines=250000,
        downsample_links=50000,
    )

    plot_voltage_map(
        out_svg=out_dir / "raw_voltage_map.svg",
        title="Raw Voltage Map (AC by kV + HVDC dashed)",
        buses=buses,
        lines=lines,
        links=links,
        converters=converters,
        transformers=transformers,
        buses_are_latlon=False,
        bbox=bbox,
        countries_path=countries_path,
        snap_plot_positions_to_land=snap_plot_positions_to_land,
        snap_plot_max_distance_km=snap_plot_max_distance_km,
        downsample_lines=250000,
        downsample_links=50000,
    )


def _raw_network_buses_for_disaggregation(
    buses: pd.DataFrame,
    lines: pd.DataFrame,
    transformers: pd.DataFrame | None = None,
) -> pd.DataFrame:
    prepped = add_sync_area_to_buses(_prep_buses(buses), lines=lines, transformers=transformers)
    prepped = _fill_missing_ac_sub_networks(prepped, lines)
    out = pd.DataFrame(
        {
            "bus_id": prepped["bus_id"].astype(str),
            "voltage": prepped["voltage"].astype(int),
            "voltage_min": prepped["voltage"].astype(int),
            "voltage_max": prepped["voltage"].astype(int),
            "n_voltage_levels": 1,
            "dc": np.where(prepped["dc_bool"], "t", "f"),
            "lat": prepped["lat"].astype(float),
            "lon": prepped["lon"].astype(float),
            "country": prepped["country"].astype(str),
            "country_label": prepped["country"].astype(str),
            "original_country": prepped["country"].astype(str),
            "n_original_countries": 1,
            "sync_area": prepped["sync_area"].astype(str),
            "sync_area_source": prepped["sync_area_source"].astype(str),
            "sub_network": prepped["sub_network"].astype("object"),
            "n_buses_simplified": 1,
        }
    )
    return out.sort_values("bus_id").reset_index(drop=True)


def _raw_network_buses_with_clusters(buses_out: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "bus_id": buses_out["bus_id"].astype(str),
            "voltage": buses_out["voltage"].astype(int),
            "dc_bool": buses_out["dc"].astype(str).str.lower().isin(["t", "true", "1", "yes"]),
            "cluster_id": buses_out["bus_id"].astype(str),
            "lat": buses_out["lat"].astype(float),
            "lon": buses_out["lon"].astype(float),
            "country": buses_out["country"].astype(str),
            "sync_area": buses_out["sync_area"].astype(str),
            "sub_network": buses_out["sub_network"].astype("object"),
        }
    )


def reduction_signature(settings: dict[str, Any], method_kwargs: dict[str, Any]) -> str:
    sources = list(settings.get("paths", {}).values())
    if int(settings.get("target_year", 2025)) > 2025 and settings.get("tyndp_data_root"):
        sources.extend(tyndp_weight_source_paths(settings))
    for key in ("country_load_mean_csv", "country_reductions_csv"):
        if settings.get(key):
            sources.append(settings[key])
    profiles = settings.get("res_profiles", {})
    if profiles.get("profile_root"):
        root = Path(profiles["profile_root"])
        for tech in profiles.get("technology_weights", {"pv": 1, "onwind": 1, "offwind": 1}):
            sources.extend(
                root / tech / f"{tech}_cf_{year}.nc" for year in profiles.get("weather_years", WEATHER_YEARS)
            )
        sources.extend(root / name for name in ("availability_onshore.nc", "availability_offshore.nc"))
    stamps = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in map(Path, sources) if p.is_file()]
    payload = {
        "schema": 3,
        "reduction_model_version": REDUCTION_MODEL_VERSION,
        "settings": settings,
        "method_kwargs": method_kwargs,
        "inputs": stamps,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def write_scenario_manifest(
    out_dir: Path,
    settings: dict[str, Any],
    run_name: str,
    method: str,
    aggregation_mode: str,
    similarity: str,
    method_kwargs: dict[str, Any],
    exclusion_summary: dict[str, Any],
) -> None:
    manifest = {
        "scenario_name": settings["scenario_name"],
        "config_path": str(settings["config_path"]) if settings["config_path"] is not None else None,
        "run_name": run_name,
        "network_case": run_name,
        "method": method,
        "aggregation_mode": aggregation_mode,
        "similarity": similarity,
        "target_year": settings["target_year"],
        "tyndp_base_snapshot_year": settings["tyndp_base_snapshot_year"],
        "k_total": settings["k_total"],
        "sync_collapse": settings["sync_collapse"],
        "generation_country_weight": settings["generation_country_weight"],
        "load_country_weight": settings["load_country_weight"],
        "network_case_prefix": settings["network_case_prefix"],
        "network_case_suffix": settings["network_case_suffix"],
        "voltage_mode": settings["voltage_mode"],
        "hvdc_model": settings["hvdc_model"],
        "prune_unanchored_dc_leaf_branches": settings["hvdc_model"] == "pypsa_ac_links",
        "write_raw_outputs": settings["write_raw_outputs"],
        "snap_plot_positions_to_land": settings["snap_plot_positions_to_land"],
        "snap_plot_max_distance_km": settings["snap_plot_max_distance_km"],
        "plot_bus_position_mode": settings["plot_bus_position_mode"],
        "pre_prune_tiny_ac_leaf_nodes": settings["pre_prune_tiny_ac_leaf_nodes"],
        "pre_prune_tiny_cross_border_leaf_nodes": settings["pre_prune_tiny_cross_border_leaf_nodes"],
        "prune_tiny_ac_leaf_nodes": settings["prune_tiny_ac_leaf_nodes"],
        "prune_tiny_cross_border_leaf_nodes": settings["prune_tiny_cross_border_leaf_nodes"],
        "tiny_ac_leaf_max_member_buses": settings["tiny_ac_leaf_max_member_buses"],
        "tiny_ac_leaf_max_capacity_mw": settings["tiny_ac_leaf_max_capacity_mw"],
        "include_tyndp2020": settings["include_tyndp2020"],
        "selected_country_cluster_codes": settings["selected_country_cluster_codes"],
        "excluded_country_cluster_codes": settings["excluded_country_cluster_codes"],
        "excluded_countries": settings["excluded_countries"],
        "country_exclusion_summary": exclusion_summary,
        "country_reductions_csv": str(settings["country_reductions_csv"]),
        "output_dir": str(out_dir),
        "network_dir": str(out_dir),
        "method_kwargs": method_kwargs,
        "input_config_signature": reduction_signature(settings, method_kwargs),
        "reduction_model_version": REDUCTION_MODEL_VERSION,
        "country_load_mean_csv": str(settings.get("country_load_mean_csv") or ""),
        "country_weights_source": "TYNDP2024 NationalTrends"
        if int(settings["target_year"]) > 2025
        else "observed_2025",
        "country_weights_target_year": int(settings["target_year"]),
        "country_weight_weather_years": settings.get("country_weight_weather_years", []),
        "tyndp_data_root": str(settings.get("tyndp_data_root") or ""),
        "res_profiles": settings.get("res_profiles", {}),
        "hybrid_electrical_weight": settings.get("hybrid_electrical_weight", 0.5),
        "spectral_tau_scale": settings.get("spectral_tau_scale", 1.0),
        "radial_preprocessing": settings.get("radial_preprocessing", {}),
        "fixed_islands": settings.get("fixed_islands", {}),
        "rescale_380_impedances": settings.get("rescale_380_impedances", False),
        "corsica": settings.get("corsica", {}),
        "paths": {key: str(value) for key, value in settings["paths"].items()},
    }
    (out_dir / "scenario_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def run_grid_reduction(settings: dict[str, Any]) -> None:
    global COUNTRIES_URL
    COUNTRIES_URL = str(settings["countries_shapefile"])

    output_root = settings["output_root"]
    output_root.mkdir(parents=True, exist_ok=True)

    country_reductions_all = read_country_reductions_csv(
        settings["country_reductions_csv"],
        selected_codes=None,
    )
    cesa_country_clusters = read_country_reductions_csv(
        settings["country_reductions_csv"],
        selected_codes=settings["selected_country_cluster_codes"],
    )
    excluded_country_rows = build_excluded_country_rows(
        country_reductions_all,
        excluded_country_cluster_codes=settings["excluded_country_cluster_codes"],
        excluded_countries=settings["excluded_countries"],
    )
    cesa_country_clusters = filter_country_clusters_for_exclusions(
        cesa_country_clusters,
        excluded_country_rows,
        settings["excluded_country_cluster_codes"],
    )

    plants = filter_plants_in_operation(
        read_plants_csv(settings["paths"]["plants"]),
        target_year=settings["target_year"],
    )
    buses = read_net_csv(settings["paths"]["buses"])
    lines = read_net_csv(settings["paths"]["lines"])
    links = read_net_csv(settings["paths"]["links"])
    conv = read_net_csv(settings["paths"]["converters"])
    trafo = read_net_csv(settings["paths"]["transformers"])

    if settings["include_tyndp2020"]:
        lines, links = integrate_tyndp2020_projects(
            buses,
            lines,
            links,
            base_data=settings["base_data_dir"],
            target_year=settings["target_year"],
            base_snapshot_year=settings["tyndp_base_snapshot_year"],
        )
    else:
        lines = _ensure_grid_source(lines, default_source=GRID_SOURCE_BASE)
        links = _ensure_grid_source(links, default_source=GRID_SOURCE_BASE)

    buses, lines, links, conv, trafo, plants, exclusion_summary = apply_country_exclusions_to_raw_network(
        buses=buses,
        lines=lines,
        links=links,
        converters=conv,
        transformers=trafo,
        plants=plants,
        excluded_country_rows=excluded_country_rows,
    )

    buses, lines, links, conv = add_corsica(
        buses,
        lines,
        links,
        conv,
        target_year=settings["target_year"],
        options=settings.get("corsica", {}),
    )
    plants_assigned = enforce_corsica_plant_assignment(assign_plants_to_buses(plants, buses), buses)
    buses0 = add_sync_area_to_buses(_prep_buses(buses), lines=lines, transformers=trafo)
    plants_assigned = _drop_existing_plant_bus_metadata(plants_assigned)
    plants_assigned = plants_assigned.merge(
        buses0[["bus_id", "sync_area", "sync_node"]],
        left_on="assigned_bus",
        right_on="bus_id",
        how="left",
        suffixes=("", "_bus"),
    ).drop(columns=["bus_id"])

    if settings["write_raw_outputs"]:
        write_raw_grid_outputs(
            out_dir=settings.get("raw_output_dir") or output_root / settings["raw_output_case_name"],
            settings=settings,
            excluded_country_rows=excluded_country_rows,
            exclusion_summary=exclusion_summary,
            bbox=settings["bbox"],
            countries_path=settings["countries_shapefile"],
            snap_plot_positions_to_land=settings["snap_plot_positions_to_land"],
            snap_plot_max_distance_km=settings["snap_plot_max_distance_km"],
            buses=buses,
            lines=lines,
            links=links,
            converters=conv,
            transformers=trafo,
            plants_assigned=plants_assigned,
        )

    if settings["raw_only"]:
        return

    country_generation_capacity = None
    if int(settings["target_year"]) > 2025:
        weights = prepare_tyndp_country_weights(settings)
        country_load_mean = weights["country_load_mean_mw"]
        country_generation_capacity = weights["country_generation_mw"]
    elif settings.get("country_load_mean_csv"):
        country_load_mean = read_historical_country_load_means(
            settings["country_load_mean_csv"],
            cesa_country_clusters,
            network_countries=buses0["country"].astype(str).str.upper().unique(),
        )
    else:
        country_load_mean = read_entsoe_country_mean_load(
            settings["entsoe_load_dir"],
            year=settings["load_year"],
            excluded_map_codes=ENTSOE_LOAD_EXCLUDED_MAP_CODES,
            target_countries=sorted(buses0["country"].astype(str).str.upper().unique()),
        )

    for similarity in settings["similarities"]:
        for method, method_kwargs in build_methods_for_similarity(
            similarity,
            methods=settings.get("methods", [DEFAULT_METHOD]),
        ):
            for aggregation_mode in settings["aggregation_modes"]:
                run_name = canonical_network_case_name(
                    method,
                    similarity,
                    prefix=settings["network_case_prefix"],
                    suffix=settings["network_case_suffix"],
                )
                out_dir = output_root / run_name
                manifest_path = out_dir / "scenario_manifest.json"
                if out_dir.exists() and any(out_dir.iterdir()):
                    if manifest_path.exists():
                        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
                        if previous.get("input_config_signature") != reduction_signature(settings, method_kwargs):
                            raise FileExistsError(
                                f"Existing output has different or unverified inputs/configuration/model version: {out_dir}. Choose a new network_case_suffix."
                            )
                        print(f"\nSkipping existing reduction results in: {out_dir}")
                        continue
                    raise FileExistsError(
                        f"Output directory already contains data but has no scenario_manifest.json: {out_dir}"
                    )
                out_dir.mkdir(parents=True, exist_ok=True)

                red = reduce_network(
                    buses=buses,
                    lines=lines,
                    links=links,
                    converters=conv,
                    transformers=trafo,
                    plants_assigned=plants_assigned,
                    k_total=settings["k_total"],
                    method=method,
                    voltage_mode=settings["voltage_mode"],
                    s_base_mva=settings["s_base_mva"],
                    sync_collapse=settings["sync_collapse"],
                    aggregation_mode=aggregation_mode,
                    line_length_factor=1.25,
                    hvdc_model=settings["hvdc_model"],
                    country_load_mean=country_load_mean,
                    country_generation_capacity=country_generation_capacity,
                    generation_country_weight=settings["generation_country_weight"],
                    load_country_weight=settings["load_country_weight"],
                    cesa_country_clusters=cesa_country_clusters,
                    plot_bus_position_mode=settings["plot_bus_position_mode"],
                    pre_prune_tiny_ac_leaf_nodes=settings["pre_prune_tiny_ac_leaf_nodes"],
                    pre_prune_tiny_cross_border_leaf_nodes=settings["pre_prune_tiny_cross_border_leaf_nodes"],
                    prune_tiny_ac_leaf_nodes=settings["prune_tiny_ac_leaf_nodes"],
                    prune_tiny_cross_border_leaf_nodes=settings["prune_tiny_cross_border_leaf_nodes"],
                    tiny_ac_leaf_max_member_buses=settings["tiny_ac_leaf_max_member_buses"],
                    tiny_ac_leaf_max_capacity_mw=settings["tiny_ac_leaf_max_capacity_mw"],
                    res_profiles=settings.get("res_profiles"),
                    hybrid_electrical_weight=settings.get("hybrid_electrical_weight", 0.5),
                    spectral_tau_scale=settings.get("spectral_tau_scale", 1.0),
                    radial_preprocessing=settings.get("radial_preprocessing"),
                    fixed_islands=settings.get("fixed_islands"),
                    rescale_380_impedances=bool(settings.get("rescale_380_impedances", False)),
                    **method_kwargs,
                )

                for name, df in red.items():
                    if isinstance(df, pd.DataFrame):
                        df.to_csv(out_dir / f"{name}.csv", sep=";", index=False)
                excluded_country_rows.to_csv(out_dir / "excluded_countries.csv", sep=";", index=False)

                diag = diagnose_reduced_network(red)
                for name, df in diag.items():
                    if isinstance(df, pd.DataFrame):
                        os.makedirs(out_dir / "diagnostic", exist_ok=True)
                        df.to_csv(out_dir / "diagnostic" / f"diagnostic_{name}.csv", sep=";", index=False)

                plot_reduced_plants_maps(out_dir, settings, allow_missing_load=True)

                plot_voltage_map(
                    out_svg=out_dir / "reduced_voltage_map.svg",
                    title=f"Reduced Grid Map from: {run_name}",
                    buses=red["buses"],
                    lines=red["lines"],
                    links=red["links"],
                    converters=red["converters"],
                    transformers=red["transformers"],
                    buses_are_latlon=True,
                    bbox=settings["bbox"],
                    countries_path=settings["countries_shapefile"],
                    snap_plot_positions_to_land=settings["snap_plot_positions_to_land"],
                    snap_plot_max_distance_km=settings["snap_plot_max_distance_km"],
                )

                write_scenario_manifest(
                    out_dir=out_dir,
                    settings=settings,
                    run_name=run_name,
                    method=method,
                    aggregation_mode=aggregation_mode,
                    similarity=similarity,
                    method_kwargs=method_kwargs,
                    exclusion_summary=exclusion_summary,
                )
                print(f"\nStored reduction results in: {out_dir}")


def preflight_grid(settings: dict[str, Any]) -> dict[str, Any]:
    """Check source tables, weather coverage and island topology without clustering."""
    errors, checks, assumptions = [], [], []
    if int(settings["target_year"]) > 2025:
        try:
            for path in tyndp_weight_source_paths(settings):
                if not path.is_file():
                    errors.append(f"Missing TYNDP country-weight input: {path}")
        except (KeyError, FileNotFoundError) as exc:
            errors.append(str(exc))
    for key, path in settings["paths"].items():
        if not Path(path).is_file():
            errors.append(f"Missing {key}: {path}")
    for key in ("country_reductions_csv", "country_load_mean_csv", "countries_shapefile"):
        if settings.get(key) and not Path(settings[key]).is_file():
            errors.append(f"Missing {key}: {settings[key]}")
    expansion_ready = True
    if settings["include_tyndp2020"]:
        for name in tyndp2020.TYNDP_DATASETS.values():
            path = _resolve_tyndp_dataset_path(Path(settings["base_data_dir"]), name)
            if not path.is_file():
                errors.append(f"Missing expansion input: {path}")
                expansion_ready = False
    profiles = settings.get("res_profiles", {})
    root = Path(profiles.get("profile_root", ""))
    years = list(profiles.get("weather_years", WEATHER_YEARS))
    needs_weather = bool(set(settings["methods"]) & set(RES_METHODS))
    technologies = profiles.get("technology_weights", {"pv": 1, "onwind": 1, "offwind": 1}) if needs_weather else {}
    for tech in technologies:
        paths = [root / tech / f"{tech}_cf_{year}.nc" for year in years]
        missing = [str(path) for path in paths if not path.is_file()]
        errors.extend(f"Missing profile: {path}" for path in missing)
        checks.append({"technology": tech, "required_years": len(years), "available_years": len(paths) - len(missing)})
    spatial_inputs = (
        [
            root / "availability_onshore.nc",
            root / "availability_offshore.nc",
            Path(profiles.get("country_shapes", "")),
            Path(profiles.get("offshore_shapes", "")),
        ]
        if needs_weather
        else []
    )
    for path in spatial_inputs:
        if not path.is_file():
            errors.append(f"Missing spatial input: {path}")
    corsica = settings.get("corsica", {})
    if corsica.get("enabled") and not corsica.get("allow_sacoi_only"):
        sarco = corsica.get("sarco", {})
        required = {"r_ohm", "x_ohm", "s_nom_mva", "length_km", "voltage_kv", "source"}
        if not sarco.get("enabled") or required - set(sarco):
            errors.append(
                "SARCO is not configured: documented r_ohm, x_ohm, s_nom_mva, length_km, voltage_kv and source are required"
            )
    year = int(settings["target_year"])
    if year in MODEL_TARGET_YEARS:
        raw = Path(settings["tyndp_data_root"]) / "raw"
        relative_paths = [
            f"thermal/tyndp2024/thermal_parameters_{year}_tyndp2024.csv",
            f"bess/tyndp2024/battery_{year}.csv",
            f"dsr/tyndp2024/dsr_price_bands_{year}_tyndp2024.csv",
            f"others/tyndp2024/other_res_capacity_{year}_tyndp2024.csv",
            f"others/tyndp2024/other_nonres_capacity_{year}_tyndp2024.csv",
        ]
        for relative in relative_paths:
            path = raw / relative
            if not path.is_file():
                errors.append(f"Missing disaggregation input: {path}")
                continue
            frame = pd.read_csv(path, sep=";", low_memory=False)
            year_column = next((c for c in ("target_year", "year") if c in frame), "year")
            try:
                prepared = prepare_corsica_target_year(frame, year, year_column, path)
                carried = prepared["target_year_assumption"].ne("")
                if carried.any():
                    assumptions.append(
                        {
                            "source": str(path),
                            "assumption": prepared.loc[carried, "target_year_assumption"].iloc[0],
                            "rows": int(carried.sum()),
                        }
                    )
            except ValueError as exc:
                errors.append(str(exc))
    islands = []
    if (
        expansion_ready
        and settings.get("fixed_islands", {}).get("enabled")
        and all(Path(p).is_file() for p in settings["paths"].values())
    ):
        try:
            tables = {
                key: read_net_csv(settings["paths"][key])
                for key in ("buses", "lines", "links", "converters", "transformers")
            }
            if settings["include_tyndp2020"]:
                tables["lines"], tables["links"] = integrate_tyndp2020_projects(
                    tables["buses"],
                    tables["lines"],
                    tables["links"],
                    base_data=settings["base_data_dir"],
                    target_year=year,
                    base_snapshot_year=settings["tyndp_base_snapshot_year"],
                )
            buses, lines, _, _ = add_corsica(
                tables["buses"],
                tables["lines"],
                tables["links"],
                tables["converters"],
                target_year=year,
                options=settings.get("corsica", {}),
            )
            marked = mark_fixed_islands(_prep_buses(buses), lines, tables["transformers"], settings["fixed_islands"])
            selected = marked.loc[~marked.dc_bool & marked.fixed_island.ne("")]
            islands = [
                {"island": name, "source_ac_buses": len(rows), "fixed_ac_nodes": 1, "country": rows.country.iloc[0]}
                for name, rows in selected.groupby("fixed_island")
            ]
        except (ValueError, KeyError) as exc:
            errors.append(str(exc))
    return {
        "target_year": year,
        "methods": settings["methods"],
        "sync_collapse": settings["sync_collapse"],
        "variable_ac_budget": settings["k_total"],
        "fixed_islands": islands,
        "weather_inputs": checks,
        "target_year_assumptions": assumptions,
        "errors": errors,
        "ready": not errors,
    }


def run_reduction_suite(argv: list[str] | None = None) -> int:
    """Prepare portable cases and optionally validate/run them in parallel."""
    parser = argparse.ArgumentParser(description="Prepare and run the FCUC and maintenance reduction variants.")
    parser.add_argument(
        "--project-root", type=Path, default=PROJECT_ROOT, help="Shared network source and reduction directory"
    )
    parser.add_argument("--run-dir", type=Path, default=MAINTENANCE_RESULTS_ROOT / "preparation" / "grid", help="Generated configs, checks and execution logs")
    parser.add_argument("--variants", nargs="+", choices=list(VARIANT_BUDGETS), default=["maintenance"])
    parser.add_argument("--target-years", nargs="+", type=int, choices=[2025, 2030, 2040], default=[2025, 2030, 2040])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=[DEFAULT_METHOD],
                        help="Reduction methods to execute (default: res_ward; all others are opt-in)")
    parser.add_argument(
        "--fcuc-k",
        nargs="+",
        type=int,
        default=[128],
        help="Variable AC budgets for separate FCUC cases (default: 128)",
    )
    parser.add_argument(
        "--maintenance-k",
        nargs="+",
        type=int,
        default=[256, 128],
        help="Variable AC budgets for separate maintenance cases (default: 256 128)",
    )
    parser.add_argument("--weather-root", type=Path)
    parser.add_argument("--maintenance-load-weights", type=Path, help="Historical national load means for 2025 only")
    parser.add_argument("--threads", type=int, default=4, help="BLAS/OpenMP threads per reduction process")
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Concurrent scenario processes; methods within a scenario remain sequential (default: 1)",
    )
    parser.add_argument(
        "--check", action="store_true", help="Read-only input preflight; no weather-feature computation"
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run the reductions (in parallel with --jobs) after every preflight passes",
    )
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if "fcuc" in args.variants and 2025 in args.target_years:
        parser.error("FCUC grids exist for 2030 and 2040 only; run 2025 with --variants maintenance")
    budgets = {"fcuc": args.fcuc_k, "maintenance": args.maintenance_k}
    for variant in args.variants:
        if any(budget <= 0 for budget in budgets[variant]):
            parser.error(f"--{variant}-k must contain positive budgets")
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    configs = []
    for variant in dict.fromkeys(args.variants):
        for budget in dict.fromkeys(budgets[variant]):
            for year in dict.fromkeys(args.target_years):
                data = build_grid_config(
                    args.project_root,
                    variant,
                    year,
                    k_total=budget,
                    methods=args.methods,
                    weather_root=args.weather_root,
                    country_load_mean_csv=args.maintenance_load_weights if year == 2025 else None,
                )
                # Both resolutions use the same source network for transmission
                # maintenance and 2040 project accounting. Assign its export to
                # one job per year so parallel reductions cannot write it twice.
                data["write_raw_outputs"] = variant == "maintenance" and budget == budgets[variant][0]
                # Include the budget in config/report/log names, not only grid outputs.
                path = run_dir / f"{variant}_{year}_{budget}k.yaml"
                if path.exists() and yaml.safe_load(path.read_text(encoding="utf-8")) != data:
                    raise FileExistsError(f"Different configuration already exists: {path}; use another --run-dir")
                if not path.exists():
                    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
                configs.append(path)
    # Child processes inherit these limits before importing numerical libraries.
    environment = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = str(args.threads)
        os.environ[name] = str(args.threads)
    if args.check or args.execute:
        reports = {
            path.stem: preflight_grid(resolve_grid_settings(argparse.Namespace(config=path))) for path in configs
        }
        (run_dir / "preflight.json").write_text(json.dumps(reports, indent=2, default=str), encoding="utf-8")
        for name, report in reports.items():
            print(f"{name}: {'READY' if report['ready'] else 'NOT READY'}", flush=True)
            for error in report["errors"]:
                print(f"  {error}", flush=True)
        if any(not report["ready"] for report in reports.values()):
            return 1
    if args.execute:
        prepared_years = set()
        for path in configs:
            settings = resolve_grid_settings(argparse.Namespace(config=path))
            year = int(settings["target_year"])
            if year > 2025 and year not in prepared_years:
                print(f"Preparing TYNDP national load/generation weights for {year}", flush=True)
                prepare_tyndp_country_weights(settings)
                prepared_years.add(year)

        def run_config(path: Path) -> None:
            log = run_dir / f"{path.stem}.log"
            print(f"Running {path.name}; log: {log}", flush=True)
            with log.open("a", encoding="utf-8") as stream:
                subprocess.run(
                    [sys.executable, "-u", "-B", str(REPO_ROOT / "grid/grid_reduction.py"), "--config", str(path)],
                    cwd=REPO_ROOT,
                    env=environment,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )

        if args.jobs == 1 or len(configs) == 1:
            for path in configs:
                run_config(path)
        else:
            failures = []
            with ThreadPoolExecutor(max_workers=min(args.jobs, len(configs))) as executor:
                submitted = {executor.submit(run_config, path): path for path in configs}
                for future in as_completed(submitted):
                    path = submitted[future]
                    try:
                        future.result()
                    except subprocess.CalledProcessError as exc:
                        failures.append((path, exc))
            if failures:
                path, error = failures[0]
                raise RuntimeError(f"{len(failures)} reduction scenario(s) failed; first: {path.name}") from error
    else:
        print(f"Prepared {len(configs)} configurations in {run_dir}. No reduction was started.")
    return 0


def plot_reduced_voltage_map(out_dir: Path, settings: dict[str, Any]) -> None:
    """Rebuild the reduced voltage map from the persisted network tables."""

    tables = {
        name: pd.read_csv(out_dir / f"{name}.csv", sep=";", dtype={"bus_id": str}, keep_default_na=False)
        for name in ("buses", "lines", "links", "converters", "transformers")
    }
    manifest_path = out_dir / "scenario_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    run_name = str(manifest.get("run_name") or out_dir.name)
    temporary = out_dir / f"reduced_voltage_map.{os.getpid()}.tmp.svg"
    try:
        plot_voltage_map(
            out_svg=temporary,
            title=f"Reduced Grid Map from: {run_name}",
            buses=tables["buses"],
            lines=tables["lines"],
            links=tables["links"],
            converters=tables["converters"],
            transformers=tables["transformers"],
            buses_are_latlon=True,
            bbox=settings["bbox"],
            countries_path=settings["countries_shapefile"],
            snap_plot_positions_to_land=settings["snap_plot_positions_to_land"],
            snap_plot_max_distance_km=settings["snap_plot_max_distance_km"],
        )
        os.replace(temporary, out_dir / "reduced_voltage_map.svg")
    finally:
        temporary.unlink(missing_ok=True)


def run_plant_map_plots(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Replot all maps of existing reduced grids.")
    parser.add_argument("--case-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Override the config path stored in each scenario manifest")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--gb-2025-eraa", action="store_true", help="Explicitly use target-2025 ERAA GB demand with legacy 2025 caches"
    )
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    cases = list(dict.fromkeys(path.resolve() for path in args.case_dirs))
    if args.jobs > 1 and len(cases) > 1:

        def run_case(path):
            command = [sys.executable, "-u", "-B", str(Path(__file__).resolve()), "plots", "--case-dirs", str(path)]
            if args.config:
                command.extend(["--config", str(args.config)])
            if args.gb_2025_eraa:
                command.append("--gb-2025-eraa")
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            if completed.returncode:
                raise RuntimeError(f"Map rendering failed for {path}:\n{completed.stdout}\n{completed.stderr}")
            print(f"Updated reduced-grid maps: {path}", flush=True)

        with ThreadPoolExecutor(max_workers=min(args.jobs, len(cases))) as executor:
            list(executor.map(run_case, cases))
    else:
        for path in cases:
            manifest = json.loads((path / "scenario_manifest.json").read_text(encoding="utf-8"))
            settings = resolve_grid_settings(argparse.Namespace(config=args.config or manifest["config_path"]))
            if args.gb_2025_eraa:
                settings["load_heatmap_2025_gb_eraa"] = True
            plot_reduced_plants_maps(path, settings)
            plot_reduced_voltage_map(path, settings)
            print(f"Updated reduced-grid maps: {path}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "suite":
        return run_reduction_suite(argv[1:])
    if argv and argv[0] == "plots":
        return run_plant_map_plots(argv[1:])
    args = parse_cli_args(argv)
    settings = resolve_grid_settings(args)
    if args.check:
        report = preflight_grid(settings)
        print(json.dumps(report, indent=2, default=str))
        return 0 if report["ready"] else 1
    run_grid_reduction(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
