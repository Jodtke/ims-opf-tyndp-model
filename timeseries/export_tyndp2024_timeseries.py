"""Export complete TYNDP 2024 OPF time series as partitioned Parquet data.

Bus-level data use a wide 8,760-row matrix. Repeated identifiers such as the
target year, network case, weather year, and technology live in Hive-style
partition paths instead of being repeated for every bus-hour.
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import logging
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dsr.dsr_disaggregation import climate_variant_members  # noqa: E402
from load.load_disaggregation_runner import (  # noqa: E402
    compute_cluster_shares,
    load_nuts3_proxies,
    load_original_buses,
    load_target_bus_ids,
)
from powerplants.other_availability_bus_profiles import (  # noqa: E402
    load_and_aggregate_profile,
    load_load_shares,
    load_other_capacity_basis,
)
from powerplants.powerplants_common import source_country_mapping_from_load_shares  # noqa: E402
from renewables.res_common import res_cell_weight_arrays  # noqa: E402
from timeseries.timeseries_store import (hourly_partition_path, technology_partition, parquet_source,
                                         read_parquet_partition, partition_rows, partition_metadata,
                                         compact_timeseries_store)  # noqa: E402
from tyndp_common.buses import dc_bus_mask  # noqa: E402
from tyndp_common.constants import MODEL_TARGET_YEARS, TYNDP_SCENARIO, WEATHER_YEARS, scenario_mask  # noqa: E402
from tyndp_common.countries import (  # noqa: E402
    normalize_country_code,
    normalize_country_name_or_code,
    normalize_source_country,
)
from tyndp_common.country_clusters import (  # noqa: E402
    derive_network_country_map,
    map_country_code,
    merge_country_cluster_maps,
    read_country_cluster_map,
    read_excluded_countries,
)
from tyndp_common.fileio import detect_delimiter, windows_io_path  # noqa: E402
from tyndp_common.settings import DATA_ROOT, PROJECT_ROOT  # noqa: E402
from tyndp_common.sources import (  # noqa: E402
    PECD_CALENDAR_POLICY,
    PECD_CALENDAR_VERSION,
    italian_pv_identity,
    italian_pv_path,
    normalize_market_node,
    normalize_pecd_calendar,
    pecd_calendar_provenance,
    prepare_corsica_target_year,
    read_italian_pv,
    unspecified_corsica_scenario,
)

LOG = logging.getLogger("export_tyndp2024_timeseries")

DEFAULT_PROJECT_ROOT = PROJECT_ROOT
DEFAULT_DATA_ROOT = DATA_ROOT
DEFAULT_TARGET_YEARS = MODEL_TARGET_YEARS
DEFAULT_WEATHER_YEARS = WEATHER_YEARS
DEFAULT_DATASETS = ("load", "res", "h2", "dsr", "other_res", "other_nonres", "hydro")
HOURS_PER_YEAR = 8760
H2_NEGATIVE_OUTLIER_P99_MULTIPLIER = 2.0
SCENARIO = TYNDP_SCENARIO
RES_CASE_NAME = "res_corine_luisa_wdpa_onoff_acdc"
RES_WEATHER_SUBDIR = Path("renewables") / "atlite_copy" / "corine_luisa_wdpa_onoff_acdc"
RES_CALENDAR_METADATA = {
    b"pecd_calendar_version": str(PECD_CALENDAR_VERSION).encode("ascii"),
    b"pecd_calendar_policy": PECD_CALENDAR_POLICY.encode("ascii"),
}

# Rooftop PV and CSP have no raster of their own; their bus profiles use the PV
# capacity factors and are scaled to their own TYNDP national generation.
RES_BUS_CONFIG = {
    "pv": {
        "weather_subdir": "pv",
        "weather_prefix": "pv_cf_",
        "bus_index_var": "onshore_bus_index",
        "weight_var": "pv_scenario_capacity_mw",
    },
    "pv_rooftop": {
        "weather_subdir": "pv",
        "weather_prefix": "pv_cf_",
        "bus_index_var": "onshore_bus_index",
        "weight_var": "pv_rooftop_scenario_capacity_mw",
    },
    "csp": {
        "weather_subdir": "pv",
        "weather_prefix": "pv_cf_",
        "bus_index_var": "onshore_bus_index",
        "weight_var": "csp_scenario_capacity_mw",
    },
    "onwind": {
        "weather_subdir": "onwind",
        "weather_prefix": "onwind_cf_",
        "bus_index_var": "onshore_bus_index",
        "weight_var": "onwind_scenario_capacity_mw",
    },
    "offwind": {
        "weather_subdir": "offwind",
        "weather_prefix": "offwind_cf_",
        "bus_index_var": "offshore_bus_index",
        "weight_var": "offwind_scenario_capacity_mw",
    },
}

SOLAR_TECHS = (
    "solar_pv",
    "solar_rooftop",
    "solar_thermal",
    "solar_thermal_with_storage",
)
SOURCE_RES_TECHS = (*SOLAR_TECHS, "wind_onshore", "wind_offshore")
RES_SOURCE_GROUPS = {
    "pv": ("solar_pv",),
    "pv_rooftop": ("solar_rooftop",),
    "csp": ("solar_thermal", "solar_thermal_with_storage"),
    "onwind": ("wind_onshore",),
    "offwind": ("wind_offshore",),
}


@dataclass
class ResWeights:
    matrix: sp.csr_matrix
    bus_weight_sum: np.ndarray
    scenario_capacity_mw: np.ndarray


@dataclass
class NetworkContext:
    target_year: int
    network_case: str
    network_dir: Path
    cluster_map: Any
    excluded_source_countries: set[str]
    shares_by_country: dict[str, list[dict[str, object]]]
    bus_ids: list[str]
    res_bus_ids: list[str] = field(default_factory=list)
    res_country_indices: dict[str, np.ndarray] = field(default_factory=dict)
    res_weights: dict[str, ResWeights] = field(default_factory=dict)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--nuts3-shapes", type=Path, default=None,
                        help="Shared NUTS3 population/GDP source when the producer root has no datashapes.")
    parser.add_argument(
        "--res-case-name", default=RES_CASE_NAME,
        help="RES producer subdirectory below each network case (paper networks: res_wdpa).",
    )
    parser.add_argument("--target-years", nargs="+", type=int, default=list(DEFAULT_TARGET_YEARS))
    parser.add_argument("--weather-years", nargs="+", type=int, default=list(DEFAULT_WEATHER_YEARS))
    parser.add_argument(
        "--network-cases",
        nargs="+",
        required=True,
        help="Exact reduced-network directory names.",
    )
    parser.add_argument("--datasets", nargs="+", choices=DEFAULT_DATASETS, default=list(DEFAULT_DATASETS))
    parser.add_argument(
        "--res-technologies",
        nargs="+",
        choices=tuple(RES_BUS_CONFIG),
        default=list(RES_BUS_CONFIG),
        help="RES technologies to export when the res dataset is selected.",
    )
    parser.add_argument(
        "--res-weather-root",
        type=Path,
        default=None,
        help=(
            "Root containing pv/, onwind/, and offwind/ CF files. Defaults to "
            f"<project-root>/{RES_WEATHER_SUBDIR.as_posix()}."
        ),
    )
    parser.add_argument("--compression", default="zstd")
    parser.add_argument("--res-chunk-hours", type=int, default=168)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--skip-manifest", action="store_true")
    parser.add_argument(
        "--validation-case",
        default=None,
        help="Network case used for cross-checks; defaults to the first requested case.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def nonleap_dates() -> list[tuple[int, int]]:
    return [(month, day) for month in range(1, 13) for day in range(1, calendar.monthrange(2001, month)[1] + 1)]


NONLEAP_DATES = nonleap_dates()
DATE_TO_DAY_INDEX = {f"{day:02d}.{month:02d}.": index for index, (month, day) in enumerate(NONLEAP_DATES)}


def timestamps_for_weather_year(year: int) -> pd.DatetimeIndex:
    values = [
        pd.Timestamp(year=year, month=month, day=day, hour=hour, tz="UTC")
        for month, day in NONLEAP_DATES
        for hour in range(24)
    ]
    return pd.DatetimeIndex(values, name="timestamp")


def time_positions_for_weather_year(year: int) -> np.ndarray:
    timestamps = timestamps_for_weather_year(year).tz_localize(None)
    start = pd.Timestamp(year=year, month=1, day=1)
    return ((timestamps - start) / pd.Timedelta(hours=1)).astype(int).to_numpy()


def read_res_cf_chunk(cf: xr.DataArray, positions: np.ndarray) -> np.ndarray:
    """Read consecutive source hours, then omit February 29 in memory.

    ``cf`` has time as its first dimension and positions are increasing. Passing
    the gapped leap-year index to NetCDF4 can repeatedly decompress whole chunks
    for individual hours. A single bounding slice reads at most 24 extra hours.
    Atlite timestamps stay unchanged; only the existing non-leap selection is
    applied after loading the block.
    """
    first, stop = int(positions[0]), int(positions[-1]) + 1
    block = cf.isel(time=slice(first, stop)).values
    if stop - first != len(positions):
        block = block[positions - first]
    return np.asarray(block, dtype=np.float64)


def frame_to_cube(
    frame: pd.DataFrame,
    *,
    years: list[int],
    year_column: str,
    date_column: str,
    hour_column: str,
    value_column: str,
    hour_base: int,
    missing_full_year_policy: str = "zero",
    profile_label: str | None = None,
) -> np.ndarray:
    if missing_full_year_policy not in {"zero", "hourly_mean"}:
        raise ValueError("missing_full_year_policy must be either 'zero' or 'hourly_mean'")
    year_index = {year: index for index, year in enumerate(years)}
    selected = frame[pd.to_numeric(frame[year_column], errors="coerce").isin(years)].copy()
    if selected.empty:
        if missing_full_year_policy == "hourly_mean":
            raise ValueError(f"{profile_label or 'profile'} has no rows for any requested weather year")
        return np.zeros((len(years), HOURS_PER_YEAR), dtype=np.float64)

    year_pos = pd.to_numeric(selected[year_column], errors="raise").astype(int).map(year_index)
    day_pos = selected[date_column].astype(str).str.strip().map(DATE_TO_DAY_INDEX)
    hour = pd.to_numeric(selected[hour_column], errors="raise").astype(int) - int(hour_base)
    invalid = year_pos.isna() | day_pos.isna() | hour.lt(0) | hour.gt(23)
    if bool(invalid.any()):
        bad = selected.loc[invalid, [year_column, date_column, hour_column]].head(10)
        raise ValueError(f"Invalid hourly profile keys: {bad.to_dict('records')}")

    flat_index = year_pos.to_numpy(int) * HOURS_PER_YEAR + day_pos.to_numpy(int) * 24 + hour.to_numpy(int)
    duplicated = pd.Series(flat_index).duplicated(keep=False).to_numpy()
    if bool(duplicated.any()):
        # One export file holds one source series. Repeated keys mean that several
        # series share one label (e.g. a mislabelled source sheet); summing them
        # silently would double the profile, so the export must be repaired.
        bad = selected.iloc[np.flatnonzero(duplicated)[:6]][[year_column, date_column, hour_column, value_column]]
        raise ValueError(
            f"{profile_label or 'profile'} has {int(duplicated.sum())} rows sharing "
            f"{int(pd.Series(flat_index[duplicated]).nunique())} hourly keys, e.g. {bad.to_dict('records')}. "
            "Several source series carry the same label; repair the export "
            "(load/repair_tyndp2024_load_exports.py for TYNDP load files) instead of summing them."
        )
    values = pd.to_numeric(selected[value_column], errors="coerce").fillna(0.0).to_numpy(np.float64)
    output = np.zeros(len(years) * HOURS_PER_YEAR, dtype=np.float64)
    counts = np.zeros(len(output), dtype=np.int16)
    output[flat_index] = values
    counts[flat_index] = 1
    missing_year_indices: list[int] = []
    complete_year_indices: list[int] = []
    for index, year in enumerate(years):
        year_counts = counts[index * HOURS_PER_YEAR : (index + 1) * HOURS_PER_YEAR]
        if bool((year_counts == 0).all()):
            missing_year_indices.append(index)
            continue
        if not bool((year_counts > 0).all()):
            missing = int((year_counts == 0).sum())
            raise ValueError(f"Hourly profile for weather_year={year} is missing {missing} timesteps")
        complete_year_indices.append(index)

    cube = output.reshape(len(years), HOURS_PER_YEAR)
    for index in missing_year_indices:
        year = years[index]
        if missing_full_year_policy == "hourly_mean":
            if not complete_year_indices:
                raise ValueError(
                    f"{profile_label or 'profile'} cannot impute weather_year={year}: "
                    "no complete weather years are available"
                )
            cube[index] = cube[complete_year_indices].mean(axis=0)
            LOG.warning(
                "%s has no rows for weather_year=%s; using the hour-of-year mean of %s complete years",
                profile_label or "profile",
                year,
                len(complete_year_indices),
            )
        else:
            LOG.warning(
                "%s has no rows for weather_year=%s; using zeros",
                profile_label or "profile",
                year,
            )
    return cube


def partition_is_valid(
    path: Path, expected_rows: int, *, required_metadata: Mapping[bytes, bytes] | None = None,
) -> bool:
    path = windows_io_path(path)
    if not parquet_source(path)[0].is_file():
        return False
    try:
        metadata = partition_metadata(path)
        return (partition_rows(path) == int(expected_rows)
                and all(metadata.get(key) == value for key, value in (required_metadata or {}).items()))
    except Exception:
        return False


def write_parquet_atomic(
    frame: pd.DataFrame,
    path: Path,
    *,
    compression: str,
    overwrite: bool,
    expected_rows: int | None = None,
    schema_metadata: Mapping[bytes, bytes] | None = None,
) -> bool:
    path = windows_io_path(path)
    expected = len(frame) if expected_rows is None else expected_rows
    if not overwrite and partition_is_valid(path, expected, required_metadata=schema_metadata):
        LOG.info("keeping existing partition %s", path)
        return False
    # SMB can report an existing directory before its metadata is readable:
    # Path.mkdir(exist_ok=True) then still raises FileExistsError (WinError 183).
    # Retry this idempotent operation briefly; a real file collision must fail.
    # The previous complete partition remains untouched until the final rename.
    for attempt in range(10):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            break
        except OSError:
            if attempt == 9 or path.parent.is_file():
                raise
            LOG.warning("retrying partition directory creation: %s", path.parent)
            time.sleep(0.5 * (attempt + 1))
    # Keep the temporary basename short: deeply partitioned exports can sit just
    # below the classic Windows MAX_PATH limit, while appending ".tmp" exceeds it.
    temporary = path.with_name(f"tmp{os.getpid()}.pq")
    if temporary.exists():
        temporary.unlink()
    if schema_metadata:
        table = pa.Table.from_pandas(frame, preserve_index=False)
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), **schema_metadata})
        pq.write_table(table, temporary, compression=compression)
    else:
        frame.to_parquet(temporary, index=False, compression=compression)
    for attempt in range(10):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.5 * (attempt + 1))
    LOG.info("wrote %s rows to %s", len(frame), path)
    return True


def matrix_frame(weather_year: int, bus_ids: list[str], values: np.ndarray) -> pd.DataFrame:
    if values.shape != (HOURS_PER_YEAR, len(bus_ids)):
        raise ValueError(f"Unexpected matrix shape {values.shape}; buses={len(bus_ids)}")
    data: dict[str, Any] = {
        "timestamp": timestamps_for_weather_year(weather_year),
        "timestep": np.arange(1, HOURS_PER_YEAR + 1, dtype=np.int16),
    }
    for index, bus_id in enumerate(bus_ids):
        data[str(bus_id)] = values[:, index]
    return pd.DataFrame(data)


def build_context(project_root: Path, target_year: int, network_case: str,
                  nuts3_shapes: Path | None = None) -> NetworkContext:
    network_dir = project_root / "grid" / f"target_year_{target_year}" / network_case
    nuts3_shapes = nuts3_shapes or project_root / "datashapes" / "nuts3_shapes_pop2021_gdp2024.geojson"
    required = [
        network_dir / "buses.csv",
        network_dir / "buses_with_clusters.csv",
        network_dir / "cesa_country_clusters.csv",
        network_dir / "excluded_countries.csv",
        nuts3_shapes,
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing network inputs: " + ", ".join(str(path) for path in missing))

    network_map = derive_network_country_map(network_dir / "buses.csv")
    external_map = read_country_cluster_map(network_dir / "cesa_country_clusters.csv")
    cluster_map = merge_country_cluster_maps(network_map, external_map)
    excluded = read_excluded_countries(network_dir / "excluded_countries.csv")
    target_bus_ids = load_target_bus_ids(network_dir / "buses.csv")
    buses_by_country = load_original_buses(network_dir / "buses_with_clusters.csv", target_bus_ids, cluster_map)
    proxies_by_country = load_nuts3_proxies(
        nuts3_shapes,
        cluster_map,
    )
    shares = compute_cluster_shares(
        buses_by_country=buses_by_country,
        proxies_by_country=proxies_by_country,
        population_weight=0.4,
        gdp_weight=0.6,
        distance_alpha=1.0,
    )
    ordered = [(country, row) for country in sorted(shares) for row in shares[country]]
    bus_ids = sorted({str(row["bus"]) for _, row in ordered})
    return NetworkContext(
        target_year=target_year,
        network_case=network_case,
        network_dir=network_dir,
        cluster_map=cluster_map,
        excluded_source_countries=excluded,
        shares_by_country=shares,
        bus_ids=bus_ids,
    )


def write_load_share_metadata(
    context: NetworkContext,
    output_root: Path,
    *,
    compression: str,
    overwrite: bool,
) -> None:
    rows = []
    for country in sorted(context.shares_by_country):
        for row in context.shares_by_country[country]:
            rows.append(
                {
                    "country": country,
                    "bus_id": str(row["bus"]),
                    "load_share": float(row["load_share"]),
                    "gdp_share": float(row["gdp_share"]),
                    "population_share": float(row["population_share"]),
                }
            )
    path = (
        output_root
        / "metadata"
        / "load_shares"
        / f"target_year={context.target_year}"
        / f"network_case={context.network_case}"
        / "data.parquet"
    )
    write_parquet_atomic(pd.DataFrame(rows), path, compression=compression, overwrite=overwrite)


def source_to_model_profiles(
    source_profiles: Mapping[str, np.ndarray],
    context: NetworkContext,
    *,
    round_source: bool,
) -> dict[str, np.ndarray]:
    output: dict[str, np.ndarray] = {}
    for source_country, profile in source_profiles.items():
        source = normalize_country_code(source_country)
        if source in context.excluded_source_countries:
            continue
        model_country = map_country_code(source, context.cluster_map)
        if not model_country or model_country not in context.shares_by_country:
            continue
        values = np.rint(profile) if round_source else profile
        if model_country not in output:
            output[model_country] = np.zeros_like(values, dtype=np.float64)
        output[model_country] += values
    return output


def contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.pad(mask.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def repair_negative_country_load(
    profile: np.ndarray,
    years: list[int],
) -> dict[str, Any] | None:
    original = profile.copy()
    negative = original < 0.0
    if not bool(negative.any()):
        return None

    by_weather_year: list[dict[str, Any]] = []
    total_runs = 0
    isolated_hours = 0
    weather_year_mean_hours = 0
    week_53_hours = 0
    replacement_energy = 0.0
    original_negative_energy = float(-original[negative].sum())

    for year_index, weather_year in enumerate(years):
        year_negative = negative[year_index]
        if not bool(year_negative.any()):
            continue
        timestamps = timestamps_for_weather_year(weather_year)
        iso_weeks = timestamps.isocalendar().week.to_numpy()
        year_runs = contiguous_true_runs(year_negative)
        year_isolated = 0
        year_mean = 0
        year_week_53 = 0
        year_replacement_energy = 0.0

        for start, end in year_runs:
            run_length = end - start
            if (
                run_length == 1
                and start > 0
                and end < HOURS_PER_YEAR
                and original[year_index, start - 1] > 0.0
                and original[year_index, end] > 0.0
            ):
                replacement = np.asarray(
                    [(original[year_index, start - 1] + original[year_index, end]) / 2.0],
                    dtype=np.float64,
                )
                year_isolated += 1
            else:
                other_years = np.delete(original[:, start:end], year_index, axis=0)
                valid = other_years > 0.0
                counts = valid.sum(axis=0)
                if bool((counts == 0).any()):
                    missing_offsets = np.flatnonzero(counts == 0).tolist()
                    raise ValueError(
                        f"Cannot impute negative load for weather_year={weather_year}, "
                        f"hours={start}:{end}; no positive values in other weather years "
                        f"at offsets {missing_offsets}"
                    )
                replacement = np.where(valid, other_years, 0.0).sum(axis=0) / counts
                year_mean += run_length

            if bool((replacement <= 0.0).any()):
                raise ValueError(
                    f"Negative-load repair produced non-positive values for "
                    f"weather_year={weather_year}, hours={start}:{end}"
                )
            profile[year_index, start:end] = replacement
            year_replacement_energy += float(replacement.sum())
            year_week_53 += int((iso_weeks[start:end] == 53).sum())

        affected = original[year_index, year_negative]
        by_weather_year.append(
            {
                "weather_year": int(weather_year),
                "negative_runs": len(year_runs),
                "negative_hours": int(year_negative.sum()),
                "isolated_linear_interpolation_hours": year_isolated,
                "other_weather_year_hour_mean_hours": year_mean,
                "iso_week_53_hours": year_week_53,
                "minimum_mw": float(affected.min()),
                "removed_negative_energy_mwh": float(-affected.sum()),
                "replacement_energy_mwh": year_replacement_energy,
                "net_load_adjustment_mwh": year_replacement_energy + float(-affected.sum()),
            }
        )
        total_runs += len(year_runs)
        isolated_hours += year_isolated
        weather_year_mean_hours += year_mean
        week_53_hours += year_week_53
        replacement_energy += year_replacement_energy

    if bool((profile < 0.0).any()):
        raise ValueError("Negative country load remains after repair")
    return {
        "method": ("isolated_negative_hour_linear_interpolation;contiguous_negative_run_other_weather_year_hour_mean"),
        "negative_runs": total_runs,
        "negative_hours": int(negative.sum()),
        "isolated_linear_interpolation_hours": isolated_hours,
        "other_weather_year_hour_mean_hours": weather_year_mean_hours,
        "iso_week_53_hours": week_53_hours,
        "minimum_mw": float(original[negative].min()),
        "removed_negative_energy_mwh": original_negative_energy,
        "replacement_energy_mwh": replacement_energy,
        "net_load_adjustment_mwh": replacement_energy + original_negative_energy,
        "by_weather_year": by_weather_year,
    }


def load_source_demand(
    data_root: Path,
    target_year: int,
    years: list[int],
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], list[dict[str, Any]]]:
    root = data_root / "raw" / "load" / "tyndp2024" / str(target_year)
    files = sorted(root.glob(f"tyndp2024_load_*_{target_year}*.csv"))
    if not files:
        raise FileNotFoundError(f"No TYNDP load profiles found below {root}")
    profiles: dict[str, np.ndarray] = {}
    imputations: list[dict[str, Any]] = []
    negative_corrections: list[dict[str, Any]] = []
    source_files: dict[str, set[str]] = defaultdict(set)
    source_zones: dict[str, set[str]] = defaultdict(set)
    for path in files:
        frame = pd.read_csv(
            path,
            sep=";",
            usecols=["country", "zone", "scenario", "target_year", "Date", "Hour", "Year", "Demand"],
            low_memory=False,
        )
        scenario = scenario_mask(frame["scenario"], SCENARIO)
        if bool(scenario.any()):
            frame = frame[scenario | unspecified_corsica_scenario(frame)].copy()
        target_values = pd.to_numeric(frame["target_year"], errors="coerce")
        if bool(target_values.eq(target_year).any()):
            frame = frame[target_values.eq(target_year)].copy()
        if frame.empty:
            continue
        source = normalize_source_country(frame["country"].iloc[0], frame["zone"].iloc[0])
        if not source:
            raise ValueError(f"Cannot determine source country for {path}")
        source_files[source].add(str(path))
        source_zones[source].add(normalize_market_node(frame["zone"].iloc[0]))
        available_years = sorted(set(pd.to_numeric(frame["Year"], errors="coerce").dropna().astype(int)) & set(years))
        for missing_year in sorted(set(years) - set(available_years)):
            imputations.append(
                {
                    "target_year": target_year,
                    "source_country": source,
                    "source_zone": str(frame["zone"].iloc[0]).strip(),
                    "source_file": str(path),
                    "weather_year": missing_year,
                    "method": "hour_of_year_mean",
                    "complete_weather_years": available_years,
                }
            )
        cube = frame_to_cube(
            frame,
            years=years,
            year_column="Year",
            date_column="Date",
            hour_column="Hour",
            value_column="Demand",
            hour_base=0,
            missing_full_year_policy="hourly_mean",
            profile_label=path.name,
        )
        profiles.setdefault(source, np.zeros_like(cube))
        profiles[source] += cube
        LOG.info("read load profile %s", path.name)

    for source, profile in profiles.items():
        correction = repair_negative_country_load(profile, years)
        if correction is None:
            continue
        negative_corrections.append(
            {
                "target_year": target_year,
                "source_country": source,
                "source_zones": sorted(source_zones[source]),
                "source_files": sorted(source_files[source]),
                **correction,
            }
        )
        LOG.warning(
            "%s aggregate contains %s negative load hours; repairing %s isolated hours "
            "by interpolation and %s hours from other weather years",
            source,
            correction["negative_hours"],
            correction["isolated_linear_interpolation_hours"],
            correction["other_weather_year_hour_mean_hours"],
        )
    return profiles, imputations, negative_corrections


def export_load(
    contexts: list[NetworkContext],
    data_root: Path,
    output_root: Path,
    years: list[int],
    *,
    compression: str,
    overwrite: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    imputations: list[dict[str, Any]] = []
    negative_corrections: list[dict[str, Any]] = []
    for target_year in sorted({context.target_year for context in contexts}):
        source_profiles, target_imputations, target_negative_corrections = load_source_demand(
            data_root,
            target_year,
            years,
        )
        imputations.extend(target_imputations)
        negative_corrections.extend(target_negative_corrections)
        for context in [item for item in contexts if item.target_year == target_year]:
            write_load_share_metadata(context, output_root, compression=compression, overwrite=overwrite)
            model_profiles = source_to_model_profiles(source_profiles, context, round_source=True)
            bus_index = {bus_id: index for index, bus_id in enumerate(context.bus_ids)}
            for year_index, weather_year in enumerate(years):
                # A reduced bus can receive load from several countries. Sum
                # their fractional allocations before rounding: rounding each
                # contribution separately accumulates errors above one MW.
                values = np.zeros((HOURS_PER_YEAR, len(context.bus_ids)), dtype=np.float64)
                for model_country, profile in model_profiles.items():
                    if normalize_country_code(model_country) in context.excluded_source_countries:
                        continue
                    country_rows = context.shares_by_country.get(model_country, [])
                    if not country_rows:
                        continue
                    recipient_buses = [str(row["bus"]) for row in country_rows]
                    shares = np.asarray(
                        [float(row["load_share"]) for row in country_rows],
                        dtype=np.float64,
                    )
                    source_values = np.rint(profile[year_index])
                    allocated = source_values[:, None] * shares[None, :]
                    for local_index, bus_id in enumerate(recipient_buses):
                        values[:, bus_index[bus_id]] += allocated[:, local_index]
                path = hourly_partition_path(
                    output_root,
                    "load",
                    target_year=target_year,
                    network_case=context.network_case,
                    weather_year=weather_year,
                )
                write_parquet_atomic(
                    matrix_frame(weather_year, context.bus_ids, np.rint(values).astype(np.int32)),
                    path,
                    compression=compression,
                    overwrite=overwrite,
                    expected_rows=HOURS_PER_YEAR,
                )
    return imputations, negative_corrections


def repair_negative_h2_values(
    values: np.ndarray,
    years: list[int],
    *,
    p99_multiplier: float = H2_NEGATIVE_OUTLIER_P99_MULTIPLIER,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Mirror plausible negative H2 values and zero implausible outliers."""
    if values.shape != (len(years), HOURS_PER_YEAR):
        raise ValueError(f"Unexpected H2 profile shape {values.shape}; expected ({len(years)}, {HOURS_PER_YEAR})")
    corrected = values.copy()
    corrections: list[dict[str, Any]] = []
    for year_index, weather_year in enumerate(years):
        profile = corrected[year_index]
        negative_mask = profile < 0.0
        if not negative_mask.any():
            continue
        positive = profile[profile > 0.0]
        positive_p99_mw = float(np.quantile(positive, 0.99)) if len(positive) else 0.0
        outlier_threshold_mw = positive_p99_mw * p99_multiplier
        negative_magnitudes = np.abs(profile[negative_mask])
        mirror_mask = negative_magnitudes <= outlier_threshold_mw
        profile[negative_mask] = np.where(mirror_mask, negative_magnitudes, 0.0)
        corrections.append(
            {
                "weather_year": int(weather_year),
                "negative_values": int(len(negative_magnitudes)),
                "mirrored_to_positive": int(mirror_mask.sum()),
                "replaced_with_zero": int((~mirror_mask).sum()),
                "positive_p99_mw": positive_p99_mw,
                "outlier_threshold_mw": outlier_threshold_mw,
                "largest_negative_magnitude_mw": float(negative_magnitudes.max()),
            }
        )
    return corrected, corrections


def load_h2_source_profiles(
    data_root: Path,
    target_year: int,
    years: list[int],
) -> tuple[dict[str, np.ndarray], dict[str, float], list[dict[str, Any]]]:
    root = data_root / "raw" / "h2" / "tyndp2024"
    profile_root = root / str(target_year)
    profiles: dict[str, np.ndarray] = {}
    negative_corrections: list[dict[str, Any]] = []
    for path in sorted(profile_root.glob(f"tyndp2024_h2_*_{target_year}.csv")):
        frame = pd.read_csv(path, sep=";", low_memory=False)
        if frame.empty:
            continue
        source = normalize_source_country(frame["country"].iloc[0], frame.get("zone", pd.Series([""])).iloc[0])
        cube = frame_to_cube(
            frame,
            years=years,
            year_column="Year",
            date_column="Date",
            hour_column="Hour",
            value_column="H2_demand",
            hour_base=1,
        )
        cube, source_corrections = repair_negative_h2_values(cube, years)
        for correction in source_corrections:
            correction.update(
                {
                    "target_year": int(target_year),
                    "source_country": source,
                    "source_file": str(path),
                }
            )
        negative_corrections.extend(source_corrections)
        profiles.setdefault(source, np.zeros_like(cube))
        profiles[source] += cube
        LOG.info("read H2 profile %s", path.name)

    efficiency_path = root / f"electrolyser_power_{target_year}_tyndp2024.csv"
    efficiencies: dict[str, float] = {}
    if efficiency_path.exists():
        frame = pd.read_csv(efficiency_path, sep=";")
        frame["country_norm"] = frame["country"].map(normalize_country_name_or_code).map(normalize_country_code)
        frame["power_mw"] = pd.to_numeric(frame["power_mw"], errors="coerce").fillna(0.0)
        frame["eff"] = pd.to_numeric(frame["eff"], errors="coerce")
        for country, group in frame.groupby("country_norm"):
            weights = group["power_mw"].to_numpy(float)
            values = group["eff"].to_numpy(float)
            valid = np.isfinite(values)
            if valid.any() and float(weights[valid].sum()) > 0.0:
                efficiencies[str(country)] = float(np.average(values[valid], weights=weights[valid]))
            elif valid.any():
                efficiencies[str(country)] = float(values[valid].mean())
    return profiles, efficiencies, negative_corrections


def export_h2(
    canonical_contexts: Mapping[int, NetworkContext],
    data_root: Path,
    output_root: Path,
    years: list[int],
    *,
    compression: str,
    overwrite: bool,
) -> list[dict[str, Any]]:
    negative_corrections: list[dict[str, Any]] = []
    for target_year, context in canonical_contexts.items():
        source_profiles, efficiencies, target_corrections = load_h2_source_profiles(data_root, target_year, years)
        negative_corrections.extend(target_corrections)
        source_electric = {
            country: np.divide(
                profile,
                efficiencies.get(country, 0.0),
                out=np.zeros_like(profile),
                where=efficiencies.get(country, 0.0) > 0.0,
            )
            for country, profile in source_profiles.items()
        }
        model_h2 = source_to_model_profiles(source_profiles, context, round_source=False)
        model_electric = source_to_model_profiles(source_electric, context, round_source=False)
        model_electric_rounded = source_to_model_profiles(source_electric, context, round_source=True)
        countries = sorted(set(model_h2) | set(model_electric))
        for year_index, weather_year in enumerate(years):
            frames = []
            timestamps = timestamps_for_weather_year(weather_year)
            timestep = np.arange(1, HOURS_PER_YEAR + 1, dtype=np.int16)
            for country in countries:
                frames.append(
                    pd.DataFrame(
                        {
                            "timestamp": timestamps,
                            "timestep": timestep,
                            "country": country,
                            "h2_demand_mw": model_h2.get(country, np.zeros((len(years), HOURS_PER_YEAR)))[
                                year_index
                            ].astype(np.float32),
                            "electrolyser_load_mw": model_electric.get(country, np.zeros((len(years), HOURS_PER_YEAR)))[
                                year_index
                            ].astype(np.float32),
                            "electrolyser_load_rounded_mw": model_electric_rounded.get(
                                country, np.zeros((len(years), HOURS_PER_YEAR))
                            )[year_index].astype(np.int32),
                        }
                    )
                )
            output = pd.concat(frames, ignore_index=True)
            path = hourly_partition_path(
                output_root,
                "h2_country",
                target_year=target_year,
                weather_year=weather_year,
            )
            write_parquet_atomic(output, path, compression=compression, overwrite=overwrite)

        metadata = pd.DataFrame(
            [
                {"source_country": country, "electrolyser_efficiency": efficiency}
                for country, efficiency in sorted(efficiencies.items())
            ]
        )
        metadata_path = (
            output_root / "metadata" / "h2" / f"target_year={target_year}" / "electrolyser_efficiency.parquet"
        )
        write_parquet_atomic(metadata, metadata_path, compression=compression, overwrite=overwrite)
    return negative_corrections


def dsr_source_dir(project_root: Path, context: NetworkContext) -> Path:
    return project_root / "dsr" / f"target_year_{context.target_year}" / context.network_case


def dsr_units_path(output_root: Path, context: NetworkContext) -> Path:
    return (
        output_root
        / "metadata"
        / "dsr_units"
        / f"target_year={context.target_year}"
        / f"network_case={context.network_case}"
        / "data.parquet"
    )


def dsr_price_bands_path(output_root: Path, target_year: int) -> Path:
    return output_root / "metadata" / "dsr_price_bands" / f"target_year={target_year}" / "data.parquet"


def load_dsr_units(project_root: Path, context: NetworkContext) -> pd.DataFrame:
    path = dsr_source_dir(project_root, context) / "dsr_capacity_country_bus.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, sep=detect_delimiter(path), low_memory=False)
    required = {"unit_id", "bus_id", "source_band_uid", "installed_capacity_mw"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"DSR unit metadata {path} is missing columns {sorted(missing)}")
    if "year" in frame.columns:
        frame = frame[pd.to_numeric(frame["year"], errors="coerce").eq(context.target_year)].copy()
    if "scenario" in frame.columns:
        frame = frame[scenario_mask(frame["scenario"], SCENARIO) | unspecified_corsica_scenario(frame)].copy()
    numeric_columns = [
        "price_eur_mwh",
        "activation_hours",
        "climate_year_start",
        "climate_year_end",
        "capacity_share",
        "installed_capacity_mw",
        "source_installed_capacity_mw",
        "units",
        "source_units",
    ]
    for column in numeric_columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame[frame["installed_capacity_mw"].fillna(0.0).gt(0.0)].copy()
    if frame.empty:
        raise ValueError(f"No positive DSR bus-price-band units found in {path}")
    if bool(frame["unit_id"].astype(str).duplicated().any()):
        raise ValueError(f"Duplicate DSR unit_id values in {path}")
    if bool(frame[["bus_id", "source_band_uid"]].astype(str).duplicated().any()):
        raise ValueError(f"Duplicate DSR bus/source-band allocations in {path}")
    return frame.sort_values(["country", "bus_id", "market_node", "band_id"]).reset_index(drop=True)


def load_dsr_price_bands(project_root: Path, context: NetworkContext) -> pd.DataFrame:
    path = dsr_source_dir(project_root, context) / "dsr_price_bands_model_country.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, sep=detect_delimiter(path), low_memory=False)
    if "year" in frame.columns:
        frame = frame[pd.to_numeric(frame["year"], errors="coerce").eq(context.target_year)].copy()
    if "scenario" in frame.columns:
        frame = frame[scenario_mask(frame["scenario"], SCENARIO) | unspecified_corsica_scenario(frame)].copy()
    if frame.empty or "source_band_uid" not in frame.columns:
        raise ValueError(f"No DSR price-band metadata found in {path}")
    if bool(frame["source_band_uid"].astype(str).duplicated().any()):
        raise ValueError(f"Duplicate source_band_uid values in {path}")
    numeric_columns = [
        "installed_capacity_mw",
        "units",
        "activation_hours",
        "price_eur_mwh",
        "climate_year_start",
        "climate_year_end",
    ]
    for column in numeric_columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values(["country", "market_node", "band_id"]).reset_index(drop=True)


def dsr_band_partition_is_valid(path: Path, source_bands: list[str]) -> bool:
    if not partition_is_valid(path, HOURS_PER_YEAR):
        return False
    try:
        columns = [c for c in pq.ParquetFile(parquet_source(path)[0]).schema.names if c != "_weather_year"]
    except Exception:
        return False
    return columns == ["timestamp", "timestep", *source_bands]


def build_dsr_band_availability(
    data_root: Path,
    target_year: int,
    source_bands: list[str],
    *,
    members: Mapping[str, str] | None = None,
    chunksize: int = 250_000,
) -> pd.DataFrame:
    """Return the hourly availability factor per source band.

    ``members`` maps raw band UIDs to the merged band of their climate-year
    variants (:func:`dsr.dsr_disaggregation.climate_variant_members`); a merged
    band gets the mean over its variants.
    """
    path = data_root / "raw" / "dsr" / "tyndp2024" / f"dsr_available_capacity_{target_year}_tyndp2024.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    if not source_bands:
        raise ValueError(f"No positive DSR source bands requested for target_year={target_year}")

    band_index = {band: index for index, band in enumerate(source_bands)}
    member_index = {band: index for band, index in band_index.items()}
    for raw, merged in (members or {}).items():
        if merged in band_index:
            member_index[raw] = band_index[merged]
    expected = np.bincount(list(member_index.values()), minlength=len(source_bands))
    values = np.zeros((HOURS_PER_YEAR, len(source_bands)), dtype=np.float64)
    counts = np.zeros((HOURS_PER_YEAR, len(source_bands)), dtype=np.uint8)
    usecols = ["year", "scenario", "market_node", "band_id", "timestep", "availability_factor"]
    for chunk in pd.read_csv(
        path,
        sep=detect_delimiter(path),
        usecols=usecols,
        dtype={"scenario": "string", "market_node": "string", "band_id": "string"},
        chunksize=chunksize,
        low_memory=False,
    ):
        year = pd.to_numeric(chunk["year"], errors="coerce")
        scenario = scenario_mask(chunk["scenario"], SCENARIO)
        chunk = chunk[year.eq(target_year) & (scenario | unspecified_corsica_scenario(chunk))].copy()
        if chunk.empty:
            continue
        chunk["source_band_uid"] = chunk["market_node"].astype(str) + "|" + chunk["band_id"].astype(str)
        chunk = chunk[chunk["source_band_uid"].isin(member_index)].copy()
        if chunk.empty:
            continue
        rows = pd.to_numeric(chunk["timestep"], errors="coerce") - 1
        columns = chunk["source_band_uid"].map(member_index)
        factors = pd.to_numeric(chunk["availability_factor"], errors="coerce")
        invalid = rows.isna() | rows.lt(0) | rows.ge(HOURS_PER_YEAR) | columns.isna() | factors.isna()
        if bool(invalid.any()):
            bad = chunk.loc[invalid, ["market_node", "band_id", "timestep", "availability_factor"]].head(10)
            raise ValueError(f"Invalid DSR availability rows in {path}: {bad.to_dict('records')}")
        factor_values = factors.to_numpy(np.float64)
        if bool((~np.isfinite(factor_values)).any()) or bool((factor_values < 0.0).any()):
            raise ValueError(f"DSR availability factors must be finite and non-negative in {path}")
        row_values = rows.to_numpy(np.int64)
        column_values = columns.to_numpy(np.int64)
        np.add.at(values, (row_values, column_values), factor_values)
        np.add.at(counts, (row_values, column_values), 1)

    missing = int((counts < expected).sum())
    duplicates = int((counts > expected).sum())
    if missing or duplicates:
        raise ValueError(
            f"Incomplete DSR band matrix for target_year={target_year}: "
            f"missing_cells={missing}, duplicate_cells={duplicates}"
        )
    return matrix_frame(target_year, source_bands, values / expected)


def export_dsr(
    contexts: list[NetworkContext],
    data_root: Path,
    project_root: Path,
    output_root: Path,
    *,
    compression: str,
    overwrite: bool,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    target_years = sorted({context.target_year for context in contexts})
    for target_year in target_years:
        year_contexts = [context for context in contexts if context.target_year == target_year]
        price_bands_by_case: list[tuple[NetworkContext, pd.DataFrame]] = []
        source_bands_for_year: set[str] = set()

        for context in year_contexts:
            units = load_dsr_units(project_root, context)
            price_bands = load_dsr_price_bands(project_root, context)
            source_bands = sorted(units["source_band_uid"].astype(str).unique().tolist())
            missing_price_bands = sorted(set(source_bands) - set(price_bands["source_band_uid"].astype(str)))
            if missing_price_bands:
                raise ValueError(
                    f"DSR units for target_year={context.target_year}, "
                    f"network_case={context.network_case} reference missing price bands: "
                    f"{missing_price_bands[:10]}"
                )

            write_parquet_atomic(
                units,
                dsr_units_path(output_root, context),
                compression=compression,
                overwrite=overwrite,
                expected_rows=len(units),
            )
            price_bands_by_case.append((context, price_bands))
            source_bands_for_year.update(source_bands)
            summary[f"{context.target_year}/{context.network_case}"] = {
                "positive_bus_price_band_units": int(len(units)),
                "positive_source_bands": int(len(source_bands)),
                "buses": int(units["bus_id"].astype(str).nunique()),
                "installed_capacity_mw": float(units["installed_capacity_mw"].sum()),
                "available_capacity_formula": (
                    "installed_capacity_mw(unit) * availability_factor(source_band_uid, timestep)"
                ),
            }

        reference_context, reference_price_bands = price_bands_by_case[0]
        reference_price_bands = reference_price_bands.sort_values("source_band_uid").reset_index(drop=True)
        for context, candidate in price_bands_by_case[1:]:
            candidate = candidate.sort_values("source_band_uid").reset_index(drop=True)
            try:
                pd.testing.assert_frame_equal(
                    reference_price_bands,
                    candidate,
                    check_dtype=False,
                    check_like=True,
                )
            except AssertionError as exc:
                raise ValueError(
                    "DSR price-band metadata differs between network cases "
                    f"{reference_context.network_case!r} and {context.network_case!r} "
                    f"for target_year={target_year}"
                ) from exc

        write_parquet_atomic(
            reference_price_bands,
            dsr_price_bands_path(output_root, target_year),
            compression=compression,
            overwrite=overwrite,
            expected_rows=len(reference_price_bands),
        )
        source_bands = sorted(source_bands_for_year)
        availability_path = hourly_partition_path(
            output_root,
            "dsr_band_availability",
            target_year=target_year,
        )
        if overwrite or not dsr_band_partition_is_valid(availability_path, source_bands):
            availability = build_dsr_band_availability(
                data_root, target_year, source_bands, members=climate_variant_members(reference_price_bands)
            )
            write_parquet_atomic(
                availability,
                availability_path,
                compression=compression,
                overwrite=True,
                expected_rows=HOURS_PER_YEAR,
            )
    return summary


def load_res_capacity_rows(data_root: Path, target_year: int) -> pd.DataFrame:
    root = data_root / "raw" / "res" / "tyndp2024"
    solar_path = root / f"solar_power_{target_year}_tyndp2024.csv"
    wind_path = root / f"wind_power_{target_year}_tyndp2024.csv"
    selected_frames = []
    for path in (solar_path, wind_path):
        frame = pd.read_csv(path, sep=";")
        missing = {"year", "scenario"} - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing TYNDP selector columns {sorted(missing)}")
        frame = prepare_corsica_target_year(frame, target_year, "year", path)
        year = pd.to_numeric(frame["year"], errors="coerce").eq(target_year)
        national_trends = year & scenario_mask(frame["scenario"], SCENARIO)
        if not bool(national_trends.any()):
            raise ValueError(f"{path} has no {SCENARIO} rows for target_year={target_year}")
        selected_frames.append(frame[national_trends | (year & unspecified_corsica_scenario(frame))].copy())
    solar, wind = selected_frames

    solar = solar[solar["solar_type"].isin(SOLAR_TECHS)].copy()
    solar["technology"] = solar["solar_type"]
    solar_units = solar.get("unit", pd.Series("GW", index=solar.index)).astype(str).str.upper()
    solar_factors = solar_units.map({"GW": 1000.0, "MW": 1.0})
    if bool(solar_factors.isna().any()):
        invalid_units = sorted(solar_units[solar_factors.isna()].unique().tolist())
        raise ValueError(f"{solar_path} has unsupported capacity units {invalid_units}")
    solar["capacity_mw"] = pd.to_numeric(solar["capacity"], errors="coerce").fillna(0.0) * solar_factors
    solar = solar.rename(columns={"market_node": "zone"})

    wind["technology"] = np.where(wind["wind_type"].eq("onshore"), "wind_onshore", "wind_offshore")
    wind["capacity_mw"] = pd.to_numeric(wind["installed_capacity_GW"], errors="coerce").fillna(0.0) * 1000.0
    wind = wind.rename(columns={"market_node": "zone"})

    rows = pd.concat(
        [
            solar[["country", "zone", "technology", "capacity_mw"]],
            wind[["country", "zone", "technology", "capacity_mw"]],
        ],
        ignore_index=True,
    )
    rows["country"] = [normalize_source_country(country, zone) for country, zone in zip(rows["country"], rows["zone"])]
    rows["zone"] = rows["zone"].astype(str).str.strip().str.upper()
    rows = rows[rows["capacity_mw"].gt(0.0)].copy()
    return rows.groupby(["country", "zone", "technology"], as_index=False)["capacity_mw"].sum()


def res_zone_from_filename(path: Path, target_year: int) -> str:
    match = re.match(rf"^tyndp2024_res_(.+?)_{target_year}(?:_.*)?$", path.stem)
    if not match:
        raise ValueError(f"Cannot infer TYNDP RES zone from {path.name}")
    return match.group(1).upper()


def load_res_zone_cfs(path: Path, years: list[int]) -> dict[str, np.ndarray]:
    """Read raw PECD values and normalize their calendar once, before aggregation."""
    columns = [
        "country",
        "zone",
        "Date",
        "Hour",
        "climate_year",
        "solar",
        "solar_rooftop",
        "solar_utility",
        "wind_onshore",
        "wind_offshore",
    ]
    frame = pd.read_csv(path, sep=";", usecols=columns, low_memory=False)
    profiles = {}
    for column in ("solar", "solar_rooftop", "solar_utility", "wind_onshore", "wind_offshore"):
        raw = frame_to_cube(
            frame, years=years, year_column="climate_year", date_column="Date",
            hour_column="Hour", value_column=column, hour_base=1,
        )
        profiles[column] = np.stack([
            normalize_pecd_calendar(raw[index], year) for index, year in enumerate(years)
        ])
    # Normalize before choosing solar fallbacks. The selected arrays may then
    # share storage safely: none of these derived profiles is shifted again.
    generic, rooftop, utility = (profiles[column] for column in ("solar", "solar_rooftop", "solar_utility"))
    if np.any(utility > 0.0):
        solar_pv = utility
    elif np.any(generic > 0.0):
        solar_pv = generic
    else:
        solar_pv = rooftop
    if np.any(rooftop > 0.0):
        solar_rooftop = rooftop
    elif np.any(generic > 0.0):
        solar_rooftop = generic
    else:
        solar_rooftop = utility
    if np.any(generic > 0.0):
        solar_thermal = generic
    elif np.any(utility > 0.0):
        solar_thermal = utility
    else:
        solar_thermal = rooftop
    return {
        "solar_pv": solar_pv,
        "solar_rooftop": solar_rooftop,
        "solar_thermal": solar_thermal,
        "solar_thermal_with_storage": solar_thermal,
        "wind_onshore": profiles["wind_onshore"],
        "wind_offshore": profiles["wind_offshore"],
    }


def source_res_generation(
    data_root: Path,
    target_year: int,
    years: list[int],
    *,
    apply_italian_pv: bool = True,
    countries: set[str] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """National MW; Italy uses the prepared annual-energy-preserving PV shape.

    ``apply_italian_pv=False`` is reserved for building/checking that correction's
    original PECD annual targets, not a silent production fallback.
    """
    root = data_root / "raw" / "res" / "tyndp2024"
    profile_root = root / str(target_year)
    capacity = load_res_capacity_rows(data_root, target_year)
    files_by_country: dict[str, list[Path]] = {}
    for path in sorted(profile_root.glob("tyndp2024_res_*.csv")):
        zone = res_zone_from_filename(path, target_year)
        country = normalize_source_country("", zone)
        files_by_country.setdefault(country, []).append(path)

    output: dict[str, dict[str, np.ndarray]] = {}
    source_countries = set(files_by_country) | set(capacity["country"].astype(str))
    for country in sorted(source_countries):
        if countries is not None and country not in countries:
            continue
        paths = files_by_country.get(country, [])
        zone_profiles: dict[str, dict[str, np.ndarray]] = {}
        for path in paths:
            zone = res_zone_from_filename(path, target_year)
            zone_profiles[zone] = load_res_zone_cfs(path, years)
            LOG.info("read RES profile %s", path.name)

        country_capacity = capacity[capacity["country"].eq(country)]
        source_tech_generation: dict[str, np.ndarray] = {}
        for technology in SOURCE_RES_TECHS:
            tech_capacity = country_capacity[country_capacity["technology"].eq(technology)]
            capacity_by_zone = {str(row.zone): float(row.capacity_mw) for row in tech_capacity.itertuples(index=False)}
            direct_generation = np.zeros((len(years), HOURS_PER_YEAR), dtype=np.float64)
            direct_profiles: list[tuple[np.ndarray, float]] = []
            cf_only_profiles: list[np.ndarray] = []
            all_profiles: list[np.ndarray] = []
            for zone, profiles in zone_profiles.items():
                profile = profiles[technology]
                has_cf = bool(np.any(profile > 0.0))
                if not has_cf:
                    continue
                all_profiles.append(profile)
                zone_capacity = capacity_by_zone.get(zone)
                if zone_capacity is None:
                    cf_only_profiles.append(profile)
                else:
                    direct_profiles.append((profile, zone_capacity))
                    direct_generation += profile * zone_capacity

            unmatched_capacity = sum(
                value
                for zone, value in capacity_by_zone.items()
                if zone not in zone_profiles or not bool(np.any(zone_profiles[zone][technology] > 0.0))
            )
            fallback = np.zeros_like(direct_generation)
            if unmatched_capacity > 0.0:
                if cf_only_profiles:
                    fallback = np.mean(np.stack(cf_only_profiles), axis=0)
                elif direct_profiles:
                    total_weight = sum(weight for _, weight in direct_profiles)
                    fallback = sum(profile * weight for profile, weight in direct_profiles) / total_weight
                elif all_profiles:
                    fallback = np.mean(np.stack(all_profiles), axis=0)
            source_tech_generation[technology] = direct_generation + fallback * unmatched_capacity

        output[country] = {
            technology: np.rint(sum(source_tech_generation[source] for source in sources))
            for technology, sources in RES_SOURCE_GROUPS.items()
        }
    if apply_italian_pv and int(target_year) in (2030, 2040) and "IT" in output:
        if any(np.any(output["IT"][technology]) for technology in ("pv", "pv_rooftop")):
            output["IT"].update(read_italian_pv(italian_pv_path(data_root, target_year), years))
    return output


def model_res_generation(
    source_generation: Mapping[str, Mapping[str, np.ndarray]],
    context: NetworkContext,
) -> dict[str, dict[str, np.ndarray]]:
    output = {technology: {} for technology in RES_BUS_CONFIG}
    for source_country, technologies in source_generation.items():
        source = normalize_country_code(source_country)
        if source in context.excluded_source_countries:
            continue
        model_country = map_country_code(source, context.cluster_map)
        if not model_country:
            continue
        for technology, profile in technologies.items():
            output[technology].setdefault(model_country, np.zeros_like(profile, dtype=np.float64))
            output[technology][model_country] += profile
    return output


def prepare_res_context(
    context: NetworkContext,
    project_root: Path,
    output_root: Path,
    *,
    compression: str,
    overwrite: bool,
    res_case_name: str = RES_CASE_NAME,
) -> None:
    base = (
        project_root
        / "renewables"
        / f"target_year_{context.target_year}"
        / context.network_case
        / res_case_name
        / "res_bus_cap_preprocessed"
    )
    lookup_path = base / "res_bus_lookup.csv"
    capacity_path = base / "res_capacity_bus.csv"
    cells_path = base / "res_capacity_cells.nc"
    for path in (lookup_path, capacity_path, cells_path):
        if not path.exists():
            raise FileNotFoundError(path)
    metadata_path = (
        output_root / "metadata" / "res_capacity" / f"target_year={context.target_year}"
        / f"network_case={context.network_case}" / "data.parquet"
    )
    if (not overwrite and metadata_path.is_file()
            and max(path.stat().st_mtime_ns for path in (lookup_path, capacity_path, cells_path))
            > metadata_path.stat().st_mtime_ns):
        raise ValueError("RES capacity inputs changed; use --overwrite to rebuild existing hourly partitions")

    lookup = pd.read_csv(lookup_path).sort_values("bus_index").reset_index(drop=True)
    capacity = pd.read_csv(capacity_path)
    buses_path = context.network_dir / "buses.csv"
    if buses_path.exists():
        network_buses = pd.read_csv(buses_path, sep=detect_delimiter(buses_path), dtype={"bus_id": str})
        dc_ids = set(network_buses.loc[dc_bus_mask(network_buses), "bus_id"])
        dc_on_lookup = sorted(set(lookup["bus_id"].astype(str)) & dc_ids)
        if dc_on_lookup:
            raise ValueError(
                f"{lookup_path} lists DC buses {dc_on_lookup} as RES buses; rerun "
                "renewables/res_capacity_preprocessing.py so that raster cells go to AC buses only."
            )
    context.res_bus_ids = lookup["bus_id"].astype(str).tolist()
    context.res_country_indices = {
        str(country): group.index.to_numpy(int) for country, group in lookup.groupby("country", sort=False)
    }
    n_buses = len(lookup)
    nx: int
    # Use an installed NetCDF backend, as the planning reader does. In
    # frequency-response the supported backend is netCDF4, not h5netcdf.
    with xr.open_dataset(cells_path) as cells:
        nx = int(cells.sizes["x"])
        ny = int(cells.sizes["y"])
        for technology, config in RES_BUS_CONFIG.items():
            row_ix, col_ix, bus_ix, weight_values = res_cell_weight_arrays(
                cells, technology, config["bus_index_var"], config["weight_var"],
            )
            flat_cell = row_ix * nx + col_ix
            matrix = sp.csr_matrix(
                (weight_values, (flat_cell, bus_ix)),
                shape=(ny * nx, n_buses),
                dtype=np.float64,
            )
            bus_weight_sum = np.asarray(matrix.sum(axis=0)).ravel()
            scenario_capacity = np.zeros(n_buses, dtype=np.float64)
            tech_capacity = capacity[capacity["technology"].eq(technology)].copy()
            tech_capacity = tech_capacity.merge(lookup[["bus_id", "bus_index"]], on="bus_id", how="inner")
            tech_capacity["scenario_capacity_mw"] = pd.to_numeric(
                tech_capacity["scenario_capacity_mw"], errors="coerce"
            ).fillna(0.0)
            totals = tech_capacity.groupby("bus_index")["scenario_capacity_mw"].sum()
            scenario_capacity[totals.index.to_numpy(int)] = totals.to_numpy(np.float64)
            context.res_weights[technology] = ResWeights(matrix, bus_weight_sum, scenario_capacity)

    metadata = capacity.rename(columns={"bus_id": "bus_id"}).copy()
    write_parquet_atomic(metadata, metadata_path, compression=compression, overwrite=overwrite)


def scale_res_chunk(
    raw_generation: np.ndarray,
    context: NetworkContext,
    technology: str,
    national_generation: Mapping[str, np.ndarray],
    year_index: int,
    start: int,
    end: int,
) -> np.ndarray:
    result = np.zeros_like(raw_generation, dtype=np.float32)
    weights = context.res_weights[technology]
    for country, bus_indices in context.res_country_indices.items():
        national_profile = national_generation.get(country)
        if national_profile is None:
            continue
        national = national_profile[year_index, start:end].astype(np.float64)
        raw_country = raw_generation[:, bus_indices]
        raw_total = raw_country.sum(axis=1)
        profile_available = bool(np.any(weights.bus_weight_sum[bus_indices] > 0.0))
        positive = raw_total > 0.0
        if positive.any():
            allocation, _, _, _ = allocate_capped_profile_matrix(
                national[positive],
                raw_country[positive],
                weights.scenario_capacity_mw[bus_indices],
            )
            result[np.ix_(positive, bus_indices)] = allocation.astype(np.float32)
        if not profile_available:
            capacity = weights.scenario_capacity_mw[bus_indices]
            total_capacity = float(capacity.sum())
            fallback_rows = (~positive) & (national > 0.0)
            if total_capacity > 0.0 and fallback_rows.any():
                result[np.ix_(fallback_rows, bus_indices)] = (
                    national[fallback_rows, None] * (capacity / total_capacity)[None, :]
                ).astype(np.float32)
    return result


def allocate_capped_profile_matrix(
    target_generation: np.ndarray,
    scores: np.ndarray,
    capacities_mw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Allocate hourly generation by scores while respecting installed capacity."""

    target = np.clip(
        np.nan_to_num(
            np.asarray(target_generation, dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ),
        0.0,
        None,
    )
    score = np.clip(
        np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0),
        0.0,
        None,
    )
    capacity = np.clip(
        np.nan_to_num(
            np.asarray(capacities_mw, dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ),
        0.0,
        None,
    )
    if target.ndim != 1:
        raise ValueError("RES target generation must be one-dimensional")
    if capacity.ndim == 1:
        capacity_matrix = np.broadcast_to(capacity[None, :], score.shape)
    elif capacity.ndim == 2:
        capacity_matrix = capacity
    else:
        raise ValueError("RES capacities must be a one- or two-dimensional array")
    if score.ndim != 2 or score.shape[0] != len(target) or score.shape != capacity_matrix.shape:
        raise ValueError("RES profile allocation received incompatible array shapes")

    allocation = np.zeros_like(score)
    score_sum = score.sum(axis=1)
    scored = (target > 0.0) & (score_sum > 0.0)
    if bool(scored.any()):
        allocation[scored] = score[scored] * (target[scored] / score_sum[scored])[:, None]
    fallback = (target > 0.0) & ~scored
    capacity_sum = capacity_matrix.sum(axis=1)
    usable_fallback = fallback & (capacity_sum > 0.0)
    if bool(usable_fallback.any()):
        allocation[usable_fallback] = (
            capacity_matrix[usable_fallback] * (target[usable_fallback] / capacity_sum[usable_fallback])[:, None]
        )

    repair = (allocation > capacity_matrix + 1e-6).any(axis=1)
    repair |= fallback & (target > capacity_sum + 1e-6)
    for row_index in np.flatnonzero(repair):
        row_capacity = capacity_matrix[row_index]
        row_scores = score[row_index]
        if float(row_scores.sum()) <= 0.0:
            row_scores = row_capacity
        row_allocation = np.zeros_like(row_capacity)
        remaining = float(target[row_index])
        while remaining > 1e-9:
            headroom = row_capacity - row_allocation
            active = (row_scores > 0.0) & (headroom > 1e-9)
            if not bool(active.any()):
                break
            proposal = remaining * row_scores[active] / float(row_scores[active].sum())
            accepted = np.minimum(proposal, headroom[active])
            accepted_total = float(accepted.sum())
            if accepted_total <= 1e-12:
                break
            row_allocation[active] += accepted
            remaining = max(remaining - accepted_total, 0.0)
        allocation[row_index] = row_allocation

    unallocated = np.maximum(target - allocation.sum(axis=1), 0.0)
    unallocated[unallocated <= 1e-6] = 0.0
    return allocation, unallocated, fallback, repair


def resolve_res_cf_path(weather_root: Path, config: Mapping[str, str], weather_year: int) -> Path:
    primary = weather_root / config["weather_subdir"] / f"{config['weather_prefix']}{weather_year}.nc"
    if primary.exists() and primary.stat().st_size > 0:
        return primary
    repaired = primary.with_name(f"{primary.stem}_repaired{primary.suffix}")
    if repaired.exists() and repaired.stat().st_size > 0:
        LOG.warning("using repaired RES CF file %s instead of %s", repaired, primary)
        return repaired
    if primary.exists():
        raise ValueError(f"RES CF file is empty: {primary}")
    raise FileNotFoundError(primary)


def export_res(
    contexts: list[NetworkContext],
    data_root: Path,
    project_root: Path,
    output_root: Path,
    years: list[int],
    technologies: list[str],
    *,
    weather_root: Path | None,
    compression: str,
    overwrite: bool,
    chunk_hours: int,
    res_case_name: str = RES_CASE_NAME,
) -> dict[str, Any]:
    # The correction hash is part of each affected partition's identity. A file
    # from the previous PECD hourly convention must never be silently reused.
    identities = {}
    metadata = {}
    for context in contexts:
        target = context.target_year
        raw_dir = data_root / "raw/res/tyndp2024" / str(target)
        if (target in (2030, 2040) and any(tech in ("pv", "pv_rooftop") for tech in technologies)
                and any(raw_dir.glob("tyndp2024_res_IT*.csv"))):
            identities[target] = italian_pv_identity(italian_pv_path(data_root, target))
        for technology in technologies:
            extra = {}
            if technology in ("pv", "pv_rooftop") and target in identities:
                extra = {b"italian_pv_policy": identities[target]["policy"].encode(),
                         b"italian_pv_sha256": identities[target]["sha256"].encode()}
            metadata[(target, technology)] = {**RES_CALENDAR_METADATA, **extra}
    summary = {"source_calendar": pecd_calendar_provenance(years), "italian_pv_chronology": identities}
    if not overwrite:
        all_partitions_exist = all(
            partition_is_valid(
                hourly_partition_path(
                    output_root,
                    "res",
                    target_year=context.target_year,
                    network_case=context.network_case,
                    technology=technology,
                    weather_year=weather_year,
                ),
                HOURS_PER_YEAR,
                required_metadata=metadata[(context.target_year, technology)],
            )
            for technology in technologies
            for weather_year in years
            for context in contexts
        )
        if all_partitions_exist:
            LOG.info("all requested RES partitions already exist")
            return summary

    for context in contexts:
        prepare_res_context(
            context,
            project_root,
            output_root,
            compression=compression,
            overwrite=overwrite,
            res_case_name=res_case_name,
        )

    # When only the Italian policy changed, reuse the already verified reference
    # bus series from calibration. All other columns remain bit-for-bit equal.
    # Different grids or --overwrite follow the general spatial exporter below.
    if not overwrite:
        for target_year in identities:
            archive_path = italian_pv_path(data_root, target_year)
            manifest = json.loads(archive_path.with_suffix(".json").read_text(encoding="utf-8"))
            with np.load(archive_path, allow_pickle=False) as archive:
                stored_years = archive["weather_years"].astype(int).tolist()
                bus_ids = archive["bus_ids"].astype(str).tolist()
                for context in contexts:
                    if context.target_year != target_year or context.network_case != manifest["reference_network_case"]:
                        continue
                    indices = context.res_country_indices.get("IT", np.array([], dtype=int))
                    expected = [context.res_bus_ids[i] for i in indices]
                    if bus_ids != expected:
                        raise ValueError("Italian PV reference bus order changed; regenerate its chronology")
                    for technology in set(technologies) & {"pv", "pv_rooftop"}:
                        values = archive[technology + "_bus"]
                        national = archive[technology]
                        capacity = context.res_weights[technology].scenario_capacity_mw[indices]
                        for year in years:
                            path = hourly_partition_path(output_root, "res", target_year=target_year,
                                    network_case=context.network_case, technology=technology, weather_year=year)
                            current_metadata = metadata[(target_year, technology)]
                            if partition_is_valid(path, HOURS_PER_YEAR, required_metadata=current_metadata):
                                continue
                            if not partition_is_valid(path, HOURS_PER_YEAR, required_metadata=RES_CALENDAR_METADATA):
                                continue
                            selected = stored_years.index(year)
                            block = values[selected]
                            if (block.shape != (HOURS_PER_YEAR, len(bus_ids)) or not np.isfinite(block).all()
                                    or np.any(block < 0) or np.any(block > capacity[None, :] + 1e-3)):
                                raise ValueError("Invalid calibrated Italian PV reference-bus values")
                            np.testing.assert_allclose(block.sum(axis=1, dtype=float), national[selected], rtol=1e-6, atol=1e-3)
                            frame = read_parquet_partition(path)
                            if not set(bus_ids).issubset(frame.columns):
                                raise ValueError("Hourly RES partition lacks Italian reference buses")
                            frame.loc[:, bus_ids] = block
                            write_parquet_atomic(frame, path, compression=compression, overwrite=True,
                                                 expected_rows=HOURS_PER_YEAR, schema_metadata={
                                **current_metadata, b"pecd_calendar_imputed_hours": b"24" if calendar.isleap(year) else b"0"})
                            LOG.info("updated Italian %s %s/%s from annual calibration", technology, target_year, year)
        if all(partition_is_valid(hourly_partition_path(output_root, "res", target_year=context.target_year,
                    network_case=context.network_case, technology=technology, weather_year=year),
                    HOURS_PER_YEAR, required_metadata=metadata[(context.target_year, technology)])
               for context in contexts for technology in technologies for year in years):
            return summary

    model_generation: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    for target_year in sorted({context.target_year for context in contexts}):
        source_generation = source_res_generation(data_root, target_year, years)
        canonical = next(context for context in contexts if context.target_year == target_year)
        model_generation[target_year] = model_res_generation(source_generation, canonical)

    if weather_root is None:
        weather_root = project_root / RES_WEATHER_SUBDIR
    LOG.info("using RES weather root %s", weather_root)
    # Utility PV, rooftop PV and CSP share the same weather file. Read each CF
    # block once, then retain the separate weights, targets and output files.
    weather_groups: dict[tuple[str, str], list[str]] = {}
    for technology in technologies:
        config = RES_BUS_CONFIG[technology]
        weather_groups.setdefault((config["weather_subdir"], config["weather_prefix"]), []).append(technology)
    for group_technologies in weather_groups.values():
        config = RES_BUS_CONFIG[group_technologies[0]]
        for year_index, weather_year in enumerate(years):
            required_partitions: list[tuple[str, NetworkContext]] = []
            for technology in group_technologies:
                for context in contexts:
                    path = hourly_partition_path(
                        output_root,
                        "res",
                        target_year=context.target_year,
                        network_case=context.network_case,
                        technology=technology,
                        weather_year=weather_year,
                    )
                    if overwrite or not partition_is_valid(
                        path, HOURS_PER_YEAR, required_metadata=metadata[(context.target_year, technology)],
                    ):
                        required_partitions.append((technology, context))
            if not required_partitions:
                LOG.info("all RES partitions already exist for %s %s", ",".join(group_technologies), weather_year)
                continue

            cf_path = resolve_res_cf_path(weather_root, config, weather_year)
            outputs = {
                (technology, context.target_year, context.network_case): np.zeros(
                    (HOURS_PER_YEAR, len(context.res_bus_ids)), dtype=np.float32
                )
                for technology, context in required_partitions
            }
            positions = time_positions_for_weather_year(weather_year)
            with xr.open_dataset(cf_path) as dataset:
                cf = dataset["cf"]
                if tuple(cf.dims) != ("time", "y", "x"):
                    cf = cf.transpose("time", "y", "x")
                for start in range(0, HOURS_PER_YEAR, chunk_hours):
                    end = min(start + chunk_hours, HOURS_PER_YEAR)
                    block = read_res_cf_chunk(cf, positions[start:end])
                    flat = block.reshape(end - start, -1)
                    finite = np.isfinite(flat)
                    clean = np.where(finite, flat, 0.0)
                    for technology, context in required_partitions:
                        res_weights = context.res_weights[technology]
                        numerator = np.asarray(clean @ res_weights.matrix)
                        if bool(finite.all()):
                            raw = numerator
                        else:
                            valid_weights = np.asarray(finite.astype(np.float64) @ res_weights.matrix)
                            raw = (
                                np.divide(
                                    numerator,
                                    valid_weights,
                                    out=np.zeros_like(numerator),
                                    where=valid_weights > 0.0,
                                )
                                * res_weights.bus_weight_sum[None, :]
                            )
                        scaled = scale_res_chunk(
                            raw,
                            context,
                            technology,
                            model_generation[context.target_year][technology],
                            year_index,
                            start,
                            end,
                        )
                        outputs[(technology, context.target_year, context.network_case)][start:end] = scaled
                    LOG.info("processed %s %s hours %s:%s", ",".join(group_technologies), weather_year, start, end)

            for technology, context in required_partitions:
                path = hourly_partition_path(
                    output_root,
                    "res",
                    target_year=context.target_year,
                    network_case=context.network_case,
                    technology=technology,
                    weather_year=weather_year,
                )
                write_parquet_atomic(
                    matrix_frame(
                        weather_year,
                        context.res_bus_ids,
                        outputs[(technology, context.target_year, context.network_case)],
                    ),
                    path,
                    compression=compression,
                    overwrite=True,
                    expected_rows=HOURS_PER_YEAR,
                    schema_metadata={
                        **metadata[(context.target_year, technology)],
                        b"pecd_calendar_imputed_hours": b"24" if calendar.isleap(weather_year) else b"0",
                    },
                )
    return summary


def unique_technology_partitions(technologies: Iterable[str]) -> dict[str, str]:
    output: dict[str, str] = {}
    used: dict[str, str] = {}
    for technology in sorted(set(str(value) for value in technologies)):
        slug = technology_partition(technology)
        if slug in used and used[slug] != technology:
            digest = hashlib.sha1(technology.encode("utf-8")).hexdigest()[:8]
            slug = f"{slug}_{digest}"
        used[slug] = technology
        output[technology] = slug
    return output


def export_other_kind(
    context: NetworkContext,
    kind: str,
    data_root: Path,
    project_root: Path,
    output_root: Path,
    *,
    compression: str,
    overwrite: bool,
) -> dict[str, str]:
    load_shares_path = next(
        (project_root / "load" / f"target_year_{context.target_year}" / context.network_case).glob(
            "disaggregated_load_country_bus_shares*.csv"
        )
    )
    load_shares = load_load_shares(load_shares_path)
    country_map = source_country_mapping_from_load_shares(load_shares_path)
    powerplants_root = project_root / "powerplants" / f"target_year_{context.target_year}" / context.network_case
    settings: dict[str, Any] = {
        "target_year": context.target_year,
        "scenario": SCENARIO,
        "countries": None,
        "write_weekly_availability": False,
        "other_res_capacity_country_bus_csv": powerplants_root / "other_res" / "other_res_capacity_country_bus.csv",
        "other_res_capacity_country_bus_tech_csv": powerplants_root
        / "other_res"
        / "other_res_capacity_country_bus_tech.csv",
        "other_nonres_capacity_country_bus_csv": powerplants_root
        / "other_nonres"
        / "other_nonres_capacity_country_bus.csv",
    }
    raw_path = data_root / "raw" / "others" / "tyndp2024" / f"{kind}_availability_{context.target_year}_tyndp2024.csv"
    profile = load_and_aggregate_profile(
        raw_path,
        settings=settings,
        load_shares=load_shares,
        country_map=country_map,
    )
    capacity = load_other_capacity_basis(settings, kind)
    if profile.empty or capacity.empty:
        raise ValueError(f"No {kind} profile/capacity rows for {context.target_year} {context.network_case}")
    partitions = unique_technology_partitions(profile["technology"].tolist())

    metadata_path = (
        output_root
        / "metadata"
        / "other_capacity"
        / f"kind={kind}"
        / f"target_year={context.target_year}"
        / f"network_case={context.network_case}"
        / "data.parquet"
    )
    write_parquet_atomic(capacity, metadata_path, compression=compression, overwrite=overwrite)

    for technology, slug in partitions.items():
        tech_profile = profile[profile["technology"].astype(str).eq(technology)].copy()
        tech_capacity = capacity[
            capacity["technology"].astype(str).str.casefold().eq(str(technology).casefold())
        ].copy()
        if tech_capacity.empty:
            LOG.warning("no disaggregated capacity for %s technology=%s", kind, technology)
            continue
        bus_ids = sorted(tech_capacity["bus_id"].astype(str).unique())
        weighted_values = np.zeros((HOURS_PER_YEAR, len(bus_ids)), dtype=np.float64)
        bus_capacity_total = np.zeros(len(bus_ids), dtype=np.float64)
        bus_index = {bus: index for index, bus in enumerate(bus_ids)}
        for country, country_capacity in tech_capacity.groupby("country"):
            country_profile = tech_profile[tech_profile["country"].eq(country)]
            if country_profile.empty:
                continue
            timesteps = pd.to_numeric(country_profile["timestep"], errors="raise").astype(int).to_numpy() - 1
            factors = (
                pd.to_numeric(country_profile["availability_factor"], errors="coerce").fillna(0.0).to_numpy(np.float32)
            )
            for row in country_capacity.itertuples(index=False):
                index = bus_index[str(row.bus_id)]
                capacity_mw = float(row.bus_capacity_mw)
                weighted_values[timesteps, index] += factors * capacity_mw
                bus_capacity_total[index] += capacity_mw
        values = np.divide(
            weighted_values,
            bus_capacity_total[None, :],
            out=np.zeros_like(weighted_values),
            where=bus_capacity_total[None, :] > 0.0,
        ).astype(np.float32)
        path = (
            output_root
            / "hourly"
            / f"{kind}_availability"
            / f"target_year={context.target_year}"
            / f"network_case={context.network_case}"
            / f"technology={slug}"
            / "data.parquet"
        )
        write_parquet_atomic(
            matrix_frame(context.target_year, bus_ids, values),
            path,
            compression=compression,
            overwrite=overwrite,
            expected_rows=HOURS_PER_YEAR,
        )
    return partitions


def export_hydro(
    contexts: list[NetworkContext],
    project_root: Path,
    output_root: Path,
    *,
    compression: str,
    overwrite: bool,
) -> None:
    files = {
        "inflows": "disaggregated_hydro_bus_inflows_weekly.csv",
        "constraints": "disaggregated_hydro_bus_constraints_weekly.csv",
    }
    for context in contexts:
        source_root = project_root / "hydro" / f"target_year_{context.target_year}" / context.network_case
        output_dir = (
            output_root
            / "weekly"
            / "hydro"
            / f"target_year={context.target_year}"
            / f"network_case={context.network_case}"
        )
        for kind, filename in files.items():
            source = source_root / filename
            if not source.exists():
                LOG.warning("missing hydro input %s", source)
                continue
            frame = pd.read_csv(source, sep=detect_delimiter(source), low_memory=False)
            write_parquet_atomic(
                frame,
                output_dir / f"{kind}.parquet",
                compression=compression,
                overwrite=overwrite,
            )


def scan_dataset(path: Path) -> dict[str, Any]:
    files = sorted(file for file in path.rglob("*.parquet") if not file.name.startswith("tmp")) if path.exists() else []
    relative_root = path
    for root in path.parents:
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            continue
        index = json.loads(manifest_path.read_text(encoding="utf-8-sig")).get("compact_partitions", {})
        prefix = path.relative_to(root).as_posix().rstrip("/") + "/"
        if index:
            # Raw regenerated partitions take precedence until compaction commits.
            files = sorted(set(files) | {parquet_source(root / name)[0] for name in index if name.startswith(prefix)})
            relative_root = root
            break
    rows = 0
    bytes_total = 0
    tree_hash = hashlib.sha256()
    for file in files:
        rows += int(pq.ParquetFile(file).metadata.num_rows)
        bytes_total += file.stat().st_size
        file_hash = hashlib.sha256()
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                file_hash.update(chunk)
        tree_hash.update(str(file.relative_to(relative_root)).replace("\\", "/").encode("utf-8"))
        tree_hash.update(file_hash.digest())
    return {
        "root": str(path),
        "partitions": len(files),
        "rows": rows,
        "bytes": bytes_total,
        "sha256_tree": tree_hash.hexdigest(),
    }


def write_manifest(
    output_root: Path,
    project_root: Path,
    data_root: Path,
    target_years: list[int],
    weather_years: list[int],
    contexts: list[NetworkContext],
    res_technology_maps: Mapping[str, Mapping[str, str]],
    technology_maps: Mapping[str, Mapping[str, Mapping[str, str]]],
    load_imputations: list[dict[str, Any]],
    load_negative_corrections: list[dict[str, Any]],
    h2_negative_corrections: list[dict[str, Any]],
    res_summary: Mapping[str, Any],
    dsr_summary: Mapping[str, Any],
    validation: Mapping[str, Any],
    *,
    res_case_name: str = RES_CASE_NAME,
) -> None:
    datasets = {}
    for relative in (
        Path("hourly/load"),
        Path("hourly/res"),
        Path("hourly/h2_country"),
        Path("hourly/dsr_band_availability"),
        Path("hourly/other_res_availability"),
        Path("hourly/other_nonres_availability"),
        Path("weekly/hydro"),
        Path("metadata"),
    ):
        datasets[str(relative).replace("\\", "/")] = scan_dataset(output_root / relative)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": "TYNDP2024",
        "scenario": SCENARIO,
        "project_root": str(project_root),
        "data_root": str(data_root),
        "output_root": str(output_root),
        "target_years": target_years,
        "weather_years": weather_years,
        "network_cases": sorted({context.network_case for context in contexts}),
        "input_domains": {
            "load": "load",
            "res": f"renewables/target_year_<year>/<network>/{res_case_name}",
            "dsr": "dsr",
            "hydro": "hydro",
            "powerplants": "powerplants",
        },
        "res": res_summary,
        "calendar": "8760-hour non-leap profile; leap-year partitions omit 29 February",
        "res_calendar_metadata_scope": (
            "res.source_calendar describes the last requested RES export scope; each RES Parquet partition "
            "independently records pecd_calendar_version, pecd_calendar_policy and pecd_calendar_imputed_hours. "
            "Unversioned or older-calendar partitions are regenerated before reuse."
        ),
        "load_missing_year_policy": (
            "A completely missing load weather year is imputed as the hour-of-year mean "
            "of all complete weather years in the same source profile; partial years fail."
        ),
        "load_imputations": load_imputations,
        "load_negative_policy": (
            "Negative load is invalid for the demand-only OPF representation and is repaired "
            "after aggregating source zones to their country, before rounding and bus allocation. "
            "An isolated negative hour bracketed by positive hours is linearly interpolated; each "
            "hour in a longer negative run is replaced by the positive-value mean of the same "
            "calendar hour across the other weather years."
        ),
        "load_negative_corrections": load_negative_corrections,
        "h2_negative_policy": (
            "For each source country and weather year, negative H2 demand whose absolute "
            "value is at most twice the positive-value P99 is mirrored to positive. Larger "
            "negative outliers, or negatives in a profile without positive reference values, "
            "are replaced with zero before model-country aggregation."
        ),
        "h2_negative_corrections": h2_negative_corrections,
        "formats": {
            "bus_hourly": "wide matrix: timestamp, timestep, one column per bus",
            "h2_country": "long: timestamp, timestep, country, H2 and electrical demand",
            "dsr_band_hourly": ("wide matrix: timestamp, timestep, one availability-factor column per source_band_uid"),
            "dsr_units": (
                "static positive-capacity bus-price-band units per network case joined to hourly factors "
                "by source_band_uid"
            ),
            "hydro": "weekly long tables copied losslessly from existing CSV outputs",
        },
        "units": {
            "load": "MW",
            "res": "MW generation",
            "other_availability": "per-unit availability factor",
            "dsr_band_availability": "per-unit availability factor",
            "dsr_installed_capacity": "MW in metadata/dsr_units",
            "dsr_price": "EUR/MWh in metadata/dsr_units and metadata/dsr_price_bands",
            "h2_demand_mw": "TYNDP H2 demand per hour",
            "electrolyser_load_mw": "MW electrical input calculated as H2 demand / efficiency",
        },
        "res_technology_partitions": res_technology_maps,
        "other_technology_partitions": technology_maps,
        "dsr": dsr_summary,
        "datasets": datasets,
        "validation": validation,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    previous_path = output_root / "manifest.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8-sig")) if previous_path.is_file() else {}
    if previous.get("storage_format") == "compact_parquet_v1":
        manifest["storage_format"] = previous["storage_format"]
        manifest["compact_partitions"] = previous["compact_partitions"]
    temporary = output_root / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(output_root / "manifest.json")
    if manifest.get("storage_format") == "compact_parquet_v1":
        compact_timeseries_store(output_root, remove_sources=True)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper()),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    # Keep mapped drive paths intact on Windows. Resolving Y: to its UNC target
    # can trigger network-share path issues and push deeply partitioned output
    # paths beyond the classic 260-char limit.
    project_root = args.project_root.absolute()
    data_root = args.data_root.absolute()
    output_root = (args.output_root or project_root / "timeseries").absolute()
    previous_manifest_path = output_root / "manifest.json"
    previous_manifest = (
        json.loads(previous_manifest_path.read_text(encoding="utf-8")) if previous_manifest_path.is_file() else {}
    )
    res_case_name = str(args.res_case_name).strip()
    if not res_case_name or res_case_name in {".", ".."} or any(c in res_case_name for c in "/\\:"):
        raise ValueError("--res-case-name must name one producer subdirectory")
    previous_res_source = previous_manifest.get("input_domains", {}).get("res")
    expected_res_source = f"renewables/target_year_<year>/<network>/{res_case_name}"
    if "res" in args.datasets and previous_res_source not in (None, expected_res_source):
        raise ValueError("RES producer subdirectory changed; use a separate output root to preserve existing partitions")
    target_years = sorted(set(int(value) for value in args.target_years))
    weather_years = sorted(set(int(value) for value in args.weather_years))
    network_cases = list(dict.fromkeys(str(value).strip() for value in args.network_cases if str(value).strip()))
    if not set(target_years).issubset(DEFAULT_TARGET_YEARS):
        raise ValueError(f"target years must be a subset of {DEFAULT_TARGET_YEARS}")
    if not set(weather_years).issubset(DEFAULT_WEATHER_YEARS):
        raise ValueError(f"weather years must be a subset of {DEFAULT_WEATHER_YEARS}")
    if args.res_chunk_hours <= 0:
        raise ValueError("--res-chunk-hours must be positive")
    if not network_cases:
        raise ValueError("--network-cases must contain at least one non-empty value")
    validation_case = network_cases[0] if args.validation_case is None else str(args.validation_case).strip()
    if validation_case not in network_cases:
        raise ValueError("--validation-case must be one of the requested --network-cases")
    res_technologies = list(dict.fromkeys(args.res_technologies))

    contexts = [
        build_context(project_root, target_year, network_case, nuts3_shapes=args.nuts3_shapes)
        for target_year in target_years
        for network_case in network_cases
    ]
    canonical_contexts = {}
    for target_year in target_years:
        candidates = [context for context in contexts if context.target_year == target_year]
        canonical_contexts[target_year] = next(
            (context for context in candidates if context.network_case == validation_case),
            candidates[0],
        )
    res_technology_maps: dict[str, Any] = dict(previous_manifest.get("res_technology_partitions", {}))
    technology_maps: dict[str, Any] = dict(previous_manifest.get("other_technology_partitions", {}))
    load_imputations: list[dict[str, Any]] = list(previous_manifest.get("load_imputations", []))
    load_negative_corrections: list[dict[str, Any]] = list(previous_manifest.get("load_negative_corrections", []))
    h2_negative_corrections: list[dict[str, Any]] = list(previous_manifest.get("h2_negative_corrections", []))
    res_summary: dict[str, Any] = dict(previous_manifest.get("res", {}))
    dsr_summary: dict[str, Any] = dict(previous_manifest.get("dsr", {}))
    validation: dict[str, Any] = dict(
        previous_manifest.get("validation", {"status": "not_run" if args.skip_validation else "pending"})
    )

    if "load" in args.datasets:
        load_imputations, load_negative_corrections = export_load(
            contexts,
            data_root,
            output_root,
            weather_years,
            compression=args.compression,
            overwrite=args.overwrite,
        )
    if "h2" in args.datasets:
        h2_negative_corrections = export_h2(
            canonical_contexts,
            data_root,
            output_root,
            weather_years,
            compression=args.compression,
            overwrite=args.overwrite,
        )
    if "dsr" in args.datasets:
        dsr_summary = export_dsr(
            contexts,
            data_root,
            project_root,
            output_root,
            compression=args.compression,
            overwrite=args.overwrite,
        )
    if "res" in args.datasets:
        refreshed_res_summary = export_res(
            contexts,
            data_root,
            project_root,
            output_root,
            weather_years,
            res_technologies,
            compression=args.compression,
            overwrite=args.overwrite,
            chunk_hours=args.res_chunk_hours,
            weather_root=args.res_weather_root,
            res_case_name=res_case_name,
        )
        if refreshed_res_summary:
            res_summary.update(refreshed_res_summary)
        for context in contexts:
            res_technology_maps.setdefault(f"{context.target_year}/{context.network_case}", {}).update(
                {technology: technology_partition(technology) for technology in res_technologies}
            )
    for kind in ("other_res", "other_nonres"):
        if kind not in args.datasets:
            continue
        maps = {}
        for context in contexts:
            partition_map = export_other_kind(
                context,
                kind,
                data_root,
                project_root,
                output_root,
                compression=args.compression,
                overwrite=args.overwrite,
            )
            maps[f"{context.target_year}/{context.network_case}"] = partition_map
        technology_maps.setdefault(kind, {}).update(maps)
    if "hydro" in args.datasets:
        export_hydro(
            contexts,
            project_root,
            output_root,
            compression=args.compression,
            overwrite=args.overwrite,
        )

    if not args.skip_validation:
        current_validation = validate_outputs(
            project_root,
            output_root,
            canonical_contexts,
            weather_years,
            datasets=set(args.datasets),
            load_imputations=load_imputations,
            res_case_name=res_case_name,
        )
        previous_checks = dict(validation.get("checks", {}))
        refreshed_prefixes = {
            dataset
            for dataset in args.datasets
            if dataset in {"load", "res", "dsr", "other_res", "other_nonres", "hydro"}
        }
        retained_checks = {
            name: result for name, result in previous_checks.items() if name.split("/", 1)[0] not in refreshed_prefixes
        }
        retained_checks.update(current_validation.get("checks", {}))
        failed_checks = [name for name, result in retained_checks.items() if not bool(result.get("passed"))]
        validation = {
            "status": "passed" if not failed_checks else "failed",
            "failed_checks": failed_checks,
            "checks": retained_checks,
        }
    if not args.skip_manifest:
        write_manifest(
            output_root,
            project_root,
            data_root,
            target_years,
            weather_years,
            contexts,
            res_technology_maps,
            technology_maps,
            load_imputations,
            load_negative_corrections,
            h2_negative_corrections,
            res_summary,
            dsr_summary,
            validation,
            res_case_name=res_case_name,
        )
    # Keep the diagnostic manifest, but do not let a pipeline treat rejected
    # partitions as a successful export and start their downstream consumers.
    if not args.skip_validation and validation.get("status") != "passed":
        raise RuntimeError(f"Time-series validation failed: {validation.get('failed_checks', [])}")
    LOG.info("finished time-series export below %s", output_root)


def validate_outputs(
    project_root: Path,
    output_root: Path,
    contexts: Mapping[int, NetworkContext],
    weather_years: list[int],
    *,
    datasets: set[str],
    load_imputations: list[dict[str, Any]],
    res_case_name: str = RES_CASE_NAME,
) -> dict[str, Any]:
    # Detailed source and peak checks are added below. Keeping validation in a
    # separate function also makes partial export runs usable.
    checks: dict[str, Any] = {}
    for target_year, context in contexts.items():
        if "load" in datasets:
            excluded_weather_years = {
                int(record["weather_year"])
                for record in load_imputations
                if int(record["target_year"]) == int(target_year)
            }
            checks[f"load/{target_year}"] = validate_load_peaks(
                project_root,
                output_root,
                context,
                weather_years,
                excluded_weather_years=excluded_weather_years,
            )
        if "res" in datasets:
            checks[f"res/{target_year}"] = validate_res_peaks(
                project_root, output_root, context, weather_years, res_case_name=res_case_name)
        if "dsr" in datasets:
            checks[f"dsr/{target_year}"] = validate_dsr_weekly(project_root, output_root, context)
        for kind in ("other_res", "other_nonres"):
            if kind in datasets:
                checks[f"{kind}/{target_year}"] = validate_other_peaks(
                    project_root,
                    output_root,
                    context,
                    kind,
                    weather_years,
                )
        if "hydro" in datasets:
            checks[f"hydro/{target_year}"] = validate_hydro_outputs(project_root, output_root, context, weather_years)
    failed = [name for name, result in checks.items() if not bool(result.get("passed"))]
    return {"status": "passed" if not failed else "failed", "failed_checks": failed, "checks": checks}


def validate_hydro_outputs(
    project_root: Path,
    output_root: Path,
    context: NetworkContext,
    weather_years: list[int],
) -> dict[str, Any]:
    source_root = project_root / "hydro" / f"target_year_{context.target_year}" / context.network_case
    output_root_case = (
        output_root / "weekly" / "hydro" / f"target_year={context.target_year}" / f"network_case={context.network_case}"
    )
    files = {
        "inflows": "disaggregated_hydro_bus_inflows_weekly.csv",
        "constraints": "disaggregated_hydro_bus_constraints_weekly.csv",
    }
    required_columns = {
        "inflows": {"bus", "ref_year", "weather_year", "week", "allocated_inflow_mwh_week"},
        "constraints": {"bus", "ref_year", "week", "installed_turb_mw", "installed_storage_mwh"},
    }
    rows: dict[str, int] = {}
    mismatches: list[str] = []
    negative_numeric_values = 0
    non_finite_numeric_values = 0
    invalid_reference_year_rows = 0
    invalid_weather_years: list[int] = []
    invalid_weeks: list[int] = []
    unknown_buses: list[str] = []
    for kind, filename in files.items():
        source = source_root / filename
        exported = output_root_case / f"{kind}.parquet"
        if not source.exists() or not exported.exists():
            mismatches.append(kind)
            continue
        source_frame = pd.read_csv(source, sep=detect_delimiter(source), low_memory=False)
        exported_frame = read_parquet_partition(exported)
        rows[kind] = int(len(exported_frame))
        missing_columns = sorted(required_columns[kind] - set(exported_frame.columns))
        if missing_columns:
            mismatches.append(f"{kind}_missing_columns:{','.join(missing_columns)}")
        try:
            pd.testing.assert_frame_equal(
                source_frame,
                exported_frame,
                check_dtype=False,
                check_exact=False,
                rtol=1e-10,
                atol=1e-8,
            )
        except AssertionError:
            mismatches.append(kind)
        numeric = exported_frame.select_dtypes(include=[np.number]).to_numpy(np.float64)
        non_finite_numeric_values += int((~np.isfinite(numeric)).sum())
        value_columns = [
            column
            for column in exported_frame.columns
            if any(token in column.casefold() for token in ("capacity", "inflow", "storage"))
        ]
        if value_columns:
            values = exported_frame[value_columns].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
            negative_numeric_values += int((values < -1e-9).sum())
        if "ref_year" in exported_frame:
            ref_year = pd.to_numeric(exported_frame["ref_year"], errors="coerce")
            invalid_reference_year_rows += int(ref_year.ne(context.target_year).sum())
        if "week" in exported_frame:
            weeks = set(pd.to_numeric(exported_frame["week"], errors="coerce").dropna().astype(int))
            invalid_weeks.extend(sorted(weeks - set(range(1, 53))))
            if weeks != set(range(1, 53)):
                mismatches.append(f"{kind}_weeks")
        if kind == "inflows" and "weather_year" in exported_frame:
            observed_weather_years = set(
                pd.to_numeric(exported_frame["weather_year"], errors="coerce").dropna().astype(int)
            )
            expected_weather_years = set(weather_years)
            invalid_weather_years.extend(sorted(observed_weather_years ^ expected_weather_years))
            if observed_weather_years != expected_weather_years:
                mismatches.append("inflows_weather_years")
        if "bus" in exported_frame:
            unknown_buses.extend(sorted(set(exported_frame["bus"].astype(str)) - set(context.bus_ids)))

    upstream_manifest_path = source_root / "hydro_disaggregation_manifest.json"
    upstream_manifest_errors: list[str] = []
    upstream_manifest: dict[str, Any] = {}
    if not upstream_manifest_path.exists():
        upstream_manifest_errors.append("missing_manifest")
    else:
        try:
            upstream_manifest = json.loads(upstream_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            upstream_manifest_errors.append(f"invalid_manifest:{exc}")
    if upstream_manifest:
        if upstream_manifest.get("target_year") != context.target_year:
            upstream_manifest_errors.append(
                f"target_year={upstream_manifest.get('target_year')!r}, expected {context.target_year!r}"
            )
        inflow_validation = upstream_manifest.get("inflow_budget_validation", {})
        if not bool(inflow_validation.get("passed")):
            upstream_manifest_errors.append("inflow_budget_validation did not pass")
        if int(inflow_validation.get("mismatched_groups", -1)) != 0:
            upstream_manifest_errors.append("inflow_budget_validation has mismatched groups")
        output_dir = Path(str(upstream_manifest.get("output_dir", "")))
        expected_tail = (f"target_year_{context.target_year}", context.network_case)
        if tuple(output_dir.parts[-2:]) != expected_tail:
            upstream_manifest_errors.append("output_dir does not match target year/network case")
    return {
        "passed": (
            not mismatches
            and negative_numeric_values == 0
            and non_finite_numeric_values == 0
            and invalid_reference_year_rows == 0
            and not invalid_weather_years
            and not invalid_weeks
            and not unknown_buses
            and not upstream_manifest_errors
        ),
        "rows": rows,
        "source_export_mismatches": mismatches,
        "negative_capacity_inflow_storage_values": negative_numeric_values,
        "non_finite_numeric_values": non_finite_numeric_values,
        "invalid_reference_year_rows": invalid_reference_year_rows,
        "invalid_weather_years": sorted(set(invalid_weather_years)),
        "invalid_weeks": sorted(set(invalid_weeks)),
        "unknown_buses": sorted(set(unknown_buses)),
        "upstream_manifest": str(upstream_manifest_path),
        "upstream_manifest_errors": upstream_manifest_errors,
        "unallocated_turb_mw": upstream_manifest.get("unallocated_turb_mw"),
        "unallocated_storage_mwh": upstream_manifest.get("unallocated_storage_mwh"),
    }


def validate_load_peaks(
    project_root: Path,
    output_root: Path,
    context: NetworkContext,
    weather_years: list[int],
    *,
    excluded_weather_years: set[int],
) -> dict[str, Any]:
    source_dir = project_root / "load" / f"target_year_{context.target_year}" / context.network_case
    source = next(source_dir.glob("disaggregated_load_country_bus_load*.csv"))
    old = pd.read_csv(source, usecols=["bus", "timestamp", "weather_year", "allocated_load_mw"])
    compared_weather_years = sorted(set(weather_years) - set(excluded_weather_years))
    old = old[pd.to_numeric(old["weather_year"], errors="coerce").isin(compared_weather_years)].copy()
    old = old.groupby(["bus", "timestamp", "weather_year"], as_index=False)["allocated_load_mw"].sum()
    errors = []
    compared = 0
    excluded_negative_legacy_rows = 0
    negative_output_values = 0
    matrices: dict[int, pd.DataFrame] = {}
    for weather_year in weather_years:
        path = hourly_partition_path(
            output_root,
            "load",
            target_year=context.target_year,
            network_case=context.network_case,
            weather_year=int(weather_year),
        )
        matrix = read_parquet_partition(path)
        numeric = matrix.drop(columns=["timestamp", "timestep"]).to_numpy()
        negative_output_values += int((numeric < 0).sum())
        matrix["timestamp"] = pd.to_datetime(matrix["timestamp"], utc=True)
        matrices[int(weather_year)] = matrix
    for weather_year, group in old.groupby("weather_year"):
        matrix = matrices[int(weather_year)]
        group = group.copy()
        group["timestamp"] = pd.to_datetime(group["timestamp"], utc=True)
        wanted = matrix[matrix["timestamp"].isin(group["timestamp"].unique())].set_index("timestamp")
        observed = np.asarray([wanted.at[row.timestamp, row.bus] for row in group.itertuples()], dtype=float)
        expected = pd.to_numeric(group["allocated_load_mw"], errors="coerce").to_numpy(float)
        unchanged = expected >= 0.0
        errors.append(np.abs(observed[unchanged] - expected[unchanged]))
        compared += int(unchanged.sum())
        excluded_negative_legacy_rows += int((~unchanged).sum())
    merged = np.concatenate(errors) if errors else np.array([], dtype=float)
    max_error = float(merged.max()) if len(merged) else 0.0
    tolerance_mw = 1.0
    return {
        "passed": bool(max_error <= tolerance_mw and negative_output_values == 0),
        "rows": compared,
        "max_abs_error_mw": max_error,
        "tolerance_mw": tolerance_mw,
        "negative_output_values": negative_output_values,
        "excluded_negative_legacy_rows": excluded_negative_legacy_rows,
        "legacy_reference_excluded_weather_years": sorted(excluded_weather_years),
    }


def validate_dsr_weekly(project_root: Path, output_root: Path, context: NetworkContext) -> dict[str, Any]:
    target_year = context.target_year
    network_case = context.network_case
    units_path = (
        output_root
        / "metadata"
        / "dsr_units"
        / f"target_year={target_year}"
        / f"network_case={network_case}"
        / "data.parquet"
    )
    availability_path = hourly_partition_path(
        output_root,
        "dsr_band_availability",
        target_year=target_year,
    )
    units = read_parquet_partition(units_path)
    availability = read_parquet_partition(availability_path)
    source_bands = sorted(units["source_band_uid"].astype(str).unique().tolist())
    if list(availability.columns) != ["timestamp", "timestep", *source_bands]:
        raise ValueError(f"Unexpected DSR availability columns in {availability_path}")
    if len(availability) != HOURS_PER_YEAR:
        raise ValueError(f"Expected {HOURS_PER_YEAR} DSR timesteps in {availability_path}")

    factors = availability[source_bands].to_numpy(np.float64)
    if bool((~np.isfinite(factors)).any()) or bool((factors < 0.0).any()):
        raise ValueError(f"Invalid DSR availability factors in {availability_path}")
    week_ids = np.minimum(np.arange(HOURS_PER_YEAR, dtype=np.int16) // 168, 52)
    weekly_factors = np.stack(
        [factors[week_ids == week].mean(axis=0) for week in range(53)],
        axis=0,
    )
    band_index = {band: index for index, band in enumerate(source_bands)}
    unit_band_indices = units["source_band_uid"].astype(str).map(band_index).to_numpy(np.int64)
    installed = pd.to_numeric(units["installed_capacity_mw"], errors="raise").to_numpy(np.float64)
    reconstructed_parts: list[pd.DataFrame] = []
    for week in range(53):
        part = units[["country", "bus_id"]].copy()
        part["installed_capacity_mw"] = installed
        part["available_capacity_mw"] = installed * weekly_factors[week, unit_band_indices]
        grouped = part.groupby(["country", "bus_id"], as_index=False).agg(
            installed_capacity_mw=("installed_capacity_mw", "sum"),
            available_capacity_mw=("available_capacity_mw", "sum"),
        )
        grouped["availability_factor"] = np.divide(
            grouped["available_capacity_mw"],
            grouped["installed_capacity_mw"],
            out=np.zeros(len(grouped), dtype=np.float64),
            where=grouped["installed_capacity_mw"].to_numpy(np.float64) > 0.0,
        )
        grouped["week"] = week
        reconstructed_parts.append(grouped)
    reconstructed = pd.concat(reconstructed_parts, ignore_index=True)

    legacy_path = (
        project_root / "dsr" / f"target_year_{target_year}" / network_case / "dsr_availability_country_bus_weekly.csv"
    )
    legacy = pd.read_csv(
        legacy_path,
        sep=detect_delimiter(legacy_path),
        usecols=[
            "country",
            "bus_id",
            "week",
            "installed_capacity_mw",
            "availability_factor",
            "available_capacity_mw",
        ],
        low_memory=False,
    )
    for column in ["week", "installed_capacity_mw", "availability_factor", "available_capacity_mw"]:
        legacy[column] = pd.to_numeric(legacy[column], errors="raise")
    merged = legacy.merge(
        reconstructed,
        on=["country", "bus_id", "week"],
        how="outer",
        suffixes=("_legacy", "_parquet"),
        indicator=True,
    )
    unmatched = int(merged["_merge"].ne("both").sum())
    compared = merged[merged["_merge"].eq("both")]
    installed_error = np.abs(
        compared["installed_capacity_mw_parquet"].to_numpy(np.float64)
        - compared["installed_capacity_mw_legacy"].to_numpy(np.float64)
    )
    factor_error = np.abs(
        compared["availability_factor_parquet"].to_numpy(np.float64)
        - compared["availability_factor_legacy"].to_numpy(np.float64)
    )
    available_error = np.abs(
        compared["available_capacity_mw_parquet"].to_numpy(np.float64)
        - compared["available_capacity_mw_legacy"].to_numpy(np.float64)
    )
    max_installed_error = float(installed_error.max()) if len(installed_error) else 0.0
    max_factor_error = float(factor_error.max()) if len(factor_error) else 0.0
    max_available_error = float(available_error.max()) if len(available_error) else 0.0
    capacity_tolerance_mw = 1e-6
    factor_tolerance = 1e-12
    passed = (
        unmatched == 0
        and max_installed_error <= capacity_tolerance_mw
        and max_available_error <= capacity_tolerance_mw
        and max_factor_error <= factor_tolerance
    )
    return {
        "passed": bool(passed),
        "rows": int(len(compared)),
        "unmatched_rows": unmatched,
        "positive_units": int(len(units)),
        "positive_source_bands": int(len(source_bands)),
        "max_abs_installed_capacity_error_mw": max_installed_error,
        "max_abs_available_capacity_error_mw": max_available_error,
        "max_abs_availability_factor_error": max_factor_error,
        "capacity_tolerance_mw": capacity_tolerance_mw,
        "factor_tolerance": factor_tolerance,
    }


def validate_res_peaks(
    project_root: Path,
    output_root: Path,
    context: NetworkContext,
    weather_years: list[int],
    *,
    res_case_name: str = RES_CASE_NAME,
) -> dict[str, Any]:
    source = (
        project_root
        / "renewables"
        / f"target_year_{context.target_year}"
        / context.network_case
        / res_case_name
        / "disaggregated"
        / "disaggregated_res_country_bus.csv"
    )
    old = pd.read_csv(
        source,
        usecols=["technology", "bus", "timestamp", "weather_year", "scaled_bus_generation_mw"],
    )
    old = old[pd.to_numeric(old["weather_year"], errors="coerce").isin(weather_years)].copy()
    old = old.groupby(["technology", "bus", "timestamp", "weather_year"], as_index=False)[
        "scaled_bus_generation_mw"
    ].sum()
    max_error = 0.0
    compared = 0
    for (technology, weather_year), group in old.groupby(["technology", "weather_year"]):
        path = hourly_partition_path(
            output_root,
            "res",
            target_year=context.target_year,
            network_case=context.network_case,
            technology=str(technology),
            weather_year=int(weather_year),
        )
        matrix = read_parquet_partition(path)
        matrix["timestamp"] = pd.to_datetime(matrix["timestamp"], utc=True)
        group = group.copy()
        group["timestamp"] = pd.to_datetime(group["timestamp"], utc=True)
        wanted = matrix[matrix["timestamp"].isin(group["timestamp"].unique())].set_index("timestamp")
        observed = np.asarray([wanted.at[row.timestamp, row.bus] for row in group.itertuples()], dtype=float)
        expected = pd.to_numeric(group["scaled_bus_generation_mw"], errors="coerce").to_numpy(float)
        if len(expected):
            max_error = max(max_error, float(np.nanmax(np.abs(observed - expected))))
        compared += len(group)
    return {"passed": bool(max_error <= 0.05), "rows": compared, "max_abs_error_mw": max_error, "tolerance_mw": 0.05}


def validate_other_peaks(
    project_root: Path,
    output_root: Path,
    context: NetworkContext,
    kind: str,
    weather_years: list[int],
) -> dict[str, Any]:
    source = (
        project_root
        / "powerplants"
        / f"target_year_{context.target_year}"
        / context.network_case
        / kind
        / f"{kind}_availability_country_bus_weekly.csv"
    )
    old = pd.read_csv(source, sep=";", low_memory=False)
    required = {"bus_id", "technology", "available_capacity_mw", "bus_capacity_mw"}
    missing = required - set(old.columns)
    if missing:
        raise ValueError(f"{source} is missing columns {sorted(missing)}")
    is_specific_timestamp = {"weather_year", "peak_timestep"}.issubset(old.columns)
    if is_specific_timestamp:
        # Source slot labels follow Week_End: 2017/1 may sample December 2016.
        # Other availability has one 8760-hour profile, not a new weather-year
        # partition for that boundary label. Older files may lack timestamps.
        calendar_year = (pd.to_datetime(old["peak_timestamp"], utc=True, errors="raise").dt.year
                         if "peak_timestamp" in old.columns
                         else pd.to_numeric(old["weather_year"], errors="coerce"))
        old = old[calendar_year.isin(weather_years)].copy()
        group_columns = ["bus_id", "technology", "weather_year", "peak_timestep"]
    else:
        if "week" not in old.columns:
            raise ValueError(f"{source} has neither peak timestamps nor weekly-mean rows")
        group_columns = ["bus_id", "technology", "week"]
    old = old.groupby(group_columns, as_index=False).agg(
        available_capacity_mw=("available_capacity_mw", "sum"),
        bus_capacity_mw=("bus_capacity_mw", "sum"),
    )
    old["availability_factor"] = np.divide(
        old["available_capacity_mw"],
        old["bus_capacity_mw"],
        out=np.zeros(len(old), dtype=float),
        where=old["bus_capacity_mw"].to_numpy(float) > 0.0,
    )
    partition_map = unique_technology_partitions(old["technology"].astype(str).tolist())
    max_error = 0.0
    compared = 0
    for technology, group in old.groupby("technology"):
        slug = partition_map[str(technology)]
        path = (
            output_root
            / "hourly"
            / f"{kind}_availability"
            / f"target_year={context.target_year}"
            / f"network_case={context.network_case}"
            / f"technology={slug}"
            / "data.parquet"
        )
        matrix = read_parquet_partition(path).set_index("timestep")
        if is_specific_timestamp:
            observed = np.asarray(
                [matrix.at[int(row.peak_timestep), str(row.bus_id)] for row in group.itertuples()],
                dtype=float,
            )
        else:
            factors = matrix.drop(columns=["timestamp"], errors="ignore")
            week_ids = np.minimum(np.arange(len(factors), dtype=np.int16) // 168, 52)
            weekly = pd.DataFrame(
                [factors.iloc[week_ids == week].mean(axis=0) for week in range(53)],
                index=range(53),
            )
            observed = np.asarray(
                [weekly.at[int(row.week), str(row.bus_id)] for row in group.itertuples()],
                dtype=float,
            )
        expected = pd.to_numeric(group["availability_factor"], errors="coerce").to_numpy(float)
        if len(expected):
            max_error = max(max_error, float(np.nanmax(np.abs(observed - expected))))
        compared += len(group)
    return {
        "passed": bool(max_error <= 1e-6),
        "rows": compared,
        "max_abs_error": max_error,
        "tolerance": 1e-6,
        "reference_method": "specific_timestamp" if is_specific_timestamp else "weekly_mean",
    }


if __name__ == "__main__":
    main()
