"""Convert TYNDP availability profiles for residual technologies to buses.

Other RES and other non-RES capacities may carry national availability or
profile information rather than site-specific time series. This script maps the
extracted TYNDP profiles to the bus capacities created by the disaggregation
modules, preserving technology labels and target-year diagnostics for later OPF
input assembly.

Weekly availability files are always written next to the run's own powerplant
outputs. Only when ``maintenance_input_root`` is configured (maintenance-model
configs) is a copy written into that input tree together with the top-level
weekly-availability manifest.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from grid.pipeline_config import load_yaml_like as load_yaml_config
from powerplants.powerplants_common import (
    read_csv_auto,
    resolve_path,
    source_country_mapping_from_load_shares,
    write_json,
)
from tyndp_common import load_shares as _load_shares
from tyndp_common.constants import TYNDP_SCENARIO, scenario_mask
from tyndp_common.countries import normalize_model_country as norm_country
from tyndp_common.fileio import join_unique, windows_io_path, write_csv
from tyndp_common.market_nodes import map_source_to_model_country
from tyndp_common.settings import DATA_ROOT, PROJECT_ROOT, RAW_DATA_ROOT
from tyndp_common.sources import unspecified_corsica_scenario
from tyndp_common.weeks import add_week_metadata, week_from_timestep
from tyndp_common.years import infer_target_year, validate_tyndp_target_year

DEFAULT_PROJECT_ROOT = PROJECT_ROOT
DEFAULT_OTHERS_INPUT_DIR = RAW_DATA_ROOT / "others" / "tyndp2024"
DEFAULT_SCENARIO = TYNDP_SCENARIO
WEEKLY_AVAILABILITY_METHODS = ("weekly_mean", "specific_timestamp")
DEFAULT_PEAK_LOAD_ROOT = DATA_ROOT / "residual_load" / "tyndp2024"


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off", ""}:
        return False
    return bool(value)


def load_load_shares(path: Path) -> pd.DataFrame:
    """Load shares of the load-bearing buses only."""
    return _load_shares.load_load_shares(path, normalize=norm_country, positive_only=True, io_path=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Map Other RES and Other non-RES national hourly availability to reduced-grid buses."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--network-dir", type=Path, default=None)
    parser.add_argument("--network-case", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--maintenance-input-root",
        type=Path,
        default=None,
        help="Maintenance-model input root that additionally receives the weekly availability files.",
    )
    parser.add_argument("--target-year", type=int, default=None)
    parser.add_argument("--scenario", default=None)
    parser.add_argument("--countries", nargs="*", default=None)
    parser.add_argument("--others-input-dir", type=Path, default=None)
    parser.add_argument("--other-res-availability-csv", type=Path, default=None)
    parser.add_argument("--other-nonres-availability-csv", type=Path, default=None)
    parser.add_argument("--other-res-capacity-country-bus-csv", type=Path, default=None)
    parser.add_argument("--other-res-capacity-country-bus-tech-csv", type=Path, default=None)
    parser.add_argument("--other-nonres-capacity-country-bus-csv", type=Path, default=None)
    parser.add_argument("--load-shares-csv", type=Path, default=None)
    parser.add_argument(
        "--peak-load-root",
        type=Path,
        default=None,
        help="Folder with res_load_system_peak_wide_{target_year}_tyndp2024.csv peak timestamp files.",
    )
    parser.add_argument("--skip-other-res", action="store_true")
    parser.add_argument("--skip-other-nonres", action="store_true")
    parser.add_argument(
        "--write-hourly-availability",
        action="store_true",
        help="Also write large hourly bus-level availability diagnostics below other_availability.",
    )
    parser.add_argument(
        "--no-weekly-availability",
        action="store_true",
        help="Skip the weekly availability outputs.",
    )
    parser.add_argument(
        "--weekly-availability-method",
        choices=WEEKLY_AVAILABILITY_METHODS,
        default=None,
        help="Aggregation used for the weekly availability outputs.",
    )
    return parser.parse_args()


def default_settings() -> dict[str, Any]:
    return {
        "project_root": str(DEFAULT_PROJECT_ROOT),
        "output_project_root": None,
        "output_domain": None,
        "revision_output_domain": None,
        "network_dir": None,
        "network_case": None,
        "output_dir": None,
        # None keeps the weekly files next to the own outputs only.
        "maintenance_input_root": None,
        "target_year": None,
        "scenario": DEFAULT_SCENARIO,
        "countries": None,
        "others_input_dir": str(DEFAULT_OTHERS_INPUT_DIR),
        "other_res_availability_csv": None,
        "other_nonres_availability_csv": None,
        "other_res_capacity_country_bus_csv": None,
        "other_res_capacity_country_bus_tech_csv": None,
        "other_nonres_capacity_country_bus_csv": None,
        "load_shares_csv": None,
        "peak_load_root": str(DEFAULT_PEAK_LOAD_ROOT),
        "skip_other_res": False,
        "skip_other_nonres": False,
        "write_hourly_availability": False,
        "write_weekly_availability": True,
        "weekly_availability_method": "weekly_mean",
    }


def default_output_dir(
    project_root: Path,
    network_dir: Path | None,
    target_year: int,
    output_domain: str | None = None,
) -> Path:
    if network_dir is None:
        return ROOT_DIR / "powerplants" / f"target_year_{target_year}" / "other_availability"
    domain = str(output_domain or "").strip() or "powerplants"
    if domain in {".", ".."} or any(char in domain for char in "\\/:"):
        raise ValueError(f"Invalid output_domain={domain!r}")
    root = project_root / domain / network_dir.parent.name / network_dir.name
    return root / "other_availability"


def resolve_settings(args: argparse.Namespace) -> dict[str, Any]:
    settings = default_settings()
    config_dir = None
    if args.config is not None:
        config_path = resolve_path(args.config, Path.cwd())
        assert config_path is not None
        settings.update(load_yaml_config(config_path))
        config_dir = config_path.parent

    for key, value in {
        "project_root": args.project_root,
        "network_dir": args.network_dir,
        "network_case": args.network_case,
        "output_dir": args.output_dir,
        "maintenance_input_root": args.maintenance_input_root,
        "target_year": args.target_year,
        "scenario": args.scenario,
        "countries": args.countries,
        "others_input_dir": args.others_input_dir,
        "other_res_availability_csv": args.other_res_availability_csv,
        "other_nonres_availability_csv": args.other_nonres_availability_csv,
        "other_res_capacity_country_bus_csv": args.other_res_capacity_country_bus_csv,
        "other_res_capacity_country_bus_tech_csv": args.other_res_capacity_country_bus_tech_csv,
        "other_nonres_capacity_country_bus_csv": args.other_nonres_capacity_country_bus_csv,
        "load_shares_csv": args.load_shares_csv,
        "peak_load_root": args.peak_load_root,
        "skip_other_res": args.skip_other_res if args.skip_other_res else None,
        "skip_other_nonres": args.skip_other_nonres if args.skip_other_nonres else None,
        "write_hourly_availability": True if args.write_hourly_availability else None,
        "write_weekly_availability": False if args.no_weekly_availability else None,
        "weekly_availability_method": args.weekly_availability_method,
    }.items():
        if value is not None:
            settings[key] = value

    project_root = resolve_path(settings.get("project_root"), config_dir) or DEFAULT_PROJECT_ROOT
    output_project_root = resolve_path(settings.get("output_project_root"), config_dir) or project_root
    network_dir = resolve_path(settings.get("network_dir"), project_root)
    network_case = str(settings.get("network_case") or (network_dir.name if network_dir is not None else "")).strip()
    target_year = validate_tyndp_target_year(
        infer_target_year(network_dir, settings.get("target_year") or None, required=True)
    )
    others_input_dir = resolve_path(settings.get("others_input_dir"), project_root) or DEFAULT_OTHERS_INPUT_DIR
    maintenance_input_root = resolve_path(settings.get("maintenance_input_root"), config_dir or project_root)
    weekly_method = str(settings.get("weekly_availability_method") or "weekly_mean").strip()
    if weekly_method not in WEEKLY_AVAILABILITY_METHODS:
        raise ValueError(
            f"Unsupported weekly_availability_method={weekly_method!r}; expected one of {WEEKLY_AVAILABILITY_METHODS}."
        )
    write_weekly = as_bool(settings.get("write_weekly_availability", True))
    if write_weekly and not network_case:
        raise ValueError("network_case is required for weekly availability outputs.")

    settings["project_root"] = project_root
    settings["output_project_root"] = output_project_root
    settings["network_dir"] = network_dir
    settings["network_case"] = network_case
    settings["target_year"] = target_year
    settings["others_input_dir"] = others_input_dir
    settings["maintenance_input_root"] = maintenance_input_root
    settings["write_hourly_availability"] = as_bool(settings.get("write_hourly_availability", False))
    settings["write_weekly_availability"] = write_weekly
    settings["weekly_availability_method"] = weekly_method
    settings["other_res_availability_csv"] = (
        resolve_path(settings.get("other_res_availability_csv"), others_input_dir)
        or others_input_dir / f"other_res_availability_{target_year}_tyndp2024.csv"
    )
    settings["other_nonres_availability_csv"] = (
        resolve_path(settings.get("other_nonres_availability_csv"), others_input_dir)
        or others_input_dir / f"other_nonres_availability_{target_year}_tyndp2024.csv"
    )
    powerplants_domain = str(settings.get("output_domain") or "").strip() or "powerplants"
    if powerplants_domain in {".", ".."} or any(char in powerplants_domain for char in "\\/:"):
        raise ValueError(f"Invalid output_domain={powerplants_domain!r}")
    powerplants_output_root = output_project_root / powerplants_domain / f"target_year_{target_year}" / network_case
    settings["other_res_capacity_country_bus_csv"] = (
        resolve_path(settings.get("other_res_capacity_country_bus_csv"), project_root)
        or powerplants_output_root / "other_res" / "other_res_capacity_country_bus.csv"
    )
    settings["other_res_capacity_country_bus_tech_csv"] = (
        resolve_path(settings.get("other_res_capacity_country_bus_tech_csv"), project_root)
        or powerplants_output_root / "other_res" / "other_res_capacity_country_bus_tech.csv"
    )
    settings["other_nonres_capacity_country_bus_csv"] = (
        resolve_path(settings.get("other_nonres_capacity_country_bus_csv"), project_root)
        or powerplants_output_root / "other_nonres" / "other_nonres_capacity_country_bus.csv"
    )
    settings["load_shares_csv"] = resolve_path(settings.get("load_shares_csv"), project_root)
    settings["peak_load_root"] = resolve_path(settings.get("peak_load_root"), project_root) or DEFAULT_PEAK_LOAD_ROOT
    settings["output_dir"] = resolve_path(settings.get("output_dir"), output_project_root) or default_output_dir(
        output_project_root,
        network_dir,
        target_year,
        powerplants_domain,
    )
    return settings


def load_and_aggregate_profile(
    path: Path,
    *,
    settings: Mapping[str, Any],
    load_shares: pd.DataFrame,
    country_map: Mapping[str, str],
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing availability profile: {path}")
    profile = read_csv_auto(path)
    required = {
        "country",
        "market_node",
        "year",
        "scenario",
        "technology",
        "date",
        "hour",
        "timestep",
        "installed_capacity_mw",
        "available_capacity_mw",
    }
    missing = required - set(profile.columns)
    if missing:
        raise KeyError(f"{path} missing columns: {sorted(missing)}")
    profile = map_source_to_model_country(profile, country_map)
    profile["year"] = pd.to_numeric(profile["year"], errors="coerce").astype("Int64")
    profile = profile[profile["year"].eq(int(settings["target_year"]))].copy()
    requested = str(settings.get("scenario") or "").strip()
    matches = scenario_mask(profile["scenario"], requested)
    if requested and matches.any():
        profile = profile[matches | unspecified_corsica_scenario(profile)].copy()
    countries = set(
        norm_country(country) for country in (settings.get("countries") or load_shares["country"].unique().tolist())
    )
    profile = profile[profile["country"].isin(countries)].copy()
    if profile.empty:
        return pd.DataFrame(
            columns=[
                "country",
                "year",
                "scenario",
                "technology",
                "date",
                "hour",
                "timestep",
                "country_installed_capacity_mw",
                "country_available_capacity_mw",
                "availability_factor",
                "source_market_nodes",
            ]
        )

    profile["installed_capacity_mw"] = pd.to_numeric(profile["installed_capacity_mw"], errors="coerce").fillna(0.0)
    profile["available_capacity_mw"] = pd.to_numeric(profile["available_capacity_mw"], errors="coerce").fillna(0.0)
    profile = profile[profile["installed_capacity_mw"] > 0.0].copy()
    group_cols = ["country", "year", "scenario", "technology", "date", "hour", "timestep"]
    grouped = (
        profile.groupby(group_cols, as_index=False)
        .agg(
            country_installed_capacity_mw=("installed_capacity_mw", "sum"),
            country_available_capacity_mw=("available_capacity_mw", "sum"),
            source_market_nodes=("market_node", lambda values: ",".join(sorted(set(str(value) for value in values)))),
        )
        .sort_values(["country", "technology", "timestep"])
        .reset_index(drop=True)
    )
    grouped["availability_factor"] = np.divide(
        grouped["country_available_capacity_mw"],
        grouped["country_installed_capacity_mw"],
        out=np.zeros(len(grouped), dtype=float),
        where=grouped["country_installed_capacity_mw"].to_numpy(dtype=float) > 0.0,
    )
    return grouped


def map_profile_to_buses(profile: pd.DataFrame, load_shares: pd.DataFrame) -> pd.DataFrame:
    if profile.empty:
        return pd.DataFrame()
    out = profile.merge(load_shares, how="inner", on="country", validate="many_to_many")
    out = out[
        [
            "year",
            "scenario",
            "country",
            "bus_id",
            "technology",
            "date",
            "hour",
            "timestep",
            "availability_factor",
            "load_share",
            "country_installed_capacity_mw",
            "country_available_capacity_mw",
            "source_market_nodes",
        ]
    ].copy()
    return out.sort_values(["country", "bus_id", "technology", "timestep"]).reset_index(drop=True)


def _technology_key(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.casefold()


def _filter_capacity_basis(frame: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    out = frame.copy()
    if "target_year" in out.columns:
        out["target_year"] = pd.to_numeric(out["target_year"], errors="coerce")
        out = out[out["target_year"].eq(int(settings["target_year"]))].copy()
    if "ref_year" in out.columns:
        out["ref_year"] = pd.to_numeric(out["ref_year"], errors="coerce")
        out = out[out["ref_year"].eq(int(settings["target_year"]))].copy()
    if "scenario" in out.columns:
        requested = str(settings.get("scenario") or "").strip()
        matches = scenario_mask(out["scenario"], requested)
        if requested and matches.any():
            out = out[matches | unspecified_corsica_scenario(out)].copy()
    return out


def load_other_capacity_basis(settings: Mapping[str, Any], kind: str) -> pd.DataFrame:
    if kind == "other_res":
        detailed_path = Path(settings["other_res_capacity_country_bus_tech_csv"])
        if detailed_path.exists():
            detailed = _filter_capacity_basis(read_csv_auto(detailed_path), settings)
            required = {"country", "bus_id", "other_res_technology", "capacity_mw"}
            missing = required - set(detailed.columns)
            if missing:
                raise KeyError(f"{detailed_path} missing columns: {sorted(missing)}")
            basis = detailed.rename(columns={"other_res_technology": "technology"}).copy()
            allocation_source = "other_res_capacity_country_bus_tech"
        else:
            aggregate_path = Path(settings["other_res_capacity_country_bus_csv"])
            if not aggregate_path.exists():
                return pd.DataFrame(columns=["country", "bus_id", "technology", "bus_capacity_mw", "capacity_source"])
            aggregate = _filter_capacity_basis(read_csv_auto(aggregate_path), settings)
            required = {"country", "bus_id", "capacity_mw"}
            missing = required - set(aggregate.columns)
            if missing:
                raise KeyError(f"{aggregate_path} missing columns: {sorted(missing)}")
            basis = aggregate.copy()
            basis["technology"] = "other_res"
            allocation_source = "other_res_capacity_country_bus"
    elif kind == "other_nonres":
        aggregate_path = Path(settings["other_nonres_capacity_country_bus_csv"])
        if not aggregate_path.exists():
            return pd.DataFrame(columns=["country", "bus_id", "technology", "bus_capacity_mw", "capacity_source"])
        aggregate = _filter_capacity_basis(read_csv_auto(aggregate_path), settings)
        required = {"country", "bus_id", "capacity_mw"}
        missing = required - set(aggregate.columns)
        if missing:
            raise KeyError(f"{aggregate_path} missing columns: {sorted(missing)}")
        basis = aggregate.copy()
        basis["technology"] = "other_nonres"
        allocation_source = "other_nonres_capacity_country_bus"
    else:
        raise ValueError(f"Unsupported Other capacity basis kind: {kind}")

    basis["country"] = basis["country"].map(norm_country)
    basis["bus_id"] = basis["bus_id"].astype(str).str.strip()
    basis["technology"] = basis["technology"].astype(str).str.strip()
    basis["bus_capacity_mw"] = pd.to_numeric(basis["capacity_mw"], errors="coerce").fillna(0.0)
    basis = basis[basis["bus_capacity_mw"] > 0.0].copy()
    if basis.empty:
        return pd.DataFrame(columns=["country", "bus_id", "technology", "bus_capacity_mw", "capacity_source"])
    basis["capacity_source"] = allocation_source
    return (
        basis.groupby(["country", "bus_id", "technology", "capacity_source"], as_index=False)["bus_capacity_mw"]
        .sum()
        .sort_values(["country", "bus_id", "technology"])
        .reset_index(drop=True)
    )


def map_profile_to_capacity_buses(profile: pd.DataFrame, capacity_basis: pd.DataFrame) -> pd.DataFrame:
    if profile.empty or capacity_basis.empty:
        return pd.DataFrame()
    profile_prepared = profile.copy()
    profile_prepared["country"] = profile_prepared["country"].map(norm_country)
    profile_prepared["technology"] = profile_prepared["technology"].astype(str).str.strip()
    profile_prepared["_technology_key"] = _technology_key(profile_prepared["technology"])
    capacity_prepared = capacity_basis.copy()
    capacity_prepared["country"] = capacity_prepared["country"].map(norm_country)
    capacity_prepared["technology"] = capacity_prepared["technology"].astype(str).str.strip()
    capacity_prepared["_technology_key"] = _technology_key(capacity_prepared["technology"])
    out = profile_prepared.merge(
        capacity_prepared[["country", "bus_id", "_technology_key", "bus_capacity_mw", "capacity_source"]],
        how="inner",
        on=["country", "_technology_key"],
        validate="many_to_many",
    )
    if out.empty:
        return pd.DataFrame()
    out["available_capacity_mw"] = pd.to_numeric(out["bus_capacity_mw"], errors="coerce").fillna(0.0) * pd.to_numeric(
        out["availability_factor"], errors="coerce"
    ).fillna(0.0)
    out = out[
        [
            "year",
            "scenario",
            "country",
            "bus_id",
            "technology",
            "date",
            "hour",
            "timestep",
            "availability_factor",
            "bus_capacity_mw",
            "available_capacity_mw",
            "country_installed_capacity_mw",
            "country_available_capacity_mw",
            "source_market_nodes",
            "capacity_source",
        ]
    ].copy()
    return out.sort_values(["country", "bus_id", "technology", "timestep"]).reset_index(drop=True)


def map_profile_for_kind(
    profile: pd.DataFrame,
    *,
    settings: Mapping[str, Any],
    kind: str,
    load_shares: pd.DataFrame,
) -> pd.DataFrame:
    capacity_basis = load_other_capacity_basis(settings, kind)
    mapped = map_profile_to_capacity_buses(profile, capacity_basis)
    if not mapped.empty or profile.empty:
        return mapped
    if as_bool(settings.get("write_weekly_availability", True)):
        raise ValueError(
            f"No {kind} availability rows could be matched to disaggregated capacity outputs. "
            "Run the other_res/other_nonres disaggregation steps first and check technology labels."
        )
    LOG.warning(
        "falling back to load-share availability mapping for %s because no matching capacity basis was found",
        kind,
    )
    return map_profile_to_buses(profile, load_shares)


def nonleap_day_of_year(month: int, day: int) -> int:
    if int(month) == 2 and int(day) == 29:
        raise ValueError("Cannot map 29 February to the 8760-hour TYNDP profile calendar.")
    return date(2001, int(month), int(day)).timetuple().tm_yday


def timestep_from_timestamps(values: pd.Series) -> pd.Series:
    timestamps = pd.to_datetime(values, utc=True, errors="coerce")
    if timestamps.isna().any():
        bad = values[timestamps.isna()].head(5).tolist()
        raise ValueError(f"Peak-load timestamp column contains unparseable values: {bad}")
    if ((timestamps.dt.month == 2) & (timestamps.dt.day == 29)).any():
        raise ValueError("Peak-load timestamps include 29 February, but TYNDP availability profiles have 8760 hours.")
    day_of_year = [
        nonleap_day_of_year(month, day) for month, day in zip(timestamps.dt.month, timestamps.dt.day, strict=True)
    ]
    timesteps = (pd.Series(day_of_year, index=values.index, dtype="Int64") - 1) * 24
    timesteps = timesteps + timestamps.dt.hour.astype("Int64") + 1
    if (timesteps.lt(1) | timesteps.gt(8760)).any():
        bad = timesteps[timesteps.lt(1) | timesteps.gt(8760)].head(5).tolist()
        raise ValueError(f"Derived peak-load timesteps outside 1..8760: {bad}")
    return timesteps.astype("Int64")


def load_peak_timestamp_schedule(year: int, peak_load_root: Path) -> pd.DataFrame:
    """Read source-week slots and sample the profile at each actual timestamp.

    The historical ``weather_year``/``peak_week`` columns retain the source
    Year/Week labels of Week_End, not the peak's calendar year or ISO week.
    Thus slot 2017/1 can sample December 2016; it needs no 2017 hourly profile.
    Consumers filtering physical weather years must use ``peak_timestamp``.
    """
    path = peak_load_root / f"res_load_system_peak_wide_{year}_tyndp2024.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing weekly peak-load timestamp file: {path}")
    schedule = read_csv_auto(path)
    required = {"Year", "Week", "timestamp"}
    missing = required - set(schedule.columns)
    if missing:
        raise KeyError(f"{path} missing columns: {sorted(missing)}")
    schedule = schedule[["Year", "Week", "timestamp"]].rename(
        columns={
            "Year": "weather_year",
            "Week": "peak_week",
            "timestamp": "peak_timestamp",
        }
    )
    schedule["weather_year"] = pd.to_numeric(schedule["weather_year"], errors="coerce").astype("Int64")
    schedule["peak_week"] = pd.to_numeric(schedule["peak_week"], errors="coerce").astype("Int64")
    schedule = schedule.dropna(subset=["weather_year", "peak_week", "peak_timestamp"]).copy()
    schedule["week"] = schedule["peak_week"].astype(int) - 1
    schedule = schedule[schedule["week"].between(0, 52)].copy()
    schedule["peak_timestep"] = timestep_from_timestamps(schedule["peak_timestamp"])
    duplicates = schedule.duplicated(["weather_year", "week"], keep=False)
    if duplicates.any():
        dup = schedule.loc[duplicates, ["weather_year", "week", "peak_timestamp"]].head(10)
        raise ValueError(f"Duplicate weekly peak timestamp rows in {path}: {dup.to_dict('records')}")
    return (
        schedule[["weather_year", "week", "peak_week", "peak_timestamp", "peak_timestep"]]
        .sort_values(["weather_year", "week"])
        .reset_index(drop=True)
    )


def add_bus_available_capacity(profiles: pd.DataFrame) -> pd.DataFrame:
    out = profiles.copy()
    out["availability_factor"] = pd.to_numeric(out["availability_factor"], errors="coerce")
    if "load_share" in out.columns:
        out["load_share"] = pd.to_numeric(out["load_share"], errors="coerce").fillna(0.0)
    else:
        out["load_share"] = 1.0
    if "available_capacity_mw" in out.columns:
        out["available_capacity_mw"] = pd.to_numeric(out["available_capacity_mw"], errors="coerce").fillna(0.0)
    elif "bus_capacity_mw" in out.columns:
        out["bus_capacity_mw"] = pd.to_numeric(out["bus_capacity_mw"], errors="coerce").fillna(0.0)
        out["available_capacity_mw"] = out["bus_capacity_mw"] * out["availability_factor"].fillna(0.0)
    elif "country_available_capacity_mw" in out.columns:
        out["country_available_capacity_mw"] = pd.to_numeric(
            out["country_available_capacity_mw"], errors="coerce"
        ).fillna(0.0)
        out["available_capacity_mw"] = out["country_available_capacity_mw"] * out["load_share"]
    elif "country_installed_capacity_mw" in out.columns:
        out["country_installed_capacity_mw"] = pd.to_numeric(
            out["country_installed_capacity_mw"], errors="coerce"
        ).fillna(0.0)
        out["available_capacity_mw"] = (
            out["country_installed_capacity_mw"] * out["availability_factor"].fillna(0.0) * out["load_share"]
        )
    else:
        out["available_capacity_mw"] = 0.0
    return out


def maintenance_weekly_output_dir(settings: Mapping[str, Any], kind: str) -> Path | None:
    """Return the maintenance-tree copy target, or None without maintenance_input_root."""
    if settings.get("maintenance_input_root") in (None, ""):
        return None
    domain = str(settings.get("revision_output_domain") or settings.get("output_domain") or "powerplants").strip()
    root = (
        Path(settings["maintenance_input_root"])
        / domain
        / f"target_year_{int(settings['target_year'])}"
        / str(settings["network_case"])
    )
    return root / kind


def local_weekly_output_dir(settings: Mapping[str, Any], kind: str) -> Path:
    domain = str(settings.get("output_domain") or "powerplants").strip()
    root = (
        Path(settings.get("output_project_root") or settings["project_root"])
        / domain
        / f"target_year_{int(settings['target_year'])}"
        / str(settings["network_case"])
    )
    return root / kind


def _same_path(left: Path, right: Path) -> bool:
    def key(path: Path) -> str:
        return os.path.normcase(os.path.abspath(str(path).removeprefix("\\\\?\\")))

    return key(left) == key(right)


def write_weekly_availability(
    profiles: pd.DataFrame,
    *,
    settings: Mapping[str, Any],
    kind: str,
) -> dict[str, Any]:
    """Write weekly availability next to the own outputs and, if configured, into the maintenance tree."""
    method = str(settings.get("weekly_availability_method") or "weekly_mean")
    if method not in WEEKLY_AVAILABILITY_METHODS:
        raise ValueError(f"Unsupported Other weekly availability method: {method}")
    year = int(settings["target_year"])
    filename = f"{kind}_availability_country_bus_weekly.csv"
    local_output_path = local_weekly_output_dir(settings, kind) / filename
    maintenance_dir = maintenance_weekly_output_dir(settings, kind)
    maintenance_output_path = None if maintenance_dir is None else maintenance_dir / filename

    def write_outputs(frame: pd.DataFrame) -> dict[str, Any]:
        write_csv(local_output_path, frame)
        if maintenance_output_path is not None and not _same_path(maintenance_output_path, local_output_path):
            write_csv(maintenance_output_path, frame)
        return {
            "year": year,
            "kind": kind,
            "availability_method": method,
            "output": str(maintenance_output_path or local_output_path),
            "local_output": str(local_output_path),
            "weekly_rows": int(len(frame)),
        }

    if profiles.empty:
        method_columns = (
            ["weather_year", "peak_week", "peak_timestamp", "peak_timestep"] if method == "specific_timestamp" else []
        )
        weekly = pd.DataFrame(
            columns=[
                "ref_year",
                "country",
                "bus",
                "bus_id",
                "technology",
                "source_profile_kind",
                "temporal_resolution",
                *method_columns,
                "week",
                "period_start_date",
                "period_end_date",
                "hours_in_period",
                "profile_hours",
                "availability_factor",
                "available_capacity_mw",
            ]
        )
        return write_outputs(weekly)

    prepared = add_bus_available_capacity(profiles)
    prepared["timestep"] = pd.to_numeric(prepared["timestep"], errors="coerce").astype("Int64")
    if method == "specific_timestamp":
        peak_schedule = load_peak_timestamp_schedule(year, Path(settings["peak_load_root"]))
        peak_lookup = peak_schedule[["weather_year", "week", "peak_week", "peak_timestamp", "peak_timestep"]].copy()
        peak_lookup["peak_timestep"] = pd.to_numeric(peak_lookup["peak_timestep"], errors="coerce").astype("Int64")
        prepared = prepared.merge(
            peak_lookup,
            left_on="timestep",
            right_on="peak_timestep",
            how="inner",
            validate="many_to_many",
        )
        group_columns = [
            "country",
            "bus_id",
            "technology",
            "weather_year",
            "week",
            "peak_week",
            "peak_timestamp",
            "peak_timestep",
        ]
    else:
        prepared["week"] = week_from_timestep(prepared["timestep"])
        prepared = prepared.dropna(subset=["week"]).copy()
        prepared["week"] = prepared["week"].astype(int)
        group_columns = ["country", "bus_id", "technology", "week"]

    aggregations: dict[str, tuple[str, str]] = {
        "availability_factor": ("availability_factor", "mean"),
        "profile_hours": ("availability_factor", "count"),
        "available_capacity_mw": ("available_capacity_mw", "mean"),
    }
    if "country_installed_capacity_mw" in prepared.columns:
        aggregations["country_installed_capacity_mw"] = ("country_installed_capacity_mw", "first")
    if "bus_capacity_mw" in prepared.columns:
        aggregations["bus_capacity_mw"] = ("bus_capacity_mw", "first")
    if "country_available_capacity_mw" in prepared.columns:
        aggregations[
            "country_available_capacity_mw_at_timestamp"
            if method == "specific_timestamp"
            else "country_available_capacity_mw_mean"
        ] = ("country_available_capacity_mw", "mean")
    if "source_market_nodes" in prepared.columns:
        aggregations["source_market_nodes"] = ("source_market_nodes", join_unique)
    if "capacity_source" in prepared.columns:
        aggregations["capacity_source"] = ("capacity_source", join_unique)

    weekly = (
        prepared.groupby(group_columns, as_index=False)
        .agg(**aggregations)
        .sort_values(["country", "bus_id", "technology", "week"])
        .reset_index(drop=True)
    )
    weekly = add_week_metadata(weekly, year)
    weekly["ref_year"] = year
    weekly["temporal_resolution"] = method
    weekly["bus"] = weekly["bus_id"]
    weekly["source_profile_kind"] = kind

    ordered_columns = [
        "ref_year",
        "country",
        "bus",
        "bus_id",
        "technology",
        "source_profile_kind",
        "temporal_resolution",
    ]
    if method == "specific_timestamp":
        ordered_columns.extend(["weather_year", "peak_week", "peak_timestamp", "peak_timestep"])
    ordered_columns.extend(
        [
            "week",
            "period_start_date",
            "period_end_date",
            "hours_in_period",
            "profile_hours",
            "availability_factor",
            "available_capacity_mw",
        ]
    )
    optional_columns = [
        column
        for column in [
            "bus_capacity_mw",
            "country_installed_capacity_mw",
            "country_available_capacity_mw_mean",
            "country_available_capacity_mw_at_timestamp",
            "source_market_nodes",
            "capacity_source",
        ]
        if column in weekly.columns
    ]
    return write_outputs(weekly[ordered_columns + optional_columns])


def update_weekly_manifest(path: Path, weekly_results: list[dict[str, Any]]) -> None:
    if not weekly_results:
        return
    path = windows_io_path(path)
    existing: list[dict[str, Any]] = []
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                existing = [item for item in payload if isinstance(item, dict)]
        except json.JSONDecodeError:
            existing = []

    replacement_keys = {
        (kind, int(details["year"]))
        for item in weekly_results
        for kind, details in item.items()
        if isinstance(details, Mapping) and "year" in details
    }
    merged = [
        item
        for item in existing
        if not any(
            (kind, int(details.get("year", -1))) in replacement_keys
            for kind, details in item.items()
            if isinstance(details, Mapping)
        )
    ]
    merged.extend(weekly_results)

    def sort_key(item: dict[str, Any]) -> tuple[int, str]:
        if not item:
            return (9999, "")
        kind, details = next(iter(item.items()))
        year = int(details.get("year", 9999)) if isinstance(details, Mapping) else 9999
        return (year, str(kind))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(merged, key=sort_key), indent=2), encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = resolve_settings(parse_args())
    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    if settings.get("load_shares_csv") is None or not Path(settings["load_shares_csv"]).exists():
        raise FileNotFoundError("load_shares_csv is required for bus availability mapping.")

    load_shares = load_load_shares(Path(settings["load_shares_csv"]))
    country_map = source_country_mapping_from_load_shares(Path(settings["load_shares_csv"]))
    outputs: dict[str, Path] = {}
    frames: list[pd.DataFrame] = []
    row_counts: dict[str, int] = {}
    weekly_results: list[dict[str, Any]] = []
    write_hourly = as_bool(settings.get("write_hourly_availability", False))

    if not as_bool(settings.get("skip_other_res", False)):
        res_profile = load_and_aggregate_profile(
            Path(settings["other_res_availability_csv"]),
            settings=settings,
            load_shares=load_shares,
            country_map=country_map,
        )
        res_bus = map_profile_for_kind(
            res_profile,
            settings=settings,
            kind="other_res",
            load_shares=load_shares,
        )
        row_counts["other_res_availability_country_bus"] = int(len(res_bus))
        if write_hourly:
            outputs["other_res_availability_country_bus"] = output_dir / "other_res_availability_country_bus.csv"
            write_csv(outputs["other_res_availability_country_bus"], res_bus)
            frames.append(res_bus)
            LOG.info("wrote Other RES hourly bus availability rows: %s", len(res_bus))
        else:
            LOG.info("skipped large Other RES hourly bus availability output: rows=%s", len(res_bus))
        if as_bool(settings.get("write_weekly_availability", True)):
            result = write_weekly_availability(res_bus, settings=settings, kind="other_res")
            weekly_results.append({"other_res": result})
            outputs["other_res_availability_country_bus_weekly"] = Path(result["output"])
            outputs["other_res_availability_country_bus_weekly_local"] = Path(result["local_output"])
            row_counts["other_res_availability_country_bus_weekly"] = int(result["weekly_rows"])
            LOG.info("wrote Other RES weekly availability rows: %s", result["weekly_rows"])

    if not as_bool(settings.get("skip_other_nonres", False)):
        nonres_profile = load_and_aggregate_profile(
            Path(settings["other_nonres_availability_csv"]),
            settings=settings,
            load_shares=load_shares,
            country_map=country_map,
        )
        nonres_bus = map_profile_for_kind(
            nonres_profile,
            settings=settings,
            kind="other_nonres",
            load_shares=load_shares,
        )
        row_counts["other_nonres_availability_country_bus"] = int(len(nonres_bus))
        if write_hourly:
            outputs["other_nonres_availability_country_bus"] = output_dir / "other_nonres_availability_country_bus.csv"
            write_csv(outputs["other_nonres_availability_country_bus"], nonres_bus)
            frames.append(nonres_bus)
            LOG.info("wrote Other non-RES hourly bus availability rows: %s", len(nonres_bus))
        else:
            LOG.info("skipped large Other non-RES hourly bus availability output: rows=%s", len(nonres_bus))
        if as_bool(settings.get("write_weekly_availability", True)):
            result = write_weekly_availability(nonres_bus, settings=settings, kind="other_nonres")
            weekly_results.append({"other_nonres": result})
            outputs["other_nonres_availability_country_bus_weekly"] = Path(result["output"])
            outputs["other_nonres_availability_country_bus_weekly_local"] = Path(result["local_output"])
            row_counts["other_nonres_availability_country_bus_weekly"] = int(result["weekly_rows"])
            LOG.info("wrote Other non-RES weekly availability rows: %s", result["weekly_rows"])

    if write_hourly:
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        outputs["other_availability_country_bus"] = output_dir / "other_availability_country_bus.csv"
        write_csv(outputs["other_availability_country_bus"], combined)
        row_counts["other_availability_country_bus"] = int(len(combined))
    if weekly_results and settings.get("maintenance_input_root") is not None:
        weekly_manifest_name = (
            "availability_weekly_specific_timestamp_manifest_tyndp2024.json"
            if str(settings.get("weekly_availability_method") or "weekly_mean") == "specific_timestamp"
            else "availability_weekly_manifest_tyndp2024.json"
        )
        outputs["weekly_availability_manifest"] = Path(settings["maintenance_input_root"]) / weekly_manifest_name
        update_weekly_manifest(outputs["weekly_availability_manifest"], weekly_results)
    outputs["manifest"] = output_dir / "other_availability_bus_profiles_manifest.json"
    write_json(
        outputs["manifest"],
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "settings": {str(key): str(value) if isinstance(value, Path) else value for key, value in settings.items()},
            "outputs": {key: str(value) for key, value in outputs.items()},
            "rows": row_counts,
            "weekly_availability": weekly_results,
        },
    )
    LOG.info("wrote Other availability bus outputs to %s", output_dir)


if __name__ == "__main__":
    main()
