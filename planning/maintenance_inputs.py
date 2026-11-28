"""Bridge audited CEP exports to an isolated, canonical maintenance input tree.

No optimisation runs here. The sources are read-only. In particular, renewable
availability is sampled from the exported CEP hourly MW, never scaled to NT a
second time. Thermal machines follow FCUC's group count/total-capacity model.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from timeseries.timeseries_store import parquet_source, read_parquet_partition, partition_rows

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planning.common import export_project_root, export_domain_root, variant_domain_dir, load_settings, output_dir, overlaps_project_inputs, read_table, variant_timeseries_root, year_path
from planning.artifacts import file_sha256 as sha256, relocated_cep_metadata

MANIFEST_NAME = "cep_maintenance_manifest.json"
TECHNOLOGIES = ("pv", "pv_rooftop", "csp", "onwind", "offwind")
PROFILES = ("jan_dec", "w17_w16")
REQUIRED = {
    "grid": ("buses.csv", "plants.csv", "lines.csv", "transformers.csv", "links.csv", "converters.csv", "buses_with_clusters.csv"),
    "load": ("disaggregated_load_country_bus_load_pop40_gdp60.csv",),
    "renewables": ("res_capacity_bus.csv",),
    "hydro": ("disaggregated_hydro_bus_capacities.csv", "disaggregated_hydro_bus_constraints_weekly.csv"),
    "dsr": ("dsr_capacity_country_bus.csv", "dsr_availability_country_bus_weekly.csv"),
    "bess": ("bess_capacity_country_bus.csv",),
    "powerplants": ("thermal_groups.csv", "other_res_capacity_country_bus.csv", "other_nonres_capacity_country_bus.csv", "other_res_availability_country_bus_weekly.csv", "other_nonres_availability_country_bus_weekly.csv"),
    "transmission": ("ntc_tyndp2024.csv", "country_aggregation_map_{year}_tyndp2024.csv"),
}
CEP_DOMAINS = frozenset(("grid", "renewables", "bess", "powerplants"))
REGENERATED = frozenset(("thermal_units.csv", "thermal_bus_allocations.csv", "thermal_unit_crosswalk.csv", "disaggregated_res_country_bus.csv"))


def non_leap_hour_index(timestamp: pd.Timestamp) -> int:
    """Index the exported 8760-hour calendar without importing raster tools."""
    ts = pd.Timestamp(timestamp).tz_localize(None)
    if ts.month == 2 and ts.day == 29:
        raise ValueError(f"Peak timestamp falls on unsupported leap day: {timestamp}")
    reference = pd.Timestamp(year=2001, month=ts.month, day=ts.day, hour=ts.hour)
    index = int((reference - pd.Timestamp("2001-01-01")).total_seconds() // 3600)
    if not 0 <= index < 8760:
        raise ValueError(f"Peak timestamp outside non-leap profile: {timestamp}")
    return index


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _derived_manifest(path: Path) -> bool:
    return path.suffix.lower() == ".json" and path.name.casefold().startswith("availability_weekly") and "manifest" in path.name.casefold()


def _active(path: Path) -> bool:
    return not any(part.startswith(".") or any(marker in part.casefold() for marker in (".pre_", ".stale_", ".failed_", ".partial_")) or part.casefold() in ("__pycache__", "archive", "archives") for part in path.parts)


def _unique(root: Path, pattern: str) -> Path:
    matches = [path for path in root.rglob(pattern) if path.is_file() and _active(path.relative_to(root))]
    if len(matches) != 1:
        raise ValueError(f"Expected one active {pattern} below {root}, found {len(matches)}")
    return matches[0]


def _variant(path: Path, project: Path, suffix: str) -> Path:
    parts = list(path.relative_to(project).parts)
    parts[0] += suffix
    return project.joinpath(*parts)


def _bool(value) -> bool:
    if pd.isna(value):
        raise ValueError("Missing CHP flag")
    text = str(value).strip().lower()
    if text in ("true", "1", "1.0", "yes"):
        return True
    if text in ("false", "0", "0.0", "no"):
        return False
    raise ValueError(f"Invalid CHP flag: {value!r}")


def expand_thermal_groups(groups: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exactly N equal machines of total/N MW, preserving native FCUC group IDs."""
    columns = ("group_id", "country", "bus_id", "fuel_code", "tech_norm", "n_units", "chp", "marginal_cost_eur_mwh", "inertia_h", "raw_fuel_type", "raw_plant_type", "dur_rev_std_weeks", "dur_rev_long_weeks")
    missing = set(columns) - set(groups)
    if missing:
        raise ValueError(f"Thermal groups missing columns: {sorted(missing)}")
    if groups["group_id"].isna().any() or groups["group_id"].astype(str).duplicated().any():
        raise ValueError("Thermal group IDs must be nonempty and unique")
    rows = []
    for group in groups.to_dict("records"):
        for field in ("group_id", "country", "bus_id", "fuel_code", "tech_norm", "raw_fuel_type", "raw_plant_type"):
            if pd.isna(group[field]) or not str(group[field]).strip():
                raise ValueError(f"Missing {field} in thermal group")
        count_value = float(group["n_units"])
        if not np.isfinite(count_value) or count_value <= 0 or count_value != round(count_value):
            raise ValueError(f"Invalid machine count for {group['group_id']}: {count_value}")
        for field in ("marginal_cost_eur_mwh", "inertia_h"):
            if not np.isfinite(float(group[field])):
                raise ValueError(f"Missing/nonfinite {field} for {group['group_id']}")
        count = round(count_value)
        total = next((float(group[key]) for key in ("cap_total_mw", "total_capacity_mw") if key in group and pd.notna(group[key])), None)
        if total is None:
            total = float(group["installed_capacity_mw"]) * count
        if not np.isfinite(total) or total <= 0:
            raise ValueError(f"Invalid total capacity for {group['group_id']}")
        if not str(group["group_id"]).strip():
            raise ValueError("Empty thermal group ID")
        for index in range(1, count + 1):
            row = dict(group)
            row.update(plant_id=f"{group['group_id']}|unit|{index:06d}", group_id=str(group["group_id"]), source_group_id=str(group["group_id"]), source_unit_index=index, source_group_n_units=count, source_group_cap_total_mw=total, installed_capacity_mw=total / count, chp=_bool(group["chp"]))
            rows.append(row)
    fields = ["plant_id", "group_id", "source_group_id", "country", "bus_id", "fuel_code", "tech_norm", "installed_capacity_mw", "chp", "source_unit_index", "source_group_n_units", "source_group_cap_total_mw"]
    units = pd.DataFrame(rows) if rows else pd.DataFrame(columns=[*groups.columns, *fields])
    crosswalk = units[fields].copy()
    return units, crosswalk


def sample_res_availability(peaks: pd.DataFrame, capacities: pd.DataFrame, buses: pd.DataFrame, read_hourly) -> pd.DataFrame:
    """Sample each bus at its normal load-peak hour; timestamps stay source-calendar.

    read_hourly(technology, weather_year) returns the CEP wide hourly MW table.
    Its target-year timestamps are deliberately not joined to weather timestamps:
    the non-leap hour-of-year/timestep contract is the common calendar key.
    """
    required = {"bus", "timestamp", "weather_year", "week"}
    if not required <= set(peaks):
        raise ValueError(f"Load peaks missing columns: {sorted(required - set(peaks))}")
    if not {"bus_id", "country"} <= set(buses) or not {"bus_id", "technology", "scenario_capacity_mw"} <= set(capacities):
        raise ValueError("Missing bus-country or actual CEP capacity columns")
    country = buses.set_index(buses["bus_id"].astype(str))["country"].astype(str).to_dict()
    cap = capacities.copy()
    cap["bus_id"] = cap["bus_id"].astype(str)
    cap["scenario_capacity_mw"] = pd.to_numeric(cap["scenario_capacity_mw"], errors="raise")
    if not np.isfinite(cap["scenario_capacity_mw"]).all() or (cap["scenario_capacity_mw"] < -1e-6).any():
        raise ValueError("Nonfinite or negative actual CEP capacities")
    capacity = cap.groupby(["bus_id", "technology"])["scenario_capacity_mw"].sum().to_dict()
    work = peaks.copy()
    work["bus"] = work["bus"].astype(str)
    work["weather_year"] = pd.to_numeric(work["weather_year"], errors="raise").astype(int)
    work["week"] = pd.to_numeric(work["week"], errors="raise").astype(int)
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="raise")
    # A source-week label can straddle New Year. Read the partition belonging
    # to the physical timestamp while preserving the authoritative slot label.
    work["_calendar_year"] = work["timestamp"].dt.year
    if (work["timestamp"].dt.minute != 0).any() or (work["timestamp"].dt.second != 0).any():
        raise ValueError("Load peaks must fall on exact hourly timestamps")
    work = work.drop_duplicates(["bus", "timestamp", "weather_year", "week"])
    if work.duplicated(["bus", "timestamp"]).any():
        raise ValueError("One load-peak timestamp maps to multiple source weeks")
    unknown = set(work["bus"]) - set(country)
    if unknown:
        raise ValueError(f"Load peaks refer to unknown buses: {sorted(unknown)[:5]}")
    rows = []
    for calendar_year, selected in work.groupby("_calendar_year", sort=True):
        positions = np.array([non_leap_hour_index(stamp) for stamp in selected["timestamp"]], dtype=int)
        for technology in TECHNOLOGIES:
            hourly = read_hourly(technology, int(calendar_year))
            if len(hourly) != 8760 or "timestep" not in hourly or not np.array_equal(hourly["timestep"].to_numpy(), np.arange(1, 8761)):
                raise ValueError(f"Invalid 8760-hour CEP partition: {technology}/{calendar_year}")
            value_columns = set(hourly) - {"timestamp", "timestep"}
            values = {column: hourly[column].to_numpy(float) for column in value_columns}
            if value_columns - set(country):
                raise ValueError(f"Unknown bus columns in CEP partition: {sorted(value_columns - set(country))[:5]}")
            for peak, position in zip(selected.itertuples(index=False), positions):
                installed = float(capacity.get((peak.bus, technology), 0.0))
                if peak.bus not in hourly and installed > 1e-6:
                    raise ValueError(f"Missing CEP generation for positive capacity: {peak.bus}/{technology}/{calendar_year}")
                value = float(values[peak.bus][position]) if peak.bus in values else 0.0
                if not np.isfinite(value) or value < -1e-3 or value > installed + .1 + installed * 1e-6:
                    raise ValueError(f"CEP generation outside actual capacity: {peak.bus}/{technology}/{calendar_year}")
                value = max(value, 0.0)
                rows.append(dict(technology=technology, country=country[peak.bus], bus=peak.bus, timestamp=peak.timestamp.isoformat(), weather_year=int(peak.weather_year), week=int(peak.week), bus_installed_capacity_mw=installed, bus_cf=value / installed if installed > 0 else 0.0, raw_bus_generation_mw=value, scaled_bus_generation_mw=value, scale_factor=1.0, fallback_required=False, distribution_mode="cep_hourly_no_nt_rescaling"))
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("Load-peak schedule is empty")
    result["national_generation_mw"] = result.groupby(["technology", "country", "timestamp"])["scaled_bus_generation_mw"].transform("sum")
    return result


def system_weather_sources(weather_years, peak_schedule, read_load, read_res):
    """Native weather-weight inputs with honest system totals, not country splits.

    Retain source-week boundaries and select the earliest maximum of Load-CEPRES
    within each original window. All point-in-time inputs use these new peaks.
    """
    if not {"Year", "Week", "Week_End", "timestamp"} <= set(peak_schedule):
        raise ValueError("Missing authoritative source peak-calendar columns")
    weather_years = sorted(map(int, weather_years))
    load_rows, res_rows, lookup = [], [], {}
    for weather_year in weather_years:
        calendar = pd.date_range(f"{weather_year}-01-01", f"{weather_year}-12-31 23:00", freq="h", tz="UTC")
        calendar = calendar[~((calendar.month == 2) & (calendar.day == 29))]
        totals = []
        for frame in (read_load(weather_year), *(read_res(technology, weather_year) for technology in TECHNOLOGIES)):
            if len(frame) != 8760 or not np.array_equal(frame["timestep"].to_numpy(), np.arange(1, 8761)):
                raise ValueError("Invalid non-leap hourly weather source")
            values = frame.drop(columns=[column for column in ("timestamp", "timestep") if column in frame]).to_numpy(float)
            if not np.isfinite(values).all() or np.any(values < -1e-3):
                raise ValueError("Invalid load/RES values in weather source")
            totals.append(values.sum(axis=1))
        load_total, res_total = totals[0], np.sum(totals[1:], axis=0)
        stamps = calendar.strftime("%Y-%m-%dT%H:%M:%SZ")
        load_rows.append(pd.DataFrame({"Timestamp": stamps, "CEP_SYSTEM": load_total}))
        res_rows.append(pd.DataFrame({"Timestamp": stamps, "CEP_SYSTEM": res_total}))
        lookup[int(weather_year)] = (load_total, res_total, totals)
    authoritative = peak_schedule[["Year", "Week", "Week_End", "timestamp"]].copy()
    authoritative["_end"] = pd.to_datetime(authoritative["Week_End"], utc=True, errors="raise")
    authoritative = authoritative.sort_values("_end")
    if authoritative["_end"].duplicated().any():
        raise ValueError("Duplicate authoritative source-week boundaries")
    authoritative["_start"] = authoritative["_end"].shift(1)
    authoritative.iloc[0, authoritative.columns.get_loc("_start")] = authoritative.iloc[0]["_end"] - pd.Timedelta(days=7)
    schedule = authoritative.loc[pd.to_numeric(authoritative["Year"], errors="raise").isin(weather_years)].copy()
    if schedule.duplicated(["Year", "Week"]).any():
        raise ValueError("Duplicate authoritative source-week slots")
    for column in ("system_peak_load", "system_peak_gen", "system_peak_resload", "system_peak_won_gen", "system_peak_woff_gen", "system_peak_solar_gen"):
        schedule[column] = 0.0
    load_output, res_output = pd.concat(load_rows, ignore_index=True), pd.concat(res_rows, ignore_index=True)
    calendar = pd.DatetimeIndex(pd.to_datetime(load_output["Timestamp"], utc=True))
    load = np.concatenate([lookup[year][0] for year in weather_years])
    generation = np.concatenate([lookup[year][1] for year in weather_years])
    technologies = [np.concatenate([lookup[year][2][technology] for year in weather_years]) for technology in range(6)]
    for index, row in schedule.iterrows():
        start, end = row["_start"], row["_end"]
        candidates = np.flatnonzero((calendar > start) & (calendar <= end))
        if not len(candidates):
            raise ValueError(f"Empty source-week interval: {row['Year']}/{row['Week']}; its calendar-year partition is outside the selected CEP export")
        # Only the beginning/end of the exported calendar can truncate a week.
        # Internal missing years must never become a partial-week approximation.
        expected = pd.date_range(max(start + pd.Timedelta(hours=1), calendar[0]), min(end, calendar[-1]), freq="h")
        expected = expected[~((expected.month == 2) & (expected.day == 29))]
        if not calendar[candidates].equals(expected):
            raise ValueError(f"Missing hourly coverage in source-week interval: {row['Year']}/{row['Week']}")
        position = candidates[np.argmax((load - generation)[candidates])]
        schedule.loc[index, "timestamp"] = calendar[position].strftime("%Y-%m-%dT%H:%M:%SZ")
        schedule.loc[index, ["system_peak_load", "system_peak_gen", "system_peak_resload", "system_peak_won_gen", "system_peak_woff_gen", "system_peak_solar_gen"]] = [load[position], generation[position], load[position] - generation[position], technologies[4][position], technologies[5][position], sum(item[position] for item in technologies[1:4])]
    return load_output, res_output, schedule.drop(columns=["_start", "_end"])


def sample_load_availability(schedule, buses, read_hourly):
    """Sample unchanged bus loads at CEP residual-load peaks in each source year.

    The peak timestamps come from the CEP system mix, while the underlying
    hourly load and zero-load bus convention remain those of the FCUC loader.
    """
    rows = []
    calendar_years = pd.to_datetime(schedule["timestamp"], utc=True, errors="raise").dt.year
    for calendar_year, slots in schedule.groupby(calendar_years, sort=True):
        hourly = read_hourly(int(calendar_year))
        if len(hourly) != 8760 or not np.array_equal(hourly["timestep"].to_numpy(), np.arange(1, 8761)):
            raise ValueError("Invalid unchanged hourly load partition")
        values = {str(column): hourly[column].to_numpy(float) for column in hourly if column not in ("timestamp", "timestep")}
        for slot in slots.itertuples(index=False):
            position = non_leap_hour_index(pd.Timestamp(slot.timestamp))
            for bus in buses.itertuples(index=False):
                key = str(bus.bus_id)
                # FCUC wide stores omit buses with no load-allocation recipient;
                # FCUC also reindexes these buses to zero load.
                value = float(values[key][position]) if key in values else 0.0
                if not np.isfinite(value) or value < -1e-3:
                    raise ValueError(f"Invalid normal load at CEP peak: {key}")
                rows.append(dict(country=str(bus.country), country_model=str(bus.country), bus=key, timestamp=slot.timestamp, weather_year=int(slot.Year), week=int(slot.Week), allocated_load_mw=max(value, 0.0), allocation_rule="unchanged_normal_hourly_at_cep_residual_peak"))
    frame = pd.DataFrame(rows)
    frame["national_peak_load_mw"] = frame.groupby(["country", "timestamp"])["allocated_load_mw"].transform("sum")
    return frame


def resample_other_availability(template, schedule, read_factor):
    """Keep normal Other capacities/profiles; resample specific-timestamp rows."""
    if set(template["temporal_resolution"].astype(str)) != {"specific_timestamp"}:
        raise ValueError("Other point-in-time resampling requires specific_timestamp inputs")
    basis = template.sort_values(["weather_year", "week"]).drop_duplicates(["country", "bus_id", "technology"])
    factors = {technology: read_factor(str(technology)) for technology in basis["technology"].unique()}
    for technology, frame in factors.items():
        if len(frame) != 8760 or not np.array_equal(frame["timestep"].to_numpy(), np.arange(1, 8761)):
            raise ValueError(f"Invalid Other hourly factor partition: {technology}")
    rows = []
    for slot in schedule.itertuples(index=False):
        position = non_leap_hour_index(pd.Timestamp(slot.timestamp))
        for original in basis.to_dict("records"):
            row = dict(original)
            frame = factors[original["technology"]]
            bus = str(original["bus_id"])
            if bus not in frame:
                raise ValueError(f"Missing Other hourly factor for bus {bus}")
            factor = float(frame.iloc[position][bus])
            if not np.isfinite(factor) or not 0 <= factor <= 1 + 1e-6:
                raise ValueError("Invalid unchanged Other availability factor")
            row.update(weather_year=int(slot.Year), week=int(slot.Week)-1, peak_week=int(slot.Week), peak_timestamp=slot.timestamp, peak_timestep=position+1, availability_factor=factor, available_capacity_mw=float(original["bus_capacity_mw"])*factor, profile_hours=1)
            if "ref_year" in row:
                period_start = pd.Timestamp(year=int(row["ref_year"]), month=1, day=1) + pd.Timedelta(days=7*(int(slot.Week)-1))
                period_end = min(period_start + pd.Timedelta(days=6), pd.Timestamp(year=int(row["ref_year"]), month=12, day=31))
                row.update(period_start_date=period_start.strftime("%Y-%m-%d"), period_end_date=period_end.strftime("%Y-%m-%d"), hours_in_period=int((period_end-period_start).days+1)*24)
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame["country_available_capacity_mw_at_timestamp"] = frame.groupby(["country", "technology", "weather_year", "week"])["available_capacity_mw"].transform("sum")
    return frame


def _plan(config_path, destination_root, static_source_root, years, profiles, cep_audit_path):
    """Resolve a complete staging plan without creating directories or running jobs.

    CEP capacity/export evidence and unchanged operational inputs are tracked
    separately. Derived weather reductions are regenerated from actual CEP MW;
    copying normal-variant reductions would use the wrong residual-load peaks.
    """
    settings = load_settings(config_path)
    project = Path(settings["project_root"]).resolve()
    exported = export_project_root(settings).resolve()
    destination = Path(destination_root).resolve()
    static = Path(static_source_root).resolve()
    prepared = year_path(settings, "input_root").resolve()
    if overlaps_project_inputs(destination, project) or any(
            destination == source or destination in source.parents or source in destination.parents
            for source in (exported, static, prepared)):
        raise ValueError("Destination must be isolated from the project and static source trees")
    years = list(dict.fromkeys(int(year) for year in years))
    profiles = list(dict.fromkeys(profiles))
    if not years or set(years) - {2030, 2040} or not profiles or set(profiles) - set(PROFILES):
        raise ValueError("Select CEP horizons 2030/2040 and supported maintenance profiles")
    if not static.is_dir():
        raise FileNotFoundError(f"Missing static source root: {static}")
    if cep_audit_path is None:
        raise ValueError("An explicit passed CEP export audit (--cep-audit) is required")
    audit_path = Path(cep_audit_path).resolve()
    audit = _json(audit_path)
    if audit.get("status") != "passed":
        raise ValueError("CEP export audit has not passed")
    if Path(audit.get("config", "")).resolve() != Path(config_path).resolve():
        raise ValueError("CEP audit belongs to another configuration")
    if audit.get("config_sha256") and audit["config_sha256"] != sha256(Path(config_path)):
        raise ValueError("CEP audit configuration hash is stale")
    audit_sources = set()
    for checked in audit.get("checked_files", []):
        checked_path = Path(checked["path"])
        if not checked_path.is_file() or sha256(checked_path) != checked["sha256"]:
            raise ValueError(f"CEP audited source changed: {checked_path}")
        audit_sources.add(checked_path.resolve())
    case = settings["network_case"]
    suffix = settings["variant_suffix"]
    copies, sources, year_data = {}, {Path(config_path).resolve(), audit_path, *audit_sources}, {}
    for year in years:
        result_root = output_dir(settings, year)
        manifest_path, objective_path = result_root / "manifest.json", result_root / "objective.json"
        manifest, objective = _json(manifest_path), _json(objective_path)
        if manifest.get("network_case") != case or int(manifest.get("target_year", -1)) != year or objective.get("status") != 2 or manifest.get("objective", {}).get("status") != 2:
            raise ValueError(f"CEP {year} is incomplete or not optimal")
        if audit.get("horizons", {}).get(str(year), {}).get("status") != 2:
            raise ValueError(f"CEP audit does not verify optimal horizon {year}")
        if Path(manifest.get("config_path", "")).resolve() != Path(config_path).resolve():
            raise ValueError(f"CEP {year} belongs to another configuration")
        sources.update((manifest_path, objective_path))
        required = {}
        for domain, patterns in REQUIRED.items():
            source_root = exported if domain in CEP_DOMAINS else project
            source_case = (variant_domain_dir(settings, domain, year) if domain in CEP_DOMAINS else
                           source_root / domain / f"target_year_{year}" / case)
            required[domain] = {pattern.format(year=year): _unique(source_case, pattern.format(year=year)) for pattern in patterns}
            for source in source_case.rglob("*"):
                relative = source.relative_to(source_case)
                if source.is_file() and _active(relative) and source.name not in REGENERATED and not _derived_manifest(source):
                    target = Path(domain) / f"target_year_{year}" / case / relative
                    copies[target] = source
            if domain == "powerplants":
                parameters = export_domain_root(settings, domain) / f"thermal_parameters_{year}_consolidated.csv"
                if not parameters.is_file():
                    raise FileNotFoundError(parameters)
                copies[Path(domain) / parameters.name] = parameters
        expand_thermal_groups(read_table(required["powerplants"]["thermal_groups.csv"]))
        normal_ts = year_path(settings, "normal.timeseries_root", year)
        ts_root = variant_timeseries_root(settings, year)
        from planning.audit_cep_export import load_export_metadata
        ts_manifest, ts_manifest_path = load_export_metadata(
            ts_root / f"cep_manifest_{year}.json", ts_root / "manifest.json", "cep_exports", str(year))
        weather_years = list(map(int, ts_manifest.get("weather_years", [])))
        if ts_manifest.get("target_year") != year or ts_manifest.get("network_case") != case or ts_manifest.get("source") != "planning_cep" or not weather_years or len(weather_years) != len(set(weather_years)):
            raise ValueError(f"Invalid CEP hourly export manifest for {year}")
        peaks = read_table(required["load"][REQUIRED["load"][0]])
        normal_weather = set(pd.to_numeric(peaks["weather_year"], errors="raise").astype(int))
        # Normal FCUC inputs can cover more years than the certified CEP export.
        # Select the declared export horizon, never the accidental intersection.
        selected_weather = list(map(int, audit.get("export_weather_years", weather_years)))
        if not selected_weather or len(selected_weather) != len(set(selected_weather)):
            raise ValueError(f"Invalid audited export weather-year selection for {year}")
        needed_weather = set(selected_weather)
        if not needed_weather <= set(weather_years):
            raise ValueError(f"CEP hourly store lacks selected weather years: {sorted(needed_weather - set(weather_years))}")
        if not needed_weather <= normal_weather:
            raise ValueError(f"Normal load peaks lack selected weather years: {sorted(needed_weather - normal_weather)}")
        partitions = {}
        for weather_year in sorted(needed_weather):
            for technology in TECHNOLOGIES:
                path = ts_root / f"hourly/res/target_year={year}/network_case={case}/technology={technology}/weather_year={weather_year}/data.parquet"
                if not parquet_source(path)[0].is_file() or partition_rows(path) != 8760:
                    raise ValueError(f"Missing/incomplete CEP hourly partition: {path}")
                partitions[(technology, weather_year)] = path
        load_partitions = {}
        for weather_year in sorted(needed_weather):
            path = normal_ts / f"hourly/load/target_year={year}/network_case={case}/weather_year={weather_year}/data.parquet"
            if not parquet_source(path)[0].is_file() or partition_rows(path) != 8760:
                raise ValueError(f"Missing/incomplete unchanged hourly load: {path}")
            load_partitions[weather_year] = path
        peak_schedule = Path(settings["data_root"]) / f"residual_load/tyndp2024/res_load_system_peak_wide_{year}_tyndp2024.csv"
        if not peak_schedule.is_file():
            raise FileNotFoundError(peak_schedule)
        schedule_weather = set(pd.to_numeric(read_table(peak_schedule)["Year"], errors="raise").astype(int))
        if not needed_weather <= schedule_weather:
            raise ValueError(f"Normal peak calendar lacks selected weather years: {sorted(needed_weather - schedule_weather)}")
        other_partitions = {}
        normal_manifest_path = normal_ts / "manifest.json"
        normal_manifest = _json(normal_manifest_path)
        for kind in ("other_res", "other_nonres"):
            weekly = read_table(required["powerplants"][f"{kind}_availability_country_bus_weekly.csv"])
            modes = set(weekly["temporal_resolution"].astype(str))
            if modes == {"specific_timestamp"}:
                mapping = normal_manifest.get("other_technology_partitions", {}).get(kind, {}).get(f"{year}/{case}", {})
                other_partitions[kind] = {}
                for technology in weekly["technology"].astype(str).unique():
                    if technology not in mapping:
                        raise ValueError(f"Normal hourly manifest lacks {kind}/{technology}")
                    path = normal_ts / f"hourly/{kind}_availability/target_year={year}/network_case={case}/technology={mapping[technology]}/data.parquet"
                    if not parquet_source(path)[0].is_file() or partition_rows(path) != 8760:
                        raise ValueError(f"Missing unchanged Other hourly source: {path}")
                    other_partitions[kind][technology] = path
            elif modes != {"weekly_mean"} and modes != {"weekly"}:
                raise ValueError(f"Unknown/mixed Other temporal aggregation: {kind}/{modes}")
        sources.update((ts_manifest_path, peak_schedule, normal_manifest_path,
                        *partitions.values(), *load_partitions.values()))
        if (ts_root / "manifest.json").is_file():
            sources.add(ts_root / "manifest.json")
        sources.update(path for mapping in other_partitions.values() for path in mapping.values())
        selection = dict(source="cep_audit.export_weather_years" if "export_weather_years" in audit else "cep_hourly_manifest.weather_years",
                         selected_weather_years=sorted(needed_weather), normal_peak_weather_years=sorted(normal_weather),
                         excluded_normal_peak_weather_years=sorted(normal_weather - needed_weather))
        year_data[year] = dict(required=required, partitions=partitions, load_partitions=load_partitions, other_partitions=other_partitions, peak_schedule=peak_schedule, weather_years=sorted(needed_weather), weather_selection=selection)
    for source in static.iterdir():
        if source.is_file() and source.suffix.lower() in (".csv", ".json") and source.name not in (MANIFEST_NAME, "input_family_manifest.json") and not _derived_manifest(source):
            copies[Path(source.name)] = source
    country_map = project / "country_reductions.csv"
    if country_map.is_file():
        copies[Path(country_map.name)] = country_map
    sources.update(copies.values())
    sources = {parquet_source(path)[0] if path.suffix == ".parquet" else path for path in sources}
    return settings, copies, sources, year_data


def inspect_inputs(config_path, destination_root, *, static_source_root, years=(2030, 2040), profiles=PROFILES, cep_audit_path=None) -> dict:
    """Read-only readiness check; incomplete/running CEP exports return not_ready."""
    try:
        settings, copies, sources, data = _plan(config_path, destination_root, static_source_root, years, profiles, cep_audit_path)
        return dict(status="ready", ready=True, source_variant="cep", case_name=settings["network_case"], years=list(data), profiles=list(profiles), config_path=str(Path(config_path).resolve()), source_project_root=str(Path(settings["project_root"]).resolve()), static_source_root=str(Path(static_source_root).resolve()), destination_root=str(Path(destination_root).resolve()), files_to_copy=len(copies), hourly_partitions=sum(len(item["partitions"]) for item in data.values()), sources=sorted(map(str, sources)), errors=[])
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(status="not_ready", ready=False, source_variant="cep", errors=[str(error)])


def prepare_inputs(config_path, destination_root, *, static_source_root, years=(2030, 2040), profiles=PROFILES, cep_audit_path=None) -> dict:
    """Build a fresh canonical family and publish it only after source verification.

    Work first in a sibling staging directory. Each copied/generated file is
    recorded with its role and checksum; sources are rehashed before the final
    rename. Existing nonempty destinations are refused, and interrupted staging
    is retained for diagnosis instead of being merged into a future run.
    """
    destination = Path(destination_root).resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError(f"Refusing to merge with an existing input tree: {destination}")
    settings, copies, sources, data = _plan(config_path, destination, static_source_root, years, profiles, cep_audit_path)
    source_records = [dict(path=str(path), sha256=sha256(path)) for path in sorted(sources)]
    staging = destination.with_name(destination.name + ".staging-" + uuid.uuid4().hex)
    staging.mkdir(parents=True, exist_ok=False)
    files, crosswalks, filtered_weather_tables = [], {}, []

    def record(target, source, role):
        files.append(dict(relative_path=target.as_posix(), sha256=sha256(staging / target), source=str(source) if source else None, role=role))

    for target, source in sorted(copies.items()):
        if target.name == REQUIRED["load"][0] or any(source == item["required"]["powerplants"][f"{kind}_availability_country_bus_weekly.csv"] for item in data.values() for kind in item["other_partitions"]):
            continue
        output = staging / target
        output.parent.mkdir(parents=True, exist_ok=True)
        domain = target.parts[0]
        target_year = next((year for year in data if f"target_year_{year}" in target.parts), None)
        if target_year is not None and source.suffix.lower() == ".csv" and "weather_year" in read_table(source, nrows=0):
            table = read_table(source)
            source_years = pd.to_numeric(table["weather_year"], errors="raise").astype(int)
            selected = table.loc[source_years.isin(data[target_year]["weather_years"])]
            if not table.empty and selected.empty:
                raise ValueError(f"No selected weather years in staged table: {source}")
            if len(selected) != len(table):
                with source.open(encoding="utf-8-sig") as handle:
                    header = handle.readline()
                separator = ";" if header.count(";") >= header.count(",") else ","
                selected.to_csv(output, sep=separator, index=False)
                filtered_weather_tables.append(dict(relative_path=target.as_posix(), source_rows=len(table), rows=len(selected)))
                record(target, source, "selected_export_weather_years")
                continue
        shutil.copy2(source, output)
        if sha256(source) != sha256(output):
            raise OSError(f"Source changed or copy verification failed: {source}")
        record(target, source, "cep_export" if domain in CEP_DOMAINS else "unchanged_normal")
    case = settings["network_case"]
    weather_files = []
    for year, item in data.items():
        required = item["required"]
        groups_path = required["powerplants"]["thermal_groups.csv"]
        units, crosswalk = expand_thermal_groups(read_table(groups_path))
        bus_table = read_table(required["grid"]["buses.csv"])
        if not set(units["bus_id"].astype(str)) <= set(bus_table["bus_id"].astype(str)):
            raise ValueError(f"CEP thermal units reference unknown grid buses: {year}")
        for name, table in (("thermal_units.csv", units), ("thermal_unit_crosswalk.csv", crosswalk)):
            target = Path("powerplants") / f"target_year_{year}" / case / "thermal" / name
            (staging / target).parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(staging / target, sep=";", index=False)
            record(target, groups_path, "generated_cep_thermal")
            if name == "thermal_unit_crosswalk.csv":
                crosswalks[str(year)] = target.as_posix()
        load, generation, schedule = system_weather_sources(
            item["weather_years"], read_table(item["peak_schedule"]),
            lambda weather_year: read_parquet_partition(item["load_partitions"][weather_year]),
            lambda technology, weather_year: read_parquet_partition(item["partitions"][(technology, weather_year)]),
        )
        peaks = sample_load_availability(schedule, bus_table, lambda weather_year: read_parquet_partition(item["load_partitions"][weather_year]))
        target = Path("load") / f"target_year_{year}" / case / REQUIRED["load"][0]
        (staging / target).parent.mkdir(parents=True, exist_ok=True)
        peaks.to_csv(staging / target, index=False)
        record(target, None, "normal_hourly_load_resampled_at_cep_peak")
        capacities = read_table(required["renewables"]["res_capacity_bus.csv"])
        availability = sample_res_availability(peaks, capacities, bus_table, lambda technology, weather_year: read_parquet_partition(item["partitions"][(technology, weather_year)]))
        target = Path("renewables") / f"target_year_{year}" / case / "disaggregated_res_country_bus.csv"
        (staging / target).parent.mkdir(parents=True, exist_ok=True)
        availability.to_csv(staging / target, index=False)
        record(target, None, "generated_cep_hourly_res")
        for kind, mapping in item["other_partitions"].items():
            source = required["powerplants"][f"{kind}_availability_country_bus_weekly.csv"]
            table = resample_other_availability(read_table(source), schedule, lambda technology: read_parquet_partition(mapping[technology]))
            target = next(relative for relative, original in copies.items() if original == source)
            table.to_csv(staging / target, sep=";", index=False)
            record(target, source, "normal_other_profile_resampled_at_cep_peak")
        for domain, stem, frame in (("load", "load_hourly_wide", load), ("res", "res_hourly_wide", generation), ("residual_load", "res_load_system_peak_wide", schedule)):
            relative = Path(domain) / "tyndp2024" / f"{stem}_{year}_tyndp2024.csv"
            target = Path("weather_source") / relative
            (staging / target).parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(staging / target, sep=";", index=False)
            record(target, None, "generated_cep_system_weather")
            weather_files.append(dict(relative_path=relative.as_posix(), sha256=sha256(staging / target)))
    weather_manifest = dict(schema_version=1, source_variant="cep", representation="system_totals", system_column="CEP_SYSTEM", target_years=list(data), files=weather_files, load_source="unchanged normal FCUC hourly bus load", res_source="sum of actual CEP exported hourly MW for pv,pv_rooftop,csp,onwind,offwind", peak_schedule="unchanged Week_End windows; earliest argmax(normal load - CEP RES); no extra H2 demand; all point-in-time domains sampled at the new peak")
    weather_manifest["weather_selection"] = {str(year): item["weather_selection"] for year, item in data.items()}
    weather_target = Path("weather_source/cep_weather_source_manifest.json")
    (staging / weather_target).write_text(json.dumps(weather_manifest, indent=2), encoding="utf-8")
    record(weather_target, None, "generated_cep_system_weather_manifest")
    for item in source_records:
        if sha256(Path(item["path"])) != item["sha256"]:
            raise OSError(f"Source changed during preparation: {item['path']}")
    manifest = dict(schema_version=1, status="prepared", ready=True, source_variant="cep", input_family="fcrucopf_cep", created_at_utc=datetime.now(timezone.utc).isoformat(), config_path=str(Path(config_path).resolve()), config_sha256=sha256(Path(config_path)), source_project_root=str(Path(settings["project_root"]).resolve()), static_source_root=str(Path(static_source_root).resolve()), destination_root=str(destination), cep_audit_path=str(Path(cep_audit_path).resolve()), cep_audit_sha256=sha256(Path(cep_audit_path)), case_name=case, years=list(data), profiles=list(profiles), files=files, source_files=source_records, thermal_unit_crosswalks=crosswalks, excluded_derived_manifest_patterns=["availability_weekly*manifest*.json"], weather_data_root=str(destination / "weather_source"), unchanged_domains=["hydro", "dsr", "transmission", "other_res_capacities", "other_nonres_capacities"], res_method="Exact CEP exported MW at new CEP residual-load peak; no NT rescaling", peak_method="earliest argmax(normal load minus CEP RES) in original Week_End windows", resampled_normal_profiles=["load", "other_res", "other_nonres"], thermal_method="Native FCUC group IDs; N=round(n_units) equal machines, capacity=group total/N")
    manifest["source_export_root"] = str(export_project_root(settings).resolve())
    manifest["weather_selection"] = weather_manifest["weather_selection"]
    manifest["filtered_weather_tables"] = filtered_weather_tables
    manifest["export_timeseries_roots"] = {str(year): str(variant_timeseries_root(settings, year).resolve()) for year in data}
    # Paper networks use a maintenance input tree while national metadata can
    # remain in the OPF tree. Preserve these explicit overrides for FRS handoff.
    manifest["source_normal_metadata"] = {
        str(year): {
            "country_reductions": str(year_path(settings, "normal.country_reductions", year).resolve()),
            "reserve_requirements": str((year_path(settings, "normal.frequency_reserve_root", year)
                                         / f"target_year_{year}" / f"frequency_reserves_{year}_tyndp2024.csv").resolve()),
        }
        for year in data
    }
    (staging / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (staging / "input_family_manifest.json").write_text(json.dumps(dict(schema_version=1, input_family="fcrucopf_cep", source_variant="cep", case_name=case, years=list(data), source_manifest=MANIFEST_NAME), indent=2), encoding="utf-8")
    if destination.exists():
        destination.rmdir()  # Only the already-checked empty directory is removed.
    staging.replace(destination)
    return manifest


def validate_prepared_inputs(config_path, destination_root, *, static_source_root, years=(2030, 2040), profiles=PROFILES, cep_audit_path=None) -> dict:
    """Read-only verification; extra weather-reduction/runner files are permitted."""
    try:
        manifest = relocated_cep_metadata(_json(Path(destination_root) / MANIFEST_NAME))
        if manifest.get("status") != "prepared" or manifest.get("source_variant") != "cep":
            raise ValueError("Not a prepared CEP maintenance input family")
        expected = dict(config_path=str(Path(config_path).resolve()), static_source_root=str(Path(static_source_root).resolve()), destination_root=str(Path(destination_root).resolve()), years=list(years), profiles=list(profiles), cep_audit_path=str(Path(cep_audit_path).resolve()) if cep_audit_path else None)
        for name, value in expected.items():
            if manifest.get(name) != value:
                raise ValueError(f"Prepared family differs: {name}")
        for record in manifest["files"]:
            relative = Path(record["relative_path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe manifest relative path")
            path = Path(destination_root) / relative
            if not path.is_file() or sha256(path) != record["sha256"]:
                raise ValueError(f"Prepared file changed or missing: {path}")
        for record in manifest["source_files"]:
            path = Path(record["path"])
            if not path.is_file() or sha256(path) != record["sha256"]:
                raise ValueError(f"CEP/normal source changed after staging: {path}")
        # Detect ambiguity from stale duplicate files added after preparation.
        for year in years:
            for domain, patterns in REQUIRED.items():
                case_root = Path(destination_root) / domain / f"target_year_{year}" / manifest["case_name"]
                for pattern in patterns:
                    _unique(case_root, pattern.format(year=year))
            _unique(Path(destination_root) / "renewables" / f"target_year_{year}" / manifest["case_name"], "disaggregated_res_country_bus.csv")
            _unique(Path(destination_root) / "powerplants" / f"target_year_{year}" / manifest["case_name"], "thermal_units.csv")
        return dict(status="ready", ready=True, source_variant="cep", manifest_path=str(Path(destination_root) / MANIFEST_NAME), manifest_sha256=sha256(Path(destination_root) / MANIFEST_NAME), errors=[])
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(status="not_ready", ready=False, source_variant="cep", errors=[str(error)])


def main(argv=None):
    """Check, stage or revalidate an input family; default to read-only inspection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--destination-root", type=Path, required=True)
    parser.add_argument("--static-source-root", type=Path, required=True)
    parser.add_argument("--cep-audit", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", default=[2030, 2040])
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", default=list(PROFILES))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Create a new isolated input tree (default: read-only check)")
    mode.add_argument("--validate-prepared", action="store_true")
    args = parser.parse_args(argv)
    function = prepare_inputs if args.prepare else validate_prepared_inputs if args.validate_prepared else inspect_inputs
    report = function(args.config, args.destination_root, static_source_root=args.static_source_root, years=args.years, profiles=args.profiles, cep_audit_path=args.cep_audit)
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
