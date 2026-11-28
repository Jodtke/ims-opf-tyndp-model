"""Prepare national TYNDP RES at shared weekly system residual-load peaks.

The explicit rebuild mode refreshes legacy load/RES/peak tables from corrected
raw sources. Existing tables supply country scope and week boundaries only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from renewables.res_common import res_cell_weight_arrays
from timeseries.export_tyndp2024_timeseries import (
    load_h2_source_profiles,
    load_source_demand,
    source_res_generation,
)
from tyndp_common.constants import TYNDP_TARGET_YEARS, WEATHER_YEARS
from tyndp_common.countries import normalize_source_country
from tyndp_common.fileio import detect_delimiter
from tyndp_common.settings import DATA_ROOT, PROJECT_ROOT
from tyndp_common.sources import ITALIAN_PV_POLICY, italian_pv_identity, italian_pv_path, pecd_calendar_provenance

LOG = logging.getLogger("prepare_tyndp2024_country_res")
DEFAULT_DATA_ROOT = DATA_ROOT
DEFAULT_PROJECT_ROOT = PROJECT_ROOT
# The legacy study has 36 load countries and these three all-zero rows in its
# 39-country peak tables. Raw TYNDP profiles may exist for them (including H2
# without an electrolyser efficiency); their presence must not expand scope.
# If a country is explicitly added to load-wide, normal source checks apply.
LEGACY_ZERO_PLACEHOLDERS = frozenset({"CY", "MT", "XK"})
# Utility PV deliberately does not reuse the former `solar_gen` column, which
# held utility plus rooftop PV, so stale long CSVs fail instead of being misread.
GENERATION_COLUMNS = {
    "pv": "solar_utility_gen",
    "pv_rooftop": "solar_rooftop_gen",
    "csp": "solar_thermal_gen",
    "onwind": "wind_onshore_gen",
    "offwind": "wind_offshore_gen",
}


def calibrate_annual_pv(raw: np.ndarray, capacities: np.ndarray, energy_mwh: float):
    """Fit one annual multiplier with per-bus caps and exact night-time zeros.

    The monotone equation sum(min(alpha * raw[t,b], capacity[b])) = PECD energy
    is solved by bisection. No energy is dropped by clipping afterwards. An
    unattainable target is an input error, never permission to generate at night.
    All rows represent one hour; raw and capacity use MW, the target uses MWh.
    """
    raw, capacities = np.asarray(raw, float), np.asarray(capacities, float)
    if (raw.ndim != 2 or capacities.shape != (raw.shape[1],)
            or not np.isfinite(raw).all() or not np.isfinite(capacities).all()
            or np.any(raw < 0) or np.any(capacities < 0)
            or not np.isfinite(energy_mwh) or energy_mwh < 0):
        raise ValueError("Invalid annual PV calibration inputs")
    ceiling = np.where(raw > 0, capacities[None, :], 0.)
    maximum = float(ceiling.sum())
    tolerance = max(1e-6, energy_mwh * 1e-12)
    if energy_mwh > maximum + tolerance:
        raise ValueError(f"PECD PV energy {energy_mwh} MWh exceeds daylight capacity ceiling {maximum} MWh")
    if energy_mwh == 0:
        return np.zeros_like(raw), 0.
    if energy_mwh >= maximum:
        return ceiling, None
    lo, hi = 0., 1.
    while np.minimum(hi * raw, capacities).sum() < energy_mwh:
        hi *= 2
        if not np.isfinite(hi):
            raise ValueError("Annual PV calibration multiplier overflow")
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.minimum(mid * raw, capacities).sum() < energy_mwh:
            lo = mid
        else:
            hi = mid
    alpha = (lo + hi) / 2
    result = np.minimum(alpha * raw, capacities)
    if abs(float(result.sum()) - energy_mwh) > tolerance:
        raise ValueError("Annual PV calibration did not preserve PECD energy")
    return result, alpha


def prepare_italian_pv(*, data_root: Path, project_root: Path, target_year: int,
                       weather_years: list[int], network_case: str, weather_root: Path):
    """Freeze a documented national chronology using the supplied AC-grid siting.

    This is an explicit methodological replacement, not a claimed timestamp
    repair. One reference allocation keeps national weather selection independent
    of the network case later being solved. Other countries, wind and CSP retain
    their original source profiles. Only PV and rooftop PV are calibrated.
    """
    if target_year not in (2030, 2040):
        raise ValueError("Italian PV correction is currently defined for 2030 and 2040")
    years = sorted(set(map(int, weather_years)))
    original = source_res_generation(data_root, target_year, years,
                                     apply_italian_pv=False, countries={"IT"})["IT"]
    base = (project_root / "renewables" / f"target_year_{target_year}" / network_case
            / "res_corine_luisa_wdpa_onoff_acdc" / "res_bus_cap_preprocessed")
    lookup = pd.read_csv(base / "res_bus_lookup.csv").sort_values("bus_index")
    capacity = pd.read_csv(base / "res_capacity_bus.csv")
    if lookup.bus_index.tolist() != list(range(len(lookup))):
        raise ValueError("Reference PV lookup must have contiguous bus indices")
    italian = lookup.loc[lookup.country.eq("IT"), "bus_index"].to_numpy(int)
    if len(italian) == 0:
        raise ValueError("No Italian AC buses in PV reference allocation")
    weights, caps = {}, {}
    with xr.open_dataset(base / "res_capacity_cells.nc") as cells:
        x, y = cells.x.values.copy(), cells.y.values.copy()
        for tech in ("pv", "pv_rooftop"):
            rows, cols, buses, values = res_cell_weight_arrays(
                cells, tech, "onshore_bus_index", f"{tech}_scenario_capacity_mw")
            use = np.isin(buses, italian)
            weights[tech] = sp.csr_matrix((values[use], (rows[use] * len(x) + cols[use], buses[use])),
                                          shape=(len(y) * len(x), len(lookup)))[:, italian]
            selected = capacity.loc[capacity.technology.eq(tech)].merge(lookup[["bus_id", "bus_index"]], on="bus_id")
            caps[tech] = selected.groupby("bus_index").scenario_capacity_mw.sum().reindex(italian, fill_value=0).to_numpy(float)
    # Read only the Italian footprint, including explicit brownfield proxy cells.
    # Cropping before backend loading avoids decompressing all European PV cells.
    active = np.unique(np.concatenate([matrix.nonzero()[0] for matrix in weights.values()]))
    if len(active) == 0:
        raise ValueError("No Italian PV raster support")
    r0, r1 = int((active // len(x)).min()), int((active // len(x)).max()) + 1
    c0, c1 = int((active % len(x)).min()), int((active % len(x)).max()) + 1
    subset = (np.arange(r0, r1)[:, None] * len(x) + np.arange(c0, c1)[None, :]).ravel()
    weights = {tech: matrix[subset] for tech, matrix in weights.items()}
    source_paths = [base / name for name in ("res_capacity_cells.nc", "res_capacity_bus.csv", "res_bus_lookup.csv")]
    source_paths += list((data_root / "raw/res/tyndp2024" / str(target_year)).glob("tyndp2024_res_IT*.csv"))
    source_paths += [data_root / "raw/res/tyndp2024" / f"solar_power_{target_year}_tyndp2024.csv"]
    output = {tech: [] for tech in weights}
    nodal_output = {tech: [] for tech in weights}
    annual, lag_audit = [], []
    for index, year in enumerate(years):
        path = weather_root / "pv" / f"pv_cf_{year}.nc"
        source_paths.append(path)
        raw = {tech: np.zeros((8760, len(italian))) for tech in weights}
        with xr.open_dataset(path) as dataset:
            if not np.array_equal(x, dataset.x) or not np.array_equal(y, dataset.y):
                raise ValueError(f"PV weather and reference raster differ: {path}")
            stamps = pd.DatetimeIndex(dataset.time.values)
            expected = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
            if not stamps.equals(expected):
                raise ValueError(f"PV source is not a complete chronological calendar year: {path}")
            keep = ~((stamps.month == 2) & (stamps.day == 29))
            offset = 0
            for start in range(0, len(stamps), 1752):
                stop = min(start + 1752, len(stamps))
                # Slice the backend before transpose to avoid rereading full years.
                block = dataset.cf.isel(time=slice(start, stop), y=slice(r0, r1), x=slice(c0, c1)).transpose("time", "y", "x").values
                flat = np.asarray(block).reshape(stop - start, -1)[keep[start:stop]]
                for tech, matrix in weights.items():
                    active = np.unique(matrix.nonzero()[0])
                    if not np.isfinite(flat[:, active]).all():
                        raise ValueError(f"Missing Italian PV weather cells: {path}/{tech}")
                    raw[tech][offset:offset + len(flat)] = np.nan_to_num(flat) @ matrix
                offset += len(flat)
        for tech in weights:
            target = float(original[tech][index].sum())
            calibrated, alpha = calibrate_annual_pv(raw[tech], caps[tech], target)
            output[tech].append(calibrated.sum(axis=1))
            nodal_output[tech].append(calibrated.astype(np.float32))
            annual.append(dict(weather_year=year, technology=tech, pecd_energy_mwh=target,
                               atlite_energy_mwh=float(raw[tech].sum()), calibrated_energy_mwh=float(calibrated.sum()),
                               alpha=alpha, installed_capacity_mw=float(caps[tech].sum()),
                               capacity_excess_mw=float(np.maximum(calibrated-caps[tech], 0).max(initial=0)),
                               zero_profile_generation_mw=float(calibrated[raw[tech] == 0].max(initial=0))))
        # Lag diagnostics use actual overlapping hours, never circular year wraps.
        # Better correlation does not establish the source's timestamp convention.
        months = stamps[keep].month.to_numpy()
        reference = raw["pv"].sum(axis=1)
        pecd = original["pv"][index]
        for month in range(1, 13):
            scores = {}
            for lag in range(-2, 3):
                positions = np.flatnonzero((months == month) & (np.arange(8760) + lag >= 0) & (np.arange(8760) + lag < 8760))
                left, right = pecd[positions], reference[positions + lag]
                scores[str(lag)] = float(np.corrcoef(left, right)[0, 1]) if left.std() > 0 and right.std() > 0 else None
            lag_audit.append(dict(weather_year=year, month=month, correlation= scores))
        LOG.info("Italian PV calibrated %s/%s: %s", target_year, year, annual[-2:])
    path = italian_pv_path(data_root, target_year)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, weather_years=np.array(years),
                            bus_ids=lookup.set_index("bus_index").loc[italian, "bus_id"].astype(str).to_numpy(dtype=str),
                            **{tech: np.stack(values) for tech, values in output.items()},
                            **{tech + "_bus": np.stack(values) for tech, values in nodal_output.items()})
    with temporary.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    metadata = dict(status="complete", policy=ITALIAN_PV_POLICY, target_year=target_year, weather_years=years,
                    created_at_utc=datetime.now(timezone.utc).isoformat(), sha256=digest,
                    reference_network_case=network_case, sources=[dict(path=str(p), size=p.stat().st_size,
                    mtime_ns=p.stat().st_mtime_ns) for p in source_paths], annual_calibration=annual, monthly_lag_audit=lag_audit,
                    time_shift_hours=0, timestamp_evidence="Original PECD edition 2023.2 and TimeFormat define Date/Hour 1-24, but not an unambiguous interval/timezone; no shift proven",
                    method="sum_b min(alpha_year_technology * Atlite_generation_hour_bus, installed_capacity_bus)",
                    calendar="actual Atlite timestamps, February 29 omitted; PECD annual targets include approved December 30 repeat")
    temporary.replace(path)
    temporary_manifest = path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    temporary_manifest.replace(path.with_suffix(".json"))
    italian_pv_identity(path)
    LOG.info("published Italian PV chronology %s", path)


def non_leap_hour_index(timestamp: pd.Timestamp) -> int:
    ts = pd.Timestamp(timestamp).tz_localize(None)
    if ts.month == 2 and ts.day == 29:
        raise ValueError(f"Peak timestamp falls on unsupported leap day: {timestamp}")
    reference = pd.Timestamp(year=2001, month=ts.month, day=ts.day, hour=ts.hour)
    index = int((reference - pd.Timestamp(year=2001, month=1, day=1)).total_seconds() // 3600)
    if not 0 <= index < 8760:
        raise ValueError(f"Peak timestamp outside non-leap profile: {timestamp}")
    return index


def source_calendar(weather_years: list[int]) -> pd.DatetimeIndex:
    """Return complete physical source years, omitting February 29 only."""
    years = sorted(set(map(int, weather_years)))
    if not years or years != list(range(years[0], years[-1] + 1)):
        raise ValueError("Rebuilding requires a contiguous non-empty source-year range")
    calendar = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31 23:00", freq="h", tz="UTC")
    return calendar[~((calendar.month == 2) & (calendar.day == 29))]


def country_scope(load_columns: list[str], country_calendar: pd.DataFrame):
    """Share the active-country/zero-placeholder rules across hourly and peak data."""
    countries = country_calendar[["Country", "Country_raw"]].drop_duplicates()
    if countries.Country.duplicated().any():
        raise ValueError("Country calendar contains ambiguous source-country labels")
    source_names = {str(row.Country): normalize_source_country(row.Country_raw, "") for row in countries.itertuples()}
    if not all(source_names.values()) or len(set(source_names.values())) != len(source_names):
        raise ValueError("Country calendar contains empty or overlapping source countries")
    if len(set(load_columns)) != len(load_columns) or not set(load_columns) <= set(source_names):
        raise ValueError("Load-wide country scope is duplicated or incompatible with the peak scope")
    placeholders = {country: source for country, source in source_names.items() if country not in load_columns}
    unexpected = sorted(country for country, source in placeholders.items() if source not in LEGACY_ZERO_PLACEHOLDERS)
    if unexpected:
        raise ValueError(f"Unrecognised peak countries outside the active load-wide scope: {unexpected}")
    return countries, source_names, placeholders


def prepare_res_hourly_wide(*, weather_years, load_columns, country_calendar, res_profiles):
    """Sum the five corrected RES technologies on the same scope as residual peaks.

    Arrays already carry the PECD correction from ``source_res_generation``;
    applying it again here would move the physical hours a second time. Keep
    fractional MW, so this table and the weekly peak search use identical sums.
    """
    calendar = source_calendar(weather_years)
    _, source_names, placeholders = country_scope(load_columns, country_calendar)
    shape = (len(set(weather_years)), 8760)
    output = {"Timestamp": calendar.strftime("%Y-%m-%dT%H:%M:%SZ")}
    for country, source in source_names.items():
        total = np.zeros(shape, dtype=float)
        if country not in placeholders:
            for technology in GENERATION_COLUMNS:
                values = res_profiles.get(source, {}).get(technology)
                if values is None:  # An absent technology has no generation.
                    continue
                array = np.asarray(values, dtype=float)
                if array.shape != shape or not np.isfinite(array).all() or np.any(array < 0):
                    raise ValueError(f"Invalid hourly RES source {source}/{technology}; expected finite nonnegative {shape}")
                total += array
        output[country] = total.ravel()
    return pd.DataFrame(output)


def prepare_country_res(
    *,
    data_root: Path,
    load_peaks_csv: Path | pd.DataFrame,
    target_year: int,
    weather_years: list[int],
    source_profiles: dict[str, dict[str, np.ndarray]] | None = None,
) -> pd.DataFrame:
    """Sample each country's RES at the supplied common system-peak timestamps."""
    peaks = (
        load_peaks_csv.copy()
        if isinstance(load_peaks_csv, pd.DataFrame)
        else pd.read_csv(load_peaks_csv, sep=detect_delimiter(load_peaks_csv), low_memory=False)
    )
    country_column = next(
        (column for column in ("Country_raw", "Country", "country") if column in peaks.columns),
        None,
    )
    required = {"weather_year", "week", "peak_timestamp"}
    missing = required - set(peaks.columns)
    if country_column is None or missing:
        missing_columns = sorted(missing | ({"Country_raw|Country|country"} if country_column is None else set()))
        raise KeyError(f"{load_peaks_csv} is missing columns: {missing_columns}")

    peaks = peaks[[country_column, "weather_year", "week", "peak_timestamp"]].copy()
    peaks["Country"] = [normalize_source_country(value, "") for value in peaks[country_column]]
    peaks["weather_year"] = pd.to_numeric(peaks["weather_year"], errors="coerce").astype("Int64")
    peaks = peaks[peaks["weather_year"].isin(weather_years) & peaks["Country"].astype(bool)].copy()
    peaks["peak_timestamp"] = pd.to_datetime(peaks["peak_timestamp"], utc=True)
    peaks = peaks.drop_duplicates(["Country", "weather_year", "week", "peak_timestamp"]).reset_index(drop=True)

    years = sorted(set(int(year) for year in weather_years))
    year_index = {year: index for index, year in enumerate(years)}
    source = source_res_generation(data_root, target_year, years) if source_profiles is None else source_profiles
    hour_indices = np.fromiter(
        (non_leap_hour_index(timestamp) for timestamp in peaks["peak_timestamp"]),
        dtype=np.int64,
        count=len(peaks),
    )
    year_indices = peaks["weather_year"].astype(int).map(year_index).to_numpy(dtype=np.int64)
    for technology, output_column in GENERATION_COLUMNS.items():
        values = np.zeros(len(peaks), dtype=float)
        for country, row_indices in peaks.groupby("Country", sort=False).groups.items():
            profile = source.get(str(country), {}).get(technology)
            if profile is None:
                continue
            positions = np.asarray(list(row_indices), dtype=np.int64)
            values[positions] = profile[year_indices[positions], hour_indices[positions]]
        peaks[output_column] = values

    peaks["peak_timestamp"] = peaks["peak_timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    columns = [
        "Country",
        "weather_year",
        "week",
        "peak_timestamp",
        *GENERATION_COLUMNS.values(),
    ]
    return peaks[columns].sort_values(["Country", "weather_year", "week"])


def rebuild_load_peak_tables(
    *,
    weather_years: list[int],
    load_columns: list[str],
    country_calendar: pd.DataFrame,
    system_calendar: pd.DataFrame,
    load_profiles: dict[str, np.ndarray],
    h2_profiles: dict[str, np.ndarray],
    efficiencies: dict[str, float],
    electrolyser_power_mw: dict[str, float],
    res_profiles: dict[str, dict[str, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Rebuild load-wide, country-long and system-peak tables in their native schema.

    Calendar windows are (previous Monday 00:00, Monday 00:00]. The first and
    last windows are clipped to the available 35 non-leap source calendars;
    an ISO label 1981/2017 never creates an extra simulated weather year.
    All countries are sampled at the earliest maximum of their summed
    residual load. The other ``system_peak_*`` fields retain their separate
    weekly maxima, as used by the existing weather-weight inputs.
    ``res_profiles`` must already use the corrected PECD calendar returned by
    ``source_res_generation``; do not apply the source transformation here.
    """
    years = sorted(set(map(int, weather_years)))
    calendar = source_calendar(years)
    shape = (len(years), 8760)
    if len(calendar) != len(years) * 8760:
        raise ValueError("Invalid non-leap source calendar")
    required_country = {"Country", "Country_raw", "week_end"}
    if not required_country <= set(country_calendar):
        raise KeyError(f"Country calendar needs {sorted(required_country)}")
    if not {"Year", "Week", "Week_End"} <= set(system_calendar):
        raise KeyError("System calendar needs Year, Week and Week_End")
    countries, source_names, placeholders = country_scope(load_columns, country_calendar)
    missing_load = [country for country in load_columns if source_names[country] not in load_profiles]
    if missing_load:
        raise ValueError(f"No corrected raw load for existing load-wide countries: {missing_load}")
    if any(not np.isfinite(power) or power < 0 for power in electrolyser_power_mw.values()):
        raise ValueError("Electrolyser capacities must be finite and nonnegative")

    def checked(values, label):
        array = np.asarray(values, dtype=float)
        if array.shape != shape or not np.isfinite(array).all() or np.any(array < 0):
            raise ValueError(f"Invalid hourly source {label}; expected finite nonnegative {shape}")
        return array

    zeros = np.zeros(shape, dtype=float)
    per_country = {}
    h2_without_electrolysers = []
    # Rounding each source country is shared with the hourly exporter. H2 is
    # electrical input after division by the declared electrolyser efficiency.
    for country, source in source_names.items():
        if country in placeholders:
            per_country[country] = {
                field: zeros.ravel()
                for field in ("load", "load_h2", "total_gen", "residual_load", "wind_onshore_gen", "wind_offshore_gen", "solar_gen")
            }
            continue
        load = np.rint(checked(load_profiles.get(source, zeros), f"load/{source}")).ravel()
        h2 = checked(h2_profiles.get(source, zeros), f"h2/{source}")
        efficiency = float(efficiencies.get(source, 0.0))
        power = electrolyser_power_mw.get(source, 0.0)
        if power > 0 and (not np.isfinite(efficiency) or not 0 < efficiency <= 1):
            raise ValueError(f"Missing/invalid electrical H2 efficiency for {source}: {efficiency}")
        # H2 demand is not automatically domestic electricity demand. Countries
        # absent from the authoritative electrolyser table have no domestic
        # electrolysis in this scenario, matching the existing hourly export.
        electric_h2 = np.rint(h2 / efficiency).ravel() if power > 0 else zeros.ravel()
        if power == 0 and np.any(h2):
            h2_without_electrolysers.append(source)
        generation = {
            technology: checked(res_profiles.get(source, {}).get(technology, zeros), f"res/{source}/{technology}").ravel()
            for technology in GENERATION_COLUMNS
        }
        solar = generation["pv"] + generation["pv_rooftop"] + generation["csp"]
        total = solar + generation["onwind"] + generation["offwind"]
        per_country[country] = dict(
            load=load, load_h2=electric_h2, total_gen=total, residual_load=load + electric_h2 - total,
            wind_onshore_gen=generation["onwind"], wind_offshore_gen=generation["offwind"], solar_gen=solar,
        )
    system_fields = {
        "system_peak_resload": "residual_load", "system_peak_load": "load", "system_peak_h2_load": "load_h2",
        "system_peak_gen": "total_gen", "system_peak_won_gen": "wind_onshore_gen",
        "system_peak_woff_gen": "wind_offshore_gen", "system_peak_solar_gen": "solar_gen",
    }
    totals = {key: sum(values[column] for values in per_country.values()) for key, column in system_fields.items()}

    authoritative = system_calendar[["Year", "Week", "Week_End"]].copy()
    authoritative["end"] = pd.to_datetime(authoritative.Week_End, utc=True, errors="raise")
    if authoritative.end.duplicated().any():
        raise ValueError("Duplicate authoritative system week boundaries")
    iso = authoritative.end.dt.isocalendar()
    if not (pd.to_numeric(authoritative.Year).eq(iso.year) & pd.to_numeric(authoritative.Week).eq(iso.week)).all():
        raise ValueError("System calendar labels must be the ISO year/week of Week_End")
    # The legacy wide calendar can omit the final partial source-year week.
    # Its boundary already exists in country-long; do not fabricate another year.
    ends = sorted(set(authoritative.end) | set(pd.to_datetime(country_calendar.week_end, utc=True, errors="raise")))
    ends = [end for end in ends if end >= calendar[0] and end - pd.Timedelta(days=7) < calendar[-1]]
    if not ends or ends[-1] < calendar[-1] or any(end.weekday() != 0 or end != end.normalize() for end in ends):
        raise ValueError("Legacy week boundaries must cover the full source calendar and end Monday 00:00")
    if any(right - left != pd.Timedelta(days=7) for left, right in zip(ends, ends[1:])):
        raise ValueError("Gap or overlap in the authoritative weekly calendar")
    coverage = np.zeros(len(calendar), dtype=np.uint8)
    long_rows, wide_rows = [], []
    for end in ends:
        start = end - pd.Timedelta(days=7)
        left, right = calendar.searchsorted(start, side="right"), calendar.searchsorted(end, side="right")
        if left == right:
            continue
        coverage[left:right] += 1
        position = left + int(np.argmax(totals["system_peak_resload"][left:right]))
        stamp = calendar[position]
        text = stamp.strftime("%Y-%m-%dT%H:%M:%SZ")
        iso_slot = end.isocalendar()
        wide = dict(Year=int(iso_slot.year), Week=int(iso_slot.week), Week_End=end.strftime("%Y-%m-%d"), timestamp=text)
        wide.update({name: float(values[left:right].max()) for name, values in totals.items()})
        for labels in countries.itertuples():
            values = {name: float(series[position]) for name, series in per_country[str(labels.Country)].items()}
            long_rows.append(dict(
                Country=str(labels.Country), Country_raw=str(labels.Country_raw), weather_year=stamp.year,
                week=int(stamp.isocalendar().week), week_end=end.strftime("%Y-%m-%d"), peak_timestamp=text, **values,
            ))
            wide[str(labels.Country)] = values["residual_load"]
        wide_rows.append(wide)
    if not np.all(coverage == 1):
        raise ValueError("Week windows must cover every source hour exactly once")
    load_wide = pd.DataFrame({"Timestamp": calendar.strftime("%Y-%m-%dT%H:%M:%SZ")})
    for country in load_columns:
        load_wide[country] = per_country[country]["load"].astype(np.int64)
    country_long = pd.DataFrame(long_rows).sort_values(["Country", "week_end"]).reset_index(drop=True)
    system_wide = pd.DataFrame(wide_rows)
    metadata = dict(
        method="earliest common system maximum of rounded country load + rounded H2/efficiency - five-technology RES",
        week_windows="(previous Monday 00:00, Monday 00:00]; clipped only at source-calendar ends; Feb 29 removed",
        country_labels="weather_year=peak timestamp calendar year; week=peak timestamp ISO week",
        system_labels="Year/Week=ISO year/week of Week_End; boundary labels do not add simulated weather years",
        system_peak_fields="separate weekly maxima; country columns are residual load at the shared system peak",
        source_weather_years=years, source_hours=len(calendar), weekly_slots=len(system_wide),
        res_source_calendar=pecd_calendar_provenance(years),
        boundary_iso_years=sorted(set(system_wide.Year.astype(int)) - set(years)),
        load_countries=load_columns, peak_countries=list(source_names),
        zero_placeholder_countries=sorted(placeholders), zero_placeholder_source_countries=sorted(placeholders.values()),
        zero_placeholder_policy="CY/MT/XK outside load-wide retain all-zero load, H2 and RES in every rebuilt table; raw profiles are ignored",
        electrolyser_power_mw=electrolyser_power_mw,
        h2_demand_without_domestic_electrolysis=sorted(h2_without_electrolysers),
        h2_electricity_policy="rounded H2/efficiency only for positive declared electrolyser power; absent/zero capacity gives zero electricity demand",
        absent_load_outside_load_wide=[country for country, source in source_names.items() if source not in load_profiles],
        ignored_extra_raw_countries=sorted((set(load_profiles) | set(h2_profiles) | set(res_profiles)) - set(source_names.values())),
    )
    return load_wide, country_long, system_wide, metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-year", type=int, required=True, choices=TYNDP_TARGET_YEARS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--load-peaks-csv", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--weather-years", type=int, nargs="*", default=list(WEATHER_YEARS))
    parser.add_argument("--prepare-italian-pv", action="store_true",
                        help="Build the shared Atlite chronology with PECD annual Italian PV energy, then exit.")
    parser.add_argument("--reference-network-case", default="fcrucopf_res_ward_without_A3_128k")
    parser.add_argument("--weather-root", type=Path, default=None)
    rebuild_modes = parser.add_mutually_exclusive_group()
    rebuild_modes.add_argument(
        "--rebuild-load-peaks", action="store_true",
        help="Rebuild national load/RES hourly tables and shared residual peaks from corrected raw load/H2/RES first.",
    )
    rebuild_modes.add_argument(
        "--rebuild-res-hourly-wide", action="store_true",
        help="Only refresh the national RES hourly table used by weather weights; leave load and peak tables unchanged.",
    )
    return parser.parse_args()


def publish_tables(tables: dict[Path, pd.DataFrame]) -> None:
    """Stage complete tables before replacement; the caller publishes manifests last."""
    for path, frame in tables.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path.with_suffix(path.suffix + ".tmp"), sep=";", index=False, float_format="%.10g")
    for path in tables:
        path.with_suffix(path.suffix + ".tmp").replace(path)


def write_res_hourly_manifest(path, frame, *, target_year, weather_years, load_columns, load_path, load_peaks,
                              pv_chronology=None):
    """Certify the hourly output separately, including for the isolated refresh mode."""
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    manifest = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_year": target_year, "weather_years": weather_years,
        "res_source_calendar": pecd_calendar_provenance(weather_years),
        "italian_pv_chronology": pv_chronology,
        "output_csv": str(path), "output_sha256": digest, "rows": len(frame),
        "countries": list(frame.columns[1:]), "active_load_countries": load_columns,
        "scope_sources": [str(load_path), str(load_peaks)],
        "aggregation": "sum of pv, pv_rooftop, csp, onwind and offwind in corrected physical-hour order",
        "zero_placeholder_policy": "Countries outside load-wide are zero; only existing CY/MT/XK placeholders are permitted",
    }
    manifest_path = path.with_suffix(".manifest.json")
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(manifest_path)
    return manifest


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if getattr(args, "prepare_italian_pv", False):
        prepare_italian_pv(data_root=args.data_root, project_root=args.project_root, target_year=args.target_year,
                          weather_years=args.weather_years, network_case=args.reference_network_case,
                          weather_root=args.weather_root or args.project_root / "renewables/atlite_copy/corine_luisa_wdpa_onoff_acdc")
        return
    load_peaks = args.load_peaks_csv or (
        args.project_root / "renewables" / f"res_load_country_long_{args.target_year}_tyndp2024.csv"
    )
    output_csv = args.output_csv or (
        args.project_root
        / "renewables"
        / "country_source"
        / f"res_generation_country_weekly_peak_{args.target_year}_tyndp2024.csv"
    )
    weather_years = sorted(set(args.weather_years))
    pv_chronology = (italian_pv_identity(italian_pv_path(args.data_root, args.target_year))
                     if args.target_year in (2030, 2040) and any(
                         (args.data_root / "raw/res/tyndp2024" / str(args.target_year)).glob("tyndp2024_res_IT*.csv"))
                     else None)
    rebuild = None
    tables = {}
    source = None
    peak_input = load_peaks
    rebuild_hourly = args.rebuild_load_peaks or args.rebuild_res_hourly_wide
    if rebuild_hourly:
        if weather_years != list(WEATHER_YEARS):
            raise ValueError("Canonical hourly rebuilding requires all weather years 1982-2016")
        suffix = f"{args.target_year}_tyndp2024.csv"
        load_path = args.data_root / "load" / "tyndp2024" / f"load_hourly_wide_{suffix}"
        res_path = args.data_root / "res" / "tyndp2024" / f"res_hourly_wide_{suffix}"
        # Never retain old MW values: only country scopes and weekly boundaries
        # are read from the derived tables. Both modes use the same scope rules.
        load_columns = list(pd.read_csv(load_path, sep=detect_delimiter(load_path), nrows=0).columns)
        if not load_columns or load_columns.pop(0) != "Timestamp":
            raise ValueError(f"Unexpected load-wide schema: {load_path}")
        country_calendar = pd.read_csv(
            load_peaks, sep=detect_delimiter(load_peaks), usecols=["Country", "Country_raw", "week_end"],
        )
        country_scope(load_columns, country_calendar)  # Fail before expensive raw-source reads.
    if args.rebuild_res_hourly_wide:
        source = source_res_generation(args.data_root, args.target_year, weather_years)
        res_hourly = prepare_res_hourly_wide(
            weather_years=weather_years, load_columns=load_columns,
            country_calendar=country_calendar, res_profiles=source,
        )
        publish_tables({res_path: res_hourly})
        write_res_hourly_manifest(res_path, res_hourly, target_year=args.target_year,
                                 weather_years=weather_years, load_columns=load_columns,
                                 load_path=load_path, load_peaks=load_peaks, pv_chronology=pv_chronology)
        LOG.info("wrote %s hourly RES rows to %s; load and peak tables unchanged", len(res_hourly), res_path)
        return
    if args.rebuild_load_peaks:
        system_path = args.data_root / "residual_load" / "tyndp2024" / f"res_load_system_peak_wide_{suffix}"
        long_data_path = system_path.with_name(f"res_load_country_long_{suffix}")
        long_project_path = args.project_root / "renewables" / long_data_path.name
        system_calendar = pd.read_csv(
            system_path, sep=detect_delimiter(system_path), usecols=["Year", "Week", "Week_End"],
        )
        electrolyser_path = args.data_root / "raw" / "h2" / "tyndp2024" / f"electrolyser_power_{suffix}"
        electrolysers = pd.read_csv(electrolyser_path, sep=";", usecols=["country", "power_mw", "eff"])
        electrolysers["country"] = electrolysers.country.map(normalize_source_country)
        electrolysers["power_mw"] = pd.to_numeric(electrolysers.power_mw, errors="raise")
        electrolysers["eff"] = pd.to_numeric(electrolysers.eff, errors="coerce")
        if electrolysers.empty or not np.isfinite(electrolysers.power_mw).all() or electrolysers.power_mw.lt(0).any():
            raise ValueError(f"Missing/invalid electrolyser capacity declarations: {electrolyser_path}")
        positive = electrolysers.power_mw.gt(0)
        valid_efficiency = np.isfinite(electrolysers.eff) & electrolysers.eff.gt(0) & electrolysers.eff.le(1)
        if (positive & ~valid_efficiency).any():
            raise ValueError(f"Missing/invalid electrical H2 efficiency for declared capacity: {electrolyser_path}")
        electrolyser_power = electrolysers.groupby("country").power_mw.sum().to_dict()
        LOG.info("rebuilding national load and system residual peaks from corrected raw sources")
        loads, imputations, load_corrections = load_source_demand(args.data_root, args.target_year, weather_years)
        h2, efficiencies, h2_corrections = load_h2_source_profiles(args.data_root, args.target_year, weather_years)
        source = source_res_generation(args.data_root, args.target_year, weather_years)
        load_wide, peak_input, system_wide, rebuild = rebuild_load_peak_tables(
            weather_years=weather_years, load_columns=load_columns, country_calendar=country_calendar,
            system_calendar=system_calendar, load_profiles=loads, h2_profiles=h2, efficiencies=efficiencies,
            electrolyser_power_mw=electrolyser_power, res_profiles=source,
        )
        res_hourly = prepare_res_hourly_wide(
            weather_years=weather_years, load_columns=load_columns,
            country_calendar=country_calendar, res_profiles=source,
        )
        tables = {load_path: load_wide, res_path: res_hourly, long_data_path: peak_input,
                  long_project_path: peak_input, system_path: system_wide}
        # Sampling must use the same study scope as the rebuilt residual peaks.
        # Otherwise raw RES for an excluded placeholder would reappear here.
        source = {country: profiles for country, profiles in source.items()
                  if country not in rebuild["zero_placeholder_source_countries"]}
        rebuild.update(
            calendar_sources=[str(load_peaks), str(system_path)], load_scope_source=str(load_path),
            source_load_imputations=imputations, source_load_corrections=load_corrections,
            source_h2_corrections=h2_corrections, outputs=[str(path) for path in tables],
            electrolyser_capacity_source=str(electrolyser_path),
        )
    output = prepare_country_res(
        data_root=args.data_root,
        load_peaks_csv=peak_input,
        target_year=args.target_year,
        weather_years=weather_years,
        source_profiles=source,
    )
    tables[output_csv] = output
    # Stage every table after all source/coverage checks, then replace files.
    # Individual replacement is atomic; the final manifest marks completion of
    # the whole set. Downstream stages must wait for this command to succeed.
    publish_tables(tables)
    if args.rebuild_load_peaks:
        write_res_hourly_manifest(res_path, res_hourly, target_year=args.target_year,
                                 weather_years=weather_years, load_columns=load_columns,
                                 load_path=load_path, load_peaks=load_peaks, pv_chronology=pv_chronology)
    manifest = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_year": args.target_year,
        "weather_years": weather_years,
        "res_source_calendar": pecd_calendar_provenance(weather_years),
        "peak_selection_rebuilt": bool(args.rebuild_load_peaks),
        "italian_pv_chronology": pv_chronology,
        "load_peaks_csv": str(load_peaks),
        "output_csv": str(output_csv),
        "rows": int(len(output)),
        "countries": sorted(output["Country"].unique()),
        "rebuild_load_peaks": rebuild,
    }
    manifest_path = output_csv.with_suffix(".manifest.json")
    manifest_tmp = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    manifest_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest_tmp.replace(manifest_path)
    LOG.info("wrote %s rows to %s", len(output), output_csv)


if __name__ == "__main__":
    main()
