"""Derive weather-year probabilities from system residual-load stress.

For one target year the script reads the hourly TYNDP 2024 country load and RES
generation below ``--data-root``, restricted to the source countries of the
reduced grid selected by ``--grid-token`` (``<base-input-dir>/grid``). It forms
the hourly system residual load, aggregates it to monthly stress metrics,
standardises them per calendar month, bins the z-scores into clusters, and
weights the monthly residual-load energy with the cluster weights. The sum per
weather year, normalised to one, is the weather-year probability.

``--maintenance-year-profile jan_dec`` uses calendar years 1982-2016;
``w17_w16`` lets a weather year run from source week 17 to source week 16 of
the following year (1982-2015).

Outputs are written to ``<base-input-dir>/weather_year_reduction/target_year_<year>``
(``w17_w16``: ``.../scenarios/w17_w16/target_year_<year>``) or ``--output-dir``:
``weather_year_weights.csv`` (also as ``weatherYears_weights_resload_<first>_<last>.csv``),
cluster frequencies, monthly stress metrics and weight components, the source and
maintenance-year week schedules, and ``weather_year_weights_manifest.json``.
``weather_year_reduction.py`` selects representative years from these weights.

``--system-inputs`` opts into the CEP adapter's manifest-bound ``CEP_SYSTEM``
load and RES totals below ``--data-root``; the weighting formulas stay the same.
"""

import os
import argparse
import hashlib
import io
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tyndp_common.constants import TYNDP_TARGET_YEARS, WEATHER_YEAR_END, WEATHER_YEAR_START
from tyndp_common.settings import DATA_ROOT as DEFAULT_DATA_ROOT
from tyndp_common.settings import MAINTENANCE_INPUT_ROOT


def _parse_args():
    parser = argparse.ArgumentParser(description="Generate weather-year weights from residual load metrics.")
    parser.add_argument("--year", type=int, default=2030, choices=list(TYNDP_TARGET_YEARS))
    parser.add_argument(
        "--base-input-dir",
        type=Path,
        default=MAINTENANCE_INPUT_ROOT,
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Root containing load/, res/, and residual_load/ TYNDP2024 inputs.",
    )
    parser.add_argument(
        "--grid-token",
        default="res_ward_without_A3_128k",
        help="Network case whose buses.csv defines the source countries.",
    )
    parser.add_argument(
        "--system-inputs",
        action="store_true",
        help="Read manifest-bound CEP_SYSTEM totals from --data-root instead of country inputs.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--maintenance-year-profile",
        choices=["jan_dec", "w17_w16"],
        default="jan_dec",
        help="Calendar profile used to assign hours to weather years.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display diagnostic heatmaps interactively.",
    )
    return parser.parse_args()


def _load_cep_system_inputs(data_root, target_year, input_paths):
    """Read the exact CEP source bytes bound by the adapter's manifest.

    This opt-in representation contains one system total rather than physical
    country columns. Monthly z-scores are invariant to the resulting constant
    scale change in ``AGG_FOR_Z='mean'``; energy aggregation still uses totals.
    """
    root = Path(data_root).resolve()
    manifest_path = root / "cep_weather_source_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8-sig"))
    required_metadata = {
        "schema_version": 1,
        "source_variant": "cep",
        "representation": "system_totals",
        "system_column": "CEP_SYSTEM",
    }
    if not isinstance(manifest, dict) or any(
        manifest.get(key) != value for key, value in required_metadata.items()
    ):
        raise ValueError(f"Expected a schema-1 CEP system-total source manifest: {manifest_path}")
    target_years = manifest.get("target_years")
    if not isinstance(target_years, list) or int(target_year) not in target_years:
        raise ValueError(f"CEP source manifest does not contain target year {target_year}")
    entries = manifest.get("files")
    if not isinstance(entries, list):
        raise ValueError("CEP source manifest must list file hashes")
    bindings = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("relative_path"), str):
            raise ValueError("CEP source file entries require relative_path and sha256")
        relative = Path(entry["relative_path"])
        if relative.is_absolute() or relative.drive or ".." in relative.parts:
            raise ValueError(f"CEP source manifest path must stay inside its root: {relative}")
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"CEP source manifest path escapes its root: {relative}")
        expected = entry.get("sha256")
        if not isinstance(expected, str) or len(expected) != 64 or any(
            char not in "0123456789abcdefABCDEF" for char in expected
        ):
            raise ValueError(f"Invalid CEP source SHA256: {relative}")
        if path in bindings:
            raise ValueError(f"Duplicate CEP source manifest path: {relative}")
        bindings[path] = expected.lower()
    frames, verified = {}, {}
    for name, source_path in input_paths.items():
        path = Path(source_path).resolve()
        if path not in bindings:
            raise ValueError(f"CEP source manifest does not bind the {name} input: {path}")
        content = path.read_bytes()
        observed = hashlib.sha256(content).hexdigest()
        if observed != bindings[path]:
            raise ValueError(f"CEP source SHA256 mismatch for {name}: {path}")
        frames[name] = pd.read_csv(io.BytesIO(content), sep=";")
        verified[name] = {"path": str(path), "sha256": observed}
    for name in ("load", "res"):
        frame = frames[name]
        if list(frame.columns) != ["Timestamp", "CEP_SYSTEM"]:
            raise ValueError(f"CEP {name} input must contain exactly Timestamp and CEP_SYSTEM")
        values = pd.to_numeric(frame["CEP_SYSTEM"], errors="coerce").to_numpy(float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError(f"CEP {name} system totals must be finite numeric values")
        frame["CEP_SYSTEM"] = values
        timestamps = pd.to_datetime(frame["Timestamp"], errors="coerce", utc=True, format="ISO8601")
        if timestamps.isna().any() or timestamps.duplicated().any():
            raise ValueError(f"CEP {name} timestamps must be valid and unique")
    if not frames["load"]["Timestamp"].equals(frames["res"]["Timestamp"]):
        raise ValueError("CEP load and RES inputs must have identical timestamp rows")
    return frames, {
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        **required_metadata,
        "verified_inputs": verified,
        "z_aggregation_note": (
            "CEP_SYSTEM is the full system total. With AGG_FOR_Z=mean, monthly "
            "metrics differ from country means by a constant factor; per-month "
            "standardisation removes that factor. AGG_FOR_E=sum uses system totals."
        ),
    }


ARGS = _parse_args()


# -------- Settings --------
YEAR = int(ARGS.year)
MAINTENANCE_YEAR_PROFILE = str(ARGS.maintenance_year_profile)
WEATHER_YEAR_START_WEEK = 1 if MAINTENANCE_YEAR_PROFILE == "jan_dec" else 17
WEATHER_YEAR_MIN = WEATHER_YEAR_START
WEATHER_YEAR_MAX = WEATHER_YEAR_END if MAINTENANCE_YEAR_PROFILE == "jan_dec" else WEATHER_YEAR_END - 1
BASE_INPUT_DIR = Path(ARGS.base_input_dir)
DATA_ROOT = Path(ARGS.data_root)
GRID_TOKEN = str(ARGS.grid_token)
WINTER_MONTHS = {12, 1, 2, 3}
Z_BINS = [-np.inf, -3, -2, -1, 1, 2, 3, np.inf]
STRESS_SIDE = "high"             # 'high', 'low', or 'two_sided'
E_SIGN_MODE = "positive_part"    # 'raw', 'positive_part', 'negative_part_abs', or 'absolute'
USE_WINTER_FACTOR = False
TAIL_TOP_N_HOURS = 24
STRESS_METRIC_WEIGHTS = {
    "mean": 0.50,
    "p95": 0.50,
}
CLUSTER_METRIC = "mean"
AGG_FOR_Z = "mean"               # Country aggregation before calculating the monthly z-score.
AGG_FOR_E = "sum"                # Sum country residual loads for the energy weights.


# -------- Path --------
path_load = DATA_ROOT / "load" / "tyndp2024" / f"load_hourly_wide_{YEAR}_tyndp2024.csv"
path_res = DATA_ROOT / "res" / "tyndp2024" / f"res_hourly_wide_{YEAR}_tyndp2024.csv"
path_peak_schedule = (
    DATA_ROOT
    / "residual_load"
    / "tyndp2024"
    / f"res_load_system_peak_wide_{YEAR}_tyndp2024.csv"
)

if ARGS.output_dir is not None:
    output_dir = Path(ARGS.output_dir)
elif MAINTENANCE_YEAR_PROFILE == "jan_dec":
    output_dir = BASE_INPUT_DIR / "weather_year_reduction" / f"target_year_{YEAR}"
else:
    output_dir = (
        BASE_INPUT_DIR
        / "weather_year_reduction"
        / "scenarios"
        / MAINTENANCE_YEAR_PROFILE
        / f"target_year_{YEAR}"
    )
path_outdir = str(output_dir)
os.makedirs(path_outdir, exist_ok=True)


VALID_STRESS_SIDES = {"high", "low", "two_sided"}
VALID_E_SIGN_MODES = {"raw", "positive_part", "negative_part_abs", "absolute"}
MONTHLY_METRIC_NAMES = {
    "mean",
    "p95",
    "p99",
    "max",
    "top24_mean",
    "p05",
    "p01",
    "min",
    "bottom24_mean",
}


def _validate_settings():
    if STRESS_SIDE not in VALID_STRESS_SIDES:
        raise ValueError(f"STRESS_SIDE must be one of {sorted(VALID_STRESS_SIDES)}.")
    if E_SIGN_MODE not in VALID_E_SIGN_MODES:
        raise ValueError(f"E_SIGN_MODE must be one of {sorted(VALID_E_SIGN_MODES)}.")
    if CLUSTER_METRIC not in MONTHLY_METRIC_NAMES:
        raise ValueError(f"CLUSTER_METRIC must be one of {sorted(MONTHLY_METRIC_NAMES)}.")
    unknown_metrics = set(STRESS_METRIC_WEIGHTS) - MONTHLY_METRIC_NAMES
    if unknown_metrics:
        raise ValueError(f"Unknown stress metrics: {sorted(unknown_metrics)}.")
    if not STRESS_METRIC_WEIGHTS:
        raise ValueError("STRESS_METRIC_WEIGHTS must not be empty.")
    if sum(float(w) for w in STRESS_METRIC_WEIGHTS.values()) <= 0.0:
        raise ValueError("STRESS_METRIC_WEIGHTS must contain at least one positive weight.")


def _top_n_mean(series, n, largest=True):
    s = pd.Series(series).dropna()
    if s.empty:
        return np.nan
    n = min(max(1, int(n)), len(s))
    if largest:
        return float(s.nlargest(n).mean())
    return float(s.nsmallest(n).mean())


def _monthly_residual_load_metrics(frame):
    rows = []
    for (year, month), group in frame.groupby(["year", "month"]):
        s = group["RL_sys_forZ"].dropna()
        rows.append({
            "year": int(year),
            "month": int(month),
            "mean": float(s.mean()),
            "p95": float(s.quantile(0.95)),
            "p99": float(s.quantile(0.99)),
            "max": float(s.max()),
            "top24_mean": _top_n_mean(s, TAIL_TOP_N_HOURS, largest=True),
            "p05": float(s.quantile(0.05)),
            "p01": float(s.quantile(0.01)),
            "min": float(s.min()),
            "bottom24_mean": _top_n_mean(s, TAIL_TOP_N_HOURS, largest=False),
        })
    return pd.DataFrame(rows)


def _directional_severity(z_values):
    z = pd.Series(z_values, dtype=float)
    if STRESS_SIDE == "high":
        return z.clip(lower=0.0)
    if STRESS_SIDE == "low":
        return (-z).clip(lower=0.0)
    return z.abs()


def _discover_bus_csv():
    grid_root = BASE_INPUT_DIR / "grid" / f"target_year_{int(YEAR)}"
    candidates = sorted(grid_root.rglob("buses.csv"))
    if not candidates:
        raise FileNotFoundError(f"No buses.csv found below {grid_root}.")
    preferred = [p for p in candidates if GRID_TOKEN in str(p)]
    if not preferred:
        raise FileNotFoundError(f"No buses.csv for grid token '{GRID_TOKEN}' found below {grid_root}.")
    return preferred[0]


def _load_network_source_countries():
    buses = pd.read_csv(_discover_bus_csv(), sep=";")
    if "original_country" not in buses.columns:
        raise KeyError("buses.csv must contain column 'original_country'.")
    sources = {
        part.strip().upper()
        for value in buses["original_country"].dropna().astype(str)
        for part in value.split(",")
        if part.strip()
    }
    if not sources:
        raise ValueError("No source countries found in buses.csv.")
    return sources


def _source_weather_slot(scenario_year, model_week_one_based):
    absolute_week = int(WEATHER_YEAR_START_WEEK) - 1 + int(model_week_one_based) - 1
    return int(scenario_year) + absolute_week // 52, absolute_week % 52 + 1


def _build_week_schedules(source_frame=None):
    source_all = (
        pd.read_csv(path_peak_schedule, sep=";")
        if source_frame is None
        else source_frame.copy()
    ).rename(columns=str.strip)
    required = {"Year", "Week", "Week_End", "timestamp"}
    missing = required - set(source_all.columns)
    if missing:
        raise KeyError(f"{path_peak_schedule} missing columns: {sorted(missing)}")
    source_all["Year"] = pd.to_numeric(source_all["Year"], errors="coerce").astype("Int64")
    source_all["Week"] = pd.to_numeric(source_all["Week"], errors="coerce").astype("Int64")
    source_all = source_all.dropna(subset=["Year", "Week", "Week_End", "timestamp"]).copy()
    source_all["Year"] = source_all["Year"].astype(int)
    source_all["Week"] = source_all["Week"].astype(int)
    source_all = source_all[
        source_all["Year"].between(WEATHER_YEAR_START, WEATHER_YEAR_END)
        & source_all["Week"].between(1, 53)
    ].copy()
    duplicates = source_all.duplicated(["Year", "Week"], keep=False)
    if duplicates.any():
        raise ValueError(
            "Duplicate source peak-schedule slots: "
            f"{source_all.loc[duplicates, ['Year', 'Week']].head(10).to_dict('records')}"
        )

    source = source_all[source_all["Week"].between(1, 52)].copy()

    source_by_slot = {
        (int(row.Year), int(row.Week)): row._asdict()
        for row in source.itertuples(index=False)
    }
    missing_source = [
        (year, week)
        for year in range(WEATHER_YEAR_START, WEATHER_YEAR_END + 1)
        for week in range(1, 53)
        if (year, week) not in source_by_slot
    ]
    if missing_source:
        raise ValueError(f"Source peak schedule is incomplete: {missing_source[:10]}")

    source_export = source.rename(
        columns={
            "Year": "source_weather_year",
            "Week": "source_week",
            "timestamp": "peak_timestamp",
        }
    ).copy()

    rows = []
    for scenario_year in range(int(WEATHER_YEAR_MIN), int(WEATHER_YEAR_MAX) + 1):
        for model_week in range(1, 53):
            source_year, source_week = _source_weather_slot(scenario_year, model_week)
            source_row = source_by_slot[(source_year, source_week)]
            rows.append(
                {
                    "weather_year": int(scenario_year),
                    "week": int(model_week),
                    "source_weather_year": int(source_year),
                    "source_week": int(source_week),
                    "peak_timestamp": source_row["timestamp"],
                    "system_peak_residual_load_mw": source_row.get("system_peak_resload"),
                    "system_peak_load_mw": source_row.get("system_peak_load"),
                    "system_peak_h2_load_mw": source_row.get("system_peak_h2_load"),
                    "system_peak_res_generation_mw": source_row.get("system_peak_gen"),
                }
            )
    source_assignment = source_all[["Year", "Week", "Week_End"]].rename(
        columns={"Year": "source_weather_year", "Week": "source_week"}
    )
    return source_export, pd.DataFrame(rows), source_assignment


def _assign_source_weather_slots(timestamps, source_assignment):
    hourly = pd.DataFrame(
        {
            "_row_id": np.arange(len(timestamps), dtype=int),
            "_timestamp_key": pd.to_datetime(timestamps, errors="coerce", utc=True),
        }
    ).dropna(subset=["_timestamp_key"])
    schedule = source_assignment.copy()
    schedule["_week_end_key"] = pd.to_datetime(
        schedule["Week_End"], errors="coerce", utc=True
    )
    schedule = schedule.dropna(subset=["_week_end_key"]).sort_values("_week_end_key")
    assigned = pd.merge_asof(
        hourly.sort_values("_timestamp_key"),
        schedule[["source_weather_year", "source_week", "_week_end_key"]],
        left_on="_timestamp_key",
        right_on="_week_end_key",
        direction="forward",
        allow_exact_matches=True,
    ).sort_values("_row_id")
    return assigned.set_index("_row_id")[["source_weather_year", "source_week"]]


# Align load and generation for the same weather hours.
_validate_settings()
system_input_metadata = None
if ARGS.system_inputs:
    system_frames, system_input_metadata = _load_cep_system_inputs(
        DATA_ROOT,
        YEAR,
        {"load": path_load, "res": path_res, "source_peak_schedule": path_peak_schedule},
    )
    load_all, res_all = system_frames["load"], system_frames["res"]
    source_peak_frame = system_frames["source_peak_schedule"]
else:
    source_peak_frame = None
source_week_schedule, maintenance_year_week_schedule, source_assignment_schedule = _build_week_schedules(source_peak_frame)
peak_slot_check = _assign_source_weather_slots(
    source_week_schedule["peak_timestamp"], source_assignment_schedule
)
expected_peak_slots = source_week_schedule[["source_weather_year", "source_week"]].astype(int)
if not peak_slot_check.astype(int).reset_index(drop=True).equals(expected_peak_slots.reset_index(drop=True)):
    raise ValueError("Peak timestamps do not map back to their authoritative source weather slots.")

if ARGS.system_inputs:
    countries = ["CEP_SYSTEM"]
    print("Using manifest-bound CEP system totals: CEP_SYSTEM")
else:
    # Only countries represented in both sources and in the selected grid enter the weights.
    load_all = pd.read_csv(path_load, sep=";")
    res_all = pd.read_csv(path_res, sep=";")
    network_sources = _load_network_source_countries()
    countries = sorted((set(load_all.columns) & set(res_all.columns) & network_sources) - {'Timestamp'})
    if not countries:
        raise ValueError("The load, renewables and grid inputs have no countries in common.")
    print(f"Using {len(countries)} source countries from {GRID_TOKEN}: {countries}")

# Join the national series on their UTC timestamps.
df = (load_all[['Timestamp'] + countries]
        .merge(res_all[['Timestamp'] + countries],
               on='Timestamp', suffixes=('_load','_res')))


# Hourly residual load by country
RL_cols = []
for c in countries:
    rl_col = f"{c}_RL"
    df[rl_col] = df[f"{c}_load"] - df[f"{c}_res"]
    RL_cols.append(rl_col)

# Calendar fields
timestamps = pd.to_datetime(df["Timestamp"])
df["calendar_year"] = timestamps.dt.year.astype(int)
df["month"] = timestamps.dt.month.astype(int)

if WEATHER_YEAR_START_WEEK == 1:
    df["year"] = df["calendar_year"]
else:
    source_slots = _assign_source_weather_slots(df["Timestamp"], source_assignment_schedule)
    df = df.join(source_slots)
    df = df[
        df["source_weather_year"].notna()
        & df["source_week"].between(1, 52)
    ].copy()
    df["source_weather_year"] = df["source_weather_year"].astype(int)
    df["source_week"] = df["source_week"].astype(int)
    df["year"] = np.where(
        df["source_week"] >= int(WEATHER_YEAR_START_WEEK),
        df["source_weather_year"],
        df["source_weather_year"] - 1,
    ).astype(int)

df = df[df["year"].between(int(WEATHER_YEAR_MIN), int(WEATHER_YEAR_MAX))].copy()
assert df["year"].nunique() == (WEATHER_YEAR_MAX - WEATHER_YEAR_MIN + 1), (
    "Unexpected number of weather years after filtering."
)
hours_by_weather_year = df.groupby("year").size().astype(int)
if WEATHER_YEAR_START_WEEK != 1:
    expected_hours = 52 * 7 * 24
    nonstandard_hours = hours_by_weather_year[hours_by_weather_year != expected_hours]
    if not nonstandard_hours.empty:
        print(
            "Warning: source data omit leap days; shifted weather-year hour counts "
            f"therefore differ from {expected_hours} for {nonstandard_hours.to_dict()}.",
            flush=True,
        )


# Hourly system residual load
if AGG_FOR_Z == "mean":
    df['RL_sys_forZ'] = df[RL_cols].mean(axis=1)
elif AGG_FOR_Z == "sum":
    df['RL_sys_forZ'] = df[RL_cols].sum(axis=1)
else:
    raise ValueError("AGG_FOR_Z must be 'mean' or 'sum'.")

if AGG_FOR_E == "mean":
    df['RL_sys_forE'] = df[RL_cols].mean(axis=1)
elif AGG_FOR_E == "sum":
    df['RL_sys_forE'] = df[RL_cols].sum(axis=1)
else:
    raise ValueError("AGG_FOR_E must be 'mean' or 'sum'.")


# Monthly standardisation and tail severity
RL_sys_m = _monthly_residual_load_metrics(df)

for metric in sorted(set(STRESS_METRIC_WEIGHTS) | {CLUSTER_METRIC}):
    ref = (
        RL_sys_m.groupby("month")[metric]
        .agg(**{f"mu_{metric}": "mean", f"sd_{metric}": "std"})
        .reset_index()
    )
    RL_sys_m = RL_sys_m.merge(ref, on="month", how="left")
    sd = RL_sys_m[f"sd_{metric}"].replace(0.0, np.nan)
    RL_sys_m[f"z_{metric}"] = (
        (RL_sys_m[metric] - RL_sys_m[f"mu_{metric}"]) / sd
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    RL_sys_m[f"severity_{metric}"] = _directional_severity(RL_sys_m[f"z_{metric}"])

weight_sum = sum(float(w) for w in STRESS_METRIC_WEIGHTS.values() if float(w) > 0.0)
RL_sys_m["severity_score"] = 0.0
for metric, metric_weight in STRESS_METRIC_WEIGHTS.items():
    metric_weight = float(metric_weight)
    if metric_weight <= 0.0:
        continue
    RL_sys_m["severity_score"] += (
        metric_weight / weight_sum * RL_sys_m[f"severity_{metric}"]
    )

# Keep legacy column names for the downstream grouping and diagnostics.
RL_sys_m["RL_sys_m"] = RL_sys_m[CLUSTER_METRIC]
RL_sys_m["mu"] = RL_sys_m[f"mu_{CLUSTER_METRIC}"]
RL_sys_m["sd"] = RL_sys_m[f"sd_{CLUSTER_METRIC}"]
RL_sys_m["z"] = RL_sys_m[f"z_{CLUSTER_METRIC}"]
RL_sys_m["delta"] = RL_sys_m["severity_score"]

RL_sys_m["cluster"] = np.digitize(RL_sys_m["z"], Z_BINS) - 1
RL_sys_m["cluster"] = RL_sys_m["cluster"].astype("Int64")


# Cluster weights within each calendar month
cluster_weights = (
    RL_sys_m.dropna(subset=['cluster'])
            .groupby(['month','cluster'])['delta'].sum()
            .groupby(level='month', group_keys=False)
            .apply(lambda s: s / s.sum() if s.sum() != 0 else s)
            .unstack(fill_value=0)
            .apply(dict, axis=1)
            .to_dict()
)
# cluster_weights: {month: {cluster_id: weight}}


# Monthly energy contribution from system residual load
if E_SIGN_MODE == "positive_part":
    df["RL_E"] = df["RL_sys_forE"].clip(lower=0.0)
elif E_SIGN_MODE == "negative_part_abs":
    df["RL_E"] = (-df["RL_sys_forE"]).clip(lower=0.0)
elif E_SIGN_MODE == "absolute":
    df["RL_E"] = df["RL_sys_forE"].abs()
elif E_SIGN_MODE == "raw":
    df["RL_E"] = df["RL_sys_forE"]
else:
    raise ValueError(f"Unsupported E_SIGN_MODE: {E_SIGN_MODE}")

E_month = (df.groupby(['year','month'])['RL_E'].sum()
             .rename('E_sys').reset_index())

# Relative winter and non-winter contributions in each weather year.
tmp = E_month.assign(season=lambda x: x['month'].isin(WINTER_MONTHS).map({True:'winter', False:'rest'}))
seasonal_means = (tmp.groupby(['year','season'])['E_sys'].mean().unstack())

# handle edge cases
for col in ['winter','rest']:
    if col not in seasonal_means.columns:
        seasonal_means[col] = np.nan

rest_denom = seasonal_means["rest"].where(seasonal_means["rest"].abs() > 1e-12, np.nan)
beta = (
    ((seasonal_means["winter"] - seasonal_means["rest"]) / rest_denom)
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0.0)
    .rename("beta")
    .reset_index()
)


# Combine monthly stress and energy into a probability for each weather year.
df_w = (E_month.merge(beta, on='year', how='left')                    # E_sys, beta_y
              .merge(
                  RL_sys_m[['year','month','cluster','severity_score']],
                  on=['year','month'],
                  how='left',
              ))

# Match each month to the weight of its cluster.
def _w_row(r):
    m = r['month']
    c = r['cluster']
    return 0.0 if pd.isna(c) or m not in cluster_weights else cluster_weights[m].get(int(c), 0.0)

df_w['w_cl']   = df_w.apply(_w_row, axis=1)
df_w['winter'] = df_w['month'].isin(WINTER_MONTHS).astype(int)
df_w['beta'] = df_w['beta'].fillna(0.0)

if (df_w['E_sys'] < -1e-9).any():
    raise ValueError(
        "Negative monthly E_sys values found. Use a non-negative E_SIGN_MODE "
        "('positive_part', 'negative_part_abs', or 'absolute') for probabilities."
    )

if USE_WINTER_FACTOR:
    df_w['winter_factor'] = (1 + df_w['beta'] * df_w['winter']).clip(lower=0.0)
else:
    df_w['winter_factor'] = 1.0

df_w['weight_raw'] = df_w['E_sys'] * df_w['w_cl'] * df_w['winter_factor']

W_raw = df_w.groupby('year')['weight_raw'].sum()
if float(W_raw.sum()) <= 0.0:
    raise ValueError(
        "All weather-year raw weights are zero. Check STRESS_SIDE, "
        "STRESS_METRIC_WEIGHTS, and E_SIGN_MODE."
    )
W = (W_raw / W_raw.sum()).rename('weight').reset_index()


# -------- Checks & Visuals --------
freq_month_cluster = (RL_sys_m.groupby(['month','cluster']).size()
                      .unstack(fill_value=0).sort_index())
freq_year_cluster  = (RL_sys_m.groupby(['year','cluster']).size()
                      .unstack(fill_value=0).sort_index())

print(freq_month_cluster)
print(freq_year_cluster)
print(f"STRESS_SIDE={STRESS_SIDE}, E_SIGN_MODE={E_SIGN_MODE}, CLUSTER_METRIC={CLUSTER_METRIC}")
print(f"STRESS_METRIC_WEIGHTS={STRESS_METRIC_WEIGHTS}")
print(W)

if ARGS.show_plots:
    import matplotlib.pyplot as plt
    import seaborn as sns

    from cmcrameri import cm as cmc
    from matplotlib.colors import Normalize

    # Counts use the sequential batlow palette, normalised from zero
    # to the largest count in each panel. The two panels count different units.
    for table, title, unit in (
        (freq_month_cluster, "Residual-load clusters by month", "Weather years"),
        (freq_year_cluster, "Residual-load clusters by weather year", "Months"),
    ):
        _, ax = plt.subplots()
        sns.heatmap(table, annot=True, fmt="d", cmap=cmc.batlow,
                    norm=Normalize(0, max(1, table.to_numpy().max())),
                    cbar_kws={"label": unit}, ax=ax)
        ax.set_title(title)
        plt.show()


# -------- Export --------
metric_cols = [
    "year",
    "month",
    "cluster",
    "severity_score",
    "z",
    "mean",
    "p95",
    "p99",
    "top24_mean",
    "max",
    "p05",
    "p01",
    "bottom24_mean",
    "min",
]


def _write_outputs(outdir):
    os.makedirs(outdir, exist_ok=True)
    range_suffix = f"{WEATHER_YEAR_MIN}_{WEATHER_YEAR_MAX}"
    W.to_csv(os.path.join(outdir, "weather_year_weights.csv"),
             index=False, sep=";", float_format="%.12g")
    W.to_csv(os.path.join(outdir, f"weatherYears_weights_resload_{range_suffix}.csv"),
             index=False, sep=";", float_format="%.12g")

    freq_month_cluster.reset_index().to_csv(os.path.join(outdir, "weather_year_cluster_frequency_by_month.csv"),
             index=False, sep=";", float_format="%.4f")

    freq_year_cluster.reset_index().to_csv(os.path.join(outdir, "weather_year_cluster_frequency_by_year.csv"),
             index=False, sep=";", float_format="%.4f")

    RL_sys_m[metric_cols].to_csv(os.path.join(outdir, "weather_year_monthly_stress_metrics.csv"),
             index=False, sep=";", float_format="%.4f")

    df_w.to_csv(os.path.join(outdir, "weather_year_monthly_weight_components.csv"),
             index=False, sep=";", float_format="%.4f")

    source_week_schedule.to_csv(
        os.path.join(outdir, "source_weather_week_schedule.csv"),
        index=False,
        sep=";",
    )
    maintenance_year_week_schedule.to_csv(
        os.path.join(outdir, "maintenance_year_week_schedule.csv"),
        index=False,
        sep=";",
    )

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "target_year": int(YEAR),
        "maintenance_year_profile": MAINTENANCE_YEAR_PROFILE,
        "maintenance_year_start_week": int(WEATHER_YEAR_START_WEEK),
        "first_weather_year": int(WEATHER_YEAR_MIN),
        "last_weather_year": int(WEATHER_YEAR_MAX),
        "number_of_weather_years": int(len(W)),
        "hours_by_weather_year": {
            str(int(year)): int(hours)
            for year, hours in hours_by_weather_year.items()
        },
        "weather_year_definition": (
            "calendar year"
            if WEATHER_YEAR_START_WEEK == 1
            else "source weather week 17 through source weather week 16 of the following year"
        ),
        "excluded_boundary_periods": (
            []
            if WEATHER_YEAR_START_WEEK == 1
            else [
                "source weeks 1-16 of 1982",
                "source weeks 17-52 of 2016",
                "source week 53 in years where present",
            ]
        ),
        "input_files": {
            "load": str(path_load),
            "res": str(path_res),
            "source_peak_schedule": str(path_peak_schedule),
        },
        "settings": {
            "stress_side": STRESS_SIDE,
            "energy_sign_mode": E_SIGN_MODE,
            "stress_metric_weights": STRESS_METRIC_WEIGHTS,
            "cluster_metric": CLUSTER_METRIC,
        },
    }
    if system_input_metadata is not None:
        manifest["system_inputs"] = True
        manifest["system_input_provenance"] = system_input_metadata
    Path(outdir, "weather_year_weights_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


_write_outputs(path_outdir)

print(f"Outputs written to: {path_outdir}")
