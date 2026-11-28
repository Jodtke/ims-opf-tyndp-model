"""Shared data cleaning and allocation helpers for plant-based modules.

The plant disaggregation scripts use a common representation of reduced buses,
country aggregates, plant technologies, and TYNDP target tables. This module
contains the normalisation rules and small allocation utilities that keep
thermal, other non-RES, other RES, and BESS regionalisation comparable. The
helpers avoid optimisation assumptions; they encode deterministic siting
heuristics and diagnostics for transparent scenario construction.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tyndp_common import load_shares as _load_shares
from tyndp_common.constants import TYNDP_SCENARIO, TYNDP_TARGET_YEARS, scenario_mask
from tyndp_common.countries import normalize_model_country as norm_country
from tyndp_common.fileio import read_csv_auto as _read_csv_auto
from tyndp_common.fileio import windows_io_path
from tyndp_common.fileio import write_json as _write_json
from tyndp_common.market_nodes import source_countries
from tyndp_common.settings import MAINTENANCE_INPUT_ROOT, PROJECT_ROOT, RAW_DATA_ROOT
from tyndp_common.sources import prepare_corsica_target_year, unspecified_corsica_scenario
from tyndp_common.years import validate_path_target_year, validate_tyndp_target_year

DEFAULT_PROJECT_ROOT = PROJECT_ROOT
DEFAULT_TYNDP_INPUT_DIR = MAINTENANCE_INPUT_ROOT
DEFAULT_OTHERS_INPUT_DIR = RAW_DATA_ROOT / "others" / "tyndp2024"
DEFAULT_SCENARIO = TYNDP_SCENARIO

NON_THERMAL_FUEL_TOKENS = ("BATTERY", "HYDRO", "SOLAR", "WIND", "HEAT STORAGE", "MECHANICAL STORAGE")
OTHER_RES_FUEL_GROUPS = {"bio", "waste", "geothermal"}
FUEL_MAP = {
    "GAS": "B04",
    "NATURAL GAS": "B04",
    "HARD COAL": "B05",
    "COAL": "B05",
    "LIGNITE": "B02",
    "BROWN COAL": "B02",
    "OIL": "B06",
    "OIL SHALE": "B07",
    "NUCLEAR": "B14",
    "BIOMASS": "B01",
    "BIOFUEL": "B01",
    "BIOGAS": "B01",
    "WASTE": "B17",
    "GEOTHERMAL": "B09",
    "OTHER": "B20",
    "OTHERS": "B20",
}
TECH_MAP = {
    "CCGT": "CCGT",
    "OCGT": "OCGT",
    "STEAM TURBINE": "STEAM",
    "STEAM": "STEAM",
    "COMBUSTION ENGINE": "OTHERS",
    "OTHER OR UNSPECIFIED TECHNOLOGY": "OTHERS",
}
STD_REV_DUR_BY_TECH = {"CCGT": 3, "OCGT": 2, "STEAM": 4, "NUCLEAR": 4, "OTHERS": 2}
LONG_REV_DUR_BY_TECH = {"CCGT": 6, "OCGT": 4, "STEAM": 8, "NUCLEAR": 8, "OTHERS": 4}
THERMAL_INERTIA_H_BY_FUEL = {
    "B01": 4.0,
    "B02": 5.5,
    "B04": 4.5,
    "B05": 5.5,
    "B06": 5.0,
    "B07": 5.0,
    "B09": 4.0,
    "B14": 6.0,
    "B17": 4.0,
    "B20": 4.0,
}
GAS_INERTIA_H_BY_TECH = {"CCGT": 5.0, "OCGT": 4.0, "OTHERS": 4.5}
# Composite-score weights and switches of the siting heuristics per technology.
# The optional settings mapping ``allocation_heuristics`` overrides single
# entries; configured weights are merged into these defaults.
ALLOCATION_HEURISTICS_DEFAULTS: dict[str, dict[str, Any]] = {
    "bio": {"weights": {"chp_capacity": 0.45, "thermal_capacity": 0.30, "load_share": 0.25}},
    "waste": {"weights": {"load_share": 0.55, "thermal_chp_capacity": 0.30, "other_res_capacity": 0.15}},
    "geothermal": {"allow_decommissioned_fallback": False, "allow_generic_fallback": False, "weights": {}},
    "marine": {"weights": {"offwind_headroom": 0.65, "offwind_capacity": 0.35}},
    "undefined": {"weights": {"other_res_capacity": 0.50, "thermal_chp_capacity": 0.30, "load_share": 0.20}},
    "other_non_res": {"site_scale_mw": 500.0, "weights": {"thermal_capacity": 0.70, "load_share": 0.30}},
    "bess": {"weights": {"current_bess": 0.20, "pv_wind_capacity": 0.50, "load_share": 0.30}},
}


def read_csv_auto(path: Path) -> pd.DataFrame:
    return _read_csv_auto(path, io_path=True)


def should_round_zero_decimals(column: Any) -> bool:
    name = str(column or "").strip().lower()
    return name.endswith("_mw") or "eur_mwh" in name or "eur_per_mwh" in name or "eur/mwh" in name


def round_zero_decimal_output_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in out.columns:
        if not should_round_zero_decimals(column):
            continue
        numeric = pd.to_numeric(out[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        out[column] = numeric.round(0).astype("Int64")
    return out


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path = windows_io_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    round_zero_decimal_output_columns(frame).to_csv(path, index=False, sep=";")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _write_json(path, payload, io_path=True)


def resolve_path(path_value: Any, base_dir: Path | None = None) -> Path | None:
    if path_value in (None, ""):
        return None
    text = str(path_value)
    if base_dir is not None:
        text = text.format(project_root=str(base_dir))
    path = Path(text)
    if path.is_absolute():
        return windows_io_path(path)
    return windows_io_path((base_dir or Path.cwd()) / path)


def normalize_column_key(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("€", "eur").replace("co₂", "co2").replace("co\u2082", "co2")
    text = text.replace("%", "percent")
    return re.sub(r"[^a-z0-9]+", "", text)


def find_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    wanted = {normalize_column_key(candidate) for candidate in candidates}
    for column in df.columns:
        if normalize_column_key(column) in wanted:
            return column
    return None


def numeric_column(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def filter_to_tyndp_target_year(
    frame: pd.DataFrame,
    path: Path,
    *,
    ref_year: int,
    year_col: str | None,
    context: str,
) -> pd.DataFrame:
    year = validate_tyndp_target_year(ref_year)
    if year_col is None:
        validate_path_target_year(path, year, context=f"{context} file")
        return frame.copy()

    years = numeric_column(frame[year_col]).round()
    mask = years.eq(year)
    if not bool(mask.any()):
        available_years = sorted(
            {int(value) for value in years.dropna().astype(int).tolist() if int(value) in TYNDP_TARGET_YEARS}
        )
        raise ValueError(
            f"{context} file has column '{year_col}' but no rows for target_year={year}: {path}. "
            f"Available TYNDP years: {available_years or 'none'}."
        )
    return frame[mask].copy()


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return float(default)
        return float(str(value).replace(",", "."))
    except Exception:
        return float(default)


def safe_int(value: Any, default: int = 0) -> int:
    try:
        if pd.isna(value):
            return int(default)
        return int(round(float(value)))
    except Exception:
        return int(default)


def map_fuel_code(raw_fuel: Any) -> str:
    fuel = str(raw_fuel or "").strip().upper()
    if fuel in FUEL_MAP:
        return FUEL_MAP[fuel]
    if "HYDROGEN" in fuel:
        return "B101"
    if "NUCLEAR" in fuel:
        return "B14"
    if "LIGNITE" in fuel or "BROWN COAL" in fuel:
        return "B02"
    if "COAL" in fuel:
        return "B05"
    if "GAS" in fuel:
        return "B04"
    if "OIL SHALE" in fuel:
        return "B07"
    if "OIL" in fuel:
        return "B06"
    if "BIO" in fuel:
        return "B01"
    if "WASTE" in fuel:
        return "B17"
    if "GEOTHERM" in fuel:
        return "B09"
    return "B20"


def fuel_group_from_fuel_code(fuel_code: Any) -> str:
    fuel = str(fuel_code or "").strip().upper()
    return {
        "B01": "bio",
        "B02": "lignite",
        "B04": "gas",
        "B05": "hard_coal",
        "B06": "oil",
        "B07": "oil_shale",
        "B09": "geothermal",
        "B14": "nuclear",
        "B17": "waste",
    }.get(fuel, "other")


def fuel_group_from_raw_fuel(raw_fuel: Any) -> str:
    fuel = normalize_column_key(raw_fuel)
    if not fuel or fuel == "nan":
        return "other"
    if "nuclear" in fuel or fuel in {"b14"}:
        return "nuclear"
    if "lignite" in fuel or "browncoal" in fuel or fuel in {"b02"}:
        return "lignite"
    if "hardcoal" in fuel or ("coal" in fuel and "lignite" not in fuel) or fuel in {"b05"}:
        return "hard_coal"
    if "oilshale" in fuel or fuel in {"b07"}:
        return "oil_shale"
    if "gas" in fuel or fuel in {"b04"}:
        return "gas"
    if "oil" in fuel or fuel in {"b06"}:
        return "oil"
    if "geotherm" in fuel or fuel in {"b09"}:
        return "geothermal"
    if "waste" in fuel or "muell" in fuel or "mull" in fuel or fuel in {"b17"}:
        return "waste"
    if "bio" in fuel or fuel in {"b01"}:
        return "bio"
    if "marine" in fuel or "tidal" in fuel or "wave" in fuel:
        return "marine"
    return "other"


def fuel_group_from_row(raw_fuel: Any, fuel_code: Any | None = None) -> str:
    if fuel_code is not None:
        group = fuel_group_from_fuel_code(fuel_code)
        if group != "other":
            return group
    return fuel_group_from_raw_fuel(raw_fuel)


def map_thermal_tech(raw_tech: Any, fuel_code: str) -> str:
    fuel = str(fuel_code or "").strip().upper()
    if fuel == "B14":
        return "NUCLEAR"
    tech = str(raw_tech or "").strip().upper()
    if "CCGT" in tech:
        return "CCGT"
    if "OCGT" in tech or "OPEN CYCLE" in tech:
        return "OCGT"
    if "STEAM" in tech:
        return "STEAM"
    if "CCS" in tech:
        return "OTHERS"
    return TECH_MAP.get(tech, "OTHERS")


def is_thermal_row(raw_fuel: Any, raw_set: Any) -> bool:
    fuel = str(raw_fuel or "").strip().upper()
    set_name = str(raw_set or "").strip().upper()
    if "STORE" in set_name:
        return False
    if any(token in fuel for token in NON_THERMAL_FUEL_TOKENS):
        return False
    return fuel_group_from_raw_fuel(raw_fuel) not in OTHER_RES_FUEL_GROUPS


def has_chp_flag(raw_set: Any, raw_tech: Any) -> bool:
    set_name = str(raw_set or "").strip().upper()
    tech = str(raw_tech or "").strip().upper()
    return "CHP" in set_name or "COGEN" in set_name or "CHP" in tech


def inertia_h(fuel_code: Any, tech_norm: Any) -> float:
    fuel = str(fuel_code or "").strip().upper()
    tech = str(tech_norm or "").strip().upper()
    if fuel == "B04":
        return float(GAS_INERTIA_H_BY_TECH.get(tech, THERMAL_INERTIA_H_BY_FUEL["B04"]))
    return float(THERMAL_INERTIA_H_BY_FUEL.get(fuel, 0.0))


def allocation_heuristics(settings: Mapping[str, Any], technology: str) -> dict[str, Any]:
    """Return the siting parameters of one technology including configured overrides."""
    defaults = ALLOCATION_HEURISTICS_DEFAULTS.get(technology, {})
    root = settings.get("allocation_heuristics")
    configured = root.get(technology) if isinstance(root, Mapping) else None
    configured = dict(configured) if isinstance(configured, Mapping) else {}
    weights = configured.get("weights")
    return {
        **defaults,
        **configured,
        "weights": {**defaults.get("weights", {}), **(dict(weights) if isinstance(weights, Mapping) else {})},
    }


def default_output_dir(
    project_root: Path,
    network_dir: Path,
    subdir: str,
    output_domain: str | None = None,
) -> Path:
    domain = str(output_domain or "").strip() or "powerplants"
    if domain in {".", ".."} or any(char in domain for char in "\\/:"):
        raise ValueError(f"Invalid output_domain={domain!r}")
    root = project_root / domain / network_dir.parent.name / network_dir.name
    return root / subdir


def default_decommissioned_plants_csv(project_root: Path, network_dir: Path) -> Path:
    legacy = project_root / "grid" / "target_year_2025" / network_dir.name / "plants_with_bus.csv"
    if legacy.exists():
        return legacy
    # Reduced cases record the unreduced plant list they were built from. Its
    # DateOut column carries the retirements the brownfield stages rely on.
    manifest_path = Path(network_dir) / "scenario_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(windows_io_path(manifest_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = {}
        source = (manifest.get("paths") or {}).get("plants") if isinstance(manifest, dict) else None
        if source:
            return resolve_path(source, project_root) or legacy
    return legacy


def build_manifest(
    settings: Mapping[str, Any], outputs: Mapping[str, Path], extra: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "settings": {str(k): str(v) if isinstance(v, Path) else v for k, v in settings.items()},
        "outputs": {str(k): str(v) for k, v in outputs.items()},
    }
    if extra:
        payload.update(dict(extra))
    return payload


def discover_others_csv(base_dir: Path, *, kind: str, ref_year: int) -> Path:
    preferred_names = (
        f"{kind}_capacity_{ref_year}_tyndp2024.csv",
        f"{kind}_power_{ref_year}_tyndp2024.csv",
    )
    fallback = base_dir / preferred_names[0]
    for name in preferred_names:
        candidate = base_dir / name
        try:
            if candidate.exists():
                return candidate
        except OSError:
            return candidate

    include_tokens = {
        "other_res": ("other", "res"),
        "other_nonres": ("other", "non", "res"),
    }.get(kind)
    if include_tokens is None:
        raise ValueError(f"Unsupported others input kind: {kind}")
    exclude_tokens = ("nonres", "non_res", "non-res", "non") if kind == "other_res" else ()

    try:
        candidates = list(base_dir.rglob("*.csv")) if base_dir.exists() else []
    except OSError:
        return fallback

    scored: list[tuple[int, Path]] = []
    for path in candidates:
        name = path.name.lower()
        compact = name.replace("_", "").replace("-", "")
        if kind == "other_res" and any(token in name for token in exclude_tokens):
            continue
        if not all(token in name or token in compact for token in include_tokens):
            continue
        score = 0
        if str(ref_year) in name:
            score += 10
        if "tyndp2024" in name or "tyndp" in name:
            score += 3
        if "power" in name or "capacity" in name:
            score += 2
        scored.append((score, path))
    if not scored:
        return fallback
    scored.sort(key=lambda item: (-item[0], len(str(item[1])), str(item[1]).lower()))
    return scored[0][1]


def load_bus_country_membership(
    *,
    buses_csv: Path,
    buses_with_clusters_csv: Path | None,
    country_allocation_mode: str = "split_cluster_members",
) -> pd.DataFrame:
    buses = read_csv_auto(buses_csv)
    missing = {"bus_id", "country"} - set(buses.columns)
    if missing:
        raise KeyError(f"Missing columns in {buses_csv}: {sorted(missing)}")

    cluster_weights = pd.DataFrame(columns=["cluster_id", "country", "country_share"])
    if buses_with_clusters_csv is not None and buses_with_clusters_csv.exists():
        raw = read_csv_auto(buses_with_clusters_csv)
        if {"cluster_id", "country"}.issubset(raw.columns):
            raw["cluster_id"] = raw["cluster_id"].astype(str)
            raw["country"] = raw["country"].map(norm_country)
            cluster_weights = (
                raw.groupby(["cluster_id", "country"], as_index=False).size().rename(columns={"size": "member_buses"})
            )
            cluster_weights["cluster_total_buses"] = cluster_weights.groupby("cluster_id")["member_buses"].transform(
                "sum"
            )
            cluster_weights["country_share"] = cluster_weights["member_buses"] / cluster_weights["cluster_total_buses"]

    cluster_map = {
        str(cluster_id): group[["country", "country_share"]].to_dict("records")
        for cluster_id, group in cluster_weights.groupby("cluster_id")
    }

    rows: list[dict[str, Any]] = []
    for row in buses.itertuples(index=False):
        bus_id = str(row.bus_id)
        physical_country = norm_country(getattr(row, "country", ""))
        allocations = [{"country": physical_country, "share": 1.0, "country_source": "bus_country"}]
        if country_allocation_mode == "split_cluster_members" and bus_id in cluster_map:
            allocations = [
                {
                    "country": norm_country(item["country"]),
                    "share": float(item["country_share"]),
                    "country_source": "split_cluster_members",
                }
                for item in cluster_map[bus_id]
            ]
        for alloc in allocations:
            rows.append(
                {
                    "bus_id": bus_id,
                    "country": norm_country(alloc["country"]),
                    "membership_share": float(alloc["share"]),
                    "physical_country": physical_country,
                    "country_source": alloc["country_source"],
                    "lat": safe_float(getattr(row, "lat", np.nan), np.nan),
                    "lon": safe_float(getattr(row, "lon", np.nan), np.nan),
                }
            )
    return pd.DataFrame(rows).drop_duplicates(subset=["bus_id", "country"])


def load_country_capacity_targets(
    csv_path: Path | None,
    *,
    countries: list[str],
    ref_year: int,
    scenario: str,
    capacity_col_candidates: tuple[str, ...] = (
        "capacity_mw",
        "capacity_MW",
        "capacity",
        "installed_capacity",
        "installed_capacity_mw",
        "power_mw",
        "value_mw",
        "value",
        "mw",
    ),
    group_col_candidates: tuple[str, ...] = (),
    group_col_output: str = "target_group",
) -> tuple[dict[str, float], pd.DataFrame]:
    if csv_path is None or not csv_path.exists():
        return {}, pd.DataFrame()
    df = read_csv_auto(csv_path)
    country_col = find_column(
        df,
        (
            "country",
            "country_code",
            "country_iso",
            "country_name",
            "area",
            "region",
            "zone",
        ),
    )
    if country_col is None:
        raise KeyError(f"{csv_path.name} missing a country column.")

    year_col = find_column(df, ("year", "target_year", "ref_year", "reference_year"))
    scenario_col = find_column(df, ("scenario", "storyline", "scenario_name"))
    node_col = find_column(df, ("market_node",))
    capacity_col = next((col for col in capacity_col_candidates if col in df.columns), None)
    if capacity_col is None:
        capacity_col = find_column(df, capacity_col_candidates)
    if capacity_col is None and str(ref_year) in df.columns:
        capacity_col = str(ref_year)
    if capacity_col is None:
        year_text = str(ref_year)
        for column in df.columns:
            key = normalize_column_key(column)
            if year_text in key and ("capacity" in key or "power" in key or "mw" in key):
                capacity_col = column
                break
    if capacity_col is None:
        raise KeyError(
            f"{csv_path.name} missing capacity column. Expected one of {list(capacity_col_candidates)} or a {ref_year} MW column."
        )
    group_col = find_column(df, group_col_candidates) if group_col_candidates else None

    df = prepare_corsica_target_year(df, ref_year, year_col, csv_path)
    work = filter_to_tyndp_target_year(
        df,
        csv_path,
        ref_year=ref_year,
        year_col=year_col,
        context="country capacity target",
    )
    work["country"] = source_countries(
        work, normalize=norm_country, country_column=country_col, node_column=node_col or "market_node"
    )
    group_cols: list[str] = []
    if group_col is not None:
        work[group_col_output] = work[group_col].astype(str).str.strip().replace({"": "unspecified"})
        group_cols.append(group_col_output)
    if scenario_col is not None:
        requested = str(scenario).strip()
        work["_scenario"] = work[scenario_col].astype(str).str.strip()
        matches = scenario_mask(work["_scenario"], requested)
        if requested and matches.any():
            work = work[matches | unspecified_corsica_scenario(work, scenario_col)].copy()
    work["target_capacity_mw"] = numeric_column(work[capacity_col]).fillna(0.0)
    work = work[work["country"].isin(countries)].copy()

    passthrough_columns = [
        column
        for column in work.columns
        if column
        not in {
            country_col,
            year_col,
            scenario_col,
            capacity_col,
            group_col,
            "country",
            "_year",
            "_scenario",
            *group_cols,
        }
    ]
    rows: list[dict[str, Any]] = []
    for keys, group in work.groupby(["country", *group_cols], sort=True):
        if group_cols:
            key_values = keys if isinstance(keys, tuple) else (keys,)
            country = str(key_values[0])
            group_values = key_values[1:]
        else:
            country = str(keys[0] if isinstance(keys, tuple) else keys)
            group_values = ()
        target = float(group["target_capacity_mw"].sum())
        row: dict[str, Any] = {"country": country, "target_capacity_mw": target}
        for column, value in zip(group_cols, group_values):
            row[column] = value
        weights = group["target_capacity_mw"].clip(lower=0.0)
        weight_sum = float(weights.sum())
        for column in passthrough_columns:
            if column == "target_capacity_mw":
                continue
            if column in {"source_target_year", "target_year_assumption"}:
                row[column] = "|".join(
                    sorted(set(str(value).strip() for value in group[column].dropna() if str(value).strip()))
                )
                continue
            numeric = numeric_column(group[column])
            if numeric.notna().any():
                if weight_sum > 0.0:
                    row[column] = float((numeric.fillna(0.0) * weights).sum() / weight_sum)
                else:
                    row[column] = float(numeric.mean())
            else:
                values = sorted(set(str(value).strip() for value in group[column].dropna() if str(value).strip()))
                if values:
                    row[column] = ",".join(values)
        rows.append(row)
    grouped = pd.DataFrame(rows)
    if grouped.empty:
        return {}, pd.DataFrame(columns=["country", *group_cols, "target_capacity_mw"])
    if group_cols:
        target_dict = {
            tuple(getattr(row, column) for column in ["country", *group_cols]): float(row.target_capacity_mw)
            for row in grouped.itertuples(index=False)
        }
    else:
        target_dict = dict(zip(grouped["country"], grouped["target_capacity_mw"].astype(float)))
    return target_dict, grouped


def load_load_shares(path: Path) -> pd.DataFrame:
    return _load_shares.load_load_shares(path, normalize=norm_country, io_path=True)


def normalize_within_country(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return non-negative values normalized to one within each country."""
    if "country" not in frame.columns:
        raise KeyError("frame missing country column")
    if column not in frame.columns:
        raise KeyError(f"frame missing {column} column")
    values = numeric_column(frame[column]).fillna(0.0).clip(lower=0.0)
    totals = values.groupby(frame["country"].map(norm_country)).transform("sum")
    return pd.Series(
        np.divide(
            values.to_numpy(dtype=float),
            totals.to_numpy(dtype=float),
            out=np.zeros(len(frame), dtype=float),
            where=totals.to_numpy(dtype=float) > 0.0,
        ),
        index=frame.index,
        dtype=float,
    )


def connected_ac_bus_ids(
    buses_csv: Path,
    *,
    lines_csv: Path | None = None,
    links_csv: Path | None = None,
) -> set[str]:
    """Return connected physical AC buses, excluding converter helper nodes."""
    buses = read_csv_auto(Path(buses_csv))
    if "bus_id" not in buses.columns:
        raise KeyError(f"{buses_csv} missing bus_id")
    bus_ids = buses["bus_id"].astype(str)
    dc_values = buses["dc"] if "dc" in buses.columns else pd.Series(False, index=buses.index)
    is_dc = dc_values.astype(str).str.strip().str.lower().isin({"t", "true", "1", "yes"})
    physical_ac = set(bus_ids[~is_dc & ~bus_ids.str.lower().str.startswith("cl_dc")])

    incident: set[str] = set()
    candidate_files = (
        (Path(lines_csv) if lines_csv is not None else Path(buses_csv).with_name("lines.csv"), ("u", "v")),
        (Path(links_csv) if links_csv is not None else Path(buses_csv).with_name("links.csv"), ("bus0", "bus1")),
    )
    existing_topology_file = False
    for path, endpoints in candidate_files:
        if not path.exists():
            continue
        existing_topology_file = True
        topology = read_csv_auto(path)
        for endpoint in endpoints:
            if endpoint in topology.columns:
                incident.update(topology[endpoint].dropna().astype(str))
    return physical_ac & incident if existing_topology_file else physical_ac


def build_ac_bus_context(
    *,
    buses_csv: Path,
    bus_country_membership: pd.DataFrame,
    load_shares: pd.DataFrame | None = None,
    plant_rows: pd.DataFrame | None = None,
    res_bus_capacity: pd.DataFrame | None = None,
    res_potential: pd.DataFrame | None = None,
    decommissioned_sites: pd.DataFrame | None = None,
    lines_csv: Path | None = None,
    links_csv: Path | None = None,
) -> pd.DataFrame:
    """Build one allocation-context row per connected AC bus and model country."""
    buses = read_csv_auto(Path(buses_csv))
    keep = [column for column in ("bus_id", "lat", "lon", "voltage", "n_buses_simplified") if column in buses.columns]
    buses = buses[keep].copy()
    buses["bus_id"] = buses["bus_id"].astype(str)
    buses = buses[buses["bus_id"].isin(connected_ac_bus_ids(buses_csv, lines_csv=lines_csv, links_csv=links_csv))]

    membership = bus_country_membership.copy()
    missing = {"country", "bus_id"} - set(membership.columns)
    if missing:
        raise KeyError(f"bus_country_membership missing columns: {sorted(missing)}")
    membership["country"] = membership["country"].map(norm_country)
    membership["bus_id"] = membership["bus_id"].astype(str)
    context = membership[["country", "bus_id"]].drop_duplicates().merge(buses, how="inner", on="bus_id")
    context["represented_site_count"] = (
        numeric_column(context["n_buses_simplified"]).fillna(1.0).clip(lower=1.0)
        if "n_buses_simplified" in context.columns
        else 1.0
    )

    if load_shares is not None and not load_shares.empty:
        load = load_shares[["country", "bus_id", "load_share"]].copy()
        load["country"] = load["country"].map(norm_country)
        load["bus_id"] = load["bus_id"].astype(str)
        load = load.groupby(["country", "bus_id"], as_index=False)["load_share"].sum()
        context = context.merge(load, how="left", on=["country", "bus_id"])
    context["load_share"] = numeric_column(context.get("load_share", pd.Series(0.0, index=context.index))).fillna(0.0)

    capacity_columns = [
        "thermal_capacity_mw",
        "chp_capacity_mw",
        "current_bess_capacity_mw",
        "current_bio_capacity_mw",
        "current_waste_capacity_mw",
        "current_geothermal_capacity_mw",
        "current_marine_capacity_mw",
        "other_res_capacity_mw",
    ]
    if plant_rows is not None and not plant_rows.empty:
        plants = plant_rows.copy()
        plants["country"] = plants["country"].map(norm_country)
        plants["bus_id"] = plants["bus_id"].astype(str)
        plants["capacity_mw"] = numeric_column(plants["capacity_mw"]).fillna(0.0).clip(lower=0.0)
        plants["fuel_group"] = plants["fueltype"].map(fuel_group_from_raw_fuel)
        plants["is_thermal"] = [
            is_thermal_row(fuel, set_name) for fuel, set_name in zip(plants["fueltype"], plants["set_name"])
        ]
        plants["is_chp"] = [
            has_chp_flag(set_name, technology) for set_name, technology in zip(plants["set_name"], plants["technology"])
        ]
        plants["is_bess"] = plants["fueltype"].astype(str).str.strip().str.upper().eq("BATTERY")
        for column, mask in {
            "thermal_capacity_mw": plants["is_thermal"],
            "chp_capacity_mw": plants["is_chp"],
            "current_bess_capacity_mw": plants["is_bess"],
            "current_bio_capacity_mw": plants["fuel_group"].eq("bio"),
            "current_waste_capacity_mw": plants["fuel_group"].eq("waste"),
            "current_geothermal_capacity_mw": plants["fuel_group"].eq("geothermal"),
            "current_marine_capacity_mw": plants["fuel_group"].eq("marine"),
        }.items():
            plants[column] = plants["capacity_mw"].where(mask, 0.0)
        plants["other_res_capacity_mw"] = plants[
            [
                "current_bio_capacity_mw",
                "current_waste_capacity_mw",
                "current_geothermal_capacity_mw",
                "current_marine_capacity_mw",
            ]
        ].sum(axis=1)
        grouped = plants.groupby(["country", "bus_id"], as_index=False)[capacity_columns].sum()
        context = context.merge(grouped, how="left", on=["country", "bus_id"])
    for column in capacity_columns:
        context[column] = numeric_column(context.get(column, pd.Series(0.0, index=context.index))).fillna(0.0)
    context["thermal_chp_capacity_mw"] = context[["thermal_capacity_mw", "chp_capacity_mw"]].max(axis=1)

    res_columns = ["pv_capacity_mw", "onwind_capacity_mw", "offwind_capacity_mw"]
    if res_bus_capacity is not None and not res_bus_capacity.empty:
        res = res_bus_capacity.copy()
        res["country"] = res["country"].map(norm_country)
        res["bus_id"] = res["bus_id"].astype(str)
        # Siting proxies use all PV, so rooftop PV counts with utility PV here.
        res["technology"] = res["technology"].astype(str).str.strip().str.lower().replace({"pv_rooftop": "pv"})
        res["scenario_capacity_mw"] = numeric_column(res["scenario_capacity_mw"]).fillna(0.0).clip(lower=0.0)
        pivot = res.pivot_table(
            index=["country", "bus_id"],
            columns="technology",
            values="scenario_capacity_mw",
            aggfunc="sum",
            fill_value=0.0,
        ).reset_index()
        pivot = pivot.rename(
            columns={"pv": "pv_capacity_mw", "onwind": "onwind_capacity_mw", "offwind": "offwind_capacity_mw"}
        )
        context = context.merge(
            pivot[["country", "bus_id", *[c for c in res_columns if c in pivot.columns]]],
            how="left",
            on=["country", "bus_id"],
        )
    for column in res_columns:
        context[column] = numeric_column(context.get(column, pd.Series(0.0, index=context.index))).fillna(0.0)
    context["pv_wind_capacity_mw"] = context[res_columns].sum(axis=1)

    context["offwind_headroom_mw"] = 0.0
    if res_potential is not None and not res_potential.empty:
        potential = res_potential.copy()
        potential["country"] = potential["country"].map(norm_country)
        potential["bus_id"] = potential["bus_id"].astype(str)
        potential["technology"] = potential["technology"].astype(str).str.strip().str.lower()
        potential["p_nom_max_mw"] = numeric_column(potential["p_nom_max_mw"]).fillna(0.0).clip(lower=0.0)
        offwind = (
            potential[potential["technology"].eq("offwind")]
            .groupby(["country", "bus_id"], as_index=False)["p_nom_max_mw"]
            .sum()
        )
        context = context.drop(columns=["offwind_headroom_mw"]).merge(offwind, how="left", on=["country", "bus_id"])
        context["offwind_headroom_mw"] = (
            numeric_column(context["p_nom_max_mw"]).fillna(0.0) - context["offwind_capacity_mw"]
        ).clip(lower=0.0)
        context = context.drop(columns=["p_nom_max_mw"])

    context["decommissioned_capacity_mw"] = 0.0
    if decommissioned_sites is not None and not decommissioned_sites.empty:
        decom = decommissioned_sites.copy()
        decom["country"] = decom["country"].map(norm_country)
        decom["bus_id"] = decom["bus_id"].astype(str)
        decom = decom.groupby(["country", "bus_id"], as_index=False)["decommissioned_capacity_mw"].sum()
        context = context.drop(columns=["decommissioned_capacity_mw"]).merge(
            decom, how="left", on=["country", "bus_id"]
        )
        context["decommissioned_capacity_mw"] = numeric_column(context["decommissioned_capacity_mw"]).fillna(0.0)
    return context.sort_values(["country", "bus_id"]).reset_index(drop=True)


def require_positive_load_share_buses(load_shares: pd.DataFrame) -> pd.DataFrame:
    missing = {"country", "bus_id", "load_share"} - set(load_shares.columns)
    if missing:
        raise KeyError(f"load_shares missing columns: {sorted(missing)}")
    allowed = load_shares[["country", "bus_id", "load_share"]].copy()
    allowed["country"] = allowed["country"].map(norm_country)
    allowed["bus_id"] = allowed["bus_id"].astype(str)
    allowed["load_share"] = pd.to_numeric(allowed["load_share"], errors="coerce").fillna(0.0)
    allowed = allowed[allowed["load_share"] > 0.0].copy()
    allowed = allowed.groupby(["country", "bus_id"], as_index=False)["load_share"].sum()
    if allowed.empty:
        raise ValueError(
            "No buses with positive load_share found. Capacity disaggregation requires load-bearing buses."
        )
    return allowed


def restrict_to_load_buses(
    frame: pd.DataFrame, load_shares: pd.DataFrame, *, keep_load_share: bool = False
) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    missing = {"country", "bus_id"} - set(frame.columns)
    if missing:
        raise KeyError(f"frame missing columns for load-bus filtering: {sorted(missing)}")
    allowed = require_positive_load_share_buses(load_shares)
    out = frame.copy()
    out["country"] = out["country"].map(norm_country)
    out["bus_id"] = out["bus_id"].astype(str)
    merge_cols = ["country", "bus_id", "load_share"] if keep_load_share else ["country", "bus_id"]
    return out.merge(allowed[merge_cols], how="inner", on=["country", "bus_id"])


def decommissioning_fuel_priority(target_group: Any) -> tuple[tuple[str, ...], ...]:
    group = str(target_group or "").strip().lower()
    if group == "nuclear":
        return (("nuclear",),)
    if group == "hard_coal":
        return (("hard_coal",), ("lignite",))
    if group == "lignite":
        return (("lignite",), ("hard_coal",))
    if group == "gas":
        return (("gas",), ("oil",), ("lignite", "hard_coal"))
    if group == "oil":
        return (("oil",), ("gas",), ("lignite", "hard_coal"))
    if group == "oil_shale":
        return (("oil_shale",), ("oil",), ("gas",), ("lignite", "hard_coal"))
    return ((group,),) if group else ()


def load_decommissioned_site_basis(
    *,
    plants_with_bus_csv: Path | None,
    buses_with_clusters_csv: Path | None,
    bus_country_membership: pd.DataFrame,
    load_shares: pd.DataFrame,
    target_year: int,
    lookback_years: int = 10,
    allowed_fuel_groups: set[str] | None = None,
    require_positive_load_share: bool = True,
) -> pd.DataFrame:
    columns = [
        "country",
        "bus_id",
        "fuel_group",
        "decommissioned_capacity_mw",
        "decommissioned_date_out",
        "decommissioned_units",
        "source_fuels",
        "source_technologies",
        "source_names",
    ]
    if plants_with_bus_csv is None or not Path(plants_with_bus_csv).exists():
        return pd.DataFrame(columns=columns)
    raw = read_csv_auto(Path(plants_with_bus_csv))
    bus_col = find_column(raw, ("assigned_bus", "bus_id", "bus", "Bus"))
    fuel_col = find_column(raw, ("Fueltype", "fueltype", "fuel_type", "fuel"))
    cap_col = find_column(
        raw, ("Capacity", "capacity_mw", "installed_capacity_mw", "installed_capacity", "NetCAP", "GrossCAP")
    )
    date_out_col = find_column(raw, ("DateOut", "date_out", "retirement_year", "decommissioning_year", "Retired"))
    if bus_col is None or fuel_col is None or cap_col is None or date_out_col is None:
        return pd.DataFrame(columns=columns)
    work = raw.copy()
    work["source_bus_id"] = work[bus_col].astype(str).str.strip()
    work["decommissioned_date_out"] = numeric_column(work[date_out_col])
    work["decommissioned_capacity_mw"] = numeric_column(work[cap_col]).fillna(0.0).clip(lower=0.0)
    work["fuel_group"] = work[fuel_col].map(fuel_group_from_raw_fuel)
    if allowed_fuel_groups is not None:
        work = work[work["fuel_group"].isin(set(allowed_fuel_groups))].copy()
    start_year = int(target_year) - int(lookback_years)
    work = work[
        work["source_bus_id"].ne("")
        & work["decommissioned_date_out"].ge(start_year)
        & work["decommissioned_date_out"].lt(int(target_year))
        & work["decommissioned_capacity_mw"].gt(0.0)
    ].copy()
    if work.empty:
        return pd.DataFrame(columns=columns)

    cluster_map: dict[str, str] = {}
    if buses_with_clusters_csv is not None and Path(buses_with_clusters_csv).exists():
        clusters = read_csv_auto(Path(buses_with_clusters_csv))
        if {"bus_id", "cluster_id"}.issubset(clusters.columns):
            cluster_map = dict(zip(clusters["bus_id"].astype(str), clusters["cluster_id"].astype(str)))
    work["bus_id"] = work["source_bus_id"].map(cluster_map).fillna(work["source_bus_id"]).astype(str)

    membership = bus_country_membership[["bus_id", "country", "membership_share"]].drop_duplicates().copy()
    membership["bus_id"] = membership["bus_id"].astype(str)
    membership["country"] = membership["country"].map(norm_country)
    membership["membership_share"] = pd.to_numeric(membership["membership_share"], errors="coerce").fillna(1.0)
    work = work.merge(membership, how="inner", on="bus_id", validate="many_to_many")
    if work.empty:
        return pd.DataFrame(columns=columns)
    work["decommissioned_capacity_mw"] = work["decommissioned_capacity_mw"] * work["membership_share"].clip(lower=0.0)
    work["country"] = work["country"].map(norm_country)
    name_col = find_column(work, ("Name", "name", "plant_name", "unit_name"))
    tech_col = find_column(work, ("Technology", "technology", "plant_tech", "Tech-ID"))
    work["_source_name"] = work[name_col].astype(str).str.strip() if name_col is not None else ""
    work["_source_technology"] = work[tech_col].astype(str).str.strip() if tech_col is not None else ""
    work["_source_fuel"] = work[fuel_col].astype(str).str.strip()

    grouped = work.groupby(["country", "bus_id", "fuel_group"], as_index=False).agg(
        decommissioned_capacity_mw=("decommissioned_capacity_mw", "sum"),
        decommissioned_date_out=("decommissioned_date_out", "max"),
        decommissioned_units=("source_bus_id", "count"),
        source_fuels=("_source_fuel", lambda values: ",".join(sorted(set(str(v) for v in values if str(v).strip())))),
        source_technologies=(
            "_source_technology",
            lambda values: ",".join(sorted(set(str(v) for v in values if str(v).strip()))),
        ),
        source_names=(
            "_source_name",
            lambda values: ",".join(sorted(set(str(v) for v in values if str(v).strip()))[:10]),
        ),
    )
    if require_positive_load_share:
        grouped = restrict_to_load_buses(grouped, load_shares)
    return grouped.sort_values(
        ["country", "decommissioned_date_out", "decommissioned_capacity_mw", "bus_id"],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)


def _site_key(country: Any, bus_id: Any) -> tuple[str, str]:
    return (norm_country(country), str(bus_id))


def _decom_key(country: Any, bus_id: Any, fuel_group: Any) -> tuple[str, str, str]:
    return (norm_country(country), str(bus_id), str(fuel_group or "").strip().lower())


def allocate_units_to_decommissioned_sites(
    *,
    country: str,
    target_fuel_group: str,
    unit_sizes_mw: list[float],
    decommissioned_sites: pd.DataFrame,
    usage_mw: dict[tuple[str, str, str], float],
    used_site_fuel_groups: dict[tuple[str, str], set[str]],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    target_group = str(target_fuel_group or "").strip().lower()
    country = norm_country(country)
    positive_unit_sizes = [float(v) for v in unit_sizes_mw if float(v) > 0.0]
    if not positive_unit_sizes:
        return pd.DataFrame(), diagnostics
    unassigned = [
        {"country": country, "target_fuel_group": target_group, "unassigned_unit_mw": unit_size}
        for unit_size in positive_unit_sizes
    ]
    if decommissioned_sites.empty:
        return pd.DataFrame(), unassigned
    country_sites = decommissioned_sites[decommissioned_sites["country"].eq(country)].copy()
    if country_sites.empty:
        return pd.DataFrame(), unassigned
    country_sites = country_sites.sort_values(
        ["decommissioned_date_out", "decommissioned_capacity_mw", "bus_id"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    coal_groups = {"hard_coal", "lignite"}
    priority = decommissioning_fuel_priority(target_group)
    for unit_size in sorted(positive_unit_sizes, reverse=True):
        assigned = False
        for stage_idx, fuel_groups in enumerate(priority, start=1):
            candidates = country_sites[country_sites["fuel_group"].isin(set(fuel_groups))].copy()
            for site in candidates.itertuples(index=False):
                key = _decom_key(country, site.bus_id, site.fuel_group)
                site_key = _site_key(country, site.bus_id)
                used = float(usage_mw.get(key, 0.0))
                cap = float(site.decommissioned_capacity_mw)
                if used >= cap:
                    continue
                prior_site_groups = used_site_fuel_groups.get(site_key, set())
                if (
                    target_group in {"gas", "oil", "oil_shale"}
                    and str(site.fuel_group) in coal_groups
                    and prior_site_groups.intersection(coal_groups)
                ):
                    continue
                usage_mw[key] = used + unit_size
                used_site_fuel_groups.setdefault(site_key, set()).add(target_group)
                rows.append(
                    {
                        "country": country,
                        "bus_id": str(site.bus_id),
                        "assigned_units": 1,
                        "assigned_cap_mw": unit_size,
                        "weight": np.nan,
                        "bus_rank": 0,
                        "fallback_stage": f"decommissioned_{str(site.fuel_group)}",
                        "decommissioned_fuel_group": str(site.fuel_group),
                        "decommissioned_capacity_mw": cap,
                        "decommissioned_used_before_mw": used,
                        "decommissioned_date_out": float(site.decommissioned_date_out),
                        "decommissioning_priority_stage": int(stage_idx),
                    }
                )
                assigned = True
                break
            if assigned:
                break
        if not assigned:
            diagnostics.append({"country": country, "target_fuel_group": target_group, "unassigned_unit_mw": unit_size})
    if not rows:
        return pd.DataFrame(), diagnostics
    out = (
        pd.DataFrame(rows)
        .groupby(["country", "bus_id", "fallback_stage", "decommissioned_fuel_group"], as_index=False)
        .agg(
            assigned_units=("assigned_units", "sum"),
            assigned_cap_mw=("assigned_cap_mw", "sum"),
            weight=("weight", "first"),
            bus_rank=("bus_rank", "first"),
            decommissioned_capacity_mw=("decommissioned_capacity_mw", "first"),
            decommissioned_used_before_mw=("decommissioned_used_before_mw", "min"),
            decommissioned_date_out=("decommissioned_date_out", "max"),
            decommissioning_priority_stage=("decommissioning_priority_stage", "min"),
        )
    )
    return out, diagnostics


def source_country_mapping_from_load_shares(path: Path | None) -> dict[str, str]:
    """Map TYNDP source countries to model countries (see ``tyndp_common.load_shares``)."""
    return _load_shares.source_country_mapping_from_load_shares(path, normalize=norm_country, io_path=True)


def aggregate_targets_with_country_map(
    targets_df: pd.DataFrame,
    *,
    country_map: Mapping[str, str],
    target_countries: list[str],
    group_cols: tuple[str, ...] = (),
) -> tuple[dict[str, float], pd.DataFrame]:
    if targets_df.empty:
        return {}, targets_df
    out = targets_df.copy()
    out["country_source"] = out["country"].map(norm_country)
    out["country"] = out["country_source"].map(lambda country: country_map.get(country, country))
    out = out[out["country"].isin(set(target_countries))].copy()
    rows: list[dict[str, Any]] = []
    passthrough_columns = [
        column
        for column in out.columns
        if column not in {"country", "country_source", "target_capacity_mw", *group_cols}
    ]
    group_keys = ["country", *group_cols]
    for keys, group in out.groupby(group_keys, sort=True):
        if group_cols:
            key_values = keys if isinstance(keys, tuple) else (keys,)
            country = str(key_values[0])
            group_values = key_values[1:]
        else:
            country = str(keys[0] if isinstance(keys, tuple) else keys)
            group_values = ()
        target = float(pd.to_numeric(group["target_capacity_mw"], errors="coerce").fillna(0.0).sum())
        row: dict[str, Any] = {"country": country, "target_capacity_mw": target}
        for column, value in zip(group_cols, group_values):
            row[column] = value
        weights = pd.to_numeric(group["target_capacity_mw"], errors="coerce").fillna(0.0).clip(lower=0.0)
        weight_sum = float(weights.sum())
        for column in passthrough_columns:
            numeric = numeric_column(group[column])
            if numeric.notna().any():
                if weight_sum > 0.0:
                    row[column] = float((numeric.fillna(0.0) * weights).sum() / weight_sum)
                else:
                    row[column] = float(numeric.mean())
            else:
                values = sorted(set(str(value).strip() for value in group[column].dropna() if str(value).strip()))
                if values:
                    row[column] = ",".join(values)
        rows.append(row)
    grouped = pd.DataFrame(rows)
    if grouped.empty:
        return {}, pd.DataFrame(columns=["country", *group_cols, "target_capacity_mw", "country_source"])
    sources = (
        out.groupby(group_keys)["country_source"]
        .apply(lambda values: ",".join(sorted(set(str(value) for value in values))))
        .reset_index()
    )
    grouped = grouped.merge(sources, how="left", on=group_keys)
    if group_cols:
        target_dict = {
            tuple(getattr(row, column) for column in group_keys): float(row.target_capacity_mw)
            for row in grouped.itertuples(index=False)
        }
    else:
        target_dict = dict(zip(grouped["country"], grouped["target_capacity_mw"].astype(float)))
    return target_dict, grouped


def load_network_plant_rows(
    *,
    plants_csv: Path,
    buses_csv: Path,
    bus_country_membership: pd.DataFrame,
) -> pd.DataFrame:
    plants = read_csv_auto(plants_csv)
    buses = read_csv_auto(buses_csv)
    bus_col = "bus_id" if "bus_id" in plants.columns else ("assigned_bus" if "assigned_bus" in plants.columns else None)
    missing_required = {"Fueltype", "Technology", "Set", "Capacity"} - set(plants.columns)
    missing_plants = set(missing_required)
    if bus_col is None:
        missing_plants.add("bus_id/assigned_bus")
    missing_buses = {"bus_id", "country"} - set(buses.columns)
    if missing_plants:
        raise KeyError(f"Missing columns in {plants_csv}: {sorted(missing_plants)}")
    if missing_buses:
        raise KeyError(f"Missing columns in {buses_csv}: {sorted(missing_buses)}")

    if bus_col != "bus_id":
        plants = plants.rename(columns={bus_col: "bus_id"})
    if "n_plants" not in plants.columns:
        plants = plants.copy()
        plants["n_plants"] = 1.0

    buses = buses[["bus_id", "country"]].copy()
    buses["bus_id"] = buses["bus_id"].astype(str)
    buses["physical_country"] = buses["country"].map(norm_country)
    plants = plants.rename(columns={"country": "plant_country_raw", "country_label": "plant_country_label_raw"})
    merged = plants.merge(buses[["bus_id", "physical_country"]], how="left", on="bus_id", validate="many_to_one")
    merged = merged.merge(
        bus_country_membership[["bus_id", "country", "membership_share", "country_source"]],
        how="left",
        on="bus_id",
        validate="many_to_many",
    )
    if "country" not in merged.columns and "country_y" in merged.columns:
        merged["country"] = merged["country_y"]
    if "country" not in merged.columns and "country_x" in merged.columns:
        merged["country"] = merged["country_x"]
    merged["country"] = merged["country"].map(norm_country)
    merged["membership_share"] = pd.to_numeric(merged["membership_share"], errors="coerce").fillna(1.0)

    rows: list[dict[str, Any]] = []
    for row in merged.itertuples(index=False):
        cap = safe_float(row.Capacity)
        units = safe_float(row.n_plants)
        if cap <= 0.0:
            continue
        share = max(0.0, safe_float(getattr(row, "membership_share", 1.0), 1.0))
        rows.append(
            {
                "bus_id": str(row.bus_id),
                "country": norm_country(getattr(row, "country", "")),
                "physical_country": norm_country(getattr(row, "physical_country", "")),
                "country_source": getattr(row, "country_source", "bus_country"),
                "fueltype": str(row.Fueltype or "").strip(),
                "technology": str(row.Technology or "").strip(),
                "set_name": str(getattr(row, "Set", "") or "").strip(),
                "capacity_mw": cap * share,
                "n_plants": units * share,
            }
        )
    return pd.DataFrame(rows)


def load_res_bus_capacity(path: Path) -> pd.DataFrame:
    df = read_csv_auto(path)
    missing = {"bus_id", "country", "technology", "scenario_capacity_mw"} - set(df.columns)
    if missing:
        raise KeyError(f"{path} missing required columns: {sorted(missing)}")
    out = df.copy()
    out["country"] = out["country"].map(norm_country)
    out["bus_id"] = out["bus_id"].astype(str)
    out["technology"] = out["technology"].astype(str).str.strip().str.lower()
    for col in ("current_capacity_mw", "added_capacity_mw", "scenario_capacity_mw"):
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out


def load_res_potential(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame(columns=["bus_id", "country", "technology", "p_nom_max_mw"])
    df = read_csv_auto(path)
    if {"bus_id", "country", "technology", "p_nom_max_mw"}.issubset(df.columns):
        out = df[["bus_id", "country", "technology", "p_nom_max_mw"]].copy()
    elif {"bus_id", "country", "technology", "installable_capacity_mw"}.issubset(df.columns):
        out = df[["bus_id", "country", "technology", "installable_capacity_mw"]].rename(
            columns={"installable_capacity_mw": "p_nom_max_mw"}
        )
    else:
        raise KeyError(
            f"{path} must contain bus_id,country,technology,p_nom_max_mw "
            "or bus_id,country,technology,installable_capacity_mw."
        )
    out["country"] = out["country"].map(norm_country)
    out["bus_id"] = out["bus_id"].astype(str)
    out["technology"] = out["technology"].astype(str).str.strip().str.lower()
    out["p_nom_max_mw"] = pd.to_numeric(out["p_nom_max_mw"], errors="coerce").fillna(0.0)
    return out
