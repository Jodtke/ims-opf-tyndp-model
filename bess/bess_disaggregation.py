"""Regionalise TYNDP battery storage targets to reduced-grid buses.

Existing battery capacity is preserved and a positive national delta is
distributed over connected AC buses using current BESS, variable RES, and load
as siting proxies. The heuristic deliberately applies no synthetic site-size or
site-count limit. Charging capacity, discharging capacity, storage energy, and
effective capacity use the same bus shares.
"""

# Method and data references
# - jrc2025: JRC (2025), energy storage deployment in Europe; inventory behind the
#   current battery sites.
# - entso-e2025: ENTSO-E and ENTSOG (2025), TYNDP 2024 National Trends; national battery
#   targets.
# - jahnke2026b: Jahnke (2026), regionalisation of the European grid inputs.

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
COMMON_DIR = ROOT_DIR / "powerplants"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from powerplants_common import (
    DEFAULT_PROJECT_ROOT,
    DEFAULT_SCENARIO,
    DEFAULT_TYNDP_INPUT_DIR,
    allocation_heuristics,
    build_ac_bus_context,
    build_manifest,
    filter_to_tyndp_target_year,
    find_column,
    load_bus_country_membership,
    load_load_shares,
    load_network_plant_rows,
    load_res_bus_capacity,
    normalize_within_country,
    numeric_column,
    read_csv_auto,
    resolve_path,
    source_country_mapping_from_load_shares,
    write_json,
)

from grid.pipeline_config import load_yaml_like as load_yaml_config
from tyndp_common.constants import scenario_mask
from tyndp_common.countries import normalize_model_country as norm_country
from tyndp_common.fileio import require_existing_file
from tyndp_common.market_nodes import source_countries, split_market_node_sources
from tyndp_common.settings import RAW_DATA_ROOT
from tyndp_common.sources import prepare_corsica_target_year, unspecified_corsica_scenario
from tyndp_common.years import infer_target_year, validate_tyndp_target_year

LOG = logging.getLogger(__name__)

DEFAULT_RES_TECHNOLOGIES = ("pv", "onwind")
BATTERY_GROUP = "battery"
BESS_VALUE_COLUMNS = ("discharging_power_mw", "charging_power_mw", "capacity_mwh")


def write_bess_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, sep=";")


def default_output_dir(project_root: Path, network_dir: Path, output_domain: str | None = None) -> Path:
    domain = str(output_domain or "").strip() or "bess"
    if domain in {".", ".."} or any(char in domain for char in "\\/:"):
        raise ValueError(f"Invalid output_domain={domain!r}")
    return project_root / domain / network_dir.parent.name / network_dir.name


def normalize_res_technology(value: Any) -> str:
    tech = str(value or "").strip().lower()
    if not tech:
        return ""
    if "offshore" in tech and "wind" in tech:
        return "offwind"
    if "offwind" in tech:
        return "offwind"
    if "onshore" in tech and "wind" in tech:
        return "onwind"
    if "onwind" in tech:
        return "onwind"
    # The siting weight keeps using all PV; utility and rooftop PV are now
    # separate RES technologies. CSP stays out of the PV weight.
    if tech in {"pv", "pv_rooftop"} or "solar" in tech or "photovoltaic" in tech:
        return "pv"
    return tech


def parse_technology_list(value: Any) -> tuple[str, ...]:
    if value in (None, ""):
        return DEFAULT_RES_TECHNOLOGIES
    if isinstance(value, (list, tuple, set)):
        raw = list(value)
    else:
        raw = str(value).replace(";", ",").split(",")
    normalized = []
    for entry in raw:
        tech = normalize_res_technology(entry)
        if tech and tech not in normalized:
            normalized.append(tech)
    return tuple(normalized) or DEFAULT_RES_TECHNOLOGIES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Disaggregate national BESS targets to buses.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--network-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--target-year", type=int, default=None)
    parser.add_argument("--scenario", default=None)
    parser.add_argument("--countries", nargs="*", default=None)
    parser.add_argument("--bess-csv", type=Path, default=None)
    parser.add_argument("--bess-market-node-csv", type=Path, default=None)
    parser.add_argument("--tyndp-input-dir", type=Path, default=None)
    parser.add_argument("--buses-csv", type=Path, default=None)
    parser.add_argument("--plants-csv", type=Path, default=None)
    parser.add_argument("--buses-with-clusters-csv", type=Path, default=None)
    parser.add_argument("--load-shares-csv", type=Path, default=None)
    parser.add_argument("--res-bus-capacity-csv", type=Path, default=None)
    parser.add_argument("--country-allocation-mode", default=None)
    parser.add_argument("--res-weight-column", default=None)
    parser.add_argument("--res-technologies", default=None)
    return parser.parse_args()


def default_settings() -> dict[str, Any]:
    return {
        "scenario_name": "bess_disaggregation",
        "project_root": str(DEFAULT_PROJECT_ROOT),
        "output_project_root": None,
        "output_domain": None,
        "network_dir": None,
        "output_dir": None,
        "target_year": None,
        "scenario": DEFAULT_SCENARIO,
        "countries": None,
        "tyndp_input_dir": str(DEFAULT_TYNDP_INPUT_DIR),
        "bess_csv": None,
        # Per-market-node battery table that separates Northern Ireland (UKNI)
        # from the UK totals; None uses the raw TYNDP table, false disables it.
        "bess_market_node_csv": None,
        "buses_csv": None,
        "plants_csv": None,
        "buses_with_clusters_csv": None,
        "load_shares_csv": None,
        "res_bus_capacity_csv": None,
        "country_allocation_mode": "bus_country",
        "res_weight_column": "scenario_capacity_mw",
        "res_technologies": list(DEFAULT_RES_TECHNOLOGIES),
        "allocation_heuristics": {},
    }


def resolve_settings(args: argparse.Namespace) -> dict[str, Any]:
    settings = default_settings()
    config_dir = None
    if args.config is not None:
        cfg_path = resolve_path(args.config, Path.cwd())
        assert cfg_path is not None
        settings.update(load_yaml_config(cfg_path))
        config_dir = cfg_path.parent
    for key, value in {
        "project_root": args.project_root,
        "network_dir": args.network_dir,
        "output_dir": args.output_dir,
        "target_year": args.target_year,
        "scenario": args.scenario,
        "countries": args.countries,
        "bess_csv": args.bess_csv,
        "bess_market_node_csv": args.bess_market_node_csv,
        "tyndp_input_dir": args.tyndp_input_dir,
        "buses_csv": args.buses_csv,
        "plants_csv": args.plants_csv,
        "buses_with_clusters_csv": args.buses_with_clusters_csv,
        "load_shares_csv": args.load_shares_csv,
        "res_bus_capacity_csv": args.res_bus_capacity_csv,
        "country_allocation_mode": args.country_allocation_mode,
        "res_weight_column": args.res_weight_column,
        "res_technologies": args.res_technologies,
    }.items():
        if value is not None:
            settings[key] = value

    project_root = resolve_path(settings["project_root"], config_dir) or DEFAULT_PROJECT_ROOT
    settings["project_root"] = project_root
    output_project_root = resolve_path(settings.get("output_project_root"), config_dir) or project_root
    settings["output_project_root"] = output_project_root
    network_dir = resolve_path(settings["network_dir"], project_root)
    if network_dir is None:
        raise ValueError("network_dir is required.")
    settings["network_dir"] = network_dir
    target_year = infer_target_year(network_dir, settings.get("target_year"))
    if target_year is None:
        raise ValueError("Could not infer target_year from network_dir. Set target_year explicitly.")
    settings["target_year"] = validate_tyndp_target_year(target_year)

    tyndp_input_dir = resolve_path(settings.get("tyndp_input_dir"), project_root) or DEFAULT_TYNDP_INPUT_DIR
    settings["tyndp_input_dir"] = tyndp_input_dir
    settings["bess_csv"] = resolve_path(
        settings.get("bess_csv") or (tyndp_input_dir / f"bess_power_{int(target_year)}_tyndp2024.csv"),
        project_root,
    )
    market_node_csv = settings.get("bess_market_node_csv")
    settings["bess_market_node_csv"] = (
        None
        if market_node_csv is False
        else resolve_path(
            market_node_csv or (RAW_DATA_ROOT / "bess" / "tyndp2024" / f"battery_{int(target_year)}.csv"),
            project_root,
        )
    )
    settings["buses_csv"] = resolve_path(settings.get("buses_csv") or (network_dir / "buses.csv"), project_root)
    settings["plants_csv"] = resolve_path(settings.get("plants_csv") or (network_dir / "plants.csv"), project_root)
    settings["buses_with_clusters_csv"] = resolve_path(
        settings.get("buses_with_clusters_csv") or (network_dir / "buses_with_clusters.csv"),
        project_root,
    )
    settings["load_shares_csv"] = resolve_path(settings.get("load_shares_csv"), project_root)
    settings["res_bus_capacity_csv"] = resolve_path(settings.get("res_bus_capacity_csv"), project_root)
    settings["res_technologies"] = list(parse_technology_list(settings.get("res_technologies")))
    settings["output_dir"] = resolve_path(settings.get("output_dir"), output_project_root) or default_output_dir(
        output_project_root,
        network_dir,
        settings.get("output_domain"),
    )
    return settings


def read_bess_rows(csv_path: Path, *, ref_year: int, scenario: str) -> tuple[pd.DataFrame, str, str | None]:
    """Read one TYNDP battery table for the target year and scenario.

    Returns the rows with ``source_country`` and the standard value columns,
    the country column and the market-node column (``None`` if absent).
    """
    df = read_csv_auto(csv_path)
    country_col = find_column(df, ("country", "country_code", "country_model", "area", "zone"))
    if country_col is None:
        raise KeyError(f"{csv_path.name} missing a country column.")
    year_col = find_column(df, ("year", "target_year", "ref_year", "reference_year"))
    scenario_col = find_column(df, ("scenario", "storyline", "scenario_name"))
    discharge_col = find_column(
        df,
        (
            "discharging_power_mw",
            "discharge_power_mw",
            "power_mw",
            "capacity_mw",
            "net_maximum_capacity_generation_perspective",
        ),
    )
    if discharge_col is None:
        raise KeyError(f"{csv_path.name} missing discharging power column.")
    charge_col = find_column(
        df,
        (
            "charging_power_mw",
            "charge_power_mw",
            "charging_mw",
            "net_maximum_capacity_demand_perspective",
        ),
    )
    energy_col = find_column(df, ("capacity_mwh", "energy_mwh", "storage_capacity_mwh"))
    if energy_col is None:
        energy_col = find_column(df, ("storage_capacity",))
    eff_col = find_column(
        df,
        ("eff", "efficiency", "average_efficiency", "roundtrip_efficiency", "round_trip_efficiency"),
    )
    node_col = find_column(df, ("market_node",))

    df = prepare_corsica_target_year(df, ref_year, year_col, csv_path)
    work = filter_to_tyndp_target_year(
        df,
        csv_path,
        ref_year=ref_year,
        year_col=year_col,
        context="BESS country target",
    )
    work["source_country"] = source_countries(
        work, normalize=norm_country, country_column=country_col, node_column=node_col or "market_node"
    )
    if scenario_col is not None:
        requested = str(scenario or "").strip()
        matches = scenario_mask(work[scenario_col], requested)
        if requested and matches.any():
            work = work[matches | unspecified_corsica_scenario(work, scenario_col)].copy()
    work["discharging_power_mw"] = numeric_column(work[discharge_col]).fillna(0.0)
    work["charging_power_mw"] = (
        numeric_column(work[charge_col]).fillna(0.0) if charge_col is not None else work["discharging_power_mw"]
    )
    work["capacity_mwh"] = numeric_column(work[energy_col]).fillna(0.0) if energy_col is not None else 0.0
    work["eff"] = numeric_column(work[eff_col]).fillna(1.0) if eff_col is not None else 1.0
    work["eff"] = work["eff"].replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(lower=0.0)
    return work, country_col, node_col


def load_bess_country_targets(
    csv_path: Path,
    *,
    ref_year: int,
    scenario: str,
    country_map: Mapping[str, str],
    target_countries: list[str] | None,
    market_node_csv: Path | None = None,
) -> pd.DataFrame:
    work, _country_col, node_col = read_bess_rows(csv_path, ref_year=ref_year, scenario=scenario)
    if node_col is None and market_node_csv is not None:
        # The prepared table reports Northern Ireland within UK; move the UKNI
        # values of the raw per-node table to their own source country.
        nodes, node_country_col, _node_col = read_bess_rows(market_node_csv, ref_year=ref_year, scenario=scenario)
        work = split_market_node_sources(
            work,
            nodes,
            value_columns=BESS_VALUE_COLUMNS,
            normalize=norm_country,
            country_column="source_country",
            node_country_column=node_country_col,
        )
    work["country"] = work["source_country"].map(lambda source: norm_country(country_map.get(source, source)))
    work["effective_capacity_mw"] = work["discharging_power_mw"] * work["eff"]
    work = work[work["country"].astype(str).str.strip().ne("")].copy()
    if target_countries:
        work = work[work["country"].isin(set(target_countries))].copy()

    if work.empty:
        return pd.DataFrame(
            columns=[
                "country",
                "target_year",
                "scenario",
                "discharging_power_mw",
                "charging_power_mw",
                "capacity_mwh",
                "eff",
                "effective_capacity_mw",
                "source_countries",
            ]
        )

    grouped = (
        work.groupby("country", as_index=False)
        .agg(
            discharging_power_mw=("discharging_power_mw", "sum"),
            charging_power_mw=("charging_power_mw", "sum"),
            capacity_mwh=("capacity_mwh", "sum"),
            effective_capacity_mw=("effective_capacity_mw", "sum"),
            source_countries=(
                "source_country",
                lambda values: ",".join(sorted(set(str(value) for value in values if str(value).strip()))),
            ),
            source_target_year=(
                "source_target_year",
                lambda values: ",".join(sorted(set(str(value) for value in values.dropna()))),
            ),
            target_year_assumption=("target_year_assumption", lambda values: "|".join(sorted(set(values) - {""}))),
        )
        .sort_values("country")
        .reset_index(drop=True)
    )
    grouped["eff"] = np.divide(
        grouped["effective_capacity_mw"],
        grouped["discharging_power_mw"],
        out=np.ones(len(grouped), dtype=float),
        where=grouped["discharging_power_mw"].to_numpy(dtype=float) > 0.0,
    )
    grouped["target_year"] = int(ref_year)
    grouped["scenario"] = str(scenario)
    return grouped[
        [
            "country",
            "target_year",
            "scenario",
            "discharging_power_mw",
            "charging_power_mw",
            "capacity_mwh",
            "eff",
            "effective_capacity_mw",
            "source_countries",
            "source_target_year",
            "target_year_assumption",
        ]
    ]


def build_current_battery_basis(plant_rows: pd.DataFrame) -> pd.DataFrame:
    if plant_rows.empty:
        return pd.DataFrame(columns=["country", "bus_id", "current_battery_capacity_mw", "current_battery_share"])
    basis = plant_rows[plant_rows["fueltype"].astype(str).str.upper().eq("BATTERY")].copy()
    if basis.empty:
        return pd.DataFrame(columns=["country", "bus_id", "current_battery_capacity_mw", "current_battery_share"])
    basis = (
        basis.groupby(["country", "bus_id"], as_index=False)["capacity_mw"]
        .sum()
        .rename(columns={"capacity_mw": "current_battery_capacity_mw"})
    )
    total = basis.groupby("country")["current_battery_capacity_mw"].transform("sum")
    basis["current_battery_share"] = np.divide(
        basis["current_battery_capacity_mw"],
        total,
        out=np.zeros(len(basis), dtype=float),
        where=total.to_numpy(dtype=float) > 0.0,
    )
    return basis


def build_res_weight_basis(
    res_bus_capacity: pd.DataFrame,
    *,
    weight_column: str,
    technologies: tuple[str, ...],
) -> pd.DataFrame:
    if weight_column not in res_bus_capacity.columns:
        raise KeyError(f"res_bus_capacity_csv missing configured weight column: {weight_column}")
    basis = res_bus_capacity.copy()
    basis["technology"] = basis["technology"].map(normalize_res_technology)
    basis = basis[basis["technology"].isin(set(technologies))].copy()
    if basis.empty:
        return pd.DataFrame(columns=["country", "bus_id", "res_weight_mw", "res_weight_share", "res_technologies"])
    basis["res_weight_mw"] = pd.to_numeric(basis[weight_column], errors="coerce").fillna(0.0)
    basis = basis[basis["res_weight_mw"] > 0.0].copy()
    if basis.empty:
        return pd.DataFrame(columns=["country", "bus_id", "res_weight_mw", "res_weight_share", "res_technologies"])
    grouped = (
        basis.groupby(["country", "bus_id"], as_index=False)
        .agg(
            res_weight_mw=("res_weight_mw", "sum"),
            res_technologies=(
                "technology",
                lambda values: ",".join(sorted(set(str(value) for value in values if str(value).strip()))),
            ),
        )
        .sort_values(["country", "bus_id"])
        .reset_index(drop=True)
    )
    total = grouped.groupby("country")["res_weight_mw"].transform("sum")
    grouped["res_weight_share"] = np.divide(
        grouped["res_weight_mw"],
        total,
        out=np.zeros(len(grouped), dtype=float),
        where=total.to_numpy(dtype=float) > 0.0,
    )
    return grouped


def build_load_share_basis(load_shares: pd.DataFrame) -> pd.DataFrame:
    if load_shares.empty:
        return pd.DataFrame(columns=["country", "bus_id", "load_share"])
    basis = load_shares[["country", "bus_id", "load_share"]].copy()
    basis["country"] = basis["country"].map(norm_country)
    basis["bus_id"] = basis["bus_id"].astype(str)
    basis["load_share"] = pd.to_numeric(basis["load_share"], errors="coerce").fillna(0.0)
    basis = basis[basis["load_share"] > 0.0].copy()
    if basis.empty:
        return pd.DataFrame(columns=["country", "bus_id", "load_share"])
    basis = basis.groupby(["country", "bus_id"], as_index=False)["load_share"].sum()
    total = basis.groupby("country")["load_share"].transform("sum")
    basis["load_share"] = np.divide(
        basis["load_share"],
        total,
        out=np.zeros(len(basis), dtype=float),
        where=total.to_numpy(dtype=float) > 0.0,
    )
    return basis


def restrict_to_eligible_buses(frame: pd.DataFrame, eligible_buses: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    out = frame.copy()
    out["country"] = out["country"].map(norm_country)
    out["bus_id"] = out["bus_id"].astype(str)
    allowed = eligible_buses[["country", "bus_id"]].drop_duplicates().copy()
    allowed["country"] = allowed["country"].map(norm_country)
    allowed["bus_id"] = allowed["bus_id"].astype(str)
    return out.merge(allowed, how="inner", on=["country", "bus_id"])


def renormalize_country_shares(frame: pd.DataFrame, *, value_col: str, share_col: str) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    out = frame.copy()
    out[value_col] = pd.to_numeric(out[value_col], errors="coerce").fillna(0.0)
    total = out.groupby("country")[value_col].transform("sum")
    out[share_col] = np.divide(
        out[value_col],
        total,
        out=np.zeros(len(out), dtype=float),
        where=total.to_numpy(dtype=float) > 0.0,
    )
    return out


def build_bess_delta_candidates(
    country: str,
    ac_context: pd.DataFrame,
    current_basis: pd.DataFrame,
    res_basis: pd.DataFrame,
    settings: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, float], dict[str, float]]:
    candidates = ac_context[ac_context["country"].eq(country)].copy()
    current = current_basis[current_basis["country"].eq(country)]
    res = res_basis[res_basis["country"].eq(country)]
    current_lookup = (
        current.set_index("bus_id")["current_battery_capacity_mw"].astype(float).to_dict() if not current.empty else {}
    )
    res_lookup = res.set_index("bus_id")["res_weight_mw"].astype(float).to_dict() if not res.empty else {}
    candidates["current_battery_capacity_mw"] = candidates["bus_id"].map(current_lookup).fillna(0.0)
    candidates["res_weight_mw"] = candidates["bus_id"].map(res_lookup).fillna(0.0)
    weights = allocation_heuristics(settings, "bess")["weights"]
    score_columns = {
        "current_bess": "current_battery_capacity_mw",
        "pv_wind_capacity": "pv_wind_capacity_mw",
        "load_share": "load_share",
    }
    candidates["score"] = 0.0
    for key, raw_weight in weights.items():
        column = score_columns.get(str(key))
        weight = float(raw_weight or 0.0)
        if column in candidates.columns and weight > 0.0:
            candidates["score"] += weight * normalize_within_country(candidates, column)
    return candidates, current_lookup, res_lookup


def allocate_country(
    *,
    target_row: Mapping[str, Any],
    ac_context: pd.DataFrame,
    current_basis: pd.DataFrame,
    res_basis: pd.DataFrame,
    settings: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    country = str(target_row["country"])
    target_discharge = float(target_row.get("discharging_power_mw", 0.0) or 0.0)
    target_charge = float(target_row.get("charging_power_mw", 0.0) or 0.0)
    target_energy = float(target_row.get("capacity_mwh", 0.0) or 0.0)
    eff = float(target_row.get("eff", 1.0) or 1.0)
    target_effective = float(target_row.get("effective_capacity_mw", target_discharge * eff) or 0.0)
    candidates, current_lookup, res_lookup = build_bess_delta_candidates(
        country, ac_context, current_basis, res_basis, settings
    )
    current_total = float(sum(current_lookup.values()))
    if current_total > target_discharge and current_total > 0.0:
        baseline_scale = target_discharge / current_total
        remaining = 0.0
        baseline_mode = "baseline_proportional_downscale"
    else:
        baseline_scale = 1.0
        remaining = max(0.0, target_discharge - current_total)
        baseline_mode = "baseline_preserved"
    baseline = {
        str(bus_id): float(capacity) * baseline_scale
        for bus_id, capacity in current_lookup.items()
        if float(capacity) > 0.0
    }
    delta_frame = candidates.copy()
    delta_frame["allocated_delta_mw"] = 0.0
    delta_source = ""
    if remaining > 1e-9 and not delta_frame.empty:
        scores = pd.to_numeric(delta_frame["score"], errors="coerce").fillna(0.0).clip(lower=0.0)
        score_total = float(scores.sum())
        if score_total > 0.0:
            delta_frame["allocated_delta_mw"] = remaining * scores / score_total
            delta_source = "weighted_delta_all_ac"
            remaining = 0.0
        else:
            load_scores = (
                pd.to_numeric(
                    delta_frame.get("load_share", pd.Series(0.0, index=delta_frame.index)),
                    errors="coerce",
                )
                .fillna(0.0)
                .clip(lower=0.0)
            )
            load_total = float(load_scores.sum())
            if load_total > 0.0:
                delta_frame["allocated_delta_mw"] = remaining * load_scores / load_total
                delta_source = "load_share_delta_fallback"
                remaining = 0.0
    delta = (
        delta_frame.set_index("bus_id")["allocated_delta_mw"].astype(float).to_dict() if not delta_frame.empty else {}
    )
    allocated_discharge = float(sum(baseline.values()) + sum(delta.values()))
    context_lookup = candidates.set_index("bus_id") if not candidates.empty else pd.DataFrame()
    res_total = float(sum(res_lookup.values()))
    rows: list[dict[str, Any]] = []
    for bus_id in sorted(set(baseline) | {str(bus) for bus, value in delta.items() if value > 1e-9}):
        baseline_mw = float(baseline.get(bus_id, 0.0))
        added_mw = float(delta.get(bus_id, 0.0))
        discharge_mw = baseline_mw + added_mw
        if discharge_mw <= 1e-9:
            continue
        share = discharge_mw / target_discharge if target_discharge > 0.0 else 0.0
        context_row = context_lookup.loc[bus_id] if not context_lookup.empty and bus_id in context_lookup.index else {}
        rows.append(
            {
                "target_year": int(target_row["target_year"]),
                "scenario": str(target_row["scenario"]),
                "country": country,
                "bus_id": bus_id,
                "capacity_share": share,
                "discharging_power_mw": discharge_mw,
                "charging_power_mw": target_charge * share,
                "capacity_mwh": target_energy * share,
                "eff": eff,
                "effective_capacity_mw": discharge_mw * eff,
                "capacity_mw": discharge_mw * eff,
                "current_battery_capacity_mw": float(current_lookup.get(bus_id, 0.0)),
                "current_battery_share": float(current_lookup.get(bus_id, 0.0)) / current_total
                if current_total > 0.0
                else 0.0,
                "res_weight_mw": float(res_lookup.get(bus_id, 0.0)),
                "res_weight_share": float(res_lookup.get(bus_id, 0.0)) / res_total if res_total > 0.0 else 0.0,
                "load_share_fallback": float(context_row.get("load_share", 0.0)),
                "current_allocated_mw": baseline_mw,
                "added_allocated_mw": added_mw,
                "current_allocation_source": baseline_mode if baseline_mw > 0.0 else "",
                "added_allocation_source": delta_source if added_mw > 0.0 else "",
                "technology": BATTERY_GROUP,
                "n_units": 1,
                "unit_capacity_mw": discharge_mw * eff,
                "unit_id": f"battery|{country}|{bus_id}",
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["country", "bus_id"]).reset_index(drop=True)
    diag = {
        "country": country,
        "target_discharging_power_mw": target_discharge,
        "target_effective_capacity_mw": target_effective,
        "allocated_discharging_power_mw": allocated_discharge,
        "allocated_effective_capacity_mw": allocated_discharge * eff,
        "unallocated_discharging_power_mw": float(max(0.0, remaining)),
        "current_battery_basis_mw": current_total,
        "res_weight_basis_mw": res_total,
        "current_allocated_mw": float(sum(baseline.values())),
        "added_allocated_mw": float(sum(delta.values())),
        "added_allocation_source": delta_source,
        "n_allocated_buses": int(len(out)),
    }
    return out, diag


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = resolve_settings(parse_args())
    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    buses_csv = require_existing_file(
        settings.get("buses_csv"),
        "buses_csv",
        "Provide the reduced-grid buses.csv for the target network case.",
    )
    plants_csv = require_existing_file(
        settings.get("plants_csv"),
        "plants_csv",
        "Provide the reduced-grid plants.csv for the target network case.",
    )
    bess_csv = require_existing_file(
        settings.get("bess_csv"),
        "bess_csv",
        "Prepare bess_power_<year>_tyndp2024.csv first.",
    )
    res_bus_capacity_csv = require_existing_file(
        settings.get("res_bus_capacity_csv"),
        "res_bus_capacity_csv",
        "Run the RES bus capacity preprocessing for the same network case.",
    )
    buses_with_clusters_csv = settings.get("buses_with_clusters_csv")
    load_shares_csv = require_existing_file(
        settings.get("load_shares_csv"),
        "load_shares_csv",
        "Provide the load-share output for the BESS siting score.",
    )

    bus_country_membership = load_bus_country_membership(
        buses_csv=buses_csv,
        buses_with_clusters_csv=buses_with_clusters_csv,
        country_allocation_mode=str(settings.get("country_allocation_mode", "bus_country")),
    )
    plant_rows = load_network_plant_rows(
        plants_csv=plants_csv,
        buses_csv=buses_csv,
        bus_country_membership=bus_country_membership,
    )
    raw_load_shares = load_load_shares(load_shares_csv)
    load_basis = build_load_share_basis(raw_load_shares)
    res_bus_capacity = load_res_bus_capacity(res_bus_capacity_csv)
    ac_context = build_ac_bus_context(
        buses_csv=buses_csv,
        bus_country_membership=bus_country_membership,
        load_shares=raw_load_shares,
        plant_rows=plant_rows,
        res_bus_capacity=res_bus_capacity,
    )
    allowed_buses = ac_context[["country", "bus_id"]].drop_duplicates().copy()

    current_battery_basis = build_current_battery_basis(plant_rows)
    current_battery_basis = restrict_to_eligible_buses(current_battery_basis, allowed_buses)
    current_battery_basis = renormalize_country_shares(
        current_battery_basis,
        value_col="current_battery_capacity_mw",
        share_col="current_battery_share",
    )

    res_weight_basis = build_res_weight_basis(
        res_bus_capacity,
        weight_column=str(settings.get("res_weight_column", "scenario_capacity_mw")),
        technologies=tuple(settings.get("res_technologies") or DEFAULT_RES_TECHNOLOGIES),
    )
    res_weight_basis = restrict_to_eligible_buses(res_weight_basis, allowed_buses)
    res_weight_basis = renormalize_country_shares(
        res_weight_basis,
        value_col="res_weight_mw",
        share_col="res_weight_share",
    )
    country_map = source_country_mapping_from_load_shares(load_shares_csv)

    countries = settings.get("countries") or sorted(
        bus_country_membership["country"].dropna().astype(str).unique().tolist()
    )
    countries = [norm_country(country) for country in countries]
    targets = load_bess_country_targets(
        bess_csv,
        ref_year=int(settings["target_year"]),
        scenario=str(settings["scenario"]),
        country_map=country_map,
        target_countries=countries,
        market_node_csv=settings.get("bess_market_node_csv"),
    )

    eligible_bus_counts = ac_context.groupby("country")["bus_id"].nunique().to_dict()
    allocation_frames: list[pd.DataFrame] = []
    diag_rows: list[dict[str, Any]] = []
    for target_row in targets.itertuples(index=False):
        country = str(target_row.country)
        source_country = str(target_row.source_countries).split(",")[0]
        allocation, diag = allocate_country(
            target_row=target_row._asdict(),
            ac_context=ac_context,
            current_basis=current_battery_basis,
            res_basis=res_weight_basis,
            settings=settings,
        )
        if not allocation.empty:
            allocation["source_country"] = source_country
        diag.update(
            {
                "source_country": source_country,
                "eligible_bus_count": int(eligible_bus_counts.get(country, 0)),
            }
        )
        allocation_frames.append(allocation)
        diag_rows.append(diag)

    bus_out = (
        pd.concat(allocation_frames, ignore_index=True)
        if allocation_frames
        else pd.DataFrame(
            columns=[
                "target_year",
                "scenario",
                "country",
                "source_country",
                "bus_id",
                "capacity_share",
                "discharging_power_mw",
                "charging_power_mw",
                "capacity_mwh",
                "eff",
                "effective_capacity_mw",
                "capacity_mw",
                "current_battery_capacity_mw",
                "current_battery_share",
                "res_weight_mw",
                "res_weight_share",
                "load_share_fallback",
                "current_allocated_mw",
                "added_allocated_mw",
                "current_allocation_source",
                "added_allocation_source",
                "technology",
                "n_units",
                "unit_capacity_mw",
                "unit_id",
            ]
        )
    )
    diag_df = pd.DataFrame(
        diag_rows,
        columns=[
            "country",
            "source_country",
            "eligible_bus_count",
            "target_discharging_power_mw",
            "target_effective_capacity_mw",
            "allocated_discharging_power_mw",
            "allocated_effective_capacity_mw",
            "unallocated_discharging_power_mw",
            "current_battery_basis_mw",
            "res_weight_basis_mw",
            "current_allocated_mw",
            "added_allocated_mw",
            "added_allocation_source",
            "n_allocated_buses",
        ],
    )

    outputs = {
        "bess_capacity_country_bus": output_dir / "bess_capacity_country_bus.csv",
        "bess_country_targets": output_dir / "bess_country_targets.csv",
        "bess_current_battery_basis_bus": output_dir / "bess_current_battery_basis_bus.csv",
        "bess_res_weight_basis_bus": output_dir / "bess_res_weight_basis_bus.csv",
        "bess_load_share_basis_bus": output_dir / "bess_load_share_basis_bus.csv",
        "bess_allocation_diagnostics": output_dir / "bess_allocation_diagnostics.csv",
        "manifest": output_dir / "bess_disaggregation_manifest.json",
    }
    write_bess_csv(outputs["bess_capacity_country_bus"], bus_out)
    write_bess_csv(outputs["bess_country_targets"], targets)
    write_bess_csv(outputs["bess_current_battery_basis_bus"], current_battery_basis)
    write_bess_csv(outputs["bess_res_weight_basis_bus"], res_weight_basis)
    write_bess_csv(outputs["bess_load_share_basis_bus"], load_basis)
    write_bess_csv(outputs["bess_allocation_diagnostics"], diag_df)
    write_json(
        outputs["manifest"],
        build_manifest(
            settings,
            outputs,
            {
                "allocated_discharging_power_mw": float(bus_out["discharging_power_mw"].sum())
                if not bus_out.empty
                else 0.0,
                "allocated_effective_capacity_mw": float(bus_out["effective_capacity_mw"].sum())
                if not bus_out.empty
                else 0.0,
                "n_countries": int(targets["country"].nunique()) if not targets.empty else 0,
                "allocation_resolution": "reduced_bus_aggregation_aware",
                "unallocated_discharging_power_mw": float(diag_df["unallocated_discharging_power_mw"].sum())
                if not diag_df.empty
                else 0.0,
            },
        ),
    )
    LOG.info("wrote BESS disaggregation outputs to %s", output_dir)


if __name__ == "__main__":
    main()
