"""Regionalise non-standard renewable technologies from TYNDP to buses.

Technologies outside PV, onshore wind, and offshore wind are allocated per
model country and technology. Existing sites of the same type keep their
capacity; a positive national delta goes to these sites first, then to recently
decommissioned sites of the same type, and finally to connected AC buses
weighted by a technology-specific composite score. Marine capacity is
restricted to offshore-wind eligible buses, and geothermal capacity is only
placed at existing geothermal sites. The aim is not to optimise siting, but to
document a deterministic and auditable allocation rule for residual RES
categories.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from powerplants_common import (
    DEFAULT_OTHERS_INPUT_DIR,
    DEFAULT_PROJECT_ROOT,
    DEFAULT_SCENARIO,
    DEFAULT_TYNDP_INPUT_DIR,
    aggregate_targets_with_country_map,
    allocation_heuristics,
    build_ac_bus_context,
    build_manifest,
    default_decommissioned_plants_csv,
    default_output_dir,
    discover_others_csv,
    load_bus_country_membership,
    load_country_capacity_targets,
    load_decommissioned_site_basis,
    load_load_shares,
    load_network_plant_rows,
    load_res_bus_capacity,
    load_res_potential,
    normalize_column_key,
    normalize_within_country,
    read_csv_auto,
    resolve_path,
    source_country_mapping_from_load_shares,
    write_csv,
    write_json,
)

from grid.pipeline_config import load_yaml_like as load_yaml_config
from tyndp_common.countries import normalize_model_country as norm_country
from tyndp_common.fileio import require_existing_file
from tyndp_common.years import infer_target_year, validate_tyndp_target_year

LOG = logging.getLogger(__name__)

POTENTIAL_TECHS = ("pv", "onwind", "offwind")
DECOMMISSIONING_OTHER_RES_KINDS = {"bio", "waste", "geothermal"}
OTHER_RES_TECH_GROUP = "other_res_technology"

SCORE_CONTEXT_COLUMNS = {
    "chp_capacity": "chp_capacity_mw",
    "thermal_capacity": "thermal_capacity_mw",
    "thermal_chp_capacity": "thermal_chp_capacity_mw",
    "load_share": "load_share",
    "other_res_capacity": "other_res_capacity_mw",
    "offwind_headroom": "offwind_headroom_mw",
    "offwind_capacity": "offwind_capacity_mw",
}


def normalize_res_technology(value: Any) -> str:
    key = normalize_column_key(value)
    if "offshore" in key and "wind" in key:
        return "offwind"
    if "offwind" in key or key in {"windoffshore", "windoff"}:
        return "offwind"
    if "onshore" in key and "wind" in key:
        return "onwind"
    if "onwind" in key or key in {"windonshore", "windon"}:
        return "onwind"
    if "solar" in key or "photovoltaic" in key or key == "pv":
        return "pv"
    return str(value or "").strip().lower()


def normalize_other_res_technology(value: Any) -> str:
    key = normalize_column_key(value)
    if any(token in key for token in ("marine", "tidal", "wave", "ocean")):
        return "marine"
    if not key or key == "nan":
        return "unspecified"
    return key


def is_undefined_other_res(value: Any) -> bool:
    key = normalize_other_res_technology(value)
    return (
        not key
        or key == "nan"
        or "notdefined" in key
        or "splittingnotknown" in key
        or "undefined" in key
        or "unspecified" in key
    )


def other_res_kind(value: Any) -> str:
    key = normalize_other_res_technology(value)
    if key == "marine":
        return "marine"
    if is_undefined_other_res(value):
        return "undefined"
    if "waste" in key or "muell" in key or "mull" in key:
        return "waste"
    if "geotherm" in key:
        return "geothermal"
    if "bio" in key or "biomass" in key:
        return "bio"
    return "undefined"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evidence-based Other RES disaggregation.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--network-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--target-year", type=int, default=None)
    parser.add_argument("--scenario", default=None)
    parser.add_argument("--countries", nargs="*", default=None)
    parser.add_argument("--other-res-csv", type=Path, default=None)
    parser.add_argument("--others-input-dir", type=Path, default=None)
    parser.add_argument("--res-bus-capacity-csv", type=Path, default=None)
    parser.add_argument("--res-potential-csv", type=Path, default=None)
    parser.add_argument("--res-capacity-cells-nc", type=Path, default=None)
    parser.add_argument("--res-bus-lookup-csv", type=Path, default=None)
    parser.add_argument("--load-shares-csv", type=Path, default=None)
    parser.add_argument("--buses-csv", type=Path, default=None)
    parser.add_argument("--plants-csv", type=Path, default=None)
    parser.add_argument("--buses-with-clusters-csv", type=Path, default=None)
    parser.add_argument("--decommissioned-plants-csv", type=Path, default=None)
    return parser.parse_args()


def default_settings() -> dict[str, Any]:
    return {
        "scenario_name": "other_res_disaggregation",
        "project_root": str(DEFAULT_PROJECT_ROOT),
        "output_project_root": None,
        "output_domain": None,
        "network_dir": None,
        "output_dir": None,
        "target_year": None,
        "scenario": DEFAULT_SCENARIO,
        "countries": None,
        "tyndp_input_dir": str(DEFAULT_TYNDP_INPUT_DIR),
        "others_input_dir": str(DEFAULT_OTHERS_INPUT_DIR),
        "other_res_csv": None,
        "res_bus_capacity_csv": None,
        "res_potential_csv": None,
        "res_capacity_cells_nc": None,
        "res_bus_lookup_csv": None,
        "load_shares_csv": None,
        "buses_csv": None,
        "plants_csv": None,
        "buses_with_clusters_csv": None,
        "decommissioned_plants_csv": None,
        "decommissioning_lookback_years": 10,
        "country_allocation_mode": "bus_country",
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
        "other_res_csv": args.other_res_csv,
        "others_input_dir": args.others_input_dir,
        "res_bus_capacity_csv": args.res_bus_capacity_csv,
        "res_potential_csv": args.res_potential_csv,
        "res_capacity_cells_nc": args.res_capacity_cells_nc,
        "res_bus_lookup_csv": args.res_bus_lookup_csv,
        "load_shares_csv": args.load_shares_csv,
        "buses_csv": args.buses_csv,
        "plants_csv": args.plants_csv,
        "buses_with_clusters_csv": args.buses_with_clusters_csv,
        "decommissioned_plants_csv": args.decommissioned_plants_csv,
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
    tyndp_dir = resolve_path(settings.get("tyndp_input_dir"), project_root) or DEFAULT_TYNDP_INPUT_DIR
    settings["tyndp_input_dir"] = tyndp_dir
    others_input_dir = resolve_path(settings.get("others_input_dir"), project_root) or tyndp_dir
    settings["others_input_dir"] = others_input_dir
    settings["other_res_csv"] = resolve_path(settings.get("other_res_csv"), others_input_dir) or discover_others_csv(
        others_input_dir, kind="other_res", ref_year=target_year
    )
    settings["res_bus_capacity_csv"] = resolve_path(settings.get("res_bus_capacity_csv"), project_root)
    settings["res_potential_csv"] = resolve_path(settings.get("res_potential_csv"), project_root)
    settings["res_capacity_cells_nc"] = resolve_path(settings.get("res_capacity_cells_nc"), project_root)
    settings["res_bus_lookup_csv"] = resolve_path(settings.get("res_bus_lookup_csv"), project_root)
    settings["load_shares_csv"] = resolve_path(settings.get("load_shares_csv"), project_root)
    settings["buses_csv"] = resolve_path(settings.get("buses_csv"), project_root) or network_dir / "buses.csv"
    settings["plants_csv"] = resolve_path(settings.get("plants_csv"), project_root) or network_dir / "plants.csv"
    settings["buses_with_clusters_csv"] = (
        resolve_path(settings.get("buses_with_clusters_csv"), project_root) or network_dir / "buses_with_clusters.csv"
    )
    settings["decommissioned_plants_csv"] = resolve_path(
        settings.get("decommissioned_plants_csv"), project_root
    ) or default_decommissioned_plants_csv(project_root, network_dir)
    settings["output_dir"] = resolve_path(settings.get("output_dir"), output_project_root) or default_output_dir(
        output_project_root,
        network_dir,
        "other_res",
        settings.get("output_domain"),
    )
    return settings


def normalize_potential_from_capacity(cap: pd.DataFrame) -> pd.DataFrame:
    # Supports long files with p_nom_max_mw already present and the standard
    # RES capacity summary if future runs add the potential column there.
    if "p_nom_max_mw" in cap.columns:
        return cap[["country", "bus_id", "technology", "p_nom_max_mw"]].copy()
    wide_cols = {
        "pv": ["pv_p_nom_max_mw", "p_nom_max_pv_mw", "pv_installable_capacity_mw"],
        "onwind": ["onwind_p_nom_max_mw", "p_nom_max_onwind_mw", "onwind_installable_capacity_mw"],
        "offwind": ["offwind_p_nom_max_mw", "p_nom_max_offwind_mw", "offwind_installable_capacity_mw"],
    }
    rows: list[pd.DataFrame] = []
    for tech, candidates in wide_cols.items():
        col = next((candidate for candidate in candidates if candidate in cap.columns), None)
        if col is not None:
            rows.append(cap[["country", "bus_id", col]].rename(columns={col: "p_nom_max_mw"}).assign(technology=tech))
    return (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["country", "bus_id", "technology", "p_nom_max_mw"])
    )


def load_potential_from_cells_nc(cells_nc: Path | None, bus_lookup_csv: Path | None) -> pd.DataFrame:
    if cells_nc is None or bus_lookup_csv is None or not cells_nc.exists() or not bus_lookup_csv.exists():
        return pd.DataFrame(columns=["country", "bus_id", "technology", "p_nom_max_mw"])
    try:
        import xarray as xr
    except Exception as exc:
        raise RuntimeError("xarray is required to aggregate potential from res_capacity_cells.nc") from exc
    lookup = read_csv_auto(bus_lookup_csv)
    missing = {"bus_index", "bus_id", "country"} - set(lookup.columns)
    if missing:
        raise KeyError(f"{bus_lookup_csv} missing columns: {sorted(missing)}")
    lookup = lookup[["bus_index", "bus_id", "country"]].copy()
    lookup["bus_index"] = pd.to_numeric(lookup["bus_index"], errors="coerce").astype("Int64")
    lookup["country"] = lookup["country"].map(norm_country)
    ds = xr.open_dataset(cells_nc)
    if "onshore_bus_index" not in ds:
        return pd.DataFrame(columns=["country", "bus_id", "technology", "p_nom_max_mw"])
    rows = []
    bus_index_vars = {"pv": "onshore_bus_index", "onwind": "onshore_bus_index", "offwind": "offshore_bus_index"}
    for tech in POTENTIAL_TECHS:
        var = f"{tech}_p_nom_max_mw"
        bus_index_var = bus_index_vars[tech]
        if var not in ds or bus_index_var not in ds:
            continue
        bus_index = np.asarray(ds[bus_index_var].values).ravel()
        vals = np.asarray(ds[var].values).ravel()
        frame = pd.DataFrame({"bus_index": bus_index, "technology": tech, "p_nom_max_mw": vals})
        frame = frame[(frame["bus_index"] >= 0) & np.isfinite(frame["p_nom_max_mw"])].copy()
        frame = frame.groupby(["bus_index", "technology"], as_index=False)["p_nom_max_mw"].sum()
        rows.append(frame)
    if not rows:
        return pd.DataFrame(columns=["country", "bus_id", "technology", "p_nom_max_mw"])
    out = pd.concat(rows, ignore_index=True).merge(lookup, how="left", on="bus_index")
    return out.dropna(subset=["bus_id"])[["country", "bus_id", "technology", "p_nom_max_mw"]].copy()


def build_composite_score(candidates: pd.DataFrame, weights: dict[str, Any]) -> pd.Series:
    score = pd.Series(0.0, index=candidates.index, dtype=float)
    for key, raw_weight in weights.items():
        column = SCORE_CONTEXT_COLUMNS.get(str(key))
        weight = float(raw_weight or 0.0)
        if column is None or column not in candidates.columns or weight <= 0.0:
            continue
        score += weight * normalize_within_country(candidates, column)
    return score.clip(lower=0.0)


def allocate_proportional_delta(
    candidates: pd.DataFrame,
    amount_mw: float,
    score_col: str,
) -> tuple[pd.DataFrame, float]:
    """Allocate the complete delta proportionally when a positive basis exists."""
    work = candidates.copy()
    work["allocated_delta_mw"] = 0.0
    remaining = max(float(amount_mw), 0.0)
    if work.empty or remaining <= 1e-9:
        return work, remaining
    scores = pd.to_numeric(work[score_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    positive = scores > 0.0
    score_total = float(scores[positive].sum())
    if score_total <= 0.0:
        return work, remaining
    work.loc[positive, "allocated_delta_mw"] = remaining * scores[positive] / score_total
    return work, 0.0


def delta_allocation_rows(
    frame: pd.DataFrame,
    *,
    country: str,
    technology: str,
    kind: str,
    allocation_mode_value: str,
    priority_stage: int,
    capacity_col: str,
    baseline_col: str | None = None,
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    out = frame.copy()
    out["country"] = country
    out["other_res_technology"] = str(technology)
    out["other_res_technology_norm"] = normalize_other_res_technology(technology)
    out["other_res_kind"] = kind
    out["capacity_mw"] = pd.to_numeric(out[capacity_col], errors="coerce").fillna(0.0)
    out["baseline_capacity_mw"] = (
        pd.to_numeric(out[baseline_col], errors="coerce").fillna(0.0)
        if baseline_col is not None and baseline_col in out.columns
        else 0.0
    )
    out["added_capacity_mw"] = (out["capacity_mw"] - out["baseline_capacity_mw"]).clip(lower=0.0)
    out["allocation_mode"] = allocation_mode_value
    out["priority_stage"] = int(priority_stage)
    return out[
        [
            "country",
            "bus_id",
            "other_res_technology",
            "other_res_technology_norm",
            "other_res_kind",
            "capacity_mw",
            "baseline_capacity_mw",
            "added_capacity_mw",
            "load_share",
            "allocation_mode",
            "priority_stage",
        ]
    ].copy()


def allocate_other_res_country(
    *,
    country: str,
    target_mw: float,
    other_res_technology: str,
    ac_context: pd.DataFrame,
    decommissioned_sites: pd.DataFrame,
    settings: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    kind = other_res_kind(other_res_technology)
    tech_settings = allocation_heuristics(settings, kind)
    candidates = ac_context[ac_context["country"].eq(country)].copy()
    baseline_column = f"current_{kind}_capacity_mw"
    if baseline_column not in candidates.columns:
        candidates[baseline_column] = 0.0
    candidates[baseline_column] = (
        pd.to_numeric(candidates[baseline_column], errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    baseline_total = float(candidates[baseline_column].sum())
    target = float(max(target_mw, 0.0))
    remaining = max(0.0, target - baseline_total)
    frames: list[pd.DataFrame] = []

    baseline = candidates[candidates[baseline_column] > 0.0].copy()
    if not baseline.empty:
        scale = min(1.0, target / baseline_total) if baseline_total > 0.0 else 0.0
        baseline["allocated_baseline_mw"] = baseline[baseline_column] * scale
        mode = "baseline_proportional_downscale" if scale < 1.0 else "baseline_preserved"
        frames.append(
            delta_allocation_rows(
                baseline,
                country=country,
                technology=other_res_technology,
                kind=kind,
                allocation_mode_value=mode,
                priority_stage=0,
                capacity_col="allocated_baseline_mw",
                baseline_col="allocated_baseline_mw",
            )
        )

    used_buses = set(baseline["bus_id"].astype(str))
    if remaining > 1e-6 and not baseline.empty and kind == "geothermal":
        expansion = baseline.copy()
        expansion["allocated_delta_mw"] = remaining * expansion[baseline_column] / baseline_total
        remaining = 0.0
        frames.append(
            delta_allocation_rows(
                expansion,
                country=country,
                technology=other_res_technology,
                kind=kind,
                allocation_mode_value="existing_site_proportional_expansion",
                priority_stage=1,
                capacity_col="allocated_delta_mw",
            )
        )
    elif remaining > 1e-6 and not baseline.empty and kind in {"bio", "waste"}:
        expansion = baseline.copy()
        expansion["score"] = normalize_within_country(expansion, baseline_column)
        allocated, remaining = allocate_proportional_delta(
            expansion,
            remaining,
            "score",
        )
        allocated = allocated[allocated["allocated_delta_mw"] > 1e-9]
        if not allocated.empty:
            frames.append(
                delta_allocation_rows(
                    allocated,
                    country=country,
                    technology=other_res_technology,
                    kind=kind,
                    allocation_mode_value="existing_site_proportional_expansion",
                    priority_stage=1,
                    capacity_col="allocated_delta_mw",
                )
            )

    decom = decommissioned_sites[
        decommissioned_sites["country"].eq(country) & decommissioned_sites["fuel_group"].eq(kind)
    ].copy()
    decommissioned_allowed = kind != "geothermal" or bool(tech_settings.get("allow_decommissioned_fallback", False))
    if remaining > 1e-6 and kind in DECOMMISSIONING_OTHER_RES_KINDS and decommissioned_allowed and not decom.empty:
        decom = decom[~decom["bus_id"].astype(str).isin(used_buses)].copy()
        decom = decom.merge(
            candidates.drop(columns=["decommissioned_capacity_mw"], errors="ignore"),
            how="inner",
            on=["country", "bus_id"],
        )
        decom["score"] = normalize_within_country(decom, "decommissioned_capacity_mw")
        allocated, remaining = allocate_proportional_delta(
            decom,
            remaining,
            "score",
        )
        allocated = allocated[allocated["allocated_delta_mw"] > 1e-9]
        if not allocated.empty:
            used_buses.update(allocated["bus_id"].astype(str))
            frames.append(
                delta_allocation_rows(
                    allocated,
                    country=country,
                    technology=other_res_technology,
                    kind=kind,
                    allocation_mode_value="decommissioned_site_proportional_expansion",
                    priority_stage=2,
                    capacity_col="allocated_delta_mw",
                )
            )

    generic_allowed = kind != "geothermal" or bool(tech_settings.get("allow_generic_fallback", False))
    if remaining > 1e-6 and generic_allowed:
        # A reduced bus can host both retained units and additional underlying
        # sites; excluding it would create cluster-count-dependent shortages.
        new_sites = candidates.copy()
        if kind == "marine":
            new_sites = new_sites[
                (new_sites["offwind_headroom_mw"] > 0.0)
                | (new_sites["offwind_capacity_mw"] > 0.0)
                | (new_sites[baseline_column] > 0.0)
            ].copy()
        new_sites["score"] = build_composite_score(new_sites, dict(tech_settings.get("weights", {})))
        if kind == "marine" and float(new_sites["score"].sum()) <= 0.0:
            new_sites["score"] = normalize_within_country(new_sites, baseline_column)
        allocated, remaining = allocate_proportional_delta(
            new_sites,
            remaining,
            "score",
        )
        allocated = allocated[allocated["allocated_delta_mw"] > 1e-9]
        if not allocated.empty:
            frames.append(
                delta_allocation_rows(
                    allocated,
                    country=country,
                    technology=other_res_technology,
                    kind=kind,
                    allocation_mode_value="uncapped_weighted_ac_delta",
                    priority_stage=3,
                    capacity_col="allocated_delta_mw",
                )
            )

    output = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    allocated_total = float(output["capacity_mw"].sum()) if not output.empty else 0.0
    return output, {
        "country": country,
        "other_res_technology": str(other_res_technology),
        "other_res_technology_norm": normalize_other_res_technology(other_res_technology),
        "target_capacity_mw": target,
        "baseline_capacity_mw": baseline_total,
        "preserved_baseline_mw": float(output["baseline_capacity_mw"].sum()) if not output.empty else 0.0,
        "added_capacity_mw": float(output["added_capacity_mw"].sum()) if not output.empty else 0.0,
        "allocated_capacity_mw": allocated_total,
        "unallocated_capacity_mw": float(max(0.0, target - allocated_total)),
        "n_candidate_buses": int(candidates["bus_id"].nunique()),
        "n_allocated_buses": int(output["bus_id"].nunique()) if not output.empty else 0,
        "strict_no_generic_fallback": bool(kind == "geothermal" and not generic_allowed),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = resolve_settings(parse_args())
    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    res_bus_capacity_csv = require_existing_file(
        settings.get("res_bus_capacity_csv"),
        "res_bus_capacity_csv",
        "Run the RES capacity preprocessing for the same network case or update the powerplants YAML.",
    )
    load_shares_csv = require_existing_file(
        settings.get("load_shares_csv"),
        "load_shares_csv",
        "Run the load disaggregation for the same network case or update the powerplants YAML.",
    )
    other_res_csv = require_existing_file(
        settings.get("other_res_csv"),
        "other_res_csv",
        "Check the TYNDP input directory and target year.",
    )
    buses_csv = require_existing_file(settings.get("buses_csv"), "buses_csv", "Provide the reduced-grid buses.csv.")
    plants_csv = require_existing_file(settings.get("plants_csv"), "plants_csv", "Provide the reduced-grid plants.csv.")

    bus_membership = load_bus_country_membership(
        buses_csv=buses_csv,
        buses_with_clusters_csv=settings.get("buses_with_clusters_csv"),
        country_allocation_mode=str(settings.get("country_allocation_mode", "bus_country")),
    )
    load_shares = load_load_shares(load_shares_csv)

    res_capacity = load_res_bus_capacity(res_bus_capacity_csv)
    potential = load_res_potential(settings.get("res_potential_csv"))
    if potential.empty:
        potential = normalize_potential_from_capacity(res_capacity)
    if potential.empty:
        res_capacity_cells_nc = require_existing_file(
            settings.get("res_capacity_cells_nc"),
            "res_capacity_cells_nc",
            "Provide res_potential_csv or keep the RES capacity preprocessing outputs together.",
        )
        res_bus_lookup_csv = require_existing_file(
            settings.get("res_bus_lookup_csv"),
            "res_bus_lookup_csv",
            "Provide res_potential_csv or keep the RES capacity preprocessing outputs together.",
        )
        potential = load_potential_from_cells_nc(res_capacity_cells_nc, res_bus_lookup_csv)
    for frame in (res_capacity, potential):
        if "country" in frame.columns:
            frame["country"] = frame["country"].map(norm_country)
        if "technology" in frame.columns:
            frame["technology"] = frame["technology"].map(normalize_res_technology)
    plant_rows = load_network_plant_rows(
        plants_csv=plants_csv,
        buses_csv=buses_csv,
        bus_country_membership=bus_membership,
    )
    decommissioned_sites = load_decommissioned_site_basis(
        plants_with_bus_csv=settings.get("decommissioned_plants_csv"),
        buses_with_clusters_csv=settings.get("buses_with_clusters_csv"),
        bus_country_membership=bus_membership,
        load_shares=load_shares,
        target_year=int(settings["target_year"]),
        lookback_years=int(settings.get("decommissioning_lookback_years", 10) or 10),
        allowed_fuel_groups=DECOMMISSIONING_OTHER_RES_KINDS,
        require_positive_load_share=False,
    )
    ac_context = build_ac_bus_context(
        buses_csv=buses_csv,
        bus_country_membership=bus_membership,
        load_shares=load_shares,
        plant_rows=plant_rows,
        res_bus_capacity=res_capacity,
        res_potential=potential,
        decommissioned_sites=decommissioned_sites,
    )
    countries = settings.get("countries") or sorted(bus_membership["country"].dropna().astype(str).unique().tolist())
    countries = [norm_country(c) for c in countries]
    country_map = source_country_mapping_from_load_shares(load_shares_csv)
    target_filter_countries = sorted(set(countries) | set(country_map.keys()))
    _targets, targets_df = load_country_capacity_targets(
        other_res_csv,
        countries=target_filter_countries,
        ref_year=int(settings["target_year"]),
        scenario=str(settings["scenario"]),
        group_col_candidates=("technology", "tech", "source_technology", "res_technology", "category", "type"),
        group_col_output=OTHER_RES_TECH_GROUP,
    )
    if OTHER_RES_TECH_GROUP not in targets_df.columns:
        targets_df[OTHER_RES_TECH_GROUP] = "unspecified"
    _targets, targets_df = aggregate_targets_with_country_map(
        targets_df,
        country_map=country_map,
        target_countries=countries,
        group_cols=(OTHER_RES_TECH_GROUP,),
    )
    if OTHER_RES_TECH_GROUP not in targets_df.columns:
        targets_df[OTHER_RES_TECH_GROUP] = "unspecified"

    allocation_frames: list[pd.DataFrame] = []
    diag_rows: list[dict[str, Any]] = []
    for target_row in targets_df.sort_values(["country", OTHER_RES_TECH_GROUP]).itertuples(index=False):
        target = float(target_row.target_capacity_mw)
        if target <= 0.0:
            continue
        allocation, diag = allocate_other_res_country(
            country=str(target_row.country),
            target_mw=target,
            other_res_technology=str(getattr(target_row, OTHER_RES_TECH_GROUP, "unspecified") or "unspecified"),
            ac_context=ac_context,
            decommissioned_sites=decommissioned_sites,
            settings=settings,
        )
        allocation_frames.append(allocation)
        diag_rows.append(diag)
    tech_out = pd.concat(allocation_frames, ignore_index=True) if allocation_frames else pd.DataFrame()
    if not tech_out.empty:
        tech_out["target_year"] = int(settings["target_year"])
        tech_out["scenario"] = str(settings["scenario"])
    bus_out = (
        tech_out.groupby(["target_year", "scenario", "country", "bus_id"], as_index=False).agg(
            capacity_mw=("capacity_mw", "sum"),
            load_share=("load_share", "first"),
            source_other_res_technologies=(
                "other_res_technology",
                lambda values: ",".join(sorted(set(str(value) for value in values if str(value).strip()))),
            ),
            source_other_res_technology_norms=(
                "other_res_technology_norm",
                lambda values: ",".join(sorted(set(str(value) for value in values if str(value).strip()))),
            ),
            source_other_res_kinds=(
                "other_res_kind",
                lambda values: ",".join(sorted(set(str(value) for value in values if str(value).strip()))),
            ),
            source_allocation_modes=(
                "allocation_mode",
                lambda values: ",".join(sorted(set(str(value) for value in values if str(value).strip()))),
            ),
        )
        if not tech_out.empty
        else pd.DataFrame(
            columns=[
                "target_year",
                "scenario",
                "country",
                "bus_id",
                "capacity_mw",
                "load_share",
                "source_other_res_technologies",
                "source_other_res_technology_norms",
                "source_other_res_kinds",
                "source_allocation_modes",
            ]
        )
    )
    if not bus_out.empty:
        bus_out["technology"] = "other_res"
        bus_out["n_units"] = 1
        bus_out["unit_capacity_mw"] = bus_out["capacity_mw"]
        bus_out["unit_id"] = [
            f"other_res|{row.country}|{row.bus_id}" for row in bus_out[["country", "bus_id"]].itertuples(index=False)
        ]
    diag_df = pd.DataFrame(diag_rows)

    outputs = {
        "other_res_capacity_country_bus": output_dir / "other_res_capacity_country_bus.csv",
        "other_res_capacity_country_bus_tech": output_dir / "other_res_capacity_country_bus_tech.csv",
        "other_res_ac_bus_context": output_dir / "other_res_ac_bus_context.csv",
        "other_res_decommissioned_site_basis": output_dir / "other_res_decommissioned_site_basis.csv",
        "other_res_country_targets": output_dir / "other_res_country_targets.csv",
        "other_res_allocation_diagnostics": output_dir / "other_res_allocation_diagnostics.csv",
        "manifest": output_dir / "other_res_disaggregation_manifest.json",
    }
    write_csv(outputs["other_res_capacity_country_bus"], bus_out)
    write_csv(outputs["other_res_capacity_country_bus_tech"], tech_out)
    write_csv(outputs["other_res_ac_bus_context"], ac_context)
    write_csv(outputs["other_res_decommissioned_site_basis"], decommissioned_sites)
    write_csv(outputs["other_res_country_targets"], targets_df)
    write_csv(outputs["other_res_allocation_diagnostics"], diag_df)
    write_json(
        outputs["manifest"],
        build_manifest(
            settings,
            outputs,
            {
                "allocation_resolution": "reduced_bus_aggregation_aware",
                "allocated_capacity_mw": float(bus_out["capacity_mw"].sum()) if not bus_out.empty else 0.0,
                "unallocated_capacity_mw": float(diag_df["unallocated_capacity_mw"].sum())
                if not diag_df.empty
                else 0.0,
            },
        ),
    )
    LOG.info("wrote Other RES outputs to %s", output_dir)


if __name__ == "__main__":
    main()
