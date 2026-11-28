"""Schedule plant and circuit maintenance on a synthetic, expanded network."""

from __future__ import annotations

import math
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from examples.synthetic_grid.grid import profiles
from model.load_blocks import (
    block_scenario_id, merge_block_scenario_data, nominal_block_hours, select_block_hours,
)
from model.simulated_annealing import solve_single_year_sa_schedule
from model.solver_benders import solve_single_year_benders
from model.solver_common import COST_OBJECTIVE_EUR_PER_UNIT, DEFAULT_VOLL_EUR_MWH
from model.tms_local_search import solve_single_year_tms_local_search


def _expanded_assets(grid, expansion):
    """Check that each MW total can be traced to a unique input asset."""
    if int(expansion["target_year"]) != int(grid["year"]):
        raise ValueError("GTEP and IMS must represent the same target year.")
    groups = (("lines", "line_mw"), ("links", "link_mw"), ("thermal", "thermal_mw"),
              ("renewables", "renewable_mw"))
    for assets, key in groups:
        ids = [row["id"] for row in grid[assets]]
        if len(ids) != len(set(ids)) or set(ids) != set(expansion[key]):
            raise ValueError(f"Expansion IDs in {key} must match all original {assets}.")
        for row in grid[assets]:
            capacity = float(expansion[key][row["id"]])
            if not math.isfinite(capacity) or capacity < 0 or capacity < row["mw"] - 1e-4:
                raise ValueError(f"Invalid expanded capacity for {row['id']}: {capacity} MW")
    for key in ("line_b_mw_per_rad", "line_r_ohm"):
        if set(expansion[key]) != set(expansion["line_mw"]):
            raise ValueError(f"Final GTEP {key} values are required for every AC corridor.")
        if any(not math.isfinite(value) or value <= 0 for value in expansion[key].values()):
            raise ValueError(f"Invalid post-expansion AC parameter in {key}.")


def _static_data(grid, expansion, weeks, seed):
    buses = [bus["id"] for bus in grid["buses"]]
    country = {bus["id"]: bus["region"] for bus in grid["buses"]}
    countries = sorted(set(country.values()))
    plants = [p for p in grid["thermal"] if expansion["thermal_mw"][p["id"]] > 1e-7]
    units = [p["id"] for p in plants]
    unit_counts = Counter(country[p["bus"]] for p in plants)
    ac_ends, ac_capacity, ac_b, parent, physical_count = {}, {}, {}, {}, {}
    for line in grid["lines"]:
        source = line["id"]
        circuits = int(line["circuits"])
        total_mw = expansion["line_mw"][source]
        total_b = expansion["line_b_mw_per_rad"][source]
        if circuits < 1:
            raise ValueError(f"Invalid circuit count for {source}")
        physical_count[source] = circuits
        for i in range(circuits):
            circuit = f"{source}_c{i + 1}"
            ac_ends[circuit] = (line["bus0"], line["bus1"])
            ac_capacity[circuit] = total_mw / circuits
            ac_b[circuit] = total_b / circuits
            parent[circuit] = source
    links = [link["id"] for link in grid["links"]]
    rng = random.Random(seed)
    # Sample circuits and links due in the modelled weeks at a nominal rate of
    # one revision per asset-year. All thermal units have one one-week revision.
    def due(assets):
        count = min(len(assets), max(1, round(len(assets) * weeks / 52)))
        selected = set(rng.sample(sorted(assets), count))
        return {asset: int(asset in selected) for asset in assets}

    return {
        "years": [int(grid.get("year", 2030))], "weeks": list(range(weeks)),
        "weather_year_weights": {int(grid.get("year", 2030)): 1.0},
        "power_unit": "MW", "power_scale_to_mw": 1.0, "power_scale_from_mw": 1.0,
        "countries": countries, "buses": buses, "bus_country": country,
        "fr_req": dict.fromkeys(countries, 0.0), "plants": units,
        "plant_bus": {p["id"]: p["bus"] for p in plants},
        "plant_country": {p["id"]: country[p["bus"]] for p in plants},
        "plant_tech": dict.fromkeys(units, "CCGT"), "plant_fuel": dict.fromkeys(units, "B04"),
        "installed_capacity": {p: expansion["thermal_mw"][p] for p in units},
        "plant_marginal_cost_eur_mwh": {p["id"]: p["cost"] for p in plants},
        "dur_rev_plant": dict.fromkeys(units, 1),
        "max_rev_plants": {c: max(1, math.ceil(unit_counts[c] / weeks)) for c in countries},
        "ac_corridors": list(ac_ends), "ac_endpoints": ac_ends, "ac_fmax": ac_capacity,
        "ac_b": ac_b, "ac_nparallel": dict.fromkeys(ac_ends, 1),
        "ac_source_id": parent, "ac_parent_corridor": parent,
        "ac_parent_physical_circuits": physical_count, "disaggregate_parallel_ac_lines": True,
        "freq_rev_corridor": due(ac_ends), "dur_rev_corridor": dict.fromkeys(ac_ends, 1),
        "dc_links": links, "dc_endpoints": {l["id"]: (l["bus0"], l["bus1"]) for l in grid["links"]},
        "dc_pmax": expansion["link_mw"], "dc_poles": dict.fromkeys(links, 1),
        "freq_rev_dc": due(links), "dur_rev_dc": dict.fromkeys(links, 1),
        "bess_cap_bus": {}, "hydro_turb_stor_bus": {}, "hydro_ror_bus": {},
    }


def _weekly_blocks(grid, expansion, static):
    """Use the paper's hour selection on uniformly spaced synthetic calendar weeks."""
    year = static["years"][0]
    buses = static["buses"]
    bus_index = {bus: i for i, bus in enumerate(buses)}
    at_bus = [bus_index[site["bus"]] for site in grid["renewables"]]
    capacity = np.asarray([expansion["renewable_mw"][site["id"]] for site in grid["renewables"]])
    weeks = static["weeks"]
    durations = nominal_block_hours()
    block_data = [dict(static, peak_load_bus={}, res_avail_bus={},
                       peak_load_week={year: {c: {} for c in static["countries"]}}) for _ in durations]
    records = []
    for week in weeks:
        calendar_week = week * 52 // len(weeks)
        demand, renewable = [], []
        for hour in range(168):
            load, cf = profiles(grid, calendar_week, hour)
            demand.append(np.asarray(load))
            renewable.append(np.bincount(at_bus, weights=capacity * cf, minlength=len(buses)))
        residual = np.sum(demand, axis=1) - np.sum(renewable, axis=1)
        for representative, data, hours in zip(select_block_hours(pd.Series(residual)), block_data, durations):
            hour = int(representative.timestamp)
            country_load = Counter()
            for i, bus in enumerate(buses):
                key = (year, bus, week)
                country_load[static["bus_country"][bus]] += demand[hour][i]
                data["peak_load_bus"][key] = float(demand[hour][i])
                data["res_avail_bus"][key] = float(renewable[hour][i])
            for c in static["countries"]:
                data["peak_load_week"][year][c][week] = float(country_load[c])
            records.append({"model_week": week + 1, "calendar_week": calendar_week + 1,
                            "block": representative.block, "hour_of_week": hour, "hours": hours,
                            "scenario": block_scenario_id(year, representative.block),
                            "load_mw": sum(country_load.values()), "renewable_available_mw": sum(renewable[hour])})
    merged = merge_block_scenario_data(block_data, block_hours=durations,
                                       nested_year_keys=["peak_load_week"],
                                       tuple_year_keys=["peak_load_bus", "res_avail_bus"])
    return block_data[0], merged, pd.DataFrame(records)


def _dispatch_costs(result, costs, block_table):
    """Reconstruct total cost from the dispatch and the duration of each block."""
    dispatch = result["df_thermal_dispatch"].copy()
    marginal_cost = dispatch["group_id"].map(costs)
    if marginal_cost.isna().any():
        raise ValueError("A dispatched synthetic unit has no marginal generation cost.")
    dispatch["thermal_eur_per_hour"] = dispatch["dispatch_mw"] * marginal_cost
    thermal = dispatch.groupby(["year", "week"])["thermal_eur_per_hour"].sum()
    energy = result["df_adequacy"].groupby(["year", "week"])[["ens_mw", "res_gen_mw"]].sum()
    by_block = block_table.join(energy.join(thermal, how="left"), on=["scenario", "model_week"])
    by_block["thermal_cost_eur"] = by_block["thermal_eur_per_hour"].fillna(0) * by_block["hours"]
    by_block["unserved_mwh"] = by_block["ens_mw"] * by_block["hours"]
    by_block["shortage_cost_eur"] = DEFAULT_VOLL_EUR_MWH * by_block["unserved_mwh"]
    by_block["system_cost_eur"] = by_block["thermal_cost_eur"] + by_block["shortage_cost_eur"]
    observed = float(by_block["system_cost_eur"].sum())
    solved = float(result["objective_values"]["system_cost"]) * COST_OBJECTIVE_EUR_PER_UNIT
    if by_block["ens_mw"].isna().any() or not math.isclose(solved, observed, abs_tol=0.1, rel_tol=1e-6):
        raise RuntimeError(f"Dispatch reconstruction {observed} EUR differs from objective {solved} EUR.")
    return by_block


def run_ims(grid, expansion, output_dir: Path, *, weeks: int = 4, seed: int = 17,
            benders_iterations: int = 8, solve_seconds: float = 30):
    """Run simulated annealing, fixed-line Benders GMS and generator-fixed TMS."""
    if not 2 <= weeks <= 52:
        raise ValueError("IMS requires 2 to 52 model weeks.")
    if benders_iterations < 1 or not math.isfinite(solve_seconds) or solve_seconds <= 0:
        raise ValueError("The Benders iteration cap and time limit must be positive.")
    _expanded_assets(grid, expansion)
    static = _static_data(grid, expansion, weeks, seed)
    root = Path(output_dir)
    sa_dir, gms_dir, tms_dir = (root / name for name in ("sa", "gms", "tms"))
    for path in (sa_dir, gms_dir, tms_dir):
        path.mkdir(parents=True, exist_ok=True)
    # The TMS tie-break reads the equivalent resistance of each parallel corridor.
    line_table = root / "expanded_ac_impedance.csv"
    pd.DataFrame([{"line_id": line["id"], "voltage": line["v_kv"], "circuits": line["circuits"],
                   "r_eq": expansion["line_r_ohm"][line["id"]]} for line in grid["lines"]]
                 ).to_csv(line_table, sep=";", index=False)
    static["input_resolved_paths"] = {"NETWORK_LINES": str(line_table)}
    peak, merged, blocks = _weekly_blocks(grid, expansion, static)
    blocks.to_csv(root / "load_blocks.csv", index=False)
    options = dict(ref_year=static["years"][0], line_maint=True, bess_avail=1.0,
                   network_mode="opf", flow_formulation="theta", exact_single_line_outage=True,
                   long_revision_enabled=False,
                   line_max_loading_factor=0.7, line_maint_max_border_maint_capacity_share=1.0,
                   seed=seed, write_outputs=True,
                   gurobi_parameters={"THREADS": 1, "TIME_LIMIT_S": solve_seconds, "MIP_GAP": 0.01})
    solve_single_year_sa_schedule(DATA=peak, output_dir=sa_dir, sa_seed=seed,
                                  sa_max_moves=150, **options)
    gms = solve_single_year_benders(
        DATA=merged, output_dir=gms_dir, warm_start_heuristic_dir=sa_dir,
        fix_line_maintenance_from_heuristic=True, primary_obj="system_cost", objective_mode="singleobj",
        n_workers=1, max_iterations=benders_iterations, root_lp_iterations=1, branch_and_benders=False,
        relative_gap_tolerance=0.01, **options,
    )
    try:
        if not gms.get("sol_count", 0):
            raise RuntimeError(f"Generator maintenance did not return a feasible schedule: {gms['status_name']}")
        gap = float(gms["benders_relative_gap"])
        summary = {
            "gms_converged": bool(gms["converged"]), "gms_termination": gms["termination_reason"],
            "gms_status": gms["status_name"], "gms_feasible": True,
            "gms_relative_gap": gap if math.isfinite(gap) else None,
            "gms_system_cost_eur": float(gms["objective_values"]["system_cost"]) * COST_OBJECTIVE_EUR_PER_UNIT,
            "benders_iteration_limit": benders_iterations,
            "solver_time_limit_per_optimisation_seconds": solve_seconds,
            "tms_search_time_budget_seconds": solve_seconds,
        }
    finally:
        for key in ("master_gurobi_model", "gurobi_model"):
            if gms.get(key) is not None:
                gms[key].dispose()
    # TMS fixes the newly solved GMS schedule and starts from the SA line plan.
    handoff = gms_dir / "tms_warm_start"
    handoff.mkdir(exist_ok=True)
    shutil.copyfile(gms_dir / "maint_groups_linemaint.csv", handoff / "maint_groups_heuristic.csv")
    for name in ("maint_ac_corridors_heuristic.csv", "maint_dc_links_heuristic.csv"):
        shutil.copyfile(sa_dir / name, handoff / name)
    tms = solve_single_year_tms_local_search(
        DATA=merged, output_dir=tms_dir, warm_start_heuristic_dir=handoff, n_workers=1,
        max_passes=2, candidate_weeks=min(3, weeks - 1), **options,
    )
    try:
        if not tms.get("sol_count", 0):
            raise RuntimeError(f"Final maintenance schedule is infeasible: {tms['status_name']}")
        dispatch = _dispatch_costs(tms, static["plant_marginal_cost_eur_mwh"], blocks)
        dispatch.to_csv(root / "dispatch_by_block.csv", index=False)
        summary.update(
            method="simulated annealing, Benders GMS, TMS local search",
            model_weeks=weeks, calendar_weeks=blocks["calendar_week"].unique().tolist(),
            load_blocks=len(nominal_block_hours()), hours_represented=weeks * 168,
            gtep_capacity_ids_validated=True, thermal_units=len(static["plants"]),
            ims_normal_loading_fraction=options["line_max_loading_factor"],
            ac_circuits_due=sum(static["freq_rev_corridor"].values()), dc_links_due=sum(static["freq_rev_dc"].values()),
            operating_cost_eur=float(tms["objective_values"]["system_cost"]) * COST_OBJECTIVE_EUR_PER_UNIT,
            thermal_operating_cost_eur=float(dispatch["thermal_cost_eur"].sum()),
            ens_mwh=float(dispatch["unserved_mwh"].sum()),
            shortage_cost_eur=float(dispatch["shortage_cost_eur"].sum()), voll_eur_mwh=DEFAULT_VOLL_EUR_MWH,
            gms_schedule="tms/maint_groups_linemaint.csv", ac_schedule="tms/maint_ac_corridors_linemaint.csv",
            dc_schedule="tms/maint_dc_links_linemaint.csv", dispatch="dispatch_by_block.csv",
            tms_moves=int(tms["tms_local_search"]["tms_search_moves"]),
            tms_time_limit_reached=bool(tms["tms_local_search"]["tms_search_stopped_by_time"]),
            tms_feasible=True, tms_final_dispatch_status=tms["status_name"],
            final_model_variables=tms["gurobi_model"].NumVars,
            final_model_linear_constraints=tms["gurobi_model"].NumConstrs,
        )
        return summary
    finally:
        if tms.get("gurobi_model") is not None:
            tms["gurobi_model"].dispose()
