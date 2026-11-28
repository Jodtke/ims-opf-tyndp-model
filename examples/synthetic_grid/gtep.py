"""Solve a synthetic planning horizon and export its installed capacities for IMS."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from examples.synthetic_grid.grid import profiles
from planning.common import DEFAULTS
from planning.horizon import HorizonInputs
from planning.solve import solve_horizon


# The midpoint week of each 13-week season supplies a representative Wednesday.
# Each sampled day stands for 91 days in the shared 364-day synthetic year.
SAMPLE_WEEKS = (6, 19, 32, 45)
DAYS_PER_SAMPLE = 91
RES_ANNUAL_COST = {"pv": 50_000.0, "onwind": 85_000.0}  # EUR per MW-year


def _sample_profiles(grid, block_hours):
    """Average hourly MW and CF within each chronological planning block."""
    if block_hours < 1 or 24 % block_hours:
        raise ValueError("block_hours must be a positive integer divisor of 24")
    load, cf = [], []
    for week in SAMPLE_WEEKS:
        day = [profiles(grid, week, 48 + hour) for hour in range(24)]
        for start in range(0, 24, block_hours):
            block = day[start:start + block_hours]
            load.append(np.mean([item[0] for item in block], axis=0))
            cf.append(np.mean([item[1] for item in block], axis=0))
    return np.stack(load, axis=1), np.stack(cf, axis=1)


def _horizon(grid, block_hours, allow_reinforcement):
    """Construct physical-unit inputs for the same deterministic LP as the study."""
    year = grid["year"]
    load, res_cf = _sample_profiles(grid, block_hours)
    blocks = load.shape[1]
    buses = pd.DataFrame(grid["buses"]).rename(
        columns={"id": "bus_id", "region": "country", "area": "sync_area"}
    ).assign(is_dc=False)
    locations = buses.set_index("bus_id")

    lines = pd.DataFrame(grid["lines"]).rename(columns={"id": "line_id", "mw": "s_nom_mw",
                                                        "max_mw": "s_nom_max_mw"})
    # Grid impedances already represent the parallel circuits in each corridor.
    lines["b_mw_per_rad"] = lines.v_kv**2 / lines.x_ohm
    lines["capex_eur_per_mw"] = 12.0 * lines.length_km / DAYS_PER_SAMPLE
    links = pd.DataFrame(grid["links"], columns=["id", "bus0", "bus1", "mw", "max_mw", "length_km"])
    links = links.rename(columns={"id": "link_id", "mw": "p_nom_mw", "max_mw": "p_nom_max_mw"})
    links["capex_eur_per_mw"] = (2_500.0 + 22.0 * links.length_km) / DAYS_PER_SAMPLE
    links["loss"] = 0.0
    if not allow_reinforcement:
        lines["s_nom_max_mw"] = lines.s_nom_mw
        links["p_nom_max_mw"] = links.p_nom_mw

    res = pd.DataFrame(grid["renewables"]).rename(columns={
        "id": "res_id", "bus": "bus_id", "kind": "technology",
        "mw": "existing_mw", "max_mw": "p_max_mw",
    })
    res["model_country"] = res.bus_id.map(locations.country)
    res["capex_eur_per_mw"] = res.technology.map(RES_ANNUAL_COST) / DAYS_PER_SAMPLE
    thermal = pd.DataFrame(grid["thermal"]).rename(columns={
        "id": "gen_id", "bus": "bus_id", "mw": "capacity_mw", "cost": "var_cost_eur_per_mwh",
    })
    thermal["model_country"] = thermal.bus_id.map(locations.country)
    thermal["sync_area"] = thermal.bus_id.map(locations.sync_area)
    thermal = thermal.assign(carrier="ccgt", planned=True, p_min_pu=0.0, availability=1.0,
                             startup_eur_per_mw=0.0, inertia_mws_per_mw=0.0,
                             capex_eur_per_mw=75_000.0 / DAYS_PER_SAMPLE)

    # Synthetic policy fixes total PV/wind at the midpoint between the current
    # fleet and site potentials. Regional bands leave the siting decision to GTEP.
    bands = (res.groupby(["model_country", "technology"], as_index=False)
             .agg(lower_mw=("existing_mw", "sum"), upper_mw=("p_max_mw", "sum"))
             .rename(columns={"technology": "carrier"}))
    bands["nt_mw"] = 0.5 * (bands.lower_mw + bands.upper_mw)
    totals = bands.groupby("carrier", as_index=False).nt_mw.sum().rename(columns={"nt_mw": "eu_total_mw"})
    gas_bands = (thermal.groupby("model_country", as_index=False)
                 .agg(lower_mw=("capacity_mw", "sum")).assign(carrier="ccgt"))
    gas_bands["nt_mw"] = gas_bands.lower_mw
    gas_bands["upper_mw"] = 1.75 * gas_bands.lower_mw
    targets = pd.concat([bands, gas_bands], ignore_index=True)

    # Exclude technologies without a synthetic inventory via empty schema tables.
    empty = np.zeros((0, blocks))
    exo = pd.DataFrame(columns=["exo_id", "bus_id", "kind", "sync_area", "inertia_mws_per_mw"])
    hydro = pd.DataFrame(columns=["hydro_id", "bus_id", "turbine_max_mw", "pump_max_mw",
                                  "storage_min_mwh", "storage_max_mwh", "eta_turbine", "eta_pump",
                                  "inertia_mws_per_mw", "sync_area"])
    bess = pd.DataFrame(columns=["bess_id", "bus_id", "model_country", "brownfield_mw", "max_hours",
                                 "eta_charge", "eta_discharge", "capex_eur_per_mw", "sync_area"])
    areas = pd.DataFrame({"area": buses.sync_area.unique()}).assign(
        inertia_required_mws=0.0, reserve_mw=0.0, si_existing_mws=0.0, si_cost_eur_per_mws=0.0, si_enabled=False
    )
    return HorizonInputs(
        target_year=year, weather_years=[year], year_weights=np.ones(1), block_hours=block_hours,
        blocks_per_year=blocks, block_week=np.repeat(np.arange(1, 5), 24 // block_hours),
        buses=buses, lines=lines, links=links, load=load, res=res, res_cf=res_cf,
        exo=exo, exo_avail=empty, exo_cost=empty, thermal=thermal, hydro=hydro, hydro_inflow=empty,
        bess=bess, dsr=pd.DataFrame(columns=["dsr_id", "bus_id", "cost_eur_per_mwh"]), dsr_avail=empty,
        electrolyser_buses=pd.DataFrame(columns=["country", "bus_id", "efficiency"]),
        electrolyser_power=pd.Series(dtype=float), h2_demand_week=np.zeros((1, 4)), h2_price_eur_per_mwh=0.0,
        targets=targets, eu_totals=totals, areas=areas, volume_factor=None, voll_eur_per_mwh=10_000.0,
        loss_tangents=0, s_max_pu=1.0,
    )


def run_gtep(grid, output_dir: Path, *, allow_reinforcement: bool = True, block_hours: int = 3) -> dict:
    """Solve one horizon and write before/after MW for every asset, preserving grid IDs."""
    inputs = _horizon(grid, block_hours, allow_reinforcement)
    settings = deepcopy(DEFAULTS)
    settings["deterministic"]["enabled"] = True
    settings["benders"]["enabled"] = False
    settings["weather_years"]["method"] = "synthetic_seasonal_days"
    settings["numerics"]["unit_system"] = "gw_gwh"
    settings["solver"].update(OutputFlag=0, Threads=4, Method=2, Crossover=0, LPWarmStart=0,
                              NumericFocus=2, ScaleFlag=2, BarConvTol=1e-6)
    settings["network"]["impedance_iterations"].update(
        min=2, max=3, tolerance=0.05, metric="relative_capacity_rms", final_fixed_network=True
    )
    result = solve_horizon(inputs, settings)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = {}
    additions = {}
    for family, frame, key, before, after in [
        ("line", result.lines, "line_id", "s_nom_mw", "s_opt_mw"),
        ("link", result.links, "link_id", "p_nom_mw", "p_opt_mw"),
        ("thermal", result.gas, "gen_id", "brownfield_mw", "optimal_mw"),
        ("renewable", result.res, "res_id", "existing_mw", "optimal_mw"),
    ]:
        columns = [key, "bus0", "bus1"] if family in ("line", "link") else [key, "bus_id"]
        installed = frame[columns].copy()
        installed["initial_mw"] = frame[before]
        installed["installed_mw"] = np.maximum(frame[after], frame[before])
        installed["added_mw"] = installed.installed_mw - installed.initial_mw
        installed.to_csv(output_dir / f"{family}_capacity.csv", index=False)
        output[f"{family}_mw"] = dict(zip(installed[key], installed.installed_mw.astype(float)))
        additions[family] = float(installed.added_mw.sum())

    output["line_b_mw_per_rad"] = dict(zip(result.lines.line_id, result.lines.b_mw_per_rad.astype(float)))
    output["line_r_ohm"] = dict(zip(result.lines.line_id, result.lines.r_ohm.astype(float)))
    output.update(
        target_year=inputs.target_year, algorithm=result.objective["algorithm"],
        block_hours=block_hours, sample_weeks_zero_based=list(SAMPLE_WEEKS), days_per_sample=DAYS_PER_SAMPLE,
        allow_reinforcement=allow_reinforcement, added_mw=additions,
        annual_objective_eur=float(result.objective["objective_eur"]) * DAYS_PER_SAMPLE,
        annual_load_mwh=float(result.summary.load_twh.iloc[0]) * 1e6 * DAYS_PER_SAMPLE,
        annual_ens_mwh=float(result.summary.load_shedding_twh.iloc[0]) * 1e6 * DAYS_PER_SAMPLE,
        impedance_iterations=result.objective["network_iteration"],
    )
    return output
