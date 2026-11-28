"""Assemble the inputs of one planning horizon.

Exogenous data are read from the normal variant through the loader of
``fc-ruc-dcopf`` (``FCUCInputLoader``), so planning and operation see the same
buses, lines, units, H constants, hydro, DSR, H2 and load. The CEP replaces
only the planned carriers: PV, onshore and offshore wind (resource classes with
calibrated Atlite profiles), CCGT and OCGT, and BESS.

``build_horizon`` is the assembly boundary: first establish the target-year
network and surviving/carry-over stock, then derive feasible national/EU
capacity constraints, attach frozen outage profiles, and finally assemble all
weather series in the same chronological order. It returns physical MW/MWh
inputs plus export provenance; solver unit scaling happens later in model.py.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from planning import brownfield as bf
from planning import res_classes as rc
from planning.common import (
    GAS_CARRIERS,
    HOURS_PER_YEAR,
    RES_CARRIERS,
    block_reduce,
    format_path,
    network_country_map,
    network_expansion,
    read_table,
    tyndp_project_policy,
    weekly_sums,
    year_path,
)
from planning.costs import PlanningCosts, load_technology_data, planning_costs
from planning.horizon import HorizonInputs
from planning.targets import apply_brownfield_to_bands, apply_site_limited_lower_bounds, build_targets
from planning.tyndp_profiles import national_capacity, national_res_generation, zone_capacities

LOG = logging.getLogger(__name__)


@dataclass
class Carryover:
    """Irreversible myopic additions, identified independently of grid reduction.

    Raw-bus/cell locations allow a later horizon to use a different reduced
    grid. ``gas_profile_sources`` remembers the origin of a reused outage
    pool, so a missing future NT group cannot silently erase inherited gas.
    """

    res_cells: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["cell_id", "added_mw"]))
    gas_raw: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["raw_bus", "carrier", "added_mw"]))
    bess_raw: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["raw_bus", "added_mw"]))
    line_raw: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["raw_bus0", "raw_bus1", "added_mw"]))
    synthetic_inertia_mws: dict[str, float] = field(default_factory=dict)
    gas_profile_sources: dict[str, int] = field(default_factory=dict)


@dataclass
class HorizonContext:
    """Everything besides the model inputs that the export and the next horizon need."""

    year: int
    grid_dir: Path
    bus_map: pd.DataFrame
    cells: pd.DataFrame
    existing_cells: pd.DataFrame
    targets: pd.DataFrame
    eu_totals: pd.DataFrame
    alpha: pd.DataFrame
    gas_templates: pd.DataFrame
    costs: PlanningCosts
    static: object
    diagnostics: dict = field(default_factory=dict)
    # Treatment of each TYNDP project asset in the filtered period (mode committed).
    tyndp_projects: pd.DataFrame | None = None


# --------------------------------------------------------------------------- FC-RUC loader


def fcruc_loader(settings: dict, year: int, weather_years: list[int]):
    """Configure the operational-model loader on normal-variant source data."""
    src = settings.get("fc_ruc_src")
    if src:
        src = str(Path(str(src)))
        if src not in sys.path:
            sys.path.insert(0, src)
    try:
        from fc_ruc_dcopf.data import FCUCDataConfig, FCUCInputLoader
    except ImportError as exc:  # pragma: no cover - depends on the local checkout
        raise ImportError("fc_ruc_dcopf is required; set fc_ruc_src to the src folder of fc-ruc-dcopf") from exc
    normal = settings["normal"]
    config = FCUCDataConfig(
        project_root=Path(str(settings["project_root"])),
        target_year=int(year),
        network_case=settings["network_case"],
        weather_years=tuple(int(w) for w in weather_years),
        timeseries_root=year_path(settings, "normal.timeseries_root", year),
        powerplants_root=year_path(settings, "normal.powerplants_root", year),
        # National operating parameters are shared; the spatial fleet stays in
        # this study's powerplants_root (notably for the maintenance-paper grids).
        thermal_parameters_path=year_path(settings, "targets.thermal_parameters_csv", year),
        frequency_reserve_root=year_path(settings, "normal.frequency_reserve_root", year),
        inertia_factors_path=year_path(settings, "normal.inertia_factors_path", year),
        country_reductions=year_path(settings, "normal.country_reductions", year),
        renewable_technologies=tuple(normal["exogenous_res_technologies"]),
        **{key: year_path(settings, "normal." + key, year)
           for key in ("electrolyser_root", "derived_data_root", "hydro_equivalent_units_path") if normal.get(key)},
    )
    return FCUCInputLoader(config)


# --------------------------------------------------------------------------- static parts


def network_tables(
    static, grid_dir: Path, costs: PlanningCosts, expansion: dict, projects=None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach physical impedances, annualised costs and expansion limits to lines.

    ``projects`` (a :class:`planning.tyndp_projects.CommittedNetwork`) replaces
    the supplied baseline by the committed network: reduced corridors get the
    re-aggregated parameters of their remaining members, project-only
    corridors disappear and removed HVDC links become options with zero
    existing capacity. With expansion enabled, a corridor may also rebuild its
    removed project capacity on top of the standard extension.
    """
    if projects is None:
        raw_lines = read_table(grid_dir / "lines.csv")
        lines = static.lines
    else:
        raw_lines = projects.lines.copy()
        committed = raw_lines.assign(line_id=raw_lines["line_id"].astype(str)).set_index("line_id")
        lines = static.lines.loc[static.lines["line_id"].astype(str).isin(committed.index)].copy()
        affected = lines["line_id"].astype(str).map(committed["tyndp_removed_s_nom"]).gt(0.0)
        source = committed.loc[lines.loc[affected, "line_id"].astype(str)]
        # Same definitions as the FC-RUC loader: capacity = s_nom, b = V^2 / x_eq.
        lines.loc[affected, "capacity_mw"] = pd.to_numeric(source["s_nom"]).to_numpy(float)
        lines.loc[affected, "susceptance_pu_or_mw_per_rad"] = (
            pd.to_numeric(source["voltage"]).to_numpy(float) ** 2 / pd.to_numeric(source["x_eq"]).to_numpy(float))
    raw_lines["line_id"] = raw_lines["line_id"].astype(str)
    lines = lines.merge(
        raw_lines[["line_id", "voltage", "r_eq", "length"]], on="line_id", how="left", validate="one_to_one"
    )
    out_lines = pd.DataFrame(
        {
            "line_id": lines["line_id"].astype(str),
            "bus0": lines["from_bus"].astype(str),
            "bus1": lines["to_bus"].astype(str),
            "b_mw_per_rad": lines["susceptance_pu_or_mw_per_rad"].astype(float),
            "s_nom_mw": lines["capacity_mw"].astype(float),
            "r_ohm": pd.to_numeric(lines["r_eq"], errors="coerce").fillna(0.0),
            "v_kv": pd.to_numeric(lines["voltage"], errors="coerce").fillna(380.0),
            "length_km": pd.to_numeric(lines["length"], errors="coerce").fillna(0.0) / 1000.0,
        }
    )
    out_lines["s_nom_max_mw"] = out_lines["s_nom_mw"] + float(expansion.get("line_max_extension_mw", 0.0))
    if projects is not None and expansion.get("enabled", False):
        removed = out_lines["line_id"].map(raw_lines.set_index("line_id")["tyndp_removed_s_nom"]).fillna(0.0)
        out_lines["s_nom_max_mw"] += removed.to_numpy(float)
    out_lines["capex_eur_per_mw"] = costs.line_eur_per_mw(out_lines["length_km"])

    hvdc = static.hvdc.copy()
    links_path = grid_dir / "links.csv"
    raw_links = read_table(links_path) if links_path.exists() else pd.DataFrame(columns=["link_id"])
    raw_links["link_id"] = raw_links["link_id"].astype(str)
    hvdc = hvdc.merge(
        raw_links.reindex(columns=["link_id", "length", "underground"]).rename(columns={"link_id": "source_id"}),
        on="source_id",
        how="left",
    )
    is_link = hvdc["branch_type"].eq("link").to_numpy()
    length_km = pd.to_numeric(hvdc["length"], errors="coerce").fillna(0.0).to_numpy() / 1000.0
    submarine = hvdc["underground"].astype(str).str.lower().isin(["t", "true", "1"]).to_numpy()
    out_links = pd.DataFrame(
        {
            "link_id": hvdc["hvdc_id"].astype(str),
            "source_id": hvdc["source_id"].astype(str),
            "branch_type": hvdc["branch_type"].astype(str),
            "bus0": hvdc["from_bus"].astype(str),
            "bus1": hvdc["to_bus"].astype(str),
            "p_nom_mw": hvdc["capacity_mw"].astype(float),
            "loss": hvdc["loss_factor"].astype(float),
            "length_km": np.where(is_link, length_km, 0.0),
        }
    )
    extension = float(expansion.get("link_max_extension_mw", 0.0))
    out_links["p_nom_max_mw"] = out_links["p_nom_mw"] + np.where(is_link, extension, 0.0)
    out_links["capex_eur_per_mw"] = np.where(is_link, costs.link_eur_per_mw(out_links["length_km"], submarine), 0.0)
    if projects is not None:
        option = is_link & hvdc["source_id"].astype(str).isin(projects.removed_link_ids).to_numpy()
        if expansion.get("enabled", False):
            # A removed project is an option of its TYNDP size, not an existing link.
            out_links.loc[option, "p_nom_max_mw"] = out_links.loc[option, "p_nom_mw"]
            out_links.loc[option, "p_nom_mw"] = 0.0
        else:
            out_links = out_links.loc[~option].reset_index(drop=True)
    return out_lines, out_links


def gas_templates(generators: pd.DataFrame, planned_map: dict) -> pd.DataFrame:
    """Operating parameters of new CCGT/OCGT per model country from the normal variant."""
    rows = []
    for carrier, rule in planned_map.items():
        mask = generators["fuel_type"].astype(str).eq(rule["fuel_type"]) & generators["technology"].astype(str).eq(
            rule["technology"]
        )
        frame = generators[mask].copy()
        if frame.empty:
            continue
        frame["weight"] = frame["p_max_total_mw"].astype(float).clip(lower=1e-6)
        frame = frame.assign(**_unit_parameters(frame))
        for country, group in [("__all__", frame), *frame.groupby("country")]:
            weight = group["weight"]
            rows.append(
                {
                    "model_country": str(country),
                    "carrier": carrier,
                    **{
                        column: float(np.average(group[column], weights=weight))
                        for column in (
                            "p_min_pu",
                            "availability",
                            "var_cost_eur_per_mwh",
                            "startup_eur_per_mw",
                            "inertia_mws_per_mw",
                            "unit_size_mw",
                        )
                    },
                    "sync": bool(group["is_synchronous"].map(_truthy).any()),
                }
            )
    return pd.DataFrame(rows)


def _truthy(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "t", "yes"}


def _unit_parameters(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Translate operational unit data to power-normalised LP coefficients.

    The scalar ``1 - forced_outage_rate`` remains a legacy fallback only.
    Explicit chronological outage profiles replace it via HorizonInputs;
    retaining this metadata must not trigger another availability derating.
    """
    p_max = frame["p_max_mw"].astype(float).clip(lower=1e-6).to_numpy()
    synchronous = frame["is_synchronous"].map(_truthy).to_numpy()
    s_nom = pd.to_numeric(frame["s_nom_mva"], errors="coerce").fillna(frame["p_max_mw"]).to_numpy(float)
    return {
        "p_min_pu": np.clip(frame["p_min_mw"].astype(float).to_numpy() / p_max, 0.0, 1.0),
        "availability": 1.0 - pd.to_numeric(frame["forced_outage_rate"], errors="coerce").fillna(0.0).to_numpy(),
        "var_cost_eur_per_mwh": frame["variable_cost_eur_per_mwh"].astype(float).to_numpy(),
        "startup_eur_per_mw": pd.to_numeric(frame["startup_cost_eur"], errors="coerce").fillna(0.0).to_numpy() / p_max,
        "inertia_mws_per_mw": np.where(
            synchronous, pd.to_numeric(frame["h_s"], errors="coerce").fillna(0.0).to_numpy() * s_nom / p_max, 0.0
        ),
        "unit_size_mw": p_max,
    }


def thermal_table(
    static,
    planned_map: dict,
    templates: pd.DataFrame,
    gas_brownfield: pd.DataFrame,
    targets: pd.DataFrame,
    costs: PlanningCosts,
) -> pd.DataFrame:
    """Combine fixed thermal groups with expandable gas candidates at AC buses.

    Planned CCGT/OCGT rows replace the normal variant's gas allocation; their
    initial MW are surviving/carry-over stock and their operating coefficients
    come from country/technology templates. Other thermal capacity stays fixed.
    """
    generators = static.generators[static.generators["category"].eq("thermal")].copy()
    planned_mask = pd.Series(False, index=generators.index)
    for rule in planned_map.values():
        planned_mask |= generators["fuel_type"].astype(str).eq(rule["fuel_type"]) & generators["technology"].astype(
            str
        ).eq(rule["technology"])
    exogenous = generators[~planned_mask].copy()
    parameters = _unit_parameters(exogenous)
    exo_rows = pd.DataFrame(
        {
            "gen_id": exogenous["generator_id"].astype(str),
            "fuel_code": exogenous.get("carrier", pd.Series("", index=exogenous.index)).astype(str),
            "technology": exogenous["technology"].astype(str),
            "bus_id": exogenous["bus_id"].astype(str),
            "model_country": exogenous["country"].astype(str),
            "carrier": (exogenous["fuel_type"].astype(str) + "_" + exogenous["technology"].astype(str)).str.lower(),
            "planned": False,
            "capacity_mw": exogenous["p_max_total_mw"].astype(float),
            "sync_area": exogenous["sync_area"].astype(str),
            "capex_eur_per_mw": 0.0,
            **{key: value for key, value in parameters.items() if key != "unit_size_mw"},
        }
    )

    buses = static.buses[~static.buses["is_dc"].map(_truthy)]
    planned_rows = []
    upper = targets.set_index(["model_country", "carrier"])["upper_mw"]
    existing = gas_brownfield.groupby(["bus_id", "carrier"])["capacity_mw"].sum()
    for bus in buses.itertuples(index=False):
        for carrier in GAS_CARRIERS:
            existing_mw = float(existing.get((str(bus.bus_id), carrier), 0.0))
            if existing_mw <= 0.0 and float(upper.get((str(bus.country), carrier), 0.0)) <= 0.0:
                continue
            template = _template(templates, str(bus.country), carrier)
            planned_rows.append(
                {
                    "gen_id": f"{carrier}|{bus.bus_id}",
                    "fuel_code": "B04",
                    "technology": carrier.upper(),
                    "bus_id": str(bus.bus_id),
                    "model_country": str(bus.country),
                    "carrier": carrier,
                    "planned": True,
                    "capacity_mw": existing_mw,
                    "sync_area": str(bus.sync_area),
                    "capex_eur_per_mw": costs.carrier_eur_per_mw[carrier],
                    "p_min_pu": template["p_min_pu"],
                    "availability": template["availability"],
                    "var_cost_eur_per_mwh": template["var_cost_eur_per_mwh"],
                    "startup_eur_per_mw": template["startup_eur_per_mw"],
                    "inertia_mws_per_mw": template["inertia_mws_per_mw"],
                }
            )
    return pd.concat([exo_rows, pd.DataFrame(planned_rows)], ignore_index=True)


def _template(templates: pd.DataFrame, country: str, carrier: str) -> pd.Series:
    rows = templates[templates["carrier"].eq(carrier)]
    match = rows[rows["model_country"].eq(country)]
    if match.empty:
        match = rows[rows["model_country"].eq("__all__")]
    if match.empty:
        raise ValueError(f"no operating parameters for new {carrier}")
    return match.iloc[0]


# --------------------------------------------------------------------------- time series


def _pivot(frame: pd.DataFrame, key: str, value: str, ids: list[str]) -> np.ndarray:
    """(ids, 8760) matrix from a long frame with ``timestep`` 1..8760."""
    out = np.zeros((len(ids), HOURS_PER_YEAR))
    if frame.empty or not ids:
        return out
    position = {item: i for i, item in enumerate(ids)}
    rows = frame[key].astype(str).map(position)
    keep = rows.notna().to_numpy()
    cols = frame["timestep"].to_numpy(int)[keep] - 1
    np.add.at(out, (rows[keep].to_numpy(int), cols), pd.to_numeric(frame[value]).to_numpy(float)[keep])
    return out


@dataclass
class _Series:
    load: list = field(default_factory=list)
    res_cf: list = field(default_factory=list)
    exo_avail: list = field(default_factory=list)
    exo_cost: list = field(default_factory=list)
    hydro_inflow: list = field(default_factory=list)
    dsr_avail: list = field(default_factory=list)
    h2_block: list = field(default_factory=list)


def exogenous_frame(static, settings: dict) -> pd.DataFrame:
    """Rows of exogenous infeed: other RES/non-RES units and exogenous RES per bus."""
    others = static.generators[static.generators["category"].isin(["other_res", "other_nonres"])]
    rows = [
        pd.DataFrame(
            {
                "exo_id": others["generator_id"].astype(str),
                "bus_id": others["bus_id"].astype(str),
                "kind": others["category"].astype(str),
                "sync_area": others["sync_area"].astype(str),
                "inertia_mws_per_mw": 0.0,
                "p_max_mw": others["p_max_total_mw"].astype(float),
                "var_cost_eur_per_mwh": others["variable_cost_eur_per_mwh"].astype(float),
            }
        )
    ]
    sync_area = static.buses.set_index("bus_id")["sync_area"].astype(str)
    for technology in settings["normal"]["exogenous_res_technologies"]:
        buses = static.buses.loc[~static.buses["is_dc"].map(_truthy), "bus_id"].astype(str)
        rows.append(
            pd.DataFrame(
                {
                    "exo_id": technology + "|" + buses,
                    "bus_id": buses.to_numpy(),
                    "kind": technology,
                    "sync_area": buses.map(sync_area).to_numpy(),
                    "inertia_mws_per_mw": 0.0,
                    "p_max_mw": np.nan,
                    "var_cost_eur_per_mwh": 0.0,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def read_weather_year(
    loader, static, weather_year: int, exo: pd.DataFrame, hydro: pd.DataFrame, block_hours: int, series: _Series
) -> None:
    """Append one source year with consistent block power, energy and cost units.

    Load/available power use block means, while hydro inflow and H2 demand use
    sums of hourly energy. Exogenous marginal costs are availability-weighted,
    so the block's cost coefficient corresponds to its available generation.
    Seasonal splicing is deliberately deferred until every source year exists.
    """
    ts = loader.load_timeseries(start_timestep=1, hours=HOURS_PER_YEAR, weather_years=[weather_year])
    bus_ids = static.buses["bus_id"].astype(str).tolist()
    series.load.append(block_reduce(_pivot(ts.load, "bus_id", "load_mw", bus_ids), block_hours))

    avail = np.zeros((len(exo), HOURS_PER_YEAR))
    cost = np.repeat(exo["var_cost_eur_per_mwh"].to_numpy(float)[:, None], HOURS_PER_YEAR, axis=1)
    others = exo["kind"].isin(["other_res", "other_nonres"]).to_numpy()
    other_ids = exo.loc[others, "exo_id"].tolist()
    generator_avail = ts.generator_availability
    if len(other_ids):
        observed = set(generator_avail["generator_id"].astype(str)) if not generator_avail.empty else set()
        values = _pivot(generator_avail, "generator_id", "available_mw", other_ids)
        constant = exo.loc[others, "p_max_mw"].to_numpy(float)
        missing = np.array([gid not in observed for gid in other_ids])
        values[missing] = constant[missing, None]
        avail[others] = values
        if not generator_avail.empty and "marginal_cost_eur_per_mwh" in generator_avail:
            weighted = _pivot(
                generator_avail.assign(
                    _cw=generator_avail["marginal_cost_eur_per_mwh"] * generator_avail["available_mw"]
                ),
                "generator_id",
                "_cw",
                other_ids,
            )
            with np.errstate(invalid="ignore", divide="ignore"):
                observed_cost = np.where(values > 0.0, weighted / np.where(values > 0.0, values, 1.0), np.nan)
            cost[others] = np.where(np.isfinite(observed_cost), observed_cost, cost[others])
    res_rows = ~others
    if res_rows.any():
        res = ts.res_availability.assign(_key=lambda f: f["technology"].astype(str) + "|" + f["bus_id"].astype(str))
        avail[res_rows] = _pivot(res, "_key", "available_mw", exo.loc[res_rows, "exo_id"].tolist())
    series.exo_avail.append(block_reduce(avail, block_hours))
    weighted_cost = block_reduce(cost * np.maximum(avail, 1e-9), block_hours) / block_reduce(
        np.maximum(avail, 1e-9), block_hours
    )
    series.exo_cost.append(weighted_cost)

    inflow = _pivot(ts.hydro_inflows, "reservoir_id", "inflow_mwh", hydro["reservoir_id"].astype(str).tolist())
    series.hydro_inflow.append(block_reduce(inflow, block_hours, how="sum"))

    dsr_ids = static.dsr["dsr_id"].astype(str).tolist() if not static.dsr.empty else []
    series.dsr_avail.append(block_reduce(_pivot(ts.dsr_availability, "dsr_id", "available_mw", dsr_ids), block_hours))

    hourly_h2 = np.zeros(HOURS_PER_YEAR)
    if not ts.h2_demand.empty:
        np.add.at(
            hourly_h2,
            ts.h2_demand["timestep"].to_numpy(int) - 1,
            pd.to_numeric(ts.h2_demand["h2_demand_mw"]).to_numpy(float),
        )
    series.h2_block.append(block_reduce(hourly_h2, block_hours, how="sum"))


# --------------------------------------------------------------------------- RES classes


def res_class_inputs(
    settings: dict, year: int, weather_years: list[int], cells: pd.DataFrame, cluster_map, block_hours: int
) -> tuple[list[str], list[np.ndarray], pd.DataFrame]:
    """Class profiles per weather year and the calibration factors."""
    atlite_dir = year_path(settings, "res.atlite_dir", year)
    pecd_dir = year_path(settings, "res.pecd_dir", year)
    capacities = zone_capacities(
        year_path(settings, "res.solar_capacity_csv", year), year_path(settings, "res.wind_capacity_csv", year), year
    )
    national = national_capacity(capacities, cluster_map)
    generation = national_res_generation(pecd_dir, capacities, cluster_map, weather_years)
    res_ids = sorted(cells["res_id"].unique())
    per_year = []
    alpha_rows = []
    for wy in weather_years:
        profiles = np.zeros((len(res_ids), HOURS_PER_YEAR))
        for technology in RES_CARRIERS:
            tech_cells = cells[cells["technology"].eq(technology)].reset_index(drop=True)
            if tech_cells.empty:
                continue
            LOG.info("reading %s capacity factors %d for %d cells", technology, wy, len(tech_cells))
            cf = rc.read_cell_cf(atlite_dir, technology, wy, tech_cells)
            normal = tech_cells["normal_capacity_mw"].to_numpy(float)
            potential = tech_cells["p_nom_max_mw"].to_numpy(float)
            countries = tech_cells["model_country"].astype(str).to_numpy()
            # NT capacity of the normal variant as weight; countries without it use the potential.
            has_normal = pd.Series(normal).groupby(countries).transform("sum").to_numpy() > 0.0
            weights = np.where(has_normal, normal, potential)
            cap = national[national["technology"].eq(technology)].set_index("model_country")["capacity_mw"]
            energy = generation[technology].get(wy, pd.DataFrame())
            pecd_mean = {
                country: float(energy[country].mean()) / float(cap[country])
                for country in energy.columns
                if country in cap.index and cap[country] > 0.0
            }
            alpha = rc.calibrate(
                cf,
                weights,
                countries,
                pecd_mean,
                technology=technology,
                weather_year=wy,
                alpha_max=float(settings["res"]["alpha_max"]),
            )
            alpha_rows.append(alpha)
            tech_ids = sorted(tech_cells["res_id"].unique())
            tech_profiles = rc.class_profiles(
                cf, tech_cells, tech_ids, dict(zip(alpha["model_country"], alpha["alpha"]))
            )
            index = [res_ids.index(res_id) for res_id in tech_ids]
            profiles[index] = tech_profiles
        # The tiny values arise from class weights and block means; clipping
        # raw hourly raster values would leave these matrix coefficients intact.
        per_year.append(
            rc.zero_small_capacity_factors(
                block_reduce(profiles, block_hours),
                settings["res"].get("capacity_factor_zero_threshold", 1e-5),
            )
        )
    return res_ids, per_year, pd.concat(alpha_rows, ignore_index=True) if alpha_rows else pd.DataFrame()


# --------------------------------------------------------------------------- brownfield and carry-over


def crosswalk(previous_bus_map: pd.DataFrame, current_bus_map: pd.DataFrame) -> pd.DataFrame:
    """Share of each previous bus that lies in each current bus (by raw buses)."""
    joined = previous_bus_map.rename(columns={"bus_id_red": "previous"}).merge(
        current_bus_map.rename(columns={"bus_id_red": "current"}), on="bus_id"
    )
    counts = joined.groupby(["previous", "current"]).size().rename("n").reset_index()
    counts["share"] = counts["n"] / counts.groupby("previous")["n"].transform("sum")
    return counts[["previous", "current", "share"]]


def brownfield_tables(
    settings: dict,
    year: int,
    bus_map: pd.DataFrame,
    cells: pd.DataFrame,
    costs: PlanningCosts,
    carryover: Carryover,
    country_of_bus: pd.Series,
    *,
    dc_bus_ids: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Existing RES per cell, gas and BESS per bus (raw plants plus previous horizons)."""
    config = settings["brownfield"]
    lifetimes = {**config["default_lifetime_years"], **costs.lifetime_years}
    plants = bf.read_raw_plants(year_path(settings, "brownfield.plants_csv", year))
    survivors = bf.surviving_plants(
        plants,
        carrier_rules=config["carriers"],
        lifetimes=lifetimes,
        base_year=int(settings["base_year"]),
        target_year=int(year),
    )
    survivors = bf.attach_reduced_bus(survivors, bus_map)
    survivors["model_country"] = survivors["bus_id"].map(country_of_bus)
    survivors = survivors.dropna(subset=["model_country"])
    if survivors["bus_id"].astype(str).isin(dc_bus_ids or []).any():
        raise ValueError("Brownfield plants are assigned to DC terminals; correct the source allocation")
    existing_cells = bf.place_res_plants_in_cells(survivors[survivors["carrier"].isin(RES_CARRIERS)], cells)
    if not carryover.res_cells.empty:
        added = carryover.res_cells.groupby("cell_id")["added_mw"].sum()
        known = added[added.index.isin(cells["cell_id"])]
        merged = existing_cells.set_index("cell_id")["existing_mw"].add(known, fill_value=0.0)
        existing_cells = merged.rename("existing_mw").reset_index()

    raw_to_bus = bus_map.set_index("bus_id")["bus_id_red"].astype(str)
    gas = survivors[survivors["carrier"].isin(GAS_CARRIERS)][["bus_id", "carrier", "Capacity"]].rename(
        columns={"Capacity": "capacity_mw"}
    )
    if not carryover.gas_raw.empty:
        carried = carryover.gas_raw.assign(bus_id=carryover.gas_raw["raw_bus"].map(raw_to_bus)).dropna(
            subset=["bus_id"]
        )
        gas = pd.concat(
            [gas, carried.rename(columns={"added_mw": "capacity_mw"})[["bus_id", "carrier", "capacity_mw"]]]
        )
    gas = gas.groupby(["bus_id", "carrier"], as_index=False)["capacity_mw"].sum()
    gas["model_country"] = gas["bus_id"].map(country_of_bus)

    bess = survivors[survivors["carrier"].eq("bess")][["bus_id", "Capacity"]].rename(
        columns={"Capacity": "capacity_mw"}
    )
    if not carryover.bess_raw.empty:
        carried = carryover.bess_raw.assign(bus_id=carryover.bess_raw["raw_bus"].map(raw_to_bus)).dropna(
            subset=["bus_id"]
        )
        bess = pd.concat([bess, carried.rename(columns={"added_mw": "capacity_mw"})[["bus_id", "capacity_mw"]]])
    bess = bess.groupby("bus_id", as_index=False)["capacity_mw"].sum()
    bess["model_country"] = bess["bus_id"].map(country_of_bus)

    diagnostics = {
        "surviving_plants": int(len(survivors)),
        "date_in_imputed": int(survivors["date_in_imputed"].sum()),
        "brownfield_mw_by_carrier": survivors.groupby("carrier")["Capacity"].sum().round(1).to_dict(),
    }
    return existing_cells, gas, bess, diagnostics


# --------------------------------------------------------------------------- assembly


def ac_siting_cells(cells: pd.DataFrame, buses: pd.DataFrame, carryover: Carryover):
    """Exclude DC-terminal potentials without moving them to an arbitrary AC bus.

    AC island buses remain eligible. A legacy investment on a removed cell is
    an inconsistent predecessor, not capacity that may silently disappear.
    """
    dc = set(buses.loc[buses["is_dc"].map(_truthy), "bus_id"].astype(str))
    excluded = cells["bus_id"].astype(str).isin(dc)
    if not carryover.res_cells.empty:
        inherited = carryover.res_cells.loc[
            carryover.res_cells["cell_id"].isin(cells.loc[excluded, "cell_id"])
            & carryover.res_cells["added_mw"].gt(0.0)]
        if not inherited.empty:
            raise ValueError("RES carry-over is assigned to DC terminals; correct/recompute the predecessor")
    diagnostics = {"excluded_dc_cell_count": int(excluded.sum()),
                   "excluded_dc_potential_mw": float(cells.loc[excluded, "p_nom_max_mw"].sum()),
                   "dc_bus_ids": sorted(dc)}
    return cells.loc[~excluded].copy(), diagnostics


def build_horizon(
    settings: dict,
    year: int,
    selection: pd.DataFrame,
    carryover: Carryover | None = None,
    *,
    loader=None,
) -> tuple[HorizonInputs, HorizonContext]:
    """Assemble one target year while preserving the accepted previous buildout.

    ``selection`` contains complete weather periods and their probabilities.
    Seasonal periods may require two calendar-year files; every time-dependent
    family is spliced with the same boundary before concatenation. Mean MW and
    summed MWh are kept distinct during block aggregation.
    """
    carryover = carryover or Carryover()
    weather_years = selection["weather_year"].astype(int).tolist()
    from planning.chronology import calendar, source_years, splice, planning_weeks, period_metadata
    mode = calendar(settings)
    sources = source_years(weather_years, mode)
    weights = selection["weight"].to_numpy(float)
    weights = weights / weights.sum()
    block_hours = int(settings["time"]["block_hours"])
    grid_dir = year_path(settings, "grid_dir", year)
    cluster_map = network_country_map(grid_dir)
    bus_map = read_table(grid_dir / "bus_map.csv").astype(str)

    costs = planning_costs(
        load_technology_data(
            year_path(settings, "costs.technology_data_csv", year), settings["costs"]["discount_rate"]
        ),
        settings["costs"]["technologies"],
        settings["costs"]["length_factor"],
    )
    loader = loader or fcruc_loader(settings, year, sources)
    static = loader.load_static()
    buses = static.buses.copy()
    buses["is_dc"] = buses["is_dc"].map(_truthy)
    country_of_bus = buses.set_index("bus_id")["country"].astype(str)
    model_countries = sorted(buses.loc[~buses["is_dc"], "country"].astype(str).unique())

    cells = rc.read_case_cells(
        year_path(settings, "res.cells_dir", year), year_path(settings, "res.atlite_dir", year), buses
    )
    cells, siting_diagnostics = ac_siting_cells(cells, buses, carryover)
    cells = rc.assign_classes(cells, int(settings["res"]["classes_per_bus"]))
    existing_cells, gas_bf, bess_bf, bf_diag = brownfield_tables(
        settings, year, bus_map, cells, costs, carryover, country_of_bus,
        dc_bus_ids=siting_diagnostics["dc_bus_ids"],
    )
    for name, stock in (("gas", gas_bf), ("bess", bess_bf)):
        if stock["bus_id"].astype(str).isin(siting_diagnostics["dc_bus_ids"]).any():
            raise ValueError(f"{name} brownfield/carry-over is assigned to DC terminals")

    targets_cfg = settings["targets"]
    targets = build_targets(
        solar_csv=year_path(settings, "res.solar_capacity_csv", year),
        wind_csv=year_path(settings, "res.wind_capacity_csv", year),
        thermal_parameters_csv=year_path(settings, "targets.thermal_parameters_csv", year),
        battery_csv=year_path(settings, "targets.battery_csv", year),
        thermal_capacity_csv=year_path(settings, "targets.thermal_capacity_csv", year),
        year=year,
        scenario=targets_cfg["scenario"],
        cluster_map=cluster_map,
        model_countries=model_countries,
        band=float(targets_cfg["band"]),
    )
    classes = rc.class_table(cells, existing_cells)
    existing = pd.concat(
        [
            classes.groupby(["model_country", "technology"], as_index=False)["existing_mw"]
            .sum()
            .rename(columns={"technology": "carrier", "existing_mw": "capacity_mw"}),
            gas_bf[["model_country", "carrier", "capacity_mw"]],
            bess_bf.assign(carrier="bess")[["model_country", "carrier", "capacity_mw"]],
        ],
        ignore_index=True,
    )
    # Existing stock includes earlier CEP additions. Derive both national and
    # EU constraints from that same stock, including countries absent from NT.
    targets, eu_totals = apply_brownfield_to_bands(targets, existing, fix_eu_total=bool(targets_cfg["fix_eu_total"]))
    # EU totals were derived before any explicitly authorised site exceptions.
    targets = apply_site_limited_lower_bounds(
        targets, classes, targets_cfg.get("site_limited_lower_bounds", []), year=year
    )
    site_exceptions = targets.attrs.get("site_limited_lower_bounds", [])
    if site_exceptions:
        eu_totals["feasible_low_mw_before_site_limits"] = eu_totals["feasible_low_mw"]
        low = targets.groupby("carrier")["lower_mw"].sum()
        eu_totals["feasible_low_mw"] = eu_totals["carrier"].map(low)
        LOG.info("Applied explicitly authorised site-limited lower bounds: %s", site_exceptions)


    expansion = network_expansion(settings, year)
    projects = committed_projects(settings, year, grid_dir)
    if projects is not None and not expansion["enabled"]:
        LOG.warning("TYNDP projects after %d are removed for %d without expansion options",
                    projects.summary["after_year"], year)
    lines, links = network_tables(static, grid_dir, costs, expansion, projects)
    lines, links = _apply_line_carryover(lines, links, carryover, bus_map)
    from planning.network_maintenance import load_network_maintenance
    network_availability, network_maintenance_diagnostics = load_network_maintenance(
        settings, year, weather_years, grid_dir, lines, links, projects)

    templates = gas_templates(static.generators, settings["normal"]["planned_thermal"])
    thermal = thermal_table(static, settings["normal"]["planned_thermal"], templates, gas_bf, targets, costs)
    from planning.thermal_availability import load_cep_availability
    # The profile is already the maintenance-prioritised combination of both
    # outage types, projected to these exact thermal rows. Do not apply FOR again.
    thermal_availability, availability_diagnostics = load_cep_availability(
        settings, year, weather_years, thermal, gas_profile_sources=carryover.gas_profile_sources)

    exo = exogenous_frame(static, settings)
    hydro = static.hydro.copy()
    hydro_frame = pd.DataFrame(
        {
            "hydro_id": hydro["hydro_id"].astype(str),
            "bus_id": hydro["bus_id"].astype(str),
            "reservoir_id": hydro["reservoir_id"].astype(str),
            "turbine_max_mw": hydro["turbine_max_mw"].astype(float),
            "pump_max_mw": pd.to_numeric(hydro["pump_max_mw"], errors="coerce").fillna(0.0),
            "storage_min_mwh": pd.to_numeric(hydro["storage_min_mwh"], errors="coerce").fillna(0.0),
            "storage_max_mwh": pd.to_numeric(hydro["storage_max_mwh"], errors="coerce").fillna(0.0),
            "eta_turbine": pd.to_numeric(hydro["eta_turbine"], errors="coerce").fillna(1.0),
            "eta_pump": pd.to_numeric(hydro["eta_pump"], errors="coerce").fillna(1.0),
            "sync_area": hydro["bus_id"].astype(str).map(buses.set_index("bus_id")["sync_area"]).astype(str),
        }
    )
    turbine = hydro_frame["turbine_max_mw"].clip(lower=1e-6)
    s_nom = pd.to_numeric(hydro["s_nom_mva"], errors="coerce").fillna(hydro_frame["turbine_max_mw"])
    synchronous = (
        hydro["is_synchronous"].map(_truthy) if "is_synchronous" in hydro else pd.Series(True, index=hydro.index)
    )
    hydro_frame["inertia_mws_per_mw"] = np.where(
        synchronous.to_numpy(bool), pd.to_numeric(hydro["h_s"], errors="coerce").fillna(0.0) * s_nom / turbine, 0.0
    )

    series = _Series()
    for wy in sources:
        LOG.info("reading normal-variant time series for weather year %d", wy)
        read_weather_year(loader, static, wy, exo, hydro_frame, block_hours, series)
    res_ids, source_cf, alpha = res_class_inputs(settings, year, sources, cells, cluster_map, block_hours)
    # Use adjacent actual source years for all families. Mixing a seasonal load
    # series with calendar-year RES or outages would break the stress event.
    res_cf_years = [splice(dict(zip(sources, source_cf)), wy, mode, block_hours) for wy in weather_years]
    for name in ("load", "exo_avail", "exo_cost", "hydro_inflow", "dsr_avail", "h2_block"):
        per_year = dict(zip(sources, getattr(series, name)))
        setattr(series, name, [splice(per_year, wy, mode, block_hours) for wy in weather_years])
    classes = classes.set_index("res_id").reindex(res_ids).reset_index()
    classes["capex_eur_per_mw"] = classes["technology"].map(costs.carrier_eur_per_mw)

    bess = _bess_frame(buses, bess_bf, targets, costs)
    areas = _areas_frame(settings, buses, carryover)
    electrolysers = static.hydrogen.copy()
    eligible = buses.loc[~buses["is_dc"], ["bus_id", "country"]]
    electrolyser_buses = electrolysers[["country", "efficiency"]].merge(eligible, on="country")[
        ["country", "bus_id", "efficiency"]
    ]
    electrolyser_power = electrolysers.set_index("country")["electrolyser_power_mw"].astype(float)
    load = np.concatenate(series.load, axis=1)
    allocation_mode = settings["hydrogen"]["electrolyser_allocation"]
    normal_allocation = year_path(settings, "normal.electrolyser_bus_csv", year)
    if allocation_mode == "load_share" and normal_allocation is not None and normal_allocation.exists():
        electrolyser_buses = read_electrolyser_allocation(normal_allocation, electrolyser_buses, electrolyser_power)
    else:
        if allocation_mode == "load_share":
            LOG.warning("%s is missing; load shares come from the planning weather years", normal_allocation)
        bus_energy = pd.Series(
            load @ np.repeat(weights, HOURS_PER_YEAR // block_hours), index=buses["bus_id"].astype(str)
        )
        electrolyser_buses = allocate_electrolysers(
            electrolyser_buses,
            electrolyser_power,
            bus_energy,
            allocation_mode,
            float(settings["hydrogen"]["max_electrolyser_share_per_bus"]),
        )

    weeks = planning_weeks(block_hours, year, mode)
    h2_demand_block = np.vstack(series.h2_block)
    # HorizonInputs is the final shared contract for direct LP and Benders.
    # The separate context retains allocation/provenance needed after solving.
    inputs = HorizonInputs(
        target_year=int(year),
        weather_years=weather_years,
        year_weights=weights,
        block_hours=block_hours,
        blocks_per_year=HOURS_PER_YEAR // block_hours,
        block_week=weeks,
        buses=buses[["bus_id", "country", "sync_area", "is_dc"]].reset_index(drop=True),
        lines=lines,
        links=links,
        load=load,
        res=classes[["res_id", "bus_id", "technology", "model_country", "existing_mw", "p_max_mw", "capex_eur_per_mw"]],
        res_cf=np.concatenate(res_cf_years, axis=1),
        exo=exo[["exo_id", "bus_id", "kind", "sync_area", "inertia_mws_per_mw"]].assign(
            inertia_mws_per_mw=np.where(
                exo["kind"].eq("csp"), float(settings["normal"].get("csp_inertia_h_s", 3.5)), 0.0
            )
        ),
        exo_avail=np.concatenate(series.exo_avail, axis=1),
        exo_cost=np.concatenate(series.exo_cost, axis=1),
        thermal=thermal,
        thermal_availability=thermal_availability,
        **network_availability,
        hydro=hydro_frame,
        hydro_inflow=np.concatenate(series.hydro_inflow, axis=1),
        bess=bess,
        dsr=pd.DataFrame(
            {
                "dsr_id": static.dsr["dsr_id"].astype(str) if not static.dsr.empty else [],
                "bus_id": static.dsr["bus_id"].astype(str) if not static.dsr.empty else [],
                "cost_eur_per_mwh": static.dsr["variable_cost_eur_per_mwh"].astype(float)
                if not static.dsr.empty
                else [],
            }
        ),
        dsr_avail=np.concatenate(series.dsr_avail, axis=1),
        electrolyser_buses=electrolyser_buses,
        electrolyser_power=electrolyser_power,
        h2_demand_week=weekly_sums(h2_demand_block, weeks),
        h2_demand_block=h2_demand_block,
        h2_price_eur_per_mwh=hydrogen_price(settings, year),
        targets=targets,
        eu_totals=eu_totals,
        areas=areas,
        volume_factor=None if expansion.get("volume_factor") is None else float(expansion["volume_factor"]),
        voll_eur_per_mwh=float(settings["costs"]["value_of_lost_load_eur_per_mwh"]),
        loss_tangents=int(settings["network"]["loss_tangents"]),
        s_max_pu=float(settings["network"]["s_max_pu"]),
        diagnostics={
            "ac_capacity_siting": siting_diagnostics,
            "transmission_expansion": expansion,
            "tyndp_projects": {"mode": "all"} if projects is None else projects.summary,
            "chronology": [period_metadata(wy, mode) for wy in weather_years],
            "thermal_availability": availability_diagnostics,
            "network_maintenance": network_maintenance_diagnostics,
            "brownfield": bf_diag,
            "countries_outside_model": targets.attrs.get("countries_outside_model", []),
            "site_limited_lower_bounds": site_exceptions,
            "res_capacity_factor_zero_threshold": float(settings["res"].get("capacity_factor_zero_threshold", 1e-5)),
            "res_capacity_factor_zero_comparison": "<=",
        },
    )
    context = HorizonContext(
        year=int(year),
        grid_dir=grid_dir,
        bus_map=bus_map,
        cells=cells,
        existing_cells=existing_cells,
        targets=targets,
        eu_totals=eu_totals,
        alpha=alpha,
        gas_templates=templates,
        costs=costs,
        static=static,
        diagnostics=inputs.diagnostics,
        tyndp_projects=None if projects is None else projects.details,
    )
    return inputs, context


def committed_projects(settings: dict, year: int, grid_dir: Path):
    """Committed network of ``year`` or ``None`` for the supplied network (mode all)."""
    policy = tyndp_project_policy(settings, year)
    if policy["mode"] == "all":
        return None
    from planning.tyndp_projects import committed_network
    raw_dir = format_path(policy["raw_network_dir"], settings, year=year)
    return committed_network(grid_dir, raw_dir, year, policy)


def _bess_frame(
    buses: pd.DataFrame, brownfield: pd.DataFrame, targets: pd.DataFrame, costs: PlanningCosts
) -> pd.DataFrame:
    bess_targets = targets[targets["carrier"].eq("bess")].set_index("model_country")
    existing = brownfield.set_index("bus_id")["capacity_mw"]
    ac = buses[~buses["is_dc"]]
    rows = []
    for bus in ac.itertuples(index=False):
        country = str(bus.country)
        target = bess_targets.loc[country] if country in bess_targets.index else None
        brownfield_mw = float(existing.get(str(bus.bus_id), 0.0))
        if brownfield_mw <= 0.0 and (target is None or float(target["upper_mw"]) <= 0.0):
            continue
        hours = 2.0
        efficiency = 0.85
        if target is not None and float(target["nt_mw"]) > 0.0:
            hours = float(target["nt_energy_mwh"]) / float(target["nt_mw"]) if target["nt_energy_mwh"] > 0 else hours
            if np.isfinite(target["round_trip_efficiency"]) and target["round_trip_efficiency"] > 0.0:
                efficiency = float(target["round_trip_efficiency"])
        one_way = float(np.sqrt(efficiency))
        rows.append(
            {
                "bess_id": f"bess|{bus.bus_id}",
                "bus_id": str(bus.bus_id),
                "model_country": country,
                "brownfield_mw": brownfield_mw,
                "max_hours": hours,
                "eta_charge": one_way,
                "eta_discharge": one_way,
                "capex_eur_per_mw": costs.bess_eur_per_mw(hours),
                "sync_area": str(bus.sync_area),
            }
        )
    return pd.DataFrame(rows)


def _areas_frame(settings: dict, buses: pd.DataFrame, carryover: Carryover) -> pd.DataFrame:
    """RoCoF, reserve and synthetic-inertia data per synchronous area.

    With ``stability.enabled`` off every requirement is zero and no synthetic
    inertia can be built, so the areas only report the available inertia.
    """
    stability = settings["stability"]
    enabled = bool(stability.get("enabled", False))
    factor = float(stability["f0_hz"]) / (2.0 * float(stability["rocof_hz_per_s"]))
    si = stability["synthetic_inertia"]
    si_enabled = enabled and bool(si.get("enabled"))
    cost = si.get("cost_eur_per_mws_a")
    if si_enabled and cost is None:
        raise ValueError(
            "stability.synthetic_inertia.cost_eur_per_mws_a is required when synthetic inertia is enabled "
            "(annualised E-STATCOM cost per MWs, see planning/README.md)"
        )
    rows = []
    for area in sorted(buses.loc[~buses["is_dc"], "sync_area"].astype(str).unique()):
        incident = stability["reference_incident_mw"].get(area)
        rows.append(
            {
                "area": area,
                "inertia_required_mws": factor * float(incident) if enabled and incident is not None else 0.0,
                "reserve_mw": float(stability["reserve_mw"].get(area, 0.0)) if enabled else 0.0,
                "si_existing_mws": float(carryover.synthetic_inertia_mws.get(area, 0.0)) if enabled else 0.0,
                "si_cost_eur_per_mws": 0.0 if cost is None else float(cost),
                "si_enabled": si_enabled,
            }
        )
    return pd.DataFrame(rows)


def allocate_electrolysers(
    electrolyser_buses: pd.DataFrame,
    power: pd.Series,
    bus_energy: pd.Series,
    mode: str,
    max_share_per_bus: float = 1.0,
) -> pd.DataFrame:
    """Split the NT electrolyser power of each country over its AC buses.

    ``optimised`` leaves the split to the LP and caps each bus at
    ``max_share_per_bus`` of the country power, raised to ``1/n`` for a country
    with ``n`` buses so that the cap stays feasible. The copperplate has no H2
    transport cost, so without a cap the LP may put a whole country on one bus.
    ``load_share`` fixes each bus to the country power times its share of
    ``bus_energy`` (weighted load over the planning weather years); a country
    without load is split evenly.
    """
    out = electrolyser_buses.reset_index(drop=True).copy()
    national = out["country"].map(power).fillna(0.0).to_numpy(float)
    count = out.groupby("country")["bus_id"].transform("size").to_numpy(float)
    if mode == "optimised":
        if not 0.0 < max_share_per_bus <= 1.0:
            raise ValueError("hydrogen.max_electrolyser_share_per_bus must lie in (0, 1]")
        out["max_mw"] = national * np.maximum(max_share_per_bus, 1.0 / count)
        return out
    if mode != "load_share":
        raise ValueError("hydrogen.electrolyser_allocation must be 'load_share' or 'optimised'")
    energy = out["bus_id"].astype(str).map(bus_energy).fillna(0.0).clip(lower=0.0)
    total = energy.groupby(out["country"]).transform("sum")
    share = np.where(total > 0.0, energy / total.where(total > 0.0, 1.0), 1.0 / count)
    out["power_mw"] = national * share
    return out


def read_electrolyser_allocation(path: Path, electrolyser_buses: pd.DataFrame, power: pd.Series) -> pd.DataFrame:
    """Electrolyser power per bus from the normal variant's ``electrolyser_bus.csv``.

    The file (``country``, ``connection_bus_id``, ``power_mw``) holds the same
    load-share split as :func:`allocate_electrolysers`, so normal and ``_cep``
    place electrolysers identically. Buses not listed get no electrolysis.
    """
    table = read_table(path)
    missing = {"country", "connection_bus_id", "power_mw"} - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    per_bus = pd.to_numeric(table["power_mw"], errors="coerce").groupby(table["connection_bus_id"].astype(str)).sum()
    out = electrolyser_buses.reset_index(drop=True).copy()
    unknown = sorted(set(per_bus.index) - set(out["bus_id"].astype(str)))
    if unknown:
        raise ValueError(f"{path} names buses outside the AC buses of electrolyser countries: {unknown[:10]}")
    out["power_mw"] = out["bus_id"].astype(str).map(per_bus).fillna(0.0)
    totals = out.groupby("country")["power_mw"].sum()
    national = power.reindex(totals.index).fillna(0.0)
    mismatch = ~np.isclose(totals.to_numpy(float), national.to_numpy(float), rtol=1e-6, atol=1e-3)
    if mismatch.any():
        raise ValueError(
            f"{path} does not add up to the national electrolyser power of {sorted(totals.index[mismatch])}"
        )
    return out


def hydrogen_price(settings: dict, year: int) -> float:
    """Read the explicit or commodity-table H2 price, converting EUR/GJ to EUR/MWh."""
    configured = settings["hydrogen"].get("price_eur_per_mwh_h2")
    if configured is not None:
        return float(configured)
    prices = read_table(year_path(settings, "hydrogen.commodity_prices_csv", year))
    row = prices[
        pd.to_numeric(prices["year"], errors="coerce").eq(year) & prices["plant_type"].astype(str).eq("Hydrogen")
    ]
    if row.empty:
        raise ValueError(f"no hydrogen price for {year}")
    value = float(row["price"].iloc[0])
    unit = str(row["unit"].iloc[0]).upper()
    return value * 3.6 if "GJ" in unit else value


def _apply_line_carryover(
    lines: pd.DataFrame, links: pd.DataFrame, carryover: Carryover, bus_map: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add capacity built earlier on the corridor between the same reduced buses."""
    if carryover.line_raw.empty:
        return lines, links
    raw_to_bus = bus_map.set_index("bus_id")["bus_id_red"].astype(str)
    added = carryover.line_raw.assign(
        bus0=carryover.line_raw["raw_bus0"].map(raw_to_bus), bus1=carryover.line_raw["raw_bus1"].map(raw_to_bus)
    ).dropna(subset=["bus0", "bus1"])
    lines = lines.copy()
    pair = lines.apply(lambda r: frozenset((r["bus0"], r["bus1"])), axis=1)
    for row in added.itertuples(index=False):
        match = pair.eq(frozenset((row.bus0, row.bus1)))
        if not match.any():
            LOG.warning("no corridor for carried-over line capacity %s-%s", row.bus0, row.bus1)
            continue
        index = lines.index[match][0]
        ratio = (lines.at[index, "s_nom_mw"] + row.added_mw) / max(lines.at[index, "s_nom_mw"], 1e-6)
        lines.at[index, "b_mw_per_rad"] *= ratio
        lines.at[index, "r_ohm"] /= ratio
        lines.at[index, "s_nom_mw"] += row.added_mw
        lines.at[index, "s_nom_max_mw"] += row.added_mw
    return lines, links
