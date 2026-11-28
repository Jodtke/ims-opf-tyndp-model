from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

gp = pytest.importorskip("gurobipy")

from planning.horizon import HorizonInputs  # noqa: E402
from planning.model import CEPModel  # noqa: E402

BLOCKS = 8
HOURS = 21  # 8 blocks x 21 h = 168 h, one week per weather year


@pytest.mark.parametrize("authorised", [False, True])
def test_unlocated_target_requires_explicit_authorisation(authorised):
    x = toy_inputs()
    x.targets = pd.concat([x.targets, pd.DataFrame([dict(
        model_country="YY", carrier="pv", nt_mw=50., lower_mw=0., upper_mw=52.5,
        unlocated_target_authorized=authorised)])], ignore_index=True)
    x.eu_totals.loc[x.eu_totals.carrier.eq("pv"), "eu_total_mw"] += 50.
    model = CEPModel(x, {"OutputFlag": 0})
    try:
        if not authorised:
            with pytest.raises(ValueError, match="Unapproved unlocated"):
                model.build()
        else:
            model.build()
            assert model.eu_totals_used.iloc[0].eu_total_mw == 200.
            assert model.eu_totals_used.iloc[0].unlocated_nt_mw == 50.
            assert model.optimize() == 2
            assert model.value("P_res").sum() == pytest.approx(200., abs=1e-4)
    finally:
        model.model.dispose()


def toy_inputs(**overrides) -> HorizonInputs:
    """Two AC buses (A load, B good PV), one AC line, one gas plant at A, one weather year."""
    S = BLOCKS
    buses = pd.DataFrame(
        {"bus_id": ["A", "B"], "country": ["XX", "XX"], "sync_area": ["CESA", "CESA"], "is_dc": [False, False]}
    )
    lines = pd.DataFrame(
        {
            "line_id": ["ab"],
            "bus0": ["A"],
            "bus1": ["B"],
            "b_mw_per_rad": [1000.0],
            "s_nom_mw": [50.0],
            "s_nom_max_mw": [50.0],
            "r_ohm": [1.0],
            "v_kv": [380.0],
            "length_km": [100.0],
            "capex_eur_per_mw": [100.0],
        }
    )
    links = pd.DataFrame(
        columns=["link_id", "bus0", "bus1", "p_nom_mw", "p_nom_max_mw", "loss", "length_km", "capex_eur_per_mw"]
    )
    load = np.zeros((2, S))
    load[0] = 100.0
    sun = np.array([0.0, 0.2, 0.8, 1.0, 0.8, 0.2, 0.0, 0.0])
    res = pd.DataFrame(
        {
            "res_id": ["pv|A|0", "pv|B|0"],
            "bus_id": ["A", "B"],
            "technology": ["pv", "pv"],
            "model_country": ["XX", "XX"],
            "existing_mw": [0.0, 0.0],
            "p_max_mw": [400.0, 400.0],
            "capex_eur_per_mw": [10.0, 10.0],
        }
    )
    res_cf = np.vstack([0.5 * sun, sun])
    thermal = pd.DataFrame(
        {
            "gen_id": ["gas_A"],
            "bus_id": ["A"],
            "model_country": ["XX"],
            "carrier": ["ccgt"],
            "planned": [True],
            "capacity_mw": [0.0],
            "p_min_pu": [0.3],
            "availability": [1.0],
            "var_cost_eur_per_mwh": [80.0],
            "startup_eur_per_mw": [10.0],
            "inertia_mws_per_mw": [5.0],
            "sync_area": ["CESA"],
            "capex_eur_per_mw": [50.0],
        }
    )
    empty = np.zeros((0, S))
    inputs = dict(
        target_year=2030,
        weather_years=[2009],
        year_weights=np.array([1.0]),
        block_hours=HOURS,
        blocks_per_year=S,
        block_week=np.ones(S, dtype=int),
        buses=buses,
        lines=lines,
        links=links,
        load=load,
        res=res,
        res_cf=res_cf,
        exo=pd.DataFrame(columns=["exo_id", "bus_id", "kind", "sync_area", "inertia_mws_per_mw"]),
        exo_avail=empty,
        exo_cost=empty,
        thermal=thermal,
        hydro=pd.DataFrame(
            columns=[
                "hydro_id",
                "bus_id",
                "turbine_max_mw",
                "pump_max_mw",
                "storage_min_mwh",
                "storage_max_mwh",
                "eta_turbine",
                "eta_pump",
                "inertia_mws_per_mw",
                "sync_area",
            ]
        ),
        hydro_inflow=empty,
        bess=pd.DataFrame(
            {
                "bess_id": ["bess|A", "bess|B"],
                "bus_id": ["A", "B"],
                "model_country": ["XX", "XX"],
                "brownfield_mw": [0.0, 0.0],
                "max_hours": [4.0, 4.0],
                "eta_charge": [0.95, 0.95],
                "eta_discharge": [0.95, 0.95],
                "capex_eur_per_mw": [20.0, 20.0],
                "sync_area": ["CESA", "CESA"],
            }
        ),
        dsr=pd.DataFrame(columns=["dsr_id", "bus_id", "cost_eur_per_mwh"]),
        dsr_avail=empty,
        electrolyser_buses=pd.DataFrame({"country": ["XX", "XX"], "bus_id": ["A", "B"], "efficiency": [0.7, 0.7]}),
        electrolyser_power=pd.Series({"XX": 20.0}),
        h2_demand_week=np.zeros((1, 1)),
        h2_price_eur_per_mwh=60.0,
        targets=pd.DataFrame(
            {
                "model_country": ["XX", "XX", "XX"],
                "carrier": ["pv", "ccgt", "bess"],
                "nt_mw": [200.0, 120.0, 20.0],
                "lower_mw": [180.0, 0.0, 0.0],
                "upper_mw": [220.0, 150.0, 30.0],
            }
        ),
        eu_totals=pd.DataFrame({"carrier": ["pv"], "eu_total_mw": [200.0]}),
        areas=pd.DataFrame(
            {
                "area": ["CESA"],
                "inertia_required_mws": [0.0],
                "reserve_mw": [0.0],
                "si_existing_mws": [0.0],
                "si_cost_eur_per_mws": [1.0],
                "si_enabled": [True],
            }
        ),
        volume_factor=None,
        voll_eur_per_mwh=10000.0,
        loss_tangents=0,
        s_max_pu=1.0,
    )
    inputs.update(overrides)
    return HorizonInputs(**inputs)


def solve(inputs: HorizonInputs) -> CEPModel:
    model = CEPModel(inputs, {"OutputFlag": 0}).build()
    model.optimize()
    return model


def test_eu_total_and_band_are_met_and_weak_line_steers_siting():
    model = solve(toy_inputs())
    pv = model.value("P_res")
    assert pv.sum() == pytest.approx(200.0, abs=1e-4)
    # B has the better resource, but only 50 MW reach the load at A.
    assert pv[0] > 50.0
    flow = model.series("flow")
    assert np.all(np.abs(flow) <= 50.0 + 1e-6)
    balance_gap = model.series("shed").sum()
    assert balance_gap == pytest.approx(0.0, abs=1e-6)


def test_rocof_requirement_keeps_synchronous_units_online_or_buys_inertia():
    base = toy_inputs()
    areas = base.areas.assign(inertia_required_mws=500.0, si_cost_eur_per_mws=1.0e9)
    model = solve(toy_inputs(areas=areas))
    online = model.series("b_th")[0]
    assert np.all(5.0 * online + model.value("SI")[0] >= 500.0 - 1e-4)
    assert model.value("SI")[0] == pytest.approx(0.0, abs=1e-6)
    cheap = solve(toy_inputs(areas=areas.assign(si_cost_eur_per_mws=1.0e-3)))
    assert cheap.value("SI")[0] == pytest.approx(500.0, rel=1e-6)
    # The gas band (<= 150 MW) caps synchronous inertia at 750 MWs; the rest must be bought.
    short = solve(toy_inputs(areas=areas.assign(inertia_required_mws=1000.0)))
    assert short.value("SI")[0] == pytest.approx(250.0, rel=1e-6)


def test_reserve_requirement_creates_headroom():
    base = toy_inputs()
    model = solve(toy_inputs(areas=base.areas.assign(reserve_mw=30.0)))
    reserve = model.series("r_th").sum(axis=0) + model.series("r_bess").sum(axis=0)
    assert np.all(reserve >= 30.0 - 1e-6)


def test_weekly_h2_balance_uses_import_when_electrolysis_is_short():
    demand = np.array([[1.0e6]])
    model = solve(toy_inputs(h2_demand_week=demand))
    produced = (model.series("p_el") * 0.7 * HOURS).sum()
    assert produced + model.value("h2_import")[0] == pytest.approx(1.0e6, rel=1e-6)
    assert model.value("P_el").sum() == pytest.approx(20.0, abs=1e-6)


def test_losses_are_charged_on_both_line_ends():
    model = solve(toy_inputs(loss_tangents=3))
    loss = model.series("loss")
    flow = model.series("flow")
    coefficient = 1.0 / 380.0**2
    assert np.all(loss >= coefficient * flow**2 * 0.6 - 1e-6)


def test_storage_and_commitment_are_cyclic():
    model = solve(toy_inputs())
    soc = model.series("soc_bess")
    charge = model.series("charge_bess")
    discharge = model.series("discharge_bess")
    net = (charge * 0.95 - discharge / 0.95) * HOURS
    assert net.sum() == pytest.approx(0.0, abs=1e-4)
    assert soc.shape == (2, BLOCKS)


def test_h2_week_table_measures_the_intra_week_swing():
    """Electrolysis in three midday blocks, flat demand, import spread by demand."""
    from types import SimpleNamespace

    from planning.solve import _h2_week_table

    inputs = toy_inputs(h2_demand_week=np.array([[800.0]]), h2_demand_block=np.full((1, BLOCKS), 100.0))
    p_el = np.zeros((2, BLOCKS))
    p_el[0, 2:5] = 10.0  # 0.7 * 10 MW * 21 h = 147 MWh per block
    model = SimpleNamespace(series=lambda name: p_el, value=lambda name: np.array([359.0]))
    table = _h2_week_table(model, inputs)
    row = table.iloc[0]
    assert row["production_mwh"] + row["import_mwh"] == pytest.approx(row["demand_mwh"])
    # Cumulative surplus -55.1, -110.3, -18.4, 73.5, 165.4, 110.3, 55.1, 0 MWh.
    assert row["swing_up_mwh"] == pytest.approx(165.375)
    assert row["swing_down_mwh"] == pytest.approx(110.25)


def test_fixed_electrolyser_allocation_is_kept():
    buses = pd.DataFrame(
        {"country": ["XX", "XX"], "bus_id": ["A", "B"], "efficiency": [0.7, 0.7], "power_mw": [5.0, 15.0]}
    )
    model = solve(toy_inputs(electrolyser_buses=buses))
    assert model.value("P_el").tolist() == pytest.approx([5.0, 15.0])


def test_electrolyser_cap_per_bus_is_respected():
    buses = pd.DataFrame(
        {"country": ["XX", "XX"], "bus_id": ["A", "B"], "efficiency": [0.7, 0.7], "max_mw": [5.0, 20.0]}
    )
    model = solve(toy_inputs(electrolyser_buses=buses))
    built = model.value("P_el")
    assert built[0] <= 5.0 + 1e-6
    assert built.sum() == pytest.approx(20.0)
