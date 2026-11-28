from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
gp = pytest.importorskip("gurobipy")
from gurobipy import GRB
from scipy import sparse

from planning.model import CEPModel
from planning.scaling import SolverScaling
from planning.solve import extract_results
from planning.tests.test_planning_model import BLOCKS, HOURS, toy_inputs


# Every physical family is represented, including features disabled in the
# current production run. These units must remain correct in future sensitivities.
def complete_inputs():
    x = toy_inputs()
    x.lines.loc[0, "b_mw_per_rad"] = 1_754_521.8263236599
    x.lines.loc[0, "s_nom_max_mw"] = 70.0
    x.links = pd.DataFrame({
        "link_id": ["dc_ab"], "bus0": ["A"], "bus1": ["B"],
        "p_nom_mw": [7.0], "p_nom_max_mw": [15.0], "loss": [0.03],
        "length_km": [150.0], "capex_eur_per_mw": [100.0],
    })
    x.exo = pd.DataFrame({
        "exo_id": ["rooftop_A"], "bus_id": ["A"], "kind": ["pv_rooftop"],
        "sync_area": ["CESA"], "inertia_mws_per_mw": [0.0],
    })
    x.exo_avail = np.array([[0., 2., 5., 7., 5., 2., 0., 0.]])
    x.exo_cost = np.full((1, BLOCKS), 1.0)
    x.hydro = pd.DataFrame({
        "hydro_id": ["reservoir_A"], "bus_id": ["A"],
        "turbine_max_mw": [5.0], "pump_max_mw": [2.0],
        "storage_min_mwh": [100.0], "storage_max_mwh": [77_531_783.0],
        "eta_turbine": [0.9], "eta_pump": [0.85],
        "inertia_mws_per_mw": [3.0], "sync_area": ["CESA"],
    })
    x.hydro_inflow = np.array([[5., 4., 3., 2., 1., 0., 1., 4.]])
    x.dsr = pd.DataFrame({"dsr_id": ["dsr_A"], "bus_id": ["A"], "cost_eur_per_mwh": [1000.]})
    x.dsr_avail = np.full((1, BLOCKS), 3.0)
    x.areas.loc[0, ["reserve_mw", "inertia_required_mws", "si_existing_mws"]] = [5., 100., 2.]
    x.areas.loc[0, "si_cost_eur_per_mws"] = 100.
    x.volume_factor = 1.2
    x.loss_tangents = 2
    # Include all 52 H2 weeks because result summary/export uses that contract.
    x.block_week = np.array([1, 1, 1, 2, 2, 52, 52, 52])
    x.h2_demand_block = np.full((1, BLOCKS), 50.0)
    x.h2_demand_week = np.zeros((1, 52))
    for step, week in enumerate(x.block_week):
        x.h2_demand_week[0, week - 1] += x.h2_demand_block[0, step]
    x.validate()
    return x


def build(x, scaling):
    # Simplex gives stable small-LP tests; production remains Barrier.
    return CEPModel(deepcopy(x), {"OutputFlag": 0, "Method": 1}, scaling=scaling).build()


def physical_column_factors(model):
    # Independently derive from the documented units, not SolverScaling methods.
    return np.concatenate([
        np.full(var.size, 0.001 if name == "theta" else 1000.)
        for name, var in model.vars.items()
    ])


def assert_original_feasible(original, physical_values, tolerance=2e-5):
    m = original.model
    residual = m.getA() @ physical_values - np.asarray(m.RHS)
    senses = np.asarray(m.Sense)
    violations = np.where(senses == "=", np.abs(residual), np.where(senses == "<", residual, -residual))
    assert np.max(violations, initial=0.) <= tolerance
    lower, upper = np.asarray(m.LB), np.asarray(m.UB)
    assert np.max(lower - physical_values, initial=0.) <= tolerance
    assert np.max(physical_values - upper, initial=0.) <= tolerance


def test_complete_sparse_lp_is_exact_diagonal_unit_transformation():
    x = complete_inputs()
    before = deepcopy(x)
    native, scaled = build(x, "native"), build(x, "gw_gwh")
    try:
        families = {"hydro_storage", "hvdc_fwd_limit", "loss_tangent_2_neg", "reserve_requirement",
                    "rocof_inertia", "h2_weekly_balance", "transmission_volume", "balance", "eu_total"}
        assert families <= set(native.cons)
        assert native.model.NumVars == scaled.model.NumVars
        assert native.model.NumConstrs == scaled.model.NumConstrs
        assert list(native.model.Sense) == list(scaled.model.Sense)
        col = physical_column_factors(native)
        original_a = native.model.getA()
        expected_a = (original_a @ sparse.diags(col)) * 0.001
        diff = scaled.model.getA() - expected_a
        assert np.max(np.abs(diff.data), initial=0.) < 1e-12
        np.testing.assert_allclose(scaled.model.RHS, np.asarray(native.model.RHS) * .001, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(scaled.model.Obj, np.asarray(native.model.Obj) * col / 1e6, rtol=1e-14, atol=1e-14)
        for attribute in ("LB", "UB"):
            original = np.asarray(getattr(native.model, attribute))
            converted = np.asarray(getattr(scaled.model, attribute))
            finite = np.abs(original) < GRB.INFINITY
            np.testing.assert_allclose(converted[finite], original[finite] / col[finite], rtol=1e-14, atol=1e-14)
            np.testing.assert_array_equal(converted[~finite], original[~finite])
        assert scaled.vars["soc_hy"].UB[0] == pytest.approx(77_531.783)
        for field in ("res", "lines", "hydro", "targets", "areas"):
            pd.testing.assert_frame_equal(getattr(x, field), getattr(before, field))
        np.testing.assert_array_equal(x.res_cf, before.res_cf)
    finally:
        native.model.dispose()
        scaled.model.dispose()


def test_solutions_and_exports_retain_physical_units_and_objective():
    x = complete_inputs()
    native, scaled = build(x, "native"), build(x, "gw_gwh")
    try:
        assert native.optimize() == scaled.optimize() == GRB.OPTIMAL
        assert scaled.objective_value == pytest.approx(native.objective_value, rel=2e-8, abs=.02)
        assert scaled.objective_value == pytest.approx(scaled.model.ObjVal * 1e6)
        physical = np.concatenate([scaled.value(name) for name in scaled.vars])
        assert_original_feasible(native, physical)
        for name, var in scaled.vars.items():
            np.testing.assert_allclose(scaled.value(name), var.X * (.001 if name == "theta" else 1000.))
        np.testing.assert_allclose(
            scaled.series("flow")[0],
            x.lines.loc[0, "b_mw_per_rad"] * (scaled.series("theta")[0] - scaled.series("theta")[1]),
            atol=2e-5,
        )
        result = extract_results(scaled, x, {})
        assert result.objective["objective_eur"] == pytest.approx(native.objective_value, rel=2e-8, abs=.02)
        assert result.res.optimal_mw.sum() == pytest.approx(200.)
        assert result.electrolysers.power_mw.sum() == pytest.approx(20.)
        np.testing.assert_allclose(result.bess.energy_mwh, result.bess.optimal_mw * x.bess.max_hours)
        np.testing.assert_allclose(result.synthetic_inertia.si_optimal_mws, scaled.value("SI"))
        assert result.summary.load_twh.iloc[0] == pytest.approx(x.load.sum() * HOURS / 1e6)
        assert result.h2_weeks.demand_mwh.sum() == pytest.approx(x.h2_demand_week.sum())
        assert result.h2_weeks.production_mwh.sum() + result.h2_weeks.import_mwh.sum() == pytest.approx(400.)
    finally:
        native.model.dispose()
        scaled.model.dispose()


@pytest.mark.parametrize("mode", ["native", "gw_gwh"])
def test_country_without_target_freezes_existing_physical_capacity(mode):
    x = complete_inputs()
    x.res.loc[0, ["model_country", "existing_mw"]] = ["YY", 17.0]
    x.thermal.loc[0, ["model_country", "capacity_mw"]] = ["YY", 50.0]
    x.bess.loc[0, ["model_country", "brownfield_mw"]] = ["YY", 3.0]
    model = build(x, mode)
    try:
        factor = 1000. if mode == "gw_gwh" else 1.
        for family, expected in (("P_res", 17.), ("P_gas", 50.), ("P_bess", 3.)):
            assert model.vars[family].UB[0] == pytest.approx(expected / factor)
            assert model.vars[family].LB[0] == pytest.approx(expected / factor)
            assert model.lower[family][0] == expected
    finally:
        model.model.dispose()


def price_inputs():
    x = toy_inputs()
    x.res.loc[:, "p_max_mw"] = 0.
    x.targets.loc[x.targets.carrier.eq("pv"), ["nt_mw", "lower_mw", "upper_mw"]] = 0.
    x.eu_totals.loc[:, "eu_total_mw"] = 0.
    x.targets.loc[x.targets.carrier.eq("bess"), ["nt_mw", "lower_mw", "upper_mw"]] = 0.
    x.thermal.loc[:, "capacity_mw"] = 120.
    x.electrolyser_power[:] = 0.
    x.load[0] = 80.
    x.block_week[-1] = 52
    x.h2_demand_week = np.zeros((1, 52))
    return x


@pytest.mark.parametrize("mode", ["native", "gw_gwh"])
def test_balance_dual_and_exported_price_match_physical_cost_derivative(mode):
    x = price_inputs()
    base, perturbed = build(x, mode), None
    try:
        assert base.optimize() == GRB.OPTIMAL
        delta = .01  # MW in one block, not a change in the selected solver unit.
        x.load[0, 0] += delta
        perturbed = build(x, mode)
        assert perturbed.optimize() == GRB.OPTIMAL
        derivative = (perturbed.objective_value - base.objective_value) / delta
        expected = 80. * HOURS  # EUR per MW of this unweighted 21-hour block.
        assert derivative == pytest.approx(expected, rel=1e-7)
        assert base.dual("balance")[0] == pytest.approx(derivative, rel=1e-7)
        prices = extract_results(base, base.x, {}).bus_prices
        np.testing.assert_allclose(prices.mean_price_eur_per_mwh, [80., 80.], atol=1e-7)
        np.testing.assert_allclose(prices.max_price_eur_per_mwh, [80., 80.], atol=1e-7)
    finally:
        base.model.dispose()
        if perturbed is not None:
            perturbed.model.dispose()


def test_infinite_bounds_remain_infinite_and_unit_specification_is_closed():
    scaling = SolverScaling("gw_gwh")
    bounds = np.array([-np.inf, -GRB.INFINITY, -1e20, -17., 0., 17., 1e20, GRB.INFINITY, np.inf])
    original = bounds.copy()
    np.testing.assert_array_equal(
        scaling.bounds_to_solver("flow", bounds, GRB.INFINITY),
        [-np.inf, -GRB.INFINITY, -1e20, -.017, 0., .017, 1e20, GRB.INFINITY, np.inf],
    )
    np.testing.assert_array_equal(bounds, original)
    with pytest.raises(ValueError, match="infinity"):
        scaling.bounds_to_solver("theta", np.array([1e19]), GRB.INFINITY)
    with pytest.raises(ValueError, match="scaling"):
        SolverScaling("GW-ish")
    with pytest.raises(ValueError, match="variable"):
        scaling.column_factor("future_unknown_variable")
    with pytest.raises(ValueError, match="constraint"):
        scaling.row_factor("future_unknown_constraint")

