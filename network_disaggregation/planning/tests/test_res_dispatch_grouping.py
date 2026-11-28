from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
gp = pytest.importorskip("gurobipy")
from gurobipy import GRB

from planning.model import CEPModel
from planning.res_dispatch import RESDispatchGroups
from planning.solve import extract_results
from planning.tests.test_solver_scaling import assert_original_feasible, complete_inputs


def grouped_inputs(two_weather_years=False):
    x = complete_inputs()
    x.res = x.res.iloc[[0, 1, 1, 1, 1]].reset_index(drop=True)
    x.res.loc[:, "res_id"] = ["pv|A|0", "pv|B|0", "pv|B|1", "onwind|B|0", "onwind|B|1"]
    x.res.loc[3:, "technology"] = "onwind"
    x.res.loc[:, "p_max_mw"] = [400., 160., 120., 40., 40.]
    x.res.loc[:, "existing_mw"] = [10., 0., 10., 0., 5.]
    x.res.loc[:, "capex_eur_per_mw"] = [10., 12., 8., 20., 22.]
    x.res_cf = np.vstack([
        x.res_cf, x.res_cf[1] * .7,
        [.2, .3, .7, .5, .8, .5, .2, .2],
        [.7, .4, .2, .1, .3, .7, .6, .5],
    ])
    x.targets = pd.concat([x.targets, pd.DataFrame({
        "model_country": ["XX"], "carrier": ["onwind"], "nt_mw": [50.],
        "lower_mw": [45.], "upper_mw": [55.],
    })], ignore_index=True)
    x.eu_totals = pd.concat([x.eu_totals, pd.DataFrame({"carrier": ["onwind"], "eu_total_mw": [50.]})], ignore_index=True)
    if two_weather_years:
        x.weather_years = [1989, 2015]
        x.year_weights = np.array([.7, .3])
        for name in ["load", "res_cf", "exo_avail", "exo_cost", "hydro_inflow", "dsr_avail"]:
            values = getattr(x, name)
            # Different annual profiles, no inter-year storage/startup link.
            setattr(x, name, np.concatenate([values, values[:, ::-1]], axis=1))
        x.h2_demand_block = np.concatenate([x.h2_demand_block, x.h2_demand_block], axis=0)
        x.h2_demand_week = np.concatenate([x.h2_demand_week, x.h2_demand_week], axis=0)
    x.validate()
    return x


def build(x, mode="native", dispatch="bus_technology"):
    return CEPModel(deepcopy(x), {"OutputFlag": 0, "Method": 1}, scaling=mode, res_dispatch=dispatch).build()


def test_group_mapping_is_positional_deterministic_and_immutable():
    frame = pd.DataFrame({"bus_id": ["B", "A", "B", "B"], "technology": ["pv", "pv", "onwind", "pv"]}, index=[8, 3, 8, 1])
    groups = RESDispatchGroups.from_frame(frame)
    assert groups.keys == (("B", "pv"), ("A", "pv"), ("B", "onwind"))
    assert groups.class_to_group == (0, 1, 2, 0)
    assert groups.members == ((0, 3), (1,), (2,))
    with pytest.raises(FrozenInstanceError):
        groups.keys = ()
    with pytest.raises(TypeError):
        groups.class_to_group[0] = 1


def test_proportional_reconstruction_preserves_total_and_every_class_limit():
    frame = pd.DataFrame({"bus_id": ["A", "A", "B"], "technology": ["pv", "pv", "pv"]})
    groups = RESDispatchGroups.from_frame(frame)
    cf = np.array([[0., .5, 1.], [0., 1., .2], [0., .2, .8]])
    capacity = np.array([20., 30., 50.])
    dispatch = np.array([[0., 20., 13.], [0., 5., 40.]])
    restored, diagnostic = groups.reconstruct(capacity, cf, dispatch, tolerance_mw=1e-8)
    assert np.all(restored >= 0.)
    assert np.all(restored <= cf * capacity[:, None] + 1e-12)
    np.testing.assert_allclose(restored[:2].sum(axis=0), dispatch[0])
    np.testing.assert_allclose(restored[2], dispatch[1])
    np.testing.assert_allclose(restored[:2, 1], [5., 15.])
    assert diagnostic["max_zero_availability_correction_mw"] == 0.


def test_reconstruction_reports_tiny_zero_availability_correction_and_rejects_material_error():
    groups = RESDispatchGroups.from_frame(pd.DataFrame({"bus_id": ["A"], "technology": ["pv"]}))
    restored, diagnostic = groups.reconstruct(np.array([20.]), np.array([[0., .5]]), np.array([[2e-7, 5.]]), tolerance_mw=1e-6)
    np.testing.assert_array_equal(restored, [[0., 5.]])
    assert diagnostic["max_zero_availability_correction_mw"] == 2e-7
    for dispatch in ([[.01, 5.]], [[0., 11.]], [[0., -.01]], [[0., float("nan")]]):
        with pytest.raises(ValueError):
            groups.reconstruct(np.array([20.]), np.array([[0., .5]]), np.array(dispatch), tolerance_mw=1e-6)
    # Positive availability preserves a small accepted native solver residual.
    restored, diagnostic = groups.reconstruct(np.array([20.]), np.array([[.5]]), np.array([[10. + 2e-7]]), tolerance_mw=1e-6)
    assert restored[0, 0] == 10. + 2e-7
    assert diagnostic["max_class_bound_violation_mw"] == pytest.approx(2e-7)


@pytest.mark.parametrize("mode", ["native", "gw_gwh"])
@pytest.mark.parametrize("two_weather_years", [False, True])
def test_grouped_lp_preserves_investments_optimum_and_original_constraint_feasibility(mode, two_weather_years):
    x = grouped_inputs(two_weather_years)
    original = build(x, "native", "classes")
    grouped = build(x, mode)
    try:
        expected_saving = (len(x.res) - 3) * original.S
        assert grouped.model.NumVars == original.model.NumVars - expected_saving
        assert grouped.model.NumConstrs == original.model.NumConstrs - expected_saving
        assert "p_res" not in grouped.vars and "p_res_group" in grouped.vars
        assert grouped.sizes["P_res"] == len(x.res)
        scale = 1000. if mode == "gw_gwh" else 1.
        np.testing.assert_allclose(grouped.vars["P_res"].LB * scale, x.res.existing_mw)
        np.testing.assert_allclose(grouped.vars["P_res"].UB * scale, x.res.p_max_mw)
        assert original.optimize() == grouped.optimize() == GRB.OPTIMAL
        assert grouped.objective_value == pytest.approx(original.objective_value, rel=2e-8, abs=.02)
        physical = np.concatenate([grouped.value(name) for name in original.vars])
        assert_original_feasible(original, physical)
        dispatch = grouped.series("p_res")
        group_dispatch = grouped.series("p_res_group")
        assert dispatch.shape == x.res_cf.shape
        for group, members in enumerate(grouped.res_dispatch_groups.members):
            np.testing.assert_allclose(dispatch[list(members)].sum(axis=0), group_dispatch[group], atol=2e-6)
        assert np.min(dispatch) >= -2e-6
        assert np.max(dispatch - x.res_cf * grouped.value("P_res")[:, None]) <= 2e-5
        result = extract_results(grouped, grouped.x, {})
        assert result.objective["objective_eur"] == pytest.approx(original.objective_value, rel=2e-8, abs=.02)
        assert result.res.res_id.tolist() == x.res.res_id.tolist()
        for carrier, expected in [("pv", 200.), ("onwind", 50.)]:
            assert result.res.loc[result.res.technology.eq(carrier), "optimal_mw"].sum() == pytest.approx(expected)
        assert len(result.summary) == len(x.weather_years)
    finally:
        original.model.dispose()
        grouped.model.dispose()


@pytest.mark.parametrize("mode", ["native", "gw_gwh"])
def test_empty_res_is_supported(mode):
    x = complete_inputs()
    x.res = x.res.iloc[:0].copy()
    x.res_cf = np.zeros((0, x.blocks_per_year))
    x.targets = x.targets.loc[~x.targets.carrier.eq("pv")].copy()
    x.eu_totals = x.eu_totals.iloc[:0].copy()
    original, grouped = build(x, "native", "classes"), build(x, mode)
    try:
        assert original.optimize() == grouped.optimize() == GRB.OPTIMAL
        assert grouped.objective_value == pytest.approx(original.objective_value, rel=2e-8)
        assert grouped.series("p_res").shape == (0, x.blocks_per_year)
        assert grouped.res_dispatch_groups.n_groups == 0
    finally:
        original.model.dispose()
        grouped.model.dispose()


def test_unknown_dispatch_formulation_fails_before_creating_a_model():
    with pytest.raises(ValueError, match="RES dispatch"):
        CEPModel(complete_inputs(), {"OutputFlag": 0}, res_dispatch="merge_everything")


def test_reconstruction_does_not_overflow_with_subnormal_availability():
    groups = RESDispatchGroups.from_frame(pd.DataFrame({"bus_id": ["A"], "technology": ["pv"]}))
    tiny = np.nextafter(0., 1.)
    restored, diagnostic = groups.reconstruct(np.array([1.]), np.array([[tiny]]), np.array([[1e-8]]), tolerance_mw=1e-6)
    assert np.isfinite(restored).all()
    assert restored[0, 0] == 1e-8
    assert diagnostic["max_group_sum_residual_mw"] == 0.
