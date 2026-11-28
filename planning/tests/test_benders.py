from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
gp = pytest.importorskip("gurobipy")
from gurobipy import GRB
import planning.benders as bd
from planning.model import CEPModel
from planning.solve import extract_results, solve_horizon
from planning.tests.test_res_dispatch_grouping import grouped_inputs


def weather_inputs(n_weather=2, weeks=53):
    x = grouped_inputs(False)
    base = {k: getattr(x, k).copy() for k in ["load", "res_cf", "exo_avail", "exo_cost", "hydro_inflow", "dsr_avail"]}
    x.weather_years = [1989, 1987, 2015, 1998][:n_weather]
    x.year_weights = np.array([.7, .3] if n_weather == 2 else [.7, .1, .1, .1])
    factors = [.85, 1., 1.10, .95]
    for key, values in base.items():
        setattr(x, key, np.concatenate([np.roll(values, i, axis=1) * (factors[i] if key == "load" else 1.) for i in range(n_weather)], axis=1))
    x.block_week = np.ones(x.blocks_per_year, int) if weeks == 1 else np.array([1, 1, 2, 2, weeks - 1, weeks, weeks, weeks])
    x.h2_demand_block = np.stack([np.full(x.blocks_per_year, 50. * (1 + .1*i)) for i in range(n_weather)])
    x.h2_demand_week = np.zeros((n_weather, weeks))
    for i in range(n_weather):
        for step, week in enumerate(x.block_week):
            x.h2_demand_week[i, week - 1] += x.h2_demand_block[i, step]
    x.validate()
    return x


def configuration(mode="gw_gwh", dispatch="bus_technology"):
    return {
        "solver": {"OutputFlag": 0, "Method": 1, "Threads": 1, "TimeLimit": 30, "FeasibilityTol": 1e-8, "OptimalityTol": 1e-8},
        "numerics": {"unit_system": mode}, "formulation": {"res_dispatch": dispatch},
        "network": {"impedance_iterations": {"min": 2, "max": 2, "tolerance": 0.}},
        "benders": {"enabled": True, "time_limit_s": 60., "max_iterations": 200,
                    "relative_gap": 1e-7, "absolute_gap_eur": 1e-4,
                    "primal_tolerance": 1e-6, "require_unchanged_eu_totals": True},
    }


def original_result(x):
    model = CEPModel(deepcopy(x), configuration()["solver"], scaling="native", res_dispatch="classes").build()
    try:
        assert model.optimize() == GRB.OPTIMAL
        return extract_results(model, model.x, {})
    finally:
        model.model.dispose()


@pytest.mark.parametrize("n_weather", [2, 4])
@pytest.mark.parametrize("mode", ["native", "gw_gwh"])
@pytest.mark.parametrize("dispatch", ["classes", "bus_technology"])
def test_matches_monolithic_optimum_and_preserves_weather(n_weather, mode, dispatch):
    x = weather_inputs(n_weather)
    before = deepcopy(x)
    original = original_result(x)
    result = bd.solve_benders(x, configuration(mode, dispatch))
    objective, audit = result.objective, result.objective["benders"]
    assert objective["status"] == GRB.OPTIMAL and audit["converged"]
    assert objective["objective_eur"] == pytest.approx(original.objective["objective_eur"], rel=2e-7, abs=.03)
    assert audit["lower_bound_eur"] <= original.objective["objective_eur"] + .03
    assert audit["upper_bound_eur"] >= original.objective["objective_eur"] - .03
    assert audit["absolute_gap_eur"] <= 1e-4 or audit["relative_gap"] <= 1e-7
    assert audit["resident_native_annual_models_max"] == 1
    assert len(audit["annual_variables"]) == n_weather
    assert audit["optimality_cuts"] >= n_weather
    assert result.summary.weather_year.tolist() == x.weather_years
    np.testing.assert_allclose(result.summary.weight, x.year_weights)
    np.testing.assert_allclose(result.summary.load_twh, x.load.sum(axis=0).reshape(n_weather, x.blocks_per_year).sum(axis=1) * x.block_hours / 1e6)
    assert result.res.res_id.tolist() == x.res.res_id.tolist()
    assert np.all(result.res.optimal_mw >= x.res.existing_mw - 1e-4)
    assert np.all(result.res.optimal_mw <= x.res.p_max_mw + 1e-4)
    for carrier, total in [("pv", 200.), ("onwind", 50.)]:
        assert result.res.loc[result.res.technology.eq(carrier), "optimal_mw"].sum() == pytest.approx(total, abs=1e-4)
    assert len(result.h2_weeks) == 53 * n_weather
    assert (result.h2_weeks.production_mwh + result.h2_weeks.import_mwh).sum() == pytest.approx(x.h2_demand_week.sum(), abs=1e-3)
    pd.testing.assert_frame_equal(x.lines, before.lines)
    pd.testing.assert_frame_equal(x.res, before.res)
    np.testing.assert_array_equal(x.res_cf, before.res_cf)


@pytest.mark.parametrize("weeks", [1, 53, 54])
def test_complete_hydrogen_calendar(weeks):
    x = weather_inputs(2, weeks)
    result = bd.solve_benders(x, configuration())
    assert len(result.h2_weeks) == 2 * weeks
    assert result.h2_weeks.groupby("weather_year", sort=False).week.max().tolist() == [weeks, weeks]
    np.testing.assert_allclose(result.h2_weeks.groupby("weather_year", sort=False).demand_mwh.sum(), x.h2_demand_week.sum(axis=1))
    assert (result.h2_weeks.production_mwh + result.h2_weeks.import_mwh).sum() == pytest.approx(x.h2_demand_week.sum(), abs=1e-3)


def test_inside_existing_impedance_iteration():
    x, settings = weather_inputs(2), configuration()
    baseline_settings = deepcopy(settings)
    baseline_settings["benders"]["enabled"] = False
    baseline_settings["numerics"]["unit_system"] = "native"
    baseline_settings["formulation"]["res_dispatch"] = "classes"
    baseline = solve_horizon(deepcopy(x), baseline_settings)
    result = solve_horizon(deepcopy(x), settings)
    assert len(result.iterations) == len(baseline.iterations) == 2
    assert {r["impedance_iteration"] for r in result.benders_iterations} == {1, 2}
    np.testing.assert_allclose([r["objective"] for r in result.iterations], [r["objective"] for r in baseline.iterations], rtol=2e-7, atol=.05)
    np.testing.assert_allclose(result.lines.s_opt_mw, baseline.lines.s_opt_mw, rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(result.lines.b_mw_per_rad, baseline.lines.b_mw_per_rad, rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(result.lines.r_ohm, baseline.lines.r_ohm, rtol=1e-6, atol=1e-6)


def test_iteration_limit_returns_no_partial_result():
    settings = configuration()
    settings["benders"]["max_iterations"] = 1
    with pytest.raises(bd.BendersFailure, match="max_iterations"):
        bd.solve_benders(weather_inputs(2), settings)


def test_time_budget_expiry_returns_no_partial_result(monkeypatch):
    settings = configuration()
    settings["benders"]["time_limit_s"] = 1.
    ticks = iter([10., 12.])
    monkeypatch.setattr(bd.time, "monotonic", lambda: next(ticks))
    with pytest.raises(bd.BendersFailure, match="time budget"):
        bd.solve_benders(weather_inputs(2), settings)
