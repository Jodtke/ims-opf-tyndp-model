"""Adaptive cost accuracy must never weaken primal or dual proof requirements."""
from copy import deepcopy
from types import SimpleNamespace
import time

import numpy as np
import pytest
from gurobipy import GRB
from scipy import sparse

from planning import benders as bd
from planning.benders_annual import solve_annual, validate_primal
from planning.model import CEPModel
from planning.tests.test_benders import configuration, weather_inputs


def template():
    return SimpleNamespace(
        costs=np.array([0., 1.]), lower=np.array([0., 0.]), upper=np.array([3., 100.]),
        capacities=np.array([0]), matrix=sparse.csr_matrix([[0., 1.], [-1., 1.]]),
        rhs=np.array([1., 0.]), senses=np.array([">", "<"]),
        scaling=SimpleNamespace(objective_scale=1.),
        optimality_cut=lambda dual: bd.Cut(float(dual[0]), np.array([0.])),
        feasibility_cut=lambda dual: bd.Cut(1., np.array([0.])))


def mocked_native(monkeypatch, *, status=GRB.TIME_LIMIT, values=(2., 1.),
                  dual=(1., 0.), bar_only=False, statuses=None, vectors=None):
    calls, disposed = [], []
    states = list(statuses or [status])
    candidate_vectors = list(vectors or [values] * len(states))
    class Native:
        def __init__(self, template, point, options):
            self.model = SimpleNamespace(
                Params=SimpleNamespace(Method=2, Crossover=0, LPWarmStart=0, FeasibilityTol=1e-6),
                Status=GRB.LOADED, ObjVal=1., ObjBound=1., BoundVio=0., ConstrVio=0.,
                reset=lambda: None)
            self.rows = SimpleNamespace()
            self.flat = SimpleNamespace()
            def set_param(key, value):
                calls.append((key, value))
                setattr(self.model.Params, key, value)
            self.model.setParam = set_param
            def optimize():
                index = len([item for item in calls if item[0] == "optimize"])
                calls.append(("optimize", self.model.Params.Method))
                self.model.Status = states[index]
                vector = candidate_vectors[index]
                if vector is not None:
                    setattr(self.flat, "BarX" if bar_only else "X", np.array(vector))
                if dual is not None:
                    setattr(self.rows, "BarPi" if bar_only else "Pi", np.array(dual))
            self.model.optimize = optimize
        def dispose(self):
            disposed.append(True)
    monkeypatch.setattr(bd, "AnnualModel", Native)
    return calls, disposed


def settings(**kwargs):
    result = {"annual_time_limit_s": 30., "primal_tolerance": 1e-6,
              "absolute_gap_eur": .01, "adaptive_annual": {"enabled": True,
              "max_attempts": 3, "validation_reserve_s": .01}}
    result.update(kwargs)
    return result


def solve(t, config=None, **kwargs):
    return solve_annual(t, np.array([2.]), {"Method": 2, "Crossover": 0, "OutputFlag": 0,
                                          "BarConvTol": 1e-6},
                        time.monotonic() + 60., config or settings(), **kwargs)


def test_time_limit_can_provide_separate_primal_and_dual_certificates(monkeypatch):
    calls, disposed = mocked_native(monkeypatch)
    result = solve(template())
    assert result["status"] == GRB.TIME_LIMIT
    assert result["feasible"] and result["validated_primal"] and result["certified_dual"]
    assert result["cut_kind"] == "optimality" and result["value"] >= 1.
    assert result["certificate_gap_eur"] < .01
    assert not result["retryable"] and result["annual_complete"]
    assert not any(key in ("Crossover", "Method") and value != 0 for key, value in calls)
    assert disposed == [True]


def test_infeasible_primal_still_keeps_a_valid_cost_cut(monkeypatch):
    mocked_native(monkeypatch, values=(2., .9))
    result = solve(template())
    assert not result["feasible"] and not result["validated_primal"]
    assert result["certified_dual"] and result["cut_kind"] == "optimality"
    assert result["value"] is None and result["result"] is None and result["retryable"]
    assert result["attempts"][0]["quality"]["ConstrVio"] == pytest.approx(.1)


def test_no_primal_or_dual_returns_retryable_instead_of_inventing_a_cut(monkeypatch):
    mocked_native(monkeypatch, values=None, dual=None)
    result = solve(template())
    assert result["retryable"] and not result["annual_complete"]
    assert result["cut"] is None and result["value"] is None


def test_barrier_iterate_attributes_are_checked_without_optimal_status(monkeypatch):
    mocked_native(monkeypatch, bar_only=True, status=GRB.INTERRUPTED)
    result = solve(template())
    assert result["validated_primal"] and result["certified_dual"]
    assert result["attempts"][0]["primal_source"] == "BarX"
    assert result["attempts"][0]["dual_source"] == "BarPi"


def test_wrong_fixed_capacity_cannot_enlarge_primal_availability():
    t = template()
    t.rhs = np.array([2.5, 0.])
    vector, quality = validate_primal(t, np.array([2.]), np.array([2.5, 2.5]), 1e-6)
    assert vector is None
    assert quality["BoundVio"] == .5 and quality["ConstrVio"] == .5


@pytest.mark.parametrize("values", [np.array([2., np.nan]), np.array([2.]), np.array([2., np.inf])])
def test_nonfinite_or_wrong_shape_vector_is_never_feasible(values):
    assert validate_primal(template(), np.array([2.]), values, 1e-6) == (None, None)


def test_bad_lower_certificate_is_not_accepted_even_with_loose_target(monkeypatch):
    mocked_native(monkeypatch, dual=(2., 0.))
    with pytest.raises(bd.BendersFailure, match="exceeds.*verified"):
        solve(template(), settings(_annual_cost_gap_target_eur=1e9))


def test_poor_optimal_iterate_retries_barrier_with_stricter_tolerance(monkeypatch):
    calls, _ = mocked_native(monkeypatch, statuses=[GRB.OPTIMAL, GRB.OPTIMAL],
                             vectors=[(2., .9), (2., 1.)])
    result = solve(template())
    assert result["validated_primal"] and result["solver_calls"] == 2
    tolerances = [value for key, value in calls if key == "BarConvTol"]
    assert tolerances[1] < tolerances[0]
    assert [value for key, value in calls if key == "optimize"] == [2, 2]


def test_small_physical_residual_cannot_create_upper_bound_below_dual(monkeypatch):
    calls, _ = mocked_native(monkeypatch, statuses=[GRB.OPTIMAL, GRB.OPTIMAL],
                             vectors=[(2., 1. - 5e-8), (2., 1.)])
    t = template()
    t.scaling.objective_scale = 1e6
    result = solve(t)
    assert result["validated_primal"] and result["solver_calls"] == 2
    assert result["attempts"][0]["primal_certificate_conflict_eur"] > .01
    assert result["value"] >= result["cut"].at(np.array([2.]))
    assert [value for key, value in calls if key == "optimize"] == [2, 2]


def test_cost_conflict_at_time_limit_keeps_dual_and_requests_primal_retry(monkeypatch):
    mocked_native(monkeypatch, values=(2., 1. - 5e-8))
    t = template()
    t.scaling.objective_scale = 1e6
    result = solve(t)
    assert result["certified_dual"] and result["retryable"]
    assert not result["validated_primal"] and result["value"] is None


def test_expired_quota_builds_no_native_model(monkeypatch):
    monkeypatch.setattr(bd, "allocate_annual_budget", lambda *a, **k:
                        (_ for _ in ()).throw(bd.AnnualBudgetExceeded("exhausted")))
    monkeypatch.setattr(bd, "AnnualModel", lambda *a, **k: pytest.fail("Built expired model"))
    result = solve(template())
    assert result["retryable"] and result["solver_calls"] == 0


def test_native_barrier_vector_and_extracted_tables_match_reference():
    x = weather_inputs(2)
    x.hydro.loc[:, "storage_max_mwh"] = 1000.
    config = configuration()
    config["solver"].update(Method=2, Crossover=0, LPWarmStart=0, OutputFlag=0)
    master = CEPModel(deepcopy(x), {"OutputFlag": 0, "Method": 1}).build()
    annual = None
    reference = None
    try:
        master.model.optimize()
        assert master.model.Status == GRB.OPTIMAL
        point = np.concatenate([np.asarray(master.vars[name].X) for name in bd.CAPACITY_FAMILIES])
        annual = bd.AnnualTemplate.compile(bd.annual_inputs(x, 0), scaling="native")
        reference = bd.AnnualModel(annual, point, {"OutputFlag": 0, "Method": 1})
        reference.model.optimize()
        expected = reference.model.ObjVal
        options = settings(_annual_cost_gap_target_eur=.01)
        result = solve_annual(annual, point, config["solver"], time.monotonic() + 30., options,
                              extract=True, settings=config)
        assert result["validated_primal"] and result["certified_dual"]
        assert result["quality"]["ConstrVio"] <= 1e-6
        assert result["cut"].at(point) <= expected + .01
        assert result["value"] == pytest.approx(expected, rel=1e-6, abs=.01)
        assert result["result"].objective["objective_eur"] == result["value"]
        assert result["result"].objective["validated_primal"]
        assert result["method"] == 2 and result["barrier_no_crossover"]
    finally:
        master.model.dispose()
        if reference is not None:
            reference.dispose()


def test_poor_storage_bound_uses_numeric_retry_without_weakening_physical_tolerance():
    # A fixed feasible expansion point from the four-year pilot triggered
    # negative spill in the badly scaled 77.5-TWh synthetic reservoir. Merely
    # tightening BarConvTol kept BoundVio above 1e-6 at this point.
    x = weather_inputs(4)
    x.block_hours = 3.
    x.lines["s_nom_max_mw"] = x.lines.s_nom_mw
    point = np.array([.06869664127423825, .12130335872576176, .01, .010000000000000002,
                      .04, .06679247442160355, 0., .03, .05, .015, .002, 0., .02])
    annual = bd.AnnualTemplate.compile(bd.annual_inputs(x, 2), scaling="gw_gwh",
                                       res_dispatch="bus_technology")
    options = {"OutputFlag": 0, "Method": 2, "Crossover": 0, "LPWarmStart": 0,
               "Threads": 1, "FeasibilityTol": 1e-8, "OptimalityTol": 1e-8,
               "BarConvTol": 1e-9}
    result = solve_annual(annual, point, options, time.monotonic() + 30., settings(), extract=True)
    assert result["validated_primal"] and result["certified_dual"]
    assert result["quality"]["BoundVio"] <= 1e-6
    assert result["quality"]["ConstrVio"] <= 1e-6
    assert result["attempts"][0]["quality"]["BoundVio"] > 1e-6
    assert result["attempts"][1]["numeric_focus"] >= 2
    assert result["attempts"][1]["scale_flag"] == 2
    assert result["method"] == 2 and result["barrier_no_crossover"]
    assert result["value"] * 1e6 >= result["cut"].at(point) * 1e6 - .01
