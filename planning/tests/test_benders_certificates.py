"""Independent tiny-LP checks for Benders supporting planes and Farkas cuts."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
gp = pytest.importorskip("gurobipy")
from gurobipy import GRB

from planning.benders import AnnualTemplate, BendersFailure, _sum_interval
from planning.scaling import SolverScaling


def certificate_template(negative_cost=False):
    # One shared nonnegative capacity y, two recourse variables p >= 0 and
    # -1 <= q <= 1. Operating balance p+q >=2, capacity p<=y. The third row
    # is an equality so unrestricted dual signs are also exercised.
    # The fourth operational variable r is fixed by p+q-r=0, with finite box.
    matrix = sparse.csr_matrix([
        [-1., 1., 0., 0.],
        [0., 1., 1., 0.],
        [0., 1., 1., -1.],
    ])
    lower = np.array([0., 0., -1., -1.])
    upper = np.array([5., 5., 1., 6.])
    costs = np.array([0., -2. if negative_cost else 4., 1., 0.])
    return AnnualTemplate(
        x=None, matrix=matrix, rhs=np.array([0., 2., 0.]),
        senses=np.array(["<", ">", "="]), lower=lower, upper=upper, costs=costs,
        slices={"P_res": slice(0, 1), "p": slice(1, 4)}, row_slices={},
        column_scales={}, row_scales={}, scaling=SolverScaling("native"),
        res_dispatch_mode="classes", res_dispatch_groups=None,
        box_lower=lower.copy(), box_upper=upper.copy(), capacities=np.array([0]),
        col_nnz=np.bincount(matrix.indices, minlength=4),
    )


def tiny_recourse(template, point):
    model = gp.Model("certificate_test")
    model.Params.OutputFlag = 0
    model.Params.Method = 1
    model.Params.InfUnbdInfo = 1
    model.Params.DualReductions = 0
    model.Params.FeasibilityTol = 1e-9
    model.Params.OptimalityTol = 1e-9
    lower, upper = template.lower.copy(), template.upper.copy()
    lower[0] = upper[0] = point
    variables = model.addMVar(4, lb=lower, ub=upper, obj=template.costs)
    rows = model.addMConstr(template.matrix, variables, template.senses, template.rhs)
    model.optimize()
    try:
        if model.Status == GRB.INFEASIBLE:
            return {"status": model.Status, "farkas": np.asarray(rows.FarkasDual)}
        assert model.Status == GRB.OPTIMAL
        return {"status": model.Status, "objective": float(model.ObjVal), "dual": np.asarray(rows.Pi)}
    finally:
        model.dispose()


@pytest.mark.parametrize("negative_cost", [False, True])
def test_projected_arbitrary_duals_are_global_lower_supports(negative_cost):
    template = certificate_template(negative_cost)
    points = np.linspace(1., 5., 17)
    outcomes = [tiny_recourse(template, point) for point in points]
    rng = np.random.default_rng(8123)
    duals = [np.zeros(3), *(o["dual"] for o in outcomes)]
    # These vectors need not be feasible LP duals. Projection handles row
    # signs; the bounded Lagrangian handles arbitrary reduced-cost residuals.
    duals.extend(rng.normal(size=(60, 3)) * np.geomspace(1e-6, 1e6, 60)[:, None])
    duals.extend(outcomes[8]["dual"] + rng.normal(size=(20, 3)) * 1e-7)
    for dual in duals:
        cut = template.optimality_cut(dual)
        for point, outcome in zip(points, outcomes):
            assert cut.at(np.array([point])) <= outcome["objective"] + 1e-9
    # Native optimal row duals are tight after bound contributions are added.
    for point, outcome in zip(points, outcomes):
        cut = template.optimality_cut(outcome["dual"])
        assert cut.at(np.array([point])) == pytest.approx(outcome["objective"], abs=2e-10)


def test_objective_floor_covers_negative_operating_costs():
    template = certificate_template(negative_cost=True)
    # The box lower bound is -2*5 -1 = -11, not an assumed zero cost floor.
    assert template.objective_floor() <= -11.
    assert template.objective_floor() == pytest.approx(-11., abs=1e-10)
    for point in np.linspace(1., 5., 9):
        assert template.objective_floor() <= tiny_recourse(template, point)["objective"]


def test_farkas_cuts_exclude_infeasible_point_and_keep_every_feasible_capacity():
    template = certificate_template()
    feasible_points = np.linspace(1., 5., 17)
    for point in [0., .2, .7, .999]:
        outcome = tiny_recourse(template, point)
        assert outcome["status"] == GRB.INFEASIBLE
        cut = template.feasibility_cut(outcome["farkas"])
        assert cut.at(np.array([point])) > 1e-6
        for feasible in feasible_points:
            assert cut.at(np.array([feasible])) <= 1e-9
    rng = np.random.default_rng(1024)
    # Arbitrary, including wrong-sign, rays may produce weak cuts but must
    # never exclude a capacity with known feasible operational dispatch.
    for ray in rng.normal(size=(50, 3)) * np.geomspace(1e-4, 1e4, 50)[:, None]:
        cut = template.feasibility_cut(ray)
        for point in feasible_points:
            assert cut.at(np.array([point])) <= 1e-9


def test_nonfinite_duals_are_rejected_and_callers_vector_is_not_mutated():
    template = certificate_template()
    for method in [template.optimality_cut, template.feasibility_cut]:
        dual = np.array([3., -4., 1.])
        before = dual.copy()
        method(dual)
        np.testing.assert_array_equal(dual, before)
        for value in [np.nan, np.inf, -np.inf]:
            with pytest.raises(BendersFailure, match="Nonfinite|Invalid"):
                method(np.array([value, 1., 0.]))


def test_sum_interval_contains_exact_sum_under_cancellation():
    values = np.tile(np.array([1e16, 1., -1e16, 3., -2., 1e-7, -1e-7]), 200)
    exact = sum((Decimal.from_float(float(value)) for value in values), Decimal(0))
    lower, upper = _sum_interval(values)
    assert Decimal.from_float(lower) <= exact <= Decimal.from_float(upper)


def test_certificate_box_covers_negative_efficiency_counterexamples():
    from planning.benders_bounds import operational_box
    from planning.tests.test_solver_scaling import complete_inputs
    x = complete_inputs()
    x.hydro.loc[:, ["turbine_max_mw", "pump_max_mw", "storage_min_mwh", "storage_max_mwh", "eta_pump"]] = [0., 100., 0., 0., -.9]
    x.hydro_inflow[:] = 10.
    x.electrolyser_buses.loc[:, "efficiency"] = -1.
    lo, hi = operational_box(x, {"spill_hy": x.steps, "h2_import": x.h2_demand_week.size}, SolverScaling("native"))
    # With zero generation/pumping and constant SOC, spill=10 is feasible.
    assert np.all(hi[:x.steps] >= 10.)
    assert np.all(lo[:x.steps] <= 0.)
    # Negative H2 conversion permits importing demand plus lost production.
    counts = np.bincount(x.block_week - 1, minlength=x.h2_demand_week.shape[1])
    feasible_imports = x.h2_demand_week.ravel() + x.block_hours * 20. * counts
    assert np.all(hi[x.steps:] >= feasible_imports)


def test_certificate_box_rejects_invalid_step_duration():
    from planning.benders_bounds import operational_box
    from planning.tests.test_solver_scaling import complete_inputs
    x = complete_inputs()
    x.block_hours = 0
    with pytest.raises(ValueError, match="step duration"):
        operational_box(x, {"shed": x.load.size}, SolverScaling("native"))
