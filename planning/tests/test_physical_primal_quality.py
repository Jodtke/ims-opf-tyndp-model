"""Physical dispatch admission is invariant to solver units and keeps angle limits."""
from types import SimpleNamespace
import json

import numpy as np
import pytest
from scipy import sparse
from gurobipy import GRB

from planning.benders_annual import validate_primal
from planning.primal_quality import physical_tolerances, quality_accepted, validation_diagnostics
from planning.scaling import SolverScaling
from planning.tests.test_benders_adaptive_annual import mocked_native, settings, solve, template


def physical_template(mode):
    scaling = SolverScaling(mode)
    factor = scaling.column_factor("p_res")
    return SimpleNamespace(
        scaling=scaling, costs=np.array([0., 1., 1., 0.]), capacities=np.array([0]),
        lower=np.array([0., 0., 0., -100.]), upper=np.array([100., 100., 100., 0.]),
        matrix=sparse.csr_matrix([[0., 1., 0., 0.], [0., 0., 1., 0.]]),
        rhs=np.array([10., 20.]) / factor, senses=np.array(["=", "="]),
        slices={"P_res": slice(0, 1), "p_res": slice(1, 2), "soc_bess": slice(2, 3), "theta": slice(3, 4)},
        row_slices={"balance": slice(0, 1), "bess_energy": slice(1, 2)})


PHYSICAL = {"physical_primal_tolerance": {"power_mw": 1., "energy_mwh": 1.}}
WITH_VOLUME = {"physical_primal_tolerance": {
    "power_mw": 1., "energy_mwh": 1., "transmission_volume_mw_km": 1.}}


def transmission_template(mode, volume_error_mw_km):
    """Add a 100-km line-volume row to an otherwise exactly feasible vector.

    In GW/GWh units the row still multiplies line GW by km, so the resulting
    GW km residual must be converted back to MW km before policy admission.
    The line capacity is a fixed investment, as in the annual certificate.
    """
    t = physical_template(mode)
    factor = t.scaling.column_factor("S_line")
    t.costs = np.r_[t.costs, 0.]
    t.lower = np.r_[t.lower, 0.]
    t.upper = np.r_[t.upper, 100.]
    t.capacities = np.array([0, 4])
    t.slices["S_line"] = slice(4, 5)
    t.matrix = sparse.vstack([
        sparse.hstack([t.matrix, sparse.csr_matrix((2, 1))]),
        sparse.csr_matrix([[0., 0., 0., 0., 100.]])], format="csr")
    t.rhs = np.r_[t.rhs, 0.]
    t.senses = np.append(t.senses, "<")
    t.row_slices["transmission_volume"] = slice(2, 3)
    values = np.array([2. / factor, 10. / factor, 20. / factor,
                       0., volume_error_mw_km / (100. * factor)])
    return t, values[t.capacities].copy(), values


@pytest.mark.parametrize("mode", ["native", "gw_gwh"])
@pytest.mark.parametrize("violation,accepted", [
    (.5, True), (.511323829, True), (1., True), (1.0001, False)])
def test_explicit_transmission_volume_limit_uses_mw_km(mode, violation, accepted):
    t, point, original = transmission_template(mode, violation)
    before = original.copy()
    vector, quality = validate_primal(t, point, original, 1e-6, config=WITH_VOLUME)
    assert (vector is not None) == accepted
    assert quality["TransmissionVolumeToleranceMWKm"] == 1.
    assert quality["ConstrVioRatio"] == pytest.approx(violation)
    assert quality_accepted(quality, 1e-6, WITH_VOLUME["physical_primal_tolerance"]) == accepted
    diagnostic = validation_diagnostics(t, quality)["constr"]
    assert diagnostic["family"] == "transmission_volume"
    assert diagnostic["unit"] == "MW km"
    assert diagnostic["violation"] == pytest.approx(violation)
    np.testing.assert_array_equal(original, before)


@pytest.mark.parametrize("mode", ["native", "gw_gwh"])
def test_observed_volume_residual_passes_new_policy_but_fails_legacy_fallback(mode):
    t, point, values = transmission_template(mode, .511323829)
    old_vector, old_quality = validate_primal(t, point, values, 1e-6, config=PHYSICAL)
    new_vector, new_quality = validate_primal(t, point, values, 1e-6, config=WITH_VOLUME)
    assert old_vector is None
    assert new_vector is not None
    assert old_quality["ConstrVioRatio"] > 1.
    assert new_quality["ConstrVioRatio"] == pytest.approx(.511323829)
    assert "TransmissionVolumeToleranceMWKm" not in old_quality
    assert old_quality["ConstrVio"] == new_quality["ConstrVio"]


@pytest.mark.parametrize("mode", ["native", "gw_gwh"])
@pytest.mark.parametrize("solver_violation,accepted", [(.5e-6, True), (1e-6, True), (1.01e-6, False)])
def test_omitted_volume_limit_preserves_existing_numerical_fallback(mode, solver_violation, accepted):
    row_factor = SolverScaling(mode).row_factor("transmission_volume")
    t, point, values = transmission_template(mode, solver_violation / row_factor)
    vector, quality = validate_primal(t, point, values, 1e-6, config=PHYSICAL)
    assert (vector is not None) == accepted
    assert quality["ConstrVioRatio"] == pytest.approx(solver_violation / 1e-6)
    assert "TransmissionVolumeToleranceMWKm" not in quality
    assert quality_accepted(quality, 1e-6, PHYSICAL["physical_primal_tolerance"]) == accepted


@pytest.mark.parametrize("mode", ["native", "gw_gwh"])
def test_volume_relaxation_keeps_angle_bounds_strict(mode):
    t, point, values = transmission_template(mode, .511323829)
    values[3] = 5e-5  # theta has upper bound zero, in native solver angle units.
    vector, quality = validate_primal(t, point, values, 1e-6, config=WITH_VOLUME)
    assert vector is None
    assert quality["BoundVioRatio"] == pytest.approx(50.)
    assert quality["ConstrVioRatio"] < 1.
    assert validation_diagnostics(t, quality)["bound"]["family"] == "theta"


@pytest.mark.parametrize("mode", ["native", "gw_gwh"])
def test_volume_relaxation_keeps_inertia_rows_strict(mode):
    t, point, values = transmission_template(mode, .511323829)
    t.costs = np.r_[t.costs, 0.]
    t.lower, t.upper = np.r_[t.lower, 0.], np.r_[t.upper, 100.]
    t.slices["SI"] = slice(5, 6)
    t.capacities = np.r_[t.capacities, 5]
    t.matrix = sparse.vstack([
        sparse.hstack([t.matrix, sparse.csr_matrix((3, 1))]),
        sparse.csr_matrix([[0., 0., 0., 0., 0., 1.]])], format="csr")
    t.rhs = np.r_[t.rhs, 2e-6]
    t.senses = np.append(t.senses, ">")
    t.row_slices["rocof_inertia"] = slice(3, 4)
    point, values = np.r_[point, 0.], np.r_[values, 0.]
    vector, quality = validate_primal(t, point, values, 1e-6, config=WITH_VOLUME)
    assert vector is None
    assert quality["ConstrVioRatio"] == pytest.approx(2.)
    diagnostic = validation_diagnostics(t, quality)["constr"]
    assert diagnostic["family"] == "rocof_inertia"
    assert diagnostic["unit"] == "MWs"


@pytest.mark.parametrize("recorded", [None, .5, 2., float("nan")])
def test_normalized_certificate_requires_exact_volume_policy_metadata(recorded):
    t, point, values = transmission_template("gw_gwh", .5)
    _, quality = validate_primal(t, point, values, 1e-6, config=WITH_VOLUME)
    assert quality_accepted(quality, 1e-6, WITH_VOLUME["physical_primal_tolerance"])
    if recorded is None:
        quality.pop("TransmissionVolumeToleranceMWKm")
    else:
        quality["TransmissionVolumeToleranceMWKm"] = recorded
    assert not quality_accepted(quality, 1e-6, WITH_VOLUME["physical_primal_tolerance"])


def test_volume_relaxed_certificate_is_rejected_when_caller_omits_volume_policy():
    t, point, values = transmission_template("gw_gwh", .511323829)
    _, quality = validate_primal(t, point, values, 1e-6, config=WITH_VOLUME)
    assert not quality_accepted(quality, 1e-6, PHYSICAL["physical_primal_tolerance"])
    assert not quality_accepted(quality, 1e-6)


def test_old_normalized_certificate_cannot_claim_an_unrecorded_volume_policy():
    t, point, values = transmission_template("native", .5e-6)
    _, quality = validate_primal(t, point, values, 1e-6, config=PHYSICAL)
    assert quality_accepted(quality, 1e-6, PHYSICAL["physical_primal_tolerance"])
    assert not quality_accepted(quality, 1e-6, WITH_VOLUME["physical_primal_tolerance"])


def test_strict_raw_certificate_remains_usable_but_orphaned_volume_metadata_is_rejected():
    raw = {"BoundVio": 1e-10, "ConstrVio": 1e-8}
    assert quality_accepted(raw, 1e-6, WITH_VOLUME["physical_primal_tolerance"])
    incomplete = dict(raw, TransmissionVolumeToleranceMWKm=1.)
    assert not quality_accepted(incomplete, 1e-6, WITH_VOLUME["physical_primal_tolerance"])


@pytest.mark.parametrize("key", ["power_mw", "energy_mwh", "transmission_volume_mw_km"])
def test_raw_certificate_does_not_bypass_a_tighter_physical_policy(key):
    policy = dict(WITH_VOLUME["physical_primal_tolerance"], **{key: 1e-9})
    assert not quality_accepted({"BoundVio": 0., "ConstrVio": 1e-8}, 1e-6, policy)
    assert quality_accepted({"BoundVio": 1e-13, "ConstrVio": 1e-13}, 1e-6, policy)


@pytest.mark.parametrize("value", [1, 1.25])
def test_optional_volume_tolerance_is_normalized_to_a_positive_float(value):
    policy = dict(PHYSICAL["physical_primal_tolerance"], transmission_volume_mw_km=value)
    parsed = physical_tolerances({"physical_primal_tolerance": policy})
    assert parsed == dict(policy, transmission_volume_mw_km=float(value))
    assert isinstance(parsed["transmission_volume_mw_km"], float)


@pytest.mark.parametrize("bad", [0., -1., True, None, float("nan"), float("inf"), "invalid"])
def test_invalid_optional_transmission_volume_tolerance_is_rejected(bad):
    policy = dict(PHYSICAL["physical_primal_tolerance"], transmission_volume_mw_km=bad)
    with pytest.raises(ValueError):
        physical_tolerances({"physical_primal_tolerance": policy})


@pytest.mark.parametrize("missing", ["power_mw", "energy_mwh"])
def test_optional_volume_tolerance_does_not_replace_required_power_and_energy(missing):
    policy = dict(WITH_VOLUME["physical_primal_tolerance"])
    policy.pop(missing)
    with pytest.raises(ValueError):
        physical_tolerances({"physical_primal_tolerance": policy})


@pytest.mark.parametrize("mode", ["native", "gw_gwh"])
@pytest.mark.parametrize("power_error,energy_error,accepted", [(.75, .8, True), (1., 1., True), (1.01, .8, False), (.75, 1.01, False)])
def test_one_mw_mwh_limit_is_independent_of_solver_scaling(mode, power_error, energy_error, accepted):
    t = physical_template(mode)
    factor = t.scaling.column_factor("p_res")
    point = np.array([2. / factor])
    original = np.array([2. / factor, (10. - power_error) / factor, (20. - energy_error) / factor, 0.])
    vector, quality = validate_primal(t, point, original, 1e-6, config=PHYSICAL)
    assert (vector is not None) == accepted
    assert quality["ConstrVioRatio"] == pytest.approx(max(power_error, energy_error))
    assert quality_accepted(quality, 1e-6, PHYSICAL["physical_primal_tolerance"]) == accepted
    np.testing.assert_array_equal(original, [2. / factor, (10. - power_error) / factor, (20. - energy_error) / factor, 0.])
    diagnostics = validation_diagnostics(t, quality)
    expected = max(power_error, energy_error)
    assert diagnostics["constr"]["violation"] == pytest.approx(expected)
    if power_error == energy_error:
        assert diagnostics["constr"]["unit"] in ("MW", "MWh")
    else:
        assert diagnostics["constr"]["unit"] == ("MW" if power_error > energy_error else "MWh")


def test_power_relaxation_does_not_relax_angle_bounds():
    t = physical_template("gw_gwh")
    vector, quality = validate_primal(t, np.array([.002]), np.array([.002, .01, .02, 5e-5]), 1e-6, config=PHYSICAL)
    assert vector is None and quality["BoundVioRatio"] == pytest.approx(50.)
    assert validation_diagnostics(t, quality)["bound"]["family"] == "theta"


def test_stricter_legacy_checkpoint_quality_remains_acceptable():
    assert quality_accepted({"BoundVio": 1e-10, "ConstrVio": 1e-8}, 1e-6, PHYSICAL["physical_primal_tolerance"])
    assert not quality_accepted({"BoundVio": 0., "ConstrVio": .0005}, 1e-6, PHYSICAL["physical_primal_tolerance"])


@pytest.mark.parametrize("bad", [None, {}, {"power_mw": 1.}, {"power_mw": -1., "energy_mwh": 1.},
                                  {"power_mw": True, "energy_mwh": 1.}, {"power_mw": float("nan"), "energy_mwh": 1.}])
def test_missing_or_invalid_physical_limits(bad):
    if bad is None:
        assert physical_tolerances({}) is None
    else:
        with pytest.raises(ValueError):
            physical_tolerances({"physical_primal_tolerance": bad})


def test_valid_cut_is_returned_without_cold_primal_retry_and_reason_is_persisted(monkeypatch):
    calls, _ = mocked_native(monkeypatch, status=GRB.OPTIMAL, values=(2., .9))
    config = settings()
    config["adaptive_annual"]["defer_primal_retries"] = True
    # solve() has no LogFile, so verify the immediate structured log via result.
    result = solve(template(), config)
    assert result["solver_calls"] == 1 and result["certified_dual"]
    assert not result["feasible"] and result["primal_deferred"]
    assert result["attempts"][0]["reason"] == "primal_tolerance_exceeded"
    assert result["attempts"][0]["decision"] == "continue_benders"
    assert len([item for item in calls if item[0] == "optimize"]) == 1


def test_targeted_primal_request_still_refines_a_failed_candidate(monkeypatch):
    mocked_native(monkeypatch, statuses=[GRB.OPTIMAL, GRB.OPTIMAL], vectors=[(2., .9), (2., 1.)])
    config = settings(_annual_require_primal=True)
    config["adaptive_annual"]["defer_primal_retries"] = True
    result = solve(template(), config)
    assert result["validated_primal"] and result["solver_calls"] == 2
    assert result["attempts"][0]["decision"] == "retry_barrier"


def test_cost_accuracy_alone_does_not_trigger_a_cold_restart(monkeypatch):
    mocked_native(monkeypatch, status=GRB.OPTIMAL, dual=(.5, 0.))
    config = settings()
    config["adaptive_annual"]["defer_primal_retries"] = True
    result = solve(template(), config)
    assert result["validated_primal"] and result["certified_dual"]
    assert not result["annual_cost_target_met"] and result["solver_calls"] == 1
    assert result["attempts"][0]["reason"] == "annual_cost_accuracy_target_not_met"


def test_deferred_cost_conflict_never_creates_a_false_upper_bound(monkeypatch):
    mocked_native(monkeypatch, status=GRB.OPTIMAL, values=(2., 1. - 5e-8))
    t = template()
    t.scaling.objective_scale = 1e6
    config = settings()
    config["adaptive_annual"]["defer_primal_retries"] = True
    result = solve(t, config)
    assert result["solver_calls"] == 1 and result["certified_dual"]
    assert not result["validated_primal"] and result["value"] is None
    assert result["attempts"][0]["reason"] == "primal_cost_below_valid_lower_certificate"


def test_attempt_jsonl_is_written_before_retry(monkeypatch, tmp_path):
    import time
    from planning.benders_annual import solve_annual
    mocked_native(monkeypatch, statuses=[GRB.OPTIMAL, GRB.OPTIMAL], vectors=[(2., .9), (2., 1.)])
    path = tmp_path / "annual.log"
    solve_annual(template(), np.array([2.]), {"Method": 2, "Crossover": 0, "OutputFlag": 0,
                                            "BarConvTol": 1e-6, "LogFile": str(path)},
                 time.monotonic() + 60., settings())
    rows = [json.loads(line) for line in path.with_suffix(".attempts.jsonl").read_text().splitlines()]
    assert [row["decision"] for row in rows] == ["retry_barrier", "accept"]
    assert rows[0]["quality"]["ConstrVio"] == pytest.approx(.1)
