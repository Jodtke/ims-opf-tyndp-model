from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace

import pandas as pd
import pytest

from planning import direct_lp, production
from planning.common import DEFAULTS
from planning.production_checks import require_production_certificate
from planning.solve import solve_horizon
from planning.tests.test_planning_model import toy_inputs
from planning.tests.test_deterministic_weather import configuration


PAPER_CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_folder_relocation_preserves_checkpoint_identity_but_not_changed_model(tmp_path):
    import json
    import shutil
    from planning.benders_checkpoint import CheckpointError
    from planning.production_horizons import network_iteration_store

    root = tmp_path / "planning_cep"
    old, new = root / "coupled/expansion2040_rms", root / "fcuc/2040"
    settings = fixed_network_settings(old)
    settings["config_path"] = str(old / "config.yaml")
    settings["network"]["impedance_iterations"]["checkpoint_dir"] = str(old / "checkpoint")
    inputs = toy_inputs()
    inputs.diagnostics = {"input": str(old / "input.json"), "sha256": "a" * 64}
    store = network_iteration_store(inputs, settings)
    store.save({"iteration": 3, "selected_lines": inputs.lines.s_nom_mw.to_numpy()})
    new.parent.mkdir(parents=True)
    shutil.move(str(old), new)
    ledger = {"version": 1, "status": "ready", "data_bytes_unchanged": True,
              "mappings": [{"from": str(old), "to": str(new)}],
              "metadata_changes": [{"old_sha256": "a" * 64, "new_sha256": "b" * 64}]}
    (root / "layout.json").write_text(json.dumps(ledger), encoding="utf-8")
    settings["config_path"] = str(new / "config.yaml")
    settings["network"]["impedance_iterations"]["checkpoint_dir"] = str(new / "checkpoint")
    inputs.diagnostics = {"input": str(new / "input.json"), "sha256": "b" * 64}
    moved = network_iteration_store(inputs, settings)
    assert moved.fingerprint == store.fingerprint
    assert moved.load()["iteration"] == 3
    inputs.load[0, 0] += 1.
    with pytest.raises(CheckpointError, match="fingerprint"):
        network_iteration_store(inputs, settings).load()


def test_direct_lp_policy_uses_shared_defaults_without_mutating_them():
    original = deepcopy(DEFAULTS["direct_lp"])
    config = direct_lp.policy({})
    assert config == original
    config["physical_primal_tolerance"]["power_mw"] = 123.
    assert DEFAULTS["direct_lp"] == original
    settings = {"direct_lp": {"physical_primal_tolerance": {"power_mw": 2., "energy_mwh": 3.}}}
    config = direct_lp.policy(settings)
    config["physical_primal_tolerance"]["power_mw"] = 456.
    assert settings["direct_lp"]["physical_primal_tolerance"]["power_mw"] == 2.


def test_loaded_archived_physical_policy_does_not_acquire_new_default_constraints(tmp_path):
    from planning.common import load_settings
    import yaml

    config = tmp_path / "archived.yaml"
    historical = {"power_mw": 10., "energy_mwh": 10.}
    config.write_text(yaml.safe_dump({"project_root": str(tmp_path), "data_root": str(tmp_path),
                                     "direct_lp": {"physical_primal_tolerance": historical}}))
    settings = load_settings(config)
    assert settings["direct_lp"]["physical_primal_tolerance"] == historical
    assert direct_lp.policy(settings)["physical_primal_tolerance"] == historical
    assert DEFAULTS["direct_lp"]["physical_primal_tolerance"]["transmission_volume_mw_km"] == 1.
    current = load_settings(PAPER_CONFIGS / "cep_maintenance_paper_k128.yaml")
    assert current["direct_lp"]["physical_primal_tolerance"]["transmission_volume_mw_km"] == 1.


def test_loaded_explicit_incomplete_physical_policy_is_not_repaired_by_defaults(tmp_path):
    from planning.common import load_settings
    import yaml

    config = tmp_path / "incomplete.yaml"
    config.write_text(yaml.safe_dump({"project_root": str(tmp_path), "data_root": str(tmp_path),
                                     "direct_lp": {"physical_primal_tolerance": {"power_mw": 10.}}}))
    with pytest.raises(ValueError, match="requires power_mw and energy_mwh"):
        direct_lp.policy(load_settings(config))


@pytest.mark.parametrize("scaling", ["native", "gw_gwh"])
def test_direct_lp_production_certificate_covers_capacity_and_operations(scaling):
    settings = configuration()
    settings["numerics"]["unit_system"] = scaling
    result = solve_horizon(toy_inputs(), settings)
    certificate = require_production_certificate(result.objective, settings)
    assert certificate["lower_bound_eur"] <= result.objective["objective_eur"] + .01
    assert certificate["relative_gap"] < .01
    assert certificate["primal_quality"]["PowerToleranceMW"] == 10.
    assert certificate["primal_quality"]["EnergyToleranceMWh"] == 10.
    assert certificate["primal_quality"]["TransmissionVolumeToleranceMWKm"] == 1.
    assert certificate["crossover"] == 0 and certificate["lp_warm_start"] == 0
    for key, value, message in [("lower_bound_eur", 0., "reported gap"),
                                ("primal_validated", False, "physical tolerances"),
                                ("crossover", 1, "crossover"),
                                ("relative_gap_limit", .2, "limits changed")]:
        bad = deepcopy(result.objective)
        bad["direct_lp"][key] = value
        with pytest.raises(RuntimeError, match=message):
            require_production_certificate(bad, settings)


def test_expired_direct_deadline_prevents_model_build(monkeypatch):
    import planning.solve
    settings = configuration()
    settings["production"]["deadline_epoch"] = 1.
    monkeypatch.setattr(planning.solve, "CEPModel", lambda *a, **kw: pytest.fail("Expired model built"))
    with pytest.raises(production.ProductionTimeLimit, match="deadline"):
        solve_horizon(toy_inputs(), settings)


def test_direct_budget_uses_global_and_horizon_deadlines_and_monotonic_clock(monkeypatch):
    wall, monotonic = [100.], [10.]
    monkeypatch.setattr(direct_lp.time, "time", lambda: wall[0])
    monkeypatch.setattr(direct_lp.time, "monotonic", lambda: monotonic[0])
    budget = direct_lp.SolveBudget({"production": {"deadline_epoch": 150., "_global_deadline_epoch": 180.}},
                                  {"TimeLimit": 604800.})
    assert budget.remaining() == 50.
    wall[0], monotonic[0] = 110., 20.
    assert budget.remaining() == 40.
    wall[0], monotonic[0] = 1., 61.
    with pytest.raises(production.ProductionTimeLimit):
        budget.remaining()


@pytest.mark.parametrize("compact", [False, True])
def test_refinement_and_next_impedance_iteration_share_budget(tmp_path, monkeypatch, compact):
    import json
    settings = configuration()
    settings["direct_lp"].update(log_dir=str(tmp_path))
    if compact:
        settings["storage_layout"] = "compact"
        (tmp_path / "solver.log").write_text("previous process completed\n", encoding="utf-8")
    settings["project_root"] = settings["data_root"] = str(tmp_path)
    x = toy_inputs()
    x.lines["s_nom_max_mw"] = 80.
    settings["network"]["impedance_iterations"].update(min=2, max=2)
    native_certificate = direct_lp.certificate
    times = []

    def once_reject(model, config):
        times.append(model.model.Params.TimeLimit)
        cert = native_certificate(model, config)
        if len(times) == 1:
            cert["primal_validated"] = False
        return cert

    monkeypatch.setattr(direct_lp, "certificate", once_reject)
    result = solve_horizon(x, settings)
    assert len(result.iterations) == 2 and len(times) == 3
    assert times[0] > times[1] > times[2]
    require_production_certificate(result.objective, settings)
    if compact:
        assert [path.name for path in tmp_path.iterdir()] == ["solver.log"]
        text = (tmp_path / "solver.log").read_text(encoding="utf-8")
        assert text.startswith("previous process completed\n")
        events = [json.loads(line[4:]) for line in text.splitlines() if line.startswith("CEP ")]
        starts = [row for row in events if row["event"] == "attempt_start"]
        assert [(row["iteration"], row["attempt"]) for row in starts] == [(1, 1), (1, 2), (2, 1)]
        certificates = [row for row in events if row["event"] == "certificate"]
        assert certificates[0]["rejection"] is not None
        assert certificates[1]["rejection"] is certificates[2]["rejection"] is None
        assert certificates[-1]["upper_bound_eur"] == result.objective["direct_lp"]["upper_bound_eur"]
    else:
        assert len(list(tmp_path.glob("direct_lp_iteration_*.json"))) == 2
        assert len(list(tmp_path.glob("direct_lp_iteration_*.log"))) == 2


def test_network_checkpoint_resumes_next_round_and_rejects_changed_inputs(tmp_path, monkeypatch):
    from planning import solve as solver
    from planning.benders_checkpoint import CheckpointError, peek_checkpoint
    settings = configuration()
    settings.update(project_root=str(tmp_path), data_root=str(tmp_path))
    settings["network"]["impedance_iterations"].update(
        min=3, max=5, require_convergence=True, checkpoint_dir=str(tmp_path / "network"))
    x = toy_inputs()
    x.lines["s_nom_max_mw"] = 80.
    original = direct_lp.optimize
    calls = []

    def interrupt_second(model, config, budget, iteration):
        calls.append(iteration)
        if iteration == 2:
            raise RuntimeError("simulated interruption")
        return original(model, config, budget, iteration)

    monkeypatch.setattr(direct_lp, "optimize", interrupt_second)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        solve_horizon(deepcopy(x), settings)
    assert calls == [1, 2]
    assert len(peek_checkpoint(tmp_path / "network")["history"]) == 1
    changed = deepcopy(x)
    changed.load[0, 0] += 1.
    with pytest.raises(CheckpointError, match="fingerprint"):
        solve_horizon(changed, settings)
    calls.clear()

    def record(model, config, budget, iteration):
        calls.append(iteration)
        return original(model, config, budget, iteration)

    monkeypatch.setattr(direct_lp, "optimize", record)
    resumed = solve_horizon(deepcopy(x), settings)
    assert calls[0] == 2 and 1 not in calls
    require_production_certificate(resumed.objective, settings)
    assert not resumed.network_changes.empty
    assert resumed.objective["network_iteration"]["worst_line_id"] in set(x.lines.line_id.astype(str))
    monkeypatch.setattr(solver, "CEPModel", lambda *a, **kw: pytest.fail("Converged network was re-solved"))
    restored = solve_horizon(deepcopy(x), settings)
    assert restored.objective == resumed.objective
    pd.testing.assert_frame_equal(restored.lines, resumed.lines)


def test_network_iteration_ceiling_cannot_certify_nonconvergence(tmp_path):
    from planning.benders_checkpoint import peek_checkpoint
    settings = configuration()
    settings.update(project_root=str(tmp_path), data_root=str(tmp_path))
    settings["network"]["impedance_iterations"].update(
        min=1, max=1, tolerance=0., require_convergence=True, checkpoint_dir=str(tmp_path / "network"))
    x = toy_inputs()
    x.lines["s_nom_mw"], x.lines["s_nom_max_mw"] = 5., 80.
    with pytest.raises(RuntimeError, match="did not converge"):
        solve_horizon(x, settings)
    saved = peek_checkpoint(tmp_path / "network")
    assert saved["history"][0]["max_susceptance_change"] > 0.
    assert saved["result"] is None


def fixed_network_settings(tmp_path):
    """Exercise the explicit new policy; old tests keep archived semantics."""
    settings = configuration()
    settings.update(project_root=str(tmp_path), data_root=str(tmp_path))
    settings["network"]["impedance_iterations"].update(
        min=1, max=1, tolerance=0., metric="relative_capacity_rms", final_fixed_network=True,
        require_convergence=False, checkpoint_dir=str(tmp_path / "network"))
    return settings


def test_network_rms_is_not_the_worst_individual_line_percentage():
    import numpy as np
    from planning.solve import network_capacity_rms
    previous = np.full(100, 1000.)
    current = previous.copy()
    current[0] = 1200.
    assert network_capacity_rms(previous, current) == pytest.approx(20. / 1002.)
    assert network_capacity_rms(previous, current) < .05
    assert np.max(np.abs(current / previous - 1)) > .19


def test_fixed_volume_projection_preserves_nominal_and_zero_length_capacity():
    import numpy as np
    from planning.solve import project_fixed_network_volume
    x = toy_inputs()
    x.lines["s_nom_mw"], x.lines["s_nom_max_mw"], x.lines["length_km"] = 5., 80., 100.
    x.links = pd.DataFrame({"p_nom_mw": [2., 4.], "p_nom_max_mw": [30., 30.],
                            "length_km": [50., 0.]})
    x.volume_factor = 2.
    lines, links, proof = project_fixed_network_volume(x, [10.006], [4., 8.], tolerance_mw_km=1.)
    assert proof["excess_before_mw_km"] == pytest.approx(.6)
    assert 100. * lines[0] + 50. * links[0] <= 1200.
    assert lines[0] >= 5. and links[0] >= 2. and links[1] == 8.
    assert (lines[0] - 5.) / 5.006 == pytest.approx((links[0] - 2.) / 2.)
    assert proof["max_capacity_reduction_mw"] < .01
    again_l, again_d, again_proof = project_fixed_network_volume(x, lines, links, tolerance_mw_km=1.)
    np.testing.assert_array_equal(again_l, lines)
    np.testing.assert_array_equal(again_d, links)
    assert again_proof is None
    with pytest.raises(ValueError, match="exceeds admitted tolerance"):
        project_fixed_network_volume(x, [10.02], [4., 8.], tolerance_mw_km=1.)
    x.volume_factor = 1.
    lines, links, _ = project_fixed_network_volume(x, [5.006], [2., 8.], tolerance_mw_km=1.)
    np.testing.assert_array_equal(lines, [5.])
    np.testing.assert_array_equal(links, [2., 8.])


@pytest.mark.parametrize("scaling", ["native", "gw_gwh"])
def test_old_final_checkpoint_volume_roundoff_resumes_and_saves_tms_result(tmp_path, monkeypatch, scaling):
    import numpy as np
    from planning.production_horizons import network_iteration_store
    from planning.solve import network_capacity_rms
    settings = fixed_network_settings(tmp_path)
    settings["numerics"]["unit_system"] = scaling
    settings["direct_lp"]["physical_primal_tolerance"]["transmission_volume_mw_km"] = 1.
    x = toy_inputs()
    x.lines["s_nom_mw"], x.lines["s_nom_max_mw"], x.lines["length_km"] = 5., 80., 100.
    x.volume_factor = 2.
    x.diagnostics["network_maintenance"] = {"enabled": True, "model": "fixed_native_tms"}
    original = direct_lp.optimize

    def interrupted(model, config, budget, iteration):
        if iteration == 2:
            raise RuntimeError("interrupted final LP")
        return original(model, config, budget, iteration)

    monkeypatch.setattr(direct_lp, "optimize", interrupted)
    with pytest.raises(RuntimeError, match="interrupted final LP"):
        solve_horizon(deepcopy(x), settings)
    store = network_iteration_store(x, settings)
    saved = store.load()
    # Emulate the admitted +0.6 MW-km point in the existing production stores.
    saved["selected_lines"] = np.array([10.006])
    saved["next_lines"]["b_mw_per_rad"] = x.lines.b_mw_per_rad.to_numpy() * 10.006 / 5.
    saved["next_lines"]["r_ohm"] = x.lines.r_ohm.to_numpy() * 5. / 10.006
    saved["line_history"]["selected_mw"] = 10.006
    saved["line_history"]["next_b"] = saved["next_lines"].b_mw_per_rad.to_numpy()
    saved["line_history"]["next_r"] = saved["next_lines"].r_ohm.to_numpy()
    store.save(saved)
    calls = []

    def record(model, config, budget, iteration):
        calls.append(iteration)
        np.testing.assert_allclose(model.cons["transmission_volume"].RHS
                                   / model.row_scales["transmission_volume"], [1000.])
        return original(model, config, budget, iteration)

    monkeypatch.setattr(direct_lp, "optimize", record)
    result = solve_horizon(deepcopy(x), settings)
    assert calls == [2]
    assert result.lines.s_fixed_mw.iloc[0] <= 10.
    assert result.lines.s_fixed_mw.iloc[0] > 9.9999
    proof = result.objective["network_iteration"]["final_fixed_network"]["volume_projection"]
    assert proof["excess_before_mw_km"] == pytest.approx(.6)
    assert result.network_changes.next_b.iloc[-1] == result.lines.b_mw_per_rad.iloc[0]
    assert result.iterations[-1]["relative_capacity_rms"] == network_capacity_rms(
        result.network_changes.previous_capacity_mw, result.lines.s_fixed_mw)
    assert store.load()["phase"] == "complete"
    assert store.load()["result"].objective["network_maintenance"]["model"] == "fixed_native_tms"
    require_production_certificate(result.objective, settings)
    restored = solve_horizon(deepcopy(x), settings)
    assert calls == [2] and restored.objective == result.objective
    from planning.benders_checkpoint import archive_finalized_network
    assert archive_finalized_network(tmp_path / "network") is not None
    archived = solve_horizon(deepcopy(x), settings)
    assert calls == [2] and archived.objective == result.objective
    pd.testing.assert_frame_equal(archived.lines, result.lines)


@pytest.mark.parametrize("scaling", ["native", "gw_gwh"])
def test_round_limit_finalizes_exact_ac_dc_bounds_and_preserves_volume(tmp_path, monkeypatch, scaling):
    import numpy as np
    settings = fixed_network_settings(tmp_path)
    settings["numerics"]["unit_system"] = scaling
    x = toy_inputs()
    x.lines["s_nom_mw"], x.lines["s_nom_max_mw"] = 5., 80.
    x.links = pd.DataFrame([dict(link_id="dc_ab", bus0="A", bus1="B", p_nom_mw=0.,
                                p_nom_max_mw=20., loss=.03, length_km=100., capex_eur_per_mw=100.)])
    x.volume_factor = 2.
    original = direct_lp.optimize
    seen = []

    def inspect(model, config, budget, iteration):
        seen.append((budget.epoch, model.cons["transmission_volume"].RHS.copy()
                     / model.row_scales["transmission_volume"]))
        if iteration == 2:
            for name in ("S_line", "P_link"):
                np.testing.assert_array_equal(model.vars[name].LB, model.vars[name].UB)
            assert np.any(model.vars["P_res"].UB > model.vars["P_res"].LB)
            assert model.x.lines.s_nom_mw.iloc[0] == 5.
        return original(model, config, budget, iteration)

    monkeypatch.setattr(direct_lp, "optimize", inspect)
    result = solve_horizon(x, settings)
    require_production_certificate(result.objective, settings)
    proof = result.objective["network_iteration"]
    assert proof["converged"] is False and proof["stop_reason"] == "iteration_limit"
    assert proof["final_fixed_network"]["completed"] is True
    assert len(result.iterations) == 1 and len(seen) == 2
    assert seen[0][0] == seen[1][0]
    np.testing.assert_allclose(seen[0][1], [1000.])
    np.testing.assert_array_equal(seen[0][1], seen[1][1])
    np.testing.assert_allclose(result.lines.s_opt_mw, result.lines.s_fixed_mw, atol=1e-6)
    np.testing.assert_allclose(result.links.p_opt_mw, result.links.p_fixed_mw, atol=1e-6)
    assert result.lines.s_nom_mw.iloc[0] == 5.
    ratio = result.lines.s_fixed_mw.iloc[0] / 5.
    assert result.lines.b_mw_per_rad.iloc[0] == pytest.approx(1000. * ratio)
    assert result.lines.r_ohm.iloc[0] == pytest.approx(1. / ratio)
    for field, value in (("final_fixed_network", {}), ("converged", True), ("stop_reason", "converged")):
        wrong = deepcopy(result.objective)
        wrong["network_iteration"][field] = value
        with pytest.raises(RuntimeError):
            require_production_certificate(wrong, settings)


def test_final_network_interruption_resumes_final_lp_without_expansion(tmp_path, monkeypatch):
    from planning.benders_checkpoint import peek_checkpoint, CheckpointError
    settings = fixed_network_settings(tmp_path)
    x = toy_inputs()
    x.lines["s_nom_mw"], x.lines["s_nom_max_mw"] = 5., 80.
    original = direct_lp.optimize

    def interrupt_final(model, config, budget, iteration):
        if iteration == 2:
            raise RuntimeError("interrupted final LP")
        return original(model, config, budget, iteration)

    monkeypatch.setattr(direct_lp, "optimize", interrupt_final)
    with pytest.raises(RuntimeError, match="interrupted final LP"):
        solve_horizon(deepcopy(x), settings)
    saved = peek_checkpoint(tmp_path / "network")
    assert saved["phase"] == "final_pending" and saved["result"] is None
    changed = deepcopy(settings)
    changed["network"]["impedance_iterations"]["final_fixed_network"] = False
    with pytest.raises(CheckpointError, match="fingerprint"):
        solve_horizon(deepcopy(x), changed)
    calls = []

    def record(model, config, budget, iteration):
        calls.append(iteration)
        return original(model, config, budget, iteration)

    monkeypatch.setattr(direct_lp, "optimize", record)
    result = solve_horizon(deepcopy(x), settings)
    assert calls == [2]
    assert peek_checkpoint(tmp_path / "network")["phase"] == "complete"
    require_production_certificate(result.objective, settings)
    restored = solve_horizon(deepcopy(x), settings)
    assert calls == [2] and restored.objective == result.objective


def test_canonical_network_policy_and_fixed_grid_need_no_extra_solve(tmp_path):
    from planning.common import load_settings
    configured = load_settings(PAPER_CONFIGS / "cep_maintenance_paper_k128.yaml")
    policy = configured["network"]["impedance_iterations"]
    assert policy["metric"] == "relative_capacity_rms" and policy["tolerance"] == .05
    assert policy["min"] == 2 and policy["max"] == 3 and policy["final_fixed_network"]
    settings = fixed_network_settings(tmp_path)
    result = solve_horizon(toy_inputs(), settings)
    require_production_certificate(result.objective, settings)
    assert len(result.iterations) == 1 and not result.objective["network_iteration"]["extendable"]


def test_rms_convergence_still_runs_one_final_fixed_network_lp(tmp_path, monkeypatch):
    settings = fixed_network_settings(tmp_path)
    settings["network"]["impedance_iterations"].update(min=2, max=3, tolerance=.05)
    x = toy_inputs()
    x.lines["s_nom_max_mw"] = 80.
    original = direct_lp.optimize
    calls = []

    def record(model, config, budget, iteration):
        calls.append(iteration)
        return original(model, config, budget, iteration)

    monkeypatch.setattr(direct_lp, "optimize", record)
    result = solve_horizon(x, settings)
    require_production_certificate(result.objective, settings)
    assert calls == [1, 2, 3] and len(result.iterations) == 2
    assert result.objective["network_iteration"]["stop_reason"] == "converged"
    assert result.objective["network_iteration"]["final_fixed_network"]["solve_iteration"] == 3


def test_reviewed_legacy_network_seed_continues_without_repeating_round_one(tmp_path):
    import numpy as np
    import yaml
    from planning.common import write_json
    from planning.production import digest
    from planning.production_horizons import import_network_iteration_seed
    settings = configuration()
    settings.update(project_root=str(tmp_path), data_root=str(tmp_path))
    settings["network"]["impedance_iterations"].update(min=1, max=1)
    x = toy_inputs()
    x.lines["s_nom_max_mw"] = 80.
    result = solve_horizon(deepcopy(x), settings)
    paths = {name: tmp_path / name for name in ("config", "objective", "lines", "iterations")}
    paths["config"].write_text(yaml.safe_dump(settings), encoding="utf-8")
    write_json(paths["objective"], result.objective)
    legacy = result.lines.copy()
    ratio = np.maximum(legacy.s_opt_mw, legacy.s_nom_mw) / np.maximum(legacy.s_nom_mw, 1e-6)
    legacy["b_mw_per_rad"] = x.lines.b_mw_per_rad * ratio
    legacy["r_ohm"] = x.lines.r_ohm / ratio
    legacy.to_csv(paths["lines"], index=False)
    pd.DataFrame(result.iterations).to_csv(paths["iterations"], index=False)
    seed = tmp_path / "seed.json"
    write_json(seed, {"kind": "legacy_network_iteration_seed", "version": 1, "target_year": x.target_year,
                     "parameters": "updated_after_solve",
                     "files": {k: {"path": str(v), "sha256": digest(v)} for k, v in paths.items()}})
    settings["network"]["impedance_iterations"].update(min=2, max=5, require_convergence=True,
        checkpoint_dir=str(tmp_path / "network"), resume_from={"path": str(seed), "sha256": digest(seed)})
    admitted = import_network_iteration_seed(deepcopy(x), settings)
    np.testing.assert_allclose(admitted["next_lines"].b_mw_per_rad, legacy.b_mw_per_rad)
    continued = solve_horizon(deepcopy(x), settings)
    assert continued.iterations[0]["objective"] == pytest.approx(result.objective["objective_eur"])
    assert int(continued.network_changes.iteration.min()) == 2
    require_production_certificate(continued.objective, settings)
    paths["lines"].write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError, match="seed artifact changed"):
        import_network_iteration_seed(x, settings)


def test_absolute_deadline_keeps_original_week_when_starting_revised_configuration(monkeypatch):
    monkeypatch.setattr(production.time, "time", lambda: 100.)
    monkeypatch.setattr(production.time, "monotonic", lambda: 10.)
    deadline = production.Deadline.after(604800., hard_epoch=150.)
    assert deadline.epoch == 150. and deadline.remaining() == 50.
    with pytest.raises(production.ProductionTimeLimit, match="Original production deadline"):
        production.Deadline.after(604800., hard_epoch=99.)


def test_daily_blocks_preserve_seasonal_energy_and_week_boundaries():
    from planning.common import block_reduce, weekly_sums
    from planning.chronology import splice, planning_weeks
    import numpy as np
    source = {1996: np.arange(8760., dtype=float)[None, :],
              1997: (np.arange(8760., dtype=float) + 10000.)[None, :]}
    hourly = splice(source, 1996, "w17_w16")
    daily_power = splice({year: block_reduce(values, 24) for year, values in source.items()}, 1996, "w17_w16", 24)
    daily_energy = splice({year: block_reduce(values, 24, how="sum") for year, values in source.items()}, 1996, "w17_w16", 24)
    assert daily_power.shape == (1, 365)
    np.testing.assert_allclose(daily_power * 24, daily_energy)
    assert daily_energy.sum() == pytest.approx(hourly.sum())
    weeks = planning_weeks(24, 2030, "w17_w16")
    assert (weeks == 52).sum() == 8
    np.testing.assert_allclose(weekly_sums(daily_energy, weeks),
                               weekly_sums(hourly, planning_weeks(1, 2030, "w17_w16")))


@pytest.mark.parametrize("reject_second", [False, True])
def test_production_policy_allows_only_one_refinement(tmp_path, monkeypatch, reject_second):
    from pathlib import Path
    from planning.common import load_settings

    configured = load_settings(Path(__file__).parents[1] / "configs/cep_maintenance_paper_k128.yaml")
    settings = configuration()
    settings["solver"]["BarConvTol"] = configured["solver"]["BarConvTol"]
    settings["direct_lp"].update(configured["direct_lp"], log_dir=str(tmp_path))
    settings["project_root"] = settings["data_root"] = str(tmp_path)
    x = toy_inputs()
    x.lines["s_nom_max_mw"] = x.lines["s_nom_mw"]
    native_certificate = direct_lp.certificate
    tolerances = []

    def reject_initial_certificate(model, config):
        tolerances.append(float(model.model.Params.BarConvTol))
        cert = native_certificate(model, config)
        if len(tolerances) == 1 or reject_second:
            cert["primal_validated"] = False
        return cert

    monkeypatch.setattr(direct_lp, "certificate", reject_initial_certificate)
    if reject_second:
        with pytest.raises(RuntimeError, match="rejected after 2 attempts"):
            solve_horizon(x, settings)
    else:
        result = solve_horizon(x, settings)
        require_production_certificate(result.objective, settings)
    assert tolerances == pytest.approx([1e-4, 1e-5])


@pytest.mark.parametrize("block_hours", [3, 24])
@pytest.mark.parametrize("mode, start", [("april_march", "1984-04-01T00:00:00"),
                                        ("w17_w16", "1985-04-23T00:00:00")])
def test_deterministic_preflight_is_read_only_and_admits_seasonal_lp(tmp_path, monkeypatch, mode, start, block_hours):
    import planning.common
    import planning.weather_years
    settings = configuration()
    settings.update(project_root=str(tmp_path / "project"), data_root=str(tmp_path),
                    fc_ruc_src=str(tmp_path / "fcuc/src"))
    settings["time"]["calendar"] = mode
    settings["time"]["block_hours"] = block_hours
    (tmp_path / "fcuc/scripts").mkdir(parents=True)
    (tmp_path / "fcuc/examples").mkdir()
    (tmp_path / "fcuc/scripts/validate_fcuc_inputs.py").write_text("")
    for year in (2030, 2040):
        (tmp_path / f"fcuc/examples/fcuc_data_{year}_cep_128k.json").write_text("{}")
    monkeypatch.setattr(planning.common, "load_settings", lambda path: settings)
    monkeypatch.setattr(planning.weather_years, "read_selection",
                        lambda *a: pd.DataFrame({"weather_year": [1985], "weight": [1.]}))
    args = SimpleNamespace(config="unused", fcuc_repo=None, fcuc_config=[], run_name="test", wall_limit_s=None,
                           memory_reserve_gib=None, export_weather_years=list(range(1982, 2017)))
    _, plan = production.preflight(args)
    assert plan["algorithm"] == "deterministic_lp"
    assert plan["wall_limit_s"] == 604800
    assert plan["planning_periods"]["2030"]["start"] == start
    assert plan["fcuc_config_payloads"]["2030"]["grid_root"] == str(tmp_path / "project/grid_cep")
    assert plan["fcuc_configs"]["2040"].endswith("fcuc_2040.json")
    assert (tmp_path / "fcuc/examples/fcuc_data_2030_cep_128k.json").read_text() == "{}"
    assert not (tmp_path / "project").exists()
    settings["solver"]["Crossover"] = 1
    with pytest.raises(ValueError, match="Crossover=0"):
        production.preflight(args)


@pytest.mark.parametrize("block_hours", [3, 24])
@pytest.mark.parametrize("mode", ["april_march", "w17_w16"])
@pytest.mark.parametrize("snapshot_layout", ["legacy", "run", "central"])
def test_export_audit_admits_one_certified_season_before_inspecting_export_files(tmp_path, monkeypatch, mode, block_hours, snapshot_layout):
    from planning import audit_cep_export as audit
    import planning.weather_years
    from planning.common import output_dir, write_json
    from planning.chronology import period_metadata
    settings = configuration()
    settings.update(project_root=str(tmp_path), data_root=str(tmp_path), config_path=str(tmp_path / "test.yaml"))
    if snapshot_layout != "legacy":
        settings.update(storage_layout="compact", horizons=[2030], input_root=str(tmp_path / "shared_inputs"))
    settings["time"]["calendar"] = mode
    settings["time"]["block_hours"] = block_hours
    x = toy_inputs()
    result = solve_horizon(x, settings)
    periods = [period_metadata(x.weather_years[0], mode)]
    result.objective["chronology"] = periods
    config = tmp_path / "test.yaml"
    config.write_text("test")
    target = output_dir(settings, 2030)
    write_json(target / "objective.json", result.objective)
    write_json(target / "manifest.json", {"target_year": 2030, "network_case": settings["network_case"],
               "config_path": str(config), "objective": result.objective, "weather_years": x.weather_years, "year_weights": [1.]})
    snapshot = target.parent / "run/model_inputs" if snapshot_layout == "run" else target / "inputs"
    if snapshot_layout == "central":
        snapshot = tmp_path / "shared_inputs/2030"
    write_json(snapshot / "inputs_summary.json", {"weather_years": x.weather_years, "year_weights": [1.],
               "block_hours": block_hours, "steps": 8760 // block_hours, "diagnostics": {"chronology": periods}})
    monkeypatch.setattr(audit, "load_settings", lambda path: settings)
    monkeypatch.setattr(planning.weather_years, "read_selection", lambda *a: pd.DataFrame({"weather_year": x.weather_years}))
    with pytest.raises(RuntimeError, match="Missing result"):
        audit.audit(config)


def test_missing_maintenance_prevents_production_preflight(monkeypatch):
    import planning.common
    import planning.weather_years
    from planning.thermal_availability import MaintenancePending
    # A planning horizon must wait for a completed and validated IMS plan.
    settings = planning.common.load_settings(PAPER_CONFIGS / "cep_maintenance_paper_k128.yaml")
    settings["thermal_outages"]["maintenance_sources"] = {}
    settings["thermal_outages"]["maintenance"]["run_dir"] = None
    assert settings["direct_lp"]["physical_primal_tolerance"]["transmission_volume_mw_km"] == 1.
    monkeypatch.setattr(planning.common, "load_settings", lambda path: settings)
    monkeypatch.setattr(planning.weather_years, "read_selection",
                        lambda *a: pd.DataFrame({"weather_year": [1985], "weight": [1.]}))
    with pytest.raises(MaintenancePending, match="new completed run"):
        production.preflight(SimpleNamespace(config="unused", resume_run=None))
