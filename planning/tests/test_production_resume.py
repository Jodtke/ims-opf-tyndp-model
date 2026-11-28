"""A restart must preserve reviewed sources, stage outputs, and the original week."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import gurobipy as gp
import pytest

from planning import production as controller


@pytest.mark.parametrize("seconds", [604801, float("inf"), float("nan"), 0, -1, True])
def test_production_wall_limit_cannot_exceed_one_week(seconds):
    with pytest.raises(ValueError):
        controller.Deadline.after(seconds)


def test_restored_deadline_preserves_epoch_and_consumed_time(monkeypatch):
    monkeypatch.setattr(controller.time, "time", lambda: 100.)
    monkeypatch.setattr(controller.time, "monotonic", lambda: 50.)
    deadline = controller.Deadline.restore(1000., 200., 180., 90.)
    assert deadline.epoch == 1000.
    assert deadline.remaining() == 20.
    monkeypatch.setattr(controller.time, "monotonic", lambda: 55.)
    assert deadline.remaining() == 15.
    assert deadline.elapsed() == 185.


def test_resume_refuses_a_backwards_wall_clock(monkeypatch):
    monkeypatch.setattr(controller.time, "time", lambda: 100.)
    with pytest.raises(controller.ProductionTimeLimit, match="backwards"):
        controller.Deadline.restore(1000., 200., 10., 101.)


def test_consumed_time_cannot_be_renewed_by_a_future_epoch(monkeypatch):
    monkeypatch.setattr(controller.time, "time", lambda: 100.)
    with pytest.raises(controller.ProductionTimeLimit, match="consumed"):
        controller.Deadline.restore(1000., 200., 200., 90.)


def test_supervisor_saves_monotonic_elapsed_and_latest_wall_observation(tmp_path, monkeypatch):
    wall, monotonic = [100.], [50.]
    monkeypatch.setattr(controller.time, "time", lambda: wall[0])
    monkeypatch.setattr(controller.time, "monotonic", lambda: monotonic[0])
    deadline = controller.Deadline.restore(1000., 200., 10., 90.)
    state = {"stages": {}}
    supervisor = controller.Supervisor(tmp_path, deadline, 1, state, memory_reader=lambda: 100)
    monotonic[0] = 60.
    supervisor.save()
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["elapsed_s"] == 20. and saved["last_observed_epoch"] == 100.
    wall[0] = 95.
    supervisor.save()
    assert state["last_observed_epoch"] == 100.


def run_files(tmp_path):
    directory = tmp_path / "runs/test"
    directory.mkdir(parents=True)
    config = directory / "config.yaml"
    config.write_text("{}\n", encoding="utf-8")
    wall = time.time()
    manifest = {"run_directory": str(directory), "config": str(config),
                "config_sha256": controller.digest(config), "source_sha256": {},
                "python": sys.executable, "gurobi_version": list(gp.gurobi.version()),
                "global_deadline_epoch": wall + 100., "wall_limit_s": 200.,
                "memory_reserve_gib": 16., "export_weather_years": list(range(1982, 2017)),
                "output_root": str(tmp_path), "fcuc_repo": str(tmp_path / "fcuc"),
                "fcuc_validator": str(tmp_path / "fcuc/scripts/validate.py"),
                "fcuc_configs": {"2030": str(tmp_path / "2030.json"), "2040": str(tmp_path / "2040.json")}}
    state = {**manifest, "status": "failed", "elapsed_s": 35.,
             "last_observed_epoch": wall - 1., "stages": {}}
    controller.write_json(directory / "manifest.json", manifest)
    controller.write_json(directory / "state.json", state)
    args = SimpleNamespace(resume_run=directory, config=None, wall_limit_s=None,
                           run_name=None, fcuc_repo=None, fcuc_config=[], memory_reserve_gib=None,
                           export_weather_years=list(range(1982, 2017)))
    return directory, manifest, state, args


def test_inline_site_review_remains_checked_without_a_separate_file(tmp_path):
    from planning.production_horizons import payload_digest
    _, manifest, _, _ = run_files(tmp_path)
    payload = {"status": "export_audit_passed", "configuration_change": {
        "site_limited_lower_bounds": [{"target_year": 2030, "model_country": "NI", "carrier": "offwind"}]}}
    manifest["site_policy_review"] = {"payload": payload, "sha256": payload_digest(payload)}
    controller.verify_manifest(manifest)
    payload["configuration_change"]["site_limited_lower_bounds"][0]["target_year"] = 2040
    with pytest.raises(RuntimeError, match="site-policy review changed"):
        controller.verify_manifest(manifest)


def test_legacy_site_review_is_still_verified_and_cannot_mix_inline_and_file(tmp_path):
    from planning.production_horizons import payload_digest
    _, manifest, _, _ = run_files(tmp_path)
    path = tmp_path / "legacy_review.json"
    path.write_text('{"status": "export_audit_passed"}', encoding="utf-8")
    manifest["site_policy_review"] = {"path": str(path), "sha256": controller.digest(path)}
    controller.verify_manifest(manifest)
    path.write_text('{"status": "changed"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="site-policy review changed"):
        controller.verify_manifest(manifest)
    payload = {"status": "export_audit_passed"}
    manifest["site_policy_review"] = {"path": str(path), "payload": payload, "sha256": payload_digest(payload)}
    with pytest.raises(RuntimeError, match="site-policy review changed"):
        controller.verify_manifest(manifest)


def test_heartbeat_outage_keeps_solver_but_never_accepts_undurable_stage(tmp_path, monkeypatch):
    clock = [0.]
    monkeypatch.setattr(controller.time, "monotonic", lambda: clock[0])
    deadline = controller.Deadline.after(1000.)
    state = {"stages": {}}
    supervisor = controller.Supervisor(tmp_path, deadline, 1, state, memory_reader=lambda: 100)
    original = controller.write_json
    attempts = []
    def unavailable(*args):
        attempts.append(clock[0])
        raise OSError(22, "temporary share outage")
    monkeypatch.setattr(controller, "write_json", unavailable)
    supervisor.save(heartbeat=True)
    clock[0] = 5.
    supervisor.save(heartbeat=True)
    assert attempts == [0.]
    clock[0] = 299.
    supervisor.save(heartbeat=True)
    with pytest.raises(OSError): supervisor.save()
    clock[0] = 600.
    supervisor.save(heartbeat=True)
    assert supervisor.resources()[0] == pytest.approx(400.)
    supervisor.memory_reader = lambda: 0
    with pytest.raises(RuntimeError, match="RAM reserve"):
        supervisor.resources()
    monkeypatch.setattr(controller, "write_json", original)
    clock[0] = 660.
    supervisor.save(heartbeat=True)
    assert supervisor._status_write_failed_since is None
    assert json.loads((tmp_path / "state.json").read_text())["elapsed_s"] == 660.
    assert deadline.remaining() == pytest.approx(340.)
    clock[0] = 1001.
    with pytest.raises(controller.ProductionTimeLimit):
        supervisor.resources()


def test_resume_preflight_is_read_only_and_uses_original_configuration(tmp_path, monkeypatch):
    directory, manifest, state, args = run_files(tmp_path)
    import planning.common
    monkeypatch.setattr(planning.common, "load_settings", lambda path: {"original_config": str(path)})
    before = {path.name: path.read_bytes() for path in directory.iterdir()}
    settings, plan = controller.preflight(args)
    assert plan["status"] == "resume_preflight_passed" and plan["resume"]
    assert plan["global_deadline_epoch"] == manifest["global_deadline_epoch"]
    assert 0. < plan["remaining_s"] <= 100.
    assert settings["original_config"] == manifest["config"]
    assert before == {path.name: path.read_bytes() for path in directory.iterdir()}


def test_resume_of_completed_stages_rejects_invalidated_otero_selection(tmp_path, monkeypatch):
    import planning.common
    from planning.common import DEFAULTS, year_path
    from planning.tests.test_otero_weather import full_inputs
    from planning.weather_years import write_otero_selection

    directory, _, state, args = run_files(tmp_path)
    settings = deepcopy(DEFAULTS)
    settings.update(project_root=str(tmp_path), data_root=str(tmp_path), output_root=str(tmp_path), horizons=[2030])
    settings["weather_years"].update(method="otero22", years=[2000, 2001])
    settings["weather_years"]["otero"].update(region=["A"], percentile=.5)
    write_otero_selection(settings, 2030, *full_inputs(), tmp_path)
    path = year_path(settings, "weather_years.selection_csv", 2030).with_suffix(".json")
    metadata = json.loads(path.read_text())
    metadata["invalidated_reason"] = "PECD leap-year shift"
    controller.write_json(path, metadata)
    state["stages"] = {stage: {"status": "complete"} for stage in ("solve_export", "export_audit")}
    controller.write_json(directory / "state.json", state)
    monkeypatch.setattr(planning.common, "load_settings", lambda _: settings)
    before = {path.name: path.read_bytes() for path in directory.iterdir()}
    with pytest.raises(ValueError, match="Invalidated Otero selection.*PECD leap-year shift"):
        controller.preflight(args)
    assert before == {path.name: path.read_bytes() for path in directory.iterdir()}


def test_resume_refuses_changed_budget_or_configuration(tmp_path, monkeypatch):
    directory, manifest, state, args = run_files(tmp_path)
    args.wall_limit_s = 604800.
    with pytest.raises(ValueError, match="cannot change its wall limit"):
        controller.preflight(args)
    args.wall_limit_s = None
    (directory / "config.yaml").write_text("changed: true\n")
    with pytest.raises(RuntimeError, match="configuration changed"):
        controller.preflight(args)


def test_resume_cli_never_executes_without_execute_flag(monkeypatch, capsys):
    monkeypatch.setattr(controller, "preflight", lambda args: ({}, {"status": "resume_preflight_passed"}))
    monkeypatch.setattr(controller, "execute", lambda *args: pytest.fail("Started a production worker"))
    assert controller.main(["--resume-run", "reviewed_run"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "resume_preflight_passed"


def test_horizon_deadline_is_persisted_once_for_all_worker_restarts(tmp_path, monkeypatch):
    import planning.benders_budget
    calls = []
    monkeypatch.setattr(planning.benders_budget, "horizon_solve_deadline",
                        lambda *args, **kwargs: calls.append((args, kwargs)) or 900.)
    path = tmp_path / "horizon_deadlines.json"
    assert controller.fixed_horizon_deadline(path, 2030, 1000., 2) == 900.
    assert controller.fixed_horizon_deadline(path, 2030, 1000., 1) == 900.
    assert len(calls) == 1
    with pytest.raises(RuntimeError, match="another production run"):
        controller.fixed_horizon_deadline(path, 2040, 2000., 1)


@pytest.mark.parametrize("minimal", [False, True])
def test_stage_retry_keeps_previous_log_and_skips_complete_stage(tmp_path, minimal):
    calls = []
    class Process:
        pid = 123
        def wait(self, **kwargs):
            return 0
    class Job:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.close()
        def close(self):
            pass
        def start(self, command, **kwargs):
            calls.append(command)
            kwargs["stdout"].write("new attempt child output\n")
            return Process()
    command = [sys.executable, "never_started.py"]
    log = tmp_path / ("run.log" if minimal else "step.log")
    previous = {"status": "failed", "command": command, "cwd": str(controller.REPO),
                "log": str(log), "attempt": 1}
    log.write_text("previous attempt\n")
    state = {"stages": {"step": previous}}
    if minimal:
        state["artifact_layout"] = "minimal"
    supervisor = controller.Supervisor(tmp_path, controller.Deadline.after(60.), 1, state,
                                       job_factory=Job, memory_reader=lambda: 100)
    supervisor.stage("step", command)
    assert state["stages"]["step"]["attempt"] == 2
    if minimal:
        text = log.read_text()
        assert text.startswith("previous attempt\n")
        assert "stage=step attempt=2" in text and "new attempt child output" in text
        assert [path.name for path in tmp_path.glob("*.log")] == ["run.log"]
    else:
        assert log.read_text() == "previous attempt\n"
        assert (tmp_path / "step.attempt_002.log").exists()
    assert state["stages"]["step"]["attempt_history"][0]["status"] == "failed"
    supervisor.stage("step", command)
    assert len(calls) == 1
    if minimal:
        assert log.read_text() == text  # completed attempts do not append again
        supervisor.stage("export", command)
        assert len(calls) == 2 and "stage=export attempt=1" in log.read_text()
        assert [path.name for path in tmp_path.glob("*.log")] == ["run.log"]


def test_new_preflight_defaults_to_configured_week(tmp_path, monkeypatch):
    from planning.common import DEFAULTS
    import planning.common
    settings = deepcopy(DEFAULTS)
    settings.update(project_root=str(tmp_path / "project"), data_root=str(tmp_path / "data"),
                    fc_ruc_src=str(tmp_path / "fcuc/src"))
    settings["benders"]["enabled"] = True
    settings["solver"].update(Method=2, Crossover=0, LPWarmStart=0)
    settings["production"] = {"wall_limit_s": 604800.}
    fcuc = tmp_path / "fcuc"
    (fcuc / "scripts").mkdir(parents=True)
    (fcuc / "examples").mkdir()
    (fcuc / "scripts/validate_fcuc_inputs.py").write_text("")
    for year in (2030, 2040):
        (fcuc / f"examples/fcuc_data_{year}_cep_128k.json").write_text("{}")
    monkeypatch.setattr(planning.common, "load_settings", lambda path: settings)
    args = SimpleNamespace(config=tmp_path / "config.yaml", fcuc_repo=None, fcuc_config=[],
                           run_name="test", wall_limit_s=None, memory_reserve_gib=None,
                           export_weather_years=list(range(1982, 2017)))
    _, plan = controller.preflight(args)
    assert plan["wall_limit_s"] == 604800. and plan["memory_reserve_gib"] == 16.
    assert not (tmp_path / "project").exists()


def test_execute_resume_never_rewrites_manifest_or_renews_deadline(tmp_path, monkeypatch):
    directory, manifest, state, args = run_files(tmp_path)
    import planning.common
    import planning.windows_job
    monkeypatch.setattr(planning.common, "load_settings", lambda path: {})
    class Lock:
        def __init__(self, *args): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
    class Process:
        pid = 123
        def wait(self, **kwargs): return 0
    class Job(Lock):
        def close(self): pass
        def start(self, command, **kwargs): return Process()
    monkeypatch.setattr(planning.windows_job, "ExclusiveRun", Lock)
    monkeypatch.setattr(planning.windows_job, "ProcessJob", Job)
    monkeypatch.setattr(planning.windows_job, "available_memory_bytes", lambda: 1e12)
    _, plan = controller.preflight(args)
    original_manifest = (directory / "manifest.json").read_bytes()
    assert controller.execute({}, plan) == 0
    updated = json.loads((directory / "state.json").read_text())
    assert updated["status"] == "complete" and updated["resume_count"] == 1
    assert updated["global_deadline_epoch"] == manifest["global_deadline_epoch"]
    assert updated["elapsed_s"] >= state["elapsed_s"]
    assert (directory / "manifest.json").read_bytes() == original_manifest


@pytest.mark.parametrize("compact,failed_stage,interrupted,locked,certified", [
    (True, None, False, False, True),
    (True, "fcuc_read_2040", False, False, True),
    (True, "solve_export", True, False, True),
    (True, None, False, True, True),
    (False, None, False, False, True),
    (True, None, False, False, False),
])
def test_completed_compact_run_discards_only_logs_after_every_check(
        tmp_path, monkeypatch, caplog, compact, failed_stage, interrupted, locked, certified):
    """Incomplete work keeps its diagnosis; successful cleanup cannot fail a run."""
    import planning.windows_job
    directory, manifest, _, _ = run_files(tmp_path)
    class Lock:
        def __init__(self, *args): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
    monkeypatch.setattr(planning.windows_job, "ExclusiveRun", Lock)
    monkeypatch.setattr(controller.Supervisor, "resources", lambda self: (1., 1.))
    logs = [directory / name for name in ("run.log", "solver.log")]
    for path in logs:
        path.write_text("diagnostic evidence")
    unrelated = directory / "other.log"
    unrelated.write_text("not owned by compact cleanup")
    checkpoint = directory / "checkpoint.npz"
    checkpoint.write_bytes(b"restart data")
    from planning.benders_checkpoint import CheckpointStore
    from planning.common import network_checkpoint_dir
    settings = {"storage_layout": "compact" if compact else "legacy", "horizons": [2040]}
    network = network_checkpoint_dir(settings, directory, 2040)
    store = CheckpointStore(network, "a" * 64)
    backup = store.save({"kind": "network_iterations", "phase": "final_pending"})
    current = store.save({"kind": "network_iterations", "phase": "complete"})
    retained = [network / "CURRENT.json", *(network / "generations" / current).iterdir()]
    before = {path: path.read_bytes() for path in retained}
    if certified:
        (directory / "completed_horizons").mkdir()
        controller.write_json(directory / "completed_horizons/target_year_2040.json", {
            "version": 1, "target_year": 2040, "audit_status": "passed",
            "config_sha256": manifest["config_sha256"]})
    stages = []
    failure = KeyboardInterrupt if interrupted else RuntimeError
    def stage(supervisor, name, command, **kwargs):
        assert all(path.exists() for path in logs)
        stages.append(name)
        if name == failed_stage:
            raise failure("failed test stage")
        supervisor.state["stages"][name] = {"status": "complete"}
    monkeypatch.setattr(controller.Supervisor, "stage", stage)
    original_unlink = Path.unlink
    def unlink(path, *args, **kwargs):
        if locked and path == logs[1]:
            raise PermissionError("reader still holds this log")
        return original_unlink(path, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", unlink)
    plan = {**manifest, "resume_run": str(directory)}
    if failed_stage:
        with pytest.raises(failure, match="failed test stage"):
            controller.execute(settings, plan)
    else:
        assert controller.execute(settings, plan) == 0
        assert stages == ["solve_export", "export_audit", "fcuc_read_2030", "fcuc_read_2040"]
    state = json.loads((directory / "state.json").read_text())
    assert state["status"] == ("failed" if failed_stage else "complete")
    assert logs[0].exists() == bool(failed_stage or not compact)
    assert logs[1].exists() == bool(failed_stage or not compact or locked)
    if locked:
        assert "Completed-run log retained" in caplog.text
    assert unrelated.read_text() == "not owned by compact cleanup"
    assert checkpoint.read_bytes() == b"restart data"
    if compact and certified and not failed_stage:
        from zipfile import ZipFile
        with ZipFile(network.with_suffix(".zip")) as archive:
            assert {path: archive.read(path.name) for path in retained} == before
        assert not network.exists()
    else:
        assert before == {path: path.read_bytes() for path in retained}
        assert (network / "generations" / backup).is_dir()
