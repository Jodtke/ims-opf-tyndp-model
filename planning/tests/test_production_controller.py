"""Administrative supervision checks; no CEP input build or solver run."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from planning import production as controller
from planning.production_checks import require_benders_certificate


def test_deadline_combines_wall_and_monotonic_clocks(monkeypatch):
    deadline = controller.Deadline(1000., 500.)
    monkeypatch.setattr(controller.time, "time", lambda: 100.)
    monkeypatch.setattr(controller.time, "monotonic", lambda: 100.)
    assert deadline.remaining() == 400.
    monkeypatch.setattr(controller.time, "time", lambda: 990.)
    assert deadline.remaining() == 10.
    monkeypatch.setattr(controller.time, "time", lambda: 1.)
    monkeypatch.setattr(controller.time, "monotonic", lambda: 501.)
    with pytest.raises(controller.ProductionTimeLimit):
        deadline.remaining()


def test_expired_deadline_starts_no_child(tmp_path, monkeypatch):
    deadline = controller.Deadline(1., 1.)
    monkeypatch.setattr(controller.time, "time", lambda: 2.)
    monkeypatch.setattr(controller.time, "monotonic", lambda: 2.)
    supervisor = controller.Supervisor(tmp_path, deadline, 10, {"stages": {}},
                                       job_factory=lambda: pytest.fail("Started expired job"), memory_reader=lambda: 100)
    with pytest.raises(controller.ProductionTimeLimit):
        supervisor.stage("expired", ["never.exe"])
    assert not list(tmp_path.iterdir())


def test_memory_reserve_prevents_process_start(tmp_path):
    supervisor = controller.Supervisor(tmp_path, controller.Deadline.after(60.), 100, {"stages": {}},
                                       job_factory=lambda: pytest.fail("Started low-memory job"), memory_reader=lambda: 99)
    with pytest.raises(RuntimeError, match="RAM reserve"):
        supervisor.stage("low_memory", ["never.exe"])


def test_failed_stage_closes_owned_job_and_records_error(tmp_path):
    events = []

    class Process:
        pid = 123

        def wait(self, **kwargs):
            events.append("wait")
            return 3

    class Job:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.close()

        def close(self):
            events.append("close")

        def start(self, *args, **kwargs):
            events.append("start")
            return Process()

    supervisor = controller.Supervisor(tmp_path, controller.Deadline.after(60.), 100, {"stages": {}},
                                       job_factory=Job, memory_reader=lambda: 1000)
    with pytest.raises(RuntimeError, match="exit=3"):
        supervisor.stage("broken", [sys.executable, "not_run.py"])
    assert "close" in events
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["stages"]["broken"]["status"] == "failed"


def test_manifest_rejects_changed_source_and_interpreter(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text("fixed", encoding="utf-8")
    module = tmp_path / "model.py"
    module.write_text("fixed source", encoding="utf-8")
    monkeypatch.setattr(controller, "REPO", tmp_path)
    manifest = {"config": str(config), "config_sha256": controller.digest(config),
                "python": sys.executable, "source_sha256": {"model.py": controller.digest(module)}}
    controller.verify_manifest(manifest)
    module.write_text("changed source", encoding="utf-8")
    with pytest.raises(RuntimeError, match="source changed"):
        controller.verify_manifest(manifest)
    manifest["source_sha256"] = {}
    manifest["python"] = str(tmp_path / "different.exe")
    with pytest.raises(RuntimeError, match="interpreter"):
        controller.verify_manifest(manifest)


def test_manifest_pins_predecessor_between_preflight_and_solver(tmp_path):
    config, checkpoint = tmp_path / "config.yaml", tmp_path / "predecessor.json"
    config.write_text("reviewed")
    checkpoint.write_text("certified predecessor")
    manifest = {"config": str(config), "config_sha256": controller.digest(config),
                "python": sys.executable, "source_sha256": {}, "predecessor": {
                    "config": str(config), "config_sha256": controller.digest(config),
                    "checkpoint": str(checkpoint), "checkpoint_sha256": controller.digest(checkpoint)}}
    controller.verify_manifest(manifest)
    checkpoint.write_text("another predecessor")
    with pytest.raises(RuntimeError, match="predecessor checkpoint changed"):
        controller.verify_manifest(manifest)


def certificate():
    return {"status": 2, "algorithm": "weather_benders", "benders": {
        "converged": True, "requested_annual_method": 2, "barrier_without_crossover": True,
        "resident_native_annual_models_max": 1, "relative_gap_limit": 1e-5,
        "absolute_gap_limit_eur": .01, "lower_bound_eur": 999999., "upper_bound_eur": 1000000.,
        "relative_gap": 1e-6, "absolute_gap_eur": 1.}}


def test_certificate_uses_configured_limits_and_recomputes_gap():
    settings = {"benders": {"relative_gap": 1e-5, "absolute_gap_eur": .01}}
    require_benders_certificate(certificate(), settings)
    bad = certificate()
    bad["benders"]["lower_bound_eur"] = 900000.
    with pytest.raises(RuntimeError, match="bounds exceed"):
        require_benders_certificate(bad, settings)
    bad = certificate()
    bad["benders"]["relative_gap_limit"] = 1e-3
    with pytest.raises(RuntimeError, match="limits changed"):
        require_benders_certificate(bad, settings)


def test_cli_is_read_only_without_execute(monkeypatch, capsys):
    monkeypatch.setattr(controller, "preflight", lambda args: ({}, {"status": "preflight_passed"}))
    monkeypatch.setattr(controller, "execute", lambda *args: pytest.fail("Started production from preflight"))
    assert controller.main(["--config", "does_not_need_to_exist.yaml"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "preflight_passed"


@pytest.mark.parametrize("horizons", [[2030], [2030, 2040]])
def test_preflight_uses_output_root_and_current_python(tmp_path, monkeypatch, horizons):
    from planning.common import DEFAULTS
    import planning.common
    settings = deepcopy(DEFAULTS)
    settings.update(project_root=str(tmp_path / "project"), data_root=str(tmp_path / "data"),
                    fc_ruc_src=str(tmp_path / "fcuc/src"), horizons=horizons)
    settings["benders"].update(enabled=True, relative_gap=1e-5, absolute_gap_eur=.01)
    settings["solver"].update(Method=2, Crossover=0, LPWarmStart=0)
    fcuc = tmp_path / "fcuc"
    (fcuc / "scripts").mkdir(parents=True)
    (fcuc / "examples").mkdir()
    (fcuc / "scripts/validate_fcuc_inputs.py").write_text("", encoding="utf-8")
    for year in horizons:
        (fcuc / f"examples/fcuc_data_{year}_cep_128k.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(planning.common, "load_settings", lambda path: settings)
    args = type("Args", (), dict(config=tmp_path / "cep.yaml", fcuc_repo=None, fcuc_config=[],
                                 run_name="test_run", wall_limit_s=86400., memory_reserve_gib=16.,
                                 export_weather_years=list(range(1982, 2017))))()
    _, plan = controller.preflight(args)
    assert Path(plan["run_directory"]) == tmp_path / "project/planning_cep/runs/test_run"
    assert plan["python"] == sys.executable
    assert plan["relative_gap"] == 1e-5
    assert plan["myopic_path"] == [2025, *horizons]
    assert set(plan["fcuc_configs"]) == {str(year) for year in horizons}
    assert plan["run_mode"] == "myopic_production"
    assert plan["solver_threads"] == settings["solver"].get("Threads", 0)
    assert plan["annual_schedule"] == "sequential"
    assert plan["pilot_before_production"] is False
    assert plan["thread_comparison_before_production"] is False
    assert not (tmp_path / "project").exists()
    args.run_name = "../escape"
    with pytest.raises(ValueError, match="directory name"):
        controller.preflight(args)


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects")
def test_windows_job_runs_a_suspended_child_and_kills_owned_process(tmp_path):
    from planning.windows_job import ProcessJob, available_memory_bytes
    assert available_memory_bytes() > 0
    with (tmp_path / "output.log").open("w", encoding="utf-8") as log:
        with ProcessJob() as job:
            process = job.start([sys.executable, "-c", "print('contained', flush=True)"], stdout=log)
            assert process.wait(timeout=15) == 0
        with ProcessJob() as job:
            sleeper = job.start([sys.executable, "-c", "import time; time.sleep(60)"], stdout=log)
            assert sleeper.poll() is None
        sleeper.wait(timeout=15)  # Windows job closure may use exit code zero.
    assert "contained" in (tmp_path / "output.log").read_text()


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects")
def test_windows_job_also_terminates_solver_descendants(tmp_path):
    import ctypes
    from ctypes import wintypes
    from planning.windows_job import ProcessJob

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    log_path = tmp_path / "descendant.log"
    script = ("import subprocess,sys,time; "
              "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
              "print(p.pid,flush=True); time.sleep(60)")
    descendant = None
    try:
        with log_path.open("w", encoding="utf-8") as log:
            with ProcessJob() as job:
                parent = job.start([sys.executable, "-c", script], stdout=log)
                end = time.monotonic() + 10
                while time.monotonic() < end:
                    value = log_path.read_text().strip()
                    if value:
                        break
                    time.sleep(.01)
                assert value, "Owned parent did not start its descendant"
                descendant = kernel.OpenProcess(0x00100000, False, int(value))
                assert descendant
                assert parent.poll() is None
            parent.wait(timeout=15)
        assert kernel.WaitForSingleObject(descendant, 15000) == 0
    finally:
        if descendant:
            kernel.CloseHandle(descendant)


@pytest.mark.skipif(os.name != "nt", reason="Windows named mutex")
def test_named_run_lock_rejects_duplicate_and_releases_on_exit():
    from planning.windows_job import ExclusiveRun
    name = f"Local\\CEP_test_{os.getpid()}_{time.monotonic_ns()}"
    with ExclusiveRun(name):
        with pytest.raises(RuntimeError, match="Another CEP"):
            ExclusiveRun(name)
    with ExclusiveRun(name):
        pass


def test_final_production_guard_enforces_declared_physical_limits():
    settings = {"benders": {"relative_gap": 1e-5, "absolute_gap_eur": .01,
                            "primal_tolerance": 1e-6,
                            "physical_primal_tolerance": {"power_mw": 1., "energy_mwh": 1.}}}
    objective = certificate()
    c = objective["benders"]
    c.update(final_annual_statuses=[2], final_annual_primal_validated=[True],
             physical_primal_tolerance={"power_mw": 1., "energy_mwh": 1.},
             final_annual_primal_quality=[{"BoundVio": .0007, "ConstrVio": .0009,
                                           "PowerToleranceMW": 1., "EnergyToleranceMWh": 1.,
                                           "BoundVioRatio": .7, "ConstrVioRatio": .9}])
    require_benders_certificate(objective, settings)
    c["final_annual_primal_quality"][0]["ConstrVioRatio"] = 1.01
    with pytest.raises(RuntimeError, match="physical tolerances"):
        require_benders_certificate(objective, settings)
