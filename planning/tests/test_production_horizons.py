import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from planning import production_horizons as checkpoints
from planning import run_cep
from planning.common import output_dir, write_json
from planning.inputs import Carryover
from planning.solve import solve_horizon
from planning.tests.test_deterministic_weather import configuration
from planning.tests.test_planning_model import toy_inputs


@pytest.fixture
def completed(tmp_path, monkeypatch):
    import planning.audit_cep_export
    settings = configuration()
    settings.update(project_root=str(tmp_path), data_root=str(tmp_path),
                    output_root=str(tmp_path / "output"), grid_dir=str(tmp_path / "grid"),
                    config_path=str(tmp_path / "config.yaml"))
    settings["production"]["horizon_checkpoint_dir"] = str(tmp_path / "checkpoints")
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    (tmp_path / "grid").mkdir()
    (tmp_path / "grid/bus_map.csv").write_text("bus_id,bus_id_red\nrawA,A\n")
    result = solve_horizon(toy_inputs(), settings)
    target = output_dir(settings, 2030)
    write_json(target / "objective.json", result.objective)
    (target / "inputs").mkdir()
    exported = tmp_path / "export.parquet"
    exported.write_bytes(b"already verified exported bytes")
    # Siting is rechecked independently even for older numerical certificates.
    bus_path = tmp_path / f"grid_cep/target_year_2030/{settings['network_case']}/buses.csv"
    bus_path.parent.mkdir(parents=True)
    toy_inputs().buses.rename(columns={"is_dc": "dc"}).to_csv(bus_path, index=False)
    siting_files = [bus_path]
    for filename, frame in (("res_classes.csv", result.res), ("gas.csv", result.gas),
                            ("bess.csv", result.bess), ("electrolysers.csv", result.electrolysers),
                            ("synthetic_inertia.csv", result.synthetic_inertia)):
        path = target / filename
        frame.to_csv(path, index=False)
        siting_files.append(path)

    def audit(config, *, horizons):
        assert config == settings["config_path"] and horizons == [2030]
        return {"status": "passed", "checked_files": [
            {"path": str(file), "sha256": checkpoints.digest(file)}
            for file in (exported, target / "objective.json", *siting_files)]}

    monkeypatch.setattr(planning.audit_cep_export, "audit", audit)
    carry = Carryover(gas_raw=pd.DataFrame([dict(raw_bus="rawA", carrier="ocgt", added_mw=700.)]),
                      res_cells=pd.DataFrame([dict(cell_id=12, added_mw=250.)]),
                      bess_raw=pd.DataFrame([dict(raw_bus="rawA", added_mw=80.)]),
                      line_raw=pd.DataFrame([dict(raw_bus0="rawA", raw_bus1="rawB", added_mw=100.)]),
                      synthetic_inertia_mws={"CESA": 30.}, gas_profile_sources={"FR|ocgt": 2030})
    years = list(range(1982, 2017))
    checkpoints.save_completed_horizon(settings, 2030, Carryover(), carry, years)
    return settings, carry, years, exported


def test_completed_horizon_restores_without_inputs_solver_or_export(completed, monkeypatch):
    settings, expected, years, _ = completed
    restored = checkpoints.restore_completed_horizon(settings, 2030, Carryover(), years, export=True)
    pd.testing.assert_frame_equal(restored.gas_raw, expected.gas_raw)
    assert restored.gas_profile_sources == {"FR|ocgt": 2030}
    for function in ("read_selection", "build_horizon", "solve_horizon", "write_results"):
        monkeypatch.setattr(run_cep, function, lambda *a, **kw: pytest.fail("Completed horizon was recomputed"))
    args = SimpleNamespace(horizons=[2030], prepare_only=False, export=True, export_weather_years=years)
    run_cep.run(settings, args)


@pytest.mark.parametrize("audit_passes", [True, False])
def test_site_review_completion_stays_in_manifest_and_requires_audit(completed, tmp_path, monkeypatch, audit_passes):
    import sys
    import planning.audit_cep_export as audit
    import planning.production as production

    settings, _, _, _ = completed
    settings["horizons"] = [2030]
    settings["targets"]["site_limited_lower_bounds"] = []
    directory, revision = tmp_path / "run", tmp_path / "before_review"
    directory.mkdir()
    revision.mkdir()
    config = directory / "config.yaml"
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    shutil.copyfile(config, revision / "config.yaml")
    original = {"config": str(config), "config_sha256": checkpoints.digest(config),
                "source_sha256": {}, "fcuc_config_sha256": {}, "python": sys.executable}
    write_json(directory / "manifest.json", original)
    shutil.copyfile(directory / "manifest.json", revision / "manifest.json")
    write_json(directory / "state.json", {"status": "failed", "stages": {"solve_export": {"status": "failed"}}})
    target = output_dir(settings, 2030)
    write_json(revision / "review.json", {
        "original_manifest_sha256": checkpoints.digest(revision / "manifest.json"),
        "original_config_sha256": original["config_sha256"],
        "result_sha256": {str(target / "objective.json"): checkpoints.digest(target / "objective.json")}})
    bands = pd.DataFrame([dict(model_country="NI", carrier="offwind", nt_mw=500.)])
    bands.to_csv(target / "bands.csv", index=False)
    for name in ("lines", "res_cells"):
        pd.DataFrame(columns=["unused"]).to_csv(target / f"{name}.csv", index=False)
    pd.DataFrame(columns=["carrier", "eu_total_mw"]).to_csv(target / "inputs/eu_totals.csv", index=False)
    write_json(target / "inputs/inputs_summary.json", {})
    monkeypatch.setattr(production, "source_pins", lambda: {})
    effective = pd.DataFrame([dict(carrier="offwind", eu_total_mw=0.)])
    monkeypatch.setattr(audit, "reviewed_capacity_targets", lambda *args: (bands, effective))
    monkeypatch.setattr(audit, "exported_capacity_totals", lambda *args: {"offwind": 0.})
    monkeypatch.setattr(run_cep, "next_carryover", lambda *args: Carryover())

    def finish_review(settings, year, *args):
        if not audit_passes:
            raise RuntimeError("export audit rejected")
        write_json(checkpoints.checkpoint_path(settings, year), {"audit_status": "passed"})

    monkeypatch.setattr(checkpoints, "save_completed_horizon", finish_review)
    exceptions = [dict(target_year=2030, model_country="NI", carrier="offwind")]
    if audit_passes:
        checkpoint = checkpoints.complete_export_after_site_review(directory, exceptions, revision, reviewed_source_files=[])
        assert checkpoint.is_file()
    else:
        with pytest.raises(RuntimeError, match="export audit rejected"):
            checkpoints.complete_export_after_site_review(directory, exceptions, revision, reviewed_source_files=[])
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    production.verify_manifest(manifest)
    review = manifest["site_policy_review"]["payload"]
    assert review["optimization_repeated"] is False
    assert review["status"] == ("export_audit_passed" if audit_passes else "policy_admitted_pending_export_audit")
    assert ("completion" in review) == audit_passes
    assert not (revision / "accepted_policy.json").exists()
    assert not (revision / "completion.json").exists()


@pytest.mark.parametrize("changed", ["export", "config", "carryover", "previous", "export_years"])
def test_completed_horizon_rejects_changed_artifacts_or_path(completed, changed):
    settings, _, years, exported = completed
    previous = Carryover()
    if changed == "export":
        exported.write_bytes(b"changed export")
    elif changed == "config":
        from pathlib import Path
        Path(settings["config_path"]).write_text("different configuration")
    elif changed == "carryover":
        path = checkpoints.checkpoint_path(settings, 2030)
        record = json.loads(path.read_text())
        record["carryover"]["gas_profile_sources"] = {"FR|ocgt": 2040}
        write_json(path, record)
    elif changed == "previous":
        previous.gas_profile_sources = {"FR|ocgt": 2025}
    else:
        years = [1996]
    with pytest.raises(RuntimeError, match="Completed horizon"):
        checkpoints.restore_completed_horizon(settings, 2030, previous, years, export=True)


@pytest.mark.parametrize("operation", ["restore", "import", "relocated_import"])
def test_legacy_completed_horizon_cannot_bypass_invalidated_otero_metadata(completed, tmp_path, operation):
    from planning.common import year_path
    from planning.tests.test_otero_weather import full_inputs
    from planning.weather_years import write_otero_selection

    settings, _, years, _ = completed
    settings["weather_years"].update(method="otero22", years=[2000, 2001])
    settings["weather_years"]["otero"].update(region=["A"], percentile=.5)
    write_otero_selection(settings, 2030, *full_inputs(), tmp_path)
    selection = year_path(settings, "weather_years.selection_csv", 2030)
    Path(settings["config_path"]).write_text(yaml.safe_dump(settings), encoding="utf-8")
    record_path = checkpoints.checkpoint_path(settings, 2030)
    record = json.loads(record_path.read_text())
    record["config_sha256"] = checkpoints.digest(settings["config_path"])
    # Legacy audits bound the CSV but did not bind its JSON provenance.
    record["checked_files"][str(selection.resolve())] = checkpoints.digest(selection)
    write_json(record_path, record)
    branch = predecessor_branch(settings)
    metadata_path = selection.with_suffix(".json")
    if operation == "relocated_import":
        destination = tmp_path / "relocated"
        for original in [*map(Path, record["checked_files"]), metadata_path]:
            target = destination / original.relative_to(tmp_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
        branch["production"]["predecessor"]["path_mappings"] = [
            {"source": str(tmp_path), "destination": str(destination)}]
        metadata_path = destination / metadata_path.relative_to(tmp_path)
    metadata = json.loads(metadata_path.read_text())
    metadata["invalidated_reason"] = "PECD leap-year shift"
    write_json(metadata_path, metadata)
    with pytest.raises(ValueError, match="Invalidated Otero selection.*PECD leap-year shift"):
        if operation == "restore":
            checkpoints.restore_completed_horizon(settings, 2030, Carryover(), years, export=True)
        else:
            checkpoints.import_predecessor(branch, 2040, years)


def test_next_carryover_tracks_only_built_gas_and_original_profile_source():
    result = solve_horizon(toy_inputs(), configuration())
    result.gas = pd.DataFrame([
        dict(bus_id="A", model_country="FR", carrier="ocgt", added_mw=700.),
        dict(bus_id="A", model_country="DE", carrier="ccgt", added_mw=0.),
    ])
    context = SimpleNamespace(year=2040, bus_map=pd.DataFrame({"bus_id_red": ["A"], "bus_id": ["rawA"]}),
        diagnostics={"thermal_availability": {"model": "empirical_full_forced_outages_with_priority_maintenance",
                                             "gas_profile_sources": {"FR|ocgt": 2030}}})
    carry = run_cep.next_carryover(Carryover(), context, result,
                                  pd.DataFrame(columns=["cell_id", "added_mw"]))
    assert carry.gas_profile_sources == {"FR|ocgt": 2030}
    assert carry.gas_raw.added_mw.sum() == 700.


def predecessor_branch(settings):
    from copy import deepcopy
    branch = deepcopy(settings)
    branch["horizons"] = [2040]
    branch["production"]["predecessor"] = {
        "year": 2030, "checkpoint": str(checkpoints.checkpoint_path(settings, 2030)),
        "config": settings["config_path"],
    }
    branch["config_path"] = str(Path(settings["config_path"]).with_name("stage2040.yaml"))
    branch["thermal_outages"]["maintenance"]["run_dir"] = "new_2030_schedule"
    return branch


def test_predecessor_import_preserves_2030_capacity_under_new_maintenance_config(completed, monkeypatch):
    settings, expected, years, _ = completed
    branch = predecessor_branch(settings)
    original_config = Path(settings["config_path"]).read_bytes()
    original_checkpoint = checkpoints.checkpoint_path(settings, 2030).read_bytes()
    restored, report = checkpoints.initial_carryover(branch, [2040], years)
    for field in checkpoints.TABLE_FIELDS:
        pd.testing.assert_frame_equal(getattr(restored, field), getattr(expected, field))
    assert restored.synthetic_inertia_mws == expected.synthetic_inertia_mws
    assert restored.gas_profile_sources == expected.gas_profile_sources
    assert report["status"] == "verified" and report["year"] == 2030
    seen = []
    monkeypatch.setattr(run_cep, "read_selection", lambda *_: pd.DataFrame({"weather_year": [1996], "weight": [1.]}))

    def build(config, year, selection, carry):
        seen.append((year, carry.gas_raw.added_mw.sum()))
        return SimpleNamespace(validate=lambda: None), None

    monkeypatch.setattr(run_cep, "build_horizon", build)
    monkeypatch.setattr(run_cep, "write_inputs_summary", lambda *_: None)
    run_cep.run(branch, SimpleNamespace(horizons=None, prepare_only=True, export=False,
                                       weather_years=None, export_weather_years=years))
    assert seen == [(2040, 700.)]
    assert Path(settings["config_path"]).read_bytes() == original_config
    assert checkpoints.checkpoint_path(settings, 2030).read_bytes() == original_checkpoint


def test_prepare_only_rejects_invalid_inputs_before_writing_summary(completed, monkeypatch):
    settings, _, years, _ = completed
    monkeypatch.setattr(run_cep, "read_selection", lambda *_: pd.DataFrame({"weather_year": [1996], "weight": [1.]}))

    def invalid_inputs():
        raise ValueError("thermal_availability must be in [0,1]")

    monkeypatch.setattr(run_cep, "build_horizon", lambda *_: (SimpleNamespace(validate=invalid_inputs), None))
    monkeypatch.setattr(run_cep, "write_inputs_summary", lambda *_: pytest.fail("Invalid inputs were reported as prepared"))
    monkeypatch.setattr(run_cep, "solve_horizon", lambda *_: pytest.fail("Preparation invoked the solver"))
    with pytest.raises(ValueError, match="thermal_availability"):
        run_cep.run(settings, SimpleNamespace(horizons=[2030], prepare_only=True, export=False,
                                             weather_years=None, export_weather_years=years))


def test_predecessor_relocation_verifies_copied_bytes_and_never_falls_back(completed, tmp_path):
    settings, expected, years, exported = completed
    branch = predecessor_branch(settings)
    record = json.loads(checkpoints.checkpoint_path(settings, 2030).read_text())
    destination = tmp_path / "relocated"
    for original in record["checked_files"]:
        original = Path(original)
        target = destination / original.relative_to(tmp_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
    branch["production"]["predecessor"]["path_mappings"] = [
        {"source": str(tmp_path), "destination": str(destination)}]
    carry, report = checkpoints.import_predecessor(branch, 2040, years)
    pd.testing.assert_frame_equal(carry.gas_raw, expected.gas_raw)
    assert report["verified_artifact_count"] == len(record["checked_files"])
    (destination / exported.relative_to(tmp_path)).write_bytes(b"changed copy")
    with pytest.raises(RuntimeError, match="artifact changed"):
        checkpoints.import_predecessor(branch, 2040, years)
    assert exported.read_bytes() == b"already verified exported bytes"


@pytest.mark.parametrize("changed", ["config", "artifact", "carryover", "previous", "case", "year", "weather"])
def test_predecessor_import_rejects_changed_provenance(completed, changed):
    settings, _, years, exported = completed
    branch = predecessor_branch(settings)
    path = checkpoints.checkpoint_path(settings, 2030)
    record = json.loads(path.read_text())
    if changed == "config":
        Path(settings["config_path"]).write_text("another source")
    elif changed == "artifact":
        exported.write_bytes(b"changed")
    elif changed == "carryover":
        record["carryover"]["gas_raw"]["records"][0]["added_mw"] += 1.
    elif changed == "previous":
        record["previous_carryover_sha256"] = "another path"
    elif changed == "case":
        branch["network_case"] = "another_case"
    elif changed == "year":
        branch["production"]["predecessor"]["year"] = 2025
    else:
        years = [1996]
    write_json(path, record)
    with pytest.raises((RuntimeError, ValueError), match="[Pp]redecessor"):
        checkpoints.import_predecessor(branch, 2040, years)


def test_2040_requires_predecessor_and_2030_rejects_it(completed):
    settings, _, years, _ = completed
    with pytest.raises(ValueError, match="requires production.predecessor"):
        checkpoints.initial_carryover(settings, [2040], years)
    with pytest.raises(ValueError, match="only valid"):
        checkpoints.initial_carryover(predecessor_branch(settings), [2030], years)


def test_predecessor_requires_original_solver_certificate_even_with_matching_checksums(completed):
    settings, _, years, _ = completed
    path = checkpoints.checkpoint_path(settings, 2030)
    record = json.loads(path.read_text())
    objective_path = output_dir(settings, 2030) / "objective.json"
    objective = json.loads(objective_path.read_text())
    objective["status"] = 9
    write_json(objective_path, objective)
    record["checked_files"][str(objective_path)] = checkpoints.digest(objective_path)
    write_json(path, record)
    with pytest.raises(RuntimeError, match="OPTIMAL"):
        checkpoints.import_predecessor(predecessor_branch(settings), 2040, years)


@pytest.mark.parametrize("operation", ["import", "restore"])
def test_legacy_certificate_with_dc_capacity_cannot_be_reused(completed, operation):
    settings, _, years, _ = completed
    checkpoint = checkpoints.checkpoint_path(settings, 2030)
    record = json.loads(checkpoint.read_text())
    bus_path = Path(settings["project_root"]) / f"grid_cep/target_year_2030/{settings['network_case']}/buses.csv"
    buses = pd.read_csv(bus_path)
    buses.loc[buses.bus_id.eq("B"), "dc"] = True
    buses.to_csv(bus_path, index=False)
    # Model an old checkpoint that legitimately pinned this incorrect siting.
    record["checked_files"][str(bus_path)] = checkpoints.digest(bus_path)
    write_json(checkpoint, record)
    with pytest.raises(RuntimeError, match="Capacity on DC terminals"):
        if operation == "import":
            checkpoints.import_predecessor(predecessor_branch(settings), 2040, years)
        else:
            checkpoints.restore_completed_horizon(settings, 2030, Carryover(), years, export=True)


def test_export_eu_total_includes_fixed_gas_without_own_national_band():
    from planning.audit_cep_export import exported_capacity_totals
    bands = pd.DataFrame([dict(model_country="FR", carrier="ccgt", optimal_mw=100.),
                          dict(model_country="CH", carrier="pv", optimal_mw=20.)])
    res = pd.DataFrame([dict(model_country="CH", technology="pv", optimal_mw=20.)])
    gas = pd.DataFrame([dict(model_country="FR", carrier="ccgt", optimal_mw=100.),
                        dict(model_country="CH", carrier="ccgt", optimal_mw=55.),
                        dict(model_country="outside", carrier="ccgt", optimal_mw=900.)])
    bess = pd.DataFrame(columns=["model_country", "optimal_mw"])
    totals = exported_capacity_totals(res, gas, bess, bands)
    assert totals["ccgt"] == 155. and totals["pv"] == 20.


@pytest.mark.parametrize("reverse", [False, True])
def test_checkpoint_sources_ignore_unreviewed_checksum_relocations(tmp_path, reverse):
    from planning.artifacts import _relocated_cep_step
    before, after = ("new", "old") if reverse else ("old", "new")
    step = {"mappings": [], "metadata_changes": [
        {"source": "planning/direct_lp.py", "old_sha256": "old", "new_sha256": "new"},
        {"source": "planning/model.py", "old_sha256": "old", "new_sha256": "new",
         "checkpoint_compatible": False}]}
    value = {"checkpoint_sources": {"direct_lp.py": before, "model.py": before},
             "ordinary_metadata_hash": before}
    result = _relocated_cep_step(value, step, tmp_path, reverse=reverse)
    assert result["ordinary_metadata_hash"] == after
    assert result["checkpoint_sources"] == value["checkpoint_sources"]


@pytest.mark.parametrize("source", ["planning/direct_lp.py", "planning\\direct_lp.py"])
def test_checkpoint_source_review_is_bound_to_exact_module_and_checksum(tmp_path, source):
    from planning.artifacts import _relocated_cep_step
    step = {"mappings": [], "metadata_changes": [
        {"source": source, "old_sha256": "old", "new_sha256": "new", "checkpoint_compatible": True},
        {"source": "another_package/model.py", "old_sha256": "old", "new_sha256": "new",
         "checkpoint_compatible": True}]}
    value = {"checkpoint_sources": {"direct_lp.py": "new", "model.py": "new", "horizon.py": "changed"}}
    result = _relocated_cep_step(value, step, tmp_path, reverse=True)
    assert result["checkpoint_sources"] == {"direct_lp.py": "old", "model.py": "new", "horizon.py": "changed"}
    assert _relocated_cep_step(result, step, tmp_path, reverse=False) == value
    # A later physical edit of the same module is outside the reviewed change.
    changed = {"checkpoint_sources": {"direct_lp.py": "unreviewed-new", "model.py": "new"}}
    assert _relocated_cep_step(changed, step, tmp_path, reverse=True) == changed


def test_reviewed_logging_edit_reuses_checkpoint_but_new_physics_does_not(tmp_path, monkeypatch):
    from planning.benders_checkpoint import CheckpointError
    root = tmp_path / "planning_cep"
    root.mkdir()
    settings = configuration()
    settings.update(project_root=str(tmp_path), data_root=str(tmp_path), config_path=str(root / "config.yaml"))
    settings["network"]["impedance_iterations"]["checkpoint_dir"] = str(root / "checkpoint")
    pins = {name: "original-" + name for name in (
        "solve.py", "model.py", "horizon.py", "direct_lp.py", "primal_quality.py", "scaling.py")}
    monkeypatch.setattr(checkpoints, "digest", lambda path: pins[Path(path).name])
    inputs = toy_inputs()
    original = checkpoints.network_iteration_store(inputs, settings)
    original.save({"iteration": 2})
    old = pins["direct_lp.py"]
    pins["direct_lp.py"] = "reviewed-logging-only"
    (root / "layout.json").write_text(json.dumps({
        "version": 2, "status": "ready", "data_bytes_unchanged": True, "steps": [{
            "mappings": [], "metadata_changes": [{"source": "planning/direct_lp.py",
                "old_sha256": old, "new_sha256": pins["direct_lp.py"], "checkpoint_compatible": True}]}]}))
    restored = checkpoints.network_iteration_store(inputs, settings)
    assert restored.fingerprint == original.fingerprint
    assert restored.load()["iteration"] == 2
    pins["model.py"] = "unreviewed-physical-model-change"
    with pytest.raises(CheckpointError, match="fingerprint"):
        checkpoints.network_iteration_store(inputs, settings).load()
