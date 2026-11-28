from copy import deepcopy
import json
from pathlib import Path

import pytest
import yaml

from planning.run_coupled_cep import Chain, expansion_settings, selected_handoff


def settings(tmp_path):
    return {"project_root": str(tmp_path / "normal"), "data_root": str(tmp_path / "data"),
            "network_case": "case", "output_root": str(tmp_path / "source"),
            "input_root": "{output_root}/inputs", "horizons": [2030, 2040],
            "thermal_outages": {"enabled": True, "seed": 123,
                                "maintenance": {"calendar": "w17_w16", "calendar_year": 2025}},
            "production": {"horizon_checkpoint_dir": "old-checkpoints"}}


def test_2040_uses_new_maintenance_and_keeps_source_inputs(tmp_path):
    base = settings(tmp_path)
    before = deepcopy(base)
    config = {"run_root": str(tmp_path / "chain"), "predecessor": {"year": 2030}}
    handoff = {"thermal_units": "2030/units.csv", "run_dir": "2030/new-maintenance"}
    result = expansion_settings(base, config, handoff)
    assert base == before
    assert result["horizons"] == [2040]
    assert result["input_root"] == str(tmp_path / "source/inputs")
    assert result["output_root"] == str(tmp_path / "chain/expansion2040")
    assert "horizon_checkpoint_dir" not in result["production"]
    assert result["thermal_outages"]["seed"] == 123
    from planning.common import year_path
    assert year_path(result, "thermal_outages.output_dir", 2040) == tmp_path / "source/inputs/2040/availability"
    assert result["thermal_outages"]["maintenance_sources"][2040] == {
        "reference_units_csv": str(Path("2030/new-maintenance/opf_thermal_units.csv")),
        "run_dir": "2030/new-maintenance", "calendar_year": 2030}


def test_requires_unique_audited_2030_handoff():
    candidate = {"year": 2030, "guard": "export_guard", "network_mode": "opf"}
    report = {"maintenance_audit_passed": True, "source_variant": "cep", "candidates": [candidate]}
    assert selected_handoff(report, "export_guard") == candidate
    with pytest.raises(ValueError, match="exactly one"):
        selected_handoff(report, "no_export_guard")
    with pytest.raises(ValueError, match="exactly one"):
        selected_handoff({**report, "candidates": [candidate, candidate]}, "export_guard")
    with pytest.raises(ValueError, match="passed"):
        selected_handoff({**report, "maintenance_audit_passed": False}, "export_guard")


def test_2040_output_can_be_a_sibling_of_2030(tmp_path):
    base = settings(tmp_path)
    output = tmp_path / "fcuc/2040"
    config = {"run_root": str(tmp_path / "fcuc/chain"), "expansion_output_root": str(output),
              "predecessor": {"year": 2030}}
    handoff = {"thermal_units": "2030/units.csv", "run_dir": "2030/maintenance"}
    expanded = expansion_settings(base, config, handoff)
    assert expanded["output_root"] == str(output)
    assert expanded["export_root"] == str(output)


def test_archived_chain_keeps_explicit_availability_root(tmp_path):
    base = settings(tmp_path)
    config = {"run_root": str(tmp_path / "chain"), "predecessor": {"year": 2030},
              "thermal_availability_root": str(tmp_path / "archived_availability")}
    handoff = {"thermal_units": "2030/units.csv", "run_dir": "2030/maintenance"}
    expanded = expansion_settings(base, config, handoff)
    from planning.common import year_path
    assert year_path(expanded, "thermal_outages.output_dir", 2040) == tmp_path / "archived_availability/target_year_2040"


@pytest.mark.parametrize("prepare_weather", [False, True])
def test_chain_orders_handoff_before_2040_and_final_maintenance(tmp_path, monkeypatch, prepare_weather):
    config = {"run_root": str(tmp_path / "chain"), "run_tag": "cep_test",
              "maintenance_input_root": str(tmp_path / "inputs"), "source_config": str(tmp_path / "source.yaml"),
              "static_source_root": str(tmp_path / "static"), "maintenance_repo": str(tmp_path / "maint"),
              "predecessor": {"year": 2030}}
    path = tmp_path / "chain.yaml"
    path.write_text(yaml.safe_dump(config))
    chain = Chain(path)
    chain.config["prepare_weather_selection"] = prepare_weather
    chain.root.mkdir()
    chain.state = {"stages": {}}
    monkeypatch.setattr(chain, "prepare", lambda: None)
    base = settings(tmp_path)
    base["weather_years"] = {"selection_csv": "{input_root}/weather_{year}.csv"}
    monkeypatch.setattr("planning.run_coupled_cep.load_settings", lambda _: base)
    order = []

    def stage(name, command, evidence, **kwargs):
        order.append(name)
        if name == "maintenance2030":
            evidence[0].parent.mkdir(parents=True)
            evidence[0].write_text(json.dumps({"maintenance_audit_passed": True, "source_variant": "cep",
                "candidates": [{"year": 2030, "guard": "export_guard", "network_mode": "opf",
                                "thermal_units": "new-units.csv", "run_dir": "new-maintenance"}]}))
        if name == "expansion2040":
            produced = yaml.safe_load((chain.root / "expansion2040.yaml").read_text())
            assert produced["thermal_outages"]["maintenance_sources"][2040]["run_dir"] == "new-maintenance"
        if name == "prepare2040":
            assert str(chain.production_dir / "config.yaml") in command
            assert command[command.index("--years") + 1] == "2040"

    monkeypatch.setattr(chain, "_stage", stage)
    chain.execute()
    assert order == (["maintenance2030"] + (["weather2040"] if prepare_weather else [])
                     + ["freeze2030", "expansion2040", "prepare2040", "maintenance2040"])
    assert chain.state["status"] == "complete"


def test_completed_stage_rejects_changed_evidence(tmp_path):
    config = {"run_root": str(tmp_path / "chain"), "run_tag": "cep_test",
              "maintenance_input_root": str(tmp_path / "inputs"), "source_config": str(tmp_path / "source.yaml")}
    path = tmp_path / "chain.yaml"
    path.write_text(yaml.safe_dump(config))
    chain = Chain(path)
    chain.state = {"stages": {"stage": {"command": ["command"], "status": "complete",
                                        "evidence": {str(tmp_path / "missing"): "hash"}}}}
    with pytest.raises(RuntimeError, match="evidence changed"):
        chain._stage("stage", ["command"], [])


def test_handoff_cannot_cross_paper_resolutions():
    report = {"maintenance_audit_passed": True, "source_variant": "cep", "candidates": [
        {"year": 2030, "guard": "export_guard", "network_mode": "opf",
         "network_case": "res_ward_without_A3_128k"}]}
    with pytest.raises(ValueError, match="different network"):
        selected_handoff(report, "export_guard", "res_ward_without_A3_256k")


@pytest.mark.parametrize("budget", [128, 256])
def test_paper_chain_binds_exact_2030_run_and_keeps_2040_inputs_on_share(budget):
    from planning.common import load_settings, year_path, variant_timeseries_root, network_expansion
    config = Path(__file__).resolve().parents[1] / "configs" / f"cep_maintenance_paper_k{budget}.yaml"
    chain = Chain(config)
    base = load_settings(chain.planning_source)
    expected_run = Path(base["output_root"]) / "run"
    assert chain.source == (expected_run / "config.yaml").resolve()
    assert Path(chain.config["predecessor"]["checkpoint"]) == expected_run / "completed_horizons/target_year_2030.json"
    handoff = {"run_dir": "audited2030", "thermal_units": "audited2030/units.csv"}
    result = expansion_settings(base, chain.config, handoff)
    assert result["horizons"] == [2040]
    assert result["network_case"] == f"res_ward_without_A3_{budget}k"
    assert network_expansion(result, 2040)["enabled"]
    assert year_path(result, "thermal_outages.output_dir", 2040).is_relative_to(year_path(base, "input_root"))
    assert variant_timeseries_root(result).is_relative_to(Path(result["output_root"]))
    assert result["thermal_outages"]["maintenance_sources"][2040]["calendar_year"] == 2030


def test_fcuc_chain_uses_fresh_network_run_and_preserves_archived_explicit_config(tmp_path):
    from planning.common import load_settings, output_dir
    config = Path(__file__).resolve().parents[1] / "configs/cep_maintenance_paper_k128.yaml"
    chain = Chain(config)
    settings = load_settings(config)
    run = output_dir(settings) / "run"
    assert chain.source == (run / "config.yaml").resolve()
    assert chain.config["predecessor"] == {"year": 2030, "config": str(run / "config.yaml"),
        "checkpoint": str(run / "completed_horizons/target_year_2030.json")}
    assert not chain.root.is_relative_to(output_dir(settings))
    assert chain.config["prepare_weather_selection"] is True

    # Frozen standalone configs carry relocation mappings and exact old hashes.
    # Loading them must never substitute current defaults or a newer checkpoint.
    explicit = deepcopy(chain.config)
    explicit["source_config"] = str(tmp_path / "old_run/config.yaml")
    explicit["predecessor"] = {"year": 2030, "checkpoint_sha256": "original-hash",
                               "path_mappings": [{"source": "old", "destination": "archive"}]}
    frozen = tmp_path / "frozen.yaml"
    frozen.write_text(yaml.safe_dump(explicit), encoding="utf-8")
    legacy = Chain(frozen)
    assert legacy.source == (tmp_path / "old_run/config.yaml").resolve()
    assert legacy.config == explicit


@pytest.mark.parametrize("run_name,horizons", [(None, [2030]), ("run", [2030, 2040]), ("../run", [2030])])
def test_integrated_chain_requires_an_exact_2030_run(tmp_path, run_name, horizons):
    config = settings(tmp_path)
    config["production"]["run_name"] = run_name
    config["horizons"] = horizons
    config["coupling"] = {"run_root": str(tmp_path / "chain")}
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="production.run_name"):
        Chain(path)


def test_chain_can_use_reserved_project_results_but_cannot_overlap_inputs_or_exports(tmp_path):
    base = settings(tmp_path)
    project = tmp_path / "opf"
    base.update(project_root=str(project), output_root=str(project / "planning_cep/source"),
                export_root=str(project / "planning_cep/source"), input_root=str(project / "planning_cep/inputs"))
    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump(base))
    config = {"source_config": str(source), "run_tag": "cep_test", "predecessor": {"year": 2030},
              "run_root": str(project / "planning_cep/chain"), "maintenance_input_root": str(tmp_path / "staging"),
              "static_source_root": str(tmp_path / "static"), "maintenance_repo": str(tmp_path / "maint")}
    path = tmp_path / "chain.yaml"
    path.write_text(yaml.safe_dump(config))
    chain = Chain(path)
    chain._initialize()
    assert chain.state_path.is_file()
    for blocked in (chain.inputs, chain.inputs / "expansion2040"):
        config["expansion_output_root"] = str(blocked)
        path.write_text(yaml.safe_dump(config))
        with pytest.raises(ValueError, match="must be separate"):
            Chain(path)._initialize()
    config.pop("expansion_output_root")
    for blocked in (project, project / "grid", project / "planning_cep", project / "planning_cep/inputs/new",
                    project / "planning_cep/source", project / "planning_cep/source/child"):
        config["run_root"] = str(blocked)
        path.write_text(yaml.safe_dump(config))
        with pytest.raises(ValueError, match="overlap"):
            Chain(path)._initialize()


def test_integrated_chain_pins_inherited_coupling_settings(tmp_path):
    base = settings(tmp_path)
    base.update(horizons=[2030], export_root=base["output_root"])
    base["production"]["run_name"] = "cep_test_2030"
    base["coupling"] = {"run_root": str(tmp_path / "chain"), "run_tag": "cep_test",
                        "maintenance_input_root": str(tmp_path / "staging"),
                        "static_source_root": str(tmp_path / "static"), "maintenance_repo": str(tmp_path / "maint")}
    parent = tmp_path / "base.yaml"
    parent.write_text(yaml.safe_dump(base))
    study = tmp_path / "study.yaml"
    study.write_text("extends: base.yaml\n")
    chain = Chain(study)
    chain.source.parent.mkdir(parents=True)
    chain.source.write_text(yaml.safe_dump(base))
    chain._initialize()
    base["coupling"]["guard"] = "no_export_guard"
    parent.write_text(yaml.safe_dump(base))
    with pytest.raises(ValueError, match="configuration changed"):
        Chain(study)._initialize()
