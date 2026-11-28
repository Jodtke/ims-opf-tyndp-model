"""The paper cases must not inherit FCUC spatial inputs or a sibling's outputs."""

from pathlib import Path

import pytest

from tyndp_common.settings import MAINTENANCE_INPUT_ROOT, PROJECT_ROOT, RESULTS_ROOT, root_variables

from planning.common import format_path, load_settings, network_expansion, tyndp_project_policy, year_path
from planning.thermal_availability import maintenance_settings


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("budget", [128, 256])
def test_paper_stage_uses_matching_maintenance_and_spatial_inputs(budget):
    settings = load_settings(CONFIGS / f"cep_maintenance_paper_k{budget}.yaml")
    case = f"res_ward_without_A3_{budget}k"
    assert settings["network_case"] == case
    assert settings["horizons"] == [2030]
    assert year_path(settings, "output_root").parts[-2:] == (f"paper{budget}", "2030")
    assert year_path(settings, "input_root").parts[-2:] == ("inputs", f"paper{budget}")
    assert year_path(settings, "coupling.expansion_output_root").parts[-2:] == (f"paper{budget}", "2040")
    assert settings["thermal_parameter_imputation"]["countries"] == ["CH", "NO", "SE", "FR"]
    assert settings["production"]["run_name"] == f"cep_paper_k{budget}_2030" + ("_daily" if budget == 256 else "")
    assert year_path(settings, "project_root") == MAINTENANCE_INPUT_ROOT
    assert year_path(settings, "grid_dir", 2030).name == case
    assert year_path(settings, "res.cells_dir", 2030).parts[-3:] == (
        case, "res_wdpa", "res_bus_cap_preprocessed")
    assert year_path(settings, "normal.timeseries_root").parent == year_path(settings, "input_root")
    assert year_path(settings, "normal.hydro_equivalent_units_path", 2030).parent == year_path(settings, "input_root") / "2030"
    assert year_path(settings, "normal.electrolyser_root") == PROJECT_ROOT / "electrolyser"

    maintenance = maintenance_settings(settings, 2030)
    run = year_path(maintenance, "thermal_outages.maintenance.run_dir", 2030)
    fleet = year_path(maintenance, "thermal_outages.reference_units_csv", 2030)
    assert run == Path(root_variables()[f"IMS_2025_K{budget}"])
    assert fleet == run / "opf_thermal_units.csv"
    assert maintenance["thermal_outages"]["maintenance"]["calendar_year"] == 2025
    assert maintenance["thermal_outages"]["maintenance"]["calendar"] == "w17_w16"
    # Advancing the planning horizon alone must never reuse the 2025 schedule.
    with pytest.raises(ValueError, match="maintenance source.*2040"):
        maintenance_settings(settings, 2040)

    assert network_expansion(settings, 2030)["enabled"] is False
    assert tyndp_project_policy(settings, 2030) == {"mode": "all"}
    policy = tyndp_project_policy(settings, 2040)
    assert policy["mode"] == "committed" and policy["after_year"] == 2030
    assert policy["statuses"] == ["under_construction"]
    assert network_expansion(settings, 2040)["enabled"] is True
    assert "network/grid/raw/2040" in format_path(
        policy["raw_network_dir"], settings, year=2040).as_posix()
    assert settings["network"]["s_max_pu"] == .7
    assert settings["time"]["calendar"] == "w17_w16"
    assert settings["time"]["block_hours"] == (24 if budget == 256 else 3)
    exceptions = settings["targets"]["site_limited_lower_bounds"]
    assert {"target_year": 2030, "model_country": "NL", "carrier": "onwind"} in exceptions
    assert ({"target_year": 2030, "model_country": "BE", "carrier": "onwind"} in exceptions) == (budget == 256)
    assert ({"target_year": 2030, "model_country": "DK", "carrier": "onwind"} in exceptions) == (budget == 256)
    assert {"target_year": 2030, "model_country": "NI", "carrier": "offwind"} in exceptions
    assert settings["targets"]["fix_eu_total"] is True
    assert settings["targets"]["band"] == .05


def test_paper_studies_have_disjoint_generated_inputs_and_outputs():
    cases = [load_settings(CONFIGS / f"cep_maintenance_paper_k{k}.yaml") for k in (128, 256)]
    for key in ("input_root", "normal.timeseries_root", "normal.hydro_equivalent_units_path",
                "output_root", "export_root", "export_timeseries_root",
                "thermal_outages.output_dir"):
        paths = [year_path(settings, key, 2030) for settings in cases]
        assert paths[0] != paths[1]
        assert not paths[0].is_relative_to(paths[1])
        assert not paths[1].is_relative_to(paths[0])
    for settings in cases:
        assert year_path(settings, "export_timeseries_root").is_relative_to(
            year_path(settings, "output_root"))


@pytest.mark.parametrize("name", ["cep_maintenance_paper_k128", "cep_maintenance_paper_k256"])
def test_production_results_exports_and_logs_use_results_root(name):
    from planning.common import export_project_root, output_dir, variant_domain_dir, variant_timeseries_root
    settings = load_settings(CONFIGS / f"{name}.yaml")
    share = RESULTS_ROOT / "planning"
    results = output_dir(settings)
    assert results.is_relative_to(share)
    assert export_project_root(settings) == (results / "model" if settings.get("storage_layout") == "compact" else results)
    if settings.get("storage_layout") == "compact":
        assert output_dir(settings, 2030) == results / "results"
        assert variant_timeseries_root(settings) == results / "timeseries"
    assert variant_timeseries_root(settings).is_relative_to(results)
    for domain in ("grid", "powerplants", "renewables", "bess", "electrolyser"):
        assert variant_domain_dir(settings, domain, 2030).is_relative_to(results)
    assert year_path(settings, "benders.log_dir", 2030).is_relative_to(results)


@pytest.mark.parametrize("budget", [128, 256])
def test_paper_loader_and_export_reader_use_same_exogenous_roots(budget, tmp_path):
    import json
    from planning.inputs import fcruc_loader
    from planning.production import local_fcuc_configs
    settings = load_settings(CONFIGS / f"cep_maintenance_paper_k{budget}.yaml")
    if not (Path(settings["fc_ruc_src"]) / "fc_ruc_dcopf").is_dir():
        pytest.skip("Set PAPER_FCUC_REPO to run the external reader integration test.")
    # Constructing the real reader config performs no model solve or data load.
    config = fcruc_loader(settings, 2030, [1982]).config
    assert config.resolved_powerplants_root == year_path(settings, "normal.powerplants_root", 2030)
    assert config.resolved_thermal_parameters_path == year_path(settings, "targets.thermal_parameters_csv", 2030)
    assert config.resolved_electrolyser_root == year_path(settings, "normal.electrolyser_root", 2030)
    assert config.resolved_hydro_equivalent_units_path == year_path(settings, "normal.hydro_equivalent_units_path", 2030)
    template = tmp_path / "template.json"
    template.write_text(json.dumps({"project_root": "wrong_fcuc_root",
                                    "thermal_parameters_path": "wrong_normal_parameters.csv"}))
    payloads, _ = local_fcuc_configs(settings, {2030: template}, tmp_path / "run")
    payload = payloads["2030"]
    assert "thermal_parameters_path" not in payload  # Read the exported, imputed table.
    assert Path(payload["project_root"]) == config.project_root
    assert Path(payload["hydro_equivalent_units_path"]) == config.resolved_hydro_equivalent_units_path
    assert Path(payload["country_reductions"]) == config.country_reductions

@pytest.mark.parametrize("budget", [128, 256])
def test_spatial_preparation_uses_same_grid_for_hourly_data_and_hydro(budget, monkeypatch):
    import sys
    from planning import prepare_spatial_inputs
    from planning.inputs import fcruc_loader

    path = CONFIGS / f"cep_maintenance_paper_k{budget}.yaml"
    settings = load_settings(path)
    if not (Path(settings["fc_ruc_src"]) / "fc_ruc_dcopf").is_dir():
        pytest.skip("Set PAPER_FCUC_REPO to test the spatial-input bridge.")
    fcruc_loader(settings, 2030, [1982])
    import fc_ruc_dcopf

    commands, hydro_calls = [], []
    monkeypatch.setattr(sys, "argv", ["prepare_spatial_inputs", "--config", str(path)])
    monkeypatch.setattr(prepare_spatial_inputs.subprocess, "run", lambda argv, check: commands.append(argv))
    monkeypatch.setattr(fc_ruc_dcopf, "build_hydro_equivalent_units", lambda **kw: hydro_calls.append(kw))
    prepare_spatial_inputs.main()

    command, = commands
    assert command[command.index("--network-cases") + 1] == settings["network_case"]
    assert Path(command[command.index("--output-root") + 1]) == year_path(settings, "normal.timeseries_root")
    for year, kwargs in zip((2030, 2040), hydro_calls, strict=True):
        assert kwargs["target_year"] == year and kwargs["network_case"] == settings["network_case"]
        assert kwargs["bus_map_path"] == year_path(settings, "grid_dir", year) / "bus_map.csv"
        assert kwargs["output_path"] == year_path(settings, "normal.hydro_equivalent_units_path", year)
