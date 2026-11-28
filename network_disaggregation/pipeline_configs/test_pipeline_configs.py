from __future__ import annotations

import argparse
import json
import re
from pathlib import Path, PureWindowsPath

import pytest
import yaml

from grid.pipeline_config import (
    MAINTENANCE_BUDGETS,
    MAINTENANCE_YEARS,
    REPO_ROOT,
    build_grid_config,
    build_maintenance_configs,
    config_to_argv,
    main,
    network_case_references,
    normalize_cli_config_keys,
    parse_cli_yaml_args,
    resolve_path,
)
from grid.pipeline_config import load_yaml_like as load_yaml_config
from grid.run_requested_pipeline import REQUIRED_GRID_FILES, Pipeline
from tyndp_common import settings

REMOVED_KEYS = {
    "allocation_method",
    "allocation_variant",
    "market_zone_bus_shares_csv",
    "bidding_zones_geojson",
    "market_zone_fallback",
    "spatial_mode",
}
REMOVED_TOKENS = ("capped_delta", "market_zone", "input_capped_delta", "input_market_zone")
MAINTENANCE_FILES = {f"{domain}_2030.yaml" for domain in ("load", "res", "hydro", "dsr", "bess", "powerplants", "ntc")}
ATLITE_CASE = "corine_luisa_wdpa_onoff_acdc"
TEMPLATE_DIRECTORIES = {
    "bess",
    "dsr",
    "electrolyser",
    "grid",
    "hydro",
    "load",
    "pipeline_configs",
    "powerplants",
    "renewables",
    "transmission",
    "weather_raster_profiles",
}


def _keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return {str(key) for key in value} | {key for item in value.values() for key in _keys(item)}
    if isinstance(value, list):
        return {key for item in value for key in _keys(item)}
    return set()


def _assert_single_variant(destination: Path, case: str) -> None:
    for path in destination.glob("*.yaml"):
        text = path.read_text(encoding="utf-8")
        config = yaml.safe_load(text)
        assert "extends" not in config, path
        assert network_case_references(text) == {case}, path
        assert "fcrucopf\\" not in text and "fcrucopf/" not in text, path
        assert not _keys(config) & REMOVED_KEYS, path
        for token in REMOVED_TOKENS:
            assert token not in text, (path, token)


def test_cli_yaml_keeps_types_and_explicit_overrides(tmp_path):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--countries", nargs="+")
    parser.add_argument("--resume", action="store_true")
    config = tmp_path / "case.yaml"
    config.write_text("workers: 4\ncountries: [DE, FR]\nresume: true\n", encoding="utf-8")
    args = parse_cli_yaml_args(parser, ["--config", str(config), "--workers", "2"])
    assert args.workers == 2
    assert args.countries == ["DE", "FR"]
    assert args.resume is True


def test_cli_yaml_mapping_values_are_explicit_and_key_collisions_fail():
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", nargs="+")
    parser.add_argument("--workers", type=int)
    mapping = {"depth": {"PT": 100, "ES": 200}}
    assert config_to_argv(mapping, parser, mapping_lists=True) == ["--depth", "PT=100", "ES=200"]
    assert config_to_argv(mapping, parser) == ["--depth", "{'PT': 100, 'ES': 200}"]
    with pytest.raises(SystemExit, match="expects a single value"):
        config_to_argv({"workers": {"DE": 4}}, parser, mapping_lists=True)
    with pytest.raises(SystemExit, match="duplicate config key"):
        normalize_cli_config_keys({"max-depth": 100, "max_depth": 200})
    with pytest.raises(SystemExit, match="unknown config key"):
        config_to_argv({"unknown": 1}, parser)


def test_config_inheritance_merges_each_branch_without_mutating_parents(tmp_path):
    (tmp_path / "base.yaml").write_text("nested: {a: 1, b: 2}\nitems: [1, 2]\n", encoding="utf-8")
    (tmp_path / "left.yaml").write_text("extends: base.yaml\nnested: {a: 3}\n", encoding="utf-8")
    (tmp_path / "right.yaml").write_text("extends: base.yaml\nnested: {b: 4}\n", encoding="utf-8")
    child = tmp_path / "child.yaml"
    child.write_text("extends: [left.yaml, right.yaml]\nnested: {c: 5}\nitems: [3]\n", encoding="utf-8")
    assert load_yaml_config(child) == {"nested": {"a": 1, "b": 4, "c": 5}, "items": [3]}
    assert load_yaml_config(tmp_path / "base.yaml") == {"nested": {"a": 1, "b": 2}, "items": [1, 2]}


def test_config_rejects_circular_inheritance(tmp_path):
    path = tmp_path / "cycle.yaml"
    path.write_text("extends: cycle.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Circular YAML"):
        load_yaml_config(path)


@pytest.mark.parametrize(
    "content, message",
    [
        ("[not, a, mapping]", "must be a mapping"),
        ("extends: [false]", "non-empty filenames"),
        ("k_total: 128\nk_total: 256", "Duplicate YAML key"),
        ("nested: {a: 1, a: 2}", "Duplicate YAML key"),
    ],
)
def test_config_rejects_ambiguous_settings(tmp_path, content, message):
    path = tmp_path / "invalid.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_yaml_config(path)


def test_config_preserves_quoted_hashes_and_supports_yaml_merges(tmp_path):
    path = tmp_path / "quoted.yaml"
    path.write_text(
        "defaults: &defaults {a: 1, b: 2}\nchild: {<<: *defaults, a: 3}\npath: 'D:\\study#1\\opf' # comment\n",
        encoding="utf-8",
    )
    config = load_yaml_config(path)
    assert config["child"] == {"a": 3, "b": 2}
    assert config["path"] == r"D:\study#1\opf"


def test_config_expands_data_root_variables_in_strings_only(tmp_path):
    (tmp_path / "base.yaml").write_text("data: '${DATA_ROOT}\\raw'\n", encoding="utf-8")
    path = tmp_path / "child.yaml"
    path.write_text(
        "extends: base.yaml\n"
        "network_dir: '${PROJECT_ROOT}\\grid'\n"
        "masks: ['${PROJECT_ROOT}\\datashapes\\europe.geojson']\n"
        "absolute: 'D:\\study\\opf'\n"
        "pattern: 'target_year_{target_year}'\n"
        "year: 2030\n",
        encoding="utf-8",
    )
    variables = settings.root_variables(PureWindowsPath(r"D:\study"))
    assert load_yaml_config(path, variables=variables) == {
        "data": r"D:\study\raw",
        "network_dir": r"D:\study\network\grid",
        "masks": [r"D:\study\network\datashapes\europe.geojson"],
        "absolute": r"D:\study\opf",
        "pattern": "target_year_{target_year}",
        "year": 2030,
    }
    default = load_yaml_config(path)
    assert Path(default["network_dir"]) == settings.PROJECT_ROOT / "grid"
    assert Path(default["data"]) == settings.RAW_DATA_ROOT


def test_config_rejects_unknown_root_variables(tmp_path):
    path = tmp_path / "unknown.yaml"
    path.write_text("path: '${OTHER_ROOT}\\x'\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config variable"):
        load_yaml_config(path)


def test_tracked_configs_name_the_data_root_only_through_variables():
    templates = sorted(
        path
        for pattern in ("*/*.yaml", "*/*/*.yaml")
        for path in REPO_ROOT.glob(pattern)
        if path.parts[len(REPO_ROOT.parts)] in TEMPLATE_DIRECTORIES
    )
    assert templates
    for path in templates:
        for value in path.read_text(encoding="utf-8").splitlines():
            assert not re.match(r"^\s*\w+:\s*['\"]?(?:[A-Za-z]:[/\\]|\\\\)", value), path



def test_config_paths_support_native_absolute_and_both_relative_separators(tmp_path):
    expected = (tmp_path / "nested" / "input.csv").resolve()
    for value in ("nested/input.csv", r"nested\input.csv", expected):
        assert resolve_path(value, base_dir=tmp_path) == expected
    assert resolve_path(None) is None


def test_generated_maintenance_configs_are_self_contained(tmp_path):
    project = tmp_path / "project" / "opf"
    downstream = tmp_path / "maintenance" / "input"
    weather_root = tmp_path / "profiles" / "corrected_case"
    destination = build_maintenance_configs(
        project,
        2030,
        "res_ward",
        tmp_path / "configs",
        k_total=128,
        downstream_root=downstream,
        weather_root=weather_root,
    )
    assert destination == tmp_path / "configs" / "maintenance" / "2030" / "128k" / "res_ward"
    assert {path.name for path in destination.glob("*.yaml")} == MAINTENANCE_FILES
    _assert_single_variant(destination, "res_ward_without_A3_128k")

    downstream = downstream.resolve()
    load = yaml.safe_load((destination / "load_2030.yaml").read_text())
    assert Path(load["network_dir"]) == downstream / "grid" / "target_year_2030" / "res_ward_without_A3_128k"
    assert Path(load["output_dir"]).is_relative_to(downstream / "load")
    assert Path(load["nuts3_geojson"]).is_relative_to(project.resolve())

    res = yaml.safe_load((destination / "res_2030.yaml").read_text())
    assert Path(res["project_root"]) == downstream
    assert Path(res["atlite_base_dir"]) == weather_root.resolve().parent
    assert res["atlite_cases"] == [weather_root.name]

    hydro = yaml.safe_load((destination / "hydro_2030.yaml").read_text())["common"]
    assert Path(hydro["output_dir"]).is_relative_to(downstream / "hydro" / "target_year_2030")
    assert Path(hydro["audit_dir"]) == downstream / "audit" / "hydro" / "2030" / "k128"
    assert Path(hydro["hydro_dir"]).is_relative_to(project.resolve())

    powerplants = yaml.safe_load((destination / "powerplants_2030.yaml").read_text())
    assert powerplants["steps"] == ["thermal", "other_nonres", "other_res", "other_availability"]
    assert Path(powerplants["project_root"]) == downstream
    assert Path(powerplants["maintenance_input_root"]) == downstream
    assert powerplants["weekly_availability_method"] == "specific_timestamp"
    assert "output_project_root" not in powerplants

    bess = yaml.safe_load((destination / "bess_2030.yaml").read_text())
    assert "output_project_root" not in bess
    assert Path(bess["load_shares_csv"]).is_relative_to(downstream / "load")

    ntc = yaml.safe_load((destination / "ntc_2030.yaml").read_text())
    assert Path(ntc["output_dir"]).is_relative_to(downstream / "transmission")


def test_maintenance_configs_default_to_sibling_maintenance_input_root(tmp_path):
    project = tmp_path / "data" / "network"
    destination = build_maintenance_configs(project, 2040, "hybrid_spectral", tmp_path / "configs", k_total=256)
    expected_root = (tmp_path / "data" / "inputs/paper").resolve()
    _assert_single_variant(destination, "hybrid_spectral_without_A3_256k")
    bess = yaml.safe_load((destination / "bess_2040.yaml").read_text())
    assert Path(bess["project_root"]) == expected_root
    assert Path(bess["network_dir"]) == expected_root / "grid" / "target_year_2040" / "hybrid_spectral_without_A3_256k"
    res = yaml.safe_load((destination / "res_2040.yaml").read_text())
    assert Path(res["atlite_base_dir"]) == project.resolve() / "renewables" / "atlite_copy"
    assert res["atlite_cases"] == [ATLITE_CASE]


@pytest.mark.parametrize("k_total", [128, 256])
def test_maintenance_2025_configs_build_the_actual_2025_spatial_basis(tmp_path, k_total):
    project = tmp_path / "data" / "network"
    downstream = (tmp_path / "data" / "inputs/paper").resolve()
    case = f"electrical_spectral_dc_effective_reactance_without_A3_{k_total}k"
    destination = build_maintenance_configs(project, 2025, "electrical_spectral", tmp_path / "configs", k_total=k_total)
    assert {path.name for path in destination.glob("*.yaml")} == {"load_2025.yaml", "res_2025.yaml"}
    _assert_single_variant(destination, case)
    grid = downstream / "grid" / "target_year_2025" / case

    load = yaml.safe_load((destination / "load_2025.yaml").read_text())
    assert Path(load["network_dir"]) == grid
    # prepare_actual_2025_opf_inputs.py reads these shares; the national input is the nearest TYNDP year.
    assert Path(load["shares_output_csv"]) == (
        downstream / "load" / "target_year_2025" / case / "disaggregated_load_country_bus_shares_load_pop40_gdp60.csv"
    )
    assert load["target_year"] == 2030
    assert Path(load["load_csv"]).name == "res_load_country_long_2030_tyndp2024.csv"

    res = yaml.safe_load((destination / "res_2025.yaml").read_text())
    assert Path(res["project_root"]) == downstream
    assert Path(res["network_dir"]) == grid
    assert res["target_year"] == 2030
    assert Path(res["atlite_base_dir"]) == project.resolve() / "renewables" / "atlite_copy"
    assert res["atlite_cases"] == [ATLITE_CASE]
    for key in ("generation_long_csv", "target_capacity_csv"):
        assert "_2030_tyndp2024" in Path(res[key]).name


def test_maintenance_budgets_share_inputs_but_not_allocation_outputs(tmp_path):
    project = tmp_path / "opf"
    grids = {k: build_grid_config(project, "maintenance", 2030, k_total=k) for k in (256, 128)}
    assert grids[128]["country_load_mean_csv"] == grids[256]["country_load_mean_csv"]
    assert grids[128]["res_profiles"] == grids[256]["res_profiles"]
    output_root = tmp_path / "configs"
    destinations = {k: build_maintenance_configs(project, 2030, "res_ward", output_root, k_total=k) for k in (256, 128)}
    assert destinations[256] != destinations[128]
    tables = {k: load_yaml_config(path / "bess_2030.yaml") for k, path in destinations.items()}
    for key in ("network_dir", "load_shares_csv", "res_bus_capacity_csv"):
        assert tables[128][key] != tables[256][key]
        for k in (128, 256):
            assert f"_{k}k" in str(tables[k][key])
    assert tables[128]["bess_csv"] == tables[256]["bess_csv"]
    with pytest.raises(FileExistsError):
        build_maintenance_configs(project, 2030, "res_ward", output_root, k_total=128)


@pytest.mark.parametrize("k_total", [64, 512])
def test_maintenance_configs_reject_budgets_without_templates(tmp_path, k_total):
    with pytest.raises(ValueError, match="k128/k256"):
        build_maintenance_configs(tmp_path / "opf", 2030, "res_ward", tmp_path / "configs", k_total=k_total)


def test_network_case_references_find_every_case_token():
    text = "\n".join(
        [
            r"network_dir: Y:\opf\grid\target_year_2030\fcrucopf_res_ward_without_A3_128k",
            r"voronoi: Y:\opf\target_year_2025_hybrid_ward_without_A3_256k_onshore_voronoi.geojson",
            r"old: Y:\opf\electrical_spectral_dc_effective_reactance_without_A3_load_128k\buses.csv",
            "scenario_name: fcrucopf_dsr_2030_dc_effective_reactance_without_A3",
        ]
    )
    assert network_case_references(text) == {
        "fcrucopf_res_ward_without_A3_128k",
        "hybrid_ward_without_A3_256k",
        "electrical_spectral_dc_effective_reactance_without_A3_load_128k",
    }


def test_cli_generates_all_paper_configurations(tmp_path):
    from grid.pipeline_config import maintenance_domains
    destination = tmp_path / "configs"
    assert main(["--project-root", str(tmp_path / "network"), "--output-dir", str(destination)]) == 0
    for year in MAINTENANCE_YEARS:
        for k in MAINTENANCE_BUDGETS:
            case = destination / "maintenance" / str(year) / f"{k}k" / "res_ward"
            assert {p.stem for p in case.glob("*.yaml")} == {f"{d}_{year}" for d in maintenance_domains(year)}
            _assert_single_variant(case, f"res_ward_without_A3_{k}k")


def _requested_pipeline(tmp_path: Path, method: str) -> Pipeline:
    project = tmp_path / "data/network"
    maintenance = tmp_path / "data/inputs/paper"
    configs = tmp_path / "configs"
    for year in MAINTENANCE_YEARS:
        for k_total in MAINTENANCE_BUDGETS:
            build_maintenance_configs(project, year, method, configs, k_total=k_total, downstream_root=maintenance)
    args = argparse.Namespace(project_root=project, maintenance_root=maintenance, base_maintenance_root=None,
                              config_root=configs, run_dir=tmp_path / "run", maintenance_repo=tmp_path / "maintenance_model",
                              maintenance_python=tmp_path / "python", actual_plants_csv=None, method=method,
                              reduction_pid=None, poll_seconds=0, timeout_hours=0., dry_run=True)
    pipeline = Pipeline(args)
    for directory in pipeline.grid_directories():
        directory.mkdir(parents=True)
        for filename in REQUIRED_GRID_FILES:
            (directory / filename).write_text(json.dumps({"network_case": directory.name}), encoding="utf-8")
    return pipeline


@pytest.mark.parametrize("method", ["res_ward", "electrical_spectral"])
def test_requested_pipeline_dry_run_covers_paper_grids_without_recording_state(tmp_path, capsys, method):
    pipeline = _requested_pipeline(tmp_path, method)
    assert len(pipeline.grid_directories()) == 6
    pipeline.execute()
    lines = capsys.readouterr().out.splitlines()
    stages = [line.split()[1].rstrip(":") for line in lines if line.startswith("RUN  ")]
    for k_total in MAINTENANCE_BUDGETS:
        assert [stage for stage in stages if stage.startswith(f"maintenance_2025_{k_total}k_")] == [
            f"maintenance_2025_{k_total}k_load",
            f"maintenance_2025_{k_total}k_res",
        ]
        assert stages.index(f"maintenance_2025_{k_total}k_res") < stages.index("maintenance_actual_2025")
    future = tuple(f"maintenance_{year}_{k}k_" for year in (2030, 2040) for k in MAINTENANCE_BUDGETS)
    assert len([stage for stage in stages if stage.startswith(future)]) == 4 * 7
    commands = "\n".join(lines)
    assert "dsr_disaggregation.py" in commands and "bess_disaggregation.py" in commands
    assert "run_dsr_workflow.py" not in commands and "run_bess_workflow.py" not in commands
    assert not (tmp_path / "run" / "downstream_state.json").exists()


def test_requested_pipeline_rejects_grid_manifest_of_another_case(tmp_path):
    pipeline = _requested_pipeline(tmp_path, "res_ward")
    assert pipeline.validate_grid_suite() == []
    manifest = pipeline.grid_directories()[0] / "scenario_manifest.json"
    manifest.write_text(json.dumps({"run_name": "res_ward_without_A3_128k"}), encoding="utf-8")
    assert len(pipeline.validate_grid_suite()) == 1


def test_requested_pipeline_rejects_configs_of_another_network(tmp_path):
    pipeline = _requested_pipeline(tmp_path, "res_ward")
    path = pipeline.config("maintenance", 2025, 256, "load_2025.yaml")
    path.write_text(path.read_text(encoding="utf-8").replace("_256k", "_128k"), encoding="utf-8")
    with pytest.raises(ValueError, match="foreign_network_refs"):
        pipeline.validate_configs()


def test_requested_pipeline_actual_only_preserves_other_years(tmp_path, capsys):
    original = _requested_pipeline(tmp_path, "res_ward")
    args = original.args
    args.maintenance_only = True
    args.target_years = [2025]
    args.common_system_peak_hours = True
    args.actual_profile_source_root = tmp_path / "immutable_profiles"
    pipeline = Pipeline(args)
    assert pipeline.config_sets() == [("maintenance", 2025, k) for k in MAINTENANCE_BUDGETS]
    for year in MAINTENANCE_YEARS:
        (pipeline.maintenance / "weather_year_reduction" / f"target_year_{year}").mkdir(parents=True)
    pipeline.execute()
    output = capsys.readouterr().out
    assert "maintenance_actual_2025" in output
    assert "--common-system-peak-hours" in output
    assert "--profile-source-root" in output
    assert str(args.actual_profile_source_root) in output
    assert "maintenance_future_matrix" not in output
    assert "weather_probabilities" not in output
    archive_lines = [line for line in output.splitlines() if line.startswith("ARCHIVE")]
    assert archive_lines and all("target_year_2025" in line for line in archive_lines)
    assert all("2030" not in line and "2040" not in line for line in archive_lines)


def test_requested_pipeline_rejects_resume_with_changed_scope(tmp_path):
    original = _requested_pipeline(tmp_path, "res_ward")
    original.run_dir.mkdir(parents=True)
    original.state_path.write_text(json.dumps(original.state), encoding="utf-8")
    original.args.target_years = [2025]
    with pytest.raises(ValueError, match="different scope"):
        Pipeline(original.args)


def test_actual_observed_basis_skips_future_proxy_allocations(tmp_path, capsys):
    original = _requested_pipeline(tmp_path, "res_ward")
    args = original.args
    args.maintenance_only = True
    args.target_years = [2025]
    args.actual_observed_spatial_basis = True
    pipeline = Pipeline(args)
    pipeline.execute()
    output = capsys.readouterr().out
    assert "--prepare-spatial-basis" in output
    assert "--network-repo" in output
    assert "RUN  maintenance_actual_2025:" in output
    assert "RUN  maintenance_2025_128k_load:" not in output
    assert "RUN  maintenance_2025_256k_res:" not in output
