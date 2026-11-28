import argparse
import json
import os

import pytest

from renewables.run_res_workflow_cases import outputs_exist, resolve_settings
from tyndp_common.sources import PECD_CALENDAR_POLICY, PECD_CALENDAR_VERSION


def test_generation_reuse_requires_current_calendar_but_capacity_does_not(tmp_path):
    output = tmp_path / "output.csv"
    manifest = tmp_path / "manifest.json"
    output.write_text("generation\n7\n")
    for calendar_version in (None, 0, PECD_CALENDAR_VERSION, PECD_CALENDAR_VERSION + 1):
        metadata = {"capacity_schema_version": 2}
        if calendar_version is not None:
            metadata["res_source_calendar"] = {"version": calendar_version, "policy": PECD_CALENDAR_POLICY}
        manifest.write_text(json.dumps(metadata))
        assert outputs_exist([output, manifest], minimum_schema_version=2)
        assert outputs_exist(
            [output, manifest], minimum_schema_version=2, require_pecd_calendar=True
        ) == (calendar_version == PECD_CALENDAR_VERSION)
    metadata["res_source_calendar"] = {"version": PECD_CALENDAR_VERSION, "policy": "different_tail"}
    manifest.write_text(json.dumps(metadata))
    assert not outputs_exist([output, manifest], require_pecd_calendar=True)


def test_output_reuse_rejects_old_capacity_schema_and_newer_inputs(tmp_path):
    output = tmp_path / "output.csv"
    manifest = tmp_path / "manifest.json"
    source = tmp_path / "source.csv"
    output.write_text("capacity\n7\n")
    source.write_text("input\n7\n")
    manifest.write_text('{}')
    assert not outputs_exist([output, manifest], minimum_schema_version=2)
    manifest.write_text('{"capacity_schema_version": 2}')
    for path in (output, manifest):
        os.utime(path, ns=(2000000000, 2000000000))
    os.utime(source, ns=(1000000000, 1000000000))
    assert outputs_exist([output, manifest], minimum_schema_version=2, newer_than=[source])
    os.utime(source, ns=(3000000000, 3000000000))
    assert not outputs_exist([output, manifest], minimum_schema_version=2, newer_than=[source])


def make_args(config_path):
    return argparse.Namespace(
        config=config_path,
        project_root=None,
        network_dir=None,
        target_year=None,
        atlite_base_dir=None,
        atlite_cases=None,
        output_case_name=None,
        generation_long_csv=None,
        target_capacity_csv=None,
        weather_root=None,
        excluded_countries_csv=None,
        pv_power_csv=None,
        onwind_power_csv=None,
        offwind_power_csv=None,
        offshore_eez_geojson=None,
        onshore_mask_geojson=None,
        start_year=None,
        end_year=None,
        min_p_max_pu=None,
        min_p_nom_max=None,
        min_distance_offshore_km=None,
        max_distance_offshore_km=None,
        plot_weather_year=None,
        plot_bounds=None,
        skip_plot_comparison=None,
        reuse_existing_outputs=False,
        overwrite=False,
    )


def test_output_case_name_accepts_single_directory_alias(tmp_path) -> None:
    network = tmp_path / "grid" / "target_year_2030" / "case"
    atlite = tmp_path / "atlite" / "source_case"
    network.mkdir(parents=True)
    atlite.mkdir(parents=True)
    config = tmp_path / "config.yaml"
    config.write_text(
        f"project_root: '{tmp_path}'\n"
        f"network_dir: '{network}'\n"
        f"atlite_base_dir: '{atlite.parent}'\n"
        "atlite_cases: [source_case]\n"
        "output_case_name: wdpa\n"
        "target_year: 2030\n",
        encoding="utf-8",
    )

    assert resolve_settings(make_args(config))["output_case_name"] == "wdpa"


def test_weather_root_is_resolved_independently_from_atlite_case(tmp_path) -> None:
    network = tmp_path / "grid" / "target_year_2030" / "case"
    atlite = tmp_path / "atlite" / "source_case"
    weather = tmp_path / "local_weather"
    network.mkdir(parents=True)
    atlite.mkdir(parents=True)
    weather.mkdir()
    config = tmp_path / "config.yaml"
    config.write_text(
        f"project_root: '{tmp_path}'\n"
        f"network_dir: '{network}'\n"
        f"atlite_base_dir: '{atlite.parent}'\n"
        "atlite_cases: [source_case]\n"
        f"weather_root: '{weather}'\n"
        "target_year: 2030\n",
        encoding="utf-8",
    )

    settings = resolve_settings(make_args(config))

    assert settings["atlite_base_dir"].samefile(atlite.parent)
    assert settings["weather_root"].samefile(weather)


@pytest.mark.parametrize("name", ["nested/name", r"nested\name"])
def test_output_case_name_rejects_paths(tmp_path, name) -> None:
    network = tmp_path / "grid" / "target_year_2030" / "case"
    atlite = tmp_path / "atlite" / "source_case"
    network.mkdir(parents=True)
    atlite.mkdir(parents=True)
    config = tmp_path / "config.yaml"
    config.write_text(
        f"project_root: '{tmp_path}'\n"
        f"network_dir: '{network}'\n"
        f"atlite_base_dir: '{atlite.parent}'\n"
        "atlite_cases: [source_case]\n"
        f"output_case_name: '{name}'\n"
        "target_year: 2030\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="single directory name"):
        resolve_settings(make_args(config))


def test_comparison_plot_is_optional_and_skipped_by_default(tmp_path) -> None:
    network = tmp_path / "grid" / "target_year_2030" / "case"
    atlite = tmp_path / "atlite" / "source_case"
    network.mkdir(parents=True)
    atlite.mkdir(parents=True)
    config = tmp_path / "config.yaml"
    config.write_text(
        f"project_root: '{tmp_path}'\n"
        f"network_dir: '{network}'\n"
        f"atlite_base_dir: '{atlite.parent}'\n"
        "atlite_cases: [source_case]\n",
        encoding="utf-8",
    )
    args = make_args(config)
    assert resolve_settings(args)["skip_plot_comparison"] is True

    args.skip_plot_comparison = False
    assert resolve_settings(args)["skip_plot_comparison"] is False

    config.write_text(config.read_text(encoding="utf-8") + "skip_plot_comparison: false\n", encoding="utf-8")
    assert resolve_settings(make_args(config))["skip_plot_comparison"] is False
