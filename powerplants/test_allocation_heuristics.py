from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

POWERPLANTS_DIR = Path(__file__).resolve().parent
if str(POWERPLANTS_DIR) not in sys.path:
    sys.path.insert(0, str(POWERPLANTS_DIR))

from other_availability_bus_profiles import (
    default_output_dir as availability_output_dir,
)
from other_availability_bus_profiles import (
    default_settings as availability_default_settings,
)
from other_availability_bus_profiles import (
    local_weekly_output_dir,
    maintenance_weekly_output_dir,
    write_weekly_availability,
)
from other_nonres_disaggregation import allocate_units_weighted_ac_sites, load_other_nonres_targets
from other_res_disaggregation import allocate_other_res_country
from powerplants_common import (
    aggregate_targets_with_country_map,
    allocation_heuristics,
    build_ac_bus_context,
    default_output_dir,
    load_country_capacity_targets,
    normalize_within_country,
    read_csv_auto,
    resolve_path,
    source_country_mapping_from_load_shares,
    write_json,
)

from tyndp_common.countries import normalize_model_country as norm_country
from tyndp_common.fileio import windows_io_path
from tyndp_common.market_nodes import map_source_to_model_country

# Model-country rows as written by load/load_disaggregation_runner.py.
FCUC_SHARE_ROWS = [("IE_NOIE", "IE,NI,NIR"), ("GB", "GB"), ("A2", "DE,LU"), ("NORDICS", "FI,NO,SE")]
MAINTENANCE_SHARE_ROWS = [("IE", "IE"), ("NI", "NI,NIR"), ("GB", "GB"), ("A2", "DE,LU")]


def write_load_shares(path: Path, rows: list[tuple[str, str]]) -> Path:
    pd.DataFrame(
        {
            "country": [country for country, _ in rows],
            "source_countries": [sources for _, sources in rows],
            "bus": [f"{country}_bus" for country, _ in rows],
            "load_share": [1.0] * len(rows),
        }
    ).to_csv(path, index=False)
    return path


@pytest.mark.parametrize(
    "entry_point",
    [
        "powerplants/other_availability_bus_profiles.py",
        "renewables/prepare_tyndp2024_country_res.py",
        "timeseries/export_tyndp2024_timeseries.py",
    ],
)
def test_availability_consumers_start_without_test_sys_path(entry_point, tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(POWERPLANTS_DIR.parent / entry_point), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout.lower()


@pytest.mark.skipif(os.name != "nt", reason="Windows extended-length paths")
def test_powerplant_long_paths_preserve_manifest_and_availability_precision(tmp_path):
    from other_availability_bus_profiles import update_weekly_manifest

    from tyndp_common.fileio import write_csv

    root = resolve_path(tmp_path)
    output = root / ("scenario_" + "x" * 80) / ("case_" + "y" * 80) / "other_availability"
    manifest = output / "other_availability_bus_profiles_manifest.json"
    assert len(str(manifest)) > 260
    write_json(manifest, {"complete": True})
    assert json.loads(manifest.read_text(encoding="utf-8")) == {"complete": True}
    # Direct writer calls must also work with ordinary, non-prefixed paths.
    ordinary = Path(str(output).removeprefix("\\\\?\\"))
    frame = pd.DataFrame({"available_capacity_mw": [1.125], "availability_factor": [0.375]})
    csv = ordinary / "other_availability_country_bus.csv"
    write_csv(csv, frame)
    pd.testing.assert_frame_equal(read_csv_auto(csv), frame)
    write_json(ordinary / "long_output_manifest.json", {"complete": True})
    weekly = ordinary / "availability_weekly_specific_timestamp_manifest_tyndp2024.json"
    update_weekly_manifest(weekly, [{"other_res": {"year": 2030, "weekly_rows": 1}}])
    update_weekly_manifest(weekly, [{"other_res": {"year": 2030, "weekly_rows": 2}}])
    assert json.loads(windows_io_path(weekly).read_text()) == [{"other_res": {"year": 2030, "weekly_rows": 2}}]
    assert resolve_path(root) == root
    assert resolve_path("{project_root}/nested/../case", base_dir=root) == root / "case"


@pytest.mark.skipif(os.name != "nt", reason="Windows UNC paths")
def test_powerplant_unc_paths_keep_the_same_target():
    path = resolve_path(r"\\server\share\project\..\scenario")
    assert str(path) == r"\\?\UNC\server\share\scenario"
    assert resolve_path(path) == path


def test_normalize_within_country_handles_zero_country() -> None:
    frame = pd.DataFrame({"country": ["DE", "DE", "FR"], "value": [1.0, 3.0, 0.0]})
    assert normalize_within_country(frame, "value").tolist() == pytest.approx([0.25, 0.75, 0.0])


def test_powerplant_outputs_use_unsuffixed_domain_unless_configured() -> None:
    root = Path("separate_input")
    network = Path("grid") / "target_year_2030" / "network_case"
    assert default_output_dir(root, network, "other_res") == (
        root / "powerplants" / "target_year_2030" / "network_case" / "other_res"
    )
    assert default_output_dir(root, network, "other_res", "powerplants_test") == (
        root / "powerplants_test" / "target_year_2030" / "network_case" / "other_res"
    )
    assert availability_output_dir(root, network, 2030) == (
        root / "powerplants" / "target_year_2030" / "network_case" / "other_availability"
    )


def test_weekly_availability_honours_configured_output_domains() -> None:
    settings = {
        "project_root": Path("opf"),
        "output_project_root": Path("opf"),
        "output_domain": "powerplants_test",
        "maintenance_input_root": Path("input_test"),
        "revision_output_domain": "powerplants",
        "target_year": 2030,
        "network_case": "network_case",
    }
    assert local_weekly_output_dir(settings, "other_res") == (
        Path("opf") / "powerplants_test" / "target_year_2030" / "network_case" / "other_res"
    )
    assert maintenance_weekly_output_dir(settings, "other_res") == (
        Path("input_test") / "powerplants" / "target_year_2030" / "network_case" / "other_res"
    )
    assert maintenance_weekly_output_dir({**settings, "maintenance_input_root": None}, "other_res") is None


@pytest.mark.parametrize("with_maintenance_root", [False, True])
def test_weekly_availability_reaches_maintenance_tree_only_when_configured(tmp_path, with_maintenance_root) -> None:
    settings = {
        "project_root": tmp_path / "opf",
        "output_project_root": tmp_path / "opf",
        "maintenance_input_root": tmp_path / "input" if with_maintenance_root else None,
        "target_year": 2030,
        "network_case": "fcrucopf_res_ward_without_A3_128k",
        "weekly_availability_method": "specific_timestamp",
    }
    result = write_weekly_availability(pd.DataFrame(), settings=settings, kind="other_res")

    case = Path("powerplants") / "target_year_2030" / "fcrucopf_res_ward_without_A3_128k" / "other_res"
    local = tmp_path / "opf" / case / "other_res_availability_country_bus_weekly.csv"
    maintenance = tmp_path / "input" / case / "other_res_availability_country_bus_weekly.csv"
    assert Path(result["local_output"]) == local and local.exists()
    assert maintenance.exists() is with_maintenance_root
    assert Path(result["output"]) == (maintenance if with_maintenance_root else local)
    assert not (tmp_path / "input").exists() or with_maintenance_root


def test_paper_configs_write_weekly_availability_to_the_prepared_case(tmp_path) -> None:
    from grid.pipeline_config import build_maintenance_configs

    assert availability_default_settings()["maintenance_input_root"] is None
    prepared = tmp_path / "inputs" / "paper"
    for year in (2030, 2040):
        directory = build_maintenance_configs(
            tmp_path / "network", year, "res_ward", tmp_path / "configs",
            k_total=128, downstream_root=prepared,
        )
        path = directory / f"powerplants_{year}.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert Path(config["maintenance_input_root"]) == prepared
        assert config["write_weekly_availability"] is True
        assert config["weekly_availability_method"] == "specific_timestamp"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("IE_NOIE", "IE_NOIE"),
        ("IE NOIE", "IE_NOIE"),
        ("ie-noie", "IE_NOIE"),
        ("NORDICS", "NORDICS"),
        ("A2", "A2"),
        ("A4", "A4"),
        ("UK", "GB"),
        ("Northern Ireland", "NI"),
        ("NIR", "NI"),
        ("de", "DE"),
    ],
)
def test_norm_country_keeps_synthetic_region_codes(raw, expected) -> None:
    assert norm_country(raw) == expected


def test_northern_ireland_follows_fcuc_ie_noie_cluster(tmp_path) -> None:
    mapping = source_country_mapping_from_load_shares(write_load_shares(tmp_path / "shares.csv", FCUC_SHARE_ROWS))
    assert mapping["NI"] == "IE_NOIE"
    assert mapping["IE"] == "IE_NOIE"
    assert mapping["GB"] == "GB"
    assert mapping["DE"] == mapping["LU"] == "A2"
    assert mapping["SE"] == "NORDICS"


def test_northern_ireland_stays_separate_without_ie_noie(tmp_path) -> None:
    mapping = source_country_mapping_from_load_shares(
        write_load_shares(tmp_path / "shares.csv", MAINTENANCE_SHARE_ROWS)
    )
    assert mapping["NI"] == "NI"
    assert mapping["IE"] == "IE"
    assert mapping["GB"] == "GB"


def test_northern_ireland_falls_back_to_ie_noie_for_share_files_without_member(tmp_path) -> None:
    mapping = source_country_mapping_from_load_shares(write_load_shares(tmp_path / "shares.csv", [("IE_NOIE", "IE")]))
    assert mapping["NI"] == "IE_NOIE"


def test_targets_and_profiles_use_the_load_share_country_map(tmp_path) -> None:
    country_map = source_country_mapping_from_load_shares(write_load_shares(tmp_path / "shares.csv", FCUC_SHARE_ROWS))
    targets = pd.DataFrame({"country": ["IE", "NI", "GB", "DE"], "target_capacity_mw": [10.0, 5.0, 7.0, 3.0]})
    totals, grouped = aggregate_targets_with_country_map(
        targets, country_map=country_map, target_countries=["IE_NOIE", "GB", "A2"]
    )
    assert totals == {"IE_NOIE": 15.0, "GB": 7.0, "A2": 3.0}
    assert grouped.set_index("country").loc["IE_NOIE", "country_source"] == "IE,NI"

    profile = map_source_to_model_country(pd.DataFrame({"country": ["NI", "IE NOIE", "GB"]}), country_map)
    assert profile["country"].tolist() == ["IE_NOIE", "IE_NOIE", "GB"]


def ukni_others_table(path: Path, value_column: str, extra: dict[str, list]) -> Path:
    pd.DataFrame(
        {
            "country": ["UK", "UK", "IE"],
            "market_node": ["UK00", "UKNI", "IE00"],
            "year": [2030] * 3,
            "scenario": ["NationalTrends"] * 3,
            **extra,
            value_column: [100.0, 40.0, 10.0],
        }
    ).to_csv(path, sep=";", index=False)
    return path


@pytest.mark.parametrize(
    "share_rows, expected",
    [
        (FCUC_SHARE_ROWS, {"GB": 100.0, "IE_NOIE": 50.0}),
        (MAINTENANCE_SHARE_ROWS, {"GB": 100.0, "IE": 10.0, "NI": 40.0}),
    ],
)
def test_other_targets_take_northern_ireland_from_the_market_node(tmp_path, share_rows, expected) -> None:
    country_map = source_country_mapping_from_load_shares(write_load_shares(tmp_path / "shares.csv", share_rows))
    countries = sorted(expected)
    other_res = ukni_others_table(
        tmp_path / "other_res_capacity_2030_tyndp2024.csv", "installed_capacity_MW", {"technology": ["waste"] * 3}
    )
    _targets, raw = load_country_capacity_targets(
        other_res,
        countries=sorted(set(countries) | set(country_map)),
        ref_year=2030,
        scenario="NationalTrends",
        group_col_candidates=("technology",),
        group_col_output="other_res_technology",
    )
    assert raw.set_index("country")["target_capacity_mw"].to_dict() == {"GB": 100.0, "IE": 10.0, "NI": 40.0}
    totals, _grouped = aggregate_targets_with_country_map(
        raw, country_map=country_map, target_countries=countries, group_cols=("other_res_technology",)
    )
    assert {country: value for (country, _technology), value in totals.items()} == expected

    other_nonres = ukni_others_table(
        tmp_path / "other_nonres_capacity_2030_tyndp2024.csv",
        "installed_capacity_MW",
        {"pemmdb_types": ["OtherNon-RES/Gas/OCGT"] * 3, "units": [2, 1, 1]},
    )
    nonres = load_other_nonres_targets(
        other_nonres, countries=countries, country_map=country_map, ref_year=2030, scenario="NationalTrends"
    )
    assert nonres.set_index("country")["target_capacity_mw"].to_dict() == expected


def test_availability_profiles_take_northern_ireland_from_the_market_node(tmp_path) -> None:
    country_map = source_country_mapping_from_load_shares(write_load_shares(tmp_path / "shares.csv", FCUC_SHARE_ROWS))
    profile = map_source_to_model_country(
        pd.DataFrame({"country": ["UK", "UK", "IE"], "market_node": ["UK00", "UKNI", "IE00"]}), country_map
    )
    assert profile["source_country"].tolist() == ["GB", "NI", "IE"]
    assert profile["country"].tolist() == ["GB", "IE_NOIE", "IE_NOIE"]


def test_allocation_heuristics_merge_configured_weights_into_defaults() -> None:
    assert allocation_heuristics({}, "bess")["weights"] == {
        "current_bess": 0.20,
        "pv_wind_capacity": 0.50,
        "load_share": 0.30,
    }
    configured = allocation_heuristics(
        {"allocation_heuristics": {"other_non_res": {"site_scale_mw": 250.0, "weights": {"load_share": 1.0}}}},
        "other_non_res",
    )
    assert configured["site_scale_mw"] == 250.0
    assert configured["weights"] == {"thermal_capacity": 0.70, "load_share": 1.0}
    assert allocation_heuristics({}, "geothermal")["allow_generic_fallback"] is False


def test_build_ac_bus_context_excludes_dc_and_disconnected(tmp_path: Path) -> None:
    pd.DataFrame(
        {
            "bus_id": ["ac1", "ac2", "dc1", "cl_dc_helper"],
            "dc": [False, False, True, False],
            "lat": [1.0, 2.0, 3.0, 4.0],
            "lon": [1.0, 2.0, 3.0, 4.0],
        }
    ).to_csv(tmp_path / "buses.csv", sep=";", index=False)
    pd.DataFrame({"u": ["ac1"], "v": ["dc1"]}).to_csv(tmp_path / "lines.csv", sep=";", index=False)
    membership = pd.DataFrame({"country": ["DE"] * 4, "bus_id": ["ac1", "ac2", "dc1", "cl_dc_helper"]})
    context = build_ac_bus_context(buses_csv=tmp_path / "buses.csv", bus_country_membership=membership)
    assert context["bus_id"].tolist() == ["ac1"]


def test_geothermal_without_site_remains_unallocated() -> None:
    context = pd.DataFrame(
        {
            "country": ["CZ"],
            "bus_id": ["a"],
            "load_share": [1.0],
            "current_geothermal_capacity_mw": [0.0],
            "thermal_capacity_mw": [100.0],
            "chp_capacity_mw": [0.0],
            "thermal_chp_capacity_mw": [100.0],
            "other_res_capacity_mw": [0.0],
            "offwind_headroom_mw": [0.0],
            "offwind_capacity_mw": [0.0],
        }
    )
    output, diag = allocate_other_res_country(
        country="CZ",
        target_mw=50.0,
        other_res_technology="geothermal",
        ac_context=context,
        decommissioned_sites=pd.DataFrame(
            {
                "country": ["CZ"],
                "bus_id": ["a"],
                "fuel_group": ["geothermal"],
                "decommissioned_capacity_mw": [100.0],
            }
        ),
        settings={},
    )
    assert output.empty
    assert diag["unallocated_capacity_mw"] == pytest.approx(50.0)


def test_existing_geothermal_sites_are_scaled_without_expansion_cap() -> None:
    context = pd.DataFrame(
        {
            "country": ["HU", "HU"],
            "bus_id": ["a", "b"],
            "load_share": [0.5, 0.5],
            "current_geothermal_capacity_mw": [2.0, 1.0],
        }
    )
    output, diag = allocate_other_res_country(
        country="HU",
        target_mw=18.0,
        other_res_technology="geothermal",
        ac_context=context,
        decommissioned_sites=pd.DataFrame(columns=["country", "bus_id", "fuel_group"]),
        settings={},
    )
    by_bus = output.groupby("bus_id")["capacity_mw"].sum().to_dict()
    assert by_bus == pytest.approx({"a": 12.0, "b": 6.0})
    assert diag["allocated_capacity_mw"] == pytest.approx(18.0)
    assert diag["unallocated_capacity_mw"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("technology", "capacity_column"),
    [("small_biomass", "current_bio_capacity_mw"), ("waste", "current_waste_capacity_mw")],
)
def test_existing_bio_and_waste_sites_are_scaled_without_expansion_caps(
    technology: str,
    capacity_column: str,
) -> None:
    context = pd.DataFrame(
        {
            "country": ["DE", "DE"],
            "bus_id": ["a", "b"],
            "load_share": [0.5, 0.5],
            capacity_column: [100.0, 50.0],
        }
    )
    output, diag = allocate_other_res_country(
        country="DE",
        target_mw=1500.0,
        other_res_technology=technology,
        ac_context=context,
        decommissioned_sites=pd.DataFrame(columns=["country", "bus_id", "fuel_group"]),
        settings={},
    )
    by_bus = output.groupby("bus_id")["capacity_mw"].sum().to_dict()
    assert by_bus == pytest.approx({"a": 1000.0, "b": 500.0})
    assert diag["allocated_capacity_mw"] == pytest.approx(1500.0)
    assert diag["unallocated_capacity_mw"] == pytest.approx(0.0)


def test_decommissioned_bio_sites_are_not_limited_to_historic_capacity() -> None:
    context = pd.DataFrame(
        {
            "country": ["DE", "DE"],
            "bus_id": ["a", "b"],
            "load_share": [0.5, 0.5],
            "current_bio_capacity_mw": [0.0, 0.0],
        }
    )
    decommissioned = pd.DataFrame(
        {
            "country": ["DE", "DE"],
            "bus_id": ["a", "b"],
            "fuel_group": ["bio", "bio"],
            "decommissioned_capacity_mw": [10.0, 30.0],
        }
    )
    output, diag = allocate_other_res_country(
        country="DE",
        target_mw=400.0,
        other_res_technology="small_biomass",
        ac_context=context,
        decommissioned_sites=decommissioned,
        settings={},
    )
    by_bus = output.groupby("bus_id")["capacity_mw"].sum().to_dict()
    assert by_bus == pytest.approx({"a": 100.0, "b": 300.0})
    assert set(output["allocation_mode"]) == {"decommissioned_site_proportional_expansion"}
    assert diag["unallocated_capacity_mw"] == pytest.approx(0.0)


def test_marine_delta_uses_all_offshore_eligible_buses_without_caps() -> None:
    context = pd.DataFrame(
        {
            "country": ["UK"] * 4,
            "bus_id": ["a", "b", "c", "d"],
            "load_share": [0.25] * 4,
            "current_marine_capacity_mw": [0.0] * 4,
            "offwind_headroom_mw": [100.0] * 4,
            "offwind_capacity_mw": [0.0] * 4,
        }
    )
    output, diag = allocate_other_res_country(
        country="UK",
        target_mw=5000.0,
        other_res_technology="marine",
        ac_context=context,
        decommissioned_sites=pd.DataFrame(columns=["country", "bus_id", "fuel_group"]),
        settings={},
    )
    assert output["bus_id"].nunique() == 4
    assert output.groupby("bus_id")["capacity_mw"].sum().to_dict() == pytest.approx(
        {"a": 1250.0, "b": 1250.0, "c": 1250.0, "d": 1250.0}
    )
    assert diag["unallocated_capacity_mw"] == pytest.approx(0.0)


def test_undefined_delta_uses_every_positive_score_bus_without_site_limit() -> None:
    bus_ids = list("abcdef")
    context = pd.DataFrame(
        {
            "country": ["DE"] * len(bus_ids),
            "bus_id": bus_ids,
            "load_share": [1.0 / len(bus_ids)] * len(bus_ids),
            "other_res_capacity_mw": [0.0] * len(bus_ids),
            "thermal_chp_capacity_mw": [0.0] * len(bus_ids),
        }
    )
    output, diag = allocate_other_res_country(
        country="DE",
        target_mw=600.0,
        other_res_technology="not_defined_/_splitting_not_known",
        ac_context=context,
        decommissioned_sites=pd.DataFrame(columns=["country", "bus_id", "fuel_group"]),
        settings={},
    )
    assert output["bus_id"].nunique() == 6
    assert output.groupby("bus_id")["capacity_mw"].sum().to_dict() == pytest.approx(
        {bus_id: 100.0 for bus_id in bus_ids}
    )
    assert diag["unallocated_capacity_mw"] == pytest.approx(0.0)


def test_weighted_other_nonres_keeps_discrete_units() -> None:
    context = pd.DataFrame(
        {
            "country": ["DE", "DE"],
            "bus_id": ["thermal", "load"],
            "thermal_capacity_mw": [1000.0, 0.0],
            "load_share": [0.2, 0.8],
        }
    )
    output = allocate_units_weighted_ac_sites(
        country="DE",
        target_fuel_group="gas",
        unit_sizes_mw=[600.0, 400.0],
        ac_context=context,
        settings={"allocation_heuristics": {"other_non_res": {"site_scale_mw": 500.0}}},
    )
    assert sorted(output["capacity_mw"].tolist()) == [400.0, 600.0]
    assert output["n_units"].sum() == 2
    assert output["capacity_mw"].sum() == pytest.approx(1000.0)
