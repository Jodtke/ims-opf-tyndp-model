from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from planning import maintenance_inputs as adapter

CASE = "fcrucopf_res_ward_without_A3_128k"


def write_csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep=";", index=False)
    return path


def hourly(value=0.0):
    return pd.DataFrame({"timestamp": pd.date_range("2030-01-01", periods=8760, freq="h", tz="UTC"), "timestep": np.arange(1, 8761), "a": np.full(8760, value)})


def groups():
    return pd.DataFrame([dict(group_id="native-cep-group", country="DE", bus_id="a", fuel_code="B04", tech_norm="CCGT", raw_fuel_type="Gas", raw_plant_type="CCGT", n_units=6.0, installed_capacity_mw=100.0, cap_total_mw=550.0, chp=False, inertia_h=5.0, marginal_cost_eur_mwh=91.0, dur_rev_std_weeks=2, dur_rev_long_weeks=4)])


@pytest.fixture
def source(tmp_path, request):
    case = getattr(request, "param", CASE)
    project, static, destination = tmp_path / "opf", tmp_path / "static", tmp_path / "input_fcrucopf_cep"
    static.mkdir()
    (static / "reserve.csv").write_text("country;mw\nDE;1\n", encoding="utf-8")
    config = tmp_path / "cep.yaml"
    config.write_text(yaml.safe_dump(dict(project_root=str(project), data_root=str(tmp_path / "DATA"), network_case=case)), encoding="utf-8")
    buses = pd.DataFrame({"bus_id": ["a"], "country": ["DE"], "original_country": ["DE"]})
    for domain, patterns in adapter.REQUIRED.items():
        root = project / (domain + "_cep" if domain in adapter.CEP_DOMAINS else domain) / "target_year_2030" / case
        for pattern in patterns:
            name = pattern.format(year=2030)
            frame = pd.DataFrame({"placeholder": [1]})
            if name == "buses.csv": frame = buses
            if name == "thermal_groups.csv": frame = groups()
            if name == "res_capacity_bus.csv":
                frame = pd.DataFrame({"bus_id": ["a"]*5, "technology": list(adapter.TECHNOLOGIES), "scenario_capacity_mw": [10, 0, 0, 0, 0]})
            if name == adapter.REQUIRED["load"][0]:
                frame = pd.DataFrame({"bus": ["a", "a"], "timestamp": ["1982-01-01T00:00:00Z", "1982-01-05T00:00:00Z"], "weather_year": [1982, 1982], "week": [1, 2], "allocated_load_mw": [20.0, 10.0]})
            if "availability_country_bus_weekly" in name and domain == "powerplants":
                kind = "other_nonres" if "other_nonres" in name else "other_res"
                frame = pd.DataFrame([dict(ref_year=2030, country="DE", bus="a", bus_id="a", technology=kind, temporal_resolution="specific_timestamp", weather_year=1982, week=0, peak_week=1, peak_timestamp="1982-01-01T00:00:00Z", peak_timestep=1, bus_capacity_mw=50.0, available_capacity_mw=5.0, availability_factor=.1)])
            write_csv(root / name, frame)
    write_csv(project / "powerplants_cep/thermal_parameters_2030_consolidated.csv", pd.DataFrame({"parameter": [1]}))
    pp = project / "powerplants_cep/target_year_2030" / case
    write_csv(pp / "other_res_capacity_country_bus_tech.csv", pd.DataFrame({"extra_frs_contract": [1]}))
    # Old archives and stale units must never enter the new family.
    write_csv(pp / ".pre_old/thermal_units.csv", pd.DataFrame({"stale": [1]}))
    write_csv(pp / "thermal/thermal_units.csv", pd.DataFrame({"stale": [1]}))
    normal_ts = project / "timeseries/fcrucopf"
    normal_ts.mkdir(parents=True)
    maps = {kind: {f"2030/{case}": {kind: kind}} for kind in ("other_res", "other_nonres")}
    (normal_ts / "manifest.json").write_text(json.dumps({"other_technology_partitions": maps}), encoding="utf-8")
    normal_load = hourly(10.0)
    normal_load.loc[0, "a"], normal_load.loc[1, "a"] = 20.0, 19.0
    path = normal_ts / f"hourly/load/target_year=2030/network_case={case}/weather_year=1982/data.parquet"
    path.parent.mkdir(parents=True); normal_load.to_parquet(path, index=False)
    for kind in ("other_res", "other_nonres"):
        frame = hourly(.1); frame.loc[1, "a"] = .9
        path = normal_ts / f"hourly/{kind}_availability/target_year=2030/network_case={case}/technology={kind}/data.parquet"
        path.parent.mkdir(parents=True); frame.to_parquet(path, index=False)
    cep_ts = project / "timeseries/fcrucopf_cep"
    cep_ts.mkdir()
    (cep_ts / "cep_manifest_2030.json").write_text(json.dumps(dict(target_year=2030, network_case=case, source="planning_cep", weather_years=[1982])), encoding="utf-8")
    for technology in adapter.TECHNOLOGIES:
        frame = hourly()
        if technology == "pv": frame.loc[0, "a"] = 10.0
        path = cep_ts / f"hourly/res/target_year=2030/network_case={case}/technology={technology}/weather_year=1982/data.parquet"
        path.parent.mkdir(parents=True); frame.to_parquet(path, index=False)
    peaks = pd.DataFrame({"Year": [1982, 1982], "Week": [1, 2], "Week_End": ["1982-01-04", "1982-01-11"], "timestamp": ["1982-01-01T00:00:00Z", "1982-01-05T00:00:00Z"], "system_peak_h2_load": [900.0, 900.0]})
    write_csv(tmp_path / "DATA/residual_load/tyndp2024/res_load_system_peak_wide_2030_tyndp2024.csv", peaks)
    result = project / "planning_cep/target_year_2030" / case
    result.mkdir(parents=True)
    (result / "manifest.json").write_text(json.dumps(dict(network_case=case, target_year=2030, config_path=str(config), objective={"status": 2})), encoding="utf-8")
    (result / "objective.json").write_text('{"status":2}', encoding="utf-8")
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(dict(status="passed", config=str(config), config_sha256=adapter.sha256(config), horizons={"2030": {"status": 2}})), encoding="utf-8")
    return dict(config=config, project=project, static=static, destination=destination, audit=audit, case=case)


def args(source):
    return dict(config_path=source["config"], destination_root=source["destination"], static_source_root=source["static"], years=(2030,), cep_audit_path=source["audit"])


@pytest.mark.parametrize("embedded", [False, True])
def test_maintenance_staging_reads_export_metadata_and_pins_actual_container(source, embedded):
    root = source["project"] / "timeseries/fcrucopf_cep"
    sidecar, container = root / "cep_manifest_2030.json", root / "manifest.json"
    if embedded:
        payload = json.loads(sidecar.read_text())
        container.write_text(json.dumps({"cep_exports": {"2030": payload}}))
        sidecar.unlink()
    manifest = adapter.prepare_inputs(**args(source))
    pinned = {Path(item["path"]): item["sha256"] for item in manifest["source_files"]}
    expected = container if embedded else sidecar
    assert pinned[expected.resolve()] == adapter.sha256(expected)
    if embedded:
        assert sidecar.resolve() not in pinned
    assert adapter.validate_prepared_inputs(**args(source))["ready"]
    # A changed export declaration must invalidate the prepared inputs, even
    # when the hourly Parquet data itself did not change.
    expected.write_text(expected.read_text() + "\n")
    assert not adapter.validate_prepared_inputs(**args(source))["ready"]


@pytest.mark.parametrize("reverse", [False, True])
def test_relocation_retires_only_reviewed_diagnostic_source_pin(tmp_path, reverse):
    from copy import deepcopy
    from planning.artifacts import _relocated_cep_step
    root = tmp_path / "planning_cep"
    diagnostic = root / "fcuc/2040/model/grid/diagnostics.zip"
    scientific = root / "fcuc/2040/model/grid/lines.csv"
    outside = tmp_path / "elsewhere/model/grid/diagnostics.zip"
    checksum, changed = "a" * 64, "b" * 64
    sources = [{"path": str(path), "sha256": sha} for path, sha in (
        (diagnostic, checksum), (diagnostic, changed), (scientific, checksum), (outside, checksum))]
    staged = [{"relative_path": "grid/diagnostics.zip", "sha256": checksum}]
    value = {"source_variant": "cep", "source_files": sources, "files": staged}
    before = deepcopy(value)
    step = {"mappings": [], "removed_nonoperational_pins": [
        {"path": str(path), "sha256": checksum} for path in (diagnostic, scientific, outside)]}
    result = _relocated_cep_step(value, step, root, reverse=reverse)
    assert result["source_files"] == (sources if reverse else sources[1:])
    assert result["files"] == staged
    assert value == before
    other = {**value, "source_variant": "normal"}
    assert _relocated_cep_step(other, step, root, reverse=reverse) == other


@pytest.mark.parametrize("source", ["res_ward_without_A3_128k", "res_ward_without_A3_256k"], indirect=True)
def test_paper_staging_preserves_grid_units_and_explicit_metadata_paths(source):
    settings = yaml.safe_load(source["config"].read_text())
    metadata = source["project"].parent / "opf_metadata"
    settings["normal"] = {"country_reductions": str(metadata / "countries.csv"),
                          "frequency_reserve_root": str(metadata / "reserve")}
    source["config"].write_text(yaml.safe_dump(settings), encoding="utf-8")
    audit = json.loads(source["audit"].read_text())
    audit["config_sha256"] = adapter.sha256(source["config"])
    source["audit"].write_text(json.dumps(audit), encoding="utf-8")
    manifest = adapter.prepare_inputs(**args(source))
    case = source["case"]
    assert manifest["case_name"] == case
    original_grid = source["project"] / f"grid_cep/target_year_2030/{case}/buses.csv"
    staged_grid = source["destination"] / f"grid/target_year_2030/{case}/buses.csv"
    assert staged_grid.read_bytes() == original_grid.read_bytes()
    units = pd.read_csv(source["destination"] / f"powerplants/target_year_2030/{case}/thermal/thermal_units.csv", sep=";")
    assert set(units.group_id) == {"native-cep-group"}
    assert units.installed_capacity_mw.sum() == pytest.approx(550.)
    assert manifest["source_normal_metadata"]["2030"]["country_reductions"] == str(metadata / "countries.csv")
    assert manifest["source_normal_metadata"]["2030"]["reserve_requirements"] == str(metadata / "reserve/target_year_2030/frequency_reserves_2030_tyndp2024.csv")
    assert adapter.validate_prepared_inputs(**args(source))["ready"]


def test_machine_expansion_preserves_fcuc_representation_and_parameters():
    units, crosswalk = adapter.expand_thermal_groups(groups())
    assert len(units) == 6
    assert units.installed_capacity_mw.to_numpy() == pytest.approx(np.full(6, 550/6))
    assert units.installed_capacity_mw.sum() == pytest.approx(550)
    assert units.plant_id.is_unique
    assert set(units.group_id) == {"native-cep-group"} == set(crosswalk.source_group_id)
    assert set(units.inertia_h) == {5.0}
    assert set(units.marginal_cost_eur_mwh) == {91.0}
    assert set(units.raw_plant_type) == {"CCGT"}


@pytest.mark.parametrize("field,value", [("n_units", 0), ("n_units", 2.4), ("cap_total_mw", -1), ("inertia_h", float("nan")), ("marginal_cost_eur_mwh", float("nan"))])
def test_invalid_machine_parameters_fail_closed(field, value):
    frame = groups(); frame.loc[0, field] = value
    with pytest.raises(ValueError): adapter.expand_thermal_groups(frame)


def test_total_capacity_priority_matches_fcuc():
    frame = groups().drop(columns="cap_total_mw")
    frame["total_capacity_mw"] = 555
    units, _ = adapter.expand_thermal_groups(frame)
    assert units.installed_capacity_mw.sum() == pytest.approx(555)
    units, _ = adapter.expand_thermal_groups(frame.drop(columns="total_capacity_mw"))
    assert units.installed_capacity_mw.sum() == pytest.approx(600)


def test_actual_fcuc_static_preparation_parity(monkeypatch):
    # A separate Git worktree need not be located beside the external repos.
    from tyndp_common.settings import FCUC_REPO
    src = FCUC_REPO / "src"
    if not src.is_dir(): pytest.skip("FCUC checkout not available")
    monkeypatch.syspath_prepend(str(src))
    from fc_ruc_dcopf.thermal import prepare_thermal_generators
    parameters = pd.DataFrame([dict(country="DE", fuel_type="Gas", plant_type="CCGT", installed_capacity=1000.0, n_units=10, min_power_rel=.2, ramp_up_rate_mwh_per_h=100.0, ramp_down_rate_mwh_per_h=100.0, for_rel=.05, min_time_on_h=2.0, min_time_off_h=2.0, startup_transition_hot_to_warm_h=4.0, startup_transition_hot_to_cold_h=12.0, startup_fuel_warm_net_gj_per_mw_start=1.0, startup_fix_cost_warm_eur_per_mw_start=1.0, fuel_price_eur_mwh=30.0, co2_em_factor_kg_gj=50.0, co2_price_eur_ton=80.0)])
    native = prepare_thermal_generators(groups(), parameters, pd.DataFrame({"bus_id": ["a"]})).generators.iloc[0]
    units, _ = adapter.expand_thermal_groups(groups())
    assert native.generator_id == units.group_id.iloc[0]
    assert native.unit_count == len(units)
    assert native.p_max_mw == pytest.approx(units.installed_capacity_mw.iloc[0])
    assert native.p_max_total_mw == pytest.approx(units.installed_capacity_mw.sum())
    assert native.variable_cost_eur_per_mwh == units.marginal_cost_eur_mwh.iloc[0]
    assert native.h_s == units.inertia_h.iloc[0]


def test_new_residual_peak_moves_and_all_point_inputs_follow(source):
    manifest = adapter.prepare_inputs(**args(source))
    root = source["destination"]
    load = pd.read_csv(root / f"load/target_year_2030/{CASE}/{adapter.REQUIRED['load'][0]}")
    res = pd.read_csv(root / f"renewables/target_year_2030/{CASE}/disaggregated_res_country_bus.csv")
    selected = load[load.week == 1].iloc[0]
    assert pd.Timestamp(selected.timestamp) == pd.Timestamp("1982-01-01T01:00:00Z")
    assert selected.allocated_load_mw == 19.0
    assert res[res.week == 1].scaled_bus_generation_mw.sum() == 0.0
    assert set(res.scale_factor) == {1.0}
    assert res[res.technology == "pv"].bus_installed_capacity_mw.iloc[0] == 10.0
    for kind in ("other_res", "other_nonres"):
        path = root / f"powerplants/target_year_2030/{CASE}/{kind}_availability_country_bus_weekly.csv"
        other = pd.read_csv(path, sep=";")
        assert pd.Timestamp(other.iloc[0].peak_timestamp) == pd.Timestamp(selected.timestamp)
        assert other.iloc[0].available_capacity_mw == pytest.approx(45)
    weather = Path(manifest["weather_data_root"])
    schedule = pd.read_csv(weather / "residual_load/tyndp2024/res_load_system_peak_wide_2030_tyndp2024.csv", sep=";")
    assert schedule.iloc[0].system_peak_resload == 19.0
    assert "system_peak_h2_load" not in schedule
    assert (weather / "cep_weather_source_manifest.json").is_file()


def test_new_year_source_slot_uses_previous_calendar_year_hourly_data():
    # The actual authoritative calendar labels the week ending 1984-12-31
    # as source year 1985/week 1. Its physical peak can be in December 1984.
    schedule = pd.DataFrame({"Year": [1984, 1984, 1985, 1985], "Week": [51, 52, 1, 2],
                             "Week_End": ["1984-12-17", "1984-12-24", "1984-12-31", "1985-01-07"],
                             "timestamp": ["1984-12-12T17:00:00Z", "1984-12-17T17:00:00Z",
                                           "1984-12-28T17:00:00Z", "1985-01-05T17:00:00Z"]})
    load = {year: hourly(10) for year in (1984, 1985)}
    peak_position = adapter.non_leap_hour_index(pd.Timestamp("1984-12-28T17:00:00Z"))
    load[1984].loc[peak_position, "a"] = 100
    def read_res(technology, year):
        return hourly((3.0 if year == 1984 else 7.0) if technology == "pv" else 0.0)
    _, _, result = adapter.system_weather_sources([1984, 1985], schedule, load.__getitem__, read_res)
    slot = result[(result.Year == 1985) & (result.Week == 1)]
    assert slot.iloc[0].timestamp == "1984-12-28T17:00:00Z"
    assert slot.iloc[0].Week_End == "1984-12-31"
    assert slot.iloc[0].system_peak_resload == 97.0
    buses = pd.DataFrame({"bus_id": ["a"], "country": ["DE"]})
    peaks = adapter.sample_load_availability(slot, buses, load.__getitem__)
    assert peaks.weather_year.tolist() == [1985]
    assert peaks.allocated_load_mw.tolist() == [100]
    capacities = pd.DataFrame({"bus_id": ["a"], "technology": ["pv"], "scenario_capacity_mw": [10]})
    res = adapter.sample_res_availability(peaks, capacities, buses, read_res)
    assert set(res.weather_year) == {1985}
    assert res[res.technology == "pv"].scaled_bus_generation_mw.tolist() == [3.0]
    with pytest.raises(ValueError, match="calendar-year partition is outside"):
        adapter.system_weather_sources([1985], schedule, load.__getitem__, read_res)


def test_inspect_is_read_only_and_prepare_preserves_sources(source):
    before = {path: adapter.sha256(path) for path in source["project"].rglob("*") if path.is_file()}
    report = adapter.inspect_inputs(**args(source))
    assert report["ready"] and not source["destination"].exists()
    manifest = adapter.prepare_inputs(**args(source))
    assert manifest["source_variant"] == "cep"
    assert {path: adapter.sha256(path) for path in before} == before
    root = source["destination"]
    assert not list(root.rglob(".pre_old"))
    units = pd.read_csv(root / f"powerplants/target_year_2030/{CASE}/thermal/thermal_units.csv", sep=";")
    assert set(units.plant_id) == {f"native-cep-group|unit|{i:06d}" for i in range(1, 7)}
    assert (root / f"powerplants/target_year_2030/{CASE}/other_res_capacity_country_bus_tech.csv").is_file()
    (root / "weather_year_reduction").mkdir()
    assert adapter.validate_prepared_inputs(**args(source))["ready"]
    path = root / manifest["thermal_unit_crosswalks"]["2030"]
    path.write_text("tampered", encoding="utf-8")
    assert not adapter.validate_prepared_inputs(**args(source))["ready"]
    with pytest.raises(FileExistsError): adapter.prepare_inputs(**args(source))


def test_incomplete_stale_or_different_exports_cannot_be_staged(source):
    audit = json.loads(source["audit"].read_text()); audit["status"] = "running"
    source["audit"].write_text(json.dumps(audit))
    assert not adapter.inspect_inputs(**args(source))["ready"]
    assert not source["destination"].exists()
    audit["status"] = "passed"; audit["config_sha256"] = "wrong"
    source["audit"].write_text(json.dumps(audit))
    assert "hash is stale" in adapter.inspect_inputs(**args(source))["errors"][0]


def test_isolated_exports_use_export_root_and_keep_normal_sources(source):
    project = source["project"]
    exported = project.parent / "export_stage_2030"
    exported.mkdir()
    for domain in adapter.CEP_DOMAINS:
        shutil.copytree(project / f"{domain}_cep", exported / f"{domain}_cep")
    shutil.copytree(project / "timeseries/fcrucopf_cep", exported / "timeseries/fcrucopf_cep")
    # Conflicting old outputs below the shared project must never be selected.
    (project / f"powerplants_cep/target_year_2030/{CASE}/thermal_groups.csv").write_text("stale shared export")
    settings = yaml.safe_load(source["config"].read_text())
    settings["export_root"] = str(exported)
    source["config"].write_text(yaml.safe_dump(settings))
    audit = json.loads(source["audit"].read_text())
    audit["config_sha256"] = adapter.sha256(source["config"])
    source["audit"].write_text(json.dumps(audit))
    manifest = adapter.prepare_inputs(**args(source))
    assert manifest["years"] == [2030]
    assert manifest["source_export_root"] == str(exported)
    assert manifest["export_timeseries_roots"]["2030"] == str(exported / "timeseries/fcrucopf_cep")
    pinned = {Path(item["path"]) for item in manifest["source_files"]}
    assert exported / f"grid_cep/target_year_2030/{CASE}/buses.csv" in pinned
    assert project / f"load/target_year_2030/{CASE}/{adapter.REQUIRED['load'][0]}" in pinned
    assert adapter.validate_prepared_inputs(**args(source))["ready"]
    assert not (source["destination"] / "grid/target_year_2040").exists()


def test_staging_cannot_overlap_separate_export_root(source):
    settings = yaml.safe_load(source["config"].read_text())
    settings["export_root"] = str(source["destination"].parent)
    source["config"].write_text(yaml.safe_dump(settings))
    report = adapter.inspect_inputs(**args(source))
    assert not report["ready"]
    assert "Destination must be isolated" in report["errors"][0]


@pytest.mark.parametrize("audited", [True, False])
def test_export_weather_selection_excludes_extra_normal_years(source, audited):
    project = source["project"]
    load_path = project / f"load/target_year_2030/{CASE}/{adapter.REQUIRED['load'][0]}"
    peaks = adapter.read_table(load_path)
    extra = peaks.assign(weather_year=2017, timestamp=peaks.timestamp.str.replace("1982", "2017"))
    write_csv(load_path, pd.concat([peaks, extra], ignore_index=True))
    calendar_path = project.parent / "DATA/residual_load/tyndp2024/res_load_system_peak_wide_2030_tyndp2024.csv"
    calendar = adapter.read_table(calendar_path)
    extra = calendar.assign(Year=2017, Week_End=calendar.Week_End.str.replace("1982", "2017"),
                            timestamp=calendar.timestamp.str.replace("1982", "2017"))
    write_csv(calendar_path, pd.concat([calendar, extra], ignore_index=True))
    dsr_path = project / f"dsr/target_year_2030/{CASE}/dsr_availability_country_bus_weekly.csv"
    write_csv(dsr_path, pd.DataFrame({"weather_year": [1982, 2017], "week": [1, 1], "availability_factor": [.8, .1]}))
    if audited:
        audit = json.loads(source["audit"].read_text())
        audit["export_weather_years"] = [1982]
        source["audit"].write_text(json.dumps(audit))
    # No 2017 hourly export/load partition exists; it must not be requested.
    manifest = adapter.prepare_inputs(**args(source))
    selection = manifest["weather_selection"]["2030"]
    assert selection["selected_weather_years"] == [1982]
    assert selection["excluded_normal_peak_weather_years"] == [2017]
    assert selection["source"] == ("cep_audit.export_weather_years" if audited else "cep_hourly_manifest.weather_years")
    assert manifest["filtered_weather_tables"]
    staged = source["destination"]
    for path in (staged / f"load/target_year_2030/{CASE}/{adapter.REQUIRED['load'][0]}",
                 staged / f"renewables/target_year_2030/{CASE}/disaggregated_res_country_bus.csv",
                 staged / f"dsr/target_year_2030/{CASE}/dsr_availability_country_bus_weekly.csv"):
        assert set(adapter.read_table(path).weather_year) == {1982}
    schedule = adapter.read_table(staged / "weather_source/residual_load/tyndp2024/res_load_system_peak_wide_2030_tyndp2024.csv")
    assert set(schedule.Year) == {1982}
    assert adapter.validate_prepared_inputs(**args(source))["ready"]


@pytest.mark.parametrize("missing", ["export", "normal_peaks", "calendar", "hourly_load"])
def test_missing_selected_weather_source_fails_without_narrowing_selection(source, missing):
    audit = json.loads(source["audit"].read_text())
    audit["export_weather_years"] = [1982]
    if missing in {"export", "normal_peaks"}:
        audit["export_weather_years"].append(1983)
    source["audit"].write_text(json.dumps(audit))
    if missing == "normal_peaks":
        path = source["project"] / "timeseries/fcrucopf_cep/cep_manifest_2030.json"
        manifest = json.loads(path.read_text())
        manifest["weather_years"] = [1982, 1983]
        path.write_text(json.dumps(manifest))
    if missing == "calendar":
        path = source["project"].parent / "DATA/residual_load/tyndp2024/res_load_system_peak_wide_2030_tyndp2024.csv"
        write_csv(path, adapter.read_table(path).assign(Year=1983))
    if missing == "hourly_load":
        path = source["project"] / f"timeseries/fcrucopf/hourly/load/target_year=2030/network_case={CASE}/weather_year=1982/data.parquet"
        path.unlink()
    report = adapter.inspect_inputs(**args(source))
    assert not report["ready"]
    assert not source["destination"].exists()
    expected = {"export": "CEP hourly store lacks selected", "normal_peaks": "Normal load peaks lack selected",
                "calendar": "Normal peak calendar lacks selected", "hourly_load": "Missing/incomplete unchanged hourly load"}
    assert expected[missing] in report["errors"][0]


def test_missing_hourly_positive_capacity_and_invalid_steps_fail():
    peak = pd.DataFrame({"bus": ["a"], "timestamp": ["1982-03-01T00:00:00Z"], "weather_year": [1982], "week": [9]})
    capacity = pd.DataFrame({"bus_id": ["a"], "technology": ["pv"], "scenario_capacity_mw": [10]})
    buses = pd.DataFrame({"bus_id": ["a"], "country": ["DE"]})
    with pytest.raises(ValueError, match="Missing CEP generation"):
        adapter.sample_res_availability(peak, capacity, buses, lambda *_: hourly().drop(columns="a"))
    with pytest.raises(ValueError, match="Invalid 8760"):
        adapter.sample_res_availability(peak, capacity, buses, lambda *_: hourly().iloc[:-1])
    peak.loc[0, "timestamp"] = "1984-02-29T00:00:00Z"; peak.loc[0, "weather_year"] = 1984
    with pytest.raises(ValueError, match="unsupported leap day"):
        adapter.sample_res_availability(peak, capacity, buses, lambda *_: hourly())


def test_stale_checked_export_hash_is_rejected(source):
    audited = source["project"] / f"grid_cep/target_year_2030/{CASE}/lines.csv"
    report = json.loads(source["audit"].read_text())
    report["checked_files"] = [{"path": str(audited), "sha256": adapter.sha256(audited)}]
    source["audit"].write_text(json.dumps(report))
    audited.write_text("changed after audit", encoding="utf-8")
    assert "audited source changed" in adapter.inspect_inputs(**args(source))["errors"][0]
    assert not source["destination"].exists()


def test_source_mutation_during_generation_prevents_commit(source, monkeypatch):
    original = adapter.sample_res_availability
    changed = source["project"] / f"timeseries/fcrucopf/hourly/load/target_year=2030/network_case={CASE}/weather_year=1982/data.parquet"
    def mutate_after_read(*positional, **keywords):
        result = original(*positional, **keywords)
        changed.write_bytes(changed.read_bytes() + b"changed")
        return result
    monkeypatch.setattr(adapter, "sample_res_availability", mutate_after_read)
    with pytest.raises(OSError, match="Source changed during preparation"):
        adapter.prepare_inputs(**args(source))
    assert not source["destination"].exists()


def test_obsolete_derived_manifests_excluded_and_duplicates_detected(source):
    name = "availability_weekly_specific_timestamp_manifest_tyndp2024.json"
    (source["static"] / name).write_text('{"stale_normal_peak":true}')
    folder = source["project"] / f"powerplants_cep/target_year_2030/{CASE}"
    (folder / name).write_text('{"stale_normal_peak":true}')
    manifest = adapter.prepare_inputs(**args(source))
    assert not list(source["destination"].rglob(name))
    assert manifest["excluded_derived_manifest_patterns"]
    duplicate = source["destination"] / f"renewables/target_year_2030/{CASE}/extra/disaggregated_res_country_bus.csv"
    duplicate.parent.mkdir(); duplicate.write_text("duplicate")
    report = adapter.validate_prepared_inputs(**args(source))
    assert not report["ready"] and "Expected one active" in report["errors"][0]


def test_unallocated_zero_load_bus_matches_fcuc_zero_reindex():
    schedule = pd.DataFrame({"Year": [1982], "Week": [1], "timestamp": ["1982-01-01T00:00:00Z"]})
    buses = pd.DataFrame({"bus_id": ["a", "dc_without_load"], "country": ["DE", "DE"]})
    sampled = adapter.sample_load_availability(schedule, buses, lambda _: hourly(10))
    assert sampled.set_index("bus").loc["dc_without_load", "allocated_load_mw"] == 0.0
    assert sampled.set_index("bus").loc["a", "allocated_load_mw"] == 10.0
