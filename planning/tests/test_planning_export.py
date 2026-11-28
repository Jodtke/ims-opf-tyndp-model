from __future__ import annotations

import sys
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from planning import export_cep  # noqa: E402
from planning.common import export_project_root, variant_timeseries_root
from planning.production import fcuc_export_roots, local_fcuc_configs
from planning.common import DEFAULTS  # noqa: E402
from planning.inputs import Carryover  # noqa: E402
from planning.run_cep import next_carryover  # noqa: E402

CASE = "case"


def make_settings(root: Path) -> dict:
    settings = {key: value for key, value in DEFAULTS.items()}
    settings.update({"project_root": str(root), "data_root": str(root / "DATA"), "network_case": CASE})
    settings["network"] = dict(DEFAULTS["network"], line_parameter_templates_csv=str(root / "templates.csv"))
    return settings


@pytest.mark.parametrize("previous", ["results/inputs", "run/model_inputs"])
def test_compact_input_snapshot_reads_legacy_but_writes_central_inputs(tmp_path, previous):
    from planning.common import model_inputs_dir

    settings = make_settings(tmp_path)
    settings.update(storage_layout="compact", horizons=[2030], output_root=str(tmp_path),
                    input_root=str(tmp_path / "shared_inputs"))
    old = tmp_path / previous
    old.mkdir(parents=True)
    new = tmp_path / "shared_inputs/2030"
    assert model_inputs_dir(settings, 2030) == old
    assert model_inputs_dir(settings, 2030, for_write=True) == new
    new.mkdir(parents=True)
    assert model_inputs_dir(settings, 2030) == new


def test_flat_source_metadata_consolidation_preserves_reader_contracts(tmp_path):
    import hashlib

    settings = make_settings(tmp_path)
    settings.update(model_layout="flat", storage_layout="compact", horizons=[2030],
                    export_root=str(tmp_path / "model"), output_root=str(tmp_path))
    model = tmp_path / "model"
    manifest_path = tmp_path / "results/manifest.json"
    manifest_path.parent.mkdir()
    existing = {"previous.json": {"sha256": "old", "content": {"original": True}}}
    manifest_path.write_text(json.dumps({"objective": 42., "source_metadata": existing}), encoding="utf-8")
    sidecars = {}
    for pattern in export_cep.SOURCE_METADATA_PATHS:
        path = model / pattern.format(year=2030)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps({"source": pattern, "target": 2030}).encode("utf-8")
        path.write_bytes(raw)
        sidecars[path.relative_to(model).as_posix()] = raw
    required = ["grid/scenario_manifest.json", "grid/reduced_plants_map_load_share.json",
                "renewables/unknown_manifest.json"]
    for relative in required:
        path = model / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"reader": true}', encoding="utf-8")

    assert len(export_cep.source_metadata_files(settings, 2030)) == len(sidecars)
    removed = export_cep.consolidate_source_metadata(settings, 2030)
    assert len(removed) == len(sidecars)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["objective"] == 42.
    assert manifest["source_metadata"]["previous.json"] == existing["previous.json"]
    for relative, raw in sidecars.items():
        assert manifest["source_metadata"][relative] == {
            "sha256": hashlib.sha256(raw).hexdigest(), "content": json.loads(raw)}
        assert not (model / relative).exists()
    assert all((model / relative).is_file() for relative in required)
    # A repeated consolidation changes neither old metadata nor the manifest hash.
    saved = manifest_path.read_bytes()
    assert export_cep.consolidate_source_metadata(settings, 2030) == []
    assert manifest_path.read_bytes() == saved


@pytest.mark.parametrize("failure", ["write", "read_back", "invalid_source"])
def test_source_metadata_failure_retains_sidecar(tmp_path, monkeypatch, failure):
    settings = make_settings(tmp_path)
    settings.update(model_layout="flat", storage_layout="compact", horizons=[2030],
                    export_root=str(tmp_path / "model"), output_root=str(tmp_path))
    path = tmp_path / "model/grid/tyndp_project_policy.json"
    path.parent.mkdir(parents=True)
    path.write_text("invalid" if failure == "invalid_source" else '{"policy": "committed"}', encoding="utf-8")
    manifest = tmp_path / "results/manifest.json"
    manifest.parent.mkdir()
    manifest.write_text('{"objective": 42}', encoding="utf-8")
    if failure == "write":
        def failed_write(*args):
            raise OSError("share unavailable")
        monkeypatch.setattr(export_cep, "atomic_write_json", failed_write)
    elif failure == "read_back":
        monkeypatch.setattr(export_cep, "atomic_write_json", lambda *args: None)
    assert export_cep.consolidate_source_metadata(settings, 2030) == []
    assert path.is_file()
    assert json.loads(manifest.read_text(encoding="utf-8")) == {"objective": 42}


def test_source_metadata_keeps_normal_layout_unchanged():
    assert export_cep.source_metadata_files({}, 2030) == []
    assert export_cep.consolidate_source_metadata({}, 2030) == []


@pytest.mark.parametrize("embedded", [False, True])
def test_export_audit_reads_h2_metadata_and_pins_its_actual_container(tmp_path, embedded):
    from planning.audit_cep_export import load_export_metadata
    sidecar, manifest = tmp_path / "h2_storage.json", tmp_path / "manifest.json"
    payload = {"required_capacity_mwh": 123., "reference_soc_fraction": .5}
    if embedded:
        manifest.write_text(json.dumps({"source_metadata": {
            "hydrogen/h2_storage.json": {"content": payload, "sha256": "original-file-hash"}}}))
        # A leftover old sidecar must not override the admitted embedded record.
        sidecar.write_text('{"required_capacity_mwh": 99}')
    else:
        manifest.write_text('{"objective": {}}')
        sidecar.write_text(json.dumps(payload))
    value, pinned = load_export_metadata(sidecar, manifest,
                                         "source_metadata", "hydrogen/h2_storage.json", "content")
    assert value == payload
    assert pinned == (manifest if embedded else sidecar)


def test_export_audit_rejects_invalid_embedded_metadata_without_legacy_fallback(tmp_path):
    from planning.audit_cep_export import load_export_metadata
    sidecar, manifest = tmp_path / "cep_manifest_2030.json", tmp_path / "manifest.json"
    sidecar.write_text('{"target_year": 2030}')
    manifest.write_text('{"cep_exports": {"2030": null}}')
    with pytest.raises(RuntimeError, match="Invalid embedded export metadata"):
        load_export_metadata(sidecar, manifest, "cep_exports", "2030")


@pytest.mark.parametrize("flat", [False, True])
def test_grid_export_adds_standard_circuits_in_parallel(tmp_path, flat):
    grid = tmp_path / "grid" / "target_year_2040" / CASE
    grid.mkdir(parents=True)
    pd.DataFrame(
        {
            "line_id": ["l1", "l2"],
            "u": ["a", "b"],
            "v": ["b", "c"],
            "voltage": [380.0, 220.0],
            "s_nom": [1700.0, 500.0],
            "circuits": [1.0, 1.0],
            "r_eq": [2.0, 4.0],
            "x_eq": [20.0, 40.0],
            "b": [0.001, 0.0005],
            "length": [100_000.0, 50_000.0],
        }
    ).to_csv(grid / "lines.csv", sep=";", index=False)
    pd.DataFrame({"link_id": ["d1"], "bus0": ["a"], "bus1": ["c"], "p_nom": [1000.0]}).to_csv(
        grid / "links.csv", sep=";", index=False
    )
    (grid / "buses.csv").write_text("bus_id;country\na;X\n", encoding="utf-8")
    pd.DataFrame(
        {
            "voltage_class": [220, 380],
            "template_s_nom_per_circuit_mva_median": [500.0, 1700.0],
            "template_r_per_km_median": [6e-5, 2e-5],
            "template_x_per_km_median": [3e-4, 2e-4],
            "template_b_per_km_median": [4e-9, 1e-8],
        }
    ).to_csv(tmp_path / "templates.csv", sep=";", index=False)
    result = SimpleNamespace(
        lines=pd.DataFrame({"line_id": ["l1", "l2"], "s_nom_mw": [1700.0, 500.0], "s_opt_mw": [3400.0, 500.0]}),
        links=pd.DataFrame({"link_id": ["link:d1"], "p_nom_mw": [1000.0], "p_opt_mw": [1500.0]}),
    )
    settings = make_settings(tmp_path)
    if flat:
        settings.update(model_layout="flat", horizons=[2040], export_root=str(tmp_path / "model"))
        (grid / "diagnostic").mkdir()
        (grid / "diagnostic/summary.csv").write_bytes(b"kind;count\nline;2\n")
        (grid / "map.svg").write_bytes(b"<svg/>")
    target = export_cep.export_grid(settings, 2040, result)
    assert target == (tmp_path / "model/grid" if flat else tmp_path / "grid_cep" / "target_year_2040" / CASE)
    if flat:
        assert not (target / "diagnostics.zip").exists()
        assert not (target / "diagnostic").exists()
        assert not (target / "map.svg").exists()
        assert (grid / "diagnostic/summary.csv").is_file()
        assert (grid / "map.svg").is_file()
    lines = pd.read_csv(target / "lines.csv", sep=";").set_index("line_id")
    assert lines.loc["l1", "s_nom"] == pytest.approx(3400.0)
    assert lines.loc["l1", "circuits"] == pytest.approx(2.0)
    # One new 380-kV circuit of 2e-4 ohm/m x 100 km = 20 ohm in parallel with 20 ohm.
    assert lines.loc["l1", "x_eq"] == pytest.approx(10.0)
    assert lines.loc["l2", "s_nom"] == pytest.approx(500.0)
    links = pd.read_csv(target / "links.csv", sep=";")
    assert links.loc[0, "p_nom"] == pytest.approx(1500.0)
    assert (target / "buses.csv").exists()


@pytest.mark.parametrize("flat", [False, True])
def test_bess_and_powerplant_exports_follow_the_fcruc_contract(tmp_path, flat):
    settings = make_settings(tmp_path)
    if flat:
        settings.update(model_layout="flat", horizons=[2030], export_root=str(tmp_path / "model"))
    result = SimpleNamespace(
        bess=pd.DataFrame(
            {
                "bus_id": ["a", "b"],
                "model_country": ["X", "X"],
                "brownfield_mw": [10.0, 0.0],
                "optimal_mw": [50.0, 0.0],
                "added_mw": [40.0, 0.0],
                "energy_mwh": [100.0, 0.0],
                "eta_charge": [0.95, 0.95],
                "eta_discharge": [0.95, 0.95],
            }
        ),
        gas=pd.DataFrame({"bus_id": ["a"], "carrier": ["ccgt"], "model_country": ["X"], "optimal_mw": [450.0]}),
        electrolysers=pd.DataFrame(
            {"country": ["X", "X"], "bus_id": ["a", "b"], "efficiency": [0.68, 0.68], "power_mw": [30.0, 70.0]}
        ),
    )
    bess_dir = export_cep.export_bess(settings, 2030, result)
    bess = pd.read_csv(bess_dir / "bess_capacity_country_bus.csv", sep=";")
    assert {"unit_id", "bus_id", "charging_power_mw", "discharging_power_mw", "capacity_mwh", "eff"} <= set(bess)
    assert len(bess) == 1 and bess.loc[0, "eff"] == pytest.approx(0.9025)

    thermal = tmp_path / "powerplants" / "target_year_2030" / CASE / "thermal"
    thermal.mkdir(parents=True)
    pd.DataFrame(
        {
            "group_id": ["g_ccgt", "g_nuc"],
            "country": ["X", "X"],
            "bus_id": ["b", "b"],
            "fuel_code": ["B04", "B14"],
            "tech_norm": ["CCGT", "Nuclear"],
            "chp": [False, False],
            "n_units": [2, 1],
            "installed_capacity_mw": [200.0, 1000.0],
            "cap_total_mw": [400.0, 1000.0],
            "raw_fuel_type": ["Gas", "Nuclear"],
            "raw_plant_type": ["CCGT", "Nuclear"],
        }
    ).to_csv(thermal / "thermal_groups.csv", sep=";", index=False)
    (thermal / "thermal_units.csv").write_text("stale\n", encoding="utf-8")
    (tmp_path / "powerplants" / "thermal_parameters_2030_consolidated.csv").write_text("country\nX\n", encoding="utf-8")
    target = export_cep.export_powerplants(settings, 2030, result)
    groups = pd.read_csv(target / "thermal" / "thermal_groups.csv", sep=";")
    assert "g_ccgt" not in set(groups["group_id"])
    planned = groups[groups["fallback_stage"].eq("cep")].iloc[0]
    assert planned["bus_id"] == "a" and planned["n_units"] == 3
    assert planned["cap_total_mw"] == pytest.approx(450.0)
    assert planned["installed_capacity_mw"] * planned["n_units"] == pytest.approx(450.0)
    assert not (target / "thermal" / "thermal_units.csv").exists()
    from planning.common import export_domain_root
    assert (export_domain_root(settings, "powerplants") / "thermal_parameters_2030_consolidated.csv").exists()

    normal = tmp_path / "electrolyser" / "target_year_2030"
    normal.mkdir(parents=True)
    (normal / CASE).mkdir()
    pd.DataFrame(
        {
            "country": ["DE", "NO", "XX"],
            "eff": 0.68,
            "power_mw": [300.0, 100.0, 0.0],
            "capacity_mwh": [0.0, 50.0, 1000.0],
        }
    ).to_csv(normal / "electrolyser_power.csv", sep=";", index=False)
    result.h2_weeks = pd.DataFrame({"swing_up_mwh": [165.375, 20.0], "swing_down_mwh": [110.25, 5.0]})
    electrolyser = export_cep.export_electrolysers(settings, 2030, result)
    connection = pd.read_csv((electrolyser if flat else electrolyser / CASE) / "electrolyser_bus.csv", sep=";").set_index("connection_bus_id")
    assert connection["power_mw"].to_dict() == pytest.approx({"a": 30.0, "b": 70.0})
    assert set(connection["country"]) == {"X"}
    # Anchor at half the store: 2 x 165.4 MWh; the extra over the TYNDP 50 MWh
    # follows the electrolyser power, rows without power stay untouched.
    power = pd.read_csv(electrolyser / "electrolyser_power.csv", sep=";").set_index("country")
    assert power.loc[["DE", "NO"], "capacity_mwh"].sum() == pytest.approx(330.75)
    assert power.loc["DE", "capacity_mwh"] == pytest.approx(0.75 * 280.75)
    assert power.loc["XX", "capacity_mwh"] == pytest.approx(1000.0)
    assert power.loc["NO", "capacity_mwh_tyndp"] == pytest.approx(50.0)
    # The normal variant keeps the TYNDP store.
    assert pd.read_csv(normal / "electrolyser_power.csv", sep=";")["capacity_mwh"].tolist() == [0.0, 50.0, 1000.0]


def test_carryover_spreads_additions_over_raw_buses():
    context = SimpleNamespace(
        bus_map=pd.DataFrame({"bus_id": ["r1", "r2", "r3"], "bus_id_red": ["A", "A", "B"]}),
    )
    result = SimpleNamespace(
        gas=pd.DataFrame({"bus_id": ["A"], "carrier": ["ocgt"], "added_mw": [100.0]}),
        bess=pd.DataFrame({"bus_id": ["B"], "added_mw": [30.0]}),
        lines=pd.DataFrame({"bus0": ["A"], "bus1": ["B"], "s_nom_mw": [100.0], "s_opt_mw": [150.0]}),
        synthetic_inertia=pd.DataFrame({"area": ["CESA"], "si_optimal_mws": [5.0]}),
    )
    cells = pd.DataFrame({"cell_id": ["pv|0_0", "pv|0_1"], "added_mw": [5.0, 0.0]})
    carried = next_carryover(Carryover(), context, result, cells)
    assert carried.gas_raw["added_mw"].tolist() == pytest.approx([50.0, 50.0])
    assert set(carried.gas_raw["raw_bus"]) == {"r1", "r2"}
    assert carried.bess_raw["raw_bus"].tolist() == ["r3"]
    assert carried.line_raw.iloc[0][["raw_bus0", "raw_bus1"]].tolist() == ["r1", "r3"]
    assert carried.res_cells["cell_id"].tolist() == ["pv|0_0"]
    assert carried.synthetic_inertia_mws == {"CESA": 5.0}
    assert np.isclose(carried.line_raw.iloc[0]["added_mw"], 50.0)


def test_local_export_paths_keep_input_roots_unchanged(tmp_path):
    source, local = tmp_path / "network_inputs", tmp_path / "GTCEP"
    settings = make_settings(source)
    settings["export_root"] = str(local)
    for domain in ("grid", "powerplants", "renewables", "electrolyser"):
        path = source / domain / "target_year_2030/case/example.csv"
        assert export_cep.variant_path(path, settings) == local / (domain + "_cep") / "target_year_2030/case/example.csv"
    assert variant_timeseries_root(settings) == local / "timeseries/fcrucopf_cep"
    assert settings["project_root"] == str(source)


@pytest.mark.parametrize("root_template, relative", [
    ("{project_root}/exports", "exports"),
    ("{output_root}/exports", "planning_cep/exports"),
])
def test_export_root_placeholders_keep_domains_and_readers_aligned(tmp_path, root_template, relative):
    settings = make_settings(tmp_path)
    settings["export_root"] = root_template
    destination = tmp_path / relative
    assert export_project_root(settings) == destination
    source = tmp_path / "grid/target_year_2030/case/buses.csv"
    assert export_cep.variant_path(source, settings) == destination / "grid_cep/target_year_2030/case/buses.csv"
    assert variant_timeseries_root(settings) == destination / "timeseries/fcrucopf_cep"
    roots = fcuc_export_roots(settings, 2030)
    assert Path(roots["grid_root"]) == destination / "grid_cep"
    assert Path(roots["timeseries_root"]) == destination / "timeseries/fcrucopf_cep"


def test_production_reader_paths_cover_all_export_domains(tmp_path):
    source, local = tmp_path / "network_inputs", tmp_path / "GTCEP"
    settings = make_settings(source)
    settings["export_root"] = str(local)
    original = {"project_root": str(source), "input_marker": "preserve"}
    template = tmp_path / "reader.json"
    template.write_text(json.dumps(original), encoding="utf-8")
    directory = local / "runs" / "new_run"
    payloads, paths = local_fcuc_configs(settings, {2030: template, 2040: template}, directory)
    for year in (2030, 2040):
        roots = fcuc_export_roots(settings, year)
        assert roots["timeseries_root"] == str(local / "timeseries/fcrucopf_cep")
        for domain in ("powerplants", "grid", "bess", "electrolyser"):
            assert roots[domain + "_root"] == str(local / (domain + "_cep"))
        from planning.common import year_path
        metadata = {key: str(year_path(settings, "normal." + key, year))
                    for key in ("frequency_reserve_root", "inertia_factors_path", "country_reductions")}
        assert payloads[str(year)] == dict(original, target_year=year, network_case="case", **roots, **metadata)
        assert paths[str(year)] == str(directory / f"fcuc_{year}.json")
    assert json.loads(template.read_text()) == original
    assert not directory.exists()


def test_battery_export_writes_only_to_local_destination(tmp_path):
    from types import SimpleNamespace
    source, local = tmp_path / "source", tmp_path / "GTCEP"
    settings = make_settings(source)
    settings["export_root"] = str(local)
    result = SimpleNamespace(bess=pd.DataFrame({"bus_id": ["a"], "model_country": ["X"],
        "optimal_mw": [50.], "brownfield_mw": [10.], "added_mw": [40.],
        "energy_mwh": [200.], "eta_charge": [.9], "eta_discharge": [.9]}))
    target = export_cep.export_bess(settings, 2030, result)
    assert target == local / "bess_cep/target_year_2030/case"
    assert (target / "bess_capacity_country_bus.csv").is_file()
    assert not (source / "bess_cep").exists()


def test_hourly_export_retries_transient_existing_directory_error(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)
    source, target = tmp_path / "normal", tmp_path / "export"
    monkeypatch.setattr(export_cep, "year_path", lambda *args: source)
    monkeypatch.setattr(export_cep, "variant_timeseries_root", lambda *args: target)
    monkeypatch.setattr(export_cep, "_copy_tree", lambda *args: None)
    monkeypatch.setattr(export_cep, "HOURS_PER_YEAR", 2)
    original_read = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda *args: pd.DataFrame({"timestep": [1, 2]}))
    original_mkdir, failures = Path.mkdir, []
    def transient_directory(path, *args, **kwargs):
        if "technology=onwind" in path.parts and not failures:
            failures.append(path)
            raise FileExistsError(183, "directory metadata temporarily unavailable")
        return original_mkdir(path, *args, **kwargs)
    monkeypatch.setattr(Path, "mkdir", transient_directory)
    cells = pd.DataFrame(columns=["technology", "capacity_mw", "bus_id"])
    export_cep.export_timeseries(settings, 2030, cells, pd.DataFrame(), [1982])
    assert len(failures) == 1
    parts = list(target.rglob("data.parquet"))
    assert len(parts) == 3
    for path in parts:
        assert original_read(path).timestep.tolist() == [1, 2]
    assert not (target / "cep_manifest_2030.json").exists()
    assert json.loads((target / "manifest.json").read_text())["cep_exports"]["2030"] == {
        "target_year": 2030, "network_case": "case", "weather_years": [1982], "source": "planning_cep"}


def test_compact_hourly_reexport_preserves_calendar_provenance(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from timeseries.timeseries_store import (compact_timeseries_store, hourly_partition_path,
                                             partition_metadata, read_parquet_partition)

    source, target = tmp_path / "normal", tmp_path / "export"
    path = hourly_partition_path(source, "load", target_year=2030, network_case="case", weather_year=1982)
    path.parent.mkdir(parents=True)
    frame = pd.DataFrame({"timestep": [1, 2], "a": [3., 4.]})
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata({**table.schema.metadata, b"calendar_imputation": b"repeat_dec30"})
    pq.write_table(table, path)
    (source / "manifest.json").write_text("{}", encoding="utf-8")
    compact_timeseries_store(source, remove_sources=True)
    settings = make_settings(tmp_path)
    settings["storage_layout"] = "compact"
    monkeypatch.setattr(export_cep, "year_path", lambda *args: source)
    monkeypatch.setattr(export_cep, "variant_timeseries_root", lambda *args: target)
    monkeypatch.setattr(export_cep, "HOURS_PER_YEAR", 2)
    cells = pd.DataFrame(columns=["technology", "capacity_mw", "bus_id"])
    export_cep.export_timeseries(settings, 2030, cells, pd.DataFrame(), [1982])
    copied = target / path.relative_to(source)
    assert not copied.exists()
    pd.testing.assert_frame_equal(read_parquet_partition(copied), frame)
    assert partition_metadata(copied)[b"calendar_imputation"] == b"repeat_dec30"
    manifest = json.loads((target / "manifest.json").read_text())
    assert manifest["cep_exports"]["2030"]["weather_years"] == [1982]
    assert not (target / "cep_manifest_2030.json").exists()


def test_flat_model_uses_the_same_source_values_without_repeated_selectors(tmp_path):
    from planning.common import variant_domain_dir, export_domain_root, year_path
    settings = make_settings(tmp_path)
    settings.update(model_layout="flat", horizons=[2030], export_root=str(tmp_path / "model"))
    assert export_cep.variant_path(tmp_path / "grid/target_year_2030/case", settings) == tmp_path / "model/grid"
    assert export_cep.variant_path(year_path(settings, "res.cells_dir", 2030), settings) == tmp_path / "model/renewables"
    assert variant_domain_dir(settings, "electrolyser", 2030, include_case=False) == tmp_path / "model/hydrogen"
    assert export_domain_root(settings, "powerplants") == tmp_path / "model/powerplants"
    payload = fcuc_export_roots(settings, 2030)
    assert payload["static_layout"] == "flat"
    assert Path(payload["grid_root"]) == tmp_path / "model/grid"
    with pytest.raises(ValueError, match="one target year"):
        variant_domain_dir(dict(settings, horizons=[2030, 2040]), "grid", 2030)


def test_support_archive_preserves_bytes_and_retains_model_inputs(tmp_path):
    import zipfile
    from planning.artifacts import archive_support_files
    root = tmp_path / "grid"
    (root / "diagnostic").mkdir(parents=True)
    model = root / "lines.csv"
    model.write_bytes(b"line_id;mw\na;1000\n")
    evidence = root / "diagnostic/summary.csv"
    evidence.write_bytes(b"kind;count\nac;3\n")
    image = root / "map.svg"
    image.write_bytes(b"<svg>original grid</svg>")
    rows = archive_support_files(root, [evidence, image], root / "diagnostics.zip")
    assert len(rows) == 2 and not evidence.exists() and not image.exists()
    assert model.read_bytes() == b"line_id;mw\na;1000\n"
    assert not (root / "diagnostic").exists()
    with zipfile.ZipFile(root / "diagnostics.zip") as archive:
        assert archive.read("diagnostic/summary.csv") == b"kind;count\nac;3\n"
        assert archive.read("map.svg") == b"<svg>original grid</svg>"
    outside = tmp_path / "outside.txt"
    outside.write_text("keep")
    with pytest.raises(ValueError, match="escapes"):
        archive_support_files(root, [outside], root / "other.zip")
    assert outside.read_text() == "keep"


def test_flat_relocation_keeps_file_provenance_unambiguous(tmp_path):
    from planning.artifacts import _relocated_cep_step
    old, new = tmp_path / "model/powerplants_cep", tmp_path / "model/powerplants"
    leaf = old / "target_year_2030/case"
    step = {"mappings": [{"from": str(old), "to": str(new), "forward_only": True},
                         {"from": str(leaf), "to": str(new)},
                         {"from": str(old / "parameters.csv"), "to": str(new / "parameters.csv")} ]}
    original = {"files": [str(leaf / "thermal/groups.csv"), str(old / "parameters.csv")]}
    moved = _relocated_cep_step(original, step, tmp_path, reverse=False)
    assert moved["files"] == [str(new / "thermal/groups.csv"), str(new / "parameters.csv")]
    assert _relocated_cep_step(moved, step, tmp_path, reverse=True) == original


def test_relocation_does_not_repin_an_unchanged_source_with_identical_old_bytes(tmp_path):
    from planning.artifacts import _relocated_cep_step
    step = {"mappings": [], "metadata_changes": [{"from": str(tmp_path / "export/manifest.json"),
            "to": str(tmp_path / "model/manifest.json"), "old_sha256": "same-original-bytes", "new_sha256": "edited-copy"}]}
    source = {"path": str(tmp_path / "inputs/manifest.json"), "sha256": "same-original-bytes"}
    assert _relocated_cep_step(source, step, tmp_path, reverse=False) == source
