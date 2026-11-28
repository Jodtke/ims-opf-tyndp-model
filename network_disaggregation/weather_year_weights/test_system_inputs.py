"""Exercise source validation without executing the probability script body."""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def helpers():
    source_path = Path(__file__).with_name("weather_year_probabilities_generation.py")
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    names = {"_load_cep_system_inputs", "_parse_args", "_write_outputs", "_top_n_mean", "_monthly_residual_load_metrics"}
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {
        "argparse": argparse, "hashlib": hashlib, "io": io, "json": json,
        "Path": Path, "np": np, "pd": pd, "os": os, "datetime": datetime,
        "TAIL_TOP_N_HOURS": 24,
        "TYNDP_TARGET_YEARS": (2030, 2040),
        "MAINTENANCE_INPUT_ROOT": Path("unused-maintenance"),
        "DEFAULT_DATA_ROOT": Path("unused-data"),
    }
    # Importing this legacy script would parse argv and write real weights.
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source_path), "exec"), namespace)
    return namespace


@pytest.fixture
def source_fixture(tmp_path):
    root = tmp_path / "weather_source"
    paths = {
        "load": root / "load/tyndp2024/load_hourly_wide_2030_tyndp2024.csv",
        "res": root / "res/tyndp2024/res_hourly_wide_2030_tyndp2024.csv",
        "source_peak_schedule": root / "residual_load/tyndp2024/res_load_system_peak_wide_2030_tyndp2024.csv",
    }
    stamps = ["1982-01-01 00:00:00", "1982-01-01 01:00:00", "1982-01-01 02:00:00"]
    frames = {
        "load": pd.DataFrame({"Timestamp": stamps, "CEP_SYSTEM": [100.0, 200.0, 150.0]}),
        "res": pd.DataFrame({"Timestamp": stamps, "CEP_SYSTEM": [40.0, 250.0, 30.0]}),
        "source_peak_schedule": pd.DataFrame({
            "Year": [1982], "Week": [1], "Week_End": ["1982-01-07 23:00:00"],
            "timestamp": [stamps[0]], "system_peak_load": [100.0],
            "system_peak_gen": [40.0], "system_peak_resload": [60.0],
        }),
    }
    for name, frame in frames.items():
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(paths[name], sep=";", index=False)
    manifest = {
        "schema_version": 1, "source_variant": "cep", "representation": "system_totals",
        "system_column": "CEP_SYSTEM", "target_years": [2030, 2040],
    }
    manifest_path = root / "cep_weather_source_manifest.json"

    def bind_files():
        manifest["files"] = [
            {"relative_path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in paths.values()
        ]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    bind_files()
    return root, paths, manifest, manifest_path, bind_files


def test_system_input_mode_is_explicit_bool_flag(helpers, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["probabilities"])
    assert helpers["_parse_args"]().system_inputs is False
    monkeypatch.setattr(sys, "argv", ["probabilities", "--system-inputs"])
    assert helpers["_parse_args"]().system_inputs is True
    monkeypatch.setattr(sys, "argv", ["probabilities", "--system-inputs", "False"])
    with pytest.raises(SystemExit):
        helpers["_parse_args"]()


def test_system_totals_are_preserved_with_hash_provenance(helpers, source_fixture):
    root, paths, _, manifest_path, _ = source_fixture
    frames, provenance = helpers["_load_cep_system_inputs"](root, 2030, paths)
    np.testing.assert_array_equal(frames["load"]["CEP_SYSTEM"], [100.0, 200.0, 150.0])
    np.testing.assert_array_equal(frames["res"]["CEP_SYSTEM"], [40.0, 250.0, 30.0])
    np.testing.assert_array_equal(frames["load"]["CEP_SYSTEM"] - frames["res"]["CEP_SYSTEM"], [60.0, -50.0, 120.0])
    assert provenance["source_variant"] == "cep"
    assert provenance["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert set(provenance["verified_inputs"]) == set(paths)
    for name, path in paths.items():
        assert provenance["verified_inputs"][name]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("key,value", [
    ("schema_version", 2), ("source_variant", "normal"),
    ("representation", "country_totals"), ("system_column", "DE"),
    ("target_years", [2040]),
])
def test_non_cep_or_wrong_year_manifest_is_rejected(helpers, source_fixture, key, value):
    root, paths, manifest, manifest_path, _ = source_fixture
    manifest[key] = value
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        helpers["_load_cep_system_inputs"](root, 2030, paths)


@pytest.mark.parametrize("name", ["load", "res", "source_peak_schedule"])
def test_changed_source_bytes_are_rejected(helpers, source_fixture, name):
    root, paths, _, _, _ = source_fixture
    with paths[name].open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        helpers["_load_cep_system_inputs"](root, 2030, paths)


@pytest.mark.parametrize("column", ["DE", "CEP_SYSTEM_extra"])
def test_system_mode_rejects_country_and_extra_columns(helpers, source_fixture, column):
    root, paths, _, _, bind = source_fixture
    frame = pd.read_csv(paths["load"], sep=";")
    frame[column] = 1.0
    frame.to_csv(paths["load"], sep=";", index=False)
    bind()
    with pytest.raises(ValueError, match="exactly Timestamp and CEP_SYSTEM"):
        helpers["_load_cep_system_inputs"](root, 2030, paths)


@pytest.mark.parametrize("value", ["bad", "NaN", "inf"])
def test_nonnumeric_or_nonfinite_totals_are_rejected(helpers, source_fixture, value):
    root, paths, _, _, bind = source_fixture
    frame = pd.read_csv(paths["res"], sep=";").astype({"CEP_SYSTEM": object})
    frame.loc[0, "CEP_SYSTEM"] = value
    frame.to_csv(paths["res"], sep=";", index=False)
    bind()
    with pytest.raises(ValueError, match="finite numeric"):
        helpers["_load_cep_system_inputs"](root, 2030, paths)


@pytest.mark.parametrize("change", ["duplicate", "invalid", "mismatch"])
def test_bad_timestamp_alignment_is_rejected(helpers, source_fixture, change):
    root, paths, _, _, bind = source_fixture
    frame = pd.read_csv(paths["res"], sep=";")
    frame.loc[0, "Timestamp"] = {
        "duplicate": frame.loc[1, "Timestamp"], "invalid": "bad", "mismatch": "1982-01-01 03:00:00",
    }[change]
    frame.to_csv(paths["res"], sep=";", index=False)
    bind()
    with pytest.raises(ValueError, match="timestamps|timestamp rows"):
        helpers["_load_cep_system_inputs"](root, 2030, paths)


@pytest.mark.parametrize("change", ["escape", "duplicate", "unbound"])
def test_manifest_must_bind_unique_paths_inside_source_root(helpers, source_fixture, change):
    root, paths, manifest, manifest_path, _ = source_fixture
    if change == "escape":
        manifest["files"][0]["relative_path"] = "../normal.csv"
    elif change == "duplicate":
        manifest["files"].append(dict(manifest["files"][0]))
    else:
        manifest["files"].pop()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="inside its root|Duplicate|does not bind"):
        helpers["_load_cep_system_inputs"](root, 2030, paths)


def test_monthly_standardisation_is_invariant_to_system_mean_scale(helpers):
    rows = [
        {"year": year, "month": month, "RL_sys_forZ": year - 1981 + month + hour}
        for year in (1982, 1983, 1984) for month in (1, 2) for hour in range(3)
    ]
    country_means = pd.DataFrame(rows)
    system_totals = country_means.assign(RL_sys_forZ=country_means["RL_sys_forZ"] * 5.0)
    mean_metrics = helpers["_monthly_residual_load_metrics"](country_means)
    total_metrics = helpers["_monthly_residual_load_metrics"](system_totals)
    for metric in ("mean", "p95"):
        def standardise(frame):
            by_month = frame.groupby("month")[metric]
            return (frame[metric] - by_month.transform("mean")) / by_month.transform("std")
        np.testing.assert_allclose(standardise(mean_metrics), standardise(total_metrics), atol=1e-12)


@pytest.mark.parametrize("system_mode", [False, True])
def test_output_manifest_keeps_native_contract_and_marks_only_system_mode(helpers, tmp_path, system_mode):
    table = pd.DataFrame({"year": [1982], "month": [1], "weight": [1.0]})
    paths = {"path_load": tmp_path / "load.csv", "path_res": tmp_path / "res.csv", "path_peak_schedule": tmp_path / "peaks.csv"}
    provenance = {"source_variant": "cep", "manifest_sha256": "a" * 64} if system_mode else None
    helpers.update({
        "YEAR": 2030, "MAINTENANCE_YEAR_PROFILE": "jan_dec", "WEATHER_YEAR_START_WEEK": 1,
        "WEATHER_YEAR_MIN": 1982, "WEATHER_YEAR_MAX": 2016,
        "W": table, "freq_month_cluster": table, "freq_year_cluster": table,
        "RL_sys_m": table, "metric_cols": ["year", "month"], "df_w": table,
        "source_week_schedule": table, "maintenance_year_week_schedule": table,
        "hours_by_weather_year": pd.Series({1982: 3}),
        "STRESS_SIDE": "high", "E_SIGN_MODE": "positive_part",
        "STRESS_METRIC_WEIGHTS": {"mean": .5, "p95": .5}, "CLUSTER_METRIC": "mean",
        "system_input_metadata": provenance, **paths,
    })
    helpers["_write_outputs"](tmp_path)
    manifest = json.loads((tmp_path / "weather_year_weights_manifest.json").read_text(encoding="utf-8"))
    assert manifest["target_year"] == 2030
    assert manifest["maintenance_year_profile"] == "jan_dec"
    assert manifest["input_files"] == {
        "load": str(paths["path_load"]), "res": str(paths["path_res"]),
        "source_peak_schedule": str(paths["path_peak_schedule"]),
    }
    if system_mode:
        assert manifest["system_inputs"] is True
        assert manifest["system_input_provenance"] == provenance
    else:
        assert "system_inputs" not in manifest
        assert "system_input_provenance" not in manifest
