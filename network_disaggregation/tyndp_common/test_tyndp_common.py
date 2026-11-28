from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tyndp_common import settings
from tyndp_common.constants import scenario_mask
from tyndp_common.countries import (
    normalize_country_code,
    normalize_country_name_or_code,
    normalize_model_country,
    normalize_source_country,
)
from tyndp_common.country_clusters import (
    derive_network_country_map,
    map_country_code,
    merge_country_cluster_maps,
    read_country_cluster_map,
    read_excluded_countries,
    sources_for_country,
)
from tyndp_common.fileio import detect_delimiter, read_csv_auto, write_json
from tyndp_common.load_shares import load_load_shares, source_country_mapping_from_load_shares
from tyndp_common.market_nodes import source_countries, split_market_node_sources
from tyndp_common.sources import normalize_pecd_calendar, pecd_calendar_provenance
from tyndp_common.years import infer_target_year, validate_path_target_year, validate_tyndp_target_year, years_in_path


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("year", range(1982, 2017))
def test_pecd_calendar_matches_physical_dates_and_explicit_final_day(year):
    # Independent physical-time oracle: the original PECD array is the first
    # 8760 physical hours, including Feb29 in leap years. The target omits it.
    physical = pd.date_range(f"{year}-01-01", periods=8760, freq="h")
    target = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    target = target[~((target.month == 2) & (target.day == 29))]
    source = pd.Series(np.arange(8760, dtype=np.int32), index=physical)
    lookup = target.where(target.isin(physical), target - pd.Timedelta(days=1))
    actual = normalize_pecd_calendar(source.to_numpy(), year)
    np.testing.assert_array_equal(actual, source.loc[lookup].to_numpy())
    np.testing.assert_array_equal(source.to_numpy(), np.arange(8760))
    assert actual.dtype == source.dtype and not np.shares_memory(actual, source.to_numpy())


def test_pecd_calendar_preserves_other_axes_and_only_repeats_missing_day():
    raw = np.arange(2 * 8760 * 3).reshape(2, 8760, 3)
    corrected = normalize_pecd_calendar(raw, 1996, axis=1)
    np.testing.assert_array_equal(corrected[:, :1416], raw[:, :1416])
    np.testing.assert_array_equal(corrected[:, 1416], raw[:, 1440])
    np.testing.assert_array_equal(corrected[:, -24:], corrected[:, -48:-24])
    assert np.unique(corrected[:, :, 0]).size == 2 * (8760 - 24)
    with pytest.raises(ValueError, match="requires 8760 raw hours"):
        normalize_pecd_calendar(np.ones(8784), 1996)


def test_pecd_calendar_provenance_counts_imputation_per_profile():
    provenance = pecd_calendar_provenance(range(1982, 2017))
    assert provenance["version"] == 1 and provenance["policy"] == "osmose_repeat_dec30"
    assert provenance["leap_weather_years"] == list(range(1984, 2017, 4))
    assert provenance["imputed_hours_total"] == 9 * 24
    assert provenance["imputed_hours_by_weather_year"]["1995"] == 0
    assert provenance["imputed_hours_by_weather_year"]["1996"] == 24
    assert json.loads(json.dumps(provenance)) == provenance


@pytest.mark.parametrize(
    "header, kwargs, expected",
    [
        ("a;b,c\n", {}, ";"),
        ("a,b,c\n", {}, ","),
        ("abc\n", {}, ";"),
        ("abc\n", {"fallback": ","}, ","),
        ("a\tb;c\n", {}, ";"),
        ("a\tb;c\n", {"candidates": ("\t", ";", ",")}, "\t"),
        ("a;b,c\n", {"candidates": (",", ";")}, ","),
    ],
)
def test_detect_delimiter_prefers_earlier_candidates_on_ties(tmp_path, header, kwargs, expected):
    assert detect_delimiter(_write(tmp_path / "table.csv", header), **kwargs) == expected


def test_read_csv_auto_strips_headers_and_write_json_creates_parents(tmp_path):
    frame = read_csv_auto(_write(tmp_path / "table.csv", " a ;b\n1;x\n"))
    assert list(frame.columns) == ["a", "b"]
    target = tmp_path / "nested" / "out.json"
    write_json(target, {"path": tmp_path, "value": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"path": str(tmp_path), "value": 1}


def test_target_year_helpers():
    assert validate_tyndp_target_year("2040") == 2040
    with pytest.raises(ValueError, match="ref_year 2025"):
        validate_tyndp_target_year(2025, label="ref_year")
    assert years_in_path(Path("load_2030_x12040/2050.csv")) == {2030, 2050}
    validate_path_target_year(Path("load_2030.csv"), 2030)
    validate_path_target_year(Path("ntc.csv"), 2030, allow_unlabelled=True)
    with pytest.raises(ValueError, match="no target-year column"):
        validate_path_target_year(Path("ntc.csv"), 2030, context="NTC")
    with pytest.raises(ValueError, match=r"year\(s\) \[2040\]"):
        validate_path_target_year(Path("load_2040.csv"), 2030)
    assert infer_target_year(Path("grid/target_year_2040/case")) == 2040
    assert infer_target_year(Path("grid/case"), "2030") == 2030
    assert infer_target_year(None) is None
    with pytest.raises(ValueError, match="target_year is required"):
        infer_target_year(Path("grid/case"), required=True)


def test_scenario_mask_ignores_case_and_spaces():
    series = pd.Series(["NationalTrends", "national trends", "Distributed Energy", None])
    assert scenario_mask(series, "National Trends").tolist() == [True, True, False, False]


def test_root_variables_follow_the_requested_root(tmp_path):
    variables = settings.root_variables(tmp_path)
    assert Path(variables["DATA_ROOT"]) == tmp_path
    assert Path(variables["PROJECT_ROOT"]) == tmp_path / "network"
    assert Path(variables["RAW_DATA_ROOT"]) == tmp_path / "raw"
    assert Path(variables["MAINTENANCE_INPUT_ROOT"]) == tmp_path / "inputs" / "paper"
    assert Path(variables["RESULTS_ROOT"]) == settings.RESULTS_ROOT
    assert Path(settings.root_variables()["DATA_ROOT"]) == settings.DATA_ROOT


def test_source_country_prefers_market_node():
    assert normalize_source_country("UK", "UKNI") == "NI"
    assert normalize_source_country("UK", "UK00") == "GB"
    assert normalize_source_country("UK", "UKNI", fallback=str.lower) == "NI"
    assert normalize_source_country("Turkey", "TR00", fallback=str.upper) == "TURKEY"
    assert normalize_source_country("", "NL6H") == "NL"
    assert normalize_country_name_or_code("DEU") == "DE"


def test_model_country_normalizer_keeps_synthetic_regions():
    assert normalize_model_country("IE NOIE") == "IE_NOIE"
    assert normalize_model_country("ie-noie") == "IE_NOIE"
    assert normalize_model_country("Nordics") == "NORDICS"
    assert normalize_model_country("United Kingdom") == "GB"
    assert normalize_model_country("UK") == "GB"
    assert normalize_model_country("NIR") == "NI"
    assert normalize_model_country("KV") == "XK"
    assert normalize_model_country("de") == "DE"
    assert normalize_country_code("EL") == "GR"


def test_cluster_readers_are_strict_and_route_northern_ireland(tmp_path):
    clusters = _write(tmp_path / "clusters.csv", "source_country;target_country;target_label\nDE;A2;Delu\nLU;A2;\n")
    explicit = read_country_cluster_map(clusters)
    assert explicit.source_to_target == {"DE": "A2", "LU": "A2"}
    assert explicit.target_to_label == {"A2": "A2"}
    conflicting = _write(tmp_path / "conflict.csv", "source_country;target_country\nDE;A2\nDE;AT\n")
    with pytest.raises(ValueError, match="multiple targets"):
        read_country_cluster_map(conflicting)
    buses = _write(
        tmp_path / "buses.csv",
        "bus_id;country;country_label;original_country\n"
        "a;IE_NOIE;IE_NOIE;GB,IE\n"
        "b;GB;GB;GB\n"
        "c;AT;AT;AT,DE\n"
        "d;A2;Delu;DE\n",
    )
    network = derive_network_country_map(buses)
    assert network.source_to_target == {"IE": "IE_NOIE", "AT": "AT"}
    merged = merge_country_cluster_maps(network, explicit)
    assert map_country_code("uk", merged) == "GB"
    assert map_country_code("NIR", merged) == "IE_NOIE"
    assert sources_for_country("IE_NOIE", merged) == ("IE", "NI", "NIR")
    excluded = _write(tmp_path / "excluded.csv", "source_country;exclusion_code\nUkraine;A3\nAustria;A3\nMD;A3\n")
    # The code normalizer knows only the alias names; the name normalizer resolves every country.
    assert read_excluded_countries(excluded) == {"UA", "AUSTRIA", "MD"}
    assert read_excluded_countries(excluded, normalize=normalize_country_name_or_code) == {"UA", "AT", "MD"}


def test_load_shares_and_source_country_mapping(tmp_path):
    shares = _write(
        tmp_path / "shares.csv",
        "country,country_label,source_countries,bus,load_share\n"
        'IE NOIE,IE_NOIE,"IE,NI,NIR",ie1,0.75\n'
        'IE NOIE,IE_NOIE,"IE,NI,NIR",ie2,0.25\n'
        'IE NOIE,IE_NOIE,"IE,NI,NIR",ie3,0.0\n'
        "GB,GB,GB,gb1,1.0\n",
    )

    def normalize(value: object) -> str:
        return str(value or "").strip().upper().replace(" ", "_")

    all_buses = load_load_shares(shares, normalize=normalize)
    positive = load_load_shares(shares, normalize=normalize, positive_only=True)
    assert len(all_buses) == 4 and len(positive) == 3
    assert positive.groupby("country")["load_share"].sum().to_dict() == {"GB": 1.0, "IE_NOIE": 1.0}
    assert source_country_mapping_from_load_shares(shares, normalize=normalize) == {
        "IE": "IE_NOIE",
        "NI": "IE_NOIE",
        "NIR": "IE_NOIE",
        "GB": "GB",
    }
    assert source_country_mapping_from_load_shares(tmp_path / "missing.csv", normalize=normalize) == {}


def _upper(value: object) -> str:
    code = str(value or "").strip().upper()
    return {"UK": "GB"}.get(code, code)


def test_source_countries_use_market_nodes_only_when_present():
    with_nodes = pd.DataFrame({"country": ["UK", "UK", "Turkey"], "market_node": ["UK00", "UKNI", "TR00"]})
    assert source_countries(with_nodes, normalize=_upper).tolist() == ["GB", "NI", "TURKEY"]
    without_nodes = pd.DataFrame({"country": ["UK", "IE"]})
    assert source_countries(without_nodes, normalize=_upper).tolist() == ["GB", "IE"]


def test_split_market_node_sources_moves_ukni_out_of_uk_totals():
    totals = pd.DataFrame(
        {"country": ["UK", "UK", "IE"], "kind": ["a", "b", "a"], "mw": [100, 30, 50], "label": ["x", "y", "z"]}
    )
    nodes = pd.DataFrame(
        {
            "country": ["UK", "UK", "UK", "IE"],
            "market_node": ["UK00", "UKNI", "UKNI", "IE00"],
            "kind": ["a", "a", "b", "a"],
            "mw": [60.0, 40.0, 0.0, 50.0],
        }
    )
    out = split_market_node_sources(totals, nodes, value_columns=["mw"], key_columns=["kind"], normalize=_upper)
    assert out[["country", "kind", "mw", "label"]].values.tolist() == [
        ["UK", "a", 60, "x"],
        ["UK", "b", 30, "y"],
        ["IE", "a", 50, "z"],
        ["NI", "a", 40, "x"],
    ]
    assert out["mw"].dtype == totals["mw"].dtype
    too_large = nodes.assign(mw=[0.0, 102.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="exceeds"):
        split_market_node_sources(totals, too_large, value_columns=["mw"], key_columns=["kind"], normalize=_upper)
    unknown_key = nodes.assign(kind=["a", "c", "b", "a"])
    with pytest.raises(ValueError, match="No GB row"):
        split_market_node_sources(totals, unknown_key, value_columns=["mw"], key_columns=["kind"], normalize=_upper)
