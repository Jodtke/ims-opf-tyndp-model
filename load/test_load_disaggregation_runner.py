from __future__ import annotations

import csv

import pandas as pd
import pytest

from load.load_disaggregation_runner import aggregate_model_load_rows, write_disaggregated_load
from tyndp_common.country_clusters import (
    derive_network_country_map,
    empty_country_cluster_map,
    merge_country_cluster_maps,
)


def test_market_node_rows_are_summed_to_model_country(tmp_path) -> None:
    source = tmp_path / "load_2030.csv"
    source.write_text(
        "country;market_node;target_year;weather_year;week;load\nIT;ITN1;2030;1982;1;100\nIT;ITCA;2030;1982;1;20\n",
        encoding="utf-8",
    )
    rows, skipped = aggregate_model_load_rows(source, "load", empty_country_cluster_map(), 2030)
    assert skipped == 0
    assert len(rows) == 1
    assert rows[0].country_model == "IT"
    assert rows[0].national_load_mw == pytest.approx(120.0)

    output = tmp_path / "allocated.csv"
    country_shares = {
        "IT": [
            {"bus": "n", "load_share": 0.6, "gdp_share": 0.6, "population_share": 0.6},
            {"bus": "s", "load_share": 0.4, "gdp_share": 0.4, "population_share": 0.4},
        ]
    }
    write_disaggregated_load(rows, output, country_shares, empty_country_cluster_map())
    result = pd.read_csv(output).set_index("bus")
    assert result.loc["n", "allocated_load_mw"] == pytest.approx(72.0)
    assert result["allocated_load_mw"].sum() == pytest.approx(120.0)


@pytest.mark.parametrize(
    "buses, expected",
    [
        ("bus_id;country;country_label;original_country\nie;IE_NOIE;IE_NOIE;GB,IE\ngb;GB;GB;GB\n", {"IE_NOIE", "GB"}),
        ("bus_id;country;country_label;original_country\nni;NI;NI;GB\nie;IE;IE;IE\ngb;GB;GB;GB\n", {"NI", "GB"}),
    ],
)
def test_ukni_load_rows_follow_the_northern_ireland_model_country(tmp_path, buses, expected) -> None:
    source = tmp_path / "load_2030.csv"
    source.write_text(
        "country;market_node;target_year;weather_year;week;load\nUK;UK00;2030;1982;1;100\nUK;UKNI;2030;1982;1;5\n",
        encoding="utf-8",
    )
    buses_csv = tmp_path / "buses.csv"
    buses_csv.write_text(buses, encoding="utf-8")
    cluster_map = merge_country_cluster_maps(derive_network_country_map(buses_csv), empty_country_cluster_map())

    rows, _skipped = aggregate_model_load_rows(source, "load", cluster_map, 2030)

    by_country = {row.country_model: (row.national_load_mw, row.source_countries) for row in rows}
    assert set(by_country) == expected
    assert by_country["GB"] == (100.0, ("GB",))
    ni_country = (expected - {"GB"}).pop()
    assert by_country[ni_country] == (5.0, ("NI",))


def test_disaggregated_load_output_columns(tmp_path) -> None:
    source = tmp_path / "load_2030.csv"
    source.write_text(
        "country;target_year;weather_year;week;load\nIT;2030;1982;1;10\n",
        encoding="utf-8",
    )
    rows, _ = aggregate_model_load_rows(
        source,
        "load",
        empty_country_cluster_map(),
        2030,
    )
    output = tmp_path / "national.csv"
    write_disaggregated_load(
        rows,
        output,
        {"IT": [{"bus": "it", "load_share": 1.0, "gdp_share": 1.0, "population_share": 1.0}]},
        empty_country_cluster_map(),
    )
    with output.open(encoding="utf-8", newline="") as handle:
        fields = csv.DictReader(handle).fieldnames
    assert fields == [
        "country",
        "country_model",
        "country_label",
        "source_countries",
        "bus",
        "timestamp",
        "weather_year",
        "week",
        "national_peak_load_mw",
        "allocated_load_mw",
        "load_share",
        "gdp_share",
        "population_share",
    ]
