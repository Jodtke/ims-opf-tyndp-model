import pandas as pd
import pytest

from dsr.dsr_disaggregation import (
    build_bus_price_bands,
    climate_variant_members,
    merge_climate_variants,
    source_country_mapping_from_load_shares,
    write_hourly_timeseries,
    write_weekly_timeseries,
)
from grid.pipeline_config import load_yaml_like as load_yaml_config
from tyndp_common.countries import normalize_model_country as norm_country
from tyndp_common.market_nodes import map_source_to_model_country


def write_load_shares(path, rows: list[tuple[str, str]]):
    pd.DataFrame(
        {
            "country": [country for country, _ in rows],
            "source_countries": [sources for _, sources in rows],
            "bus": [f"{country}_bus" for country, _ in rows],
            "load_share": [1.0] * len(rows),
        }
    ).to_csv(path, index=False)
    return path


def test_yaml_config_unquotes_paths_and_list_items(tmp_path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "project_root: 'Y:\\study\\input'\nscenario: \"NationalTrends\"\ncountries:\n  - 'DE'\n  - \"FR\"\n",
        encoding="utf-8",
    )

    assert load_yaml_config(config) == {
        "project_root": r"Y:\study\input",
        "scenario": "NationalTrends",
        "countries": ["DE", "FR"],
    }


def test_price_bands_are_split_by_country_load_shares() -> None:
    bands = pd.DataFrame(
        {
            "year": [2030, 2030],
            "scenario": ["NationalTrends", "NationalTrends"],
            "country": ["IT", "IT"],
            "source_country": ["IT", "IT"],
            "market_node": ["ITN1", "ITCA"],
            "band_id": ["pb1", "pb2"],
            "source_band_uid": ["ITN1|pb1", "ITCA|pb2"],
            "installed_capacity_mw": [100.0, 20.0],
        }
    )
    country_shares = pd.DataFrame({"country": ["IT", "IT"], "bus_id": ["n", "s"], "load_share": [0.6, 0.4]})

    result = build_bus_price_bands(bands, country_shares)

    north = result[result["source_band_uid"].eq("ITN1|pb1")].set_index("bus_id")
    assert north.loc["n", "installed_capacity_mw"] == pytest.approx(60.0)
    assert north.loc["n", "capacity_share"] == pytest.approx(0.6)
    assert set(result["country"]) == {"IT"}
    assert result.groupby("source_band_uid")["installed_capacity_mw"].sum().to_dict() == pytest.approx(
        {"ITN1|pb1": 100.0, "ITCA|pb2": 20.0}
    )


def test_price_bands_without_country_shares_fail() -> None:
    bands = pd.DataFrame(
        {
            "country": ["FR"],
            "market_node": ["FR00"],
            "band_id": ["pb1"],
            "installed_capacity_mw": [10.0],
        }
    )
    country_shares = pd.DataFrame({"country": ["IT"], "bus_id": ["n"], "load_share": [1.0]})

    with pytest.raises(ValueError, match="FR"):
        build_bus_price_bands(bands, country_shares)


@pytest.mark.parametrize(
    "raw, expected",
    [("IE_NOIE", "IE_NOIE"), ("IE NOIE", "IE_NOIE"), ("NORDICS", "NORDICS"), ("A2", "A2"), ("NIR", "NI"), ("UK", "GB")],
)
def test_norm_country_keeps_synthetic_region_codes(raw, expected) -> None:
    assert norm_country(raw) == expected


def test_northern_ireland_maps_to_combined_model_region(tmp_path) -> None:
    path = write_load_shares(tmp_path / "shares.csv", [("IE_NOIE", "IE,NI,NIR"), ("GB", "GB")])
    country_map = source_country_mapping_from_load_shares(path)
    assert country_map["NI"] == "IE_NOIE"
    assert country_map["GB"] == "GB"
    bands = map_source_to_model_country(pd.DataFrame({"country": ["NI", "IE", "GB"]}), country_map)
    assert bands["country"].tolist() == ["IE_NOIE", "IE_NOIE", "GB"]
    assert bands["source_country"].tolist() == ["NI", "IE", "GB"]


def test_northern_ireland_stays_separate_model_country(tmp_path) -> None:
    path = write_load_shares(tmp_path / "shares.csv", [("IE", "IE"), ("NI", "NI,NIR"), ("GB", "GB")])
    country_map = source_country_mapping_from_load_shares(path)
    assert country_map["NI"] == "NI"
    assert country_map["IE"] == "IE"


def test_northern_ireland_falls_back_to_ie_noie_without_member(tmp_path) -> None:
    path = write_load_shares(tmp_path / "shares.csv", [("IE_NOIE", "IE")])
    assert source_country_mapping_from_load_shares(path)["NI"] == "IE_NOIE"


@pytest.mark.parametrize(
    "share_rows, expected",
    [
        ([("IE_NOIE", "IE,NI,NIR"), ("GB", "GB")], ["GB", "IE_NOIE", "IE_NOIE"]),
        ([("IE", "IE"), ("NI", "NI,NIR"), ("GB", "GB")], ["GB", "NI", "IE"]),
    ],
)
def test_ukni_price_bands_follow_the_market_node(tmp_path, share_rows, expected) -> None:
    country_map = source_country_mapping_from_load_shares(write_load_shares(tmp_path / "shares.csv", share_rows))
    bands = map_source_to_model_country(
        pd.DataFrame({"country": ["UK", "UK", "IE"], "market_node": ["UK00", "UKNI", "IE00"]}), country_map
    )
    assert bands["source_country"].tolist() == ["GB", "NI", "IE"]
    assert bands["country"].tolist() == expected


def variant_bands() -> pd.DataFrame:
    """Price band 14 reported once per climate year, plus two distinct bands sharing a label."""
    rows = [
        ("DE00", "pb014", "Price Band 14", 10000.0, 87.1, 1995),
        ("DE00", "pb015", "Price Band 14", 10000.0, 87.1, 2008),
        ("DE00", "pb016", "Price Band 14", 10000.0, 87.1, 2009),
        ("AT00", "pb001", "Price Band 1", 30.0, 50.0, 1982),
        ("AT00", "pb002", "Price Band 1", 70.0, 50.0, 1982),
    ]
    return pd.DataFrame(
        {
            "year": 2030,
            "scenario": "NationalTrends",
            "country": [node[:2] for node, *_ in rows],
            "market_node": [row[0] for row in rows],
            "band_id": [row[1] for row in rows],
            "band_label": [row[2] for row in rows],
            "installed_capacity_mw": [row[3] for row in rows],
            "units": 1.0,
            "activation_hours": 24.0,
            "price_eur_mwh": [row[4] for row in rows],
            "climate_year_start": [row[5] for row in rows],
            "climate_year_end": [2016 if row[5] == 1982 else row[5] for row in rows],
        }
    )


def test_climate_year_variants_count_installed_capacity_once() -> None:
    merged = merge_climate_variants(variant_bands()).set_index("band_id")

    assert merged.loc["pb014", "installed_capacity_mw"] == 10000.0
    assert merged.loc["pb014", "climate_variant_band_ids"] == "pb014|pb015|pb016"
    assert merged.loc["pb014", "n_climate_variants"] == 3
    assert (merged.loc["pb014", "climate_year_start"], merged.loc["pb014", "climate_year_end"]) == (1995, 2009)
    # Same label but different capacity: two distinct bands, not climate variants.
    assert merged.loc[["pb001", "pb002"], "n_climate_variants"].tolist() == [1, 1]
    assert merged["installed_capacity_mw"].sum() == 10100.0
    members = climate_variant_members(merged.reset_index())
    assert members["DE00|pb016"] == "DE00|pb014"
    assert members["AT00|pb002"] == "AT00|pb002"


def write_variant_availability(path, factors: dict[str, float], hours: int = 336) -> None:
    rows = []
    for band_id, factor in factors.items():
        for timestep in range(1, hours + 1):
            rows.append(
                {
                    "country": "DE",
                    "market_node": "DE00",
                    "year": 2030,
                    "scenario": "NationalTrends",
                    "band_id": band_id,
                    "band_label": "Price Band 14",
                    "price_eur_mwh": 87.1,
                    "installed_capacity_mw": 10000.0,
                    "date": "01.01.",
                    "hour": (timestep - 1) % 24 + 1,
                    "timestep": timestep,
                    "available_capacity_mw": 10000.0 * factor,
                    "availability_factor": factor,
                }
            )
    pd.DataFrame(rows).to_csv(path, sep=";", index=False)


def test_weekly_availability_is_the_mean_over_climate_variants(tmp_path) -> None:
    bands = merge_climate_variants(variant_bands().iloc[:3])
    bands["source_band_uid"] = bands["market_node"] + "|" + bands["band_id"]
    shares = pd.DataFrame({"country": ["DE", "DE"], "bus_id": ["a", "b"], "load_share": [0.25, 0.75]})
    bus_bands = build_bus_price_bands(bands, shares)
    availability = tmp_path / "availability.csv"
    write_variant_availability(availability, {"pb014": 0.2, "pb015": 0.4, "pb016": 0.9})
    output = tmp_path / "weekly.csv"
    settings = {"availability_csv": availability, "target_year": 2030, "scenario": "NationalTrends"}

    write_weekly_timeseries(settings, bus_bands, output)

    weekly = pd.read_csv(output, sep=";")
    week0 = weekly[weekly["week"].eq(0)].set_index("bus_id")
    assert week0["installed_capacity_mw"].to_dict() == pytest.approx({"a": 2500.0, "b": 7500.0})
    assert week0["availability_factor"].tolist() == pytest.approx([0.5, 0.5])


def test_hourly_availability_is_the_mean_over_climate_variants(tmp_path) -> None:
    bands = merge_climate_variants(variant_bands().iloc[:3])
    shares_path = write_load_shares(tmp_path / "shares.csv", [("DE", "DE")])
    shares = pd.DataFrame({"country": ["DE"], "bus_id": ["DE_bus"], "load_share": [1.0]})
    availability = tmp_path / "availability.csv"
    write_variant_availability(availability, {"pb014": 0.2, "pb015": 0.4, "pb016": 0.9}, hours=24)
    output = tmp_path / "hourly.csv"
    settings = {"availability_csv": availability, "target_year": 2030, "scenario": "NationalTrends", "chunksize": 10}

    rows = write_hourly_timeseries(
        settings, shares, source_country_mapping_from_load_shares(shares_path), output, climate_variant_members(bands)
    )

    hourly = pd.read_csv(output, sep=";")
    assert rows == 24
    assert set(hourly["source_band_uid"]) == {"DE00|pb014"}
    assert hourly["availability_factor"].tolist() == pytest.approx([0.5] * 24)
    assert hourly["available_capacity_mw"].tolist() == pytest.approx([5000.0] * 24)
