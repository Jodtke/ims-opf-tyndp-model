from __future__ import annotations

from pathlib import Path

from transmission.tyndp2024_prepare_ntc import (
    aggregate_ntc,
    load_country_cluster_map,
    load_model_country_context,
)


def test_ntc_uses_grid_aggregate_countries_and_drops_external_endpoints(tmp_path: Path) -> None:
    grid_dir = tmp_path / "grid"
    grid_dir.mkdir()
    (grid_dir / "cesa_country_clusters.csv").write_text(
        "source_country;target_country;target_label\nDE;A2;Delu\nLU;A2;Delu\n",
        encoding="utf-8",
    )
    (grid_dir / "buses.csv").write_text(
        "bus_id;country;country_label;original_country\n"
        "SYNC_GB;GB;GB;GB\n"
        "SYNC_IE;IE_NOIE;IE_NOIE;GB,IE\n"
        "SYNC_NORD;NORDICS;NORDICS;DK,FI,SE,NO\n"
        "DK0;DK;DK;DK\n"
        "A2_0;A2;Delu;DE,LU\n"
        "GR0;GR;GR;GR\n",
        encoding="utf-8",
    )
    raw_ntc = tmp_path / "ntc.csv"
    raw_ntc.write_text(
        "target_year;Border;from->to;to->from\n"
        "2030;DE00-FI00;1000;900\n"
        "2030;DK00-SE00;700;600\n"
        "2030;GB00-IE00;500;450\n"
        "2030;CY00-GR00;300;250\n",
        encoding="utf-8",
    )

    country_map_rows = load_country_cluster_map(grid_dir)
    model_countries, implicit_rows = load_model_country_context(grid_dir)
    explicit_sources = {row["source_country"] for row in country_map_rows}
    country_map_rows.extend(row for row in implicit_rows if row["source_country"] not in explicit_sources)
    source_to_target = {row["source_country"]: row["target_country"] for row in country_map_rows}

    ntc_rows, diag_rows = aggregate_ntc(
        raw_ntc,
        source_to_target=source_to_target,
        target_year=2030,
        model_countries=model_countries,
    )

    pairs = {(row["country_from"], row["country_to"]) for row in ntc_rows}
    assert pairs == {
        ("A2", "NORDICS"),
        ("DK", "NORDICS"),
        ("GB", "IE_NOIE"),
    }
    assert source_to_target["FI"] == "NORDICS"
    assert source_to_target["SE"] == "NORDICS"
    assert source_to_target["IE"] == "IE_NOIE"
    assert "DK" not in source_to_target
    assert "GB" not in source_to_target
    assert any(row["becomes_internal"] == "outside_model_country" for row in diag_rows)


def ukni_ntc_rows(tmp_path: Path, buses: str) -> list[dict]:
    grid_dir = tmp_path / "grid"
    grid_dir.mkdir()
    (grid_dir / "cesa_country_clusters.csv").write_text(
        "source_country;target_country;target_label\nDE;A2;Delu\n", encoding="utf-8"
    )
    (grid_dir / "buses.csv").write_text("bus_id;country;country_label;original_country\n" + buses, encoding="utf-8")
    raw_ntc = tmp_path / "ntc.csv"
    raw_ntc.write_text(
        "Border;from->to;to->from\nIE00-UK00;1750;1750\nIE00-UKNI;1250;1200\nUK00-UKNI;450;400\n", encoding="utf-8"
    )
    model_countries, implicit_rows = load_model_country_context(grid_dir)
    source_to_target = {row["source_country"]: row["target_country"] for row in implicit_rows}
    ntc_rows, _diag = aggregate_ntc(
        raw_ntc, source_to_target=source_to_target, target_year=2030, model_countries=model_countries
    )
    return ntc_rows


def test_ukni_borders_join_the_irish_cluster_in_fcuc(tmp_path: Path) -> None:
    rows = ukni_ntc_rows(tmp_path, "SYNC_GB;GB;GB;GB\nSYNC_IE;IE_NOIE;IE_NOIE;GB,IE\n")
    # IE-NI is internal to IE_NOIE; Moyle (GB-NI) links GB and IE_NOIE.
    assert [(r["country_from"], r["country_to"], r["ntc_to"], r["ntc_from"], r["type"]) for r in rows] == [
        ("GB", "IE_NOIE", 2200, 2150, "hvdc")
    ]


def test_ukni_borders_stay_separate_in_maintenance(tmp_path: Path) -> None:
    rows = ukni_ntc_rows(tmp_path, "gb;GB;GB;GB\nie;IE;IE;IE\nni;NI;NI;GB\n")
    assert {(r["country_from"], r["country_to"]): (r["ntc_to"], r["ntc_from"], r["type"]) for r in rows} == {
        ("GB", "IE"): (1750, 1750, "hvdc"),
        ("GB", "NI"): (450, 400, "hvdc"),
        ("IE", "NI"): (1250, 1200, "hvac"),
    }


def test_corsica_ntc_is_not_added_to_mainland_france_italy(tmp_path):
    source = tmp_path / "ntc.csv"
    source.write_text(
        "target_year;Border;from->to;to->from\n2030;FR00-IT00;1000;900\n2030;FR15-ITCO;120;150\n", encoding="utf-8"
    )
    rows, diagnostics = aggregate_ntc(
        source, source_to_target={}, target_year=2030, model_countries={"FR", "IT"}, protected_market_nodes={"FR15"}
    )
    assert len(rows) == 1
    assert rows[0]["ntc_to"] == 1000
    assert rows[0]["ntc_from"] == 900
    island = [row for row in diagnostics if row["type"] == "protected_market_zone_border"]
    assert island[0]["ntc_to_raw_mw"] == 120
    assert island[0]["ntc_from_raw_mw"] == 150
