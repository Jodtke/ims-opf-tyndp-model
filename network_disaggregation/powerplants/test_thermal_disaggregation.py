from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

POWERPLANTS_DIR = Path(__file__).resolve().parent
if str(POWERPLANTS_DIR) not in sys.path:
    sys.path.insert(0, str(POWERPLANTS_DIR))

from powerplants_common import default_decommissioned_plants_csv
from thermal_disaggregation import allocate_units_to_brownfield_headroom, load_tyndp_thermal_groups, map_thermal_units


def decommissioned(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "country": ["DE"] * len(rows),
            "bus_id": [bus for bus, _, _ in rows],
            "fuel_group": [fuel for _, fuel, _ in rows],
            "decommissioned_capacity_mw": [cap for _, _, cap in rows],
            "decommissioned_date_out": [2025.0] * len(rows),
        }
    )


def test_brownfield_headroom_fills_largest_unused_bus_first_across_fuels() -> None:
    sites = decommissioned([("a", "lignite", 300.0), ("b", "nuclear", 500.0), ("b", "gas", 100.0)])
    usage = {("DE", "b", "nuclear"): 400.0}
    used_fuels: dict[tuple[str, str], set[str]] = {}

    alloc = allocate_units_to_brownfield_headroom(
        country="DE",
        target_fuel_group="gas",
        unit_sizes_mw=[100.0] * 5,
        decommissioned_sites=sites,
        usage_mw=usage,
        used_site_fuel_groups=used_fuels,
    )

    # Bus a has 300 MW unused, bus b only 200 MW after earlier reuse.
    assert alloc.set_index("bus_id")["assigned_units"].to_dict() == {"a": 3, "b": 2}
    assert list(alloc["bus_id"]) == ["a", "b"]
    assert usage[("DE", "a", "lignite")] == 300.0
    assert usage[("DE", "b", "nuclear")] + usage[("DE", "b", "gas")] == 600.0
    assert used_fuels[("DE", "a")] == {"gas"}


def test_brownfield_headroom_leaves_units_once_reserve_is_used() -> None:
    sites = decommissioned([("a", "hard_coal", 150.0)])

    alloc = allocate_units_to_brownfield_headroom(
        country="DE",
        target_fuel_group="gas",
        unit_sizes_mw=[100.0] * 4,
        decommissioned_sites=sites,
        usage_mw={},
        used_site_fuel_groups={},
    )

    # The second unit may overshoot the last 50 MW, like the fuel-matched stage.
    assert int(alloc["assigned_units"].sum()) == 2


def test_thermal_units_without_basis_use_brownfield_headroom_before_load_rank() -> None:
    network_rows = pd.DataFrame(
        columns=[
            "country",
            "bus_id",
            "fuel_code",
            "tech_norm",
            "capacity_mw",
            "capacity_basis_mw",
            "n_plants_basis",
            "chp_flag",
        ]
    )
    groups = pd.DataFrame(
        {
            "country": ["DE"],
            "fuel_code": ["B04"],
            "tech_norm": ["CCGT"],
            "cap_total_mw": [600.0],
            "n_units": [6],
            "raw_fuel_type": ["Gas"],
            "raw_plant_type": ["CCGT new"],
        }
    )
    priority = pd.DataFrame({"country": ["DE"] * 3, "bus_id": ["load", "a", "b"], "bus_rank": [1, 2, 3]})
    sites = decommissioned([("a", "gas", 100.0), ("b", "nuclear", 300.0)])

    units, alloc, diag = map_thermal_units(
        network_rows=network_rows,
        tyndp_groups=groups,
        priority=priority,
        decommissioned_sites=sites,
        dur_std={},
        dur_long={},
    )

    by_stage = alloc.groupby(["fallback_stage", "bus_id"])["assigned_units"].sum().to_dict()
    # Only the two units beyond all retired capacity reach the load-rank sequence.
    assert by_stage == {
        ("decommissioned_gas", "a"): 1,
        ("brownfield_headroom", "b"): 3,
        ("bus_sequence", "load"): 1,
        ("bus_sequence", "a"): 1,
    }
    assert diag.loc[0, "fallback_stage"] == "decommissioned_then_brownfield_headroom_then_bus_sequence"
    assert units["installed_capacity_mw"].sum() == 600.0


def test_default_decommissioned_plants_use_network_plant_source(tmp_path: Path) -> None:
    network_dir = tmp_path / "grid" / "target_year_2030" / "case"
    network_dir.mkdir(parents=True)
    source = tmp_path / "source" / "plants_with_bus.csv"
    (network_dir / "scenario_manifest.json").write_text(
        json.dumps({"paths": {"plants": str(source)}}), encoding="utf-8"
    )

    resolved = default_decommissioned_plants_csv(tmp_path, network_dir)

    assert str(resolved).endswith(str(Path("source") / "plants_with_bus.csv"))


def thermal_tables(tmp_path: Path) -> tuple[Path, Path]:
    """Prepared UK totals and the raw per-node table with Northern Ireland (UKNI)."""
    prepared = tmp_path / "thermal_2030_tyndp2024.csv"
    pd.DataFrame(
        {
            "country": ["UK", "UK", "IE"],
            "year": [2030.0] * 3,
            "scenario": ["NationalTrends"] * 3,
            "fuel_type": ["Gas", "Oil", "Gas"],
            "plant_type": ["CCGT", "OCGT", "CCGT"],
            "installed_capacity": [3000.0, 389.0, 800.0],
            "n_units": [10.0, 8.0, 2.0],
        }
    ).to_csv(prepared, sep=";", index=False)
    raw = tmp_path / "thermal_parameters_2030_tyndp2024.csv"
    pd.DataFrame(
        {
            "fuel_type": ["Gas", "Gas", "Light oil", "Gas"],
            "plant_type": ["CCGT present 1", "CCGT new", "OCGT new", "CCGT"],
            "net_capacity_MW": [2000.0, 1000.0, 389.0, 800.0],
            "number_of_units": [6.0, 4.0, 8.0, 2.0],
            "country": ["UK", "UK", "UK", "IE"],
            "market_node": ["UK00", "UKNI", "UKNI", "IE00"],
            "year": [2030] * 4,
            "scenario": ["NationalTrends"] * 4,
        }
    ).to_csv(raw, sep=";", index=False)
    return prepared, raw


def test_thermal_targets_move_northern_ireland_to_its_model_country(tmp_path: Path) -> None:
    prepared, raw = thermal_tables(tmp_path)
    shares = tmp_path / "shares.csv"
    pd.DataFrame(
        {"country": ["GB", "IE_NOIE"], "source_countries": ["GB", "IE,NI,NIR"], "bus": ["g", "i"], "load_share": 1.0}
    ).to_csv(shares, index=False)
    settings = {
        "tyndp_thermal_csv": prepared,
        "tyndp_thermal_market_node_csv": raw,
        "target_year": 2030,
        "scenario": "NationalTrends",
        "load_shares_csv": shares,
    }

    groups = load_tyndp_thermal_groups(settings, ["GB", "IE_NOIE"]).set_index(["country", "fuel_code", "tech_norm"])

    assert groups["cap_total_mw"].to_dict() == {
        ("GB", "B04", "CCGT"): 2000.0,
        ("IE_NOIE", "B04", "CCGT"): 1800.0,
        ("IE_NOIE", "B06", "OCGT"): 389.0,
    }
    # 389 MW in eight small units are merged into units of at least 100 MW.
    assert groups["n_units"].to_dict() == {
        ("GB", "B04", "CCGT"): 6,
        ("IE_NOIE", "B04", "CCGT"): 6,
        ("IE_NOIE", "B06", "OCGT"): 3,
    }

    without_split = load_tyndp_thermal_groups({**settings, "tyndp_thermal_market_node_csv": None}, ["GB", "IE_NOIE"])
    assert without_split.groupby("country")["cap_total_mw"].sum().to_dict() == {"GB": 3389.0, "IE_NOIE": 800.0}
