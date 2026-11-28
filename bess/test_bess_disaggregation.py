from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bess.bess_disaggregation import allocate_country, default_output_dir, load_bess_country_targets


def test_bess_outputs_use_unsuffixed_domain_unless_configured() -> None:
    root = Path("separate_input")
    network = Path("grid") / "target_year_2040" / "network_case"
    assert default_output_dir(root, network) == root / "bess" / "target_year_2040" / "network_case"
    assert default_output_dir(root, network, "bess_test") == root / "bess_test" / "target_year_2040" / "network_case"


def allocation_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    context = pd.DataFrame(
        {
            "country": ["DE", "DE"],
            "bus_id": ["existing", "renewables"],
            "load_share": [0.4, 0.6],
            "pv_wind_capacity_mw": [0.0, 1000.0],
        }
    )
    current = pd.DataFrame(
        {
            "country": ["DE"],
            "bus_id": ["existing"],
            "current_battery_capacity_mw": [100.0],
            "current_battery_share": [1.0],
        }
    )
    res = pd.DataFrame(
        {
            "country": ["DE"],
            "bus_id": ["renewables"],
            "res_weight_mw": [1000.0],
            "res_weight_share": [1.0],
        }
    )
    return context, current, res


def target(discharge: float) -> dict[str, object]:
    return {
        "country": "DE",
        "target_year": 2030,
        "scenario": "NationalTrends",
        "discharging_power_mw": discharge,
        "charging_power_mw": discharge,
        "capacity_mwh": 2.0 * discharge,
        "eff": 0.9,
        "effective_capacity_mw": 0.9 * discharge,
    }


def test_bess_preserves_existing_capacity_and_allocates_only_delta() -> None:
    context, current, res = allocation_inputs()
    output, diag = allocate_country(
        target_row=target(200.0),
        ac_context=context,
        current_basis=current,
        res_basis=res,
        settings={},
    )
    by_bus = output.set_index("bus_id")
    assert by_bus.loc["existing", "current_allocated_mw"] == pytest.approx(100.0)
    assert output["discharging_power_mw"].sum() == pytest.approx(200.0)
    assert output["added_allocated_mw"].sum() == pytest.approx(100.0)
    # Default score weights: 0.20 current BESS, 0.50 PV/wind, 0.30 load share.
    assert by_bus.loc["existing", "added_allocated_mw"] == pytest.approx(100.0 * (0.20 + 0.30 * 0.4))
    assert diag["unallocated_discharging_power_mw"] == pytest.approx(0.0)


def test_bess_downscales_when_target_is_below_baseline() -> None:
    context, current, res = allocation_inputs()
    output, _diag = allocate_country(
        target_row=target(50.0),
        ac_context=context,
        current_basis=current,
        res_basis=res,
        settings={},
    )
    assert output["discharging_power_mw"].sum() == pytest.approx(50.0)
    assert output["added_allocated_mw"].sum() == pytest.approx(0.0)


def test_large_bess_delta_is_not_limited_by_site_caps() -> None:
    context, current, res = allocation_inputs()
    output, diag = allocate_country(
        target_row=target(1000.0),
        ac_context=context,
        current_basis=current,
        res_basis=res,
        settings={},
    )
    assert output["discharging_power_mw"].sum() == pytest.approx(1000.0)
    assert output["added_allocated_mw"].sum() == pytest.approx(900.0)
    assert diag["unallocated_discharging_power_mw"] == pytest.approx(0.0)
    assert set(output["added_allocation_source"]) == {"weighted_delta_all_ac"}


def battery_tables(tmp_path: Path) -> tuple[Path, Path]:
    """Prepared country totals and the raw per-node table with Northern Ireland (UKNI)."""
    prepared = tmp_path / "bess_power_2030_tyndp2024.csv"
    pd.DataFrame(
        {
            "country": ["UK", "IE"],
            "year": [2030, 2030],
            "scenario": ["NationalTrends"] * 2,
            "discharging_power_mw": [15507, 800],
            "charging_power_mw": [15582, 800],
            "storage_capacity_mwh": [24531, 1600],
            "n_units": [6, 2],
            "eff": [0.92, 0.9],
        }
    ).to_csv(prepared, sep=";", index=False)
    raw = tmp_path / "battery_2030.csv"
    pd.DataFrame(
        {
            "type": ["Battery"] * 3,
            "net_maximum_capacity_generation_perspective": [15065.542, 441.0, 800.0],
            "net_maximum_capacity_demand_perspective": [15065.542, 516.0, 800.0],
            "storage_capacity": [23375.526, 1155.0, 1600.0],
            "average_efficiency": [0.92, 0.92, 0.9],
            "country": ["UK", "UK", "IE"],
            "market_node": ["UK00", "UKNI", "IE00"],
            "year": [2030] * 3,
            "scenario": ["NationalTrends"] * 3,
        }
    ).to_csv(raw, sep=";", index=False)
    return prepared, raw


@pytest.mark.parametrize(
    "country_map, expected_ni",
    [({"IE": "IE_NOIE", "NI": "IE_NOIE", "GB": "GB"}, "IE_NOIE"), ({"NI": "NI", "IE": "IE", "GB": "GB"}, "NI")],
)
def test_bess_targets_move_northern_ireland_to_its_model_country(tmp_path, country_map, expected_ni) -> None:
    prepared, raw = battery_tables(tmp_path)
    kwargs = {"ref_year": 2030, "scenario": "NationalTrends", "country_map": country_map, "target_countries": None}

    targets = load_bess_country_targets(prepared, market_node_csv=raw, **kwargs).set_index("country")

    assert targets.loc["GB", "discharging_power_mw"] == pytest.approx(15066.0)
    assert targets.loc["GB", "charging_power_mw"] == pytest.approx(15066.0)
    assert targets.loc["GB", "capacity_mwh"] == pytest.approx(23376.0)
    ni = targets.loc[expected_ni]
    extra = 800.0 if expected_ni == "IE_NOIE" else 0.0
    assert ni["discharging_power_mw"] == pytest.approx(441.0 + extra)
    assert ni["capacity_mwh"] == pytest.approx(1155.0 + 2 * extra)
    assert set(ni["source_countries"].split(",")) <= {"IE", "NI"}

    # A table with market nodes needs no split; without a split NI stays in GB.
    direct = load_bess_country_targets(raw, **kwargs).set_index("country")
    assert direct.loc[expected_ni, "discharging_power_mw"] == pytest.approx(441.0 + extra)
    unsplit = load_bess_country_targets(prepared, **kwargs).set_index("country")
    assert unsplit.loc["GB", "discharging_power_mw"] == pytest.approx(15507.0)
