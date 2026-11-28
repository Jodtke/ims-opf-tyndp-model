from __future__ import annotations

import pandas as pd
import pytest

from grid.grid_reduction import (
    _prep_buses,
    _raw_network_buses_for_disaggregation,
    add_sync_area_to_buses,
    simplify_network_to_380_equivalent,
)


def danish_network():
    buses = pd.DataFrame(
        {
            "bus_id": ["de", "west", "offshore", "east", "se", "dc_terminal"],
            "country": ["DE", "DK", "DK", "DK", "SE", "DK"],
            "x": [9, 10.920, 11.153, 12, 13, 11.2],
            "y": [54, 56, 56.6, 55.6, 56, 56],
            "voltage": [400, 400, 220, 400, 400, 320],
            "dc": ["f", "f", "f", "f", "f", "t"],
        }
    )
    lines = pd.DataFrame(
        {
            "bus0": ["de", "east", "west", "dc_terminal"],
            "bus1": ["west", "se", "dc_terminal", "east"],
        }
    )
    transformers = pd.DataFrame({"bus0": ["west"], "bus1": ["offshore"]})
    return buses, lines, transformers


def test_danish_offshore_follows_ac_component_and_dc_does_not_join_areas():
    buses, lines, transformers = danish_network()
    original = buses.copy(deep=True)
    result = add_sync_area_to_buses(_prep_buses(buses), lines=lines, transformers=transformers).set_index("bus_id")
    assert result.loc[["west", "offshore"], "sync_area"].eq("CESA").all()
    assert result.loc["east", "sync_area"] == "NORDICS"
    assert result.loc["offshore", "sync_area_source"] == "danish_ac_component"
    assert pd.isna(result.loc["offshore", "sync_node"])
    assert result.loc["east", "sync_node"] == "SYNC_NORD"
    pd.testing.assert_frame_equal(buses, original)


def test_danish_unanchored_component_requires_explicit_assignment():
    buses, _, _ = danish_network()
    isolated = _prep_buses(buses.loc[buses.bus_id.eq("offshore")])
    with pytest.raises(ValueError, match="unanchored"):
        add_sync_area_to_buses(isolated)
    result = add_sync_area_to_buses(isolated, override_bus_to_area={"offshore": "CESA"})
    assert result.sync_area.tolist() == ["CESA"]
    assert result.sync_area_source.tolist() == ["explicit_override"]


def test_danish_ac_bridge_between_sync_areas_is_rejected():
    buses, lines, transformers = danish_network()
    lines.loc[len(lines)] = ["west", "east"]
    with pytest.raises(ValueError, match="conflicting anchors"):
        add_sync_area_to_buses(_prep_buses(buses), lines=lines, transformers=transformers)


def test_conflicting_danish_explicit_override_is_not_silently_dropped():
    buses, lines, transformers = danish_network()
    with pytest.raises(ValueError, match="conflicting anchors"):
        add_sync_area_to_buses(
            _prep_buses(buses),
            lines=lines,
            transformers=transformers,
            override_bus_to_area={"offshore": "NORDICS"},
        )


def test_fixed_island_still_takes_precedence_over_override():
    buses, _, _ = danish_network()
    isolated = _prep_buses(buses.loc[buses.bus_id.eq("offshore")])
    isolated["fixed_island"] = "island_test"
    result = add_sync_area_to_buses(isolated, override_bus_to_area={"offshore": "CESA"})
    assert result.sync_area.tolist() == ["island_test"]
    assert result.sync_node.tolist() == ["ISLAND_island_test"]


def test_raw_disaggregation_export_uses_transformer_connectivity():
    buses, lines, transformers = danish_network()
    result = _raw_network_buses_for_disaggregation(buses, lines, transformers).set_index("bus_id")
    assert result.loc["offshore", "sync_area"] == "CESA"
    assert result.loc["offshore", "sync_area_source"] == "danish_ac_component"


def test_non_danish_assignment_does_not_require_topology():
    buses, _, _ = danish_network()
    result = add_sync_area_to_buses(_prep_buses(buses.loc[~buses.country.eq("DK")])).set_index("bus_id")
    assert result.loc["de", "sync_area"] == "CESA"
    assert result.loc["se", "sync_area"] == "NORDICS"


def test_380_aggregation_keeps_topological_area_when_centroid_crosses_old_longitude_boundary():
    buses, _, _ = danish_network()
    buses = _prep_buses(buses.loc[buses.bus_id.isin(["de", "west", "offshore"])])
    lines = pd.DataFrame(
        {
            "line_id": ["de-west"],
            "bus0": ["de"],
            "bus1": ["west"],
            "voltage": [400],
            "r": [1.0],
            "x": [10.0],
            "b": [0.01],
            "circuits": [1.0],
            "s_nom": [500.0],
            "length": [1000.0],
        }
    )
    transformers = pd.DataFrame(
        {
            "transformer_id": ["west-offshore"],
            "bus0": ["west"],
            "bus1": ["offshore"],
            "s_nom": [500.0],
            "voltage_bus0": [400],
            "voltage_bus1": [220],
        }
    )
    buses = add_sync_area_to_buses(buses, lines=lines, transformers=transformers)
    result = simplify_network_to_380_equivalent(
        buses,
        lines,
        pd.DataFrame(columns=["link_id", "bus0", "bus1", "p_nom"]),
        pd.DataFrame(columns=["converter_id", "bus0", "bus1", "p_nom"]),
        transformers,
        pd.DataFrame({"assigned_bus": ["west"]}),
    )["buses"].set_index("bus_id")
    assert result.loc["west", "lon"] > 10.95
    assert result.loc["west", "sync_area"] == "CESA"
    assert pd.isna(result.loc["west", "sync_node"])
