"""Physical and file handoff checks for the public synthetic example."""

import numpy as np
import pytest
from networkx import Graph, connected_components

from .case_io import read_inputs, write_inputs
from .grid import build_grid, profiles


@pytest.mark.parametrize("nodes", [16, 32, 128, 256])
def test_pre_expansion_snapshots_preserve_the_network(nodes):
    cases = [build_grid(nodes, seed=17, year=year) for year in (2025, 2030, 2040)]
    reference = cases[0]
    bus_ids = [bus["id"] for bus in reference["buses"]]
    assert len(set(bus_ids)) == nodes
    for case in cases:
        assert [bus["id"] for bus in case["buses"]] == bus_ids
        assert case["lines"] == reference["lines"]
        graph = Graph()
        graph.add_nodes_from(bus_ids)
        graph.add_edges_from((line["bus0"], line["bus1"]) for line in case["lines"])
        areas = {bus["area"] for bus in case["buses"]}
        expected = {frozenset(b["id"] for b in case["buses"] if b["area"] == a) for a in areas}
        assert set(map(frozenset, connected_components(graph))) == expected
        graph.add_edges_from((link["bus0"], link["bus1"]) for link in case["links"])
        assert len(list(connected_components(graph))) == 1
    assert len(cases[0]["links"]) < len(cases[1]["links"]) < len(cases[2]["links"])


def test_case_exports_reproduce_inputs_and_profiles(tmp_path):
    case = build_grid(32, seed=23, year=2040)
    write_inputs(case, tmp_path / "inputs")
    loaded = read_inputs(tmp_path / "inputs")
    assert loaded == case
    expected_load, expected_cf = profiles(case, week=7, hour=76)
    load, cf = profiles(loaded, week=7, hour=76)
    np.testing.assert_array_equal(load, expected_load)
    np.testing.assert_array_equal(cf, expected_cf)
    assert np.all(load > 0)
    assert np.all((0 <= cf) & (cf <= 1))


@pytest.mark.parametrize("year", [2025, 2030, 2040])
def test_large_grids_share_demand_and_fleet_totals(year):
    coarse, fine = (build_grid(n, year=year) for n in (128, 256))
    for field in ("mw", "max_mw"):
        for kind in ("pv", "onwind"):
            totals = [sum(a[field] for a in g["renewables"] if a["kind"] == kind) for g in (coarse, fine)]
            assert totals[0] == pytest.approx(totals[1], abs=0.03)
    totals = [sum(a["mw"] for a in g["thermal"]) for g in (coarse, fine)]
    assert totals[0] == pytest.approx(totals[1], abs=0.03)
    for week, hour in ((0, 0), (13, 79), (26, 103), (39, 167)):
        load = [profiles(g, week, hour)[0].sum() for g in (coarse, fine)]
        assert load[0] == pytest.approx(load[1], abs=1e-6, rel=0)
