"""DC terminals carry network flows; investments belong to physical AC buses."""
import numpy as np
import pandas as pd
import pytest

from planning.inputs import Carryover, ac_siting_cells
from planning.tests.test_planning_model import toy_inputs


def test_dc_resource_potential_is_excluded_but_ac_island_remains_eligible():
    buses = pd.DataFrame({"bus_id": ["ISLAND_CORSICA", "corsica_terminal"], "is_dc": [False, True]})
    cells = pd.DataFrame({"cell_id": ["pv|0_0", "pv|0_1"],
                          "bus_id": buses.bus_id, "p_nom_max_mw": [100., 800.]})
    admitted, report = ac_siting_cells(cells, buses, Carryover())
    assert admitted.bus_id.tolist() == ["ISLAND_CORSICA"]
    assert admitted.p_nom_max_mw.sum() == 100.
    assert report["excluded_dc_cell_count"] == 1
    assert report["excluded_dc_potential_mw"] == 800.
    carry = Carryover(res_cells=pd.DataFrame({"cell_id": ["pv|0_1"], "added_mw": [30.]}))
    with pytest.raises(ValueError, match="carry-over.*DC terminals"):
        ac_siting_cells(cells, buses, carry)


def with_dc_terminal():
    inputs = toy_inputs()
    inputs.buses = pd.concat([inputs.buses, pd.DataFrame({"bus_id": ["terminal"], "country": ["XX"],
                             "sync_area": ["DC_ONLY"], "is_dc": [True]})], ignore_index=True)
    inputs.load = np.vstack([inputs.load, np.zeros((1, inputs.steps))])
    inputs.links = pd.DataFrame({"link_id": ["converter"], "bus0": ["A"], "bus1": ["terminal"],
        "p_nom_mw": [50.], "p_nom_max_mw": [50.], "loss": [0.], "length_km": [0.], "capex_eur_per_mw": [0.]})
    return inputs


@pytest.mark.parametrize("family", ["res", "thermal", "bess", "electrolyser_buses", "exo", "hydro", "dsr"])
def test_horizon_rejects_all_nodal_assets_on_dc_terminals(family):
    inputs = with_dc_terminal()
    inputs.validate()  # The converter terminal itself is legitimate.
    frame = getattr(inputs, family).copy()
    frame.loc[0, "bus_id"] = "terminal"
    setattr(inputs, family, frame)
    arrays = {"exo": ["exo_avail", "exo_cost"], "hydro": ["hydro_inflow"], "dsr": ["dsr_avail"]}
    for array in arrays.get(family, []):
        setattr(inputs, array, np.zeros((1, inputs.steps)))
    with pytest.raises(ValueError, match=family + ".*DC terminals"):
        inputs.validate()


def test_dc_load_and_dc_only_inertia_are_rejected():
    inputs = with_dc_terminal()
    inputs.load[-1, 0] = 1.
    with pytest.raises(ValueError, match="DC terminals must not carry load"):
        inputs.validate()
    inputs.load[-1] = 0.
    inputs.areas.loc[0, "area"] = "DC_ONLY"
    with pytest.raises(ValueError, match="area.*AC bus"):
        inputs.validate()
