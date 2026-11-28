from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace

import pandas as pd
import pytest

from planning.common import DEFAULTS, load_settings, network_expansion
from planning.inputs import Carryover, _apply_line_carryover, network_tables
from planning.solve import solve_horizon
from planning.tests.test_deterministic_weather import configuration
from planning.tests.test_planning_model import toy_inputs


PAPER_CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def network(tmp_path, enabled):
    """A supplied 50-MW AC line, 30-MW HVDC link and a fixed converter."""
    pd.DataFrame({"line_id": ["ab"], "voltage": [380.], "r_eq": [1.],
                  "length": [100000.]}).to_csv(tmp_path / "lines.csv", index=False)
    pd.DataFrame({"link_id": ["dc"], "length": [100000.], "underground": [False]}).to_csv(
        tmp_path / "links.csv", index=False)
    static = SimpleNamespace(
        lines=pd.DataFrame({"line_id": ["ab"], "from_bus": ["A"], "to_bus": ["B"],
                            "susceptance_pu_or_mw_per_rad": [1000.], "capacity_mw": [50.]}),
        hvdc=pd.DataFrame({"hvdc_id": ["dc", "converter"], "source_id": ["dc", "converter"],
                           "from_bus": ["A", "A"], "to_bus": ["B", "B"],
                           "branch_type": ["link", "converter"], "capacity_mw": [30., 20.],
                           "loss_factor": [0., 0.]}))
    config = deepcopy(DEFAULTS)
    config["network"]["expansion"][2040]["enabled"] = enabled
    policy = network_expansion(config, 2040)
    costs = SimpleNamespace(line_eur_per_mw=lambda length: length * 10.,
                            link_eur_per_mw=lambda length, submarine: length * 10.)
    return (*network_tables(static, tmp_path, costs, policy), policy)


@pytest.mark.parametrize("enabled", [False, True])
def test_switch_preserves_tyndp_grid_and_controls_additional_ac_and_hvdc(tmp_path, enabled):
    lines, links, policy = network(tmp_path, enabled)
    assert lines.s_nom_mw.tolist() == [50.]
    assert links.p_nom_mw.tolist() == [30., 20.]
    assert lines.s_nom_max_mw.tolist() == [1750. if enabled else 50.]
    assert links.p_nom_max_mw.tolist() == ([2030., 20.] if enabled else [30., 20.])
    assert policy["volume_factor"] == (1.1 if enabled else None)


def test_fixed_grid_keeps_previous_circuit_additions_and_one_lp_iteration(tmp_path):
    lines, links, policy = network(tmp_path, False)
    carryover = Carryover(line_raw=pd.DataFrame({"raw_bus0": ["rA"], "raw_bus1": ["rB"], "added_mw": [10.]}))
    bus_map = pd.DataFrame({"bus_id": ["rA", "rB"], "bus_id_red": ["A", "B"]})
    lines, links = _apply_line_carryover(lines, links, carryover, bus_map)
    assert lines.s_nom_mw.tolist() == lines.s_nom_max_mw.tolist() == [60.]
    assert lines.b_mw_per_rad.iloc[0] == pytest.approx(1200.)
    x = toy_inputs(lines=lines, links=links, volume_factor=policy["volume_factor"], s_max_pu=.7)
    x.diagnostics["transmission_expansion"] = policy
    result = solve_horizon(x, configuration())
    assert len(result.iterations) == 1
    assert result.lines.s_opt_mw.tolist() == pytest.approx([60.])
    assert result.links.p_opt_mw.tolist() == pytest.approx([30., 20.])
    assert result.objective["transmission_expansion"]["enabled"] is False


def test_production_default_is_tcep_but_frozen_legacy_limits_keep_their_meaning(tmp_path):
    current = load_settings(PAPER_CONFIGS / "cep_maintenance_paper_k128.yaml")
    assert network_expansion(current, 2040)["enabled"]
    current["network"]["expansion"][2040]["enabled"] = False
    assert not network_expansion(current, 2040)["enabled"]
    current["network"]["expansion"][2040]["enabled"] = True
    assert network_expansion(current, 2040)["line_max_extension_mw"] == 1700.
    config = tmp_path / "old.yaml"
    config.write_text("project_root: .\ndata_root: .\nnetwork:\n  expansion:\n    2040:\n      line_max_extension_mw: 123.0\n", encoding="utf-8")
    assert network_expansion(load_settings(config), 2040)["line_max_extension_mw"] == 123.
    assert DEFAULTS["network"]["expansion"][2040]["enabled"] is False


def test_quoted_year_with_only_switch_inherits_extension_limits(tmp_path):
    config = tmp_path / "quoted.yaml"
    config.write_text("project_root: .\ndata_root: .\nnetwork:\n  expansion:\n    '2040':\n      enabled: true\n", encoding="utf-8")
    policy = network_expansion(load_settings(config), 2040)
    assert policy["line_max_extension_mw"] == 1700.
    assert policy["link_max_extension_mw"] == 2000.


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_switch_rejects_ambiguous_values(value):
    config = deepcopy(DEFAULTS)
    config["network"]["expansion"][2040]["enabled"] = value
    with pytest.raises(ValueError, match="enabled"):
        network_expansion(config, 2040)
