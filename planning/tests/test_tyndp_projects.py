"""TYNDP project policy: exact removal, LP options, export and audit rule."""

from __future__ import annotations

import json
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from planning import export_cep
from planning.audit_cep_export import expected_iterations
from planning.common import DEFAULTS, load_settings, network_expansion, tyndp_project_policy
from planning.inputs import network_tables
from planning.solve import solve_horizon
from planning.tests.test_deterministic_weather import configuration
from planning.tests.test_planning_model import toy_inputs
from planning.tyndp_projects import committed_network

CASE = "case"
POLICY = {"after_year": 2030, "statuses": ["under_construction"]}
BUS_MAP = {"r1": "A", "r2": "A", "r3": "B", "r4": "C", "r5": "D"}


PAPER_CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def raw_line(
    line_id,
    bus0,
    bus1,
    s_nom,
    r,
    x,
    b,
    length,
    *,
    voltage=380.0,
    circuits=1.0,
    source="base",
    project=None,
    year=None,
    status=None,
):
    tags = (
        ""
        if project is None
        else (f"tyndp_project_id={project};build_year={year};status={status};recommended_action=include_new_line")
    )
    return dict(
        line_id=line_id,
        bus0=bus0,
        bus1=bus1,
        voltage=voltage,
        s_nom=s_nom,
        r=r,
        x=x,
        b=b,
        length=length,
        circuits=circuits,
        tags=tags,
        grid_source=source,
    )


RAW = [
    raw_line("base_ab1", "r1", "r3", 1000.0, 1.0, 10.0, 1e-4, 100000.0),
    raw_line("base_ab2", "r2", "r3", 500.0, 0.5, 4.0, 2e-4, 50000.0, voltage=220.0),
    raw_line(
        "proj_ab",
        "r1",
        "r3",
        2000.0,
        0.5,
        5.0,
        2e-4,
        80000.0,
        circuits=2.0,
        source="tyndp2020_new",
        project="P1",
        year=2035,
        status="under_consideration",
    ),
    raw_line(
        "proj_ab_2028",
        "r2",
        "r3",
        1500.0,
        0.8,
        8.0,
        1e-4,
        60000.0,
        source="tyndp2020_new",
        project="P2",
        year=2028,
        status="in_permitting",
    ),
    raw_line("base_bc", "r3", "r4", 1000.0, 1.0, 12.0, 1e-4, 90000.0),
    raw_line(
        "proj_bc",
        "r3",
        "r4",
        1500.0,
        0.7,
        9.0,
        1e-4,
        90000.0,
        source="tyndp2020_upgrade",
        project="P3",
        year=2035,
        status="under_construction",
    ),
    raw_line(
        "proj_cd",
        "r4",
        "r5",
        1700.0,
        0.6,
        6.0,
        1e-4,
        70000.0,
        source="tyndp2020_new",
        project="P4",
        year=2036,
        status="under_consideration",
    ),
    raw_line(
        "proj_in",
        "r1",
        "r2",
        900.0,
        0.3,
        3.0,
        1e-4,
        20000.0,
        source="tyndp2020_new",
        project="P5",
        year=2035,
        status="under_consideration",
    ),
]
LINKS = pd.DataFrame(
    {
        "link_id": ["base_dc", "proj_dc", "proj_dc_2028", "proj_dc_uc"],
        "bus0": ["A", "B", "A", "C"],
        "bus1": ["D", "D", "C", "D"],
        "p_nom": [1000.0, 700.0, 500.0, 600.0],
        "length": [200000.0, 300000.0, 150000.0, 100000.0],
        "underground": ["t", "t", "f", "f"],
        "tags": [
            "",
            "tyndp_project_id=L1;build_year=2035;status=under_consideration",
            "tyndp_project_id=L2;build_year=2028;status=planned_not_yet_permitting",
            "tyndp_project_id=L3;build_year=2037;status=under_construction",
        ],
        "grid_source": ["base", "tyndp2020_new", "tyndp2020_new", "tyndp2020_new"],
    }
)


def reduce(raw: list[dict]) -> pd.DataFrame:
    """Independent restatement of the line-equivalent reduction with 380-kV lift."""
    frame = pd.DataFrame(raw)
    frame["u0"], frame["u1"] = frame.bus0.map(BUS_MAP), frame.bus1.map(BUS_MAP)
    frame = frame[frame.u0 != frame.u1].copy()
    factor = (380.0 / frame.voltage) ** 2
    frame["y"] = 1.0 / (frame.r * factor + 1j * frame.x * factor)
    frame["b_lift"] = frame.b / factor
    frame["u"] = [min(a, b) for a, b in zip(frame.u0, frame.u1)]
    frame["v"] = [max(a, b) for a, b in zip(frame.u0, frame.u1)]
    rows = []
    for i, ((u, v), group) in enumerate(frame.groupby(["u", "v"])):
        z = 1.0 / group.y.sum()
        rows.append(
            dict(
                line_id=f"eq_{i}",
                u=u,
                v=v,
                voltage=380.0,
                s_nom=group.s_nom.sum(),
                circuits=group.circuits.sum(),
                r_eq=z.real,
                x_eq=z.imag,
                b=group.b_lift.sum(),
                length=float(np.average(group.length, weights=group.s_nom)),
                n_lines=len(group),
                n_lines_imputed=0,
                grid_source=",".join(sorted(group.grid_source.unique())),
            )
        )
    return pd.DataFrame(rows)


def write_network(root, reduced=None):
    case = root / "grid" / "target_year_2040" / CASE
    raw = root / "grid" / "raw" / "2040"
    case.mkdir(parents=True)
    raw.mkdir(parents=True)
    (reduce(RAW) if reduced is None else reduced).to_csv(case / "lines.csv", sep=";", index=False)
    LINKS.to_csv(case / "links.csv", sep=";", index=False)
    pd.DataFrame({"bus_id": list(BUS_MAP), "bus_id_red": list(BUS_MAP.values())}).to_csv(
        case / "bus_map.csv", sep=";", index=False
    )
    (case / "scenario_manifest.json").write_text(
        json.dumps({"target_year": 2040, "rescale_380_impedances": True}), encoding="utf-8"
    )
    pd.DataFrame(RAW).to_csv(raw / "lines.csv", sep=";", index=False)
    return case, raw


def test_committed_network_removes_late_uncommitted_projects_exactly(tmp_path):
    case, raw = write_network(tmp_path)
    supplied = reduce(RAW).set_index("line_id")
    net = committed_network(case, raw, 2040, POLICY)
    lines = net.lines.set_index("line_id")
    assert list(lines.index) == ["eq_0", "eq_1"]
    expected = reduce([row for row in RAW if row["line_id"] != "proj_ab"]).set_index(["u", "v"]).loc[("A", "B")]
    for column in ("s_nom", "circuits", "r_eq", "x_eq", "b", "length", "n_lines"):
        assert lines.loc["eq_0", column] == pytest.approx(expected[column], rel=1e-12)
    assert lines.loc["eq_0", "tyndp_removed_s_nom"] == 2000.0
    # The committed upgrade keeps its corridor exactly as supplied.
    for column in ("s_nom", "r_eq", "x_eq", "b", "length"):
        assert lines.loc["eq_1", column] == supplied.loc["eq_1", column]
    assert net.dropped_lines.line_id.tolist() == ["eq_2"]
    assert net.removed_link_ids == {"proj_dc"}
    actions = net.details.set_index("asset_id")["action"].to_dict()
    assert actions == {
        "proj_ab": "removed_reduces_corridor",
        "proj_bc": "kept_status",
        "proj_cd": "removed_drops_corridor",
        "proj_in": "removed_inside_cluster",
        "proj_dc": "removed_link_option",
        "proj_dc_uc": "kept_status",
    }
    summary = net.summary
    assert summary["ac_corridors_dropped"] == ["eq_2"] and summary["ac_corridors_reduced"] == 1
    assert summary["ac_removed_s_nom_mw"] == pytest.approx(3700.0)
    assert summary["hvdc_removed_p_nom_mw"] == pytest.approx(700.0)
    removed_volume = 2000.0 * supplied.loc["eq_0", "length"] / 1000.0 + 1700.0 * 70.0 + 700.0 * 300.0
    length_effect = lines.loc["eq_0", "s_nom"] * (supplied.loc["eq_0", "length"] - lines.loc["eq_0", "length"]) / 1000.0
    assert summary["volume_supplied_mw_km"] - summary["volume_committed_mw_km"] == pytest.approx(
        removed_volume + length_effect
    )
    assert summary["reconstruction_max_relative_deviation"] < 1e-12


def test_unreproducible_reduction_stops_before_removing_anything(tmp_path):
    reduced = reduce(RAW)
    reduced.loc[1, "x_eq"] *= 1.01
    case, raw = write_network(tmp_path, reduced)
    with pytest.raises(ValueError, match="cannot be reproduced"):
        committed_network(case, raw, 2040, POLICY)


def static_network(case):
    reduced = pd.read_csv(case / "lines.csv", sep=";")
    lines = pd.DataFrame(
        {
            "line_id": reduced.line_id,
            "from_bus": reduced.u,
            "to_bus": reduced.v,
            "susceptance_pu_or_mw_per_rad": reduced.voltage**2 / reduced.x_eq,
            "capacity_mw": reduced.s_nom,
        }
    )
    hvdc = pd.DataFrame(
        {
            "hvdc_id": [f"link:{i}" for i in LINKS.link_id] + ["converter:c"],
            "source_id": LINKS.link_id.tolist() + ["c"],
            "from_bus": LINKS.bus0.tolist() + ["A"],
            "to_bus": LINKS.bus1.tolist() + ["D"],
            "branch_type": ["link"] * len(LINKS) + ["converter"],
            "capacity_mw": LINKS.p_nom.tolist() + [100.0],
            "loss_factor": [0.02] * len(LINKS) + [0.0],
        }
    )
    return SimpleNamespace(lines=lines, hvdc=hvdc)


@pytest.mark.parametrize("enabled", [True, False])
def test_lp_tables_offer_removed_projects_only_with_expansion(tmp_path, enabled):
    case, raw = write_network(tmp_path)
    net = committed_network(case, raw, 2040, POLICY)
    config = deepcopy(DEFAULTS)
    config["network"]["expansion"][2040]["enabled"] = enabled
    expansion = network_expansion(config, 2040)
    costs = SimpleNamespace(
        line_eur_per_mw=lambda length: length * 10.0, link_eur_per_mw=lambda length, submarine: length * 10.0
    )
    lines, links = network_tables(static_network(case), case, costs, expansion, net)
    committed = net.lines.set_index("line_id")
    lines = lines.set_index("line_id")
    assert list(lines.index) == ["eq_0", "eq_1"]
    assert lines.loc["eq_0", "s_nom_mw"] == committed.loc["eq_0", "s_nom"]
    assert lines.loc["eq_0", "b_mw_per_rad"] == pytest.approx(380.0**2 / committed.loc["eq_0", "x_eq"])
    assert lines.loc["eq_0", "r_ohm"] == committed.loc["eq_0", "r_eq"]
    assert lines.loc["eq_0", "length_km"] == pytest.approx(committed.loc["eq_0", "length"] / 1000.0)
    extra = 1700.0 if enabled else 0.0
    assert lines.s_nom_max_mw.tolist() == pytest.approx(
        [committed.loc["eq_0", "s_nom"] + extra + (2000.0 if enabled else 0.0), committed.loc["eq_1", "s_nom"] + extra]
    )
    links = links.set_index("link_id")
    if enabled:
        assert (links.loc["link:proj_dc", "p_nom_mw"], links.loc["link:proj_dc", "p_nom_max_mw"]) == (0.0, 700.0)
        assert links.loc["link:base_dc", "p_nom_max_mw"] == 3000.0
    else:
        assert "link:proj_dc" not in links.index
        assert links.loc["link:base_dc", "p_nom_max_mw"] == 1000.0
    assert links.loc["converter:c", "p_nom_max_mw"] == 100.0


def test_lp_builds_zero_capacity_option_within_volume_of_existing_network():
    links = pd.DataFrame(
        {
            "link_id": ["option"],
            "bus0": ["A"],
            "bus1": ["B"],
            "p_nom_mw": [0.0],
            "p_nom_max_mw": [30.0],
            "loss": [0.0],
            "length_km": [100.0],
            "capex_eur_per_mw": [1.0],
        }
    )
    inputs = toy_inputs(links=links, volume_factor=1.1)
    inputs.lines["s_nom_max_mw"] = inputs.lines["s_nom_mw"] + 100.0
    result = solve_horizon(inputs, configuration())
    built = result.links.set_index("link_id").loc["option", "p_opt_mw"]
    volume = float((result.lines.s_opt_mw * result.lines.length_km).sum()) + built * 100.0
    assert 0.0 <= built <= 30.0 + 1e-6
    # The option has no existing capacity, so it does not raise the reference.
    assert volume <= 1.1 * 50.0 * 100.0 + 5e-2


def test_export_writes_committed_baseline_and_only_built_options(tmp_path):
    case, raw = write_network(tmp_path)
    pd.DataFrame(
        {
            "voltage_class": [380],
            "template_s_nom_per_circuit_mva_median": [1700.0],
            "template_r_per_km_median": [2e-5],
            "template_x_per_km_median": [2e-4],
            "template_b_per_km_median": [1e-8],
        }
    ).to_csv(tmp_path / "templates.csv", sep=";", index=False)
    settings = deepcopy(DEFAULTS)
    settings.update({"project_root": str(tmp_path), "data_root": str(tmp_path / "DATA"), "network_case": CASE})
    settings["network"]["line_parameter_templates_csv"] = str(tmp_path / "templates.csv")
    settings["network"]["tyndp_projects"] = {2040: {"mode": "committed"}}
    committed = committed_network(case, raw, 2040, POLICY).lines.set_index("line_id")
    for option_mw, present in ((700.0, True), (0.4, False)):
        result = SimpleNamespace(
            lines=pd.DataFrame(
                {
                    "line_id": ["eq_0", "eq_1"],
                    "s_nom_mw": committed.s_nom.tolist(),
                    "s_opt_mw": [committed.loc["eq_0", "s_nom"] + 1700.0, committed.loc["eq_1", "s_nom"]],
                }
            ),
            links=pd.DataFrame(
                {
                    "link_id": [f"link:{i}" for i in LINKS.link_id],
                    "p_nom_mw": [1000.0, 0.0, 500.0, 600.0],
                    "p_opt_mw": [1000.0, option_mw, 500.0, 600.0],
                }
            ),
        )
        target = export_cep.export_grid(settings, 2040, result)
        lines = pd.read_csv(target / "lines.csv", sep=";").set_index("line_id")
        assert list(lines.index) == ["eq_0", "eq_1"]
        assert lines.loc["eq_0", "s_nom"] == pytest.approx(committed.loc["eq_0", "s_nom"] + 1700.0)
        assert lines.loc["eq_1", "s_nom"] == pytest.approx(committed.loc["eq_1", "s_nom"])
        links = pd.read_csv(target / "links.csv", sep=";").set_index("link_id")
        assert ("proj_dc" in links.index) is present
        if present:
            assert links.loc["proj_dc", "p_nom"] == pytest.approx(700.0) and bool(links.loc["proj_dc", "tyndp_option"])
        assert links.loc["base_dc", "p_nom"] == 1000.0
        assert (target / "tyndp_projects.csv").is_file()
        assert json.loads((target / "tyndp_project_policy.json").read_text())["hvdc_links_removed"] == ["proj_dc"]


def test_policy_defaults_validation_and_production_switches(tmp_path):
    settings = deepcopy(DEFAULTS)
    assert tyndp_project_policy(settings, 2040) == {"mode": "all"}
    settings["network"]["tyndp_projects"] = {2040: {"mode": "committed"}}
    policy = tyndp_project_policy(settings, 2040)
    assert (policy["after_year"], policy["statuses"]) == (2030, ["under_construction"])
    for bad in (
        {"mode": "some"},
        {"mode": "committed", "after_year": 2040},
        {"mode": "committed", "statuses": ["built"]},
        {"mode": "committed", "year": 2030},
    ):
        settings["network"]["tyndp_projects"] = {2040: bad}
        with pytest.raises(ValueError):
            tyndp_project_policy(settings, 2040)
    config = tmp_path / "committed.yaml"
    config.write_text(
        "project_root: .\ndata_root: .\nnetwork:\n  tyndp_projects:\n    '2040': {mode: committed}\n", encoding="utf-8"
    )
    assert tyndp_project_policy(load_settings(config), 2040)["mode"] == "committed"


def test_production_defaults_to_tcep_after_2030():
    # The 2030 solve stays fixed; only the following horizon gets project options.
    for path in (PAPER_CONFIGS / "cep_maintenance_paper_k128.yaml", PAPER_CONFIGS / "cep_maintenance_paper_k256.yaml"):
        production = load_settings(path)
        assert tyndp_project_policy(production, 2030) == {"mode": "all"}
        assert network_expansion(production, 2030)["enabled"] is False
        committed = tyndp_project_policy(production, 2040)
        assert (committed["mode"], committed["after_year"], committed["statuses"]) == (
            "committed", 2030, ["under_construction"])
        assert network_expansion(production, 2040)["enabled"] is True
        assert network_expansion(production, 2040)["line_max_extension_mw"] == 1700.0
        assert network_expansion(production, 2040)["link_max_extension_mw"] == 2000.0
        assert network_expansion(production, 2040)["volume_factor"] == 1.1
        # The fixed-grid alternative still needs only the documented switches.
        production["network"]["tyndp_projects"][2040]["mode"] = "all"
        production["network"]["expansion"][2040]["enabled"] = False
        assert tyndp_project_policy(production, 2040) == {"mode": "all"}
        assert network_expansion(production, 2040)["enabled"] is False

    single_horizon = load_settings(PAPER_CONFIGS / "cep_maintenance_paper_k128.yaml")
    assert single_horizon["horizons"] == [2030]
    assert tyndp_project_policy(single_horizon, 2030) == {"mode": "all"}
    assert network_expansion(single_horizon, 2030)["enabled"] is False


def test_audit_expects_one_solve_for_a_fixed_network():
    fixed = pd.DataFrame({"s_nom_mw": [50.0], "s_nom_max_mw": [50.0]})
    extendable = pd.DataFrame({"s_nom_mw": [50.0], "s_nom_max_mw": [80.0]})
    assert expected_iterations(fixed, DEFAULTS, 1) and not expected_iterations(fixed, DEFAULTS, 2)
    assert not expected_iterations(extendable, DEFAULTS, 1)
    assert expected_iterations(extendable, DEFAULTS, 2) and expected_iterations(extendable, DEFAULTS, 3)
