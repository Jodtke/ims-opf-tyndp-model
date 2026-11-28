"""TMS chronology, physical identities and dispatch/certificate regressions."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from planning.benders import AnnualTemplate, annual_inputs
from planning.network_maintenance import _dc_table, project_ac, project_dc, weekly_availability
from planning.tests.test_planning_model import solve, toy_inputs
from planning.tyndp_projects import _aggregate, _lifted_members


def schedule(identity="parent", *, start=52, duration=2, units=2, capacity=100., dc=False):
    rows = []
    for offset in range(duration):
        rows.append({"dc_id" if dc else "corridor_id": identity, "week_start": (start - 1 + offset) % 52 + 1,
                     "starts_n": int(offset == 0), "active_n": 1,
                     "pmax_total_mw" if dc else "cap_total_mw": capacity,
                     "n_poles_total" if dc else "n_parallel_total": units,
                     "event_dur_weeks": duration, "available_capacity_mw": capacity * (1 - 1 / units),
                     "available_capacity_share": 1 - 1 / units})
    return pd.DataFrame(rows)


def test_sparse_native_partial_outage_wraps_and_rejects_missing_week():
    assets = pd.DataFrame({"capacity": [100.], "units": [2], "required_starts": [1]}, index=["parent"])
    kwargs = dict(id_column="corridor_id", total_column="cap_total_mw", units_column="n_parallel_total", duration=2)
    frame = schedule()
    actual = weekly_availability(frame, assets, **kwargs)
    assert actual[0, 0] == actual[0, 51] == .5
    assert np.all(actual[0, 1:51] == 1.)
    with pytest.raises(ValueError, match="Incomplete/inconsistent"):
        weekly_availability(frame.iloc[:1], assets, **kwargs)
    with pytest.raises(ValueError, match="available_capacity"):
        weekly_availability(frame.assign(available_capacity_mw=100.), assets, **kwargs)


def test_native_ac_export_loading_margin_is_not_part_of_maintenance_fraction():
    assets = pd.DataFrame({"capacity": [100.], "units": [2], "required_starts": [1]}, index=["parent"])
    rows = schedule(capacity=70.)
    kwargs = dict(id_column="corridor_id", total_column="cap_total_mw", units_column="n_parallel_total", duration=2)
    actual = weekly_availability(rows, assets, loading_factor=.7, **kwargs)
    assert actual[0, 0] == actual[0, 51] == .5
    assert np.all(actual[0, 1:51] == 1.)
    with pytest.raises(ValueError, match="cap_total_mw"):
        weekly_availability(rows, assets, **kwargs)


def test_converter_outage_is_derived_from_links_without_independent_starts():
    assets = pd.DataFrame({"capacity": [100.], "units": [1], "required_starts": [0]}, index=["conv"])
    rows = schedule("conv", units=1, capacity=70., dc=True).assign(starts_n=0)
    active = np.zeros(52, int)
    active[[0, 51]] = 1
    kwargs = dict(id_column="dc_id", total_column="pmax_total_mw", units_column="n_poles_total", duration=2, loading_factor=.7)
    result = weekly_availability(rows, assets, derived_active={"conv": active}, **kwargs)
    assert result[0, 0] == result[0, 51] == 0
    with pytest.raises(ValueError, match="Incomplete/inconsistent"):
        weekly_availability(rows.iloc[:1], assets, derived_active={"conv": active}, **kwargs)


def test_native_absence_only_allowed_when_no_maintenance_required():
    assets = pd.DataFrame({"capacity": [100.], "units": [1], "required_starts": [0]}, index=["parent"])
    kwargs = dict(id_column="corridor_id", total_column="cap_total_mw", units_column="n_parallel_total", duration=2)
    assert np.all(weekly_availability(schedule().iloc[:0], assets, **kwargs) == 1.)
    with pytest.raises(ValueError, match="Incomplete/inconsistent"):
        weekly_availability(schedule().iloc[:0], assets.assign(required_starts=1), **kwargs)


def test_full_native_outage_snaps_only_mip_roundoff_to_zero():
    assets = pd.DataFrame({"capacity": [1000.], "units": [1], "required_starts": [1]}, index=["parent"])
    rows = schedule(units=1, capacity=1000.).assign(available_capacity_mw=.005, available_capacity_share=.000005)
    kwargs = dict(id_column="corridor_id", total_column="cap_total_mw", units_column="n_parallel_total", duration=2)
    actual = weekly_availability(rows, assets, **kwargs)
    assert actual[0, 0] == actual[0, 51] == 0.
    with pytest.raises(ValueError, match="available_capacity"):
        weekly_availability(rows.assign(available_capacity_mw=1.), assets, **kwargs)


def test_tms_dispatch_opens_ac_and_preserves_partial_n1_and_losses():
    x = toy_inputs(loss_tangents=3, s_max_pu=.7)
    a = np.array([[0., 0., .5, .5, 1., 1., 1., 1.]])
    x.line_availability = x.line_susceptance_factor = a
    x.line_resistance_factor = np.divide(1., a, out=np.zeros_like(a), where=a > 0)
    x.validate()
    model = solve(x)
    flow, theta, loss = model.series("flow"), model.series("theta"), model.series("loss")
    assert np.all(np.abs(flow) <= .7 * 50 * a + 1e-6)
    assert np.allclose(flow, 1000 * a * (theta[:1] - theta[1:]), atol=1e-6)
    assert np.allclose(loss[:, :2], 0.)
    fixed, upper = x.angle_gauges_and_bounds(bounds=True)
    assert fixed[:, :2].all()  # Two separate islands, not a hidden angle equality.
    assert np.all(fixed[0]) and not fixed[1, 2:].any()
    assert np.all(np.abs(theta) <= upper + 1e-6)
    model.model.dispose()


def test_dc_pole_outage_and_new_link_stay_separate():
    x = toy_inputs()
    x.lines = x.lines.iloc[:0]
    x.links = pd.DataFrame({"link_id": ["old", "new"], "bus0": ["A", "A"], "bus1": ["B", "B"],
                            "p_nom_mw": [40., 10.], "p_nom_max_mw": [40., 10.], "loss": [.02, .02],
                            "length_km": [50., 50.], "capex_eur_per_mw": [1., 1.]})
    x.link_availability = np.array([[0., .5, 1., 1., 1., 1., 1., 1.], np.ones(8)])
    model = solve(x)
    for name in ("hvdc_fwd", "hvdc_rev"):
        assert np.all(model.series(name) <= np.array([[40.], [10.]]) * x.link_availability + 1e-6)
    model.model.dispose()


def test_annual_slicing_and_certificate_bounds_include_tms():
    x = toy_inputs(loss_tangents=2)
    a = np.array([[.5, 0., 1., 1., 1., 1., 1., 1.]])
    kwargs = {name: np.tile(getattr(x, name), (1, 2)) for name in
              ("load", "res_cf", "exo_avail", "exo_cost", "hydro_inflow", "dsr_avail")}
    x = replace(x, weather_years=[2000, 2001], year_weights=np.array([.5, .5]),
                h2_demand_week=np.zeros((2, 1)), line_availability=np.tile(a, (1, 2)),
                line_susceptance_factor=np.tile(a, (1, 2)),
                line_resistance_factor=np.tile(np.divide(1., a, out=np.zeros_like(a), where=a > 0), (1, 2)), **kwargs)
    annual = annual_inputs(x, 1)
    annual.validate()
    assert np.array_equal(annual.line_availability, a)
    # Compiling must also build finite angle/loss certificate boxes for islands.
    compiled = AnnualTemplate.compile(annual)
    assert np.isfinite(compiled.box_lower).all() and np.isfinite(compiled.box_upper).all()


def raw_grid():
    return pd.DataFrame({"line_id": ["old_a", "old_b", "project"], "bus0": ["a", "c", "a"],
                         "bus1": ["b", "d", "d"], "r": [1., 2., 1.], "x": [10., 20., 10.],
                         "b": [0., 0., 0.], "s_nom": [100., 50., 25.], "circuits": [2., 2., 1.],
                         "length": [10000., 20000., 10000.], "voltage": [380.] * 3,
                         "grid_source": ["base", "base", "tyndp2020"],
                         "tags": ["", "", "tyndp_project_id=99;build_year=2040;status=Planned"]})


def equivalent(raw, mapping):
    members = _lifted_members(raw, mapping, True)
    frame = _aggregate(members.loc[members.between_clusters])
    frame["line_id"] = [f"eq_{i}" for i in range(len(frame))]
    frame["voltage"] = 380.
    return frame


def model_lines(frame, *, carryover=1.):
    return pd.DataFrame({"line_id": frame.line_id, "bus0": frame.u, "bus1": frame.v,
                         "s_nom_mw": frame.s_nom * carryover, "s_nom_max_mw": frame.s_nom * carryover,
                         "b_mw_per_rad": 380.**2 / frame.x_eq * carryover,
                         "r_ohm": frame.r_eq / carryover, "v_kv": 380.})


def test_reclustering_maps_raw_id_not_reused_eq_id_and_preserves_new_project():
    raw = raw_grid()
    source_map = pd.Series({"a": "S0", "b": "S1", "c": "S2", "d": "S3"})
    target_map = pd.Series({"a": "T0", "b": "T1", "c": "T1", "d": "T0"})
    source = equivalent(raw.iloc[:2], source_map)
    target = equivalent(raw, target_map)
    # The project lies inside T0 here, so test its contribution separately below.
    profiles = np.ones((2, 52))
    profiles[0, 0] = 0.
    profiles[1, 0] = .5
    arrays, audit = project_ac(source, source_map, profiles, raw, target_map, target, model_lines(target, carryover=1.2),
                              source_year=2030, rescale_source=True, rescale_target=True, internal_policy="error")
    assert arrays[0][0, 0] == pytest.approx(25. / 150.)
    assert arrays[1][0, 0] == pytest.approx(1. / 6.)
    assert arrays[2][0, 0] == pytest.approx(6.)
    assert {row["raw_line_id"] for row in audit} == {"old_a", "old_b"}
    # Independent new project is not turned off with the old corridor.
    target_map = pd.Series({"a": "T0", "b": "T1", "c": "T0", "d": "T1"})
    target = equivalent(raw, target_map)
    profiles[:, 0] = 0.
    arrays, audit = project_ac(source, source_map, profiles, raw, target_map, target, model_lines(target),
                              source_year=2030, rescale_source=True, rescale_target=True, internal_policy="error")
    assert arrays[0][0, 0] == pytest.approx(25. / 175.)
    assert next(r for r in audit if r["raw_line_id"] == "project")["mapping"] == "new_project"
    with pytest.raises(ValueError, match="s_nom"):
        project_ac(source.assign(s_nom=source.s_nom * 2), source_map, profiles, raw, target_map, target, model_lines(target),
                   source_year=2030, rescale_source=True, rescale_target=True, internal_policy="error")


def test_source_internal_members_require_explicit_policy():
    raw = raw_grid().iloc[:2]
    source_map = pd.Series({"a": "S0", "b": "S1", "c": "S2", "d": "S2"})
    target_map = pd.Series({"a": "T0", "b": "T1", "c": "T0", "d": "T1"})
    source, target = equivalent(raw, source_map), equivalent(raw, target_map)
    kwargs = dict(source_year=2030, rescale_source=True, rescale_target=True)
    with pytest.raises(ValueError, match="no TMS representation"):
        project_ac(source, source_map, np.zeros((1, 52)), raw, target_map, target, model_lines(target), internal_policy="error", **kwargs)
    arrays, audit = project_ac(source, source_map, np.zeros((1, 52)), raw, target_map, target, model_lines(target),
                              internal_policy="available", **kwargs)
    assert np.allclose(arrays[0], 1 / 3)
    assert audit[-1]["mapping"] == "internal_to_source_cluster"


def test_dc_identity_and_project_provenance(tmp_path):
    mapping = pd.Series({"a": "A", "b": "B"})
    frame = pd.DataFrame({"link_id": ["old", "new"], "bus0": ["A", "A"], "bus1": ["B", "B"],
                          "p_nom": [100., 100.], "tags": ["", "tyndp_project_id=2;build_year=2040"]})
    frame.to_csv(tmp_path / "links.csv", index=False)
    source = frame.iloc[:1].rename(columns={"link_id": "source_id", "p_nom": "capacity"}).assign(branch_type="link", units=2)
    links = frame.rename(columns={"link_id": "source_id"}).assign(branch_type="link", link_id=["link:old", "link:new"])
    result, _ = project_dc(source, np.full((1, 52), .5), links, tmp_path, mapping, mapping, source_year=2030)
    assert np.all(result[0] == .5) and np.all(result[1] == 1.)
    with pytest.raises(ValueError, match="physical endpoints"):
        project_dc(source, np.ones((1, 52)), links.assign(bus1="C"), tmp_path, mapping, mapping, source_year=2030)
    frame.assign(tags="").to_csv(tmp_path / "links.csv", index=False)
    with pytest.raises(ValueError, match="no new-project provenance"):
        project_dc(source, np.ones((1, 52)), links, tmp_path, mapping, mapping, source_year=2030)


def native_fixture(tmp_path):
    """A real native file handoff, without running maintenance optimization."""
    from planning.network_maintenance import SEMANTICS
    from planning.tests.test_thermal_availability import fixture_settings, week_map
    settings = fixture_settings(tmp_path)
    settings["time"] = {"calendar": "w17_w16", "block_hours": 3}
    settings["network"]["maintenance"].update(enabled=True, internal_source_members="available",
                                             raw_network_dir=str(tmp_path / "raw"))
    settings["thermal_outages"]["maintenance"]["calendar"] = "w17_w16"
    run, grid = tmp_path / "maintenance", tmp_path / "source_grid"
    grid.mkdir()
    (tmp_path / "raw").mkdir()
    week_map(17).to_csv(run / "opf_maintenance_year_week_mapping.csv", index=False)
    mapping = pd.Series({"a": "A", "b": "B", "c": "C", "d": "D"})
    raw = raw_grid()
    raw.loc[2, "tags"] = "tyndp_project_id=99;build_year=2030"
    raw.to_csv(tmp_path / "raw/lines.csv", index=False)
    lines = equivalent(raw.iloc[:2], mapping)
    lines.to_csv(grid / "lines.csv", index=False)
    mapping.rename_axis("bus_id").rename("bus_id_red").reset_index().to_csv(grid / "bus_map.csv", index=False)
    manifest = {"target_year": 2025, "rescale_380_impedances": True}
    (grid / "scenario_manifest.json").write_text(json.dumps(manifest))
    pd.DataFrame({"input_key": ["NETWORK_LINES"], "path": [str(grid / "lines.csv")]}).to_csv(run / "opf_input_paths.csv", index=False)
    pd.DataFrame({"phase": ["optimization_total"]}).to_csv(run / "phase_times.csv", index=False)
    config = {"model_semantics": {"ac_network_parameterization": SEMANTICS},
              "params": {"YEAR": 2025, "LINE_MAINT": True, "HEURISTIC": False,
                         "FIX_LINE_MAINTENANCE_FROM_HEURISTIC": False,
                         "LINE_MAX_LOADING_FACTOR": 1.,
                         "AC_LINE_MAINTENANCE_DURATION_WEEKS": 2,
                         "DC_LINK_MAINTENANCE_DURATION_WEEKS": 2,
                         "DC_LINK_MAINTENANCE_FREQUENCY_PER_YEAR": 0}}
    (run / "run_config.json").write_text(json.dumps(config))
    requirements, events = [], []
    for row in lines.itertuples(index=False):
        parent = "parent_" + row.line_id
        requirements.append({"parent_corridor_id": parent, "source_ac_id": row.line_id, "branch_type": "line",
                             "bus_from": row.u, "bus_to": row.v, "nominal_capacity_mw": row.s_nom,
                             "series_beta_mw_per_rad": 380.**2 / row.x_eq, "physical_units_in_model_element": 2,
                             "required_maintenance_starts_per_year": 2})
        events.extend([schedule(parent, start=52, capacity=row.s_nom), schedule(parent, start=10, capacity=row.s_nom)])
    pd.DataFrame(requirements).to_csv(run / "opf_ac_maintenance_requirements.csv", index=False)
    pd.concat(events).to_csv(run / "maint_ac_corridors_linemaint.csv", index=False)
    schedule(dc=True).iloc[:0].to_csv(run / "maint_dc_links_linemaint.csv", index=False)
    target = equivalent(raw, mapping)
    target.to_csv(tmp_path / "grid/lines.csv", index=False)
    mapping.rename_axis("bus_id").rename("bus_id_red").reset_index().to_csv(tmp_path / "grid/bus_map.csv", index=False)
    (tmp_path / "grid/scenario_manifest.json").write_text(json.dumps({**manifest, "target_year": 2030}))
    return settings, target


def test_complete_native_freeze_projection_seasonal_tail_and_integrity(tmp_path):
    from planning.network_maintenance import load_network_maintenance
    from planning.thermal_availability import freeze_maintenance, require_maintenance_ready
    settings, target = native_fixture(tmp_path)
    marker = freeze_maintenance(settings, 2030)
    frozen = require_maintenance_ready(settings, 2030)
    assert "network_maintenance" in frozen
    arrays, diagnostics = load_network_maintenance(settings, 2030, [1996], tmp_path / "grid",
                                                   model_lines(target), pd.DataFrame())
    a = arrays["line_availability"]
    assert a.shape == (3, 2920)
    old = target.line_id[target.u.eq("A") & target.v.eq("B")].index[0]
    assert np.all(a[old, :56] == .5)  # First 168 hours.
    assert np.all(a[old, -64:] == .5)  # Last model week: 192 hours, not 168.
    assert a[old, -65] == 1.
    assert diagnostics["source_year"] == 2025
    assert any(row["mapping"] == "new_project" for row in diagnostics["ac_mapping"])
    # A source-folder rebuild cannot rewrite the accepted frozen input.
    (tmp_path / "source_grid/lines.csv").write_text("changed after handoff")
    require_maintenance_ready(settings, 2030)
    from pathlib import Path
    Path(frozen["network_maintenance"]["snapshot"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        require_maintenance_ready(settings, 2030)
    assert marker.exists()


def test_native_freeze_rejects_gms_stage_with_fixed_tms(tmp_path):
    from planning.thermal_availability import freeze_maintenance
    settings, _ = native_fixture(tmp_path)
    path = tmp_path / "maintenance/run_config.json"
    config = json.loads(path.read_text())
    config["params"]["FIX_LINE_MAINTENANCE_FROM_HEURISTIC"] = True
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="completed optimized TMS"):
        freeze_maintenance(settings, 2030)


def test_collapsed_dc_renumbering_requires_unique_electrical_identity(tmp_path):
    frame = pd.DataFrame({"link_id": ["hvdc_ac_0"], "bus0": ["A"], "bus1": ["B"], "p_nom": [100.],
                          "length": [10000.], "voltage": [320.], "n_dc_links": [1], "n_converters": [2],
                          "link_model": ["collapsed_hvdc_ac"], "collapse_case": ["dc_dc_plus_2conv"]})
    source = _dc_table(frame, pd.DataFrame())
    target = frame.assign(link_id="hvdc_ac_7")
    target.to_csv(tmp_path / "links.csv", index=False)
    links = _dc_table(target, pd.DataFrame()).assign(link_id="link:hvdc_ac_7")
    mapping = pd.Series({"a": "A", "b": "B"})
    actual, audit = project_dc(source, np.full((1, 52), .5), links, tmp_path, mapping, mapping, source_year=2025)
    assert np.all(actual == .5) and audit[0]["maintenance_source_ids"] == ["hvdc_ac_0"]
    ambiguous = pd.concat([source, source.assign(source_id="hvdc_ac_8")], ignore_index=True)
    with pytest.raises(ValueError, match="unique source identity"):
        project_dc(ambiguous, np.ones((2, 52)), links, tmp_path, mapping, mapping, source_year=2025)


def test_two_projected_dc_paths_merge_by_remaining_mw_not_minimum_fraction(tmp_path):
    frame = pd.DataFrame({"link_id": ["physical_a", "physical_b"], "bus0": ["A", "A"], "bus1": ["B1", "B2"],
                          "p_nom": [800., 500.], "length": [100000., 200000.], "voltage": [500., 400.],
                          "n_dc_links": [1, 1], "n_converters": [2, 2], "link_model": "collapsed_hvdc_ac",
                          "collapse_case": "unique_dc_terminal_projection"})
    source = _dc_table(frame, pd.DataFrame())
    target = frame.iloc[:1].assign(link_id="hvdc_ac_0", bus1="B", p_nom=500., length=300000.,
                                   n_dc_links=2, n_converters=3, collapse_case="dc_path_plus_converters")
    target.to_csv(tmp_path / "links.csv", index=False)
    links = _dc_table(target, pd.DataFrame()).assign(link_id="link:hvdc_ac_0")
    old_map, new_map = pd.Series({"a": "A", "b": "B1", "c": "B2"}), pd.Series({"a": "A", "b": "B", "c": "B"})
    fractions = np.ones((2, 52))
    fractions[:, :4] = [[0., 1., .5, 0.], [1., 0., 0., 0.]]
    actual, audit = project_dc(source, fractions, links, tmp_path, old_map, new_map, source_year=2025)
    assert np.allclose(actual[0, :4], [1., 1., .8, 0.])
    assert audit[0]["mapping"] == "projected_links_merged_by_target_clustering"


def test_previously_internal_dc_path_requires_raw_proof_and_explicit_policy(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({"bus_id": ["a", "b", "d0", "d1", "d2", "leaf"], "dc": [False, False, True, True, True, True]}).to_csv(raw / "buses.csv", index=False)
    pd.DataFrame({"link_id": ["first", "second", "dangling"], "bus0": ["d0", "d1", "d1"], "bus1": ["d1", "d2", "leaf"],
                  "length": [100000., 200000., 400000.], "voltage": 320., "grid_source": "base", "tags": ""}).to_csv(raw / "links.csv", index=False)
    pd.DataFrame({"converter_id": ["c0", "c1"], "bus0": ["a", "b"], "bus1": ["d0", "d2"]}).to_csv(raw / "converters.csv", index=False)
    target = pd.DataFrame({"link_id": ["hvdc_ac_0"], "bus0": ["A"], "bus1": ["B"], "p_nom": [100.],
                           "length": [300000.], "voltage": [320.], "n_dc_links": [2], "n_converters": [2],
                           "link_model": ["collapsed_hvdc_ac"], "collapse_case": ["dc_path_plus_converters"]})
    target.to_csv(tmp_path / "links.csv", index=False)
    links = _dc_table(target, pd.DataFrame()).assign(link_id="link:hvdc_ac_0")
    old_map, new_map = pd.Series({"a": "X", "b": "X"}), pd.Series({"a": "A", "b": "B"})
    source = _dc_table(pd.DataFrame(), pd.DataFrame())
    kwargs = dict(source_year=2030, raw_network_dir=raw)
    with pytest.raises(ValueError, match="internal source component"):
        project_dc(source, np.ones((0, 52)), links, tmp_path, old_map, new_map, **kwargs)
    actual, audit = project_dc(source, np.ones((0, 52)), links, tmp_path, old_map, new_map, internal_policy="available", **kwargs)
    assert np.all(actual == 1.) and set(audit[0]["internal_raw_link_ids"]) == {"first", "second"}


def test_tms_cannot_silently_use_old_gms_only_snapshot_or_static_network(tmp_path):
    from planning.solve import solve_horizon
    from planning.tests.test_thermal_availability import fixture_settings
    from planning.thermal_availability import MaintenancePending, freeze_maintenance, require_maintenance_ready
    settings = fixture_settings(tmp_path)
    freeze_maintenance(settings, 2030)
    settings["network"]["maintenance"]["enabled"] = True
    with pytest.raises(MaintenancePending, match="Frozen TMS is missing"):
        require_maintenance_ready(settings, 2030)
    settings["thermal_outages"]["enabled"] = False
    with pytest.raises(ValueError, match="Enabled TMS"):
        solve_horizon(toy_inputs(), settings)


@pytest.mark.parametrize("scaling", ["native", "gw_gwh"])
def test_tms_direct_barrier_without_crossover_gets_production_certificate(scaling):
    from planning.production_checks import require_production_certificate
    from planning.solve import solve_horizon
    from planning.tests.test_deterministic_weather import configuration
    x = toy_inputs(loss_tangents=3, s_max_pu=.7)
    a = np.array([[0., 0., .5, .5, 1., 1., 1., 1.]])
    x.line_availability = x.line_susceptance_factor = a
    x.line_resistance_factor = np.divide(1., a, out=np.zeros_like(a), where=a > 0)
    x.link_availability = np.ones((0, 8))
    settings = configuration()
    settings["network"]["maintenance"]["enabled"] = True
    settings["numerics"]["unit_system"] = scaling
    result = solve_horizon(x, settings)
    certificate = require_production_certificate(result.objective, settings)
    assert certificate["crossover"] == 0 and certificate["relative_gap"] < .01
    assert certificate["primal_validated"] is True
