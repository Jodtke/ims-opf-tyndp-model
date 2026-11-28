import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from planning.common import DEFAULTS
from planning.forced_outages import (
    EmpiricalParameters,
    canonical_units,
    compose_availability,
    copy_statistics,
    monthly_outage_expectation,
    sha256,
    simulate_full_outages,
    simulate_monthly_full_outages,
    unit_rng,
)
from planning.thermal_availability import (
    MaintenancePending,
    forecast_fleet,
    freeze_maintenance,
    load_cep_availability,
    maintenance_from_hourly,
    maintenance_from_native,
    maintenance_settings,
    prepare_scenario,
    project_to_cep,
    reference_fleet,
    supplement_carried_profiles,
)


def write_statistics(path, **changes):
    path.mkdir(parents=True, exist_ok=True)
    row = dict(country="DE", period_key="ALL", N_FO=10, TOT_FO_h=500,
               FOH=500, SH=4500, ACTH=10000, POH=500, MOH=500,
               cap_total_MW=1000, wFOR=.1, n_units=10)
    row.update(changes)
    pd.DataFrame([{**row, "plant_tech": tech} for tech in ("CCGT", "OCGT")]).to_csv(
        path / "kpis_technology_ALL.csv", sep=";", index=False)
    pd.DataFrame([{**row, "plant_type": "Fossil Gas"}]).to_csv(
        path / "kpis_plant_ALL.csv", sep=";", index=False)
    # MOY counts may repeat an event crossing month boundaries. Deliberately
    # keep those counts here while splitting exposure and hours over months.
    monthly = [{**row, "period_key": f"{month:02d}",
                **{name: row[name] / 12 for name in ("FOH", "SH", "ACTH", "POH", "MOH")}}
               for month in range(1, 13)]
    pd.DataFrame([{**item, "plant_tech": tech} for item in monthly for tech in ("CCGT", "OCGT")]).to_csv(
        path / "kpis_technology_MOY.csv", sep=";", index=False)
    pd.DataFrame([{**item, "plant_type": "Fossil Gas"} for item in monthly]).to_csv(
        path / "kpis_plant_MOY.csv", sep=";", index=False)


def units():
    return canonical_units(pd.DataFrame({
        "plant_id": ["u1", "u2"], "country": ["DE", "DE"], "bus_id": ["A", "B"],
        "fuel_code": ["B04", "B04"], "tech_norm": ["CCGT", "CCGT"],
        "installed_capacity_mw": [100., 300.],
    }))


def week_map(start=1):
    return pd.DataFrame({"model_week_one_based": np.arange(1, 53),
                         "source_calendar_week_one_based": (np.arange(52) + start - 1) % 52 + 1})


def fixture_settings(tmp_path):
    settings = deepcopy(DEFAULTS)
    settings.update(project_root=str(tmp_path), data_root=str(tmp_path), output_root=str(tmp_path / "out"))
    settings["grid_dir"] = str(tmp_path / "grid")
    (tmp_path / "grid").mkdir()
    pd.DataFrame({"bus_id": ["A", "B"], "country": ["DE", "DE"], "original_country": ["DE", "DE"]}).to_csv(
        tmp_path / "grid" / "buses.csv", index=False)
    statistics = tmp_path / "stats"
    write_statistics(statistics)
    units().to_csv(tmp_path / "units.csv", index=False)
    config = settings["thermal_outages"]
    config.update(enabled=True, statistics_dir=str(statistics), reference_units_csv=str(tmp_path / "units.csv"))
    source = tmp_path / "maintenance"
    source.mkdir()
    config["maintenance"].update(run_dir=str(source), calendar_year=2025)
    units().to_csv(source / "opf_thermal_units.csv", index=False)
    week_map().to_csv(source / "opf_maintenance_year_week_mapping.csv", index=False)
    pd.DataFrame({"unit_id": ["u1"], "week_start": [1], "revision_dur": [2]}).to_csv(
        source / "maint_units_linemaint.csv", index=False)
    pd.DataFrame({"sol_count": [1], "status": [2]}).to_csv(source / "run_metrics_linemaint.csv", index=False)
    return settings


def test_statistics_copy_and_duration_units(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "copy"
    write_statistics(source)
    copied = copy_statistics(source, [destination])
    assert all(sha256(destination / name) == value for name, value in copied.items())
    parameters = EmpiricalParameters(destination, {}).for_unit("DE", "B04", "CCGT")
    assert parameters["mean_down_h"] == 50.
    assert parameters["repair_rate_per_h"] == .02
    assert parameters["failure_rate_per_h"] == pytest.approx(10 / 8500)
    assert parameters["stationary_down_probability"] == pytest.approx(500 / 9000)
    weighted = EmpiricalParameters(destination, {}, rate_basis="weighted_for").for_unit("DE", "B04", "CCGT")
    assert weighted["stationary_down_probability"] == pytest.approx(.1)
    write_statistics(source, wFOR=.2)
    with pytest.raises(ValueError, match="Different statistics"):
        copy_statistics(source, [destination])


def test_rounded_zero_for_does_not_erase_observed_rare_failures(tmp_path):
    write_statistics(tmp_path, wFOR=0.)
    params = EmpiricalParameters(tmp_path, {}, rate_basis="weighted_for").for_unit("DE", "B04", "CCGT")
    assert params["failure_rate_per_h"] > 0
    assert params["stationary_down_probability"] == pytest.approx(.1)


def test_missing_country_uses_reported_category_fallback_not_zero(tmp_path):
    write_statistics(tmp_path)
    p = EmpiricalParameters(tmp_path, {}).for_unit("HR", "B04", "CCGT")
    assert p["parameter_fallback"] == "all_countries_same_category"
    assert p["statistics_countries"] == "DE"
    with pytest.raises(ValueError, match="No empirical"):
        EmpiricalParameters(tmp_path, {}).for_unit("DE", "B05", "STEAM")


def test_zero_events_and_invalid_exposure(tmp_path):
    write_statistics(tmp_path, N_FO=0, TOT_FO_h=0, FOH=0, wFOR=0.)
    p = EmpiricalParameters(tmp_path, {}).for_unit("DE", "B04", "CCGT")
    values, events = simulate_full_outages(8760, p["failure_rate_per_h"], p["mean_down_h"], unit_rng(1, "a", "b"))
    assert not values.any() and events == []
    write_statistics(tmp_path, N_FO=0, TOT_FO_h=0, FOH=20)
    with pytest.raises(ValueError, match="Inconsistent"):
        EmpiricalParameters(tmp_path, {}).for_unit("DE", "B04", "CCGT")
    write_statistics(tmp_path, ACTH=1000)
    with pytest.raises(ValueError, match="exposure"):
        EmpiricalParameters(tmp_path, {}).for_unit("DE", "B04", "CCGT")


def test_stable_unit_random_stream_and_long_run_calibration():
    a, events = simulate_full_outages(876000, 1 / 90., 10., unit_rng(123, "unit-a", "weather-1985"))
    b, _ = simulate_full_outages(876000, 1 / 90., 10., unit_rng(123, "unit-a", "weather-1985"))
    assert np.array_equal(a, b)
    assert a.mean() == pytest.approx(.1, abs=.006)
    complete = [e["end_hour"] - e["start_hour"] for e in events if not e["left_censored"] and not e["right_censored"]]
    assert np.mean(complete) == pytest.approx(10., rel=.05)
    c, _ = simulate_full_outages(8760, 1 / 90., 10., unit_rng(124, "unit-a", "weather-1985"))
    assert not np.array_equal(a[:8760], c)


def test_outage_continues_across_month_and_horizon_boundaries():
    class Clock:
        def __init__(self):
            self.draws = iter([740.25, 150., 1000.])
        def random(self):
            return .99
        def exponential(self, scale):
            return next(self.draws)
    values, events = simulate_full_outages(800, .01, 10., Clock())
    assert values[740] == pytest.approx(.75)
    assert np.all(values[741:] == 1.)  # January end at hour 744 is not a reset.
    assert events[0]["end_hour"] == 890.25
    assert events[0]["right_censored"]


def test_monthly_kernel_preserves_constant_rate_calibration_and_random_streams():
    from planning.chronology import timestamps
    months = np.tile(timestamps(1985).month.to_numpy(int), 100)
    rates = np.full(12, 1 / 90.)
    expected = monthly_outage_expectation(months, rates, 10.)
    assert expected["initial_down_probability"] == pytest.approx(.1)
    np.testing.assert_allclose(expected["expected_down_probability_by_month"], .1)
    a, events = simulate_monthly_full_outages(months, rates, 10., unit_rng(123, "u", "1985"))
    b, _ = simulate_monthly_full_outages(months, rates, 10., unit_rng(123, "u", "1985"))
    assert np.array_equal(a, b) and a.mean() == pytest.approx(.1, abs=.006)
    durations = [event["end_hour"] - event["start_hour"] for event in events
                 if not event["left_censored"] and not event["right_censored"]]
    assert np.mean(durations) == pytest.approx(10., rel=.05)
    changed, _ = simulate_monthly_full_outages(months[:8760], rates, 10., unit_rng(124, "u", "1985"))
    assert not np.array_equal(a[:8760], changed)


def test_monthly_hazard_crosses_zero_rate_month_without_extra_draws():
    class Clock:
        def __init__(self):
            self.draws = iter([.25, 10., 1e9])
            self.scales = []
        def random(self):
            return .99
        def exponential(self, scale):
            self.scales.append(scale)
            return next(self.draws)

    months = np.r_[np.ones(744, dtype=int), np.full(56, 2)]
    rates = np.zeros(12)
    rates[1] = .01
    clock = Clock()
    values, events = simulate_monthly_full_outages(months, rates, 10., clock)
    assert clock.scales == [1., 10., 1.]
    assert events[0]["start_hour"] == pytest.approx(769.)
    assert events[0]["end_hour"] == pytest.approx(779.)
    assert not values[:769].any() and np.all(values[769:779] == 1.)
    assert not values[779:].any()


def test_monthly_outage_is_not_repaired_at_month_boundary_or_clipped_in_event_log():
    class Clock:
        def __init__(self):
            self.draws = iter([7.4025, 150.])
        def random(self):
            return .99
        def exponential(self, scale):
            return next(self.draws)

    months = np.r_[np.ones(744, dtype=int), np.full(56, 2)]
    rates = np.zeros(12)
    rates[0] = .01
    values, events = simulate_monthly_full_outages(months, rates, 10., Clock())
    assert values[740] == pytest.approx(.75)
    assert np.all(values[741:] == 1.)
    assert events[0]["start_hour"] == pytest.approx(740.25)
    assert events[0]["end_hour"] == pytest.approx(890.25)
    assert events[0]["right_censored"] and not events[0]["left_censored"]


def test_monthly_initial_state_uses_periodic_solution_not_first_month_equilibrium():
    months = np.r_[np.ones(1000, dtype=int), np.full(2000, 2)]
    rates = np.zeros(12)
    rates[:2] = [.0001, .001]
    mu = .002
    q1, q2 = rates[:2] / (rates[:2] + mu)
    a1, a2 = np.exp(-(rates[:2] + mu) * [1000, 2000])
    p0 = (a2 * q1 * (1 - a1) + q2 * (1 - a2)) / (1 - a1 * a2)
    expectation = monthly_outage_expectation(months, rates, 1 / mu)
    assert expectation["initial_down_probability"] == pytest.approx(p0)
    assert p0 > q1 + .1

    class Clock:
        def __init__(self, threshold):
            self.threshold = threshold
        def random(self):
            return self.threshold
        def exponential(self, scale):
            return 1e10

    below, events = simulate_monthly_full_outages(months, rates, 1 / mu, Clock(p0 - 1e-8))
    above, no_events = simulate_monthly_full_outages(months, rates, 1 / mu, Clock(p0 + 1e-8))
    assert np.all(below == 1.) and events[0]["left_censored"]
    assert not above.any() and no_events == []


@pytest.mark.parametrize("months,rates,mean_down", [
    ([], np.zeros(12), 10.), ([1., 2.], np.zeros(12), 10.),
    ([0, 1], np.zeros(12), 10.), ([1, 13], np.zeros(12), 10.),
    ([[1, 2]], np.zeros(12), 10.), ([1, 2], np.zeros(11), 10.),
    ([1, 2], np.r_[np.nan, np.zeros(11)], 10.),
    ([1, 2], np.r_[-.1, np.zeros(11)], 10.), ([1, 2], np.ones(12), 0.),
    ([1, 2], np.zeros(12), -1.), ([1, 2], np.zeros(12), np.nan),
])
def test_monthly_clock_rejects_invalid_chronology_or_rates(months, rates, mean_down):
    with pytest.raises(ValueError):
        simulate_monthly_full_outages(np.asarray(months), rates, mean_down, unit_rng(1, "u", "test"))


def test_maintenance_priority_including_partial_shares_and_latent_full_outage():
    planned = np.array([[1., 1., .5, 0.]])
    forced = np.array([[0., .4, .5, 1.]])
    available, additional = compose_availability(planned, forced)
    np.testing.assert_array_equal(available, [[0., 0., .25, 0.]])
    np.testing.assert_array_equal(additional, [[0., 0., .25, 1.]])
    np.testing.assert_allclose(planned + available + additional, 1.)
    with pytest.raises(ValueError):
        compose_availability(planned, forced + 1.)


def test_native_week_mapping_rotates_seasonal_plan_and_preserves_all_unit_coverage():
    schedule = pd.DataFrame({"unit_id": ["u1"], "week_start": [1], "revision_dur": [1]})
    calendar = maintenance_from_native(schedule, week_map(), units(), 2025)
    shifted = maintenance_from_native(schedule, week_map(17), units(), 2025)
    assert calendar[0, 0] == 1. and shifted[0, 0] == 0.
    assert calendar[0, 24 * 120] == 0.
    assert calendar[1].sum() == shifted[1].sum() == 0.
    assert shifted[0].sum() == 168
    with pytest.raises(ValueError, match="unknown units"):
        maintenance_from_native(schedule.assign(unit_id="missing"), week_map(), units(), 2025)
    with pytest.raises(ValueError, match="Overlapping"):
        maintenance_from_native(pd.concat([schedule, schedule]), week_map(), units(), 2025)


def test_hourly_schedule_requires_complete_grid_and_keeps_partial_maintenance():
    frame = pd.DataFrame({"plant_id": np.repeat(["u1", "u2"], 8760),
                          "timestep": np.tile(np.arange(1, 8761), 2), "planned_unavailable_pu": .5})
    np.testing.assert_array_equal(maintenance_from_hourly(frame, units()), np.full((2, 8760), .5))
    with pytest.raises(ValueError, match="Incomplete"):
        maintenance_from_hourly(frame.iloc[1:], units())


def test_fleet_projection_composes_before_aggregation_and_uses_common_gas_profile():
    fleet = reference_fleet(units(), {})
    availability = np.ones((len(fleet), 8760))
    availability[fleet.maintenance_unit_id.eq("u1").to_numpy(), 0] = 0.
    thermal = pd.DataFrame([
        dict(gen_id="fixed", model_country="DE", bus_id="unknown", planned=False,
             carrier="gas_ccgt", fuel_code="B04", technology="CCGT"),
        dict(gen_id="gas_A", model_country="DE", bus_id="A", planned=True, carrier="ccgt"),
        dict(gen_id="gas_B", model_country="DE", bus_id="B", planned=True, carrier="ccgt"),
    ])
    projected, report = project_to_cep(thermal, fleet, availability, 3, allow_country_fuel_proxy=False)
    assert projected[0, 0] == .75  # 100 MW down, 300 MW up; no extra static FOR.
    np.testing.assert_array_equal(projected[1], projected[2])
    assert projected[1, 0] == .75  # block minimum, not mean of [0.75,1,1].
    assert report.iloc[0]["mapping"] == "country_fuel_technology_reference_fleet"
    with pytest.raises(ValueError, match="No maintenance/FO reference"):
        project_to_cep(thermal.assign(model_country="ZZ"), fleet, availability, 3, allow_country_fuel_proxy=True)


def test_future_blocks_keep_own_sizes_and_report_cross_country_maintenance_donors():
    target = canonical_units(pd.DataFrame({
        "plant_id": ["future1", "future2"], "group_id": ["future-group", "future-group"],
        "country": ["PL", "PL"], "bus_id": ["new", "new"], "fuel_code": ["B04", "B04"],
        "tech_norm": ["OTHERS", "OTHERS"], "installed_capacity_mw": [500., 500.],
    }))
    fleet = forecast_fleet(units(), target, {}, 123)
    assert set(fleet.maintenance_unit_id) == {"u1", "u2"}
    assert fleet.maintenance_mapping.eq("all_countries_fuel").all()
    assert fleet.installed_capacity_mw.tolist() == [500., 500.]
    assert fleet.country.eq("PL").all()  # target statistics, not the donor country's rates
    thermal = pd.DataFrame([dict(gen_id="future-group", model_country="PL", bus_id="new",
                                planned=False, carrier="gas_others", fuel_code="B04", technology="OTHERS")])
    values = np.ones((2, 8760))
    values[0, 0] = 0.
    projected, report = project_to_cep(thermal, fleet, values, 3, allow_country_fuel_proxy=False)
    assert projected[0, 0] == .5
    assert report.iloc[0]["mapping"] == "native_target_group_unit_profiles"


def test_carried_gas_uses_same_country_technology_pool_and_keeps_full_shutdown():
    source = reference_fleet(units(), {})
    source = source.loc[source.profile_kind.eq("ocgt")].reset_index(drop=True)
    original = np.ones((len(source), 8760))
    original[:, 1] = 0.  # Full maintenance shutdown survives the 3h projection.
    fleet = source.assign(plant_id=lambda frame: "current|" + frame.plant_id,
                          profile_kind="ccgt", tech_norm="CCGT")
    current = np.full((len(fleet), 8760), .7)
    thermal = pd.DataFrame([dict(gen_id=f"{carrier}|{bus}", model_country="DE", bus_id=bus,
                                planned=True, carrier=carrier)
                            for carrier, bus in (("ccgt", "A"), ("ocgt", "A"), ("ocgt", "B"))])
    calls = []

    def load_source(year):
        calls.append(year)
        return source, original, dict(combined="source.npz", combined_sha256="fixed", maintenance_sha256="planned")

    supplemented, values, provenance = supplement_carried_profiles(
        thermal, fleet, current, {"DE|ocgt": 2030, "DE|ccgt": 2030}, 2040, load_source)
    result, report = project_to_cep(thermal, supplemented, values, 3, allow_country_fuel_proxy=False)
    np.testing.assert_allclose(result[0], .7)
    np.testing.assert_array_equal(result[1], result[2])
    assert result[1, 0] == 0. and result[1, 1] == 1.
    assert calls == [2030] and len(provenance) == 1
    assert report.iloc[1].simulation_origins == "carried_gas_profile_from_2030"
    np.testing.assert_array_equal(values[:len(fleet)], current)
    assert source.profile_kind.eq("ocgt").all()
    unchanged, values, _ = supplement_carried_profiles(thermal, fleet, current, {}, 2040, load_source)
    with pytest.raises(ValueError, match="No maintenance/FO reference"):
        project_to_cep(thermal, unchanged, values, 3, allow_country_fuel_proxy=True)
    with pytest.raises(ValueError, match="earlier horizon"):
        supplement_carried_profiles(thermal, fleet, current, {"DE|ocgt": 2040}, 2040, load_source)
    with pytest.raises(ValueError, match="lacks FR"):
        supplement_carried_profiles(thermal.assign(model_country="FR"), fleet, current,
                                    {"FR|ccgt": 2030}, 2040, load_source)


def test_carried_profile_loading_reuses_forced_draws_and_maintenance(tmp_path, monkeypatch):
    import planning.thermal_availability as module
    settings = fixture_settings(tmp_path)
    settings["thermal_outages"]["simulation_units_csv"] = str(tmp_path / "target_{year}.csv")
    for year, tech in ((2030, "OCGT"), (2040, "CCGT")):
        target = units().iloc[:1].assign(plant_id=f"future_{year}", group_id=f"gas_{year}", tech_norm=tech)
        target.to_csv(tmp_path / f"target_{year}.csv", index=False)
        freeze_maintenance(settings, year)
        prepare_scenario(settings, year, 1985)
    monkeypatch.setattr(module, "simulate_full_outages", lambda *a, **kw: pytest.fail("Existing FO paths redrawn"))
    thermal = pd.DataFrame([dict(gen_id="ocgt|A", model_country="DE", bus_id="A", planned=True, carrier="ocgt")])
    projected, diagnostics = load_cep_availability(settings, 2040, [1985], thermal,
                                                   gas_profile_sources={"DE|ocgt": 2030})
    assert projected.shape == (1, 2920)
    source_path = diagnostics["scenarios"][0]["carried_gas_profiles"][0]["combined"]
    with np.load(source_path, allow_pickle=False) as source:
        np.testing.assert_array_equal(projected[0], source["available_pu"][0].reshape(-1, 3).min(axis=1))
        shutdown = (source["planned_unavailable_pu"][0] == 1.).reshape(-1, 3).any(axis=1)
        assert shutdown.any() and (projected[0, shutdown] == 0.).all()
    assert diagnostics["gas_profile_sources"] == {"DE|ocgt": 2030}
    assert diagnostics["scenarios"][0]["carried_gas_profiles"][0]["source_year"] == 2030


def test_pending_then_frozen_maintenance_reuses_same_forced_paths(tmp_path):
    settings = fixture_settings(tmp_path)
    root, status = prepare_scenario(settings, 2030, 1985)
    assert status["status"] == "pending_maintenance"
    forced_hash = sha256(root / "forced.npz")
    with pytest.raises(MaintenancePending):
        load_cep_availability(settings, 2030, [1985], pd.DataFrame())
    freeze_maintenance(settings, 2030)
    root2, status2 = prepare_scenario(settings, 2030, 1985)
    assert root2 == root and status2["status"] == "ready"
    assert sha256(root / "forced.npz") == forced_hash
    with np.load(status2["combined"]) as archive:
        ids = list(archive["plant_id"])
        index = ids.index("u1")
        assert archive["planned_unavailable_pu"][index, 0] == 1.
        assert archive["available_pu"][index, 0] == 0.
        assert archive["additional_forced_unavailable_pu"][index, 0] == 0.
    # Subsequent writes in the upstream directory cannot change the frozen plan.
    (tmp_path / "maintenance" / "maint_units_linemaint.csv").write_text("still running!", encoding="utf-8")
    _, status3 = prepare_scenario(settings, 2030, 1985)
    assert status3["combined_sha256"] == status2["combined_sha256"]
    (root / "forced_events.csv").write_text("corruption", encoding="utf-8")
    with pytest.raises(ValueError, match="Changed outage artifact"):
        prepare_scenario(settings, 2030, 1985)


def test_weather_scenarios_share_one_directory_but_keep_distinct_identities(tmp_path):
    settings = fixture_settings(tmp_path)
    first, _ = prepare_scenario(settings, 2030, 1985)
    second, _ = prepare_scenario(settings, 2030, 1996)
    assert first.parent == second.parent == tmp_path / "out/inputs/2030/availability"
    assert first != second
    for root, weather_year in ((first, 1985), (second, 1996)):
        manifest = json.loads((root / "forced_manifest.json").read_text())
        assert manifest["weather_year"] == weather_year
        assert prepare_scenario(settings, 2030, weather_year, allow_new_draws=False)[0] == root


def test_compact_profiles_are_flat_and_preserve_weather_and_maintenance_identity(tmp_path):
    settings = fixture_settings(tmp_path)
    settings["storage_layout"] = "compact"
    marker = freeze_maintenance(settings, 2030)
    root = marker.parent
    assert (root / "planned.npz").is_file()
    for weather in (1985, 1996):
        actual, status = prepare_scenario(settings, 2030, weather)
        assert actual == root
        assert status["combined"] == str(root / f"combined_{weather}.npz")
        with np.load(status["combined"]) as data:
            assert not data["available_pu"][data["planned_unavailable_pu"] == 1].any()
        before = sha256(root / f"forced_{weather}.npz")
        assert prepare_scenario(settings, 2030, weather, allow_new_draws=False)[1] == status
        assert sha256(root / f"forced_{weather}.npz") == before
    assert not any(path.is_dir() for path in root.iterdir())
    settings["thermal_outages"]["seed"] += 1
    with pytest.raises(ValueError, match="identity differs"):
        prepare_scenario(settings, 2030, 1996)
    assert sha256(root / "forced_1996.npz") == before


def test_compact_projection_reuses_identical_files_and_rejects_corruption(tmp_path):
    settings = fixture_settings(tmp_path)
    settings["storage_layout"] = "compact"
    root = freeze_maintenance(settings, 2030).parent
    thermal = pd.DataFrame([dict(gen_id="unit-a", bus_id="A", model_country="DE", planned=False,
                                 carrier="ccgt", fuel_code="B04", technology="CCGT")])
    first, _ = load_cep_availability(settings, 2030, [1996], thermal)
    before = {p.name: sha256(p) for p in root.iterdir()}
    second, _ = load_cep_availability(settings, 2030, [1996], thermal)
    np.testing.assert_array_equal(first, second)
    assert before == {p.name: sha256(p) for p in root.iterdir()}
    (root / "cep_mapping_1996.csv").write_text("corrupt")
    with pytest.raises(ValueError, match="projection differs"):
        load_cep_availability(settings, 2030, [1996], thermal)


def test_flat_availability_takes_precedence_over_old_empty_directories(tmp_path):
    from planning.thermal_availability import _digest

    settings = fixture_settings(tmp_path)
    settings["storage_layout"] = "compact"
    marker = freeze_maintenance(settings, 2030)
    root, status = prepare_scenario(settings, 2030, 1996)
    before = {p.name: sha256(p) for p in root.iterdir()}
    maintenance = json.loads(marker.read_text())
    maintenance_identity = {k: v for k, v in maintenance.items()
                            if k not in {"status", "planned_sha256", "snapshot"}}
    old_maintenance = root / f"maintenance_{_digest(maintenance_identity)}"
    manifest = json.loads((root / "forced_manifest_1996.json").read_text())
    old_scenario = root / _digest({k: v for k, v in manifest.items() if k != "artifact_sha256"})
    old_maintenance.mkdir()
    old_scenario.mkdir()

    assert freeze_maintenance(settings, 2030) == marker
    assert prepare_scenario(settings, 2030, 1996, allow_new_draws=False) == (root, status)
    assert before == {p.name: sha256(p) for p in root.iterdir() if p.is_file()}
    assert not list(old_maintenance.iterdir()) and not list(old_scenario.iterdir())


def test_compact_combination_rejects_changed_maintenance_and_modified_files(tmp_path):
    settings = fixture_settings(tmp_path)
    settings["storage_layout"] = "compact"
    freeze_maintenance(settings, 2030)
    root, status = prepare_scenario(settings, 2030, 1996)
    combined = root / "combined_1996.json"
    record = json.loads(combined.read_text())
    combined.write_text(json.dumps({**record, "planned_sha256": "wrong"}))
    with pytest.raises(ValueError, match="different maintenance"):
        prepare_scenario(settings, 2030, 1996)
    combined.write_text(json.dumps(record))
    (root / "forced_events_1996.csv").write_text("corrupt")
    with pytest.raises(ValueError, match="Changed outage artifact"):
        prepare_scenario(settings, 2030, 1996)


def test_legacy_weather_directory_is_reused_without_new_draws(tmp_path):
    settings = fixture_settings(tmp_path)
    root, _ = prepare_scenario(settings, 2030, 1985)
    before = sha256(root / "forced.npz")
    legacy = root.parent / "weather_1985" / root.name
    assert root.resolve().is_relative_to(tmp_path.resolve())
    assert legacy.resolve().is_relative_to(tmp_path.resolve())
    legacy.parent.mkdir()
    root.rename(legacy)
    reused, _ = prepare_scenario(settings, 2030, 1985, allow_new_draws=False)
    assert reused == legacy and sha256(reused / "forced.npz") == before
    assert not root.exists()


def test_monthly_parameters_use_exposure_and_annual_duration_not_recounted_events(tmp_path):
    write_statistics(tmp_path)
    path = tmp_path / "kpis_technology_MOY.csv"
    monthly = pd.read_csv(path, sep=";")
    # Different month-boundary counts cannot be interpreted as failure arrivals.
    monthly["N_FO"] = 9999
    monthly["TOT_FO_h"] = 9999
    monthly.loc[monthly.period_key.eq(1), "FOH"] = 0.
    monthly.loc[monthly.period_key.eq(2), "FOH"] = 100.
    monthly["wFOR"] = np.nan  # Not needed for calendar-exposure calibration.
    monthly.to_csv(path, sep=";", index=False)
    empirical = EmpiricalParameters(tmp_path, {}, seasonality="month_of_year")
    january = empirical.for_unit("DE", "B04", "CCGT", month=1)
    february = empirical.for_unit("DE", "B04", "CCGT", month=2)
    assert january["failure_rate_per_h"] == 0.
    assert january["mean_down_h"] == february["mean_down_h"] == 50.
    exposure = (10000 - 500 - 500) / 12 - 100
    assert february["failure_rate_per_h"] == pytest.approx(100 / exposure / 50)
    assert february["repair_rate_per_h"] == .02


def test_missing_month_and_unobserved_exposure_are_audited_annual_fallbacks(tmp_path):
    write_statistics(tmp_path)
    path = tmp_path / "kpis_technology_MOY.csv"
    monthly = pd.read_csv(path, sep=";")
    monthly = monthly.loc[monthly.period_key.ne(1)].copy()
    monthly.loc[monthly.period_key.eq(2), ["FOH", "POH", "MOH", "ACTH"]] = 0.
    monthly.to_csv(path, sep=";", index=False)
    empirical = EmpiricalParameters(tmp_path, {}, seasonality="month_of_year")
    annual = empirical.for_unit("DE", "B04", "CCGT")
    for month, reason in ((1, "missing_month_observations"), (2, "no_nonmaintenance")):
        result = empirical.for_unit("DE", "B04", "CCGT", month=month)
        assert result["failure_rate_per_h"] == annual["failure_rate_per_h"]
        assert result["monthly_parameter_source"] == "ALL_fallback"
        assert reason in result["monthly_fallback_reason"]


def test_monthly_global_fallback_uses_observed_subset_of_annual_country_pool(tmp_path):
    write_statistics(tmp_path)
    annual_path = tmp_path / "kpis_technology_ALL.csv"
    annual = pd.read_csv(annual_path, sep=";")
    pd.concat([annual, annual.assign(country="FR")], ignore_index=True).to_csv(
        annual_path, sep=";", index=False)
    monthly_path = tmp_path / "kpis_technology_MOY.csv"
    monthly = pd.read_csv(monthly_path, sep=";")
    french = monthly.assign(country="FR")
    french.loc[french.period_key.eq(4), "FOH"] = 100.
    # DE lacks April, while FR has usable MOY exposure. The annual duration
    # remains pooled over both countries; the monthly hazard uses FR only.
    pd.concat([monthly.loc[monthly.period_key.ne(4)], french], ignore_index=True).to_csv(
        monthly_path, sep=";", index=False)
    params = EmpiricalParameters(tmp_path, {}, seasonality="month_of_year").for_unit(
        "HR", "B04", "CCGT", month=4)
    assert set(params["statistics_countries"].split(",")) == {"DE", "FR"}
    assert params["monthly_statistics_countries"] == "FR"
    assert params["monthly_missing_countries"] == "DE"
    assert params["monthly_parameter_source"] == "MOY_occupation_hours"
    assert params["mean_down_h"] == 50.
    assert params["failure_rate_per_h"] == pytest.approx(100 / 650 / 50)


def test_monthly_scenario_uses_seasonal_dates_and_preserves_maintenance_priority(tmp_path, monkeypatch):
    import planning.thermal_availability as module
    from planning.chronology import timestamps

    settings = fixture_settings(tmp_path)
    settings["time"]["calendar"] = "w17_w16"
    settings["thermal_outages"]["seasonality"] = "month_of_year"
    settings["thermal_outages"]["maintenance"]["calendar"] = "w17_w16"
    week_map(17).to_csv(tmp_path / "maintenance" / "opf_maintenance_year_week_mapping.csv", index=False)
    path = tmp_path / "stats" / "kpis_technology_MOY.csv"
    monthly = pd.read_csv(path, sep=";")
    monthly.loc[monthly.period_key.eq(4), ["FOH", "ACTH", "POH", "MOH"]] = [5000., 5500., 0., 0.]
    monthly.to_csv(path, sep=";", index=False)
    observed_months = []
    original = module.simulate_monthly_full_outages

    def capture(months, rates, mean_down, rng):
        observed_months.append(months.copy())
        return original(months, rates, mean_down, rng)

    monkeypatch.setattr(module, "simulate_monthly_full_outages", capture)
    root, pending = prepare_scenario(settings, 2030, 1984)
    assert pending["status"] == "pending_maintenance"
    expected_months = timestamps(1984, "w17_w16").month.to_numpy(int)
    assert len(expected_months) == 8760 and expected_months[0] == expected_months[-1] == 4
    assert len(observed_months) == 6  # Two reference units and both gas prototypes.
    for months in observed_months:
        np.testing.assert_array_equal(months, expected_months)
    params = pd.read_csv(root / "parameters.csv")
    assert len(params) == 72 and not params.duplicated(["plant_id", "month"]).any()
    assert params.groupby("plant_id").month.nunique().eq(12).all()
    assert params.mean_down_h.eq(50.).all()
    assert params.expected_monthly_down_probability.between(0, 1).all()
    assert params.periodic_initial_down_probability.between(0, 1).all()
    assert params.expected_annual_down_probability.between(0, 1).all()
    manifest = json.loads((root / "forced_manifest.json").read_text())
    assert manifest["seasonality"] == "month_of_year"
    assert manifest["monthly_observation_pool_policy"] == "available_monthly_observations_within_annual_pool_v1"
    assert len(manifest["statistics_sha256"]) == 4
    assert manifest["chronology"]["source_weather_years"] == [1984, 1985]
    assert "monthly" in manifest["event_model"] and "periodic" in manifest["event_model"]
    forced_hash = sha256(root / "forced.npz")
    freeze_maintenance(settings, 2030)
    ready_root, ready = prepare_scenario(settings, 2030, 1984)
    assert ready_root == root and ready["status"] == "ready"
    assert sha256(root / "forced.npz") == forced_hash
    assert len(observed_months) == 6  # Freezing maintenance never redraws events.
    with np.load(root / "forced.npz") as forced, np.load(ready["combined"]) as combined:
        full_maintenance = combined["planned_unavailable_pu"] == 1.
        assert np.any(forced["forced_unavailable_pu"][full_maintenance] > 0)
        assert not combined["available_pu"][full_maintenance].any()
        assert not combined["additional_forced_unavailable_pu"][full_maintenance].any()
        np.testing.assert_allclose(combined["available_pu"] + combined["planned_unavailable_pu"]
                                   + combined["additional_forced_unavailable_pu"], 1., atol=1e-7)


def test_monthly_cache_depends_on_moy_content_but_annual_identity_does_not(tmp_path):
    settings = fixture_settings(tmp_path)
    annual_root, _ = prepare_scenario(settings, 2030, 1985)
    annual_hash = sha256(annual_root / "forced.npz")
    annual_manifest = json.loads((annual_root / "forced_manifest.json").read_text())
    assert len(annual_manifest["statistics_sha256"]) == 2
    assert "seasonality" not in annual_manifest
    settings["thermal_outages"]["seasonality"] = "month_of_year"
    monthly_root, _ = prepare_scenario(settings, 2030, 1985)
    assert monthly_root != annual_root
    path = tmp_path / "stats" / "kpis_plant_MOY.csv"
    path.write_text(path.read_text() + "\n", encoding="utf-8")
    changed_root, _ = prepare_scenario(settings, 2030, 1985)
    assert changed_root not in (annual_root, monthly_root)
    settings["thermal_outages"].pop("seasonality")  # Pre-feature configurations.
    reused, _ = prepare_scenario(settings, 2030, 1985)
    assert reused == annual_root and sha256(reused / "forced.npz") == annual_hash
    for name in ("kpis_plant_MOY.csv", "kpis_technology_MOY.csv"):
        (tmp_path / "stats" / name).unlink()
    assert prepare_scenario(settings, 2030, 1985)[0] == annual_root


def test_raw_monthly_paths_can_be_prepared_before_year_specific_maintenance_exists(tmp_path):
    settings = fixture_settings(tmp_path)
    settings["thermal_outages"].update(seasonality="month_of_year", maintenance_sources={
        2030: dict(reference_units_csv=str(tmp_path / "units.csv"), run_dir=None, calendar_year=2025)})
    root, status = prepare_scenario(settings, 2030, 1985)
    assert (root / "forced.npz").is_file() and status["status"] == "pending_maintenance"
    # A marker from an older plan must not turn raw preparation into readiness.
    marker = root.parent.parent / "maintenance_ready.json"
    marker.write_text('{"status": "complete", "obsolete": true}', encoding="utf-8")
    assert prepare_scenario(settings, 2030, 1985)[1]["status"] == "pending_maintenance"
    with pytest.raises(MaintenancePending, match="finished run"):
        freeze_maintenance(settings, 2030)
    with pytest.raises(MaintenancePending, match="finished maintenance"):
        load_cep_availability(settings, 2030, [1985], pd.DataFrame())


def test_thermal_profile_limits_online_capacity_and_overrides_old_derating():
    from planning.model import CEPModel
    from planning.tests.test_planning_model import toy_inputs
    profile = np.array([[0., 1., .5, 1., 1., 1., 1., 1.]])
    inputs = toy_inputs(thermal_availability=profile)
    inputs.thermal.loc[:, "planned"] = False
    inputs.thermal.loc[:, "capacity_mw"] = 100.
    inputs.thermal.loc[:, "availability"] = .1  # must NOT multiply profile again.
    model = CEPModel(inputs, {"OutputFlag": 0, "Threads": 1, "Method": 2, "Crossover": 0}).build()
    try:
        model.model.update()
        np.testing.assert_allclose(np.asarray(model.vars["b_th"].UB).reshape(1, -1), profile * 100.)
        assert model.optimize() == 2
        assert model.series("b_th")[0, 0] == pytest.approx(0., abs=1e-6)
        assert model.series("p_th")[0, 0] == pytest.approx(0., abs=1e-6)
    finally:
        model.model.dispose()


def test_annual_slicing_and_dynamic_profile_validation():
    from planning.benders import annual_inputs
    from planning.tests.test_planning_model import toy_inputs
    inputs = toy_inputs()
    inputs.weather_years = [1985, 1986]
    inputs.year_weights = np.array([.5, .5])
    inputs.thermal_availability = np.concatenate([np.zeros((1, 8)), np.ones((1, 8))], axis=1)
    np.testing.assert_array_equal(annual_inputs(inputs, 0).thermal_availability, np.zeros((1, 8)))
    np.testing.assert_array_equal(annual_inputs(inputs, 1).thermal_availability, np.ones((1, 8)))
    bad = toy_inputs(thermal_availability=np.full((1, 8), 1.01))
    with pytest.raises(ValueError, match="thermal_availability"):
        bad.validate()


@pytest.mark.parametrize("scaling", ["native", "gw_gwh"])
def test_chronological_profile_enters_benders_bounds_capacity_coupling_and_fingerprint(scaling):
    from planning.benders import AnnualTemplate
    from planning.benders_checkpoint import fingerprint_templates
    from planning.tests.test_planning_model import toy_inputs
    profile = np.array([[0., 1., .5, 1., 1., 1., 1., 1.]])
    inputs = toy_inputs(thermal_availability=profile)
    inputs.thermal.loc[:, "availability"] = .1
    template = AnnualTemplate.compile(inputs, scaling=scaling)
    capacity = template.slices["P_gas"].start
    online_rows = template.row_slices["thermal_online_capacity"]
    np.testing.assert_allclose(template.matrix[online_rows, capacity].toarray().ravel(), -profile.ravel())
    # Certificate boxes include a deliberately outward-rounded numerical margin.
    assert template.box_upper[template.slices["b_th"]][0] == pytest.approx(0., abs=1e-11)
    assert template.box_upper[template.slices["p_th"]][0] == pytest.approx(0., abs=1e-11)
    before = fingerprint_templates([template], {})
    inputs.thermal_availability[0, 0] = .01
    assert fingerprint_templates([template], {}) != before


def test_explicit_outage_mode_cannot_solve_with_static_for_fallback():
    from planning.solve import solve_horizon
    from planning.tests.test_planning_model import toy_inputs
    settings = deepcopy(DEFAULTS)
    settings["thermal_outages"]["enabled"] = True
    with pytest.raises(ValueError, match="preprocessed chronological"):
        solve_horizon(toy_inputs(), settings)


def test_changed_combined_file_cannot_be_silently_reaccepted(tmp_path):
    settings = fixture_settings(tmp_path)
    freeze_maintenance(settings, 2030)
    _, status = prepare_scenario(settings, 2030, 1985)
    from pathlib import Path
    Path(status["combined"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed combined"):
        prepare_scenario(settings, 2030, 1985)


def test_year_specific_sources_require_explicit_fleet_and_do_not_mutate_defaults(tmp_path):
    settings = fixture_settings(tmp_path)
    original = deepcopy(settings)
    settings["thermal_outages"]["maintenance_sources"] = {
        2040: dict(reference_units_csv="new_units.csv", run_dir="maintenance2030", calendar_year=2030)}
    resolved = maintenance_settings(settings, 2040)
    assert resolved["thermal_outages"]["reference_units_csv"] == "new_units.csv"
    assert resolved["thermal_outages"]["maintenance"]["run_dir"] == "maintenance2030"
    assert resolved["thermal_outages"]["maintenance"]["calendar_year"] == 2030
    assert resolved["thermal_outages"]["maintenance"]["schedule_csv"] == "maint_units_linemaint.csv"
    assert settings["thermal_outages"]["maintenance"] == original["thermal_outages"]["maintenance"]
    with pytest.raises(ValueError, match="source.*2030"):
        maintenance_settings(settings, 2030)
    settings["thermal_outages"]["maintenance_sources"][2040].pop("reference_units_csv")
    with pytest.raises(ValueError, match="needs"):
        maintenance_settings(settings, 2040)


def test_new_maintenance_reference_covers_carried_gas_and_uses_new_calendar(tmp_path, monkeypatch):
    import shutil

    import planning.thermal_availability as module

    settings = fixture_settings(tmp_path)
    source = tmp_path / "maintenance2030"
    shutil.copytree(tmp_path / "maintenance", source)
    reference = units()
    reference.loc[reference.plant_id.eq("u2"), "tech_norm"] = "OCGT"
    reference.to_csv(tmp_path / "reference2030.csv", index=False)
    reference.to_csv(source / "opf_thermal_units.csv", index=False)
    pd.DataFrame({"unit_id": ["u2"], "week_start": [10], "revision_dur": [2]}).to_csv(
        source / "maint_units_linemaint.csv", index=False)
    reference.iloc[:1].assign(plant_id="target2040", group_id="gas2040").to_csv(
        tmp_path / "target2040.csv", index=False)
    config = settings["thermal_outages"]
    config["simulation_units_csv"] = str(tmp_path / "target2040.csv")
    config["maintenance_sources"] = {2040: dict(
        reference_units_csv=str(tmp_path / "reference2030.csv"), run_dir=str(source), calendar_year=2030)}
    settings["horizons"] = [2040]
    freeze_maintenance(settings, 2040)
    root, status = prepare_scenario(settings, 2040, 1985)
    fleet = pd.read_csv(root / "units.csv")
    assert fleet.loc[fleet.profile_kind.eq("ocgt"), "plant_id"].tolist() == ["u2"]
    assert status["maintenance_source_year"] == 2030
    assert "current_maintenance_reference_fleet" in set(fleet.simulation_origin.dropna())
    monkeypatch.setattr(module, "simulate_full_outages", lambda *a, **kw: pytest.fail("Existing FO paths redrawn"))
    thermal = pd.DataFrame([dict(gen_id="ocgt|A", model_country="DE", bus_id="A", planned=True, carrier="ocgt")])
    result, report = load_cep_availability(settings, 2040, [1985], thermal, gas_profile_sources={"DE|ocgt": 2030})
    assert report["scenarios"][0]["carried_gas_profiles"] == []
    with np.load(status["combined"], allow_pickle=False) as data:
        index = list(data["plant_id"]).index("u2")
        planned = data["planned_unavailable_pu"][index]
        assert planned[0] == 0. and planned.sum() == 336
        np.testing.assert_array_equal(result[0], data["available_pu"][index].reshape(-1, 3).min(axis=1))


def test_changed_maintenance_cannot_reuse_earlier_combined_gas_profile(tmp_path):
    import shutil

    settings = fixture_settings(tmp_path)
    config = settings["thermal_outages"]
    config["simulation_units_csv"] = str(tmp_path / "target_{year}.csv")
    replacement = tmp_path / "maintenance2030"
    shutil.copytree(tmp_path / "maintenance", replacement)
    pd.DataFrame({"unit_id": ["u1"], "week_start": [10], "revision_dur": [2]}).to_csv(
        replacement / "maint_units_linemaint.csv", index=False)
    config["maintenance_sources"] = {
        2030: dict(reference_units_csv=str(tmp_path / "units.csv"),
                   run_dir=str(tmp_path / "maintenance"), calendar_year=2025),
        2040: dict(reference_units_csv=str(tmp_path / "units.csv"),
                   run_dir=str(replacement), calendar_year=2030),
    }
    for year, tech in ((2030, "OCGT"), (2040, "CCGT")):
        units().iloc[:1].assign(plant_id=f"future{year}", group_id=f"gas{year}", tech_norm=tech).to_csv(
            tmp_path / f"target_{year}.csv", index=False)
        freeze_maintenance(settings, year)
        prepare_scenario(settings, year, 1985)
    thermal = pd.DataFrame([dict(gen_id="ocgt|A", model_country="DE", bus_id="A", planned=True, carrier="ocgt")])
    with pytest.raises(ValueError, match="different maintenance plan"):
        load_cep_availability(settings, 2040, [1985], thermal, gas_profile_sources={"DE|ocgt": 2030})


@pytest.mark.parametrize("block_hours", [3, 24])
def test_projection_roundoff_is_bounded_without_erasing_full_shutdowns(block_hours):
    # The 2040 AT-CCGT reference pool produced 1 + one ulp at full availability.
    weights = [135.0000053101477] * 3 + [134.38218863266584] * 10
    weights += [0.073276636559097] + [135.50017173345475] * 8
    fleet = pd.DataFrame({"plant_id": [f"u{i}" for i in range(len(weights))],
                          "model_country": "AT", "profile_kind": "ccgt",
                          "installed_capacity_mw": weights})
    thermal = pd.DataFrame([dict(gen_id="gas", model_country="AT", planned=True, carrier="ccgt")])
    available = np.ones((len(fleet), 8760))
    available[:, 1] = 0.  # A single hourly shutdown closes the entire model block.
    available[:, block_hours:2 * block_hours] = .5
    projected, _ = project_to_cep(thermal, fleet, available, block_hours, allow_country_fuel_proxy=False)
    assert projected[0, 0] == 0.
    assert projected[0, 1] == pytest.approx(.5)
    np.testing.assert_array_equal(projected[0, 2:], 1.)
    for invalid in (-.01, 1.01, np.nan):
        broken = available.copy()
        broken[0, 8] = invalid
        with pytest.raises(ValueError, match="Reference availability|Incomplete reference"):
            project_to_cep(thermal, fleet, broken, block_hours, allow_country_fuel_proxy=False)


@pytest.mark.parametrize("invalid", [0., -1., np.nan, np.inf])
def test_projection_rejects_invalid_capacity_weights(invalid):
    fleet = pd.DataFrame({"plant_id": ["u"], "model_country": ["AT"],
                          "profile_kind": ["ccgt"], "installed_capacity_mw": [invalid]})
    thermal = pd.DataFrame([dict(gen_id="gas", model_country="AT", planned=True, carrier="ccgt")])
    with pytest.raises(ValueError, match="capacity weights must be positive and finite"):
        project_to_cep(thermal, fleet, np.ones((1, 8760)), 3, allow_country_fuel_proxy=False)
