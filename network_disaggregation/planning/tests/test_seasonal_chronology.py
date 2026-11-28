from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

from planning.chronology import timestamps, splice, source_years, planning_weeks, period_metadata, period_labels
from planning.otero_weather import analyse, select
from planning.tests.test_thermal_availability import fixture_settings, units, week_map
from planning.thermal_availability import freeze_maintenance, prepare_scenario, maintenance_from_native


def test_season_joins_actual_adjacent_source_years_and_keeps_the_whole_winter():
    dates = timestamps(1985, "april_march")
    assert len(dates) == 8760
    assert dates[0] == pd.Timestamp("1984-04-01")
    assert dates[-1] == pd.Timestamp("1985-03-31 23:00")
    winter = dates[(dates >= "1984-12-27") & (dates < "1985-01-21")]
    assert len(winter) == 25 * 24
    assert source_years([1985], "april_march") == [1984, 1985]
    years = {year: timestamps(year).asi8 for year in (1984, 1985)}
    np.testing.assert_array_equal(splice(years, 1985, "april_march"), dates.asi8)
    reduced = {year: value.reshape(-1, 3)[:, 0] for year, value in years.items()}
    np.testing.assert_array_equal(splice(reduced, 1985, "april_march", 3), dates[::3].asi8)


def test_no_leap_and_weekly_anchors_do_not_reset_on_january_first():
    dates = timestamps(1984, "april_march")
    assert len(dates) == 8760 and not ((dates.month == 2) & (dates.day == 29)).any()
    weeks = planning_weeks(3, 2030, "april_march")
    assert len(weeks) == 2920 and weeks[0] == 1
    assert np.all(np.isin(np.diff(weeks), [0, 1]))
    assert weeks[2200] > weeks[2000]


def test_otero_ranks_only_complete_seasons_and_assigns_whole_cross_year_event():
    dates = timestamps(1984)[::24].append(timestamps(1985)[::24]).append(timestamps(1986)[::24])
    daily = pd.Series(0., index=dates)
    daily.loc["1984-12-27":"1985-01-20"] = 10.
    result = analyse(daily, .9, calendar="april_march")
    assert result.metrics.index.tolist() == [1985, 1986]
    assert result.events.duration_days.tolist() == [25]
    assert result.metrics.loc[1985, "event_days"] == 25
    assert result.metrics.loc[1985, "total_severity"] == pytest.approx(result.events.severity.sum())
    assert select(result, {}, 2030).weather_year.iloc[0] == 1985
    missing = daily.drop(daily.index[daily.index.year == 1985])
    with pytest.raises(ValueError, match="No complete"):
        analyse(missing, .9, calendar="april_march")


def test_seasonal_maintenance_uses_april_2025_to_march_2026_weekdays():
    schedule = pd.DataFrame({"unit_id": ["u1"], "week_start": [37], "revision_dur": [1]})
    # Model week 37 in w17-w16 is ISO week 1. Dec 29, 2025 is its first day.
    profile = maintenance_from_native(schedule, week_map(17), units(), 2025, "april_march")
    dates = timestamps(2026, "april_march")
    assert profile[0, dates.get_loc(pd.Timestamp("2025-12-29"))] == 1
    assert profile[0, dates.get_loc("2026-01-04 23:00")] == 1
    assert profile[0, dates.get_loc(pd.Timestamp("2026-01-05"))] == 0
    assert profile[0].sum() == 168


@pytest.mark.parametrize("mode", ["april_march", "w17_w16"])
def test_seasonal_cache_preserves_old_results_and_maintenance_priority(tmp_path, mode):
    settings = fixture_settings(tmp_path)
    freeze_maintenance(settings, 2030)
    old, _ = prepare_scenario(settings, 2030, 1985)
    original = (old / "forced.npz").read_bytes()
    settings["time"]["calendar"] = mode
    with pytest.raises(ValueError, match="calendars must match"):
        prepare_scenario(settings, 2030, 1985)
    settings["thermal_outages"]["maintenance"]["calendar"] = mode
    week_map(17).to_csv(tmp_path / "maintenance/opf_maintenance_year_week_mapping.csv", index=False)
    freeze_maintenance(settings, 2030)
    new, status = prepare_scenario(settings, 2030, 1985)
    assert new != old and status["status"] == "ready"
    assert (old / "forced.npz").read_bytes() == original
    manifest = json.loads((new / "forced_manifest.json").read_text())
    assert manifest["chronology"] == period_metadata(1985, mode)
    with np.load(status["combined"]) as data:
        maintained = data["planned_unavailable_pu"] == 1
        assert maintained.any()
        assert np.all(data["available_pu"][maintained] == 0)
        assert np.all(data["additional_forced_unavailable_pu"][maintained] == 0)


def test_persisted_weather_selection_rejects_calendar_switch(tmp_path):
    from planning.common import DEFAULTS
    from planning.weather_years import write_otero_analysis, read_selection
    settings = deepcopy(DEFAULTS)
    settings.update(project_root=str(tmp_path), data_root=str(tmp_path), output_root=str(tmp_path))
    settings["weather_years"].update(method="otero22", years=[1984, 1985])
    dates = timestamps(1984)[::24].append(timestamps(1985)[::24])
    daily = pd.Series(np.arange(len(dates)) % 9, index=dates)
    write_otero_analysis(settings, 2030, daily, ["DE"])
    settings["time"]["calendar"] = "april_march"
    with pytest.raises(ValueError, match="Stale"):
        read_selection(settings, 2030)
    write_otero_analysis(settings, 2030, daily, ["DE"])
    assert read_selection(settings, 2030).weather_year.tolist() == [1985]
    settings["time"]["calendar"] = "w17_w16"
    with pytest.raises(ValueError, match="Stale"):
        read_selection(settings, 2030)
    write_otero_analysis(settings, 2030, daily, ["DE"])
    assert read_selection(settings, 2030).weather_year.tolist() == [1984]


@pytest.mark.parametrize("year", [1983, 1984, 2015])
def test_w17_matches_frs_source_hours_and_starting_year_label(year):
    # Contract in FRS tests/test_weather_year_ed.py:
    # Y[2689..8760] + Y+1[1..2688], with 1-based source timesteps.
    dates = timestamps(year, "w17_w16")
    assert len(dates) == 8760
    assert dates[0] == pd.Timestamp(year=year, month=4, day=23)
    assert dates[6071] == pd.Timestamp(year=year, month=12, day=31, hour=23)
    assert dates[6072] == pd.Timestamp(year=year + 1, month=1, day=1)
    assert dates[-1] == pd.Timestamp(year=year + 1, month=4, day=22, hour=23)
    assert not ((dates.month == 2) & (dates.day == 29)).any()
    assert set(period_labels(dates, "w17_w16")) == {year}
    assert source_years([year], "w17_w16") == [year, year + 1]
    sources = {y: np.stack([timestamps(y).asi8, np.arange(1, 8761)]) for y in (year, year + 1)}
    joined = splice(sources, year, "w17_w16")
    np.testing.assert_array_equal(joined[0], dates.asi8)
    assert joined[1, [0, 6071, 6072, -1]].tolist() == [2689, 8760, 1, 2688]
    reduced = {y: values[:, ::3] for y, values in sources.items()}
    np.testing.assert_array_equal(splice(reduced, year, "w17_w16", 3), joined[:, ::3])
    metadata = period_metadata(year, "w17_w16")
    assert metadata["label_convention"] == "starting_year"
    assert metadata["source_timestep_ranges"] == [[year, 2689, 8760], [year + 1, 1, 2688]]


def test_w17_otero_keeps_winter_and_splits_only_at_season_boundary():
    dates = timestamps(1983)[::24].append(timestamps(1984)[::24]).append(timestamps(1985)[::24])
    daily = pd.Series(0., index=dates)
    daily.loc["1984-12-27":"1985-01-20"] = 10.
    daily.loc["1984-04-22":"1984-04-24"] = 10.
    result = analyse(daily, .9, calendar="w17_w16")
    assert result.metrics.index.tolist() == [1983, 1984]
    assert result.events.duration_days.tolist() == [3, 25]
    assert result.metrics.event_days.tolist() == [1, 27]
    assert result.metrics.total_severity.sum() == pytest.approx(result.events.severity.sum())
    assert result.metrics.loc[1983, "total_severity"] == pytest.approx(result.events.iloc[0].severity / 3)
    assert select(result, {}, 2030).weather_year.iloc[0] == 1984
    assert result.threshold_mw == analyse(daily).threshold_mw
    missing = daily.drop(daily.index[daily.index.year == 1984])
    with pytest.raises(ValueError, match="No complete"):
        analyse(missing, .9, calendar="w17_w16")


def test_w17_maintenance_matches_frs_fixed_weeks_including_last_24_hours():
    schedule = pd.DataFrame({"unit_id": ["u1", "u2"], "week_start": [1, 52], "revision_dur": [1, 1]})
    mapping = week_map(17)
    mapping["scenario_weather_year"] = 2025
    mapping["source_calendar_year"] = 2025 + (mapping.model_week_one_based > 36)
    profile = maintenance_from_native(schedule, mapping, units(), 2025, "w17_w16")
    np.testing.assert_array_equal(profile[0], np.arange(8760) < 168)
    np.testing.assert_array_equal(profile[1], np.arange(8760) >= 51 * 168)
    assert profile.sum(axis=1).tolist() == [168, 192]
    weeks = planning_weeks(3, 2030, "w17_w16")
    assert np.bincount(weeks)[1:].tolist() == [56] * 51 + [64]
    np.testing.assert_array_equal(weeks, planning_weeks(3, 2040, "w17_w16"))
    with pytest.raises(ValueError, match="source week 17"):
        maintenance_from_native(schedule, week_map(1), units(), 2025, "w17_w16")
    mapping.loc[36, "source_calendar_year"] = 2025
    with pytest.raises(ValueError, match="source-year mapping"):
        maintenance_from_native(schedule, mapping, units(), 2025, "w17_w16")


def test_production_configuration_uses_same_w17_calendar_for_weather_and_maintenance():
    from pathlib import Path
    from planning.common import load_settings
    settings = load_settings(Path(__file__).parents[1] / "configs/cep_maintenance_paper_k128.yaml")
    assert settings["time"]["calendar"] == "w17_w16"
    assert settings["thermal_outages"]["maintenance"]["calendar"] == "w17_w16"


def test_retained_2025_gas_profiles_fill_only_missing_country_technology():
    from planning.thermal_availability import forecast_fleet, supplement_retained_gas
    reference = units()
    target = reference.iloc[[0]].assign(group_id="target", plant_id="future-unit")
    fleet = forecast_fleet(reference, target, {}, 123)
    retained = reference.assign(country="CH", plant_id=["raw_2025|1", "raw_2025|2"], group_id="retained")
    extended = supplement_retained_gas(fleet, reference, retained, {}, 123)
    ccgt = extended.loc[extended.model_country.eq("DE") & extended.profile_kind.eq("ccgt")]
    assert ccgt.plant_id.tolist() == ["future-unit"]
    assert ccgt.simulation_origin.tolist() == ["target_year_fleet"]
    extra = extended.loc[extended.model_country.eq("CH")]
    assert set(extra.maintenance_unit_id) == {"u1", "u2"}
    assert set(extra.tech_norm) == {"CCGT"}
    assert extra.installed_capacity_mw.sum() == 400.
    assert set(extra.simulation_origin) == {"retained_raw_2025_fleet"}
    assert set(extra.maintenance_mapping) == {"all_countries_fuel_technology"}
    assert len(supplement_retained_gas(extended, reference, retained, {}, 123)) == len(extended)


def test_invalidated_or_renamed_maintenance_requires_new_validation(tmp_path):
    import shutil
    from planning.thermal_availability import require_maintenance_ready, MaintenancePending
    settings = fixture_settings(tmp_path)
    marker = freeze_maintenance(settings, 2030)
    root, _ = prepare_scenario(settings, 2030, 1985)
    forced = (root / "forced.npz").read_bytes()
    payload = json.loads(marker.read_text())
    payload["status"] = "invalidated_by_user"
    marker.write_text(json.dumps(payload))
    with pytest.raises(MaintenancePending, match="invalidated"):
        require_maintenance_ready(settings, 2030)
    source, replacement = tmp_path / "maintenance", tmp_path / "corrected_maintenance_new_name"
    replacement.mkdir()
    for path in source.iterdir():
        name = "corrected_schedule.csv" if path.name == "maint_units_linemaint.csv" else path.name
        shutil.copy2(path, replacement / name)
    settings["thermal_outages"]["maintenance"].update(run_dir=str(replacement), schedule_csv="corrected_schedule.csv")
    with pytest.raises(MaintenancePending):
        require_maintenance_ready(settings, 2030)
    freeze_maintenance(settings, 2030)
    assert require_maintenance_ready(settings, 2030)["source_dir"] == str(replacement)
    revised, status = prepare_scenario(settings, 2030, 1985)
    assert revised == root and status["status"] == "ready"
    assert (root / "forced.npz").read_bytes() == forced
