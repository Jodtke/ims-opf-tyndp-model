from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from planning.common import DEFAULTS
from planning.otero_weather import analyse, daily_residual_load, select
from planning.weather_years import read_selection, write_otero_selection


def series(values, start="2001-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="D"), dtype=float)


def test_single_bridge_day_and_final_day_are_kept():
    daily = series([0, 0, 10, 12, 8, 13, 0, 0, 11])
    result = analyse(daily, .5)  # Empirical threshold is 8 MW.
    assert result.threshold_mw == 8
    assert result.events.duration_days.tolist() == [4, 1]
    assert result.events.exceedance_days.tolist() == [3, 1]
    assert result.events.bridge_days.tolist() == [1, 0]
    assert result.events.severity.tolist() == pytest.approx([11 / daily.std(), 3 / daily.std()])
    assert result.events.end.iloc[-1] == "2001-01-09"


def test_signed_and_original_absolute_severity_differ_on_recovery_day():
    daily = series([0, 0, 10, 12, 1, 13, 0, 0, 11, 9, 9])
    result = analyse(daily, .7, severity_mode="biewald_signed")  # threshold = 10 MW; 12,1,13 is one event
    first = result.events.iloc[0]
    assert first.duration_days == 3
    assert first.severity == pytest.approx(-4 / daily.std())
    assert first.absolute_severity == pytest.approx(14 / daily.std())
    original = analyse(daily, .7).events.iloc[0]
    assert original.severity == pytest.approx(14 / daily.std())
    assert original.signed_severity == pytest.approx(-4 / daily.std())


def test_severity_mode_changes_annual_ranking_and_requires_explicit_signed_opt_in():
    daily = series([0, 0, 12, 1, 13, 0, 0, 11, 9, 9, 0], "2000-12-26")
    original = analyse(daily, .7)
    adapted = analyse(daily, .7, severity_mode="biewald_signed")
    assert original.severity_mode == "otero_absolute"
    assert original.metrics.total_severity.sum() == pytest.approx(original.metrics.total_absolute_severity.sum())
    assert adapted.metrics.total_severity.sum() == pytest.approx(adapted.metrics.total_signed_severity.sum())
    assert select(original, {}, 2030).weather_year.iloc[0] == 2000
    assert select(adapted, {}, 2030).weather_year.iloc[0] == 2001
    with pytest.raises(ValueError, match="severity mode"):
        analyse(daily, .9, severity_mode="unknown")


def test_two_recovery_days_split_events_and_threshold_equality_is_not_extreme():
    result = analyse(series([0, 0, 5, 0, 0, 5, 0]), .5)
    assert result.threshold_mw == 0
    assert result.events.duration_days.tolist() == [1, 1]
    assert result.metrics.exceedance_days.sum() == 2


def test_cross_year_event_allocated_by_inclusive_duration_and_preserves_total():
    daily = series([0, 0, 10, 0, 10, 0, 0], "2000-12-29")
    result = analyse(daily, .5)
    assert len(result.events) == 1
    assert bool(result.events.crosses_year.iloc[0])
    assert result.metrics.loc[2000, "event_days"] == 1
    assert result.metrics.loc[2001, "event_days"] == 2
    assert result.metrics.loc[2000, "total_severity"] == pytest.approx(result.events.severity.iloc[0] / 3)
    assert result.metrics.total_severity.sum() == pytest.approx(result.events.severity.sum())


def test_nonconsecutive_source_years_never_join_and_leap_day_omission_does():
    daily = pd.Series([0., 10., 10., 0.], index=pd.to_datetime(["2000-12-30", "2000-12-31", "2002-01-01", "2002-01-02"]))
    assert analyse(daily, .3).events.duration_days.tolist() == [1, 1]
    leap = pd.Series([0., 10., 10., 0.], index=pd.to_datetime(["2000-02-27", "2000-02-28", "2000-03-01", "2000-03-02"]))
    assert analyse(leap, .3).events.duration_days.tolist() == [2]


def test_energy_and_power_units_give_identical_rankings_and_severity():
    daily = series([1, 2, 3, 20, 30, 1, 1, 25], "2000-12-28")
    power, energy = analyse(daily, .6), analyse(daily * 24, .6)
    assert power.metrics.total_severity.tolist() == pytest.approx(energy.metrics.total_severity.tolist())
    assert power.metrics["rank"].tolist() == energy.metrics["rank"].tolist()


def test_selection_uses_annual_total_not_largest_single_event_and_allows_user_choice():
    dates = pd.date_range("2000-12-24", periods=16, freq="D")
    daily = pd.Series([0, 0, 8, 8, 0, 0, 8, 8, 0, 0, 24, 0, 0, 0, 0, 0], index=dates)
    result = analyse(daily, .5)
    assert result.metrics.loc[2000, "max_event_severity"] < result.metrics.loc[2001, "max_event_severity"]
    assert select(result, {}, 2030).weather_year.iloc[0] == 2000
    chosen = select(result, {"selected_year": {2030: 2001}}, 2030)
    assert chosen.weather_year.iloc[0] == 2001 and chosen.weight.iloc[0] == 1
    assert chosen.role.iloc[0] == "otero_user_selected"
    with pytest.raises(ValueError, match="outside"):
        select(result, {"selected_year": 1987}, 2030)


@pytest.mark.parametrize("bad", [0, 1, float("nan"), True])
def test_invalid_percentiles_rejected(bad):
    with pytest.raises(ValueError, match="percentile"):
        analyse(series([0, 1, 2]), bad)


def test_invalid_or_missing_values_are_not_silently_imputed():
    for values in ([1, 1], [1, float("nan")]):
        with pytest.raises(ValueError):
            analyse(series(values))
    with pytest.raises(ValueError, match="Incomplete"):
        daily_residual_load({2000: pd.DataFrame({"A": [1]})}, {"pv": {}}, ["A"])


def full_inputs():
    load = {year: pd.DataFrame({"A": np.tile(np.repeat([100., 200., 100., 300., 100.], 24), 73)})
            for year in (2000, 2001)}
    generation = {"pv": {year: frame * .1 for year, frame in load.items()}}
    return load, generation


def test_daily_inputs_keep_full_no_leap_year_and_target_region():
    load, generation = full_inputs()
    daily = daily_residual_load(load, generation, ["A"])
    assert len(daily) == 730 and not ((daily.index.month == 2) & (daily.index.day == 29)).any()
    assert daily.iloc[:5].tolist() == [90, 180, 90, 270, 90]


def test_persisted_selection_and_sensitivities_reject_changed_settings(tmp_path):
    settings = deepcopy(DEFAULTS)
    settings.update(project_root=str(tmp_path), data_root=str(tmp_path), output_root=str(tmp_path))
    settings["weather_years"].update(method="otero22", years=[2000, 2001])
    settings["weather_years"]["otero"].update(region=["A"], percentile=.5, sensitivity_percentiles=[.5, .9])
    load, generation = full_inputs()
    write_otero_selection(settings, 2030, load, generation, tmp_path)
    assert len(read_selection(settings, 2030)) == 1
    sensitivity = pd.read_csv(tmp_path / "inputs/2030/weather_selection_sensitivity.csv")
    assert set(sensitivity.percentile) == {.5, .9}
    settings["weather_years"]["otero"]["severity"] = "biewald_signed"
    with pytest.raises(ValueError, match="Stale"):
        read_selection(settings, 2030)
    settings["weather_years"]["otero"]["severity"] = "otero_absolute"
    settings["weather_years"]["otero"]["percentile"] = .9
    with pytest.raises(ValueError, match="Stale"):
        read_selection(settings, 2030)


@pytest.mark.parametrize("invalidation", [{"status": "invalidated"}, {"invalidated_reason": "PECD leap-year shift"}])
def test_explicitly_invalidated_selection_is_rejected_without_changing_its_csv(tmp_path, invalidation):
    import json

    from planning.common import year_path

    settings = deepcopy(DEFAULTS)
    settings.update(project_root=str(tmp_path), data_root=str(tmp_path), output_root=str(tmp_path))
    settings["weather_years"].update(method="otero22", years=[2000, 2001])
    settings["weather_years"]["otero"].update(region=["A"], percentile=.5)
    write_otero_selection(settings, 2030, *full_inputs(), tmp_path)
    path = year_path(settings, "weather_years.selection_csv", 2030)
    original = path.read_bytes()
    metadata = json.loads(path.with_suffix(".json").read_text())
    metadata.update(invalidation)
    path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalidated Otero selection"):
        read_selection(settings, 2030)
    assert path.read_bytes() == original


@pytest.mark.parametrize("event_start, affected", [("1984-12-30", True), ("1984-06-01", False)])
def test_otero_records_imputed_days_and_rejects_old_calendar_provenance(tmp_path, event_start, affected):
    import json

    from planning.chronology import timestamps
    from planning.common import year_path
    from planning.weather_years import write_otero_analysis
    from tyndp_common.sources import pecd_calendar_provenance

    settings = deepcopy(DEFAULTS)
    settings.update(project_root=str(tmp_path), data_root=str(tmp_path), output_root=str(tmp_path))
    settings["weather_years"].update(method="otero22", years=[1984, 1985])
    settings["time"]["calendar"] = "w17_w16"
    dates = timestamps(1984)[::24].append(timestamps(1985)[::24])
    daily = pd.Series(0., index=dates)
    daily.loc[pd.date_range(event_start, periods=4)] = 10.
    write_otero_analysis(settings, 2030, daily, ["DE"])
    path = year_path(settings, "weather_years.selection_csv", 2030)
    metadata = json.loads(path.with_suffix(".json").read_text())
    assert metadata["pecd_calendar"] == pecd_calendar_provenance([1984, 1985])
    assert metadata["pecd_calendar"]["imputed_hours_total"] == 24
    diagnostics = metadata["pecd_imputation_diagnostics"]
    assert diagnostics["selected_period_imputed_res_dates"] == ["1984-12-31"]
    assert diagnostics["selected_period_events_include_imputation"] is affected
    assert diagnostics["selected_period_event_ids_with_imputed_res"] == ([1] if affected else [])
    events = pd.read_csv(path.with_name(path.stem + "_events.csv"))
    assert events.imputed_res_days.tolist() == [int(affected)]
    assert read_selection(settings, 2030).weather_year.tolist() == [1984]
    for provenance in (None, {**metadata["pecd_calendar"], "version": -1}):
        stale = dict(metadata)
        if provenance is None:
            stale.pop("pecd_calendar")
        else:
            stale["pecd_calendar"] = provenance
        path.with_suffix(".json").write_text(json.dumps(stale), encoding="utf-8")
        with pytest.raises(ValueError, match="Stale PECD calendar provenance"):
            read_selection(settings, 2030)
    metadata.update(status="invalidated", invalidated_reason="old calendar")
    path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    write_otero_analysis(settings, 2030, daily, ["DE"])
    assert read_selection(settings, 2030).weather_year.tolist() == [1984]
    rewritten = json.loads(path.with_suffix(".json").read_text())
    assert "invalidated_reason" not in rewritten and rewritten.get("status") != "invalidated"
