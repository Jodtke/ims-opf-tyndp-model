import math
import pytest
from planning import benders_budget as bb


def test_four_year_share_and_global_reserve():
    budget = bb.allocate_annual_budget(1100., {}, 4, now=100.)
    assert budget.seconds == pytest.approx(237.5)
    assert budget.deadline == pytest.approx(337.5)
    assert budget.primary_limit(True, now=100.) == pytest.approx(166.25)
    assert budget.remaining(now=200.) == pytest.approx(137.5)


def test_fixed_annual_cap_prevents_first_year_consuming_global_day():
    budget = bb.allocate_annual_budget(86400., {'_weather_count': 4}, 4, now=0.)
    assert budget.seconds == 3600.
    assert budget.primary_limit(True, now=0.) == 2520.
    assert budget.deadline < 86400.


def test_single_weather_never_gets_entire_global_budget():
    budget = bb.allocate_annual_budget(100., {'annual_global_reserve_fraction': 0.}, 1, now=0.)
    assert budget.seconds == 90.


def test_last_of_four_keeps_global_reserve():
    budget = bb.allocate_annual_budget(100., {'_weather_count': 4}, 1, now=0.)
    assert budget.seconds == 95.
    zero_reserve = bb.allocate_annual_budget(100., {'_weather_count': 4, 'annual_global_reserve_fraction': 0.}, 1, now=0.)
    assert zero_reserve.seconds == 95.


def test_construction_time_reduces_primary_not_reserved_fallback():
    budget = bb.allocate_annual_budget(1000., {'annual_time_limit_s': 100., 'fallback_reserve_fraction': .3}, 1, now=0.)
    assert budget.primary_limit(True, now=20.) == 50.
    assert budget.primary_limit(True, now=75.) == 0.
    assert budget.primary_limit(False, now=75.) == 25.
    assert budget.remaining(now=95.) == 5.
    assert budget.deadline == 100.


def test_explicit_trial_and_reserve_seconds():
    budget = bb.allocate_annual_budget(1000., {'annual_time_limit_s': 100., 'fallback_reserve_s': 40., 'pdhg_trial_time_limit_s': 12.}, 1, now=0.)
    assert budget.fallback_reserve_seconds == 40.
    assert budget.primary_limit(True, now=0.) == 12.
    assert budget.primary_limit(True, now=55.) == 5.
    assert budget.primary_limit(True, now=61.) == 0.


def test_all_followup_calls_share_original_deadline():
    budget = bb.allocate_annual_budget(1000., {'annual_time_limit_s': 100.}, 4, now=0.)
    assert [budget.remaining(now=t) for t in (0., 10., 40., 90.)] == [100., 90., 60., 10.]
    with pytest.raises(bb.AnnualBudgetExceeded):
        budget.remaining(now=100.)
    with pytest.raises(bb.AnnualBudgetExceeded):
        budget.primary_limit(True, now=110.)


@pytest.mark.parametrize('config', [
    {'annual_time_limit_s': 0}, {'annual_time_limit_s': -1}, {'annual_time_limit_s': float('nan')},
    {'annual_time_limit_s': float('inf')}, {'annual_time_limit_s': True},
    {'fallback_reserve_fraction': -.1}, {'fallback_reserve_fraction': 1.},
    {'fallback_reserve_s': -1}, {'fallback_reserve_s': float('inf')},
    {'annual_global_reserve_fraction': 1.}, {'annual_global_reserve_fraction': float('nan')},
    {'pdhg_trial_time_limit_s': 0}, {'pdhg_trial_time_limit_s': -1},
    {'pdhg_trial_time_limit_s': float('inf')}, {'_weather_count': 0}, {'_weather_count': 2},
])
def test_invalid_configuration_is_rejected(config):
    with pytest.raises(ValueError):
        bb.allocate_annual_budget(1000., config, 4, now=0.)


@pytest.mark.parametrize('remaining_weather', [0, -1, 1.5, True, float('inf')])
def test_invalid_weather_count_is_rejected(remaining_weather):
    with pytest.raises(ValueError):
        bb.allocate_annual_budget(1000., {}, remaining_weather, now=0.)


def test_expired_global_budget_fails_without_native_model():
    with pytest.raises(bb.AnnualBudgetExceeded):
        bb.allocate_annual_budget(100., {}, 4, now=100.)
    with pytest.raises(ValueError):
        bb.allocate_annual_budget(float('inf'), {}, 4, now=0.)


def test_default_clock_is_used_consistently(monkeypatch):
    monkeypatch.setattr(bb.time, 'monotonic', lambda: 100.)
    budget = bb.allocate_annual_budget(1100., {}, 4)
    assert budget.deadline == pytest.approx(337.5)
    assert budget.primary_limit(True) == pytest.approx(166.25)
