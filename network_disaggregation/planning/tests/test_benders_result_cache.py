from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from planning.benders_result_cache import CandidateResultCache, AnnualResultCacheError
from planning.solve import HorizonResult


@dataclass
class ToyCut:
    intercept: float = 9.

    def at(self, point):
        return self.intercept


def template(year):
    return SimpleNamespace(
        x=SimpleNamespace(target_year=2030, weather_years=[year], steps=8),
        rhs=np.zeros(3), lower=np.zeros(4), upper=np.ones(4),
        costs=np.ones(4), capacities=np.array([0, 1]),
        matrix=np.zeros((3, 4)),
        scaling=SimpleNamespace(name="gw_gwh", objective_scale=1e6),
    )


def result(year, value=10.):
    tables = dict((name, pd.DataFrame()) for name in (
        "res", "gas", "bess", "lines", "links", "synthetic_inertia",
        "electrolysers", "bands", "bus_prices", "inertia"))
    tables["res"] = pd.DataFrame({"res_id": ["a"], "optimal_mw": np.array([123.45678901234567], dtype=np.float64), "enabled": [True]})
    return HorizonResult(**tables,
        summary=pd.DataFrame({"weather_year": [year], "load_twh": [1.25]}),
        h2_weeks=pd.DataFrame({"weather_year": [year], "week": [1], "production_mwh": [12.]}),
        objective={"status": 2, "objective_eur": value * 1e6})


def outcome(year, value=10.):
    return {"feasible": True, "status": 2, "value": value,
            "quality": {"BoundVio": 1e-9, "ConstrVio": 1e-8},
            "cut": ToyCut(), "result": result(year, value),
            "method": 1, "pdhg_iterations": 0, "solver_calls": 1}


def test_four_weather_results_preserve_tables_dtypes_and_exact_point():
    years = [1989, 1987, 2015, 1998]
    templates = [template(year) for year in years]
    cache = CandidateResultCache(templates)
    point = np.array([1., 2.])
    outcomes = [outcome(year) for year in years]
    cache.commit(point, outcomes, templates=templates)
    assert cache.populated
    restored = cache.restore(point, templates=templates)
    assert [r["result"].summary.weather_year.iloc[0] for r in restored] == years
    for original, cached in zip(outcomes, restored):
        pd.testing.assert_frame_equal(original["result"].res, cached["result"].res, check_exact=True)
        pd.testing.assert_frame_equal(original["result"].h2_weeks, cached["result"].h2_weeks, check_exact=True)
    nearby = point.copy()
    nearby[0] = np.nextafter(nearby[0], np.inf)
    with pytest.raises(AnnualResultCacheError, match="exact requested"):
        cache.restore(nearby)


def test_commit_and_restore_are_independent_from_caller_mutation():
    cache = CandidateResultCache([template(1989)])
    point = np.array([1., 2.])
    initial = outcome(1989)
    cache.commit(point, [initial])
    point[:] = 99.
    initial["result"].res.loc[0, "optimal_mw"] = -1.
    first = cache.restore([1., 2.])
    assert first[0]["result"].res.optimal_mw.iloc[0] > 0.
    first[0]["result"].summary.loc[0, "weather_year"] = 2000
    first[0]["quality"]["BoundVio"] = 100.
    second = cache.restore([1., 2.])
    assert second[0]["result"].summary.weather_year.iloc[0] == 1989
    assert second[0]["quality"]["BoundVio"] == 1e-9


@pytest.mark.parametrize("problem", ["nonoptimal", "infeasible", "nan_value", "quality", "missing_quality", "wrong_weather", "wrong_h2_year", "bad_objective", "missing_result", "bad_cut", "missing_cut"])
def test_invalid_replacement_fails_closed_and_retains_last_valid_candidate(problem):
    cache = CandidateResultCache([template(1989)])
    cache.commit([1., 2.], [outcome(1989)])
    bad = outcome(1989)
    if problem == "nonoptimal": bad["status"] = 9
    elif problem == "infeasible": bad["feasible"] = False
    elif problem == "nan_value": bad["value"] = np.nan
    elif problem == "quality": bad["quality"]["ConstrVio"] = 1e-3
    elif problem == "missing_quality": bad["quality"] = {}
    elif problem == "wrong_weather": bad["result"].summary.loc[0, "weather_year"] = 1987
    elif problem == "wrong_h2_year": bad["result"].h2_weeks.loc[0, "weather_year"] = 1987
    elif problem == "bad_objective": bad["result"].objective["objective_eur"] += 100.
    elif problem == "missing_result": bad["result"] = None
    elif problem == "bad_cut": bad["cut"] = ToyCut(100.)
    elif problem == "missing_cut": bad.pop("cut")
    with pytest.raises(AnnualResultCacheError):
        cache.commit([3., 4.], [bad])
    assert cache.restore([1., 2.])[0]["status"] == 2
    with pytest.raises(AnnualResultCacheError): cache.restore([3., 4.])


def test_incomplete_years_do_not_replace_complete_incumbent():
    cache = CandidateResultCache([template(1989), template(1987)])
    cache.commit([1., 2.], [outcome(1989), outcome(1987)])
    with pytest.raises(AnnualResultCacheError, match="partial"):
        cache.commit([2., 3.], [outcome(1989)])
    assert len(cache.restore([1., 2.])) == 2


def test_same_layout_from_different_compiled_template_is_rejected():
    original = [template(1989)]
    cache = CandidateResultCache(original)
    cache.commit([1., 2.], [outcome(1989)])
    different = [template(1989)]
    with pytest.raises(AnnualResultCacheError, match="different compiled"):
        cache.restore([1., 2.], templates=different)
    original[0].rhs = original[0].rhs.copy()
    with pytest.raises(AnnualResultCacheError, match="different compiled"):
        cache.restore([1., 2.], templates=original)


def test_unknown_native_model_or_dispatch_fields_are_not_retained():
    class NativeSentinel:
        def __deepcopy__(self, memo):
            raise AssertionError("Native models must not enter result cache")
    annual = outcome(1989)
    annual["model"] = NativeSentinel()
    annual["full_dispatch"] = NativeSentinel()
    cache = CandidateResultCache([template(1989)])
    cache.commit([1., 2.], [annual])
    restored = cache.restore([1., 2.])[0]
    assert "model" not in restored and "full_dispatch" not in restored


def test_empty_stale_invalid_and_cleared_cache_are_not_exportable():
    with pytest.raises(AnnualResultCacheError): CandidateResultCache([])
    with pytest.raises(AnnualResultCacheError): CandidateResultCache([template(1989), template(1989)])
    cache = CandidateResultCache([template(1989)])
    with pytest.raises(AnnualResultCacheError): cache.restore([1., 2.])
    with pytest.raises(AnnualResultCacheError): cache.commit([np.nan, 2.], [outcome(1989)])
    cache.commit([1., 2.], [outcome(1989)])
    cache.clear()
    assert not cache.populated
    with pytest.raises(AnnualResultCacheError): cache.restore([1., 2.])
