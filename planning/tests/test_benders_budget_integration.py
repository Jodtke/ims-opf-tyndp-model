"""Integration guards for annual quotas, fallback, starts, and cached export."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest

gp = pytest.importorskip('gurobipy')
from gurobipy import GRB
from planning import benders as bd
from planning.tests.test_benders import configuration, weather_inputs


class Clock:
    now = 0.
    def __call__(self):
        return self.now


class Start:
    nbytes = 24
    def __init__(self):
        self.applied = []
    def apply(self, *args, **kwargs):
        self.applied.append(kwargs)


def fake_annual(monkeypatch, statuses, durations, *, build=10., method=6,
                quality=None, supports=None, certificate_time=0., prior_start=False):
    clock = Clock()
    monkeypatch.setattr(bd.time, 'monotonic', clock)
    calls, captured, disposed = [], [], []
    statuses, durations = list(statuses), list(durations)
    support_values = iter(supports or [10.] * 10)

    class Solver:
        Status = None
        ObjVal = 10.
        FarkasProof = 1.
        def __init__(self, options):
            self.Params = SimpleNamespace(Method=int(options['Method']))
            self.parameters = dict(options)
            self.parameters_seen = []
        def setParam(self, name, value):
            self.parameters[name] = value
            self.parameters_seen.append((name, value))
            if name == 'Method':
                self.Params.Method = int(value)
        def optimize(self):
            index = len(calls)
            calls.append({'at': clock.now, 'method': self.Params.Method,
                          'limit': self.parameters['TimeLimit']})
            clock.now += durations[index]
            self.Status = statuses[index]
        def getAttr(self, name):
            if name == 'PDHGIterCount':
                return 10
            if name in ('BoundVio', 'ConstrVio'):
                return quality[len(calls)-1] if quality is not None else 0.
            raise AttributeError(name)

    class Native:
        def __init__(self, template, point, options):
            clock.now += build
            self.model = Solver(options)
            self.flat = object()
            self.rows = SimpleNamespace(Pi=np.array([1.]), FarkasDual=np.array([1.]))
        def dispose(self):
            disposed.append(True)

    def optimality_cut(dual):
        clock.now += certificate_time
        support = next(support_values)
        return SimpleNamespace(at=lambda point: support, gradient=np.array([0.]), intercept=support)
    template = SimpleNamespace(capacities=np.array([0]), scaling=SimpleNamespace(objective_scale=1.),
                               optimality_cut=optimality_cut,
                               feasibility_cut=lambda dual: SimpleNamespace(at=lambda point: 1.))
    if prior_start:
        template.warm_start = Start()
    monkeypatch.setattr(bd, 'AnnualModel', Native)
    monkeypatch.setattr(bd, 'LPWarmStart', SimpleNamespace(capture=lambda *a, **k: captured.append(k) or Start()))
    options = {'Method': method, 'TimeLimit': 1000.}
    config = {'annual_time_limit_s': 100., '_weather_count': 4, '_remaining_weather': 4,
              'fallback_reserve_fraction': .3, 'primal_tolerance': 1e-6}
    return template, options, config, clock, calls, captured, disposed


@pytest.mark.parametrize('status', [GRB.TIME_LIMIT, GRB.MEM_LIMIT, GRB.NUMERIC,
                                    GRB.SUBOPTIMAL, GRB.ITERATION_LIMIT])
def test_pdhg_fallback_has_reserved_time_under_one_child_deadline(monkeypatch, status):
    template, opts, config, clock, calls, captured, disposed = fake_annual(
        monkeypatch, [status, GRB.OPTIMAL], [25., 10.])
    result = bd._solve_annual(template, np.array([2.]), opts, 1000., config)
    assert [(c['method'], c['limit']) for c in calls] == [(6, 60.), (1, 65.)]
    assert all(c['at'] + c['limit'] <= 100. for c in calls)
    assert result['fallback_reason'] == status and result['status'] == GRB.OPTIMAL
    assert result['annual_budget_s'] == 100.
    assert len(captured) == 1 and disposed == [True]


def test_ambiguous_status_retry_and_farkas_share_remaining_annual_time(monkeypatch):
    template, opts, config, clock, calls, captured, disposed = fake_annual(
        monkeypatch, [GRB.INF_OR_UNBD, GRB.INFEASIBLE, GRB.INFEASIBLE], [20., 15., 5.])
    result = bd._solve_annual(template, np.array([2.]), opts, 1000., config)
    assert [(c['method'], c['limit']) for c in calls] == [(6, 60.), (1, 70.), (1, 55.)]
    assert not result['feasible'] and result['solver_calls'] == 3
    assert not captured and disposed == [True]


def test_primal_quality_polish_shares_annual_deadline(monkeypatch):
    template, opts, config, clock, calls, captured, disposed = fake_annual(
        monkeypatch, [GRB.OPTIMAL, GRB.OPTIMAL], [25., 10.], quality=[.1, 0.])
    result = bd._solve_annual(template, np.array([2.]), opts, 1000., config)
    assert [(c['method'], c['limit']) for c in calls] == [(6, 60.), (1, 65.)]
    assert result['fallback_reason'] == 'primal_quality'
    assert result['quality'] == {'BoundVio': 0., 'ConstrVio': 0.}


def test_dual_certificate_polish_shares_annual_deadline(monkeypatch):
    template, opts, config, clock, calls, captured, disposed = fake_annual(
        monkeypatch, [GRB.OPTIMAL, GRB.OPTIMAL], [25., 10.], supports=[9., 10.])
    result = bd._solve_annual(template, np.array([2.]), opts, 1000., config)
    assert [c['limit'] for c in calls] == [60., 65.]
    assert result['polished'] and result['method'] == 1


def test_build_can_use_primary_share_but_fallback_reserve_survives(monkeypatch):
    template, opts, config, clock, calls, captured, disposed = fake_annual(
        monkeypatch, [GRB.OPTIMAL], [5.], build=80.)
    result = bd._solve_annual(template, np.array([2.]), opts, 1000., config)
    assert [(c['method'], c['limit']) for c in calls] == [(1, 20.)]
    assert result['fallback_reason'] == 'construction_used_primary_budget'


def test_expired_annual_deadline_returns_no_partial_result_or_start(monkeypatch):
    template, opts, config, clock, calls, captured, disposed = fake_annual(
        monkeypatch, [GRB.OPTIMAL], [95.])
    with pytest.raises(bd.BendersFailure, match='Annual.*time budget'):
        bd._solve_annual(template, np.array([2.]), opts, 1000., config)
    assert not captured and disposed == [True]


def test_slow_certificate_cannot_escape_annual_deadline(monkeypatch):
    template, opts, config, clock, calls, captured, disposed = fake_annual(
        monkeypatch, [GRB.OPTIMAL], [10.], certificate_time=90.)
    with pytest.raises(bd.BendersFailure, match='Annual.*time budget'):
        bd._solve_annual(template, np.array([2.]), opts, 1000., config)
    assert disposed == [True]


def test_uncertified_fallback_does_not_cache_partial_start(monkeypatch):
    template, opts, config, clock, calls, captured, disposed = fake_annual(
        monkeypatch, [GRB.ITERATION_LIMIT, GRB.TIME_LIMIT], [10., 10.])
    with pytest.raises(bd.BendersFailure, match='did not finish OPTIMAL'):
        bd._solve_annual(template, np.array([2.]), opts, 1000., config)
    assert not captured and disposed == [True]


def test_annual_warm_start_reapplied_with_new_fixed_capacity(monkeypatch):
    template, opts, config, clock, calls, captured, disposed = fake_annual(
        monkeypatch, [GRB.OPTIMAL], [10.], prior_start=True)
    previous = template.warm_start
    result = bd._solve_annual(template, np.array([2.]), opts, 1000., config)
    assert result['warm_start_applied']
    assert len(previous.applied) == 1
    np.testing.assert_array_equal(previous.applied[0]['fixed_indices'], [0])
    np.testing.assert_array_equal(previous.applied[0]['fixed_values'], [2.])
    assert previous.applied[0]['key'] == id(template)
    assert template.warm_start is not previous


@pytest.mark.parametrize('n_weather', [2, 4])
def test_native_best_incumbent_reuses_tables_without_final_annual_resolves(monkeypatch, n_weather):
    calls, commits, restores, warm_calls = [], [], [], []
    original = bd._solve_annual
    cache_class = bd.CandidateResultCache
    class Cache(cache_class):
        def commit(self, point, outcomes, **kwargs):
            super().commit(point, outcomes, **kwargs)
            commits.append(point.copy())
        def restore(self, point, **kwargs):
            restores.append(point.copy())
            return super().restore(point, **kwargs)
    def recorded(template, point, options, deadline, config, **kwargs):
        calls.append((template.x.weather_years[0], point.copy(), kwargs.get('extract')))
        result = original(template, point, options, deadline, config, **kwargs)
        warm_calls.append(result.get('warm_start_applied', False))
        return result
    monkeypatch.setattr(bd, 'CandidateResultCache', Cache)
    monkeypatch.setattr(bd, '_solve_annual', recorded)
    inputs = weather_inputs(n_weather)
    result = bd.solve_benders(inputs, configuration())
    audit = result.objective['benders']
    assert len(calls) == n_weather * audit['iterations']
    assert all(extract is True for _, _, extract in calls)
    assert audit['final_annual_resolves'] == 0
    assert audit['final_results_reused'] == n_weather
    assert len(restores) == 1 and commits
    np.testing.assert_array_equal(restores[0], commits[-1])
    assert audit['annual_warm_starts'] == sum(warm_calls)
    assert any(warm_calls)
    assert result.summary.weather_year.tolist() == inputs.weather_years
    assert len(result.h2_weeks) == 53 * n_weather
    assert audit['relative_gap'] <= configuration()['benders']['relative_gap'] or audit['absolute_gap_eur'] <= configuration()['benders']['absolute_gap_eur']
