"""Pure barrier must retain proof guards without an implicit basis solve."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
from gurobipy import GRB
from planning import benders as bd
from planning.tests.test_benders_budget_integration import fake_annual
from planning.tests.test_benders import configuration,weather_inputs
from planning.model import CEPModel


def test_pure_barrier_forces_warmstart_off_but_master_stays_simplex():
    options={'Method':2,'Crossover':0,'LPWarmStart':2}
    annual=bd._solver_options(options,master=False,remaining=50.)
    assert annual['Method']==2 and annual['Crossover']==0 and annual['LPWarmStart']==0
    assert options['LPWarmStart']==2
    assert bd._solver_options(options,master=True,remaining=50.)['Method']==1


def test_loose_valid_cut_does_not_trigger_simplex_or_warmstart(monkeypatch):
    template,opts,config,clock,calls,captured,disposed=fake_annual(monkeypatch,[GRB.OPTIMAL],[10.],method=2,supports=[9.],prior_start=True)
    previous=template.warm_start;opts.update(Crossover=0,LPWarmStart=2)
    original=bd.AnnualModel;seen=[]
    def constructor(*args):seen.append(dict(args[-1]));return original(*args)
    monkeypatch.setattr(bd,'AnnualModel',constructor)
    outcome=bd._solve_annual(template,np.array([2.]),opts,1000.,config)
    assert [c['method'] for c in calls]==[2]
    assert seen[0]['LPWarmStart']==0 and not previous.applied
    assert outcome['barrier_no_crossover'] and outcome['warm_start_vectors_suppressed']
    assert not outcome['warm_start_applied'] and not outcome['polished']
    assert outcome['certificate_gap_eur']==pytest.approx(1.)
    assert len(captured)==1 and disposed==[True]


def test_bad_primal_quality_fails_without_simplex(monkeypatch):
    template,opts,config,clock,calls,captured,disposed=fake_annual(monkeypatch,[GRB.OPTIMAL],[10.],method=2,quality=[.1]);opts['Crossover']=0
    with pytest.raises(bd.BendersFailure,match='Barrier-only solution fails primal quality'):
        bd._solve_annual(template,np.array([2.]),opts,1000.,config)
    assert [c['method'] for c in calls]==[2] and not captured and disposed==[True]


@pytest.mark.parametrize('support',[11.,float('nan'),float('inf')])
def test_bad_dual_certificate_is_not_accepted(monkeypatch,support):
    template,opts,config,clock,calls,captured,disposed=fake_annual(monkeypatch,[GRB.OPTIMAL],[10.],method=2,supports=[support]);opts['Crossover']=0
    with pytest.raises(bd.BendersFailure,match='certificate|Nonfinite'):
        bd._solve_annual(template,np.array([2.]),opts,1000.,config)
    assert [c['method'] for c in calls]==[2] and not captured


def test_ambiguous_barrier_retries_barrier_then_uses_simplex_only_for_farkas(monkeypatch):
    template,opts,config,clock,calls,captured,disposed=fake_annual(monkeypatch,[GRB.INF_OR_UNBD,GRB.INFEASIBLE,GRB.INFEASIBLE],[10.,10.,10.],method=2);opts['Crossover']=0
    outcome=bd._solve_annual(template,np.array([2.]),opts,1000.,config)
    assert [c['method'] for c in calls]==[2,2,1] and not outcome['feasible']
    assert not captured


@pytest.mark.parametrize('status',[GRB.TIME_LIMIT,GRB.MEM_LIMIT,GRB.NUMERIC,GRB.SUBOPTIMAL,GRB.INF_OR_UNBD])
def test_barrier_nonoptimal_never_sneaks_in_simplex(monkeypatch,status):
    statuses=[status,status] if status==GRB.INF_OR_UNBD else [status]
    template,opts,config,clock,calls,captured,disposed=fake_annual(monkeypatch,statuses,[10.]*len(statuses),method=2);opts['Crossover']=0
    with pytest.raises(bd.BendersFailure,match='not finish OPTIMAL'):
        bd._solve_annual(template,np.array([2.]),opts,1000.,config)
    assert all(c['method']==2 for c in calls) and not captured


@pytest.mark.parametrize('weather_count',[2,4])
def test_native_pure_barrier_benders_parity_no_hidden_crossover(monkeypatch,tmp_path,weather_count):
    x=weather_inputs(weather_count);x.hydro.loc[:,'storage_max_mwh']=1000.
    reference=CEPModel(deepcopy(x),{'OutputFlag':0,'Method':1},scaling='native',res_dispatch='classes').build()
    try:assert reference.optimize()==2;objective=reference.objective_value
    finally:reference.model.dispose()
    settings=configuration();settings['solver'].update(Method=2,Crossover=0,LPWarmStart=2,BarConvTol=1e-10)
    original=bd.AnnualModel;models=[];logs=[]
    class Annual(original):
        def __init__(self,*args):
            super().__init__(*args);models.append((self,[]));log=tmp_path/f'annual_{len(models)}.log';logs.append(log)
            self.model.setParam('OutputFlag',1);self.model.setParam('LogToConsole',0);self.model.setParam('LogFile',str(log))
            assert self.model.Params.Method==2 and self.model.Params.Crossover==0 and self.model.Params.LPWarmStart==0
            native_model=self.model;entry=models[-1]
            class Proxy:
                def __getattr__(self,name):return getattr(native_model,name)
                def optimize(self):
                    prior=native_model.Status;method=int(native_model.Params.Method)
                    if method==1:assert prior==GRB.INFEASIBLE
                    entry[1].append(method);return native_model.optimize()
            self.model=Proxy()
    monkeypatch.setattr(bd,'AnnualModel',Annual)
    result=bd.solve_benders(x,settings)
    cert=result.objective['benders']
    assert cert['converged'] and cert['barrier_without_crossover']
    assert cert['annual_warm_starts']==0 and cert['annual_warm_start_vectors_suppressed']>0
    assert cert['final_annual_resolves']==0 and cert['final_annual_methods']==[2]*weather_count
    assert result.objective['objective_eur']==pytest.approx(objective,rel=2e-7,abs=.03)
    assert cert['lower_bound_eur']<=objective+.03 and cert['upper_bound_eur']>=objective-.03
    assert cert['relative_gap']<=settings['benders']['relative_gap'] or cert['absolute_gap_eur']<=settings['benders']['absolute_gap_eur']
    for log in logs:
        text=log.read_text(encoding='utf-8',errors='replace').lower()
        assert 'crossover log...' not in text and 'variables added to crossover basis' not in text


def test_loose_barrier_cuts_cannot_bypass_global_gap(monkeypatch):
    x=weather_inputs(2);x.hydro.loc[:,'storage_max_mwh']=1000.
    settings=configuration();settings['solver'].update(Method=2,Crossover=0,BarConvTol=1e-10)
    settings['benders']['max_iterations']=4
    original=bd.AnnualTemplate.optimality_cut
    def weak(self,dual):
        cut=original(self,dual);cut.intercept-=100.;return cut
    monkeypatch.setattr(bd.AnnualTemplate,'optimality_cut',weak)
    with pytest.raises(bd.BendersFailure,match='max_iterations'):
        bd.solve_benders(x,settings)
