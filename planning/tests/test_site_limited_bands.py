import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from planning.targets import apply_site_limited_lower_bounds


def data(year=2030):
    targets=pd.DataFrame({'target_year':[year,year],'model_country':['NL','DE'],'carrier':['onwind','onwind'],
        'nt_mw':[100.,200.],'lower_mw':[90.,180.],'upper_mw':[110.,220.],'brownfield_mw':[40.,50.]})
    sites=pd.DataFrame({'model_country':['NL','NL','DE'],'technology':['onwind']*3,'p_max_mw':[30.,50.,250.]})
    return targets,sites


def test_opt_in_only_and_inputs_stay_unchanged():
    targets,sites=data();copy=targets.copy();sitecopy=sites.copy()
    # A missing opt-in must reject the unresolved gap, not return an unusable
    # national minimum. Only an absent, explicitly allowed site drops EU MW.
    with pytest.raises(ValueError,match='Unresolved resource limit'):
        apply_site_limited_lower_bounds(targets,sites,[],year=2030)
    out=apply_site_limited_lower_bounds(targets,sites,[{'target_year':2030,'model_country':'NL','carrier':'onwind'}],year=2030)
    assert out.lower_mw.tolist()==[80.,180.]
    pd.testing.assert_frame_equal(targets,copy);pd.testing.assert_frame_equal(sites,sitecopy)
    assert not out.unlocated_target_authorized.any()
    pd.testing.assert_frame_equal(out.drop(columns=['lower_mw','unlocated_target_authorized']),targets.drop(columns=['lower_mw']))
    assert out.attrs['site_limited_lower_bounds'][0]['lower_reduction_mw']==10


def test_other_year_has_no_relaxation():
    targets,sites=data(2040)
    with pytest.raises(ValueError,match='Unresolved'):
        apply_site_limited_lower_bounds(targets,sites,[{'target_year':2030,'model_country':'NL','carrier':'onwind'}],year=2040)


def test_eu_equality_stays_300_other_country_supplies_difference():
    targets,sites=data()
    out=apply_site_limited_lower_bounds(targets,sites,[{'target_year':2030,'model_country':'NL','carrier':'onwind'}],year=2030)
    result=linprog([1,1],A_eq=[[1,1]],b_eq=[300.],bounds=[(out.lower_mw[0],80.),(out.lower_mw[1],out.upper_mw[1])],method='highs')
    assert result.success
    assert result.x.tolist()==pytest.approx([80.,220.])
    assert result.x.sum()==pytest.approx(300.)


@pytest.mark.parametrize('rules',[
    [{'target_year':2030,'model_country':'NL','carrier':'offshore'}],
    [{'target_year':'2030','model_country':'NL','carrier':'onwind'}],
    [{'target_year':2030,'model_country':'XX','carrier':'onwind'}],
    [{'target_year':2030,'model_country':'NL','carrier':'onwind'}]*2,
    [{'target_year':2030,'model_country':'NL','carrier':'onwind','upper_mw':999}],
])
def test_bad_or_unlisted_exceptions_are_rejected(rules):
    targets,sites=data()
    with pytest.raises(ValueError):apply_site_limited_lower_bounds(targets,sites,rules,year=2030)


def test_existing_capacity_cannot_be_retired():
    targets,sites=data();targets.loc[0,'brownfield_mw']=85.
    with pytest.raises(ValueError,match='cannot retire'):
        apply_site_limited_lower_bounds(targets,sites,[{'target_year':2030,'model_country':'NL','carrier':'onwind'}],year=2030)
