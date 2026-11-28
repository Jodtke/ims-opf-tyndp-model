import math
import pytest
from planning.benders_budget import bounded_wall_budget,horizon_solve_deadline,AnnualBudgetExceeded

def test_absolute_deadline_never_resets_between_impedance_solves():
    assert bounded_wall_budget(86400,1000,now_epoch=100)==900
    assert bounded_wall_budget(86400,1000,now_epoch=700)==300
    assert bounded_wall_budget(50,1000,now_epoch=700)==50
    assert bounded_wall_budget(50)==50

@pytest.mark.parametrize("deadline",[True,math.inf,math.nan])
def test_invalid_deadline_rejected(deadline):
    with pytest.raises(ValueError):bounded_wall_budget(100,deadline,now_epoch=0)

@pytest.mark.parametrize("now",[1000,1001])
def test_exhausted_deadline_rejected(now):
    with pytest.raises(AnnualBudgetExceeded):bounded_wall_budget(100,1000,now_epoch=now)

def test_horizons_and_exports_share_one_global_day():
    first=horizon_solve_deadline(86400,2,now_epoch=0)
    assert first==41400
    second=horizon_solve_deadline(86400,1,now_epoch=45000)
    assert second==82800
    assert first<second<86400
    assert horizon_solve_deadline(100,1,now_epoch=90)==98

def test_deadline_expires_before_any_model_build(monkeypatch):
    from planning import benders as bd
    from planning.tests.test_benders import weather_inputs,configuration
    settings=configuration();settings["benders"]["deadline_epoch"]=1
    monkeypatch.setattr(bd,"CapacityMaster",lambda *a,**kw:pytest.fail("Model must not be built"))
    with pytest.raises(bd.BendersFailure,match="Absolute.*deadline"):bd.solve_benders(weather_inputs(2),settings)
