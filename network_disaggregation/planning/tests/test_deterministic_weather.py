from pathlib import Path
from copy import deepcopy

import numpy as np
import pytest

from planning.common import DEFAULTS, load_settings
from planning.solve import solve_horizon
from planning.tests.test_planning_model import toy_inputs


PAPER_CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def configuration():
    settings = deepcopy(DEFAULTS)
    settings["deterministic"]["enabled"] = True
    settings["benders"]["enabled"] = False
    settings["solver"].update(OutputFlag=0, Threads=1, Method=2, Crossover=0, LPWarmStart=0)
    return settings


def test_direct_deterministic_lp_retains_one_year_and_reports_availability_assumption():
    settings = configuration()
    result = solve_horizon(toy_inputs(), settings)
    assert result.objective["status"] == 2
    assert result.objective["algorithm"] == "deterministic_lp"
    assert result.objective["thermal_availability_model"] == "constant_mean_for_derating"
    assert result.benders_iterations == []


def test_deterministic_rejects_multiple_years_or_benders_before_building_model():
    settings = configuration()
    inputs = toy_inputs()
    inputs.weather_years = [1987, 1997]
    inputs.year_weights = np.array([.5, .5])
    with pytest.raises(ValueError, match="exactly one"):
        solve_horizon(inputs, settings)
    settings["benders"]["enabled"] = True
    with pytest.raises(ValueError, match="Benders disabled"):
        solve_horizon(toy_inputs(), settings)


def test_opt_in_configuration_keeps_production_resources_and_separate_outputs():
    settings = load_settings(PAPER_CONFIGS / "cep_maintenance_paper_k128.yaml")
    assert settings["weather_years"]["method"] == "otero22"
    assert settings["solver"]["Threads"] == 48
    assert settings["solver"]["Crossover"] == 0
    assert settings["time"]["block_hours"] == 3
    assert settings["network"]["s_max_pu"] == .7
    assert settings["horizons"] == [2030]
    assert not settings["benders"]["enabled"]
    assert settings["output_root"].replace("\\", "/").endswith("/paper128/2030")


@pytest.mark.parametrize("factor, expected_flow", [(1., 50.), (.7, 35.)])
def test_n_minus_one_margin_restricts_ac_flow_without_derating_installed_capacity(factor, expected_flow):
    from planning.model import CEPModel
    inputs = toy_inputs(s_max_pu=factor)
    model = CEPModel(inputs, configuration()["solver"]).build()
    try:
        assert model.optimize() == 2
        assert abs(model.series("flow")).max() == pytest.approx(expected_flow, abs=1e-4)
        assert model.value("S_line").tolist() == pytest.approx([50.])
    finally:
        model.model.dispose()
