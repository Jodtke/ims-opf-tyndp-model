"""Scientific boundary and integration checks for tiny planning availability."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from planning import inputs as inputs_module
from planning.common import DEFAULTS, HOURS_PER_YEAR, block_reduce
from planning.res_classes import zero_small_capacity_factors


def test_cutoff_is_inclusive_and_retains_the_next_representable_value():
    cutoff = 1e-5
    above = np.nextafter(cutoff, np.inf)
    source = np.array([[0.0, 1e-13, np.nextafter(cutoff, 0.0), cutoff, above, 0.5, 1.0]])
    original = source.copy()
    actual = zero_small_capacity_factors(source)
    np.testing.assert_array_equal(actual, [[0.0, 0.0, 0.0, 0.0, above, 0.5, 1.0]])
    np.testing.assert_array_equal(source, original)
    assert not np.shares_memory(actual, source)
    assert DEFAULTS['res']['capacity_factor_zero_threshold'] == cutoff


def test_block_averaging_cannot_reintroduce_positive_values_below_the_cutoff():
    # Both nonzero hourly CFs exceed the threshold, but one 3-hour mean falls below.
    hourly = np.zeros((1, HOURS_PER_YEAR))
    hourly[0, 0] = 2.4e-5
    hourly[0, 3] = 3.3e-5
    result = zero_small_capacity_factors(block_reduce(hourly, 3))
    assert result[0, 0] == 0.0
    assert result[0, 1] == pytest.approx(1.1e-5)


def test_real_input_assembly_clips_after_calibration_and_three_hour_aggregation(monkeypatch):
    cells = pd.DataFrame({
        'res_id': ['pv|A|0'], 'technology': ['pv'], 'model_country': ['XX'],
        'p_nom_max_mw': [100.], 'normal_capacity_mw': [20.],
    })
    hourly = np.zeros((HOURS_PER_YEAR, 1))
    hourly[0, 0] = 2.4e-5
    hourly[3, 0] = 3.3e-5
    monkeypatch.setattr(inputs_module, 'year_path', lambda *args: Path('unused'))
    monkeypatch.setattr(inputs_module, 'zone_capacities', lambda *args: pd.DataFrame())
    monkeypatch.setattr(inputs_module, 'national_capacity', lambda *args: pd.DataFrame({
        'technology': ['pv'], 'model_country': ['XX'], 'capacity_mw': [20.],
    }))
    monkeypatch.setattr(inputs_module, 'national_res_generation', lambda *args: {
        'pv': {1989: pd.DataFrame({'XX': np.zeros(HOURS_PER_YEAR)})},
    })
    monkeypatch.setattr(inputs_module.rc, 'read_cell_cf', lambda *args: hourly)
    monkeypatch.setattr(inputs_module.rc, 'calibrate', lambda *args, **kwargs: pd.DataFrame({
        'model_country': ['XX'], 'alpha': [1.],
    }))
    ids, profiles, calibration = inputs_module.res_class_inputs(
        {'res': {'alpha_max': 10., 'capacity_factor_zero_threshold': 1e-5}},
        2030, [1989], cells, None, 3,
    )
    assert ids == ['pv|A|0']
    assert profiles[0].shape == (1, 2920)
    assert profiles[0][0, 0] == 0.0
    assert profiles[0][0, 1] == pytest.approx(1.1e-5)
    assert calibration.alpha.tolist() == [1.]
    assert hourly[0, 0] == 2.4e-5  # Original hourly source is untouched.
    assert cells.p_nom_max_mw.tolist() == [100.]


@pytest.mark.parametrize('threshold', [-1., np.nan, np.inf, 1.])
def test_invalid_threshold_is_rejected(threshold):
    with pytest.raises(ValueError, match='threshold'):
        zero_small_capacity_factors(np.array([0.5]), threshold)


@pytest.mark.parametrize('value', [np.nan, np.inf, -1e-6, 1.01])
def test_invalid_capacity_factors_are_not_silently_cleaned(value):
    with pytest.raises(ValueError, match='Capacity factors'):
        zero_small_capacity_factors(np.array([value]))


def test_harmless_roundoff_above_one_is_preserved():
    source = np.array([np.nextafter(1.0, np.inf)])
    np.testing.assert_array_equal(zero_small_capacity_factors(source), source)
