import numpy as np
import pandas as pd
import pytest

from grid.clustering_methods import electrical_feature_gram
from grid.diagnose_tyndp2020_integration import build_line_parameter_templates
from grid.grid_reduction import (
    _aggregate_lines_line_equivalent,
    _aggregate_lines_location_based,
    _build_dc_susceptance_laplacian,
    _edge_weights,
    _haversine_array,
)


def lines():
    return pd.DataFrame(
        {
            "line_id": ["a", "b"],
            "bus0": ["u", "u"],
            "bus1": ["v", "v"],
            "bus0_red": ["u", "u"],
            "bus1_red": ["v", "v"],
            "voltage": [400, 400],
            "r": [0, 0],
            "x": [5.0, 10.0],
            "b": [0.002, 0.001],
            "circuits": [2, 1],
            "s_nom": [200, 100],
            "length": [10000.0, 10000.0],
            "s_nom_imputed": [False, False],
            "type": ["test", "test"],
            "i_nom": [1, 1],
        }
    )


def test_network_reduction_preserves_parallel_bundle_susceptance():
    raw = lines()
    laplacian = _build_dc_susceptance_laplacian(np.array(["u", "v"]), raw)
    assert laplacian[0, 0] == pytest.approx(0.3)
    assert _edge_weights(raw, pd.DataFrame()).weight.iloc[0] == pytest.approx(0.3)
    gram = electrical_feature_gram(["u", "v"], raw, ["u", "v"])
    assert gram[0, 0] + gram[1, 1] - 2 * gram[0, 1] == pytest.approx(1 / 0.3)
    reduced = _aggregate_lines_line_equivalent(raw)
    np.testing.assert_allclose(reduced["x_eq"], [1 / 0.3])


def test_location_aggregation_uses_metres_and_combines_bundles_once():
    raw = lines()
    buses = pd.DataFrame({"bus_id": ["u", "v"], "lat": [50, 50.1], "lon": [8, 8]})
    length_m = float(_haversine_array([50], [8], [50.1], [8])[0] * 1000)
    output = _aggregate_lines_location_based(raw, buses).iloc[0]
    assert output.length == pytest.approx(length_m)
    assert output.x_eq == pytest.approx((1 / 0.3) * length_m / 10000)
    assert output.b == pytest.approx(0.003 * length_m / 10000)


def test_tyndp_templates_recover_per_circuit_parameters_from_bundle_data():
    template = build_line_parameter_templates(lines()).iloc[0]
    assert template.template_x_per_km_median == pytest.approx(0.001)
    assert template.template_b_per_km_median == pytest.approx(1e-7)
