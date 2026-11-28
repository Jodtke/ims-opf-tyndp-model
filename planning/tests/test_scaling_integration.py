from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
pytest.importorskip("gurobipy")

from planning import solve as solver
from planning.common import DEFAULTS, load_settings
from planning.inputs import Carryover
from planning.run_cep import next_carryover, write_results
from planning.tests.test_solver_scaling import complete_inputs


def test_two_weather_years_impedance_iterations_exports_and_carryover(tmp_path, monkeypatch):
    original_class = solver.CEPModel
    models = []

    class RecordedModel(original_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            models.append(self)

    monkeypatch.setattr(solver, "CEPModel", RecordedModel)
    x = complete_inputs()
    x.weather_years = [1989, 2015]
    x.year_weights = np.array([.7, .3])
    for name in ("load", "res_cf", "exo_avail", "exo_cost", "hydro_inflow", "dsr_avail"):
        a = getattr(x, name)
        setattr(x, name, np.concatenate([a, a], axis=1))
    # Different demand gives the weather weights a substantive role.
    x.load[:, x.blocks_per_year:] *= .9
    x.h2_demand_week = np.concatenate([x.h2_demand_week, x.h2_demand_week], axis=0)
    x.h2_demand_block = np.concatenate([x.h2_demand_block, x.h2_demand_block], axis=0)
    x.validate()
    settings = deepcopy(DEFAULTS)
    settings["network"]["impedance_iterations"] = {"min": 2, "max": 2, "tolerance": 0.}
    settings["solver"] = {"OutputFlag": 0, "Method": 1}
    results = {}
    try:
        for mode in ("native", "gw_gwh"):
            settings["numerics"]["unit_system"] = mode
            results[mode] = solver.solve_horizon(deepcopy(x), settings)
        native, scaled = results["native"], results["gw_gwh"]
        assert len(native.iterations) == len(scaled.iterations) == 2
        np.testing.assert_allclose(
            [it["objective"] for it in native.iterations],
            [it["objective"] for it in scaled.iterations], rtol=2e-8, atol=.02,
        )
        np.testing.assert_allclose(
            [it["max_susceptance_change"] for it in native.iterations],
            [it["max_susceptance_change"] for it in scaled.iterations], rtol=1e-6, atol=1e-6,
        )
        assert scaled.objective["objective_eur"] == pytest.approx(native.objective["objective_eur"], rel=2e-8)
        assert scaled.objective["solver_unit_system"] == "gw_gwh"
        assert scaled.objective["solver_objective"] * 1e6 == pytest.approx(scaled.objective["objective_eur"])
        np.testing.assert_allclose(scaled.bus_prices.mean_price_eur_per_mwh, native.bus_prices.mean_price_eur_per_mwh, rtol=1e-6, atol=1e-6)
        assert scaled.res.optimal_mw.sum() == pytest.approx(200.)
        assert scaled.lines.s_opt_mw.iloc[0] >= 50. - 1e-6
        np.testing.assert_allclose(scaled.summary.load_twh, native.summary.load_twh)

        cells = pd.DataFrame({"cell_id": scaled.res.res_id, "added_mw": scaled.res.added_mw})
        write_results(tmp_path / "results", scaled, cells)
        objective = json.loads((tmp_path / "results" / "objective.json").read_text())
        assert objective["objective_eur"] == pytest.approx(native.objective["objective_eur"], rel=2e-8)
        exported = pd.read_csv(tmp_path / "results" / "res_classes.csv")
        assert exported.optimal_mw.sum() == pytest.approx(200.)
        context = SimpleNamespace(bus_map=pd.DataFrame({"bus_id_red": ["A", "B"], "bus_id": ["rawA", "rawB"]}))
        carry = next_carryover(Carryover(), context, scaled, cells)
        assert carry.res_cells.added_mw.sum() == pytest.approx(scaled.res.added_mw.clip(lower=0).sum())
        assert carry.gas_raw.added_mw.sum() == pytest.approx(scaled.gas.added_mw.clip(lower=0).sum())
        assert carry.bess_raw.added_mw.sum() == pytest.approx(scaled.bess.added_mw.clip(lower=0).sum())
        assert carry.line_raw.added_mw.sum() == pytest.approx((scaled.lines.s_opt_mw - scaled.lines.s_nom_mw).clip(lower=0).sum())
        assert carry.synthetic_inertia_mws["CESA"] == pytest.approx(scaled.synthetic_inertia.si_optimal_mws.iloc[0])
    finally:
        for model in models:
            model.model.dispose()


def test_repository_config_opts_in_and_legacy_config_keeps_native(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    assert load_settings(repo / "planning/configs/cep_maintenance_paper_k128.yaml")["numerics"]["unit_system"] == "gw_gwh"
    old = tmp_path / "old.yaml"
    old.write_text("project_root: project\ndata_root: data\n", encoding="utf-8")
    assert load_settings(old)["numerics"]["unit_system"] == "native"
    old.write_text("project_root: project\ndata_root: data\nnumerics: {unit_system: typo}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="scaling"):
        load_settings(old)


@pytest.mark.parametrize("mode", ["native", "gw_gwh"])
@pytest.mark.parametrize("weeks,target_year", [(1, None), (53, 2030), (54, 2040)])
def test_summary_uses_actual_hydrogen_week_count(mode, weeks, target_year):
    from planning.common import block_week

    x = complete_inputs()
    if target_year is None:
        x.block_week = np.ones(x.blocks_per_year, dtype=int)
    else:
        # Real target-year calendar, including partial first/last weeks. Keep
        # eight sample blocks so this is an extraction regression, not a full solve.
        calendar = block_week(3, target_year)
        assert len(calendar) == 2920
        assert calendar.max() == weeks
        positions = np.linspace(0, len(calendar) - 1, x.blocks_per_year, dtype=int)
        x.block_week = calendar[positions]
        x.block_hours = 3
        x.target_year = target_year
    x.h2_demand_week = np.zeros((len(x.weather_years), weeks))
    for step, week in enumerate(x.block_week):
        x.h2_demand_week[0, week - 1] += x.h2_demand_block[0, step]
    model = solver.CEPModel(x, {"OutputFlag": 0, "Method": 1}, scaling=mode).build()
    try:
        assert model.optimize() == 2
        result = solver.extract_results(model, x, {})
        assert len(result.h2_weeks) == weeks
        physical_imports = model.value("h2_import").reshape(1, weeks).sum(axis=1)
        np.testing.assert_allclose(result.summary.h2_import_twh, physical_imports / 1e6)
        assert result.h2_weeks.import_mwh.sum() == pytest.approx(physical_imports.sum())
        assert result.h2_weeks.demand_mwh.sum() == pytest.approx(x.h2_demand_block.sum())
    finally:
        model.model.dispose()
