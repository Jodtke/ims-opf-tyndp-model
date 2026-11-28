from types import SimpleNamespace

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from visualisation import build_historical_maintenance_comparison_figures as figures


def test_defaults_select_retained_paper_results(monkeypatch):
    monkeypatch.delenv(figures.MIP_WORKFLOW_ENV, raising=False)
    args = figures.parse_args([])
    assert tuple(args.profiles) == ("w17_w16",)
    assert tuple(args.guards) == ("eg",)
    assert tuple(args.families) == ("n128", "n256")
    assert args.mip_workflow == "paper-cost"


def test_discovery_passes_selection_without_searching_other_cases(monkeypatch):
    specs = {"actual2025": object(), "tyndp2024": object()}
    calls = []
    monkeypatch.setattr(figures, "dataset_specs", lambda: specs)

    def discover(spec, profile, **kwargs):
        calls.append((spec, profile, kwargs))
        return [SimpleNamespace(family="n256")]

    monkeypatch.setattr(figures, "discover_runs", discover)
    records = figures.model_records(
        allow_missing=False, profiles=("w17_w16",), guards=("eg",), families=("n256",),
    )
    assert len(records) == 2
    assert calls == [
        (spec, "w17_w16", {"strict": True, "guards": ("eg",), "families": ("n256",)})
        for spec in specs.values()
    ]


def test_seasonal_history_uses_nine_complete_years():
    historical = pd.DataFrame([
        {
            "calendar_year": year, "calendar_week": week,
            "country": "FR", "fuel_code": "B04",
            "maintenance_mw": 10.0, "installed_capacity_mw": 100.0,
        }
        for year in range(2016, 2026)
        for week in range(1, 53)
    ])
    seasonal = figures.add_profile_week(historical, "w17_w16")
    assert len(seasonal) == 9 * 52
    assert set(seasonal["historical_profile_year"]) == set(range(2016, 2025))
    first = seasonal.iloc[0]
    last = seasonal.iloc[-1]
    assert (first["calendar_year"], first["calendar_week"], first["week"]) == (2016, 17, 1)
    assert (last["calendar_year"], last["calendar_week"], last["week"]) == (2025, 16, 52)
    for table in figures.aggregate_historical_profiles(historical, profiles=("w17_w16",)):
        assert set(table["profile"]) == {"w17_w16"}
        assert set(table["historical_years"]) == {9}


def comparison_tables():
    history = pd.DataFrame([
        {"profile": "w17_w16", "week": week, "country": "FR", "thermal_available_rel": 0.9}
        for week in range(1, 53)
    ])
    model = pd.DataFrame([
        {
            **row, "target_year": 2025, "guard": "eg", "model_label": label,
        }
        for row in history.to_dict("records")
        for label in ("n128-MIP", "n256-MIP")
    ])
    return model, history


@pytest.mark.parametrize("historical_label", ["Historical maintenance", "Historical planned"])
def test_system_legend_matches_the_plotted_series(tmp_path, monkeypatch, historical_label):
    saved = []
    monkeypatch.setattr(figures, "save_figure", lambda figure, *args, **kwargs: saved.append(figure))
    model, history = comparison_tables()
    figures.plot_system_availability(
        model, history, historical_label=historical_label, guard="eg",
        output_stem=tmp_path / "system", formats=("svg",), dpi=72,
    )
    try:
        labels = [text.get_text() for text in saved[0].legends[0].get_texts()]
        assert labels == ["n128-MIP", "n256-MIP", historical_label]
        expected_colours = [figures.MODEL_COLOURS[label] for label in labels[:2]] + [to_hex(figures.HISTORICAL_COLOUR)]
        for lines in (saved[0].axes[0].lines, saved[0].legends[0].get_lines()):
            assert [to_hex(line.get_color()) for line in lines] == expected_colours
    finally:
        plt.close("all")


def test_country_heatmap_includes_k256_without_absent_ed_panel(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(figures, "save_figure", lambda figure, *args, **kwargs: saved.append(figure))
    model, history = comparison_tables()
    figures.plot_country_availability_heatmaps(
        model, history, historical_label="Historical maintenance", guard="eg",
        output_stem=tmp_path / "country", formats=("svg",), dpi=72,
    )
    try:
        assert [axis.get_title() for axis in saved[0].axes[:3]] == [
            "n128-MIP", "n256-MIP", "Historical maintenance",
        ]
        assert len(saved[0].axes) == 4  # Three actual comparisons and their colour bar.
    finally:
        plt.close("all")


def test_fuel_outages_wrap_history_and_model_years_in_reading_order(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(figures, "save_figure", lambda figure, *args, **kwargs: saved.append(figure))
    model, history = comparison_tables()
    history = history.assign(fuel_code="B04", maintenance_mw=1_000)
    model = pd.concat([
        model.assign(target_year=year, fuel_code="B04", maintenance_mw=mw)
        for year, mw in ((2025, 2_000), (2030, 3_000), (2040, 4_000))
    ])
    figures.plot_capacity_in_maintenance_by_fuel(
        model, history, historical_label="Historical planned", model_labels=("n256-MIP",),
        guard="eg", output_stem=tmp_path / "fuel", formats=("pdf",), dpi=72,
    )
    figure, = saved
    try:
        assert [axis.get_title() for axis in figure.axes] == [
            "Historical planned", "2025", "2030", "2040",
        ]
        for i, axis in enumerate(figure.axes):
            spec = axis.get_subplotspec()
            assert (spec.get_gridspec().nrows, spec.get_gridspec().ncols) == (2, 2)
            assert (spec.rowspan.start, spec.colspan.start) == divmod(i, 2)
            assert axis.get_ylim() == figure.axes[0].get_ylim()
            assert [bar.get_height() for bar in axis.containers[0]] == [i + 1] * 52
        assert [text.get_text() for text in figure.legends[0].get_texts()] == ["Gas"]
    finally:
        plt.close(figure)


def test_repeated_year_facets_identify_methods_in_reading_order(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(figures, "save_figure", lambda figure, *args, **kwargs: saved.append(figure))
    model, history = comparison_tables()
    model = model.loc[model.model_label.eq("n128-MIP")].assign(fuel_code="B04", maintenance_mw=1000)
    figures.plot_capacity_in_maintenance_by_fuel(
        pd.concat([model, model.assign(model_label="n128-Heur", maintenance_mw=2000)]),
        history.assign(fuel_code="B04", maintenance_mw=500), historical_label="Historical planned",
        model_labels=("n128-MIP", "n128-Heur"), guard="eg", output_stem=tmp_path / "mixed",
        formats=("svg",), dpi=72,
    )
    figure, = saved
    try:
        assert [axis.get_title() for axis in figure.axes] == ["Historical planned", "2025", "2025"]
        assert any("n128-MIP then n128-Heur" in text.get_text() for text in figure.texts)
        assert [axis.containers[0][0].get_height() for axis in figure.axes] == [0.5, 1.0, 2.0]
    finally:
        plt.close(figure)
