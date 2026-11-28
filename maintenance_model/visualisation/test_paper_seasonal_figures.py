"""Regression checks for retained seasonal CEP schedules and country plots."""


import matplotlib.pyplot as plt
import pandas as pd
import pytest

from visualisation import build_modular_publication_figures as builder
from visualisation import publication_metrics as metrics
from visualisation import publication_plots as plots
from visualisation.publication_data import RunRecord


@pytest.mark.parametrize("profiles", [("w17_w16",), ("jan_dec", "w17_w16")])
def test_2025_exports_separate_ens_maps_and_combined_tables_only_for_multiple_profiles(tmp_path, monkeypatch, profiles):
    spec = builder.DatasetSpec("actual2025", "Actual 2025", tmp_path, (2025,), "", tmp_path / "results")
    empty = pd.DataFrame()
    builds = []
    for profile in profiles:
        country = pd.DataFrame([dict(profile=profile, guard="eg", target_year=2025, method="mip",
                                     model_label="n128-MIP", country="DE", week=1, expected_ens_gwh_week=0.1)])
        builds.append(builder.ProfileBuild(
            profile=profile, output_root=tmp_path / profile, ens=metrics.EnsTables(empty, empty, country, empty, empty),
            capacity=empty, country_thermal_availability=empty, thermal_unit_maintenance=empty,
            transmission_maintenance=empty, runtime=empty, transmission=empty, transmission_type=empty,
            capacity_stress=empty,
        ))
    for other_plot in ("plot_runtime", "plot_annual_ens_boxplot", "plot_country_thermal_availability_heatmaps",
                       "plot_ens_vs_joint_capacity_stress"):
        monkeypatch.setattr(builder, other_plot, lambda *args, **kwargs: None)
    builder.render_cross_profile_figures(spec, builds, output_name=".", formats=("svg",), dpi=72)
    names = {p.stem for p in (tmp_path / "figures").glob("*.svg")}
    expected = {"country_ens_expected_eg"}
    if len(profiles) > 1:
        expected.update({"country_ens_expected_eg_apr_apr", "country_ens_expected_eg_jan_dec"})
    assert names == expected
    assert (tmp_path / "tables/ens_country_week_expected.csv").exists() == (len(profiles) > 1)


def unit_events(capacities=(100.0, 0.0)):
    return pd.DataFrame([
        dict(unit_id=f"unit-{i}", fuel="B04", tech="CCGT", country="DE",
             installed_capacity=capacity, week_start=1, revision_type="standard",
             revision_dur=2)
        for i, capacity in enumerate(capacities)
    ])


def test_cep_zero_expansion_units_are_not_drawn(monkeypatch, tmp_path):
    record = RunRecord("tyndp2024", "w17_w16", 2030, "n128", "mip", "eg",
                       "n128-MIP", "test", tmp_path, "linemaint")
    monkeypatch.setattr(metrics, "read_semicolon", lambda *a, **k: unit_events())
    events = metrics.load_thermal_unit_maintenance_events([record])
    assert events["unit_id"].tolist() == ["unit-0"]
    matrix = metrics.thermal_unit_maintenance_matrix(events, ["unit-0"])
    assert matrix.sum() == 200.0
    seen = []
    def capture(figure, *a, **k):
        seen.append(figure)
    monkeypatch.setattr(plots, "save_figure", capture)
    plots.plot_thermal_unit_maintenance_gantt(events, output_stem=tmp_path / "gantt",
                                            formats=("pdf",), dpi=80)
    assert len(seen) == 1
    assert seen[0].axes[0].get_title() == ""
    plt.close("all")
    monkeypatch.setattr(metrics, "read_semicolon", lambda *a, **k: unit_events((-1.0,)))
    with pytest.raises(ValueError, match="Invalid unit-level"):
        metrics.load_thermal_unit_maintenance_events([record])


@pytest.mark.parametrize("plotter", [plots.plot_country_ens_heatmaps,
                                     plots.plot_country_thermal_availability_heatmaps])
def test_country_heatmaps_omit_absent_ed_panels(monkeypatch, tmp_path, plotter):
    data = pd.DataFrame([dict(
        dataset="actual2025", family=family, method=method, model_label=f"{family}-{suffix}",
        profile="w17_w16", target_year=2025, guard="eg", country="DE", week=week,
        expected_ens_gwh_week=0.1, thermal_available_rel=0.9,
    ) for family in ("n128", "n256") for method, suffix in (("heur", "Heur"), ("mip", "MIP"))
       for week in range(1, 53)])
    figures = []
    monkeypatch.setattr(plots, "save_figure", lambda figure, *a, **k: figures.append(figure))
    plotter(data, guard="eg", output_stem=tmp_path / "countries", formats=("pdf",), dpi=80)
    titles = [axis.get_title() for axis in figures[0].axes if axis.images]
    assert titles == ["n128-Heur", "n256-Heur", "n128-MIP", "n256-MIP"]
    row_labels = [text.get_text() for axis in figures[0].axes if axis.images for text in axis.texts]
    assert row_labels == ["2025", "2025"]
    figures[0].canvas.draw()
    renderer = figures[0].canvas.get_renderer()
    colorbar_left = figures[0].axes[-1].get_window_extent(renderer).x0
    assert all(text.get_window_extent(renderer).x1 < colorbar_left
               for axis in figures[0].axes[:-1] for text in axis.texts)
    plt.close("all")


def test_single_seasonal_profile_country_transmission_plots(monkeypatch, tmp_path):
    events = pd.DataFrame([dict(
        profile="w17_w16", element_key="AC|line-1", element_id="line-1",
        element_type="AC", asset_class="Internal AC", country="DE",
        counterpart_country="DE", installed_capacity_mw=1000.0, parallel_total=2,
        week_start=1, week_end=2, maintained_capacity_share=0.5,
    )])
    rendered = []
    monkeypatch.setattr(plots, "save_figure", lambda figure, *a, **k: rendered.append(figure))
    plots.plot_country_tms_corridor_heatmap(events, output_stem=tmp_path / "corridor",
                                          formats=("pdf",), dpi=80)
    weekly = pd.DataFrame([dict(profile="w17_w16", week=w, asset_class="Internal AC",
                                maintained_capacity_gw=0.5 if w <= 2 else 0.0)
                           for w in range(1, 53)])
    plots.plot_country_tms_unavailable_capacity(weekly, output_stem=tmp_path / "capacity",
                                              formats=("pdf",), dpi=80)
    assert len(rendered) == 2
    plt.close("all")


@pytest.mark.parametrize("plotter", [plots.plot_runtime, plots.plot_annual_ens_boxplot,
                                     plots.plot_combined_annual_ens_boxplot])
def test_result_axes_omit_absent_ed_models(monkeypatch, tmp_path, plotter):
    data = pd.DataFrame([dict(
        model_label=label, profile="w17_w16", target_year=2025, guard="eg",
        method="heur" if "Heur" in label else "mip", annual_ens_gwh=1.0,
        accounted_runtime_min=10.0, heuristic_schedule_runtime_min=1.0,
        heuristic_prerun_runtime_min=1.0, optimization_runtime_without_n1_min=9.0,
    ) for label in ("n128-Heur", "n128-MIP", "n256-Heur", "n256-MIP")])
    figures = []
    monkeypatch.setattr(plots, "save_figure", lambda figure, *a, **k: figures.append(figure))
    plotter(data, guard="eg", output_stem=tmp_path / "comparison", formats=("pdf",), dpi=80)
    assert [tick.get_text() for tick in figures[0].axes[0].get_xticklabels()] == data["model_label"].tolist()
    plt.close("all")
