"""Publication labels must remain legible for the retained paper-only panels."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from visualisation import publication_plots as plots
from visualisation.publication_style import annotate_year_facet, configure_matplotlib, position_shared_axis_titles


@pytest.fixture
def publication_style():
    with plt.rc_context():
        configure_matplotlib()
        yield


def test_year_facet_and_shared_titles_clear_visible_tick_labels():
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.set_yticks([0, 1], ["0", "10,000"])
    axis.set_xticks([0, 1], ["W17", "W16"])
    annotate_year_facet(axis, "2040")
    xl = figure.supxlabel("ISO week")
    yl = figure.supylabel("Capacity")
    position_shared_axis_titles(figure)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    gap = renderer.points_to_pixels(3)
    assert axis.texts[0].get_fontweight() == "bold"
    assert axis.texts[0].get_fontsize() == 11.5
    assert axis.xaxis.get_tightbbox(renderer).y0 - xl.get_window_extent(renderer).y1 == pytest.approx(gap)
    assert axis.yaxis.get_tightbbox(renderer).x0 - yl.get_window_extent(renderer).x1 == pytest.approx(gap)
    plt.close(figure)


@pytest.mark.parametrize("years,guard", [((2025,), None), ((2030, 2040), "eg")])
@pytest.mark.parametrize("plotter", [plots.plot_weekly_capacity,
                                     plots.plot_combined_weekly_metric,
                                     plots.plot_expected_weekly_ens,
                                     plots.plot_transmission_overall])
def test_shared_legend_stays_above_panel_titles(publication_style, monkeypatch, tmp_path, years, guard, plotter):
    data = pd.DataFrame([
        dict(profile="w17_w16", target_year=year, guard="eg", model_label=model,
             method="heur" if model.endswith("-Heur") else "mip", week=week,
             thermal_available_rel=0.8 + week * 0.002, available_share=0.95,
             expected_ens_gwh_week=week * 0.1)
        for year in years
        for model in ("n128-Heur", "n128-MIP", "n256-Heur", "n256-MIP")
        for week in range(1, 53)
    ])
    figures = []
    monkeypatch.setattr(plots, "save_figure", lambda figure, *a, **k: figures.append(figure))
    kwargs = dict(output_stem=tmp_path / "weekly", formats=("pdf",), dpi=100)
    if plotter is not plots.plot_transmission_overall:
        kwargs["guard"] = guard
    if plotter in (plots.plot_weekly_capacity, plots.plot_combined_weekly_metric):
        kwargs["value_column"] = "thermal_available_rel"
    if plotter is plots.plot_combined_weekly_metric:
        kwargs["metric_kind"] = "percent"
    plotter(data, **kwargs)
    figure = figures[0]
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    legend = figure.legends[0].get_window_extent(renderer)
    assert all(axis.title.get_window_extent(renderer).y1 < legend.y0 for axis in figure.axes)
    text_y = [text.get_window_extent(renderer).y0 for text in figure.legends[0].texts]
    assert max(text_y) - min(text_y) < 1.0
    assert legend.x0 >= 0 and legend.x1 <= figure.bbox.x1
    plt.close(figure)


@pytest.mark.parametrize("years,guard", [((2025,), None), ((2030, 2040), "eg")])
def test_capacity_stress_labels_do_not_overlap(publication_style, monkeypatch, tmp_path, years, guard):
    data = pd.DataFrame([
        dict(profile="w17_w16", target_year=year, guard="eg", model_label=model,
             thermal_unavailable_rel=0.025 * week, transmission_unavailable_rel=0.0031 * week,
             expected_ens_gwh_week=0.1 * week)
        for year in years for model in ("n128-MIP", "n256-MIP") for week in range(1, 11)
    ])
    figures = []
    monkeypatch.setattr(plots, "save_figure", lambda figure, *a, **k: figures.append(figure))
    plots.plot_ens_vs_joint_capacity_stress(data, guard=guard, output_stem=tmp_path / "stress",
                                          formats=("pdf",), dpi=100)
    figure = figures[0]
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    legend = figure.legends[0].get_window_extent(renderer)
    xlabel = figure._supxlabel.get_window_extent(renderer)
    ylabel = figure._supylabel.get_window_extent(renderer)
    for axis in figure.axes[:-1]:
        assert not legend.overlaps(axis.title.get_window_extent(renderer))
        for label in axis.get_xticklabels():
            assert not xlabel.overlaps(label.get_window_extent(renderer))
        for label in axis.get_yticklabels():
            assert not ylabel.overlaps(label.get_window_extent(renderer))
        y_labels = [label.get_text() for label in axis.get_yticklabels()]
        assert len(y_labels) == len(set(y_labels))
    plt.close(figure)


@pytest.mark.parametrize("profiles", [("w17_w16",), ("jan_dec", "w17_w16")])
def test_combined_annual_profile_labels_only_for_comparison(publication_style, monkeypatch, tmp_path, profiles):
    data = pd.DataFrame([
        dict(profile=profile, target_year=year, guard="eg", model_label=model,
             annual_ens_gwh=value)
        for profile in profiles for year in (2025, 2030, 2040)
        for model in ("n128-Heur", "n128-MIP", "n256-Heur", "n256-MIP")
        for value in (0.0, 1.0, 20.0, 400.0)
    ])
    figures = []
    monkeypatch.setattr(plots, "save_figure", lambda figure, *a, **k: figures.append(figure))
    plots.plot_combined_annual_ens_boxplot(data, guard="eg", output_stem=tmp_path / "annual",
                                         formats=("pdf",), dpi=100)
    figure = figures[0]
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    annotations = [text for axis in figure.axes for text in axis.texts if text.get_text()]
    assert bool(annotations) == (len(profiles) > 1)
    assert all(text.get_window_extent(renderer).x1 < figure.bbox.x1 for text in annotations)
    plt.close(figure)
