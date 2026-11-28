from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import build_modular_publication_figures as figures
import pandas as pd
import pytest

from visualisation import publication_metrics as metrics


def record(root: Path, guard: str = "eg", method: str = "mip") -> figures.RunRecord:
    name = (
        f"k128_k07_mip_ens_seqgms_fixedtms_{guard}"
        if method == "mip" else "k128_k07_heur_sched"
    )
    return figures.RunRecord(
        "tyndp2024", "jan_dec", 2030, "n128", method, guard,
        figures.model_label("n128", method), name, root / name, "linemaint",
    )


def test_discovery_follows_the_canonical_matrix_runner_layout(tmp_path):
    spec = figures.DatasetSpec("tyndp2024", "TYNDP", tmp_path / "figures", (2030,), "k07", tmp_path / "results")
    assert figures.scenario_directory(spec, "w17_w16", 2030, "n128") == tmp_path / "results/paper128/2030/w17_w16"
    assert figures.scenario_directory(spec, "w17_w16", 2030, "n256") == tmp_path / "results/paper256/2030/w17_w16"


def test_default_workflow_selects_final_tms_stage(tmp_path):
    spec = figures.DatasetSpec("tyndp2024", "TYNDP", tmp_path, (2030,), "k07", tmp_path / "results")
    assert figures.modular_run_name(spec, family="n128", method="mip", guard="eg") == (
        "k128_k07_lsb_cost_gmstms_seqtms_fixedgms_export_guard"
    )
    fixed_tms = replace(spec, mip_workflow="fixedtms")
    assert figures.modular_run_name(fixed_tms, family="n128", method="mip", guard="ng") == (
        "k128_k07_mip_ens_fixedtms_ng"
    )
    assert figures.modular_run_name(fixed_tms, family="ed", method="mip", guard="ng") == (
        "nat_la_k07_mip_ens_ng"
    )


def test_sequential_runtime_includes_both_stages_and_heuristic_once(tmp_path, monkeypatch):
    heuristic = record(tmp_path, method="heur")
    final = record(tmp_path)
    monkeypatch.setattr(metrics, "heuristic_schedule_runtime", lambda _: 10.0)
    monkeypatch.setattr(metrics, "run_uses_heuristic_warm_start", lambda _: False)
    monkeypatch.setattr(
        metrics, "mip_runtime_without_n1",
        lambda path: (2.0, 20.0, 200.0) if "_seqtms_" in path.name else (3.0, 30.0, 300.0),
    )
    runtime = figures.load_runtime_data([heuristic, final]).set_index("method")
    assert runtime.loc["mip", "optimization_runtime_without_n1_s"] == 55.0
    assert runtime.loc["mip", "accounted_runtime_s"] == 65.0
    assert runtime.loc["mip", "n1_runtime_excluded_s"] == 500.0
    assert runtime.loc["heur", "accounted_runtime_s"] == 10.0


def test_stress_uses_optimized_tms_with_matching_export_guard(tmp_path):
    capacity, ens, transmission = [], [], []
    for guard, share in (("eg", 0.9), ("ng", 0.6)):
        metadata = figures.metadata_columns(record(tmp_path, guard))
        capacity.append({
            **metadata, "week": 1, "thermal_available_mw": 80.0,
            "thermal_installed_mw": 100.0, "thermal_available_rel": 0.8,
        })
        ens.append({**metadata, "week": 1, "expected_ens_mw": 10.0, "expected_ens_gwh_week": 0.01})
        transmission.append({
            **metadata, "week": 1, "full_capacity_mw": 100.0,
            "available_capacity_mw": share * 100.0,
            "unavailable_capacity_mw": (1 - share) * 100.0, "available_share": share,
        })
    heuristic = {
        **transmission[0], **figures.metadata_columns(record(tmp_path, method="heur")),
        "available_share": 0.1,
    }
    transmission.insert(0, heuristic)
    frame = pd.DataFrame(transmission)
    result = figures.build_ens_joint_capacity_stress(
        pd.DataFrame(capacity), frame, pd.DataFrame(ens),
    ).set_index("guard")
    assert result.loc["eg", "transmission_unavailable_rel"] == pytest.approx(0.1)
    assert result.loc["ng", "transmission_unavailable_rel"] == pytest.approx(0.4)
    assert set(result["transmission_stress_basis"]) == {"optimized_tms"}
    expanded = figures.expand_guard_invariant_transmission(frame)
    assert len(expanded) == len(frame)
    pd.testing.assert_series_equal(expanded["available_share"], frame["available_share"])


def test_combined_weekly_ens_uses_one_y_scale_per_profile(tmp_path, monkeypatch):
    rows = []
    for profile, value in (("jan_dec", 100.0), ("w17_w16", 1.0)):
        for year in (2025, 2030, 2040):
            run = replace(record(tmp_path, guard="ng"), profile=profile, target_year=year)
            rows.append(
                {
                    **figures.metadata_columns(run),
                    "week": 1,
                    "expected_ens_gwh_week": value,
                }
            )

    def check_limits(figure, *_args, **_kwargs):
        limits = [axis.get_ylim() for axis in figure.axes]
        assert len(limits) == 6
        assert all(limit == pytest.approx(limits[0]) for limit in limits[:3])
        assert all(limit == pytest.approx(limits[3]) for limit in limits[3:])
        assert limits[0][1] > 50 * limits[3][1]
        figures.plt.close(figure)

    monkeypatch.setattr(figures, "save_figure", check_limits)
    figures.plot_combined_weekly_metric(
        pd.DataFrame(rows),
        value_column="expected_ens_gwh_week",
        guard="ng",
        output_stem=tmp_path / "weekly_ens",
        formats=("pdf",),
        dpi=100,
        model_labels=("n128-MIP",),
        metric_kind="ens",
        share_y_by_profile=True,
    )


@pytest.mark.parametrize("kind", ("ens", "thermal"))
def test_country_labels_fit_country_rows(tmp_path, monkeypatch, kind):
    rows = []
    for year in (2030, 2040):
        for method in ("heur", "mip"):
            metadata = figures.metadata_columns(replace(record(tmp_path, method=method), target_year=year))
            for country in range(32):
                rows.append({
                    **metadata, "country": f"C{country:02}", "week": 1,
                    "expected_ens_mw": 10.0, "expected_ens_gwh_week": 0.01,
                    "thermal_available_rel": 0.9,
                })

    def check_labels(figure, *_args, **_kwargs):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        labels = figure.axes[0].get_yticklabels()
        boxes = sorted((label.get_window_extent(renderer) for label in labels), key=lambda box: box.y0)
        assert len(boxes) == 32
        assert all(lower.y1 <= upper.y0 for lower, upper in pairwise(boxes))
        figures.plt.close(figure)

    monkeypatch.setattr(figures, "save_figure", check_labels)
    plot = (
        figures.plot_country_ens_heatmaps if kind == "ens"
        else figures.plot_country_thermal_availability_heatmaps
    )
    plot(
        pd.DataFrame(rows), guard="eg", output_stem=tmp_path / "country",
        formats=("pdf",), dpi=100,
    )


def test_ens_uses_only_peak_hours_and_unpacks_weather_year(tmp_path):
    """Large shortfalls in off-peak blocks must not change the reported peak-hour ENS."""
    run = record(tmp_path)
    run = replace(run, run_dir=tmp_path, run_name="cost_lb3_run")
    (tmp_path / "opf_load_block_scenarios.csv").write_text(
        "scenario;weather_year;block\n200101;2001;1\n200102;2001;2\n200103;2001;3\n",
        encoding="utf-8",
    )
    figures.output_file(run, "resource_adequacy").write_text(
        "year;country;week;weather_weight;ens_mw\n"
        "200101;FR;1;1;1000\n200102;FR;1;0;5000\n200103;FR;1;0;6000\n",
        encoding="utf-8",
    )
    actual = metrics.load_ens_data([run])
    assert actual.annual_by_weather_year["year"].tolist() == [2001]
    assert actual.annual_by_weather_year["annual_ens_gwh"].tolist() == [1.0]
    assert actual.weekly_expected["expected_ens_gwh_week"].tolist() == [1.0]
