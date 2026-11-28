from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering

from grid.clustering_methods import (
    centered_gram,
    cnm_admittance_labels,
    connected_spectral_partition,
    electrical_feature_gram,
    feature_affinity,
    gram_embedding,
    hybrid_gram,
    normalized_gram,
    ward_labels,
)
from grid.corsica import (
    CORSICA_AC,
    DEFAULT_REGIONS,
    LUCCIANA_DC,
    SACOI_LINKS,
    SARDINIA_AC,
    SARDINIA_DC,
    TUSCANY_DC,
    add_corsica,
    exclude_island_weather_cells,
    mark_fixed_islands,
)
from grid.diagnose_tyndp2020_integration import (
    classify_link_actions,
    hub_equivalent_links,
    simplify_recommendations,
)
from grid.grid_reduction import (
    _aggregate_reduced_plants,
    _apply_profile_region_aliases,
    _collapse_point_to_point_hvdc_to_ac_links,
    _prep_buses,
    _prune_unanchored_dc_leaf_branches,
    _resolve_tyndp_dataset_path,
    _transmission_linewidth,
    _transmission_segments,
    add_sync_area_to_buses,
    build_methods_for_similarity,
    filter_plants_in_operation,
    reduce_network,
    resolve_grid_settings,
    simplify_network_to_380_equivalent,
    write_scenario_manifest,
)
from grid.pipeline_config import DEFAULT_METHOD, METHODS, NON_SPECTRAL_METHODS, build_grid_config, canonical_network_case_name
from grid.radial_preprocessing import contract_radial
from grid.res_clustering_features import accumulate_hourly_grams, spatial_weights


def test_transmission_segments_sum_corridors_and_align_missing_coordinates():
    buses = pd.DataFrame({"bus_id": ["a", "b", "c"], "x": [0, 1, 2], "y": [0, 1, 2]})
    edges = pd.DataFrame(
        {
            "u": ["b", "a", "missing", "b", "c"],
            "v": ["a", "b", "a", "c", "c"],
            "s_nom": [1000, 2000, 9000, 4000, 5000],
            "circuits": [2, 3, 1, 1, 1],
        }
    )
    original = edges.copy(deep=True)
    segments, capacities = _transmission_segments(edges, buses, capacity_col="s_nom")
    np.testing.assert_array_equal(capacities, [3000, 4000])
    np.testing.assert_array_equal(segments, [[[0, 0], [1, 1]], [[1, 1], [2, 2]]])
    pd.testing.assert_frame_equal(edges, original)
    dc_edges = edges.rename(columns={"u": "bus0", "v": "bus1", "s_nom": "p_nom"})
    dc_segments, dc_caps = _transmission_segments(dc_edges, buses, capacity_col="p_nom")
    np.testing.assert_array_equal(dc_segments, segments)
    np.testing.assert_array_equal(_transmission_linewidth(dc_caps), _transmission_linewidth(capacities))
    empty, empty_caps = _transmission_segments(edges.iloc[:0], buses, capacity_col="s_nom")
    assert empty.shape == (0, 2, 2)
    assert empty_caps.shape == (0,)


@pytest.mark.parametrize("capacity", [-1, np.nan, np.inf])
def test_transmission_segments_reject_invalid_ratings(capacity):
    edges = pd.DataFrame({"u": ["a"], "v": ["b"], "s_nom": [capacity]})
    with pytest.raises(ValueError, match="Invalid transmission capacity"):
        _transmission_segments(edges, pd.DataFrame(), capacity_col="s_nom")


def test_transmission_linewidth_is_fixed_monotonic_and_finite():
    np.testing.assert_allclose(_transmission_linewidth([0, 1000, 4000, 9000]), [0.2, 0.6, 1.2, 1.8])
    assert np.isfinite(_transmission_linewidth([np.nan, np.inf, -1])).all()


@pytest.mark.parametrize("longitude_scale", [1.0, 1.7])
def test_reduced_plant_map_style_widths_and_legends(tmp_path, monkeypatch, longitude_scale):
    from matplotlib.collections import LineCollection
    from matplotlib.legend import Legend

    from grid import grid_reduction as reduction

    buses = pd.DataFrame({"bus_id": ["a", "b", "c"], "lon": [0, 1, 2], "lat": [0, 1, 2]})
    buses["lon"] = buses["lon"] * longitude_scale
    lines = pd.DataFrame({"u": ["a", "b"], "v": ["b", "c"], "s_nom": [1000, 4000]})
    links = pd.DataFrame({"bus0": ["a"], "bus1": ["c"], "p_nom": [1000]})
    plants = pd.DataFrame({"bus_id": ["a"], "Fueltype": ["Solar"], "Capacity": [2000]})
    monkeypatch.setattr(reduction.plt, "close", lambda *args: None)
    reduction.plot_plants_map(
        out_svg=tmp_path / "map.svg",
        title="",
        buses=buses,
        lines=lines,
        links=links,
        plants=plants,
        buses_are_latlon=True,
        plant_bus_col="bus_id",
        countries_path=tmp_path / "missing.geojson",
        bbox=(-0.5, 2 * longitude_scale + 0.5, -0.5, 2.5),
        scale_transmission_capacity=True,
        downsample_lines=1,
    )
    fig = reduction.plt.gcf()
    ax = fig.axes[0]
    assert ax.get_title() == ""
    assert fig.get_facecolor() == (1, 1, 1, 1)
    assert ax.get_facecolor() == (1, 1, 1, 1)
    np.testing.assert_allclose(ax.get_xlim(), [-0.5, 2 * longitude_scale + 0.5])
    np.testing.assert_allclose(ax.get_ylim(), [-0.5, 2.5])
    branches = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert len(branches) == 2
    # Seeded sampling selects b-c; its 4 GW rating must travel with the geometry.
    np.testing.assert_allclose(branches[0].get_segments(), [[[longitude_scale, 1], [2 * longitude_scale, 2]]])
    np.testing.assert_allclose(branches[0].get_linewidths(), [1.2])
    np.testing.assert_allclose(branches[1].get_linewidths(), [0.6])
    legends = {a.get_title().get_text(): a for a in ax.get_children() if isinstance(a, Legend)}
    assert set(legends) == {"Grid elements", "Generation / Storage", "Generation capacity", "Transmission capacity"}
    fig.canvas.draw()
    boxes = [
        legends[name].get_window_extent() for name in ("Grid elements", "Generation capacity", "Transmission capacity")
    ]
    assert all(left.x1 < right.x0 for left, right in zip(boxes, boxes[1:]))
    np.testing.assert_allclose(
        [(right.x0 - left.x1) * 72 / fig.dpi for left, right in zip(boxes, boxes[1:])],
        [8.0, 8.0],
    )
    np.testing.assert_allclose([bounds.y1 for bounds in boxes], boxes[0].y1)
    assert boxes[-1].x1 < fig.bbox.x1
    assert boxes[0].x0 == pytest.approx(ax.get_window_extent().x0)
    assert (ax.get_window_extent().y0 - boxes[0].y1) * 72 / fig.dpi == pytest.approx(8.0)
    assert all(bounds.y0 > 0 for bounds in boxes)
    fuel_box = legends["Generation / Storage"].get_window_extent()
    assert fuel_box.x0 > ax.get_window_extent().x0
    assert fuel_box.x1 < ax.get_window_extent().x1
    assert fuel_box.y1 < min(bounds.y1 for bounds in boxes)
    assert fuel_box.y0 >= 0
    assert not any(fuel_box.overlaps(bounds) for bounds in boxes)
    assert (fuel_box.x0 + fuel_box.x1) / 2 == pytest.approx(
        (boxes[-1].x1 + 16 * fig.dpi / 72 + ax.get_window_extent().x1) / 2
    )
    assert (tmp_path / "map.svg").read_text(encoding="utf-8").count("<!-- Transmission capacity -->") == 1
    assert (tmp_path / "map.svg").read_text(encoding="utf-8").count("<!-- Generation capacity -->") == 1
    monkeypatch.undo()
    reduction.plt.close(fig)


def test_plot_mean_load_uses_system_not_country_shares():
    from grid.grid_reduction import _allocate_plot_mean_load

    shares = pd.DataFrame({"country": ["A", "A", "B"], "bus": ["x", "y", "x"], "load_share": [0.25, 0.75, 1.0]})
    result = _allocate_plot_mean_load(shares, pd.Series({"A": 100, "B": 300}))
    np.testing.assert_allclose(result.system_load_share, [0.0625, 0.1875, 0.75])
    assert result.groupby("bus_id").mean_load_mw.sum()["x"] == 325
    with pytest.raises(ValueError, match="Missing mean load"):
        _allocate_plot_mean_load(shares, pd.Series({"A": 100}))
    with pytest.raises(ValueError, match="sum to one"):
        _allocate_plot_mean_load(shares.assign(load_share=0.5), pd.Series({"A": 100, "B": 300}))
    with pytest.raises(ValueError, match="positive modeled system load"):
        _allocate_plot_mean_load(shares, pd.Series({"A": 0, "B": 0}))


def test_historical_heatmap_requires_explicit_gb_fallback(tmp_path, monkeypatch):
    from grid.grid_reduction import _historical_plot_load_means
    from timeseries import export_tyndp2024_timeseries as timeseries

    grid_dir = tmp_path / "grid"
    grid_dir.mkdir()
    cache = grid_dir / "country_load_mean_maintenance.csv"
    pd.DataFrame({"country": ["DE", "GB", "IE"], "country_load_mean_mw": [50000, 775, 3700]}).to_csv(
        cache,
        sep=";",
        index=False,
    )
    settings = dict(
        project_root=tmp_path,
        tyndp_data_root=tmp_path,
        country_load_mean_csv=cache,
        country_weight_weather_years=[1982],
    )
    with pytest.raises(ValueError, match="Legacy 2025 weights lack mainland GB"):
        _historical_plot_load_means(settings)
    source = tmp_path / "raw/load/eraa2023/2025/eraa2023_load_UK00_2025.csv"
    source.parent.mkdir(parents=True)
    pd.DataFrame({"Zone": ["UK00"]}).to_csv(source, sep=";", index=False)
    monkeypatch.setattr(timeseries, "frame_to_cube", lambda *args, **kwargs: np.full((1, 8760), 32000.0))
    means = _historical_plot_load_means({**settings, "load_heatmap_2025_gb_eraa": True})
    assert means.to_dict() == {"DE": 50000, "NI": 775, "IE": 3700, "GB": 32000}
    assert means.attrs["mainland_gb_eraa_target_2025_fallback"]
    override = tmp_path / "complete.csv"
    pd.DataFrame({"country": ["GB", "NI"], "country_load_mean_mw": [31000, 800]}).to_csv(override, sep=";", index=False)
    means = _historical_plot_load_means({**settings, "load_heatmap_country_mean_csv": override})
    assert means.to_dict() == {"GB": 31000, "NI": 800}


def test_reduction_can_keep_original_map_when_load_weights_are_unavailable(tmp_path, monkeypatch):
    from grid import grid_reduction as reduction

    for name in ("buses", "lines", "links", "plants", "converters", "transformers"):
        pd.DataFrame({"bus_id": ["a"]}).to_csv(tmp_path / f"{name}.csv", sep=";", index=False)

    def missing_weights(*args):
        raise ValueError("Missing GB mean load")

    monkeypatch.setattr(reduction, "plant_map_load_weights", missing_weights)
    monkeypatch.setattr(reduction, "plot_plants_map", lambda **kwargs: kwargs["out_svg"].write_text("<svg/>"))
    settings = dict(
        bbox=None, countries_shapefile=None, snap_plot_positions_to_land=False, snap_plot_max_distance_km=20
    )
    with pytest.warns(UserWarning, match="Load heatmap unavailable"):
        reduction.plot_reduced_plants_maps(tmp_path, settings, allow_missing_load=True)
    assert (tmp_path / "reduced_plants_map.svg").is_file()
    assert not (tmp_path / "reduced_plants_map_load_share.svg").exists()
    with pytest.raises(ValueError, match="Missing GB mean load"):
        reduction.plot_reduced_plants_maps(tmp_path, settings)


def test_load_density_preserves_mass_on_land_and_adds_coincident_nodes():
    from grid.grid_reduction import _weighted_load_density

    axis = np.arange(-300, 301, 10)
    x, y = np.meshgrid(axis, axis)
    mask = x >= 0
    density = _weighted_load_density([[0, 0], [0, 0]], [30, 70], x, y, mask)
    single = _weighted_load_density([[0, 0]], [100], x, y, mask)
    np.testing.assert_allclose(density, single)
    assert density.sum() * 100 / 10000 == pytest.approx(100)
    assert np.all(density[~mask] == 0)
    assert density[30, 30] > density[30, 40]
    with pytest.raises(ValueError, match="coordinates or weights"):
        _weighted_load_density([[0, 0]], [-1], x, y, mask)
    with pytest.raises(ValueError, match="No land cells"):
        _weighted_load_density([[0, 0]], [1], x, y, np.zeros_like(mask))
    with pytest.raises(ValueError, match="positive and finite"):
        _weighted_load_density([[0, 0]], [1], x, y, mask, bandwidth_km=0)


@pytest.mark.parametrize("all_fuels", [False, True])
@pytest.mark.parametrize("extent", [(0, 15, 40, 55), (-12, 35, 35, 72)])
def test_heatmap_map_keeps_legends_and_adds_fixed_continuous_scale(tmp_path, monkeypatch, all_fuels, extent):
    import re
    from xml.etree import ElementTree as ET

    import geopandas as gpd
    from matplotlib.legend import Legend
    from shapely.geometry import box

    from grid import grid_reduction as reduction

    countries = tmp_path / "countries.geojson"
    gpd.GeoDataFrame(geometry=[box(5, 46, 12, 52)], crs=4326).to_file(countries, driver="GeoJSON")
    buses = pd.DataFrame({"bus_id": ["a", "b"], "lon": [7, 10], "lat": [47, 50]})
    monkeypatch.setattr(reduction.plt, "close", lambda *args: None)
    reduction.plot_plants_map(
        out_svg=tmp_path / "heatmap.svg",
        title="",
        buses=buses,
        lines=pd.DataFrame({"u": ["a"], "v": ["b"], "s_nom": [1000]}),
        plants=pd.DataFrame(
            [
                {"bus_id": "a", "Fueltype": fuel, "Capacity": 2000}
                for fuel in (reduction.FUEL_COLORS if all_fuels else ["Solar"])
            ]
        ),
        buses_are_latlon=True,
        plant_bus_col="bus_id",
        countries_path=countries,
        bbox=extent,
        scale_transmission_capacity=True,
        mean_load_mw=pd.Series({"a": 10, "b": 30}),
    )
    fig = reduction.plt.gcf()
    fig.canvas.draw()
    ax = fig.axes[0]
    mesh = next(collection for collection in ax.collections if collection.get_rasterized())
    assert mesh.norm.vmin == 0 and mesh.norm.vmax == 2
    assert mesh.cmap.name == "batlow_r"
    np.testing.assert_allclose(mesh.cmap(0.0), reduction.cmc.batlow(1.0))
    np.testing.assert_allclose(mesh.cmap(1.0), reduction.cmc.batlow(0.0))
    luminance = np.asarray(mesh.cmap(np.linspace(0, 1, 256)))[:, :3] @ [0.2126, 0.7152, 0.0722]
    assert np.all(np.diff(luminance) < 0), "Higher loads must have darker colours"
    assert mesh.get_clip_path() is not None
    colorbar = ax.child_axes[0]
    assert "Mean load density" in colorbar.get_xlabel()
    assert r"km$^2$" in colorbar.get_xlabel()
    assert "Grid elements" in {a.get_title().get_text() for a in ax.get_children() if isinstance(a, Legend)}
    np.testing.assert_allclose(ax.get_xlim(), extent[:2])
    np.testing.assert_allclose(ax.get_ylim(), extent[2:])
    map_bounds = ax.get_window_extent()
    bar_bounds = colorbar.get_window_extent()
    label = colorbar.xaxis.label
    assert colorbar.xaxis.get_label_position() == "top"
    assert label.get_fontsize() == 9
    assert label.get_verticalalignment() == "baseline"
    assert bar_bounds.y1 < label.get_window_extent().y0 < map_bounds.y0
    label_baseline = label.get_transform().transform(label.get_position())[1]
    for legend in (a for a in ax.get_children() if isinstance(a, Legend)):
        title = legend.get_title()
        if title.get_text() != "Generation / Storage":
            assert label.get_fontsize() == title.get_fontsize()
            assert label_baseline == pytest.approx(title.get_transform().transform(title.get_position())[1])
            assert (title.get_window_extent().y0 - bar_bounds.y1) * 72 / fig.dpi == pytest.approx(4.0)
    outline_bounds = colorbar.spines["outline"].get_window_extent()
    assert outline_bounds.x1 == pytest.approx(map_bounds.x1)
    assert colorbar.get_tightbbox(fig.canvas.get_renderer()).y0 > 0
    legend_boxes = [a.get_window_extent() for a in ax.get_children() if isinstance(a, Legend)]
    for i, bounds in enumerate(legend_boxes):
        assert bounds.x0 >= 0 and bounds.y0 >= 0
        assert bounds.x1 <= fig.bbox.x1 and bounds.y1 < map_bounds.y0
        assert not any(bounds.overlaps(other) for other in legend_boxes[i + 1 :])
    footer_right = max(
        a.get_window_extent().x1
        for a in ax.get_children()
        if isinstance(a, Legend) and a.get_title().get_text() != "Generation / Storage"
    )
    assert (outline_bounds.x0 - footer_right) * 72 / fig.dpi == pytest.approx(16.0)
    assert 0 < (colorbar.get_tightbbox(fig.canvas.get_renderer()).x0 - footer_right) * 72 / fig.dpi < 16
    for legend in (a for a in ax.get_children() if isinstance(a, Legend)):
        assert not colorbar.get_window_extent().overlaps(legend.get_window_extent())
        if legend.get_title().get_text() != "Generation / Storage":
            assert legend.get_window_extent().x1 < colorbar.get_tightbbox(fig.canvas.get_renderer()).x0
        else:
            bounds = legend.get_window_extent()
            assert (bounds.x0 + bounds.x1) / 2 == pytest.approx((outline_bounds.x0 + outline_bounds.x1) / 2)
            gap_points = (colorbar.get_tightbbox(fig.canvas.get_renderer()).y0 - bounds.y1) * 72 / fig.dpi
            assert gap_points >= 8.0 - 1e-6
            if extent == (-12, 35, 35, 72):
                assert gap_points <= 12.0
        if legend.get_title().get_text() == "Generation / Storage":
            texts = legend.get_texts()
            rows = {}
            for text in texts:
                bounds = text.get_window_extent()
                rows.setdefault(round(bounds.y0, 5), []).append((bounds.x0, text.get_text()))
            rows = [sorted(rows[y]) for y in sorted(rows, reverse=True)]
            assert [len(row) for row in rows] == ([9, 8] if all_fuels else [1])
            assert [label for row in rows for _, label in row] == (
                list(reduction.FUEL_COLORS) if all_fuels else ["Solar"]
            )
    svg = (tmp_path / "heatmap.svg").read_text(encoding="utf-8")
    assert "image/png;base64" in svg
    assert "<!-- Mean load density" in svg
    tree = ET.fromstring(svg, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    headings = {"Grid elements", "Generation capacity", "Transmission capacity", colorbar.get_xlabel()}
    baselines = []
    for group in tree.iter("{http://www.w3.org/2000/svg}g"):
        children = list(group)
        if len(children) >= 2 and children[0].tag is ET.Comment and children[0].text.strip() in headings:
            transform = re.fullmatch(
                r"translate\(([-\d.]+) ([-\d.]+)\) scale\(([-\d.]+) ([-\d.]+)\)",
                children[1].get("transform"),
            )
            assert transform is not None
            baselines.append(float(transform[2]))
            assert (float(transform[3]), float(transform[4])) == pytest.approx((0.09, -0.09))
    assert len(baselines) == 4
    np.testing.assert_allclose(baselines, baselines[0], atol=1e-6, rtol=0)
    monkeypatch.undo()
    reduction.plt.close(fig)


def test_network_case_name_applies_prefix_and_suffix() -> None:
    assert canonical_network_case_name(
        "electrical_spectral",
        "dc_effective_reactance",
        prefix="fcrucopf_",
        suffix="_without_A3_128k",
    ) == ("fcrucopf_electrical_spectral_dc_effective_reactance_without_A3_128k")


@pytest.mark.parametrize("method", NON_SPECTRAL_METHODS)
def test_network_case_name_uses_method_only_for_self_describing_variants(method) -> None:
    assert (
        canonical_network_case_name(
            method,
            "dc_effective_reactance",
            prefix="fcrucopf_",
            suffix="_without_A3_128k",
        )
        == f"fcrucopf_{method}_without_A3_128k"
    )


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"aggregation_modes": ["line_equivalent", "location_based"]}, "aggregation_modes"),
        ({"aggregation_modes": ["unknown"]}, "aggregation_modes"),
        ({"methods": ["res_ward"], "similarities": ["electrical", "dc_effective_reactance"]}, "one similarity"),
    ],
)
def test_settings_reject_options_that_share_one_case_directory(tmp_path, settings, message):
    # Case names omit the aggregation mode and, except for electrical_spectral, the similarity.
    config = tmp_path / "colliding.yaml"
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        resolve_grid_settings(argparse.Namespace(config=config))


def test_requested_pipeline_uses_canonical_case_names() -> None:
    from grid.run_requested_pipeline import case_name

    assert case_name("cnm_admittance", 128) == "cnm_admittance_without_A3_128k"
    assert case_name("res_ward", 256) == "res_ward_without_A3_256k"
    assert case_name("electrical_spectral", 128) == "electrical_spectral_dc_effective_reactance_without_A3_128k"


@pytest.mark.parametrize("method", ["hac", "kmeans_geo", "maximum_spanning_tree"])
def test_obsolete_clustering_methods_are_rejected(method):
    with pytest.raises(ValueError, match="Unknown clustering methods"):
        build_methods_for_similarity("dc_effective_reactance", methods=[method])


@pytest.mark.parametrize(
    "method,needs_weather",
    [
        ("electrical_spectral", False),
        ("cnm_admittance", False),
        ("res_ward", True),
        ("hybrid_ward", True),
        ("res_spectral", True),
        ("hybrid_spectral", True),
    ],
)
def test_preflight_requires_weather_only_for_weather_based_methods(tmp_path, method, needs_weather):
    from grid.grid_reduction import preflight_grid

    settings = {
        "paths": {},
        "include_tyndp2020": False,
        "res_profiles": {},
        "target_year": 2025,
        "project_root": tmp_path,
        "methods": [method],
        "sync_collapse": False,
        "k_total": 20,
    }
    report = preflight_grid(settings)
    assert report["ready"] is not needs_weather
    assert bool(report["weather_inputs"]) is needs_weather


def test_single_config_check_never_launches_reduction(monkeypatch, capsys):
    from grid import grid_reduction

    monkeypatch.setattr(grid_reduction, "resolve_grid_settings", lambda args: {})
    monkeypatch.setattr(grid_reduction, "preflight_grid", lambda settings: {"ready": False, "errors": ["fixture"]})
    monkeypatch.setattr(grid_reduction, "run_grid_reduction", lambda settings: pytest.fail("Unexpected reduction"))
    assert grid_reduction.main(["--check"]) == 1
    assert json.loads(capsys.readouterr().out)["errors"] == ["fixture"]


def test_reduced_plant_aggregation_retains_missing_technology_metadata() -> None:
    plants = pd.DataFrame(
        {
            "id": [1, 2],
            "bus_red": ["bus_a", "bus_a"],
            "country": ["DE", "DE"],
            "country_label": ["DE", "DE"],
            "original_country": ["DE", "DE"],
            "Fueltype": ["Solar", "Solar"],
            "Technology": [None, "PV"],
            "Set": ["PP", None],
            "Capacity": [12.5, 7.5],
        }
    )

    result = _aggregate_reduced_plants(
        plants,
        storage_capacity_col=None,
    )

    assert result["Capacity"].sum() == pytest.approx(20.0)
    assert result["n_plants"].sum() == 2


def test_filter_plants_uses_inclusive_date_in_and_exclusive_date_out() -> None:
    plants = pd.DataFrame(
        {
            "plant": [
                "existing",
                "commissioned_in_target_year",
                "future",
                "retired_in_target_year",
                "missing_dates",
            ],
            "DateIn": [2000, "2030", 2031, 2000, None],
            "DateOut": [2040, None, None, 2030, None],
        }
    )

    result = filter_plants_in_operation(plants, target_year=2030)

    assert result["plant"].tolist() == [
        "existing",
        "commissioned_in_target_year",
        "missing_dates",
    ]


def test_filter_plants_applies_each_available_boundary_independently() -> None:
    only_date_in = pd.DataFrame({"plant": ["existing", "future"], "DateIn": [2020, 2040]})
    only_date_out = pd.DataFrame({"plant": ["existing", "retired"], "DateOut": [2040, 2030]})

    assert filter_plants_in_operation(only_date_in, target_year=2030)["plant"].tolist() == ["existing"]
    assert filter_plants_in_operation(only_date_out, target_year=2030)["plant"].tolist() == ["existing"]


def test_cross_border_hvdc_with_good_ac_terminals_is_included() -> None:
    diagnostics = pd.DataFrame(
        {
            "included_in_target_year": [True],
            "included_in_base_snapshot_year": [False],
            "matched_link_count": [0],
            "snap_dc_quality": ["far"],
            "snap_ac_quality": ["good"],
            "inferred_voltage_source": ["global_mode"],
            "inferred_voltage_selected_kv": [320.0],
            "project_variant": ["new"],
            "snap_ac_country0": ["ES"],
            "snap_ac_country1": ["FR"],
            "project_p_nom_mw": [2_000.0],
        }
    )

    detailed = classify_link_actions(diagnostics)
    simple, _ = simplify_recommendations(detailed)

    assert detailed.tolist() == ["candidate_add_link_to_nearest_ac"]
    assert simple.tolist() == ["include_new_link_to_nearest_ac"]


def test_domestic_and_review_snapped_hvdc_attach_to_nearest_ac() -> None:
    # SuedLink-like domestic corridor, GR-AL with a review-quality AC snap,
    # an offshore hub leg with a far AC snap, and a project without capacity.
    diagnostics = pd.DataFrame(
        {
            "included_in_target_year": [True, True, True, True],
            "included_in_base_snapshot_year": [False, False, False, False],
            "matched_link_count": [0, 0, 0, 0],
            "snap_dc_quality": ["poor", "poor", "poor", "poor"],
            "snap_ac_quality": ["good", "review", "poor", "good"],
            "inferred_voltage_source": ["global_mode"] * 4,
            "inferred_voltage_selected_kv": [320.0] * 4,
            "project_variant": ["new"] * 4,
            "snap_ac_country0": ["DE", "GR", "NL", "ES"],
            "snap_ac_country1": ["DE", "AL", "NL", "FR"],
            "project_p_nom_mw": [2_000.0, 2_000.0, 2_000.0, 0.0],
        }
    )

    detailed = classify_link_actions(diagnostics)
    simple, _ = simplify_recommendations(detailed)

    assert detailed.tolist() == [
        "candidate_add_link_to_nearest_ac",
        "candidate_add_link_to_nearest_ac",
        "manual_review_snap_far",
        "manual_review_voltage_and_terminal_topology",
    ]
    assert simple.tolist() == ["include_new_link_to_nearest_ac", "include_new_link_to_nearest_ac", "ignore", "ignore"]


def test_offshore_hub_legs_become_cross_border_links_between_landing_points() -> None:
    # Two NL and three DE legs share the hub endpoint (3.59, 55.34); the
    # Gotland-like single leg has no partner and stays out.
    landing = [("NL", "nl_a", 4.05, 51.94), ("NL", "nl_b", 6.86, 53.42)]
    landing += [("DE", "de_a", 9.24, 53.91), ("DE", "de_b", 8.42, 53.18), ("DE", "de_c", 10.46, 53.44)]
    landing += [("LV", "lv_a", 21.10, 56.49)]
    hub = [(3.590555, 55.343106)] * 5 + [(18.23, 57.57)]
    diagnostics = pd.DataFrame(
        {
            "project_id": ["nl1", "nl2", "de1", "de2", "de3", "lv1"],
            "project_status": "under_consideration",
            "project_variant": "new",
            "build_year": 2035,
            "included_in_target_year": True,
            "matched_link_count": 0,
            "project_p_nom_mw": 2_000.0,
            "length_km": [360.0, 290.0, 390.0, 400.0, 490.0, 300.0],
            "underground_bool": True,
            "x0": [x for _, _, x, _ in landing],
            "y0": [y for _, _, _, y in landing],
            "x1": [x for x, _ in hub],
            "y1": [y for _, y in hub],
            "snap_ac_bus0": [bus for _, bus, _, _ in landing],
            "snap_ac_country0": [country for country, _, _, _ in landing],
            "snap_ac_lat0": [y for _, _, _, y in landing],
            "snap_ac_lon0": [x for _, _, x, _ in landing],
            "snap_ac_distance0_km": 3.0,
            "snap_ac_bus1": "far_bus",
            "snap_ac_country1": "NL",
            "snap_ac_lat1": 53.0,
            "snap_ac_lon1": 5.0,
            "snap_ac_distance1_km": 150.0,
        }
    )

    links = hub_equivalent_links(diagnostics)

    assert len(links) == 6
    assert set(zip(links["snap_ac_country0"], links["snap_ac_country1"], strict=True)) == {("NL", "DE")}
    assert links["project_p_nom_mw"].tolist() == pytest.approx([2_000.0 * 2_000.0 / 6_000.0] * 6)
    # Each NL leg is fully usable, each DE leg carries at most 4/3 GW, and NL-DE
    # exchange is limited by the two NL legs.
    assert links.groupby("snap_ac_bus0")["project_p_nom_mw"].sum().tolist() == pytest.approx([2_000.0, 2_000.0])
    assert links.groupby("snap_ac_bus1")["project_p_nom_mw"].sum().max() == pytest.approx(4_000.0 / 3.0)
    assert links["recommended_action"].eq("include_new_link_to_nearest_ac").all()
    assert links.loc[0, "length_m"] == pytest.approx((360.0 + 390.0) * 1000.0)


@pytest.mark.parametrize(
    ("target_year", "expected_project_ids"),
    [
        (
            2030,
            {
                "TYNDP2020_17",
                "TYNDP2020_19",
                "TYNDP2020_27",
                "TYNDP2020_33",
                "T0",
            },
        ),
        (
            2040,
            {
                "TYNDP2020_0",
                "TYNDP2020_16",
                "TYNDP2020_17",
                "TYNDP2020_19",
                "TYNDP2020_24",
                "TYNDP2020_25",
                "TYNDP2020_27",
                "TYNDP2020_33",
                "T0",
            },
        ),
    ],
)
def test_observed_cross_border_project_ids_remain_included(target_year: int, expected_project_ids: set[str]) -> None:
    diagnostics = pd.DataFrame(
        {
            "project_id": sorted(expected_project_ids),
            "included_in_target_year": True,
            "included_in_base_snapshot_year": False,
            "matched_link_count": 0,
            "snap_dc_quality": "far",
            "snap_ac_quality": "good",
            "inferred_voltage_source": "global_mode",
            "inferred_voltage_selected_kv": 320.0,
            "project_variant": "new",
            "snap_ac_country0": "ES",
            "snap_ac_country1": "FR",
            "project_p_nom_mw": 1_000.0,
        }
    )

    detailed = classify_link_actions(diagnostics)
    simple, _ = simplify_recommendations(detailed)
    included_ids = set(diagnostics.loc[simple.eq("include_new_link_to_nearest_ac"), "project_id"])

    assert included_ids == expected_project_ids, target_year


def test_scenario_manifest_records_reduction_allocation_settings(tmp_path: Path) -> None:
    settings = {
        "scenario_name": "maintenance_2030_k128",
        "config_path": Path("grid_2030_k128.yaml"),
        "target_year": 2030,
        "tyndp_base_snapshot_year": 2025,
        "k_total": 128,
        "sync_collapse": False,
        "generation_country_weight": 0.25,
        "load_country_weight": 0.75,
        "network_case_prefix": "",
        "network_case_suffix": "_without_A3_128k",
        "voltage_mode": "simplify_380",
        "hvdc_model": "pypsa_ac_links",
        "write_raw_outputs": False,
        "snap_plot_positions_to_land": True,
        "snap_plot_max_distance_km": 20.0,
        "plot_bus_position_mode": "medoid",
        "pre_prune_tiny_ac_leaf_nodes": True,
        "pre_prune_tiny_cross_border_leaf_nodes": True,
        "prune_tiny_ac_leaf_nodes": False,
        "prune_tiny_cross_border_leaf_nodes": False,
        "tiny_ac_leaf_max_member_buses": 2,
        "tiny_ac_leaf_max_capacity_mw": 300.0,
        "include_tyndp2020": True,
        "selected_country_cluster_codes": ["A2", "A4"],
        "excluded_country_cluster_codes": ["A3"],
        "excluded_countries": [],
        "country_reductions_csv": Path("country_reductions.csv"),
        "paths": {"buses": Path("buses.csv")},
    }

    write_scenario_manifest(
        out_dir=tmp_path,
        settings=settings,
        run_name="electrical_spectral_dc_effective_reactance_without_A3_128k",
        method="electrical_spectral",
        aggregation_mode="line_equivalent",
        similarity="dc_effective_reactance",
        method_kwargs={},
        exclusion_summary={},
    )

    manifest = json.loads((tmp_path / "scenario_manifest.json").read_text(encoding="utf-8"))
    assert manifest["network_case"] == "electrical_spectral_dc_effective_reactance_without_A3_128k"
    assert manifest["tyndp_base_snapshot_year"] == 2025
    assert manifest["sync_collapse"] is False
    assert manifest["generation_country_weight"] == pytest.approx(0.25)
    assert manifest["load_country_weight"] == pytest.approx(0.75)
    assert manifest["prune_unanchored_dc_leaf_branches"] is True
    assert manifest["reduction_model_version"] == "xiong_bundle_metre_tyndp_country_weights_danish_ac_hvdc_hub_v5"


def test_reduction_signature_invalidates_previous_electrical_conventions(monkeypatch):
    import hashlib

    from grid import grid_reduction as reduction

    settings = {"paths": {}}
    legacy = {"schema": 2, "settings": settings, "method_kwargs": {}, "inputs": []}
    legacy_signature = hashlib.sha256(json.dumps(legacy, sort_keys=True, default=str).encode()).hexdigest()
    current = reduction.reduction_signature(settings, {})
    assert current != legacy_signature
    monkeypatch.setattr(reduction, "REDUCTION_MODEL_VERSION", "future_electrical_convention")
    assert reduction.reduction_signature(settings, {}) != current


def topology(n):
    return sparse.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1], shape=(n, n)).tocsr()


def same_partition(a, b):
    return np.array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :])


def test_gram_ward_matches_hourly_feature_ward():
    features = np.random.default_rng(48).random((9, 800))
    expected = AgglomerativeClustering(n_clusters=3, linkage="ward", connectivity=topology(9)).fit_predict(features)
    actual = ward_labels(features @ features.T, topology(9), 3)
    assert same_partition(actual, expected)


def test_hybrid_is_euclidean_and_weight_endpoints_are_exact():
    features = np.array([[1.0, 2.0], [3.0, 2.0], [4.0, 7.0]])
    res = features @ features.T
    electric = np.diag([2.0, 3.0, 7.0])
    assert np.allclose(hybrid_gram(res, electric, 0), normalized_gram(res))
    assert np.allclose(hybrid_gram(res, electric, 1), normalized_gram(electric))
    g = hybrid_gram(res, electric, 0.5)
    embedding = gram_embedding(g)
    assert np.allclose(embedding @ embedding.T, centered_gram(g))
    with pytest.raises(ValueError):
        hybrid_gram(res, electric, 1.1)


def test_electrical_gram_includes_external_parallel_path():
    lines = pd.DataFrame({"bus0": ["a", "a", "b"], "bus1": ["b", "outside", "outside"], "x": [1.0, 1.0, 1.0]})
    gram = electrical_feature_gram(["a", "b", "outside"], lines, ["a", "b"])
    distance = gram[0, 0] + gram[1, 1] - 2 * gram[0, 1]
    assert distance == pytest.approx(2.0 / 3.0)


def test_cnm_and_ward_do_not_bridge_disconnected_components():
    lines = pd.DataFrame(
        {"bus0": ["a", "b", "c"], "bus1": ["b", "c", "d"], "x": [0.1, 100.0, 0.1], "r": [0.0, 0.0, 0.0]}
    )
    labels = cnm_admittance_labels(list("abcd"), lines, 2)
    assert labels[0] == labels[1] != labels[2] == labels[3]
    with pytest.raises(ValueError, match="connected components"):
        ward_labels(np.eye(3), sparse.csr_matrix((3, 3)), 2)


def test_res_profile_region_aliases_map_kosovo_to_weather_shape_region():
    buses = pd.DataFrame({"bus_id": ["xk", "rs"], "profile_region": ["XK", "RS"]})

    mapped = _apply_profile_region_aliases(buses, {"XK": "RS"})

    assert mapped.profile_region.tolist() == ["RS", "RS"]
    assert buses.profile_region.tolist() == ["XK", "RS"]


@pytest.mark.parametrize("year", [1982, 1984])
def test_hourly_block_grams_include_all_hours_and_leap_days(year):
    time = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left")
    values = np.random.default_rng(1).random((len(time), 1, 3))
    cf = xr.DataArray(values, dims=("time", "y", "x"), coords={"time": time, "y": [40], "x": [1, 2, 3]}).transpose(
        "y", "time", "x"
    )
    actual = accumulate_hourly_grams(cf, sparse.eye(3).tocsr(), [np.arange(3)], year=year, block_hours=137)[0]
    f = values[:, 0, :].T
    assert np.allclose(actual, f @ f.T / len(time))
    with pytest.raises(ValueError, match="each hourly"):
        accumulate_hourly_grams(cf.isel(time=slice(1, None)), sparse.eye(3).tocsr(), [np.arange(3)], year=year)


def test_spatial_weights_keep_corsica_separate():
    buses = pd.DataFrame(
        {
            "bus_id": ["mainland", "corsica"],
            "lat": [43.0, 42.0],
            "lon": [7.0, 9.0],
            "country": ["FR", "FR"],
            "profile_region": ["FR", "FR15"],
        }
    )
    weights, _ = spatial_weights(buses, [7.0, 9.0], [42.0], [[1.0, 1.0]], np.array(["FR", "FR15"]))
    assert np.allclose(weights.toarray(), np.eye(2))


def test_recursive_stubs_parallel_lines_protected_terminal_and_assets():
    buses = pd.DataFrame(
        {
            "bus_id": list("abcd"),
            "dc_bool": False,
            "country": "FR",
            "sync_area": "CESA",
            "sub_network": "sn_0",
            "load_mw": [1.0, 2.0, 3.0, 4.0],
            "n_buses_merged": 1,
        }
    )
    lines = pd.DataFrame(
        {"bus0": ["a", "a", "b", "c"], "bus1": ["b", "b", "c", "d"], "s_nom": [10.0, 20.0, 30.0, 30.0]}
    )
    empty = pd.DataFrame(columns=["bus0", "bus1"])
    converters = pd.DataFrame({"bus0": ["d"], "bus1": ["dc"]})
    plants = pd.DataFrame({"assigned_bus_380": ["a", "b"], "Capacity": [10.0, 20.0]})
    result = contract_radial(
        buses,
        lines,
        empty,
        converters,
        empty,
        plants,
        pd.Series(list("abcd"), index=list("abcd")),
        {"enabled": True, "accept_internal_limit_removal": True},
    )
    assert result[0].bus_id.tolist() == ["d"]
    assert result[0].load_mw.sum() == 10
    assert result[5].assigned_bus_380.tolist() == ["d", "d"]
    assert result[6].eq("d").all()
    assert result[7].iloc[0].removed_capacity_mw == 30
    assert result[7].final_bus.eq("d").all()


def test_radial_contraction_crosses_national_boundary_within_same_ac_component():
    buses = pd.DataFrame(
        {
            "bus_id": ["ba", "hr"],
            "dc_bool": [False, False],
            "country": ["BA", "HR"],
            "profile_region": ["BA", "HR"],
            "market_node": ["BA", "HR"],
            "sync_area": ["CESA", "CESA"],
            "sub_network": ["sn_0", "sn_0"],
        }
    )
    lines = pd.DataFrame({"bus0": ["ba"], "bus1": ["hr"], "s_nom": [100.0]})
    empty = pd.DataFrame(columns=["bus0", "bus1"])

    reduced_buses, *_rest, audit = contract_radial(
        buses,
        lines,
        empty,
        empty,
        empty,
        pd.DataFrame(columns=["assigned_bus_380"]),
        pd.Series(["ba", "hr"], index=["ba", "hr"]),
        {"enabled": True, "accept_internal_limit_removal": True},
    )

    assert reduced_buses.bus_id.tolist() == ["ba"]
    assert audit[["removed_bus", "receiving_bus"]].values.tolist() == [["hr", "ba"]]


def test_radial_contraction_preserves_different_sync_areas():
    buses = pd.DataFrame(
        {
            "bus_id": ["a", "b"],
            "dc_bool": [False, False],
            "sync_area": ["CESA", "NORD"],
            "sub_network": ["sn_0", "sn_0"],
        }
    )
    lines = pd.DataFrame({"bus0": ["a"], "bus1": ["b"], "s_nom": [100.0]})
    empty = pd.DataFrame(columns=["bus0", "bus1"])

    reduced_buses, *_rest, audit = contract_radial(
        buses,
        lines,
        empty,
        empty,
        empty,
        pd.DataFrame(columns=["assigned_bus_380"]),
        pd.Series(["a", "b"], index=["a", "b"]),
        {"enabled": True, "accept_internal_limit_removal": True},
    )

    assert reduced_buses.bus_id.tolist() == ["a", "b"]
    assert audit.empty


def sacoi_fixture():
    ids = [LUCCIANA_DC, SARDINIA_DC, TUSCANY_DC, SARDINIA_AC, "tuscany-ac"]
    buses = pd.DataFrame(
        {
            "bus_id": ids,
            "voltage": [200, 200, 200, 380, 380],
            "dc": ["t", "t", "t", "f", "f"],
            "country": ["FR", "IT", "IT", "IT", "IT"],
            "x": [9.45, 8.71, 10.69, 8.71, 10.69],
            "y": [42.53, 40.65, 43.05, 40.65, 43.05],
        }
    )
    lines = pd.DataFrame(columns=["line_id", "bus0", "bus1", "voltage", "r", "x", "b", "circuits", "s_nom", "length"])
    links = pd.DataFrame(
        {
            "link_id": SACOI_LINKS,
            "bus0": [SARDINIA_DC, LUCCIANA_DC],
            "bus1": [LUCCIANA_DC, TUSCANY_DC],
            "p_nom": [300.0, 300.0],
            "voltage": [200.0, 200.0],
            "length": [240000.0, 141000.0],
        }
    )
    converters = pd.DataFrame(
        {
            "converter_id": ["conv-way/136762727", "conv-way/136789074"],
            "bus0": [SARDINIA_DC, TUSCANY_DC],
            "bus1": [SARDINIA_AC, "tuscany-ac"],
            "p_nom": [300.0, 300.0],
            "voltage": [200.0, 200.0],
        }
    )
    return buses, lines, links, converters


def test_sacoi_requires_sarco_and_preserves_shared_converter_limit():
    with pytest.raises(ValueError, match="SARCO"):
        add_corsica(*sacoi_fixture(), target_year=2030, options={"enabled": True})
    b, ac, dc, cv = add_corsica(*sacoi_fixture(), target_year=2030, options={"enabled": True, "allow_sacoi_only": True})
    assert b.bus_id.eq(CORSICA_AC).sum() == 1
    assert dc.p_nom.tolist() == [400.0, 400.0]
    assert cv.loc[cv.converter_id.eq("conv-corsica-lucciana"), "p_nom"].iloc[0] == 100


def test_unanchored_shetland_dc_leaf_is_pruned_before_hvdc_collapse():
    buses = pd.DataFrame(
        {
            "bus_id": ["ac_blackhillock", "ac_spittal", "dc_blackhillock", "dc_hub", "dc_spittal", "dc_shetland"],
            "dc": ["f", "f", "t", "t", "t", "t"],
            "lat": [57.5, 58.5, 57.5, 58.46, 58.48, 60.29],
            "lon": [-2.95, -3.45, -2.95, -3.08, -3.45, -1.27],
        }
    )
    links = pd.DataFrame(
        {
            "link_id": ["blackhillock_hub", "spittal_hub", "hub_shetland"],
            "bus0": ["dc_blackhillock", "dc_spittal", "dc_hub"],
            "bus1": ["dc_hub", "dc_hub", "dc_shetland"],
            "voltage": [320.0, 320.0, 320.0],
            "p_nom": [1200.0, 800.0, 600.0],
            "length": [135063.35, 26320.12, 255860.05],
            "grid_source": ["base", "base", "base"],
        }
    )
    converters = pd.DataFrame(
        {
            "converter_id": ["blackhillock_converter", "spittal_converter"],
            "bus0": ["dc_blackhillock", "dc_spittal"],
            "bus1": ["ac_blackhillock", "ac_spittal"],
            "voltage": [320.0, 320.0],
            "p_nom": [1200.0, 800.0],
        }
    )

    pruned_links, pruned_converters = _prune_unanchored_dc_leaf_branches(
        links,
        converters,
        buses,
        pd.DataFrame(columns=["bus_id"]),
    )
    assert set(pruned_links.link_id) == {"blackhillock_hub", "spittal_hub"}
    assert set(pruned_converters.converter_id) == {"blackhillock_converter", "spittal_converter"}

    collapsed_links, collapsed_converters = _collapse_point_to_point_hvdc_to_ac_links(
        pruned_links,
        pruned_converters,
        buses,
    )
    assert collapsed_converters.empty
    assert len(collapsed_links) == 1
    link = collapsed_links.iloc[0]
    assert {link.bus0, link.bus1} == {"ac_blackhillock", "ac_spittal"}
    assert link.link_model == "collapsed_hvdc_ac"
    assert link.collapse_case == "dc_path_plus_converters"
    assert link.p_nom == pytest.approx(800.0)
    assert link.length == pytest.approx(161383.47)
    assert link.n_dc_links == 2
    assert link.n_converters == 2


def test_method_selection_defaults_to_res_ward_and_keeps_explicit_comparisons():
    assert list(dict(build_methods_for_similarity("dc_effective_reactance"))) == [DEFAULT_METHOD]
    selected = METHODS.copy()
    assert list(dict(build_methods_for_similarity("dc_effective_reactance", methods=selected))) == selected


def test_380_conversion_preserves_dc_power_angle_coefficient():
    buses, _, links, cv = sacoi_fixture()
    buses.loc[buses.bus_id.eq(SARDINIA_AC), "voltage"] = 150.0
    lines = pd.DataFrame(
        {
            "line_id": ["test"],
            "bus0": [SARDINIA_AC],
            "bus1": ["tuscany-ac"],
            "voltage": [150.0],
            "r": [1.0],
            "x": [10.0],
            "b": [0.01],
            "circuits": [1.0],
            "s_nom": [100.0],
            "length": [1000.0],
        }
    )
    empty = pd.DataFrame(columns=["transformer_id", "bus0", "bus1", "s_nom"])
    plants = pd.DataFrame({"assigned_bus": [SARDINIA_AC]})
    result = simplify_network_to_380_equivalent(
        add_sync_area_to_buses(_prep_buses(buses)), lines, links, cv, empty, plants, rescale_impedances=True
    )
    line = result["lines"].iloc[0]
    assert 380.0**2 / line.x == pytest.approx(150.0**2 / 10.0)
    assert line.s_nom == 100.0


def test_res_cache_hits_and_invalidates_when_bus_positions_change(tmp_path, monkeypatch):
    from grid import res_clustering_features as module

    (tmp_path / "pv").mkdir()
    time = pd.date_range("1982-01-01", "1983-01-01", freq="h", inclusive="left")
    xr.Dataset(
        {"cf": (("time", "y", "x"), np.full((len(time), 1, 2), 0.4))},
        coords={"time": time, "y": [42.0], "x": [7.0, 9.0]},
    ).to_netcdf(tmp_path / "pv/pv_cf_1982.nc")
    xr.Dataset({"p_nom_max_pv": (("y", "x"), [[1.0, 2.0]])}, coords={"y": [42.0], "x": [7.0, 9.0]}).to_netcdf(
        tmp_path / "availability_onshore.nc"
    )
    (tmp_path / "shape.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(module, "_cell_countries", lambda *args: np.array(["FR", "FR"]))
    buses = pd.DataFrame({"bus_id": ["a", "b"], "lat": [42.0, 42.0], "lon": [7.0, 9.0], "country": ["FR", "FR"]})
    options = {
        "profile_root": str(tmp_path),
        "weather_years": [1982],
        "technology_weights": {"pv": 1.0},
        "country_shapes": str(tmp_path / "shape.json"),
    }
    first = module.build_res_grams(buses, [["a", "b"]], options)

    def fail(*args, **kwargs):
        raise RuntimeError("cache miss")

    monkeypatch.setattr(module, "accumulate_hourly_grams", fail)
    assert np.allclose(first, module.build_res_grams(buses, [["a", "b"]], options))
    buses.loc[0, "lon"] = 7.1
    with pytest.raises(RuntimeError, match="cache miss"):
        module.build_res_grams(buses, [["a", "b"]], options)


@pytest.mark.parametrize("method", METHODS)
def test_full_reduction_retains_corsica_terminal_and_bus_mapping(method):
    options = {
        "enabled": True,
        "sarco": {
            "enabled": True,
            "r_ohm": 1.0,
            "x_ohm": 10.0,
            "s_nom_mva": 100.0,
            "length_km": 50.0,
            "voltage_kv": 150.0,
            "source": "synthetic test fixture, not an engineering estimate",
        },
    }
    buses, lines, links, converters = add_corsica(*sacoi_fixture(), target_year=2030, options=options)
    trafos = pd.DataFrame(columns=["transformer_id", "bus0", "bus1", "s_nom", "x", "r"])
    plants = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "assigned_bus": [CORSICA_AC, SARDINIA_AC, "tuscany-ac"],
            "Capacity": [50.0, 100.0, 200.0],
            "Fueltype": ["Natural Gas"] * 3,
            "Technology": ["CCGT"] * 3,
            "Set": ["PP"] * 3,
        }
    )
    red = reduce_network(
        buses,
        lines,
        links,
        converters,
        trafos,
        plants,
        k_total=3,
        method=method,
        similarity="dc_effective_reactance",
        pre_prune_tiny_ac_leaf_nodes=False,
        pre_prune_tiny_cross_border_leaf_nodes=False,
        prune_tiny_ac_leaf_nodes=False,
        prune_tiny_cross_border_leaf_nodes=False,
        res_profiles={"profile_root": "unused-fixture-no-cluster-choice"},
        radial_preprocessing={"enabled": True, "accept_internal_limit_removal": True},
    )
    assert red["buses"].market_node.eq("FR15").sum() == 1
    assert len(red["converters"]) == 3
    assert len(red["links"]) == 2
    assert red["plants"].Capacity.sum() == 350
    assert red["bus_map"].bus_id_red.notna().all()
    corsica_bus = red["buses"].loc[red["buses"].market_node.eq("FR15"), "bus_id"].iloc[0]
    converter = red["converters"].loc[red["converters"].bus1.eq(corsica_bus)]
    assert converter.p_nom.iloc[0] == 100


@pytest.mark.parametrize("method", ["res_ward", "hybrid_ward", "res_spectral", "hybrid_spectral"])
def test_feature_adapter_uses_features_and_keeps_connected_clusters(method, monkeypatch):
    from grid import grid_reduction as module

    buses = pd.DataFrame(
        {"bus_id": list("abcde"), "country": "FR", "sub_network": "sn_0", "lat": 45.0, "lon": np.arange(5)}
    )
    lines = pd.DataFrame({"bus0": list("abcd"), "bus1": list("bcde"), "r": 1.0, "x": [1.0, 1.0, 100.0, 1.0]})
    features = np.array([[0.0, 1.0], [0.1, 1.0], [0.2, 0.9], [0.9, 0.1], [1.0, 0.0]])
    calls = []

    def build(b, groups, options):
        calls.append(groups)
        assert b.bus_id.tolist() == list("abcde")
        return [features @ features.T]

    monkeypatch.setattr(module, "build_res_grams", build)
    labels = module.cluster_modern(
        buses,
        lines,
        k_by_group={("FR", "sn_0"): 2},
        group_cols=("country", "sub_network"),
        method=method,
        res_profiles={"fixture": True},
    )
    assert calls == [[list("abcde")]]
    assert labels.nunique() == 2
    for label in labels.unique():
        positions = np.flatnonzero(labels.to_numpy() == label)
        assert positions.max() - positions.min() + 1 == len(positions)


def island_fixture():
    buses, lines, links, converters = add_corsica(
        *sacoi_fixture(), target_year=2040, options={"enabled": True, "allow_sacoi_only": True}
    )
    extra = [
        ("sardinia-two", "IT", 9.0, 40.2),
        ("mallorca-one", "ES", 2.7, 39.6),
        ("mallorca-two", "ES", 3.0, 39.7),
        ("spain", "ES", -3.0, 40.0),
        ("france", "FR", 2.0, 47.0),
        ("gb-one", "GB", -2.0, 52.0),
        ("gb-two", "GB", -2.0, 54.0),
        ("se-one", "SE", 15.0, 60.0),
        ("se-two", "SE", 16.0, 60.0),
        ("ie-one", "IE", -8.0, 53.0),
        ("ie-two", "IE", -8.0, 54.0),
    ]
    buses = pd.concat(
        [
            buses,
            pd.DataFrame(
                [{"bus_id": i, "country": c, "x": x, "y": y, "dc": "f", "voltage": 380.0} for i, c, x, y in extra]
            ),
        ],
        ignore_index=True,
    )
    pairs = [
        (SARDINIA_AC, "sardinia-two"),
        ("mallorca-one", "mallorca-two"),
        ("gb-one", "gb-two"),
        ("se-one", "se-two"),
        ("ie-one", "ie-two"),
        ("spain", "france"),
        ("france", "tuscany-ac"),
    ]
    lines = pd.DataFrame(
        [
            {
                "line_id": f"ac-{i}",
                "bus0": u,
                "bus1": v,
                "voltage": 380.0,
                "r": 1.0,
                "x": 10.0,
                "b": 0.0,
                "circuits": 1.0,
                "s_nom": 1000.0,
                "length": 10000.0,
            }
            for i, (u, v) in enumerate(pairs)
        ]
    )
    pairs = [("mallorca-one", "spain"), ("gb-one", "france"), ("se-one", "france"), ("ie-one", "france")]
    links = pd.concat(
        [
            links,
            pd.DataFrame(
                [
                    {"link_id": f"hvdc-{i}", "bus0": u, "bus1": v, "p_nom": 500.0, "voltage": 300.0, "length": 10000.0}
                    for i, (u, v) in enumerate(pairs)
                ]
            ),
        ],
        ignore_index=True,
    )
    trafos = pd.DataFrame(columns=["transformer_id", "bus0", "bus1", "voltage_bus0", "voltage_bus1", "s_nom", "x", "r"])
    ac = buses.loc[buses.dc.eq("f"), "bus_id"].tolist()
    plants = pd.DataFrame(
        {
            "id": range(len(ac)),
            "assigned_bus": ac,
            "Capacity": 10.0,
            "Fueltype": "Natural Gas",
            "Technology": "CCGT",
            "Set": "PP",
        }
    )
    return buses, lines, links, converters, trafos, plants


@pytest.mark.parametrize("method", NON_SPECTRAL_METHODS + ["electrical_spectral"])
@pytest.mark.parametrize("sync_collapse", [True, False])
def test_islands_have_fixed_nodes_outside_budget_in_both_variants(method, sync_collapse):
    inputs = island_fixture()
    red = reduce_network(
        *inputs,
        k_total=20,
        method=method,
        sync_collapse=sync_collapse,
        similarity="dc_effective_reactance",
        fixed_islands={"enabled": True},
        res_profiles={"profile_root": "unused-no-variable-cluster-choice"},
        radial_preprocessing={
            "enabled": True,
            "accept_internal_limit_removal": True,
            "protected_bus_ids": ["gb-two", "se-two", "ie-two"],
        },
        pre_prune_tiny_ac_leaf_nodes=False,
        pre_prune_tiny_cross_border_leaf_nodes=False,
        prune_tiny_ac_leaf_nodes=False,
        prune_tiny_cross_border_leaf_nodes=False,
    )
    buses = red["buses"].set_index("bus_id")
    busmap = red["bus_map"].set_index("bus_id").bus_id_red
    for island, country in [("MALLORCA", "ES"), ("SARDINIA", "IT"), ("CORSICA", "FR")]:
        row = buses.loc[f"ISLAND_{island}"]
        assert row.country == country
        assert row.sync_area == island
        assert row.dc == "f"
    assert busmap["mallorca-one"] == busmap["mallorca-two"] == "ISLAND_MALLORCA"
    assert busmap["spain"] != "ISLAND_MALLORCA"
    assert busmap[SARDINIA_AC] == busmap["sardinia-two"] == "ISLAND_SARDINIA"
    assert busmap[CORSICA_AC] == "ISLAND_CORSICA"
    assert buses.loc["ISLAND_CORSICA", "market_node"] == "FR15"
    variable = red["country_group_allocation"]
    assert not variable.sub_network.str.contains("mallorca|sardinia|corsica", case=False).any()
    assert variable.generation_weight_mw.sum() == pytest.approx(30.0 if sync_collapse else 90.0)
    assert ("GB" in set(variable.country)) == (not sync_collapse)
    assert ("SE" in set(variable.country)) == (not sync_collapse)
    assert ("IE" in set(variable.country)) == (not sync_collapse)
    if sync_collapse:
        assert {"SYNC_GB", "SYNC_NORD", "SYNC_IE"}.issubset(buses.index)
    else:
        assert busmap["gb-one"] != busmap["gb-two"]
    summary = red["node_budget_summary"].iloc[0]
    assert summary.fixed_island_ac_nodes == 3
    assert summary.fixed_external_ac_nodes == (3 if sync_collapse else 0)
    assert summary.output_ac_nodes == summary.allocated_variable_ac_nodes + 3 + summary.fixed_external_ac_nodes
    assert red["plants"].Capacity.sum() == inputs[-1].Capacity.sum()
    assert len(red["converters"]) == 3
    assert red["converters"].loc[red["converters"].bus1.eq("ISLAND_CORSICA"), "p_nom"].iloc[0] == 100.0
    assert red["bus_map"].bus_id_red.isin(buses.index).all()


@pytest.mark.parametrize("edge_table", ["lines", "transformers"])
def test_fixed_island_rejects_ac_bridge_including_sarco(edge_table):
    buses, lines, _, _, trafos, _ = island_fixture()
    bridge = pd.DataFrame({"bus0": [CORSICA_AC], "bus1": [SARDINIA_AC]})
    if edge_table == "lines":
        lines = pd.concat([lines, bridge], ignore_index=True)
    else:
        trafos = bridge
    with pytest.raises(ValueError, match="AC connection outside"):
        mark_fixed_islands(_prep_buses(buses), lines, trafos, {"enabled": True})


def test_disconnected_islands_must_not_be_merged_by_bounding_box():
    buses, lines, _, _, trafos, _ = island_fixture()
    lines = lines.loc[~lines.bus0.eq("mallorca-one")]
    with pytest.raises(ValueError, match="disconnected AC components"):
        mark_fixed_islands(_prep_buses(buses), lines, trafos, {"enabled": True})


def test_fixed_island_weather_does_not_leak_into_mainland_features():
    countries = np.array(["ES", "ES", "IT", "IT", "FR", "FR15"])
    x = [-3.0, 2.7, 8.7, 12.0, 2.0, 9.0]
    # Use one latitude that intersects Mallorca and Sardinia; test Corsica separately.
    excluded = exclude_island_weather_cells(x, [40.0], countries, DEFAULT_REGIONS)
    assert excluded.tolist() == ["ES", "", "", "IT", "FR", "FR15"]
    assert exclude_island_weather_cells([9.0], [42.0], ["FR15"], DEFAULT_REGIONS).tolist() == [""]
    assert countries[1] == "ES"


@pytest.mark.parametrize("variant,budget,collapsed", [("fcuc", 128, True), ("maintenance", 256, False)])
def test_portable_configs_select_only_res_ward_without_sarco(tmp_path, variant, budget, collapsed):
    project = tmp_path / "data-on-other-machine" / "opf"
    config = build_grid_config(project, variant, 2040)
    path = tmp_path / f"{variant}.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    settings = resolve_grid_settings(argparse.Namespace(config=path))
    assert settings["project_root"] == project.resolve()
    assert settings["sync_collapse"] == collapsed
    assert settings["k_total"] == budget
    assert settings["methods"] == [DEFAULT_METHOD]
    assert settings["fixed_islands"]["enabled"]
    assert settings["radial_preprocessing"]["boundary_columns"] == ["sync_area", "sub_network"]
    assert settings["corsica"]["allow_sacoi_only"]
    assert not settings["corsica"]["sarco"]["enabled"]
    assert settings["res_profiles"]["profile_region_aliases"] == {"XK": "RS"}
    assert settings["res_profiles"]["weather_years"] == list(range(1982, 2017))
    assert (
        Path(settings["res_profiles"]["profile_root"])
        == project / "renewables/atlite_copy/corine_luisa_wdpa_onoff_acdc"
    )
    assert all(path.is_relative_to(project) for path in settings["paths"].values())
    assert settings["network_case_suffix"] == f"_without_A3_{budget}k"
    assert config["country_load_mean_csv"] is None
    assert config["load_year"] == config["target_year"]
    assert Path(config["tyndp_data_root"]) == project.parent
    assert settings["country_weight_weather_years"] == list(range(1982, 2017))


def test_variant_budgets_and_paths_can_be_overridden(tmp_path):
    config = build_grid_config(
        tmp_path,
        "maintenance",
        2025,
        k_total=128,
        country_load_mean_csv=tmp_path / "all_country_loads.csv",
        weather_root=tmp_path / "weather",
    )
    assert config["k_total"] == 128
    assert config["network_case_suffix"] == "_without_A3_128k"
    assert config["res_profiles"]["profile_root"] == str(tmp_path / "weather")
    assert Path(config["country_load_mean_csv"]).name == "all_country_loads.csv"


def test_future_grid_rejects_historical_load_override(tmp_path):
    with pytest.raises(ValueError, match="only valid for 2025"):
        build_grid_config(tmp_path, "fcuc", 2030, country_load_mean_csv=tmp_path / "old.csv")


def test_fcuc_grid_is_not_built_for_2025(tmp_path):
    with pytest.raises(ValueError, match="FCUC grids are built for 2030, 2040 only"):
        build_grid_config(tmp_path, "fcuc", 2025)


def test_tyndp_country_budget_replaces_both_historical_national_shares():
    from grid.grid_reduction import _allocate_k_to_groups_from_generation

    buses = pd.DataFrame({"bus_id": [str(i) for i in range(20)], "country": ["DE"] * 10 + ["FR"] * 10})
    plants = pd.DataFrame({"assigned_bus_380": ["0", "10"], "Capacity": [900, 100]})
    common = dict(
        k_total=10,
        group_cols=("country",),
        country_load_mean=pd.Series({"DE": 20, "FR": 80}),
        generation_country_weight=0.25,
        load_country_weight=0.75,
    )
    actual = _allocate_k_to_groups_from_generation(
        buses, plants, country_generation_capacity=pd.Series({"DE": 100, "FR": 900}), **common
    ).set_index("country")
    assert actual.loc["DE", "country_combined_share"] == pytest.approx(0.175)
    assert actual.loc["FR", "country_combined_share"] == pytest.approx(0.825)
    assert actual.k_group.sum() == 10
    assert actual.loc["FR", "k_group"] > actual.loc["DE", "k_group"]
    with pytest.raises(ValueError, match="Missing target-year"):
        _allocate_k_to_groups_from_generation(
            buses, plants, country_generation_capacity=pd.Series({"DE": 100}), **common
        )


def test_tyndp_weights_filter_year_scenario_and_cache_raw_inputs(tmp_path, monkeypatch):
    from grid.grid_reduction import TYNDP_CAPACITY_SOURCES, prepare_tyndp_country_weights, read_tyndp_country_generation
    from load import tyndp2024_load_profiles as load_module

    raw = tmp_path / "DATA/raw"
    for year in (2030, 2040):
        for technology, (relative, year_col, value_col, _factor) in TYNDP_CAPACITY_SOURCES.items():
            rows = [
                {
                    "country": "DE",
                    "market_node": "DE00",
                    "scenario": "NationalTrends",
                    year_col: year,
                    value_col: 1 if year == 2030 else 2,
                    "number_of_units": 10,
                }
            ]
            if technology == "solar":
                rows[0].update(solar_type="solar_pv", unit="GW")
                rows.append({**rows[0], "solar_type": "storage_solar_thermal", "unit": "GWh", value_col: 9000})
            if technology == "hydro":
                rows[0]["power_type"] = "Turbine"
                rows.append({**rows[0], "power_type": "Pump", value_col: 9000})
            rows += [
                {**rows[0], year_col: 2050, value_col: 9999},
                {**rows[0], "scenario": "OtherScenario", value_col: 9999},
            ]
            rows += [
                {**rows[0], "country": "UK", "market_node": "UKNI"},
                {**rows[0], "country": "UK", "market_node": "UK00"},
            ]
            path = raw / relative.format(year=year)
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(path, sep=";", index=False)
        generation = read_tyndp_country_generation(tmp_path / "DATA", year)
        assert generation.loc["DE", "country_generation_mw"] == (2004 if year == 2030 else 4008)
        assert generation.loc["GB", "country_generation_mw"] == 2 * generation.loc["DE", "country_generation_mw"]
        assert "NI" not in generation.index
    load_path = raw / "load/tyndp2024/2030/tyndp2024_load_DE00_2030.csv"
    load_path.parent.mkdir(parents=True)
    load_path.write_text("source fixture", encoding="utf-8")
    calls = []

    def profile(path, **kwargs):
        calls.append(kwargs)
        return "DE", "DE00", np.array([[10.0, 30.0], [30.0, 50.0]]), None

    monkeypatch.setattr(load_module, "hourly_load_profile", profile)
    settings = {
        "project_root": tmp_path / "opf",
        "tyndp_data_root": tmp_path / "DATA",
        "target_year": 2030,
        "country_weight_weather_years": [1982, 1983],
    }
    first = prepare_tyndp_country_weights(settings)
    assert first.loc["DE", "country_load_mean_mw"] == 30
    assert first.loc["DE", "country_generation_mw"] == 2004
    assert first.loc["DE", "target_year"] == 2030
    cached = prepare_tyndp_country_weights(settings)
    assert cached.loc["DE", "country_load_mean_mw"] == 30
    assert len(calls) == 1
    load_path.write_text("changed source fixture", encoding="utf-8")
    prepare_tyndp_country_weights(settings)
    assert len(calls) == 2
    assert calls[0]["weather_years"] == [1982, 1983]
    duplicate = load_path.with_name("tyndp2024_load_DE00_2030_duplicate.csv")
    duplicate.write_text("duplicate", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate load source"):
        prepare_tyndp_country_weights(settings)


def test_windows_dataset_paths_support_flat_and_nested_data_layout(tmp_path):
    relative = Path(r"sources\\tyndp2020_projects\tyndp2020_new_lines.csv")
    flat = tmp_path / "tyndp2020_new_lines.csv"
    flat.write_text("fixture", encoding="utf-8")
    assert _resolve_tyndp_dataset_path(tmp_path, relative) == flat
    nested = tmp_path / "sources\\tyndp2020_projects" / flat.name
    nested.parent.mkdir(parents=True)
    nested.write_text("fixture", encoding="utf-8")
    assert _resolve_tyndp_dataset_path(tmp_path, relative) == nested


@pytest.mark.parametrize("check_failure", [False, True])
def test_suite_never_starts_without_execute_or_after_failed_preflight(tmp_path, monkeypatch, check_failure):
    from grid import grid_reduction

    def unexpected_run(*args, **kwargs):
        pytest.fail("A reduction was started without approval or with invalid inputs")

    monkeypatch.setattr(grid_reduction.subprocess, "run", unexpected_run)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    argv = ["grid_reduction.py", "suite", "--project-root", str(tmp_path / "opf"), "--run-dir", str(tmp_path / "runs")]
    if check_failure:
        argv.append("--execute")
        monkeypatch.setattr(
            grid_reduction, "preflight_grid", lambda settings: {"ready": False, "errors": ["missing fixture inputs"]}
        )
    monkeypatch.setattr(sys, "argv", argv)
    assert grid_reduction.main() == (1 if check_failure else 0)
    paths = sorted((tmp_path / "runs").glob("*.yaml"))
    assert {path.stem for path in paths} == {
        f"{variant}_{year}_{budget}k"
        for variant, budget in [("maintenance", 256), ("maintenance", 128)]
        for year in (2025, 2030, 2040)
    }
    for path in paths:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert path.stem.endswith(f"_{config['k_total']}k")
        assert config["network_case_suffix"].endswith(f"_{config['k_total']}k")
        assert config["sync_collapse"] == path.stem.startswith("fcuc_")
        assert config["fixed_islands"]["enabled"]
        assert config["methods"] == [DEFAULT_METHOD]


@pytest.mark.parametrize("budgets,expected", [(["128"], {128}), (["256", "128", "256"], {256, 128})])
def test_suite_executes_each_maintenance_budget_once_after_all_checks(tmp_path, monkeypatch, budgets, expected):
    from grid import grid_reduction

    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    checked, executed, prepared = [], [], []

    def preflight(settings):
        checked.append(settings["k_total"])
        return {"ready": True, "errors": []}

    def run(command, *, stdout, **kwargs):
        assert set(checked) == expected
        assert prepared == [2030]
        config = yaml.safe_load(Path(command[-1]).read_text(encoding="utf-8"))
        executed.append(config["k_total"])
        assert Path(stdout.name).stem == f"maintenance_2030_{config['k_total']}k"

    monkeypatch.setattr(grid_reduction, "preflight_grid", preflight)
    monkeypatch.setattr(
        grid_reduction, "prepare_tyndp_country_weights", lambda settings: prepared.append(settings["target_year"])
    )
    monkeypatch.setattr(grid_reduction.subprocess, "run", run)
    args = [
        "--project-root",
        str(tmp_path / "opf"),
        "--run-dir",
        str(tmp_path / "runs"),
        "--variants",
        "maintenance",
        "maintenance",
        "--target-years",
        "2030",
        "2030",
        "--maintenance-k",
        *budgets,
        "--jobs",
        "2",
        "--execute",
    ]
    assert grid_reduction.run_reduction_suite(args) == 0
    assert len(checked) == len(executed) == len(expected)
    assert set(executed) == expected
    assert len(list((tmp_path / "runs").glob("*.yaml"))) == len(expected)


@pytest.mark.parametrize("option,values", [("--fcuc-k", ["0"]), ("--maintenance-k", ["256", "-1"]), ("--jobs", ["0"])])
def test_suite_rejects_invalid_budgets_before_writing_configs(tmp_path, option, values):
    from grid.grid_reduction import run_reduction_suite

    run_dir = tmp_path / "runs"
    with pytest.raises(SystemExit) as exc:
        run_reduction_suite(["--project-root", str(tmp_path / "opf"), "--run-dir", str(run_dir), "--variants", option[2:-2], "--target-years", "2030", option, *values])
    assert exc.value.code == 2
    assert not run_dir.exists()


def test_feature_affinity_uses_cf_differences_and_only_physical_edges():
    features = np.array([[0.0, 1.0], [0.1, 0.9], [0.9, 0.1], [1.0, 0.0]])
    gram = features @ features.T
    affinity = feature_affinity(gram, topology(4)).toarray()
    assert affinity[0, 1] > affinity[1, 2]
    assert affinity[0, 3] == 0
    assert np.allclose(affinity, affinity.T)
    assert np.all(affinity.diagonal() == 0)
    assert np.allclose(affinity, feature_affinity(100 * gram, topology(4)).toarray())
    assert np.allclose(feature_affinity(np.ones((4, 4)), topology(4)).toarray(), topology(4).toarray())


def test_effective_reactance_spectral_kernel_does_not_square_distance_again():
    lines = pd.DataFrame(
        {"bus0": ["a", "b", "a", "outside"], "bus1": ["b", "c", "outside", "b"], "x": [1.0, 2.0, 1.0, 1.0]}
    )
    gram = electrical_feature_gram(["a", "b", "c", "outside"], lines, ["a", "b", "c"])
    affinity = feature_affinity(gram, topology(3)).toarray()
    # a-b: 1 ohm in parallel with the 2 ohm external path; b-c: 2 ohm.
    distances = np.array([2 / 3, 2.0])
    assert np.allclose(affinity[[0, 1], [1, 2]], np.exp(-distances / np.median(distances)))


@pytest.mark.parametrize("tau", [0.0, -1.0, np.nan, np.inf])
def test_feature_spectral_rejects_invalid_bandwidth(tau, tmp_path):
    with pytest.raises(ValueError, match="spectral_tau_scale"):
        feature_affinity(np.eye(3), topology(3), tau_scale=tau)
    config = tmp_path / "invalid_spectral.yaml"
    config.write_text(yaml.safe_dump({"spectral_tau_scale": tau}), encoding="utf-8")
    with pytest.raises(ValueError, match="spectral_tau_scale"):
        resolve_grid_settings(argparse.Namespace(config=config))


def test_feature_spectral_retains_edges_for_tiny_bandwidth_and_rejects_disconnected_input():
    affinity = feature_affinity(np.diag([0.0, 0.0, 1.0]), topology(3), tau_scale=1e-300)
    assert affinity[1, 2] == pytest.approx(1e-12, abs=1e-24)
    with pytest.raises(ValueError, match="connected components"):
        feature_affinity(np.eye(3), sparse.csr_matrix((3, 3)))


def test_spectral_partition_repair_preserves_connected_labels_and_exact_budget():
    graph = topology(6)
    initial = np.array([0, 0, 1, 1, 2, 2])
    assert same_partition(connected_spectral_partition(initial, graph, 3), initial)
    broken = np.array([0, 1, 0, 1, 0, 1])
    repaired = connected_spectral_partition(broken, graph, 2)
    assert len(np.unique(repaired)) == 2
    for label in np.unique(repaired):
        positions = np.flatnonzero(repaired == label)
        assert positions[-1] - positions[0] + 1 == len(positions)
    assert np.array_equal(repaired, connected_spectral_partition(broken, graph, 2))


@pytest.mark.parametrize("method", ["res_spectral", "hybrid_spectral"])
def test_feature_spectral_adapter_uses_spectral_solver_and_propagates_failures(method, monkeypatch):
    from grid import grid_reduction as module

    buses = pd.DataFrame({"bus_id": list("abcd"), "country": "FR", "lat": 45.0, "lon": np.arange(4)})
    lines = pd.DataFrame({"bus0": list("abc"), "bus1": list("bcd"), "x": 1.0})
    features = np.array([[0.0], [0.1], [0.9], [1.0]])
    monkeypatch.setattr(module, "build_res_grams", lambda *args: [features @ features.T])
    monkeypatch.setattr(module, "ward_labels", lambda *args: pytest.fail("Spectral must not call Ward"))
    options = dict(k_by_group={("FR",): 2}, group_cols=("country",), method=method, res_profiles={"fixture": True})
    labels = module.cluster_modern(buses, lines, **options)
    assert labels.iloc[0] == labels.iloc[1] != labels.iloc[2] == labels.iloc[3]

    def failed_solver(*args, **kwargs):
        raise ValueError("eigensolver failed")

    monkeypatch.setattr(module, "_spectral_labels", failed_solver)
    with pytest.raises(ValueError, match="eigensolver failed"):
        module.cluster_modern(buses, lines, **options)


def test_spectral_hybrid_weight_zero_matches_res_and_one_uses_only_electrical_geometry():
    res = np.array([[0.0], [0.1], [0.9], [1.0]])
    res = res @ res.T
    lines = pd.DataFrame({"bus0": list("abc"), "bus1": list("bcd"), "x": [1.0, 10.0, 1.0]})
    electrical = electrical_feature_gram(list("abcd"), lines, list("abcd"))
    for weight, expected in [(0.0, res), (1.0, electrical)]:
        actual = feature_affinity(hybrid_gram(res, electrical, weight), topology(4)).toarray()
        assert np.allclose(actual, feature_affinity(expected, topology(4)).toarray())


def test_suite_prepares_both_fcuc_budgets_for_each_requested_year(tmp_path):
    from grid.grid_reduction import run_reduction_suite

    run_dir = tmp_path / "runs"
    assert (
        run_reduction_suite(
            [
                "--project-root",
                str(tmp_path / "opf"),
                "--run-dir",
                str(run_dir),
                "--variants",
                "fcuc",
                "--fcuc-k",
                "128",
                "256",
                "128",
                "--target-years",
                "2030",
                "2040",
                "--methods",
                "res_spectral",
                "hybrid_spectral",
            ]
        )
        == 0
    )
    paths = sorted(run_dir.glob("*.yaml"))
    assert {path.stem for path in paths} == {f"fcuc_{year}_{k}k" for year in (2030, 2040) for k in (128, 256)}
    for path in paths:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert config["sync_collapse"] is True
        assert config["methods"] == ["res_spectral", "hybrid_spectral"]
        assert config["network_case_suffix"] == f"_without_A3_{config['k_total']}k"


def test_suite_rejects_fcuc_grids_for_2025(tmp_path):
    from grid.grid_reduction import run_reduction_suite

    with pytest.raises(SystemExit):
        run_reduction_suite(
            ["--project-root", str(tmp_path / "opf"), "--run-dir", str(tmp_path / "runs"), "--variants", "fcuc", "--target-years", "2025"]
        )


@pytest.mark.parametrize("year,storage_hours", [(1982, 1752), (1984, 1757), (1982, 53)])
def test_hourly_grams_read_storage_chunks_once_without_changing_blocks(year, storage_hours):
    from types import SimpleNamespace

    time = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left")
    values = np.random.default_rng(91).random((len(time), 2, 3)).astype(np.float32)
    cf = xr.DataArray(values, dims=("time", "y", "x"), coords={"time": time}).transpose("y", "time", "x")
    weights = sparse.csr_matrix([[0.0, 0.25, 0.0, 0.75, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    expected = accumulate_hourly_grams(cf, weights, [np.arange(2)], year=year, block_hours=168)[0]
    reads = []

    def read(**indexers):
        reads.append(indexers["time"])
        return cf.isel(**indexers)

    stored = SimpleNamespace(
        time=cf.time,
        dims=cf.dims,
        sizes=cf.sizes,
        encoding={"chunksizes": (2, storage_hours, 3)},
        isel=read,
    )
    actual = accumulate_hourly_grams(stored, weights, [np.arange(2)], year=year, block_hours=168)[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)
    assert reads == [slice(start, start + storage_hours) for start in range(0, len(time), storage_hours)]


def _entsoe_month(path, *, r3, start, hours, values):
    """One monthly ActualTotalLoad export in the old or the republished (r3) format."""
    timestamps = pd.date_range(start, periods=hours, freq="h")
    rows = []
    for code, value in values.items():
        for timestamp in timestamps:
            rows.append((timestamp.strftime("%Y-%m-%d %H:%M:%S"), "PT60M", code, value))
    columns = (
        ["DateTime(UTC)", "ResolutionCode", "AreaMapCode", "TotalLoad[MW]"]
        if r3
        else ["DateTime", "ResolutionCode", "MapCode", "TotalLoadValue"]
    )
    pd.DataFrame(rows, columns=columns).to_csv(path, sep="\t", index=False)


def test_entsoe_rows_read_both_export_formats_and_count_overlaps_once(tmp_path):
    from grid.grid_reduction import read_entsoe_country_mean_load, read_entsoe_load_rows

    _entsoe_month(tmp_path / "2025_01_ActualTotalLoad_6.1.A.csv", r3=False, start="2025-01-01", hours=4,
                  values={"FR": 100.0})
    # June exists in both formats; the r3 values win, the hours count once.
    _entsoe_month(tmp_path / "2025_06_ActualTotalLoad_6.1.A.csv", r3=False, start="2025-06-01", hours=4,
                  values={"FR": 999.0})
    _entsoe_month(tmp_path / "2025_06_ActualTotalLoad_6.1.A_r3.csv", r3=True, start="2025-06-01", hours=4,
                  values={"FR": 200.0})
    _entsoe_month(tmp_path / "2025_07_ActualTotalLoad_6.1.A_r3.csv", r3=True, start="2025-07-01", hours=4,
                  values={"FR": 300.0})

    rows = read_entsoe_load_rows(tmp_path, year=2025, excluded_map_codes=[])
    means = read_entsoe_country_mean_load(tmp_path, year=2025, excluded_map_codes=[])

    assert len(rows) == 12
    assert means["FR"] == pytest.approx(200.0)


def test_historical_load_means_reject_ni_only_gb_and_add_ni_and_cluster_members(tmp_path):
    from grid.grid_reduction import read_historical_country_load_means

    clusters = pd.DataFrame({"source_country": ["DE", "LU"], "target_country": ["A2", "A2"]})
    legacy = tmp_path / "country_load_mean_maintenance.csv"
    pd.DataFrame({"country": ["A2", "GB", "IE"], "country_load_mean_mw": [54074.4, 775.9, 3741.4]}).to_csv(
        legacy, sep=";", index=False
    )
    with pytest.raises(ValueError, match="Northern Ireland only"):
        read_historical_country_load_means(legacy, clusters, network_countries=["A2", "GB", "IE"])
    # Grids without GB buses may still use such a file.
    assert read_historical_country_load_means(legacy, clusters, network_countries=["A2", "IE"])["A2"] == 54074.4

    current = tmp_path / "country_load_mean_2025.csv"
    pd.DataFrame(
        {"country": ["DE", "LU", "GB", "NI", "IE"], "country_load_mean_mw": [52960.0, 553.0, 34438.0, 761.0, 3861.0]}
    ).to_csv(current, sep=";", index=False)
    means = read_historical_country_load_means(current, clusters, network_countries=["A2", "GB", "IE"])

    assert means.to_dict() == pytest.approx({"A2": 53513.0, "GB": 35199.0, "IE": 3861.0})

    mixed = tmp_path / "mixed.csv"
    pd.DataFrame({"country": ["A2", "DE"], "country_load_mean_mw": [1.0, 1.0]}).to_csv(mixed, sep=";", index=False)
    with pytest.raises(ValueError, match="both the country clusters"):
        read_historical_country_load_means(mixed, clusters, network_countries=["A2"])
