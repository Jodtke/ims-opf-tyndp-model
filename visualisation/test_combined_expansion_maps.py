import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
import pandas as pd
import pytest
from pyproj import Transformer
from shapely.geometry import MultiPolygon, box
from shapely.plotting import patch_from_polygon

from visualisation.build_combined_expansion_maps import (
    BASE_GRID_COLOR, CORRIDOR_COLORS, OFFSHORE_GRID_COLOR, add_coastal_lines,
    capacity_linewidth, corridor_capacity_additions, positive_additions, regional_resources,
)
from visualisation.publication_style import MAP_WATER_COLOR, contrast_on_white


@pytest.mark.parametrize("land_color, water_color", [(BASE_GRID_COLOR, OFFSHORE_GRID_COLOR), *CORRIDOR_COLORS.values()])
def test_corridor_crossing_water_changes_shade_at_both_coasts(land_color, water_color):
    # Both endpoints are on land. The stroke across the strait takes the offshore shade.
    land = MultiPolygon([box(0, 0, 1, 1), box(2, 0, 3, 1)])
    fig, ax = plt.subplots()
    try:
        ax.set(xlim=(0, 3), ylim=(0, 1), facecolor=MAP_WATER_COLOR)
        land_patch = patch_from_polygon(land, facecolor="#011959")
        ax.add_patch(land_patch)
        add_coastal_lines(ax, [[(.1, .5), (2.9, .5)]], land_patch.get_path(),
                         land_color, water_color, linewidths=3, zorder=3)
        fig.canvas.draw()
        pixels = np.asarray(fig.canvas.buffer_rgba())
        for x, color in ((.5, land_color), (1.5, water_color), (2.5, land_color)):
            col, row = np.rint(ax.transData.transform((x, .5))).astype(int)
            np.testing.assert_allclose(pixels[-1 - row, col, :3] / 255, to_rgb(color), atol=1/255)
        assert to_rgb(water_color) != to_rgb(MAP_WATER_COLOR)
    finally:
        plt.close(fig)


def test_regional_totals_keep_storage_separate_from_generation():
    frame = pd.DataFrame({"bus_id": ["a", "b", "a"], "lon": [10., 10., 10.], "lat": [50., 50., 50.],
                          "category": ["Gas", "Gas", "BESS"], "added_mw": [100., 200., 400.]})
    totals = regional_resources(frame, box(0, 0, 10_000_000, 10_000_000))
    assert len(totals) == 2
    assert totals.set_index("category").added_mw.to_dict() == {"Gas": 300., "BESS": 400.}


def projected_resources(points, capacities):
    lon, lat = Transformer.from_crs(3035, 4326, always_xy=True).transform(*zip(*points))
    return pd.DataFrame(dict(bus_id=[str(i) for i in range(len(points))], lon=lon, lat=lat,
                             category="Gas", added_mw=capacities))


def test_pie_uses_contributing_land_bus_not_offshore_centroid_or_empty_bus():
    resources = projected_resources([(4_010_000, 3_010_000), (4_030_000, 3_010_000),
                                     (4_025_000, 3_010_000)], [10., 30., 0.])
    land = box(4_009_000, 3_009_000, 4_011_000, 3_011_000).union(
        box(4_029_000, 3_009_000, 4_031_000, 3_011_000))
    result = regional_resources(resources, land).iloc[0]
    assert result.representative_bus_id == "1"
    assert result.plot_lon == resources.lon.iloc[1]
    assert result.plot_lat == resources.lat.iloc[1]
    assert result.added_mw == 40
    assert result.position_method == "representative_land_bus"
    assert regional_resources(resources.sample(frac=1, random_state=2), land).iloc[0].equals(result)


def test_coastal_snap_is_bounded_and_keeps_source_coordinates():
    resources = projected_resources([(4_010_000, 3_010_000)], [10.])
    original = resources.copy()
    coast = box(4_009_000, 3_009_000, 4_009_500, 3_011_000)
    result = regional_resources(resources, coast).iloc[0]
    assert result.position_method == "representative_bus_coastal_snap"
    assert result.coastal_shift_m == pytest.approx(500, abs=.01)
    assert result.source_lon == original.lon.iloc[0]
    offshore = regional_resources(resources, box(4_000_000, 3_000_000, 4_005_000, 3_015_000)).iloc[0]
    assert offshore.position_method == "representative_offshore_bus"
    assert offshore.plot_lon == offshore.source_lon
    pd.testing.assert_frame_equal(resources, original)


def test_only_numerical_negative_additions_are_clipped():
    assert positive_additions(pd.Series([-1e-12, 5.])).tolist() == [0., 5.]
    for values in ([-1.], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            positive_additions(pd.Series(values))


def test_width_uses_exported_increment_for_ac_and_dc():
    edges = pd.DataFrame({"element_id": ["a", "b", "c"], "kind": ["AC", "DC", "DC"],
                          "baseline_mw": [3000., 500., 0.], "addition": [2., 1500., 1500.]})
    ac = pd.DataFrame({"line_id": ["a"], "s_nom": [4500.]})
    dc = pd.DataFrame({"link_id": ["b", "c"], "p_nom": [2000., 1500.]})
    result = corridor_capacity_additions(edges, ac, dc)
    assert result.added_capacity_mw.tolist() == [1500., 1500., 1500.]
    widths = capacity_linewidth(result.added_capacity_mw)
    assert widths[0] == widths[1] == widths[2]
    assert capacity_linewidth(6000) == pytest.approx(2 * capacity_linewidth(1500))
