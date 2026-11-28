import cmcrameri.cm as cmc
import pandas as pd
import pytest
from matplotlib.colors import to_rgb

from visualisation.build_weather_scenario_figures import latex_table, weather_year_labels
from visualisation.publication_style import (
    BATLOW_BLUE, BATLOW_PINK, ENS_HEATMAP_CMAP, ENS_SCATTER_CMAP, MAINTENANCE_HEATMAP_CMAP,
    MODEL_COLOURS, MODEL_LINESTYLES, THERMAL_AVAILABILITY_HEATMAP_CMAP, contrast_on_white,
    crameri_categorical, text_on_fill,
)


def test_categorical_colours_keep_the_published_sequence():
    assert crameri_categorical(7) == [tuple(rgb[:3]) for rgb in cmc.batlowS.colors[:7]]
    assert text_on_fill(BATLOW_BLUE) == "white"
    assert contrast_on_white(to_rgb(text_on_fill(BATLOW_PINK))) > 10


def test_heatmap_endpoints_and_method_styles():
    dark_blue, pale_pink = cmc.batlow(0.0), cmc.batlow(1.0)
    for cmap in (THERMAL_AVAILABILITY_HEATMAP_CMAP, ENS_SCATTER_CMAP):
        assert (cmap(0.0), cmap(1.0)) == (dark_blue, pale_pink)
        assert cmap(0.5) == cmc.batlow(0.5)
    for cmap in (ENS_HEATMAP_CMAP, MAINTENANCE_HEATMAP_CMAP):
        assert (cmap(0.0), cmap(1.0)) == (pale_pink, dark_blue)
        assert cmap(0.5) == cmc.batlow_r(0.5)
    for network in ("n128", "n256"):
        mip, heur = f"{network}-MIP", f"{network}-Heur"
        assert MODEL_COLOURS[mip] != MODEL_COLOURS[heur]
        assert MODEL_LINESTYLES[mip] == "-"
        assert MODEL_LINESTYLES[heur] == (0, (5, 2))


def test_weather_years_run_from_23_april_to_22_april():
    dates = pd.to_datetime(["1996-04-22", "1996-04-23", "1997-01-01", "1997-04-22", "1997-04-23"])
    assert list(weather_year_labels(dates)) == [1995, 1996, 1996, 1996, 1997]


def test_latex_table_names_each_target_year_once():
    rows = [dict(target_year=year, rank=rank, weather_year=label, severity=40.0 - rank, event_days=50, events=10,
                 longest_event_days=12, peak_residual_load_gw=367.3, rank_p95=1, rank_p98=1, rank_p99=2)
            for year in (2030, 2040) for rank, label in ((1, "1996/97"), (2, "1984/85"))]
    tex = latex_table(pd.DataFrame(rows))
    assert tex.count("2030 & ") == 1 and tex.count("2040 & ") == 1
    assert "1996/97 & 39.0 & 50 & 10 & 12 & 367 & 1/1/2" in tex
    assert tex.count(r"\midrule") == 2
