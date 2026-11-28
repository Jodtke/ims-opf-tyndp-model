"""Shared labels, colours, and axis styling for publication figures."""

from __future__ import annotations

import math

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from cmcrameri import cm as cmc
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    LogLocator,
    NullFormatter,
    SymmetricalLogLocator,
)

WEEKS = tuple(range(1, 53))
PROFILE_ORDER = ("jan_dec", "w17_w16")
PROFILE_LABELS = {
    "jan_dec": "Jan-Dec",
    "w17_w16": "Apr-Apr",
}
PROFILE_FILE_LABELS = {
    "jan_dec": "jan_dec",
    "w17_w16": "apr_apr",
}
PROFILE_START_WEEKS = {
    "jan_dec": 1,
    "w17_w16": 17,
}
MONTH_LABELS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
MODEL_ORDER = (
    "n128-Heur",
    "n128-MIP",
    "n256-Heur",
    "n256-MIP",
    "n32-Heur",
    "n32-MIP",
)
STRESS_MODEL_ORDER = ("n128-MIP", "n256-MIP", "n32-MIP")

# Dark blue marks low availability, large shortfalls and large maintenance outages.
THERMAL_AVAILABILITY_HEATMAP_CMAP = cmc.batlow.with_extremes(bad="#F2F2F2")
ENS_HEATMAP_CMAP = cmc.batlow_r
MAINTENANCE_HEATMAP_CMAP = cmc.batlow_r
ENS_SCATTER_CMAP = cmc.batlow

# Unordered series use the first entries of batlowS in the supplied order.
# Line styles and markers additionally distinguish networks and methods.
CATEGORY_SERIES = tuple(tuple(rgb[:3]) for rgb in cmc.batlowS.colors)
BATLOW_BLUE, BATLOW_PINK = CATEGORY_SERIES[:2]
MAP_WATER_COLOR = "#f5f5f5"
MAP_BORDER_COLOR = "#999999"
TRANSMISSION_COLOURS = dict(zip(("AC", "DC"), CATEGORY_SERIES))
RESOURCE_ORDER = (
    "Lignite", "Coal-derived gas", "Gas", "Hard Coal", "Oil", "Oil shale", "Peat", "Nuclear",
    "Wind onshore", "Wind offshore", "PV", "Hydro", "Other RES", "DSR", "BESS",
)
CATEGORY_ORDER = tuple(resource for resource in RESOURCE_ORDER if resource not in {"Oil shale", "Coal-derived gas"})
CATEGORY_COLORS = {name: mpl.colors.to_hex(rgb) for name, rgb in zip(RESOURCE_ORDER, CATEGORY_SERIES)}
ANNUAL_ENS_SYMLOG_THRESHOLD_GWH = 1.0
ANNUAL_ENS_LOG_BASE = 10.0
ANNUAL_ENS_MINOR_SUBS = tuple(range(2, 10))
MODEL_COLOURS = {
    label: mpl.colors.to_hex(colour)
    for label, colour in zip(MODEL_ORDER, CATEGORY_SERIES)
}
HEURISTIC_COLOURS_BY_MODEL = {
    "n128-Heur": MODEL_COLOURS["n128-Heur"],
    "n128-MIP": MODEL_COLOURS["n128-Heur"],
    "n256-Heur": MODEL_COLOURS["n256-Heur"],
    "n256-MIP": MODEL_COLOURS["n256-Heur"],
    "n32-Heur": MODEL_COLOURS["n32-Heur"],
    "n32-MIP": MODEL_COLOURS["n32-Heur"],
}
MODEL_LINESTYLES = {
    "n128-Heur": (0, (5, 2)),
    "n128-MIP": "-",
    "n256-Heur": (0, (5, 2)),
    "n256-MIP": "-",
    "n32-Heur": (0, (5, 2)),
    "n32-MIP": "-",
}
MODEL_MARKERS = {
    "n128-Heur": "o",
    "n128-MIP": "o",
    "n256-Heur": "s",
    "n256-MIP": "s",
    "n32-Heur": "D",
    "n32-MIP": "D",
}
STRESS_MARKERS = {
    "n128-MIP": "^",
    "n256-MIP": "s",
    "n32-MIP": "o",
}
COUNTRY_MODEL_GRID = (
    ("n128-Heur", "n256-Heur", "n32-Heur"),
    ("n128-MIP", "n256-MIP", "n32-MIP"),
)
COUNTRY_DISPLAY_AGGREGATION = {
    "A2": "DE+LU",
    "A4": "RS+XK",
    "DE": "DE+LU",
    "LU": "DE+LU",
    "RS": "RS+XK",
    "XK": "RS+XK",
}
TMS_CLASS_ORDER = ("Internal AC", "Cross-border AC", "DC")
TMS_CLASS_COLOURS = {
    "Internal AC": TRANSMISSION_COLOURS["AC"],
    "Cross-border AC": CATEGORY_SERIES[2],
    "DC": TRANSMISSION_COLOURS["DC"],
}
GUARD_LABELS = {
    "eg": "Export Guard",
    "ng": "No Export Guard",
}
GUARD_FACET_LABELS = {
    "eg": "Export limit",
    "ng": "No export limit",
}
ENS_SNAPSHOT_DURATION_H = 1.0
MW_PER_GW = 1000.0
COMBINED_STUDY_YEARS = (2025, 2030, 2040)
ENS_RUN_METADATA_COLUMNS = (
    "dataset",
    "profile",
    "target_year",
    "guard",
    "guard_label",
    "family",
    "method",
    "model_label",
    "run_name",
    "run_dir",
    "output_suffix",
)


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.prop_cycle": mpl.cycler(color=CATEGORY_SERIES),
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 11,
            "axes.labelpad": 2.0,
            "axes.edgecolor": "#4A4A4A",
            "axes.linewidth": 0.7,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#D8D8D8",
            "grid.linewidth": 0.5,
            "grid.alpha": 0.75,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def annotate_year_facet(axis: plt.Axes, label: str) -> None:
    axis.annotate(label, xy=(1, 0.5), xycoords="axes fraction", xytext=(4, 0),
                  textcoords="offset points", ha="left", va="center", rotation=270,
                  fontsize=11.5, fontweight="bold")


def position_shared_axis_titles(figure: plt.Figure) -> None:
    """Leave three points between a shared title and the outer tick labels."""
    xlabel, ylabel = figure._supxlabel, figure._supylabel
    if xlabel is None and ylabel is None:
        return
    panels = [ax for ax in figure.axes if ax.get_visible() and ax.get_subplotspec() is not None]
    if not panels:
        return
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    gap = renderer.points_to_pixels(3)
    for label, dimension in ((xlabel, "x"), (ylabel, "y")):
        if label is None or not label.get_visible():
            continue
        boxes = [ax.bbox for ax in panels]
        for ax in panels:
            axis = ax.xaxis if dimension == "x" else ax.yaxis
            extent = axis.get_tightbbox(renderer)
            if extent is not None:
                boxes.append(extent)
        title = label.get_window_extent(renderer)
        x, y = label.get_position()
        if dimension == "x":
            delta = min(box.y0 for box in boxes) - gap - title.y1
            label.set_y(y + delta / figure.bbox.height)
        else:
            delta = min(box.x0 for box in boxes) - gap - title.x1
            label.set_x(x + delta / figure.bbox.width)


def annual_ens_decade_upper(maximum: float) -> float:
    """Return a padded full-decade upper limit for annual ENS plots."""
    if not math.isfinite(maximum) or maximum <= 0:
        return ANNUAL_ENS_SYMLOG_THRESHOLD_GWH
    exponent = max(
        0,
        math.ceil(math.log10(maximum / ANNUAL_ENS_SYMLOG_THRESHOLD_GWH)),
    )
    upper_decade = ANNUAL_ENS_SYMLOG_THRESHOLD_GWH * (
        ANNUAL_ENS_LOG_BASE**exponent
    )
    return max(maximum, upper_decade) * 1.025


def style_annual_ens_y_axis(
    axis: plt.Axes,
    *,
    use_symlog: bool,
    use_log: bool,
    maximum: float,
) -> None:
    """Apply legible logarithmic ticks to an annual ENS axis."""
    if use_symlog:
        axis.set_yscale(
            "symlog",
            base=ANNUAL_ENS_LOG_BASE,
            linthresh=ANNUAL_ENS_SYMLOG_THRESHOLD_GWH,
            linscale=0.8,
        )
        max_exponent = max(
            0,
            math.ceil(
                math.log10(
                    max(maximum, ANNUAL_ENS_SYMLOG_THRESHOLD_GWH)
                    / ANNUAL_ENS_SYMLOG_THRESHOLD_GWH
                )
            ),
        )
        major_ticks = [0.0] + [
            ANNUAL_ENS_SYMLOG_THRESHOLD_GWH
            * (ANNUAL_ENS_LOG_BASE**exponent)
            for exponent in range(max_exponent + 1)
        ]
        axis.yaxis.set_major_locator(FixedLocator(major_ticks))
        axis.yaxis.set_minor_locator(
            SymmetricalLogLocator(
                base=ANNUAL_ENS_LOG_BASE,
                linthresh=ANNUAL_ENS_SYMLOG_THRESHOLD_GWH,
                subs=ANNUAL_ENS_MINOR_SUBS,
            )
        )
        axis.set_ylim(bottom=0.0, top=annual_ens_decade_upper(maximum))
    elif use_log:
        axis.set_yscale("log", base=ANNUAL_ENS_LOG_BASE)
        axis.yaxis.set_major_locator(
            LogLocator(base=ANNUAL_ENS_LOG_BASE, subs=(1.0,))
        )
        axis.yaxis.set_minor_locator(
            LogLocator(
                base=ANNUAL_ENS_LOG_BASE,
                subs=ANNUAL_ENS_MINOR_SUBS,
            )
        )
    else:
        axis.set_ylim(bottom=0.0, top=max(maximum * 1.08, 1.0))
    axis.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value:,.0f}")
    )
    if use_symlog or use_log:
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.tick_params(
            axis="y",
            which="minor",
            length=2.4,
            width=0.45,
            color="#777777",
        )
        axis.grid(
            True,
            axis="y",
            which="minor",
            color="#BEBEBE",
            linewidth=0.32,
            alpha=0.22,
        )


SCHEMATIC_PALETTE = "batlow"


def crameri_colormap(reverse: bool = False, name: str = SCHEMATIC_PALETTE):
    """Sequential Crameri map; ``reverse`` gives the _r version (light = low)."""
    return getattr(cmc, name + ("_r" if reverse else ""))


def contrast_on_white(colour) -> float:
    """WCAG contrast ratio of an RGB colour against white."""
    rgb = np.asarray(colour[:3], dtype=float)
    rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return 1.05 / (float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) + 0.05)


def text_on_fill(colour) -> str:
    """Keep step numbers and headings legible on either stage colour."""
    return "white" if contrast_on_white(colour) >= 4.5 else "#171717"


def crameri_categorical(n: int | None = None) -> list[tuple[float, float, float]]:
    """Return the first n colours in the supplied batlowS sequence."""
    return list(CATEGORY_SERIES[:n])
