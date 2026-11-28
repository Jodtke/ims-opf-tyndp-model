#!/usr/bin/env python3
"""Picture version of the IMS-GTEP workflow (Figure 1, fig:model-workflow).

The planning loop with real data of the paper128 chain, shown for 2030:
  left       reduced 128-bus grid (Section III), input of the IMS 2025,
  IMS (top, left to right; Sections V and VI)
   1 weather scenarios: weekly peak residual load of the seven representative
     weather years, row height proportional to their probability,
   2 heuristic GMS and TMS schedules, illustrated by thermal capacity under
     maintenance and expected weekly residual load,
   3 Benders GMS showing the maintenance windows of the 16 largest French units,
   4 TMS local search heuristic showing the AC corridors under maintenance
     in the week with the most corridor outages,
  right      maintenance schedules: relative available thermal capacity 2025, 2030, 2040,
  GTEP (bottom, right to left; Section IV)
   5 extreme weather year 1996/97: daily residual load and drought events,
   6 thermal availability: planned maintenance and additional forced outages
     (share of the thermal fleet),
   7 investment options: European totals with their capacity bands,
   8 capacity expansion (deterministic LP): added capacity per bus.
Schedules (2, 3, 4, right): n128-MIP / n128-Heur, export guard, Apr-Apr profile.

Batlow pink marks maintenance and blue marks expansion. Residual load uses
the sequential Batlow scale and categorical lines use batlowS.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cmcrameri.cm as cmc
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from model.data_roots import CEP_INPUT_ROOT, DATA_ROOT, RESULTS_ROOT  # noqa: E402
from visualisation.publication_data import figure_base  # noqa: E402
from visualisation.publication_style import (  # noqa: E402
    BATLOW_BLUE,
    BATLOW_PINK,
    MODEL_COLOURS,
    MODEL_LINESTYLES,
    crameri_categorical,
    crameri_colormap,
    text_on_fill,
)
from visualisation.schematic_grid import load_schematic_grid  # noqa: E402

SCENARIOS = (CEP_INPUT_ROOT / "paper128" / "2030" / "weather_year_reduction" / "scenarios" / "w17_w16"
             / "target_year_2030" / "k07")
CEP_INPUT = DATA_ROOT / "planning" / "inputs" / "paper128" / "2030"
CEP_RESULT = RESULTS_ROOT / "planning" / "paper128" / "2030" / "results"
OUTPUT_NAME = "model_workflow_ims_gtcep.pdf"  # file name used by the paper

W, H = 7.16, 3.42
INK = cmc.grayC(0.10)
MUTED = cmc.grayC(0.36)
GHOST = cmc.grayC(0.80)
GRIDLINE = cmc.grayC(0.66)
LAND = cmc.grayC(0.93)
IMS = BATLOW_PINK
GTEP = BATLOW_BLUE
LINES = crameri_categorical()
MAINTENANCE, ADDED, FORCED = LINES[0], LINES[1], LINES[2]
EVENT_FILL = BATLOW_PINK
TICK = 6.0
START, END = pd.Timestamp("1996-04-23"), pd.Timestamp("1997-04-22")

STYLE = {
    "font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.5, "axes.edgecolor": MUTED,
    "xtick.labelsize": TICK, "ytick.labelsize": TICK, "xtick.major.width": 0.4, "ytick.major.width": 0.4,
    "xtick.major.size": 1.8, "ytick.major.size": 1.8, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "xtick.color": MUTED, "ytick.color": MUTED, "svg.fonttype": "none", "pdf.fonttype": 42,
    "figure.facecolor": "white", "savefig.facecolor": "white",
}



# --------------------------------------------------------------------------- data

def table(dataset, name):
    return pd.read_csv(figure_base() / dataset / "w17_w16" / "tables" / f"{name}.csv", low_memory=False)


def grid():
    return load_schematic_grid(2030)


def scenarios():
    features = pd.read_csv(SCENARIOS / "weather_year_reduction_features_target_year_2030_k07.csv", sep=";")
    selection = pd.read_csv(SCENARIOS / "weather_year_selection_target_year_2030_k07.csv", sep=";")
    selection = selection.sort_values("year")
    columns = [f"residual_load_w{w:02d}" for w in range(1, 53)]
    profiles = features.set_index("year").loc[selection["year"], columns] / 1e3
    return profiles, selection.set_index("year")["cluster_weight"]


def capacity_tables():
    frames = [table("actual2025", "relative_available_capacity_weekly"),
              table("tyndp2024", "relative_available_capacity_weekly")]
    capacity = pd.concat(frames, ignore_index=True)
    return capacity[(capacity["family"] == "n128") & (capacity["guard"] == "eg")]


def unit_events(country="FR", units=16):
    """Maintenance windows of the largest units of one country (2030, n128-MIP)."""
    events = table("tyndp2024", "thermal_unit_maintenance_events")
    events = events[(events["target_year"] == 2030) & (events["model_label"] == "n128-MIP")
                    & (events["country"] == country)]
    largest = (events.groupby("unit_id")["installed_capacity_mw"].max().sort_values(ascending=False)
               .head(units).index)
    chosen = events[events["unit_id"].isin(largest)]
    return country, chosen.sort_values(["week_start", "installed_capacity_mw"], ascending=[True, False])


def corridor_events():
    events = table("tyndp2024", "transmission_maintenance_events")
    events = events[(events["target_year"] == 2030) & (events["model_label"] == "n128-MIP")
                    & (events["element_type"] == "AC")]
    active = {w: events[(events["week_start"] <= w) & (events["week_end"] >= w)] for w in range(1, 53)}
    week = max(active, key=lambda w: active[w]["element_id"].nunique())
    pairs = set()
    for element in active[week]["element_id"].unique():
        u, v = element.split("_", 1)[1].split("__")
        pairs.add((u, v))
    return week, pairs


def stress_year():
    daily = pd.read_csv(CEP_INPUT / "weather_selection_daily.csv", parse_dates=["date"]).set_index("date")
    residual = daily["residual_load_mw"].loc[START:END] / 1e3
    metrics = pd.read_csv(CEP_INPUT / "weather_selection_metrics.csv").set_index("weather_year")
    events = pd.read_csv(CEP_INPUT / "weather_selection_events.csv", parse_dates=["start", "end"])
    events = events[(events["end"] >= START) & (events["start"] <= END)]
    return residual, events, float(metrics.loc[1996, "threshold_mw"]) / 1e3


def availability():
    data = np.load(CEP_INPUT / "availability" / "combined_1996.npz")
    units = pd.read_csv(CEP_INPUT / "availability" / "units_1996.csv").set_index("plant_id")
    weight = units["installed_capacity_mw"].reindex(data["plant_id"]).fillna(0.0).to_numpy()
    weight = weight / weight.sum()
    planned = weight @ data["planned_unavailable_pu"].astype(float)
    forced = weight @ data["additional_forced_unavailable_pu"].astype(float)
    days = len(planned) // 24
    return (planned[:days * 24].reshape(days, 24).mean(axis=1),
            forced[:days * 24].reshape(days, 24).mean(axis=1))


def options():
    totals = pd.read_csv(CEP_INPUT / "eu_totals.csv").set_index("carrier")
    order = [("pv", "PV"), ("onwind", "Onshore"), ("offwind", "Offshore"), ("ccgt", "CCGT"),
             ("ocgt", "OCGT"), ("bess", "BESS")]
    return [(label, *(totals.loc[carrier, column] / 1e3 for column in
                      ("nt_total_mw", "feasible_low_mw", "feasible_high_mw"))) for carrier, label in order]


def additions():
    added = pd.concat([pd.read_csv(CEP_RESULT / f"{name}.csv")[["bus_id", "added_mw"]]
                       for name in ("res_classes", "gas", "bess")])
    return added.groupby("bus_id")["added_mw"].sum() / 1e3


# --------------------------------------------------------------------------- panels

def clean(ax, left=False, bottom=True):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    if not left:
        ax.set_yticks([])


def week_axis(ax, labels=True):
    ax.set_xlim(0.5, 52.5)
    ax.set_xticks([1, 27])
    ax.set_xticklabels(["Apr", "Oct"] if labels else [])


def draw_map(ax, net, highlight=(), bubbles=None):
    net["land"].plot(ax=ax, color=LAND, linewidth=0, zorder=0)
    ax.add_collection(LineCollection(list(net["ac"].values()), colors=[GRIDLINE], linewidths=0.35, zorder=1))
    ax.add_collection(LineCollection(net["dc"], colors=[GRIDLINE], linewidths=0.35, linestyles=(0, (2, 1.2)),
                                     zorder=1))
    if highlight:
        segments = [net["ac"].get(pair) or net["ac"].get(pair[::-1]) for pair in highlight]
        ax.add_collection(LineCollection([s for s in segments if s is not None], colors=[MAINTENANCE],
                                         linewidths=1.0, capstyle="round", zorder=2))
    xy = np.array(list(net["position"].values()))
    ax.scatter(xy[:, 0], xy[:, 1], s=0.6, color=INK, linewidths=0, zorder=3)
    if bubbles is not None:
        known = bubbles[bubbles.index.isin(list(net["position"]))]
        points = np.array([net["position"][bus] for bus in known.index])
        ax.scatter(points[:, 0], points[:, 1], s=0.7 * known.to_numpy(), facecolor=ADDED, edgecolor=INK,
                   linewidths=0.3, alpha=0.85, zorder=4)
    xy = np.array(list(net["position"].values()))
    (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
    mx, my = 0.04 * (x1 - x0), 0.04 * (y1 - y0)
    ax.set_xlim(x0 - mx, x1 + mx)
    ax.set_ylim(y0 - my, y1 + my)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()


def draw_scenarios(fig, ax, profiles, weights):
    """Weeks x representative years, row height proportional to the probability."""
    edges = np.concatenate([[0.0], np.cumsum(weights.to_numpy())])
    edges = edges / edges[-1]
    cmap = crameri_colormap()
    norm = plt.Normalize(*np.percentile(profiles.to_numpy(), [1, 99]))
    ax.pcolormesh(np.arange(0.5, 53), edges, profiles.to_numpy(), cmap=cmap, norm=norm, edgecolors="none",
                  linewidth=0, shading="flat", rasterized=False)
    for edge in edges[1:-1]:
        ax.axhline(edge, color="white", linewidth=0.6)
    ax.set_ylim(1, 0)
    week_axis(ax)
    clean(ax, bottom=False)
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.03 / W, pos.y0 + 0.12 * pos.height, 0.035 / W, 0.76 * pos.height])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    bar.set_ticks([])
    bar.outline.set_linewidth(0.4)
    cax.text(1.6, 1.0, "high", transform=cax.transAxes, ha="left", va="top", fontsize=TICK - 1, color=MUTED)
    cax.text(1.6, 0.0, "low", transform=cax.transAxes, ha="left", va="bottom", fontsize=TICK - 1, color=MUTED)


def draw_heuristic(ax, capacity, profiles, weights):
    heur = capacity[(capacity["target_year"] == 2030) & (capacity["method"] == "heur")].sort_values("week")
    unavailable = (heur["thermal_installed_mw"] - heur["thermal_available_mw"]).to_numpy() / 1e3
    weeks = heur["week"].to_numpy()
    ax.fill_between(weeks, unavailable, step="mid", facecolor=MAINTENANCE, edgecolor="none")
    ax.step(weeks, unavailable, where="mid", color=MODEL_COLOURS["n128-Heur"],
            linestyle=MODEL_LINESTYLES["n128-Heur"], linewidth=0.8)
    ax.set_ylim(0, unavailable.max() * 1.12)
    expected = (profiles.mul(weights / weights.sum(), axis=0)).sum(axis=0).to_numpy()
    twin = ax.twinx()
    twin.plot(np.arange(1, 53), expected, color=INK, linewidth=0.8)
    twin.set_ylim(expected.min() - 0.35 * np.ptp(expected), expected.max() + 0.1 * np.ptp(expected))
    twin.set_axis_off()
    week_axis(ax)
    clean(ax)


def draw_gantt(ax, country, events):
    units = list(dict.fromkeys(events["unit_id"]))
    row = {unit: k for k, unit in enumerate(units)}
    for event in events.itertuples():
        ax.barh(row[event.unit_id], event.week_end - event.week_start + 1, left=event.week_start - 0.5,
                height=0.72, color=MAINTENANCE, linewidth=0)
    ax.set_ylim(len(units) - 0.4, -0.6)
    ax.text(0.97, 0.06, country, transform=ax.transAxes, ha="right", va="bottom", fontsize=TICK, color=MUTED)
    week_axis(ax)
    clean(ax)


def draw_schedules(ax, capacity):
    mip = capacity[capacity["method"] == "mip"]
    colours = crameri_categorical(3)
    ends = {}
    for colour, year in zip(colours, (2025, 2030, 2040)):
        rows = mip[mip["target_year"] == year].sort_values("week")
        values = rows["thermal_available_rel"].to_numpy() * 100
        ax.plot(rows["week"], values, color=colour, linewidth=0.8)
        ends[year] = (values[-3:].mean(), colour)
    low = mip["thermal_available_rel"].min() * 100
    gap = 0.11 * (103 - (low - 2))  # keep the direct labels apart
    placed = []
    for year, (y, colour) in sorted(ends.items(), key=lambda item: -item[1][0]):
        y = min([y] + [p - gap for p in placed])
        placed.append(y)
        ax.text(53.5, y, str(year), color=colour, fontsize=TICK - 0.3, va="center", ha="left")
    ax.axhline(100, color=GHOST, linewidth=0.5, zorder=0)
    ax.text(1.5, 100, "100 %", fontsize=TICK - 0.3, color=MUTED, va="bottom", ha="left")
    ax.set_xlim(0.5, 66)
    ax.set_xticks([1, 27])
    ax.set_xticklabels(["Apr", "Oct"])
    ax.set_ylim(low - 2, 103)
    clean(ax)


def draw_stress(ax, residual, events, threshold):
    days = np.arange(len(residual))
    for event in events.itertuples():
        first = (max(event.start, START) - START).days
        last = (min(event.end, END) - START).days
        ax.axvspan(first - 0.5, last + 0.5, facecolor=EVENT_FILL, edgecolor="none", zorder=1)
    ax.step(days, residual.to_numpy(), where="mid", color=MAINTENANCE, linewidth=0.4, zorder=3)
    ax.axhline(threshold, color=MUTED, linewidth=0.6, linestyle=(0, (3, 2)), zorder=2.5)
    ax.set_xlim(0, len(residual) - 1)
    ax.set_xticks([0, 183])
    ax.set_xticklabels(["Apr", "Oct"])
    clean(ax)


def draw_availability(ax, planned, forced):
    days = np.arange(len(planned))
    ax.stackplot(days, planned * 100, forced * 100, colors=[MAINTENANCE, FORCED], linewidth=0)
    top = (planned + forced).max() * 100
    ax.set_ylim(0, top * 1.12)
    ax.set_xlim(0, len(planned) - 1)
    ax.set_xticks([0, 183])
    ax.set_xticklabels(["Apr", "Oct"])
    # "forced" sits right on top of the forced-outage band where the stack under the label is lowest.
    total = (planned + forced) * 100
    half = int(0.16 * len(total))  # half the label width in days
    spans = {k: total[k - half:k + half].max() for k in range(int(0.35 * len(total)), int(0.85 * len(total)))}
    k = min(spans, key=spans.get)
    ax.text(k, spans[k] + 0.01 * top, "forced", ha="center", va="bottom", fontsize=TICK - 0.3, color=FORCED)
    ax.text(0.27, 0.10, "planned", transform=ax.transAxes, ha="center", va="bottom", fontsize=TICK - 0.3,
            color="white")
    clean(ax)


def draw_options(ax, rows):
    top = max(high for _, _, _, high in rows)
    for k, (label, nt, low, high) in enumerate(rows):
        ax.barh(k, nt, height=0.62, color=GHOST, linewidth=0)
        ax.barh(k, high - low, left=low, height=0.62, color=MAINTENANCE, linewidth=0)
        ax.text(-0.04 * top, k, label, ha="right", va="center", fontsize=TICK - 0.3, color=INK)
    ax.set_xlim(-0.88 * top, top * 1.04)
    ax.set_ylim(len(rows) - 0.45, -0.6)
    ax.set_xticks([])
    clean(ax, bottom=False)


# --------------------------------------------------------------------------- composition

def axes_at(fig, x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def title(fig, x, y, text, colour=None, number=None, size=7.0):
    """Title block whose last line sits on y (inches); the badge is centred on the block."""
    height = (text.count("\n") + 1) * size * 1.1 / 72
    if number is not None:
        fig.text(x / W, (y + height / 2) / H, str(number), ha="center", va="center", fontsize=6.3,
                 fontweight="bold", color=text_on_fill(colour),
                 bbox={"boxstyle": "circle,pad=0.22", "facecolor": colour, "edgecolor": INK, "linewidth": 0.6})
        x += 0.09
    fig.text(x / W, y / H, text, ha="left", va="bottom", fontsize=size, fontweight="bold", color=INK,
             linespacing=1.05)


def band(fig, x0, x1, y0, y1, colour, label, above):
    fig.patches.append(FancyBboxPatch((x0 / W, y0 / H), (x1 - x0) / W, (y1 - y0) / H,
                                      boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure,
                                      facecolor="#f4f4f4", edgecolor=MUTED, linewidth=0.6,
                                      linestyle=(0, (3, 2)), zorder=-1, figure=fig))
    y = y1 + 0.035 if above else y0 - 0.035
    fig.text((x0 + x1) / 2 / W, y / H, label, ha="center", va="bottom" if above else "top", fontsize=7.4,
             fontweight="bold", color=INK)


def arrow(fig, start, end, label=None, side="above"):
    fig.patches.append(FancyArrowPatch((start[0] / W, start[1] / H), (end[0] / W, end[1] / H),
                                       transform=fig.transFigure, arrowstyle="-|>,head_length=2.6,head_width=1.6",
                                       color=MUTED, linewidth=0.8, figure=fig))
    if label:
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        offset = {"above": (0, 0.07, "center", "bottom"), "right": (0.05, 0, "left", "center"),
                  "left": (-0.05, 0, "right", "center")}[side]
        fig.text((mx + offset[0]) / W, (my + offset[1]) / H, label, ha=offset[2], va=offset[3],
                 fontsize=TICK + 0.2, style="italic", color=MUTED)


def render(output_dir: Path) -> Path:
    net = grid()
    profiles, weights = scenarios()
    capacity = capacity_tables()
    country, units = unit_events()
    week, corridors = corridor_events()
    residual, events, threshold = stress_year()
    planned, forced = availability()
    bands = options()
    added = additions()

    fig = plt.figure(figsize=(W, H))
    pw, ph = 0.86, 0.78
    x = [0.18 + k * (pw + 0.316) for k in range(6)]
    top_y, bottom_y = 2.06, 0.42
    top = [axes_at(fig, x[k], top_y, pw - (0.09 if k == 1 else 0.0), ph) for k in range(6)]
    bottom = {k: axes_at(fig, x[k], bottom_y, pw, ph) for k in (1, 2, 3, 4)}

    draw_map(top[0], net)
    draw_scenarios(fig, top[1], profiles, weights)
    draw_heuristic(top[2], capacity, profiles, weights)
    draw_gantt(top[3], country, units)
    draw_map(top[4], net, highlight=corridors)
    draw_schedules(top[5], capacity)
    draw_stress(bottom[4], residual, events, threshold)
    draw_availability(bottom[3], planned, forced)
    draw_options(bottom[2], bands)
    draw_map(bottom[1], net, bubbles=added)

    # Leave room for the two-line TMS title and align both stage bands.
    band_left, band_right = x[1] - 0.10, x[4] + pw + 0.20
    band(fig, band_left, band_right, 1.86, 3.20, IMS,
         "IMS for 2025, 2030 and 2040 (Sections V and VI)", above=True)
    band(fig, band_left, band_right, 0.22, 1.56, GTEP,
         "GTEP for 2030 and 2040 (Section IV)", above=False)
    title_top, title_bottom = top_y + ph + 0.05, bottom_y + ph + 0.05
    title(fig, x[0], title_top, "Grid model")
    # Titles that are wider than a column wrap onto a second line.
    for k, text in enumerate(("Weather\nScenarios", "Heuristic\nGMS + TMS", "GMS: MILP",
                              "TMS: Local\nSearch Heuristic"), start=1):
        title(fig, x[k], title_top, text, IMS, k)
    title(fig, x[5], title_top, "Maintenance\nSchedules")
    for number, (k, text) in enumerate(zip((4, 3, 2, 1), ("Extreme\nWeather Year", "Thermal\nAvailability",
                                                         "Investment\nOptions", "Capacity\nExpansion")),
                                       start=5):
        title(fig, x[k], title_bottom, text, GTEP, number)

    mid_top, mid_bottom = top_y + ph / 2, bottom_y + ph / 2
    arrow(fig, (x[0] + pw + 0.03, mid_top), (x[1] - 0.04, mid_top), "2025")
    for k in range(1, 4):
        arrow(fig, (x[k] + pw + 0.03, mid_top), (x[k + 1] - 0.04, mid_top))
    arrow(fig, (x[4] + pw + 0.03, mid_top), (x[5] - 0.04, mid_top))
    for k in (4, 3, 2):
        arrow(fig, (x[k] - 0.04, mid_bottom), (x[k - 1] + pw + 0.03, mid_bottom))
    cx4, cx1 = x[4] + pw / 2, x[1] + pw / 2
    arrow(fig, (cx4, top_y - 0.14), (cx4, 1.52), "schedule", side="right")
    arrow(fig, (cx1, 1.52), (cx1, top_y - 0.14), "expanded system", side="left")

    print(f"Gantt country {country}, TMS week {week} ({len(corridors)} corridors)")
    output = output_dir / OUTPUT_NAME
    fig.savefig(output, metadata={"Title": "IMS-GTEP workflow"})
    plt.close(fig)
    return output


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--output-dir", type=Path, help="Defaults to the schematics folder under the paper figure outputs.")
    args = parser.parse_args(argv)
    args.output_dir = args.output_dir or figure_base() / "schematics"
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        print(render(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
