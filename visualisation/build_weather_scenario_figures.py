#!/usr/bin/env python3
"""Build the weather selection and scenario-weighting figures for the paper.

Selection uses daily CEP residual loads and drought events to show the 1996/97
stress year and rank the five most severe weather years for each target year.
Weighting starts from monthly stress and weekly peak features. The seven medoids
inherit the summed probability of the weather years in their clusters. Each
spoke in the diagram represents a feature-space distance to the medoid.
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
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from model.data_roots import CEP_INPUT_ROOT, DATA_ROOT  # noqa: E402
from visualisation.publication_data import figure_base  # noqa: E402
from visualisation.publication_style import (  # noqa: E402
    BATLOW_BLUE,
    BATLOW_PINK,
    configure_matplotlib,
    crameri_categorical,
    crameri_colormap,
    text_on_fill,
)

INPUTS = CEP_INPUT_ROOT / "paper128"

W, H = 7.16, 2.05  # figure size in inches (IEEE Access text width)
INK = cmc.grayC(0.10)
MUTED = cmc.grayC(0.36)
GHOST = cmc.grayC(0.80)
WEIGHTING = BATLOW_PINK
REDUCTION = BATLOW_BLUE
SHADE = crameri_colormap()
MONTHS = [4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3]
TICK = 6.0

STYLE = {
    "font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.5, "axes.edgecolor": MUTED,
    "xtick.labelsize": TICK, "ytick.labelsize": TICK, "xtick.major.width": 0.4,
    "ytick.major.width": 0.4, "xtick.major.size": 1.8, "ytick.major.size": 1.8,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "xtick.color": MUTED, "ytick.color": MUTED,
    "svg.fonttype": "none", "pdf.fonttype": 42, "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def cluster_colours(n):
    """First n cluster colours in the categorical batlowS sequence."""
    return crameri_categorical(n)


def year_label(year):
    return f"{year}/{str(year + 1)[-2:]}"


def load_data(target_year):
    """Read scenario probabilities, standardized reduction features, cluster membership and selected medoids."""
    source = (INPUTS / str(target_year) / "weather_year_reduction" / "scenarios" / "w17_w16"
              / f"target_year_{target_year}")

    def read(name):
        return pd.read_csv(source / name, sep=";")

    metrics = read("weather_year_monthly_stress_metrics.csv")
    weights = read("weather_year_weights.csv").set_index("year")["weight"].sort_index()
    features = read(f"k07/weather_year_reduction_features_target_year_{target_year}_k07.csv")
    features = features.sort_values("year").set_index("year")
    members = read(f"k07/weather_year_cluster_membership_target_year_{target_year}_k07.csv")
    selection = read(f"k07/weather_year_selection_target_year_{target_year}_k07.csv").sort_values("year")
    selection["forced"] = selection["is_forced_extreme"].astype(str).str.lower().eq("true")
    # Standardised features as in weather_year_reduction.py (weight last).
    columns = [c for c in features.columns if c != "weight"] + ["weight"]
    x = features[columns].astype(float).to_numpy()
    std = x.std(axis=0)
    std[std <= 1e-12] = 1.0
    z = (x - x.mean(axis=0)) / std
    return metrics, weights, features, z, members, selection


def axes_at(fig, x0, y0, w, h):
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


def clean(ax, left=True, bottom=True):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)


def draw_residual_load(ax, metrics):
    table = metrics.pivot(index="year", columns="month", values="mean")[MONTHS] / 1e3
    for _, row in table.iterrows():
        ax.plot(range(12), row.to_numpy(), color=GHOST, linewidth=0.45)
    ax.plot(range(12), table.median().to_numpy(), color=INK, linewidth=1.1)
    ax.set_xlim(-0.3, 11.3)
    ax.set_xticks([0, 6])
    ax.set_xticklabels(["Apr", "Oct"])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
    ax.text(0.04, 0.98, "GW", transform=ax.transAxes, ha="left", va="top", fontsize=TICK, color=MUTED)
    clean(ax)


def draw_stress(ax, metrics, norm):
    table = metrics.pivot(index="year", columns="month", values="severity_score")[MONTHS]
    ax.imshow(table.to_numpy(), aspect="auto", cmap=SHADE, norm=norm, interpolation="nearest")
    ax.set_xticks([0, 6])
    ax.set_xticklabels(["Apr", "Oct"])
    years = table.index.to_numpy()
    # Label the April boundaries of the full period. Rows are indexed by their starting year.
    ax.set_yticks([-0.5, len(years) - 0.5], labels=[str(years[0]), str(years[-1] + 1)])
    ax.tick_params(axis="y", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return years


def draw_weights(ax, weights, years):
    values = weights.reindex(years).to_numpy() * 100
    ax.barh(np.arange(len(years)), values, height=0.72, color=INK, linewidth=0)
    ax.axvline(100 / len(years), color=MUTED, linewidth=0.6, linestyle=(0, (2, 1.5)))
    ax.set_ylim(len(years) - 0.5, -0.5)
    ax.set_xlim(0, 4.4)
    ax.set_xticks([0, 2, 4])
    ax.set_xticklabels(["0", "2", "4 %"])
    ax.set_yticks([])
    clean(ax)


def draw_features(axes, features, selection, colour):
    reason_of = dict(zip(selection["forced_reason"], selection["year"].astype(int)))
    strips = [("load", "load", "max_load", np.argmax),
              ("res", "RES", "min_res", np.argmin),
              ("residual_load", "residual load", "max_residual_load", np.argmax)]
    weeks = np.arange(1, 53)
    for ax, (prefix, label, reason, pick) in zip(axes, strips):
        table = features[[f"{prefix}_w{w:02d}" for w in weeks]] / 1e3
        for _, row in table.iterrows():
            ax.plot(weeks, row.to_numpy(), color=GHOST, linewidth=0.4)
        year = reason_of.get(reason)
        if year is not None:
            values = table.loc[year].to_numpy()
            ax.plot(weeks, values, color=colour[year], linewidth=0.9, zorder=3)
            k = int(pick(values))
            ax.scatter(weeks[k], values[k], s=22, marker="D", facecolor=colour[year], edgecolor=INK,
                       linewidth=0.6, zorder=4, clip_on=False)
        ax.text(0.03, 0.96, label, transform=ax.transAxes, ha="left", va="top", fontsize=TICK,
                color=INK, bbox={"boxstyle": "square,pad=0.08", "facecolor": "white", "edgecolor": "none",
                                 "alpha": 0.8})
        low, high = table.to_numpy().min(), table.to_numpy().max()
        ax.set_ylim(low - 0.06 * (high - low), high + 0.10 * (high - low))
        ax.set_xlim(0.5, 52.5)
        ax.set_yticks([])
        ax.set_xticks([1, 27])
        ax.set_xticklabels(["Apr", "Oct"] if ax is axes[-1] else [])
        ax.tick_params(axis="x", length=1.8 if ax is axes[-1] else 0)
        clean(ax, left=False)


def constellation(members, selection, z, years, scale=0.012, gap=0.04):
    """Schematic positions: medoids by relaxed MDS, members on spokes of true length.

    Every star keeps its shape (spoke length = scale * feature distance); only the
    star centres move until no marker or spoke of one star comes closer than
    `gap` to another star, while a weak pull keeps the arrangement compact.
    """
    reps = selection["year"].astype(int).tolist()
    index = {int(y): k for k, y in enumerate(years)}
    groups = {r: members[(members.representative_year == r) & (members.member_year != r)]
              .sort_values("distance_to_representative") for r in reps}
    offsets, shapes = {}, {}
    for k, r in enumerate(reps):
        n = len(groups[r])
        points, radii, ends = [np.zeros(2)], [0.085], []
        for i, m in enumerate(groups[r].itertuples()):
            angle = np.pi / 2 + 0.6 * k + 2 * np.pi * i / max(n, 1)
            end = scale * m.distance_to_representative * np.array([np.cos(angle), np.sin(angle)])
            ends.append((int(m.member_year), end))
            for t in (0.35, 0.7):
                points.append(t * end)
                radii.append(0.008)
            points.append(end)
            radii.append(0.03)
        offsets[r] = ends
        shapes[r] = (np.array(points), np.array(radii))
    # Classical MDS of the medoid distances as the starting arrangement.
    zi = z[[index[r] for r in reps]]
    d = np.sqrt(((zi[:, None, :] - zi[None, :, :]) ** 2).sum(-1))
    j = np.eye(len(reps)) - 1 / len(reps)
    vals, vecs = np.linalg.eigh(-0.5 * j @ (d ** 2) @ j)
    pos = vecs[:, -2:] * np.sqrt(np.maximum(vals[-2:], 0)) * scale
    for step in range(3000):
        if step < 2200:  # compact first, then only resolve the remaining overlaps
            pos -= np.array([0.014, 0.011]) * (pos - pos.mean(axis=0))
        for a in range(len(reps)):
            pa, ra = shapes[reps[a]]
            for b in range(a + 1, len(reps)):
                pb, rb = shapes[reps[b]]
                diff = (pos[a] + pa)[:, None, :] - (pos[b] + pb)[None, :, :]
                clearance = np.hypot(diff[..., 0], diff[..., 1]) - ra[:, None] - rb[None, :]
                deficit = gap - clearance.min()
                if deficit > 0:
                    delta = pos[b] - pos[a]
                    delta = delta / (np.hypot(*delta) + 1e-9)
                    pos[a] -= 0.5 * deficit * delta
                    pos[b] += 0.5 * deficit * delta
    centre = {r: pos[k] for k, r in enumerate(reps)}
    spokes = [(r, year, centre[r] + end) for r in reps for year, end in offsets[r]]
    return centre, spokes


def draw_medoids(ax, centre, spokes, selection, weights, colour):
    forced = dict(zip(selection["year"].astype(int), selection["forced"]))
    for r, year, p in spokes:
        c = centre[r]
        ax.plot([c[0], p[0]], [c[1], p[1]], color=colour[r], linewidth=0.6, zorder=2)
        ax.scatter(*p, s=230 * weights.loc[year], facecolor=colour[r], edgecolor=INK, linewidth=0.35,
                   zorder=3)
    for r, c in centre.items():
        ax.scatter(*c, s=46 if forced[r] else 40, marker="D" if forced[r] else "o", facecolor=colour[r],
                   edgecolor=INK, linewidth=0.9, zorder=4)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_representatives(ax, selection, colour):
    years = selection["year"].astype(int).to_numpy()
    values = selection["cluster_weight"].to_numpy() * 100
    rows = np.arange(len(years))
    ax.barh(rows, values, height=0.68, color=[colour[y] for y in years], linewidth=0)
    for row, value in zip(rows, values):
        ax.text(value + 1.2, row, f"{value:.1f} %", ha="left", va="center", fontsize=TICK, color=INK)
    marker = blended_transform_factory(ax.transAxes, ax.transData)
    for row, forced in zip(rows, selection["forced"]):
        if forced:
            ax.scatter(-0.045, row, s=12, marker="D", facecolor="white", edgecolor=INK, linewidth=0.6,
                       transform=marker, clip_on=False, zorder=4)
    ax.set_yticks(rows)
    ax.set_yticklabels([year_label(y) for y in years])
    ax.tick_params(axis="y", length=0, pad=7)
    ax.set_ylim(len(years) - 0.45, -0.55)
    ax.set_xlim(0, values.max() * 1.75)
    ax.set_xticks([])
    clean(ax, left=False, bottom=False)


def step_title(fig, x, y, number, text, colour):
    fig.text(x / W, y / H, str(number), ha="center", va="center", fontsize=6.3, fontweight="bold",
             color=text_on_fill(colour), bbox={"boxstyle": "circle,pad=0.22", "facecolor": colour, "edgecolor": INK,
                              "linewidth": 0.6})
    return fig.text((x + 0.09) / W, y / H, text, ha="left", va="center", fontsize=7.0,
                    fontweight="bold", color=INK)


def band(fig, x0, x1, y0, y1, colour, label):
    fig.patches.append(FancyBboxPatch((x0 / W, y0 / H), (x1 - x0) / W, (y1 - y0) / H,
                                      boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, facecolor="#f4f4f4",
                                      edgecolor=MUTED, linewidth=0.6, linestyle=(0, (3, 2)), zorder=-1,
                                      figure=fig))
    fig.text((x0 + x1) / 2 / W, (y1 + 0.04) / H, label, ha="center", va="bottom", fontsize=8,
             fontweight="bold", color=INK)


def arrow(fig, centre_x, y):
    """Draw a 0.16-inch connector centred in the gap between two steps."""
    half_length = 0.08
    fig.patches.append(FancyArrowPatch(((centre_x - half_length) / W, y / H),
                                       ((centre_x + half_length) / W, y / H), transform=fig.transFigure,
                                       arrowstyle="-|>,head_length=2.6,head_width=1.6", color=MUTED,
                                       linewidth=0.8, shrinkA=0, shrinkB=0, figure=fig))


def render_weighting(target_year: int, output_dir: Path) -> Path:
    """Trace one target year from residual-load stress through scenario probabilities to seven representatives."""
    output = output_dir / f"scenario_weighting_reduction_{target_year}.pdf"
    metrics, weights, features, z, members, selection = load_data(target_year)
    years = features.index.to_numpy()
    reps = selection["year"].astype(int).tolist()
    colour = dict(zip(reps, cluster_colours(len(reps))))
    fig = plt.figure(figsize=(W, H))

    bottom, height = 0.44, 1.06
    # Panel axes in inches: left edge and width.
    slots = {1: (0.36, 0.86), 2: (1.66, 0.70), 3: (2.62, 0.60), 4: (3.56, 0.92), 5: (4.68, 1.00),
             6: (6.36, 0.68)}
    ax1 = axes_at(fig, slots[1][0], bottom, slots[1][1], height)
    ax2 = axes_at(fig, slots[2][0], bottom, slots[2][1], height)
    ax3 = axes_at(fig, slots[3][0], bottom, slots[3][1], height)
    strip_gap = 0.06
    strip_h = (height - 2 * strip_gap) / 3
    ax4 = [axes_at(fig, slots[4][0], bottom + (2 - k) * (strip_h + strip_gap), slots[4][1], strip_h)
           for k in range(3)]
    ax5 = axes_at(fig, slots[5][0], bottom, slots[5][1], height)
    ax6 = axes_at(fig, slots[6][0], bottom, slots[6][1], height)

    norm = Normalize(0.0, float(metrics["severity_score"].quantile(0.99)))
    draw_residual_load(ax1, metrics)
    stress_years = draw_stress(ax2, metrics, norm)
    draw_weights(ax3, weights, stress_years)
    draw_features(ax4, features, selection, colour)
    centre, spokes = constellation(members, selection, z, years)
    draw_medoids(ax5, centre, spokes, selection, weights, colour)
    draw_representatives(ax6, selection, colour)

    # Stage bands, step titles and arrows.
    top = bottom + height + 0.30
    band(fig, 0.06, 3.30, 0.05, top, WEIGHTING, "Scenario weighting")
    band(fig, 3.40, 7.10, 0.05, top, REDUCTION, "Scenario reduction")
    title_y = bottom + height + 0.15
    starts = {1: 0.14, 2: 1.31, 3: 2.62, 4: 3.56, 5: 4.68, 6: 6.07}
    titles = {1: "Residual load", 2: "Monthly stress", 3: "Weights", 4: "Features",
              5: "Weighted k-medoids", 6: "Scenarios"}
    texts = {k: step_title(fig, starts[k], title_y, k, titles[k], WEIGHTING if k <= 3 else REDUCTION)
             for k in titles}
    mid = bottom + height / 2
    stress_right = slots[2][0] + slots[2][1]
    for centre_x in (1.37, (stress_right + slots[3][0]) / 2, 3.35, 4.58, 5.78):
        arrow(fig, centre_x, mid)

    # Colour scale of the stress, marker legend of the reduction.
    cax = axes_at(fig, slots[2][0] + 0.16, 0.13, slots[2][1] - 0.32, 0.055)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SHADE), cax=cax, orientation="horizontal")
    bar.set_ticks([])
    bar.outline.set_linewidth(0.4)
    cax.text(-0.06, 0.5, "low", transform=cax.transAxes, ha="right", va="center", fontsize=TICK,
             color=MUTED)
    cax.text(1.06, 0.5, "high", transform=cax.transAxes, ha="left", va="center", fontsize=TICK,
             color=MUTED)
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=2.4, markerfacecolor=GHOST,
               markeredgecolor=INK, markeredgewidth=0.4, label=r"weather year, area $\propto p_y$"),
        Line2D([], [], marker="o", linestyle="none", markersize=5, markerfacecolor=GHOST,
               markeredgecolor=INK, markeredgewidth=0.9, label="medoid"),
        Line2D([], [], marker="D", linestyle="none", markersize=4.2, markerfacecolor=GHOST,
               markeredgecolor=INK, markeredgewidth=0.9, label="forced extreme")]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(5.25 / W, 0.17 / H), ncol=3,
               frameon=False, fontsize=TICK, handletextpad=0.25, columnspacing=1.0)

    # Overlap check of the step titles.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = {k: t.get_window_extent(renderer) for k, t in texts.items()}
    for k in range(1, 6):
        right, nxt = boxes[k].x1 / fig.dpi, starts[k + 1] - 0.11
        if right > nxt:
            print(f"title {k} ends at {right:.2f} in, next badge at {nxt:.2f} in")
    fig.savefig(output, metadata={"Title": f"Scenario weighting and reduction, {target_year}"})
    plt.close(fig)
    return output


SELECTION_SOURCE = DATA_ROOT / "planning" / "inputs" / "paper128"
FIGURE_NAME = "weather_year_selection_2030_2040.pdf"
TABLE_NAME = "weather_year_top5"
START, END = pd.Timestamp("1996-04-23"), pd.Timestamp("1997-04-22")
YEARS = (2030, 2040)

LINE, FILL = BATLOW_BLUE, BATLOW_PINK
SELECTION_GRAY = cmc.grayC(0.45)


def steps(days, values):
    """Daily values as a step outline from day - 0.5 to day + 0.5."""
    x = mdates.date2num(days)
    edges = np.concatenate([x - 0.5, [x[-1] + 0.5]])
    return np.repeat(edges, 2)[1:-1], np.repeat(values, 2)


def load_stress_year(year: int, source: Path = SELECTION_SOURCE):
    """Read daily residual load in GW, drought intervals and the threshold for the selected 1996/97 weather year."""
    folder = source / str(year)
    daily = pd.read_csv(folder / "weather_selection_daily.csv", parse_dates=["date"]).set_index("date")
    r = daily["residual_load_mw"].loc[START:END] / 1e3
    metrics = pd.read_csv(folder / "weather_selection_metrics.csv").set_index("weather_year")
    events = pd.read_csv(folder / "weather_selection_events.csv", parse_dates=["start", "end"])
    events = events[(events["end"] >= START) & (events["start"] <= END)]
    row = metrics.loc[1996]
    assert int(row["rank"]) == 1 and len(r) == 365
    return r, events, float(row["threshold_mw"]) / 1e3, float(row["total_severity"])


def weather_year_labels(dates: pd.DatetimeIndex) -> np.ndarray:
    """Starting year of the April-to-April weather year (23 April to 22 April)."""
    before = (dates.month < 4) | ((dates.month == 4) & (dates.day < 23))
    return dates.year - before.astype(int)


def top_weather_years(year: int, count: int = 5, source: Path = SELECTION_SOURCE) -> pd.DataFrame:
    """Rank weather years by event severity and attach peak load and percentile-sensitivity ranks."""
    folder = source / str(year)
    metrics = pd.read_csv(folder / "weather_selection_metrics.csv")
    sensitivity = pd.read_csv(folder / "weather_selection_sensitivity.csv")
    daily = pd.read_csv(folder / "weather_selection_daily.csv", parse_dates=["date"]).set_index("date")
    residual = daily["residual_load_mw"]
    labels = pd.Series(weather_year_labels(residual.index), index=residual.index)
    peak = residual.groupby(labels).max() / 1e3
    ranks = sensitivity.pivot_table(index="weather_year", columns="percentile", values="rank")
    rows = []
    for m in metrics.sort_values("rank").head(count).itertuples():
        weather_year = int(m.weather_year)
        rows.append({
            "target_year": year, "rank": int(m.rank), "weather_year": year_label(weather_year),
            "severity": float(m.total_severity), "event_days": int(m.event_days),
            "events": int(m.events_touching_year), "longest_event_days": int(m.max_event_duration_days),
            "peak_residual_load_gw": float(peak.loc[weather_year]),
            "rank_p95": int(ranks.loc[weather_year, 0.95]), "rank_p98": int(ranks.loc[weather_year, 0.98]),
            "rank_p99": int(ranks.loc[weather_year, 0.99]),
            "threshold_gw": float(m.threshold_mw) / 1e3, "sigma_gw": float(m.sigma_mw) / 1e3,
        })
    return pd.DataFrame(rows)


def latex_table(table: pd.DataFrame) -> str:
    """Format the stress-year ranking table for inclusion in the paper."""
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Five most severe weather years for 2030 and 2040.}",
        r"\label{tab:extreme-weather-years}",
        r"\begin{tabular}{llrrrrrc}",
        r"\toprule",
        r"Year & Weather year & $S_s$ & Event days & Events & Longest (d) & Peak $r_j$ (GW) & Rank 95/98/99 \\",
        r"\midrule",
    ]
    for k, (year, rows) in enumerate(table.groupby("target_year", sort=True)):
        if k:
            lines.append(r"\midrule")
        for row in rows.itertuples():
            lines.append(
                f"{year if row.rank == 1 else ''} & {row.weather_year} & {row.severity:.1f} & {row.event_days} & "
                f"{row.events} & {row.longest_event_days} & {row.peak_residual_load_gw:.0f} & "
                f"{row.rank_p95}/{row.rank_p98}/{row.rank_p99} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def plot_stress_year(source: Path = SELECTION_SOURCE):
    """Compare the two target years on a common daily calendar and shade the selected drought events."""
    fig, axes = plt.subplots(2, 1, figsize=(9.9, 5.8), sharex=True)
    for ax, year in zip(axes, YEARS):
        r, events, threshold, severity = load_stress_year(year, source)
        for event in events.itertuples():
            days = r.loc[max(event.start, START):min(event.end, END)]
            x, y = steps(days.index, days.to_numpy())
            ax.fill_between(x, y, threshold, facecolor=FILL, edgecolor=LINE, linewidth=0.6, zorder=2)
        x, y = steps(r.index, r.to_numpy())
        ax.plot(x, y, color=LINE, linewidth=1.1, zorder=3)
        ax.axhline(threshold, color=SELECTION_GRAY, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2.5)
        ax.axvline(mdates.date2num(pd.Timestamp("1997-01-01")) - 0.5, color=SELECTION_GRAY, linewidth=1.2,
                   linestyle=(0, (1, 2)), zorder=2.5)
        ax.set_ylabel(r"$r_j$ (GW)")
        ax.text(0.01, 0.93, str(year), transform=ax.transAxes, fontweight="bold", va="top")
        ax.text(0.068, 0.93, rf"$S_s={severity:.1f}$,  $\bar r={threshold:.0f}$ GW,  "
                             f"{len(events)} events", transform=ax.transAxes, va="top")
    top = axes[0]
    ymin, ymax = top.get_ylim()
    top.set_ylim(ymin, ymax + 0.18 * (ymax - ymin))
    y = ymax + 0.06 * (ymax - ymin)
    winter = mdates.date2num([pd.Timestamp("1996-10-01"), pd.Timestamp("1997-03-31")])
    top.plot(winter, [y, y], color=SELECTION_GRAY, linewidth=1.0)
    for xw in winter:
        top.plot([xw, xw], [y - 0.025 * (ymax - ymin), y + 0.025 * (ymax - ymin)], color=SELECTION_GRAY, linewidth=1.0)
    top.text(winter.mean(), y + 0.035 * (ymax - ymin), "extended winter (October to March)",
             ha="center", va="bottom", color=SELECTION_GRAY, fontsize=9.5, zorder=4,
             bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
    bottom = axes[1]
    ymin, ymax = bottom.get_ylim()
    bottom.set_ylim(ymin, ymax + 0.10 * (ymax - ymin))

    months = pd.date_range("1996-05-01", "1997-04-01", freq="MS")
    bottom.set_xticks(mdates.date2num(months))
    bottom.set_xticklabels([m.strftime("%b") + ("\n" + str(m.year) if m.month in (5, 1) else "")
                            for m in months])
    bottom.set_xlim(mdates.date2num(START) - 0.5, mdates.date2num(END) + 0.5)
    bottom.set_xlabel("Weather year 1996/97, 23 April 1996 to 22 April 1997")

    handles = [Line2D([], [], color=LINE, linewidth=1.4, label=r"Daily residual load $r_j$"),
               Line2D([], [], color=SELECTION_GRAY, linewidth=1.0, linestyle=(0, (4, 3)),
                      label=r"Threshold $\bar r$ (90th percentile)"),
               Patch(facecolor=FILL, edgecolor=LINE, linewidth=0.6,
                     label=r"Drought events, $|r_j-\bar r|$"),
               Line2D([], [], color=SELECTION_GRAY, linewidth=1.2, linestyle=(0, (1, 2)),
                      label="1 January")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.6)
    return fig


def write_selection(source: Path, output_dir: Path) -> None:
    """Write the two-year stress figure and its ranking table as CSV and LaTeX."""
    configure_matplotlib()
    fig = plot_stress_year(source)
    path = output_dir / FIGURE_NAME
    fig.savefig(path, metadata={"Title": "Weather year 1996/97: daily residual load and drought events"})
    plt.close(fig)
    print(path)
    table = pd.concat([top_weather_years(year, source=source) for year in YEARS], ignore_index=True)
    table.to_csv(output_dir / f"{TABLE_NAME}.csv", index=False)
    (output_dir / f"{TABLE_NAME}.tex").write_text(latex_table(table), encoding="utf-8")
    print(output_dir / f"{TABLE_NAME}.tex")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figure", choices=("all", "selection", "weighting"), default="all",
                        help="Build both weather analyses or one figure family.")
    parser.add_argument("--source", type=Path, default=SELECTION_SOURCE,
                        help="CEP daily stress-year selection inputs for 2030 and 2040.")
    parser.add_argument("--years", type=int, nargs="+", choices=YEARS, default=YEARS,
                        help="Target years to render for the scenario-weighting diagram.")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the schematics folder under the paper figure outputs.")
    args = parser.parse_args(argv)
    output_dir = args.output_dir or figure_base() / "schematics"
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.figure in {"all", "selection"}:
        with plt.rc_context():
            write_selection(args.source, output_dir)
    if args.figure in {"all", "weighting"}:
        with plt.rc_context(STYLE):
            for year in args.years:
                print(render_weighting(year, output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
