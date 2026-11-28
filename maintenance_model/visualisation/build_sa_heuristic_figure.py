"""Diagram of the simulated annealing warm start for the integrated maintenance model.

Generator moves level the country capacity margin. Transmission moves spread
planned outages across low residual-load weeks. The two schedules initialize
the subsequent optimization stages. Box fills follow the first four colours
of Crameri's categorical batlowS in the supplied order.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cmcrameri.cm as cmc
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visualisation.publication_data import figure_base

W, H = 3.45, 5.33
INK = cmc.grayC(0.10)
MUTED = cmc.grayC(0.45)
BLACK, WHITE = cmc.grayC(0.0), cmc.grayC(1.0)
INPUT, START, ANNEAL, OUTPUT_FILL = (tuple(c[:3]) for c in cmc.batlowS.colors[:4])
BODY, SMALL = 6.8, 6.2
LINE = 0.6

STYLE = {
    "font.family": "DejaVu Sans", "font.size": BODY, "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white", "savefig.facecolor": "white",
}


def luminance(colour) -> float:
    c = np.asarray(colour[:3], dtype=float)
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def text_colour(fill):
    """Black or white text, whichever contrasts more with the fill (at least 4.5:1)."""
    contrasts = {}
    for colour in (BLACK, WHITE):
        light, dark = sorted((luminance(colour), luminance(fill)), reverse=True)
        contrasts[(light + 0.05) / (dark + 0.05)] = colour
    best = max(contrasts)
    assert best >= 4.5, f"text contrast {best:.2f} below 4.5:1"
    return contrasts[best]


def label(ax, x, y, text, *, size=BODY, colour=INK, **kwargs):
    kwargs.setdefault("ha", "center")
    kwargs.setdefault("va", "center")
    ax.text(x, y, text, fontsize=size, color=colour, linespacing=1.15, zorder=6, **kwargs)


def box(ax, cx, cy, w, h, fill, text, colour=None):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.035",
                                facecolor=fill, edgecolor=INK, linewidth=LINE, zorder=3))
    label(ax, cx, cy, text, colour=text_colour(fill) if colour is None else colour)


def diamond(ax, cx, cy, w, h, text):
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
                         closed=True, facecolor="white", edgecolor=INK, linewidth=LINE, zorder=3))
    label(ax, cx, cy, text, size=SMALL)


def store(ax, cx, cy, w, h, fill, text, cap=0.06):
    """Data store (cylinder): body, lower rim and upper lid."""
    top, bottom, x0 = cy + h / 2, cy - h / 2, cx - w / 2
    ax.add_patch(Ellipse((cx, bottom + cap / 2), w, cap, facecolor=fill, edgecolor=INK, linewidth=LINE, zorder=3))
    ax.add_patch(Rectangle((x0, bottom + cap / 2), w, h - cap, facecolor=fill, edgecolor="none", zorder=3.1))
    for x in (x0, x0 + w):
        ax.plot([x, x], [bottom + cap / 2, top - cap / 2], color=INK, linewidth=LINE, zorder=3.2)
    ax.add_patch(Ellipse((cx, top - cap / 2), w, cap, facecolor=fill, edgecolor=INK, linewidth=LINE, zorder=3.3))
    label(ax, cx, cy - cap / 4, text, colour=text_colour(fill))


def arrow(ax, *points):
    """Polyline from the first to the last point with an arrow head at the end."""
    points = list(points)
    if len(points) > 2:
        xs, ys = zip(*points[:-1])
        ax.plot(xs, ys, color=INK, linewidth=LINE, solid_capstyle="butt", solid_joinstyle="miter", zorder=2)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>,head_length=2.8,head_width=1.7",
                                 color=INK, linewidth=LINE, shrinkA=0, shrinkB=0, zorder=2))


def frame(ax, x0, y0, x1, y1, colour=MUTED):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none", edgecolor=colour, linewidth=0.5,
                           linestyle=(0, (3, 2)), zorder=1))


@plt.rc_context(STYLE)
def main() -> None:
    parser = argparse.ArgumentParser(description="Render the simulated-annealing flowchart.")
    parser.add_argument("--output-dir", type=Path, default=figure_base() / "schematics")
    output = parser.parse_args().output_dir / "sa_heuristic_flowchart.pdf"
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    # --- procedure (right column), stacked from the top --------------------------------
    cx, bw = 2.13, 1.72
    left, right = cx - bw / 2, cx + bw / 2
    gap = 0.11
    steps = [
        ("start", 0.20, None),
        ("residual", 0.34, "Worst-case residual load $P^{\\mathrm{rl}}_{cw}$\nper country and week"),
        ("random", 0.46, "Random start: every revision and\noutage in a feasible week of the\nlow-load half of the year"),
        ("frame_top", 0.16, None),
        ("temperature", 0.32, "Initial temperature $T_0$\nfrom sampled moves"),
        ("move", 0.46, "Feasible move: shift one event by\n1–3 weeks or to a random week,\nor swap two generator units"),
        ("change", 0.38, "Change $\\Delta\\Phi$ of the sum of squared\nmargins $P^{\\mathrm{cm}}_{cw}$ or line levels $\\zeta_{cw}$"),
        ("accept", 0.46, "$\\Delta\\Phi\\leq 0$ or\n$\\xi<\\mathrm{e}^{-\\Delta\\Phi/T}$?"),
        ("update", 0.38, "Update schedule, keep the best;\nafter each level $T\\leftarrow\\alpha T$"),
        ("stop", 0.42, "Stopping\ncriteria met?"),
        ("frame_bottom", 0.10, None),
        ("output", 0.40, "Best schedules: warm start\nfor GMS and TMS"),
    ]
    y = H - 0.06
    centre = {}
    for key, height, _text in steps:
        if key == "frame_top":
            centre[key] = y - 0.02
            y -= height
            continue
        centre[key] = y - height / 2
        y -= height + gap
    text = {key: value for key, _height, value in steps}
    height = {key: value for key, value, _text in steps}

    ax.add_patch(Ellipse((cx, centre["start"]), 0.62, height["start"], facecolor="white", edgecolor=INK,
                         linewidth=LINE, zorder=3))
    label(ax, cx, centre["start"], "Start")
    for key in ("residual", "random"):
        box(ax, cx, centre[key], bw, height[key], START, text[key])
    for key in ("temperature", "move", "change", "update"):
        box(ax, cx, centre[key], bw, height[key], ANNEAL, text[key], colour=WHITE)
    diamond(ax, cx, centre["accept"], 1.30, height["accept"], text["accept"])
    diamond(ax, cx, centre["stop"], 1.10, height["stop"], text["stop"])
    store(ax, cx, centre["output"], 1.50, height["output"], OUTPUT_FILL, text["output"])

    def top(key):
        return centre[key] + height[key] / 2

    def bottom(key):
        return centre[key] - height[key] / 2

    for upper, lower in (("start", "residual"), ("residual", "random"), ("random", "temperature"),
                         ("temperature", "move"), ("move", "change"), ("change", "accept"),
                         ("accept", "update"), ("update", "stop"), ("stop", "output")):
        arrow(ax, (cx, bottom(upper)), (cx, top(lower)))
    label(ax, cx + 0.05, bottom("accept") - 0.06, "Yes", size=SMALL, ha="left")
    label(ax, cx + 0.05, bottom("stop") - 0.15, "Yes", size=SMALL, ha="left")

    # Rejected move: back to a new move (right); not stopped: next move (left).
    loop_right, loop_left = right + 0.15, left - 0.08
    arrow(ax, (cx + 0.65, centre["accept"]), (loop_right, centre["accept"]), (loop_right, centre["move"]),
          (right, centre["move"]))
    label(ax, cx + 0.70, centre["accept"] + 0.07, "No", size=SMALL, ha="left")
    arrow(ax, (cx - 0.55, centre["stop"]), (loop_left, centre["stop"]), (loop_left, centre["move"] - 0.10),
          (left, centre["move"] - 0.10))
    label(ax, cx - 0.60, centre["stop"] + 0.07, "No", size=SMALL, ha="right")

    # Annealing frame with its repetition note.
    frame_x0, frame_x1 = loop_left - 0.08, loop_right + 0.08
    frame_y0, frame_y1 = bottom("stop") - 0.06, centre["frame_top"]
    frame(ax, frame_x0, frame_y0, frame_x1, frame_y1, colour=INK)
    label(ax, frame_x1 + 0.07, (frame_y0 + frame_y1) / 2,
          "Annealing: per country for the generators, then for the transmission assets",
          size=SMALL, rotation=90)

    # --- inputs (left column) -------------------------------------------------------------
    ix, iw = 0.50, 0.84
    label(ax, 0.06, H - 0.16, "Inputs", ha="left", fontweight="bold")
    weather = [("Demand", 0.22), ("Wind, PV,\nrun-of-river,\nother RES", 0.42)]
    capacity = [("Generator\nunits", 0.32), ("Transmission\nassets", 0.32), ("Maintenance\nconstraints", 0.32)]

    def column(items, y_top):
        y_now = y_top
        for name, h in items:
            store(ax, ix, y_now - h / 2, iw, h, INPUT, name)
            y_now -= h + 0.07
        return y_now

    a_top = H - 0.28
    a_bottom = column(weather, a_top - 0.04) - 0.10
    label(ax, ix, a_bottom + 0.07, "per weather year", size=SMALL)
    frame(ax, ix - iw / 2 - 0.05, a_bottom, ix + iw / 2 + 0.05, a_top)
    b_top = a_bottom - 0.10
    b_bottom = column(capacity, b_top - 0.04) - 0.10
    label(ax, ix, b_bottom + 0.07, "per capacity year", size=SMALL)
    frame(ax, ix - iw / 2 - 0.05, b_bottom, ix + iw / 2 + 0.05, b_top)
    edge = ix + iw / 2 + 0.05
    # Weather-year data enter the residual load, capacity-year data the random start.
    arrow(ax, (edge, (a_bottom + a_top) / 2), (edge + 0.07, (a_bottom + a_top) / 2),
          (edge + 0.07, centre["residual"]), (left, centre["residual"]))
    # Leave the capacity-year frame near its top, above the annealing frame.
    arrow(ax, (edge, b_top - 0.12), (edge + 0.07, b_top - 0.12),
          (edge + 0.07, centre["random"]), (left, centre["random"]))

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Title": "SA schedule heuristic"})
    fig.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
