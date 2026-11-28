#!/usr/bin/env python3
"""Picture sequences of the grid reduction (Section III) on a synthetic example.

grid_reduction_steps.pdf: raw grid -> simplification -> Ward clustering ->
aggregation. grid_reduction_allocation_steps.pdf: additionally the bus budget
per country and the allocation of power plants, renewables and load to the
reduced buses.

The example network, profiles and regions are synthetic (fixed seed); only the
procedure follows the paper: radial lines are contracted, transformers merged
and voltage levels unified; buses are clustered with Ward's criterion on
renewable profiles, restricted to AC-adjacent buses of the same country; each
cluster becomes one bus, and inter-cluster lines become corridors.

Batlow pink marks reduction and blue marks allocation. Clusters use batlowS.
Capacity factors and load shares run from dark blue to light pink.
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
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon as MplPolygon  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402
from scipy.spatial import Delaunay, Voronoi  # noqa: E402
from shapely.geometry import LineString, Point, Polygon, box  # noqa: E402
from shapely.ops import split, unary_union  # noqa: E402
from sklearn.cluster import AgglomerativeClustering  # noqa: E402

from visualisation.publication_data import figure_base  # noqa: E402
from visualisation.publication_style import (  # noqa: E402
    BATLOW_BLUE,
    BATLOW_PINK,
    crameri_categorical,
    crameri_colormap,
    text_on_fill,
)

OUTPUT_NAMES = ("grid_reduction_steps.pdf", "grid_reduction_allocation_steps.pdf")

INK = cmc.grayC(0.10)
MUTED = cmc.grayC(0.36)
LINE220 = cmc.grayC(0.62)
GHOST = cmc.grayC(0.84)
LAND = cmc.grayC(0.95)
BORDER = cmc.grayC(0.55)
REDUCTION = BATLOW_PINK
ALLOCATION = BATLOW_BLUE
CLUSTER = crameri_categorical(5)
SHADE = crameri_colormap()
XLIM, YLIM = (-0.04, 1.04), (-0.06, 0.74)

STYLE = {
    "font.family": "DejaVu Sans", "font.size": 7.5, "svg.fonttype": "none", "pdf.fonttype": 42,
    "figure.facecolor": "white", "savefig.facecolor": "white",
}


# --------------------------------------------------------------------------- example world

def blob(cx, cy, ax_, ay, coefficients, n=240):
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 1 + sum(a * np.sin(k * theta + p) for k, a, p in coefficients)
    return Polygon(np.column_stack([cx + ax_ * r * np.cos(theta), cy + ay * r * np.sin(theta)])).buffer(0)


def poisson(polygon, radius, rng, tries=6000):
    x0, y0, x1, y1 = polygon.bounds
    points = []
    for _ in range(tries):
        p = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        if polygon.buffer(-0.025).contains(Point(p)) and all(np.hypot(*(p - q)) >= radius for q in points):
            points.append(p)
    return np.array(points)


def gabriel(points, max_length=0.24):
    tri = Delaunay(points)
    edges = set()
    for simplex in tri.simplices:
        for a in range(3):
            i, j = sorted((simplex[a], simplex[(a + 1) % 3]))
            edges.add((i, j))
    keep = []
    for i, j in sorted(edges):
        m, r = (points[i] + points[j]) / 2, np.hypot(*(points[i] - points[j])) / 2
        if r * 2 > max_length:
            continue
        others = np.delete(points, [i, j], axis=0)
        if np.all(np.hypot(*(others - m).T) > r * 1.001):
            keep.append((i, j))
    return keep


def build_world(seed=11):
    rng = np.random.default_rng(seed)
    mainland = blob(0.50, 0.36, 0.47, 0.31, [(3, 0.08, 0.5), (5, 0.05, 1.3), (9, 0.025, 0.2)])
    island = blob(0.93, 0.02, 0.055, 0.04, [(3, 0.12, 0.3)], n=60)
    border = LineString([(0.50, 0.80), (0.56, 0.56), (0.47, 0.40), (0.57, 0.20), (0.52, -0.10)])
    parts = sorted(split(mainland, border).geoms, key=lambda g: g.centroid.x)
    country_a, country_b = parts[0], unary_union(parts[1:])

    nodes = poisson(mainland, 0.105, rng)
    country = np.array([0 if country_a.contains(Point(p)) else 1 for p in nodes])
    edges = gabriel(nodes)
    voltage = {e: (220 if rng.random() < 0.3 else 380) for e in edges}

    # Transformer twins (a 220 kV bus beside a 380 kV bus) and radial stubs.
    order = rng.permutation(len(nodes))
    twins = [(int(i), nodes[i] + np.array([0.028, 0.022])) for i in order[:3]]
    centre = np.array(mainland.centroid.coords[0])
    distance_to_coast = np.array([mainland.exterior.distance(Point(p)) for p in nodes])
    coastal = [int(i) for i in np.argsort(distance_to_coast)[:12]][::3][:4]
    stubs = []
    for i in coastal:
        direction = nodes[i] - centre
        direction /= np.hypot(*direction)
        stubs.append((i, nodes[i] + 0.075 * direction))
    island_node = np.array(island.centroid.coords[0])
    dc_from = int(np.argmin(np.hypot(*(nodes - island_node).T)))

    # Synthetic renewable features: smooth wind and solar fields plus noise.
    def wind(x, y):
        return 0.55 + 0.25 * np.sin(3.2 * x + 0.6) + 0.18 * np.cos(4.5 * y + 0.8)

    def solar(x, y):
        return 0.65 - 0.55 * y + 0.08 * np.sin(6 * x)

    features = np.column_stack([wind(*nodes.T), solar(*nodes.T)]) + rng.normal(0, 0.02, (len(nodes), 2))
    budgets = {0: 3, 1: 2}
    clusters = np.full(len(nodes), -1)
    label = 0
    for c, k in budgets.items():
        index = np.flatnonzero(country == c)
        position = {n: m for m, n in enumerate(index)}
        rows, cols = [], []
        for i, j in edges:
            if i in position and j in position:
                rows += [position[i], position[j]]
                cols += [position[j], position[i]]
        connectivity = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(index), len(index)))
        model = AgglomerativeClustering(n_clusters=k, linkage="ward", connectivity=connectivity)
        local = model.fit_predict(features[index])
        # Number clusters from west to east for a stable colour order.
        means = {lab: nodes[index[local == lab], 0].mean() for lab in range(k)}
        for rank, lab in enumerate(sorted(means, key=means.get)):
            clusters[index[local == lab]] = label + rank
        label += k
    centroids = np.array([nodes[clusters == c].mean(axis=0) for c in range(label)])
    counts = {}
    for i, j in edges:
        a, b = sorted((clusters[i], clusters[j]))
        if a != b:
            counts[(a, b)] = counts.get((a, b), 0) + 1

    plants = poisson(mainland.buffer(-0.03), 0.16, np.random.default_rng(seed + 1))[:13]
    plant_cluster = clusters[[int(np.argmin(np.hypot(*(nodes - p).T))) for p in plants]]
    return dict(mainland=mainland, island=island, countries=(country_a, country_b), border=border,
                nodes=nodes, country=country, edges=edges, voltage=voltage, twins=twins, stubs=stubs,
                island_node=island_node, dc_from=dc_from, wind=wind, solar=solar, features=features,
                clusters=clusters, centroids=centroids, counts=counts, budgets=budgets,
                plants=plants, plant_cluster=plant_cluster, rng=np.random.default_rng(seed + 2))


# --------------------------------------------------------------------------- drawing helpers

def polygon_patch(ax, geometry, **kwargs):
    geoms = getattr(geometry, "geoms", [geometry])
    for g in geoms:
        if g.is_empty or g.geom_type != "Polygon":
            continue
        ax.add_patch(MplPolygon(np.asarray(g.exterior.coords), closed=True, **kwargs))


def base(ax, world, *, borders=True):
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.axis("off")
    polygon_patch(ax, world["mainland"], facecolor=LAND, edgecolor="none", zorder=0)
    polygon_patch(ax, world["island"], facecolor=LAND, edgecolor="none", zorder=0)
    if borders:
        clipped = world["border"].intersection(world["mainland"])
        for g in getattr(clipped, "geoms", [clipped]):
            x, y = g.xy
            ax.plot(x, y, color=BORDER, linewidth=0.7, dashes=(3, 1.5), zorder=1)


def dc_link(ax, world, start, colour=INK, width=0.9):
    end = world["island_node"]
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-", connectionstyle="arc3,rad=-0.25",
                                 color=colour, linewidth=width, linestyle=(0, (2.5, 1.5)), zorder=2))
    ax.plot(*end, "o", markersize=3.0, markerfacecolor=INK, markeredgecolor="white",
            markeredgewidth=0.4, zorder=5)


def lines(ax, world, segments, colour, width, z=2, dashes=None):
    collection = LineCollection(segments, colors=[colour], linewidths=width, zorder=z)
    if dashes:
        collection.set_linestyle((0, dashes))
    ax.add_collection(collection)


def draw_raw(ax, world):
    base(ax, world)
    n = world["nodes"]
    for (i, j), v in world["voltage"].items():
        lines(ax, world, [[n[i], n[j]]], INK if v == 380 else LINE220, 0.9 if v == 380 else 0.6)
    for i, p in world["stubs"]:
        lines(ax, world, [[n[i], p]], LINE220, 0.6)
        ax.plot(*p, "o", markersize=2.2, color=LINE220, zorder=4)
    ax.plot(*n.T, "o", markersize=2.6, color=INK, zorder=4)
    for i, p in world["twins"]:
        lines(ax, world, [[n[i], p]], LINE220, 0.6)
        for q in (n[i], p):
            ax.add_patch(Circle(q, 0.017, facecolor="white", edgecolor=INK, linewidth=0.6, zorder=5))
    dc_link(ax, world, n[world["dc_from"]])


def draw_simplified(ax, world):
    base(ax, world)
    n = world["nodes"]
    for i, p in world["stubs"]:
        lines(ax, world, [[n[i], p]], GHOST, 0.6, z=1)
        ax.plot(*p, "o", markersize=2.2, color=GHOST, zorder=1)
    for i, p in world["twins"]:
        ax.plot(*p, "o", markersize=2.2, color=GHOST, zorder=1)
    lines(ax, world, [[n[i], n[j]] for i, j in world["edges"]], INK, 0.9)
    ax.plot(*n.T, "o", markersize=2.6, color=INK, zorder=4)
    dc_link(ax, world, n[world["dc_from"]])


def draw_budget(ax, world):
    base(ax, world)
    for c, (geometry, k) in enumerate(zip(world["countries"], world["budgets"].values())):
        polygon_patch(ax, geometry, facecolor=REDUCTION, edgecolor="none", zorder=0.5)
        cx, cy = geometry.representative_point().coords[0]
        for m in range(k):
            ax.add_patch(Circle((cx + (m - (k - 1) / 2) * 0.075, cy - 0.02), 0.026, facecolor="white",
                                edgecolor=INK, linewidth=0.8, zorder=4))
    dc_link(ax, world, world["nodes"][world["dc_from"]], colour=MUTED)


def cluster_regions(world):
    """Union of the node catchments (Voronoi cells within the country) per cluster."""
    cells = voronoi_cells(world["nodes"], world["mainland"])
    regions = []
    for c in range(len(world["centroids"])):
        members = np.flatnonzero(world["clusters"] == c)
        country = world["countries"][world["country"][members[0]]]
        regions.append(unary_union([cells[i] for i in members]).intersection(country))
    return regions


def draw_clusters(ax, world):
    base(ax, world)
    n, cl = world["nodes"], world["clusters"]
    for c, region in enumerate(cluster_regions(world)):
        polygon_patch(ax, region, facecolor=CLUSTER[c], alpha=0.55, edgecolor="none", zorder=1)
        polygon_patch(ax, region, facecolor="none", edgecolor="white", linewidth=1.0, zorder=1.5)
    lines(ax, world, [[n[i], n[j]] for i, j in world["edges"]], MUTED, 0.6)
    for c in range(len(world["centroids"])):
        ax.plot(*n[cl == c].T, "o", markersize=3.0, markerfacecolor=CLUSTER[c], markeredgecolor=INK,
                markeredgewidth=0.5, zorder=4)
    dc_link(ax, world, n[world["dc_from"]], colour=MUTED, width=0.7)


def draw_aggregate(ax, world, *, node_scale=1.0, colour_nodes=True):
    base(ax, world)
    n, cl, cen = world["nodes"], world["clusters"], world["centroids"]
    for c, region in enumerate(cluster_regions(world)):
        polygon_patch(ax, region, facecolor=CLUSTER[c], alpha=0.18, edgecolor="none", zorder=0.5)
    lines(ax, world, [[n[i], n[j]] for i, j in world["edges"]], GHOST, 0.5, z=1)
    ax.plot(*n.T, "o", markersize=1.8, color=GHOST, zorder=1)
    for (a, b), count in world["counts"].items():
        lines(ax, world, [[cen[a], cen[b]]], INK, 0.6 + 0.55 * count, z=2)
    dc_link(ax, world, cen[cl[world["dc_from"]]])
    for c, p in enumerate(cen):
        ax.plot(*p, "o", markersize=6.5 * node_scale, markerfacecolor=CLUSTER[c] if colour_nodes else INK,
                markeredgecolor=INK, markeredgewidth=0.7, zorder=5)



def reduced_nodes(ax, world, size=5.5):
    cen = world["centroids"]
    for (a, b), count in world["counts"].items():
        lines(ax, world, [[cen[a], cen[b]]], MUTED, 0.5 + 0.35 * count, z=3)
    dc_link(ax, world, cen[world["clusters"][world["dc_from"]]], colour=MUTED, width=0.7)
    for c, p in enumerate(cen):
        ax.plot(*p, "o", markersize=size, markerfacecolor=CLUSTER[c], markeredgecolor=INK,
                markeredgewidth=0.7, zorder=6)


def draw_plants(ax, world):
    base(ax, world)
    cen = world["centroids"]
    for p, c in zip(world["plants"], world["plant_cluster"]):
        ax.add_patch(FancyArrowPatch(p, cen[c], arrowstyle="-|>,head_length=2.2,head_width=1.2",
                                     color=MUTED, linewidth=0.5, shrinkA=2.5, shrinkB=4, zorder=3))
        x, y = p
        ax.add_patch(MplPolygon([(x - 0.022, y - 0.016), (x + 0.022, y - 0.016), (x + 0.022, y + 0.004),
                                 (x + 0.006, y + 0.004), (x + 0.006, y + 0.022), (x - 0.006, y + 0.022),
                                 (x - 0.006, y + 0.004), (x - 0.022, y + 0.004)], closed=True,
                                facecolor="white", edgecolor=INK, linewidth=0.55, zorder=4))
    reduced_nodes(ax, world)


def voronoi_cells(points, clip):
    far = np.array([[-5, -5], [-5, 5], [5, -5], [5, 5]])
    vor = Voronoi(np.vstack([points, far]))
    cells = []
    for i in range(len(points)):
        region = vor.regions[vor.point_region[i]]
        cells.append(Polygon(vor.vertices[region]).intersection(clip))
    return cells


def draw_res(ax, world, norm):
    base(ax, world, borders=False)
    land = unary_union([world["mainland"], world["island"]])
    step = 0.05
    patches, values = [], []
    for x in np.arange(XLIM[0], XLIM[1], step):
        for y in np.arange(YLIM[0], YLIM[1], step):
            cell = box(x, y, x + step, y + step)
            if land.contains(cell.centroid):
                patches.append(np.asarray(cell.exterior.coords))
                values.append(0.55 * world["wind"](x + step / 2, y + step / 2)
                              + 0.45 * world["solar"](x + step / 2, y + step / 2))
    ax.add_collection(PolyCollection(patches, array=np.array(values), cmap=SHADE, norm=norm,
                                     edgecolors="white", linewidths=0.25, zorder=1))
    for cell in voronoi_cells(world["centroids"], world["mainland"]):
        for g in getattr(cell, "geoms", [cell]):
            if g.geom_type == "Polygon":
                ax.plot(*g.exterior.xy, color="white", linewidth=1.1, zorder=2)
    reduced_nodes(ax, world)


def draw_load(ax, world, norm):
    base(ax, world, borders=False)
    rng = np.random.default_rng(5)
    seeds = poisson(world["mainland"], 0.11, rng)
    cells = voronoi_cells(seeds, world["mainland"])
    hotspots = np.array([[0.25, 0.45], [0.70, 0.30], [0.48, 0.15]])
    density = [0.25 + sum(0.9 * np.exp(-np.sum((s - h) ** 2) / 0.015) for h in hotspots) for s in seeds]
    cen = world["centroids"]
    for cell, value in zip(cells, density):
        polygon_patch(ax, cell, facecolor=SHADE(norm(value)), edgecolor="white", linewidth=0.6, zorder=1)
        c = int(np.argmin(np.hypot(*(cen - np.array(cell.centroid.coords[0])).T)))
        ax.plot(*np.array([cell.centroid.coords[0], cen[c]]).T, color=INK, linewidth=0.3,
                alpha=0.45, zorder=2)
    reduced_nodes(ax, world)


# --------------------------------------------------------------------------- composition

def step_title(fig, ax, number, text, colour, dy=0.034):
    x0, y0, w, h = ax.get_position().bounds
    fig.text(x0 + 0.010, y0 + h + dy, str(number), ha="center", va="center", fontsize=6.5,
             fontweight="bold", color=text_on_fill(colour),
             bbox={"boxstyle": "circle,pad=0.25", "facecolor": colour, "edgecolor": INK, "linewidth": 0.6})
    fig.text(x0 + 0.027, y0 + h + dy, text, ha="left", va="center", fontsize=8, fontweight="bold",
             color=INK)


def arrow_between(fig, left, right):
    a, b = left.get_position(), right.get_position()
    y = a.y0 + a.height / 2
    fig.patches.append(FancyArrowPatch((a.x1 + 0.004, y), (b.x0 - 0.004, y), transform=fig.transFigure,
                                       arrowstyle="-|>,head_length=3,head_width=1.8", color=MUTED,
                                       linewidth=0.9, figure=fig))


def band(fig, axes, colour):
    x0 = min(a.get_position().x0 for a in axes) - 0.012
    x1 = max(a.get_position().x1 for a in axes) + 0.012
    y0 = min(a.get_position().y0 for a in axes) - 0.015
    y1 = max(a.get_position().y1 for a in axes) + 0.070
    fig.patches.append(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, facecolor="#f4f4f4",
                                      edgecolor=MUTED, linewidth=0.6, linestyle=(0, (3, 2)), zorder=-1,
                                      figure=fig))
    return y0, y1


def legend_handles():
    return [Line2D([], [], color=INK, linewidth=0.9, label="380 kV"),
            Line2D([], [], color=LINE220, linewidth=0.6, label="220 kV"),
            Line2D([], [], color=INK, linewidth=0.9, linestyle=(0, (2.5, 1.5)), label="DC"),
            Line2D([], [], marker="o", linestyle="none", markersize=4, markerfacecolor="white",
                   markeredgecolor=INK, markeredgewidth=0.6, label="transformer"),
            Line2D([], [], color=GHOST, linewidth=1.2, marker="o", markersize=2.2, label="removed"),
            Line2D([], [], color=BORDER, linewidth=0.7, linestyle=(0, (3, 1.5)), label="border")]


def legend_row(fig, y):
    fig.legend(handles=legend_handles(), loc="lower left", bbox_to_anchor=(0.02, y), ncol=6, frameon=False,
               fontsize=7, handlelength=2.0, columnspacing=1.4)


def colourbar(fig, rect, norm):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SHADE), cax=cax, orientation="horizontal")
    cb.set_ticks([norm.vmin, norm.vmax])
    cb.set_ticklabels(["low", "high"])
    cb.ax.tick_params(labelsize=6.5, length=0, pad=1.5)
    cb.outline.set_linewidth(0.4)
    cax.set_title("capacity factor, load share", fontsize=6.5, color=MUTED, pad=2)


def variant1(world):
    fig = plt.figure(figsize=(7.16, 1.95))
    width, gap, left, bottom, height = 0.215, 0.032, 0.012, 0.15, 0.68
    axes = [fig.add_axes([left + k * (width + gap), bottom, width, height]) for k in range(4)]
    draw_raw(axes[0], world)
    draw_simplified(axes[1], world)
    draw_clusters(axes[2], world)
    draw_aggregate(axes[3], world)
    for k, text in enumerate(("Raw grid", "Simplify", "Cluster (Ward)", "Aggregate")):
        step_title(fig, axes[k], k + 1, text, REDUCTION)
    for a, b in zip(axes, axes[1:]):
        arrow_between(fig, a, b)
    legend_row(fig, 0.0)
    return fig


def variant2(world):
    fig = plt.figure(figsize=(7.16, 3.25))
    width, gap, left = 0.172, 0.027, 0.012
    top_bottom, height, low_bottom = 0.555, 0.355, 0.055
    axes = [fig.add_axes([left + k * (width + gap), top_bottom, width, height]) for k in range(5)]
    norm = Normalize(0.25, 1.15)
    lower = [fig.add_axes([left + (k + 2) * (width + gap), low_bottom, width, height]) for k in range(3)]
    draw_raw(axes[0], world)
    draw_simplified(axes[1], world)
    draw_budget(axes[2], world)
    draw_clusters(axes[3], world)
    draw_aggregate(axes[4], world)
    draw_plants(lower[0], world)
    draw_res(lower[1], world, norm)
    draw_load(lower[2], world, norm)
    titles = ("Raw grid", "Simplify", "Bus budget", "Cluster (Ward)", "Aggregate")
    for k, text in enumerate(titles):
        step_title(fig, axes[k], k + 1, text, REDUCTION)
    for k, text in enumerate(("Power plants", "Renewables", "Load")):
        step_title(fig, lower[k], k + 6, text, ALLOCATION)
    for a, b in zip(axes, axes[1:]):
        arrow_between(fig, a, b)
    # Bus budget per country from 25 % generation and 75 % demand shares.
    axes[2].text(0.5, 0.0, "25 % generation, 75 % demand", transform=axes[2].transAxes, ha="center",
                 va="bottom", fontsize=6.3, color=MUTED)
    top_low, _ = band(fig, axes, REDUCTION)
    _, low_top = band(fig, lower, ALLOCATION)
    a = axes[4].get_position()
    fig.patches.append(FancyArrowPatch((a.x0 + a.width / 2, top_low - 0.002), (a.x0 + a.width / 2, low_top + 0.004),
                                       transform=fig.transFigure, arrowstyle="-|>,head_length=3,head_width=1.8",
                                       color=MUTED, linewidth=0.9, figure=fig))
    fig.legend(handles=legend_handles(), loc="upper left", bbox_to_anchor=(0.015, 0.47), ncol=2,
               frameon=False, fontsize=7, handlelength=2.0, columnspacing=1.6, labelspacing=0.7)
    colourbar(fig, [0.035, 0.085, 0.30, 0.03], norm)
    return fig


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
        world = build_world()
        for variant, name in zip((variant1, variant2), OUTPUT_NAMES):
            figure = variant(world)
            path = args.output_dir / name
            figure.savefig(path, metadata={"Title": "Grid reduction steps (synthetic example)"})
            plt.close(figure)
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
