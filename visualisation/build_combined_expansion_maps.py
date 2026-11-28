"""Combine CEP corridor investments and regional generation/storage additions.

Gross endogenous additions are read from the retained CEP result and export,
not inferred from differences between target-year installed capacities.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PureWindowsPath
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import Wedge
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point, box
from shapely.ops import nearest_points
from shapely.plotting import patch_from_polygon

from model.data_roots import EXTERNAL_DATA_ROOT, DATA_ROOT, RESULTS_ROOT, PAPER_FIGURES_DIRECTORY, file_sha256
from visualisation.publication_style import MAP_BORDER_COLOR, MAP_WATER_COLOR, TRANSMISSION_COLOURS
from visualisation.build_supply_load_density_maps import (
    DEFAULT_LOAD_SHARE_CMAP, DEFAULT_VARIANT_TEMPLATE, LEGEND_FONT_SIZE, LEGEND_TITLE_FONT, LOAD_SHARE_CMAPS,
    add_eastern_legends, discover_paper_cases, load_grid_reduction_plotter,
)
from visualisation.topology_projection import (
    MAP_CRS, PROJECTION, geographic_cover, map_bounds, projected_segments, set_map_extent,
)
from visualisation.publication_style import CATEGORY_COLORS, CATEGORY_ORDER
from visualisation.topology_resources import renewable_category

CELL_METRES = 250_000
BASE_GRID_COLOR = "#e6e6e6"
OFFSHORE_GRID_COLOR = "#666666"
# Preserve the asset colour on land and water. Dashed strokes identify new corridors.
CORRIDOR_COLORS = {
    "AC": (TRANSMISSION_COLOURS["AC"], TRANSMISSION_COLOURS["AC"]),
    "DC": (TRANSMISSION_COLOURS["DC"], TRANSMISSION_COLOURS["DC"]),
}


def read_expansion(case):
    """Locate the AC and DC corridor additions on the certified maintenance grid."""
    buses = pd.read_csv(case.directory / "buses.csv", sep=";").set_index("bus_id")
    pieces = []
    for kind, filename, ident, source, target, addition in (
        ("AC", "lines.csv", "line_id", "u", "v", "cep_circuits_added"),
        ("DC", "links.csv", "link_id", "bus0", "bus1", "cep_added_mw"),
    ):
        frame = pd.read_csv(case.directory / filename, sep=";")
        values = pd.to_numeric(frame[addition], errors="raise")
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid CEP additions: {case.directory / filename}")
        if kind == "AC" and not np.allclose(values, values.round()):
            raise ValueError("AC additions must be discrete circuits")
        out = pd.DataFrame({"element_id": frame[ident], "kind": kind, "addition": values})
        for suffix, column in (("from", source), ("to", target)):
            out[f"lon_{suffix}"] = frame[column].map(buses["lon"])
            out[f"lat_{suffix}"] = frame[column].map(buses["lat"])
        if not np.isfinite(out[["lon_from", "lat_from", "lon_to", "lat_to"]]).all().all():
            raise ValueError("Unmapped transmission endpoints")
        # DC residual investments below 1 MW are recorded but not highlighted.
        out["highlighted"] = values >= (1 if kind == "DC" else 0.5)
        pieces.append(out)
    return pd.concat(pieces, ignore_index=True)


def positive_additions(values):
    """Clip numerical noise around zero and reject materially negative investment increments."""
    numeric = pd.to_numeric(values, errors="raise")
    if not np.isfinite(numeric).all() or (numeric < -1e-4).any():
        raise ValueError("Nonfinite or materially negative CEP additions")
    return numeric.clip(lower=0)


def capacity_linewidth(capacity_mw):
    """Match the input topology renderer's common AC/DC capacity scale."""
    values = np.asarray(capacity_mw, dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid additional transmission capacity")
    return np.maximum(.2, .6 * np.sqrt(values / 1000))


def corridor_capacity_additions(edges, ac_export, dc_export):
    """Recover added corridor capacity in MW from the CEP branch ratings and investment decisions."""
    out = edges.copy()
    for kind, frame, ident, rating in (("AC", ac_export, "line_id", "s_nom"),
                                      ("DC", dc_export, "link_id", "p_nom")):
        mask = out.kind.eq(kind)
        final = out.loc[mask, "element_id"].map(frame.set_index(ident)[rating])
        out.loc[mask, "added_capacity_mw"] = positive_additions(final - out.loc[mask, "baseline_mw"])
    dc = out.kind.eq("DC")
    if not np.allclose(out.loc[dc, "added_capacity_mw"], out.loc[dc, "addition"], atol=1e-4):
        raise ValueError("DC export and CEP addition fields disagree")
    ac = out.kind.eq("AC")
    if not np.allclose(out.loc[ac & out.addition.eq(0), "added_capacity_mw"], 0, atol=1e-4):
        raise ValueError("AC capacity changed without added circuits")
    if (out.loc[ac & out.addition.gt(0), "added_capacity_mw"] <= 0).any():
        raise ValueError("Added AC circuits have no additional capacity")
    return out


def load_case(case):
    """Join the audited CEP investment exports to the matching network geometry and resource sites."""
    manifest = json.loads((case.input_root / "cep_maintenance_manifest.json").read_text(encoding="utf-8"))
    audit_path = Path(manifest["cep_audit_path"])
    planning = RESULTS_ROOT / "planning"
    # A transferred certificate can record the original machine's directory.
    # Bind its relocated audit and result files by digest before drawing.
    if not audit_path.is_file():
        name = PureWindowsPath(manifest["cep_audit_path"]).name
        audit_path = next((p for p in planning.rglob(name)
                           if file_sha256(p) == manifest["cep_audit_sha256"]), audit_path)
    if file_sha256(audit_path) != manifest["cep_audit_sha256"]:
        raise ValueError(f"CEP audit digest differs from the maintenance certificate: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))
    if audit["status"] != "passed":
        raise ValueError(f"Uncertified CEP export: {audit_path}")
    recorded_results = audit["horizons"][str(case.year)]["outputs"]
    results = planning / f"paper{case.network_level}" / str(case.year) / "results"
    if not results.is_dir():
        results = Path(recorded_results)
    # PureWindowsPath accepts slash and backslash separators on every platform.
    pinned = {PureWindowsPath(item["path"]): item["sha256"] for item in audit["checked_files"]}
    for name in ("gas.csv", "lines.csv", "links.csv"):
        if file_sha256(results / name) != pinned[PureWindowsPath(recorded_results) / name]:
            raise ValueError(f"Result file differs from the audited version: {results / name}")
    variant = Path(f"target_year_{case.year}") / case.directory.name
    res_path = case.input_root / "renewables" / variant / "res_wdpa/res_bus_cap_preprocessed/res_capacity_bus.csv"
    res = pd.read_csv(res_path)
    if not np.allclose(res.current_capacity_mw + res.added_capacity_mw, res.scenario_capacity_mw, atol=1e-4):
        raise ValueError("Inconsistent renewable export capacity balance")
    res["category"] = res.technology.map(renewable_category)
    res["added_mw"] = positive_additions(res.added_capacity_mw)
    gas = pd.read_csv(results / "gas.csv")
    gas["added_mw"] = positive_additions(gas.added_mw)
    if not np.allclose(gas.brownfield_mw + gas.added_mw, gas.optimal_mw, atol=1e-4):
        raise ValueError("Inconsistent gas investment balance")
    # Ensure the result belongs to the maintenance snapshot, including locations.
    thermal = pd.read_csv(case.input_root / "powerplants" / variant / "thermal/thermal_units.csv", sep=";")
    exported = thermal.loc[thermal.group_id.str.contains("|cep|", regex=False)].groupby("bus_id").installed_capacity_mw.sum()
    planned = gas.groupby("bus_id").optimal_mw.sum()
    check = pd.concat([exported.rename("export"), planned.rename("result")], axis=1).fillna(0)
    if not np.allclose(check["export"], check["result"], atol=1e-3):
        raise ValueError("Gas result and maintenance snapshot disagree")
    gas["category"] = "Gas"
    bess_path = case.input_root / "bess" / variant / "bess_capacity_country_bus.csv"
    bess = pd.read_csv(bess_path, sep=";")
    bess["added_mw"] = positive_additions(bess.added_allocated_mw)
    bess["category"] = "BESS"
    resources = pd.concat([frame[["bus_id", "category", "added_mw"]] for frame in (res, gas, bess)])
    resources = resources.groupby(["bus_id", "category"], as_index=False).added_mw.sum()
    buses = pd.read_csv(case.directory / "buses.csv", sep=";").set_index("bus_id")
    for column in ("lon", "lat"):
        resources[column] = resources.bus_id.map(buses[column])
    if not np.isfinite(resources[["lon", "lat"]]).all().all():
        raise ValueError("Investment buses are missing from the model grid")
    edges = read_expansion(case)
    lines = pd.read_csv(results / "lines.csv").set_index("line_id")
    links = pd.read_csv(results / "links.csv")
    links = links.loc[links.branch_type.eq("link")].set_index("source_id")
    for kind, source, column in (("AC", lines, "s_nom_mw"), ("DC", links, "p_nom_mw")):
        mask = edges.kind.eq(kind)
        edges.loc[mask, "baseline_mw"] = edges.loc[mask, "element_id"].map(source[column])
    if edges.baseline_mw.isna().any() or (edges.baseline_mw < 0).any():
        raise ValueError("Cannot classify corridor baseline capacity")
    edges["investment_type"] = np.where(edges.baseline_mw > 1e-6, "reinforcement", "new_model_corridor")
    edges = corridor_capacity_additions(
        edges, pd.read_csv(case.directory / "lines.csv", sep=";"),
        pd.read_csv(case.directory / "links.csv", sep=";"),
    )
    source = dict(maintenance_manifest=str(case.input_root / "cep_maintenance_manifest.json"),
                  export_audit=str(audit_path), result_directory=str(results),
                  renewable_export=str(res_path), bess_export=str(bess_path))
    return resources, edges, source


def regional_resources(resources, land):
    """Aggregate into cells but anchor pies at contributing connection buses.

    Prefer the land bus nearest the capacity-weighted centroid. Coastal outline
    discrepancies up to 1 km are corrected for display only; truly offshore
    buses are retained. Land geometry must use EPSG:3035.
    """
    out = resources.copy()
    x, y = PROJECTION.transform(out.lon.to_list(), out.lat.to_list())
    out["x"], out["y"] = x, y
    out["cell_x"] = np.floor(np.asarray(x) / CELL_METRES).astype(int)
    out["cell_y"] = np.floor(np.asarray(y) / CELL_METRES).astype(int)
    grouped = out.groupby(["cell_x", "cell_y", "category"], as_index=False).added_mw.sum()
    if not np.isclose(grouped.added_mw.sum(), out.added_mw.sum()):
        raise ValueError("Regional aggregation changed resource totals")
    display = Transformer.from_crs(MAP_CRS, 4326, always_xy=True)
    positions = []
    for (cx, cy), group in out.loc[out.added_mw > 0].groupby(["cell_x", "cell_y"]):
        buses = group.groupby(["bus_id", "lon", "lat", "x", "y"], as_index=False).added_mw.sum()
        centroid = np.average(buses[["x", "y"]], axis=0, weights=buses.added_mw)
        buses["on_land"] = [land.covers(Point(px, py)) for px, py in zip(buses.x, buses.y)]
        candidates = buses.loc[buses.on_land] if buses.on_land.any() else buses
        candidates = candidates.assign(distance=((candidates[["x", "y"]] - centroid) ** 2).sum(axis=1))
        anchor = candidates.sort_values(["distance", "bus_id"]).iloc[0]
        point = Point(anchor.x, anchor.y)
        position = (anchor.lon, anchor.lat)
        shift = 0.0
        method = "representative_land_bus" if anchor.on_land else "representative_offshore_bus"
        if not anchor.on_land and point.distance(land) <= 1000:
            coast = nearest_points(land, point)[0]
            position = display.transform(coast.x, coast.y)
            shift = point.distance(coast)
            method = "representative_bus_coastal_snap"
        positions.append(dict(cell_x=cx, cell_y=cy, representative_bus_id=anchor.bus_id,
                              source_lon=anchor.lon, source_lat=anchor.lat,
                              plot_lon=position[0], plot_lat=position[1],
                              position_method=method, coastal_shift_m=shift))
    columns = ["cell_x", "cell_y", "representative_bus_id", "source_lon", "source_lat",
               "plot_lon", "plot_lat", "position_method", "coastal_shift_m"]
    return grouped.merge(pd.DataFrame(positions, columns=columns), on=["cell_x", "cell_y"],
                         how="left", validate="many_to_one")


def draw_pie(ax, position, values, area_scale):
    """Use display-space circles so projection/aspect cannot distort pie areas."""
    total = values.sum()
    radius = np.sqrt(total / area_scale) * 12
    area = DrawingArea(2 * radius, 2 * radius)
    angle = 90.0
    for category in CATEGORY_ORDER:
        value = values.get(category, 0)
        if value <= 0:
            continue
        end = angle + 360 * value / total
        area.add_artist(Wedge((radius, radius), radius, angle, end,
                              facecolor=CATEGORY_COLORS[category], edgecolor="white", linewidth=.25))
        angle = end
    ax.add_artist(AnnotationBbox(area, position, frameon=False, pad=0, zorder=5))


def add_coastal_lines(ax, segments, land_path, land_color, water_color, *, linewidths, zorder):
    """Use the offshore stroke up to the coastline, including corridors with both ends on land."""
    if not len(segments):
        return
    ax.add_collection(LineCollection(segments, colors=water_color, linewidths=linewidths, zorder=zorder))
    on_land = LineCollection(segments, colors=land_color, linewidths=linewidths, zorder=zorder)
    ax.add_collection(on_land)
    on_land.set_clip_path(land_path, ax.transData)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maintenance-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--years", type=int, nargs="+", choices=(2030, 2040), default=(2030, 2040))
    parser.add_argument("--network-levels", type=int, nargs="+", choices=(128, 256), default=(128, 256))
    parser.add_argument("--countries-shapefile", type=Path,
                        default=EXTERNAL_DATA_ROOT / "Natural Earth/50m_cultural/ne_50m_admin_0_countries.shp")
    parser.add_argument("--network-disaggregation-repo", type=Path,
                        default=Path(__file__).resolve().parents[2] / "network_disaggregation")
    args = parser.parse_args(argv)
    output = args.output_dir or RESULTS_ROOT / PAPER_FIGURES_DIRECTORY / "topology/expansion"
    output.mkdir(parents=True, exist_ok=True)
    renderer = load_grid_reduction_plotter(args.network_disaggregation_repo)
    countries = args.countries_shapefile
    if not countries.is_file():
        raise FileNotFoundError(f"Missing detailed country outlines: {countries}; see docs/paper_figures.md")
    world = gpd.read_file(countries).to_crs(4326)
    xmin, xmax, ymin, ymax = renderer.DEFAULT_BBOX
    # Use unclipped European land for anchor selection, including border cells.
    land = world.clip(box(xmin - 5, ymin - 5, xmax + 5, ymax + 5)).to_crs(MAP_CRS).geometry.make_valid().union_all()
    land_path = patch_from_polygon(land).get_path()
    bounds = map_bounds(renderer.DEFAULT_BBOX)
    world = world.clip(geographic_cover(bounds)).to_crs(MAP_CRS)
    land_color = to_hex(LOAD_SHARE_CMAPS[DEFAULT_LOAD_SHARE_CMAP](0.0))
    prepared = []
    for case in discover_paper_cases(args.maintenance_root, args.years, args.network_levels, DEFAULT_VARIANT_TEMPLATE):
        resources, edges, source = load_case(case)
        prepared.append((case, resources, regional_resources(resources, land), edges, source))
    all_categories = set().union(*(set(resources.loc[resources.added_mw > .001, "category"]) for _, resources, _, _, _ in prepared))
    reports = []
    # Circle area reference is fixed for every map: radius 12 points = 50 GW.
    area_scale = 50_000
    for case, resources, regional, edges, source in prepared:
        fig, ax = plt.subplots(figsize=(10.5, 11))
        ax.set_facecolor(MAP_WATER_COLOR)
        world.plot(ax=ax, color=land_color, edgecolor=MAP_BORDER_COLOR, linewidth=.4, zorder=0)
        segments = projected_segments(edges)
        existing = edges.investment_type.eq("reinforcement")
        # A new corridor has no baseline stroke in the gaps of its dashed line.
        add_coastal_lines(ax, segments[existing], land_path, BASE_GRID_COLOR, OFFSHORE_GRID_COLOR,
                         linewidths=.4, zorder=1)
        for kind, (asset_color, offshore_color) in CORRIDOR_COLORS.items():
            added = edges.kind.eq(kind) & edges.highlighted
            reinforced = added & existing
            add_coastal_lines(ax, segments[reinforced], land_path, asset_color, offshore_color,
                             linewidths=capacity_linewidth(edges.loc[reinforced, "added_capacity_mw"]), zorder=3)
            new = added & ~existing
            ax.add_collection(LineCollection(segments[new], colors=asset_color, linestyles="dashed",
                linewidths=capacity_linewidth(edges.loc[new, "added_capacity_mw"]), zorder=3))
        for _, group in regional.groupby(["cell_x", "cell_y"]):
            if group.added_mw.sum() < 1:
                continue
            position = PROJECTION.transform(group.plot_lon.iloc[0], group.plot_lat.iloc[0])
            draw_pie(ax, position, group.set_index("category").added_mw, area_scale)
        set_map_extent(ax, bounds)
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
        totals = resources.groupby("category").added_mw.sum()
        storage = totals.get("BESS", 0) / 1000
        generation = (totals.sum() - totals.get("BESS", 0)) / 1000
        previous = 2025 if case.year == 2030 else 2030
        categories = [Patch(facecolor=CATEGORY_COLORS[c], label=c)
                      for c in CATEGORY_ORDER if c in all_categories]
        fig.legend(handles=categories, loc="lower center", bbox_to_anchor=(.5, .016), ncol=max(1, min(6, len(categories))),
                   frameon=False, title="Supply resources", fontsize=LEGEND_FONT_SIZE,
                   title_fontproperties=LEGEND_TITLE_FONT)
        transmission = [Line2D([], [], color=CORRIDOR_COLORS["AC"][0], lw=2, label="AC line"),
                        Line2D([], [], color=CORRIDOR_COLORS["DC"][0], lw=2, label="HVDC link"),
                        Line2D([], [], color="#555555", lw=1.5, label="Reinforcement"),
                        Line2D([], [], color="#555555", lw=1.5, ls="--", label="New corridor")]
        sizes = [Line2D([], [], color="none", marker="o", markeredgecolor="#444444", markerfacecolor="none",
                       markersize=24 * np.sqrt(gw * 1000 / area_scale), label=f"{gw} GW") for gw in (5, 20, 50)]
        fig.subplots_adjust(left=.025, right=.975, bottom=.09, top=.985)
        line_sizes = [Line2D([], [], color="#666666", linewidth=float(capacity_linewidth(gw * 1000)),
                            label=f"{gw} GW") for gw in (1, 5, 10)]
        add_eastern_legends(ax, (("Grid elements", transmission), ("Resource capacity", sizes),
                                 ("Transmission capacity", line_sizes)))
        stem = f"network_generation_transmission_expansion_{previous}_{case.year}_k{case.network_level}"
        for extension in ("pdf", "svg"):
            fig.savefig(output / f"{stem}.{extension}", facecolor="white")
        plt.close(fig)
        resources.to_csv(output / f"{stem}_bus_additions.csv", index=False)
        regional.to_csv(output / f"{stem}_regional_additions.csv", index=False)
        edges.to_csv(output / f"{stem}_corridors.csv", index=False)
        reports.append(dict(year=case.year, network_level=case.network_level, sources=source, output_stem=stem,
                            additions_by_technology_mw=totals.to_dict(),
                            corridor_counts=edges.loc[edges.highlighted].groupby(["kind", "investment_type"]).size().to_dict()))
        reports[-1]["corridor_counts"] = {"/".join(k): int(v) for k, v in reports[-1]["corridor_counts"].items()}
        print(f"Generated {stem}: generation {generation:.1f} GW, BESS {storage:.1f} GW; {reports[-1]['corridor_counts']}", flush=True)
    (output / "combined_expansion_sources.json").write_text(json.dumps(dict(
        cell_metres=CELL_METRES, aggregation_crs=MAP_CRS, map_crs=MAP_CRS,
        countries_shapefile=str(countries), land_color=land_color, water_color=MAP_WATER_COLOR,
        base_grid_color=BASE_GRID_COLOR, offshore_grid_color=OFFSHORE_GRID_COLOR,
        reinforcement_colors={kind: dict(land=colors[0], water=colors[1]) for kind, colors in CORRIDOR_COLORS.items()},
        pie_position="Contributing land bus nearest capacity-weighted regional centroid; prefer land buses; "
                     "if none, retain contributing offshore bus with display-only coastal snap up to 1000 m",
        map_bbox=list(renderer.DEFAULT_BBOX), map_aspect="equal", pie_radius_12pt_capacity_mw=area_scale,
        transmission_width="max(0.2, 0.6 * sqrt(added_capacity_mw / 1000)) points; common AC/DC scale",
        transmission_capacity_basis="exported post-investment rating minus CEP baseline rating",
        source_scope="Gross endogenous CEP generation and BESS additions; no exogenous fleet changes or retirements",
        corridor_definition="Positive baseline MW = reinforcement; zero baseline MW = new model corridor",
        maps=reports), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
