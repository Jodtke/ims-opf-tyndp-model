"""Render supply and load-density maps from actual paper/CEP inputs.

The geometry, load-density background, and map layout are provided by the
current network-disaggregation plotter. Resource capacities come from each
maintenance snapshot; the copied pre-expansion plant inventory is never used.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from cmcrameri import cm as cmc
from matplotlib.colors import to_hex
from matplotlib.legend import Legend
from matplotlib.patches import Rectangle

from model.data_roots import DATA_ROOT, RESULTS_ROOT, PAPER_FIGURES_DIRECTORY
from visualisation.publication_style import MAP_BORDER_COLOR, MAP_WATER_COLOR, contrast_on_white
from visualisation.topology_projection import MAP_CRS
from visualisation.topology_resources import load_direct_resource_mix
from visualisation.publication_style import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
)


DEFAULT_VARIANT_TEMPLATE = "res_ward_without_A3_{level}k"
DEFAULT_LOAD_SHARE_CMAP = "batlow"
LOAD_SHARE_CMAPS = {
    "batlow": cmc.batlow,
    "lipari": cmc.lipari,
    "batlow_r": cmc.batlow_r,
    "lipari_r": cmc.lipari_r,
}
LEGEND_FONT_SIZE = 10.5
LEGEND_TITLE_FONT = {"size": 11.5, "weight": "bold"}


@dataclass(frozen=True)
class ModelGridCase:
    """Target year, resolution and input snapshot used for one model topology map."""
    year: int
    network_level: int
    directory: Path
    input_root: Path

    @property
    def output_stem(self) -> str:
        # The reduction method from the case name of --variant-template.
        method = self.directory.name.split("_without_A3")[0]
        suffix = "_paper" if self.year == 2025 else "_cep"
        return (
            "network_topology_supply_system_load_density_"
            f"{self.year}_k{self.network_level}_{method}{suffix}"
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maintenance-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--network-disaggregation-repo",
        type=Path,
        default=Path(
            os.environ.get(
                "NETWORK_DISAGGREGATION_REPO",
                Path(__file__).resolve().parents[2] / "network_disaggregation",
            )
        ),
        help="Repository containing grid/grid_reduction.py.",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="Default: results/figures/topology/model_inputs.",
    )
    parser.add_argument("--years", nargs="+", type=int, default=[2025, 2030, 2040])
    parser.add_argument(
        "--network-levels", nargs="+", type=int, choices=(128, 256), default=[128, 256]
    )
    parser.add_argument("--variant-template", default=DEFAULT_VARIANT_TEMPLATE)
    parser.add_argument("--countries-shapefile", type=Path)
    parser.add_argument(
        "--load-share-cmap",
        choices=tuple(LOAD_SHARE_CMAPS),
        default=DEFAULT_LOAD_SHARE_CMAP,
        help=(
            "Fabio Crameri colour map for mean load density. Non-default "
            "palettes are appended to output filenames."
        ),
    )
    args = parser.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = RESULTS_ROOT / PAPER_FIGURES_DIRECTORY / "topology/model_inputs"
    return args


def output_stem(case: ModelGridCase, load_share_cmap: str) -> str:
    if load_share_cmap not in LOAD_SHARE_CMAPS:
        raise ValueError(f"Unknown load-share colour map: {load_share_cmap}")
    suffix = "" if load_share_cmap == DEFAULT_LOAD_SHARE_CMAP else f"_{load_share_cmap}"
    return f"{case.output_stem}{suffix}"


def discover_paper_cases(
    maintenance_root: Path,
    years: Sequence[int],
    network_levels: Sequence[int],
    variant_template: str,
) -> list[ModelGridCase]:
    """Pair each requested resolution and target year with its observed or certified network."""
    if set(years) - {2025, 2030, 2040}:
        raise ValueError("Paper map years must be 2025, 2030 or 2040")
    cases = []
    for year in years:
        for level in network_levels:
            root = maintenance_root / "inputs" / (
                Path("paper") if year == 2025 else Path("cep") / f"paper{level}" / str(year)
            )
            directory = root / "grid" / f"target_year_{year}" / variant_template.format(level=level)
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            cases.append(ModelGridCase(year, level, directory, root))
    return cases


def load_grid_reduction_plotter(repository: Path) -> ModuleType:
    source = repository / "grid" / "grid_reduction.py"
    if not source.is_file():
        raise FileNotFoundError(source)
    repository = repository.resolve()
    if str(repository) not in sys.path:
        sys.path.insert(0, str(repository))
    spec = importlib.util.spec_from_file_location("maintenance_grid_plotter", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load map renderer from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_case_tables(case: ModelGridCase) -> dict[str, pd.DataFrame]:
    """Load topology and supply capacities from the same maintenance-model snapshot."""
    tables: dict[str, pd.DataFrame] = {}
    for name in ("buses", "lines", "links", "converters", "transformers"):
        path = case.directory / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        tables[name] = pd.read_csv(path, sep=";", low_memory=False)
    # CEP retains plants.csv for provenance; effective capacities are separate.
    resources = load_direct_resource_mix(
        case.input_root, case.year, case.directory.name,
        set(tables["buses"]["bus_id"].astype(str)),
    )
    tables["plants"] = resources.rename(columns={
        "bus": "bus_id", "category": "SupplyCategory", "capacity_mw": "Capacity",
    })
    return tables


def read_load_weights(case: ModelGridCase) -> pd.Series:
    """Sum validated mean demand in MW by bus for the load-density background."""
    path = case.directory / "reduced_plants_map_load_weights.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    weights = pd.read_csv(path, sep=";", low_memory=False)
    required = {"bus_id", "mean_load_mw"}
    missing = sorted(required.difference(weights.columns))
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
    weights["mean_load_mw"] = pd.to_numeric(weights["mean_load_mw"], errors="coerce")
    if (~np.isfinite(weights["mean_load_mw"])).any() or weights["mean_load_mw"].lt(0).any():
        raise ValueError(f"{path.name} contains invalid mean-load values")
    return weights.groupby("bus_id", observed=True)["mean_load_mw"].sum()


def read_heatmap_settings(case: ModelGridCase) -> tuple[float, float]:
    path = case.directory / "reduced_plants_map_load_share.json"
    if not path.is_file():
        return 75.0, 2.0
    metadata = json.loads(path.read_text(encoding="utf-8"))
    bandwidth = float(metadata.get("gaussian_sigma_km", 75.0))
    limits = metadata.get("color_limits", [0.0, 2.0])
    return bandwidth, float(limits[-1])


def read_load_reference_metadata(case: ModelGridCase) -> dict:
    """Retain the annual reference-load definition, separate from CEP investments.

    The model's maintenance CSVs contain sampled weekly peaks, not annual hourly
    means. The existing full-year comparison weights therefore remain the
    background for this map type; they are never replaced by averaged peaks.
    """
    path = case.directory / "reduced_plants_map_load_share.json"
    metadata = json.loads(path.read_text(encoding="utf-8-sig"))
    if int(metadata["target_year"]) != case.year:
        raise ValueError(f"Reference load year differs from map year: {path}")
    return metadata


def add_eastern_legends(map_axis, groups) -> None:
    """Align the three keys on one panel from Russia to southern Ukraine."""
    figure = map_axis.figure
    legends = []
    for title, handles in groups:
        legend = Legend(
            map_axis, handles, [handle.get_label() for handle in handles], title=title,
            loc="upper left", alignment="left", fontsize=LEGEND_FONT_SIZE, title_fontproperties=LEGEND_TITLE_FONT,
            borderaxespad=0, borderpad=.35, handlelength=2.1,
            labelspacing=1.15 if title == "Resource capacity" else .75,
            frameon=False,
        )
        legend.set_zorder(7)
        map_axis.add_artist(legend)
        legends.append(legend)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    to_axes = map_axis.transAxes.inverted()
    sizes = [legend.get_window_extent(renderer).transformed(to_axes) for legend in legends]
    top, bottom = .88, .37
    width = max(size.width for size in sizes)
    right = 1 - (6 * figure.dpi / 72) / map_axis.get_window_extent(renderer).width
    left = right - width
    # One background covers the keys and both gaps. The groups retain their own
    # row spacing, and the widest title sets the common left alignment.
    map_axis.add_patch(Rectangle(
        (left, bottom), width, top - bottom, transform=map_axis.transAxes,
        facecolor="white", edgecolor="none", alpha=.88, zorder=6, gid="eastern-legend-panel",
    ))
    gap = (top - bottom - sum(size.height for size in sizes)) / (len(sizes) - 1)
    for legend, size in zip(legends, sizes):
        legend.set_bbox_to_anchor((left, top), transform=map_axis.transAxes)
        top -= size.height + gap


def layout_load_density_legends(figure) -> None:
    """Stack the network keys over eastern Europe and reserve the footer for load and supply."""
    map_axis = figure.axes[0]
    colorbar_axis, = [axis for axis in [*figure.axes[1:], *map_axis.child_axes]
                      if "load density" in axis.get_xlabel().lower()]
    keys = {legend.get_title().get_text(): legend for legend in map_axis.get_children()
            if isinstance(legend, Legend)}
    supply = keys["Generation / Storage"]
    supply_handles = supply.legend_handles
    supply_labels = [text.get_text() for text in supply.get_texts()]
    for legend in keys.values():
        legend.remove()
    figure.set_size_inches(10.5, 11)
    figure.subplots_adjust(left=.025, right=.975, bottom=.16, top=.985)
    add_eastern_legends(map_axis, (
        ("Grid elements", keys["Grid elements"].legend_handles),
        ("Resource capacity", keys["Generation capacity"].legend_handles),
        ("Transmission capacity", keys["Transmission capacity"].legend_handles),
    ))

    position = map_axis.get_position()
    left = position.x0 + .015 * position.width
    width = .97 * position.width
    colorbar_axis.set_axes_locator(None)
    # Leave room for the colourbar's 5% upper-limit arrow.
    colorbar_axis.set_position([left, position.y0 - .049, width / 1.05, .009])
    colorbar_axis.set_xlabel("Annual reference load density [% of system load / 10,000 km²]",
                             fontproperties=LEGEND_TITLE_FONT)
    colorbar_axis.xaxis.set_label_coords(.5, 1.9)
    colorbar_axis.tick_params(axis="x", labelsize=LEGEND_FONT_SIZE)
    figure.canvas.draw()
    supply_top = figure.transFigure.inverted().transform(
        (0, colorbar_axis.get_tightbbox(figure.canvas.get_renderer()).y0 - 11 * figure.dpi / 72)
    )[1]
    figure.legend(
        supply_handles, supply_labels, title="Supply resources", loc="upper left", mode="expand",
        bbox_to_anchor=(left, supply_top, width, 0), bbox_transform=figure.transFigure,
        ncol=(len(supply_labels) + 1) // 2, frameon=False, borderpad=0, borderaxespad=0,
        fontsize=LEGEND_FONT_SIZE, title_fontproperties=LEGEND_TITLE_FONT,
        labelspacing=.45, columnspacing=1, handlelength=1.25, handletextpad=.45,
    )


def render_case(
    case: ModelGridCase,
    renderer: ModuleType,
    output_dir: Path,
    countries_shapefile: Path | None,
    load_share_cmap: str,
) -> tuple[Path, Path]:
    """Render the supplied case with matched network, supply and load tables, and export SVG and PDF."""
    tables = read_case_tables(case)
    mean_load_mw = read_load_weights(case)
    bandwidth_km, vmax = read_heatmap_settings(case)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_stem(case, load_share_cmap)
    svg_path = output_dir / f"{stem}.svg"
    pdf_path = output_dir / f"{stem}.pdf"

    renderer.FUEL_COLORS = {
        category: CATEGORY_COLORS[category] for category in CATEGORY_ORDER
    }
    renderer.LOAD_HEATMAP_CMAP = LOAD_SHARE_CMAPS[load_share_cmap]
    dark_land = contrast_on_white(renderer.LOAD_HEATMAP_CMAP(0.0)) >= 4.5
    captured: dict[str, object] = {}
    original_close = renderer.plt.close

    def capture_close(figure=None) -> None:
        captured["figure"] = figure if figure is not None else renderer.plt.gcf()

    renderer.plt.close = capture_close
    try:
        renderer.plot_plants_map(
            out_svg=svg_path,
            title="",
            buses_are_latlon=True,
            equal_area=True,
            plant_bus_col="bus_id",
            plant_fuel_col="SupplyCategory",
            plant_cap_col="Capacity",
            buses=tables["buses"],
            lines=tables["lines"],
            plants=tables["plants"],
            links=tables["links"],
            converters=tables["converters"],
            transformers=tables["transformers"],
            bbox=renderer.DEFAULT_BBOX,
            countries_path=countries_shapefile or renderer.DEFAULT_COUNTRIES_URL,
            country_border_color=MAP_BORDER_COLOR if dark_land else "black",
            country_land_alpha=1.0 if dark_land else 0.95,
            scale_transmission_capacity=True,
            mean_load_mw=mean_load_mw,
            load_heatmap_bandwidth_km=bandwidth_km,
            load_heatmap_vmax=vmax,
        )
    finally:
        renderer.plt.close = original_close

    figure = captured.get("figure")
    if figure is None:
        raise RuntimeError("The network map renderer did not return a figure")
    try:
        # The renderer hides the axes, so its axes background is not drawn.
        # Keep water below land (z=-5) and the land-clipped density (z=-4),
        # without tinting the white page or the legends outside the map.
        map_axis = figure.axes[0]
        map_axis.add_patch(Rectangle(
            (0, 0), 1, 1, transform=map_axis.transAxes,
            facecolor=MAP_WATER_COLOR, edgecolor="none", zorder=-6, clip_on=True,
        ))
        layout_load_density_legends(figure)
        figure.savefig(svg_path, format="svg", facecolor="white")
        figure.savefig(pdf_path, format="pdf", facecolor="white")
    finally:
        original_close(figure)
    return svg_path, pdf_path


def run(args: argparse.Namespace) -> list[Path]:
    cases = discover_paper_cases(
        args.maintenance_root,
        args.years,
        args.network_levels,
        args.variant_template,
    )
    renderer = load_grid_reduction_plotter(args.network_disaggregation_repo)
    outputs: list[Path] = []
    source_rows: list[dict] = []
    for case in cases:
        reference = read_load_reference_metadata(case)
        rendered = render_case(
            case,
            renderer,
            args.output_dir,
            args.countries_shapefile,
            args.load_share_cmap,
        )
        outputs.extend(rendered)
        source_rows.append({
            "source_kind": "actual_paper_inputs" if case.year == 2025 else "cep_paper_inputs",
            "target_year": case.year,
            "network_level": case.network_level,
            "source_directory": str(case.directory),
            "input_root": str(case.input_root),
            "resource_source": "model resource capacity exports",
            "load_share_colormap": args.load_share_cmap,
            "map_crs": MAP_CRS,
            "land_color": to_hex(LOAD_SHARE_CMAPS[args.load_share_cmap](0.0)),
            "max_density_color": to_hex(LOAD_SHARE_CMAPS[args.load_share_cmap](1.0)),
            "water_color": MAP_WATER_COLOR,
            "resource_colors": json.dumps(CATEGORY_COLORS, sort_keys=True),
            "load_basis": "annual_reference_country_load",
            "load_weights_file": str(case.directory / "reduced_plants_map_load_weights.csv"),
            "load_source": reference.get("load_source", ""),
            "load_allocation": reference.get("allocation", ""),
            "load_weather_years": json.dumps(reference.get("weather_years", [])),
            "mean_system_load_mw": reference.get("mean_system_load_mw"),
            "renderer_repository": str(args.network_disaggregation_repo),
            "output_stem": output_stem(case, args.load_share_cmap),
        })
        print(
            f"Generated {case.year} k{case.network_level}: "
            f"{rendered[0].name}, {rendered[1].name}"
        )
    sources_path = args.output_dir / "paper_supply_load_density_map_sources.csv"
    pd.DataFrame(source_rows).to_csv(sources_path, index=False)
    outputs.append(sources_path)
    return outputs


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
