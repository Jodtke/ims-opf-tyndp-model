#!/usr/bin/env python3
"""Plot thermal maintenance durations and annual effort by country."""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from visualisation.publication_style import CATEGORY_COLORS, position_shared_axis_titles

from model.data_roots import PAPER_FIGURES_DIRECTORY
from visualisation.publication_data import (
    dataset_specs,
    figure_base,
    find_run_directory,
    modular_run_name,
    scenario_directory,
)

YEARS = (2025, 2030, 2040)
TECHNOLOGY_ORDER = {
    "CCGT": 0,
    "OCGT": 1,
    "OTHERS": 2,
    "STEAM": 3,
    "NUCLEAR": 4,
}
TECHNOLOGY_DISPLAY_ORDER = ("STEAM", "CCGT", "OCGT", "OTHERS", "NUCLEAR")
TECHNOLOGY_LABELS = {
    "STEAM": "Steam",
    "CCGT": "CCGT",
    "OCGT": "OCGT",
    "OTHERS": "Others",
    "NUCLEAR": "Nuclear",
}
TECHNOLOGY_MARKERS = {
    "STEAM": "o",
    "CCGT": "s",
    "OCGT": "^",
    "OTHERS": "D",
    "NUCLEAR": "*",
}
FUEL_LABELS = {
    "B02": "Lignite",
    "B03": "Coal-derived gas",
    "B04": "Gas",
    "B05": "Hard coal",
    "B06": "Oil",
    "B07": "Oil shale",
    "B08": "Peat",
    "B14": "Nuclear",
}
FUEL_COLOURS = {code: CATEGORY_COLORS["Hard Coal" if label == "Hard coal" else label] for code, label in FUEL_LABELS.items()}
COUNTRY_DISPLAY = {
    "A2": "DE+LU",
    "DE": "DE+LU",
    "LU": "DE+LU",
    "A4": "RS+XK",
    "RS": "RS+XK",
    "XK": "RS+XK",
}

FIGURE_SIZE = (12.6, 8.4)
FACET_TITLE_SIZE = 14
AXIS_LABEL_SIZE = 14
TICK_LABEL_SIZE = 12
LEGEND_FONT_SIZE = 12


DEFAULT_PROFILE = "w17_w16"
DATASET_BY_YEAR = {2025: "actual2025", 2030: "tyndp2024", 2040: "tyndp2024"}


def default_run_directory(
    year: int,
    required_files: Sequence[str] = (),
    *,
    family: str = "n128",
    profile: str = DEFAULT_PROFILE,
) -> Path:
    """Return a paper heuristic run containing model-effective input tables.

    Without a matching run the untagged run name is returned, so that the
    missing input is reported with its expected location. The future-year run
    exports contain the CEP-expanded assets actually used by that model.
    """
    spec = dataset_specs()[DATASET_BY_YEAR[year]]
    scenario_dir = scenario_directory(spec, profile, year, family)
    run_prefix = modular_run_name(spec, family=family, method="heur")
    run_dir = find_run_directory(scenario_dir, run_prefix, required_files=required_files,
                                 required_tag="eraa_lb3_sa1" if spec.mip_workflow == "paper-cost" else None)
    return run_dir if run_dir is not None else scenario_dir / run_prefix


def default_input_paths(
    years: Sequence[int] = YEARS,
    *,
    family: str = "n128",
    profile: str = DEFAULT_PROFILE,
) -> dict[int, Path]:
    filename = "opf_thermal_groups.csv"
    return {
        year: default_run_directory(year, (filename,), family=family, profile=profile) / filename
        for year in years
    }


def add_scope_arguments(parser: argparse.ArgumentParser) -> None:
    """Share the network, weather-year, and horizon selection of base figures."""
    parser.add_argument("--family", choices=("n128", "n256"), default="n128")
    parser.add_argument("--profile", choices=("jan_dec", "w17_w16"), default=DEFAULT_PROFILE)
    parser.add_argument("--years", type=int, nargs="+", choices=YEARS)
    parser.add_argument(
        "--output-dir", type=Path,
        help=f"Output directory (default: {PAPER_FIGURES_DIRECTORY}/base_figures/family/profile/years).",
    )
    parser.add_argument("--formats", nargs="+", choices=("pdf", "svg"), default=("pdf", "svg"))


def resolve_figure_scope(
    parser: argparse.ArgumentParser, args: argparse.Namespace, *, path_prefix: str,
) -> argparse.Namespace:
    explicit_years = [year for year in YEARS if getattr(args, f"{path_prefix}_{year}") is not None]
    # Explicit input paths define the horizon scope unless --years overrides it.
    args.years = tuple(sorted(set(args.years or explicit_years or YEARS)))
    unused = set(explicit_years) - set(args.years)
    if unused:
        parser.error(f"Explicit {path_prefix} paths are outside --years: {sorted(unused)}")
    if args.output_dir is None:
        year_token = "_".join(map(str, args.years))
        args.output_dir = figure_base() / "base_figures" / args.family / args.profile / year_token
    return args


def data_years(data: pd.DataFrame) -> tuple[int, ...]:
    years = tuple(sorted(int(year) for year in data["year"].dropna().unique()))
    if not years:
        raise ValueError("No maintenance data available for the selected years.")
    return years


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.titlesize": FACET_TITLE_SIZE,
            "axes.labelsize": AXIS_LABEL_SIZE,
            "axes.labelpad": 2.0,
            "axes.edgecolor": "#4A4A4A",
            "axes.linewidth": 0.9,
            "xtick.labelsize": TICK_LABEL_SIZE,
            "ytick.labelsize": TICK_LABEL_SIZE,
            "legend.fontsize": LEGEND_FONT_SIZE,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def fuel_sort_key(fuel_code: str) -> tuple[int, str]:
    normalized = str(fuel_code).strip().upper()
    match = re.search(r"\d+", normalized)
    return (int(match.group()) if match else 10**9, normalized)


def group_sort_key(group: tuple[str, str]) -> tuple[int, int, str]:
    fuel_code, technology = group
    technology_norm = str(technology).strip().upper()
    return (
        fuel_sort_key(fuel_code)[0],
        TECHNOLOGY_ORDER.get(technology_norm, len(TECHNOLOGY_ORDER)),
        technology_norm,
    )


def display_country(country: object) -> str:
    normalized = str(country).strip().upper()
    return COUNTRY_DISPLAY.get(normalized, normalized)


def load_maintenance_durations(paths: Mapping[int, Path]) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    required = {
        "country",
        "fuel_code",
        "tech_norm",
        "dur_rev_group",
        "n_units",
        "cap_total_mw",
    }
    for year in sorted(paths):
        path = Path(paths[year])
        if not path.exists():
            raise FileNotFoundError(f"Missing thermal-group input for {year}: {path}")
        frame = pd.read_csv(path, sep=";", low_memory=False)
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")

        capacity = pd.to_numeric(frame["cap_total_mw"], errors="raise")
        if not np.isfinite(capacity).all() or (capacity < 0).any():
            raise ValueError(f"Invalid or negative thermal-group capacity in {path}")
        # Unbuilt CEP candidates may have n_units=1; capacity decides inclusion.
        frame = frame[capacity > 0].copy()

        frame = frame[sorted(required - {"cap_total_mw"})].copy()
        frame["country"] = frame["country"].map(display_country)
        frame["fuel_code"] = frame["fuel_code"].astype(str).str.strip().str.upper()
        frame["technology"] = frame.pop("tech_norm").astype(str).str.strip().str.upper()
        frame["duration_weeks"] = pd.to_numeric(
            frame.pop("dur_rev_group"), errors="coerce"
        )
        frame["n_units"] = pd.to_numeric(frame["n_units"], errors="coerce")
        frame = frame.dropna(subset=["duration_weeks", "n_units"])
        frame = frame[frame["duration_weeks"] > 0].copy()
        if (frame["n_units"] < 0).any():
            raise ValueError(f"Negative thermal-unit count in {path}")

        rounded_duration = frame["duration_weeks"].round()
        rounded_units = frame["n_units"].round()
        if not np.allclose(frame["duration_weeks"], rounded_duration):
            raise ValueError(f"Non-integer standard maintenance duration in {path}")
        if not np.allclose(frame["n_units"], rounded_units):
            raise ValueError(f"Non-integer thermal-unit count in {path}")
        frame["duration_weeks"] = rounded_duration.astype(int)
        frame["n_units"] = rounded_units.astype(int)
        frame = frame[frame["n_units"] > 0].copy()

        # CEP additions can have different maintenance durations than existing
        # assets of the same country/fuel/technology. Preserve those classes so
        # that duration * unit count and the plotted duration range stay exact.
        keys = ["country", "fuel_code", "technology", "duration_weeks"]
        frame = frame.groupby(keys, as_index=False)["n_units"].sum()
        frame["year"] = year
        frame["source_file"] = str(path)
        rows.append(frame)

    return pd.concat(rows, ignore_index=True)


def aggregate_maintenance_effort(
    data: pd.DataFrame,
    *,
    years: Sequence[int] = YEARS,
) -> pd.DataFrame:
    """Aggregate standard duration times unit count over technologies."""
    work = data[data["year"].isin([int(year) for year in years])].copy()
    work["maintenance_effort_unit_weeks"] = (
        pd.to_numeric(work["duration_weeks"], errors="raise")
        * pd.to_numeric(work["n_units"], errors="raise")
    )
    output = (
        work.groupby(["year", "country", "fuel_code"], as_index=False)[
            "maintenance_effort_unit_weeks"
        ]
        .sum()
        .sort_values(["year", "country", "fuel_code"])
        .reset_index(drop=True)
    )
    output["fuel_label"] = output["fuel_code"].map(
        lambda fuel_code: FUEL_LABELS.get(str(fuel_code), str(fuel_code))
    )
    return output


def aggregate_mean_maintenance_durations(
    data: pd.DataFrame,
    *,
    years: Sequence[int] = YEARS,
) -> pd.DataFrame:
    """Average countries equally after weighting their duration classes by units.

    For a country/fuel/technology with one duration this is the original
    unweighted country mean. Multiple model-effective duration classes (e.g.
    existing assets and CEP additions) contribute in proportion to unit count.
    The reported extrema retain the actual duration classes, not their means.
    """
    work = data[data["year"].isin([int(year) for year in years])].copy()
    work["unit_weeks"] = work["duration_weeks"] * work["n_units"]
    group_keys = ["year", "fuel_code", "technology"]
    countries = work.groupby([*group_keys, "country"], as_index=False).agg(
        unit_weeks=("unit_weeks", "sum"), n_units=("n_units", "sum"),
    )
    countries = countries[countries["n_units"] > 0].copy()
    countries["duration_weeks"] = countries["unit_weeks"] / countries["n_units"]
    output = (
        countries.groupby(group_keys, as_index=False)[
            "duration_weeks"
        ]
        .mean()
        .rename(columns={"duration_weeks": "mean_duration_weeks"})
    )
    output = output.merge(
        work.groupby(group_keys, as_index=False).agg(
            min_duration_weeks=("duration_weeks", "min"),
            max_duration_weeks=("duration_weeks", "max"),
        ),
        on=group_keys,
        validate="one_to_one",
    )
    output["rounded_mean_duration_weeks"] = (
        output["mean_duration_weeks"].round().astype(int)
    )
    output["group_order"] = [
        group_sort_key(group)
        for group in zip(output["fuel_code"], output["technology"])
    ]
    output = output.sort_values(["year", "group_order"]).reset_index(drop=True)
    output["group_label"] = [
        FUEL_LABELS.get(fuel_code, fuel_code)
        if technology == "NUCLEAR"
        else f"{FUEL_LABELS.get(fuel_code, fuel_code)}, {technology}"
        for fuel_code, technology in zip(
            output["fuel_code"], output["technology"]
        )
    ]
    return output.drop(columns="group_order")


def plot_maintenance_effort_by_country(
    data: pd.DataFrame,
    *,
    output_stem: Path,
    formats: Sequence[str],
) -> None:
    effort = aggregate_maintenance_effort(data)
    years = data_years(effort)
    countries = sorted(effort["country"].unique())
    fuel_codes = sorted(effort["fuel_code"].unique(), key=fuel_sort_key)
    missing_fuels = sorted(set(fuel_codes) - set(FUEL_COLOURS))
    if missing_fuels:
        raise ValueError(f"Missing R fuel colours for: {missing_fuels}")

    totals = effort.groupby(["year", "country"])[
        "maintenance_effort_unit_weeks"
    ].sum()
    raw_max = max(float(totals.max()), 1.0)
    root_limit = max(5, int(math.ceil(math.sqrt(raw_max) / 5.0) * 5))
    y_max = float(root_limit**2)
    y_ticks = np.square(np.arange(0, root_limit + 1, 5, dtype=float))
    x_positions = np.arange(len(countries))

    figure, axes = plt.subplots(
        len(years),
        1,
        figsize=(FIGURE_SIZE[0], 4.2 * len(years)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes_flat = axes[:, 0]
    for axis, year in zip(axes_flat, years):
        panel = effort[effort["year"].eq(year)].set_index(
            ["country", "fuel_code"]
        )
        bottom = np.zeros(len(countries), dtype=float)
        for fuel_code in fuel_codes:
            heights = np.asarray(
                [
                    float(
                        panel.loc[
                            (country, fuel_code),
                            "maintenance_effort_unit_weeks",
                        ]
                    )
                    if (country, fuel_code) in panel.index
                    else 0.0
                    for country in countries
                ]
            )
            axis.bar(
                x_positions,
                heights,
                bottom=bottom,
                width=0.82,
                color=FUEL_COLOURS[fuel_code],
                edgecolor="white",
                linewidth=0.55,
            )
            bottom += heights

        axis.set_title(
            str(year),
            loc="center",
            fontweight="bold",
            fontsize=FACET_TITLE_SIZE,
            pad=8,
        )
        axis.set_yscale("function", functions=(np.sqrt, np.square))
        axis.set_ylim(0, y_max)
        axis.set_yticks(y_ticks)
        axis.set_yticklabels([f"{int(value):d}" for value in y_ticks])
        axis.grid(axis="y", color="#D8D8D8", linewidth=0.7, alpha=0.85)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="y", labelsize=TICK_LABEL_SIZE, width=0.9)
        axis.tick_params(axis="x", length=0, labelsize=TICK_LABEL_SIZE)

    axes_flat[-1].set_xticks(
        x_positions,
        countries,
        rotation=45,
        ha="right",
        va="top",
        rotation_mode="anchor",
    )
    handles = [
        Patch(
            facecolor=FUEL_COLOURS[fuel_code],
            edgecolor="none",
            label=FUEL_LABELS.get(fuel_code, fuel_code),
        )
        for fuel_code in fuel_codes
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=len(handles),
        borderaxespad=0,
        columnspacing=1.35,
        handlelength=1.6,
        handleheight=1.1,
        handletextpad=0.65,
        prop={"size": LEGEND_FONT_SIZE},
    )
    figure.supylabel("[unit-weeks]", x=0.012, fontsize=AXIS_LABEL_SIZE)
    figure.subplots_adjust(
        left=0.075,
        right=0.985,
        top=0.89,
        bottom=0.08,
        hspace=0.2,
    )
    position_shared_axis_titles(figure)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        figure.savefig(output_stem.with_suffix(f".{extension}"), bbox_inches="tight")
    plt.close(figure)


def plot_country_maintenance_duration_ranges(
    data: pd.DataFrame,
    *,
    output_stem: Path,
    formats: Sequence[str],
) -> None:
    points = data.copy()
    years = data_years(points)
    countries = sorted(points["country"].dropna().astype(str).unique())
    fuel_codes = sorted(points["fuel_code"].unique(), key=fuel_sort_key)
    technologies = [
        technology
        for technology in TECHNOLOGY_DISPLAY_ORDER
        if technology in set(points["technology"])
    ]
    missing_fuels = sorted(set(fuel_codes) - set(FUEL_COLOURS))
    missing_technologies = sorted(
        set(points["technology"]) - set(TECHNOLOGY_MARKERS)
    )
    if missing_fuels:
        raise ValueError(f"Missing fuel colours for: {missing_fuels}")
    if missing_technologies:
        raise ValueError(
            f"Missing technology markers for: {missing_technologies}"
        )

    max_duration = max(int(points["duration_weeks"].max()), 1)
    x_positions = np.arange(len(countries), dtype=float)

    figure, axes = plt.subplots(
        len(years),
        1,
        figsize=(FIGURE_SIZE[0], 4.2 * len(years)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes_flat = axes[:, 0]
    for axis, year in zip(axes_flat, years):
        panel = points[points["year"].eq(year)].copy()
        for position, country in zip(x_positions, countries):
            country_points = panel[panel["country"].eq(country)].copy()
            if country_points.empty:
                continue
            durations = country_points["duration_weeks"].to_numpy(dtype=float)
            axis.vlines(
                position,
                float(durations.min()),
                float(durations.max()),
                color="#111111",
                linewidth=1.5,
                zorder=2,
            )

            country_points["group_order"] = [
                group_sort_key(group)
                for group in zip(
                    country_points["fuel_code"],
                    country_points["technology"],
                )
            ]
            country_points = country_points.sort_values("group_order")
            offsets = (
                np.linspace(-0.18, 0.18, len(country_points))
                if len(country_points) > 1
                else np.array([0.0])
            )
            for offset, point in zip(offsets, country_points.itertuples()):
                axis.scatter(
                    position + float(offset),
                    float(point.duration_weeks),
                    s=128 if point.technology == "NUCLEAR" else 88,
                    marker=TECHNOLOGY_MARKERS[point.technology],
                    facecolor=FUEL_COLOURS[point.fuel_code],
                    edgecolor="#111111",
                    linewidth=0.9,
                    zorder=4,
                )

        axis.set_title(
            str(year),
            loc="center",
            fontweight="bold",
            fontsize=FACET_TITLE_SIZE,
            pad=8,
        )
        axis.set_xlim(-0.65, len(countries) - 0.35)
        axis.set_ylim(0.5, max_duration + 0.5)
        axis.set_yticks(np.arange(1, max_duration + 1))
        axis.grid(axis="y", color="#D8D8D8", linewidth=0.7, alpha=0.85)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="y", labelsize=TICK_LABEL_SIZE, width=0.9)
        axis.tick_params(
            axis="x",
            length=0,
            labelsize=TICK_LABEL_SIZE,
            labelbottom=axis is axes_flat[-1],
        )

    axes_flat[-1].set_xticks(
        x_positions,
        countries,
        rotation=45,
        ha="right",
        va="top",
        rotation_mode="anchor",
    )
    fuel_handles = [
        Patch(
            facecolor=FUEL_COLOURS[fuel_code],
            edgecolor="none",
            label=FUEL_LABELS.get(fuel_code, fuel_code),
        )
        for fuel_code in fuel_codes
    ]
    technology_handles = [
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker=TECHNOLOGY_MARKERS[technology],
            markerfacecolor="white",
            markeredgecolor="#111111",
            markeredgewidth=0.9,
            markersize=12.5 if technology == "NUCLEAR" else 10.5,
            label=TECHNOLOGY_LABELS[technology],
        )
        for technology in technologies
    ]
    figure.legend(
        handles=fuel_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=len(fuel_handles),
        borderaxespad=0,
        columnspacing=1.35,
        handlelength=1.6,
        handleheight=1.1,
        handletextpad=0.65,
        prop={"size": LEGEND_FONT_SIZE},
    )
    figure.legend(
        handles=technology_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        ncol=len(technology_handles),
        borderaxespad=0,
        columnspacing=1.8,
        handletextpad=0.65,
        prop={"size": LEGEND_FONT_SIZE},
    )
    figure.supylabel("[weeks]", x=0.012, fontsize=AXIS_LABEL_SIZE)
    figure.subplots_adjust(
        left=0.075,
        right=0.985,
        top=0.80,
        bottom=0.08,
        hspace=0.22,
    )
    position_shared_axis_titles(figure)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        figure.savefig(output_stem.with_suffix(f".{extension}"), bbox_inches="tight")
    plt.close(figure)


def write_supporting_table(data: pd.DataFrame, output_dir: Path) -> None:
    data.to_csv(output_dir / "thermal_maintenance_duration_groups.csv", index=False, encoding="utf-8")
    aggregate_maintenance_effort(data).to_csv(
        output_dir / "thermal_maintenance_effort_by_country_fuel.csv",
        index=False,
        encoding="utf-8",
    )
    (output_dir / "thermal_maintenance_definitions.txt").write_text(
        "Thermal maintenance durations and annual effort\n"
        "Source: model-effective opf_thermal_groups.csv from each selected paper run; "
        "future horizons include the assets resulting from CEP expansion.\n"
        "Annual effort [unit-weeks]: sum of standard duration_weeks * n_units.\n"
        "Zero-capacity CEP candidates and zero-unit groups are excluded. When the "
        "source cap_total_mw is required and must be finite and nonnegative.\n"
        "Distinct country/fuel/technology/duration classes are retained; existing "
        "and expanded assets may have different durations.\n"
        "Duration-range figure: each point is an actual duration class; the vertical "
        "range spans the minimum and maximum actual class in that country.\n"
        "Mean-duration table: first calculate the unit-count-weighted mean duration "
        "within each country/fuel/technology, then average those country means with "
        "equal country weights. Countries with no units are excluded from the mean.\n"
        "Table minimum/maximum: extrema of actual duration classes across countries, "
        "not extrema of country means.\n"
        "Country labels: A2/DE/LU = DE+LU; A4/RS/XK = RS+XK.\n",
        encoding="utf-8",
    )
    aggregate_mean_maintenance_durations(data).to_csv(
        output_dir / "thermal_maintenance_duration_mean_across_countries.csv",
        index=False,
        encoding="utf-8",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_scope_arguments(parser)
    for year in YEARS:
        parser.add_argument(
            f"--input-{year}",
            type=Path,
            help=f"Model-effective opf_thermal_groups.csv for {year}.",
        )
    args = resolve_figure_scope(parser, parser.parse_args(argv), path_prefix="input")
    for year in args.years:
        if getattr(args, f"input_{year}") is None:
            path = default_input_paths((year,), family=args.family, profile=args.profile)[year]
            setattr(args, f"input_{year}", path)
    return args


def main() -> int:
    args = parse_args()
    configure_matplotlib()
    paths = {year: getattr(args, f"input_{year}") for year in args.years}
    data = load_maintenance_durations(paths)
    year_token = "_".join(map(str, args.years))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_supporting_table(data, args.output_dir)
    plot_maintenance_effort_by_country(
        data,
        output_stem=(
            args.output_dir
            / f"thermal_maintenance_effort_by_country_fuels_{year_token}"
        ),
        formats=args.formats,
    )
    plot_country_maintenance_duration_ranges(
        data,
        output_stem=(
            args.output_dir
            # The manuscript filename is historical; each point is a country/fuel/technology duration.
            / f"thermal_maintenance_duration_mean_across_countries_{year_token}"
        ),
        formats=args.formats,
    )
    print(f"Wrote thermal-maintenance figures to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
