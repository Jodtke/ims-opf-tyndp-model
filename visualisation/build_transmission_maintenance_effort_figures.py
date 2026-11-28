#!/usr/bin/env python3
"""Plot annual AC/DC transmission-maintenance effort by country."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visualisation.build_thermal_maintenance_duration_figures import (
    AXIS_LABEL_SIZE,
    FACET_TITLE_SIZE,
    FIGURE_SIZE,
    LEGEND_FONT_SIZE,
    TICK_LABEL_SIZE,
    YEARS,
    DEFAULT_PROFILE,
    add_scope_arguments,
    configure_matplotlib,
    data_years,
    default_run_directory,
    display_country,
    resolve_figure_scope,
)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from visualisation.publication_style import TRANSMISSION_COLOURS, position_shared_axis_titles

SCHEDULE_FILES = {
    "AC": "maint_ac_corridors_heuristic.csv",
    "DC": "maint_dc_links_heuristic.csv",
}


def default_run_paths(
    years: Sequence[int] = YEARS,
    *,
    family: str = "n128",
    profile: str = DEFAULT_PROFILE,
) -> dict[int, Path]:
    return {
        year: default_run_directory(year, tuple(SCHEDULE_FILES.values()), family=family, profile=profile)
        for year in years
    }


def load_transmission_maintenance(paths: Mapping[int, Path]) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    required = {"country_from", "country_to", "active_n"}
    for year in sorted(paths):
        run_dir = Path(paths[year])
        for line_type, filename in SCHEDULE_FILES.items():
            path = run_dir / filename
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing {line_type} maintenance schedule for {year}: {path}"
                )
            frame = pd.read_csv(path, sep=";", low_memory=False)
            missing = required - set(frame.columns)
            if missing:
                raise ValueError(f"{path} is missing columns: {sorted(missing)}")
            frame = frame[list(required)].copy()
            frame["country_from"] = (
                frame["country_from"].astype(str).str.strip().str.upper()
            )
            frame["country_to"] = (
                frame["country_to"].astype(str).str.strip().str.upper()
            )
            frame["active_n"] = pd.to_numeric(frame["active_n"], errors="coerce")
            frame = frame.dropna(subset=["active_n"])
            if (frame["active_n"] < 0).any():
                raise ValueError(f"Negative active maintenance units in {path}")
            frame = frame[frame["active_n"] > 0].copy()
            frame["line_type"] = line_type
            frame["year"] = int(year)
            frame["source_file"] = str(path)
            rows.append(frame)
    if not rows:
        return pd.DataFrame(
            columns=[
                "country_from",
                "country_to",
                "active_n",
                "line_type",
                "year",
                "source_file",
            ]
        )
    return pd.concat(rows, ignore_index=True)


def aggregate_transmission_maintenance_effort(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Allocate scheduled unit-weeks to the countries of each transmission asset."""
    allocations: list[dict[str, object]] = []
    for row in data.itertuples(index=False):
        countries = sorted(
            {
                display_country(row.country_from),
                display_country(row.country_to),
            },
            key=str.casefold,
        )
        if not all(countries):
            raise ValueError("Transmission endpoint country must not be empty")
        allocated_effort = float(row.active_n) / len(countries)
        for country in countries:
            allocations.append(
                {
                    "year": int(row.year),
                    "country": country,
                    "line_type": str(row.line_type),
                    "maintenance_effort_unit_weeks": allocated_effort,
                }
            )
    if not allocations:
        return pd.DataFrame(
            columns=[
                "year",
                "country",
                "line_type",
                "maintenance_effort_unit_weeks",
            ]
        )
    return (
        pd.DataFrame(allocations)
        .groupby(["year", "country", "line_type"], as_index=False)[
            "maintenance_effort_unit_weeks"
        ]
        .sum()
        .sort_values(["year", "country", "line_type"])
        .reset_index(drop=True)
    )


def plot_transmission_maintenance_effort(
    data: pd.DataFrame,
    *,
    output_stem: Path,
    formats: Sequence[str],
) -> None:
    effort = aggregate_transmission_maintenance_effort(data)
    years = data_years(effort)
    countries = sorted(
        effort["country"].dropna().astype(str).unique(),
        key=str.casefold,
    )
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
            ["country", "line_type"]
        )
        bottom = np.zeros(len(countries), dtype=float)
        for line_type in ("AC", "DC"):
            heights = np.asarray(
                [
                    float(
                        panel.loc[
                            (country, line_type),
                            "maintenance_effort_unit_weeks",
                        ]
                    )
                    if (country, line_type) in panel.index
                    else 0.0
                    for country in countries
                ]
            )
            axis.bar(
                x_positions,
                heights,
                bottom=bottom,
                width=0.82,
                color=TRANSMISSION_COLOURS[line_type],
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
            facecolor=TRANSMISSION_COLOURS[line_type],
            edgecolor="none",
            label=line_type,
        )
        for line_type in ("AC", "DC")
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=len(handles),
        borderaxespad=0,
        columnspacing=1.7,
        handlelength=1.6,
        handleheight=1.1,
        handletextpad=0.65,
        prop={"size": LEGEND_FONT_SIZE},
    )
    figure.supylabel("[circuit/pole-weeks]", x=0.012, fontsize=AXIS_LABEL_SIZE)
    figure.subplots_adjust(
        left=0.075,
        right=0.985,
        top=0.89,
        bottom=0.08,
        hspace=0.2,
    )
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    position_shared_axis_titles(figure)
    for extension in formats:
        figure.savefig(output_stem.with_suffix(f".{extension}"), bbox_inches="tight")
    plt.close(figure)


def write_supporting_files(data: pd.DataFrame, output_dir: Path) -> None:
    aggregate_transmission_maintenance_effort(data).to_csv(
        output_dir / "transmission_maintenance_effort_by_country_type.csv",
        index=False,
        encoding="utf-8",
    )
    definitions = (
        "Transmission maintenance effort\n"
        "Unit: maintained physical AC-line or DC-pole weeks.\n"
        "Calculation: sum of active_n over all scheduled maintenance weeks.\n"
        "Each schedule row records one week of active maintenance; event duration "
        "is already represented by successive weekly rows. starts_n counts event "
        "starts and is not used in this effort total.\n"
        "Only scheduled maintenance is counted; maintenance-exempt AC elements "
        "are excluded, while repeated annual events contribute repeatedly.\n"
        "Country allocation: internal elements are assigned fully to their country; "
        "cross-border elements are split equally between distinct endpoint-country "
        "aggregates. Country totals therefore conserve the system-wide effort.\n"
        "Country labels: A2/DE/LU = DE+LU; A4/RS/XK = RS+XK.\n"
        f"AC uses orange ({TRANSMISSION_COLOURS['AC']}) and DC uses blue "
        f"({TRANSMISSION_COLOURS['DC']}), as in the capacity expansion maps.\n"
    )
    (output_dir / "transmission_maintenance_effort_definitions.txt").write_text(
        definitions,
        encoding="utf-8",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_scope_arguments(parser)
    for year in YEARS:
        parser.add_argument(
            f"--run-{year}",
            type=Path,
            help=f"Heuristic run directory containing AC/DC schedules for {year}.",
        )
    args = resolve_figure_scope(parser, parser.parse_args(argv), path_prefix="run")
    for year in args.years:
        if getattr(args, f"run_{year}") is None:
            path = default_run_paths((year,), family=args.family, profile=args.profile)[year]
            setattr(args, f"run_{year}", path)
    return args


def main() -> int:
    args = parse_args()
    configure_matplotlib()
    paths = {year: getattr(args, f"run_{year}") for year in args.years}
    data = load_transmission_maintenance(paths)
    year_token = "_".join(map(str, args.years))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_supporting_files(data, args.output_dir)
    plot_transmission_maintenance_effort(
        data,
        output_stem=(
            args.output_dir
            / f"transmission_maintenance_effort_by_country_{year_token}"
        ),
        formats=args.formats,
    )
    print(f"Wrote transmission-maintenance figure to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
