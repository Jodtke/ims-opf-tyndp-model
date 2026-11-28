"""Render publication figures from prepared numerical tables.

Metric definitions live in publication_metrics; shared colors and normalization
conventions live in publication_style. Rendering must not modify model results."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import (
    MaxNLocator,
    MultipleLocator,
    PercentFormatter,
)

from .publication_metrics import (
    add_month_segments,
    aggregate_country_ens_monthly,
    ordered_thermal_units,
    ordered_transmission_maintenance_elements,
    profile_month_lookup,
    thermal_unit_maintenance_matrix,
    transmission_maintenance_share_matrix,
)
from .publication_style import (
    COUNTRY_MODEL_GRID,
    ENS_HEATMAP_CMAP,
    ENS_SCATTER_CMAP,
    GUARD_FACET_LABELS,
    GUARD_LABELS,
    HEURISTIC_COLOURS_BY_MODEL,
    MAINTENANCE_HEATMAP_CMAP,
    MODEL_COLOURS,
    MODEL_LINESTYLES,
    MODEL_MARKERS,
    MODEL_ORDER,
    MONTH_LABELS,
    MW_PER_GW,
    PROFILE_LABELS,
    PROFILE_ORDER,
    STRESS_MARKERS,
    STRESS_MODEL_ORDER,
    THERMAL_AVAILABILITY_HEATMAP_CMAP,
    TMS_CLASS_COLOURS,
    TMS_CLASS_ORDER,
    WEEKS,
    annual_ens_decade_upper,
    annotate_year_facet,
    position_shared_axis_titles,
    style_annual_ens_y_axis,
)


def model_sort(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["model_label"] = pd.Categorical(
        result["model_label"], categories=MODEL_ORDER, ordered=True
    )
    return result.sort_values(["target_year", "model_label"])


def ordered_profiles(data: pd.DataFrame) -> list[str]:
    available = set(data["profile"].dropna().astype(str))
    return [profile for profile in PROFILE_ORDER if profile in available]


def profile_facet_label(
    profile: str, profiles: Sequence[str], *context: object,
) -> str:
    """Name the weather-year definition only when a figure compares definitions."""
    parts = [str(part) for part in context]
    if len(profiles) > 1:
        parts.append(PROFILE_LABELS[profile])
    return " | ".join(parts)


def profile_year_axes(
    profiles: Sequence[str],
    years: Sequence[int],
    *,
    width_per_panel: float = 3.55,
    height_per_row: float = 2.7,
    sharex: bool = True,
    sharey: bool | str = True,
) -> tuple[plt.Figure, np.ndarray]:
    figure, axes = plt.subplots(
        len(profiles),
        len(years),
        figsize=(
            max(width_per_panel * len(years), 4.4),
            max(height_per_row * len(profiles), 3.2),
        ),
        sharex=sharex,
        sharey=sharey,
        squeeze=False,
    )
    for column, year in enumerate(years):
        axes[0, column].set_title(str(year), fontweight="semibold")
    for row, profile in enumerate(profiles):
        axes[row, -1].annotate(
            profile_facet_label(profile, profiles),
            xy=(1.0, 0.5),
            xycoords="axes fraction",
            xytext=(11, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            rotation=270,
            fontweight="semibold",
        )
    return figure, axes


def profile_guard_year_axes(
    data: pd.DataFrame,
    *,
    width_per_panel: float = 3.55,
    height_per_row: float = 2.7,
    sharex: bool = True,
    sharey: bool | str = True,
) -> tuple[plt.Figure, np.ndarray, list[tuple[str, str]], list[int]]:
    profiles = ordered_profiles(data)
    years = sorted(
        pd.to_numeric(data["target_year"], errors="raise").astype(int).unique()
    )
    guards = [guard for guard in GUARD_LABELS if guard in set(data["guard"])]
    row_facets = [(profile, guard) for profile in profiles for guard in guards]
    figure, axes = plt.subplots(
        len(row_facets),
        len(years),
        figsize=(
            max(width_per_panel * len(years), 4.4),
            max(height_per_row * len(row_facets), 3.2),
        ),
        sharex=sharex,
        sharey=sharey,
        squeeze=False,
    )
    for column, year in enumerate(years):
        axes[0, column].set_title(str(year), fontweight="semibold")
    for row, (facet_profile, facet_guard) in enumerate(row_facets):
        axes[row, -1].annotate(
            profile_facet_label(facet_profile, profiles, GUARD_FACET_LABELS[facet_guard]),
            xy=(1.0, 0.5),
            xycoords="axes fraction",
            xytext=(11, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            rotation=270,
            fontweight="semibold",
        )
    return figure, axes, row_facets, years


def hide_inner_y_axes(axes: np.ndarray) -> None:
    for column in range(1, axes.shape[1]):
        for axis in axes[:, column]:
            axis.tick_params(axis="y", left=False, labelleft=False)
            axis.spines["left"].set_visible(False)


def save_figure(
    figure: plt.Figure,
    stem: Path,
    *,
    formats: Sequence[str],
    dpi: int,
) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    position_shared_axis_titles(figure)
    for extension in formats:
        path = stem.with_suffix(f".{extension}")
        kwargs: dict[str, object] = {"bbox_inches": "tight"}
        if extension.lower() == "png":
            kwargs["dpi"] = dpi
        figure.savefig(path, **kwargs)
    plt.close(figure)


def remove_figure_variants(stem: Path) -> None:
    for extension in ("pdf", "svg", "png"):
        stem.with_suffix(f".{extension}").unlink(missing_ok=True)


def common_legend(
    figure: plt.Figure,
    axes: Sequence[plt.Axes],
    *,
    ncol: int | None = None,
    y: float = 1.02,
) -> float:
    """Draw the shared legend and return the available top edge for tight_layout."""
    handles: list[object] = []
    labels: list[str] = []
    for axis in axes:
        axis_handles, axis_labels = axis.get_legend_handles_labels()
        for handle, label in zip(axis_handles, axis_labels):
            if label and label not in labels:
                handles.append(handle)
                labels.append(label)
    ordered = [label for label in MODEL_ORDER if label in labels]
    if ordered:
        mapping = dict(zip(labels, handles))
        handles = [mapping[label] for label in ordered]
        labels = ordered
    if handles:
        legend = figure.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, y),
            ncol=len(handles) if ncol is None else min(ncol, len(handles)),
            columnspacing=1.25,
            handlelength=2.6,
        )
        figure.canvas.draw()
        bounds = legend.get_window_extent(figure.canvas.get_renderer())
        # A single-year panel must still fit the same horizontal model legend.
        required_width = bounds.width / figure.dpi + 0.3
        if required_width > figure.get_figwidth():
            figure.set_figwidth(required_width)
            figure.canvas.draw()
            bounds = legend.get_window_extent(figure.canvas.get_renderer())
        bottom = bounds.transformed(figure.transFigure.inverted()).y0
        return bottom - 0.02
    return 1.0


def style_month_axis(axis: plt.Axes) -> None:
    months = (
        profile_month_lookup("jan_dec")
        .groupby("month_segment", as_index=False)
        .agg(
            position=("calendar_week", "mean"),
            month_label=("month_label", "first"),
        )
    )
    axis.set_xlim(1, 52)
    axis.set_xticks(
        months["position"].to_numpy(),
        months["month_label"].astype(str).tolist(),
        rotation=45,
        ha="right",
    )
    axis.set_xlabel("")
    axis.spines[["top", "right"]].set_visible(False)


def weekly_outage_stack_figure(
    panels: Sequence[tuple[str, pd.DataFrame]], *, ncols: int,
    colours: Mapping[str, str], labels: Mapping[str, str] | None = None, note: str = "",
) -> plt.Figure:
    """Draw MW tables indexed by ISO week as stacked GW on common calendar axes."""
    nrows = math.ceil(len(panels) / ncols)
    figure, axes = plt.subplots(
        nrows, ncols, figsize=(4.0 * ncols, 2.25 * nrows + 0.8),
        sharex=True, sharey=True, squeeze=False,
    )
    global_max = 0.0
    for index, (title, weekly) in enumerate(panels):
        axis = axes.flat[index]
        axis.set_title(title, fontweight="semibold")
        bottom = np.zeros(len(WEEKS))
        for kind, series in weekly.reindex(WEEKS).items():
            values = series.to_numpy(dtype=float) / MW_PER_GW
            axis.bar(WEEKS, values, bottom=bottom, width=0.9, color=colours[kind],
                     linewidth=0, label=labels[kind] if labels else kind)
            bottom += values
        global_max = max(global_max, float(np.nanmax(bottom, initial=0.0)))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        style_month_axis(axis)
        axis.set_xlim(WEEKS[0] - 0.5, WEEKS[-1] + 0.5)
        axis.tick_params(axis="x", labelbottom=index + ncols >= len(panels))
    for unused_axis in axes.flat[len(panels):]:
        figure.delaxes(unused_axis)
    axes[0, 0].set_ylim(0.0, max(global_max * 1.06, 1.0))
    figure.supylabel("[GW]", x=0.008)
    legend_bottom = common_legend(figure, [axes[0, 0]], ncol=2 * ncols, y=0.995)
    if note:
        figure.text(0.5, 0.018, note, ha="center", va="bottom", fontsize=8, color="#505050")
    figure.tight_layout(rect=(0.025, 0.105 if note else 0.01, 0.995, legend_bottom),
                        h_pad=1.0, w_pad=0.8)
    return figure


def style_share_axis(axis: plt.Axes, lower: float, *, nbins: int = 6) -> None:
    """Place ticks at whole percentages, including on narrow availability ranges."""
    ticks = MaxNLocator(nbins=nbins, integer=True, min_n_ticks=2).tick_values(100 * lower, 100)
    axis.set_yticks(ticks[(ticks >= 100 * lower) & (ticks <= 100)] / 100)
    axis.set_ylim(lower, 1.005)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))


def plot_combined_weekly_metric(
    data: pd.DataFrame,
    *,
    value_column: str,
    guard: str | None = None,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
    model_labels: Sequence[str] = MODEL_ORDER,
    colours: Mapping[str, str] = MODEL_COLOURS,
    linestyles: Mapping[str, object] = MODEL_LINESTYLES,
    metric_kind: str,
    show_markers: bool = False,
    percent_tick_step: float = 0.1,
    percent_padding: float = 0.025,
    percent_upper: float | None = None,
    share_y_by_profile: bool = False,
) -> None:
    subset = model_sort(data)
    if guard is not None:
        subset = subset[subset["guard"].eq(guard)].copy()
    subset = add_month_segments(subset)
    if subset.empty:
        return
    sharey: bool | str = "row" if share_y_by_profile else True
    if guard is None:
        figure, axes, row_facets, years = profile_guard_year_axes(
            subset,
            height_per_row=2.55 if metric_kind == "percent" else 2.8,
            sharex=True,
            sharey=sharey,
        )
    else:
        profiles = ordered_profiles(subset)
        years = sorted(
            pd.to_numeric(subset["target_year"], errors="raise")
            .astype(int)
            .unique()
        )
        figure, axes = profile_year_axes(
            profiles,
            years,
            height_per_row=2.55 if metric_kind == "percent" else 2.8,
            sharex=True,
            sharey=sharey,
        )
        row_facets = [(profile, guard) for profile in profiles]
    finite = pd.to_numeric(subset[value_column], errors="coerce").dropna()
    if finite.empty:
        plt.close(figure)
        return
    def metric_limits(values: pd.Series) -> tuple[float, float]:
        if metric_kind == "percent":
            lower = max(0.0, float(values.min()) - percent_padding)
            upper = (
                percent_upper
                if percent_upper is not None
                else min(
                    1.02,
                    max(float(values.max()) + 0.012, lower + 0.08),
                )
            )
            return lower, upper
        if metric_kind == "ens":
            return 0.0, max(float(values.max()) * 1.05, 1.0e-6)
        plt.close(figure)
        raise ValueError(
            f"Unsupported combined weekly metric kind: {metric_kind!r}"
        )

    lower, upper = metric_limits(finite)

    for row, (facet_profile, facet_guard) in enumerate(row_facets):
        row_lower, row_upper = lower, upper
        if share_y_by_profile:
            row_values = pd.to_numeric(
                subset.loc[
                    subset["profile"].eq(facet_profile)
                    & subset["guard"].eq(facet_guard),
                    value_column,
                ],
                errors="coerce",
            ).dropna()
            if not row_values.empty:
                row_lower, row_upper = metric_limits(row_values)
        for column, year in enumerate(years):
            axis = axes[row, column]
            panel = subset[
                subset["profile"].eq(facet_profile)
                & subset["guard"].eq(facet_guard)
                & subset["target_year"].eq(year)
            ]
            for label in model_labels:
                line = panel[panel["model_label"].eq(label)].sort_values(
                    "calendar_week"
                )
                if line.empty:
                    continue
                heuristic = (
                    "method" in line.columns
                    and str(line["method"].iloc[0]) == "heur"
                )
                plot_kwargs: dict[str, object] = {
                    "color": colours[label],
                    "linestyle": linestyles.get(label, "-"),
                    "linewidth": 1.25 if heuristic else 1.5,
                    "label": label,
                }
                if show_markers:
                    plot_kwargs.update(
                        {
                            "marker": MODEL_MARKERS[label],
                            "markersize": 2.4,
                            "markevery": (0, 6) if heuristic else (3, 6),
                        }
                    )
                axis.plot(
                    line["calendar_week"],
                    line[value_column],
                    **plot_kwargs,
                )
            axis.set_ylim(row_lower, row_upper)
            if metric_kind == "percent":
                axis.yaxis.set_major_locator(MultipleLocator(percent_tick_step))
                axis.yaxis.set_major_formatter(
                    PercentFormatter(xmax=1.0, decimals=0)
                )
            else:
                axis.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
            style_month_axis(axis)
    hide_inner_y_axes(axes)
    if metric_kind == "ens":
        figure.supylabel("[GWh]", x=0.012)
    layout_top = common_legend(
        figure,
        axes.ravel(),
        ncol=len(model_labels),
        y=0.99,
    )
    figure.tight_layout(rect=(0.025, 0.01, 0.965, min(0.90, layout_top)), h_pad=1.05)
    save_figure(figure, output_stem, formats=formats, dpi=dpi)


def plot_weekly_capacity(
    data: pd.DataFrame,
    *,
    value_column: str,
    guard: str | None,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> None:
    subset = data.copy() if guard is None else data[data["guard"].eq(guard)].copy()
    if subset.empty:
        return
    subset = add_month_segments(subset)
    profiles = ordered_profiles(subset)
    years = sorted(subset["target_year"].unique())
    if guard is None:
        if len(years) != 1:
            raise ValueError("Combined export-limit facets require one target year.")
        guards = [name for name in GUARD_LABELS if name in set(subset["guard"])]
        figure, axes = plt.subplots(
            len(profiles),
            len(guards),
            figsize=(max(3.55 * len(guards), 4.4), max(2.55 * len(profiles), 3.2)),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for column, guard_name in enumerate(guards):
            axes[0, column].set_title(
                GUARD_FACET_LABELS[guard_name],
                fontweight="semibold",
            )
        for row, profile in enumerate(profiles):
            axes[row, -1].annotate(
                profile_facet_label(profile, profiles),
                xy=(1.0, 0.5),
                xycoords="axes fraction",
                xytext=(11, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                rotation=270,
                fontweight="semibold",
            )
        columns: Sequence[object] = guards
    else:
        figure, axes = profile_year_axes(
            profiles,
            years,
            height_per_row=2.55,
            sharex=True,
            sharey=True,
        )
        columns = years
    finite = pd.to_numeric(subset[value_column], errors="coerce").dropna()
    if finite.empty:
        plt.close(figure)
        return
    lower = max(0.0, float(finite.min()) - 0.025)
    upper = min(1.02, max(float(finite.max()) + 0.012, lower + 0.08))
    for row, profile in enumerate(profiles):
        for column, facet_value in enumerate(columns):
            axis = axes[row, column]
            if guard is None:
                panel = subset[
                    subset["profile"].eq(profile)
                    & subset["guard"].eq(str(facet_value))
                ]
            else:
                panel = subset[
                    subset["profile"].eq(profile)
                    & subset["target_year"].eq(int(facet_value))
                ]
            for label in MODEL_ORDER:
                line = panel[panel["model_label"].eq(label)].sort_values(
                    "calendar_week"
                )
                if line.empty:
                    continue
                heuristic = str(line["method"].iloc[0]) == "heur"
                axis.plot(
                    line["calendar_week"],
                    line[value_column],
                    color=MODEL_COLOURS[label],
                    linestyle=MODEL_LINESTYLES[label],
                    linewidth=1.25 if heuristic else 1.5,
                    marker=MODEL_MARKERS[label],
                    markersize=2.4,
                    markevery=(0, 6) if heuristic else (3, 6),
                    zorder=4 if label == "n256-MIP" else (3 if not heuristic else 2),
                    label=label,
                )
            axis.set_ylim(lower, upper)
            axis.yaxis.set_major_locator(MultipleLocator(0.1))
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
            style_month_axis(axis)
    layout_top = common_legend(figure, axes.ravel(), y=0.99)
    figure.tight_layout(rect=(0.025, 0.01, 0.965, min(0.935, layout_top)))
    save_figure(figure, output_stem, formats=formats, dpi=dpi)


def plot_expected_weekly_ens(
    data: pd.DataFrame,
    *,
    guard: str | None,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> None:
    subset = data.copy() if guard is None else data[data["guard"].eq(guard)].copy()
    subset = add_month_segments(subset)
    if subset.empty:
        return
    profiles = ordered_profiles(subset)
    years = sorted(subset["target_year"].unique())
    if guard is None:
        if len(years) != 1:
            raise ValueError("Combined export-limit facets require one target year.")
        guards = [name for name in GUARD_LABELS if name in set(subset["guard"])]
        figure, axes = plt.subplots(
            len(profiles),
            len(guards),
            figsize=(max(3.55 * len(guards), 4.4), max(2.8 * len(profiles), 3.2)),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for column, guard_name in enumerate(guards):
            axes[0, column].set_title(
                GUARD_FACET_LABELS[guard_name],
                fontweight="semibold",
            )
        for row, profile in enumerate(profiles):
            axes[row, -1].annotate(
                profile_facet_label(profile, profiles),
                xy=(1.0, 0.5),
                xycoords="axes fraction",
                xytext=(11, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                rotation=270,
                fontweight="semibold",
            )
        columns: Sequence[object] = guards
    else:
        figure, axes = profile_year_axes(
            profiles,
            years,
            height_per_row=2.8,
            sharex=True,
            sharey=False,
        )
        columns = years
    for row, profile in enumerate(profiles):
        for column, facet_value in enumerate(columns):
            axis = axes[row, column]
            if guard is None:
                panel = subset[
                    subset["profile"].eq(profile)
                    & subset["guard"].eq(str(facet_value))
                ]
            else:
                panel = subset[
                    subset["profile"].eq(profile)
                    & subset["target_year"].eq(int(facet_value))
                ]
            for label in MODEL_ORDER:
                line = panel[panel["model_label"].eq(label)].sort_values(
                    "calendar_week"
                )
                if line.empty:
                    continue
                axis.plot(
                    line["calendar_week"],
                    line["expected_ens_gwh_week"],
                    color=MODEL_COLOURS[label],
                    linestyle=MODEL_LINESTYLES[label],
                    linewidth=1.4,
                    label=label,
                )
            axis.set_ylim(bottom=0)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
            style_month_axis(axis)
    figure.supylabel("[GWh]", x=0.012)
    layout_top = common_legend(figure, axes.ravel(), y=0.99)
    figure.tight_layout(rect=(0.025, 0.01, 0.965, min(0.87, layout_top)), h_pad=1.25)
    save_figure(figure, output_stem, formats=formats, dpi=dpi)


def plot_country_ens_heatmaps(
    data: pd.DataFrame,
    *,
    guard: str,
    profile: str | None = None,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> None:
    subset = data[data["guard"].eq(guard)].copy()
    if subset.empty:
        return
    available_models = set(subset["model_label"].astype(str))
    model_grid = tuple(tuple(label for label in row if label in available_models)
                       for row in COUNTRY_MODEL_GRID)
    model_grid = tuple(row for row in model_grid if row)
    if not model_grid:
        return
    n_columns = max(map(len, model_grid))
    monthly = aggregate_country_ens_monthly(subset)
    vmax = float(monthly["expected_ens_gwh_month"].max())
    if profile is not None:
        monthly = monthly[monthly["profile"].eq(profile)].copy()
    if monthly.empty:
        return
    profiles = ordered_profiles(monthly)
    years = sorted(monthly["target_year"].unique())
    country_order = sorted(
        monthly["country"].dropna().astype(str).unique().tolist(),
        key=str.casefold,
    )
    month_order = list(range(12))
    month_labels = list(MONTH_LABELS)
    vmax = vmax if math.isfinite(vmax) and vmax > 0 else 1.0
    norm = PowerNorm(gamma=0.45, vmin=0.0, vmax=vmax)
    cmap = ENS_HEATMAP_CMAP
    facet_rows: list[tuple[str, int, tuple[str, ...]]] = []
    for facet_profile in profiles:
        for year in years:
            year_profile_labels = set(
                monthly.loc[
                    monthly["profile"].eq(facet_profile)
                    & monthly["target_year"].eq(year),
                    "model_label",
                ].astype(str)
            )
            for model_row in model_grid:
                if year_profile_labels.intersection(model_row):
                    facet_rows.append((facet_profile, int(year), model_row))
    n_rows = len(facet_rows)
    panel_height = max(1.85, 0.16 * len(country_order))
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(max(4.5, 2.8 * n_columns), max(5.4, panel_height * n_rows + 1.25)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    image = None
    row = -1
    for facet_profile in profiles:
        for year in years:
            for model_row in model_grid:
                if (facet_profile, int(year), model_row) not in facet_rows:
                    continue
                row += 1
                for column, label in enumerate(model_row):
                    axis = axes[row, column]
                    model = monthly[
                        monthly["profile"].eq(facet_profile)
                        & monthly["target_year"].eq(year)
                        & monthly["model_label"].eq(label)
                    ]
                    matrix = (
                        model.pivot_table(
                            index="country",
                            columns="month_segment",
                            values="expected_ens_gwh_month",
                            aggfunc="sum",
                            fill_value=0.0,
                        )
                        .reindex(
                            index=country_order,
                            columns=month_order,
                            fill_value=0.0,
                        )
                    )
                    image = axis.imshow(
                        matrix.to_numpy(),
                        aspect="auto",
                        interpolation="nearest",
                        cmap=cmap,
                        norm=norm,
                    )
                    axis.set_title(label, fontsize=10.3, fontweight="semibold", pad=4)
                    axis.set_xticks(
                        np.arange(len(month_order)),
                        month_labels,
                        rotation=45,
                        ha="right",
                        rotation_mode="anchor",
                    )
                    axis.set_yticks(np.arange(len(country_order)), country_order)
                    axis.set_ylabel("")
                    axis.grid(False)
                    axis.tick_params(axis="y", labelsize=7.8)
                    axis.tick_params(
                        axis="x",
                        labelsize=8.8,
                        labelbottom=row == n_rows - 1,
                    )
                annotate_year_facet(axes[row, -1],
                    profile_facet_label(facet_profile, profiles, year),
                )
    figure.subplots_adjust(
        left=0.075,
        right=0.84,
        top=0.985,
        bottom=0.07,
        wspace=0.08,
        hspace=0.22,
    )
    if image is not None:
        colorbar_axis = figure.add_axes([0.93, 0.07, 0.015, 0.885])
        colorbar = figure.colorbar(image, cax=colorbar_axis, orientation="vertical")
        colorbar.ax.set_title("[GWh]", pad=3)
    save_figure(figure, output_stem, formats=formats, dpi=dpi)


def plot_thermal_unit_maintenance_gantt(
    data: pd.DataFrame,
    *,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> None:
    """Plot the selected calendar-aligned unit schedules for one country/run."""
    if data.empty:
        return
    profiles = [profile for profile in PROFILE_ORDER if profile in set(data["profile"])]
    if not profiles:
        raise ValueError("Thermal-unit Gantt chart has no supported maintenance profile.")
    units = ordered_thermal_units(data)
    unit_ids = units["unit_id"].astype(str).tolist()
    n_units = len(unit_ids)
    if n_units == 0:
        return
    maximum = float(units["installed_capacity_mw"].max())
    norm = Normalize(vmin=0.0, vmax=maximum if maximum > 0 else 1.0)
    figure_height = max(6.2, 2.7 + 0.135 * n_units)
    figure, axes = plt.subplots(
        len(profiles),
        1,
        figsize=(10.8, figure_height),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes_flat = axes[:, 0]
    image = None
    month_ticks = (
        profile_month_lookup("jan_dec")
        .groupby("month_segment", as_index=False)
        .agg(
            position=("calendar_week", "mean"),
            month_label=("month_label", "first"),
        )
        .sort_values("month_segment")
    )
    month_positions = month_ticks["position"].to_numpy() - 1
    month_labels = month_ticks["month_label"].astype(str).tolist()
    label_size = 7.2 if n_units <= 60 else 6.1 if n_units <= 140 else 5.0
    for profile_index, (axis, profile) in enumerate(zip(axes_flat, profiles)):
        profile_data = data[data["profile"].eq(profile)]
        matrix = thermal_unit_maintenance_matrix(profile_data, unit_ids)
        calendar_order = (
            profile_month_lookup(profile)
            .sort_values("calendar_week")["week"]
            .to_numpy(dtype=int)
            - 1
        )
        matrix = matrix[:, calendar_order]
        image = axis.imshow(
            matrix,
            aspect="auto",
            interpolation="nearest",
            origin="upper",
            cmap=MAINTENANCE_HEATMAP_CMAP,
            norm=norm,
        )
        axis.set_title(profile_facet_label(profile, profiles), fontweight="semibold", pad=5)
        axis.set_xticks(
            month_positions,
            month_labels,
            rotation=45,
            ha="right",
            rotation_mode="anchor",
        )
        axis.set_yticks(
            np.arange(n_units),
            units["unit_label"].astype(str).tolist(),
        )
        show_time_axis = profile_index == len(profiles) - 1
        axis.set_xlabel("")
        axis.set_ylabel("")
        axis.grid(False)
        axis.tick_params(
            axis="x",
            bottom=show_time_axis,
            labelbottom=show_time_axis,
            labelsize=9.5,
        )
        axis.tick_params(axis="y", labelsize=label_size, length=1.8, pad=1.5)
    figure.subplots_adjust(
        left=0.33,
        right=0.895,
        top=0.975,
        bottom=0.055,
        hspace=min(0.18, 1.1 / figure_height),
    )
    if image is not None:
        colorbar_axis = figure.add_axes([0.925, 0.08, 0.018, 0.84])
        colorbar = figure.colorbar(image, cax=colorbar_axis, orientation="vertical")
        colorbar.ax.set_title("[MW]", pad=6)
    save_figure(figure, output_stem, formats=formats, dpi=dpi)


def plot_country_tms_corridor_heatmap(
    data: pd.DataFrame,
    *,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> None:
    """Plot calendar-aligned corridor-level TMS for one country and run."""
    if data.empty:
        return
    profiles = [profile for profile in PROFILE_ORDER if profile in set(data["profile"])]
    if not profiles:
        raise ValueError("Country TMS heatmap has no supported maintenance profile.")
    elements = ordered_transmission_maintenance_elements(data)
    element_keys = elements["element_key"].astype(str).tolist()
    n_elements = len(element_keys)
    if n_elements == 0:
        return
    figure_height = max(6.2, 2.8 + 0.115 * n_elements)
    figure, axes = plt.subplots(
        len(profiles),
        1,
        figsize=(11.2, figure_height),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes_flat = axes[:, 0]
    month_ticks = (
        profile_month_lookup("jan_dec")
        .groupby("month_segment", as_index=False)
        .agg(
            position=("calendar_week", "mean"),
            month_label=("month_label", "first"),
        )
        .sort_values("month_segment")
    )
    month_positions = month_ticks["position"].to_numpy() - 1
    month_labels = month_ticks["month_label"].astype(str).tolist()
    class_changes = np.flatnonzero(
        elements["asset_class"].ne(elements["asset_class"].shift()).to_numpy()
    )[1:]
    label_size = 7.4 if n_elements <= 55 else 6.3 if n_elements <= 100 else 5.2
    image = None
    for profile_index, (axis, profile) in enumerate(zip(axes_flat, profiles)):
        panel = data[data["profile"].eq(profile)]
        matrix = transmission_maintenance_share_matrix(panel, element_keys)
        calendar_order = (
            profile_month_lookup(profile)
            .sort_values("calendar_week")["week"]
            .to_numpy(dtype=int)
            - 1
        )
        image = axis.imshow(
            matrix[:, calendar_order],
            aspect="auto",
            interpolation="nearest",
            origin="upper",
            cmap=MAINTENANCE_HEATMAP_CMAP,
            norm=Normalize(vmin=0.0, vmax=1.0),
        )
        axis.set_title(profile_facet_label(profile, profiles), fontweight="semibold", pad=5)
        axis.set_xticks(
            month_positions,
            month_labels,
            rotation=45,
            ha="right",
            rotation_mode="anchor",
        )
        axis.set_yticks(
            np.arange(n_elements),
            elements["element_label"].astype(str).tolist(),
        )
        for boundary in class_changes:
            axis.axhline(boundary - 0.5, color="#6A6A6A", linewidth=0.55)
        show_time_axis = profile_index == len(profiles) - 1
        axis.set_xlabel("")
        axis.set_ylabel("")
        axis.grid(False)
        axis.tick_params(
            axis="x",
            bottom=show_time_axis,
            labelbottom=show_time_axis,
            labelsize=9.5,
        )
        axis.tick_params(axis="y", labelsize=label_size, length=1.8, pad=1.5)
    figure.subplots_adjust(
        left=0.36,
        right=0.895,
        top=0.975,
        bottom=0.055,
        hspace=min(0.18, 1.1 / figure_height),
    )
    if image is not None:
        colorbar_axis = figure.add_axes([0.925, 0.08, 0.018, 0.84])
        colorbar = figure.colorbar(image, cax=colorbar_axis, orientation="vertical")
        colorbar.ax.set_title("[%]", pad=6)
        colorbar.ax.yaxis.set_major_locator(MultipleLocator(0.2))
        colorbar.ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=1.0, decimals=0)
        )
    save_figure(figure, output_stem, formats=formats, dpi=dpi)


def plot_country_tms_unavailable_capacity(
    data: pd.DataFrame,
    *,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> None:
    """Plot national unavailable TMS rating by AC/DC class and calendar week."""
    if data.empty:
        return
    profiles = [profile for profile in PROFILE_ORDER if profile in set(data["profile"])]
    if not profiles:
        raise ValueError("Country TMS capacity plot has no supported maintenance profile.")
    calendar_data = add_month_segments(data)
    totals = (
        calendar_data.groupby(["profile", "calendar_week"], as_index=False)
        .agg(maintained_capacity_gw=("maintained_capacity_gw", "sum"))
    )
    maximum = float(totals["maintained_capacity_gw"].max())
    upper = maximum * 1.08 if math.isfinite(maximum) and maximum > 0 else 1.0
    figure, axes = plt.subplots(
        len(profiles),
        1,
        figsize=(10.0, 5.8),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes_flat = axes[:, 0]
    for profile_index, (axis, profile) in enumerate(zip(axes_flat, profiles)):
        panel = calendar_data[calendar_data["profile"].eq(profile)]
        values = (
            panel.pivot_table(
                index="calendar_week",
                columns="asset_class",
                values="maintained_capacity_gw",
                aggfunc="sum",
                fill_value=0.0,
            )
            .reindex(index=WEEKS, columns=TMS_CLASS_ORDER, fill_value=0.0)
        )
        bottom = np.zeros(len(WEEKS), dtype=float)
        for asset_class in TMS_CLASS_ORDER:
            heights = values[asset_class].to_numpy(dtype=float)
            axis.bar(
                WEEKS,
                heights,
                bottom=bottom,
                width=0.88,
                color=TMS_CLASS_COLOURS[asset_class],
                linewidth=0,
                label=asset_class,
            )
            bottom += heights
        axis.set_title(profile_facet_label(profile, profiles), fontweight="semibold", pad=5)
        axis.set_ylim(0.0, upper)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        axis.grid(True, axis="y", color="#D0D0D0", linewidth=0.45, alpha=0.45)
        axis.set_axisbelow(True)
        style_month_axis(axis)
        show_time_axis = profile_index == len(profiles) - 1
        axis.tick_params(
            axis="x",
            bottom=show_time_axis,
            labelbottom=show_time_axis,
            labelsize=7.2,
        )
    legend_handles = [
        Patch(facecolor=TMS_CLASS_COLOURS[name], edgecolor="none", label=name)
        for name in TMS_CLASS_ORDER
    ]
    figure.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=len(TMS_CLASS_ORDER),
        columnspacing=1.4,
        handlelength=1.5,
    )
    figure.supylabel("[GW]", x=0.02)
    figure.subplots_adjust(
        left=0.09,
        right=0.985,
        top=0.90,
        bottom=0.075,
        hspace=0.22,
    )
    save_figure(figure, output_stem, formats=formats, dpi=dpi)


def plot_annual_ens_boxplot(
    data: pd.DataFrame,
    *,
    guard: str | None,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> None:
    subset = model_sort(
        data.copy() if guard is None else data[data["guard"].eq(guard)]
    )
    if subset.empty:
        return
    models = [label for label in MODEL_ORDER if label in set(subset["model_label"])]
    profiles = ordered_profiles(subset)
    years = sorted(subset["target_year"].unique())
    if guard is None:
        if len(years) != 1:
            raise ValueError("Combined export-limit facets require one target year.")
        guards = [name for name in GUARD_LABELS if name in set(subset["guard"])]
        figure, axes = plt.subplots(
            len(profiles),
            len(guards),
            figsize=(max(3.75 * len(guards), 4.5), max(3.05 * len(profiles), 3.4)),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for column, guard_name in enumerate(guards):
            axes[0, column].set_title(
                GUARD_FACET_LABELS[guard_name],
                fontweight="semibold",
            )
        for row, profile in enumerate(profiles):
            axes[row, -1].annotate(
                profile_facet_label(profile, profiles),
                xy=(1.0, 0.5),
                xycoords="axes fraction",
                xytext=(11, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                rotation=270,
                fontweight="semibold",
            )
        columns: Sequence[object] = guards
    else:
        figure, axes = profile_year_axes(
            profiles,
            years,
            width_per_panel=3.75,
            height_per_row=3.05,
            sharex=True,
            sharey=True,
        )
        columns = years
    all_values = pd.to_numeric(subset["annual_ens_gwh"], errors="coerce").to_numpy()
    positive = all_values[np.isfinite(all_values) & (all_values > 0)]
    large_range = bool(positive.size and positive.max() / positive.min() >= 5.0)
    has_zero = bool(np.isfinite(all_values).any() and np.nanmin(all_values) <= 0)
    use_symlog = large_range and has_zero
    use_log = large_range and not has_zero
    finite_values = all_values[np.isfinite(all_values)]
    global_maximum = float(finite_values.max()) if finite_values.size else 1.0
    for profile_index, profile in enumerate(profiles):
        for column_index, facet_value in enumerate(columns):
            axis = axes[profile_index, column_index]
            if guard is None:
                panel = subset[
                    subset["profile"].eq(profile)
                    & subset["guard"].eq(str(facet_value))
                ]
            else:
                panel = subset[
                    subset["profile"].eq(profile)
                    & subset["target_year"].eq(int(facet_value))
                ]
            distributions: list[np.ndarray] = []
            positions: list[int] = []
            distribution_labels: list[str] = []
            for x, label in enumerate(models):
                values = pd.to_numeric(
                    panel.loc[panel["model_label"].eq(label), "annual_ens_gwh"],
                    errors="coerce",
                ).dropna()
                if values.empty:
                    continue
                distributions.append(values.to_numpy())
                positions.append(x)
                distribution_labels.append(label)
            if distributions:
                boxes = axis.boxplot(
                    distributions,
                    positions=positions,
                    widths=0.62,
                    notch=False,
                    patch_artist=True,
                    showmeans=False,
                    showfliers=False,
                    whis=(0, 100),
                    manage_ticks=False,
                )
                for index, (box, label) in enumerate(
                    zip(boxes["boxes"], distribution_labels)
                ):
                    colour = MODEL_COLOURS[label]
                    box.set_facecolor(colour)
                    box.set_edgecolor(colour)
                    box.set_linewidth(0.9)
                    box.set_alpha(0.78)
                    for item in (
                        boxes["whiskers"][2 * index : 2 * index + 2]
                        + boxes["caps"][2 * index : 2 * index + 2]
                    ):
                        item.set_color(colour)
                        item.set_linewidth(0.9)
                    boxes["medians"][index].set_color("#2B2B2B")
                    boxes["medians"][index].set_linewidth(1.15)
            axis.set_xticks(
                range(len(models)),
                models,
                rotation=35,
                ha="right",
            )
            axis.set_xlabel("")
            axis.spines[["top", "right"]].set_visible(False)
            style_annual_ens_y_axis(
                axis,
                use_symlog=use_symlog,
                use_log=use_log,
                maximum=global_maximum,
            )
    figure.supylabel("[GWh]", x=0.012)
    figure.tight_layout(rect=(0.025, 0.01, 0.965, 0.98))
    save_figure(figure, output_stem, formats=formats, dpi=dpi)


def plot_country_thermal_availability_heatmaps(
    data: pd.DataFrame,
    *,
    guard: str,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> None:
    subset = add_month_segments(data[data["guard"].eq(guard)].copy())
    if subset.empty:
        return
    available_models = set(subset["model_label"].astype(str))
    model_grid = tuple(tuple(label for label in row if label in available_models)
                       for row in COUNTRY_MODEL_GRID)
    model_grid = tuple(row for row in model_grid if row)
    if not model_grid:
        return
    n_columns = max(map(len, model_grid))
    profiles = ordered_profiles(subset)
    years = sorted(subset["target_year"].unique())
    country_order = sorted(
        subset["country"].dropna().astype(str).unique().tolist(),
        key=str.casefold,
    )
    finite = (
        pd.to_numeric(subset["thermal_available_rel"], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    if finite.empty:
        return
    norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0)
    cmap = THERMAL_AVAILABILITY_HEATMAP_CMAP
    month_ticks = (
        profile_month_lookup("jan_dec")
        .groupby("month_segment", as_index=False)
        .agg(
            position=("calendar_week", "mean"),
            month_label=("month_label", "first"),
        )
    )
    n_rows = len(profiles) * len(years) * len(model_grid)
    panel_height = max(1.6, 0.12 * len(country_order))
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(max(4.5, 2.5 * n_columns), max(5.0, panel_height * n_rows + 1.1)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    image = None
    for profile_index, facet_profile in enumerate(profiles):
        for year_index, year in enumerate(years):
            for method_index, model_row in enumerate(model_grid):
                row = (
                    (profile_index * len(years) + year_index)
                    * len(model_grid)
                    + method_index
                )
                for column, label in enumerate(model_row):
                    axis = axes[row, column]
                    model = subset[
                        subset["profile"].eq(facet_profile)
                        & subset["target_year"].eq(year)
                        & subset["model_label"].eq(label)
                    ]
                    matrix = (
                        model.pivot_table(
                            index="country",
                            columns="calendar_week",
                            values="thermal_available_rel",
                            aggfunc="first",
                        )
                        .reindex(index=country_order, columns=WEEKS)
                    )
                    image = axis.imshow(
                        matrix.to_numpy(),
                        aspect="auto",
                        interpolation="nearest",
                        cmap=cmap,
                        norm=norm,
                    )
                    axis.set_title(label, fontsize=8.2, fontweight="semibold", pad=3)
                    axis.set_xticks(
                        month_ticks["position"].to_numpy() - 1,
                        month_ticks["month_label"].astype(str).tolist(),
                    )
                    axis.set_yticks(np.arange(len(country_order)), country_order)
                    axis.set_ylabel("")
                    axis.grid(False)
                    axis.tick_params(axis="y", labelsize=5.8)
                    axis.tick_params(
                        axis="x",
                        labelsize=6.4,
                        labelrotation=90,
                        labelbottom=row == n_rows - 1,
                    )
                annotate_year_facet(axes[row, -1],
                    profile_facet_label(facet_profile, profiles, year),
                )
    figure.subplots_adjust(
        left=0.075,
        right=0.84,
        top=0.985,
        bottom=0.07,
        wspace=0.08,
        hspace=0.22,
    )
    if image is not None:
        colorbar_axis = figure.add_axes([0.93, 0.07, 0.015, 0.885])
        colorbar = figure.colorbar(image, cax=colorbar_axis, orientation="vertical")
        colorbar.ax.set_title("[%]", pad=3)
        colorbar.ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=1.0, decimals=0)
        )
        colorbar.ax.yaxis.set_major_locator(
            MaxNLocator(nbins=7, min_n_ticks=4)
        )
    save_figure(figure, output_stem, formats=formats, dpi=dpi)


def plot_combined_annual_ens_boxplot(
    data: pd.DataFrame,
    *,
    guard: str | None = None,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> None:
    subset = model_sort(data)
    if guard is not None:
        subset = subset[subset["guard"].eq(guard)].copy()
    if subset.empty:
        return
    models = [label for label in MODEL_ORDER if label in set(subset["model_label"])]
    if guard is None:
        figure, axes, row_facets, years = profile_guard_year_axes(
            subset,
            width_per_panel=3.75,
            height_per_row=3.05,
            sharex=True,
            sharey=True,
        )
    else:
        profiles = ordered_profiles(subset)
        years = sorted(
            pd.to_numeric(subset["target_year"], errors="raise")
            .astype(int)
            .unique()
        )
        figure, axes = profile_year_axes(
            profiles,
            years,
            width_per_panel=3.75,
            height_per_row=3.05,
            sharex=True,
            sharey=True,
        )
        row_facets = [(profile, guard) for profile in profiles]
    all_values = pd.to_numeric(subset["annual_ens_gwh"], errors="coerce").to_numpy()
    positive = all_values[np.isfinite(all_values) & (all_values > 0)]
    large_range = bool(positive.size and positive.max() / positive.min() >= 5.0)
    has_zero = bool(np.isfinite(all_values).any() and np.nanmin(all_values) <= 0)
    use_symlog = large_range and has_zero
    use_log = large_range and not has_zero
    finite_values = all_values[np.isfinite(all_values)]
    global_maximum = float(finite_values.max()) if finite_values.size else 1.0

    for row, (facet_profile, facet_guard) in enumerate(row_facets):
        for column, year in enumerate(years):
            axis = axes[row, column]
            panel = subset[
                subset["profile"].eq(facet_profile)
                & subset["guard"].eq(facet_guard)
                & subset["target_year"].eq(year)
            ]
            distributions: list[np.ndarray] = []
            positions: list[int] = []
            distribution_labels: list[str] = []
            for x, label in enumerate(models):
                values = pd.to_numeric(
                    panel.loc[panel["model_label"].eq(label), "annual_ens_gwh"],
                    errors="coerce",
                ).dropna()
                if values.empty:
                    continue
                distributions.append(values.to_numpy())
                positions.append(x)
                distribution_labels.append(label)
            if distributions:
                boxes = axis.boxplot(
                    distributions,
                    positions=positions,
                    widths=0.62,
                    notch=False,
                    patch_artist=True,
                    showmeans=False,
                    showfliers=False,
                    whis=(0, 100),
                    manage_ticks=False,
                )
                for index, (box, label) in enumerate(
                    zip(boxes["boxes"], distribution_labels)
                ):
                    colour = MODEL_COLOURS[label]
                    box.set_facecolor(colour)
                    box.set_edgecolor(colour)
                    box.set_linewidth(0.9)
                    box.set_alpha(0.78)
                    for item in (
                        boxes["whiskers"][2 * index : 2 * index + 2]
                        + boxes["caps"][2 * index : 2 * index + 2]
                    ):
                        item.set_color(colour)
                        item.set_linewidth(0.9)
                    boxes["medians"][index].set_color("#2B2B2B")
                    boxes["medians"][index].set_linewidth(1.15)
            axis.set_xticks(
                range(len(models)),
                models,
                rotation=35,
                ha="right",
            )
            axis.set_xlabel("")
            axis.spines[["top", "right"]].set_visible(False)
            style_annual_ens_y_axis(
                axis,
                use_symlog=use_symlog,
                use_log=use_log,
                maximum=global_maximum,
            )
    if use_log and positive.size:
        axes[0, 0].set_ylim(
            bottom=max(float(positive.min()) * 0.8, np.finfo(float).tiny),
            top=annual_ens_decade_upper(global_maximum),
        )
    hide_inner_y_axes(axes)
    figure.supylabel("[GWh]", x=0.012)
    # Reserve room for the vertical profile label independently of tight_layout's
    # backend-dependent estimate for rotated annotation bounds.
    figure.tight_layout(rect=(0.025, 0.01, 0.92, 0.98), h_pad=1.0)
    save_figure(figure, output_stem, formats=formats, dpi=dpi)


def format_runtime_label(minutes: float) -> str:
    if not math.isfinite(minutes):
        return ""
    if minutes >= 120:
        return f"{minutes / 60:.1f} h"
    if minutes >= 10:
        return f"{minutes:.0f} min"
    return f"{minutes:.1f} min"


def plot_runtime(
    data: pd.DataFrame,
    *,
    guard: str | None = None,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> None:
    subset = model_sort(data)
    if guard is not None:
        subset = subset[subset["guard"].eq(guard)].copy()
    if subset.empty:
        return
    models = [label for label in MODEL_ORDER if label in set(subset["model_label"])]
    years = sorted(subset["target_year"].unique())
    profiles = ordered_profiles(subset)
    guards = [guard_name for guard_name in GUARD_LABELS if guard_name in set(subset["guard"])]
    row_facets = [(profile, guard_name) for profile in profiles for guard_name in guards]
    runtime_values = pd.to_numeric(
        subset["accounted_runtime_min"], errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)
    global_ymax = float(runtime_values.max()) if runtime_values.notna().any() else 1.0
    shared_ylim = max(global_ymax * 1.12, 1.0)
    if guard is None:
        figure, axes = plt.subplots(
            len(row_facets),
            len(years),
            figsize=(
                max(3.75 * len(years), 4.5),
                max(2.55 * len(row_facets), 3.4),
            ),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for column, year in enumerate(years):
            axes[0, column].set_title(str(year), fontweight="semibold")
    else:
        figure, axes = profile_year_axes(
            profiles,
            years,
            width_per_panel=3.75,
            height_per_row=2.55,
            sharex=True,
            sharey=True,
        )
    x = np.arange(len(models))
    for row_index, (profile, guard_name) in enumerate(row_facets):
        if guard is None:
            axes[row_index, -1].annotate(
                profile_facet_label(profile, profiles, GUARD_FACET_LABELS[guard_name]),
                xy=(1.0, 0.5),
                xycoords="axes fraction",
                xytext=(11, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                rotation=270,
                fontweight="semibold",
            )
        for column, year in enumerate(years):
            axis = axes[row_index, column]
            panel = subset[
                subset["profile"].eq(profile)
                & subset["guard"].eq(guard_name)
                & subset["target_year"].eq(year)
            ].set_index("model_label")
            heuristic: list[float] = []
            optimization: list[float] = []
            totals: list[float] = []
            for label in models:
                if label not in panel.index:
                    heuristic.append(0.0)
                    optimization.append(0.0)
                    totals.append(math.nan)
                    continue
                result = panel.loc[label]
                heuristic_minutes = float(
                    result["heuristic_schedule_runtime_min"]
                    if str(result["method"]) == "heur"
                    else result["heuristic_prerun_runtime_min"]
                )
                optimization_minutes = float(
                    result["optimization_runtime_without_n1_min"]
                )
                heuristic.append(heuristic_minutes)
                optimization.append(optimization_minutes)
                totals.append(float(result["accounted_runtime_min"]))
            axis.bar(
                x,
                heuristic,
                width=0.72,
                color=[HEURISTIC_COLOURS_BY_MODEL[label] for label in models],
                edgecolor="#4A4A4A",
                linewidth=0.4,
            )
            for index, label in enumerate(models):
                if optimization[index] <= 0:
                    continue
                axis.bar(
                    x[index],
                    optimization[index],
                    bottom=heuristic[index],
                    width=0.72,
                    color=MODEL_COLOURS[label],
                    edgecolor="#4A4A4A",
                    linewidth=0.4,
                )
            for index, total in enumerate(totals):
                if not math.isfinite(total):
                    continue
                axis.annotate(
                    format_runtime_label(total),
                    xy=(index, total),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.7,
                    annotation_clip=False,
                )
            axis.set_xticks(x, models, rotation=35, ha="right")
            axis.set_xlabel("")
            axis.set_ylim(0, shared_ylim)
            axis.spines[["top", "right"]].set_visible(False)
            if column > 0:
                axis.tick_params(axis="y", left=False, labelleft=False)
                axis.spines["left"].set_visible(False)
    axes[0, 0].yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    figure.supylabel("[min]", x=0.012)
    figure.tight_layout(rect=(0.025, 0.01, 0.965, 0.98), h_pad=1.0)
    save_figure(figure, output_stem, formats=formats, dpi=dpi)


def plot_transmission_overall(
    data: pd.DataFrame,
    *,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> None:
    if data.empty:
        return
    data = add_month_segments(data)
    profiles = ordered_profiles(data)
    years = sorted(data["target_year"].unique())
    figure, axes = profile_year_axes(
        profiles,
        years,
        height_per_row=2.5,
        sharex=False,
        sharey=True,
    )
    labels = ("n128-Heur", "n256-Heur")
    finite = data["available_share"].dropna()
    lower = max(0.0, float(finite.min()) - 0.01) if not finite.empty else 0.0
    for row, profile in enumerate(profiles):
        for column, year in enumerate(years):
            axis = axes[row, column]
            panel = data[
                data["profile"].eq(profile) & data["target_year"].eq(year)
            ]
            for label in labels:
                line = panel[panel["model_label"].eq(label)].sort_values(
                    "calendar_week"
                )
                if line.empty:
                    continue
                axis.plot(
                    line["calendar_week"],
                    line["available_share"],
                    color=MODEL_COLOURS[label],
                    linestyle=MODEL_LINESTYLES[label],
                    linewidth=1.5,
                    label=label,
                )
            axis.set_ylim(lower, 1.005)
            axis.yaxis.set_major_locator(MultipleLocator(0.02))
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
            style_month_axis(axis)
    layout_top = common_legend(figure, axes.ravel(), y=0.99)
    figure.tight_layout(rect=(0.025, 0.01, 0.965, min(0.94, layout_top)))
    save_figure(figure, output_stem, formats=formats, dpi=dpi)


def plot_ens_vs_joint_capacity_stress(
    data: pd.DataFrame,
    *,
    guard: str | None,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> None:
    model_data = data[data["model_label"].isin(STRESS_MODEL_ORDER)].copy()
    subset = (
        model_data.copy()
        if guard is None
        else model_data[model_data["guard"].eq(guard)].copy()
    )
    if subset.empty:
        return
    profiles = ordered_profiles(subset)
    years = sorted(subset["target_year"].unique())
    if guard is None:
        if len(years) != 1:
            raise ValueError("Combined export-limit facets require one target year.")
        guards = [name for name in GUARD_LABELS if name in set(subset["guard"])]
        figure, axes = plt.subplots(
            len(profiles),
            len(guards),
            figsize=(max(3.8 * len(guards), 4.8), max(3.0 * len(profiles), 3.4)),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for column, guard_name in enumerate(guards):
            axes[0, column].set_title(
                GUARD_FACET_LABELS[guard_name],
                fontweight="semibold",
            )
        for row, profile in enumerate(profiles):
            axes[row, -1].annotate(
                profile_facet_label(profile, profiles),
                xy=(1.0, 0.5),
                xycoords="axes fraction",
                xytext=(11, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                rotation=270,
                fontweight="semibold",
            )
        columns: Sequence[object] = guards
    else:
        figure, axes = profile_year_axes(
            profiles,
            years,
            width_per_panel=3.8,
            height_per_row=3.0,
            sharex=True,
            sharey=True,
        )
        columns = years
    width, height = figure.get_size_inches()
    figure.set_size_inches(max(6.0, width), max(4.2, height))
    colour_values = pd.to_numeric(
        model_data["expected_ens_gwh_week"], errors="coerce"
    ).dropna()
    colour_max = float(colour_values.max()) if not colour_values.empty else 0.0
    if not math.isfinite(colour_max) or colour_max <= 0:
        colour_max = 1.0
    norm = PowerNorm(gamma=0.45, vmin=0.0, vmax=colour_max)
    cmap = ENS_SCATTER_CMAP
    mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    transmission_max = float(subset["transmission_unavailable_rel"].max())
    thermal_max = float(subset["thermal_unavailable_rel"].max())
    transmission_upper = max(0.01, transmission_max * 1.04)
    thermal_upper = max(0.05, thermal_max * 1.04)
    transmission_ticks = MaxNLocator(nbins=5, min_n_ticks=3).tick_values(
        0.0, transmission_upper
    )
    thermal_ticks = MaxNLocator(nbins=5, min_n_ticks=3).tick_values(
        0.0, thermal_upper
    )
    transmission_ticks = transmission_ticks[
        (transmission_ticks >= 0) & (transmission_ticks <= transmission_upper)
    ]
    thermal_ticks = thermal_ticks[
        (thermal_ticks >= 0) & (thermal_ticks <= thermal_upper)
    ]

    def percent_decimals(ticks: np.ndarray) -> int:
        percentages = ticks * 100.0
        for decimals in range(7):
            if np.allclose(percentages, percentages.round(decimals), rtol=0.0, atol=1.0e-8):
                return decimals
        return 6

    thermal_decimals = percent_decimals(thermal_ticks)
    transmission_decimals = percent_decimals(transmission_ticks)

    for row, profile in enumerate(profiles):
        for column, facet_value in enumerate(columns):
            axis = axes[row, column]
            if guard is None:
                panel = subset[
                    subset["profile"].eq(profile)
                    & subset["guard"].eq(str(facet_value))
                ]
            else:
                panel = subset[
                    subset["profile"].eq(profile)
                    & subset["target_year"].eq(int(facet_value))
                ]
            for label in STRESS_MODEL_ORDER:
                points = panel[panel["model_label"].eq(label)]
                if points.empty:
                    continue
                axis.scatter(
                    points["thermal_unavailable_rel"],
                    points["transmission_unavailable_rel"],
                    c=points["expected_ens_gwh_week"],
                    cmap=cmap,
                    norm=norm,
                    marker=STRESS_MARKERS[label],
                    s=29,
                    alpha=0.86,
                    edgecolors="#303030",
                    linewidths=0.55,
                    zorder=3,
                )
            axis.set_xlim(-0.02 * thermal_upper, thermal_upper)
            axis.set_ylim(-0.02 * transmission_upper, transmission_upper)
            axis.set_xticks(thermal_ticks)
            axis.set_yticks(transmission_ticks)
            axis.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=thermal_decimals))
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=transmission_decimals))
            axis.spines[["top", "right"]].set_visible(False)

    legend_handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=STRESS_MARKERS[label],
            markersize=5.5,
            markerfacecolor="white",
            markeredgecolor="#303030",
            markeredgewidth=0.8,
            label=label,
        )
        for label in STRESS_MODEL_ORDER if label in set(subset["model_label"])
    ]
    figure.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.46, 0.995),
        ncol=min(3, len(legend_handles)),
        columnspacing=1.25,
    )
    colour_axis = figure.add_axes((0.91, 0.24, 0.018, 0.52))
    colour_bar = figure.colorbar(mappable, cax=colour_axis)
    colour_bar.ax.set_title("[GWh]", pad=6)
    colour_bar.ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    figure.supxlabel("Unavailable generation capacity", y=0.012)
    figure.supylabel("Unavailable transmission capacity", x=0.012)
    width, height = figure.get_size_inches()
    figure.subplots_adjust(
        left=0.85 / width,
        right=0.80,
        bottom=0.70 / height,
        top=1.0 - 0.75 / height,
        hspace=0.30,
        wspace=0.18,
    )
    save_figure(figure, output_stem, formats=formats, dpi=dpi)
