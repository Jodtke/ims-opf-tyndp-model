"""Build publication tables and figures from maintenance experiment outputs.

See docs/architecture.md for module ownership and scientific documentation.
"""

from __future__ import annotations

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import argparse
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualisation.publication_data import figure_base
from visualisation.publication_data import (
    DEFAULT_MIP_WORKFLOW as DEFAULT_MIP_WORKFLOW,
    MIP_WORKFLOW_ENV as MIP_WORKFLOW_ENV,
    MIP_WORKFLOWS as MIP_WORKFLOWS,
    OUTPUT_ROOT_ENV as OUTPUT_ROOT_ENV,
    DatasetSpec as DatasetSpec,
    RunRecord as RunRecord,
    add_metadata as add_metadata,
    aggregate_country_labels as aggregate_country_labels,
    dataset_specs as dataset_specs,
    discover_runs as discover_runs,
    find_run_directory as find_run_directory,
    log as log,
    metadata_columns as metadata_columns,
    model_label as model_label,
    modular_run_name as modular_run_name,
    numeric as numeric,
    output_base as output_base,
    output_file as output_file,
    parse_timestamp as parse_timestamp,
    phase_value as phase_value,
    present_guards as present_guards,
    read_semicolon as read_semicolon,
    read_table as read_table,
    scenario_directory as scenario_directory,
    sequential_prerequisite_run as sequential_prerequisite_run,
    write_table as write_table,
)
from visualisation.publication_metrics import (
    EnsTables as EnsTables,
    add_month_segments as add_month_segments,
    aggregate_country_ens_monthly as aggregate_country_ens_monthly,
    build_annual_ens_summary as build_annual_ens_summary,
    build_country_transmission_maintenance_weekly as build_country_transmission_maintenance_weekly,
    build_ens_joint_capacity_stress as build_ens_joint_capacity_stress,
    ens_mw_to_snapshot_gwh as ens_mw_to_snapshot_gwh,
    heuristic_schedule_runtime as heuristic_schedule_runtime,
    load_capacity_data as load_capacity_data,
    load_country_thermal_availability_data as load_country_thermal_availability_data,
    load_ens_data as load_ens_data,
    load_runtime_data as load_runtime_data,
    load_thermal_unit_maintenance_events as load_thermal_unit_maintenance_events,
    load_transmission_data as load_transmission_data,
    load_transmission_maintenance_events as load_transmission_maintenance_events,
    mip_runtime_without_n1 as mip_runtime_without_n1,
    ordered_thermal_units as ordered_thermal_units,
    ordered_transmission_maintenance_elements as ordered_transmission_maintenance_elements,
    profile_month_lookup as profile_month_lookup,
    run_uses_heuristic_warm_start as run_uses_heuristic_warm_start,
    system_capacity_weekly as system_capacity_weekly,
    thermal_schedule_availability as thermal_schedule_availability,
    thermal_unit_display_label as thermal_unit_display_label,
    thermal_unit_maintenance_matrix as thermal_unit_maintenance_matrix,
    transmission_maintenance_share_matrix as transmission_maintenance_share_matrix,
    transmission_schedule_grid as transmission_schedule_grid,
    weighted_average as weighted_average,
)
from visualisation.publication_plots import (
    common_legend as common_legend,
    format_runtime_label as format_runtime_label,
    hide_inner_y_axes as hide_inner_y_axes,
    model_sort as model_sort,
    ordered_profiles as ordered_profiles,
    plot_annual_ens_boxplot as plot_annual_ens_boxplot,
    plot_combined_annual_ens_boxplot as plot_combined_annual_ens_boxplot,
    plot_combined_weekly_metric as plot_combined_weekly_metric,
    plot_country_ens_heatmaps as plot_country_ens_heatmaps,
    plot_country_thermal_availability_heatmaps as plot_country_thermal_availability_heatmaps,
    plot_country_tms_corridor_heatmap as plot_country_tms_corridor_heatmap,
    plot_country_tms_unavailable_capacity as plot_country_tms_unavailable_capacity,
    plot_ens_vs_joint_capacity_stress as plot_ens_vs_joint_capacity_stress,
    plot_expected_weekly_ens as plot_expected_weekly_ens,
    plot_runtime as plot_runtime,
    plot_thermal_unit_maintenance_gantt as plot_thermal_unit_maintenance_gantt,
    plot_transmission_overall as plot_transmission_overall,
    plot_weekly_capacity as plot_weekly_capacity,
    profile_guard_year_axes as profile_guard_year_axes,
    profile_year_axes as profile_year_axes,
    remove_figure_variants as remove_figure_variants,
    save_figure as save_figure,
    style_month_axis as style_month_axis,
)
from visualisation.publication_style import (
    COMBINED_STUDY_YEARS,
    GUARD_FACET_LABELS,
    GUARD_LABELS,
    PROFILE_FILE_LABELS,
    PROFILE_ORDER,
    configure_matplotlib,
)


TABLE_SCHEMA_VERSION = 2


def write_metric_definitions(path: Path, spec: DatasetSpec, profile: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tms_schedule = "fixed heuristic TMS"
    opf_method = "monolithic OPF MIP with fixed heuristic TMS"
    if spec.mip_workflow == "sequential":
        tms_schedule = "optimized TMS from the first sequential stage"
        opf_method = "TMS optimization followed by GMS optimization with fixed TMS"
    elif spec.mip_workflow in {"paper-cost", "gms-tms"}:
        tms_schedule = "optimized TMS with fixed optimized GMS"
        opf_method = "GMS optimization followed by TMS optimization with fixed GMS"
        if spec.mip_workflow == "paper-cost":
            opf_method = "Benders GMS followed by local-search TMS, initialized by simulated annealing"
    text = f"""Common publication figures: {spec.display_name}, {profile}

Model labels
------------
n128-Heur / n256-Heur: evaluated heuristic GMS and TMS for the OPF grids.
n128-MIP / n256-MIP: {opf_method}.
n32-Heur / n32-MIP: national economic-dispatch heuristic / MIP.

ENS
---
The ENS plots use the case's weekly peak snapshot for each weather year. Expected snapshot
ENS [GWh] = sum_s p_s * ENS_s,w [MW] * 1 h / 1000. Annual sampled ENS [GWh]
is the sum over the 52 modeled peak-hour snapshots. No 168-hour weekly
expansion factor is applied.
Best and worst are the minimum and maximum among the configured weather years;
expected is the weather-weighted mean. Only ENS is included.
Annual ENS distributions use a linear scale from 0 to 1 GWh and a logarithmic
scale above 1 GWh when zero and a wide positive range coexist. Major ticks mark
full decades and minor ticks mark values 2--9 per decade.

Capacity
--------
Relative available thermal capacity uses installed thermal group capacity as
the denominator. Dispatchable capacity additionally includes available hydro
storage and other non-RES; their maximum weekly availability is the reference.
Transmission availability is based on the {tms_schedule} and all AC/DC
elements present in the evaluated node-flow output.

The country-week thermal-capacity heatmap uses available thermal capacity
divided by installed thermal group capacity. Its scale therefore ranges from
zero (all modeled thermal capacity in maintenance) to one (all modeled thermal
capacity available). DE and LU as well as RS and XK are aggregated by summing
available and installed MW before calculating the ratio.
Thermal availability uses the full Batlow scale, from dark blue at zero
availability to pale pink at full availability. Monthly ENS and maintenance
outages use the reversed scale. Pale pink marks zero and dark blue marks the
largest ENS, unavailable capacity in MW or unavailable share on the scale.

Country transmission maintenance
--------------------------------
Corridor heatmaps aggregate parallel AC circuits and show the unavailable
share of each corridor or DC link. The national stacked plots report scheduled
unavailable circuit rating [GW], separated into internal AC, cross-border AC,
and DC elements. A cross-border element is shown at its full rating in each
endpoint country's individual plot; these country plots must therefore not be
summed to a European total. Jan-Dec and Apr-Apr schedules are reordered to the
same January-to-December calendar axis.

ENS and joint capacity stress
-----------------------------
The capacity-stress scatter contains MIP schedules only. Thermal unavailability
is one minus relative available thermal capacity; transmission unavailability
is one minus relative available AC/DC capacity under the {tms_schedule}.
Because the national n32 model does not represent TMS, n32-MIP is shown at zero transmission
unavailability and marked as not modelled in the accompanying CSV. Point colour
is weather-weighted expected weekly ENS [GWh].

Runtime
-------
Heuristic bars use schedule-only runtime. MIP bars include the prerequisite
heuristic warm-start runtime plus input preparation and solve/output runtime.
Any separately reported N-1 evaluation runtime is excluded.
"""
    if spec.mip_workflow == "sequential":
        text += (
            "\nSequential workflow: final seqgms_fixedtms results are compared with "
            "the evaluated heuristic. MIP runtimes include preparation and solve/output "
            "of BOTH seqtms_fixedgms and seqgms_fixedtms, plus the prerequisite "
            "heuristic once. Transmission capacity and capacity stress use the "
            "final run's TMS separately for each export-guard setting.\n"
        )
    elif spec.mip_workflow in {"paper-cost", "gms-tms"}:
        text += (
            "\nGMS/TMS workflow: final gmstms_seqtms_fixedgms results are compared "
            "with the evaluated heuristic. Runtime includes both the first GMS "
            "and final TMS stage, plus the heuristic once, excluding N-1.\n"
        )
    if spec.mip_workflow == "paper-cost":
        text += (
            "\nThe cost objective combines dispatch cost and shortage priced at the value of lost load. "
            "The TMS local search re-evaluates both affected weeks in every weather year "
            "using all three load blocks, weighted by weather probability and represented hours. "
            "The ENS figures use block 1 with a one-hour duration.\n"
        )
    path.write_text(text, encoding="utf-8")


@dataclass
class ProfileBuild:
    profile: str
    output_root: Path
    capacity: pd.DataFrame
    country_thermal_availability: pd.DataFrame
    thermal_unit_maintenance: pd.DataFrame
    transmission_maintenance: pd.DataFrame
    ens: EnsTables
    runtime: pd.DataFrame
    transmission: pd.DataFrame
    transmission_type: pd.DataFrame
    capacity_stress: pd.DataFrame


def cache_inventory_matches(path: Path, current: pd.DataFrame) -> bool:
    """Reuse tables only for the same discovered runs and evaluation selection."""
    columns = (
        "dataset", "profile", "target_year", "family", "method", "guard",
        "run_name", "run_dir", "output_suffix", "mip_workflow", "evaluation_available",
        "table_schema_version",
    )
    try:
        previous = read_table(path)
        def identity(frame: pd.DataFrame) -> list[tuple[str, ...]]:
            selected = frame.loc[:, list(columns)].copy()
            selected["target_year"] = pd.to_numeric(
                selected["target_year"], errors="raise"
            ).astype("Int64")
            selected = selected.fillna("").astype(str)
            selected["run_dir"] = selected["run_dir"].map(
                lambda value: os.path.normcase(os.path.normpath(value))
            )
            return sorted(selected.itertuples(index=False, name=None))

        return identity(previous) == identity(current)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def build_profile(
    spec: DatasetSpec,
    profile: str,
    *,
    output_name: str,
    formats: Sequence[str],
    dpi: int,
    guards: Sequence[str],
    families: Sequence[str] = ("n128", "n256"),
    strict: bool,
    reuse_tables: bool,
    include_thermal_unit_maintenance: bool,
    include_transmission_maintenance: bool,
) -> ProfileBuild:
    log(f"[{spec.key}/{profile}] Discovering runs")
    records = discover_runs(spec, profile, guards=guards, families=families, strict=strict)
    if not records:
        raise RuntimeError(f"No modular runs found for {spec.key}/{profile}.")
    output_root = spec.root / output_name / profile
    figures_dir = output_root / "figures"
    tables_dir = output_root / "tables"
    output_root.mkdir(parents=True, exist_ok=True)

    inventory = pd.DataFrame([
        {
            **asdict(record),
            "run_dir": str(record.run_dir),
            "table_schema_version": TABLE_SCHEMA_VERSION,
            "mip_workflow": (
                "heuristic" if record.method == "heur"
                else "national-ed" if record.family == "ed"
                else spec.mip_workflow
            ),
        }
        for record in records
    ])
    inventory_path = tables_dir / "run_inventory.csv"
    if reuse_tables and not cache_inventory_matches(inventory_path, inventory):
        log(
            f"[{spec.key}/{profile}] Rebuilding tables: cached run inventory "
            "is missing, invalid, or differs from the selected runs/workflow"
        )
        reuse_tables = False

    core_paths = {
        "capacity": tables_dir / "relative_available_capacity_weekly.csv",
        "ens_weather": tables_dir / "ens_weather_country_week.csv",
        "ens_weekly": tables_dir / "ens_weekly_expected.csv",
        "ens_country": tables_dir / "ens_country_week_expected.csv",
        "ens_annual": tables_dir / "ens_annual_by_weather_year.csv",
        "ens_summary": tables_dir / "ens_annual_best_expected_worst.csv",
        "runtime": tables_dir / "runtime_comparison_without_n1.csv",
    }
    if reuse_tables and all(path.exists() for path in core_paths.values()):
        log(f"[{spec.key}/{profile}] Reusing capacity, ENS and runtime tables")
        capacity = read_table(core_paths["capacity"])
        ens = EnsTables(
            weather_country_week=read_table(core_paths["ens_weather"]),
            weekly_expected=read_table(core_paths["ens_weekly"]),
            country_week_expected=read_table(core_paths["ens_country"]),
            annual_by_weather_year=read_table(core_paths["ens_annual"]),
            annual_summary=read_table(core_paths["ens_summary"]),
        )
        runtime = read_table(core_paths["runtime"])
    else:
        log(f"[{spec.key}/{profile}] Reading capacity, ENS and runtime outputs")
        capacity = load_capacity_data(records)
        ens = load_ens_data(records)
        runtime = load_runtime_data(records)
        write_table(runtime, core_paths["runtime"])
    write_table(capacity, core_paths["capacity"])
    country_thermal_availability_path = (
        tables_dir / "country_relative_available_thermal_capacity_weekly.csv"
    )
    (tables_dir / "country_relative_thermal_reserve_weekly.csv").unlink(
        missing_ok=True
    )
    if reuse_tables and country_thermal_availability_path.exists():
        country_thermal_availability = read_table(country_thermal_availability_path)
    else:
        country_thermal_availability = load_country_thermal_availability_data(records)
        write_table(
            country_thermal_availability,
            country_thermal_availability_path,
        )
    thermal_unit_maintenance_path = (
        tables_dir / "thermal_unit_maintenance_events.csv"
    )
    if include_thermal_unit_maintenance:
        if reuse_tables and thermal_unit_maintenance_path.exists():
            thermal_unit_maintenance = read_table(thermal_unit_maintenance_path)
        else:
            thermal_unit_maintenance = load_thermal_unit_maintenance_events(records)
            write_table(
                thermal_unit_maintenance,
                thermal_unit_maintenance_path,
            )
    else:
        thermal_unit_maintenance = pd.DataFrame()
    transmission_maintenance_path = (
        tables_dir / "transmission_maintenance_events.csv"
    )
    if include_transmission_maintenance:
        if reuse_tables and transmission_maintenance_path.exists():
            transmission_maintenance = read_table(transmission_maintenance_path)
        else:
            transmission_maintenance = load_transmission_maintenance_events(records)
            write_table(
                transmission_maintenance,
                transmission_maintenance_path,
            )
    else:
        transmission_maintenance = pd.DataFrame()
    write_table(ens.weather_country_week, core_paths["ens_weather"])
    write_table(ens.weekly_expected, core_paths["ens_weekly"])
    write_table(ens.country_week_expected, core_paths["ens_country"])
    write_table(ens.annual_by_weather_year, core_paths["ens_annual"])
    write_table(ens.annual_summary, core_paths["ens_summary"])
    write_table(
        aggregate_country_ens_monthly(ens.country_week_expected),
        tables_dir / "ens_country_month_expected.csv",
    )

    transmission_paths = {
        "overall": tables_dir / "transmission_available_capacity_weekly.csv",
        "type": tables_dir / "transmission_available_capacity_by_type_weekly.csv",
    }
    if reuse_tables and all(path.exists() for path in transmission_paths.values()):
        log(f"[{spec.key}/{profile}] Reusing transmission tables")
        transmission = read_table(transmission_paths["overall"])
        transmission_type = read_table(transmission_paths["type"])
    else:
        log(f"[{spec.key}/{profile}] Reading transmission schedules ({spec.mip_workflow})")
        transmission, transmission_type = load_transmission_data(records)
        write_table(transmission, transmission_paths["overall"])
        write_table(transmission_type, transmission_paths["type"])

    capacity_stress_path = tables_dir / "ens_joint_capacity_stress_weekly.csv"
    capacity_stress = build_ens_joint_capacity_stress(
        capacity,
        transmission,
        ens.weekly_expected,
    )
    write_table(capacity_stress, capacity_stress_path)

    write_table(inventory, inventory_path)
    write_metric_definitions(tables_dir / "metric_definitions.txt", spec, profile)

    log(f"[{spec.key}/{profile}] Rendering publication figures")
    for guard in present_guards(
        ens.country_week_expected,
        country_thermal_availability,
    ):
        if spec.key != "actual2025":
            plot_country_ens_heatmaps(
                ens.country_week_expected,
                guard=guard,
                output_stem=figures_dir / f"country_ens_expected_{guard}",
                formats=formats,
                dpi=dpi,
            )
            plot_country_thermal_availability_heatmaps(
                country_thermal_availability,
                guard=guard,
                output_stem=(
                    figures_dir
                    / f"country_relative_available_thermal_capacity_{guard}"
                ),
                formats=formats,
                dpi=dpi,
            )

    log(f"[{spec.key}/{profile}] Done: {output_root}")
    return ProfileBuild(
        profile=profile,
        output_root=output_root,
        capacity=capacity,
        country_thermal_availability=country_thermal_availability,
        thermal_unit_maintenance=thermal_unit_maintenance,
        transmission_maintenance=transmission_maintenance,
        ens=ens,
        runtime=runtime,
        transmission=transmission,
        transmission_type=transmission_type,
        capacity_stress=capacity_stress,
    )


def combine_frames(builds: Sequence[ProfileBuild], attribute: str) -> pd.DataFrame:
    frames = [getattr(build, attribute) for build in builds]
    frames = [frame for frame in frames if not frame.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def render_cross_profile_figures(
    spec: DatasetSpec,
    builds: Sequence[ProfileBuild],
    *,
    output_name: str,
    formats: Sequence[str],
    dpi: int,
) -> Path:
    output_root = spec.root / output_name
    figures_dir = output_root / "figures"
    tables_dir = output_root / "tables"
    capacity = combine_frames(builds, "capacity")
    annual_weather = pd.concat(
        [build.ens.annual_by_weather_year for build in builds],
        ignore_index=True,
    )
    annual_summary = pd.concat(
        [build.ens.annual_summary for build in builds],
        ignore_index=True,
    )
    weekly_ens = pd.concat(
        [build.ens.weekly_expected for build in builds],
        ignore_index=True,
    )
    country_ens = pd.concat(
        [build.ens.country_week_expected for build in builds],
        ignore_index=True,
    )
    country_thermal_availability = combine_frames(
        builds,
        "country_thermal_availability",
    )
    runtime = combine_frames(builds, "runtime")
    transmission = combine_frames(builds, "transmission")
    transmission_type = combine_frames(builds, "transmission_type")
    capacity_stress = combine_frames(builds, "capacity_stress")

    # A single profile already has these tables in <profile>/tables.
    if len(builds) > 1:
        for filename, frame in (
            ("relative_available_capacity_weekly", capacity),
            ("ens_annual_by_weather_year", annual_weather),
            ("ens_annual_best_expected_worst", annual_summary),
            ("ens_weekly_expected", weekly_ens),
            ("ens_country_week_expected", country_ens),
            ("country_relative_available_thermal_capacity_weekly", country_thermal_availability),
            ("ens_country_month_expected", aggregate_country_ens_monthly(country_ens)),
            ("runtime_comparison_without_n1", runtime),
            ("transmission_available_capacity_weekly", transmission),
            ("transmission_available_capacity_by_type_weekly", transmission_type),
            ("ens_joint_capacity_stress_weekly", capacity_stress),
        ):
            write_table(frame, tables_dir / f"{filename}.csv")
        (tables_dir / "country_relative_thermal_reserve_weekly.csv").unlink(missing_ok=True)

    log(f"[{spec.key}] Rendering cross-horizon publication figures")
    if spec.key == "actual2025":
        plot_expected_weekly_ens(
            weekly_ens,
            guard=None,
            output_stem=figures_dir / "weekly_ens_expected",
            formats=formats,
            dpi=dpi,
        )
        for guard in present_guards(country_ens, country_thermal_availability):
            plot_country_ens_heatmaps(
                country_ens,
                guard=guard,
                output_stem=figures_dir / f"country_ens_expected_{guard}",
                formats=formats,
                dpi=dpi,
            )
            profiles = ordered_profiles(country_ens.loc[country_ens["guard"].eq(guard)]) if not country_ens.empty else []
            if len(profiles) > 1:
                for profile in profiles:
                    split_stem = figures_dir / f"country_ens_expected_{guard}_{PROFILE_FILE_LABELS[profile]}"
                    plot_country_ens_heatmaps(
                        country_ens, guard=guard, profile=profile, output_stem=split_stem,
                        formats=formats, dpi=dpi,
                    )
            plot_country_thermal_availability_heatmaps(
                country_thermal_availability,
                guard=guard,
                output_stem=(
                    figures_dir
                    / f"country_relative_available_thermal_capacity_{guard}"
                ),
                formats=formats,
                dpi=dpi,
            )
    else:
        for guard in present_guards(weekly_ens):
            plot_expected_weekly_ens(
                weekly_ens,
                guard=guard,
                output_stem=figures_dir / f"weekly_ens_expected_{guard}",
                formats=formats,
                dpi=dpi,
            )
    plot_runtime(
        runtime,
        output_stem=figures_dir / "runtime_comparison_without_n1",
        formats=formats,
        dpi=dpi,
    )
    if spec.key == "actual2025":
        plot_weekly_capacity(
            capacity,
            value_column="thermal_available_rel",
            guard=None,
            output_stem=figures_dir / "relative_available_thermal_capacity_weekly",
            formats=formats,
            dpi=dpi,
        )
        plot_weekly_capacity(
            capacity,
            value_column="dispatchable_available_rel",
            guard=None,
            output_stem=figures_dir / "relative_available_dispatchable_capacity_weekly",
            formats=formats,
            dpi=dpi,
        )
        plot_annual_ens_boxplot(
            annual_weather,
            guard=None,
            output_stem=figures_dir / "annual_ens_weather_year_distribution",
            formats=formats,
            dpi=dpi,
        )
    else:
        for guard in present_guards(capacity, annual_weather):
            plot_weekly_capacity(
                capacity,
                value_column="thermal_available_rel",
                guard=guard,
                output_stem=(
                    figures_dir
                    / f"relative_available_thermal_capacity_weekly_{guard}"
                ),
                formats=formats,
                dpi=dpi,
            )
            plot_weekly_capacity(
                capacity,
                value_column="dispatchable_available_rel",
                guard=guard,
                output_stem=(
                    figures_dir
                    / f"relative_available_dispatchable_capacity_weekly_{guard}"
                ),
                formats=formats,
                dpi=dpi,
            )
            plot_annual_ens_boxplot(
                annual_weather,
                guard=guard,
                output_stem=(
                    figures_dir / f"annual_ens_weather_year_distribution_{guard}"
                ),
                formats=formats,
                dpi=dpi,
            )

    if not transmission.empty:
        if transmission["method"].eq("mip").any():
            for guard in present_guards(transmission):
                plot_combined_weekly_metric(
                    transmission,
                    value_column="available_share",
                    guard=guard,
                    metric_kind="percent",
                    model_labels=("n128-MIP", "n256-MIP"),
                    percent_tick_step=0.02,
                    percent_padding=0.01,
                    percent_upper=1.005,
                    output_stem=figures_dir / f"relative_available_transmission_capacity_weekly_{guard}",
                    formats=formats,
                    dpi=dpi,
                )
        else:
            plot_transmission_overall(
                transmission,
                output_stem=figures_dir / "relative_available_transmission_capacity_weekly",
                formats=formats,
                dpi=dpi,
            )
    if spec.key == "actual2025":
        plot_ens_vs_joint_capacity_stress(
            capacity_stress,
            guard=None,
            output_stem=figures_dir / "ens_vs_joint_capacity_stress",
            formats=formats,
            dpi=dpi,
        )
    else:
        for guard in present_guards(capacity_stress):
            plot_ens_vs_joint_capacity_stress(
                capacity_stress,
                guard=guard,
                output_stem=(
                    figures_dir / f"ens_vs_joint_capacity_stress_{guard}"
                ),
                formats=formats,
                dpi=dpi,
            )
    log(f"[{spec.key}] Done: {output_root}")
    return output_root


def require_combined_study_years(frame: pd.DataFrame, metric_name: str) -> None:
    present_years = set(
        pd.to_numeric(frame["target_year"], errors="coerce").dropna().astype(int)
    )
    missing_years = set(COMBINED_STUDY_YEARS) - present_years
    if missing_years:
        raise ValueError(
            f"Cannot render combined {metric_name}; missing years: "
            + ", ".join(map(str, sorted(missing_years)))
        )


def expand_guard_invariant_transmission(data: pd.DataFrame) -> pd.DataFrame:
    """Replicate fixed-TMS transmission availability across export-limit facets."""
    if data.empty:
        return data.copy()
    if data["method"].eq("mip").any():
        result = data.copy()
        result["source_guard"] = result["guard"]
        result["export_limit_dependence"] = np.where(
            result["method"].eq("mip"), "optimized_per_guard", "evaluated_heuristic"
        )
        return result
    key_columns = [
        "dataset",
        "profile",
        "target_year",
        "family",
        "method",
        "model_label",
        "week",
    ]
    value_columns = [
        "full_capacity_mw",
        "available_capacity_mw",
        "unavailable_capacity_mw",
        "available_share",
    ]
    missing = set(key_columns + value_columns) - set(data.columns)
    if missing:
        raise ValueError(
            "Transmission table is missing columns: " + ", ".join(sorted(missing))
        )
    for value_column in value_columns:
        conflicts = data.groupby(key_columns, dropna=False)[value_column].nunique(
            dropna=False
        )
        if (conflicts > 1).any():
            raise ValueError(
                "Fixed-TMS transmission availability differs between export-limit "
                f"records for {value_column}."
            )
    base = (
        data.sort_values("guard" if "guard" in data.columns else key_columns[0])
        .drop_duplicates(key_columns)
        .copy()
    )
    base["source_guard"] = base.get("guard", "not_available")
    copies: list[pd.DataFrame] = []
    for guard, guard_label in GUARD_LABELS.items():
        copy = base.copy()
        copy["guard"] = guard
        copy["guard_label"] = guard_label
        copy["export_limit_dependence"] = "none_fixed_heuristic_tms"
        copies.append(copy)
    return pd.concat(copies, ignore_index=True)


def render_combined_system_figures(
    builds: Sequence[ProfileBuild],
    *,
    formats: Sequence[str],
    dpi: int,
) -> Path:
    capacity = combine_frames(builds, "capacity")
    weekly_ens = pd.concat(
        [build.ens.weekly_expected for build in builds],
        ignore_index=True,
    )
    annual_ens = pd.concat(
        [build.ens.annual_by_weather_year for build in builds],
        ignore_index=True,
    )
    country_ens = pd.concat(
        [build.ens.country_week_expected for build in builds],
        ignore_index=True,
    )
    transmission = expand_guard_invariant_transmission(
        combine_frames(builds, "transmission")
    )
    for frame, metric_name in (
        (capacity, "available capacity"),
        (weekly_ens, "weekly ENS"),
        (annual_ens, "annual ENS"),
        (country_ens, "country ENS"),
        (transmission, "available transmission capacity"),
    ):
        require_combined_study_years(frame, metric_name)

    output_root = figure_base() / "base_figures"
    output_root.mkdir(parents=True, exist_ok=True)
    suffix = "2025_2030_2040"
    write_table(
        weekly_ens,
        output_root / f"weekly_ens_expected_{suffix}.csv",
    )
    write_table(
        annual_ens,
        output_root / f"ens_annual_by_weather_year_{suffix}.csv",
    )
    write_table(
        capacity,
        output_root / f"relative_available_capacity_weekly_{suffix}.csv",
    )
    write_table(
        transmission,
        output_root / f"transmission_available_capacity_weekly_{suffix}.csv",
    )

    for guard in present_guards(
        weekly_ens,
        annual_ens,
        country_ens,
        capacity,
        transmission,
    ):
        guard_country_ens = country_ens[country_ens["guard"].eq(guard)].copy()
        for profile in PROFILE_ORDER:
            profile_country_ens = guard_country_ens[
                guard_country_ens["profile"].eq(profile)
            ].copy()
            if profile_country_ens.empty:
                continue
            for method, method_token in (("mip", ""), ("heur", "heur_")):
                method_country_ens = profile_country_ens[
                    profile_country_ens["method"].eq(method)
                ].copy()
                if method_country_ens.empty:
                    continue
                country_ens_stem = (
                    output_root
                    / (
                        f"country_ens_expected_{method_token}{guard}_"
                        f"{PROFILE_FILE_LABELS[profile]}_{suffix}"
                    )
                )
                write_table(
                    aggregate_country_ens_monthly(method_country_ens),
                    country_ens_stem.with_suffix(".csv"),
                )
                remove_figure_variants(country_ens_stem)
                plot_country_ens_heatmaps(
                    method_country_ens,
                    guard=guard,
                    profile=profile,
                    output_stem=country_ens_stem,
                    formats=formats,
                    dpi=dpi,
                )
        guard_frames = (
            (weekly_ens[weekly_ens["guard"].eq(guard)], "weekly ENS"),
            (annual_ens[annual_ens["guard"].eq(guard)], "annual ENS"),
            (guard_country_ens, "country ENS"),
            (capacity[capacity["guard"].eq(guard)], "available capacity"),
            (
                transmission[transmission["guard"].eq(guard)],
                "available transmission capacity",
            ),
        )
        for frame, metric_name in guard_frames:
            require_combined_study_years(
                frame,
                f"{metric_name} ({GUARD_FACET_LABELS[guard]})",
            )

        plot_combined_weekly_metric(
            weekly_ens,
            value_column="expected_ens_gwh_week",
            guard=guard,
            metric_kind="ens",
            share_y_by_profile=True,
            output_stem=output_root / f"weekly_ens_expected_{guard}_{suffix}",
            formats=formats,
            dpi=dpi,
        )
        plot_combined_annual_ens_boxplot(
            annual_ens,
            guard=guard,
            output_stem=(
                output_root
                / f"annual_ens_weather_year_distribution_{guard}_{suffix}"
            ),
            formats=formats,
            dpi=dpi,
        )
        for value_column, output_name in (
            (
                "thermal_available_rel",
                "relative_available_thermal_capacity_weekly",
            ),
            (
                "dispatchable_available_rel",
                "relative_available_dispatchable_capacity_weekly",
            ),
        ):
            plot_combined_weekly_metric(
                capacity,
                value_column=value_column,
                guard=guard,
                metric_kind="percent",
                show_markers=True,
                output_stem=output_root / f"{output_name}_{guard}_{suffix}",
                formats=formats,
                dpi=dpi,
            )
        optimized_tms = transmission["method"].eq("mip").any()
        transmission_labels = (
            ("n128-MIP", "n256-MIP")
            if optimized_tms else ("n128-Heur", "n256-Heur")
        )
        plot_combined_weekly_metric(
            transmission,
            value_column="available_share",
            guard=guard,
            metric_kind="percent",
            model_labels=transmission_labels,
            percent_tick_step=0.02,
            percent_padding=0.01,
            percent_upper=1.005,
            output_stem=(
                output_root
                / f"relative_available_transmission_capacity_weekly_{guard}_{suffix}"
            ),
            formats=formats,
            dpi=dpi,
        )
    (output_root / f"combined_system_figures_{suffix}.txt").write_text(
        "Combined figures contain columns for 2025, 2030, and 2040 and rows "
        "for each maintenance-year horizon. Export-limit and no-export-limit "
        "cases are written to separate figure files.\n"
        "Weekly ENS uses one y scale per maintenance-year horizon; the other "
        "combined figures use one shared y scale.\n"
        + (
            "Transmission availability shows only n128-MIP and n256-MIP. "
            "The combined transmission panel displays the final optimized schedules; "
            "heuristic schedules remain available in the source tables.\n"
            if transmission["method"].eq("mip").any()
            else "Transmission availability is guard-invariant because TMS is fixed "
            "from the heuristic; identical values are shown in both export-limit files.\n"
        ),
        encoding="utf-8",
    )
    log(f"[combined] Done: system figures in {output_root}")
    return output_root


def render_combined_runtime_figure(
    builds: Sequence[ProfileBuild],
    *,
    formats: Sequence[str],
    dpi: int,
) -> Path | None:
    runtime = combine_frames(builds, "runtime")
    if runtime.empty:
        return None
    present_years = set(
        pd.to_numeric(runtime["target_year"], errors="coerce").dropna().astype(int)
    )
    missing_years = set(COMBINED_STUDY_YEARS) - present_years
    if missing_years:
        log(
            "[combined] Skipping integrated runtime figure; missing years: "
            + ", ".join(map(str, sorted(missing_years)))
        )
        return None

    runtime = runtime[
        pd.to_numeric(runtime["target_year"], errors="coerce").isin(
            COMBINED_STUDY_YEARS
        )
    ].copy()
    output_root = figure_base() / "base_figures"
    suffix = "2025_2030_2040"
    unsplit_stem = output_root / f"runtime_comparison_without_n1_{suffix}"
    write_table(runtime, unsplit_stem.with_suffix(".csv"))
    for guard in present_guards(runtime):
        guard_runtime = runtime[runtime["guard"].eq(guard)].copy()
        require_combined_study_years(
            guard_runtime,
            f"runtime ({GUARD_FACET_LABELS[guard]})",
        )
        output_stem = (
            output_root / f"runtime_comparison_without_n1_{guard}_{suffix}"
        )
        write_table(guard_runtime, output_stem.with_suffix(".csv"))
        plot_runtime(
            runtime,
            guard=guard,
            output_stem=output_stem,
            formats=formats,
            dpi=dpi,
        )
        log(f"[combined] Done: {output_stem}")
    return output_root


def filename_token(value: object) -> str:
    return (
        str(value)
        .strip()
        .lower()
        .replace("+", "_")
        .replace("-", "_")
        .replace(" ", "_")
    )


def country_panel_rows(events: pd.DataFrame, case: tuple[int, str, str] | None) -> pd.DataFrame:
    """Select a manuscript panel after saving the complete event tables."""
    if case is None:
        return events
    year, country, model = case
    selected = events.loc[events.target_year.eq(year) & events.country.eq(country) & events.model_label.eq(model)]
    if selected.empty:
        raise ValueError(f"No maintenance events for {country}, {year}, {model}")
    return selected


def render_thermal_unit_maintenance_gantt_figures(
    builds: Sequence[ProfileBuild],
    *,
    formats: Sequence[str],
    dpi: int,
    resume: bool = False,
    case: tuple[int, str, str] | None = None,
) -> Path:
    events = combine_frames(builds, "thermal_unit_maintenance")
    if events.empty:
        raise RuntimeError("No thermal-unit maintenance events were loaded.")
    events = events[events["method"].eq("mip")].copy()
    output_root = figure_base() / "base_figures" / "thermal_unit_maintenance_gantt"
    year_suffix = "_".join(
        str(int(year)) for year in sorted(events["target_year"].unique())
    )
    write_table(
        events,
        output_root / f"thermal_unit_maintenance_events_{year_suffix}.csv",
    )
    group_columns = ("target_year", "guard", "model_label", "country")
    grouped = list(country_panel_rows(events, case).groupby(list(group_columns), sort=True, dropna=False))
    total = len(grouped)
    skipped = 0
    for index, (keys, panel) in enumerate(grouped, start=1):
        target_year, guard, model_label, country = keys
        profiles = set(panel["profile"].astype(str))
        missing_profiles = {build.profile for build in builds} - profiles
        if missing_profiles:
            raise ValueError(
                "Missing thermal-unit Gantt profile(s) for "
                f"{target_year}/{guard}/{model_label}/{country}: "
                + ", ".join(sorted(missing_profiles))
            )
        model_token = filename_token(model_label)
        country_token = filename_token(country)
        output_stem = (
            output_root
            / str(int(target_year))
            / str(guard)
            / model_token
            / (
                f"thermal_unit_maintenance_gantt_{country_token}_"
                f"{int(target_year)}_{guard}_{model_token}"
            )
        )
        output_paths = [output_stem.with_suffix(f".{extension}") for extension in formats]
        if resume and all(path.exists() and path.stat().st_size > 0 for path in output_paths):
            skipped += 1
            continue
        for attempt in range(1, 4):
            remove_figure_variants(output_stem)
            try:
                plot_thermal_unit_maintenance_gantt(
                    panel,
                    output_stem=output_stem,
                    formats=formats,
                    dpi=dpi,
                )
                break
            except OSError as error:
                plt.close("all")
                if attempt == 3:
                    raise
                delay_seconds = 5 * attempt
                log(
                    f"[unit-gantt] Write failed ({error}); retrying in "
                    f"{delay_seconds}s ({attempt}/3)."
                )
                time.sleep(delay_seconds)
        if index == 1 or index % 25 == 0 or index == total:
            log(f"[unit-gantt] Rendered {index}/{total}: {output_stem}")
    log(f"[unit-gantt] Done: {output_root} (skipped existing: {skipped})")
    return output_root


def render_country_transmission_maintenance_figures(
    builds: Sequence[ProfileBuild],
    *,
    formats: Sequence[str],
    dpi: int,
    resume: bool = False,
    case: tuple[int, str, str] | None = None,
) -> Path:
    events = combine_frames(builds, "transmission_maintenance")
    if events.empty:
        raise RuntimeError("No corridor-level transmission maintenance events loaded.")
    events = events[
        events["method"].eq("mip") & events["family"].isin(("n128", "n256"))
    ].copy()
    weekly = build_country_transmission_maintenance_weekly(events)
    output_root = figure_base() / "base_figures" / "transmission_maintenance_country"
    year_suffix = "_".join(
        str(int(year)) for year in sorted(events["target_year"].unique())
    )
    write_table(
        events,
        output_root / f"transmission_maintenance_events_{year_suffix}.csv",
    )
    write_table(
        weekly,
        output_root / f"transmission_maintenance_country_weekly_{year_suffix}.csv",
    )
    group_columns = ("target_year", "guard", "model_label", "country")
    grouped = list(country_panel_rows(events, case).groupby(list(group_columns), sort=True, dropna=False))
    total = len(grouped)
    skipped = 0
    for index, (keys, panel) in enumerate(grouped, start=1):
        target_year, guard, model_label, country = keys
        profiles = set(panel["profile"].astype(str))
        missing_profiles = {build.profile for build in builds} - profiles
        if missing_profiles:
            raise ValueError(
                "Missing country TMS profile(s) for "
                f"{target_year}/{guard}/{model_label}/{country}: "
                + ", ".join(sorted(missing_profiles))
            )
        model_token = filename_token(model_label)
        country_token = filename_token(country)
        hierarchy = Path(str(int(target_year))) / str(guard) / model_token
        heatmap_stem = (
            output_root
            / "corridor_heatmaps"
            / hierarchy
            / (
                f"tms_corridor_heatmap_{country_token}_{int(target_year)}_"
                f"{guard}_{model_token}"
            )
        )
        capacity_stem = (
            output_root
            / "unavailable_capacity"
            / hierarchy
            / (
                f"tms_unavailable_capacity_{country_token}_{int(target_year)}_"
                f"{guard}_{model_token}"
            )
        )
        stems = (heatmap_stem, capacity_stem)
        output_paths = [
            stem.with_suffix(f".{extension}")
            for stem in stems
            for extension in formats
        ]
        if resume and all(
            path.exists() and path.stat().st_size > 0 for path in output_paths
        ):
            skipped += 1
            continue
        weekly_panel = weekly[
            weekly["target_year"].eq(target_year)
            & weekly["guard"].eq(guard)
            & weekly["model_label"].eq(model_label)
            & weekly["country"].eq(country)
        ].copy()
        for attempt in range(1, 4):
            for stem in stems:
                remove_figure_variants(stem)
            try:
                plot_country_tms_corridor_heatmap(
                    panel,
                    output_stem=heatmap_stem,
                    formats=formats,
                    dpi=dpi,
                )
                plot_country_tms_unavailable_capacity(
                    weekly_panel,
                    output_stem=capacity_stem,
                    formats=formats,
                    dpi=dpi,
                )
                break
            except OSError as error:
                plt.close("all")
                if attempt == 3:
                    raise
                delay_seconds = 5 * attempt
                log(
                    f"[country-tms] Write failed ({error}); retrying in "
                    f"{delay_seconds}s ({attempt}/3)."
                )
                time.sleep(delay_seconds)
        if index == 1 or index % 20 == 0 or index == total:
            log(f"[country-tms] Rendered {index}/{total}: {country}/{model_label}")
    log(f"[country-tms] Done: {output_root} (skipped existing: {skipped})")
    return output_root


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mip-workflow", choices=MIP_WORKFLOWS,
        default=os.environ.get(MIP_WORKFLOW_ENV, DEFAULT_MIP_WORKFLOW),
        help=(
            "Use paper-cost for SA, Benders GMS and local-search TMS. Earlier ENS workflows include gms-tms, "
            "the reverse sequence (sequential), or a single fixed-TMS MIP "
            "(fixedtms). The environment can override the workflow default."
        ),
    )
    parser.add_argument(
        "--dataset",
        choices=("all", "tyndp2024", "actual2025"),
        default="all",
        help="Dataset to render (default: all).",
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=("jan_dec", "w17_w16"),
        default=("w17_w16",),
        help="Maintenance-year profiles to render.",
    )
    parser.add_argument(
        "--guards",
        nargs="+",
        choices=tuple(GUARD_LABELS),
        default=("eg",),
        help="Export-guard variants to discover and render (default: eg).",
    )
    parser.add_argument(
        "--families",
        nargs="+",
        choices=("n128", "n256", "ed"),
        default=("n128", "n256"),
        help="Network families to include; use n128 n256 for the maintenance paper.",
    )
    parser.add_argument(
        "--output-name",
        default=None,
        help="Optional subdirectory below the dataset; gms-tms writes directly by default.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=("pdf", "svg"),
        default=("pdf", "svg"),
        help="Figure formats to write (default: PDF and SVG).",
    )
    parser.add_argument("--dpi", type=int, default=220, help="Resolution of rasterized figure elements.")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Warn and continue when a modular run output is missing.",
    )
    parser.add_argument(
        "--reuse-tables",
        action="store_true",
        help="Reuse existing publication CSV tables and only rerender figures.",
    )
    parser.add_argument(
        "--thermal-unit-gantt",
        action="store_true",
        help=(
            "Render country-level MIP unit-maintenance Gantt charts for the selected "
            "maintenance-year profiles."
        ),
    )
    parser.add_argument(
        "--resume-thermal-unit-gantt",
        action="store_true",
        help="Skip complete thermal-unit Gantt PDF/SVG pairs and resume missing files.",
    )
    parser.add_argument(
        "--country-tms",
        action="store_true",
        help=(
            "Render national corridor heatmaps and unavailable-capacity plots "
            "for MIP transmission-maintenance schedules."
        ),
    )
    parser.add_argument(
        "--resume-country-tms",
        action="store_true",
        help="Skip complete country-level TMS PDF/SVG sets and resume missing files.",
    )
    parser.add_argument("--paper-country-panels", action="store_true",
                        help="Render the Greek 2030 unit Gantt and Irish 2040 corridor panels for n256.")
    args = parser.parse_args(argv)
    if args.paper_country_panels:
        args.thermal_unit_gantt = args.country_tms = True
    return args


def main() -> int:
    args = parse_args()
    os.environ[MIP_WORKFLOW_ENV] = args.mip_workflow
    if args.output_name is None:
        args.output_name = "." if args.mip_workflow in {"paper-cost", "gms-tms"} else f"{args.mip_workflow}_comparison"
    configure_matplotlib()
    specs = dataset_specs()
    selected = specs.values() if args.dataset == "all" else (specs[args.dataset],)
    outputs: list[Path] = []
    all_builds: list[ProfileBuild] = []
    for spec in selected:
        builds: list[ProfileBuild] = []
        for profile in args.profiles:
            build = build_profile(
                spec,
                profile,
                output_name=args.output_name,
                formats=args.formats,
                dpi=args.dpi,
                guards=args.guards,
                families=args.families,
                strict=not args.allow_missing,
                reuse_tables=args.reuse_tables,
                include_thermal_unit_maintenance=args.thermal_unit_gantt,
                include_transmission_maintenance=args.country_tms,
            )
            builds.append(build)
            all_builds.append(build)
            outputs.append(build.output_root)
        outputs.append(
            render_cross_profile_figures(
                spec,
                builds,
                output_name=args.output_name,
                formats=args.formats,
                dpi=args.dpi,
            )
        )
    if args.dataset == "all":
        outputs.append(
            render_combined_system_figures(
                all_builds,
                formats=args.formats,
                dpi=args.dpi,
            )
        )
        combined_output = render_combined_runtime_figure(
            all_builds,
            formats=args.formats,
            dpi=args.dpi,
        )
        if combined_output is not None:
            outputs.append(combined_output)
    if args.thermal_unit_gantt:
        outputs.append(
            render_thermal_unit_maintenance_gantt_figures(
                all_builds,
                formats=args.formats,
                dpi=args.dpi,
                resume=args.resume_thermal_unit_gantt,
                case=(2030, "GR", "n256-MIP") if args.paper_country_panels else None,
            )
        )
    if args.country_tms:
        outputs.append(
            render_country_transmission_maintenance_figures(
                all_builds,
                formats=args.formats,
                dpi=args.dpi,
                resume=args.resume_country_tms,
                case=(2040, "IE", "n256-MIP") if args.paper_country_panels else None,
            )
        )
    log("Generated output directories:")
    for output in outputs:
        log(f"  {output}")
    return 0


if __name__ == "__main__":
    main()
