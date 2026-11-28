"""Numerical publication tables independent of figure rendering.

ENS energy uses one hour per modeled snapshot, not 168 hours per week.
Calendar alignment is separate from the zero-based optimization-week index.
Historical and modeled availability must use matching asset/country scopes."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
import pandas as pd

from .publication_data import (
    RunRecord,
    add_metadata,
    aggregate_country_labels,
    metadata_columns,
    numeric,
    output_file,
    parse_timestamp,
    phase_value,
    read_semicolon,
    sequential_prerequisite_run,
)
from .publication_style import (
    COUNTRY_DISPLAY_AGGREGATION,
    ENS_RUN_METADATA_COLUMNS,
    ENS_SNAPSHOT_DURATION_H,
    MONTH_LABELS,
    MW_PER_GW,
    PROFILE_START_WEEKS,
    TMS_CLASS_ORDER,
    WEEKS,
)


def system_capacity_weekly(record: RunRecord) -> pd.DataFrame:
    """Aggregate evaluated country-level capacity outputs to system weeks."""
    system = read_semicolon(
        output_file(record, "system_optimal"),
        required=(
            "country",
            "week",
            "avail_therm_mw",
            "avail_hydro_stor_mw",
            "avail_other_nonres_mw",
        ),
        optional=("expected_load_mw", "mean_weekly_load_mw"),
    )
    system = numeric(
        system,
        (
            "week",
            "avail_therm_mw",
            "avail_hydro_stor_mw",
            "avail_other_nonres_mw",
            "expected_load_mw",
            "mean_weekly_load_mw",
        ),
    )
    aggregations: dict[str, tuple[str, str]] = {
        "thermal_available_mw": ("avail_therm_mw", "sum"),
        "hydro_storage_available_mw": ("avail_hydro_stor_mw", "sum"),
        "other_nonres_available_mw": ("avail_other_nonres_mw", "sum"),
    }
    if "expected_load_mw" in system.columns:
        aggregations["expected_load_mw"] = ("expected_load_mw", "sum")
    elif "mean_weekly_load_mw" in system.columns:
        aggregations["expected_load_mw"] = ("mean_weekly_load_mw", "sum")
    return (
        system.groupby("week", as_index=False)
        .agg(**aggregations)
        .sort_values("week")
    )


def thermal_schedule_availability(record: RunRecord) -> pd.DataFrame:
    """Reconstruct country-week thermal availability from a fixed schedule."""
    suffix = "heuristic" if record.method == "heur" else record.output_suffix
    units_path = record.run_dir / f"maint_units_{suffix}.csv"
    units = read_semicolon(
        units_path,
        required=(
            "unit_id",
            "installed_capacity",
            "country",
            "week_start",
            "revision_dur",
        ),
    ).rename(columns={"installed_capacity": "installed_capacity_mw"})
    units = numeric(
        units,
        ("installed_capacity_mw", "week_start", "revision_dur"),
    ).dropna(
        subset=(
            "unit_id",
            "installed_capacity_mw",
            "country",
            "week_start",
            "revision_dur",
        )
    )
    units["country"] = (
        units["country"]
        .astype(str)
        .str.strip()
        .str.upper()
        .replace(COUNTRY_DISPLAY_AGGREGATION)
    )
    units["week_start"] = units["week_start"].astype(int)
    units["revision_dur"] = units["revision_dur"].astype(int)
    expanded = units.loc[units.index.repeat(units["revision_dur"])].copy()
    expanded["week"] = expanded["week_start"] + expanded.groupby(
        level=0
    ).cumcount()
    expanded = expanded[expanded["week"].isin(WEEKS)]
    unavailable = (
        expanded.groupby(["country", "unit_id", "week"], as_index=False)
        .agg(unavailable_capacity_mw=("installed_capacity_mw", "max"))
        .groupby(["country", "week"], as_index=False)
        .agg(thermal_unavailable_mw=("unavailable_capacity_mw", "sum"))
    )

    groups = read_semicolon(
        record.run_dir / "opf_thermal_groups.csv",
        required=("country", "cap_total_mw"),
    )
    groups = numeric(groups, ("cap_total_mw",))
    groups = aggregate_country_labels(groups)
    installed = (
        groups.groupby("country", as_index=False, dropna=False)
        .agg(thermal_installed_mw=("cap_total_mw", "sum"))
    )
    grid = installed.merge(pd.DataFrame({"week": WEEKS}), how="cross")
    grid = grid.merge(
        unavailable,
        on=["country", "week"],
        how="left",
        validate="one_to_one",
    )
    grid["thermal_unavailable_mw"] = grid["thermal_unavailable_mw"].fillna(0.0)
    grid["thermal_available_mw"] = (
        grid["thermal_installed_mw"] - grid["thermal_unavailable_mw"]
    ).clip(lower=0.0)
    grid["thermal_available_rel"] = np.where(
        grid["thermal_installed_mw"] > 0,
        grid["thermal_available_mw"] / grid["thermal_installed_mw"],
        np.nan,
    )
    return grid


def load_capacity_data(records: Sequence[RunRecord]) -> pd.DataFrame:
    """Read weekly thermal capacities and attach the network, year and schedule identity."""
    rows: list[pd.DataFrame] = []
    support_records = {
        (record.target_year, record.family, record.guard): record
        for record in records
        if record.method == "mip" and record.evaluation_available
    }
    for record in records:
        if record.evaluation_available:
            weekly = system_capacity_weekly(record)
        else:
            thermal = thermal_schedule_availability(record)
            weekly = (
                thermal.groupby("week", as_index=False)
                .agg(thermal_available_mw=("thermal_available_mw", "sum"))
                .sort_values("week")
            )
            support = support_records.get(
                (record.target_year, record.family, record.guard)
            )
            if support is None:
                weekly["hydro_storage_available_mw"] = np.nan
                weekly["other_nonres_available_mw"] = np.nan
                weekly["expected_load_mw"] = np.nan
            else:
                support_weekly = system_capacity_weekly(support).drop(
                    columns="thermal_available_mw"
                )
                weekly = weekly.merge(
                    support_weekly,
                    on="week",
                    how="left",
                    validate="one_to_one",
                )
        thermal_groups = read_semicolon(
            record.run_dir / "opf_thermal_groups.csv",
            required=("cap_total_mw",),
        )
        thermal_groups = numeric(thermal_groups, ("cap_total_mw",))
        thermal_installed = float(thermal_groups["cap_total_mw"].sum(min_count=1))

        hydro_reference = float(weekly["hydro_storage_available_mw"].max())
        other_nonres_reference = float(weekly["other_nonres_available_mw"].max())
        dispatchable_installed = (
            thermal_installed + hydro_reference + other_nonres_reference
        )
        weekly["dispatchable_available_mw"] = (
            weekly["thermal_available_mw"]
            + weekly["hydro_storage_available_mw"]
            + weekly["other_nonres_available_mw"]
        )
        weekly["thermal_installed_mw"] = thermal_installed
        weekly["hydro_storage_reference_mw"] = hydro_reference
        weekly["other_nonres_reference_mw"] = other_nonres_reference
        weekly["dispatchable_installed_mw"] = dispatchable_installed
        weekly["thermal_available_rel"] = (
            weekly["thermal_available_mw"] / thermal_installed
        )
        weekly["dispatchable_available_rel"] = (
            weekly["dispatchable_available_mw"] / dispatchable_installed
        )
        rows.append(add_metadata(weekly, record))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def load_country_thermal_availability_data(
    records: Sequence[RunRecord],
) -> pd.DataFrame:
    """Read country-week thermal availability relative to installed capacity."""
    rows: list[pd.DataFrame] = []
    for record in records:
        if record.evaluation_available:
            system = read_semicolon(
                output_file(record, "system_optimal"),
                required=("country", "week", "avail_therm_mw"),
            )
            system = numeric(system, ("week", "avail_therm_mw"))
            system = aggregate_country_labels(system)
            system = (
                system.groupby(["country", "week"], as_index=False, dropna=False)
                .agg(thermal_available_mw=("avail_therm_mw", "sum"))
            )
            thermal_groups = read_semicolon(
                record.run_dir / "opf_thermal_groups.csv",
                required=("country", "cap_total_mw"),
            )
            thermal_groups = numeric(thermal_groups, ("cap_total_mw",))
            thermal_groups = aggregate_country_labels(thermal_groups)
            installed = (
                thermal_groups.groupby("country", as_index=False, dropna=False)
                .agg(thermal_installed_mw=("cap_total_mw", "sum"))
            )
            system = system.merge(
                installed,
                on="country",
                how="left",
                validate="many_to_one",
            )
        else:
            system = thermal_schedule_availability(record)
        system["thermal_available_rel"] = np.where(
            system["thermal_installed_mw"] > 0,
            system["thermal_available_mw"] / system["thermal_installed_mw"],
            np.nan,
        )
        system["thermal_available_rel"] = system["thermal_available_rel"].clip(
            lower=0.0,
            upper=1.0,
        )
        rows.append(add_metadata(system, record))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def thermal_unit_display_label(row: pd.Series) -> str:
    """Return a compact, stable label for a disaggregated thermal unit."""
    unit_token = str(row["unit_id"]).rsplit("|", maxsplit=1)[-1]
    capacity = float(row["installed_capacity_mw"])
    capacity_label = (
        f"{capacity:.0f}" if math.isclose(capacity, round(capacity), abs_tol=1.0e-6)
        else f"{capacity:.1f}"
    )
    return (
        f"{row['source_country']}-{unit_token} | "
        f"{row['fuel']} {row['tech']} | {capacity_label} MW"
    )


def load_thermal_unit_maintenance_events(
    records: Sequence[RunRecord],
) -> pd.DataFrame:
    """Load validated unit-level MIP maintenance events without weekly expansion."""
    rows: list[pd.DataFrame] = []
    for record in records:
        if record.method != "mip":
            continue
        events = read_semicolon(
            output_file(record, "maint_units"),
            required=(
                "unit_id",
                "fuel",
                "tech",
                "installed_capacity",
                "country",
                "week_start",
                "revision_type",
                "revision_dur",
            ),
            optional=("group_id", "chp_flag", "bus"),
        ).rename(columns={"installed_capacity": "installed_capacity_mw"})
        events = numeric(
            events,
            ("installed_capacity_mw", "week_start", "revision_dur", "chp_flag"),
        )
        events["source_country"] = (
            events["country"].astype(str).str.strip().str.upper()
        )
        events["country"] = events["source_country"].replace(
            COUNTRY_DISPLAY_AGGREGATION
        )
        events["fuel"] = events["fuel"].astype(str).str.strip().str.upper()
        events["tech"] = events["tech"].astype(str).str.strip().str.upper()
        events["unit_id"] = events["unit_id"].astype(str).str.strip()
        events = events.dropna(
            subset=("installed_capacity_mw", "week_start", "revision_dur")
        ).copy()
        # CEP exports retain candidate units with zero installed expansion. They
        # carry no maintenance capacity and must not appear as physical units.
        events = events.loc[events["installed_capacity_mw"].ne(0)].copy()
        events["week_start"] = events["week_start"].astype(int)
        events["revision_dur"] = events["revision_dur"].astype(int)
        events["week_end"] = events["week_start"] + events["revision_dur"] - 1
        invalid = events[
            (events["unit_id"] == "")
            | (events["source_country"] == "")
            | (events["installed_capacity_mw"] < 0)
            | (events["revision_dur"] <= 0)
            | (events["week_start"] < WEEKS[0])
            | (events["week_end"] > WEEKS[-1])
        ]
        if not invalid.empty:
            raise ValueError(
                "Invalid unit-level thermal maintenance event in "
                f"{output_file(record, 'maint_units')}."
            )
        events["unit_label"] = events.apply(thermal_unit_display_label, axis=1)
        rows.append(add_metadata(events, record))
    if not rows:
        return pd.DataFrame()
    return (
        pd.concat(rows, ignore_index=True)
        .sort_values(
            [
                "target_year",
                "guard",
                "model_label",
                "profile",
                "country",
                "fuel",
                "tech",
                "unit_id",
            ]
        )
        .reset_index(drop=True)
    )


def load_transmission_maintenance_events(
    records: Sequence[RunRecord],
) -> pd.DataFrame:
    """Load corridor-level AC and DC maintenance events for national plots."""
    rows: list[pd.DataFrame] = []
    for record in records:
        if record.method != "mip" or record.family not in {"n128", "n256"}:
            continue
        ac = read_semicolon(
            output_file(record, "maint_ac_corridors"),
            required=(
                "corridor_id",
                "country_from",
                "country_to",
                "week_start",
                "active_n",
                "event_dur_weeks",
                "n_parallel_total",
                "cap_total_mw",
                "maintained_capacity_mw",
                "maintained_capacity_share",
            ),
        ).rename(
            columns={
                "corridor_id": "element_id",
                "n_parallel_total": "parallel_total",
                "cap_total_mw": "installed_capacity_mw",
            }
        )
        ac["element_type"] = "AC"
        dc = read_semicolon(
            output_file(record, "maint_dc_links"),
            required=(
                "dc_id",
                "country_from",
                "country_to",
                "week_start",
                "active_n",
                "event_dur_weeks",
                "n_poles_total",
                "pmax_total_mw",
                "maintained_capacity_mw",
                "maintained_capacity_share",
            ),
        ).rename(
            columns={
                "dc_id": "element_id",
                "n_poles_total": "parallel_total",
                "pmax_total_mw": "installed_capacity_mw",
            }
        )
        dc["element_type"] = "DC"
        events = pd.concat((ac, dc), ignore_index=True)
        events = numeric(
            events,
            (
                "week_start",
                "active_n",
                "event_dur_weeks",
                "parallel_total",
                "installed_capacity_mw",
                "maintained_capacity_mw",
                "maintained_capacity_share",
            ),
        ).dropna(
            subset=(
                "element_id",
                "country_from",
                "country_to",
                "week_start",
                "event_dur_weeks",
                "installed_capacity_mw",
                "maintained_capacity_mw",
            )
        )
        events["element_id"] = events["element_id"].astype(str).str.strip()
        for column in ("country_from", "country_to"):
            events[column] = (
                events[column]
                .astype(str)
                .str.strip()
                .str.upper()
                .replace(COUNTRY_DISPLAY_AGGREGATION)
            )
        events["week_start"] = events["week_start"].astype(int)
        events["event_dur_weeks"] = events["event_dur_weeks"].astype(int)
        events["week_end"] = (
            events["week_start"] + events["event_dur_weeks"] - 1
        )
        calculated_share = (
            events["maintained_capacity_mw"] / events["installed_capacity_mw"]
        )
        events["maintained_capacity_share"] = events[
            "maintained_capacity_share"
        ].fillna(calculated_share)
        events["asset_class"] = np.select(
            (
                events["element_type"].eq("DC"),
                events["country_from"].eq(events["country_to"]),
            ),
            ("DC", "Internal AC"),
            default="Cross-border AC",
        )
        events["element_key"] = (
            events["element_type"].astype(str)
            + "|"
            + events["element_id"].astype(str)
        )
        invalid = events[
            events["element_id"].eq("")
            | events["country_from"].eq("")
            | events["country_to"].eq("")
            | events["installed_capacity_mw"].le(0)
            | events["maintained_capacity_mw"].lt(0)
            | events["maintained_capacity_mw"].gt(
                events["installed_capacity_mw"] * (1.0 + 1.0e-8)
            )
            | events["maintained_capacity_share"].lt(-1.0e-8)
            | events["maintained_capacity_share"].gt(1.0 + 1.0e-8)
            | events["event_dur_weeks"].le(0)
            | events["week_start"].lt(WEEKS[0])
            | events["week_end"].gt(WEEKS[-1])
        ]
        if not invalid.empty:
            raise ValueError(
                "Invalid corridor-level transmission maintenance event in "
                f"{record.run_dir}."
            )
        events["maintained_capacity_share"] = events[
            "maintained_capacity_share"
        ].clip(0.0, 1.0)
        from_endpoint = events.copy()
        from_endpoint["country"] = from_endpoint["country_from"]
        from_endpoint["counterpart_country"] = from_endpoint["country_to"]
        to_endpoint = events[
            events["country_to"].ne(events["country_from"])
        ].copy()
        to_endpoint["country"] = to_endpoint["country_to"]
        to_endpoint["counterpart_country"] = to_endpoint["country_from"]
        national = pd.concat((from_endpoint, to_endpoint), ignore_index=True)
        national["country_capacity_attribution"] = "full_at_each_endpoint"
        rows.append(add_metadata(national, record))
    if not rows:
        return pd.DataFrame()
    return (
        pd.concat(rows, ignore_index=True)
        .sort_values(
            [
                "target_year",
                "guard",
                "model_label",
                "profile",
                "country",
                "asset_class",
                "element_key",
                "week_start",
            ]
        )
        .reset_index(drop=True)
    )


def build_country_transmission_maintenance_weekly(
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate event-level TMS data to country, asset class, and week."""
    if events.empty:
        return pd.DataFrame()
    expanded_rows: list[dict[str, object]] = []
    for row in events.itertuples(index=False):
        values = row._asdict()
        for week in range(int(row.week_start), int(row.week_end) + 1):
            expanded_rows.append({**values, "week": week})
    expanded = pd.DataFrame(expanded_rows)
    run_columns = [
        column for column in ENS_RUN_METADATA_COLUMNS if column in expanded.columns
    ]
    element_week_columns = [
        *run_columns,
        "country",
        "asset_class",
        "element_key",
        "week",
    ]
    element_week = (
        expanded.groupby(element_week_columns, as_index=False, dropna=False)
        .agg(maintained_capacity_mw=("maintained_capacity_mw", "max"))
    )
    country_week_columns = [*run_columns, "country", "asset_class", "week"]
    weekly = (
        element_week.groupby(country_week_columns, as_index=False, dropna=False)
        .agg(maintained_capacity_mw=("maintained_capacity_mw", "sum"))
    )
    run_country_columns = [*run_columns, "country"]
    run_countries = weekly[run_country_columns].drop_duplicates()
    grid = (
        run_countries.merge(
            pd.DataFrame({"asset_class": TMS_CLASS_ORDER}),
            how="cross",
        )
        .merge(pd.DataFrame({"week": WEEKS}), how="cross")
        .merge(
            weekly,
            on=country_week_columns,
            how="left",
            validate="one_to_one",
        )
    )
    grid["maintained_capacity_mw"] = grid["maintained_capacity_mw"].fillna(0.0)
    grid["maintained_capacity_gw"] = grid["maintained_capacity_mw"] / MW_PER_GW
    return grid.sort_values(
        ["target_year", "guard", "model_label", "profile", "country", "week"]
    ).reset_index(drop=True)


@dataclass
class EnsTables:
    weather_country_week: pd.DataFrame
    weekly_expected: pd.DataFrame
    country_week_expected: pd.DataFrame
    annual_by_weather_year: pd.DataFrame
    annual_summary: pd.DataFrame


def weighted_average(values: pd.Series, weights: pd.Series) -> float:
    """Average observations with positive weights and return NaN when no weighted observation exists."""
    valid = values.notna() & weights.notna() & (weights > 0)
    if not valid.any():
        return math.nan
    return float(np.average(values[valid], weights=weights[valid]))


def ens_mw_to_snapshot_gwh(values: pd.Series) -> pd.Series:
    """Convert one-hour ENS power snapshots in MW to energy in GWh."""
    return (
        pd.to_numeric(values, errors="coerce")
        * ENS_SNAPSHOT_DURATION_H
        / MW_PER_GW
    )


def build_annual_ens_summary(annual: pd.DataFrame) -> pd.DataFrame:
    """Rebuild best, expected, and worst sampled-hour ENS from annual rows."""
    if annual.empty:
        return pd.DataFrame()
    group_columns = [
        column for column in ENS_RUN_METADATA_COLUMNS if column in annual.columns
    ]
    grouped = annual.groupby(group_columns, dropna=False, sort=False)
    rows: list[dict[str, object]] = []
    for _, frame in grouped:
        valid = frame.copy()
        valid["year"] = pd.to_numeric(valid["year"], errors="coerce")
        valid["annual_ens_gwh"] = pd.to_numeric(
            valid["annual_ens_gwh"], errors="coerce"
        )
        valid["weather_weight"] = pd.to_numeric(
            valid["weather_weight"], errors="coerce"
        )
        valid = valid.dropna(subset=["year", "annual_ens_gwh"])
        if valid.empty:
            continue
        best_idx = valid["annual_ens_gwh"].idxmin()
        worst_idx = valid["annual_ens_gwh"].idxmax()
        weights = valid["weather_weight"].clip(lower=0)
        first = valid.iloc[0]
        rows.append(
            {
                **{column: first[column] for column in group_columns},
                "best_weather_year": int(valid.loc[best_idx, "year"]),
                "best_annual_ens_gwh": float(
                    valid.loc[best_idx, "annual_ens_gwh"]
                ),
                "expected_annual_ens_gwh": weighted_average(
                    valid["annual_ens_gwh"], weights
                ),
                "worst_weather_year": int(valid.loc[worst_idx, "year"]),
                "worst_annual_ens_gwh": float(
                    valid.loc[worst_idx, "annual_ens_gwh"]
                ),
                "n_weather_years": int(valid["year"].nunique()),
                "weather_weight_sum": float(weights.sum()),
            }
        )
    return pd.DataFrame(rows)


def load_ens_data(records: Sequence[RunRecord]) -> EnsTables:
    """Assemble scenario-level ENS and the probability-weighted weekly, country and annual summaries."""
    detailed: list[pd.DataFrame] = []
    weekly_expected_rows: list[pd.DataFrame] = []
    country_expected_rows: list[pd.DataFrame] = []
    annual_rows: list[pd.DataFrame] = []

    for record in records:
        if not record.evaluation_available:
            continue
        adequacy = read_semicolon(
            output_file(record, "resource_adequacy"),
            required=("year", "country", "week", "weather_weight", "ens_mw"),
        )
        adequacy = numeric(
            adequacy,
            ("year", "week", "weather_weight", "ens_mw"),
        )
        adequacy = adequacy.dropna(subset=["year", "country", "week"])
        # The solver exports its combined weather-year/block ID as "year".
        # The paper reports one peak hour per week, independent of block durations.
        mapping_path = record.run_dir / "opf_load_block_scenarios.csv"
        if mapping_path.exists() or "_lb3_" in record.run_name:
            scenarios = read_semicolon(mapping_path, required=("scenario", "weather_year", "block"))
            if scenarios.scenario.duplicated().any():
                raise ValueError(f"Duplicate scenario IDs in {mapping_path}")
            if not set(adequacy.year) <= set(scenarios.scenario):
                raise ValueError(f"Unmapped dispatch scenarios in {record.run_dir}")
            peaks = scenarios.loc[scenarios.block.eq(1)].set_index("scenario").weather_year
            if peaks.empty or peaks.duplicated().any() or not set(peaks.index) <= set(adequacy.year):
                raise ValueError(f"Missing or ambiguous peak-load scenarios in {record.run_dir}")
            adequacy = adequacy.loc[adequacy.year.isin(peaks.index)].copy()
            adequacy["year"] = adequacy.year.map(peaks)
        adequacy["year"] = adequacy["year"].astype(int)
        adequacy["week"] = adequacy["week"].astype(int)
        grouped = (
            adequacy.groupby(["year", "country", "week"], as_index=False)
            .agg(ens_mw=("ens_mw", "sum"), weather_weight=("weather_weight", "max"))
        )
        grouped["ens_gwh_week"] = ens_mw_to_snapshot_gwh(grouped["ens_mw"])
        detailed.append(add_metadata(grouped, record))

        system_weather_week = (
            grouped.groupby(["year", "week"], as_index=False)
            .agg(ens_mw=("ens_mw", "sum"), weather_weight=("weather_weight", "max"))
        )
        expected_week = (
            system_weather_week.groupby("week", as_index=False)
            .apply(
                lambda frame: pd.Series(
                    {
                        "expected_ens_mw": weighted_average(
                            frame["ens_mw"], frame["weather_weight"]
                        )
                    }
                ),
                include_groups=False,
            )
            .reset_index(drop=True)
        )
        expected_week["expected_ens_gwh_week"] = (
            ens_mw_to_snapshot_gwh(expected_week["expected_ens_mw"])
        )
        weekly_expected_rows.append(add_metadata(expected_week, record))

        expected_country = (
            grouped.groupby(["country", "week"], as_index=False)
            .apply(
                lambda frame: pd.Series(
                    {
                        "expected_ens_mw": weighted_average(
                            frame["ens_mw"], frame["weather_weight"]
                        )
                    }
                ),
                include_groups=False,
            )
            .reset_index(drop=True)
        )
        expected_country["expected_ens_gwh_week"] = (
            ens_mw_to_snapshot_gwh(expected_country["expected_ens_mw"])
        )
        country_expected_rows.append(add_metadata(expected_country, record))

        scenario_weights = (
            grouped.groupby("year", as_index=False)
            .agg(weather_weight=("weather_weight", "median"))
        )
        annual = (
            grouped.groupby("year", as_index=False)
            .agg(annual_ens_mw_weeks=("ens_mw", "sum"))
            .merge(scenario_weights, on="year", how="left")
        )
        annual["annual_ens_gwh"] = ens_mw_to_snapshot_gwh(
            annual["annual_ens_mw_weeks"]
        )
        annual = add_metadata(annual, record)
        annual_rows.append(annual)

    annual = pd.concat(annual_rows, ignore_index=True) if annual_rows else pd.DataFrame()

    return EnsTables(
        weather_country_week=(
            pd.concat(detailed, ignore_index=True) if detailed else pd.DataFrame()
        ),
        weekly_expected=(
            pd.concat(weekly_expected_rows, ignore_index=True)
            if weekly_expected_rows
            else pd.DataFrame()
        ),
        country_week_expected=(
            pd.concat(country_expected_rows, ignore_index=True)
            if country_expected_rows
            else pd.DataFrame()
        ),
        annual_by_weather_year=annual,
        annual_summary=build_annual_ens_summary(annual),
    )


def heuristic_schedule_runtime(run_dir: Path) -> float:
    """Identify the schedule-generation runtime separately from a later dispatch evaluation in the same directory."""
    phases = read_semicolon(
        run_dir / "phase_times.csv",
        required=("timestamp", "phase", "runtime_s"),
        optional=("details_json",),
    )
    phases["timestamp_parsed"] = parse_timestamp(phases["timestamp"])
    phases["runtime_s"] = pd.to_numeric(phases["runtime_s"], errors="coerce")
    details = phases.get("details_json", pd.Series("", index=phases.index)).astype(str)
    schedule_solves = phases[
        (phases["phase"].astype(str) == "solve")
        & details.str.contains("heuristic_schedule_only", na=False)
    ]
    totals = phases[phases["phase"].astype(str) == "optimization_total"].copy()
    if totals.empty:
        return math.nan
    totals = totals.sort_values("timestamp_parsed")
    if schedule_solves.empty:
        return float(totals.iloc[0]["runtime_s"])
    target = schedule_solves.sort_values("timestamp_parsed").iloc[0]["timestamp_parsed"]
    delta = (totals["timestamp_parsed"] - target).abs().dt.total_seconds()
    return float(totals.loc[delta.idxmin(), "runtime_s"])


def mip_runtime_without_n1(run_dir: Path) -> tuple[float, float, float]:
    """Separate preparation, optimization and optional contingency-evaluation time from the phase log."""
    phases = read_semicolon(
        run_dir / "phase_times.csv",
        required=("phase", "runtime_s"),
    )
    preparation = phase_value(phases, "prepare_year_inputs", aggregate="first")
    n1_runtime = phase_value(phases, "n1_fixed_schedule_evaluation")
    if not math.isfinite(n1_runtime):
        n1_runtime = 0.0

    solver_file = run_dir / "solver_phase_times.csv"
    solver_total = math.nan
    if solver_file.exists():
        solver = read_semicolon(
            solver_file,
            required=("phase", "runtime_s"),
        )
        solver_total = phase_value(solver, "solve_single_year_total", aggregate="max")

    if not math.isfinite(preparation):
        preparation = 0.0
    if not math.isfinite(solver_total):
        full = phase_value(phases, "optimization_total", aggregate="max")
        solver_total = max(full - preparation - n1_runtime, 0.0)
    return preparation, solver_total, n1_runtime


def run_uses_heuristic_warm_start(run_dir: Path) -> bool:
    config_file = run_dir / "run_config.json"
    if not config_file.exists():
        return True
    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return True
    settings = config.get("params", config.get("settings", config))
    return bool(settings.get("WARM_START_HEURISTIC", True))


def load_runtime_data(records: Sequence[RunRecord]) -> pd.DataFrame:
    """Account for scheduling and solver time without N-1 postprocessing.

    Sequential comparisons include both optimization stages and count the
    heuristic prerequisite once. A schedule-only runtime is not an ENS
    evaluation runtime; keep those provenance roles separate.
    """
    if not records:
        return pd.DataFrame()
    heuristic_lookup: dict[tuple[int, str], float] = {}
    for record in records:
        if record.method != "heur":
            continue
        key = (record.target_year, record.family)
        if key not in heuristic_lookup:
            heuristic_lookup[key] = heuristic_schedule_runtime(record.run_dir)

    rows: list[dict[str, object]] = []
    seen: set[tuple[int, str, str, str]] = set()
    for record in records:
        key = (record.target_year, record.model_label, record.guard, record.run_name)
        if key in seen:
            continue
        seen.add(key)
        heuristic_s = heuristic_lookup.get((record.target_year, record.family), math.nan)
        if record.method == "heur":
            rows.append(
                {
                    **metadata_columns(record),
                    "heuristic_prerun_runtime_s": 0.0,
                    "optimization_runtime_without_n1_s": 0.0,
                    "heuristic_schedule_runtime_s": heuristic_s,
                    "accounted_runtime_s": heuristic_s,
                    "n1_runtime_excluded_s": 0.0,
                    "runtime_accounting": "heuristic_schedule_only",
                }
            )
            continue

        preparation, solver, n1 = mip_runtime_without_n1(record.run_dir)
        own_runtime = preparation + solver
        gms_runtime = own_runtime
        tms_runtime = 0.0
        first_run = sequential_prerequisite_run(record)
        tms_run = first_run
        gms_run = record.run_dir
        if first_run is not None:
            first_preparation, first_solver, first_n1 = mip_runtime_without_n1(first_run)
            first_runtime = first_preparation + first_solver
            if "_gmstms_seqtms_fixedgms_" in record.run_dir.name:
                tms_runtime, gms_runtime = own_runtime, first_runtime
                tms_run, gms_run = record.run_dir, first_run
            else:
                tms_runtime = first_runtime
            own_runtime += first_runtime
            n1 += first_n1
        uses_warm_start = run_uses_heuristic_warm_start(record.run_dir)
        prerequisite = (
            heuristic_s
            if (uses_warm_start or tms_run is not None) and math.isfinite(heuristic_s)
            else 0.0
        )
        rows.append(
            {
                **metadata_columns(record),
                "heuristic_prerun_runtime_s": prerequisite,
                "optimization_runtime_without_n1_s": own_runtime,
                "heuristic_schedule_runtime_s": 0.0,
                "accounted_runtime_s": prerequisite + own_runtime,
                "n1_runtime_excluded_s": n1,
                "tms_stage_runtime_without_n1_s": tms_runtime,
                "gms_stage_runtime_without_n1_s": gms_runtime,
                "tms_stage_run_dir": str(tms_run) if tms_run else "",
                "gms_stage_run_dir": str(gms_run),
                "runtime_accounting": (
                    "heuristic_prerun_plus_gms_plus_tms_without_n1"
                    if "_gmstms_seqtms_fixedgms_" in record.run_dir.name
                    else "heuristic_prerun_plus_tms_plus_gms_without_n1"
                    if tms_run is not None
                    else "heuristic_prerun_plus_mip_without_n1"
                    if prerequisite > 0
                    else "mip_without_n1"
                ),
            }
        )
    runtime = pd.DataFrame(rows)
    for column in (
        "heuristic_prerun_runtime_s",
        "optimization_runtime_without_n1_s",
        "heuristic_schedule_runtime_s",
        "accounted_runtime_s",
        "n1_runtime_excluded_s",
    ):
        runtime[f"{column[:-2]}_min"] = runtime[column] / 60.0
    return runtime


def transmission_schedule_grid(record: RunRecord) -> pd.DataFrame:
    """Build a complete element-week capacity grid from maintenance events."""
    suffix = "heuristic" if record.method == "heur" else record.output_suffix
    specifications = (
        (
            "ac_corridor",
            record.run_dir / f"maint_ac_corridors_{suffix}.csv",
            "corridor_id",
            "cap_total_mw",
        ),
        (
            "dc_link",
            record.run_dir / f"maint_dc_links_{suffix}.csv",
            "dc_id",
            "pmax_total_mw",
        ),
    )
    event_frames: list[pd.DataFrame] = []
    for element_type, path, id_column, capacity_column in specifications:
        events = read_semicolon(
            path,
            required=(
                id_column,
                "week_start",
                "event_dur_weeks",
                capacity_column,
                "maintained_capacity_mw",
            ),
        ).rename(
            columns={
                id_column: "element_id",
                capacity_column: "full_capacity_mw",
            }
        )
        events = numeric(
            events,
            (
                "week_start",
                "event_dur_weeks",
                "full_capacity_mw",
                "maintained_capacity_mw",
            ),
        ).dropna(
            subset=(
                "element_id",
                "week_start",
                "event_dur_weeks",
                "full_capacity_mw",
                "maintained_capacity_mw",
            )
        )
        events["week_start"] = events["week_start"].astype(int)
        events["event_dur_weeks"] = events["event_dur_weeks"].astype(int)
        events["element_type"] = element_type
        event_frames.append(events)
    events = pd.concat(event_frames, ignore_index=True)
    elements = (
        events.groupby(["element_type", "element_id"], as_index=False)
        .agg(full_capacity_mw=("full_capacity_mw", "max"))
    )
    expanded = events.loc[
        events.index.repeat(events["event_dur_weeks"])
    ].copy()
    expanded["week"] = expanded["week_start"] + expanded.groupby(
        level=0
    ).cumcount()
    expanded = expanded[expanded["week"].isin(WEEKS)]
    maintained = (
        expanded.groupby(
            ["element_type", "element_id", "week"],
            as_index=False,
        )
        .agg(maintained_capacity_mw=("maintained_capacity_mw", "max"))
    )
    grid = elements.merge(pd.DataFrame({"week": WEEKS}), how="cross")
    grid = grid.merge(
        maintained,
        on=["element_type", "element_id", "week"],
        how="left",
        validate="one_to_one",
    )
    grid["maintained_capacity_mw"] = grid["maintained_capacity_mw"].fillna(0.0)
    grid["available_capacity_mw"] = (
        grid["full_capacity_mw"] - grid["maintained_capacity_mw"]
    ).clip(lower=0.0)
    return grid


def load_transmission_data(
    records: Sequence[RunRecord],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect overall and AC/DC availability, accounting for the transmission plan used in sequential runs."""
    overall_rows: list[pd.DataFrame] = []
    type_rows: list[pd.DataFrame] = []
    sequential = any(sequential_prerequisite_run(record) is not None for record in records)
    seen: set[tuple[int, str, str, str]] = set()
    for record in records:
        if record.family not in {"n128", "n256"}:
            continue
        if not sequential and record.method != "heur":
            continue
        key = (
            record.target_year, record.family, record.method,
            record.guard if sequential else "shared",
        )
        if key in seen:
            continue
        seen.add(key)
        flow_path = output_file(record, "node_flows")
        if not sequential:
            flow_path = record.run_dir / "node_flows_heuristic_eval_no_export_guard.csv"
        if not sequential and not flow_path.exists():
            flow_path = record.run_dir / "node_flows_heuristic_eval_export_guard.csv"
        if flow_path.exists():
            flows = read_semicolon(
                flow_path,
                required=(
                    "week",
                    "element_type",
                    "element_id",
                    "available_capacity_mw",
                ),
            )
            flows = numeric(flows, ("week", "available_capacity_mw"))
            element_week = (
                flows.dropna(
                    subset=(
                        "week",
                        "element_type",
                        "element_id",
                        "available_capacity_mw",
                    )
                )
                .groupby(["element_type", "element_id", "week"], as_index=False)
                .agg(available_capacity_mw=("available_capacity_mw", "max"))
            )
            element_week["week"] = element_week["week"].astype(int)
            element_full = (
                element_week.groupby(
                    ["element_type", "element_id"], as_index=False
                )
                .agg(full_capacity_mw=("available_capacity_mw", "max"))
            )
            grid = element_full.merge(pd.DataFrame({"week": WEEKS}), how="cross")
            grid = grid.merge(
                element_week,
                on=["element_type", "element_id", "week"],
                how="left",
            )
            grid["available_capacity_mw"] = grid[
                "available_capacity_mw"
            ].fillna(grid["full_capacity_mw"])
            grid["available_capacity_mw"] = np.minimum(
                grid["available_capacity_mw"], grid["full_capacity_mw"]
            )
        else:
            grid = transmission_schedule_grid(record)
        by_type = (
            grid.groupby(["element_type", "week"], as_index=False)
            .agg(
                full_capacity_mw=("full_capacity_mw", "sum"),
                available_capacity_mw=("available_capacity_mw", "sum"),
            )
        )
        by_type["unavailable_capacity_mw"] = (
            by_type["full_capacity_mw"] - by_type["available_capacity_mw"]
        ).clip(lower=0)
        by_type["available_share"] = (
            by_type["available_capacity_mw"] / by_type["full_capacity_mw"]
        )
        by_type["line_type"] = np.where(
            by_type["element_type"].astype(str).eq("dc_link"), "DC", "AC"
        )
        type_rows.append(add_metadata(by_type, record))

        overall = (
            by_type.groupby("week", as_index=False)
            .agg(
                full_capacity_mw=("full_capacity_mw", "sum"),
                available_capacity_mw=("available_capacity_mw", "sum"),
                unavailable_capacity_mw=("unavailable_capacity_mw", "sum"),
            )
        )
        overall["available_share"] = (
            overall["available_capacity_mw"] / overall["full_capacity_mw"]
        )
        overall_rows.append(add_metadata(overall, record))
    return (
        pd.concat(overall_rows, ignore_index=True),
        pd.concat(type_rows, ignore_index=True),
    )


def build_ens_joint_capacity_stress(
    capacity: pd.DataFrame,
    transmission: pd.DataFrame,
    weekly_ens: pd.DataFrame,
) -> pd.DataFrame:
    """Combine MIP thermal/transmission unavailability and expected ENS."""
    if capacity.empty or weekly_ens.empty:
        return pd.DataFrame()

    run_keys = [
        "dataset",
        "profile",
        "target_year",
        "guard",
        "family",
        "method",
        "model_label",
        "week",
    ]
    capacity_columns = [
        *run_keys,
        "guard_label",
        "run_name",
        "run_dir",
        "output_suffix",
        "thermal_available_mw",
        "thermal_installed_mw",
        "thermal_available_rel",
    ]
    ens_columns = [*run_keys, "expected_ens_mw", "expected_ens_gwh_week"]
    thermal = capacity.loc[capacity["method"].eq("mip"), capacity_columns].copy()
    ens = weekly_ens.loc[weekly_ens["method"].eq("mip"), ens_columns].copy()
    combined = thermal.merge(ens, on=run_keys, how="inner", validate="one_to_one")

    optimized_tms = not transmission.empty and transmission["method"].eq("mip").any()
    if optimized_tms:
        transmission = transmission[transmission["method"].eq("mip")].copy()
    tms_keys = ["dataset", "profile", "target_year", "family", "week"]
    if optimized_tms:
        tms_keys.append("guard")
    tms_columns = [
        *tms_keys,
        "full_capacity_mw",
        "available_capacity_mw",
        "unavailable_capacity_mw",
        "available_share",
    ]
    if transmission.empty:
        for column in tms_columns[len(tms_keys) :]:
            combined[column] = np.nan
    else:
        fixed_tms = transmission[tms_columns].drop_duplicates(tms_keys)
        combined = combined.merge(
            fixed_tms,
            on=tms_keys,
            how="left",
            validate="many_to_one",
        )
    missing_tms = combined["family"].isin(("n128", "n256")) & combined[
        "available_share"
    ].isna()
    if missing_tms.any():
        missing = combined.loc[
            missing_tms, ["profile", "target_year", "family", "week"]
        ].drop_duplicates()
        raise ValueError(
            "Missing fixed TMS data for OPF capacity-stress rows:\n"
            + missing.to_string(index=False)
        )
    combined["thermal_unavailable_mw"] = (
        combined["thermal_installed_mw"] - combined["thermal_available_mw"]
    ).clip(lower=0)
    combined["thermal_unavailable_rel"] = (
        1.0 - combined["thermal_available_rel"]
    ).clip(lower=0, upper=1)
    combined["transmission_unavailable_rel"] = np.where(
        combined["family"].eq("ed"),
        0.0,
        (1.0 - combined["available_share"]).clip(lower=0, upper=1),
    )
    combined["transmission_stress_basis"] = np.where(
        combined["family"].eq("ed"),
        "not_modelled_set_to_zero",
        "optimized_tms" if optimized_tms else "fixed_heuristic_tms",
    )
    combined["expected_ens_mw"] = combined["expected_ens_mw"].clip(lower=0)
    combined["expected_ens_gwh_week"] = combined[
        "expected_ens_gwh_week"
    ].clip(lower=0)
    return combined.sort_values(
        ["profile", "target_year", "guard", "model_label", "week"]
    ).reset_index(drop=True)


def profile_month_lookup(profile: str) -> pd.DataFrame:
    if profile not in PROFILE_START_WEEKS:
        raise ValueError(f"Unknown maintenance-year profile: {profile!r}")
    rows: list[dict[str, object]] = []
    for week in WEEKS:
        calendar_week = ((PROFILE_START_WEEKS[profile] + week - 2) % 52) + 1
        midpoint = date.fromisocalendar(2021, calendar_week, 4)
        rows.append(
            {
                "week": week,
                "calendar_week": calendar_week,
                "month_segment": midpoint.month - 1,
                "month_label": MONTH_LABELS[midpoint.month - 1],
            }
        )
    return pd.DataFrame(rows)


def add_month_segments(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return data.copy()
    parts: list[pd.DataFrame] = []
    for profile, profile_data in data.groupby("profile", sort=False):
        part = profile_data.copy()
        part["week"] = pd.to_numeric(part["week"], errors="raise").astype(int)
        parts.append(
            part.merge(
                profile_month_lookup(str(profile)),
                on="week",
                how="left",
                validate="many_to_one",
            )
        )
    return pd.concat(parts, ignore_index=True)


def aggregate_country_ens_monthly(data: pd.DataFrame) -> pd.DataFrame:
    with_months = add_month_segments(aggregate_country_labels(data))
    if with_months.empty:
        return with_months
    value_columns = {
        "week",
        "calendar_week",
        "expected_ens_mw",
        "expected_ens_gwh_week",
    }
    group_columns = [
        column for column in with_months.columns if column not in value_columns
    ]
    return (
        with_months.groupby(group_columns, as_index=False, dropna=False)
        .agg(expected_ens_gwh_month=("expected_ens_gwh_week", "sum"))
        .sort_values(["profile", "target_year", "model_label", "country", "month_segment"])
    )


def ordered_thermal_units(data: pd.DataFrame) -> pd.DataFrame:
    """Return one consistently ordered metadata row per thermal unit."""
    metadata_columns = (
        "unit_id",
        "unit_label",
        "source_country",
        "fuel",
        "tech",
        "installed_capacity_mw",
    )
    metadata = data.loc[:, metadata_columns].drop_duplicates().copy()
    conflicts = metadata.groupby("unit_id", dropna=False).size()
    if (conflicts > 1).any():
        unit_ids = ", ".join(conflicts[conflicts > 1].index.astype(str)[:5])
        raise ValueError(f"Conflicting thermal-unit metadata: {unit_ids}")
    fuel_number = pd.to_numeric(
        metadata["fuel"].astype(str).str.extract(r"(\d+)", expand=False),
        errors="coerce",
    )
    metadata["fuel_number"] = fuel_number.fillna(999).astype(int)
    return (
        metadata.sort_values(
            [
                "fuel_number",
                "fuel",
                "tech",
                "installed_capacity_mw",
                "unit_label",
            ],
            ascending=(True, True, True, False, True),
        )
        .drop(columns="fuel_number")
        .reset_index(drop=True)
    )


def thermal_unit_maintenance_matrix(
    data: pd.DataFrame,
    unit_ids: Sequence[str],
) -> np.ndarray:
    """Expand unit maintenance events to a unit-by-week unavailable-MW matrix."""
    unit_index = {str(unit_id): index for index, unit_id in enumerate(unit_ids)}
    matrix = np.zeros((len(unit_ids), len(WEEKS)), dtype=float)
    for row in data.itertuples(index=False):
        index = unit_index.get(str(row.unit_id))
        if index is None:
            continue
        start = int(row.week_start) - 1
        end = int(row.week_end)
        capacity = float(row.installed_capacity_mw)
        matrix[index, start:end] = np.maximum(
            matrix[index, start:end],
            capacity,
        )
    return matrix


def ordered_transmission_maintenance_elements(data: pd.DataFrame) -> pd.DataFrame:
    """Return stable corridor metadata and compact labels for one country."""
    metadata_columns = (
        "element_key",
        "element_id",
        "element_type",
        "asset_class",
        "country",
        "counterpart_country",
        "installed_capacity_mw",
        "parallel_total",
    )
    metadata = data.loc[:, metadata_columns].drop_duplicates().copy()
    conflicts = metadata.groupby("element_key", dropna=False).size()
    if (conflicts > 1).any():
        element_keys = ", ".join(conflicts[conflicts > 1].index.astype(str)[:5])
        raise ValueError(f"Conflicting transmission-element metadata: {element_keys}")
    metadata["class_rank"] = metadata["asset_class"].map(
        {name: index for index, name in enumerate(TMS_CLASS_ORDER)}
    )
    metadata = metadata.sort_values(
        [
            "class_rank",
            "counterpart_country",
            "installed_capacity_mw",
            "element_key",
        ],
        ascending=(True, True, False, True),
    ).reset_index(drop=True)
    metadata["pair_sequence"] = (
        metadata.groupby(
            ["asset_class", "counterpart_country"],
            sort=False,
        ).cumcount()
        + 1
    )

    def display_label(row: pd.Series) -> str:
        capacity_gw = float(row["installed_capacity_mw"]) / MW_PER_GW
        capacity_label = (
            f"{capacity_gw:.0f}"
            if math.isclose(capacity_gw, round(capacity_gw), abs_tol=0.05)
            else f"{capacity_gw:.1f}"
        )
        sequence = int(row["pair_sequence"])
        if row["asset_class"] == "Internal AC":
            name = f"AC internal {sequence:02d}"
        elif row["asset_class"] == "Cross-border AC":
            name = (
                f"AC {row['country']}-{row['counterpart_country']} "
                f"{sequence:02d}"
            )
        elif row["country"] == row["counterpart_country"]:
            name = f"DC internal {sequence:02d}"
        else:
            name = (
                f"DC {row['country']}-{row['counterpart_country']} "
                f"{sequence:02d}"
            )
        return f"{name} | {capacity_label} GW"

    metadata["element_label"] = metadata.apply(display_label, axis=1)
    return metadata.drop(columns="class_rank")


def transmission_maintenance_share_matrix(
    data: pd.DataFrame,
    element_keys: Sequence[str],
) -> np.ndarray:
    """Expand TMS events to an element-by-week relative-unavailability matrix."""
    element_index = {
        str(element_key): index for index, element_key in enumerate(element_keys)
    }
    matrix = np.zeros((len(element_keys), len(WEEKS)), dtype=float)
    for row in data.itertuples(index=False):
        index = element_index.get(str(row.element_key))
        if index is None:
            continue
        start = int(row.week_start) - 1
        end = int(row.week_end)
        share = float(row.maintained_capacity_share)
        matrix[index, start:end] = np.maximum(matrix[index, start:end], share)
    return matrix
