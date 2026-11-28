"""Extract schedules, dispatch, reliability metrics, and output tables.

Power output columns are converted back to MW at the serialization boundary.
Availability, demand-relative reserve margins, and snapshot ENS are distinct
quantities; keep their units explicit in downstream calculations."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import gurobipy as gp
import numpy as np
import pandas as pd

from .solver_common import (
    DEFAULT_BIG_M_FLOW_FACTOR,
    DEFAULT_COUNTRY_EXPORT_SHORTAGE_GUARD,
    DEFAULT_COUNTRY_SELF_SUPPLY_HARD,
    DEFAULT_COUNTRY_SELF_SUPPLY_SLACK_PENALTY_M,
    DEFAULT_LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE,
    DEFAULT_LINE_MAX_LOADING_FACTOR,
    DEFAULT_LONG_REVISION_ENABLED,
    DEFAULT_LONG_REVISION_TARGET_SHARE,
    DEFAULT_THETA_BOUND_RAD,
    DEFAULT_WINTER_PROTECT_CHP,
    MAX_MAINT_LINE_UNITS_PER_COUNTRY_WEEK,
    _build_output_suffix,
    _convert_output_power_columns_to_mw,
    _objective_output_columns,
    _opf_log,
    _optional_float_output,
    _status_str,
    _write_output_frame,
)
from .solver_model import (
    _country_export_allowed_solution_value,
)
from .solver_objectives import (
    _capacity_margin_load_denom,
    _capacity_reserve_total_expected_load,
    _country_self_supply_slack_solution_metrics,
    _line_capacity_margin_solution_metrics,
    _objective_value_from_dict,
    _self_supply_constraint_rhs,
)


def _solution_values(m: gp.Model, variables: Any) -> dict[Any, float] | None:
    """Read the incumbent value of every variable in a tupledict with one Gurobi call.

    A ``.X`` look-up per variable costs one API call; the result tables of a
    block run read several million values.
    """
    if variables is None:
        return None
    if not variables:
        return {}
    return dict(m.getAttr("X", variables))


def _compute_inertia_outputs(
    *,
    years: list[int],
    weeks: list[int],
    countries: list[str],
    peak_load: dict,
    peak_load_bus: dict[tuple[int, str, int], float],
    bus_by_country: dict[str, list[str]],
    hydro_stor_cn_bus: dict[tuple[int, str, str, int], float],
    hydro_ror_cn_bus: dict[tuple[int, str, str, int], float],
    sync_areas: list[str],
    sync_area_buses: dict[str, list[str]],
    sync_area_countries: dict[str, list[str]],
    inertia_proximity: dict[tuple[str, str], float],
    group_country: dict[str, str],
    group_bus: dict[str, str],
    group_fuel: dict[str, str],
    group_raw_fuel_type: dict[str, str],
    cap_unit_mw: dict[str, float],
    group_inertia_h: dict[str, float],
    a_group: dict[tuple[str, int], float],
    groups: list[str],
    hydro_stor_inertia_h: float,
    hydro_ror_inertia_h: float,
    bus_country: dict[str, str],
    gen_therm_group: dict[tuple[int, str, int], float],
    p_hyd_cn_node: dict[tuple[int, str, str, int], float],
    p_ror_cn_node: dict[tuple[int, str, str, int], float],
    dsr_cn_node: dict[tuple[int, str, str, int], float],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[int, str, int], float], pd.DataFrame]:
    """Calculate availability/dispatch-based inertia diagnostics.

    Technology inertia constants multiply the corresponding capacity or
    dispatch values. These diagnostics do not constitute a dynamic
    frequency-security or transient-stability simulation. ``a_group``,
    ``gen_therm_group``, ``p_hyd_cn_node``, ``p_ror_cn_node`` and
    ``dsr_cn_node`` map variable keys to solution values.
    """
    thermal_by_country = defaultdict(list)
    for g in groups:
        thermal_by_country[str(group_country[g])].append(str(g))

    country_inertia: dict[tuple[int, str, int], float] = {}
    sync_rows: list[dict[str, Any]] = []
    bus_rows: list[dict[str, Any]] = []
    sync_dispatch_rows: list[dict[str, Any]] = []

    # Proximity weights of each synchronous area, read once. Column 0 stays
    # zero so that a running sum along a row adds the terms in bus order to
    # 0.0, exactly like the scalar loop it replaces.
    area_layouts: list[tuple[str, list[str], str, np.ndarray]] = []
    for area_id in sync_areas:
        area_buses = [str(bus) for bus in sync_area_buses.get(area_id, [])]
        if not area_buses:
            continue
        proximity = np.zeros((len(area_buses), len(area_buses) + 1))
        proximity[:, 1:] = [
            [float(inertia_proximity.get((bus_i, bus_k), 0.0)) for bus_k in area_buses]
            for bus_i in area_buses
        ]
        area_layouts.append((area_id, area_buses, ",".join(sync_area_countries.get(area_id, [])), proximity))

    for y in years:
        bus_num_yw: dict[tuple[str, int], float] = {}
        bus_dsr_yw: dict[tuple[str, int], float] = {}
        for c in countries:
            for w in weeks:
                gross_load = float(peak_load[y][c][w])
                thermal_country_num = 0.0
                for g in thermal_by_country.get(c, []):
                    dispatch_mw = float(gen_therm_group[y, g, w])
                    if dispatch_mw <= 0.0:
                        continue
                    h_val = float(group_inertia_h.get(g, 0.0))
                    bus = str(group_bus[g])
                    bus_num_yw[(bus, w)] = bus_num_yw.get((bus, w), 0.0) + dispatch_mw * h_val
                    thermal_country_num += dispatch_mw * h_val
                    sync_dispatch_rows.append(
                        {
                            "year": int(y),
                            "week": int(w) + 1,
                            "country": str(c).upper(),
                            "resource_kind": "thermal_group",
                            "resource_id": str(g),
                            "bus": str(bus),
                            "fuel_code": str(group_fuel.get(g, "")).upper(),
                            "raw_fuel_type": str(group_raw_fuel_type.get(g, "")),
                            "available_mw": float(cap_unit_mw[g]) * float(a_group[g, w]),
                            "synced_mw": float(dispatch_mw),
                            "inertia_h": float(group_inertia_h.get(g, 0.0)),
                        }
                    )

                hydro_stor_num = 0.0
                hydro_ror_num = 0.0
                for bus in bus_by_country.get(c, []):
                    dispatch_mw = float(p_hyd_cn_node[y, c, bus, w])
                    if dispatch_mw <= 0.0:
                        continue
                    bus_num_yw[(bus, w)] = bus_num_yw.get((bus, w), 0.0) + dispatch_mw * float(hydro_stor_inertia_h)
                    hydro_stor_num += dispatch_mw * float(hydro_stor_inertia_h)
                    sync_dispatch_rows.append(
                        {
                            "year": int(y),
                            "week": int(w) + 1,
                            "country": str(c).upper(),
                            "resource_kind": "hydro_storage",
                            "resource_id": "hydro_storage",
                            "bus": str(bus),
                            "fuel_code": "",
                            "raw_fuel_type": "Hydro",
                            "available_mw": float(hydro_stor_cn_bus.get((y, c, bus, w), 0.0)),
                            "synced_mw": float(dispatch_mw),
                            "inertia_h": float(hydro_stor_inertia_h),
                        }
                    )
                for bus in bus_by_country.get(c, []):
                    dispatch_mw = float(p_ror_cn_node[y, c, bus, w])
                    if dispatch_mw <= 0.0:
                        continue
                    bus_num_yw[(bus, w)] = bus_num_yw.get((bus, w), 0.0) + dispatch_mw * float(hydro_ror_inertia_h)
                    hydro_ror_num += dispatch_mw * float(hydro_ror_inertia_h)
                    sync_dispatch_rows.append(
                        {
                            "year": int(y),
                            "week": int(w) + 1,
                            "country": str(c).upper(),
                            "resource_kind": "hydro_ror",
                            "resource_id": "hydro_ror",
                            "bus": str(bus),
                            "fuel_code": "",
                            "raw_fuel_type": "Hydro",
                            "available_mw": float(hydro_ror_cn_bus.get((y, c, bus, w), 0.0)),
                            "synced_mw": float(dispatch_mw),
                            "inertia_h": float(hydro_ror_inertia_h),
                        }
                    )

                numerator = (
                    float(thermal_country_num)
                    + float(hydro_stor_num)
                    + float(hydro_ror_num)
                )
                dsr_country = 0.0
                for bus in bus_by_country.get(c, []):
                    dsr_dispatch = float(dsr_cn_node[y, c, bus, w])
                    dsr_country += dsr_dispatch
                    bus_dsr_yw[(bus, w)] = bus_dsr_yw.get((bus, w), 0.0) + dsr_dispatch
                load_country = max(0.0, gross_load - dsr_country)
                country_inertia[(y, c, w)] = numerator / max(load_country, 1e-9)

        for area_id, area_buses, countries_in_area, proximity in area_layouts:
            for w in weeks:
                gross_load_area = sum(float(peak_load_bus.get((y, bus, w), 0.0)) for bus in area_buses)
                dsr_area = sum(float(bus_dsr_yw.get((bus, w), 0.0)) for bus in area_buses)
                load_area = max(0.0, gross_load_area - dsr_area)
                numerator_area = sum(float(bus_num_yw.get((bus, w), 0.0)) for bus in area_buses)
                inertia_area = numerator_area / max(load_area, 1e-9)
                sync_rows.append(
                    {
                        "year": int(y),
                        "week": int(w) + 1,
                        "sync_area": str(area_id),
                        "countries_in_area": countries_in_area,
                        "gross_load_mw": gross_load_area,
                        "dsr_dispatch_mw": dsr_area,
                        "load_mw": load_area,
                        "inertia_numerator_mws": numerator_area,
                        "inertia_sync_s": inertia_area,
                    }
                )
                # density_i = 0.0 + sum over k in bus order of proximity(i, k) * numerator(k)
                terms = proximity * np.array([0.0] + [float(bus_num_yw.get((bus_k, w), 0.0)) for bus_k in area_buses])
                densities = np.cumsum(terms, axis=1)[:, -1]
                for bus_index, bus_i in enumerate(area_buses):
                    gross_load_bus = float(peak_load_bus.get((y, bus_i, w), 0.0))
                    dsr_bus = float(bus_dsr_yw.get((bus_i, w), 0.0))
                    load_bus = max(0.0, float(peak_load_bus.get((y, bus_i, w), 0.0)) - float(bus_dsr_yw.get((bus_i, w), 0.0)))
                    local_numerator = float(bus_num_yw.get((bus_i, w), 0.0))
                    density = densities[bus_index]
                    bus_rows.append(
                        {
                            "year": int(y),
                            "week": int(w) + 1,
                            "sync_area": str(area_id),
                            "bus": str(bus_i),
                            "physical_country": str(bus_country.get(bus_i, "")).upper(),
                            "gross_load_bus_mw": gross_load_bus,
                            "dsr_dispatch_mw": dsr_bus,
                            "load_bus_mw": load_bus,
                            "local_inertia_numerator_mws": local_numerator,
                            "local_inertia_s": local_numerator / max(load_bus, 1e-9),
                            "inertia_density_index": float(density),
                            "inertia_sync_area_s": float(inertia_area),
                            "n_buses_in_area": len(area_buses),
                        }
                    )

    df_sync = (
        pd.DataFrame(sync_rows)
        .sort_values(["year", "week", "sync_area"])
        .reset_index(drop=True)
        if sync_rows
        else pd.DataFrame(
            columns=[
                "year",
                "week",
                "sync_area",
                "countries_in_area",
                "gross_load_mw",
                "dsr_dispatch_mw",
                "load_mw",
                "inertia_numerator_mws",
                "inertia_sync_s",
            ]
        )
    )
    df_bus = (
        pd.DataFrame(bus_rows)
        .sort_values(["year", "week", "sync_area", "bus"])
        .reset_index(drop=True)
        if bus_rows
        else pd.DataFrame(
            columns=[
                "year",
                "week",
                "sync_area",
                "bus",
                "physical_country",
                "gross_load_bus_mw",
                "dsr_dispatch_mw",
                "load_bus_mw",
                "local_inertia_numerator_mws",
                "local_inertia_s",
                "inertia_density_index",
                "inertia_sync_area_s",
                "n_buses_in_area",
            ]
        )
    )
    df_sync_dispatch = (
        pd.DataFrame(sync_dispatch_rows)
        .sort_values(["year", "week", "country", "resource_kind", "resource_id", "bus"])
        .reset_index(drop=True)
        if sync_dispatch_rows
        else pd.DataFrame(
            columns=[
                "year",
                "week",
                "country",
                "resource_kind",
                "resource_id",
                "bus",
                "fuel_code",
                "raw_fuel_type",
                "available_mw",
                "synced_mw",
                "inertia_h",
            ]
        )
    )
    return df_sync, df_bus, country_inertia, df_sync_dispatch


def _expand_group_start_outputs(
    *,
    groups: list[str],
    weeks: list[int],
    starts_std_by_group_week: dict[tuple[str, int], float],
    starts_long_by_group_week: dict[tuple[str, int], float],
    group_members: dict[str, list[str]],
    group_country: dict[str, str],
    group_bus: dict[str, str],
    group_fuel: dict[str, str],
    group_tech: dict[str, str],
    group_chp: dict[str, bool],
    n_units: dict[str, int],
    cap_unit_mw: dict[str, float],
    cap_total_mw: dict[str, float],
    dur_rev_group: dict[str, int],
    dur_rev_group_long: dict[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Allocate grouped maintenance starts to plant records for the exported unit schedule."""
    group_rows: list[dict[str, Any]] = []
    unit_rows: list[dict[str, Any]] = []

    for g in groups:
        members = [str(member) for member in group_members.get(g, [])]
        member_cursor = 0
        for w in weeks:
            starts_std = round(float(starts_std_by_group_week.get((g, w), 0.0)))
            starts_long = round(float(starts_long_by_group_week.get((g, w), 0.0)))
            for revision_type, starts_n, revision_dur in (
                ("standard", starts_std, int(dur_rev_group[g])),
                ("long", starts_long, int(dur_rev_group_long[g])),
            ):
                if starts_n <= 0:
                    continue

                group_rows.append(
                    {
                        "group_id": str(g),
                        "fuel": str(group_fuel[g]),
                        "tech": str(group_tech[g]),
                        "chp_flag": int(bool(group_chp[g])),
                        "country": str(group_country[g]).upper(),
                        "bus": str(group_bus[g]),
                        "week_start": int(w) + 1,
                        "revision_type": str(revision_type),
                        "revision_dur": int(revision_dur),
                        "starts_n": starts_n,
                        "n_units_total": int(n_units[g]),
                        "cap_unit_mw": float(cap_unit_mw[g]),
                        "cap_total_mw": float(cap_total_mw[g]),
                    }
                )

                for _ in range(starts_n):
                    if member_cursor < len(members):
                        unit_id = members[member_cursor]
                    else:
                        unit_id = f"{g}|unit|{member_cursor + 1:06d}"
                    member_cursor += 1
                    unit_rows.append(
                        {
                            "unit_id": str(unit_id),
                            "group_id": str(g),
                            "fuel": str(group_fuel[g]),
                            "tech": str(group_tech[g]),
                            "chp_flag": int(bool(group_chp[g])),
                            "installed_capacity": float(cap_unit_mw[g]),
                            "country": str(group_country[g]).upper(),
                            "bus": str(group_bus[g]),
                            "week_start": int(w) + 1,
                            "revision_type": str(revision_type),
                            "revision_dur": int(revision_dur),
                        }
                    )

    df_groups = (
        pd.DataFrame(group_rows)
        .sort_values(["country", "tech", "bus", "week_start", "group_id"])
        .reset_index(drop=True)
        if group_rows
        else pd.DataFrame(
            columns=[
                "group_id",
                "fuel",
                "tech",
                "chp_flag",
                "country",
                "bus",
                "week_start",
                "revision_type",
                "revision_dur",
                "starts_n",
                "n_units_total",
                "cap_unit_mw",
                "cap_total_mw",
            ]
        )
    )
    df_units = (
        pd.DataFrame(unit_rows)
        .sort_values(["country", "tech", "bus", "week_start", "unit_id"])
        .reset_index(drop=True)
        if unit_rows
        else pd.DataFrame(
            columns=[
                "unit_id",
                "group_id",
                "fuel",
                "tech",
                "chp_flag",
                "installed_capacity",
                "country",
                "bus",
                "week_start",
                "revision_type",
                "revision_dur",
            ]
        )
    )
    return df_groups, df_units


def _write_solution_outputs(
    *,
    output_dir: Path,
    ntc: bool,
    line_maint: bool,
    output_suffix: str | None,
    df_run: pd.DataFrame,
    df_years: pd.DataFrame,
    df_groups: pd.DataFrame,
    df_units: pd.DataFrame,
    df_optimal: pd.DataFrame,
    df_adequacy: pd.DataFrame,
    df_inertia_sync: pd.DataFrame,
    df_inertia_bus: pd.DataFrame,
    df_sync_dispatch: pd.DataFrame,
    df_thermal_dispatch: pd.DataFrame,
    df_bus_flows: pd.DataFrame,
    df_zone_pair_flows: pd.DataFrame,
    df_zone_trade: pd.DataFrame,
    df_country_pair_flows: pd.DataFrame,
    df_country_trade: pd.DataFrame,
    df_europe_reliability: pd.DataFrame,
    df_line_capacity_margin: pd.DataFrame,
    df_acmaint: pd.DataFrame | None,
    df_dcmaint: pd.DataFrame | None,
) -> None:
    """Serialize the established result-table schema and optional diagnostics.

    Keep filenames and column units stable for existing plotting and
    sequential-handoff consumers; missing optional frames are handled
    explicitly rather than silently substituted with another metric.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = _build_output_suffix(
        ntc=ntc,
        line_maint=line_maint,
        output_suffix=output_suffix,
    )

    _write_output_frame(output_dir, f"run_metrics{suffix}.csv", df_run)
    _write_output_frame(output_dir, f"year_metrics{suffix}.csv", df_years)
    _write_output_frame(output_dir, f"maint_groups{suffix}.csv", df_groups)
    _write_output_frame(output_dir, f"maint_units{suffix}.csv", df_units)
    _write_output_frame(output_dir, f"system_optimal{suffix}.csv", df_optimal)
    _write_output_frame(output_dir, f"resource_adequacy{suffix}.csv", df_adequacy)
    _write_output_frame(output_dir, f"sync_area_inertia{suffix}.csv", df_inertia_sync)
    _write_output_frame(output_dir, f"bus_inertia_density{suffix}.csv", df_inertia_bus)
    _write_output_frame(output_dir, f"sync_dispatch{suffix}.csv", df_sync_dispatch)
    _write_output_frame(output_dir, f"thermal_dispatch_groups{suffix}.csv", df_thermal_dispatch)
    _write_output_frame(output_dir, f"node_flows{suffix}.csv", df_bus_flows)
    _write_output_frame(output_dir, f"interzonal_flows{suffix}.csv", df_zone_pair_flows)
    _write_output_frame(output_dir, f"interzonal_import_export{suffix}.csv", df_zone_trade)
    _write_output_frame(output_dir, f"country_pair_flows{suffix}.csv", df_country_pair_flows)
    _write_output_frame(output_dir, f"country_import_export{suffix}.csv", df_country_trade)
    if not df_europe_reliability.empty:
        _write_output_frame(output_dir, f"europe_reliability_index{suffix}.csv", df_europe_reliability)
    _write_output_frame(output_dir, f"line_capacity_margin{suffix}.csv", df_line_capacity_margin)
    if line_maint:
        _write_output_frame(
            output_dir,
            f"maint_ac_corridors{suffix}.csv",
            df_acmaint,
            columns=[
                "corridor_id",
                "country_from",
                "country_to",
                "week_start",
                "starts_n",
                "active_n",
                "annual_maint_events_per_line",
                "event_dur_weeks",
                "annual_maint_weeks_per_line",
                "n_parallel_total",
                "cap_total_mw",
                "cap_single_mw",
                "started_capacity_mw",
                "maintained_capacity_mw",
                "available_capacity_mw",
                "maintained_capacity_share",
                "available_capacity_share",
                "model_element_count",
            ],
        )
        _write_output_frame(
            output_dir,
            f"maint_dc_links{suffix}.csv",
            df_dcmaint,
            columns=[
                "dc_id",
                "country_from",
                "country_to",
                "week_start",
                "starts_n",
                "active_n",
                "annual_maint_events_per_pole",
                "event_dur_weeks",
                "annual_maint_weeks_per_pole",
                "n_poles_total",
                "pmax_total_mw",
                "pmax_single_mw",
                "started_capacity_mw",
                "maintained_capacity_mw",
                "available_capacity_mw",
                "maintained_capacity_share",
                "available_capacity_share",
            ],
        )


def _build_bus_membership_shares(
    *,
    bus_country_membership: dict[tuple[str, str], float] | None,
) -> dict[str, list[tuple[str, float]]]:
    members_by_bus: dict[str, list[tuple[str, float]]] = defaultdict(list)
    if not bus_country_membership:
        return {}
    for (bus, country), share in bus_country_membership.items():
        bus_id = str(bus)
        country_id = str(country)
        share_val = float(share)
        if share_val <= 0.0:
            continue
        members_by_bus[bus_id].append((country_id, share_val))
    for bus_id in list(members_by_bus):
        members_by_bus[bus_id] = sorted(members_by_bus[bus_id], key=lambda item: (-float(item[1]), str(item[0])))
    return members_by_bus


def _collect_flow_output_frames(
    *,
    years: list[int],
    weeks: list[int],
    countries: list[str],
    buses: list[str],
    bus_country: dict[str, str],
    bus_membership_shares: dict[str, list[tuple[str, float]]],
    ac_corr: list[str],
    ac_ends: dict[str, tuple[str, str]],
    ac_fmax: dict[str, float],
    ac_npar: dict[str, int],
    ac_parent_corridor: dict[str, str] | None = None,
    dc_links: list[str],
    dc_ends: dict[str, tuple[str, str]],
    dc_pmax: dict[str, float],
    dc_poles: dict[str, int],
    line_maint: bool,
    f_ac: dict[tuple[int, str, int], float],
    f_dc: dict[tuple[int, str, int], float],
    m_corr: dict[tuple[str, int], float],
    m_dc: dict[tuple[str, int], float],
) -> dict[str, Any]:
    """Collect branch flows and ratings for the network outputs of a solved dispatch model.

    ``f_ac``, ``f_dc``, ``m_corr`` and ``m_dc`` map variable keys to solution values.
    """
    bus_rows: list[dict[str, Any]] = []
    zone_pair_acc: dict[tuple[int, int, str, str], float] = defaultdict(float)
    country_pair_acc: dict[tuple[int, int, str, str], float] = defaultdict(float)
    zone_set = sorted({str(bus_country.get(bus, "")) for bus in buses if str(bus_country.get(bus, ""))})
    ac_parent = {str(l): str((ac_parent_corridor or {}).get(str(l), str(l))) for l in ac_corr}

    def _members(bus_id: str) -> list[tuple[str, float]]:
        members = bus_membership_shares.get(str(bus_id), [])
        if members:
            return members
        zone = str(bus_country.get(str(bus_id), ""))
        return [(zone, 1.0)] if zone else []

    def _accumulate_directed_trade(*, year: int, week: int, src_bus: str, dst_bus: str, magnitude: float) -> None:
        if magnitude <= 1e-12:
            return
        zone_src = str(bus_country.get(src_bus, ""))
        zone_dst = str(bus_country.get(dst_bus, ""))
        if zone_src and zone_dst and zone_src != zone_dst:
            zone_pair_acc[(int(year), int(week), zone_src, zone_dst)] += float(magnitude)
        src_members = _members(src_bus)
        dst_members = _members(dst_bus)
        for country_src, share_src in src_members:
            for country_dst, share_dst in dst_members:
                if not country_src or not country_dst or country_src == country_dst:
                    continue
                country_pair_acc[(int(year), int(week), str(country_src), str(country_dst))] += float(magnitude) * float(share_src) * float(share_dst)

    # Element data that does not change between scenarios and weeks. A parent
    # corridor takes the endpoints of its first element in ac_corr order.
    ac_elements: list[tuple[str, str, float, float]] = []
    ac_parent_ends: dict[str, tuple[str, str, str, str]] = {}
    ac_parent_count: dict[str, int] = defaultdict(int)
    for l in ac_corr:
        n_from, n_to = ac_ends[l]
        total_cap = float(ac_fmax[l])
        parent_id = ac_parent.get(str(l), str(l))
        ac_elements.append((l, parent_id, total_cap, total_cap / max(1, int(ac_npar[l]))))
        ac_parent_ends.setdefault(
            parent_id,
            (str(n_from), str(n_to), str(bus_country.get(n_from, "")), str(bus_country.get(n_to, ""))),
        )
        ac_parent_count[parent_id] += 1
    ac_parents = sorted(ac_parent_ends)

    for y in years:
        for w in weeks:
            parent_flow = dict.fromkeys(ac_parents, 0.0)
            parent_available = dict.fromkeys(ac_parents, 0.0)
            for l, parent_id, total_cap, single_cap in ac_elements:
                available_cap = total_cap - single_cap * float(m_corr[l, w]) if line_maint else total_cap
                parent_flow[parent_id] += float(f_ac[y, l, w])
                parent_available[parent_id] += float(available_cap)

            for parent_id in ac_parents:
                bus_from, bus_to, zone_from, zone_to = ac_parent_ends[parent_id]
                flow = float(parent_flow[parent_id])
                bus_rows.append(
                    {
                        "year": int(y),
                        "week": int(w) + 1,
                        "element_type": "ac_corridor",
                        "element_id": str(parent_id),
                        "bus_from": bus_from,
                        "bus_to": bus_to,
                        "zone_from": zone_from,
                        "zone_to": zone_to,
                        "flow_mw": float(flow),
                        "abs_flow_mw": abs(float(flow)),
                        "available_capacity_mw": float(parent_available[parent_id]),
                        "model_element_count": int(ac_parent_count[parent_id]),
                    }
                )
                if flow >= 0.0:
                    _accumulate_directed_trade(year=int(y), week=int(w), src_bus=bus_from, dst_bus=bus_to, magnitude=float(flow))
                else:
                    _accumulate_directed_trade(year=int(y), week=int(w), src_bus=bus_to, dst_bus=bus_from, magnitude=float(-flow))

            for k in dc_links:
                n_from, n_to = dc_ends[k]
                total_cap = float(dc_pmax[k])
                single_cap = total_cap / max(1, int(dc_poles[k]))
                available_cap = total_cap - single_cap * float(m_dc[k, w]) if line_maint else total_cap
                flow = float(f_dc[y, k, w])
                bus_rows.append(
                    {
                        "year": int(y),
                        "week": int(w) + 1,
                        "element_type": "dc_link",
                        "element_id": str(k),
                        "bus_from": str(n_from),
                        "bus_to": str(n_to),
                        "zone_from": str(bus_country.get(n_from, "")),
                        "zone_to": str(bus_country.get(n_to, "")),
                        "flow_mw": float(flow),
                        "abs_flow_mw": abs(float(flow)),
                        "available_capacity_mw": float(available_cap),
                        "model_element_count": 1,
                    }
                )
                if flow >= 0.0:
                    _accumulate_directed_trade(year=int(y), week=int(w), src_bus=str(n_from), dst_bus=str(n_to), magnitude=float(flow))
                else:
                    _accumulate_directed_trade(year=int(y), week=int(w), src_bus=str(n_to), dst_bus=str(n_from), magnitude=float(-flow))

    zone_pair_rows = [
        {
            "year": int(year),
            "week": int(week) + 1,
            "zone_from": str(zone_from),
            "zone_to": str(zone_to),
            "net_flow_mw": float(value),
        }
        for (year, week, zone_from, zone_to), value in sorted(zone_pair_acc.items())
    ]
    # Directed flows by exporting and by importing side, in accumulation
    # order: a group sum adds the same values in the same order as the former
    # scan over all pairs for every row.
    zone_exports: dict[tuple[int, int, str], list[float]] = defaultdict(list)
    zone_imports: dict[tuple[int, int, str], list[float]] = defaultdict(list)
    for (year, week, zone_from, zone_to), value in zone_pair_acc.items():
        zone_exports[(year, week, zone_from)].append(value)
        zone_imports[(year, week, zone_to)].append(value)
    zone_trade_rows: list[dict[str, Any]] = []
    for y in years:
        for w in weeks:
            for zone in zone_set:
                export_mw = sum(float(value) for value in zone_exports.get((int(y), int(w), zone), ()))
                import_mw = sum(float(value) for value in zone_imports.get((int(y), int(w), zone), ()))
                zone_trade_rows.append(
                    {
                        "year": int(y),
                        "week": int(w) + 1,
                        "zone": str(zone),
                        "export_mw": float(export_mw),
                        "import_mw": float(import_mw),
                        "net_export_mw": float(export_mw - import_mw),
                    }
                )

    country_pair_rows = [
        {
            "year": int(year),
            "week": int(week) + 1,
            "country_from": str(country_from),
            "country_to": str(country_to),
            "net_flow_mw": float(value),
        }
        for (year, week, country_from, country_to), value in sorted(country_pair_acc.items())
    ]
    country_trade_rows: list[dict[str, Any]] = []
    trade_entities = sorted({str(country) for country in countries} | {str(key[2]) for key in country_pair_acc} | {str(key[3]) for key in country_pair_acc})
    country_exports: dict[tuple[int, int, str], list[float]] = defaultdict(list)
    country_imports: dict[tuple[int, int, str], list[float]] = defaultdict(list)
    for (year, week, country_from, country_to), value in country_pair_acc.items():
        country_exports[(year, week, country_from)].append(value)
        country_imports[(year, week, country_to)].append(value)
    for y in years:
        for w in weeks:
            for country in trade_entities:
                export_mw = sum(float(value) for value in country_exports.get((int(y), int(w), country), ()))
                import_mw = sum(float(value) for value in country_imports.get((int(y), int(w), country), ()))
                country_trade_rows.append(
                    {
                        "year": int(y),
                        "week": int(w) + 1,
                        "country": str(country).upper(),
                        "export_mw": float(export_mw),
                        "import_mw": float(import_mw),
                        "net_export_mw": float(export_mw - import_mw),
                    }
                )

    return {
        "df_bus_flows": pd.DataFrame(
            bus_rows,
            columns=[
                "year", "week", "element_type", "element_id", "bus_from", "bus_to",
                "zone_from", "zone_to", "flow_mw", "abs_flow_mw", "available_capacity_mw",
                "model_element_count",
            ],
        ),
        "df_zone_pair_flows": pd.DataFrame(
            zone_pair_rows,
            columns=["year", "week", "zone_from", "zone_to", "net_flow_mw"],
        ),
        "df_zone_trade": pd.DataFrame(
            zone_trade_rows,
            columns=["year", "week", "zone", "export_mw", "import_mw", "net_export_mw"],
        ),
        "df_country_pair_flows": pd.DataFrame(
            country_pair_rows,
            columns=["year", "week", "country_from", "country_to", "net_flow_mw"],
        ),
        "df_country_trade": pd.DataFrame(
            country_trade_rows,
            columns=["year", "week", "country", "export_mw", "import_mw", "net_export_mw"],
        ),
    }


def _extract_solution_outputs(
    *,
    ctx: dict[str, Any],
    mdl: dict[str, Any],
    m: gp.Model,
    ref_year: int,
    output_dir: Path,
    ntc: bool,
    line_maint: bool,
    objective_mode: str,
    primary_obj: str,
    objective_caps: dict[str, float] | None,
    output_suffix: str | None,
    write_outputs: bool,
    sol_count: int,
    objective_values: dict[str, float],
    stage_values: dict[str, Any],
    run_metrics_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect schedules, dispatch, and adequacy metrics from an incumbent.

    The Gurobi model must contain a solution. This boundary converts power
    columns back to MW and writes one-based schedule weeks. Keep physical
    metrics distinct from signed solver objective expressions.
    """
    years = ctx["years"]
    weeks = ctx["weeks"]
    countries = ctx["countries"]
    country_balance_zone = ctx.get("country_balance_zone", {})
    peak_load = ctx["peak_load"]
    weather_weight = ctx["weather_weight"]
    fr_req = ctx["fr_req"]
    groups = ctx["groups"]
    group_country = ctx["group_country"]
    group_bus = ctx["group_bus"]
    group_fuel = ctx["group_fuel"]
    group_tech = ctx["group_tech"]
    group_chp = ctx["group_chp"]
    n_units = ctx["n_units"]
    cap_unit_mw = ctx["cap_unit_mw"]
    cap_total_mw = ctx["cap_total_mw"]
    dur_rev_group = ctx["dur_rev_group"]
    dur_rev_group_long = ctx["dur_rev_group_long"]
    group_members = ctx["group_members"]
    groups_by_country = ctx["groups_by_country"]
    group_raw_fuel_type = ctx.get("group_raw_fuel_type", {})
    group_raw_plant_type = ctx.get("group_raw_plant_type", {})
    buses = ctx["buses"]
    bus_country = ctx["bus_country"]
    ac_corr = ctx["ac_corr"]
    ac_ends = ctx["ac_ends"]
    ac_fmax = ctx["ac_fmax"]
    ac_npar = ctx["ac_npar"]
    dc_links = ctx["dc_links"]
    dc_ends = ctx["dc_ends"]
    dc_pmax = ctx["dc_pmax"]
    dc_poles = ctx["dc_poles"]
    freq_corr = ctx["freq_corr"]
    dur_corr = ctx["dur_corr"]
    freq_dc = ctx["freq_dc"]
    dur_dc = ctx["dur_dc"]
    bess_cap_cn_bus = ctx["bess_cap_cn_bus"]
    hydro_stor_cn_bus = ctx["hydro_stor_cn_bus"]
    hydro_ror_cn_bus = ctx["hydro_ror_cn_bus"]
    other_res_cn_bus = ctx["other_res_cn_bus"]
    other_nonres_cn_bus = ctx["other_nonres_cn_bus"]
    dsr_cap_cn_bus = ctx["dsr_cap_cn_bus"]
    bus_by_country = ctx["bus_by_country"]
    bus_country_membership = ctx.get("bus_country_membership", {})
    sync_areas = ctx["sync_areas"]
    sync_area_buses = ctx["sync_area_buses"]
    sync_area_countries = ctx["sync_area_countries"]
    inertia_proximity = ctx["inertia_proximity"]
    group_inertia_h = ctx["group_inertia_h"]
    hydro_stor_inertia_h = ctx["hydro_stor_inertia_h"]
    hydro_ror_inertia_h = ctx["hydro_ror_inertia_h"]
    gas_fuel_codes = ctx["gas_fuel_codes"]
    omega = ctx["omega"]
    network_mode = str(ctx.get("network_mode", "opf"))
    flow_formulation = ctx["flow_formulation"]
    long_revision_min_share = ctx["long_revision_min_share"]
    long_revision_max_share = ctx["long_revision_max_share"]
    long_revision_enabled = bool(ctx.get("long_revision_enabled", DEFAULT_LONG_REVISION_ENABLED))
    bess_avail = ctx["bess_avail"]

    ens = mdl.get("ens")
    sys_res = mdl["sys_res"]
    gen_therm_group = mdl["gen_therm_group"]
    gen_gas_cn_node = mdl["gen_gas_cn_node"]
    gen_other_cn_node = mdl["gen_other_cn_node"]
    p_ror_cn_node = mdl["p_ror_cn_node"]
    p_hyd_cn_node = mdl["p_hyd_cn_node"]
    bess_cn_node = mdl["bess_cn_node"]
    res_cn_node = mdl["res_cn_node"]
    other_res_cn_node = mdl["other_res_cn_node"]
    other_nonres_cn_node = mdl["other_nonres_cn_node"]
    dsr_cn_node = mdl["dsr_cn_node"]
    a_group = mdl["a_group"]
    y_group_std = mdl["y_group_std"]
    y_group_long = mdl["y_group_long"]
    fr_load_cn_node = mdl.get("fr_load_cn_node")
    slack_rev_plant = mdl.get("slack_rev_plant")
    country_export_allowed = mdl.get("country_export_allowed")
    slack_country_self_supply = mdl.get("slack_country_self_supply")
    f_ac = mdl["f_ac"]
    f_dc = mdl["f_dc"]
    m_corr = mdl["m_corr"]
    s_corr = mdl["s_corr"]
    m_dc = mdl["m_dc"]
    s_dc = mdl["s_dc"]

    fp_out = Path(output_dir)
    df_run = pd.DataFrame()
    df_years = pd.DataFrame()
    df_groups = pd.DataFrame()
    df_units = pd.DataFrame()
    df_optimal = pd.DataFrame()
    df_adequacy = pd.DataFrame()
    df_inertia_sync = pd.DataFrame()
    df_inertia_bus = pd.DataFrame()
    df_sync_dispatch = pd.DataFrame()
    df_thermal_dispatch = pd.DataFrame()
    df_bus_flows = pd.DataFrame()
    df_zone_pair_flows = pd.DataFrame()
    df_zone_trade = pd.DataFrame()
    df_country_pair_flows = pd.DataFrame()
    df_country_trade = pd.DataFrame()
    df_europe_reliability = pd.DataFrame()
    df_line_capacity_margin = pd.DataFrame()
    df_acmaint = None
    df_dcmaint = None
    df_line_slack = None

    if sol_count > 0:
        # Solution values with one Gurobi call per variable family; the loops
        # below look them up by key.
        x_ens = _solution_values(m, ens)
        x_sys_res = _solution_values(m, sys_res)
        x_gen_therm_group = _solution_values(m, gen_therm_group)
        x_gen_gas_cn_node = _solution_values(m, gen_gas_cn_node)
        x_gen_other_cn_node = _solution_values(m, gen_other_cn_node)
        x_p_ror_cn_node = _solution_values(m, p_ror_cn_node)
        x_p_hyd_cn_node = _solution_values(m, p_hyd_cn_node)
        x_bess_cn_node = _solution_values(m, bess_cn_node)
        x_res_cn_node = _solution_values(m, res_cn_node)
        x_other_res_cn_node = _solution_values(m, other_res_cn_node)
        x_other_nonres_cn_node = _solution_values(m, other_nonres_cn_node)
        x_dsr_cn_node = _solution_values(m, dsr_cn_node)
        x_a_group = _solution_values(m, a_group)
        x_y_group_std = _solution_values(m, y_group_std)
        x_y_group_long = _solution_values(m, y_group_long)
        x_fr_load_cn_node = _solution_values(m, fr_load_cn_node)
        x_slack_rev_plant = _solution_values(m, slack_rev_plant)
        x_slack_country_self_supply = _solution_values(m, slack_country_self_supply)
        x_f_ac = _solution_values(m, f_ac)
        x_f_dc = _solution_values(m, f_dc)
        x_m_corr = _solution_values(m, m_corr)
        x_s_corr = _solution_values(m, s_corr)
        x_m_dc = _solution_values(m, m_dc)
        x_s_dc = _solution_values(m, s_dc)

        def _ens_value(year: int, country: str, week: int) -> float:
            return 0.0 if ens is None else float(x_ens[year, country, week])

        def _fr_load_value(year: int, country: str, week: int) -> float:
            if fr_load_cn_node is None:
                return 0.0
            return sum(float(x_fr_load_cn_node[year, country, n, week]) for n in bus_by_country.get(country, []))

        def _country_export_allowed_value(year: int, country: str, week: int) -> float:
            return _country_export_allowed_solution_value(
                country_export_allowed=country_export_allowed,
                country_balance_zone=country_balance_zone,
                year=year,
                country=country,
                week=week,
            )

        line_maint_country_limits = ctx.get("max_line_maint_units_per_country_week_by_country", {})
        line_maint_source_country_limits = ctx.get("max_line_maint_units_per_country_week_by_source_country", {})
        line_maint_default_limit = int(
            ctx.get("max_line_maint_units_per_country_week", MAX_MAINT_LINE_UNITS_PER_COUNTRY_WEEK)
        )
        line_maint_country_limit_values = (
            list(line_maint_country_limits.values())
            if isinstance(line_maint_country_limits, dict) and line_maint_country_limits
            else [line_maint_default_limit]
        )
        run_row = {
            "ref_year": ref_year,
            "status": int(m.Status),
            "status_name": _status_str(int(m.Status)),
            "sol_count": sol_count,
            "obj_val": float(getattr(m, "ObjVal", np.nan)),
            "best_bound": float(getattr(m, "ObjBound", np.nan)),
            "mip_gap": float(getattr(m, "MIPGap", np.nan)),
            "runtime_s": float(getattr(m, "Runtime", np.nan)),
            "node_count": float(getattr(m, "NodeCount", np.nan)),
            "simplex_iters": float(getattr(m, "IterCount", np.nan)),
            "barrier_iters": float(getattr(m, "BarIterCount", np.nan)),
            "num_vars": int(m.NumVars),
            "num_bin_vars": int(m.NumBinVars),
            "num_int_vars": int(m.NumIntVars),
            "num_constrs": int(m.NumConstrs),
            "num_qconstrs": int(getattr(m, "NumQConstrs", 0)),
            "num_nz": int(m.NumNZs),
            "objective_mode": str(objective_mode),
            "primary_obj": str(primary_obj),
            "objective_order": ",".join(stage_values.get("objective_order", [])),
            "objective_caps_json": json.dumps(objective_caps or {}, sort_keys=True),
            "ntc": int(bool(ntc)),
            "line_maint": int(bool(line_maint)),
            "network_mode": str(network_mode),
            "national_ed_capacity_source": str(ctx.get("national_ed_capacity_source", "")),
            "national_ed_balance_zones": len(ctx.get("balance_zones", [])),
            "flow_formulation": str(flow_formulation),
            "ac_network_parameterization": str(ctx.get("ac_network_parameterization", "")),
            "country_export_shortage_guard": int(bool(ctx.get("country_export_shortage_guard", DEFAULT_COUNTRY_EXPORT_SHORTAGE_GUARD))),
            "line_maint_max_units_per_country_week_default": int(line_maint_default_limit),
            "line_maint_max_units_per_country_week_min": int(min(line_maint_country_limit_values)),
            "line_maint_max_units_per_country_week_max": int(max(line_maint_country_limit_values)),
            "line_maint_max_units_per_country_week_json": json.dumps(
                line_maint_country_limits if isinstance(line_maint_country_limits, dict) else {},
                sort_keys=True,
            ),
            "line_maint_max_units_per_source_country_json": json.dumps(
                line_maint_source_country_limits if isinstance(line_maint_source_country_limits, dict) else {},
                sort_keys=True,
            ),
            "line_maint_max_border_maint_capacity_share": float(
                ctx.get(
                    "line_maint_max_border_maint_capacity_share",
                    DEFAULT_LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE,
                )
            ),
            "line_max_loading_factor": float(ctx.get("line_max_loading_factor", DEFAULT_LINE_MAX_LOADING_FACTOR)),
            "exact_single_line_outage": int(bool(ctx.get("exact_single_line_outage", False))),
            "disaggregate_parallel_ac_lines": int(bool(ctx.get("disaggregate_parallel_ac_lines", False))),
            "theta_bound_rad": _optional_float_output(ctx.get("theta_bound_rad", DEFAULT_THETA_BOUND_RAD)),
            "big_m_flow_factor": float(ctx.get("big_m_flow_factor", DEFAULT_BIG_M_FLOW_FACTOR)),
            "long_revision_enabled": int(bool(long_revision_enabled)),
            "long_revision_min_share": float(long_revision_min_share),
            "long_revision_max_share": float(long_revision_max_share),
            "long_revision_target_share": _optional_float_output(
                ctx.get("long_revision_target_share", DEFAULT_LONG_REVISION_TARGET_SHARE)
            ),
            "power_unit": str(ctx.get("power_unit", "MW")),
            "power_scaling_applied": int(bool(ctx.get("power_scaling_applied", False))),
            "power_scale_to_mw": float(ctx.get("power_scale_to_mw", 1.0)),
            "output_power_unit": "MW",
            "allow_ens": int(bool(ctx.get("allow_ens", True))),
        }
        run_row.update(_objective_output_columns(objective_values))
        total_expected_load = _capacity_reserve_total_expected_load(
            load_exp=ctx["load_exp"],
            countries=countries,
            weeks=weeks,
        )
        if ctx.get("europe_gross_reserve"):
            europe_reliability_rows = []
            for w in weeks:
                gross_reserve = float(ctx["europe_gross_reserve"][w])
                net_reserve = sum(float(x_sys_res[c, w]) for c in countries)
                europe_reliability_rows.append(
                    {
                        "week": int(w) + 1,
                        "gross_reserve_mw": gross_reserve,
                        "net_reserve_mw": net_reserve,
                        "thermal_maintenance_outage_mw": gross_reserve - net_reserve,
                        "reliability_index": net_reserve / gross_reserve,
                    }
                )
            df_europe_reliability = pd.DataFrame(europe_reliability_rows)
            europe_reliability_index = float(df_europe_reliability["reliability_index"].mean())
        else:
            df_europe_reliability = pd.DataFrame()
            europe_reliability_index = np.nan
        self_supply_slack_metrics = _country_self_supply_slack_solution_metrics(
            slack_country_self_supply=slack_country_self_supply,
            load_exp=ctx["load_exp"],
            omega=omega,
            countries=countries,
            weeks=weeks,
        )
        run_row["capacity_reserve_slack_penalty_m"] = float(ctx["capacity_reserve_slack_penalty_m"])
        run_row["country_self_supply_min_margin"] = _optional_float_output(ctx.get("country_self_supply_min_margin"))
        run_row["country_self_supply_hard"] = int(bool(ctx.get("country_self_supply_hard", DEFAULT_COUNTRY_SELF_SUPPLY_HARD)))
        run_row["country_self_supply_slack_penalty_m"] = float(
            ctx.get("country_self_supply_slack_penalty_m", DEFAULT_COUNTRY_SELF_SUPPLY_SLACK_PENALTY_M)
        )
        run_row["winter_protected_fuel_codes"] = ",".join(
            sorted(str(code).strip().upper() for code in ctx.get("winter_protected_fuel_codes", set()))
        )
        run_row["winter_protect_chp"] = int(bool(ctx.get("winter_protect_chp", DEFAULT_WINTER_PROTECT_CHP)))
        run_row["country_self_supply_slack_total_mw"] = float(self_supply_slack_metrics["total"])
        run_row["country_self_supply_slack_rel"] = float(self_supply_slack_metrics["rel"])
        if np.isfinite(europe_reliability_index):
            run_row["europe_reliability_index"] = float(europe_reliability_index)
        run_row["capacity_reserve_total_expected_load_mw"] = float(total_expected_load)
        line_capacity_metrics = _line_capacity_margin_solution_metrics(
            weeks=weeks,
            ac_corr=ac_corr,
            ac_fmax=ac_fmax,
            ac_npar=ac_npar,
            m_corr=m_corr,
            dc_links=dc_links,
            dc_pmax=dc_pmax,
            dc_poles=dc_poles,
            m_dc=m_dc,
        )
        power_scale_to_mw = float(ctx.get("power_scale_to_mw", 1.0))
        run_row["z_line_capacity_margin"] = float(line_capacity_metrics["z"])
        run_row["weighted_line_capacity_margin"] = float(line_capacity_metrics["weighted_margin"])
        run_row["line_capacity_installed_mw"] = float(line_capacity_metrics["installed_capacity_mw"]) * power_scale_to_mw
        run_row["line_capacity_min_available_mw"] = float(line_capacity_metrics["min_available_capacity_mw"]) * power_scale_to_mw
        run_row["line_capacity_mean_available_mw"] = float(line_capacity_metrics["mean_available_capacity_mw"]) * power_scale_to_mw
        installed_line_capacity = float(line_capacity_metrics["installed_capacity_mw"])
        line_capacity_rows = []
        for w in weeks:
            maintained_ac = sum(
                max(0.0, float(ac_fmax.get(l, 0.0))) / max(1, int(ac_npar.get(l, 1))) * float(x_m_corr[l, w])
                for l in ac_corr
            )
            maintained_dc = sum(
                max(0.0, float(dc_pmax.get(k, 0.0))) / max(1, int(dc_poles.get(k, 1))) * float(x_m_dc[k, w])
                for k in dc_links
            )
            maintained_total = float(maintained_ac) + float(maintained_dc)
            available_total = max(0.0, installed_line_capacity - maintained_total)
            line_capacity_rows.append(
                {
                    "week": int(w) + 1,
                    "installed_capacity_mw": installed_line_capacity,
                    "maintained_ac_capacity_mw": float(maintained_ac),
                    "maintained_dc_capacity_mw": float(maintained_dc),
                    "maintained_capacity_mw": float(maintained_total),
                    "available_capacity_mw": float(available_total),
                    "available_capacity_share": (
                        float(available_total) / installed_line_capacity
                        if installed_line_capacity > 0.0
                        else 0.0
                    ),
                }
            )
        df_line_capacity_margin = pd.DataFrame(line_capacity_rows).sort_values(["week"]).reset_index(drop=True)
        ens_value = _objective_value_from_dict(objective_values, "ens")
        if np.isfinite(ens_value):
            run_row["ens_rel"] = float(ens_value) / float(total_expected_load)
        for key, value in (run_metrics_extra or {}).items():
            run_row[str(key)] = value

        year_rows = []
        for y in years:
            ens_sum = sum(_ens_value(y, c, w) for c in countries for w in weeks)
            dsr_sum = sum(float(x_dsr_cn_node[y, c, n, w]) for c in countries for n in bus_by_country.get(c, []) for w in weeks)
            flow_total = sum(abs(float(x_f_ac[y, l, w])) for l in ac_corr for w in weeks)
            flow_total += sum(abs(float(x_f_dc[y, k, w])) for k in dc_links for w in weeks)
            year_row = {
                "ref_year": ref_year,
                "year": y,
                "weather_weight": float(weather_weight[y]),
                "ens_mw": ens_sum,
                "dsr_dispatch_mw": dsr_sum,
                "weighted_ens": float(weather_weight[y]) * ens_sum,
                "flow_total_abs_mw": flow_total,
            }
            if slack_rev_plant is not None:
                year_row["rev_slack_total"] = sum(float(x_slack_rev_plant[c, w]) for c in countries for w in weeks)
            year_rows.append(year_row)

        df_run = pd.DataFrame([run_row])
        df_years = pd.DataFrame(year_rows).sort_values(["ref_year", "year"]).reset_index(drop=True)

        optimal_rows = []
        if line_maint:
            ac_lines_by_country = {
                c: [l for l in ac_corr if c in {bus_country[ac_ends[l][0]], bus_country[ac_ends[l][1]]}]
                for c in countries
            }
            dc_links_by_country = {
                c: [k for k in dc_links if c in {bus_country[dc_ends[k][0]], bus_country[dc_ends[k][1]]}]
                for c in countries
            }
        for c in countries:
            for w in weeks:
                country_groups = groups_by_country[c]
                avl_tot = sum(cap_unit_mw[g] * float(x_a_group[g, w]) for g in country_groups)
                avl_gas = sum(
                    cap_unit_mw[g] * float(x_a_group[g, w])
                    for g in country_groups
                    if group_fuel[g] in gas_fuel_codes
                )
                avl_hydro_stor = np.mean(
                    [sum(float(hydro_stor_cn_bus.get((y, c, n, w), 0.0)) for n in bus_by_country.get(c, [])) for y in years]
                )
                avl_hydro_ror = np.mean(
                    [sum(float(hydro_ror_cn_bus.get((y, c, n, w), 0.0)) for n in bus_by_country.get(c, [])) for y in years]
                )
                avl_bess = np.mean(
                    [sum(float(bess_cap_cn_bus.get((y, c, n, w), 0.0)) * float(bess_avail) for n in bus_by_country.get(c, [])) for y in years]
                )
                avl_other_res = np.mean(
                    [sum(float(other_res_cn_bus.get((y, c, n, w), 0.0)) for n in bus_by_country.get(c, [])) for y in years]
                )
                avl_other_nonres = np.mean(
                    [
                        sum(float(other_nonres_cn_bus.get((y, c, n, w), 0.0)) for n in bus_by_country.get(c, []))
                        for y in years
                    ]
                )
                avl_dsr = np.mean(
                    [
                        sum(float(dsr_cap_cn_bus.get((y, c, n, w), 0.0)) for n in bus_by_country.get(c, []))
                        for y in years
                    ]
                )
                revision_plants_tot_mw = sum(
                    cap_unit_mw[g] * max(0.0, float(n_units[g]) - float(x_a_group[g, w]))
                    for g in country_groups
                )
                revision_plants_tot_no = sum(
                    max(0.0, float(n_units[g]) - float(x_a_group[g, w]))
                    for g in country_groups
                )
                revision_lines_tot_no = (
                    sum(float(x_m_corr[l, w]) for l in ac_lines_by_country[c])
                    + sum(float(x_m_dc[k, w]) for k in dc_links_by_country[c])
                    if line_maint else 0.0
                )
                optimal_row = {
                    "country": c.upper(),
                    "week": int(w) + 1,
                    "mean_weekly_load_mw": float(np.mean([peak_load[y][c][w] for y in years])),
                    "expected_load_mw": float(ctx["load_exp"][(c, w)]),
                    "fr_requirement_mw": float(fr_req.get(c, 0.0)),
                    "capacity_reserve_support_mw": float(ctx["capacity_reserve_support_exp"][(c, w)]),
                    "avail_therm_mw": avl_tot,
                    "avail_gas_mw": avl_gas,
                    "avail_hydro_stor_mw": avl_hydro_stor,
                    "avail_hydro_ror_mw": avl_hydro_ror,
                    "avail_bess_mw": avl_bess,
                    "avail_other_res_mw": avl_other_res,
                    "avail_other_nonres_mw": avl_other_nonres,
                    "avail_dsr_mw": avl_dsr,
                    "reserve_margin_mw": float(x_sys_res[c, w]),
                    "reserve_margin_rel": float(x_sys_res[c, w]) / _capacity_margin_load_denom(ctx["load_exp"], c, w),
                    "reserve_weight": float(omega[(c, w)]),
                    "reserve_weighted": float(omega[(c, w)]) * float(x_sys_res[c, w]),
                    "reserve_weighted_rel": float(omega[(c, w)])
                    * float(x_sys_res[c, w])
                    / _capacity_margin_load_denom(ctx["load_exp"], c, w),
                    "revision_plants_tot_mw": revision_plants_tot_mw,
                    "revision_plants_tot_no": revision_plants_tot_no,
                    "revision_lines_tot_no": revision_lines_tot_no,
                }
                if slack_rev_plant is not None:
                    optimal_row["slack_rev_plant"] = float(x_slack_rev_plant[c, w])
                if ctx.get("country_self_supply_min_margin") is not None:
                    self_supply_target = _self_supply_constraint_rhs(
                        country_self_supply_min_margin=ctx.get("country_self_supply_min_margin"),
                        load_exp=ctx["load_exp"],
                        country=c,
                        week=w,
                    )
                    optimal_row["country_self_supply_target_margin_rel"] = float(ctx["country_self_supply_min_margin"])
                    optimal_row["country_self_supply_target_mw"] = float(self_supply_target)
                    optimal_row["country_self_supply_slack_mw"] = (
                        float(x_slack_country_self_supply[c, w])
                        if slack_country_self_supply is not None
                        else 0.0
                    )
                optimal_rows.append(optimal_row)
        df_optimal = pd.DataFrame(optimal_rows).sort_values(["country", "week"]).reset_index(drop=True)

        starts_std_by_group_week = {(g, w): float(x_y_group_std[g, w]) for g in groups for w in weeks}
        starts_long_by_group_week = (
            {(g, w): float(x_y_group_long[g, w]) for g in groups for w in weeks}
            if y_group_long is not None
            else {(g, w): 0.0 for g in groups for w in weeks}
        )
        df_groups, df_units = _expand_group_start_outputs(
            groups=groups,
            weeks=weeks,
            starts_std_by_group_week=starts_std_by_group_week,
            starts_long_by_group_week=starts_long_by_group_week,
            group_members=group_members,
            group_country=group_country,
            group_bus=group_bus,
            group_fuel=group_fuel,
            group_tech=group_tech,
            group_chp=group_chp,
            n_units=n_units,
            cap_unit_mw=cap_unit_mw,
            cap_total_mw=cap_total_mw,
            dur_rev_group=dur_rev_group,
            dur_rev_group_long=dur_rev_group_long,
        )

        df_inertia_sync, df_inertia_bus, country_inertia, df_sync_dispatch = _compute_inertia_outputs(
            years=years,
            weeks=weeks,
            countries=countries,
            peak_load=peak_load,
            peak_load_bus=ctx["peak_load_bus"],
            bus_by_country=bus_by_country,
            hydro_stor_cn_bus=hydro_stor_cn_bus,
            hydro_ror_cn_bus=hydro_ror_cn_bus,
            sync_areas=sync_areas,
            sync_area_buses=sync_area_buses,
            sync_area_countries=sync_area_countries,
            inertia_proximity=inertia_proximity,
            group_country=group_country,
            group_bus=group_bus,
            group_fuel=group_fuel,
            group_raw_fuel_type=ctx.get("group_raw_fuel_type", {}),
            cap_unit_mw=cap_unit_mw,
            group_inertia_h=group_inertia_h,
            a_group=x_a_group,
            groups=groups,
            hydro_stor_inertia_h=hydro_stor_inertia_h,
            hydro_ror_inertia_h=hydro_ror_inertia_h,
            bus_country=bus_country,
            gen_therm_group=x_gen_therm_group,
            p_hyd_cn_node=x_p_hyd_cn_node,
            p_ror_cn_node=x_p_ror_cn_node,
            dsr_cn_node=x_dsr_cn_node,
        )

        thermal_dispatch_rows = []
        for y in years:
            for w in weeks:
                for g in groups:
                    gen_mw = float(x_gen_therm_group[y, g, w])
                    if gen_mw <= 1e-9:
                        continue
                    thermal_dispatch_rows.append(
                        {
                            "year": int(y),
                            "week": int(w) + 1,
                            "group_id": str(g),
                            "country": str(group_country[g]).upper(),
                            "bus": str(group_bus[g]),
                            "fuel_code": str(group_fuel.get(g, "")).upper(),
                            "tech": str(group_tech.get(g, "")),
                            "chp_flag": int(bool(group_chp.get(g, False))),
                            "raw_fuel_type": str(group_raw_fuel_type.get(g, "")),
                            "raw_plant_type": str(group_raw_plant_type.get(g, "")),
                            "available_units": float(x_a_group[g, w]),
                            "available_capacity_mw": float(cap_unit_mw[g]) * float(x_a_group[g, w]),
                            "dispatch_mw": gen_mw,
                        }
                    )
        df_thermal_dispatch = (
            pd.DataFrame(thermal_dispatch_rows).sort_values(["year", "week", "country", "bus", "group_id"]).reset_index(drop=True)
            if thermal_dispatch_rows
            else pd.DataFrame(
                columns=[
                    "year",
                    "week",
                    "group_id",
                    "country",
                    "bus",
                    "fuel_code",
                    "tech",
                    "chp_flag",
                    "raw_fuel_type",
                    "raw_plant_type",
                    "available_units",
                    "available_capacity_mw",
                    "dispatch_mw",
                ]
            )
        )

        flow_outputs = _collect_flow_output_frames(
            years=years,
            weeks=weeks,
            countries=countries,
            buses=buses,
            bus_country=bus_country,
            bus_membership_shares=_build_bus_membership_shares(bus_country_membership=bus_country_membership),
            ac_corr=ac_corr,
            ac_ends=ac_ends,
            ac_fmax=ac_fmax,
            ac_npar=ac_npar,
            ac_parent_corridor=ctx.get("ac_parent_corridor"),
            dc_links=dc_links,
            dc_ends=dc_ends,
            dc_pmax=dc_pmax,
            dc_poles=dc_poles,
            line_maint=line_maint,
            f_ac=x_f_ac,
            f_dc=x_f_dc,
            m_corr=x_m_corr,
            m_dc=x_m_dc,
        )
        df_bus_flows = flow_outputs["df_bus_flows"].sort_values(["year", "week", "element_type", "element_id"]).reset_index(drop=True)
        df_zone_pair_flows = flow_outputs["df_zone_pair_flows"].sort_values(["year", "week", "zone_from", "zone_to"]).reset_index(drop=True)
        df_zone_trade = flow_outputs["df_zone_trade"].sort_values(["year", "week", "zone"]).reset_index(drop=True)
        df_country_pair_flows = flow_outputs["df_country_pair_flows"].sort_values(["year", "week", "country_from", "country_to"]).reset_index(drop=True)
        df_country_trade = flow_outputs["df_country_trade"].sort_values(["year", "week", "country"]).reset_index(drop=True)
        country_trade_lookup = {
            (int(row.year), str(row.country).upper(), int(row.week)): (float(row.export_mw), float(row.import_mw))
            for row in df_country_trade.itertuples(index=False)
        }

        sync_thermal_dispatch: dict[tuple[int, int, str], float] = {}
        if not df_sync_dispatch.empty:
            thermal_sync = df_sync_dispatch.loc[df_sync_dispatch["resource_kind"] == "thermal_group"]
            thermal_synced_mw = thermal_sync["synced_mw"]
            for (year, week, country), positions in thermal_sync.groupby(["year", "week", "country"], sort=False).indices.items():
                sync_thermal_dispatch[(int(year), int(week), str(country))] = float(thermal_synced_mw.iloc[positions].sum())

        adequacy_rows = []
        for y in years:
            for c in countries:
                for w in weeks:
                    export_mw, import_mw = country_trade_lookup.get((int(y), str(c).upper(), int(w) + 1), (0.0, 0.0))
                    other_nonres_gen_mw = sum(float(x_other_nonres_cn_node[y, c, n, w]) for n in bus_by_country.get(c, []))
                    dsr_dispatch_mw = sum(float(x_dsr_cn_node[y, c, n, w]) for n in bus_by_country.get(c, []))
                    adequacy_rows.append(
                        {
                            "year": y,
                            "country": c.upper(),
                            "week": int(w) + 1,
                            "weather_weight": float(weather_weight[y]),
                            "peak_load_mw": float(peak_load[y][c][w]),
                            "dsr_dispatch_mw": dsr_dispatch_mw,
                            "net_load_after_dsr_mw": max(0.0, float(peak_load[y][c][w]) - dsr_dispatch_mw),
                            "ens_mw": _ens_value(y, c, w),
                            "gas_therm_gen_mw": sum(float(x_gen_gas_cn_node[y, c, n, w]) for n in bus_by_country.get(c, [])),
                            "other_therm_gen_mw": sum(float(x_gen_other_cn_node[y, c, n, w]) for n in bus_by_country.get(c, [])),
                            "bess_gen_mw": sum(float(x_bess_cn_node[y, c, n, w]) for n in bus_by_country.get(c, [])),
                            "ror_gen_mw": sum(float(x_p_ror_cn_node[y, c, n, w]) for n in bus_by_country.get(c, [])),
                            "hydro_gen_mw": sum(float(x_p_hyd_cn_node[y, c, n, w]) for n in bus_by_country.get(c, [])),
                            "res_gen_mw": sum(float(x_res_cn_node[y, c, n, w]) for n in bus_by_country.get(c, [])),
                            "other_res_gen_mw": sum(float(x_other_res_cn_node[y, c, n, w]) for n in bus_by_country.get(c, [])),
                            "other_nonres_gen_mw": other_nonres_gen_mw,
                            "fr_req_mw": float(fr_req.get(c, 0.0)),
                            "fr_load_adder_mw": _fr_load_value(y, c, w),
                            "country_export_allowed": _country_export_allowed_value(y, c, w),
                            "reserve_margin_mw": float(x_sys_res[c, w]),
                            "reserve_margin_rel": float(x_sys_res[c, w]) / _capacity_margin_load_denom(ctx["load_exp"], c, w),
                            "reserve_weight": float(omega[(c, w)]),
                            "reserve_weighted": float(omega[(c, w)]) * float(x_sys_res[c, w]),
                            "reserve_weighted_rel": float(omega[(c, w)])
                            * float(x_sys_res[c, w])
                            / _capacity_margin_load_denom(ctx["load_exp"], c, w),
                            "inertia_country_s": float(country_inertia.get((y, c, w), 0.0)),
                            "sync_thermal_dispatch_mw": sync_thermal_dispatch.get((int(y), int(w) + 1, str(c).upper()), 0.0),
                            "export_mw": export_mw,
                            "import_mw": import_mw,
                        }
                    )
        df_adequacy = pd.DataFrame(adequacy_rows).sort_values(["year", "week", "country"]).reset_index(drop=True)
        if not df_optimal.empty:
            mean_country_inertia = {
                (str(c).upper(), int(w) + 1): float(np.mean([country_inertia.get((y, c, w), 0.0) for y in years]))
                for c in countries
                for w in weeks
            }
            df_optimal["mean_inertia_country_s"] = df_optimal.apply(
                lambda row: float(mean_country_inertia.get((str(row["country"]).upper(), int(row["week"])), 0.0)),
                axis=1,
            )

        if line_maint:
            ac_rows = []
            ac_parent = {str(l): str(ctx.get("ac_parent_corridor", {}).get(str(l), str(l))) for l in ac_corr}
            ac_by_parent: dict[str, list[str]] = defaultdict(list)
            for l in ac_corr:
                ac_by_parent[ac_parent[str(l)]].append(str(l))
            for parent_id, parent_lines in sorted(ac_by_parent.items()):
                first_line = parent_lines[0]
                c_from = bus_country[ac_ends[first_line][0]].upper()
                c_to = bus_country[ac_ends[first_line][1]].upper()
                n_parallel = sum(int(ac_npar[l]) for l in parent_lines)
                cap_total = sum(float(ac_fmax[l]) for l in parent_lines)
                cap_single = cap_total / max(1, n_parallel)
                for w in weeks:
                    starts_n = round(sum(float(x_s_corr[l, w]) for l in parent_lines))
                    active_n = round(sum(float(x_m_corr[l, w]) for l in parent_lines))
                    if starts_n <= 0 and active_n <= 0:
                        continue
                    started_cap = sum(
                        float(ac_fmax[l]) / max(1, int(ac_npar[l])) * float(x_s_corr[l, w])
                        for l in parent_lines
                    )
                    maintained_cap = sum(
                        float(ac_fmax[l]) / max(1, int(ac_npar[l])) * float(x_m_corr[l, w])
                        for l in parent_lines
                    )
                    available_cap = cap_total - maintained_cap
                    maintained_share = maintained_cap / cap_total if cap_total > 0.0 else np.nan
                    available_share = available_cap / cap_total if cap_total > 0.0 else np.nan
                    ac_rows.append(
                        {
                            "corridor_id": parent_id,
                            "country_from": c_from,
                            "country_to": c_to,
                            "week_start": int(w) + 1,
                            "starts_n": starts_n,
                            "active_n": active_n,
                            "annual_maint_events_per_line": int(freq_corr[first_line]),
                            "event_dur_weeks": int(dur_corr[first_line]),
                            "annual_maint_weeks_per_line": int(freq_corr[first_line]) * int(dur_corr[first_line]),
                            "n_parallel_total": n_parallel,
                            "cap_total_mw": cap_total,
                            "cap_single_mw": cap_single,
                            "started_capacity_mw": started_cap,
                            "maintained_capacity_mw": maintained_cap,
                            "available_capacity_mw": available_cap,
                            "maintained_capacity_share": maintained_share,
                            "available_capacity_share": available_share,
                            "model_element_count": len(parent_lines),
                        }
                    )
            df_acmaint = pd.DataFrame(ac_rows)

            dc_rows = []
            for k in dc_links:
                c_from = bus_country[dc_ends[k][0]].upper()
                c_to = bus_country[dc_ends[k][1]].upper()
                n_parallel = int(dc_poles[k])
                cap_total = float(dc_pmax[k])
                cap_single = cap_total / max(1, n_parallel)
                for w in weeks:
                    starts_n = round(float(x_s_dc[k, w]))
                    active_n = round(float(x_m_dc[k, w]))
                    if starts_n <= 0 and active_n <= 0:
                        continue
                    started_cap = cap_single * starts_n
                    maintained_cap = cap_single * active_n
                    available_cap = cap_total - maintained_cap
                    maintained_share = maintained_cap / cap_total if cap_total > 0.0 else np.nan
                    available_share = available_cap / cap_total if cap_total > 0.0 else np.nan
                    dc_rows.append(
                        {
                            "dc_id": k,
                            "country_from": c_from,
                            "country_to": c_to,
                            "week_start": int(w) + 1,
                            "starts_n": starts_n,
                            "active_n": active_n,
                            "annual_maint_events_per_pole": int(freq_dc[k]),
                            "event_dur_weeks": int(dur_dc[k]),
                            "annual_maint_weeks_per_pole": int(freq_dc[k]) * int(dur_dc[k]),
                            "n_poles_total": n_parallel,
                            "pmax_total_mw": cap_total,
                            "pmax_single_mw": cap_single,
                            "started_capacity_mw": started_cap,
                            "maintained_capacity_mw": maintained_cap,
                            "available_capacity_mw": available_cap,
                            "maintained_capacity_share": maintained_share,
                            "available_capacity_share": available_share,
                        }
                    )
            df_dcmaint = pd.DataFrame(dc_rows)

        power_scale_to_mw = float(ctx.get("power_scale_to_mw", 1.0))
        if abs(power_scale_to_mw - 1.0) > 1e-12:
            _opf_log(f"Converting output power columns from {ctx.get('power_unit', 'model unit')} to MW")
            df_years = _convert_output_power_columns_to_mw(df_years, power_scale_to_mw)
            df_groups = _convert_output_power_columns_to_mw(df_groups, power_scale_to_mw)
            df_units = _convert_output_power_columns_to_mw(df_units, power_scale_to_mw)
            df_optimal = _convert_output_power_columns_to_mw(df_optimal, power_scale_to_mw)
            df_adequacy = _convert_output_power_columns_to_mw(df_adequacy, power_scale_to_mw)
            df_inertia_sync = _convert_output_power_columns_to_mw(df_inertia_sync, power_scale_to_mw)
            df_inertia_bus = _convert_output_power_columns_to_mw(df_inertia_bus, power_scale_to_mw)
            df_sync_dispatch = _convert_output_power_columns_to_mw(df_sync_dispatch, power_scale_to_mw)
            df_thermal_dispatch = _convert_output_power_columns_to_mw(df_thermal_dispatch, power_scale_to_mw)
            df_bus_flows = _convert_output_power_columns_to_mw(df_bus_flows, power_scale_to_mw)
            df_zone_pair_flows = _convert_output_power_columns_to_mw(df_zone_pair_flows, power_scale_to_mw)
            df_zone_trade = _convert_output_power_columns_to_mw(df_zone_trade, power_scale_to_mw)
            df_country_pair_flows = _convert_output_power_columns_to_mw(df_country_pair_flows, power_scale_to_mw)
            df_country_trade = _convert_output_power_columns_to_mw(df_country_trade, power_scale_to_mw)
            df_europe_reliability = _convert_output_power_columns_to_mw(df_europe_reliability, power_scale_to_mw)
            df_line_capacity_margin = _convert_output_power_columns_to_mw(df_line_capacity_margin, power_scale_to_mw)
            df_acmaint = _convert_output_power_columns_to_mw(df_acmaint, power_scale_to_mw)
            df_dcmaint = _convert_output_power_columns_to_mw(df_dcmaint, power_scale_to_mw)

        if write_outputs:
            _write_solution_outputs(
                output_dir=fp_out,
                ntc=ntc,
                line_maint=line_maint,
                output_suffix=output_suffix,
                df_run=df_run,
                df_years=df_years,
                df_groups=df_groups,
                df_units=df_units,
                df_optimal=df_optimal,
                df_adequacy=df_adequacy,
                df_inertia_sync=df_inertia_sync,
                df_inertia_bus=df_inertia_bus,
                df_sync_dispatch=df_sync_dispatch,
                df_thermal_dispatch=df_thermal_dispatch,
                df_bus_flows=df_bus_flows,
                df_zone_pair_flows=df_zone_pair_flows,
                df_zone_trade=df_zone_trade,
                df_country_pair_flows=df_country_pair_flows,
                df_country_trade=df_country_trade,
                df_europe_reliability=df_europe_reliability,
                df_line_capacity_margin=df_line_capacity_margin,
                df_acmaint=df_acmaint,
                df_dcmaint=df_dcmaint,
            )

    return {
        "df_run": df_run,
        "df_years": df_years,
        "df_groups": df_groups,
        "df_units": df_units,
        "df_optimal": df_optimal,
        "df_adequacy": df_adequacy,
        "df_inertia_sync": df_inertia_sync,
        "df_inertia_bus": df_inertia_bus,
        "df_sync_dispatch": df_sync_dispatch,
        "df_thermal_dispatch": df_thermal_dispatch,
        "df_bus_flows": df_bus_flows,
        "df_zone_pair_flows": df_zone_pair_flows,
        "df_zone_trade": df_zone_trade,
        "df_country_pair_flows": df_country_pair_flows,
        "df_country_trade": df_country_trade,
        "df_europe_reliability": df_europe_reliability,
        "df_line_capacity_margin": df_line_capacity_margin,
        "df_acmaint": df_acmaint,
        "df_dcmaint": df_dcmaint,
        "df_line_slack": df_line_slack,
    }
