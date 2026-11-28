"""Input context and named maintenance, transport, and DC-OPF constraints.

Maintenance decisions are shared by weather scenarios; dispatch is scenario-
and week-specific. National ED retains balances and transfer limits, not KVL.
See docs/methods.md for units, outage semantics, and export-guard assumptions."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

from .cycle_flow import CycleFlowFormulation
from .network_build import AC_NETWORK_PARAMETERIZATION_ID
from .solver_common import (
    DEFAULT_BENDERS_BETA_TOLERANCE,
    DEFAULT_BIG_M_FLOW_FACTOR,
    DEFAULT_CAPACITY_RESERVE_SLACK_PENALTY_M,
    DEFAULT_COUNTRY_EXPORT_SHORTAGE_GUARD,
    DEFAULT_COUNTRY_SELF_SUPPLY_HARD,
    DEFAULT_COUNTRY_SELF_SUPPLY_MIN_MARGIN,
    DEFAULT_COUNTRY_SELF_SUPPLY_SLACK_PENALTY_M,
    DEFAULT_DSR_ACTIVATION_COST_EUR_MWH,
    DEFAULT_LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE,
    DEFAULT_LINE_MAX_LOADING_FACTOR,
    DEFAULT_LONG_REVISION_ENABLED,
    DEFAULT_LONG_REVISION_TARGET_SHARE,
    DEFAULT_MISSING_MARGINAL_COST_EUR_MWH,
    DEFAULT_THETA_BOUND_RAD,
    DEFAULT_VOLL_EUR_MWH,
    DEFAULT_WINTER_PROTECT_CHP,
    DEFAULT_WINTER_PROTECTED_FUEL_CODES,
    MAX_MAINT_LINE_UNITS_PER_COUNTRY_WEEK,
    PTDF_COEFF_TOL,
    _build_output_suffix,
    _cap_non_nuclear_long_revision_duration,
    _chp_revision_start_allowed,
    _finish_phase,
    _is_winter_protected_group,
    _normalize_network_mode,
    _normalize_weather_weights,
    _normalize_winter_protected_fuel_codes,
    _opf_log,
    _recourse_weights,
    _safe_int_value,
    _write_output_frame,
)
from .solver_objectives import (
    _add_country_self_supply_constraint,
    _available_thermal_inertia_expr,
    _build_europe_gross_reserve,
    _build_long_revision_target_plan,
    _capacity_reserve_total_expected_load,
    _country_self_supply_slack_power_expression,
    _country_self_supply_slack_rel_expression,
    _installed_line_capacity_total,
    _installed_thermal_inertia_potential,
    _line_available_capacity_expr,
    _normalize_optional_nonnegative_float,
    _normalize_optional_share,
)


def _build_ac_components(
    buses: list[str],
    ac_corridors: list[str],
    ac_endpoints: dict[str, tuple[str, str]],
) -> list[list[str]]:
    adjacency = {str(bus): set() for bus in buses}
    for corr in ac_corridors:
        n0, n1 = ac_endpoints[str(corr)]
        adjacency.setdefault(str(n0), set()).add(str(n1))
        adjacency.setdefault(str(n1), set()).add(str(n0))

    components: list[list[str]] = []
    seen: set[str] = set()
    for bus in buses:
        bus = str(bus)
        if bus in seen:
            continue
        stack = [bus]
        comp: list[str] = []
        seen.add(bus)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adjacency.get(cur, set()):
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        components.append(sorted(comp))
    return components


def _build_flow_incidence_indices(
    *,
    buses: list[str],
    ac_corr: list[str],
    ac_ends: dict[str, tuple[str, str]],
    dc_links: list[str],
    dc_ends: dict[str, tuple[str, str]],
) -> dict[str, dict[str, list[str]]]:
    """Index incoming and outgoing network elements once per topology."""
    indices = {
        "ac_in_by_bus": {str(bus): [] for bus in buses},
        "ac_out_by_bus": {str(bus): [] for bus in buses},
        "dc_in_by_bus": {str(bus): [] for bus in buses},
        "dc_out_by_bus": {str(bus): [] for bus in buses},
    }
    for line in ac_corr:
        bus_from, bus_to = ac_ends[str(line)]
        indices["ac_out_by_bus"].setdefault(str(bus_from), []).append(str(line))
        indices["ac_in_by_bus"].setdefault(str(bus_to), []).append(str(line))
    for link in dc_links:
        bus_from, bus_to = dc_ends[str(link)]
        indices["dc_out_by_bus"].setdefault(str(bus_from), []).append(str(link))
        indices["dc_in_by_bus"].setdefault(str(bus_to), []).append(str(link))
    return indices


def _build_ptdf_terms_by_line(
    *,
    buses: list[str],
    ac_corr: list[str],
    ac_ends: dict[str, tuple[str, str]],
    ac_b: dict[str, float],
) -> dict[str, list[tuple[str, float]]]:
    if not ac_corr:
        return {}
    ptdf, _ = _build_component_ptdf(buses, ac_corr, ac_ends, ac_b)
    return {
        str(line): [
            (str(bus), float(ptdf[(line, bus)]))
            for bus in buses
            if abs(float(ptdf.get((line, bus), 0.0))) > PTDF_COEFF_TOL
        ]
        for line in ac_corr
    }


def _theta_bounds_for_formulation(
    *,
    flow_formulation: str,
    theta_bound_rad: float | None = DEFAULT_THETA_BOUND_RAD,
) -> tuple[float, float]:
    if str(flow_formulation).strip().lower() != "theta":
        return -GRB.INFINITY, GRB.INFINITY
    if theta_bound_rad is None:
        return -GRB.INFINITY, GRB.INFINITY
    bound = float(theta_bound_rad)
    if bound <= 0.0:
        return -GRB.INFINITY, GRB.INFINITY
    return -bound, bound


def _ac_ohm_big_m(*, flow_capacity: float, big_m_flow_factor: float = DEFAULT_BIG_M_FLOW_FACTOR) -> float:
    # Equivalent to |b| * factor * (Fmax / |b|), but numerically tied directly to the flow scale.
    factor = float(big_m_flow_factor)
    if factor <= 0.0:
        raise ValueError("big_m_flow_factor must be positive.")
    return factor * max(0.0, abs(float(flow_capacity)))


def _build_component_ptdf(
    buses: list[str],
    ac_corridors: list[str],
    ac_endpoints: dict[str, tuple[str, str]],
    ac_b: dict[str, float],
) -> tuple[dict[tuple[str, str], float], dict[str, str]]:
    ptdf: dict[tuple[str, str], float] = {}
    slack_by_component: dict[str, str] = {}

    components = _build_ac_components(buses, ac_corridors, ac_endpoints)
    for component in components:
        comp_set = set(component)
        comp_lines = [
            corr for corr in ac_corridors
            if str(ac_endpoints[str(corr)][0]) in comp_set and str(ac_endpoints[str(corr)][1]) in comp_set
        ]
        if not comp_lines:
            continue

        slack_bus = str(component[0])
        for bus in component:
            slack_by_component[str(bus)] = slack_bus

        bus_index = {str(bus): idx for idx, bus in enumerate(component)}
        keep_buses = [str(bus) for bus in component if str(bus) != slack_bus]
        keep_index = [bus_index[bus] for bus in keep_buses]

        incidence = np.zeros((len(comp_lines), len(component)), dtype=float)
        susceptance = np.zeros(len(comp_lines), dtype=float)

        for row_idx, corr in enumerate(comp_lines):
            n_from, n_to = ac_endpoints[str(corr)]
            incidence[row_idx, bus_index[str(n_from)]] = 1.0
            incidence[row_idx, bus_index[str(n_to)]] = -1.0
            susceptance[row_idx] = float(ac_b[str(corr)])

        b_diag = np.diag(susceptance)
        bbus = incidence.T @ b_diag @ incidence
        bbus_red = bbus[np.ix_(keep_index, keep_index)]
        if bbus_red.size == 0:
            continue
        try:
            bbus_red_inv = np.linalg.inv(bbus_red)
        except np.linalg.LinAlgError:
            bbus_red_inv = np.linalg.pinv(bbus_red, rcond=1e-9)

        h_mat = b_diag @ incidence[:, keep_index] @ bbus_red_inv
        for row_idx, corr in enumerate(comp_lines):
            for col_idx, bus in enumerate(keep_buses):
                val = float(h_mat[row_idx, col_idx])
                if abs(val) > PTDF_COEFF_TOL:
                    ptdf[(str(corr), str(bus))] = val

    return ptdf, slack_by_component


def _build_default_sync_area_data(
    *,
    buses: list[str],
    ac_corridors: list[str],
    ac_endpoints: dict[str, tuple[str, str]],
    bus_country: dict[str, str],
) -> tuple[list[str], dict[str, str], dict[str, list[str]], dict[str, list[str]], dict[tuple[str, str], float]]:
    components = _build_ac_components(buses, ac_corridors, ac_endpoints)
    sync_areas: list[str] = []
    bus_sync_area: dict[str, str] = {}
    sync_area_buses: dict[str, list[str]] = {}
    sync_area_countries: dict[str, list[str]] = {}
    inertia_proximity: dict[tuple[str, str], float] = {}

    for idx, component in enumerate(components):
        area_id = f"sync_area_{idx + 1:03d}"
        countries = sorted({str(bus_country.get(bus, "")) for bus in component if str(bus_country.get(bus, ""))})
        sync_areas.append(area_id)
        sync_area_buses[area_id] = list(component)
        sync_area_countries[area_id] = list(countries)
        for bus in component:
            bus_sync_area[str(bus)] = area_id
        for bus_i in component:
            for bus_k in component:
                inertia_proximity[(str(bus_i), str(bus_k))] = 1.0 if str(bus_i) == str(bus_k) else 0.0

    return sync_areas, bus_sync_area, sync_area_buses, sync_area_countries, inertia_proximity


def _max_maint_units_for_connection(n_parallel: Any) -> int:
    return max(1, _safe_int_value(n_parallel, 1))


def _validate_line_maintenance_ac_representation(
    *,
    line_maint: bool,
    disaggregate_parallel_ac_lines: bool,
    ac_npar: dict[str, int],
) -> None:
    """Require one binary maintenance decision per physical AC circuit."""
    if not line_maint or not ac_npar:
        return

    aggregated = sorted(str(line) for line, n_parallel in ac_npar.items() if int(n_parallel) != 1)
    if disaggregate_parallel_ac_lines and not aggregated:
        return

    details = ""
    if aggregated:
        preview = ", ".join(aggregated[:5])
        if len(aggregated) > 5:
            preview += ", ..."
        details = f" Aggregated AC elements remain: {preview}."
    raise ValueError(
        "AC line maintenance requires explicitly disaggregated single-circuit elements. "
        "Rerun network preprocessing with DISAGGREGATE_PARALLEL_AC_LINES=True."
        f"{details}"
    )


def _validated_ac_network_parameterization(data: dict[str, Any]) -> str:
    """Validate marked prepared data while accepting unmarked hand-built inputs."""
    raw_parameterization = data.get("ac_network_parameterization")
    parameterization = "" if raw_parameterization is None else str(raw_parameterization).strip()
    if parameterization and parameterization != AC_NETWORK_PARAMETERIZATION_ID:
        raise ValueError(
            "Unsupported AC network parameterization: "
            f"{parameterization!r}; expected {AC_NETWORK_PARAMETERIZATION_ID!r}."
        )
    return parameterization


def _synchronize_linked_dc_warm_start_values(
    *,
    weeks: list[int],
    converter_associated_dc_links: dict[str, list[str]],
    start_values: dict[tuple[str, int], float],
    active_values: dict[tuple[str, int], float],
) -> None:
    """Derive converter outages from the already expanded DC-link schedule."""
    available_ids = {str(element_id) for element_id, _ in active_values}
    for converter, associated_links in converter_associated_dc_links.items():
        converter = str(converter)
        links = [str(link) for link in associated_links]
        missing_links = [link for link in links if link not in available_ids]
        if converter not in available_ids or not links or missing_links:
            raise ValueError(
                f"Invalid converter warm-start association for {converter}: "
                f"links={links}, missing_links={missing_links}."
            )
        for w in weeks:
            start_values[converter, w] = 0.0
            active_values[converter, w] = float(
                any(float(active_values[link, w]) > 0.0 for link in links)
            )


def _add_dc_maintenance_schedule_constraints(
    *,
    m: gp.Model,
    dc_links: list[str],
    weeks: list[int],
    num_weeks: int,
    dc_poles: dict[str, int],
    freq_dc: dict[str, int],
    dur_dc: dict[str, int],
    dc_branch_type: dict[str, str],
    converter_associated_dc_links: dict[str, list[str]],
    m_dc: gp.tupledict,
    s_dc: gp.tupledict,
) -> None:
    """Schedule links while coupling each converter to its adjacent DC links."""
    for k in dc_links:
        if dc_branch_type.get(k, "link") == "converter":
            associated = converter_associated_dc_links.get(k, [])
            if not associated:
                raise ValueError(f"Converter {k} has no associated DC link maintenance unit.")
            for w in weeks:
                m_dc[k, w].ub = 1
                s_dc[k, w].ub = 0
                for link in associated:
                    m.addConstr(
                        m_dc[k, w] >= m_dc[link, w] / max(1, int(dc_poles[link])),
                        name=f"c_converter_follows_link_{k}_{link}_{w}",
                    )
                m.addConstr(
                    m_dc[k, w] <= gp.quicksum(m_dc[link, w] for link in associated),
                    name=f"c_converter_only_with_link_{k}_{w}",
                )
            continue

        max_maint_units = _max_maint_units_for_connection(dc_poles[k])
        event_duration = int(dur_dc[k])
        for w in weeks:
            m_dc[k, w].ub = max_maint_units
            s_dc[k, w].ub = max_maint_units
            if w > num_weeks - event_duration:
                s_dc[k, w].ub = 0
            m.addConstr(
                m_dc[k, w]
                == gp.quicksum(
                    s_dc[k, tau]
                    for tau in range(max(0, w - event_duration + 1), w + 1)
                ),
                name=f"c_dc_active_{k}_{w}",
            )
        m.addConstr(
            gp.quicksum(s_dc[k, w] for w in weeks)
            == int(freq_dc[k]) * int(dc_poles[k]),
            name=f"c_dc_total_{k}",
        )


def _endpoint_country_set(ends: tuple[Any, Any], bus_country: dict[str, str]) -> set[str]:
    out: set[str] = set()
    for bus in ends:
        country = str(bus_country.get(str(bus), "")).strip().upper()
        if country:
            out.add(country)
    return out


def _line_maint_country_key(country: Any) -> str:
    return str(country).strip().upper()


def _line_maint_limit_value(value: Any, *, label: str) -> int:
    limit = int(value)
    if limit < 0:
        raise ValueError(f"{label} must be non-negative.")
    return limit


def _normalize_line_maint_country_limits(
    countries: list[str],
    max_units_per_country_week: Any,
    *,
    source_to_target: dict[str, str] | None = None,
    target_to_sources: dict[str, list[str]] | None = None,
) -> tuple[int, dict[str, int], dict[str, int]]:
    source_to_target_norm = {
        _line_maint_country_key(source): _line_maint_country_key(target)
        for source, target in (source_to_target or {}).items()
        if _line_maint_country_key(source) and _line_maint_country_key(target)
    }
    target_to_sources_norm = {
        _line_maint_country_key(target): sorted(
            {
                _line_maint_country_key(source)
                for source in sources
                if _line_maint_country_key(source)
            }
        )
        for target, sources in (target_to_sources or {}).items()
        if _line_maint_country_key(target)
    }
    model_countries = {_line_maint_country_key(country) for country in countries}

    if isinstance(max_units_per_country_week, dict):
        raw = dict(max_units_per_country_week)
        default_raw = raw.get(
            "__default__",
            raw.get("__DEFAULT__", raw.get("DEFAULT", raw.get("default", MAX_MAINT_LINE_UNITS_PER_COUNTRY_WEEK))),
        )
        default_limit = _line_maint_limit_value(default_raw, label="max_line_maint_units_per_country_week default")
        limits = {_line_maint_country_key(country): int(default_limit) for country in countries}
        source_limits: dict[str, int] = {}
        explicitly_set_targets: set[str] = set()
        for country, value in raw.items():
            key = _line_maint_country_key(country)
            if key in {"__DEFAULT__", "DEFAULT"}:
                continue
            if not key:
                raise ValueError("max_line_maint_units_per_country_week contains an empty country key.")
            limit = _line_maint_limit_value(value, label=f"max_line_maint_units_per_country_week[{key}]")
            is_model_country = key in model_countries
            if is_model_country:
                limits[key] = int(limit)
                explicitly_set_targets.add(key)
            if key in source_to_target_norm:
                source_limits[key] = int(limit)
            elif not is_model_country:
                limits[key] = int(limit)
                explicitly_set_targets.add(key)

        for source, limit in source_limits.items():
            target = source_to_target_norm[source]
            if target in explicitly_set_targets:
                continue
            current = limits.get(target, int(default_limit))
            limits[target] = max(int(current), int(limit))

        for target, sources in target_to_sources_norm.items():
            for source in sources:
                source_limits.setdefault(source, int(limits.get(target, default_limit)))

        return int(default_limit), limits, source_limits

    default_limit = _line_maint_limit_value(
        max_units_per_country_week,
        label="max_line_maint_units_per_country_week",
    )
    source_limits = {
        source: int(default_limit)
        for sources in target_to_sources_norm.values()
        for source in sources
    }
    return (
        int(default_limit),
        {_line_maint_country_key(country): int(default_limit) for country in countries},
        source_limits,
    )


def _line_maint_country_limit_from_map(
    country: Any,
    country_limits: dict[str, int] | None,
    default_limit: int,
) -> int:
    key = _line_maint_country_key(country)
    if isinstance(country_limits, dict) and key in country_limits:
        return int(country_limits[key])
    return int(default_limit)


def _line_maint_country_limit(ctx: dict[str, Any], country: Any) -> int:
    return _line_maint_country_limit_from_map(
        country,
        ctx.get("max_line_maint_units_per_country_week_by_country"),
        int(ctx.get("max_line_maint_units_per_country_week", MAX_MAINT_LINE_UNITS_PER_COUNTRY_WEEK)),
    )


def _line_maint_source_limits_for_target(ctx: dict[str, Any], country: Any) -> dict[str, int]:
    target = _line_maint_country_key(country)
    sources_by_target = ctx.get("country_aggregation_sources_by_target", {})
    source_limits = ctx.get("max_line_maint_units_per_country_week_by_source_country", {})
    sources = sources_by_target.get(target, []) if isinstance(sources_by_target, dict) else []
    if not sources:
        return {}
    default_limit = _line_maint_country_limit(ctx, target)
    return {
        _line_maint_country_key(source): int(source_limits.get(_line_maint_country_key(source), default_limit))
        for source in sources
    }


def _add_line_maintenance_country_limit_constraints(
    *,
    m: gp.Model,
    weeks: list[int] | range,
    bus_country: dict[str, str],
    ac_corr: list[str],
    ac_ends: dict[str, tuple[Any, Any]],
    dc_links: list[str],
    dc_ends: dict[str, tuple[Any, Any]],
    m_corr: gp.tupledict,
    m_dc: gp.tupledict,
    max_units_per_country_week: int = MAX_MAINT_LINE_UNITS_PER_COUNTRY_WEEK,
    max_units_per_country_week_by_country: dict[str, int] | None = None,
) -> int:
    """Count simultaneously maintained transmission units against each country's weekly limit."""
    ac_countries = {l: _endpoint_country_set(ac_ends[l], bus_country) for l in ac_corr}
    dc_countries = {k: _endpoint_country_set(dc_ends[k], bus_country) for k in dc_links}
    maintenance_countries = sorted(
        {country for countries in ac_countries.values() for country in countries}
        | {country for countries in dc_countries.values() for country in countries}
    )
    n_constraints = 0
    for country in maintenance_countries:
        country_limit = _line_maint_country_limit_from_map(
            country,
            max_units_per_country_week_by_country,
            int(max_units_per_country_week),
        )
        for w in weeks:
            maintained_units = gp.quicksum(m_corr[l, w] for l in ac_corr if country in ac_countries[l])
            maintained_units += gp.quicksum(m_dc[k, w] for k in dc_links if country in dc_countries[k])
            m.addConstr(
                maintained_units <= int(country_limit),
                name=f"c_line_maint_country_limit_{country}_{w}",
            )
            n_constraints += 1
    return n_constraints


def _normalize_border_maint_capacity_share(value: Any) -> float:
    share = float(DEFAULT_LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE if value is None else value)
    if share < 0.0 or share > 1.0:
        raise ValueError("line_maint_max_border_maint_capacity_share must be between 0 and 1.")
    return share


def _normalize_line_max_loading_factor(value: Any) -> float:
    factor = float(DEFAULT_LINE_MAX_LOADING_FACTOR if value is None else value)
    if factor <= 0.0 or factor > 1.0:
        raise ValueError("line_max_loading_factor must be in the interval (0, 1].")
    return factor


def _add_line_maintenance_border_capacity_constraints(
    *,
    m: gp.Model,
    weeks: list[int] | range,
    bus_country: dict[str, str],
    ac_corr: list[str],
    ac_ends: dict[str, tuple[Any, Any]],
    ac_fmax: dict[str, float],
    ac_npar: dict[str, int],
    dc_links: list[str],
    dc_ends: dict[str, tuple[Any, Any]],
    dc_pmax: dict[str, float],
    dc_poles: dict[str, int],
    m_corr: gp.tupledict,
    m_dc: gp.tupledict,
    max_maint_capacity_share: float,
) -> int:
    """Limit the total rating of circuits and poles under maintenance on each border in each week."""
    share = _normalize_border_maint_capacity_share(max_maint_capacity_share)
    if share >= 1.0 - 1.0e-12:
        return 0

    pair_ac: dict[tuple[str, str], list[tuple[str, float, float, int]]] = defaultdict(list)
    pair_dc: dict[tuple[str, str], list[tuple[str, float, float, int]]] = defaultdict(list)

    def _country_pair(n0: Any, n1: Any) -> tuple[str, str] | None:
        c0 = _line_maint_country_key(bus_country.get(str(n0), ""))
        c1 = _line_maint_country_key(bus_country.get(str(n1), ""))
        if not c0 or not c1 or c0 == c1:
            return None
        return (c0, c1) if c0 <= c1 else (c1, c0)

    for l in ac_corr:
        pair = _country_pair(*ac_ends[l])
        if pair is None:
            continue
        n_parallel = max(1, int(ac_npar[l]))
        total_cap = float(ac_fmax[l])
        pair_ac[pair].append((str(l), total_cap / float(n_parallel), total_cap, n_parallel))

    for k in dc_links:
        pair = _country_pair(*dc_ends[k])
        if pair is None:
            continue
        n_poles = max(1, int(dc_poles[k]))
        total_cap = float(dc_pmax[k])
        pair_dc[pair].append((str(k), total_cap / float(n_poles), total_cap, n_poles))

    n_constraints = 0
    for pair in sorted(set(pair_ac) | set(pair_dc)):
        total_border_units = sum(n_units for _, _, _, n_units in pair_ac.get(pair, []))
        total_border_units += sum(n_units for _, _, _, n_units in pair_dc.get(pair, []))
        if total_border_units < 3:
            continue
        total_border_cap = sum(total for _, _, total, _ in pair_ac.get(pair, []))
        total_border_cap += sum(total for _, _, total, _ in pair_dc.get(pair, []))
        if total_border_cap <= 1.0e-12:
            continue
        rhs = float(share) * float(total_border_cap)
        c0, c1 = pair
        for w in weeks:
            maintained_cap = gp.quicksum(single * m_corr[l, w] for l, single, _, _ in pair_ac.get(pair, []))
            maintained_cap += gp.quicksum(single * m_dc[k, w] for k, single, _, _ in pair_dc.get(pair, []))
            m.addConstr(
                maintained_cap <= rhs,
                name=f"c_line_maint_border_capacity_{c0}_{c1}_{w}",
            )
            n_constraints += 1
    return n_constraints


def _warm_start_csv_path(warm_start_dir: Path, stem: str, suffix: str | None) -> Path | None:
    candidates: list[Path] = []
    if suffix:
        candidates.append(warm_start_dir / f"{stem}{suffix}.csv")
    candidates.append(warm_start_dir / f"{stem}.csv")
    for path in candidates:
        if path.exists():
            return path
    matches = sorted(warm_start_dir.glob(f"{stem}*.csv"))
    return matches[0] if matches else None


def _read_warm_start_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep=None, engine="python").rename(columns=str.strip)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _start_outside_bounds(var: gp.Var, value: float, tol: float = 1.0e-7) -> bool:
    lb = float(getattr(var, "LB", -GRB.INFINITY))
    ub = float(getattr(var, "UB", GRB.INFINITY))
    return value < lb - tol or value > ub + tol


def _set_start_checked(var: gp.Var, value: float) -> bool:
    value = float(value)
    outside = _start_outside_bounds(var, value)
    var.Start = value
    return outside


def _fix_var_checked(var: gp.Var, value: float, *, label: str) -> None:
    value = float(value)
    if _start_outside_bounds(var, value):
        raise ValueError(f"Cannot fix {label}={value:g}: value is outside variable bounds.")
    var.Start = value
    var.LB = value
    var.UB = value


def _apply_heuristic_warm_start(
    *,
    mdl: dict[str, Any],
    ctx: dict[str, Any],
    warm_start_dir: Path | str | None,
    warm_start_suffix: str | None,
    line_maint: bool,
    output_dir: Path,
    output_suffix: str | None,
    fix_thermal_maintenance: bool = False,
    fix_line_maintenance: bool = False,
    warm_start_thermal_maintenance: bool = True,
) -> pd.DataFrame | None:
    """Apply a heuristic schedule as MIP start or fixed maintenance input.

    Thermal values are normally written to Gurobi ``Start`` attributes only. If
    ``fix_thermal_maintenance`` is true, thermal starts, availability, and the
    long-revision count are fixed as well. ``fix_line_maintenance`` analogously
    fixes AC/DC maintenance starts and active outages.
    """
    if warm_start_dir is None and (bool(fix_thermal_maintenance) or bool(fix_line_maintenance)):
        raise ValueError("Fixing a maintenance schedule requires warm_start_dir.")
    if warm_start_dir is None:
        return None
    warm_start_dir = Path(warm_start_dir)
    if not warm_start_dir.exists():
        raise FileNotFoundError(
            f"Heuristic warm-start directory does not exist: {warm_start_dir}. "
            "Use scenario-specific folders such as "
            "warm_start/scenarios/<maintenance_year_profile>/target_year_2030/"
            "<input_model_name>/k07/export_guard/sa or .../export_guard/own."
        )

    mv = mdl["maintenance_vars"]
    long_revision_enabled = (
        bool(ctx.get("long_revision_enabled", DEFAULT_LONG_REVISION_ENABLED))
        and mv.get("y_group_long") is not None
        and mv.get("n_long") is not None
    )
    groups = [str(g) for g in ctx["groups"]]
    weeks = [int(w) for w in ctx["weeks"]]
    ac_corr = [str(l) for l in ctx["ac_corr"]]
    dc_links = [str(k) for k in ctx["dc_links"]]
    n_units = ctx["n_units"]
    dur_rev_group = ctx["dur_rev_group"]
    dur_rev_group_long = ctx["dur_rev_group_long"]
    dur_corr = ctx["dur_corr"]
    dur_dc = ctx["dur_dc"]
    freq_corr = ctx["freq_corr"]
    freq_dc = ctx["freq_dc"]

    y_std_start = {(g, w): 0.0 for g in groups for w in weeks}
    y_long_start = {(g, w): 0.0 for g in groups for w in weeks}
    s_corr_start = {(l, w): 0.0 for l in ac_corr for w in weeks}
    m_corr_start = {(l, w): 0.0 for l in ac_corr for w in weeks}
    s_dc_start = {(k, w): 0.0 for k in dc_links for w in weeks}
    m_dc_start = {(k, w): 0.0 for k in dc_links for w in weeks}

    diagnostics: list[dict[str, Any]] = []
    week_set = set(weeks)
    groups_set = set(groups)
    ac_set = set(ac_corr)
    dc_set = set(dc_links)

    load_thermal_maintenance = bool(warm_start_thermal_maintenance) or bool(fix_thermal_maintenance)
    if load_thermal_maintenance:
        groups_path = _warm_start_csv_path(warm_start_dir, "maint_groups", warm_start_suffix)
        if groups_path is None:
            raise FileNotFoundError(
                f"Heuristic warm start requires maint_groups{warm_start_suffix or ''}.csv in {warm_start_dir}. "
                "Check that the directory includes the weather-scenario label, e.g. k07 or all35."
            )
        df_groups = _read_warm_start_csv(groups_path)
        required_group_cols = {"group_id", "week_start", "revision_type", "starts_n"}
        missing_group_cols = required_group_cols - set(df_groups.columns)
        if missing_group_cols:
            raise KeyError(f"{groups_path.name} missing columns: {sorted(missing_group_cols)}")

        group_rows = matched_group_rows = missing_group_ids = invalid_group_weeks = 0
        for row in df_groups.itertuples(index=False):
            group_rows += 1
            g = str(row.group_id)
            w = _safe_int_value(getattr(row, "week_start", 0), 0) - 1
            starts = float(_safe_int_value(getattr(row, "starts_n", 0), 0))
            if starts <= 0.0:
                continue
            if g not in groups_set:
                missing_group_ids += 1
                continue
            if w not in week_set:
                invalid_group_weeks += 1
                continue
            rev_type = str(getattr(row, "revision_type", "")).strip().lower()
            if rev_type == "long" and long_revision_enabled:
                y_long_start[g, w] += starts
            else:
                y_std_start[g, w] += starts
            matched_group_rows += 1

        annual_total_mismatches: list[str] = []
        for g in groups:
            observed_total = sum(y_std_start[g, w] + y_long_start[g, w] for w in weeks)
            expected_total = float(int(n_units[g]))
            if abs(observed_total - expected_total) > 1.0e-9:
                annual_total_mismatches.append(
                    f"{g}: observed={observed_total:g}, expected={expected_total:g}"
                )
        if bool(fix_thermal_maintenance) and (
            annual_total_mismatches or missing_group_ids or invalid_group_weeks
        ):
            preview = "; ".join(annual_total_mismatches[:10])
            raise ValueError(
                f"Cannot fix heuristic thermal maintenance from {groups_path.name}: "
                f"annual_total_mismatches={len(annual_total_mismatches)}, "
                f"missing_ids={missing_group_ids}, invalid_weeks={invalid_group_weeks}. "
                f"Examples: {preview or 'none'}"
            )

        outside_bounds = 0
        for g in groups:
            n_long_start = sum(y_long_start[g, w] for w in weeks)
            if long_revision_enabled:
                if bool(fix_thermal_maintenance):
                    _fix_var_checked(
                        mv["n_long"][g],
                        n_long_start,
                        label=f"thermal long-revision count for group={g}",
                    )
                else:
                    outside_bounds += int(_set_start_checked(mv["n_long"][g], n_long_start))
            group_size = int(n_units[g])
            dur_std = int(dur_rev_group[g])
            dur_long = int(dur_rev_group_long[g])
            for w in weeks:
                if bool(fix_thermal_maintenance):
                    _fix_var_checked(
                        mv["y_group_std"][g, w],
                        y_std_start[g, w],
                        label=f"thermal standard start for group={g}, week={int(w) + 1}",
                    )
                else:
                    outside_bounds += int(_set_start_checked(mv["y_group_std"][g, w], y_std_start[g, w]))
                if long_revision_enabled:
                    if bool(fix_thermal_maintenance):
                        _fix_var_checked(
                            mv["y_group_long"][g, w],
                            y_long_start[g, w],
                            label=f"thermal long start for group={g}, week={int(w) + 1}",
                        )
                    else:
                        outside_bounds += int(
                            _set_start_checked(mv["y_group_long"][g, w], y_long_start[g, w])
                        )
                active = sum(y_std_start[g, tau] for tau in range(max(0, w - dur_std + 1), w + 1))
                if long_revision_enabled:
                    active += sum(y_long_start[g, tau] for tau in range(max(0, w - dur_long + 1), w + 1))
                availability = float(group_size) - active
                if bool(fix_thermal_maintenance):
                    _fix_var_checked(
                        mv["a_group"][g, w],
                        availability,
                        label=f"thermal availability for group={g}, week={int(w) + 1}",
                    )
                else:
                    outside_bounds += int(_set_start_checked(mv["a_group"][g, w], availability))

        diagnostics.append(
            {
                "file": str(groups_path),
                "entity": "thermal_groups",
                "rows": group_rows,
                "matched_rows": matched_group_rows,
                "missing_ids": missing_group_ids,
                "invalid_weeks": invalid_group_weeks,
                "outside_bounds": outside_bounds,
                "fixed_values": int(bool(fix_thermal_maintenance)),
                "annual_total_mismatches": len(annual_total_mismatches),
                "skipped": 0,
            }
        )
    else:
        diagnostics.append(
            {
                "file": "",
                "entity": "thermal_groups",
                "rows": 0,
                "matched_rows": 0,
                "missing_ids": 0,
                "invalid_weeks": 0,
                "outside_bounds": 0,
                "fixed_values": 0,
                "annual_total_mismatches": 0,
                "skipped": 1,
            }
        )

    def _apply_line_file(
        *,
        stem: str,
        id_col: str,
        ids: set[str],
        start_values: dict[tuple[str, int], float],
        active_values: dict[tuple[str, int], float],
        duration_by_id: dict[str, int],
        required_total_by_id: dict[str, float],
        start_vars: gp.tupledict,
        active_vars: gp.tupledict,
        entity: str,
        derived_active_by_id: dict[str, list[str]] | None = None,
    ) -> None:
        path = _warm_start_csv_path(warm_start_dir, stem, warm_start_suffix)
        if path is None:
            if ids:
                raise FileNotFoundError(
                    f"Heuristic warm start requires {stem}{warm_start_suffix or ''}.csv in {warm_start_dir}. "
                    "Check that the directory includes the weather-scenario label, e.g. k07 or all35."
                )
            return
        df = _read_warm_start_csv(path)
        required = {id_col, "week_start", "starts_n"}
        missing = required - set(df.columns)
        if missing:
            raise KeyError(f"{path.name} missing columns: {sorted(missing)}")
        rows = matched = missing_ids = invalid_weeks = 0
        for row in df.itertuples(index=False):
            rows += 1
            element_id = str(getattr(row, id_col))
            w = _safe_int_value(getattr(row, "week_start", 0), 0) - 1
            starts = float(_safe_int_value(getattr(row, "starts_n", 0), 0))
            active = float(_safe_int_value(getattr(row, "active_n", starts), starts))
            if starts <= 0.0 and active <= 0.0:
                continue
            if element_id not in ids:
                missing_ids += 1
                continue
            if w not in week_set:
                invalid_weeks += 1
                continue
            start_values[element_id, w] += starts
            active_values[element_id, w] += active
            matched += 1
        derived_active_by_id = {
            str(element_id): [str(link) for link in links]
            for element_id, links in (derived_active_by_id or {}).items()
        }
        unknown_derived_ids = set(derived_active_by_id) - ids
        if unknown_derived_ids:
            raise ValueError(
                f"Derived {entity} warm-start IDs are not model elements: "
                f"{sorted(unknown_derived_ids)}"
            )
        for element_id in ids:
            if element_id in derived_active_by_id:
                continue
            duration = int(duration_by_id[element_id])
            for w in weeks:
                active_values[element_id, w] = sum(
                    start_values[element_id, tau]
                    for tau in range(max(0, w - duration + 1), w + 1)
                )
        _synchronize_linked_dc_warm_start_values(
            weeks=weeks,
            converter_associated_dc_links=derived_active_by_id,
            start_values=start_values,
            active_values=active_values,
        )

        outside = 0
        total_mismatches: list[str] = []
        for element_id in ids:
            observed_total = sum(float(start_values[element_id, w]) for w in weeks)
            expected_total = float(required_total_by_id.get(element_id, 0.0))
            if abs(observed_total - expected_total) > 1.0e-9:
                total_mismatches.append(
                    f"{element_id}: observed={observed_total:g}, expected={expected_total:g}"
                )
            for w in weeks:
                start_value = float(start_values[element_id, w])
                active_value = float(active_values[element_id, w])
                if bool(fix_line_maintenance):
                    start_outside = _start_outside_bounds(start_vars[element_id, w], start_value)
                    active_outside = _start_outside_bounds(active_vars[element_id, w], active_value)
                    outside += int(start_outside) + int(active_outside)
                    if start_outside or active_outside:
                        raise ValueError(
                            f"Cannot fix heuristic line maintenance for {entity}={element_id}, week={int(w) + 1}: "
                            f"start={start_value:g}, active={active_value:g} outside variable bounds."
                        )
                    start_vars[element_id, w].LB = start_value
                    start_vars[element_id, w].UB = start_value
                    active_vars[element_id, w].LB = active_value
                    active_vars[element_id, w].UB = active_value
                else:
                    outside += int(_set_start_checked(start_vars[element_id, w], start_value))
                    outside += int(_set_start_checked(active_vars[element_id, w], active_value))
        if bool(fix_line_maintenance) and total_mismatches:
            preview = "; ".join(total_mismatches[:10])
            raise ValueError(
                f"Cannot fix heuristic line maintenance from {path.name}: "
                f"{len(total_mismatches)} elements do not satisfy required annual maintenance totals. "
                f"Examples: {preview}"
            )
        diagnostics.append(
            {
                "file": str(path),
                "entity": entity,
                "rows": rows,
                "matched_rows": matched,
                "missing_ids": missing_ids,
                "invalid_weeks": invalid_weeks,
                "outside_bounds": outside,
                "fixed_values": int(bool(fix_line_maintenance)),
                "annual_total_mismatches": len(total_mismatches),
            }
        )

    if bool(line_maint):
        _apply_line_file(
            stem="maint_ac_corridors",
            id_col="corridor_id",
            ids=ac_set,
            start_values=s_corr_start,
            active_values=m_corr_start,
            duration_by_id=dur_corr,
            required_total_by_id={l: float(int(freq_corr[l]) * int(ctx["ac_npar"][l])) for l in ac_corr},
            start_vars=mv["s_corr"],
            active_vars=mv["m_corr"],
            entity="ac_corridors",
        )
        _apply_line_file(
            stem="maint_dc_links",
            id_col="dc_id",
            ids=dc_set,
            start_values=s_dc_start,
            active_values=m_dc_start,
            duration_by_id=dur_dc,
            required_total_by_id={k: float(int(freq_dc[k]) * int(ctx["dc_poles"][k])) for k in dc_links},
            start_vars=mv["s_dc"],
            active_vars=mv["m_dc"],
            entity="dc_links",
            derived_active_by_id=ctx.get("converter_associated_dc_links", {}),
        )

    suffix = _build_output_suffix(
        ntc=bool(ctx.get("ntc", False)),
        line_maint=bool(line_maint),
        output_suffix=output_suffix,
    )
    df_diag = pd.DataFrame(diagnostics)
    _write_output_frame(output_dir, f"warm_start_heuristic_diagnostics{suffix}.csv", df_diag)
    _opf_log(
        "Heuristic schedule input applied: "
        f"dir={warm_start_dir}, rows_matched={int(df_diag['matched_rows'].sum()) if not df_diag.empty else 0}, "
        f"missing_ids={int(df_diag['missing_ids'].sum()) if not df_diag.empty else 0}, "
        f"outside_bounds={int(df_diag['outside_bounds'].sum()) if not df_diag.empty else 0}, "
        f"thermal_warm_start={bool(load_thermal_maintenance)}, "
        f"fix_thermal_maintenance={bool(fix_thermal_maintenance)}, "
        f"fix_line_maintenance={bool(fix_line_maintenance)}"
    )
    return df_diag


def _line_maintenance_country_capacity_check(ctx: dict[str, Any]) -> pd.DataFrame:
    """Compare required maintenance unit-weeks with the annual capacity implied by weekly crew limits."""
    weeks = [int(w) for w in ctx["weeks"]]
    n_weeks = max(1, len(weeks))
    required_ac: dict[str, int] = defaultdict(int)
    required_dc: dict[str, int] = defaultdict(int)

    for l in ctx["ac_corr"]:
        countries = _endpoint_country_set(ctx["ac_ends"][l], ctx["bus_country"])
        units = (
            max(0, int(ctx["freq_corr"][l]))
            * max(1, int(ctx["dur_corr"][l]))
            * max(1, int(ctx["ac_npar"][l]))
        )
        for country in countries:
            required_ac[str(country)] += int(units)

    for k in ctx["dc_links"]:
        countries = _endpoint_country_set(ctx["dc_ends"][k], ctx["bus_country"])
        units = (
            max(0, int(ctx["freq_dc"][k]))
            * max(1, int(ctx["dur_dc"][k]))
            * max(1, int(ctx["dc_poles"][k]))
        )
        for country in countries:
            required_dc[str(country)] += int(units)

    columns = [
        "country",
        "required_ac_units",
        "required_dc_units",
        "required_total_units",
        "num_weeks",
        "max_units_per_country_week",
        "yearly_capacity_units",
        "minimum_feasible_weekly_limit",
        "source_countries",
        "source_country_limits_json",
        "feasible",
    ]
    countries = sorted(set(required_ac) | set(required_dc))
    rows = []
    for country in countries:
        ac_units = int(required_ac.get(country, 0))
        dc_units = int(required_dc.get(country, 0))
        total_units = ac_units + dc_units
        max_units = _line_maint_country_limit(ctx, country)
        source_limits = _line_maint_source_limits_for_target(ctx, country)
        yearly_capacity = int(n_weeks * max_units)
        rows.append(
            {
                "country": country,
                "required_ac_units": ac_units,
                "required_dc_units": dc_units,
                "required_total_units": total_units,
                "num_weeks": n_weeks,
                "max_units_per_country_week": max_units,
                "yearly_capacity_units": yearly_capacity,
                "minimum_feasible_weekly_limit": int(np.ceil(total_units / n_weeks)) if total_units > 0 else 0,
                "source_countries": ",".join(sorted(source_limits)),
                "source_country_limits_json": json.dumps(source_limits, sort_keys=True),
                "feasible": bool(total_units <= yearly_capacity),
            }
        )
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values(["feasible", "required_total_units"], ascending=[True, False])


def _validate_line_maintenance_country_capacity(
    ctx: dict[str, Any],
    *,
    output_dir: Path | None = None,
    output_suffix: str | None = None,
    write_outputs: bool = True,
) -> pd.DataFrame:
    n_weeks = max(1, len([int(w) for w in ctx["weeks"]]))
    too_long: list[str] = []
    for l in ctx["ac_corr"]:
        if int(ctx["freq_corr"][l]) > 0 and int(ctx["dur_corr"][l]) > n_weeks:
            too_long.append(f"ac:{l}: duration={int(ctx['dur_corr'][l])}")
    for k in ctx["dc_links"]:
        if int(ctx["freq_dc"][k]) > 0 and int(ctx["dur_dc"][k]) > n_weeks:
            too_long.append(f"dc:{k}: duration={int(ctx['dur_dc'][k])}")
    if too_long:
        raise RuntimeError(
            "Line maintenance event duration exceeds modeled weeks. "
            f"num_weeks={n_weeks}; examples={'; '.join(too_long[:8])}."
        )

    df = _line_maintenance_country_capacity_check(ctx)
    suffix = "" if output_suffix is None else str(output_suffix)
    if write_outputs and output_dir is not None and not df.empty:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        df.to_csv(Path(output_dir) / f"line_maintenance_country_capacity_check{suffix}.csv", index=False, sep=";")

    if df.empty:
        return df

    violations = df[df["feasible"] == False].copy()
    if violations.empty:
        return df

    top = violations.head(8)
    details = "; ".join(
        (
            f"{row.country}: required={int(row.required_total_units)}, "
            f"capacity={int(row.yearly_capacity_units)}, "
            f"max_weekly_limit={int(row.max_units_per_country_week)}, "
            f"min_weekly_limit={int(row.minimum_feasible_weekly_limit)}"
        )
        for row in top.itertuples(index=False)
    )
    raise RuntimeError(
        "Line maintenance country-week limit is infeasible before optimization: "
        f"num_weeks={int(df['num_weeks'].iloc[0])}. "
        f"Top violations: {details}."
    )


def _expand_country_bus_inputs(
    *,
    countries: list[str],
    buses: list[str],
    bus_country: dict[str, str],
    bus_country_membership: dict[tuple[str, str], float] | None,
    peak_load_bus: dict,
    bess_cap_bus: dict,
    hydro_stor_bus: dict,
    hydro_ror_bus: dict,
    res_avail_bus: dict,
    other_res_cap_bus: dict,
    other_nonres_cap_bus: dict,
    dsr_cap_bus: dict,
    peak_load_cn_bus: dict | None,
    bess_cap_cn_bus: dict | None,
    hydro_stor_cn_bus: dict | None,
    hydro_ror_cn_bus: dict | None,
    res_avail_cn_bus: dict | None,
    other_res_cn_bus: dict | None,
    other_nonres_cn_bus: dict | None,
    dsr_cap_cn_bus: dict | None,
) -> dict[str, Any]:
    if bus_country_membership is None:
        membership = {(n, bus_country[n]): 1.0 for n in buses}
    else:
        membership = {
            (str(n), str(c)): float(v)
            for (n, c), v in bus_country_membership.items()
            if str(n) in buses and str(c) in countries and float(v) > 0.0
        }

    def _expand(source_country_bus: dict | None, source_bus: dict) -> dict[tuple[int, str, str, int], float]:
        if source_country_bus is not None:
            return {
                (int(y), str(c), str(n), int(w)): float(v)
                for (y, c, n, w), v in source_country_bus.items()
                if str(c) in countries and str(n) in buses
            }
        out: dict[tuple[int, str, str, int], float] = {}
        for (y, n, w), v in source_bus.items():
            bus = str(n)
            members = [(c, share) for (candidate_bus, c), share in membership.items() if candidate_bus == bus]
            if not members:
                members = [(bus_country[bus], 1.0)]
            for c, share in members:
                key = (int(y), str(c), bus, int(w))
                out[key] = out.get(key, 0.0) + float(v) * float(share)
        return out

    return {
        "bus_country_membership": membership,
        "peak_load_cn_bus": _expand(peak_load_cn_bus, peak_load_bus),
        "bess_cap_cn_bus": _expand(bess_cap_cn_bus, bess_cap_bus),
        "hydro_stor_cn_bus": _expand(hydro_stor_cn_bus, hydro_stor_bus),
        "hydro_ror_cn_bus": _expand(hydro_ror_cn_bus, hydro_ror_bus),
        "res_avail_cn_bus": _expand(res_avail_cn_bus, res_avail_bus),
        "other_res_cn_bus": _expand(other_res_cn_bus, other_res_cap_bus),
        "other_nonres_cn_bus": _expand(other_nonres_cn_bus, other_nonres_cap_bus),
        "dsr_cap_cn_bus": _expand(dsr_cap_cn_bus, dsr_cap_bus),
    }


def _build_country_bus_membership_lists(
    *,
    bus_country_membership: dict[tuple[str, str], float],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    bus_by_country: dict[str, list[str]] = defaultdict(list)
    countries_on_bus: dict[str, list[str]] = defaultdict(list)
    for (n, c), share in bus_country_membership.items():
        if share <= 0.0:
            continue
        bus_by_country[str(c)].append(str(n))
        countries_on_bus[str(n)].append(str(c))
    for c in list(bus_by_country):
        bus_by_country[c] = sorted(set(bus_by_country[c]))
    for n in list(countries_on_bus):
        countries_on_bus[n] = sorted(set(countries_on_bus[n]))
    return bus_by_country, countries_on_bus


def _build_dres_and_omega(
    *,
    years: list[int],
    weeks: list[int],
    countries: list[str],
    peak_load: dict,
    hydro_stor_cn_bus: dict[tuple[int, str, str, int], float],
    hydro_ror_cn_bus: dict[tuple[int, str, str, int], float],
    other_nonres_cn_bus: dict[tuple[int, str, str, int], float],
    res_avail_cn_bus: dict[tuple[int, str, str, int], float],
    bus_by_country: dict[str, list[str]],
    weather_weight: dict[int, float],
) -> tuple[
    dict[tuple[str, int], float],
    dict[tuple[str, int], float],
    dict[tuple[str, int], float],
    dict[tuple[str, int], float],
]:
    """Return expected demand, nonthermal support, residual demand, and weights.

    Support sums RES, run-of-river, hydro-storage, and other non-RES values
    using weather probabilities. Residual demand is clipped per scenario
    before averaging. omega[c,w] gives each country equal total weight and
    weights its weeks by expected demand; it is not a scenario probability.
    """
    load_exp: dict[tuple[str, int], float] = {}
    reserve_support_exp: dict[tuple[str, int], float] = {}
    dres_exp: dict[tuple[str, int], float] = {}
    omega: dict[tuple[str, int], float] = {}
    for c in countries:
        for w in weeks:
            exp_load = 0.0
            exp_support = 0.0
            exp_dres = 0.0
            for y in years:
                load_y = float(peak_load[y][c][w])
                res_y = sum(float(res_avail_cn_bus.get((y, c, n, w), 0.0)) for n in bus_by_country.get(c, []))
                hydro_y = sum(float(hydro_stor_cn_bus.get((y, c, n, w), 0.0)) for n in bus_by_country.get(c, []))
                ror_y = sum(float(hydro_ror_cn_bus.get((y, c, n, w), 0.0)) for n in bus_by_country.get(c, []))
                other_nonres_y = sum(float(other_nonres_cn_bus.get((y, c, n, w), 0.0)) for n in bus_by_country.get(c, []))
                exp_load += float(weather_weight[y]) * load_y
                nonthermal_support = res_y + ror_y + hydro_y + other_nonres_y
                exp_support += float(weather_weight[y]) * nonthermal_support
                exp_dres += float(weather_weight[y]) * max(0.0, load_y - nonthermal_support)
            load_exp[(c, w)] = exp_load
            reserve_support_exp[(c, w)] = exp_support
            dres_exp[(c, w)] = exp_dres

    c_count = max(1, len(countries))
    for c in countries:
        denom_c = sum(load_exp[(c, w)] for w in weeks)
        if denom_c <= 0.0:
            denom_c = 1.0
        for w in weeks:
            omega[(c, w)] = float(load_exp[(c, w)]) / denom_c / c_count
    return load_exp, reserve_support_exp, dres_exp, omega


def _build_border_maps(
    *,
    ac_corr: list[str],
    ac_ends: dict[str, tuple[str, str]],
    dc_links: list[str],
    dc_ends: dict[str, tuple[str, str]],
    bus_country: dict[str, str],
) -> tuple[dict[tuple[str, str], list[tuple[str, int]]], dict[tuple[str, str], list[tuple[str, int]]]]:
    border_ac: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    border_dc: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for l in ac_corr:
        n0, n1 = ac_ends[l]
        c0, c1 = bus_country[n0], bus_country[n1]
        if c0 == c1:
            continue
        border_ac[(c0, c1)].append((l, 1))
        border_ac[(c1, c0)].append((l, -1))
    for k in dc_links:
        n0, n1 = dc_ends[k]
        c0, c1 = bus_country[n0], bus_country[n1]
        if c0 == c1:
            continue
        border_dc[(c0, c1)].append((k, 1))
        border_dc[(c1, c0)].append((k, -1))
    return border_ac, border_dc


def _national_zone_mapping(
    *,
    countries: list[str],
    source_to_target: dict[str, str],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    country_to_zone = {
        str(country): str(source_to_target.get(str(country), str(country)))
        for country in countries
    }
    sources_by_zone: dict[str, list[str]] = defaultdict(list)
    for country, zone in country_to_zone.items():
        sources_by_zone[zone].append(country)
    return country_to_zone, {
        zone: sorted(sources)
        for zone, sources in sorted(sources_by_zone.items())
    }


def _national_zone_bus_id(zone: str) -> str:
    return f"national::{zone!s}"


def _collapse_country_bus_values(
    values: dict[tuple[int, str, str, int], float],
    *,
    country_to_zone: dict[str, str],
) -> dict[tuple[int, str, str, int], float]:
    collapsed: dict[tuple[int, str, str, int], float] = defaultdict(float)
    for (year, country, _bus, week), value in values.items():
        country_id = str(country)
        zone = country_to_zone.get(country_id)
        if zone is None:
            continue
        collapsed[(int(year), country_id, _national_zone_bus_id(zone), int(week))] += float(value)
    return dict(collapsed)


def _collapse_country_bus_costs(
    costs: dict[tuple[str, str], float],
    *,
    capacity_cn_bus: dict[tuple[int, str, str, int], float],
    country_to_zone: dict[str, str],
) -> dict[tuple[str, str], float]:
    """Capacity-weighted cost per country on its national zone bus.

    National ED merges all buses of a country, so a nodal cost has to be
    merged the same way. Weights are the capacities summed over scenarios and
    weeks; buses without capacity do not influence the result.
    """
    capacity_by_country_bus: dict[tuple[str, str], float] = defaultdict(float)
    for (_year, country, bus, _week), value in capacity_cn_bus.items():
        capacity_by_country_bus[(str(country), str(bus))] += max(0.0, float(value))
    weighted: dict[str, float] = defaultdict(float)
    weight: dict[str, float] = defaultdict(float)
    for (country, bus), cost in costs.items():
        capacity = capacity_by_country_bus.get((str(country), str(bus)), 0.0)
        weighted[str(country)] += capacity * float(cost)
        weight[str(country)] += capacity
    collapsed: dict[tuple[str, str], float] = {}
    for country, total in weight.items():
        zone = country_to_zone.get(country)
        if zone is None or total <= 0.0:
            continue
        collapsed[(country, _national_zone_bus_id(zone))] = weighted[country] / total
    return collapsed


def _sum_country_bus_values_by_bus(
    values: dict[tuple[int, str, str, int], float],
) -> dict[tuple[int, str, int], float]:
    by_bus: dict[tuple[int, str, int], float] = defaultdict(float)
    for (year, _country, bus, week), value in values.items():
        by_bus[(int(year), str(bus), int(week))] += float(value)
    return dict(by_bus)


def _national_bus_membership(
    *,
    country_to_zone: dict[str, str],
    peak_load_cn_bus: dict[tuple[int, str, str, int], float],
) -> dict[tuple[str, str], float]:
    load_by_country: dict[str, float] = defaultdict(float)
    for (_year, country, _bus, _week), value in peak_load_cn_bus.items():
        load_by_country[str(country)] += max(0.0, float(value))

    countries_by_zone: dict[str, list[str]] = defaultdict(list)
    for country, zone in country_to_zone.items():
        countries_by_zone[str(zone)].append(str(country))

    membership: dict[tuple[str, str], float] = {}
    for zone, sources in countries_by_zone.items():
        total_load = sum(load_by_country.get(country, 0.0) for country in sources)
        for country in sources:
            share = (
                load_by_country.get(country, 0.0) / total_load
                if total_load > 0.0
                else 1.0 / max(1, len(sources))
            )
            membership[(_national_zone_bus_id(zone), country)] = float(share)
    return membership


def _aggregate_national_thermal_groups(
    *,
    groups: list[str],
    group_country: dict[str, str],
    group_fuel: dict[str, str],
    group_tech: dict[str, str],
    group_chp: dict[str, bool],
    group_raw_fuel_type: dict[str, str],
    group_raw_plant_type: dict[str, str],
    n_units: dict[str, int],
    cap_unit_mw: dict[str, float],
    cap_total_mw: dict[str, float],
    dur_rev_group: dict[str, int],
    dur_rev_group_long: dict[str, int],
    group_members: dict[str, list[str]],
    group_inertia_h: dict[str, float],
    group_inertia_loading_factor: dict[str, float],
    country_to_zone: dict[str, str],
    group_marginal_cost_eur_mwh: dict[str, float] | None = None,
) -> dict[str, Any]:
    # Marginal cost closes the key so that national groups stay homogeneous in
    # cost. It follows from fuel and plant type in the present inputs, so it
    # does not split any group there; -1 marks a group without a cost.
    marginal_cost = group_marginal_cost_eur_mwh or {}
    grouped: dict[tuple[Any, ...], list[str]] = defaultdict(list)
    for group in groups:
        key = (
            str(group_country[group]),
            str(group_fuel.get(group, "")),
            str(group_tech.get(group, "")),
            bool(group_chp.get(group, False)),
            round(float(cap_unit_mw[group]), 12),
            int(dur_rev_group[group]),
            int(dur_rev_group_long[group]),
            str(group_raw_fuel_type.get(group, "")),
            str(group_raw_plant_type.get(group, "")),
            round(float(group_inertia_h.get(group, 0.0)), 12),
            round(float(group_inertia_loading_factor.get(group, 1.0)), 12),
            round(float(marginal_cost.get(group, -1.0)), 9),
        )
        grouped[key].append(group)

    result: dict[str, Any] = {
        "groups": [],
        "group_country": {},
        "group_bus": {},
        "group_fuel": {},
        "group_tech": {},
        "group_chp": {},
        "group_raw_fuel_type": {},
        "group_raw_plant_type": {},
        "n_units": {},
        "cap_unit_mw": {},
        "cap_total_mw": {},
        "dur_rev_group": {},
        "dur_rev_group_long": {},
        "group_members": {},
        "plant_group": {},
        "group_inertia_h": {},
        "group_inertia_loading_factor": {},
        "group_marginal_cost_eur_mwh": {},
    }
    for index, (key, source_groups) in enumerate(sorted(grouped.items()), start=1):
        (
            country,
            fuel,
            tech,
            chp,
            _cap_unit,
            duration,
            duration_long,
            raw_fuel,
            raw_plant,
            inertia_h,
            inertia_loading_factor,
            cost,
        ) = key
        group = f"national_group::{index:04d}::{country}::{fuel}::{tech}"
        members = sorted(
            member
            for source_group in source_groups
            for member in group_members.get(source_group, [])
        )
        units = sum(int(n_units[source_group]) for source_group in source_groups)
        total_capacity = sum(float(cap_total_mw[source_group]) for source_group in source_groups)
        result["groups"].append(group)
        result["group_country"][group] = country
        result["group_bus"][group] = _national_zone_bus_id(country_to_zone[country])
        result["group_fuel"][group] = fuel
        result["group_tech"][group] = tech
        result["group_chp"][group] = chp
        result["group_raw_fuel_type"][group] = raw_fuel
        result["group_raw_plant_type"][group] = raw_plant
        result["n_units"][group] = units
        result["cap_unit_mw"][group] = total_capacity / max(1, units)
        result["cap_total_mw"][group] = total_capacity
        result["dur_rev_group"][group] = duration
        result["dur_rev_group_long"][group] = duration_long
        result["group_members"][group] = members
        result["group_inertia_h"][group] = inertia_h
        result["group_inertia_loading_factor"][group] = inertia_loading_factor
        if cost >= 0.0:
            result["group_marginal_cost_eur_mwh"][group] = float(cost)
        for member in members:
            result["plant_group"][member] = group
    return result


def _build_national_transport_topology(
    *,
    zones: list[str],
    raw_bus_country: dict[str, str],
    raw_ac_corr: list[str],
    raw_ac_ends: dict[str, tuple[str, str]],
    raw_ac_fmax_nominal: dict[str, float],
    raw_ac_fmax: dict[str, float],
    raw_dc_links: list[str],
    raw_dc_ends: dict[str, tuple[str, str]],
    raw_dc_pmax_nominal: dict[str, float],
    raw_dc_pmax: dict[str, float],
    ntc: bool,
    ntc_map: dict[tuple[str, str], float],
) -> dict[str, Any]:
    """Combine cross-border branch ratings or directed NTCs into the national dispatch network."""
    active_zones = {str(zone) for zone in zones}
    pair_nominal: dict[tuple[str, str], float] = defaultdict(float)
    pair_capacity: dict[tuple[str, str], float] = defaultdict(float)

    if ntc:
        for (zone_from, zone_to), capacity in ntc_map.items():
            zone_a = str(zone_from)
            zone_b = str(zone_to)
            if zone_a == zone_b or zone_a not in active_zones or zone_b not in active_zones:
                continue
            pair = tuple(sorted((zone_a, zone_b)))
            pair_nominal[pair] = max(pair_nominal[pair], max(0.0, float(capacity)))
            pair_capacity[pair] = pair_nominal[pair]
        capacity_source = "ntc"
    else:
        for line in raw_ac_corr:
            bus_from, bus_to = raw_ac_ends[line]
            zone_from = str(raw_bus_country.get(str(bus_from), ""))
            zone_to = str(raw_bus_country.get(str(bus_to), ""))
            if zone_from == zone_to or zone_from not in active_zones or zone_to not in active_zones:
                continue
            pair = tuple(sorted((zone_from, zone_to)))
            pair_nominal[pair] += max(0.0, float(raw_ac_fmax_nominal.get(line, 0.0)))
            pair_capacity[pair] += max(0.0, float(raw_ac_fmax.get(line, 0.0)))
        for link in raw_dc_links:
            bus_from, bus_to = raw_dc_ends[link]
            zone_from = str(raw_bus_country.get(str(bus_from), ""))
            zone_to = str(raw_bus_country.get(str(bus_to), ""))
            if zone_from == zone_to or zone_from not in active_zones or zone_to not in active_zones:
                continue
            pair = tuple(sorted((zone_from, zone_to)))
            pair_nominal[pair] += max(0.0, float(raw_dc_pmax_nominal.get(link, 0.0)))
            pair_capacity[pair] += max(0.0, float(raw_dc_pmax.get(link, 0.0)))
        capacity_source = "line_aggregate"

    ac_corr: list[str] = []
    ac_ends: dict[str, tuple[str, str]] = {}
    ac_fmax_nominal: dict[str, float] = {}
    ac_fmax: dict[str, float] = {}
    capacity_rows: list[dict[str, Any]] = []
    for (zone_from, zone_to), capacity in sorted(pair_capacity.items()):
        if capacity <= 0.0:
            continue
        line = f"national::{zone_from}::{zone_to}"
        ac_corr.append(line)
        ac_ends[line] = (_national_zone_bus_id(zone_from), _national_zone_bus_id(zone_to))
        ac_fmax_nominal[line] = float(pair_nominal[(zone_from, zone_to)])
        ac_fmax[line] = float(capacity)
        capacity_rows.append(
            {
                "zone_from": zone_from,
                "zone_to": zone_to,
                "capacity_source": capacity_source,
                "nominal_capacity": float(pair_nominal[(zone_from, zone_to)]),
                "effective_capacity": float(capacity),
                "ntc_forward": float(ntc_map.get((zone_from, zone_to), 0.0)) if ntc else np.nan,
                "ntc_reverse": float(ntc_map.get((zone_to, zone_from), 0.0)) if ntc else np.nan,
            }
        )

    return {
        "buses": [_national_zone_bus_id(zone) for zone in sorted(active_zones)],
        "bus_country": {
            _national_zone_bus_id(zone): zone
            for zone in sorted(active_zones)
        },
        "ac_corr": ac_corr,
        "ac_ends": ac_ends,
        "ac_b": {line: 1.0 for line in ac_corr},
        "ac_fmax_nominal": ac_fmax_nominal,
        "ac_fmax": ac_fmax,
        "ac_npar": {line: 1 for line in ac_corr},
        "ac_parent_corridor": {line: line for line in ac_corr},
        "dc_links": [],
        "dc_ends": {},
        "dc_pmax_nominal": {},
        "dc_pmax": {},
        "dc_poles": {},
        "freq_corr": {line: 0 for line in ac_corr},
        "dur_corr": {line: 1 for line in ac_corr},
        "freq_dc": {},
        "dur_dc": {},
        "capacity_source": capacity_source,
        "capacity_rows": capacity_rows,
    }


def _write_national_ed_capacity_diagnostics(
    *,
    ctx: dict[str, Any],
    output_dir: Path,
) -> None:
    if str(ctx.get("network_mode", "")) != "ed_national":
        return
    rows = [dict(row) for row in ctx.get("national_ed_capacity_rows", [])]
    columns = [
        "zone_from",
        "zone_to",
        "capacity_source",
        "nominal_capacity_mw",
        "effective_capacity_mw",
        "ntc_forward_mw",
        "ntc_reverse_mw",
    ]
    scale_to_mw = float(ctx.get("power_scale_to_mw", 1.0))
    output_rows = []
    for row in rows:
        output_rows.append(
            {
                "zone_from": row["zone_from"],
                "zone_to": row["zone_to"],
                "capacity_source": row["capacity_source"],
                "nominal_capacity_mw": float(row["nominal_capacity"]) * scale_to_mw,
                "effective_capacity_mw": float(row["effective_capacity"]) * scale_to_mw,
                "ntc_forward_mw": float(row["ntc_forward"]) * scale_to_mw,
                "ntc_reverse_mw": float(row["ntc_reverse"]) * scale_to_mw,
            }
        )
    pd.DataFrame(output_rows, columns=columns).to_csv(
        Path(output_dir) / "national_ed_transfer_capacities.csv",
        index=False,
        sep=";",
    )


def _country_load_from_bus_data(
    *,
    peak_load_cn_bus: dict[tuple[int, str, str, int], float],
    bus_by_country: dict[str, list[str]],
    year: int,
    country: str,
    week: int,
) -> float:
    return sum(
        max(0.0, float(peak_load_cn_bus.get((int(year), str(country), str(bus), int(week)), 0.0)))
        for bus in bus_by_country.get(str(country), [])
    )


def _country_shortage_guard_bound(
    *,
    peak_load_cn_bus: dict[tuple[int, str, str, int], float],
    bus_by_country: dict[str, list[str]],
    fr_req: dict[str, float],
    year: int,
    country: str,
    week: int,
) -> float:
    """Bound country shortage by demand plus its reserve requirement.

    This is a physical constraint bound in solver power units, not an
    objective penalty. Using the same scaling as dispatch avoids mixing
    MW and GW in the export-guard disjunction.
    """
    load = _country_load_from_bus_data(
        peak_load_cn_bus=peak_load_cn_bus,
        bus_by_country=bus_by_country,
        year=int(year),
        country=str(country),
        week=int(week),
    )
    return max(0.0, float(load) + max(0.0, float(fr_req.get(str(country), 0.0))))


def _zone_shortage_guard_bound(
    *,
    source_countries: list[str],
    peak_load_cn_bus: dict[tuple[int, str, str, int], float],
    bus_by_country: dict[str, list[str]],
    fr_req: dict[str, float],
    year: int,
    week: int,
) -> float:
    return sum(
        _country_shortage_guard_bound(
            peak_load_cn_bus=peak_load_cn_bus,
            bus_by_country=bus_by_country,
            fr_req=fr_req,
            year=year,
            country=country,
            week=week,
        )
        for country in source_countries
    )


def _country_export_allowed_solution_value(
    *,
    country_export_allowed: Any | None,
    country_balance_zone: dict[str, str],
    year: int,
    country: str,
    week: int,
) -> float:
    if country_export_allowed is None:
        return float(np.nan)
    balance_zone = str(country_balance_zone.get(str(country), str(country)))
    return float(country_export_allowed[year, balance_zone, week].X)


def _country_net_export_capacity_bound(
    *,
    country: str,
    bus_country: dict[str, str],
    ac_corr: list[str],
    ac_ends: dict[str, tuple[str, str]],
    ac_fmax: dict[str, float],
    dc_links: list[str],
    dc_ends: dict[str, tuple[str, str]],
    dc_pmax: dict[str, float],
) -> float:
    country_id = str(country)
    cap = 0.0
    for line in ac_corr:
        n_from, n_to = ac_ends[line]
        c_from = str(bus_country.get(n_from, ""))
        c_to = str(bus_country.get(n_to, ""))
        if (c_from == country_id and c_to != country_id) or (c_to == country_id and c_from != country_id):
            cap += max(0.0, float(ac_fmax.get(line, 0.0)))
    for link in dc_links:
        n_from, n_to = dc_ends[link]
        c_from = str(bus_country.get(n_from, ""))
        c_to = str(bus_country.get(n_to, ""))
        if (c_from == country_id and c_to != country_id) or (c_to == country_id and c_from != country_id):
            cap += max(0.0, float(dc_pmax.get(link, 0.0)))
    return float(cap)


def _country_net_export_expr(
    *,
    country: str,
    bus_country: dict[str, str],
    ac_corr: list[str],
    ac_ends: dict[str, tuple[str, str]],
    ac_flow,
    dc_links: list[str],
    dc_ends: dict[str, tuple[str, str]],
    dc_flow,
) -> gp.LinExpr:
    """Form signed net export across a country/zone boundary.

    Internal transfers cancel. Restricting this expression does not prohibit
    transit with simultaneous imports and exports and nonpositive net export.
    """
    country_id = str(country)
    expr = gp.LinExpr(0.0)
    for line in ac_corr:
        n_from, n_to = ac_ends[line]
        c_from = str(bus_country.get(n_from, ""))
        c_to = str(bus_country.get(n_to, ""))
        if c_from == country_id and c_to != country_id:
            expr += ac_flow(line)
        elif c_to == country_id and c_from != country_id:
            expr -= ac_flow(line)
    for link in dc_links:
        n_from, n_to = dc_ends[link]
        c_from = str(bus_country.get(n_from, ""))
        c_to = str(bus_country.get(n_to, ""))
        if c_from == country_id and c_to != country_id:
            expr += dc_flow(link)
        elif c_to == country_id and c_from != country_id:
            expr -= dc_flow(link)
    return expr


def _build_index_sets(
    *,
    years: list[int],
    countries: list[str],
    weeks: list[int],
    groups: list[str],
    buses: list[str],
    bus_by_country: dict[str, list[str]],
    ac_corr: list[str],
    dc_links: list[str],
) -> dict[str, gp.tuplelist]:
    return {
        "index_ycw": gp.tuplelist((y, c, w) for y in years for c in countries for w in weeks),
        "index_gr_w": gp.tuplelist((g, w) for g in groups for w in weeks),
        "index_ygw": gp.tuplelist((y, g, w) for y in years for g in groups for w in weeks),
        "index_nw": gp.tuplelist((y, n, w) for y in years for n in buses for w in weeks),
        "index_cnw": gp.tuplelist(
            (y, c, n, w)
            for y in years
            for c in countries
            for n in bus_by_country.get(c, [])
            for w in weeks
        ),
        "index_acw": gp.tuplelist((y, l, w) for y in years for l in ac_corr for w in weeks),
        "index_dcw": gp.tuplelist((y, k, w) for y in years for k in dc_links for w in weeks),
    }


def _build_base_model_from_ctx(
    *,
    ctx: dict[str, Any],
    ref_year: int,
    soft_max_revision_slack: bool = True,
) -> dict[str, Any]:
    """Build the full compact MIP from a prepared solver context.

    The model contains first-stage weekly generator and line-maintenance
    variables plus scenario-week dispatch, reserve, ENS, and DC power-flow
    variables. It is useful for direct optimization and for exact evaluation of
    fixed heuristic schedules.
    """
    years = ctx["years"]
    weeks = ctx["weeks"]
    countries = ctx["countries"]
    num_weeks = ctx["num_weeks"]
    groups = ctx["groups"]
    buses = ctx["buses"]
    bus_country = ctx["bus_country"]
    ac_corr = ctx["ac_corr"]
    dc_links = ctx["dc_links"]
    group_country = ctx["group_country"]
    group_fuel = ctx["group_fuel"]
    group_chp = ctx["group_chp"]
    n_units = ctx["n_units"]
    cap_unit_mw = ctx["cap_unit_mw"]
    group_inertia_h = ctx.get("group_inertia_h", {})
    group_inertia_loading_factor = ctx.get("group_inertia_loading_factor", {})
    dur_rev_group = ctx["dur_rev_group"]
    dur_rev_group_long = ctx["dur_rev_group_long"]
    groups_by_country = ctx["groups_by_country"]
    fuels = ctx["fuels"]
    max_rev_plants = ctx["max_rev_plants"]
    ac_npar = ctx["ac_npar"]
    ac_ends = ctx["ac_ends"]
    ac_b = ctx["ac_b"]
    ac_fmax = ctx["ac_fmax"]
    ac_in_by_bus = ctx["ac_in_by_bus"]
    ac_out_by_bus = ctx["ac_out_by_bus"]
    dc_ends = ctx["dc_ends"]
    dc_pmax = ctx["dc_pmax"]
    dc_poles = ctx["dc_poles"]
    dc_branch_type = ctx.get("dc_branch_type", {})
    converter_associated_dc_links = ctx.get("converter_associated_dc_links", {})
    dc_in_by_bus = ctx["dc_in_by_bus"]
    dc_out_by_bus = ctx["dc_out_by_bus"]
    ptdf_terms_by_line = ctx.get("ptdf_terms_by_line", {})
    freq_corr = ctx["freq_corr"]
    dur_corr = ctx["dur_corr"]
    freq_dc = ctx["freq_dc"]
    dur_dc = ctx["dur_dc"]
    peak_load_cn_bus = ctx["peak_load_cn_bus"]
    bess_cap_cn_bus = ctx["bess_cap_cn_bus"]
    hydro_stor_cn_bus = ctx["hydro_stor_cn_bus"]
    hydro_ror_cn_bus = ctx["hydro_ror_cn_bus"]
    res_avail_cn_bus = ctx["res_avail_cn_bus"]
    other_res_cn_bus = ctx["other_res_cn_bus"]
    other_nonres_cn_bus = ctx["other_nonres_cn_bus"]
    dsr_cap_cn_bus = ctx["dsr_cap_cn_bus"]
    fr_req = ctx["fr_req"]
    winter_weeks_by_country = ctx["winter_weeks_by_country"]
    winter_protected_fuel_codes = set(ctx.get("winter_protected_fuel_codes", DEFAULT_WINTER_PROTECTED_FUEL_CODES))
    winter_protect_chp = bool(ctx.get("winter_protect_chp", DEFAULT_WINTER_PROTECT_CHP))
    network_mode = str(ctx.get("network_mode", "opf"))
    flow_formulation = ctx["flow_formulation"]
    line_maint = ctx["line_maint"]
    _validate_line_maintenance_ac_representation(
        line_maint=bool(line_maint),
        disaggregate_parallel_ac_lines=bool(ctx.get("disaggregate_parallel_ac_lines", False)),
        ac_npar=ac_npar,
    )
    theta_bound_rad = ctx.get("theta_bound_rad", DEFAULT_THETA_BOUND_RAD)
    ntc = ctx["ntc"]
    ntc_map = ctx["ntc_map"]
    border_ac = ctx["border_ac"]
    border_dc = ctx["border_dc"]
    bus_by_country = ctx["bus_by_country"]
    countries_on_bus = ctx["countries_on_bus"]
    groups_by_country = ctx["groups_by_country"]
    gas_groups_by_country_bus = ctx["gas_groups_by_country_bus"]
    other_therm_groups_by_country_bus = ctx["other_therm_groups_by_country_bus"]
    long_revision_min_share = ctx["long_revision_min_share"]
    long_revision_max_share = ctx["long_revision_max_share"]
    long_revision_enabled = bool(ctx.get("long_revision_enabled", DEFAULT_LONG_REVISION_ENABLED))
    index_ycw = ctx["index_ycw"]
    index_gr_w = ctx["index_gr_w"]
    index_ygw = ctx["index_ygw"]
    index_nw = ctx["index_nw"]
    index_cnw = ctx["index_cnw"]
    index_acw = ctx["index_acw"]
    index_dcw = ctx["index_dcw"]
    bess_avail = ctx["bess_avail"]
    load_exp = ctx["load_exp"]
    capacity_reserve_support_exp = ctx["capacity_reserve_support_exp"]
    country_self_supply_min_margin = ctx.get("country_self_supply_min_margin")
    country_self_supply_hard = bool(ctx.get("country_self_supply_hard", DEFAULT_COUNTRY_SELF_SUPPLY_HARD))
    allow_ens = bool(ctx.get("allow_ens", True))
    country_export_shortage_guard = bool(ctx.get("country_export_shortage_guard", DEFAULT_COUNTRY_EXPORT_SHORTAGE_GUARD))
    balance_zones = ctx["balance_zones"]
    balance_zone_sources = ctx["balance_zone_sources"]
    index_yzw = ctx["index_yzw"]

    build_start = time.perf_counter()
    _opf_log(
        f"Building base OPF model for ref_year={ref_year}: "
        f"years={len(years)}, weeks={len(weeks)}, countries={len(countries)}, "
        f"groups={len(groups)}, buses={len(buses)}, ac_corridors={len(ac_corr)}, dc_links={len(dc_links)}"
    )
    m = gp.Model(f"single_stage_dispatch_maintenance_opf_{ref_year}")

    group_start = time.perf_counter()
    _opf_log("Adding variables")
    ens = m.addVars(index_ycw, lb=0.0, name="ens") if allow_ens else None
    sys_res = m.addVars(countries, weeks, lb=-GRB.INFINITY, name="sys_reserve")
    z_line_capacity_margin = m.addVar(lb=0.0, ub=1.0, name="z_line_capacity_margin")
    z_inertia_availability = m.addVar(lb=0.0, ub=1.0, name="z_inertia_availability")

    gen_therm_group = m.addVars(index_ygw, lb=0.0, name="gen_therm_group")
    gen_gas_cn_node = m.addVars(index_cnw, lb=0.0, name="gen_gas_cn_node")
    gen_other_cn_node = m.addVars(index_cnw, lb=0.0, name="gen_other_cn_node")
    p_ror_cn_node = m.addVars(index_cnw, lb=0.0, name="p_ror_cn_node")
    p_hyd_cn_node = m.addVars(index_cnw, lb=0.0, name="p_hyd_cn_node")
    bess_cn_node = m.addVars(index_cnw, lb=0.0, name="bess_cn_node")
    res_cn_node = m.addVars(index_cnw, lb=0.0, name="res_cn_node")
    other_res_cn_node = m.addVars(index_cnw, lb=0.0, name="other_res_cn_node")
    other_nonres_cn_node = m.addVars(index_cnw, lb=0.0, name="other_nonres_cn_node")
    dsr_cn_node = m.addVars(index_cnw, lb=0.0, name="dsr_cn_node")
    ens_cn_node = m.addVars(index_cnw, lb=0.0, name="ens_cn_node") if allow_ens else None

    a_group = m.addVars(index_gr_w, vtype=GRB.INTEGER, lb=0, name="group_avail_units")
    y_group_std = m.addVars(index_gr_w, vtype=GRB.INTEGER, lb=0, name="group_start_std")
    y_group_long = m.addVars(index_gr_w, vtype=GRB.INTEGER, lb=0, name="group_start_long") if long_revision_enabled else None
    n_long = m.addVars(groups, vtype=GRB.INTEGER, lb=0, name="group_n_long") if long_revision_enabled else None

    fr_load_cn_node = m.addVars(index_cnw, lb=0.0, name="fr_load_cn_node")

    slack_rev_plant = (
        m.addVars(countries, weeks, lb=0.0, name="slack_rev_plant")
        if bool(soft_max_revision_slack)
        else None
    )
    country_export_allowed = (
        m.addVars(index_yzw, vtype=GRB.BINARY, name="country_export_allowed")
        if country_export_shortage_guard
        else None
    )
    slack_country_self_supply = (
        m.addVars(countries, weeks, lb=0.0, name="slack_country_self_supply")
        if country_self_supply_min_margin is not None and not country_self_supply_hard
        else None
    )

    theta_lb, theta_ub = _theta_bounds_for_formulation(
        flow_formulation=flow_formulation,
        theta_bound_rad=theta_bound_rad,
    )
    f_ac = m.addVars(index_acw, lb=-GRB.INFINITY, name="flow_ac")
    f_dc = m.addVars(index_dcw, lb=-GRB.INFINITY, name="flow_dc")
    theta = m.addVars(index_nw, lb=theta_lb, ub=theta_ub, name="theta") if flow_formulation != "cycle" else {}
    inj_bus = m.addVars(index_nw, lb=-GRB.INFINITY, name="inj_bus")

    ac_maintenance_vtype = GRB.BINARY if bool(ctx.get("disaggregate_parallel_ac_lines", False)) else GRB.INTEGER
    m_corr = m.addVars(ac_corr, weeks, vtype=ac_maintenance_vtype, lb=0, name="corr_maint_active")
    s_corr = m.addVars(ac_corr, weeks, vtype=ac_maintenance_vtype, lb=0, name="corr_maint_start")
    m_dc = m.addVars(dc_links, weeks, vtype=GRB.INTEGER, lb=0, name="dc_maint_active")
    s_dc = m.addVars(dc_links, weeks, vtype=GRB.INTEGER, lb=0, name="dc_maint_start")
    _finish_phase("Variables added", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding constraint group: maintenance scheduling and availability")
    for g in groups:
        group_size = int(n_units[g])
        start_expr = gp.quicksum(y_group_std[g, w] for w in weeks)
        if long_revision_enabled and y_group_long is not None:
            start_expr += gp.quicksum(y_group_long[g, w] for w in weeks)
        m.addConstr(
            start_expr == group_size,
            name=f"c_rev_one_start_{g}",
        )
        if long_revision_enabled and y_group_long is not None and n_long is not None:
            m.addConstr(n_long[g] == gp.quicksum(y_group_long[g, w] for w in weeks), name=f"c_nlong_def_{g}")
        dur = int(dur_rev_group[g])
        dur_long = int(dur_rev_group_long[g])
        if long_revision_enabled and n_long is not None:
            n_long[g].ub = group_size
        for w in weeks:
            y_group_std[g, w].ub = group_size
            if long_revision_enabled and y_group_long is not None:
                y_group_long[g, w].ub = group_size
            a_group[g, w].ub = group_size
        for w in range(num_weeks - dur + 1, num_weeks):
            y_group_std[g, w].ub = 0
        if long_revision_enabled and y_group_long is not None:
            for w in range(num_weeks - dur_long + 1, num_weeks):
                y_group_long[g, w].ub = 0
        if _is_winter_protected_group(
            group=g,
            group_chp=group_chp,
            group_fuel=group_fuel,
            winter_protect_chp=winter_protect_chp,
            winter_protected_fuel_codes=winter_protected_fuel_codes,
        ):
            winter_set = winter_weeks_by_country.get(group_country[g], set())
            for w in weeks:
                if not _chp_revision_start_allowed(start_week=w, duration_weeks=dur, winter_weeks=winter_set):
                    y_group_std[g, w].ub = 0
                if (
                    long_revision_enabled
                    and y_group_long is not None
                    and not _chp_revision_start_allowed(start_week=w, duration_weeks=dur_long, winter_weeks=winter_set)
                ):
                    y_group_long[g, w].ub = 0
        for w in weeks:
            expr = (
                group_size
                - gp.quicksum(y_group_std[g, w - d] for d in range(dur) if (w - d) >= 0)
            )
            if long_revision_enabled and y_group_long is not None:
                expr -= gp.quicksum(y_group_long[g, w - d] for d in range(dur_long) if (w - d) >= 0)
            m.addConstr(a_group[g, w] == expr, name=f"c_group_avail_{g}_{w}")
    _finish_phase("Constraint group maintenance scheduling and availability", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding constraint group: long maintenance share")
    if long_revision_enabled and n_long is not None:
        long_revision_target_cap_by_country_fuel = ctx.get("long_revision_target_cap_by_country_fuel", {})
        for c in countries:
            for fuel in fuels:
                gs = [g for g in groups_by_country[c] if str(group_fuel.get(g, "")).strip().upper() == fuel]
                if not gs:
                    continue
                total_cap = float(sum(cap_unit_mw[g] * int(n_units[g]) for g in gs))
                if total_cap <= 0.0:
                    continue
                total_units = int(sum(int(n_units[g]) for g in gs))
                enforce_min_long_share = total_units > 1
                max_cap_long = float(long_revision_max_share) * total_cap
                long_cap = gp.quicksum(cap_unit_mw[g] * n_long[g] for g in gs)
                target_cap_long = long_revision_target_cap_by_country_fuel.get((str(c), str(fuel).strip().upper()))
                if target_cap_long is not None:
                    m.addConstr(long_cap == float(target_cap_long), name=f"c_target_long_cap_{c}_{fuel}")
                elif enforce_min_long_share:
                    min_cap_long = float(long_revision_min_share) * total_cap
                    m.addConstr(long_cap >= min_cap_long, name=f"c_min_long_cap_{c}_{fuel}")
                if target_cap_long is None:
                    m.addConstr(long_cap <= max_cap_long, name=f"c_max_long_cap_{c}_{fuel}")
    _finish_phase("Constraint group long maintenance share", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding constraint group: maximum parallel revisions")
    max_rev_plants_alt = 15
    for c in countries:
        max_rev = int(max_rev_plants.get(c, max_rev_plants_alt))
        for w in weeks:
            expr = gp.quicksum(int(n_units[g]) - a_group[g, w] for g in groups_by_country[c])
            if slack_rev_plant is not None:
                m.addConstr(expr - slack_rev_plant[c, w] <= max_rev, name=f"c_max_parallel_rev_{c}_{w}")
            else:
                m.addConstr(expr <= max_rev, name=f"c_max_parallel_rev_{c}_{w}")
    _finish_phase("Constraint group maximum parallel revisions", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding constraint group: line maintenance schedule")
    if line_maint:
        for l in ac_corr:
            max_maint_units = (
                0 if int(freq_corr[l]) <= 0 else _max_maint_units_for_connection(ac_npar[l])
            )
            event_duration = int(dur_corr[l])
            for w in weeks:
                m_corr[l, w].ub = max_maint_units
                s_corr[l, w].ub = max_maint_units
                if w > num_weeks - event_duration:
                    s_corr[l, w].ub = 0
                m.addConstr(
                    m_corr[l, w]
                    == gp.quicksum(s_corr[l, tau] for tau in range(max(0, w - event_duration + 1), w + 1)),
                    name=f"c_corr_active_{l}_{w}",
                )
            m.addConstr(
                gp.quicksum(s_corr[l, w] for w in weeks) == int(freq_corr[l]) * int(ac_npar[l]),
                name=f"c_corr_total_{l}",
            )
        _add_dc_maintenance_schedule_constraints(
            m=m,
            dc_links=dc_links,
            weeks=weeks,
            num_weeks=num_weeks,
            dc_poles=dc_poles,
            freq_dc=freq_dc,
            dur_dc=dur_dc,
            dc_branch_type=dc_branch_type,
            converter_associated_dc_links=converter_associated_dc_links,
            m_dc=m_dc,
            s_dc=s_dc,
        )
        country_limit_constraints = _add_line_maintenance_country_limit_constraints(
            m=m,
            weeks=weeks,
            bus_country=bus_country,
            ac_corr=ac_corr,
            ac_ends=ac_ends,
            dc_links=[k for k in dc_links if dc_branch_type.get(k, "link") != "converter"],
            dc_ends=dc_ends,
            m_corr=m_corr,
            m_dc=m_dc,
            max_units_per_country_week=int(ctx["max_line_maint_units_per_country_week"]),
            max_units_per_country_week_by_country=ctx.get("max_line_maint_units_per_country_week_by_country"),
        )
        _opf_log(f"Line maintenance country limits added: constraints={country_limit_constraints}")
        border_capacity_constraints = _add_line_maintenance_border_capacity_constraints(
            m=m,
            weeks=weeks,
            bus_country=bus_country,
            ac_corr=ac_corr,
            ac_ends=ac_ends,
            ac_fmax=ac_fmax,
            ac_npar=ac_npar,
            dc_links=[k for k in dc_links if dc_branch_type.get(k, "link") != "converter"],
            dc_ends=dc_ends,
            dc_pmax=dc_pmax,
            dc_poles=dc_poles,
            m_corr=m_corr,
            m_dc=m_dc,
            max_maint_capacity_share=float(ctx["line_maint_max_border_maint_capacity_share"]),
        )
        _opf_log(f"Line maintenance border capacity limits added: constraints={border_capacity_constraints}")
    else:
        for l in ac_corr:
            for w in weeks:
                m_corr[l, w].ub = 0
                s_corr[l, w].ub = 0
        for k in dc_links:
            for w in weeks:
                m_dc[k, w].ub = 0
                s_dc[k, w].ub = 0
    _finish_phase("Constraint group line maintenance schedule", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding constraint group: theta reference")
    if network_mode == "opf" and flow_formulation == "theta":
        for component in _build_ac_components(buses, ac_corr, ac_ends):
            if component:
                slack_bus = component[0]
                for y in years:
                    for w in weeks:
                        m.addConstr(theta[y, slack_bus, w] == 0.0, name=f"c_theta_ref_{y}_{slack_bus}_{w}")
    _finish_phase("Constraint group theta reference", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding constraint group: NTC limits")
    if ntc:
        for y in years:
            for (i, j), cap in ntc_map.items():
                for w in weeks:
                    expr = gp.LinExpr()
                    for l, sign in border_ac.get((i, j), []):
                        expr += sign * f_ac[y, l, w]
                    for k, sign in border_dc.get((i, j), []):
                        expr += sign * f_dc[y, k, w]
                    m.addConstr(expr <= float(cap), name=f"c_ntc_{y}_{i}_{j}_{w}")
    _finish_phase("Constraint group NTC limits", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding constraint group: AC flow physics and capacities")
    for y in years:
        for l in ac_corr:
            n_from, n_to = ac_ends[l]
            bval = float(ac_b[l])
            f_total = float(ac_fmax[l])
            f_single = f_total / max(1, int(ac_npar[l]))
            for w in weeks:
                if network_mode == "opf" and flow_formulation == "theta":
                    theta_diff = theta[y, n_from, w] - theta[y, n_to, w]
                    if bool(line_maint):
                        m.addGenConstrIndicator(
                            m_corr[l, w],
                            0,
                            f_ac[y, l, w] - bval * theta_diff,
                            GRB.EQUAL,
                            0.0,
                            name=f"c_ohm_online_{y}_{l}_{w}",
                        )
                    else:
                        m.addConstr(f_ac[y, l, w] == bval * theta_diff, name=f"c_ohm_{y}_{l}_{w}")
                m.addConstr(f_ac[y, l, w] <= f_total - f_single * m_corr[l, w], name=f"c_ac_cap_pos_{y}_{l}_{w}")
                m.addConstr(-f_ac[y, l, w] <= f_total - f_single * m_corr[l, w], name=f"c_ac_cap_neg_{y}_{l}_{w}")
                if network_mode == "ed_national" and str(bus_country.get(n_from, "")) == str(bus_country.get(n_to, "")):
                    m.addConstr(f_ac[y, l, w] == 0.0, name=f"c_ed_national_internal_ac_{y}_{l}_{w}")
    _finish_phase("Constraint group AC flow physics and capacities", group_start)

    if network_mode == "opf" and flow_formulation == "cycle":
        # Prepared by the shared optimize path AFTER warm starts/fixed schedules.
        m._cycle_formulation = CycleFlowFormulation(
            model=m, ends={l: ac_ends[l] for l in ac_corr}, susceptance=ac_b, capacity=ac_fmax,
            flows=f_ac, maintenance=m_corr if line_maint else None,
            years=years, weeks=weeks,
        )

    group_start = time.perf_counter()
    _opf_log("Adding constraint group: DC flow capacities")
    for y in years:
        for k in dc_links:
            p_total = float(dc_pmax[k])
            p_single = p_total / max(1, int(dc_poles[k]))
            for w in weeks:
                m.addConstr(f_dc[y, k, w] <= p_total - p_single * m_dc[k, w], name=f"c_dc_cap_pos_{y}_{k}_{w}")
                m.addConstr(-f_dc[y, k, w] <= p_total - p_single * m_dc[k, w], name=f"c_dc_cap_neg_{y}_{k}_{w}")
                n_from, n_to = dc_ends[k]
                if network_mode == "ed_national" and str(bus_country.get(n_from, "")) == str(bus_country.get(n_to, "")):
                    m.addConstr(f_dc[y, k, w] == 0.0, name=f"c_ed_national_internal_dc_{y}_{k}_{w}")
    _finish_phase("Constraint group DC flow capacities", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding constraint group: resource capacities and thermal bus links")
    for y in years:
        for g in groups:
            for w in weeks:
                m.addConstr(
                    gen_therm_group[y, g, w] <= cap_unit_mw[g] * a_group[g, w],
                    name=f"c_group_therm_cap_{y}_{g}_{w}",
                )
        for c in countries:
            for n in bus_by_country.get(c, []):
                for w in weeks:
                    avail_ror = float(hydro_ror_cn_bus.get((y, c, n, w), 0.0))
                    avail_hstor = float(hydro_stor_cn_bus.get((y, c, n, w), 0.0))
                    avail_bess = float(bess_cap_cn_bus.get((y, c, n, w), 0.0)) * float(bess_avail)
                    avail_res = float(res_avail_cn_bus.get((y, c, n, w), 0.0))
                    avail_other_res = float(other_res_cn_bus.get((y, c, n, w), 0.0))
                    avail_other_nonres = float(other_nonres_cn_bus.get((y, c, n, w), 0.0))
                    avail_dsr = float(dsr_cap_cn_bus.get((y, c, n, w), 0.0))

                    gas_groups_cn_bus = gas_groups_by_country_bus.get((c, n), [])
                    other_groups_cn_bus = other_therm_groups_by_country_bus.get((c, n), [])

                    m.addConstr(p_ror_cn_node[y, c, n, w] <= avail_ror, name=f"c_ror_cap_{y}_{c}_{n}_{w}")
                    m.addConstr(p_hyd_cn_node[y, c, n, w] <= avail_hstor, name=f"c_hydro_cap_{y}_{c}_{n}_{w}")
                    m.addConstr(bess_cn_node[y, c, n, w] <= avail_bess, name=f"c_bess_cap_{y}_{c}_{n}_{w}")
                    m.addConstr(res_cn_node[y, c, n, w] <= avail_res, name=f"c_res_cap_{y}_{c}_{n}_{w}")
                    m.addConstr(other_res_cn_node[y, c, n, w] <= avail_other_res, name=f"c_other_res_cap_{y}_{c}_{n}_{w}")
                    m.addConstr(other_nonres_cn_node[y, c, n, w] <= avail_other_nonres, name=f"c_other_nonres_cap_{y}_{c}_{n}_{w}")
                    m.addConstr(dsr_cn_node[y, c, n, w] <= avail_dsr, name=f"c_dsr_cap_{y}_{c}_{n}_{w}")
                    m.addConstr(
                        gen_gas_cn_node[y, c, n, w]
                        == gp.quicksum(gen_therm_group[y, g, w] for g in gas_groups_cn_bus),
                        name=f"c_gas_link_{y}_{c}_{n}_{w}",
                    )
                    m.addConstr(
                        gen_other_cn_node[y, c, n, w]
                        == gp.quicksum(gen_therm_group[y, g, w] for g in other_groups_cn_bus),
                        name=f"c_other_therm_link_{y}_{c}_{n}_{w}",
                    )
    _finish_phase("Constraint group resource capacities and thermal bus links", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding constraint group: country frequency-reserve load allocation")
    for y in years:
        for c in countries:
            for w in weeks:
                m.addConstr(
                    gp.quicksum(fr_load_cn_node[y, c, n, w] for n in bus_by_country.get(c, []))
                    == max(0.0, float(fr_req.get(c, 0.0))),
                    name=f"c_fr_load_alloc_{y}_{c}_{w}",
                )
    _finish_phase("Constraint group country frequency-reserve load allocation", group_start)

    group_start = time.perf_counter()
    _opf_log(f"Adding constraint group: network balance ({network_mode}/{flow_formulation})")
    if flow_formulation == "ptdf":
        for y in years:
            for n in buses:
                for w in weeks:
                    dc_in = gp.quicksum(f_dc[y, k, w] for k in dc_in_by_bus[n])
                    dc_out = gp.quicksum(f_dc[y, k, w] for k in dc_out_by_bus[n])
                    demand = sum(float(peak_load_cn_bus.get((y, c, n, w), 0.0)) for c in countries_on_bus.get(n, []))
                    demand += gp.quicksum(fr_load_cn_node[y, c, n, w] for c in countries_on_bus.get(n, []))
                    gen_net = gp.quicksum(
                        gen_gas_cn_node[y, c, n, w]
                        + gen_other_cn_node[y, c, n, w]
                        + p_ror_cn_node[y, c, n, w]
                        + p_hyd_cn_node[y, c, n, w]
                        + bess_cn_node[y, c, n, w]
                        + res_cn_node[y, c, n, w]
                        + other_res_cn_node[y, c, n, w]
                        + other_nonres_cn_node[y, c, n, w]
                        + dsr_cn_node[y, c, n, w]
                        for c in countries_on_bus.get(n, [])
                    )
                    ens_node_sum = (
                        gp.quicksum(ens_cn_node[y, c, n, w] for c in countries_on_bus.get(n, []))
                        if ens_cn_node is not None
                        else 0.0
                    )
                    m.addConstr(inj_bus[y, n, w] == gen_net + dc_in - dc_out + ens_node_sum - demand, name=f"c_inj_bus_{y}_{n}_{w}")
            for w in weeks:
                m.addConstr(gp.quicksum(inj_bus[y, n, w] for n in buses) == 0.0, name=f"c_inj_balance_{y}_{w}")
                for l in ac_corr:
                    expr = gp.quicksum(
                        float(coeff) * inj_bus[y, n, w]
                        for n, coeff in ptdf_terms_by_line.get(str(l), [])
                    )
                    m.addConstr(f_ac[y, l, w] == expr, name=f"c_ptdf_{y}_{l}_{w}")
    else:
        for y in years:
            for n in buses:
                for w in weeks:
                    ac_in = gp.quicksum(f_ac[y, l, w] for l in ac_in_by_bus[n])
                    ac_out = gp.quicksum(f_ac[y, l, w] for l in ac_out_by_bus[n])
                    dc_in = gp.quicksum(f_dc[y, k, w] for k in dc_in_by_bus[n])
                    dc_out = gp.quicksum(f_dc[y, k, w] for k in dc_out_by_bus[n])
                    demand = sum(float(peak_load_cn_bus.get((y, c, n, w), 0.0)) for c in countries_on_bus.get(n, []))
                    demand += gp.quicksum(fr_load_cn_node[y, c, n, w] for c in countries_on_bus.get(n, []))
                    gen_net = gp.quicksum(
                        gen_gas_cn_node[y, c, n, w]
                        + gen_other_cn_node[y, c, n, w]
                        + p_ror_cn_node[y, c, n, w]
                        + p_hyd_cn_node[y, c, n, w]
                        + bess_cn_node[y, c, n, w]
                        + res_cn_node[y, c, n, w]
                        + other_res_cn_node[y, c, n, w]
                        + other_nonres_cn_node[y, c, n, w]
                        + dsr_cn_node[y, c, n, w]
                        for c in countries_on_bus.get(n, [])
                    )
                    ens_node_sum = (
                        gp.quicksum(ens_cn_node[y, c, n, w] for c in countries_on_bus.get(n, []))
                        if ens_cn_node is not None
                        else 0.0
                    )
                    m.addConstr(gen_net + (ac_in + dc_in) - (ac_out + dc_out) + ens_node_sum == demand, name=f"c_node_balance_{y}_{n}_{w}")
    _finish_phase(f"Constraint group network balance ({network_mode}/{flow_formulation})", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding constraint group: country ENS aggregation")
    for y in years:
        for c in countries:
            for w in weeks:
                if ens is not None and ens_cn_node is not None:
                    m.addConstr(ens[y, c, w] == gp.quicksum(ens_cn_node[y, c, n, w] for n in bus_by_country.get(c, [])), name=f"c_ens_agg_{y}_{c}_{w}")
    _finish_phase("Constraint group country ENS aggregation", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding constraint group: country net-export shortage guard")
    if country_export_shortage_guard and country_export_allowed is not None:
        for y in years:
            for export_zone in balance_zones:
                source_countries = balance_zone_sources[export_zone]
                export_bound = _country_net_export_capacity_bound(
                    country=export_zone,
                    bus_country=bus_country,
                    ac_corr=ac_corr,
                    ac_ends=ac_ends,
                    ac_fmax=ac_fmax,
                    dc_links=dc_links,
                    dc_ends=dc_ends,
                    dc_pmax=dc_pmax,
                )
                for w in weeks:
                    net_export = _country_net_export_expr(
                        country=export_zone,
                        bus_country=bus_country,
                        ac_corr=ac_corr,
                        ac_ends=ac_ends,
                        ac_flow=lambda line, yy=y, ww=w: f_ac[yy, line, ww],
                        dc_links=dc_links,
                        dc_ends=dc_ends,
                        dc_flow=lambda link, yy=y, ww=w: f_dc[yy, link, ww],
                    )
                    m.addConstr(
                        net_export <= float(export_bound) * country_export_allowed[y, export_zone, w],
                        name=f"c_country_net_export_guard_{y}_{export_zone}_{w}",
                    )
                    shortage_expr = gp.LinExpr(0.0)
                    if ens is not None:
                        shortage_expr += gp.quicksum(ens[y, c, w] for c in source_countries)
                    if ens is not None:
                        shortage_bound = _zone_shortage_guard_bound(
                            source_countries=source_countries,
                            peak_load_cn_bus=peak_load_cn_bus,
                            bus_by_country=bus_by_country,
                            fr_req=fr_req,
                            year=int(y),
                            week=int(w),
                        )
                        m.addConstr(
                            shortage_expr <= float(shortage_bound) * (1.0 - country_export_allowed[y, export_zone, w]),
                            name=f"c_country_shortage_export_guard_{y}_{export_zone}_{w}",
                        )
    _finish_phase("Constraint group country net-export shortage guard", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding constraint group: aggregate line capacity reserve metric")
    installed_line_capacity = _installed_line_capacity_total(
        ac_corr=ac_corr,
        ac_fmax=ac_fmax,
        dc_links=dc_links,
        dc_pmax=dc_pmax,
    )
    if installed_line_capacity > 0.0:
        for w in weeks:
            available_line_capacity = _line_available_capacity_expr(
                week=w,
                ac_corr=ac_corr,
                ac_fmax=ac_fmax,
                ac_npar=ac_npar,
                m_corr=m_corr,
                dc_links=dc_links,
                dc_pmax=dc_pmax,
                dc_poles=dc_poles,
                m_dc=m_dc,
            )
            m.addConstr(
                float(installed_line_capacity) * z_line_capacity_margin <= available_line_capacity,
                name=f"c_min_line_capacity_margin_{w}",
            )
    else:
        z_line_capacity_margin.ub = 0.0
    _finish_phase("Constraint group aggregate line capacity reserve metric", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding constraint group: aggregate inertia availability metric")
    installed_inertia_potential = _installed_thermal_inertia_potential(
        groups=groups,
        n_units=n_units,
        cap_unit_mw=cap_unit_mw,
        group_inertia_h=group_inertia_h,
        group_inertia_loading_factor=group_inertia_loading_factor,
    )
    if installed_inertia_potential > 0.0:
        for w in weeks:
            available_inertia_potential = _available_thermal_inertia_expr(
                week=w,
                groups=groups,
                cap_unit_mw=cap_unit_mw,
                group_inertia_h=group_inertia_h,
                group_inertia_loading_factor=group_inertia_loading_factor,
                a_group=a_group,
            )
            m.addConstr(
                float(installed_inertia_potential) * z_inertia_availability
                <= available_inertia_potential,
                name=f"c_min_inertia_availability_{w}",
            )
    else:
        z_inertia_availability.ub = 0.0
    _finish_phase("Constraint group aggregate inertia availability metric", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding constraint group: system reserve metric")
    for c in countries:
        for w in weeks:
            avail_therm_expr = gp.quicksum(cap_unit_mw[g] * a_group[g, w] for g in groups_by_country[c])
            m.addConstr(
                sys_res[c, w]
                == (
                    avail_therm_expr
                    + float(capacity_reserve_support_exp[(c, w)])
                    - float(load_exp[(c, w)])
                    - float(fr_req.get(c, 0.0))
                ),
                name=f"c_sys_res_{c}_{w}",
            )
            _add_country_self_supply_constraint(
                m=m,
                sys_res=sys_res,
                slack_country_self_supply=slack_country_self_supply,
                load_exp=load_exp,
                country_self_supply_min_margin=country_self_supply_min_margin,
                country=c,
                week=w,
            )
    _finish_phase("Constraint group system reserve metric", group_start)

    vars_dispatch = {
        "ens": ens,
        "sys_res": sys_res,
        "z_line_capacity_margin": z_line_capacity_margin,
        "z_inertia_availability": z_inertia_availability,
        "gen_therm_group": gen_therm_group,
        "gen_gas_cn_node": gen_gas_cn_node,
        "gen_other_cn_node": gen_other_cn_node,
        "p_ror_cn_node": p_ror_cn_node,
        "p_hyd_cn_node": p_hyd_cn_node,
        "bess_cn_node": bess_cn_node,
        "res_cn_node": res_cn_node,
        "other_res_cn_node": other_res_cn_node,
        "other_nonres_cn_node": other_nonres_cn_node,
        "dsr_cn_node": dsr_cn_node,
        "ens_cn_node": ens_cn_node,
        "fr_load_cn_node": fr_load_cn_node,
        "country_export_allowed": country_export_allowed,
    }
    if slack_country_self_supply is not None:
        vars_dispatch["slack_country_self_supply"] = slack_country_self_supply
    if slack_rev_plant is not None:
        vars_dispatch["slack_rev_plant"] = slack_rev_plant
    vars_maintenance = {
        "a_group": a_group,
        "y_group_std": y_group_std,
        "y_group_long": y_group_long,
        "n_long": n_long,
        "m_corr": m_corr,
        "s_corr": s_corr,
        "m_dc": m_dc,
        "s_dc": s_dc,
    }
    vars_network = {
        "f_ac": f_ac,
        "f_dc": f_dc,
        "theta": theta,
        "inj_bus": inj_bus,
    }
    vars_all = {}
    vars_all.update(vars_dispatch)
    vars_all.update(vars_maintenance)
    vars_all.update(vars_network)
    _finish_phase("Base OPF model build", build_start)
    return {
        "m": m,
        "vars": vars_all,
        "dispatch_vars": vars_dispatch,
        "maintenance_vars": vars_maintenance,
        "network_vars": vars_network,
        **vars_all,
    }


def _prepare_solver_context(
    *,
    DATA: dict,
    line_maint: bool,
    ntc: bool,
    gurobi_parameters: dict | None,
    bess_avail: float,
    winter_weeks: dict | list[int] | None,
    network_mode: str,
    flow_formulation: str | None,
    long_revision_min_share: float,
    long_revision_max_share: float,
    long_revision_enabled: bool = DEFAULT_LONG_REVISION_ENABLED,
    long_revision_target_share: float | None = DEFAULT_LONG_REVISION_TARGET_SHARE,
    benders_beta_tolerance: float = DEFAULT_BENDERS_BETA_TOLERANCE,
    exact_single_line_outage: bool = False,
    theta_bound_rad: float | None = DEFAULT_THETA_BOUND_RAD,
    big_m_flow_factor: float = DEFAULT_BIG_M_FLOW_FACTOR,
    max_line_maint_units_per_country_week: int | dict[str, int] = MAX_MAINT_LINE_UNITS_PER_COUNTRY_WEEK,
    line_maint_max_border_maint_capacity_share: float = DEFAULT_LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE,
    line_max_loading_factor: float = DEFAULT_LINE_MAX_LOADING_FACTOR,
    capacity_reserve_slack_penalty_m: float = DEFAULT_CAPACITY_RESERVE_SLACK_PENALTY_M,
    country_self_supply_min_margin: float | None = DEFAULT_COUNTRY_SELF_SUPPLY_MIN_MARGIN,
    country_self_supply_hard: bool = DEFAULT_COUNTRY_SELF_SUPPLY_HARD,
    country_self_supply_slack_penalty_m: float = DEFAULT_COUNTRY_SELF_SUPPLY_SLACK_PENALTY_M,
    winter_protected_fuel_codes: set[str] | list[str] | tuple[str, ...] | str | None = DEFAULT_WINTER_PROTECTED_FUEL_CODES,
    winter_protect_chp: bool = DEFAULT_WINTER_PROTECT_CHP,
    country_export_shortage_guard: bool = DEFAULT_COUNTRY_EXPORT_SHORTAGE_GUARD,
    allow_ens: bool = True,
    build_europe_gross_reserve: bool = True,
    require_positive_europe_gross_reserve: bool = True,
    voll_eur_mwh: float = DEFAULT_VOLL_EUR_MWH,
    dsr_activation_cost_eur_mwh: float = DEFAULT_DSR_ACTIVATION_COST_EUR_MWH,
) -> dict[str, Any]:
    """Normalize raw model inputs into the shared formulation context.

    The context records units, zero-based weeks, country/bus membership, and
    network incidence. It contains data, not Gurobi variables. Preserve the
    country_balance_zone mapping when creating a worker context.
    """
    years = [int(y) for y in DATA["years"]]
    weeks = [int(w) for w in DATA["weeks"]]
    countries = [str(c) for c in DATA["countries"]]
    country_aggregation_target_by_source = {
        _line_maint_country_key(source): _line_maint_country_key(target)
        for source, target in DATA.get("country_aggregation_target_by_source", {}).items()
    }
    country_aggregation_sources_by_target = {
        _line_maint_country_key(target): [
            _line_maint_country_key(source)
            for source in sources
            if _line_maint_country_key(source)
        ]
        for target, sources in DATA.get("country_aggregation_sources_by_target", {}).items()
    }
    num_weeks = len(weeks)
    benders_beta_tolerance = float(benders_beta_tolerance)
    if benders_beta_tolerance < 0.0:
        raise ValueError("benders_beta_tolerance must be non-negative.")
    if theta_bound_rad is not None:
        theta_bound_rad = float(theta_bound_rad)
        if theta_bound_rad <= 0.0:
            theta_bound_rad = None
    big_m_flow_factor = float(big_m_flow_factor)
    if big_m_flow_factor <= 0.0:
        raise ValueError("big_m_flow_factor must be positive.")
    line_maint_max_border_maint_capacity_share = _normalize_border_maint_capacity_share(
        line_maint_max_border_maint_capacity_share
    )
    line_max_loading_factor = _normalize_line_max_loading_factor(line_max_loading_factor)
    long_revision_enabled = bool(long_revision_enabled)
    long_revision_target_share = _normalize_optional_share(
        long_revision_target_share,
        name="long_revision_target_share",
    )
    if not long_revision_enabled:
        long_revision_target_share = None
    capacity_reserve_slack_penalty_m = float(capacity_reserve_slack_penalty_m)
    if capacity_reserve_slack_penalty_m < 0.0:
        raise ValueError("capacity_reserve_slack_penalty_m must be non-negative.")
    country_self_supply_min_margin = _normalize_optional_nonnegative_float(
        country_self_supply_min_margin,
        name="country_self_supply_min_margin",
    )
    country_self_supply_hard = bool(country_self_supply_hard)
    country_self_supply_slack_penalty_m = float(country_self_supply_slack_penalty_m)
    if country_self_supply_slack_penalty_m < 0.0:
        raise ValueError("country_self_supply_slack_penalty_m must be non-negative.")
    winter_protected_fuel_codes = _normalize_winter_protected_fuel_codes(winter_protected_fuel_codes)
    winter_protect_chp = bool(winter_protect_chp)
    country_export_shortage_guard = bool(country_export_shortage_guard)
    allow_ens = bool(allow_ens)
    build_europe_gross_reserve = bool(build_europe_gross_reserve)
    require_positive_europe_gross_reserve = bool(require_positive_europe_gross_reserve)
    (
        max_line_maint_units_per_country_week_default,
        max_line_maint_units_per_country_week_by_country,
        max_line_maint_units_per_country_week_by_source_country,
    ) = _normalize_line_maint_country_limits(
        countries,
        max_line_maint_units_per_country_week,
        source_to_target=country_aggregation_target_by_source,
        target_to_sources=country_aggregation_sources_by_target,
    )
    power_unit = str(DATA.get("power_unit", "MW")).upper()
    power_scaling_applied = bool(DATA.get("power_scaling_applied", False))
    power_scale_from_mw = float(DATA.get("power_scale_from_mw", 1.0))
    power_scale_to_mw = float(DATA.get("power_scale_to_mw", 1.0))
    if power_scale_from_mw <= 0.0 or power_scale_to_mw <= 0.0:
        raise ValueError("Power scaling factors must be positive.")
    ac_network_parameterization = _validated_ac_network_parameterization(DATA)

    peak_load = DATA["peak_load_week"]
    weather_weight = _normalize_weather_weights(years, DATA["weather_year_weights"])
    # A scenario is one dispatch snapshot per week. Without load blocks each
    # weather year is one scenario that stands for one hour, which keeps the
    # snapshot convention of the ENS metric. With load blocks a scenario is a
    # (weather year, block) pair: its probability is that of the weather year
    # and its hours are the weekly hours of the block.
    scenario_hours = {int(y): float(DATA.get("scenario_hours", {}).get(y, 1.0)) for y in years}
    if any(hours < 0.0 for hours in scenario_hours.values()):
        raise ValueError("scenario_hours must be non-negative.")
    scenario_probability_raw = DATA.get("scenario_probability")
    scenario_probability = (
        {int(y): max(0.0, float(scenario_probability_raw.get(y, 0.0))) for y in years}
        if scenario_probability_raw
        else dict(weather_weight)
    )
    cost_recourse_weight = {
        int(y): float(scenario_probability[y]) * float(scenario_hours[y]) for y in years
    }
    voll_eur_mwh = float(voll_eur_mwh)
    dsr_activation_cost_eur_mwh = float(dsr_activation_cost_eur_mwh)
    if voll_eur_mwh <= 0.0 or dsr_activation_cost_eur_mwh < 0.0:
        raise ValueError("voll_eur_mwh must be positive and dsr_activation_cost_eur_mwh non-negative.")
    fr_req = {str(c): float(DATA["fr_req"].get(c, 0.0)) for c in countries}

    plants = [str(p) for p in DATA["plants"]]
    plant_country = {str(k): str(v) for k, v in DATA["plant_country"].items()}
    plant_tech = {str(k): str(v) for k, v in DATA["plant_tech"].items()}
    plant_fuel = {str(k): str(v) for k, v in DATA["plant_fuel"].items()}
    plant_raw_fuel_type = {str(k): str(v) for k, v in DATA.get("plant_raw_fuel_type", {}).items()}
    plant_raw_plant_type = {str(k): str(v) for k, v in DATA.get("plant_raw_plant_type", {}).items()}
    installed_cap = {str(k): float(v) for k, v in DATA["installed_capacity"].items()}
    plant_bus = {str(k): str(v) for k, v in DATA["plant_bus"].items()}
    plant_chp = {str(k): bool(v) for k, v in DATA.get("plant_chp", {}).items()}
    dur_rev_plant = {str(k): max(1, int(v)) for k, v in DATA["dur_rev_plant"].items()}
    dur_rev_plant_long = {
        str(k): _cap_non_nuclear_long_revision_duration(
            duration=v,
            fuel_code=plant_fuel.get(str(k), ""),
            tech=plant_tech.get(str(k), ""),
        )
        for k, v in DATA.get("dur_rev_plant_long", DATA["dur_rev_plant"]).items()
    }

    groups = [str(g) for g in DATA.get("groups", [])]
    group_country = {str(k): str(v) for k, v in DATA.get("group_country", {}).items()}
    group_bus = {str(k): str(v) for k, v in DATA.get("group_bus", {}).items()}
    group_fuel = {str(k): str(v) for k, v in DATA.get("group_fuel", {}).items()}
    group_tech = {str(k): str(v) for k, v in DATA.get("group_tech", {}).items()}
    group_chp = {str(k): bool(v) for k, v in DATA.get("group_chp", {}).items()}
    group_raw_fuel_type = {str(k): str(v) for k, v in DATA.get("group_raw_fuel_type", {}).items()}
    group_raw_plant_type = {str(k): str(v) for k, v in DATA.get("group_raw_plant_type", {}).items()}
    n_units = {str(k): max(1, int(v)) for k, v in DATA.get("n_units", {}).items()}
    cap_unit_mw = {str(k): float(v) for k, v in DATA.get("cap_unit_mw", {}).items()}
    group_marginal_cost_eur_mwh = {
        str(k): float(v)
        for k, v in DATA.get("group_marginal_cost_eur_mwh", {}).items()
        if v is not None and np.isfinite(float(v))
    }
    other_nonres_marginal_cost_cn_bus = {
        (str(k[0]), str(k[1])): float(v)
        for k, v in DATA.get("other_nonres_marginal_cost_country_bus", {}).items()
        if v is not None and np.isfinite(float(v))
    }
    cap_total_mw = {str(k): float(v) for k, v in DATA.get("cap_total_mw", {}).items()}
    dur_rev_group = {str(k): max(1, int(v)) for k, v in DATA.get("dur_rev_group", {}).items()}
    dur_rev_group_long = {
        str(k): _cap_non_nuclear_long_revision_duration(
            duration=v,
            fuel_code=group_fuel.get(str(k), ""),
            tech=group_tech.get(str(k), ""),
        )
        for k, v in DATA.get("dur_rev_group_long", DATA.get("dur_rev_group", {})).items()
    }
    raw_group_members = DATA.get("group_members", {})
    group_members = {str(k): [str(member) for member in values] for k, values in raw_group_members.items()}
    plant_group = {str(k): str(v) for k, v in DATA.get("plant_group", {}).items()}

    if not groups:
        groups = list(plants)
        group_country = {p: plant_country[p] for p in plants}
        group_bus = {p: plant_bus[p] for p in plants}
        group_fuel = {p: plant_fuel[p] for p in plants}
        group_tech = {p: plant_tech[p] for p in plants}
        group_chp = {p: bool(plant_chp.get(p, False)) for p in plants}
        group_raw_fuel_type = {p: str(plant_raw_fuel_type.get(p, "")) for p in plants}
        group_raw_plant_type = {p: str(plant_raw_plant_type.get(p, "")) for p in plants}
        n_units = {p: 1 for p in plants}
        cap_unit_mw = {p: float(installed_cap[p]) for p in plants}
        cap_total_mw = {p: float(installed_cap[p]) for p in plants}
        dur_rev_group = {p: int(dur_rev_plant[p]) for p in plants}
        dur_rev_group_long = {p: int(dur_rev_plant_long[p]) for p in plants}
        group_members = {p: [p] for p in plants}
        plant_group = {p: p for p in plants}
        if not group_marginal_cost_eur_mwh:
            group_marginal_cost_eur_mwh = {
                str(k): float(v)
                for k, v in DATA.get("plant_marginal_cost_eur_mwh", {}).items()
                if str(k) in plant_group and v is not None and np.isfinite(float(v))
            }

    max_rev_plants = {str(c): int(v) for c, v in DATA["max_rev_plants"].items()}
    buses = [str(n) for n in DATA["buses"]]
    bus_country = {str(k): str(v) for k, v in DATA["bus_country"].items()}
    ac_corr = [str(l) for l in DATA["ac_corridors"]]
    ac_ends = {str(k): (str(v[0]), str(v[1])) for k, v in DATA["ac_endpoints"].items()}
    ac_b = {str(k): float(v) for k, v in DATA["ac_b"].items()}
    ac_fmax_nominal = {str(k): float(v) for k, v in DATA["ac_fmax"].items()}
    ac_fmax = {str(k): float(v) * line_max_loading_factor for k, v in ac_fmax_nominal.items()}
    ac_npar = {str(k): max(1, int(v)) for k, v in DATA["ac_nparallel"].items()}
    ac_parent_corridor = {
        str(l): str(DATA.get("ac_parent_corridor", {}).get(str(l), str(l)))
        for l in ac_corr
    }
    dc_links = [str(k) for k in DATA["dc_links"]]
    dc_ends = {str(k): (str(v[0]), str(v[1])) for k, v in DATA["dc_endpoints"].items()}
    dc_pmax_nominal = {str(k): float(v) for k, v in DATA["dc_pmax"].items()}
    dc_pmax = {str(k): float(v) * line_max_loading_factor for k, v in dc_pmax_nominal.items()}
    dc_poles = {str(k): max(1, int(v)) for k, v in DATA.get("dc_poles", {}).items()}
    for dc in dc_links:
        dc_poles.setdefault(dc, 1)
    dc_branch_type = {
        str(k): str(v).strip().lower()
        for k, v in DATA.get("dc_branch_type", {}).items()
    }
    for dc in dc_links:
        dc_branch_type.setdefault(dc, "link")
    converter_associated_dc_links = {
        str(converter): [str(link) for link in links]
        for converter, links in DATA.get("converter_associated_dc_links", {}).items()
    }
    if "freq_rev_corridor" in DATA:
        freq_corr = {str(k): max(0, int(v)) for k, v in DATA["freq_rev_corridor"].items()}
        dur_corr = {str(k): max(1, int(v)) for k, v in DATA["dur_rev_corridor"].items()}
    else:
        freq_corr = {str(k): max(0, int(v)) for k, v in DATA["dur_rev_corridor"].items()}
        dur_corr = {str(k): 1 for k in freq_corr}
    if "freq_rev_dc" in DATA:
        freq_dc = {str(k): max(0, int(v)) for k, v in DATA["freq_rev_dc"].items()}
        dur_dc = {str(k): max(1, int(v)) for k, v in DATA["dur_rev_dc"].items()}
    else:
        freq_dc = {str(k): max(0, int(v)) for k, v in DATA["dur_rev_dc"].items()}
        dur_dc = {str(k): 1 for k in freq_dc}
    for l in ac_corr:
        freq_corr.setdefault(l, 0)
        dur_corr.setdefault(l, 1)
    for dc in dc_links:
        freq_dc.setdefault(dc, 0)
        dur_dc.setdefault(dc, 1)

    peak_load_bus = DATA["peak_load_bus"]
    bess_cap_bus = DATA["bess_cap_bus"]
    hydro_stor_bus = DATA["hydro_turb_stor_bus"]
    hydro_ror_bus = DATA["hydro_ror_bus"]
    res_avail_bus = DATA.get("res_avail_bus", {})
    other_res_cap_bus = DATA.get("other_res_cap_bus", {})
    other_nonres_cap_bus = DATA.get("other_nonres_cap_bus", {})
    dsr_cap_bus = DATA.get("dsr_cap_bus", {})
    peak_load_cn_bus = DATA.get("peak_load_country_bus")
    bess_cap_cn_bus = DATA.get("bess_cap_country_bus")
    hydro_stor_cn_bus = DATA.get("hydro_turb_stor_country_bus")
    hydro_ror_cn_bus = DATA.get("hydro_ror_country_bus")
    res_avail_cn_bus = DATA.get("res_avail_country_bus")
    other_res_cn_bus = DATA.get("other_res_cap_country_bus")
    other_nonres_cn_bus = DATA.get("other_nonres_cap_country_bus")
    dsr_cap_cn_bus = DATA.get("dsr_cap_country_bus")
    bus_country_membership = DATA.get("bus_country_membership")

    sync_areas = [str(area) for area in DATA.get("sync_areas", [])]
    bus_sync_area = {str(k): str(v) for k, v in DATA.get("bus_sync_area", {}).items()}
    sync_area_buses = {str(area): [str(bus) for bus in values] for area, values in DATA.get("sync_area_buses", {}).items()}
    sync_area_countries = {
        str(area): [str(country) for country in values]
        for area, values in DATA.get("sync_area_countries", {}).items()
    }
    inertia_proximity = {(str(i), str(k)): float(v) for (i, k), v in DATA.get("inertia_proximity", {}).items()}
    group_inertia_h = {str(k): float(v) for k, v in DATA.get("group_inertia_h", {}).items()}
    group_inertia_loading_factor = {
        str(k): float(v) for k, v in DATA.get("group_inertia_loading_factor", {}).items()
    }
    hydro_stor_inertia_h = float(DATA.get("hydro_stor_inertia_h", 4.0))
    hydro_ror_inertia_h = float(DATA.get("hydro_ror_inertia_h", 3.0))
    ntc_zones = [
        str(zone)
        for zone in DATA.get(
            "ntc_zones",
            sorted({str(bus_country.get(bus, "")) for bus in buses if str(bus_country.get(bus, ""))}),
        )
        if str(zone)
    ]
    ntc_zone_set = set(ntc_zones)

    ntc_map = {
        (str(i), str(j)): float(v)
        for (i, j), v in DATA.get("ntc", {}).items()
        if str(i) in ntc_zone_set and str(j) in ntc_zone_set and str(i) != str(j)
    }
    if ntc and not ntc_map:
        raise ValueError("NTC mode requested, but DATA does not contain NTC capacities for the active NTC zones.")

    if isinstance(winter_weeks, dict):
        winter_weeks_by_country = {str(country): {int(week) for week in values} for country, values in winter_weeks.items()}
    else:
        common_winter_weeks = {int(week) for week in list(winter_weeks or [])}
        winter_weeks_by_country = {str(country): set(common_winter_weeks) for country in countries}

    mip_gap = 0.005
    time_limit_s = 8 * 3600
    cuts = -1
    mip_focus = -1
    heuristics = -1
    method = -1
    node_method = None
    crossover = None
    no_rel_heur_work = None
    presolve = -1
    integrality_focus = -1
    numeric_focus = 0
    threads = None
    if gurobi_parameters:
        mip_gap = float(gurobi_parameters.get("MIP_GAP", mip_gap))
        time_limit_s = float(gurobi_parameters.get("TIME_LIMIT_S", time_limit_s))
        cuts = int(gurobi_parameters.get("CUTS", cuts))
        mip_focus = int(gurobi_parameters.get("MIP_FOCUS", mip_focus))
        heuristics = float(gurobi_parameters.get("HEURISTICS", heuristics))
        method = int(gurobi_parameters.get("METHOD", method))
        if gurobi_parameters.get("NODE_METHOD") is not None:
            node_method = int(gurobi_parameters["NODE_METHOD"])
        if gurobi_parameters.get("CROSSOVER") is not None:
            crossover = int(gurobi_parameters["CROSSOVER"])
        if gurobi_parameters.get("NO_REL_HEUR_WORK") is not None:
            no_rel_heur_work = float(gurobi_parameters["NO_REL_HEUR_WORK"])
        presolve = int(gurobi_parameters.get("PRESOLVE", presolve))
        integrality_focus = int(gurobi_parameters.get("INTEGRALITY_FOCUS", integrality_focus))
        numeric_focus = int(gurobi_parameters.get("NUMERIC_FOCUS", numeric_focus))
        if gurobi_parameters.get("THREADS") is not None:
            threads = int(gurobi_parameters["THREADS"])

    gas_fuel_codes = {"B04"}
    network_mode = _normalize_network_mode(network_mode)
    if bool(line_maint) and network_mode != "opf":
        raise ValueError("Line maintenance scheduling is only supported for network_mode='opf'.")
    if network_mode == "opf":
        if flow_formulation is None:
            flow_formulation = "theta" if line_maint else "ptdf"
        flow_formulation = str(flow_formulation).strip().lower()
        if flow_formulation not in {"theta", "ptdf", "cycle"}:
            raise ValueError(f"Unsupported flow_formulation for network_mode='opf': {flow_formulation}")
        if line_maint and flow_formulation not in {"theta", "cycle"}:
            raise ValueError("Line maintenance requires theta or cycle formulation.")
        if flow_formulation == "cycle" and theta_bound_rad is not None:
            raise ValueError("Cycle formulation requires theta_bound_rad=None (no angle bounds).")
        _validate_line_maintenance_ac_representation(
            line_maint=bool(line_maint),
            disaggregate_parallel_ac_lines=bool(DATA.get("disaggregate_parallel_ac_lines", False)),
            ac_npar=ac_npar,
        )
        # The compact MIP disconnects AC outages with indicators or conditional
        # cycle KVL. Keep the legacy flag aligned for auxiliary dispatch
        # paths and for truthful run metadata.
        exact_single_line_outage = bool(exact_single_line_outage or line_maint)
    else:
        flow_formulation = "transport"
        if ntc:
            # NTCs are already transfer limits, not thermal line ratings.
            line_max_loading_factor = 1.0
            for zone_from, zone_to in list(ntc_map):
                ntc_map.setdefault((zone_to, zone_from), 0.0)

    expanded_bus_data = _expand_country_bus_inputs(
        countries=countries,
        buses=buses,
        bus_country=bus_country,
        bus_country_membership=bus_country_membership,
        peak_load_bus=peak_load_bus,
        bess_cap_bus=bess_cap_bus,
        hydro_stor_bus=hydro_stor_bus,
        hydro_ror_bus=hydro_ror_bus,
        res_avail_bus=res_avail_bus,
        other_res_cap_bus=other_res_cap_bus,
        other_nonres_cap_bus=other_nonres_cap_bus,
        dsr_cap_bus=dsr_cap_bus,
        peak_load_cn_bus=peak_load_cn_bus,
        bess_cap_cn_bus=bess_cap_cn_bus,
        hydro_stor_cn_bus=hydro_stor_cn_bus,
        hydro_ror_cn_bus=hydro_ror_cn_bus,
        res_avail_cn_bus=res_avail_cn_bus,
        other_res_cn_bus=other_res_cn_bus,
        other_nonres_cn_bus=other_nonres_cn_bus,
        dsr_cap_cn_bus=dsr_cap_cn_bus,
    )
    bus_country_membership = expanded_bus_data["bus_country_membership"]
    peak_load_cn_bus = expanded_bus_data["peak_load_cn_bus"]
    bess_cap_cn_bus = expanded_bus_data["bess_cap_cn_bus"]
    hydro_stor_cn_bus = expanded_bus_data["hydro_stor_cn_bus"]
    hydro_ror_cn_bus = expanded_bus_data["hydro_ror_cn_bus"]
    res_avail_cn_bus = expanded_bus_data["res_avail_cn_bus"]
    other_res_cn_bus = expanded_bus_data["other_res_cn_bus"]
    other_nonres_cn_bus = expanded_bus_data["other_nonres_cn_bus"]
    dsr_cap_cn_bus = expanded_bus_data["dsr_cap_cn_bus"]

    country_balance_zone, balance_zone_sources = _national_zone_mapping(
        countries=countries,
        source_to_target=country_aggregation_target_by_source,
    )
    balance_zones = sorted(balance_zone_sources)
    national_ed_capacity_source = ""
    national_ed_capacity_rows: list[dict[str, Any]] = []
    if network_mode == "ed_national":
        topology = _build_national_transport_topology(
            zones=balance_zones,
            raw_bus_country=bus_country,
            raw_ac_corr=ac_corr,
            raw_ac_ends=ac_ends,
            raw_ac_fmax_nominal=ac_fmax_nominal,
            raw_ac_fmax=ac_fmax,
            raw_dc_links=dc_links,
            raw_dc_ends=dc_ends,
            raw_dc_pmax_nominal=dc_pmax_nominal,
            raw_dc_pmax=dc_pmax,
            ntc=bool(ntc),
            ntc_map=ntc_map,
        )

        peak_load_cn_bus = _collapse_country_bus_values(
            peak_load_cn_bus,
            country_to_zone=country_balance_zone,
        )
        bess_cap_cn_bus = _collapse_country_bus_values(
            bess_cap_cn_bus,
            country_to_zone=country_balance_zone,
        )
        hydro_stor_cn_bus = _collapse_country_bus_values(
            hydro_stor_cn_bus,
            country_to_zone=country_balance_zone,
        )
        hydro_ror_cn_bus = _collapse_country_bus_values(
            hydro_ror_cn_bus,
            country_to_zone=country_balance_zone,
        )
        res_avail_cn_bus = _collapse_country_bus_values(
            res_avail_cn_bus,
            country_to_zone=country_balance_zone,
        )
        other_res_cn_bus = _collapse_country_bus_values(
            other_res_cn_bus,
            country_to_zone=country_balance_zone,
        )
        other_nonres_marginal_cost_cn_bus = _collapse_country_bus_costs(
            other_nonres_marginal_cost_cn_bus,
            capacity_cn_bus=other_nonres_cn_bus,
            country_to_zone=country_balance_zone,
        )
        other_nonres_cn_bus = _collapse_country_bus_values(
            other_nonres_cn_bus,
            country_to_zone=country_balance_zone,
        )
        dsr_cap_cn_bus = _collapse_country_bus_values(
            dsr_cap_cn_bus,
            country_to_zone=country_balance_zone,
        )

        peak_load_bus = _sum_country_bus_values_by_bus(peak_load_cn_bus)
        bess_cap_bus = _sum_country_bus_values_by_bus(bess_cap_cn_bus)
        hydro_stor_bus = _sum_country_bus_values_by_bus(hydro_stor_cn_bus)
        hydro_ror_bus = _sum_country_bus_values_by_bus(hydro_ror_cn_bus)
        res_avail_bus = _sum_country_bus_values_by_bus(res_avail_cn_bus)
        other_res_cap_bus = _sum_country_bus_values_by_bus(other_res_cn_bus)
        other_nonres_cap_bus = _sum_country_bus_values_by_bus(other_nonres_cn_bus)
        dsr_cap_bus = _sum_country_bus_values_by_bus(dsr_cap_cn_bus)

        plant_bus = {
            plant: _national_zone_bus_id(
                country_balance_zone.get(plant_country[plant], plant_country[plant])
            )
            for plant in plants
        }
        national_groups = _aggregate_national_thermal_groups(
            groups=groups,
            group_country=group_country,
            group_fuel=group_fuel,
            group_tech=group_tech,
            group_chp=group_chp,
            group_raw_fuel_type=group_raw_fuel_type,
            group_raw_plant_type=group_raw_plant_type,
            n_units=n_units,
            cap_unit_mw=cap_unit_mw,
            cap_total_mw=cap_total_mw,
            dur_rev_group=dur_rev_group,
            dur_rev_group_long=dur_rev_group_long,
            group_members=group_members,
            group_inertia_h=group_inertia_h,
            group_inertia_loading_factor=group_inertia_loading_factor,
            country_to_zone=country_balance_zone,
            group_marginal_cost_eur_mwh=group_marginal_cost_eur_mwh,
        )
        group_marginal_cost_eur_mwh = national_groups["group_marginal_cost_eur_mwh"]
        groups = national_groups["groups"]
        group_country = national_groups["group_country"]
        group_bus = national_groups["group_bus"]
        group_fuel = national_groups["group_fuel"]
        group_tech = national_groups["group_tech"]
        group_chp = national_groups["group_chp"]
        group_raw_fuel_type = national_groups["group_raw_fuel_type"]
        group_raw_plant_type = national_groups["group_raw_plant_type"]
        n_units = national_groups["n_units"]
        cap_unit_mw = national_groups["cap_unit_mw"]
        cap_total_mw = national_groups["cap_total_mw"]
        dur_rev_group = national_groups["dur_rev_group"]
        dur_rev_group_long = national_groups["dur_rev_group_long"]
        group_members = national_groups["group_members"]
        plant_group = national_groups["plant_group"]
        group_inertia_h = national_groups["group_inertia_h"]
        group_inertia_loading_factor = national_groups["group_inertia_loading_factor"]
        bus_country_membership = _national_bus_membership(
            country_to_zone=country_balance_zone,
            peak_load_cn_bus=peak_load_cn_bus,
        )

        buses = topology["buses"]
        bus_country = topology["bus_country"]
        ac_corr = topology["ac_corr"]
        ac_ends = topology["ac_ends"]
        ac_b = topology["ac_b"]
        ac_fmax_nominal = topology["ac_fmax_nominal"]
        ac_fmax = topology["ac_fmax"]
        ac_npar = topology["ac_npar"]
        ac_parent_corridor = topology["ac_parent_corridor"]
        dc_links = topology["dc_links"]
        dc_ends = topology["dc_ends"]
        dc_pmax_nominal = topology["dc_pmax_nominal"]
        dc_pmax = topology["dc_pmax"]
        dc_poles = topology["dc_poles"]
        dc_branch_type = {str(k): "link" for k in dc_links}
        converter_associated_dc_links = {}
        freq_corr = topology["freq_corr"]
        dur_corr = topology["dur_corr"]
        freq_dc = topology["freq_dc"]
        dur_dc = topology["dur_dc"]
        ntc_zones = list(balance_zones)
        national_ed_capacity_source = str(topology["capacity_source"])
        national_ed_capacity_rows = list(topology["capacity_rows"])

        # Inertia/output areas must refer to the synthetic country-zone buses.
        sync_areas = []
        bus_sync_area = {}
        sync_area_buses = {}
        sync_area_countries = {}
        inertia_proximity = {}

    flow_incidence = _build_flow_incidence_indices(
        buses=buses,
        ac_corr=ac_corr,
        ac_ends=ac_ends,
        dc_links=dc_links,
        dc_ends=dc_ends,
    )
    ptdf_terms_by_line = (
        _build_ptdf_terms_by_line(
            buses=buses,
            ac_corr=ac_corr,
            ac_ends=ac_ends,
            ac_b=ac_b,
        )
        if flow_formulation == "ptdf"
        else {}
    )

    if not sync_areas or not bus_sync_area or not sync_area_buses or not inertia_proximity:
        sync_areas, bus_sync_area, sync_area_buses, sync_area_countries, inertia_proximity = _build_default_sync_area_data(
            buses=buses,
            ac_corridors=ac_corr,
            ac_endpoints=ac_ends,
            bus_country=bus_country,
        )
    if network_mode == "ed_national":
        sync_area_countries = {
            area: sorted(
                {
                    source
                    for bus in area_buses
                    for source in balance_zone_sources.get(str(bus_country.get(bus, "")), [])
                }
            )
            for area, area_buses in sync_area_buses.items()
        }

    bus_by_country, countries_on_bus = _build_country_bus_membership_lists(bus_country_membership=bus_country_membership)
    groups_by_country = {c: [g for g in groups if group_country[g] == c] for c in countries}
    groups_by_country_bus = {
        (c, n): [g for g in groups if group_country[g] == c and group_bus[g] == n]
        for c in countries
        for n in bus_by_country.get(c, [])
    }
    gas_groups_by_country_bus = {
        (c, n): [g for g in groups_by_country_bus[(c, n)] if str(group_fuel.get(g, "")).strip().upper() in gas_fuel_codes]
        for c in countries
        for n in bus_by_country.get(c, [])
    }
    other_therm_groups_by_country_bus = {
        (c, n): [g for g in groups_by_country_bus[(c, n)] if str(group_fuel.get(g, "")).strip().upper() not in gas_fuel_codes]
        for c in countries
        for n in bus_by_country.get(c, [])
    }
    fuels = sorted({str(group_fuel.get(g, "")).strip().upper() for g in groups})
    if long_revision_enabled:
        long_revision_target_cap_by_country_fuel, long_revision_target_rows = _build_long_revision_target_plan(
            countries=countries,
            fuels=fuels,
            groups_by_country=groups_by_country,
            group_fuel=group_fuel,
            cap_unit_mw=cap_unit_mw,
            n_units=n_units,
            target_share=long_revision_target_share,
        )
    else:
        long_revision_target_cap_by_country_fuel, long_revision_target_rows = {}, []
    load_exp, capacity_reserve_support_exp, dres_exp, omega = _build_dres_and_omega(
        years=years,
        weeks=weeks,
        countries=countries,
        peak_load=peak_load,
        hydro_stor_cn_bus=hydro_stor_cn_bus,
        hydro_ror_cn_bus=hydro_ror_cn_bus,
        other_nonres_cn_bus=other_nonres_cn_bus,
        res_avail_cn_bus=res_avail_cn_bus,
        bus_by_country=bus_by_country,
        weather_weight=weather_weight,
    )
    if build_europe_gross_reserve:
        europe_gross_reserve = _build_europe_gross_reserve(
            weeks=weeks,
            countries=countries,
            groups=groups,
            n_units=n_units,
            cap_unit_mw=cap_unit_mw,
            load_exp=load_exp,
            capacity_reserve_support_exp=capacity_reserve_support_exp,
            fr_req=fr_req,
            require_positive=require_positive_europe_gross_reserve,
        )
    else:
        europe_gross_reserve = {}
    border_ac, border_dc = _build_border_maps(
        ac_corr=ac_corr,
        ac_ends=ac_ends,
        dc_links=dc_links,
        dc_ends=dc_ends,
        bus_country=bus_country,
    )
    index_sets = _build_index_sets(
        years=years,
        countries=countries,
        weeks=weeks,
        groups=groups,
        buses=buses,
        bus_by_country=bus_by_country,
        ac_corr=ac_corr,
        dc_links=dc_links,
    )
    index_ycw = index_sets["index_ycw"]
    index_yzw = gp.tuplelist(
        (y, zone, w) for y in years for zone in balance_zones for w in weeks
    )
    index_gr_w = index_sets["index_gr_w"]
    index_ygw = index_sets["index_ygw"]
    index_nw = index_sets["index_nw"]
    index_cnw = index_sets["index_cnw"]
    index_acw = index_sets["index_acw"]
    index_dcw = index_sets["index_dcw"]

    gurobi_settings = {
        "mip_gap": float(mip_gap),
        "time_limit_s": float(time_limit_s),
        "cuts": int(cuts),
        "mip_focus": int(mip_focus),
        "heuristics": float(heuristics),
        "method": int(method),
        "node_method": None if node_method is None else int(node_method),
        "crossover": None if crossover is None else int(crossover),
        "presolve": int(presolve),
        "integrality_focus": int(integrality_focus),
        "numeric_focus": int(numeric_focus),
        "threads": None if threads is None else int(threads),
        "no_rel_heur_work": None if no_rel_heur_work is None else float(no_rel_heur_work),
    }
    return {
        "years": years,
        "weeks": weeks,
        "countries": countries,
        "num_weeks": num_weeks,
        "power_unit": power_unit,
        "power_scaling_applied": power_scaling_applied,
        "power_scale_from_mw": power_scale_from_mw,
        "power_scale_to_mw": power_scale_to_mw,
        "ac_network_parameterization": ac_network_parameterization,
        "benders_beta_tolerance": benders_beta_tolerance,
        "exact_single_line_outage": bool(exact_single_line_outage),
        "line_maint_max_border_maint_capacity_share": float(line_maint_max_border_maint_capacity_share),
        "line_max_loading_factor": float(line_max_loading_factor),
        "theta_bound_rad": theta_bound_rad,
        "big_m_flow_factor": float(big_m_flow_factor),
        "capacity_reserve_slack_penalty_m": float(capacity_reserve_slack_penalty_m),
        "country_self_supply_min_margin": country_self_supply_min_margin,
        "country_self_supply_hard": bool(country_self_supply_hard),
        "country_self_supply_slack_penalty_m": float(country_self_supply_slack_penalty_m),
        "winter_protected_fuel_codes": set(winter_protected_fuel_codes),
        "winter_protect_chp": bool(winter_protect_chp),
        "country_export_shortage_guard": bool(country_export_shortage_guard),
        "allow_ens": bool(allow_ens),
        "long_revision_enabled": bool(long_revision_enabled),
        "long_revision_target_share": long_revision_target_share,
        "long_revision_target_cap_by_country_fuel": dict(long_revision_target_cap_by_country_fuel),
        "long_revision_target_rows": list(long_revision_target_rows),
        "peak_load": peak_load,
        "weather_weight": weather_weight,
        "scenario_hours": scenario_hours,
        "scenario_probability": scenario_probability,
        "cost_recourse_weight": cost_recourse_weight,
        "recourse_objective": "ens",
        "recourse_weight": dict(weather_weight),
        "voll_eur_mwh": voll_eur_mwh,
        "dsr_activation_cost_eur_mwh": dsr_activation_cost_eur_mwh,
        "missing_marginal_cost_eur_mwh": float(DEFAULT_MISSING_MARGINAL_COST_EUR_MWH),
        "group_marginal_cost_eur_mwh": group_marginal_cost_eur_mwh,
        "other_nonres_marginal_cost_cn_bus": other_nonres_marginal_cost_cn_bus,
        "fr_req": fr_req,
        "plants": plants,
        "plant_country": plant_country,
        "plant_tech": plant_tech,
        "plant_fuel": plant_fuel,
        "installed_cap": installed_cap,
        "plant_bus": plant_bus,
        "plant_chp": plant_chp,
        "dur_rev_plant": dur_rev_plant,
        "dur_rev_plant_long": dur_rev_plant_long,
        "groups": groups,
        "group_country": group_country,
        "group_bus": group_bus,
        "group_fuel": group_fuel,
        "group_tech": group_tech,
        "group_chp": group_chp,
        "group_raw_fuel_type": group_raw_fuel_type,
        "group_raw_plant_type": group_raw_plant_type,
        "n_units": n_units,
        "cap_unit_mw": cap_unit_mw,
        "cap_total_mw": cap_total_mw,
        "dur_rev_group": dur_rev_group,
        "dur_rev_group_long": dur_rev_group_long,
        "group_members": group_members,
        "plant_group": plant_group,
        "max_rev_plants": max_rev_plants,
        "buses": buses,
        "bus_country": bus_country,
        "country_aggregation_target_by_source": country_aggregation_target_by_source,
        "country_aggregation_sources_by_target": country_aggregation_sources_by_target,
        "country_balance_zone": country_balance_zone,
        "balance_zones": balance_zones,
        "balance_zone_sources": balance_zone_sources,
        "national_ed_capacity_source": national_ed_capacity_source,
        "national_ed_capacity_rows": national_ed_capacity_rows,
        "ac_corr": ac_corr,
        "ac_ends": ac_ends,
        "ac_b": ac_b,
        "ac_fmax_nominal": ac_fmax_nominal,
        "ac_fmax": ac_fmax,
        "ac_npar": ac_npar,
        "ac_parent_corridor": ac_parent_corridor,
        "ac_source_id": {str(k): str(v) for k, v in DATA.get("ac_source_id", {}).items()},
        **flow_incidence,
        "ptdf_terms_by_line": ptdf_terms_by_line,
        "disaggregate_parallel_ac_lines": bool(DATA.get("disaggregate_parallel_ac_lines", False)),
        "dc_links": dc_links,
        "dc_ends": dc_ends,
        "dc_pmax_nominal": dc_pmax_nominal,
        "dc_pmax": dc_pmax,
        "dc_poles": dc_poles,
        "dc_branch_type": dc_branch_type,
        "converter_associated_dc_links": converter_associated_dc_links,
        "freq_corr": freq_corr,
        "dur_corr": dur_corr,
        "freq_dc": freq_dc,
        "dur_dc": dur_dc,
        "peak_load_bus": peak_load_bus,
        "bess_cap_bus": bess_cap_bus,
        "hydro_stor_bus": hydro_stor_bus,
        "hydro_ror_bus": hydro_ror_bus,
        "res_avail_bus": res_avail_bus,
        "other_res_cap_bus": other_res_cap_bus,
        "other_nonres_cap_bus": other_nonres_cap_bus,
        "dsr_cap_bus": dsr_cap_bus,
        "peak_load_cn_bus": peak_load_cn_bus,
        "bess_cap_cn_bus": bess_cap_cn_bus,
        "hydro_stor_cn_bus": hydro_stor_cn_bus,
        "hydro_ror_cn_bus": hydro_ror_cn_bus,
        "res_avail_cn_bus": res_avail_cn_bus,
        "other_res_cn_bus": other_res_cn_bus,
        "other_nonres_cn_bus": other_nonres_cn_bus,
        "dsr_cap_cn_bus": dsr_cap_cn_bus,
        "load_exp": load_exp,
        "capacity_reserve_support_exp": capacity_reserve_support_exp,
        "europe_gross_reserve": europe_gross_reserve,
        "europe_reliability_metrics_enabled": bool(build_europe_gross_reserve),
        "bus_country_membership": bus_country_membership,
        "sync_areas": sync_areas,
        "bus_sync_area": bus_sync_area,
        "sync_area_buses": sync_area_buses,
        "sync_area_countries": sync_area_countries,
        "inertia_proximity": inertia_proximity,
        "group_inertia_h": group_inertia_h,
        "group_inertia_loading_factor": group_inertia_loading_factor,
        "hydro_stor_inertia_h": hydro_stor_inertia_h,
        "hydro_ror_inertia_h": hydro_ror_inertia_h,
        "ntc_map": ntc_map,
        "winter_weeks_by_country": winter_weeks_by_country,
        "mip_gap": mip_gap,
        "time_limit_s": time_limit_s,
        "cuts": cuts,
        "mip_focus": mip_focus,
        "heuristics": heuristics,
        "method": method,
        "presolve": presolve,
        "integrality_focus": integrality_focus,
        "numeric_focus": numeric_focus,
        "gurobi_settings": gurobi_settings,
        "gas_fuel_codes": gas_fuel_codes,
        "network_mode": network_mode,
        "flow_formulation": flow_formulation,
        "line_maint": line_maint,
        "ntc": ntc,
        "bus_by_country": bus_by_country,
        "countries_on_bus": countries_on_bus,
        "groups_by_country": groups_by_country,
        "groups_by_country_bus": groups_by_country_bus,
        "gas_groups_by_country_bus": gas_groups_by_country_bus,
        "other_therm_groups_by_country_bus": other_therm_groups_by_country_bus,
        "fuels": fuels,
        "dres_exp": dres_exp,
        "omega": omega,
        "border_ac": border_ac,
        "border_dc": border_dc,
        "index_ycw": index_ycw,
        "index_yzw": index_yzw,
        "index_gr_w": index_gr_w,
        "index_ygw": index_ygw,
        "index_nw": index_nw,
        "index_cnw": index_cnw,
        "index_acw": index_acw,
        "index_dcw": index_dcw,
        "bess_avail": bess_avail,
        "max_line_maint_units_per_country_week": max_line_maint_units_per_country_week_default,
        "max_line_maint_units_per_country_week_by_country": max_line_maint_units_per_country_week_by_country,
        "max_line_maint_units_per_country_week_by_source_country": (
            max_line_maint_units_per_country_week_by_source_country
        ),
        "long_revision_min_share": long_revision_min_share,
        "long_revision_max_share": long_revision_max_share,
    }


def _build_benders_master_model_from_ctx(
    *,
    ctx: dict[str, Any],
    ref_year: int,
    soft_max_revision_slack: bool = False,
    include_f2: bool = True,
) -> dict[str, Any]:
    """Build the Benders master problem.

    The master keeps maintenance starts, generator availability, weekly country
    reserve values, self-supply slack, and one recourse estimator per
    weather-year/week. If the publication fixed-TMS workflow is used, AC/DC
    variables are present but fixed before the first master solve.
    """
    if bool(ctx.get("line_maint", False)) and not bool(ctx.get("fixed_line_topology", False)):
        raise ValueError(
            "Benders decomposition does not support topology-changing line maintenance; "
            "fix the line schedule or use the compact MIP solver instead."
        )

    weeks = ctx["weeks"]
    years = ctx["years"]
    countries = ctx["countries"]
    bus_country = ctx["bus_country"]
    num_weeks = ctx["num_weeks"]
    groups = ctx["groups"]
    group_country = ctx["group_country"]
    group_fuel = ctx["group_fuel"]
    group_chp = ctx["group_chp"]
    n_units = ctx["n_units"]
    cap_unit_mw = ctx["cap_unit_mw"]
    group_inertia_h = ctx.get("group_inertia_h", {})
    group_inertia_loading_factor = ctx.get("group_inertia_loading_factor", {})
    dur_rev_group = ctx["dur_rev_group"]
    dur_rev_group_long = ctx["dur_rev_group_long"]
    groups_by_country = ctx["groups_by_country"]
    fuels = ctx["fuels"]
    max_rev_plants = ctx["max_rev_plants"]
    long_revision_min_share = ctx["long_revision_min_share"]
    long_revision_max_share = ctx["long_revision_max_share"]
    long_revision_enabled = bool(ctx.get("long_revision_enabled", DEFAULT_LONG_REVISION_ENABLED))
    winter_weeks_by_country = ctx["winter_weeks_by_country"]
    ac_corr = ctx["ac_corr"]
    dc_links = ctx["dc_links"]
    ac_ends = ctx["ac_ends"]
    dc_ends = ctx["dc_ends"]
    ac_fmax = ctx["ac_fmax"]
    ac_npar = ctx["ac_npar"]
    dc_pmax = ctx["dc_pmax"]
    dc_poles = ctx["dc_poles"]
    dc_branch_type = ctx.get("dc_branch_type", {})
    converter_associated_dc_links = ctx.get("converter_associated_dc_links", {})
    freq_corr = ctx["freq_corr"]
    dur_corr = ctx["dur_corr"]
    freq_dc = ctx["freq_dc"]
    dur_dc = ctx["dur_dc"]
    line_maint = ctx["line_maint"]
    load_exp = ctx["load_exp"]
    capacity_reserve_support_exp = ctx["capacity_reserve_support_exp"]
    fr_req = ctx["fr_req"]
    country_self_supply_min_margin = ctx.get("country_self_supply_min_margin")
    country_self_supply_hard = bool(ctx.get("country_self_supply_hard", DEFAULT_COUNTRY_SELF_SUPPLY_HARD))
    winter_protected_fuel_codes = set(ctx.get("winter_protected_fuel_codes", DEFAULT_WINTER_PROTECTED_FUEL_CODES))
    winter_protect_chp = bool(ctx.get("winter_protect_chp", DEFAULT_WINTER_PROTECT_CHP))
    allow_ens = bool(ctx.get("allow_ens", True))
    country_export_shortage_guard = bool(ctx.get("country_export_shortage_guard", DEFAULT_COUNTRY_EXPORT_SHORTAGE_GUARD))

    build_start = time.perf_counter()
    _opf_log(
        f"Building Benders master model for ref_year={ref_year}: "
        f"years={len(years)}, weeks={len(weeks)}, countries={len(countries)}, "
        f"groups={len(groups)}, ac_corridors={len(ac_corr)}, dc_links={len(dc_links)}"
    )
    m = gp.Model(f"benders_master_opf_{ref_year}")

    index_gr_w = ctx["index_gr_w"]
    group_start = time.perf_counter()
    _opf_log("Adding Benders master variables")
    a_group = m.addVars(index_gr_w, vtype=GRB.INTEGER, lb=0, name="group_avail_units")
    y_group_std = m.addVars(index_gr_w, vtype=GRB.INTEGER, lb=0, name="group_start_std")
    y_group_long = m.addVars(index_gr_w, vtype=GRB.INTEGER, lb=0, name="group_start_long") if long_revision_enabled else None
    n_long = m.addVars(groups, vtype=GRB.INTEGER, lb=0, name="group_n_long") if long_revision_enabled else None
    slack_rev_plant = (
        m.addVars(countries, weeks, lb=0.0, name="slack_rev_plant")
        if bool(soft_max_revision_slack)
        else None
    )
    country_export_allowed = (
        m.addVars(ctx["index_yzw"], vtype=GRB.BINARY, name="country_export_allowed")
        if country_export_shortage_guard
        else None
    )
    slack_country_self_supply = (
        m.addVars(countries, weeks, lb=0.0, name="slack_country_self_supply")
        if country_self_supply_min_margin is not None and not country_self_supply_hard
        else None
    )
    sys_res = m.addVars(countries, weeks, lb=-GRB.INFINITY, name="sys_reserve")
    z_line_capacity_margin = m.addVar(lb=0.0, ub=1.0, name="z_line_capacity_margin")
    z_inertia_availability = m.addVar(lb=0.0, ub=1.0, name="z_inertia_availability")
    eta_ub = GRB.INFINITY if (allow_ens and bool(include_f2)) else 0.0
    eta = m.addVars(years, weeks, lb=0.0, ub=eta_ub, name="eta")
    m_corr = m.addVars(ac_corr, weeks, vtype=GRB.INTEGER, lb=0, name="corr_maint_active")
    s_corr = m.addVars(ac_corr, weeks, vtype=GRB.INTEGER, lb=0, name="corr_maint_start")
    m_dc = m.addVars(dc_links, weeks, vtype=GRB.INTEGER, lb=0, name="dc_maint_active")
    s_dc = m.addVars(dc_links, weeks, vtype=GRB.INTEGER, lb=0, name="dc_maint_start")
    _finish_phase("Benders master variables added", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding Benders master constraint group: maintenance scheduling and availability")
    for g in groups:
        group_size = int(n_units[g])
        start_expr = gp.quicksum(y_group_std[g, w] for w in weeks)
        if long_revision_enabled and y_group_long is not None:
            start_expr += gp.quicksum(y_group_long[g, w] for w in weeks)
        m.addConstr(
            start_expr == group_size,
            name=f"c_rev_one_start_{g}",
        )
        if long_revision_enabled and y_group_long is not None and n_long is not None:
            m.addConstr(n_long[g] == gp.quicksum(y_group_long[g, w] for w in weeks), name=f"c_nlong_def_{g}")
        dur = int(dur_rev_group[g])
        dur_long = int(dur_rev_group_long[g])
        if long_revision_enabled and n_long is not None:
            n_long[g].ub = group_size
        for w in weeks:
            y_group_std[g, w].ub = group_size
            if long_revision_enabled and y_group_long is not None:
                y_group_long[g, w].ub = group_size
            a_group[g, w].ub = group_size
        for w in range(num_weeks - dur + 1, num_weeks):
            y_group_std[g, w].ub = 0
        if long_revision_enabled and y_group_long is not None:
            for w in range(num_weeks - dur_long + 1, num_weeks):
                y_group_long[g, w].ub = 0
        if _is_winter_protected_group(
            group=g,
            group_chp=group_chp,
            group_fuel=group_fuel,
            winter_protect_chp=winter_protect_chp,
            winter_protected_fuel_codes=winter_protected_fuel_codes,
        ):
            winter_set = winter_weeks_by_country.get(group_country[g], set())
            for w in weeks:
                if not _chp_revision_start_allowed(start_week=w, duration_weeks=dur, winter_weeks=winter_set):
                    y_group_std[g, w].ub = 0
                if (
                    long_revision_enabled
                    and y_group_long is not None
                    and not _chp_revision_start_allowed(start_week=w, duration_weeks=dur_long, winter_weeks=winter_set)
                ):
                    y_group_long[g, w].ub = 0
        for w in weeks:
            expr = (
                group_size
                - gp.quicksum(y_group_std[g, w - d] for d in range(dur) if (w - d) >= 0)
            )
            if long_revision_enabled and y_group_long is not None:
                expr -= gp.quicksum(y_group_long[g, w - d] for d in range(dur_long) if (w - d) >= 0)
            m.addConstr(a_group[g, w] == expr, name=f"c_group_avail_{g}_{w}")
    _finish_phase("Benders master constraint group maintenance scheduling and availability", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding Benders master constraint group: long maintenance share")
    if long_revision_enabled and n_long is not None:
        long_revision_target_cap_by_country_fuel = ctx.get("long_revision_target_cap_by_country_fuel", {})
        for c in countries:
            for fuel in fuels:
                gs = [g for g in groups_by_country[c] if str(group_fuel.get(g, "")).strip().upper() == fuel]
                if not gs:
                    continue
                total_cap = float(sum(cap_unit_mw[g] * int(n_units[g]) for g in gs))
                if total_cap <= 0.0:
                    continue
                total_units = int(sum(int(n_units[g]) for g in gs))
                enforce_min_long_share = total_units > 1
                max_cap_long = float(long_revision_max_share) * total_cap
                long_cap = gp.quicksum(cap_unit_mw[g] * n_long[g] for g in gs)
                target_cap_long = long_revision_target_cap_by_country_fuel.get((str(c), str(fuel).strip().upper()))
                if target_cap_long is not None:
                    m.addConstr(long_cap == float(target_cap_long), name=f"c_target_long_cap_{c}_{fuel}")
                elif enforce_min_long_share:
                    min_cap_long = float(long_revision_min_share) * total_cap
                    m.addConstr(long_cap >= min_cap_long, name=f"c_min_long_cap_{c}_{fuel}")
                if target_cap_long is None:
                    m.addConstr(long_cap <= max_cap_long, name=f"c_max_long_cap_{c}_{fuel}")
    _finish_phase("Benders master constraint group long maintenance share", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding Benders master constraint group: maximum parallel revisions")
    max_rev_plants_alt = 15
    for c in countries:
        max_rev = int(max_rev_plants.get(c, max_rev_plants_alt))
        for w in weeks:
            expr = gp.quicksum(int(n_units[g]) - a_group[g, w] for g in groups_by_country[c])
            if slack_rev_plant is not None:
                m.addConstr(expr - slack_rev_plant[c, w] <= max_rev, name=f"c_max_parallel_rev_{c}_{w}")
            else:
                m.addConstr(expr <= max_rev, name=f"c_max_parallel_rev_{c}_{w}")
    _finish_phase("Benders master constraint group maximum parallel revisions", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding Benders master constraint group: line maintenance schedule")
    if line_maint:
        for l in ac_corr:
            max_maint_units = (
                0 if int(freq_corr[l]) <= 0 else _max_maint_units_for_connection(ac_npar[l])
            )
            event_duration = int(dur_corr[l])
            for w in weeks:
                m_corr[l, w].ub = max_maint_units
                s_corr[l, w].ub = max_maint_units
                if w > num_weeks - event_duration:
                    s_corr[l, w].ub = 0
                m.addConstr(
                    m_corr[l, w]
                    == gp.quicksum(s_corr[l, tau] for tau in range(max(0, w - event_duration + 1), w + 1)),
                    name=f"c_corr_active_{l}_{w}",
                )
            m.addConstr(
                gp.quicksum(s_corr[l, w] for w in weeks) == int(freq_corr[l]) * int(ac_npar[l]),
                name=f"c_corr_total_{l}",
            )
        _add_dc_maintenance_schedule_constraints(
            m=m,
            dc_links=dc_links,
            weeks=weeks,
            num_weeks=num_weeks,
            dc_poles=dc_poles,
            freq_dc=freq_dc,
            dur_dc=dur_dc,
            dc_branch_type=dc_branch_type,
            converter_associated_dc_links=converter_associated_dc_links,
            m_dc=m_dc,
            s_dc=s_dc,
        )
        country_limit_constraints = _add_line_maintenance_country_limit_constraints(
            m=m,
            weeks=weeks,
            bus_country=bus_country,
            ac_corr=ac_corr,
            ac_ends=ac_ends,
            dc_links=[k for k in dc_links if dc_branch_type.get(k, "link") != "converter"],
            dc_ends=dc_ends,
            m_corr=m_corr,
            m_dc=m_dc,
            max_units_per_country_week=int(ctx["max_line_maint_units_per_country_week"]),
            max_units_per_country_week_by_country=ctx.get("max_line_maint_units_per_country_week_by_country"),
        )
        _opf_log(f"Benders master line maintenance country limits added: constraints={country_limit_constraints}")
        border_capacity_constraints = _add_line_maintenance_border_capacity_constraints(
            m=m,
            weeks=weeks,
            bus_country=bus_country,
            ac_corr=ac_corr,
            ac_ends=ac_ends,
            ac_fmax=ac_fmax,
            ac_npar=ac_npar,
            dc_links=[k for k in dc_links if dc_branch_type.get(k, "link") != "converter"],
            dc_ends=dc_ends,
            dc_pmax=dc_pmax,
            dc_poles=dc_poles,
            m_corr=m_corr,
            m_dc=m_dc,
            max_maint_capacity_share=float(ctx["line_maint_max_border_maint_capacity_share"]),
        )
        _opf_log(
            f"Benders master line maintenance border capacity limits added: constraints={border_capacity_constraints}"
        )
    else:
        for l in ac_corr:
            for w in weeks:
                m_corr[l, w].ub = 0
                s_corr[l, w].ub = 0
        for k in dc_links:
            for w in weeks:
                m_dc[k, w].ub = 0
                s_dc[k, w].ub = 0
    _finish_phase("Benders master constraint group line maintenance schedule", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding Benders master constraint group: aggregate line capacity reserve metric")
    installed_line_capacity = _installed_line_capacity_total(
        ac_corr=ac_corr,
        ac_fmax=ac_fmax,
        dc_links=dc_links,
        dc_pmax=dc_pmax,
    )
    if installed_line_capacity > 0.0:
        for w in weeks:
            available_line_capacity = _line_available_capacity_expr(
                week=w,
                ac_corr=ac_corr,
                ac_fmax=ac_fmax,
                ac_npar=ac_npar,
                m_corr=m_corr,
                dc_links=dc_links,
                dc_pmax=dc_pmax,
                dc_poles=dc_poles,
                m_dc=m_dc,
            )
            m.addConstr(
                float(installed_line_capacity) * z_line_capacity_margin <= available_line_capacity,
                name=f"c_min_line_capacity_margin_{w}",
            )
    else:
        z_line_capacity_margin.ub = 0.0
    _finish_phase("Benders master constraint group aggregate line capacity reserve metric", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding Benders master constraint group: aggregate inertia availability metric")
    installed_inertia_potential = _installed_thermal_inertia_potential(
        groups=groups,
        n_units=n_units,
        cap_unit_mw=cap_unit_mw,
        group_inertia_h=group_inertia_h,
        group_inertia_loading_factor=group_inertia_loading_factor,
    )
    if installed_inertia_potential > 0.0:
        for w in weeks:
            available_inertia_potential = _available_thermal_inertia_expr(
                week=w,
                groups=groups,
                cap_unit_mw=cap_unit_mw,
                group_inertia_h=group_inertia_h,
                group_inertia_loading_factor=group_inertia_loading_factor,
                a_group=a_group,
            )
            m.addConstr(
                float(installed_inertia_potential) * z_inertia_availability
                <= available_inertia_potential,
                name=f"c_min_inertia_availability_{w}",
            )
    else:
        z_inertia_availability.ub = 0.0
    _finish_phase("Benders master constraint group aggregate inertia availability metric", group_start)

    group_start = time.perf_counter()
    _opf_log("Adding Benders master constraint group: system reserve metric")
    for c in countries:
        for w in weeks:
            avail_therm_expr = gp.quicksum(cap_unit_mw[g] * a_group[g, w] for g in groups_by_country[c])
            m.addConstr(
                sys_res[c, w]
                == (
                    avail_therm_expr
                    + float(capacity_reserve_support_exp[(c, w)])
                    - float(load_exp[(c, w)])
                    - float(fr_req.get(c, 0.0))
                ),
                name=f"c_sys_res_{c}_{w}",
            )
            _add_country_self_supply_constraint(
                m=m,
                sys_res=sys_res,
                slack_country_self_supply=slack_country_self_supply,
                load_exp=load_exp,
                country_self_supply_min_margin=country_self_supply_min_margin,
                country=c,
                week=w,
            )
    _finish_phase("Benders master constraint group system reserve metric", group_start)

    # eta estimates the weekly recourse value of the active recourse function:
    # ENS, or dispatch cost plus VOLL-priced ENS for the cost objective.
    cost_recourse = str(ctx.get("recourse_objective", "ens")) == "system_cost"
    recourse_weight = _recourse_weights(ctx)
    weighted_recourse = gp.LinExpr(0.0)
    if bool(include_f2):
        weighted_recourse += gp.quicksum(
            float(recourse_weight[y]) * eta[y, w]
            for y in years
            for w in weeks
        )
    weighted_ens = gp.LinExpr(0.0) if cost_recourse else weighted_recourse
    self_supply_slack_rel = _country_self_supply_slack_rel_expression(
        slack_country_self_supply=slack_country_self_supply,
        load_exp=load_exp,
        omega=ctx["omega"],
        countries=countries,
        weeks=weeks,
    )
    self_supply_slack_power = _country_self_supply_slack_power_expression(
        slack_country_self_supply=slack_country_self_supply,
        countries=countries,
        weeks=weeks,
    )
    obj_expr = {
        "line_capacity_margin": z_line_capacity_margin,
        "inertia_availability": z_inertia_availability,
        "self_supply_slack": self_supply_slack_rel,
        "self_supply_slack_power": self_supply_slack_power,
    }
    if ctx.get("europe_gross_reserve"):
        total_load = _capacity_reserve_total_expected_load(load_exp=load_exp, countries=countries, weeks=weeks)
        europe_reliability_index = gp.quicksum(
            gp.quicksum(sys_res[c, w] for c in countries)
            / float(ctx["europe_gross_reserve"][w])
            for w in weeks
        ) / float(max(1, len(weeks)))
        obj_expr["europe_reliability_index"] = europe_reliability_index
        if bool(include_f2) and not cost_recourse:
            obj_expr["europe_reliability_ens"] = (
                europe_reliability_index
                - float(ctx["capacity_reserve_slack_penalty_m"]) * weighted_ens / float(total_load)
            )
    if bool(include_f2) and cost_recourse:
        # The master holds no dispatch variables, so ENS-based objectives are
        # not available next to the cost recourse.
        obj_expr["system_cost"] = weighted_recourse
    elif bool(include_f2):
        obj_expr["ens"] = weighted_ens
        obj_expr["ens_self_supply"] = (
            weighted_ens + float(ctx["country_self_supply_slack_penalty_m"]) * self_supply_slack_power
        )
    _finish_phase("Benders master model build", build_start)

    dispatch_vars = {
        "sys_res": sys_res,
        "z_line_capacity_margin": z_line_capacity_margin,
        "z_inertia_availability": z_inertia_availability,
        "eta": eta,
        "country_export_allowed": country_export_allowed,
    }
    if slack_country_self_supply is not None:
        dispatch_vars["slack_country_self_supply"] = slack_country_self_supply
    if slack_rev_plant is not None:
        dispatch_vars["slack_rev_plant"] = slack_rev_plant

    out = {
        "m": m,
        "obj_expr": obj_expr,
        "dispatch_vars": dispatch_vars,
        "maintenance_vars": {
            "a_group": a_group,
            "y_group_std": y_group_std,
            "y_group_long": y_group_long,
            "n_long": n_long,
            "m_corr": m_corr,
            "s_corr": s_corr,
            "m_dc": m_dc,
            "s_dc": s_dc,
        },
        "eta": eta,
        "country_export_allowed": country_export_allowed,
        "slack_country_self_supply": slack_country_self_supply,
        "sys_res": sys_res,
        "z_line_capacity_margin": z_line_capacity_margin,
        "z_inertia_availability": z_inertia_availability,
        "a_group": a_group,
        "m_corr": m_corr,
        "m_dc": m_dc,
    }
    if slack_rev_plant is not None:
        out["slack_rev_plant"] = slack_rev_plant
    return out
