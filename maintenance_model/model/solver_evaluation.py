"""Fixed-schedule dispatch and optional post-solve security evaluation.

Evaluation fixes maintenance decisions but still optimizes operational recourse.
N-1 screening/evaluation does not itself reschedule maintenance or certify
contingencies omitted by screening. See docs/methods.md."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

import gurobipy as gp
import numpy as np
import pandas as pd

from . import solver_worker_state as worker_state
from .solver_common import (
    AC_OUTAGE_TOL,
    DEFAULT_BENDERS_FEASIBILITY_TOLERANCE,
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
    _apply_gurobi_parameters,
    _build_output_suffix,
    _objective_output_columns,
    _opf_log,
    _optimize_configured_model,
    _optional_float_output,
    _result_sol_count,
    _status_str,
    _write_output_frame,
)
from .solver_dispatch import (
    _build_benders_subproblem_context,
    _extract_master_week_state,
    _init_benders_worker,
    _solve_weekly_dispatch_subproblem_lp,
)
from .solver_model import (
    _build_base_model_from_ctx,
)
from .solver_objectives import (
    _add_objective_bound,
    _build_objective_expressions,
    _capacity_reserve_total_expected_load,
    _configure_objective,
    _europe_reliability_from_fixed_state,
    _objective_value_from_dict,
    _system_cost_inputs_from_base_model,
)
from .solver_outputs import (
    _extract_solution_outputs,
)


def _apply_fixed_master_solution_to_base_model(
    *,
    mdl: dict[str, Any],
    fixed_state: dict[str, dict[Any, float]],
) -> None:
    """Fix the bounds of the first-stage variables to the supplied maintenance plan."""
    var_sources: dict[str, Any] = {
        "a_group": mdl["maintenance_vars"]["a_group"],
        "y_group_std": mdl["maintenance_vars"]["y_group_std"],
        "m_corr": mdl["maintenance_vars"]["m_corr"],
        "s_corr": mdl["maintenance_vars"]["s_corr"],
        "m_dc": mdl["maintenance_vars"]["m_dc"],
        "s_dc": mdl["maintenance_vars"]["s_dc"],
    }
    if mdl["maintenance_vars"].get("y_group_long") is not None:
        var_sources["y_group_long"] = mdl["maintenance_vars"]["y_group_long"]
    if mdl["maintenance_vars"].get("n_long") is not None:
        var_sources["n_long"] = mdl["maintenance_vars"]["n_long"]
    if mdl["dispatch_vars"].get("country_export_allowed") is not None:
        var_sources["country_export_allowed"] = mdl["dispatch_vars"]["country_export_allowed"]
    if "slack_rev_plant" in mdl["dispatch_vars"]:
        var_sources["slack_rev_plant"] = mdl["dispatch_vars"]["slack_rev_plant"]
    if "slack_country_self_supply" in mdl["dispatch_vars"]:
        var_sources["slack_country_self_supply"] = mdl["dispatch_vars"]["slack_country_self_supply"]
    for name, values in fixed_state.items():
        if name not in var_sources:
            continue
        container = var_sources[name]
        for key, value in values.items():
            var = container[key]
            var.lb = float(value)
            var.ub = float(value)


def _evaluate_fixed_master_solution(
    *,
    ctx: dict[str, Any],
    ref_year: int,
    fixed_state: dict[str, dict[Any, float]],
    output_dir: Path,
    ntc: bool,
    line_maint: bool,
    objective_mode: Literal["multiobj", "singleobj"],
    primary_obj: str,
    objective_order: tuple[str, ...] | list[str] | None,
    objective_caps: dict[str, float] | None,
    output_suffix: str | None,
    write_outputs: bool,
    compute_iis: bool,
    include_f2: bool,
    run_metrics_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Optimize operational recourse for an already selected maintenance plan.

    Maintenance is fixed; dispatch, network flows, and shortages remain
    decisions. This evaluation is not a schedule optimization and does not
    by itself demonstrate N-1 security.
    """
    mdl = _build_base_model_from_ctx(ctx=ctx, ref_year=ref_year, soft_max_revision_slack=False)
    _apply_fixed_master_solution_to_base_model(mdl=mdl, fixed_state=fixed_state)
    m = mdl["m"]
    ens = mdl.get("ens")
    sys_res = mdl["sys_res"]

    obj_expr = _build_objective_expressions(
        years=ctx["years"],
        weeks=ctx["weeks"],
        countries=ctx["countries"],
        weather_weight=ctx["weather_weight"],
        ens=ens,
        sys_res=sys_res,
        europe_gross_reserve=ctx["europe_gross_reserve"],
        load_exp=ctx["load_exp"],
        omega=ctx["omega"],
        capacity_reserve_slack_penalty_m=ctx["capacity_reserve_slack_penalty_m"],
        z_line_capacity_margin=mdl.get("z_line_capacity_margin"),
        z_inertia_availability=mdl.get("z_inertia_availability"),
        slack_country_self_supply=mdl.get("slack_country_self_supply"),
        country_self_supply_slack_penalty_m=ctx["country_self_supply_slack_penalty_m"],
        include_f2=include_f2,
        system_cost_inputs=_system_cost_inputs_from_base_model(ctx=ctx, mdl=mdl),
    )
    if objective_caps:
        for key, cap_value in objective_caps.items():
            _add_objective_bound(m, obj_expr, str(key), float(cap_value))

    stage_values = _configure_objective(
        m=m,
        obj_expr=obj_expr,
        objective_mode=objective_mode,
        primary_obj=primary_obj,
        objective_order=objective_order,
    )
    _apply_gurobi_parameters(
        m=m,
        **ctx["gurobi_settings"],
    )
    solve_info = _optimize_configured_model(
        m=m,
        obj_expr=obj_expr,
        objective_mode=objective_mode,
        stage_values=stage_values,
        compute_iis=compute_iis,
        write_outputs=write_outputs,
        output_dir=output_dir,
    )
    extracted_outputs = _extract_solution_outputs(
        ctx=ctx,
        mdl=mdl,
        m=m,
        ref_year=ref_year,
        output_dir=output_dir,
        ntc=ntc,
        line_maint=line_maint,
        objective_mode=objective_mode,
        primary_obj=primary_obj,
        objective_caps=objective_caps,
        output_suffix=output_suffix,
        write_outputs=write_outputs,
        sol_count=_result_sol_count(solve_info),
        objective_values=dict(solve_info.get("objective_values", {})),
        stage_values=dict(solve_info.get("stage_values", {})),
        run_metrics_extra=run_metrics_extra,
    )
    return {
        **extracted_outputs,
        "gurobi_model": m,
        "base_model": mdl,
        "sol_count": _result_sol_count(solve_info),
        "status": int(m.Status),
        "status_name": _status_str(int(m.Status)),
        "objective_values": dict(solve_info.get("objective_values", {})),
        "objective_metrics": _objective_output_columns(dict(solve_info.get("objective_values", {}))),
        "stage_values": dict(solve_info.get("stage_values", {})),
    }


def _week_state_from_fixed_state(
    *,
    ctx: dict[str, Any],
    fixed_state: dict[str, dict[Any, float]],
    week: int,
    exact_fixed_topology: bool = False,
) -> dict[str, Any]:
    week = int(week)
    return _extract_master_week_state(
        ctx=ctx,
        week=week,
        a_group_week={str(g): float(fixed_state["a_group"][(g, week)]) for g in ctx["groups"]},
        country_export_allowed_week={
            (int(y), str(zone)): float(
                fixed_state.get("country_export_allowed", {}).get(
                    (int(y), str(zone), week), 1.0
                )
            )
            for y in ctx.get("years", [])
            for zone in ctx["balance_zones"]
        } if fixed_state.get("country_export_allowed") else None,
        m_corr_week={str(l): float(fixed_state["m_corr"][(l, week)]) for l in ctx["ac_corr"]},
        m_dc_week={str(k): float(fixed_state["m_dc"][(k, week)]) for k in ctx["dc_links"]},
    ) | {"exact_fixed_topology": bool(exact_fixed_topology)}


def _exact_fixed_week_topology_counts(*, ctx: dict[str, Any], week_state: dict[str, Any]) -> dict[str, int]:
    ac_npar = ctx["ac_npar"]
    dc_poles = ctx["dc_poles"]
    counts = {
        "ac_single_fully_outaged": 0,
        "ac_parallel_partially_outaged": 0,
        "ac_parallel_fully_outaged": 0,
        "dc_partially_outaged": 0,
        "dc_fully_outaged": 0,
    }
    for l in ctx["ac_corr"]:
        n_parallel = max(1, int(ac_npar[l]))
        maintained = max(0.0, float(week_state["m_corr"].get(l, 0.0)))
        available = max(0.0, float(n_parallel) - maintained)
        if n_parallel <= 1 and available <= AC_OUTAGE_TOL:
            counts["ac_single_fully_outaged"] += 1
        elif n_parallel > 1 and available <= AC_OUTAGE_TOL:
            counts["ac_parallel_fully_outaged"] += 1
        elif n_parallel > 1 and maintained > AC_OUTAGE_TOL:
            counts["ac_parallel_partially_outaged"] += 1
    for k in ctx["dc_links"]:
        n_poles = max(1, int(dc_poles[k]))
        maintained = max(0.0, float(week_state["m_dc"].get(k, 0.0)))
        available = max(0.0, float(n_poles) - maintained)
        if available <= AC_OUTAGE_TOL:
            counts["dc_fully_outaged"] += 1
        elif maintained > AC_OUTAGE_TOL:
            counts["dc_partially_outaged"] += 1
    return counts


def _solve_exact_fixed_schedule_week_block(
    *,
    week: int,
    week_state: dict[str, Any],
    years: list[int],
    ref_year: int,
) -> dict[str, Any]:
    """Evaluate the realized AC topology for one fixed maintenance week across scenarios."""
    if worker_state._BENDERS_WORKER_SUBPROBLEM_CTX is None:
        raise RuntimeError("Exact evaluation worker context is not initialized.")
    sub_ctx = worker_state._BENDERS_WORKER_SUBPROBLEM_CTX
    rows: list[dict[str, Any]] = []
    counts = _exact_fixed_week_topology_counts(ctx=sub_ctx, week_state=week_state)
    power_scale_to_mw = float(sub_ctx.get("power_scale_to_mw", 1.0))
    for year in years:
        row_start = time.perf_counter()
        row = {
            "year": int(year),
            "week": int(week) + 1,
            "subproblem_week": int(week),
            "status_phase_i": "",
            "phase_i_objective": np.nan,
            "status_ens": "",
            "ens_model_unit": np.nan,
            "ens_mw": np.nan,
            "feasibility_slack": np.nan,
            "balance_feasibility_slack": np.nan,
            "runtime_s": np.nan,
            "error_message": "",
            **counts,
        }
        try:
            phase_one_bundle = _solve_weekly_dispatch_subproblem_lp(
                ctx=sub_ctx,
                week_state=week_state,
                year=int(year),
                week=int(week),
                ref_year=ref_year,
                objective_kind="feasibility",
            )
            phase_one_value = float(phase_one_bundle["objective_value"])
            row["phase_i_objective"] = phase_one_value
            row["feasibility_slack"] = float(phase_one_bundle.get("feasibility_slack_value", 0.0))
            row["balance_feasibility_slack"] = float(
                phase_one_bundle.get("balance_feasibility_slack_value", 0.0)
            )
            feasibility_tolerance = float(
                sub_ctx.get("benders_feasibility_tolerance", DEFAULT_BENDERS_FEASIBILITY_TOLERANCE)
            )
            if phase_one_value > feasibility_tolerance:
                row["status_phase_i"] = "EMERGENCY_SLACK_USED"
                row["status_ens"] = "NOT_RUN"
            else:
                row["status_phase_i"] = "OPTIMAL"
                ens_bundle = _solve_weekly_dispatch_subproblem_lp(
                    ctx=sub_ctx,
                    week_state=week_state,
                    year=int(year),
                    week=int(week),
                    ref_year=ref_year,
                    objective_kind="ens",
                )
                ens_value = float(ens_bundle["ens_value"])
                row["status_ens"] = "OPTIMAL"
                row["ens_model_unit"] = ens_value
                row["ens_mw"] = ens_value * power_scale_to_mw
        except Exception as exc:  # noqa: BLE001 - isolate one exact-evaluation subproblem
            if not row["status_phase_i"]:
                row["status_phase_i"] = "ERROR"
            if not row["status_ens"]:
                row["status_ens"] = "ERROR"
            row["error_message"] = str(exc)
        row["runtime_s"] = time.perf_counter() - row_start
        rows.append(row)
    return {"week": int(week), "rows": rows}


def _n1_weather_years_and_weights(
    *,
    ctx: dict[str, Any],
    weather_years: list[int] | tuple[int, ...] | None,
) -> tuple[list[int], dict[int, float]]:
    """Select and renormalize scenario probabilities for the contingency report."""
    available = [int(y) for y in ctx["years"]]
    selected = available if weather_years is None else [int(y) for y in weather_years]
    selected = list(dict.fromkeys(selected))
    if not selected:
        raise ValueError("N1_EVALUATION_WEATHER_YEARS must contain at least one weather year.")
    missing = sorted(set(selected) - set(available))
    if missing:
        raise ValueError(
            "N1_EVALUATION_WEATHER_YEARS contains years outside the optimization scenario set: "
            f"{missing}"
        )
    raw_weights = {
        int(y): max(0.0, float(ctx.get("weather_weight", {}).get(int(y), 0.0)))
        for y in selected
    }
    total = float(sum(raw_weights.values()))
    if total <= 0.0:
        equal = 1.0 / float(len(selected))
        return selected, {int(y): equal for y in selected}
    return selected, {int(y): float(raw_weights[int(y)]) / total for y in selected}


def _n1_base_loading_lookup(
    *,
    base_flows: pd.DataFrame | None,
    weather_weights: dict[int, float],
) -> dict[tuple[int, str, str], float]:
    if base_flows is None or base_flows.empty:
        return {}
    required = {"year", "week", "element_type", "element_id", "abs_flow_mw", "available_capacity_mw"}
    if not required.issubset(base_flows.columns):
        return {}
    work = base_flows.loc[:, sorted(required)].copy()
    work["year"] = pd.to_numeric(work["year"], errors="coerce")
    work["week"] = pd.to_numeric(work["week"], errors="coerce")
    work = work[work["year"].isin(weather_weights)].copy()
    if work.empty:
        return {}
    work["weather_weight"] = work["year"].map(weather_weights).fillna(0.0)
    capacity = pd.to_numeric(work["available_capacity_mw"], errors="coerce")
    flow = pd.to_numeric(work["abs_flow_mw"], errors="coerce")
    work["loading_ratio"] = np.where(capacity > AC_OUTAGE_TOL, flow / capacity, np.nan)
    work["weighted_loading_ratio"] = work["weather_weight"] * work["loading_ratio"]
    aliases = {
        "ac": "ac",
        "ac_corridor": "ac",
        "ac_parent_corridor": "ac",
        "dc": "dc",
        "dc_link": "dc",
    }
    work["n1_element_type"] = work["element_type"].astype(str).str.lower().map(aliases)
    work = work[work["n1_element_type"].notna() & work["week"].notna()].copy()
    grouped = (
        work.groupby(["week", "n1_element_type", "element_id"], as_index=False)["weighted_loading_ratio"]
        .sum(min_count=1)
    )
    return {
        (int(row.week) - 1, str(row.n1_element_type), str(row.element_id)): float(
            row.weighted_loading_ratio
        )
        for row in grouped.itertuples(index=False)
        if np.isfinite(float(row.weighted_loading_ratio))
    }


def _n1_network_component_count(*, ctx: dict[str, Any], week_state: dict[str, Any]) -> int:
    buses = [str(n) for n in ctx["buses"]]
    adjacency: dict[str, set[str]] = {n: set() for n in buses}
    for l in ctx["ac_corr"]:
        if float(week_state["ac_capacity_week"].get(str(l), 0.0)) <= AC_OUTAGE_TOL:
            continue
        n_from, n_to = ctx["ac_ends"][l]
        adjacency[str(n_from)].add(str(n_to))
        adjacency[str(n_to)].add(str(n_from))
    for k in ctx["dc_links"]:
        if float(week_state["dc_capacity_week"].get(str(k), 0.0)) <= AC_OUTAGE_TOL:
            continue
        n_from, n_to = ctx["dc_ends"][k]
        adjacency[str(n_from)].add(str(n_to))
        adjacency[str(n_to)].add(str(n_from))
    components = 0
    unseen = set(buses)
    while unseen:
        components += 1
        stack = [unseen.pop()]
        while stack:
            node = stack.pop()
            neighbours = adjacency.get(node, set()) & unseen
            unseen.difference_update(neighbours)
            stack.extend(neighbours)
    return int(components)


def _n1_state_with_contingency(
    *,
    ctx: dict[str, Any],
    base_state: dict[str, Any],
    contingency_type: str,
    contingency_id: str,
) -> dict[str, Any]:
    """Copy the scheduled network state and apply one additional AC or DC outage."""
    state = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in base_state.items()
    }
    contingency_type = str(contingency_type).lower()
    contingency_id = str(contingency_id)
    if contingency_type == "ac":
        upper = max(1, int(ctx["ac_npar"][contingency_id]))
        maintained = float(state["m_corr"].get(contingency_id, 0.0)) + 1.0
        if maintained > float(upper) + AC_OUTAGE_TOL:
            raise ValueError(f"AC contingency {contingency_id} is already unavailable.")
        available = max(0.0, float(upper) - maintained)
        share = available / float(upper)
        state["m_corr"][contingency_id] = maintained
        state["ac_available_units_week"][contingency_id] = available
        state["ac_capacity_week"][contingency_id] = float(ctx["ac_fmax"][contingency_id]) * share
        state["ac_b_week"][contingency_id] = float(ctx["ac_b"][contingency_id]) * share
    elif contingency_type == "dc":
        upper = max(1, int(ctx["dc_poles"][contingency_id]))
        maintained = float(state["m_dc"].get(contingency_id, 0.0)) + 1.0
        if maintained > float(upper) + AC_OUTAGE_TOL:
            raise ValueError(f"DC contingency {contingency_id} is already unavailable.")
        available = max(0.0, float(upper) - maintained)
        state["m_dc"][contingency_id] = maintained
        state["dc_available_units_week"][contingency_id] = available
        state["dc_capacity_week"][contingency_id] = (
            float(ctx["dc_pmax"][contingency_id]) * available / float(upper)
        )
    else:
        raise ValueError(f"Unsupported N-1 contingency type: {contingency_type!r}")
    state["exact_fixed_topology"] = True
    return state


def _n1_candidate_table(
    *,
    ctx: dict[str, Any],
    fixed_state: dict[str, dict[Any, float]],
    base_flows: pd.DataFrame | None,
    weather_weights: dict[int, float],
    screening: bool,
    top_k_ac_corridors: int | None,
    loading_threshold: float,
    include_ac_lines: bool,
    include_dc_links: bool,
) -> pd.DataFrame:
    loading = _n1_base_loading_lookup(base_flows=base_flows, weather_weights=weather_weights)
    ac_parent = {
        str(l): str(ctx.get("ac_parent_corridor", {}).get(str(l), str(l)))
        for l in ctx["ac_corr"]
    }
    ac_by_parent: dict[str, list[str]] = defaultdict(list)
    for l in ctx["ac_corr"]:
        ac_by_parent[ac_parent[str(l)]].append(str(l))
    power_scale_to_mw = float(ctx.get("power_scale_to_mw", 1.0))
    rows: list[dict[str, Any]] = []

    for week in [int(w) for w in ctx["weeks"]]:
        base_state = _week_state_from_fixed_state(
            ctx=ctx,
            fixed_state=fixed_state,
            week=week,
            exact_fixed_topology=True,
        )
        maintained_elements = [
            f"ac:{l}={float(base_state['m_corr'].get(str(l), 0.0)):g}"
            for l in ctx["ac_corr"]
            if float(base_state["m_corr"].get(str(l), 0.0)) > AC_OUTAGE_TOL
        ] + [
            f"dc:{k}={float(base_state['m_dc'].get(str(k), 0.0)):g}"
            for k in ctx["dc_links"]
            if float(base_state["m_dc"].get(str(k), 0.0)) > AC_OUTAGE_TOL
        ]
        common = {
            "week": int(week) + 1,
            "subproblem_week": int(week),
            "scheduled_ac_maintenance_units": float(sum(base_state["m_corr"].values())),
            "scheduled_dc_maintenance_units": float(sum(base_state["m_dc"].values())),
            "scheduled_maintenance_elements": ";".join(maintained_elements),
            "network_components_before": _n1_network_component_count(ctx=ctx, week_state=base_state),
        }

        if include_ac_lines:
            available_parents = {
                parent
                for parent, children in ac_by_parent.items()
                if any(float(base_state["ac_available_units_week"].get(l, 0.0)) > AC_OUTAGE_TOL for l in children)
            }
            parent_loading = {
                parent: float(loading.get((week, "ac", parent), np.nan))
                for parent in available_parents
            }
            active_maintenance_parents = {
                parent
                for parent, children in ac_by_parent.items()
                if any(float(base_state["m_corr"].get(l, 0.0)) > AC_OUTAGE_TOL for l in children)
            }
            has_loading = any(np.isfinite(value) for value in parent_loading.values())
            if not screening or not has_loading:
                selected_parents = set(available_parents)
            else:
                ranked = sorted(
                    ((parent, value) for parent, value in parent_loading.items() if np.isfinite(value)),
                    key=lambda item: (-float(item[1]), str(item[0])),
                )
                top_k = max(0, int(top_k_ac_corridors or 0))
                selected_parents = {parent for parent, _ in ranked[:top_k]}
                selected_parents |= {
                    parent for parent, value in ranked if float(value) >= float(loading_threshold)
                }
                selected_parents |= active_maintenance_parents

            for parent in sorted(selected_parents):
                reasons: list[str] = []
                parent_value = float(parent_loading.get(parent, np.nan))
                if not screening:
                    reasons.append("exhaustive")
                elif not has_loading:
                    reasons.append("screening_fallback_no_base_flows")
                else:
                    finite_ranked = [
                        item[0]
                        for item in sorted(
                            ((p, v) for p, v in parent_loading.items() if np.isfinite(v)),
                            key=lambda item: (-float(item[1]), str(item[0])),
                        )
                    ]
                    if parent in finite_ranked[: max(0, int(top_k_ac_corridors or 0))]:
                        reasons.append("top_k_loading")
                    if np.isfinite(parent_value) and parent_value >= float(loading_threshold):
                        reasons.append("loading_threshold")
                    if parent in active_maintenance_parents:
                        reasons.append("active_maintenance")
                for l in sorted(ac_by_parent[parent]):
                    available = float(base_state["ac_available_units_week"].get(l, 0.0))
                    if available <= AC_OUTAGE_TOL:
                        continue
                    n_from, n_to = ctx["ac_ends"][l]
                    contingency_state = _n1_state_with_contingency(
                        ctx=ctx,
                        base_state=base_state,
                        contingency_type="ac",
                        contingency_id=l,
                    )
                    rows.append(
                        {
                            **common,
                            "contingency_type": "ac",
                            "contingency_id": str(l),
                            "parent_corridor": str(parent),
                            "bus_from": str(n_from),
                            "bus_to": str(n_to),
                            "country_from": str(ctx["bus_country"].get(str(n_from), "")),
                            "country_to": str(ctx["bus_country"].get(str(n_to), "")),
                            "candidate_reason": "+".join(reasons) or "selected",
                            "base_loading_ratio": parent_value,
                            "scheduled_maintenance_units_on_element": float(base_state["m_corr"].get(l, 0.0)),
                            "available_units_before_contingency": available,
                            "contingency_capacity_mw": float(ctx["ac_fmax"][l])
                            / float(max(1, int(ctx["ac_npar"][l])))
                            * power_scale_to_mw,
                            "network_components_after": _n1_network_component_count(
                                ctx=ctx, week_state=contingency_state
                            ),
                        }
                    )

        if include_dc_links:
            for k in sorted(str(item) for item in ctx["dc_links"]):
                available = float(base_state["dc_available_units_week"].get(k, 0.0))
                if available <= AC_OUTAGE_TOL:
                    continue
                n_from, n_to = ctx["dc_ends"][k]
                contingency_state = _n1_state_with_contingency(
                    ctx=ctx,
                    base_state=base_state,
                    contingency_type="dc",
                    contingency_id=k,
                )
                rows.append(
                    {
                        **common,
                        "contingency_type": "dc",
                        "contingency_id": str(k),
                        "parent_corridor": str(k),
                        "bus_from": str(n_from),
                        "bus_to": str(n_to),
                        "country_from": str(ctx["bus_country"].get(str(n_from), "")),
                        "country_to": str(ctx["bus_country"].get(str(n_to), "")),
                        "candidate_reason": "all_available_dc_links",
                        "base_loading_ratio": float(loading.get((week, "dc", k), np.nan)),
                        "scheduled_maintenance_units_on_element": float(base_state["m_dc"].get(k, 0.0)),
                        "available_units_before_contingency": available,
                        "contingency_capacity_mw": float(ctx["dc_pmax"][k])
                        / float(max(1, int(ctx["dc_poles"][k])))
                        * power_scale_to_mw,
                        "network_components_after": _n1_network_component_count(
                            ctx=ctx, week_state=contingency_state
                        ),
                    }
                )

    df = pd.DataFrame(rows)
    if not df.empty:
        df["islanding_contingency"] = (
            pd.to_numeric(df["network_components_after"], errors="coerce")
            > pd.to_numeric(df["network_components_before"], errors="coerce")
        ).astype(int)
        df = df.sort_values(["subproblem_week", "contingency_type", "contingency_id"]).reset_index(drop=True)
    return df


def _n1_flow_metrics(
    *,
    ctx: dict[str, Any],
    week_state: dict[str, Any],
    bundle: dict[str, Any],
) -> dict[str, Any]:
    worst_type = ""
    worst_id = ""
    max_ratio = np.nan
    max_violation = 0.0
    f_ac = bundle["network_vars"]["f_ac"]
    f_dc = bundle["network_vars"]["f_dc"]
    for element_type, elements, capacities, variables in (
        ("ac", ctx["ac_corr"], week_state["ac_capacity_week"], f_ac),
        ("dc", ctx["dc_links"], week_state["dc_capacity_week"], f_dc),
    ):
        for element_id in elements:
            capacity = max(0.0, float(capacities.get(str(element_id), 0.0)))
            flow = abs(float(variables[element_id].X))
            violation = max(0.0, flow - capacity)
            max_violation = max(max_violation, violation)
            if capacity <= AC_OUTAGE_TOL:
                ratio = 0.0 if flow <= AC_OUTAGE_TOL else np.inf
            else:
                ratio = flow / capacity
            if not np.isfinite(max_ratio) or ratio > max_ratio:
                max_ratio = float(ratio)
                worst_type = str(element_type)
                worst_id = str(element_id)
    return {
        "max_post_contingency_loading_ratio": float(max_ratio),
        "max_capacity_violation_model_unit": float(max_violation),
        "most_loaded_element_type": worst_type,
        "most_loaded_element_id": worst_id,
    }


def _solve_n1_contingency_block(
    *,
    candidate: dict[str, Any],
    week_state: dict[str, Any],
    years: list[int],
    weather_weights: dict[int, float],
    ref_year: int,
    ens_tolerance: float,
    feasibility_tolerance: float,
    overload_tolerance: float,
) -> dict[str, Any]:
    if worker_state._BENDERS_WORKER_SUBPROBLEM_CTX is None:
        raise RuntimeError("N-1 evaluation worker context is not initialized.")
    sub_ctx = worker_state._BENDERS_WORKER_SUBPROBLEM_CTX
    power_scale_to_mw = float(sub_ctx.get("power_scale_to_mw", 1.0))
    rows: list[dict[str, Any]] = []
    for year in years:
        started_at = time.perf_counter()
        phase_bundle: dict[str, Any] | None = None
        ens_bundle: dict[str, Any] | None = None
        row = {
            **candidate,
            "year": int(year),
            "weather_weight": float(weather_weights[int(year)]),
            "status_phase_i": "",
            "phase_i_objective_model_unit": np.nan,
            "feasibility_slack_model_unit": np.nan,
            "feasibility_slack_mw": np.nan,
            "balance_feasibility_slack_model_unit": np.nan,
            "status_ens": "",
            "ens_model_unit": np.nan,
            "ens_mw": np.nan,
            "ens_by_country_mw_json": "{}",
            "max_post_contingency_loading_ratio": np.nan,
            "max_capacity_violation_model_unit": np.nan,
            "max_capacity_violation_mw": np.nan,
            "most_loaded_element_type": "",
            "most_loaded_element_id": "",
            "n1_violation": 0,
            "runtime_s": np.nan,
            "error_message": "",
        }
        try:
            phase_bundle = _solve_weekly_dispatch_subproblem_lp(
                ctx=sub_ctx,
                week_state=week_state,
                year=int(year),
                week=int(candidate["subproblem_week"]),
                ref_year=int(ref_year),
                objective_kind="feasibility",
            )
            phase_value = float(phase_bundle["objective_value"])
            feasibility_slack = float(phase_bundle.get("feasibility_slack_value", 0.0))
            row["phase_i_objective_model_unit"] = phase_value
            row["feasibility_slack_model_unit"] = feasibility_slack
            row["feasibility_slack_mw"] = feasibility_slack * power_scale_to_mw
            row["balance_feasibility_slack_model_unit"] = float(
                phase_bundle.get("balance_feasibility_slack_value", 0.0)
            )
            if phase_value > float(feasibility_tolerance):
                row["status_phase_i"] = "EMERGENCY_SLACK_USED"
                row["status_ens"] = "NOT_RUN"
                flow_metrics = _n1_flow_metrics(ctx=sub_ctx, week_state=week_state, bundle=phase_bundle)
            else:
                row["status_phase_i"] = "OPTIMAL"
                phase_bundle["m"].dispose()
                phase_bundle = None
                ens_bundle = _solve_weekly_dispatch_subproblem_lp(
                    ctx=sub_ctx,
                    week_state=week_state,
                    year=int(year),
                    week=int(candidate["subproblem_week"]),
                    ref_year=int(ref_year),
                    objective_kind="ens",
                )
                ens_value = float(ens_bundle["ens_value"])
                row["status_ens"] = "OPTIMAL"
                row["ens_model_unit"] = ens_value
                row["ens_mw"] = ens_value * power_scale_to_mw
                ens_vars = ens_bundle["dispatch_vars"].get("ens")
                if ens_vars is not None:
                    row["ens_by_country_mw_json"] = json.dumps(
                        {
                            str(c): float(ens_vars[c].X) * power_scale_to_mw
                            for c in sub_ctx["countries"]
                            if float(ens_vars[c].X) > float(ens_tolerance)
                        },
                        sort_keys=True,
                    )
                flow_metrics = _n1_flow_metrics(ctx=sub_ctx, week_state=week_state, bundle=ens_bundle)
            row.update(flow_metrics)
            row["max_capacity_violation_mw"] = (
                float(row["max_capacity_violation_model_unit"]) * power_scale_to_mw
            )
            row["n1_violation"] = int(
                phase_value > float(feasibility_tolerance)
                or (
                    np.isfinite(float(row["ens_model_unit"]))
                    and float(row["ens_model_unit"]) > float(ens_tolerance)
                )
                or float(row["max_capacity_violation_model_unit"]) > float(overload_tolerance)
            )
        except Exception as exc:  # noqa: BLE001 - isolate one N-1 contingency solve
            if not row["status_phase_i"]:
                row["status_phase_i"] = "ERROR"
            if not row["status_ens"]:
                row["status_ens"] = "ERROR"
            row["n1_violation"] = 1
            row["error_message"] = str(exc)
        finally:
            for bundle in (phase_bundle, ens_bundle):
                if bundle is not None:
                    try:
                        bundle["m"].dispose()
                    except (KeyError, gp.GurobiError):
                        pass
        row["runtime_s"] = time.perf_counter() - started_at
        rows.append(row)
    return {"candidate": candidate, "rows": rows}


def _evaluate_fixed_schedule_n1(
    *,
    ctx: dict[str, Any],
    ref_year: int,
    fixed_state: dict[str, dict[Any, float]] | None,
    output_dir: Path,
    ntc: bool,
    line_maint: bool,
    output_suffix: str | None,
    write_outputs: bool,
    base_flows: pd.DataFrame | None,
    weather_years: list[int] | tuple[int, ...] | None,
    n_workers: int,
    screening: bool,
    top_k_ac_corridors: int | None,
    loading_threshold: float,
    include_ac_lines: bool,
    include_dc_links: bool,
    ens_tolerance: float,
    feasibility_tolerance: float,
    overload_tolerance: float,
) -> dict[str, pd.DataFrame]:
    """Test contingencies on the fixed maintenance plan and report violations by scenario."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = _build_output_suffix(
        ntc=ntc,
        line_maint=line_maint,
        output_suffix=output_suffix,
    )

    def _finish_skipped(reason: str) -> dict[str, pd.DataFrame]:
        summary = pd.DataFrame(
            [{
                "ref_year": int(ref_year),
                "status": "SKIPPED",
                "reason": str(reason),
                "schedule_modified": 0,
                "repair_enabled": 0,
            }]
        )
        if write_outputs:
            _write_output_frame(output_dir, f"n1_evaluation_summary{suffix}.csv", summary)
        return {
            "df_n1_candidates": pd.DataFrame(),
            "df_n1_detail": pd.DataFrame(),
            "df_n1_summary": summary,
        }

    if not bool(line_maint):
        return _finish_skipped("N-1 evaluation requires LINE_MAINT=True.")
    if str(ctx.get("network_mode", "opf")).lower() != "opf":
        return _finish_skipped("N-1 evaluation requires NETWORK_MODE='opf'.")
    if str(ctx.get("flow_formulation", "")).lower() not in {"theta", "cycle"}:
        return _finish_skipped("Exact N-1 topology evaluation requires theta or cycle flow formulation.")
    if not bool(include_ac_lines) and not bool(include_dc_links):
        return _finish_skipped("Both N1_INCLUDE_AC_LINES and N1_INCLUDE_DC_LINKS are False.")
    if not fixed_state:
        return _finish_skipped("No fixed maintenance-schedule solution is available for N-1 evaluation.")

    years, weights = _n1_weather_years_and_weights(ctx=ctx, weather_years=weather_years)
    _opf_log(
        "Fixed-schedule N-1 evaluation started: "
        f"weather_years={years}, screening={bool(screening)}, workers={max(1, int(n_workers))}"
    )
    started_at = time.perf_counter()
    candidates = _n1_candidate_table(
        ctx=ctx,
        fixed_state=fixed_state,
        base_flows=base_flows,
        weather_weights=weights,
        screening=bool(screening),
        top_k_ac_corridors=top_k_ac_corridors,
        loading_threshold=float(loading_threshold),
        include_ac_lines=bool(include_ac_lines),
        include_dc_links=bool(include_dc_links),
    )
    if candidates.empty:
        summary = pd.DataFrame(
            [{
                "ref_year": int(ref_year),
                "status": "NO_AVAILABLE_CONTINGENCIES",
                "reason": "No available AC-line or DC-link contingency was found.",
                "schedule_modified": 0,
                "repair_enabled": 0,
                "screening_enabled": int(bool(screening)),
                "n_weather_years": len(years),
                "weather_years_json": json.dumps(years),
                "runtime_s": float(time.perf_counter() - started_at),
            }]
        )
        if write_outputs:
            _write_output_frame(output_dir, f"n1_evaluation_candidates{suffix}.csv", candidates)
            _write_output_frame(output_dir, f"n1_evaluation_detail{suffix}.csv", pd.DataFrame())
            _write_output_frame(output_dir, f"n1_evaluation_summary{suffix}.csv", summary)
        return {
            "df_n1_candidates": candidates,
            "df_n1_detail": pd.DataFrame(),
            "df_n1_summary": summary,
        }

    subproblem_ctx = _build_benders_subproblem_context(ctx=ctx)
    jobs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for candidate in candidates.to_dict(orient="records"):
        week = int(candidate["subproblem_week"])
        base_state = _week_state_from_fixed_state(
            ctx=ctx,
            fixed_state=fixed_state,
            week=week,
            exact_fixed_topology=True,
        )
        contingency_state = _n1_state_with_contingency(
            ctx=ctx,
            base_state=base_state,
            contingency_type=str(candidate["contingency_type"]),
            contingency_id=str(candidate["contingency_id"]),
        )
        jobs.append((candidate, contingency_state))

    worker_count = min(max(1, int(n_workers)), len(jobs))
    if worker_count > 1:
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_init_benders_worker,
            initargs=(subproblem_ctx,),
        ) as executor:
            futures = [
                executor.submit(
                    _solve_n1_contingency_block,
                    candidate=candidate,
                    week_state=week_state,
                    years=years,
                    weather_weights=weights,
                    ref_year=int(ref_year),
                    ens_tolerance=float(ens_tolerance),
                    feasibility_tolerance=float(feasibility_tolerance),
                    overload_tolerance=float(overload_tolerance),
                )
                for candidate, week_state in jobs
            ]
            blocks = [future.result() for future in as_completed(futures)]
    else:
        _init_benders_worker(subproblem_ctx)
        blocks = [
            _solve_n1_contingency_block(
                candidate=candidate,
                week_state=week_state,
                years=years,
                weather_weights=weights,
                ref_year=int(ref_year),
                ens_tolerance=float(ens_tolerance),
                feasibility_tolerance=float(feasibility_tolerance),
                overload_tolerance=float(overload_tolerance),
            )
            for candidate, week_state in jobs
        ]

    detail_rows = [row for block in blocks for row in block["rows"]]
    detail = pd.DataFrame(detail_rows)
    if not detail.empty:
        detail["weighted_ens_mw"] = (
            pd.to_numeric(detail["weather_weight"], errors="coerce")
            * pd.to_numeric(detail["ens_mw"], errors="coerce")
        )
        detail = detail.sort_values(
            ["subproblem_week", "contingency_type", "contingency_id", "year"]
        ).reset_index(drop=True)

    status_error = detail["status_phase_i"].astype(str).eq("ERROR") | detail["status_ens"].astype(str).eq("ERROR")
    feasibility_violation = pd.to_numeric(
        detail["phase_i_objective_model_unit"], errors="coerce"
    ).fillna(0.0).gt(float(feasibility_tolerance))
    ens_violation = pd.to_numeric(detail["ens_model_unit"], errors="coerce").fillna(0.0).gt(
        float(ens_tolerance)
    )
    overload_violation = pd.to_numeric(
        detail["max_capacity_violation_model_unit"], errors="coerce"
    ).fillna(0.0).gt(float(overload_tolerance))
    violation = status_error | feasibility_violation | ens_violation | overload_violation
    weighted_by_contingency = (
        detail.groupby(["subproblem_week", "contingency_type", "contingency_id"])["weighted_ens_mw"]
        .sum(min_count=1)
    )
    runtime_s = time.perf_counter() - started_at
    exhaustive = not bool(screening)
    if bool(status_error.any()):
        status = "ERROR"
    elif bool(violation.any()):
        status = "N1_VIOLATIONS_FOUND"
    elif exhaustive:
        status = "N1_SECURE_EXHAUSTIVE"
    else:
        status = "NO_VIOLATION_IN_SCREENED_SET"
    summary = pd.DataFrame(
        [{
            "ref_year": int(ref_year),
            "status": status,
            "reason": "",
            "schedule_modified": 0,
            "repair_enabled": 0,
            "screening_enabled": int(bool(screening)),
            "screening_exhaustive": int(exhaustive),
            "screening_top_k_ac_corridors": (
                int(top_k_ac_corridors) if top_k_ac_corridors is not None else np.nan
            ),
            "screening_loading_threshold": float(loading_threshold),
            "include_ac_lines": int(bool(include_ac_lines)),
            "include_dc_links": int(bool(include_dc_links)),
            "n_workers": int(worker_count),
            "n_weather_years": len(years),
            "weather_years_json": json.dumps(years),
            "n_weeks": len(ctx["weeks"]),
            "n_week_contingencies": len(candidates),
            "n_subproblems": len(detail),
            "n_violations": int(violation.sum()),
            "n_solver_errors": int(status_error.sum()),
            "n_feasibility_violations": int(feasibility_violation.sum()),
            "n_ens_violations": int(ens_violation.sum()),
            "n_capacity_violations": int(overload_violation.sum()),
            "n_islanding_week_contingencies": int(
                pd.to_numeric(candidates["islanding_contingency"], errors="coerce").fillna(0).sum()
            ),
            "max_post_contingency_ens_mw": float(
                pd.to_numeric(detail["ens_mw"], errors="coerce").max(skipna=True)
            ),
            "max_weather_weighted_ens_mw_per_week_contingency": float(
                weighted_by_contingency.max(skipna=True)
            ),
            "max_feasibility_slack_mw": float(
                pd.to_numeric(detail["feasibility_slack_mw"], errors="coerce").max(skipna=True)
            ),
            "max_post_contingency_loading_ratio": float(
                pd.to_numeric(detail["max_post_contingency_loading_ratio"], errors="coerce").max(skipna=True)
            ),
            "max_capacity_violation_mw": float(
                pd.to_numeric(detail["max_capacity_violation_mw"], errors="coerce").max(skipna=True)
            ),
            "ens_tolerance_model_unit": float(ens_tolerance),
            "feasibility_tolerance_model_unit": float(feasibility_tolerance),
            "overload_tolerance_model_unit": float(overload_tolerance),
            "country_export_guard_state": (
                "fixed_from_base_solution"
                if bool(ctx.get("country_export_shortage_guard", DEFAULT_COUNTRY_EXPORT_SHORTAGE_GUARD))
                else "disabled"
            ),
            "runtime_s": float(runtime_s),
        }]
    )
    if write_outputs:
        _write_output_frame(output_dir, f"n1_evaluation_candidates{suffix}.csv", candidates)
        _write_output_frame(output_dir, f"n1_evaluation_detail{suffix}.csv", detail)
        _write_output_frame(output_dir, f"n1_evaluation_summary{suffix}.csv", summary)
    _opf_log(
        "Fixed-schedule N-1 evaluation finished: "
        f"status={status}, subproblems={len(detail)}, violations={int(violation.sum())}, "
        f"runtime={runtime_s:.3f}s"
    )
    return {
        "df_n1_candidates": candidates,
        "df_n1_detail": detail,
        "df_n1_summary": summary,
    }


def _evaluate_fixed_schedule_exact_topology(
    *,
    ctx: dict[str, Any],
    ref_year: int,
    fixed_state: dict[str, dict[Any, float]],
    output_dir: Path,
    ntc: bool,
    line_maint: bool,
    output_suffix: str | None,
    write_outputs: bool,
    n_workers: int,
    approx_objective_values: dict[str, float] | None = None,
    approx_df_adequacy: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Recompute weekly dispatch with outaged elements removed and compare it with the optimization results."""
    output_dir = Path(output_dir)
    suffix = _build_output_suffix(
        ntc=ntc,
        line_maint=line_maint,
        output_suffix=output_suffix,
    )
    if not bool(line_maint) or str(ctx.get("flow_formulation", "")).lower() not in {"theta", "cycle"}:
        df_summary = pd.DataFrame(
            [
                {
                    "ref_year": int(ref_year),
                    "status": "SKIPPED",
                    "reason": "exact fixed topology evaluation requires line_maint=True and theta or cycle formulation",
                    "line_max_loading_factor": float(
                        ctx.get("line_max_loading_factor", DEFAULT_LINE_MAX_LOADING_FACTOR)
                    ),
                }
            ]
        )
        if write_outputs:
            _write_output_frame(output_dir, f"exact_fixed_schedule_summary{suffix}.csv", df_summary)
        return {"df_exact_weekly": pd.DataFrame(), "df_exact_summary": df_summary}

    _opf_log("Exact fixed-schedule topology evaluation started")
    eval_start = time.perf_counter()
    weeks = [int(w) for w in ctx["weeks"]]
    years = [int(y) for y in ctx["years"]]
    weather_weight = ctx["weather_weight"]
    week_states = {
        int(w): _week_state_from_fixed_state(
            ctx=ctx,
            fixed_state=fixed_state,
            week=int(w),
            exact_fixed_topology=True,
        )
        for w in weeks
    }
    subproblem_ctx = _build_benders_subproblem_context(ctx=ctx)
    worker_count = max(1, int(n_workers))
    if worker_count > 1:
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_init_benders_worker,
            initargs=(subproblem_ctx,),
        ) as executor:
            futures = {
                executor.submit(
                    _solve_exact_fixed_schedule_week_block,
                    week=int(w),
                    week_state=week_states[int(w)],
                    years=years,
                    ref_year=ref_year,
                ): int(w)
                for w in weeks
            }
            block_results = [future.result() for future in as_completed(futures)]
    else:
        _init_benders_worker(subproblem_ctx)
        block_results = [
            _solve_exact_fixed_schedule_week_block(
                week=int(w),
                week_state=week_states[int(w)],
                years=years,
                ref_year=ref_year,
            )
            for w in weeks
        ]

    rows: list[dict[str, Any]] = []
    for block in sorted(block_results, key=lambda item: int(item["week"])):
        rows.extend(block["rows"])
    df_weekly = pd.DataFrame(rows)
    if not df_weekly.empty:
        df_weekly["weather_weight"] = df_weekly["year"].map(lambda y: float(weather_weight[int(y)]))
        df_weekly["weighted_ens_model_unit"] = df_weekly["weather_weight"] * pd.to_numeric(df_weekly["ens_model_unit"], errors="coerce")
        df_weekly["weighted_ens_mw"] = df_weekly["weather_weight"] * pd.to_numeric(df_weekly["ens_mw"], errors="coerce")
        df_weekly["weighted_feasibility_slack"] = df_weekly["weather_weight"] * pd.to_numeric(df_weekly["feasibility_slack"], errors="coerce")

    if approx_df_adequacy is not None and not approx_df_adequacy.empty and not df_weekly.empty:
        approx_weekly = (
            approx_df_adequacy.groupby(["year", "week"], as_index=False)
            .agg(
                approx_ens_mw=("ens_mw", "sum"),
            )
        )
        df_weekly = df_weekly.merge(approx_weekly, on=["year", "week"], how="left")
        df_weekly["delta_ens_mw"] = pd.to_numeric(df_weekly["ens_mw"], errors="coerce") - pd.to_numeric(df_weekly["approx_ens_mw"], errors="coerce")

    all_ens_subproblems_optimal = bool(
        not df_weekly.empty
        and (df_weekly["status_ens"].astype(str) == "OPTIMAL").all()
    )
    exact_ens = (
        float(df_weekly["weighted_ens_model_unit"].sum(skipna=False))
        if all_ens_subproblems_optimal
        else np.nan
    )
    europe_reliability_enabled = bool(ctx.get("europe_gross_reserve"))
    reliability_values = _europe_reliability_from_fixed_state(ctx=ctx, fixed_state=fixed_state)
    if europe_reliability_enabled and not df_weekly.empty:
        week_key = (
            pd.to_numeric(df_weekly["subproblem_week"], errors="coerce").astype(int)
            if "subproblem_week" in df_weekly
            else pd.to_numeric(df_weekly["week"], errors="coerce").astype(int) - 1
        )
        df_weekly["europe_gross_reserve_model_unit"] = week_key.map(
            lambda w: float(ctx["europe_gross_reserve"][int(w)])
        )
        df_weekly["europe_net_reserve_model_unit"] = week_key.map(
            lambda w: float(reliability_values["europe_net_reserve"][int(w)])
        )
        df_weekly["europe_reliability_index"] = (
            df_weekly["europe_net_reserve_model_unit"]
            / df_weekly["europe_gross_reserve_model_unit"]
        )
    total_expected_load = _capacity_reserve_total_expected_load(
        load_exp=ctx["load_exp"],
        countries=list(ctx["countries"]),
        weeks=weeks,
    )
    exact_europe_reliability_index = (
        float(reliability_values["europe_reliability_index"]) if europe_reliability_enabled else np.nan
    )
    exact_europe_reliability_ens = (
        exact_europe_reliability_index
        - float(ctx["capacity_reserve_slack_penalty_m"]) * exact_ens / float(total_expected_load)
        if europe_reliability_enabled and np.isfinite(exact_ens)
        else np.nan
    )
    exact_self_supply_slack = float(reliability_values["self_supply_slack_rel"])
    exact_self_supply_slack_power = float(reliability_values["self_supply_slack_total"])
    exact_ens_self_supply = (
        exact_ens
        + float(ctx["country_self_supply_slack_penalty_m"]) * exact_self_supply_slack_power
        if np.isfinite(exact_ens)
        else np.nan
    )
    max_exact_feasibility_slack = (
        float(pd.to_numeric(df_weekly["feasibility_slack"], errors="coerce").max(skipna=True))
        if not df_weekly.empty and "feasibility_slack" in df_weekly
        else 0.0
    )
    weighted_exact_feasibility_slack = (
        float(df_weekly["weighted_feasibility_slack"].sum(skipna=True))
        if not df_weekly.empty and "weighted_feasibility_slack" in df_weekly
        else 0.0
    )
    exact_evaluation_has_errors = bool(
        not df_weekly.empty
        and (
            (df_weekly["status_phase_i"].astype(str) == "ERROR").any()
            or (df_weekly["status_ens"].astype(str) == "ERROR").any()
        )
    )
    exact_feasibility_tolerance = float(
        ctx.get("benders_feasibility_tolerance", DEFAULT_BENDERS_FEASIBILITY_TOLERANCE)
    )
    if exact_evaluation_has_errors:
        exact_evaluation_status = "ERROR"
    elif max_exact_feasibility_slack <= exact_feasibility_tolerance:
        exact_evaluation_status = "OK"
    else:
        exact_evaluation_status = "EMERGENCY_SLACK_USED"
    approx_objective_values = dict(approx_objective_values or {})
    approx_europe_reliability_index = (
        _objective_value_from_dict(approx_objective_values, "europe_reliability_index")
        if europe_reliability_enabled
        else np.nan
    )
    approx_europe_reliability_ens = (
        _objective_value_from_dict(approx_objective_values, "europe_reliability_ens")
        if europe_reliability_enabled
        else np.nan
    )
    approx_self_supply_slack = _objective_value_from_dict(approx_objective_values, "self_supply_slack")
    approx_self_supply_slack_power = _objective_value_from_dict(approx_objective_values, "self_supply_slack_power")
    approx_ens = _objective_value_from_dict(approx_objective_values, "ens")
    approx_ens_self_supply = _objective_value_from_dict(
        approx_objective_values,
        "ens_self_supply",
    )
    runtime_s = time.perf_counter() - eval_start
    summary_row = {
        "ref_year": int(ref_year),
        "status": exact_evaluation_status,
        "n_workers": int(worker_count),
        "include_f2": int(bool(ctx.get("include_f2", True))),
        "runtime_s": float(runtime_s),
        "theta_bound_rad": _optional_float_output(ctx.get("theta_bound_rad", DEFAULT_THETA_BOUND_RAD)),
        "big_m_flow_factor": float(ctx.get("big_m_flow_factor", DEFAULT_BIG_M_FLOW_FACTOR)),
        "exact_single_line_outage": int(bool(ctx.get("exact_single_line_outage", False))),
        "line_maint_max_border_maint_capacity_share": float(
            ctx.get("line_maint_max_border_maint_capacity_share", DEFAULT_LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE)
        ),
        "line_max_loading_factor": float(ctx.get("line_max_loading_factor", DEFAULT_LINE_MAX_LOADING_FACTOR)),
        "subproblems": len(df_weekly),
        "subproblems_nonoptimal": int(
            (df_weekly.get("status_ens", pd.Series(dtype=str)) != "OPTIMAL").sum()
        ) if not df_weekly.empty else 0,
        "max_feasibility_slack": float(max_exact_feasibility_slack),
        "weighted_feasibility_slack": float(weighted_exact_feasibility_slack),
        "capacity_reserve_slack_penalty_m": float(ctx["capacity_reserve_slack_penalty_m"]),
        "country_self_supply_min_margin": _optional_float_output(ctx.get("country_self_supply_min_margin")),
        "country_self_supply_hard": int(bool(ctx.get("country_self_supply_hard", DEFAULT_COUNTRY_SELF_SUPPLY_HARD))),
        "country_self_supply_slack_penalty_m": float(
            ctx.get("country_self_supply_slack_penalty_m", DEFAULT_COUNTRY_SELF_SUPPLY_SLACK_PENALTY_M)
        ),
        "winter_protected_fuel_codes": ",".join(
            sorted(str(code).strip().upper() for code in ctx.get("winter_protected_fuel_codes", set()))
        ),
        "winter_protect_chp": int(bool(ctx.get("winter_protect_chp", DEFAULT_WINTER_PROTECT_CHP))),
        "long_revision_enabled": int(bool(ctx.get("long_revision_enabled", DEFAULT_LONG_REVISION_ENABLED))),
        "long_revision_target_share": _optional_float_output(
            ctx.get("long_revision_target_share", DEFAULT_LONG_REVISION_TARGET_SHARE)
        ),
        "exact_country_self_supply_slack_total_mw": float(reliability_values["self_supply_slack_total"]),
        "exact_country_self_supply_slack_rel": float(reliability_values["self_supply_slack_rel"]),
        "exact_ens_rel": exact_ens / float(total_expected_load) if np.isfinite(exact_ens) else np.nan,
        "approx_self_supply_slack": approx_self_supply_slack,
        "exact_self_supply_slack": exact_self_supply_slack,
        "delta_self_supply_slack": exact_self_supply_slack - approx_self_supply_slack if np.isfinite(exact_self_supply_slack) and np.isfinite(approx_self_supply_slack) else np.nan,
        "approx_self_supply_slack_power": approx_self_supply_slack_power,
        "exact_self_supply_slack_power": exact_self_supply_slack_power,
        "delta_self_supply_slack_power": exact_self_supply_slack_power - approx_self_supply_slack_power if np.isfinite(exact_self_supply_slack_power) and np.isfinite(approx_self_supply_slack_power) else np.nan,
        "approx_ens": approx_ens,
        "exact_ens": exact_ens,
        "delta_ens": exact_ens - approx_ens if np.isfinite(exact_ens) and np.isfinite(approx_ens) else np.nan,
        "approx_ens_self_supply": approx_ens_self_supply,
        "exact_ens_self_supply": exact_ens_self_supply,
        "delta_ens_self_supply": exact_ens_self_supply - approx_ens_self_supply if np.isfinite(exact_ens_self_supply) and np.isfinite(approx_ens_self_supply) else np.nan,
        "exact_weighted_ens_mw": (
            float(df_weekly["weighted_ens_mw"].sum(skipna=False))
            if all_ens_subproblems_optimal
            else np.nan
        ),
        "max_delta_ens_mw": float(df_weekly["delta_ens_mw"].max(skipna=True)) if "delta_ens_mw" in df_weekly else np.nan,
    }
    if europe_reliability_enabled:
        summary_row.update(
            {
                "exact_europe_reliability_index": exact_europe_reliability_index,
                "approx_europe_reliability_index": approx_europe_reliability_index,
                "delta_europe_reliability_index": (
                    exact_europe_reliability_index - approx_europe_reliability_index
                    if np.isfinite(approx_europe_reliability_index)
                    else np.nan
                ),
                "approx_europe_reliability_ens": approx_europe_reliability_ens,
                "exact_europe_reliability_ens": exact_europe_reliability_ens,
                "delta_europe_reliability_ens": (
                    exact_europe_reliability_ens - approx_europe_reliability_ens
                    if np.isfinite(exact_europe_reliability_ens) and np.isfinite(approx_europe_reliability_ens)
                    else np.nan
                ),
            }
        )
    df_summary = pd.DataFrame([summary_row])
    if write_outputs:
        _write_output_frame(output_dir, f"exact_fixed_schedule_weekly{suffix}.csv", df_weekly)
        _write_output_frame(output_dir, f"exact_fixed_schedule_summary{suffix}.csv", df_summary)
        _opf_log(
            f"Exact fixed-schedule topology evaluation written: subproblems={len(df_weekly)}, "
            f"runtime={runtime_s:.3f}s"
        )
    return {"df_exact_weekly": df_weekly, "df_exact_summary": df_summary}
