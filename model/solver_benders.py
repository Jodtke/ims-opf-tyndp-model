"""Benders master, dual cuts, stabilization, and solve orchestration.

This is a scenario/week multi-cut implementation with optional root and callback
separation. Local strengthening and lexicographic stages are project extensions;
see docs/methods.md and references.bib for the methodological sources."""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

from . import solver_worker_state as worker_state
from .solver_common import (
    BENDERS_CUT_COLUMNS,
    BENDERS_ITERATION_COLUMNS,
    BENDERS_SUBPROBLEM_COLUMNS,
    DEFAULT_BENDERS_BETA_TOLERANCE,
    DEFAULT_BENDERS_FEASIBILITY_TOLERANCE,
    DEFAULT_BENDERS_SUBPROBLEM_CACHE_SIZE,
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
    DEFAULT_THETA_BOUND_RAD,
    DEFAULT_VOLL_EUR_MWH,
    DEFAULT_WINTER_PROTECT_CHP,
    DEFAULT_WINTER_PROTECTED_FUEL_CODES,
    MAX_MAINT_LINE_UNITS_PER_COUNTRY_WEEK,
    SOLUTION_OUTPUT_CONTEXT_KEYS,
    _activate_recourse_objective,
    _append_phase_time,
    _apply_gurobi_parameters,
    _benders_run_status_name,
    _build_output_suffix,
    _finish_phase,
    _is_finite_model_bound,
    _model_float_attr,
    _objective_output_columns,
    _opf_log,
    _optional_float_output,
    _recourse_weights,
    _require_context_keys,
    _result_sol_count,
    _result_status_name,
    _safe_float_value,
    _safe_int_value,
    _status_str,
    _validate_long_revision_share_feasibility,
    _write_output_frame,
)
from .solver_dispatch import (
    _build_benders_subproblem_context,
    _extract_master_week_state,
    _init_benders_worker,
    _solve_weekly_dispatch_subproblem_lp,
)
from .solver_evaluation import (
    _evaluate_fixed_master_solution,
    _evaluate_fixed_schedule_exact_topology,
    _week_state_from_fixed_state,
)
from .solver_model import (
    _ac_ohm_big_m,
    _apply_heuristic_warm_start,
    _build_benders_master_model_from_ctx,
    _country_net_export_capacity_bound,
    _prepare_solver_context,
    _start_outside_bounds,
    _validate_line_maintenance_country_capacity,
    _write_national_ed_capacity_diagnostics,
    _zone_shortage_guard_bound,
)
from .solver_objectives import (
    _add_objective_bound,
    _canonical_objective_key,
    _capacity_reserve_total_expected_load,
    _country_self_supply_slack_fixed_state_metrics,
    _country_self_supply_slack_solution_metrics,
    _default_objective_order,
    _europe_reliability_from_fixed_state,
    _inertia_availability_fixed_state_metrics,
    _inertia_availability_solution_metrics,
    _line_capacity_margin_fixed_state_metrics,
    _line_capacity_margin_solution_metrics,
    _objective_cap_value_for_lexicographic_stage,
    _objective_is_maximized,
    _objective_optimization_expression,
    _objective_optimization_value,
    _objective_uses_europe_reliability,
    _objective_value_from_optimization_value,
    _recourse_objective_for_keys,
    _validate_objective_keys,
)


def _derive_benders_optimality_cut(
    *,
    ctx: dict[str, Any],
    week_state: dict[str, Any],
    subproblem_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Translate weekly LP dual multipliers into a supporting affine cut.

    This follows LP-duality Benders decomposition, not an integer-recourse cut:
    Benders (1962), doi:10.1007/BF01386316; see also Rahmaniani et al. (2017),
    doi:10.1016/j.ejor.2016.12.005, Section 2. At the reference state x_k,
    Q(x_k) + beta * (x - x_k) bounds recourse from below. For Phase I the
    same construction bounds artificial infeasibility, which must reach zero.

    All finite nonzero dual coefficients are retained. Dropping a coefficient
    and merely re-centering the intercept at the current point can invalidate a
    global Benders lower estimator. Line-maintenance coefficients include
    transfer-capacity effects and, for single-circuit outages, the dual
    contribution of the big-M Ohm-law relaxation.
    """
    groups = ctx["groups"]
    balance_zones = ctx["balance_zones"]
    balance_zone_sources = ctx["balance_zone_sources"]
    ac_corr = ctx["ac_corr"]
    dc_links = ctx["dc_links"]
    cap_unit_mw = ctx["cap_unit_mw"]
    bus_country = ctx["bus_country"]
    peak_load_cn_bus = ctx["peak_load_cn_bus"]
    bus_by_country = ctx["bus_by_country"]
    fr_req = ctx["fr_req"]
    ac_fmax = ctx["ac_fmax"]
    ac_npar = ctx["ac_npar"]
    ac_ends = ctx["ac_ends"]
    dc_pmax = ctx["dc_pmax"]
    dc_poles = ctx["dc_poles"]
    dc_ends = ctx["dc_ends"]
    exact_single_line_outage = bool(ctx.get("exact_single_line_outage", False))
    big_m_flow_factor = float(
        subproblem_bundle.get("big_m_flow_factor", ctx.get("big_m_flow_factor", DEFAULT_BIG_M_FLOW_FACTOR))
    )
    cons = subproblem_bundle["constraints"]

    beta_group: dict[str, float] = {}
    for g in groups:
        coeff = float(cap_unit_mw[g])
        beta = coeff * float(cons["group_cap"][str(g)].Pi)
        if beta != 0.0 and np.isfinite(beta):
            beta_group[g] = beta

    beta_country_export_allowed: dict[str, float] = {}
    cut_year = int(subproblem_bundle["year"])
    cut_week = int(subproblem_bundle["week"])
    for export_zone in balance_zones:
        source_countries = balance_zone_sources[export_zone]
        beta = 0.0
        if export_zone in cons.get("country_net_export_guard", {}):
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
            beta += float(export_bound) * float(cons["country_net_export_guard"][export_zone].Pi)
        if export_zone in cons.get("country_shortage_export_guard", {}):
            shortage_bound = _zone_shortage_guard_bound(
                source_countries=source_countries,
                peak_load_cn_bus=peak_load_cn_bus,
                bus_by_country=bus_by_country,
                fr_req=fr_req,
                year=cut_year,
                week=cut_week,
            )
            beta += -float(shortage_bound) * float(
                cons["country_shortage_export_guard"][export_zone].Pi
            )
        if beta != 0.0 and np.isfinite(beta):
            beta_country_export_allowed[export_zone] = beta

    beta_m_corr: dict[str, float] = {}
    for l in ac_corr:
        single = float(ac_fmax[l]) / max(1, int(ac_npar[l]))
        beta = -single * (float(cons["ac_cap_pos"][l].Pi) + float(cons["ac_cap_neg"][l].Pi))
        if exact_single_line_outage and int(ac_npar[l]) <= 1:
            full_cap = float(ac_fmax[l])
            big_m = _ac_ohm_big_m(flow_capacity=full_cap, big_m_flow_factor=big_m_flow_factor)
            ohm_pos = cons.get("ac_ohm_pos", {}).get(l)
            ohm_neg = cons.get("ac_ohm_neg", {}).get(l)
            if ohm_pos is not None:
                beta += big_m * float(ohm_pos.Pi)
            if ohm_neg is not None:
                beta += big_m * float(ohm_neg.Pi)
        if beta != 0.0 and np.isfinite(beta):
            beta_m_corr[l] = beta

    beta_m_dc: dict[str, float] = {}
    for k in dc_links:
        single = float(dc_pmax[k]) / max(1, int(dc_poles[k]))
        beta = -single * (float(cons["dc_cap_pos"][k].Pi) + float(cons["dc_cap_neg"][k].Pi))
        if beta != 0.0 and np.isfinite(beta):
            beta_m_dc[k] = beta

    objective_value = float(subproblem_bundle["objective_value"])
    current_value = 0.0
    current_value += sum(float(beta_group.get(g, 0.0)) * float(week_state["group_avail_units"].get(g, 0.0)) for g in groups)
    current_value += sum(
        float(beta_country_export_allowed.get(zone, 0.0))
        * float(week_state.get("country_export_allowed", {}).get((cut_year, zone), 0.0))
        for zone in balance_zones
    )
    current_value += sum(float(beta_m_corr.get(l, 0.0)) * float(week_state["m_corr"].get(l, 0.0)) for l in ac_corr)
    current_value += sum(float(beta_m_dc.get(k, 0.0)) * float(week_state["m_dc"].get(k, 0.0)) for k in dc_links)
    alpha = objective_value - current_value

    return {
        "alpha": float(alpha),
        "beta_group": beta_group,
        "beta_country_export_allowed": beta_country_export_allowed,
        "beta_m_corr": beta_m_corr,
        "beta_m_dc": beta_m_dc,
        "objective_value": objective_value,
        "cut_type": str(subproblem_bundle.get("objective_kind", "ens")),
        "year": int(subproblem_bundle["year"]),
        "week": int(subproblem_bundle["week"]),
        "big_m_flow_factor": big_m_flow_factor,
        "subproblem_big_m_retry_count": int(subproblem_bundle.get("subproblem_big_m_retry_count", 0)),
    }


def _blend_benders_cut_data(
    *,
    current: dict[str, Any],
    previous: dict[str, Any],
    current_weight: float,
) -> dict[str, Any]:
    """Convexly combine two valid affine estimators for dual stabilization."""
    weight = min(1.0, max(0.0, float(current_weight)))
    if (
        str(current.get("cut_type")) != str(previous.get("cut_type"))
        or int(current["year"]) != int(previous["year"])
        or int(current["week"]) != int(previous["week"])
    ):
        return dict(current)

    def _blend_map(name: str) -> dict[Any, float]:
        current_map = current.get(name, {})
        previous_map = previous.get(name, {})
        blended = {
            key: weight * float(current_map.get(key, 0.0))
            + (1.0 - weight) * float(previous_map.get(key, 0.0))
            for key in set(current_map) | set(previous_map)
        }
        return {key: value for key, value in blended.items() if value != 0.0 and np.isfinite(value)}

    out = dict(current)
    out["alpha"] = weight * float(current["alpha"]) + (1.0 - weight) * float(previous["alpha"])
    for name in (
        "beta_group",
        "beta_country_export_allowed",
        "beta_m_corr",
        "beta_m_dc",
    ):
        out[name] = _blend_map(name)
    out["dual_stabilized"] = True
    out["dual_stabilization_weight"] = weight
    return out


def _benders_cut_value_at_week_state(
    *,
    cut_data: dict[str, Any],
    week_state: dict[str, Any],
) -> float:
    value = float(cut_data["alpha"])
    value += sum(
        float(beta) * float(week_state["group_avail_units"].get(g, 0.0))
        for g, beta in cut_data.get("beta_group", {}).items()
    )
    cut_year = int(cut_data["year"])
    value += sum(
        float(beta) * float(week_state.get("country_export_allowed", {}).get((cut_year, c), 0.0))
        for c, beta in cut_data.get("beta_country_export_allowed", {}).items()
    )
    value += sum(
        float(beta) * float(week_state.get("m_corr", {}).get(l, 0.0))
        for l, beta in cut_data.get("beta_m_corr", {}).items()
    )
    value += sum(
        float(beta) * float(week_state.get("m_dc", {}).get(k, 0.0))
        for k, beta in cut_data.get("beta_m_dc", {}).items()
    )
    return float(value)


def _add_benders_optimality_cut(
    *,
    master_bundle: dict[str, Any],
    cut_data: dict[str, Any],
    iteration: int,
) -> gp.Constr:
    """Add a weekly recourse or feasibility cut to the active Benders master."""
    m = master_bundle["m"]
    expr = _benders_cut_expression(master_bundle=master_bundle, cut_data=cut_data)
    eta = master_bundle["eta"]
    y = int(cut_data["year"])
    w = int(cut_data["week"])
    cut_type = str(cut_data.get("cut_type", "ens"))
    if cut_type == "feasibility":
        constr = m.addConstr(expr <= 0.0, name=f"c_benders_feas_{iteration}_{y}_{w}")
    elif cut_type == "ens":
        constr = m.addConstr(eta[y, w] >= expr, name=f"c_benders_opt_{iteration}_{y}_{w}")
    else:
        raise ValueError(f"Unsupported Benders cut type: {cut_type}")
    master_bundle.setdefault("benders_cut_pool", []).append(
        {
            "constr": constr,
            "cut_data": dict(cut_data),
            "iteration_added": int(iteration),
            "inactive_age": 0,
            "cut_type": cut_type,
            "aggregate": False,
        }
    )
    return constr


def _benders_cut_expression(
    *,
    master_bundle: dict[str, Any],
    cut_data: dict[str, Any],
) -> gp.LinExpr:
    """Return the affine dual estimator represented by one cut record."""
    a_group = master_bundle["a_group"]
    country_export_allowed = master_bundle.get("country_export_allowed")
    m_corr = master_bundle["m_corr"]
    m_dc = master_bundle["m_dc"]
    y = int(cut_data["year"])
    w = int(cut_data["week"])
    expr = gp.LinExpr(float(cut_data["alpha"]))
    for g, beta in cut_data["beta_group"].items():
        expr += float(beta) * a_group[g, w]
    if country_export_allowed is not None:
        for c, beta in cut_data.get("beta_country_export_allowed", {}).items():
            expr += float(beta) * country_export_allowed[y, c, w]
    for l, beta in cut_data["beta_m_corr"].items():
        expr += float(beta) * m_corr[l, w]
    for k, beta in cut_data["beta_m_dc"].items():
        expr += float(beta) * m_dc[k, w]
    return expr


def _add_benders_weekly_aggregate_cut(
    *,
    master_bundle: dict[str, Any],
    cut_data_by_year: list[dict[str, Any]],
    weather_weight: dict[int, float],
    iteration: int,
    cut_type: Literal["ens", "feasibility"],
    label: str = "raw",
) -> gp.Constr:
    """Add a weather-weighted weekly multi-cut to the active master."""
    if not cut_data_by_year:
        raise ValueError("A weekly aggregate cut requires at least one scenario cut.")
    weeks = {int(item["week"]) for item in cut_data_by_year}
    if len(weeks) != 1:
        raise ValueError("Weekly aggregate cuts cannot mix weeks.")
    week = next(iter(weeks))
    rhs = gp.LinExpr(0.0)
    for cut_data in cut_data_by_year:
        year = int(cut_data["year"])
        rhs += float(weather_weight[year]) * _benders_cut_expression(
            master_bundle=master_bundle,
            cut_data=cut_data,
        )
    m = master_bundle["m"]
    if cut_type == "ens":
        lhs = gp.quicksum(
            float(weather_weight[int(cut_data["year"])])
            * master_bundle["eta"][int(cut_data["year"]), week]
            for cut_data in cut_data_by_year
        )
        constr = m.addConstr(lhs >= rhs, name=f"c_benders_weekly_opt_{label}_{iteration}_{week}")
    elif cut_type == "feasibility":
        constr = m.addConstr(rhs <= 0.0, name=f"c_benders_weekly_feas_{label}_{iteration}_{week}")
    else:
        raise ValueError(f"Unsupported aggregate Benders cut type: {cut_type}")
    master_bundle.setdefault("benders_cut_pool", []).append(
        {
            "constr": constr,
            "iteration_added": int(iteration),
            "inactive_age": 0,
            "cut_type": str(cut_type),
            "aggregate": True,
        }
    )
    return constr


def _age_benders_cut_pool(
    *,
    master_bundle: dict[str, Any],
    max_inactive_age: int | None,
    active_tolerance: float,
    current_iteration: int | None = None,
    week_states: dict[int, dict[str, Any]] | None = None,
    eta_values: dict[tuple[int, int], float] | None = None,
) -> int:
    """Remove old inactive individual optimality cuts; retain structural cuts."""
    if max_inactive_age is None or int(max_inactive_age) <= 0:
        return 0
    m = master_bundle["m"]
    retained: list[dict[str, Any]] = []
    removed = 0
    for record in master_bundle.get("benders_cut_pool", []):
        constr = record["constr"]
        protected = bool(record.get("aggregate")) or str(record.get("cut_type")) == "feasibility"
        if protected:
            retained.append(record)
            continue
        if current_iteration is not None and int(record.get("iteration_added", -1)) >= int(current_iteration):
            retained.append(record)
            continue
        cut_data = record.get("cut_data")
        if cut_data is not None and week_states is not None and eta_values is not None:
            year = int(cut_data["year"])
            week = int(cut_data["week"])
            cut_value = _benders_cut_value_at_week_state(
                cut_data=cut_data,
                week_state=week_states[week],
            )
            inactive = (
                float(eta_values[(year, week)]) - float(cut_value)
                > float(active_tolerance)
            )
        else:
            try:
                inactive = float(constr.Slack) > float(active_tolerance)
            except (AttributeError, gp.GurobiError):
                inactive = False
        record["inactive_age"] = int(record.get("inactive_age", 0)) + 1 if inactive else 0
        if int(record["inactive_age"]) > int(max_inactive_age):
            m.remove(constr)
            removed += 1
        else:
            retained.append(record)
    if removed:
        master_bundle["benders_cut_pool"] = retained
        m.update()
    return removed


def _solve_benders_week_block(
    *,
    week: int,
    week_state: dict[str, Any],
    years: list[int],
    ref_year: int,
) -> dict[str, Any]:
    if worker_state._BENDERS_WORKER_SUBPROBLEM_CTX is None:
        raise RuntimeError("Benders worker context is not initialized.")
    sub_ctx = worker_state._BENDERS_WORKER_SUBPROBLEM_CTX
    objective_kind: Literal["ens", "feasibility"] = (
        "ens" if bool(sub_ctx.get("allow_ens", True)) and bool(sub_ctx.get("include_f2", True)) else "feasibility"
    )
    results: list[dict[str, Any]] = []
    cached_years = {
        int(key[1])
        for key in worker_state._BENDERS_WORKER_SUBPROBLEM_CACHE
        if len(key) >= 3 and int(key[2]) == int(week)
    }
    ordered_years = sorted((int(year) for year in years), key=lambda year: (year not in cached_years, year))
    for year in ordered_years:
        phase_one_bundle = _solve_weekly_dispatch_subproblem_lp(
            ctx=sub_ctx,
            week_state=week_state,
            year=int(year),
            week=int(week),
            ref_year=ref_year,
            objective_kind="feasibility",
        )
        feasibility_tolerance = float(
            sub_ctx.get("benders_feasibility_tolerance", DEFAULT_BENDERS_FEASIBILITY_TOLERANCE)
        )
        phase_one_metrics = {
            "objective_value": float(phase_one_bundle["objective_value"]),
            "feasibility_slack_value": float(phase_one_bundle.get("feasibility_slack_value", 0.0)),
            "balance_feasibility_slack_value": float(phase_one_bundle.get("balance_feasibility_slack_value", 0.0)),
        }
        if objective_kind == "ens" and phase_one_metrics["objective_value"] <= feasibility_tolerance:
            solved_bundle = _solve_weekly_dispatch_subproblem_lp(
                ctx=sub_ctx,
                week_state=week_state,
                year=int(year),
                week=int(week),
                ref_year=ref_year,
                objective_kind="ens",
            )
        else:
            solved_bundle = phase_one_bundle
        solved_ctx = solved_bundle.get("effective_ctx", sub_ctx)
        cut_data = _derive_benders_optimality_cut(
            ctx=solved_ctx,
            week_state=week_state,
            subproblem_bundle=solved_bundle,
        )
        stabilized_cut_data = None
        if bool(sub_ctx.get("benders_dual_stabilization", True)):
            cache_key = (str(cut_data.get("cut_type", objective_kind)), int(year), int(week))
            previous_cut = worker_state._BENDERS_WORKER_STABILIZED_CUT_CACHE.get(cache_key)
            if previous_cut is not None:
                stabilized_cut_data = _blend_benders_cut_data(
                    current=cut_data,
                    previous=previous_cut,
                    current_weight=float(sub_ctx.get("benders_dual_stabilization_weight", 0.7)),
                )
            worker_state._BENDERS_WORKER_STABILIZED_CUT_CACHE[cache_key] = (
                stabilized_cut_data if stabilized_cut_data is not None else cut_data
            )
        stabilized_cut_value = (
            _benders_cut_value_at_week_state(cut_data=stabilized_cut_data, week_state=week_state)
            if stabilized_cut_data is not None
            else None
        )
        results.append(
            {
                "year": int(year),
                "week": int(week),
                "cut_type": str(cut_data.get("cut_type", objective_kind)),
                "objective_value": float(solved_bundle["objective_value"]),
                "ens_value": float(solved_bundle["ens_value"]),
                "feasibility_slack_value": phase_one_metrics["feasibility_slack_value"],
                "balance_feasibility_slack_value": phase_one_metrics["balance_feasibility_slack_value"],
                "big_m_flow_factor": float(
                    solved_bundle.get("big_m_flow_factor", sub_ctx.get("big_m_flow_factor", DEFAULT_BIG_M_FLOW_FACTOR))
                ),
                "subproblem_big_m_retry_count": int(solved_bundle.get("subproblem_big_m_retry_count", 0)),
                "cut_data": cut_data,
                "stabilized_cut_data": stabilized_cut_data,
                "stabilized_cut_value": stabilized_cut_value,
            }
        )
    return {"week": int(week), "results": results}


def _solve_benders_subproblems(
    *,
    ctx: dict[str, Any],
    master_bundle: dict[str, Any],
    years: list[int],
    weeks: list[int],
    ref_year: int,
    executor: ProcessPoolExecutor | None,
    week_states: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Dispatch each master week over the selected scenarios and collect results in week order."""
    if week_states is None:
        week_states = {
            int(week): _extract_master_week_state(ctx=ctx, week=int(week), mdl=master_bundle)
            for week in weeks
        }
    if executor is None:
        return [
            _solve_benders_week_block(
                week=int(week),
                week_state=week_states[int(week)],
                years=years,
                ref_year=ref_year,
            )
            for week in weeks
        ]

    futures = {
        executor.submit(
            _solve_benders_week_block,
            week=int(week),
            week_state=week_states[int(week)],
            years=years,
            ref_year=ref_year,
        ): int(week)
        for week in weeks
    }
    results: list[dict[str, Any]] = []
    for future in as_completed(futures):
        results.append(future.result())
    return sorted(results, key=lambda item: int(item["week"]))


def _select_benders_cuts(
    *,
    candidate_rows: list[dict[str, Any]],
    cut_tolerance: float,
    top_k_cuts: int | None,
    hard_violation_tol: float | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select violated cuts by tolerance and budget and retain the candidate diagnostics."""
    def _row_tolerance(row: dict[str, Any]) -> float:
        return float(row.get("cut_tolerance", cut_tolerance))

    violated = [row for row in candidate_rows if float(row["violation"]) > _row_tolerance(row)]
    if not violated:
        annotated_rows = []
        for row in candidate_rows:
            annotated = dict(row)
            annotated["selected"] = 0
            annotated["selection_reason"] = "not_violated"
            annotated["selection_rank"] = np.nan
            annotated_rows.append(annotated)
        return [], annotated_rows

    if top_k_cuts is None or int(top_k_cuts) <= 0:
        selected_keys = {(str(row.get("cut_type", "ens")), int(row["year"]), int(row["week"])) for row in violated}
    else:
        hard_selected_keys: set[tuple[str, int, int]] = {
            (str(row.get("cut_type", "ens")), int(row["year"]), int(row["week"]))
            for row in violated
            if str(row.get("cut_type", "ens")) == "feasibility"
        }
        if hard_violation_tol is not None and float(hard_violation_tol) > float(cut_tolerance):
            for row in violated:
                if float(row["violation"]) >= float(hard_violation_tol):
                    hard_selected_keys.add((str(row.get("cut_type", "ens")), int(row["year"]), int(row["week"])))

        remaining = [
            row for row in violated
            if (str(row.get("cut_type", "ens")), int(row["year"]), int(row["week"])) not in hard_selected_keys
        ]
        remaining = sorted(
            remaining,
            key=lambda row: (
                float(row["weighted_violation"]),
                float(row["violation"]),
                -int(row["week"]),
                -int(row["year"]),
            ),
            reverse=True,
        )
        remaining_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in remaining:
            remaining_by_type[str(row.get("cut_type", "ens"))].append(row)
        hard_count_by_type: dict[str, int] = defaultdict(int)
        for cut_type, _, _ in hard_selected_keys:
            hard_count_by_type[str(cut_type)] += 1
        top_keys: set[tuple[str, int, int]] = set()
        for cut_type, rows_for_type in remaining_by_type.items():
            n_remaining = max(0, int(top_k_cuts) - int(hard_count_by_type.get(cut_type, 0)))
            top_keys.update(
                (str(row.get("cut_type", "ens")), int(row["year"]), int(row["week"]))
                for row in rows_for_type[:n_remaining]
            )
        selected_keys = hard_selected_keys | top_keys

    selected_rows: list[dict[str, Any]] = []
    annotated_rows: list[dict[str, Any]] = []
    selected_order = {
        (str(row.get("cut_type", "ens")), int(row["year"]), int(row["week"])): idx + 1
        for idx, row in enumerate(
            sorted(
                [
                    row for row in violated
                    if (str(row.get("cut_type", "ens")), int(row["year"]), int(row["week"])) in selected_keys
                ],
                key=lambda row: (float(row["weighted_violation"]), float(row["violation"])),
                reverse=True,
            )
        )
    }

    for row in candidate_rows:
        key = (str(row.get("cut_type", "ens")), int(row["year"]), int(row["week"]))
        selected = key in selected_keys
        reason = "not_violated"
        if float(row["violation"]) > _row_tolerance(row):
            reason = "discarded"
        if selected:
            selected_rows.append(row)
            if hard_violation_tol is not None and float(hard_violation_tol) > float(cut_tolerance) and float(row["violation"]) >= float(hard_violation_tol):
                reason = "hard_violation"
            else:
                reason = "top_k"
        annotated = dict(row)
        annotated["selected"] = int(selected)
        annotated["selection_reason"] = reason
        annotated["selection_rank"] = int(selected_order[key]) if selected else np.nan
        annotated_rows.append(annotated)

    selected_rows = sorted(
        selected_rows,
        key=lambda row: (float(row["weighted_violation"]), float(row["violation"])),
        reverse=True,
    )
    return selected_rows, annotated_rows


def _extract_benders_stabilization_center(
    *,
    ctx: dict[str, Any],
    master_bundle: dict[str, Any],
) -> dict[str, dict[Any, float]]:
    weeks = ctx["weeks"]
    groups = ctx["groups"]
    ac_corr = ctx["ac_corr"]
    dc_links = ctx["dc_links"]
    mv = master_bundle["maintenance_vars"]
    y_group_long_var = mv.get("y_group_long")
    center = {
        "y_group_std": {(g, w): float(round(mv["y_group_std"][g, w].X)) for g in groups for w in weeks},
        "s_corr": {(l, w): float(round(mv["s_corr"][l, w].X)) for l in ac_corr for w in weeks},
        "s_dc": {(k, w): float(round(mv["s_dc"][k, w].X)) for k in dc_links for w in weeks},
    }
    if y_group_long_var is not None:
        center["y_group_long"] = {(g, w): float(round(y_group_long_var[g, w].X)) for g in groups for w in weeks}
    return center


def _benders_incumbent_improved(
    *,
    previous_best_lower: float,
    candidate_lower: float,
    improvement_tol: float,
) -> bool:
    if not np.isfinite(previous_best_lower):
        return True
    threshold = float(improvement_tol) * max(1.0, abs(float(previous_best_lower)))
    return float(candidate_lower) > float(previous_best_lower) + threshold


def _ensure_benders_trust_region(
    *,
    ctx: dict[str, Any],
    master_bundle: dict[str, Any],
    center_state: dict[str, dict[Any, float]],
    trust_radius: float,
) -> dict[str, Any]:
    m = master_bundle["m"]
    mv = master_bundle["maintenance_vars"]
    groups = ctx["groups"]
    weeks = ctx["weeks"]
    ac_corr = ctx["ac_corr"]
    dc_links = ctx["dc_links"]
    cap_unit_mw = ctx["cap_unit_mw"]
    ac_fmax = ctx["ac_fmax"]
    ac_npar = ctx["ac_npar"]
    dc_pmax = ctx["dc_pmax"]
    dc_poles = ctx["dc_poles"]

    stabilization = master_bundle.get("stabilization")
    if stabilization is None:
        section_vars = {
            "y_group_std": mv["y_group_std"],
            "s_corr": mv["s_corr"],
            "s_dc": mv["s_dc"],
        }
        weights = {
            "y_group_std": {(g, w): float(cap_unit_mw[g]) for g in groups for w in weeks},
            "s_corr": {
                (l, w): float(ac_fmax[l]) / max(1, int(ac_npar[l]))
                for l in ac_corr for w in weeks
            },
            "s_dc": {
                (k, w): float(dc_pmax[k]) / max(1, int(dc_poles[k]))
                for k in dc_links for w in weeks
            },
        }
        if mv.get("y_group_long") is not None:
            section_vars["y_group_long"] = mv["y_group_long"]
            weights["y_group_long"] = {(g, w): float(cap_unit_mw[g]) for g in groups for w in weeks}

        dev_vars: dict[str, gp.tupledict] = {}
        center_pos_cons: dict[str, dict[Any, gp.Constr]] = {}
        center_neg_cons: dict[str, dict[Any, gp.Constr]] = {}
        radius_expr = gp.LinExpr()
        max_radius = 0.0

        for section, container in section_vars.items():
            keys = list(center_state.get(section, {}).keys())
            dev_vars[section] = m.addVars(keys, lb=0.0, name=f"stab_dev_{section}")
            center_pos_cons[section] = {}
            center_neg_cons[section] = {}
            for key in keys:
                center_val = float(center_state[section][key])
                center_pos_cons[section][key] = m.addConstr(
                    dev_vars[section][key] + container[key] >= center_val,
                    name=f"c_stab_pos_{section}_{'_'.join(map(str, key if isinstance(key, tuple) else (key,)))}",
                )
                center_neg_cons[section][key] = m.addConstr(
                    dev_vars[section][key] - container[key] >= -center_val,
                    name=f"c_stab_neg_{section}_{'_'.join(map(str, key if isinstance(key, tuple) else (key,)))}",
                )
                weight = float(weights[section][key])
                radius_expr += weight * dev_vars[section][key]
                max_radius += weight * max(float(container[key].UB), abs(float(center_val)))

        radius_constr = m.addConstr(radius_expr <= float(trust_radius), name="c_benders_trust_radius")
        stabilization = {
            "dev_vars": dev_vars,
            "center_pos_cons": center_pos_cons,
            "center_neg_cons": center_neg_cons,
            "radius_constr": radius_constr,
            "center_state": center_state,
            "radius": float(trust_radius),
            "max_radius_relax": max(float(max_radius), 1e6),
        }
        master_bundle["stabilization"] = stabilization
    else:
        for section, values in center_state.items():
            for key, center_val in values.items():
                stabilization["center_pos_cons"][section][key].RHS = float(center_val)
                stabilization["center_neg_cons"][section][key].RHS = -float(center_val)

    stabilization["radius_constr"].RHS = float(trust_radius)
    stabilization["center_state"] = center_state
    stabilization["radius"] = float(trust_radius)
    m.update()
    return stabilization


def _disable_benders_trust_region(*, master_bundle: dict[str, Any]) -> None:
    stabilization = master_bundle.get("stabilization")
    if stabilization is None:
        return
    stabilization["radius_constr"].RHS = float(stabilization.get("max_radius_relax", 1e9))
    master_bundle["m"].update()


def _update_benders_trust_radius(
    *,
    current_radius: float,
    min_radius: float,
    max_radius: float,
    expand_factor: float,
    shrink_factor: float,
    improved_upper: bool,
    cuts_added: int,
) -> float:
    radius = float(current_radius)
    if improved_upper:
        radius *= float(expand_factor)
    elif int(cuts_added) > 0:
        radius *= float(shrink_factor)
    return min(float(max_radius), max(float(min_radius), radius))


def _extract_fixed_master_solution(
    *,
    ctx: dict[str, Any],
    master_bundle: dict[str, Any],
) -> dict[str, dict[Any, float]]:
    """Snapshot the weekly first-stage decisions for dispatch evaluation and result export."""
    weeks = ctx["weeks"]
    countries = ctx["countries"]
    balance_zones = ctx["balance_zones"]
    groups = ctx["groups"]
    ac_corr = ctx["ac_corr"]
    dc_links = ctx["dc_links"]
    mv = master_bundle["maintenance_vars"]
    dv = master_bundle["dispatch_vars"]
    country_export_allowed_var = dv.get("country_export_allowed")
    y_group_long_var = mv.get("y_group_long")
    n_long_var = mv.get("n_long")
    state = {
        "a_group": {(g, w): float(round(mv["a_group"][g, w].X)) for g in groups for w in weeks},
        "y_group_std": {(g, w): float(round(mv["y_group_std"][g, w].X)) for g in groups for w in weeks},
        "y_group_long": (
            {(g, w): float(round(y_group_long_var[g, w].X)) for g in groups for w in weeks}
            if y_group_long_var is not None
            else {(g, w): 0.0 for g in groups for w in weeks}
        ),
        "n_long": (
            {g: float(round(n_long_var[g].X)) for g in groups}
            if n_long_var is not None
            else {g: 0.0 for g in groups}
        ),
        "m_corr": {(l, w): float(round(mv["m_corr"][l, w].X)) for l in ac_corr for w in weeks},
        "s_corr": {(l, w): float(round(mv["s_corr"][l, w].X)) for l in ac_corr for w in weeks},
        "m_dc": {(k, w): float(round(mv["m_dc"][k, w].X)) for k in dc_links for w in weeks},
        "s_dc": {(k, w): float(round(mv["s_dc"][k, w].X)) for k in dc_links for w in weeks},
    }
    if country_export_allowed_var is not None:
        state["country_export_allowed"] = {
            (y, zone, w): float(round(country_export_allowed_var[y, zone, w].X))
            for y in ctx["years"]
            for zone in balance_zones
            for w in weeks
        }
    if "slack_rev_plant" in dv:
        state["slack_rev_plant"] = {(c, w): float(dv["slack_rev_plant"][c, w].X) for c in countries for w in weeks}
    if "slack_country_self_supply" in dv:
        state["slack_country_self_supply"] = {
            (c, w): float(dv["slack_country_self_supply"][c, w].X)
            for c in countries
            for w in weeks
        }
    return state


# The export guard decides per scenario, zone and week whether a zone may export
# or may shed load. It is an operating decision: the decomposition keeps its
# binaries in the master only so that the weekly subproblems stay LPs.
EXPORT_GUARD_STATE_KEY = "country_export_allowed"


def _maintenance_plan_state(state: dict[str, dict[Any, float]]) -> dict[str, dict[Any, float]]:
    """A master state without the export guard, for the final evaluation of the plan.

    The evaluation then chooses the guard itself, as the evaluations of the
    heuristic and the TMS local search do. A guard that the master left
    suboptimal would otherwise raise the reported cost of the plan.
    """
    return {name: values for name, values in state.items() if name != EXPORT_GUARD_STATE_KEY}


def _state_with_evaluated_export_guard(
    state: dict[str, dict[Any, float]],
    evaluation_result: dict[str, Any],
) -> dict[str, dict[Any, float]]:
    """``state`` with the guard the final evaluation chose.

    The N-1 and exact-topology checks fix the guard from this state, so they
    see the same operating decisions as the evaluation. Without a solution the
    master's values stay.
    """
    model = evaluation_result.get("gurobi_model")
    guard = (evaluation_result.get("base_model") or {}).get("dispatch_vars", {}).get(EXPORT_GUARD_STATE_KEY)
    if model is None or guard is None or _result_sol_count(evaluation_result) <= 0:
        return state
    values = model.getAttr("X", guard)
    return {**state, EXPORT_GUARD_STATE_KEY: {key: float(round(value)) for key, value in values.items()}}


def _finite_mip_start_value(var: gp.Var) -> float | None:
    try:
        value = float(var.Start)
    except (AttributeError, gp.GurobiError, TypeError, ValueError):
        return None
    if not np.isfinite(value) or abs(value) >= 0.5 * float(GRB.UNDEFINED):
        return None
    return value


def _solve_benders_heuristic_start_state(
    *,
    ctx: dict[str, Any],
    master_bundle: dict[str, Any],
) -> dict[str, dict[Any, float]] | None:
    """Complete and validate a heuristic maintenance MIP start in the master."""
    m = master_bundle["m"]
    maintenance_vars = master_bundle["maintenance_vars"]
    variables_to_fix: list[tuple[gp.Var, float]] = []
    for container in maintenance_vars.values():
        if container is None:
            continue
        for var in container.values():
            if abs(float(var.LB) - float(var.UB)) <= 1.0e-12:
                variables_to_fix.append((var, float(var.LB)))
                continue
            start_value = _finite_mip_start_value(var)
            if start_value is None or _start_outside_bounds(var, start_value):
                return None
            variables_to_fix.append((var, float(start_value)))

    saved_bounds = [(var, float(var.LB), float(var.UB)) for var, _ in variables_to_fix]
    eta = master_bundle["eta"]
    saved_eta_bounds = [(var, float(var.LB), float(var.UB)) for var in eta.values()]
    saved_objective = m.getObjective()
    saved_sense = int(m.ModelSense)
    saved_output_flag = int(m.Params.OutputFlag)
    saved_time_limit = float(m.Params.TimeLimit)
    saved_mip_gap = float(m.Params.MIPGap)
    state = None
    try:
        for var, value in variables_to_fix:
            var.LB = value
            var.UB = value
        for var in eta.values():
            var.LB = 0.0
            var.UB = 0.0
        m.setObjective(gp.LinExpr(0.0), GRB.MINIMIZE)
        m.Params.OutputFlag = 0
        m.Params.TimeLimit = min(saved_time_limit, 300.0)
        m.Params.MIPGap = min(saved_mip_gap, 1.0e-3)
        m.optimize()
        if int(getattr(m, "SolCount", 0)) > 0:
            state = _extract_fixed_master_solution(ctx=ctx, master_bundle=master_bundle)
    finally:
        for var, lb, ub in saved_bounds:
            var.LB = lb
            var.UB = ub
        for var, lb, ub in saved_eta_bounds:
            var.LB = lb
            var.UB = ub
        m.setObjective(saved_objective, saved_sense)
        m.Params.OutputFlag = saved_output_flag
        m.Params.TimeLimit = saved_time_limit
        m.Params.MIPGap = saved_mip_gap
        m.update()

    if state is None:
        m.reset()
        return None

    var_sources: dict[str, Any] = {
        **maintenance_vars,
        "country_export_allowed": master_bundle.get("country_export_allowed"),
        "slack_country_self_supply": master_bundle.get("slack_country_self_supply"),
    }
    for section, values in state.items():
        container = var_sources.get(section)
        if container is None:
            continue
        for key, value in values.items():
            container[key].Start = float(value)
    return state


def _benders_evaluated_objective_values(
    *,
    ctx: dict[str, Any],
    master_bundle: dict[str, Any],
    recourse_total: float,
    include_f2: bool,
    fixed_state: dict[str, dict[Any, float]] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Evaluate all master objectives with exact recourse values at one state."""
    countries = ctx["countries"]
    weeks = ctx["weeks"]
    if fixed_state is not None:
        self_supply_metrics = _country_self_supply_slack_fixed_state_metrics(
            ctx=ctx,
            fixed_state=fixed_state,
        )
        line_metrics = _line_capacity_margin_fixed_state_metrics(
            ctx=ctx,
            fixed_state=fixed_state,
        )
        inertia_metrics = _inertia_availability_fixed_state_metrics(
            ctx=ctx,
            fixed_state=fixed_state,
        )
    else:
        self_supply_metrics = _country_self_supply_slack_solution_metrics(
            slack_country_self_supply=master_bundle.get("slack_country_self_supply"),
            load_exp=ctx["load_exp"],
            omega=ctx["omega"],
            countries=countries,
            weeks=weeks,
        )
        line_metrics = _line_capacity_margin_solution_metrics(
            weeks=weeks,
            ac_corr=ctx["ac_corr"],
            ac_fmax=ctx["ac_fmax"],
            ac_npar=ctx["ac_npar"],
            m_corr=master_bundle["m_corr"],
            dc_links=ctx["dc_links"],
            dc_pmax=ctx["dc_pmax"],
            dc_poles=ctx["dc_poles"],
            m_dc=master_bundle["m_dc"],
        )
        inertia_metrics = _inertia_availability_solution_metrics(
            weeks=weeks,
            groups=ctx["groups"],
            n_units=ctx["n_units"],
            cap_unit_mw=ctx["cap_unit_mw"],
            group_inertia_h=ctx.get("group_inertia_h", {}),
            group_inertia_loading_factor=ctx.get("group_inertia_loading_factor", {}),
            a_group=master_bundle["a_group"],
        )
    values = {
        "line_capacity_margin": float(line_metrics["z"]),
        "inertia_availability": float(inertia_metrics["z"]),
        "self_supply_slack": float(self_supply_metrics["rel"]),
        "self_supply_slack_power": float(self_supply_metrics["total"]),
    }
    # With the cost recourse the weekly estimators hold money, not ENS, so the
    # ENS-based objectives cannot be evaluated from the recourse total.
    cost_recourse = str(ctx.get("recourse_objective", "ens")) == "system_cost"
    scarcity_total = float(recourse_total) if bool(include_f2) and not cost_recourse else 0.0
    if ctx.get("europe_gross_reserve"):
        if fixed_state is not None:
            reliability_values = _europe_reliability_from_fixed_state(ctx=ctx, fixed_state=fixed_state)
            reliability_index = float(reliability_values["europe_reliability_index"])
        else:
            sys_res = master_bundle["sys_res"]
            reliability_index = sum(
                sum(float(sys_res[c, w].X) for c in countries)
                / float(ctx["europe_gross_reserve"][w])
                for w in weeks
            ) / float(max(1, len(weeks)))
        values["europe_reliability_index"] = float(reliability_index)
        if bool(include_f2) and not cost_recourse:
            total_load = _capacity_reserve_total_expected_load(
                load_exp=ctx["load_exp"],
                countries=countries,
                weeks=weeks,
            )
            values["europe_reliability_ens"] = (
                float(reliability_index)
                - float(ctx["capacity_reserve_slack_penalty_m"])
                * float(scarcity_total)
                / float(total_load)
            )
    if bool(include_f2) and cost_recourse:
        values["system_cost"] = float(recourse_total)
    elif bool(include_f2):
        values["ens"] = float(recourse_total)
        values["ens_self_supply"] = (
            float(scarcity_total)
            + float(ctx["country_self_supply_slack_penalty_m"])
            * float(self_supply_metrics["total"])
        )
    diagnostics = {
        "recourse_total": float(recourse_total),
        "country_self_supply_slack_total": float(self_supply_metrics["total"]),
        "country_self_supply_slack_rel": float(self_supply_metrics["rel"]),
    }
    return values, diagnostics


def _run_benders_root_lp_separation(
    *,
    ctx: dict[str, Any],
    master_bundle: dict[str, Any],
    ref_year: int,
    executor: ProcessPoolExecutor | None,
    max_iterations: int,
    cut_tolerance: float,
    feasibility_tolerance: float,
    top_k_cuts: int | None,
    hard_violation_tol: float | None,
    weekly_aggregate_cuts: bool,
) -> dict[str, Any]:
    """Separate Benders cuts at the LP-relaxed master before integer solves."""
    if int(max_iterations) <= 0:
        return {"iterations": 0, "cuts_added": 0, "upper_bound": float("inf")}
    m = master_bundle["m"]
    integer_vars = [var for var in m.getVars() if str(var.VType) != str(GRB.CONTINUOUS)]
    saved_types = [(var, str(var.VType)) for var in integer_vars]
    for var, _ in saved_types:
        var.VType = GRB.CONTINUOUS
    m.update()

    total_cuts = 0
    completed_iterations = 0
    root_upper = float("inf")
    try:
        for root_iteration in range(1, int(max_iterations) + 1):
            m.optimize()
            if int(getattr(m, "SolCount", 0)) <= 0:
                break
            completed_iterations = root_iteration
            if int(m.Status) == GRB.OPTIMAL and np.isfinite(_model_float_attr(m, "ObjVal")):
                root_upper = min(root_upper, float(m.ObjVal))
            week_results = _solve_benders_subproblems(
                ctx=ctx,
                master_bundle=master_bundle,
                years=ctx["years"],
                weeks=ctx["weeks"],
                ref_year=ref_year,
                executor=executor,
            )
            candidates: list[dict[str, Any]] = []
            for week_result in week_results:
                for result in week_result["results"]:
                    year = int(result["year"])
                    week = int(result["week"])
                    cut_type = str(result.get("cut_type", "ens"))
                    q_value = float(result["objective_value"])
                    eta_value = float(master_bundle["eta"][year, week].X)
                    violation = q_value if cut_type == "feasibility" else q_value - eta_value
                    candidates.append(
                        {
                            "cut_type": cut_type,
                            "year": year,
                            "week": week,
                            "subproblem_week": week,
                            "violation": float(violation),
                            "weighted_violation": float(_recourse_weights(ctx)[year]) * max(0.0, float(violation)),
                            "cut_tolerance": (
                                float(feasibility_tolerance) if cut_type == "feasibility" else float(cut_tolerance)
                            ),
                            "cut_data": result["cut_data"],
                        }
                    )

            iteration_cut_count = 0
            if bool(weekly_aggregate_cuts):
                by_week: dict[int, list[dict[str, Any]]] = defaultdict(list)
                for row in candidates:
                    if row["cut_type"] == "ens":
                        by_week[int(row["week"])].append(row)
                for week, rows in sorted(by_week.items()):
                    aggregate_violation = sum(
                        float(_recourse_weights(ctx)[int(row["year"])]) * float(row["violation"])
                        for row in rows
                    )
                    if aggregate_violation > float(cut_tolerance):
                        _add_benders_weekly_aggregate_cut(
                            master_bundle=master_bundle,
                            cut_data_by_year=[row["cut_data"] for row in rows],
                            weather_weight=_recourse_weights(ctx),
                            iteration=root_iteration,
                            cut_type="ens",
                            label="root",
                        )
                        iteration_cut_count += 1
            selected, _ = _select_benders_cuts(
                candidate_rows=candidates,
                cut_tolerance=cut_tolerance,
                top_k_cuts=top_k_cuts,
                hard_violation_tol=hard_violation_tol,
            )
            for row in selected:
                _add_benders_optimality_cut(
                    master_bundle=master_bundle,
                    cut_data=row["cut_data"],
                    iteration=-1_000_000 - root_iteration,
                )
                iteration_cut_count += 1
            total_cuts += iteration_cut_count
            m.update()
            if iteration_cut_count == 0:
                break
    finally:
        for var, vtype in saved_types:
            var.VType = vtype
        m.update()
        m.reset()
    return {
        "iterations": int(completed_iterations),
        "cuts_added": int(total_cuts),
        "upper_bound": float(root_upper),
    }


def _benders_callback_week_states(
    *,
    model: gp.Model,
    ctx: dict[str, Any],
    master_bundle: dict[str, Any],
) -> dict[int, dict[str, Any]]:
    """Read one MIPSOL callback incumbent into weekly subproblem states."""
    mv = master_bundle["maintenance_vars"]
    states: dict[int, dict[str, Any]] = {}
    for week in ctx["weeks"]:
        a_group_week = {
            str(g): float(model.cbGetSolution(mv["a_group"][g, week]))
            for g in ctx["groups"]
        }
        dv = master_bundle["dispatch_vars"]
        export_var = dv.get("country_export_allowed")
        export_week = (
            {
                (int(year), str(zone)): float(
                    model.cbGetSolution(export_var[year, zone, week])
                )
                for year in ctx["years"]
                for zone in ctx["balance_zones"]
            }
            if export_var is not None
            else {}
        )
        states[int(week)] = _extract_master_week_state(
            ctx=ctx,
            week=int(week),
            a_group_week=a_group_week,
            country_export_allowed_week=export_week,
            m_corr_week={
                str(line): float(model.cbGetSolution(mv["m_corr"][line, week]))
                for line in ctx["ac_corr"]
            },
            m_dc_week={
                str(link): float(model.cbGetSolution(mv["m_dc"][link, week]))
                for link in ctx["dc_links"]
            },
        )
    return states


def _solve_benders_week_states(
    *,
    week_states: dict[int, dict[str, Any]],
    years: list[int],
    ref_year: int,
    executor: ProcessPoolExecutor,
) -> list[dict[str, Any]]:
    futures = {
        executor.submit(
            _solve_benders_week_block,
            week=int(week),
            week_state=state,
            years=years,
            ref_year=ref_year,
        ): int(week)
        for week, state in week_states.items()
    }
    results = [future.result() for future in as_completed(futures)]
    return sorted(results, key=lambda item: int(item["week"]))


def _make_branch_and_benders_callback(
    *,
    ctx: dict[str, Any],
    master_bundle: dict[str, Any],
    ref_year: int,
    executor: ProcessPoolExecutor,
    cut_tolerance: float,
    feasibility_tolerance: float,
    top_k_cuts: int | None,
    hard_violation_tol: float | None,
    weekly_aggregate_cuts: bool,
    max_incumbents: int,
) -> tuple[Any, dict[str, Any]]:
    """Separate LP-duality Benders cuts at integer master incumbents.

    This is not the integer L-shaped method for integer recourse. The recourse
    here is continuous; the integer decisions reside in the master problem.
    """
    stats: dict[str, Any] = {
        "incumbents_seen": 0,
        "incumbents_separated": 0,
        "lazy_cuts_added": 0,
        "errors": [],
        "seen_signatures": set(),
    }

    def callback(model: gp.Model, where: int) -> None:
        if where != GRB.Callback.MIPSOL or stats["incumbents_separated"] >= int(max_incumbents):
            return
        stats["incumbents_seen"] += 1
        try:
            week_states = _benders_callback_week_states(model=model, ctx=ctx, master_bundle=master_bundle)
            signature = tuple(
                round(float(value), 8)
                for week in ctx["weeks"]
                for section in (
                    "group_avail_units",
                    "m_corr",
                    "m_dc",
                    "country_export_allowed",
                )
                for _, value in sorted(week_states[int(week)].get(section, {}).items(), key=lambda item: str(item[0]))
            )
            if signature in stats["seen_signatures"]:
                return
            stats["seen_signatures"].add(signature)
            stats["incumbents_separated"] += 1
            week_results = _solve_benders_week_states(
                week_states=week_states,
                years=ctx["years"],
                ref_year=ref_year,
                executor=executor,
            )
            candidates: list[dict[str, Any]] = []
            for week_result in week_results:
                for result in week_result["results"]:
                    year = int(result["year"])
                    week = int(result["week"])
                    cut_type = str(result.get("cut_type", "ens"))
                    cut_value = float(result["objective_value"])
                    eta_value = float(model.cbGetSolution(master_bundle["eta"][year, week]))
                    violation = cut_value if cut_type == "feasibility" else cut_value - eta_value
                    candidates.append(
                        {
                            "cut_type": cut_type,
                            "year": year,
                            "week": week,
                            "violation": float(violation),
                            "weighted_violation": float(_recourse_weights(ctx)[year]) * max(0.0, float(violation)),
                            "cut_tolerance": (
                                float(feasibility_tolerance) if cut_type == "feasibility" else float(cut_tolerance)
                            ),
                            "cut_data": result["cut_data"],
                        }
                    )

            if bool(weekly_aggregate_cuts):
                by_week: dict[int, list[dict[str, Any]]] = defaultdict(list)
                for row in candidates:
                    if row["cut_type"] == "ens":
                        by_week[int(row["week"])].append(row)
                for week, rows in by_week.items():
                    aggregate_violation = sum(
                        float(_recourse_weights(ctx)[int(row["year"])]) * float(row["violation"])
                        for row in rows
                    )
                    if aggregate_violation <= float(cut_tolerance):
                        continue
                    rhs = gp.LinExpr(0.0)
                    lhs = gp.LinExpr(0.0)
                    for row in rows:
                        year = int(row["year"])
                        weight = float(_recourse_weights(ctx)[year])
                        rhs += weight * _benders_cut_expression(
                            master_bundle=master_bundle,
                            cut_data=row["cut_data"],
                        )
                        lhs += weight * master_bundle["eta"][year, week]
                    model.cbLazy(lhs >= rhs)
                    stats["lazy_cuts_added"] += 1

            selected, _ = _select_benders_cuts(
                candidate_rows=candidates,
                cut_tolerance=cut_tolerance,
                top_k_cuts=top_k_cuts,
                hard_violation_tol=hard_violation_tol,
            )
            for row in selected:
                cut_data = row["cut_data"]
                expr = _benders_cut_expression(master_bundle=master_bundle, cut_data=cut_data)
                if str(row["cut_type"]) == "feasibility":
                    model.cbLazy(expr <= 0.0)
                else:
                    model.cbLazy(master_bundle["eta"][int(row["year"]), int(row["week"])] >= expr)
                stats["lazy_cuts_added"] += 1
        except Exception as exc:  # noqa: BLE001 - Gurobi callbacks must not propagate exceptions
            stats["errors"].append(str(exc))
            _opf_log(f"Branch-and-Benders callback separation failed: {exc}")

    return callback, stats


def solve_single_year_benders(
    *,
    DATA: dict,
    output_dir: Path,
    ref_year: int,
    line_maint: bool = False,
    ntc: bool = False,
    seed: int,
    gurobi_parameters: dict | None = None,
    bess_avail: float,
    winter_weeks: dict | list[int] | None = None,
    network_mode: str = "opf",
    flow_formulation: str | None = None,
    long_revision_min_share: float = 0.1,
    long_revision_max_share: float = 1.0,
    long_revision_enabled: bool = DEFAULT_LONG_REVISION_ENABLED,
    long_revision_target_share: float | None = DEFAULT_LONG_REVISION_TARGET_SHARE,
    objective_mode: Literal["multiobj", "singleobj"] = "multiobj",
    primary_obj: str = "ens",
    objective_order: tuple[str, ...] | list[str] | None = None,
    objective_caps: dict[str, float] | None = None,
    output_suffix: str | None = None,
    compute_iis: bool = False,
    max_iterations: int = 40,
    cut_tolerance: float = 1e-5,
    relative_gap_tolerance: float = 1e-4,
    absolute_gap_tolerance: float = 1e-4,
    feasibility_tolerance: float = DEFAULT_BENDERS_FEASIBILITY_TOLERANCE,
    n_workers: int = 1,
    top_k_cuts: int | None = None,
    hard_violation_tol: float | None = None,
    benders_beta_tolerance: float = DEFAULT_BENDERS_BETA_TOLERANCE,
    weekly_aggregate_cuts: bool = True,
    cut_max_inactive_age: int | None = 25,
    reuse_subproblems: bool = True,
    subproblem_cache_size: int = DEFAULT_BENDERS_SUBPROBLEM_CACHE_SIZE,
    seed_heuristic_incumbent: bool = True,
    root_lp_iterations: int = 5,
    branch_and_benders: bool = True,
    branch_and_benders_max_incumbents: int = 3,
    dual_stabilization: bool = True,
    dual_stabilization_weight: float = 0.7,
    stabilization: bool = False,
    trust_radius_init_frac: float = 0.05,
    trust_radius_min_frac: float = 0.01,
    trust_radius_max_frac: float = 1.0,
    trust_expand_factor: float = 1.25,
    trust_shrink_factor: float = 0.5,
    trust_improvement_tol: float = 1e-4,
    global_bound_interval: int = 5,
    exact_fixed_schedule_evaluation: bool = False,
    exact_evaluation_n_workers: int | None = None,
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
    write_outputs: bool = True,
    include_f2: bool = True,
    allow_ens: bool = True,
    warm_start_heuristic_dir: Path | str | None = None,
    warm_start_heuristic_suffix: str | None = "_heuristic",
    fix_thermal_maintenance_from_heuristic: bool = False,
    fix_line_maintenance_from_heuristic: bool = False,
    warm_start_thermal_maintenance_from_heuristic: bool = True,
    voll_eur_mwh: float = DEFAULT_VOLL_EUR_MWH,
    dsr_activation_cost_eur_mwh: float = DEFAULT_DSR_ACTIVATION_COST_EUR_MWH,
) -> dict[str, Any]:
    """Solve one target year with weekly Benders decomposition.

    The master contains first-stage generator maintenance and recourse
    estimators. Weather-year/week LPs evaluate operational recourse. Line
    maintenance is accepted only as a fixed schedule (the GMS stage of a
    sequential run): every week then has one known topology, and the recourse
    stays an LP in the generator decisions. Topology-changing TMS is rejected;
    it uses the compact MIP. Limits are part of the API, not a claim that the
    full integrated formulation is supported by this solver.
    """
    if bool(line_maint) and not bool(fix_line_maintenance_from_heuristic):
        raise ValueError(
            "Benders decomposition does not support topology-changing line maintenance; "
            "fix the line schedule or use the compact MIP solver instead."
        )
    if bool(fix_line_maintenance_from_heuristic) and warm_start_heuristic_dir is None:
        raise ValueError("A fixed line schedule requires warm_start_heuristic_dir.")
    if str(flow_formulation).strip().lower() == "cycle":
        raise ValueError("Cycle flow formulation is supported by the compact MIP solver, not Benders.")

    solve_total_start = time.perf_counter()
    output_dir = Path(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    _opf_log(
        f"solve_single_year_benders started: ref_year={ref_year}, output_dir={output_dir}, "
        f"max_iterations={max_iterations}, n_workers={n_workers}, network_mode={network_mode}, line_maint={line_maint}, "
        f"ntc={ntc}, "
        f"include_f2={bool(include_f2)}, "
        f"allow_ens={bool(allow_ens)}, "
        f"heuristic_schedule_input={warm_start_heuristic_dir is not None}, "
        f"warm_start_thermal_maintenance_from_heuristic={bool(warm_start_thermal_maintenance_from_heuristic)}, "
        f"fix_thermal_maintenance_from_heuristic={bool(fix_thermal_maintenance_from_heuristic)}, "
        f"fix_line_maintenance_from_heuristic={bool(fix_line_maintenance_from_heuristic)}, "
        f"benders_beta_tolerance={float(benders_beta_tolerance):.3g}, "
        f"exact_single_line_outage={bool(exact_single_line_outage)}, "
        f"line_maint_max_border_maint_capacity_share={float(line_maint_max_border_maint_capacity_share):g}, "
        f"line_max_loading_factor={float(line_max_loading_factor):g}, "
        f"exact_fixed_schedule_evaluation={bool(exact_fixed_schedule_evaluation)}, "
        f"big_m_flow_factor={float(big_m_flow_factor):g}, "
        f"capacity_reserve_slack_penalty_m={float(capacity_reserve_slack_penalty_m):g}, "
        f"country_self_supply_min_margin={country_self_supply_min_margin}, "
        f"country_self_supply_hard={bool(country_self_supply_hard)}, "
        f"country_self_supply_slack_penalty_m={float(country_self_supply_slack_penalty_m):g}, "
        f"long_revision_enabled={bool(long_revision_enabled)}, "
        f"country_export_shortage_guard={bool(country_export_shortage_guard)}"
    )
    np.random.seed(seed)
    objective_order = _validate_objective_keys(
        include_f2=include_f2,
        primary_obj=primary_obj,
        objective_order=objective_order,
    )
    if objective_mode == "multiobj" and objective_order is None:
        objective_order = _default_objective_order(include_f2=include_f2)
        if len(objective_order) == 1:
            objective_mode = "singleobj"
            primary_obj = objective_order[0]
    elif objective_mode == "multiobj" and objective_order is not None and len(objective_order) == 1:
        objective_mode = "singleobj"
        primary_obj = objective_order[0]
    uses_europe_reliability = _objective_uses_europe_reliability(
        primary_obj=primary_obj,
        objective_order=objective_order,
        objective_caps=objective_caps,
    )
    require_positive_europe_gross_reserve = bool(uses_europe_reliability)

    phase_start = time.perf_counter()
    _opf_log("Preparing Benders solver context")
    ctx = _prepare_solver_context(
        DATA=DATA,
        line_maint=line_maint,
        ntc=ntc,
        gurobi_parameters=gurobi_parameters,
        bess_avail=bess_avail,
        winter_weeks=winter_weeks,
        network_mode=network_mode,
        flow_formulation=flow_formulation,
        long_revision_min_share=long_revision_min_share,
        long_revision_max_share=long_revision_max_share,
        long_revision_enabled=long_revision_enabled,
        long_revision_target_share=long_revision_target_share,
        benders_beta_tolerance=benders_beta_tolerance,
        exact_single_line_outage=exact_single_line_outage,
        theta_bound_rad=theta_bound_rad,
        big_m_flow_factor=big_m_flow_factor,
        max_line_maint_units_per_country_week=max_line_maint_units_per_country_week,
        line_maint_max_border_maint_capacity_share=line_maint_max_border_maint_capacity_share,
        line_max_loading_factor=line_max_loading_factor,
        capacity_reserve_slack_penalty_m=capacity_reserve_slack_penalty_m,
        country_self_supply_min_margin=country_self_supply_min_margin,
        country_self_supply_hard=country_self_supply_hard,
        country_self_supply_slack_penalty_m=country_self_supply_slack_penalty_m,
        winter_protected_fuel_codes=winter_protected_fuel_codes,
        winter_protect_chp=winter_protect_chp,
        country_export_shortage_guard=country_export_shortage_guard,
        allow_ens=allow_ens,
        build_europe_gross_reserve=uses_europe_reliability,
        require_positive_europe_gross_reserve=require_positive_europe_gross_reserve,
        voll_eur_mwh=voll_eur_mwh,
        dsr_activation_cost_eur_mwh=dsr_activation_cost_eur_mwh,
    )
    ctx["include_f2"] = bool(include_f2)
    # Read by the master build, the week states and the worker context.
    ctx["fixed_line_topology"] = bool(line_maint) and bool(fix_line_maintenance_from_heuristic)
    # Must precede the master build and the worker context: both read which
    # recourse function the weekly estimators stand for.
    _activate_recourse_objective(
        ctx,
        _recourse_objective_for_keys(
            primary_obj=primary_obj,
            objective_order=objective_order,
            objective_caps=objective_caps,
            single_recourse_function=True,
        ),
    )
    _opf_log(f"Benders recourse objective: {ctx['recourse_objective']}")
    ctx["benders_feasibility_tolerance"] = max(0.0, float(feasibility_tolerance))
    ctx["benders_reuse_subproblems"] = bool(reuse_subproblems)
    ctx["benders_subproblem_cache_size"] = max(1, int(subproblem_cache_size))
    ctx["benders_dual_stabilization"] = bool(dual_stabilization)
    ctx["benders_dual_stabilization_weight"] = min(
        1.0,
        max(0.0, float(dual_stabilization_weight)),
    )
    ctx["objective_mode_for_suffix"] = objective_mode
    if write_outputs:
        _write_national_ed_capacity_diagnostics(ctx=ctx, output_dir=output_dir)
    if bool(line_maint):
        _validate_line_maintenance_country_capacity(
            ctx,
            output_dir=output_dir,
            output_suffix=_build_output_suffix(
                ntc=ntc,
                line_maint=line_maint,
                output_suffix=output_suffix,
            ),
            write_outputs=write_outputs,
        )
    _require_context_keys(
        ctx,
        label="Benders solver context",
        keys=SOLUTION_OUTPUT_CONTEXT_KEYS,
    )
    _validate_long_revision_share_feasibility(
        ctx=ctx,
        output_dir=output_dir,
        write_outputs=write_outputs,
        label="Benders master",
    )
    phase_runtime = _finish_phase("Benders solver context preparation", phase_start)
    _append_phase_time(
        output_dir,
        ref_year=ref_year,
        phase="benders_prepare_solver_context",
        runtime_s=phase_runtime,
        details={
            "countries": len(ctx.get("countries", [])),
            "buses": len(ctx.get("buses", [])),
            "groups": len(ctx.get("groups", [])),
            "power_unit": ctx.get("power_unit", "MW"),
            "power_scaling_applied": bool(ctx.get("power_scaling_applied", False)),
            "include_f2": bool(ctx.get("include_f2", True)),
            "allow_ens": bool(ctx.get("allow_ens", True)),
            "long_revision_enabled": bool(ctx.get("long_revision_enabled", DEFAULT_LONG_REVISION_ENABLED)),
            "benders_beta_tolerance": float(ctx.get("benders_beta_tolerance", DEFAULT_BENDERS_BETA_TOLERANCE)),
            "exact_single_line_outage": bool(ctx.get("exact_single_line_outage", False)),
            "line_maint_max_border_maint_capacity_share": float(
                ctx.get(
                    "line_maint_max_border_maint_capacity_share",
                    DEFAULT_LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE,
                )
            ),
            "line_max_loading_factor": float(ctx.get("line_max_loading_factor", DEFAULT_LINE_MAX_LOADING_FACTOR)),
            "theta_bound_rad": _optional_float_output(ctx.get("theta_bound_rad", DEFAULT_THETA_BOUND_RAD)),
            "big_m_flow_factor": float(ctx.get("big_m_flow_factor", DEFAULT_BIG_M_FLOW_FACTOR)),
            "capacity_reserve_slack_penalty_m": float(
                ctx.get("capacity_reserve_slack_penalty_m", DEFAULT_CAPACITY_RESERVE_SLACK_PENALTY_M)
            ),
            "country_self_supply_min_margin": _optional_float_output(ctx.get("country_self_supply_min_margin")),
            "country_self_supply_hard": bool(ctx.get("country_self_supply_hard", DEFAULT_COUNTRY_SELF_SUPPLY_HARD)),
            "country_self_supply_slack_penalty_m": float(
                ctx.get("country_self_supply_slack_penalty_m", DEFAULT_COUNTRY_SELF_SUPPLY_SLACK_PENALTY_M)
            ),
        },
    )

    phase_start = time.perf_counter()
    _opf_log("Building Benders master model")
    master_bundle = _build_benders_master_model_from_ctx(
        ctx=ctx,
        ref_year=ref_year,
        soft_max_revision_slack=False,
        include_f2=include_f2,
    )
    master = master_bundle["m"]
    master.update()
    if warm_start_heuristic_dir is not None:
        _opf_log(f"Applying heuristic schedule input to Benders master: dir={warm_start_heuristic_dir}")
        _apply_heuristic_warm_start(
            mdl=master_bundle,
            ctx=ctx,
            warm_start_dir=warm_start_heuristic_dir,
            warm_start_suffix=warm_start_heuristic_suffix,
            line_maint=line_maint,
            output_dir=output_dir,
            output_suffix=output_suffix,
            fix_thermal_maintenance=fix_thermal_maintenance_from_heuristic,
            fix_line_maintenance=fix_line_maintenance_from_heuristic,
            warm_start_thermal_maintenance=warm_start_thermal_maintenance_from_heuristic,
        )
        master.update()
    phase_runtime = _finish_phase(
        f"Benders master model build: vars={master.NumVars}, constrs={master.NumConstrs}",
        phase_start,
    )
    _append_phase_time(
        output_dir,
        ref_year=ref_year,
        phase="benders_build_master_model",
        runtime_s=phase_runtime,
        details={"num_vars": int(master.NumVars), "num_constrs": int(master.NumConstrs)},
    )
    _apply_gurobi_parameters(
        m=master,
        **ctx["gurobi_settings"],
    )
    obj_expr = master_bundle["obj_expr"]
    if objective_caps:
        for key, cap_value in objective_caps.items():
            _add_objective_bound(master, obj_expr, str(key), float(cap_value))
    if objective_mode == "multiobj":
        benders_stage_order = tuple(_canonical_objective_key(key) for key in (objective_order or (primary_obj,)))
    else:
        benders_stage_order = (_canonical_objective_key(primary_obj),)
    if not benders_stage_order:
        raise ValueError("Benders objective order must not be empty.")
    for key in benders_stage_order:
        if key not in obj_expr:
            raise ValueError(f"Unknown Benders objective key: {key}")
    stage_values = {
        "objective_order": list(benders_stage_order),
        "benders_lexicographic": bool(len(benders_stage_order) > 1),
    }
    applied_benders_stage_caps: dict[str, float] = {}

    years = ctx["years"]
    weeks = ctx["weeks"]
    eta = master_bundle["eta"]
    weather_weight = _recourse_weights(ctx)
    subproblem_ctx = _build_benders_subproblem_context(ctx=ctx)

    best_upper = float("inf")
    best_lower = -float("inf")
    best_fixed_state: dict[str, dict[Any, float]] | None = None
    iteration_rows: list[dict[str, Any]] = []
    subproblem_rows: list[dict[str, Any]] = []
    cut_rows: list[dict[str, Any]] = []
    benders_stage_rows: list[dict[str, Any]] = []
    stabilization_center: dict[str, dict[Any, float]] | None = None
    trust_region: dict[str, Any] | None = None
    trust_radius: float | None = None
    trust_radius_min_abs: float | None = None
    trust_radius_max_abs: float | None = None
    converged = False
    termination_reason = "max_iterations"
    master_mip_gap_target = float(ctx.get("gurobi_settings", {}).get("mip_gap", np.nan))
    last_master_status = int(GRB.LOADED)
    last_master_status_name = _status_str(last_master_status)
    last_master_sol_count = 0
    last_master_obj = np.nan
    last_master_obj_bound = np.nan
    last_master_mip_gap = np.nan
    last_master_solve_certified = False
    executor: ProcessPoolExecutor | None = None
    if int(n_workers) > 1:
        executor = ProcessPoolExecutor(
            max_workers=int(n_workers),
            initializer=_init_benders_worker,
            initargs=(subproblem_ctx,),
        )
    else:
        _init_benders_worker(subproblem_ctx)

    objective_stage = 1
    objective_key = benders_stage_order[0]
    final_objective_key = objective_key
    stage_iteration = 0
    max_total_iterations = max(0, int(max_iterations)) * max(1, len(benders_stage_order))
    master.ModelSense = GRB.MAXIMIZE
    master.setObjective(_objective_optimization_expression(objective_key, obj_expr[objective_key]), GRB.MAXIMIZE)
    master.update()
    _opf_log(
        f"Benders objective stage {objective_stage}/{len(benders_stage_order)} started: "
        f"objective={objective_key}, sense={'max' if _objective_is_maximized(objective_key) else 'min'}"
    )

    if warm_start_heuristic_dir is not None and bool(seed_heuristic_incumbent):
        _opf_log("Benders iteration 0: completing and evaluating heuristic master state")
        warm_state = _solve_benders_heuristic_start_state(ctx=ctx, master_bundle=master_bundle)
        if warm_state is None:
            _opf_log("Benders iteration 0 skipped: heuristic MIP start is incomplete or master-infeasible")
        else:
            warm_week_states = {
                int(week): _week_state_from_fixed_state(
                    ctx=ctx,
                    fixed_state=warm_state,
                    week=int(week),
                )
                for week in weeks
            }
            seed_week_results = _solve_benders_subproblems(
                ctx=ctx,
                master_bundle=master_bundle,
                years=years,
                weeks=weeks,
                ref_year=ref_year,
                executor=executor,
                week_states=warm_week_states,
            )
            seed_recourse_total = 0.0
            seed_max_feasibility_slack = 0.0
            seed_ens_by_week: dict[int, list[dict[str, Any]]] = defaultdict(list)
            seed_feasibility_cut_data: list[dict[str, Any]] = []
            seed_cuts_added = 0
            for week_result in seed_week_results:
                for result in week_result["results"]:
                    year = int(result["year"])
                    week = int(result["week"])
                    cut_type = str(result.get("cut_type", "ens"))
                    seed_max_feasibility_slack = max(
                        seed_max_feasibility_slack,
                        float(result.get("feasibility_slack_value", 0.0)),
                    )
                    if cut_type == "ens":
                        q_value = float(result["objective_value"])
                        eta[year, week].Start = q_value
                        seed_recourse_total += float(weather_weight[year]) * q_value
                        seed_ens_by_week[week].append(result["cut_data"])
                    elif float(result["objective_value"]) > float(feasibility_tolerance):
                        seed_feasibility_cut_data.append(result["cut_data"])

            seed_objective_values, _ = _benders_evaluated_objective_values(
                ctx=ctx,
                master_bundle=master_bundle,
                recourse_total=seed_recourse_total,
                include_f2=include_f2,
                fixed_state=warm_state,
            )
            if seed_max_feasibility_slack <= float(feasibility_tolerance):
                seed_stage_value = float(seed_objective_values[objective_key])
                best_lower = _objective_optimization_value(objective_key, seed_stage_value)
                best_fixed_state = warm_state
            for cut_data in seed_feasibility_cut_data:
                _add_benders_optimality_cut(
                    master_bundle=master_bundle,
                    cut_data=cut_data,
                    iteration=0,
                )
                seed_cuts_added += 1
            if bool(weekly_aggregate_cuts):
                for week, week_cut_data in sorted(seed_ens_by_week.items()):
                    _add_benders_weekly_aggregate_cut(
                        master_bundle=master_bundle,
                        cut_data_by_year=week_cut_data,
                        weather_weight=weather_weight,
                        iteration=0,
                        cut_type="ens",
                        label="seed",
                    )
                    seed_cuts_added += 1
            master.update()
            master.reset()
            _opf_log(
                f"Benders iteration 0 complete: cuts_added={seed_cuts_added}, "
                f"max_feasibility_slack={seed_max_feasibility_slack:.6g}, "
                f"initial_lower_bound={best_lower:.6g}"
            )

    root_lp_result = _run_benders_root_lp_separation(
        ctx=ctx,
        master_bundle=master_bundle,
        ref_year=ref_year,
        executor=executor,
        max_iterations=int(root_lp_iterations),
        cut_tolerance=float(cut_tolerance),
        feasibility_tolerance=float(feasibility_tolerance),
        top_k_cuts=top_k_cuts,
        hard_violation_tol=hard_violation_tol,
        weekly_aggregate_cuts=bool(weekly_aggregate_cuts),
    )
    if np.isfinite(float(root_lp_result["upper_bound"])):
        best_upper = min(best_upper, float(root_lp_result["upper_bound"]))
    _opf_log(
        f"Benders root-LP separation complete: iterations={root_lp_result['iterations']}, "
        f"cuts_added={root_lp_result['cuts_added']}, upper_bound={root_lp_result['upper_bound']:.6g}"
    )
    branch_callback = None
    branch_callback_stats: dict[str, Any] = {
        "incumbents_seen": 0,
        "incumbents_separated": 0,
        "lazy_cuts_added": 0,
        "errors": [],
    }
    if bool(branch_and_benders) and executor is not None and int(branch_and_benders_max_incumbents) > 0:
        master.Params.LazyConstraints = 1
        master.Params.PreCrush = 1
        branch_callback, branch_callback_stats = _make_branch_and_benders_callback(
            ctx=ctx,
            master_bundle=master_bundle,
            ref_year=ref_year,
            executor=executor,
            cut_tolerance=float(cut_tolerance),
            feasibility_tolerance=float(feasibility_tolerance),
            top_k_cuts=top_k_cuts,
            hard_violation_tol=hard_violation_tol,
            weekly_aggregate_cuts=bool(weekly_aggregate_cuts),
            max_incumbents=int(branch_and_benders_max_incumbents),
        )
    elif bool(branch_and_benders) and executor is None:
        _opf_log("Branch-and-Benders callback disabled because it requires separate subproblem workers")

    try:
        for iteration in range(1, int(max_total_iterations) + 1):
            stage_iteration += 1
            final_objective_key = objective_key
            iteration_start = time.perf_counter()
            stabilization_active = bool(
                stabilization
                and trust_region is not None
                and trust_radius is not None
                and float(trust_region["radius_constr"].RHS) < float(trust_region.get("max_radius_relax", 1e18))
            )
            _opf_log(
                f"Benders stage {objective_stage}/{len(benders_stage_order)} "
                f"iteration {stage_iteration}/{max_iterations}: optimizing master"
            )
            periodic_global_bound = float("inf")
            if (
                stabilization_active
                and int(global_bound_interval) > 0
                and stage_iteration % int(global_bound_interval) == 0
            ):
                radius_constr = trust_region["radius_constr"]
                stabilized_radius_rhs = float(radius_constr.RHS)
                radius_constr.RHS = float(trust_region.get("max_radius_relax", 1.0e18))
                master.update()
                if branch_callback is None:
                    master.optimize()
                else:
                    master.optimize(branch_callback)
                if _is_finite_model_bound(_model_float_attr(master, "ObjBound")):
                    periodic_global_bound = float(master.ObjBound)
                    best_upper = min(best_upper, periodic_global_bound)
                radius_constr.RHS = stabilized_radius_rhs
                master.update()
            if branch_callback is None:
                master.optimize()
            else:
                master.optimize(branch_callback)
            last_master_status = int(master.Status)
            last_master_status_name = _status_str(last_master_status)
            last_master_sol_count = int(getattr(master, "SolCount", 0))
            last_master_obj = _model_float_attr(master, "ObjVal")
            last_master_obj_bound = _model_float_attr(master, "ObjBound")
            last_master_mip_gap = _model_float_attr(master, "MIPGap")
            master_gap_within_target = (
                np.isfinite(last_master_mip_gap)
                and np.isfinite(master_mip_gap_target)
                and float(last_master_mip_gap) <= float(master_mip_gap_target) + 1.0e-12
            )
            last_master_solve_certified = bool(last_master_status == GRB.OPTIMAL or master_gap_within_target)
            if last_master_sol_count <= 0:
                raise RuntimeError(
                    f"Benders master has no solution in objective stage {objective_stage} "
                    f"iteration {stage_iteration} "
                    f"(status={last_master_status_name})."
                )

            master_obj = float(last_master_obj)
            cuts_removed = 0
            upper_bound_source = "none"
            if stabilization_active:
                upper_bound_source = (
                    "periodic_unrestricted_master"
                    if np.isfinite(periodic_global_bound)
                    else "skipped_stabilization_active"
                )
            elif _is_finite_model_bound(last_master_obj_bound):
                best_upper = min(best_upper, float(last_master_obj_bound))
                upper_bound_source = "master_obj_bound"
            elif last_master_status == GRB.OPTIMAL and np.isfinite(master_obj):
                best_upper = min(best_upper, float(master_obj))
                upper_bound_source = "master_obj_val_optimal_fallback"
            _opf_log(
                f"Benders stage {objective_stage} iteration {stage_iteration}: master solved, obj={master_obj:.3f}, "
                f"bound={last_master_obj_bound:.3f}, mip_gap={last_master_mip_gap:.6g}, "
                f"status={last_master_status_name}, upper_bound_source={upper_bound_source}"
            )
            recourse_total = 0.0
            max_violation = 0.0
            max_feasibility_slack = 0.0

            _opf_log(f"Benders stage {objective_stage} iteration {stage_iteration}: solving weekly subproblems")
            current_week_states = {
                int(week): _extract_master_week_state(
                    ctx=ctx,
                    week=int(week),
                    mdl=master_bundle,
                )
                for week in weeks
            }
            current_eta_values = {
                (int(year), int(week)): float(eta[year, week].X)
                for year in years
                for week in weeks
            }
            week_results = _solve_benders_subproblems(
                ctx=ctx,
                master_bundle=master_bundle,
                years=years,
                weeks=weeks,
                ref_year=ref_year,
                executor=executor,
                week_states=current_week_states,
            )
            candidate_cut_rows: list[dict[str, Any]] = []
            stabilized_candidate_rows: list[dict[str, Any]] = []
            for week_result in week_results:
                for result in week_result["results"]:
                    y = int(result["year"])
                    w = int(result["week"])
                    cut_type = str(result.get("cut_type", "ens"))
                    q_value = float(result["objective_value"])
                    feasibility_slack = float(result.get("feasibility_slack_value", 0.0))
                    balance_feasibility_slack = float(result.get("balance_feasibility_slack_value", 0.0))
                    big_m_flow_factor = float(
                        result.get("big_m_flow_factor", ctx.get("big_m_flow_factor", DEFAULT_BIG_M_FLOW_FACTOR))
                    )
                    subproblem_big_m_retry_count = int(result.get("subproblem_big_m_retry_count", 0))
                    max_feasibility_slack = max(max_feasibility_slack, feasibility_slack)
                    if cut_type not in {"ens", "feasibility"}:
                        raise RuntimeError(f"Received unsupported Benders subproblem result type: {cut_type}")
                    eta_value = float(eta[y, w].X)
                    if cut_type == "feasibility":
                        violation = q_value
                        weighted_q = 0.0
                        candidate_tolerance = float(feasibility_tolerance)
                    else:
                        violation = q_value - eta_value
                        weighted_q = float(weather_weight[y]) * q_value
                        candidate_tolerance = float(cut_tolerance)
                    weighted_violation = float(weather_weight[y]) * max(0.0, float(violation))
                    recourse_total += weighted_q
                    max_violation = max(max_violation, float(violation))
                    candidate = {
                        "objective_stage": int(objective_stage),
                        "objective_key": str(objective_key),
                        "stage_iteration": int(stage_iteration),
                        "iteration": int(iteration),
                        "cut_type": cut_type,
                        "year": int(y),
                        "week": int(w) + 1,
                        "subproblem_week": int(w),
                        "eta_master": float(eta_value),
                        "subproblem_obj": float(q_value),
                        "weighted_subproblem_obj": float(weighted_q),
                        "violation": float(violation),
                        "weighted_violation": float(weighted_violation),
                        "cut_tolerance": float(candidate_tolerance),
                        "feasibility_slack": float(feasibility_slack),
                        "balance_feasibility_slack": float(balance_feasibility_slack),
                        "big_m_flow_factor": float(big_m_flow_factor),
                        "subproblem_big_m_retry_count": int(subproblem_big_m_retry_count),
                        "cut_data": result["cut_data"],
                    }
                    candidate_cut_rows.append(candidate)
                    stabilized_cut_data = result.get("stabilized_cut_data")
                    stabilized_cut_value = result.get("stabilized_cut_value")
                    if cut_type == "ens" and stabilized_cut_data is not None and stabilized_cut_value is not None:
                        stabilized_candidate = dict(candidate)
                        stabilized_candidate["cut_data"] = stabilized_cut_data
                        stabilized_candidate["subproblem_obj"] = float(stabilized_cut_value)
                        stabilized_candidate["weighted_subproblem_obj"] = (
                            float(weather_weight[y]) * float(stabilized_cut_value)
                        )
                        stabilized_candidate["violation"] = float(stabilized_cut_value) - float(eta_value)
                        stabilized_candidate["weighted_violation"] = (
                            float(weather_weight[y])
                            * max(0.0, float(stabilized_candidate["violation"]))
                        )
                        stabilized_candidate_rows.append(stabilized_candidate)
                    subproblem_rows.append(
                        {
                            "objective_stage": int(objective_stage),
                            "objective_key": str(objective_key),
                            "stage_iteration": int(stage_iteration),
                            "iteration": int(iteration),
                            "cut_type": cut_type,
                            "year": int(y),
                            "week": int(w) + 1,
                            "eta_master": float(eta_value),
                            "subproblem_obj": float(q_value),
                            "weighted_subproblem_obj": float(weighted_q),
                            "violation": float(violation),
                            "weighted_violation": float(weighted_violation),
                            "feasibility_slack": float(feasibility_slack),
                            "balance_feasibility_slack": float(balance_feasibility_slack),
                            "big_m_flow_factor": float(big_m_flow_factor),
                            "subproblem_big_m_retry_count": int(subproblem_big_m_retry_count),
                        }
                    )

            aggregate_cuts_added = 0
            if bool(weekly_aggregate_cuts):
                ens_candidates_by_week: dict[int, list[dict[str, Any]]] = defaultdict(list)
                for row in candidate_cut_rows:
                    if str(row.get("cut_type", "ens")) == "ens":
                        ens_candidates_by_week[int(row["subproblem_week"])].append(row)
                for w, rows_for_week in sorted(ens_candidates_by_week.items()):
                    aggregate_violation = sum(
                        float(weather_weight[int(row["year"])]) * float(row["violation"])
                        for row in rows_for_week
                    )
                    if aggregate_violation <= float(cut_tolerance):
                        continue
                    _add_benders_weekly_aggregate_cut(
                        master_bundle=master_bundle,
                        cut_data_by_year=[row["cut_data"] for row in rows_for_week],
                        weather_weight=weather_weight,
                        iteration=iteration,
                        cut_type="ens",
                        label="raw",
                    )
                    aggregate_cuts_added += 1
                stabilized_by_week: dict[int, list[dict[str, Any]]] = defaultdict(list)
                for row in stabilized_candidate_rows:
                    stabilized_by_week[int(row["subproblem_week"])].append(row)
                for w, rows_for_week in sorted(stabilized_by_week.items()):
                    aggregate_violation = sum(
                        float(weather_weight[int(row["year"])]) * float(row["violation"])
                        for row in rows_for_week
                    )
                    if aggregate_violation <= float(cut_tolerance):
                        continue
                    _add_benders_weekly_aggregate_cut(
                        master_bundle=master_bundle,
                        cut_data_by_year=[row["cut_data"] for row in rows_for_week],
                        weather_weight=weather_weight,
                        iteration=iteration,
                        cut_type="ens",
                        label="stabilized",
                    )
                    aggregate_cuts_added += 1

            selected_cuts, annotated_cut_rows = _select_benders_cuts(
                candidate_rows=candidate_cut_rows,
                cut_tolerance=cut_tolerance,
                top_k_cuts=top_k_cuts,
                hard_violation_tol=hard_violation_tol,
            )

            cuts_added = int(aggregate_cuts_added)
            for selected in selected_cuts:
                _add_benders_optimality_cut(
                    master_bundle=master_bundle,
                    cut_data=selected["cut_data"],
                    iteration=iteration,
                )
                cuts_added += 1

            for row in annotated_cut_rows:
                cut_data = row["cut_data"]
                cut_rows.append(
                    {
                        "objective_stage": int(objective_stage),
                        "objective_key": str(objective_key),
                        "stage_iteration": int(stage_iteration),
                        "iteration": int(iteration),
                        "cut_type": str(row.get("cut_type", cut_data.get("cut_type", "ens"))),
                        "year": int(row["year"]),
                        "week": int(row["week"]),
                        "alpha": float(cut_data["alpha"]),
                        "n_beta_group": len(cut_data["beta_group"]),
                        "n_beta_country_export_allowed": len(cut_data.get("beta_country_export_allowed", {})),
                        "n_beta_m_corr": len(cut_data["beta_m_corr"]),
                        "n_beta_m_dc": len(cut_data["beta_m_dc"]),
                        "subproblem_obj": float(row["subproblem_obj"]),
                        "eta_master": float(row["eta_master"]),
                        "violation": float(row["violation"]),
                        "weighted_violation": float(row["weighted_violation"]),
                        "selected": int(row.get("selected", 0)),
                        "selection_reason": str(row.get("selection_reason", "unknown")),
                        "selection_rank": row.get("selection_rank", np.nan),
                        "big_m_flow_factor": float(
                            row.get(
                                "big_m_flow_factor",
                                cut_data.get("big_m_flow_factor", ctx.get("big_m_flow_factor", DEFAULT_BIG_M_FLOW_FACTOR)),
                            )
                        ),
                        "subproblem_big_m_retry_count": int(
                            row.get("subproblem_big_m_retry_count", cut_data.get("subproblem_big_m_retry_count", 0))
                        ),
                    }
                )

            previous_best_lower = float(best_lower)
            objective_values_current, objective_diagnostics = _benders_evaluated_objective_values(
                ctx=ctx,
                master_bundle=master_bundle,
                recourse_total=recourse_total,
                include_f2=include_f2,
            )
            self_supply_slack_metrics = {
                "total": float(objective_diagnostics["country_self_supply_slack_total"]),
                "rel": float(objective_diagnostics["country_self_supply_slack_rel"]),
            }
            stage_objective_value = float(objective_values_current[objective_key])
            stage_optimization_value = _objective_optimization_value(objective_key, stage_objective_value)
            cap_tol = max(float(cut_tolerance), 1.0e-8)
            prior_stage_caps_satisfied = True
            for cap_key, cap_value in applied_benders_stage_caps.items():
                cap_key = _canonical_objective_key(cap_key)
                evaluated_value = float(objective_values_current[cap_key])
                if _objective_is_maximized(cap_key):
                    cap_ok = evaluated_value + cap_tol >= float(cap_value)
                else:
                    cap_ok = evaluated_value <= float(cap_value) + cap_tol
                if not cap_ok:
                    prior_stage_caps_satisfied = False
                    break
            current_recourse_feasible = float(max_feasibility_slack) <= float(feasibility_tolerance)
            incumbent_eligible = bool(prior_stage_caps_satisfied and current_recourse_feasible)
            improved_upper = _benders_incumbent_improved(
                previous_best_lower=previous_best_lower,
                candidate_lower=stage_optimization_value if incumbent_eligible else -float("inf"),
                improvement_tol=trust_improvement_tol,
            )
            if incumbent_eligible and (best_fixed_state is None or stage_optimization_value > best_lower + 1e-9):
                best_fixed_state = _extract_fixed_master_solution(ctx=ctx, master_bundle=master_bundle)
            if incumbent_eligible:
                best_lower = max(best_lower, stage_optimization_value)
            rel_gap = float("inf")
            abs_gap = float("inf")
            gap_threshold = float("inf")
            if np.isfinite(best_upper) and np.isfinite(best_lower):
                abs_gap = max(0.0, best_upper - best_lower)
                gap_scale = max(1.0, abs(best_upper), abs(best_lower))
                rel_gap = abs_gap / gap_scale
                gap_threshold = float(absolute_gap_tolerance) + float(relative_gap_tolerance) * gap_scale

            center_updated = False
            if stabilization:
                current_center = _extract_benders_stabilization_center(ctx=ctx, master_bundle=master_bundle)
                if stabilization_center is None:
                    stabilization_center = current_center
                    trust_region = _ensure_benders_trust_region(
                        ctx=ctx,
                        master_bundle=master_bundle,
                        center_state=stabilization_center,
                        trust_radius=1.0e12,
                    )
                    radius_scale = float(trust_region.get("max_radius_relax", 1.0))
                    trust_radius_min_abs = max(1e-6, radius_scale * float(trust_radius_min_frac))
                    trust_radius_max_abs = max(trust_radius_min_abs, radius_scale * float(trust_radius_max_frac))
                    trust_radius = min(
                        trust_radius_max_abs,
                        max(trust_radius_min_abs, radius_scale * float(trust_radius_init_frac)),
                    )
                    trust_region = _ensure_benders_trust_region(
                        ctx=ctx,
                        master_bundle=master_bundle,
                        center_state=stabilization_center,
                        trust_radius=trust_radius,
                    )
                    center_updated = True
                else:
                    if improved_upper:
                        stabilization_center = current_center
                        center_updated = True
                    if trust_radius is not None and trust_radius_min_abs is not None and trust_radius_max_abs is not None:
                        trust_radius = _update_benders_trust_radius(
                            current_radius=trust_radius,
                            min_radius=trust_radius_min_abs,
                            max_radius=trust_radius_max_abs,
                            expand_factor=trust_expand_factor,
                            shrink_factor=trust_shrink_factor,
                            improved_upper=improved_upper,
                            cuts_added=cuts_added,
                        )
                    if trust_radius is not None:
                        trust_region = _ensure_benders_trust_region(
                            ctx=ctx,
                            master_bundle=master_bundle,
                            center_state=stabilization_center,
                            trust_radius=trust_radius,
                        )

            cuts_removed = _age_benders_cut_pool(
                master_bundle=master_bundle,
                max_inactive_age=cut_max_inactive_age,
                active_tolerance=max(float(cut_tolerance), 1.0e-9),
                current_iteration=iteration,
                week_states=current_week_states,
                eta_values=current_eta_values,
            )

            iteration_rows.append(
                {
                    "objective_stage": int(objective_stage),
                    "objective_key": str(objective_key),
                    "stage_iteration": int(stage_iteration),
                    "iteration": int(iteration),
                    "master_status": int(last_master_status),
                    "master_status_name": str(last_master_status_name),
                    "master_sol_count": int(last_master_sol_count),
                    "master_obj": float(master_obj),
                    "master_obj_bound": float(last_master_obj_bound),
                    "master_mip_gap": float(last_master_mip_gap),
                    "master_mip_gap_target": float(master_mip_gap_target) if np.isfinite(master_mip_gap_target) else np.nan,
                    "master_solve_certified": int(bool(last_master_solve_certified)),
                    "upper_bound_source": str(upper_bound_source),
                    "lower_bound_source": "fixed_master_evaluation",
                    "lower_bound": float(best_lower) if np.isfinite(best_lower) else np.nan,
                    "best_upper_bound": float(best_upper),
                    "stage_objective_value": float(stage_objective_value),
                    "stage_objective_optimization_value": float(stage_optimization_value),
                    "prior_stage_caps_satisfied": int(bool(prior_stage_caps_satisfied)),
                    "recourse_feasible": int(bool(current_recourse_feasible)),
                    "country_self_supply_slack_total": float(self_supply_slack_metrics["total"]),
                    "country_self_supply_slack_rel": float(self_supply_slack_metrics["rel"]),
                    "recourse_total": float(recourse_total),
                    "cuts_added": int(cuts_added),
                    "aggregate_cuts_added": int(aggregate_cuts_added),
                    "cuts_removed": int(cuts_removed),
                    "cuts_candidate": len(candidate_cut_rows),
                    "max_violation": float(max_violation),
                    "max_feasibility_slack": float(max_feasibility_slack),
                    "relative_gap": float(rel_gap),
                    "absolute_gap": float(abs_gap),
                    "gap_threshold": float(gap_threshold),
                    "runtime_s": _model_float_attr(master, "Runtime"),
                    "node_count": _model_float_attr(master, "NodeCount"),
                    "objective_mode": str(objective_mode),
                    "n_workers": int(max(1, n_workers)),
                    "top_k_cuts": int(top_k_cuts) if top_k_cuts is not None else np.nan,
                    "hard_violation_tol": float(hard_violation_tol) if hard_violation_tol is not None else np.nan,
                    "benders_beta_tolerance": float(ctx.get("benders_beta_tolerance", DEFAULT_BENDERS_BETA_TOLERANCE)),
                    "stabilization": int(bool(stabilization)),
                    "stabilization_active": int(bool(stabilization_active)),
                    "center_updated": int(bool(center_updated)),
                    "upper_bound_improved": int(bool(improved_upper)),
                    "trust_radius": float(trust_radius) if trust_radius is not None else np.nan,
                    "trust_radius_min": float(trust_radius_min_abs) if trust_radius_min_abs is not None else np.nan,
                    "trust_radius_max": float(trust_radius_max_abs) if trust_radius_max_abs is not None else np.nan,
                }
            )
            _opf_log(
                f"Benders stage {objective_stage} iteration {stage_iteration} complete: "
                f"objective={objective_key}, objective_value={stage_objective_value:.6g}, "
                f"cuts_added={cuts_added}, "
                f"max_violation={max_violation:.6g}, "
                f"max_feasibility_slack={max_feasibility_slack:.6g}, rel_gap={rel_gap:.6g}, "
                f"best_lower={best_lower:.6g}, best_upper={best_upper:.6g}, "
                f"runtime={time.perf_counter() - iteration_start:.3f}s"
            )

            gap_converged = (
                not stabilization_active
                and np.isfinite(best_upper)
                and np.isfinite(best_lower)
                and float(abs_gap) <= float(gap_threshold)
                and float(max_feasibility_slack) <= float(feasibility_tolerance)
            )
            if stabilization_active and (cuts_added == 0 or gap_converged):
                _disable_benders_trust_region(master_bundle=master_bundle)
                trust_region = master_bundle.get("stabilization")
                termination_reason = "trust_region_released"
                continue
            stage_completed = False
            stage_completion_reason = ""
            if gap_converged:
                stage_completed = True
                stage_completion_reason = "relative_gap"
            elif cuts_added == 0:
                no_new_cuts_certified = (
                    last_master_solve_certified
                    and np.isfinite(abs_gap)
                    and float(abs_gap) <= float(gap_threshold)
                    and float(max_feasibility_slack) <= float(feasibility_tolerance)
                )
                if no_new_cuts_certified:
                    stage_completed = True
                    stage_completion_reason = "no_new_cuts"
                else:
                    reason = (
                        f"master_{last_master_status_name.lower()}"
                        if not last_master_solve_certified
                        else "benders_gap"
                    )
                    termination_reason = f"stage_{objective_stage}_{objective_key}_no_new_cuts_{reason}"
                    _opf_log(
                        f"Benders stage {objective_stage} iteration {stage_iteration}: no cuts were added, "
                        f"but convergence is not certified (status={last_master_status_name}, "
                        f"master_mip_gap={last_master_mip_gap:.6g}, benders_rel_gap={rel_gap:.6g}); "
                        "stopping without marking this stage as converged."
                    )
                    break

            if stage_completed:
                _disable_benders_trust_region(master_bundle=master_bundle)
                stage_best_objective_value = _objective_value_from_optimization_value(objective_key, best_lower)
                stage_row = {
                    "objective_stage": int(objective_stage),
                    "objective_key": str(objective_key),
                    "converged": 1,
                    "termination_reason": str(stage_completion_reason),
                    "iterations": int(stage_iteration),
                    "best_objective_value": float(stage_best_objective_value),
                    "best_optimization_value": float(best_lower),
                    "best_upper_bound": float(best_upper) if np.isfinite(best_upper) else np.nan,
                    "relative_gap": float(rel_gap) if np.isfinite(rel_gap) else np.nan,
                    "absolute_gap": float(abs_gap) if np.isfinite(abs_gap) else np.nan,
                    "cap_value": np.nan,
                }
                benders_stage_rows.append(stage_row)
                _opf_log(
                    f"Benders objective stage {objective_stage}/{len(benders_stage_order)} finished: "
                    f"objective={objective_key}, reason={stage_completion_reason}, "
                    f"best_objective_value={stage_best_objective_value:.6g}, relative_gap={rel_gap:.6g}"
                )
                if objective_stage < len(benders_stage_order):
                    cap_value = _objective_cap_value_for_lexicographic_stage(
                        key=objective_key,
                        objective_value=stage_best_objective_value,
                        cut_tolerance=cut_tolerance,
                    )
                    _add_objective_bound(master, obj_expr, objective_key, cap_value)
                    master.update()
                    applied_benders_stage_caps[objective_key] = float(cap_value)
                    benders_stage_rows[-1]["cap_value"] = float(cap_value)
                    _opf_log(
                        f"Benders objective stage {objective_stage}: fixing {objective_key} with "
                        f"{'<=' if not _objective_is_maximized(objective_key) else '>='} {cap_value:.6g}"
                    )
                    objective_stage += 1
                    objective_key = benders_stage_order[objective_stage - 1]
                    stage_iteration = 0
                    best_upper = float("inf")
                    best_lower = -float("inf")
                    best_fixed_state = None
                    stabilization_center = None
                    trust_region = None
                    trust_radius = None
                    trust_radius_min_abs = None
                    trust_radius_max_abs = None
                    master.setObjective(
                        _objective_optimization_expression(objective_key, obj_expr[objective_key]),
                        GRB.MAXIMIZE,
                    )
                    master.update()
                    _opf_log(
                        f"Benders objective stage {objective_stage}/{len(benders_stage_order)} started: "
                        f"objective={objective_key}, sense={'max' if _objective_is_maximized(objective_key) else 'min'}"
                    )
                    continue
                converged = True
                termination_reason = (
                    "lexicographic_stages_converged"
                    if len(benders_stage_order) > 1
                    else str(stage_completion_reason)
                )
                break

            if stage_iteration >= int(max_iterations):
                termination_reason = f"stage_{objective_stage}_{objective_key}_max_iterations"
                break
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    df_iterations = pd.DataFrame(iteration_rows, columns=BENDERS_ITERATION_COLUMNS)
    df_subproblems = pd.DataFrame(subproblem_rows, columns=BENDERS_SUBPROBLEM_COLUMNS)
    df_cuts = pd.DataFrame(cut_rows, columns=BENDERS_CUT_COLUMNS)
    df_stages = pd.DataFrame(benders_stage_rows)
    suffix = _build_output_suffix(
        ntc=ntc,
        line_maint=line_maint,
        output_suffix=output_suffix,
    )
    final_benders_relative_gap = float("inf")
    final_benders_absolute_gap = float("inf")
    if np.isfinite(best_upper) and np.isfinite(best_lower):
        final_benders_absolute_gap = max(0.0, float(best_upper) - float(best_lower))
        final_benders_relative_gap = final_benders_absolute_gap / max(
            1.0,
            abs(float(best_upper)),
            abs(float(best_lower)),
        )
    benders_status_name = _benders_run_status_name(
        converged=bool(converged),
        termination_reason=termination_reason,
    )
    final_iteration_metrics = iteration_rows[-1] if iteration_rows else {}
    benders_run_metrics = {
        "run_status_scope": "fixed_benders_schedule_evaluation",
        "benders_status_name": benders_status_name,
        "benders_converged": int(bool(converged)),
        "benders_termination_reason": str(termination_reason),
        "benders_objective_order": ",".join(str(key) for key in benders_stage_order),
        "benders_final_objective_key": str(final_objective_key),
        "benders_stage_count": len(benders_stage_order),
        "benders_completed_stage_count": len(benders_stage_rows),
        "include_f2": int(bool(include_f2)),
        "allow_ens": int(bool(ctx.get("allow_ens", True))),
        "benders_stage_caps_json": json.dumps(applied_benders_stage_caps, sort_keys=True),
        "benders_iterations": len(df_iterations),
        "benders_final_cuts_added": _safe_int_value(final_iteration_metrics.get("cuts_added", 0), 0),
        "benders_final_max_violation": _safe_float_value(final_iteration_metrics.get("max_violation", np.nan)),
        "benders_final_max_feasibility_slack": _safe_float_value(
            final_iteration_metrics.get("max_feasibility_slack", np.nan)
        ),
        "benders_best_upper_bound": float(best_upper) if np.isfinite(best_upper) else np.nan,
        "benders_best_lower_bound": float(best_lower) if np.isfinite(best_lower) else np.nan,
        "benders_relative_gap": (
            float(final_benders_relative_gap) if np.isfinite(final_benders_relative_gap) else np.nan
        ),
        "benders_relative_gap_tolerance": float(relative_gap_tolerance),
        "benders_absolute_gap": (
            float(final_benders_absolute_gap) if np.isfinite(final_benders_absolute_gap) else np.nan
        ),
        "benders_absolute_gap_tolerance": float(absolute_gap_tolerance),
        "benders_feasibility_tolerance": float(feasibility_tolerance),
        "benders_root_lp_iterations": int(root_lp_result.get("iterations", 0)),
        "benders_root_lp_cuts_added": int(root_lp_result.get("cuts_added", 0)),
        "benders_branch_callback_enabled": int(branch_callback is not None),
        "benders_branch_callback_incumbents_seen": int(branch_callback_stats.get("incumbents_seen", 0)),
        "benders_branch_callback_incumbents_separated": int(
            branch_callback_stats.get("incumbents_separated", 0)
        ),
        "benders_branch_callback_lazy_cuts_added": int(branch_callback_stats.get("lazy_cuts_added", 0)),
        "benders_branch_callback_errors": " | ".join(branch_callback_stats.get("errors", [])),
        "benders_weekly_aggregate_cuts": int(bool(weekly_aggregate_cuts)),
        "benders_cut_max_inactive_age": (
            int(cut_max_inactive_age) if cut_max_inactive_age is not None else np.nan
        ),
        "benders_reuse_subproblems": int(bool(reuse_subproblems)),
        "benders_subproblem_cache_size": int(subproblem_cache_size),
        "benders_dual_stabilization": int(bool(dual_stabilization)),
        "benders_dual_stabilization_weight": float(dual_stabilization_weight),
        "benders_global_bound_interval": int(global_bound_interval),
        "benders_master_status": int(last_master_status),
        "benders_master_status_name": str(last_master_status_name),
        "benders_master_sol_count": int(last_master_sol_count),
        "benders_master_obj": float(last_master_obj),
        "benders_master_obj_bound": float(last_master_obj_bound),
        "benders_master_mip_gap": float(last_master_mip_gap),
        "benders_master_mip_gap_target": (
            float(master_mip_gap_target) if np.isfinite(master_mip_gap_target) else np.nan
        ),
        "benders_master_solve_certified": int(bool(last_master_solve_certified)),
        "winter_protected_fuel_codes": ",".join(
            sorted(str(code).strip().upper() for code in ctx.get("winter_protected_fuel_codes", set()))
        ),
        "winter_protect_chp": int(bool(ctx.get("winter_protect_chp", DEFAULT_WINTER_PROTECT_CHP))),
        "long_revision_enabled": int(bool(ctx.get("long_revision_enabled", DEFAULT_LONG_REVISION_ENABLED))),
        "long_revision_target_share": _optional_float_output(
            ctx.get("long_revision_target_share", DEFAULT_LONG_REVISION_TARGET_SHARE)
        ),
        "line_maint_max_border_maint_capacity_share": float(
            ctx.get("line_maint_max_border_maint_capacity_share", DEFAULT_LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE)
        ),
        "line_max_loading_factor": float(ctx.get("line_max_loading_factor", DEFAULT_LINE_MAX_LOADING_FACTOR)),
        # Runs before 2026-11-26 lack this column: they fixed the master's guard.
        "fixed_evaluation_export_guard": (
            "optimized"
            if bool(ctx.get("country_export_shortage_guard", DEFAULT_COUNTRY_EXPORT_SHORTAGE_GUARD))
            else "disabled"
        ),
    }

    if write_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_output_frame(output_dir, f"benders_iterations{suffix}.csv", df_iterations, columns=BENDERS_ITERATION_COLUMNS)
        _write_output_frame(output_dir, f"benders_subproblems{suffix}.csv", df_subproblems, columns=BENDERS_SUBPROBLEM_COLUMNS)
        _write_output_frame(output_dir, f"benders_cuts{suffix}.csv", df_cuts, columns=BENDERS_CUT_COLUMNS)
        _write_output_frame(output_dir, f"benders_stages{suffix}.csv", df_stages)
        _opf_log(f"Benders diagnostics written: iterations={len(df_iterations)}, subproblems={len(df_subproblems)}, cuts={len(df_cuts)}")

    master_state = best_fixed_state if best_fixed_state is not None else _extract_fixed_master_solution(ctx=ctx, master_bundle=master_bundle)
    _opf_log("Evaluating fixed Benders master solution")
    evaluation_result = _evaluate_fixed_master_solution(
        ctx=ctx,
        ref_year=ref_year,
        fixed_state=_maintenance_plan_state(master_state),
        output_dir=output_dir,
        ntc=ntc,
        line_maint=line_maint,
        objective_mode=objective_mode,
        primary_obj=primary_obj,
        objective_order=objective_order,
        objective_caps=objective_caps,
        output_suffix=output_suffix,
        write_outputs=write_outputs,
        compute_iis=compute_iis,
        include_f2=include_f2,
        run_metrics_extra=benders_run_metrics,
    )
    fixed_state = _state_with_evaluated_export_guard(master_state, evaluation_result)
    exact_evaluation_result: dict[str, pd.DataFrame] = {}
    if bool(exact_fixed_schedule_evaluation) and bool(write_outputs) and _result_sol_count(evaluation_result) > 0:
        exact_evaluation_result = _evaluate_fixed_schedule_exact_topology(
            ctx=ctx,
            ref_year=ref_year,
            fixed_state=fixed_state,
            output_dir=output_dir,
            ntc=ntc,
            line_maint=line_maint,
            output_suffix=output_suffix,
            write_outputs=write_outputs,
            n_workers=int(exact_evaluation_n_workers or n_workers or 1),
            approx_objective_values=dict(evaluation_result.get("objective_values", {})),
            approx_df_adequacy=evaluation_result.get("df_adequacy"),
        )
    fixed_eval_model = evaluation_result.get("gurobi_model")
    benders_summary = {
        "ref_year": int(ref_year),
        **benders_run_metrics,
        "fixed_evaluation_status": int(evaluation_result.get("status", -1)),
        "fixed_evaluation_status_name": _result_status_name(evaluation_result),
        "fixed_evaluation_sol_count": _result_sol_count(evaluation_result),
        "fixed_evaluation_obj_val": (
            _model_float_attr(fixed_eval_model, "ObjVal") if fixed_eval_model is not None else np.nan
        ),
        "fixed_evaluation_obj_bound": (
            _model_float_attr(fixed_eval_model, "ObjBound") if fixed_eval_model is not None else np.nan
        ),
        "fixed_evaluation_mip_gap": (
            _model_float_attr(fixed_eval_model, "MIPGap") if fixed_eval_model is not None else np.nan
        ),
    }
    if write_outputs:
        _write_output_frame(output_dir, f"benders_summary{suffix}.csv", pd.DataFrame([benders_summary]))
    total_runtime = time.perf_counter() - solve_total_start
    _append_phase_time(
        output_dir,
        ref_year=ref_year,
        phase="solve_single_year_benders_total",
        runtime_s=total_runtime,
        details={
            "status_name": benders_status_name,
            "termination_reason": termination_reason,
            "converged": bool(converged),
            "best_lower_bound": float(best_lower) if np.isfinite(best_lower) else None,
            "best_upper_bound": float(best_upper) if np.isfinite(best_upper) else None,
            "relative_gap": float(final_benders_relative_gap) if np.isfinite(final_benders_relative_gap) else None,
            "master_status": str(last_master_status_name),
            "master_mip_gap": float(last_master_mip_gap) if np.isfinite(last_master_mip_gap) else None,
        },
    )
    _opf_log(
        f"solve_single_year_benders finished: ref_year={ref_year}, "
        f"status={benders_status_name}, termination={termination_reason}, "
        f"converged={bool(converged)}, runtime={total_runtime:.3f}s"
    )

    objective_values = dict(evaluation_result.get("objective_values", {}))
    stage_values = dict(evaluation_result.get("stage_values", stage_values))

    return {
        **evaluation_result,
        **exact_evaluation_result,
        "status": int(evaluation_result.get("status", -1)) if bool(converged) else -1,
        "status_name": benders_status_name,
        "fixed_evaluation_status": int(evaluation_result.get("status", -1)),
        "fixed_evaluation_status_name": _result_status_name(evaluation_result),
        "solver_context": ctx,
        "master_gurobi_model": master,
        "master_model": master_bundle,
        "fixed_master_state": fixed_state,
        "master_status": int(last_master_status),
        "master_status_name": str(last_master_status_name),
        "master_sol_count": int(last_master_sol_count),
        "master_obj": float(last_master_obj),
        "master_obj_bound": float(last_master_obj_bound),
        "master_mip_gap": float(last_master_mip_gap),
        "master_mip_gap_target": float(master_mip_gap_target) if np.isfinite(master_mip_gap_target) else np.nan,
        "master_solve_certified": int(bool(last_master_solve_certified)),
        "best_upper_bound": float(best_upper) if np.isfinite(best_upper) else np.nan,
        "best_lower_bound": float(best_lower) if np.isfinite(best_lower) else np.nan,
        "benders_absolute_gap": (
            float(final_benders_absolute_gap) if np.isfinite(final_benders_absolute_gap) else np.nan
        ),
        "benders_relative_gap": float(final_benders_relative_gap) if np.isfinite(final_benders_relative_gap) else np.nan,
        "converged": int(bool(converged)),
        "termination_reason": str(termination_reason),
        "benders_summary": benders_summary,
        "benders_total_runtime_s": float(total_runtime),
        "objective_values": objective_values,
        "objective_metrics": _objective_output_columns(objective_values),
        "stage_values": stage_values,
        "df_iterations": df_iterations,
        "df_subproblems": df_subproblems,
        "df_cuts": df_cuts,
        "df_stages": df_stages,
        "output_dir": output_dir,
    }
