"""Shared solver defaults, numerical checks, timing, and diagnostics.

Internal power values follow the context power scale; output writers restore MW.
Model weeks are zero-based. Keep numerical tolerances separate from physical limits."""

from __future__ import annotations

import csv
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

if __package__:
    from .network_build import _opf_log
else:
    from network_build import _opf_log

DEFAULT_BENDERS_BETA_TOLERANCE = 1.0e-10


DEFAULT_BENDERS_FEASIBILITY_TOLERANCE = 1.0e-6


DEFAULT_BENDERS_SUBPROBLEM_CACHE_SIZE = 8


DEFAULT_THETA_BOUND_RAD = None


DEFAULT_BIG_M_FLOW_FACTOR = 2.0


DEFAULT_CAPACITY_RESERVE_SLACK_PENALTY_M = 10.0


DEFAULT_COUNTRY_SELF_SUPPLY_MIN_MARGIN = None


DEFAULT_COUNTRY_SELF_SUPPLY_HARD = False


DEFAULT_COUNTRY_SELF_SUPPLY_SLACK_PENALTY_M = 5.0


DEFAULT_WINTER_PROTECTED_FUEL_CODES = set()


DEFAULT_WINTER_PROTECT_CHP = True


DEFAULT_LONG_REVISION_ENABLED = False


DEFAULT_LONG_REVISION_TARGET_SHARE = None


BENDERS_SUBPROBLEM_BIG_M_RETRY_MULTIPLIERS = (10.0, 100.0, 1000.0)


PTDF_COEFF_TOL = 1.0e-5


AC_OUTAGE_TOL = 1.0e-9


MAX_MAINT_LINE_UNITS_PER_COUNTRY_WEEK = 8


DEFAULT_LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE = 0.70


DEFAULT_LINE_MAX_LOADING_FACTOR = 0.7


DEFAULT_COUNTRY_EXPORT_SHORTAGE_GUARD = True


MAX_LONG_REV_DUR_NON_NUCLEAR_WEEKS = 16


NETWORK_MODES = {"opf", "ed_national"}


OBJECTIVE_ALIASES = {
    "f2": "ens",
    "f2_self": "ens_self_supply",
    "f_reliability": "europe_reliability_index",
    "reliability_index": "europe_reliability_index",
    "f_reliability_ens": "europe_reliability_ens",
    "reliability_ens": "europe_reliability_ens",
    "f_line": "line_capacity_margin",
    "f_inertia": "inertia_availability",
    "inertia": "inertia_availability",
    "f_self": "self_supply_slack",
    "f_self_power": "self_supply_slack_power",
}


BASE_OBJECTIVE_KEYS = {
    "europe_reliability_index",
    "line_capacity_margin",
    "inertia_availability",
    "self_supply_slack",
    "self_supply_slack_power",
}


SCARCITY_OBJECTIVE_KEYS = {"ens", "ens_self_supply"}


ENS_DEPENDENT_OBJECTIVE_KEYS = SCARCITY_OBJECTIVE_KEYS | {
    "europe_reliability_ens",
}


# Cost objectives price dispatch and shortage in one monetary recourse term.
COST_OBJECTIVE_KEYS = {"system_cost"}


# Uniform value of lost load of the cost objective (EUR/MWh). See
# docs/methods.md, "Cost-based objective", for the source and sensitivities.
DEFAULT_VOLL_EUR_MWH = 7300.0


# Demand response has no cost in the inputs handed to the solver. It is priced
# above every thermal unit and below VOLL so that it stays the last resource
# before shortage, as in the ENS objective.
DEFAULT_DSR_ACTIVATION_COST_EUR_MWH = 500.0


# Thermal groups and other non-renewable capacity without a cost in the inputs.
DEFAULT_MISSING_MARGINAL_COST_EUR_MWH = 500.0


# Cost objectives are expressed in million EUR so that their coefficients stay
# in a numerically comfortable range for GW- and MW-scaled models alike.
COST_OBJECTIVE_EUR_PER_UNIT = 1.0e6


MAXIMIZED_OBJECTIVE_KEYS = {
    "europe_reliability_index",
    "europe_reliability_ens",
    "line_capacity_margin",
    "inertia_availability",
}


EUROPE_RELIABILITY_OBJECTIVE_KEYS = {
    "europe_reliability_index",
    "europe_reliability_ens",
}


def _normalize_network_mode(network_mode: str | None) -> str:
    mode = str(network_mode or "opf").strip().lower()
    if mode not in NETWORK_MODES:
        raise ValueError("network_mode must be one of 'opf' or 'ed_national'.")
    return mode


def _append_phase_time(
    output_dir: Path,
    *,
    ref_year: int | None,
    phase: str,
    runtime_s: float,
    details: dict[str, Any] | None = None,
    filename: str = "solver_phase_times.csv",
) -> None:
    fp = Path(output_dir) / filename
    fp.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ref_year": "" if ref_year is None else int(ref_year),
        "phase": str(phase),
        "runtime_s": round(float(runtime_s), 3),
        "details_json": json.dumps(details or {}, sort_keys=True, ensure_ascii=False),
    }
    write_header = not fp.exists()
    with fp.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()), delimiter=";")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _finish_phase(label: str, started_at: float) -> float:
    runtime_s = time.perf_counter() - started_at
    _opf_log(f"{label} complete in {runtime_s:.3f}s")
    return runtime_s


def _status_str(code: int) -> str:
    names = {
        GRB.LOADED: "LOADED",
        GRB.OPTIMAL: "OPTIMAL",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.UNBOUNDED: "UNBOUNDED",
        GRB.CUTOFF: "CUTOFF",
        GRB.ITERATION_LIMIT: "ITERATION_LIMIT",
        GRB.NODE_LIMIT: "NODE_LIMIT",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.SOLUTION_LIMIT: "SOLUTION_LIMIT",
        GRB.INTERRUPTED: "INTERRUPTED",
        GRB.NUMERIC: "NUMERIC",
        GRB.SUBOPTIMAL: "SUBOPTIMAL",
        GRB.USER_OBJ_LIMIT: "USER_OBJ_LIMIT",
    }
    return names.get(int(code), f"STATUS_{code}")


def _model_float_attr(m: gp.Model, attr: str, default: float = np.nan) -> float:
    try:
        return float(getattr(m, attr))
    except (gp.GurobiError, AttributeError, TypeError, ValueError):
        return float(default)


def _iis_constraint_metadata(name: str) -> dict[str, Any]:
    """Return lightweight metadata parsed from a named model constraint."""
    raw = str(name)
    families = (
        "c_country_balance",
        "c_node_balance",
        "c_inj_bus",
        "c_inj_balance",
        "c_ptdf",
        "c_fr_load_alloc",
        "c_country_net_export_guard",
        "c_country_shortage_export_guard",
        "c_ens_agg",
        "c_sys_res",
        "c_min_line_capacity_margin",
        "c_ac_cap_pos",
        "c_ac_cap_neg",
        "c_dc_cap_pos",
        "c_dc_cap_neg",
        "c_ohm_outage_pos",
        "c_ohm_outage_neg",
        "c_ohm",
        "c_group_therm_cap",
        "c_gas_link",
        "c_other_therm_link",
        "c_ror_cap",
        "c_hydro_cap",
        "c_bess_cap",
        "c_res_cap",
        "c_other_res_cap",
        "c_other_nonres_cap",
        "c_dsr_cap",
        "c_max_parallel_rev",
        "c_group_avail",
        "c_rev_one_start",
        "c_corr_active",
        "c_corr_total",
        "c_dc_active",
        "c_dc_total",
        "c_line_maint_country_limit",
        "c_line_maint_border_capacity",
        "c_country_self_supply",
    )
    family = next((prefix for prefix in families if raw.startswith(prefix + "_") or raw == prefix), raw.split("_", 1)[0])
    rest = raw[len(family) + 1 :] if raw.startswith(family + "_") else ""
    meta: dict[str, Any] = {"family": family}

    patterns: list[tuple[str, tuple[str, ...]]] = [
        (r"^(?P<year>-?\d+)_(?P<country>[A-Za-z0-9]+)_(?P<week>-?\d+)$", ("year", "country", "week")),
        (r"^(?P<year>-?\d+)_(?P<bus>.+)_(?P<week>-?\d+)$", ("year", "bus", "week")),
        (r"^(?P<year>-?\d+)_(?P<element_id>.+)_(?P<week>-?\d+)$", ("year", "element_id", "week")),
        (r"^(?P<country>[A-Za-z0-9]+)_(?P<week>-?\d+)$", ("country", "week")),
        (r"^(?P<element_id>.+)_(?P<week>-?\d+)$", ("element_id", "week")),
        (r"^(?P<week>-?\d+)$", ("week",)),
    ]
    for pattern, _fields in patterns:
        match = re.match(pattern, rest)
        if match:
            meta.update(match.groupdict())
            break
    for key in ("year", "week"):
        if key in meta:
            try:
                meta[key] = int(meta[key])
            except (TypeError, ValueError):
                pass
    return meta


def _write_iis_diagnostics(*, m: gp.Model, output_dir: Path) -> dict[str, Any]:
    """Write structured IIS diagnostics for hard-feasibility runs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fp_model_ilp = output_dir / "iis.ilp"
    m.write(str(fp_model_ilp))

    constr_rows: list[dict[str, Any]] = []
    for constr in m.getConstrs():
        if not constr.IISConstr:
            continue
        row = {
            "type": "lin_constr",
            "name": str(constr.ConstrName),
            "sense": str(constr.Sense),
            "rhs": _model_float_attr(constr, "RHS"),
        }
        row.update(_iis_constraint_metadata(str(constr.ConstrName)))
        constr_rows.append(row)

    bound_rows: list[dict[str, Any]] = []
    for var in m.getVars():
        if var.IISLB:
            bound_rows.append(
                {
                    "type": "var_lb",
                    "name": str(var.VarName),
                    "bound": _model_float_attr(var, "LB"),
                    "lb": _model_float_attr(var, "LB"),
                    "ub": _model_float_attr(var, "UB"),
                }
            )
        if var.IISUB:
            bound_rows.append(
                {
                    "type": "var_ub",
                    "name": str(var.VarName),
                    "bound": _model_float_attr(var, "UB"),
                    "lb": _model_float_attr(var, "LB"),
                    "ub": _model_float_attr(var, "UB"),
                }
            )

    df_constr = pd.DataFrame(constr_rows)
    df_bounds = pd.DataFrame(bound_rows)
    df_constr.to_csv(output_dir / "iis_constraints.csv", index=False, sep=";")
    df_bounds.to_csv(output_dir / "iis_variable_bounds.csv", index=False, sep=";")
    df_summary = pd.concat(
        [
            df_constr.assign(bound=np.nan, lb=np.nan, ub=np.nan) if not df_constr.empty else pd.DataFrame(),
            df_bounds.assign(family="variable_bound") if not df_bounds.empty else pd.DataFrame(),
        ],
        ignore_index=True,
        sort=False,
    )
    df_summary.to_csv(output_dir / "iis_summary.csv", index=False, sep=";")
    if not df_summary.empty and "family" in df_summary.columns:
        (
            df_summary.groupby(["type", "family"], dropna=False)
            .size()
            .reset_index(name="count")
            .sort_values(["type", "count", "family"], ascending=[True, False, True])
            .to_csv(output_dir / "iis_by_family.csv", index=False, sep=";")
        )
    return {
        "iis_constraints": len(constr_rows),
        "iis_variable_bounds": len(bound_rows),
        "iis_ilp": str(fp_model_ilp),
    }


def _is_finite_model_bound(value: float) -> bool:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(value) and abs(value) < 0.5 * float(GRB.INFINITY))


def _bounded_count_value(value: Any, *, upper: float | None = None, tol: float = 1.0e-6) -> float:
    val = _safe_float_value(value, default=0.0)
    if not np.isfinite(val):
        val = 0.0
    rounded = round(val)
    if abs(val - float(rounded)) <= float(tol):
        val = float(rounded)
    val = max(0.0, float(val))
    if upper is not None:
        val = min(float(upper), val)
    return float(val)


def _benders_run_status_name(*, converged: bool, termination_reason: str) -> str:
    if bool(converged):
        return f"BENDERS_CONVERGED_{str(termination_reason).upper()}"
    return f"BENDERS_NOT_CONVERGED_{str(termination_reason).upper()}"


def _long_revision_share_feasibility_rows(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    if not bool(ctx.get("long_revision_enabled", DEFAULT_LONG_REVISION_ENABLED)):
        return []
    min_share = float(ctx.get("long_revision_min_share", 0.0))
    max_share = float(ctx.get("long_revision_max_share", 1.0))
    if min_share <= 0.0 or (min_share <= 1.0 and max_share >= 1.0):
        return []

    countries = list(ctx["countries"])
    fuels = list(ctx["fuels"])
    groups_by_country = ctx["groups_by_country"]
    group_fuel = ctx["group_fuel"]
    cap_unit_mw = ctx["cap_unit_mw"]
    n_units = ctx["n_units"]
    tol = 1.0e-7
    rows: list[dict[str, Any]] = []

    for country in countries:
        country_groups = list(groups_by_country.get(country, []))
        for fuel in fuels:
            bucket_groups = [
                g for g in country_groups
                if str(group_fuel.get(g, "")).strip().upper() == str(fuel).strip().upper()
            ]
            if not bucket_groups:
                continue
            total_units = int(sum(int(n_units[g]) for g in bucket_groups))
            total_cap = float(sum(float(cap_unit_mw[g]) * int(n_units[g]) for g in bucket_groups))
            if total_cap <= 0.0:
                continue
            min_share_enforced = total_units > 1
            min_cap = min_share * total_cap if min_share_enforced else 0.0
            max_cap = max_share * total_cap
            reachable = {0.0}
            for g in bucket_groups:
                unit_cap = float(cap_unit_mw[g])
                group_units = int(n_units[g])
                next_reachable: set[float] = set()
                for base in reachable:
                    for n_long in range(group_units + 1):
                        value = base + float(n_long) * unit_cap
                        if value <= max_cap + tol:
                            next_reachable.add(round(value, 9))
                reachable = next_reachable
                if not reachable:
                    break
            feasible_values = [value for value in reachable if value >= min_cap - tol and value <= max_cap + tol]
            if feasible_values:
                continue
            reachable_values = sorted(reachable)
            nearest_below = max((value for value in reachable_values if value < min_cap - tol), default=np.nan)
            nearest_above = min((value for value in reachable_values if value > max_cap + tol), default=np.nan)
            rows.append(
                {
                    "country": str(country),
                    "fuel_code": str(fuel),
                    "groups": len(bucket_groups),
                    "units": int(total_units),
                    "total_cap": float(total_cap),
                    "min_share": float(min_share),
                    "max_share": float(max_share),
                    "min_share_enforced": int(bool(min_share_enforced)),
                    "min_cap": float(min_cap),
                    "max_cap": float(max_cap),
                    "nearest_reachable_below_min": float(nearest_below),
                    "nearest_reachable_above_max": float(nearest_above),
                    "group_ids": ",".join(str(g) for g in bucket_groups),
                }
            )
    return rows


def _validate_long_revision_share_feasibility(
    *,
    ctx: dict[str, Any],
    output_dir: Path,
    write_outputs: bool,
    label: str,
) -> None:
    if not bool(ctx.get("long_revision_enabled", DEFAULT_LONG_REVISION_ENABLED)):
        return
    if ctx.get("long_revision_target_share") is not None:
        target_rows = list(ctx.get("long_revision_target_rows", []))
        if target_rows and write_outputs:
            df_targets = pd.DataFrame(target_rows).sort_values(["country", "fuel_code"]).reset_index(drop=True)
            _write_output_frame(Path(output_dir), "long_revision_target_buckets.csv", df_targets)
        return

    rows = _long_revision_share_feasibility_rows(ctx)
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values(["country", "fuel_code"]).reset_index(drop=True)
    if write_outputs:
        _write_output_frame(Path(output_dir), "long_revision_share_infeasible_buckets.csv", df)
    preview = "; ".join(
        f"{row['country']}/{row['fuel_code']} units={row['units']} "
        f"range=[{row['min_cap']:.6g}, {row['max_cap']:.6g}]"
        for row in rows[:5]
    )
    raise ValueError(
        f"{label} infeasible before optimization: LONG_REVISION_MIN_SHARE="
        f"{float(ctx.get('long_revision_min_share', 0.0)):g} and LONG_REVISION_MAX_SHARE="
        f"{float(ctx.get('long_revision_max_share', 1.0)):g} cannot be satisfied by integer long-revision "
        f"unit counts for {len(rows)} country/fuel buckets. Examples: {preview}. "
        "Increase LONG_REVISION_MAX_SHARE, reduce LONG_REVISION_MIN_SHARE, or inspect "
        "long_revision_share_infeasible_buckets.csv."
    )


def _normalize_weather_weights(years: list[int], weights: dict[int, float]) -> dict[int, float]:
    raw = {int(y): max(0.0, float(weights.get(y, 0.0))) for y in years}
    total = sum(raw.values())
    if total <= 0.0:
        fallback = 1.0 / max(1, len(years))
        return {int(y): fallback for y in years}
    return {int(y): float(raw[y]) / total for y in years}


def _recourse_weights(ctx: dict[str, Any]) -> dict[int, float]:
    """Scenario weights of the recourse term in the active objective.

    The ENS objective weights scenarios by probability. The cost objective
    additionally weights each scenario by the hours it represents, which
    differ once a week is resolved into several load blocks.
    """
    weights = ctx.get("recourse_weight")
    return weights if weights else ctx["weather_weight"]


def _cost_recourse_weights(ctx: dict[str, Any]) -> dict[int, float]:
    """Scenario probability times represented hours, used by cost objectives."""
    weights = ctx.get("cost_recourse_weight")
    return weights if weights else ctx["weather_weight"]


def _activate_recourse_objective(ctx: dict[str, Any], recourse_objective: str) -> None:
    """Record which recourse function the weekly dispatch problems minimize."""
    if recourse_objective not in {"ens", "system_cost"}:
        raise ValueError(f"Unsupported recourse objective: {recourse_objective!r}")
    ctx["recourse_objective"] = str(recourse_objective)
    ctx["recourse_weight"] = dict(
        _cost_recourse_weights(ctx) if recourse_objective == "system_cost" else ctx["weather_weight"]
    )


def _dispatch_cost_coefficients(ctx: dict[str, Any]) -> dict[str, Any]:
    """Objective coefficients of the cost recourse per solver power unit.

    Values are million EUR per hour for one unit of the scaled power
    variables. Renewable, hydro and storage output carries no cost.
    """
    scale = float(ctx.get("power_scale_to_mw", 1.0)) / COST_OBJECTIVE_EUR_PER_UNIT
    missing = float(ctx.get("missing_marginal_cost_eur_mwh", DEFAULT_MISSING_MARGINAL_COST_EUR_MWH))
    group_cost = ctx.get("group_marginal_cost_eur_mwh", {})
    other_nonres_cost = ctx.get("other_nonres_marginal_cost_cn_bus", {})
    return {
        "group": {
            str(g): float(group_cost.get(g, missing)) * scale
            for g in ctx["groups"]
        },
        "other_nonres": {
            (str(c), str(n)): float(other_nonres_cost.get((c, n), missing)) * scale
            for c in ctx["countries"]
            for n in ctx["bus_by_country"].get(c, [])
        },
        "dsr": float(ctx.get("dsr_activation_cost_eur_mwh", DEFAULT_DSR_ACTIVATION_COST_EUR_MWH)) * scale,
        "ens": float(ctx.get("voll_eur_mwh", DEFAULT_VOLL_EUR_MWH)) * scale,
    }


def _eval_objectives(obj_expr: dict[str, gp.LinExpr | gp.Var]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, expr in obj_expr.items():
        try:
            out[str(key)] = float(expr.X) if isinstance(expr, gp.Var) else float(expr.getValue())
        except (AttributeError, TypeError, ValueError, gp.GurobiError):
            out[str(key)] = float("nan")
    return out


def _objective_output_columns(objective_values: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in objective_values.items():
        out[str(key)] = float(value)
    return out


def _safe_float_value(value: Any, default: float = np.nan) -> float:
    try:
        if value is None or pd.isna(value):
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _safe_int_value(value: Any, default: int = 0) -> int:
    try:
        if value is None or pd.isna(value):
            return int(default)
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _is_nuclear_revision_category(*, fuel_code: Any, tech: Any) -> bool:
    fuel = str(fuel_code or "").strip().upper()
    tech_norm = str(tech or "").strip().upper()
    return fuel == "B14" or "NUCLEAR" in fuel or tech_norm == "NUCLEAR" or "NUCLEAR" in tech_norm


def _cap_non_nuclear_long_revision_duration(*, duration: Any, fuel_code: Any, tech: Any) -> int:
    duration_int = max(1, _safe_int_value(duration, 1))
    if _is_nuclear_revision_category(fuel_code=fuel_code, tech=tech):
        return duration_int
    return min(duration_int, MAX_LONG_REV_DUR_NON_NUCLEAR_WEEKS)


def _chp_revision_start_allowed(
    *,
    start_week: int,
    duration_weeks: int,
    winter_weeks: set[int] | list[int] | tuple[int, ...],
) -> bool:
    winter_set = {int(w) for w in winter_weeks}
    if not winter_set:
        return True
    duration = max(1, int(duration_weeks))
    active_weeks = range(int(start_week), int(start_week) + duration)
    return all(int(week) not in winter_set for week in active_weeks)


def _normalize_winter_protected_fuel_codes(value: set[str] | list[str] | tuple[str, ...] | str | None) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        parts = [part.strip() for part in value.replace(";", ",").split(",")]
    else:
        parts = [str(part).strip() for part in value]
    return {part.upper() for part in parts if part}


def _is_winter_protected_group(
    *,
    group: str,
    group_chp: dict[str, bool],
    group_fuel: dict[str, str],
    winter_protect_chp: bool,
    winter_protected_fuel_codes: set[str],
) -> bool:
    if bool(winter_protect_chp) and bool(group_chp.get(str(group), False)):
        return True
    fuel = str(group_fuel.get(str(group), "")).strip().upper()
    return fuel in {str(code).strip().upper() for code in winter_protected_fuel_codes}


def _result_sol_count(result: dict[str, Any] | None) -> int:
    return _safe_int_value((result or {}).get("sol_count", 0), 0)


def _result_status_name(result: dict[str, Any] | None) -> str:
    result = result or {}
    if "status_name" in result:
        return str(result.get("status_name"))
    if "status" in result:
        return _status_str(_safe_int_value(result.get("status"), -1))
    return "UNKNOWN"


def _require_context_keys(ctx: dict[str, Any], *, label: str, keys: list[str] | tuple[str, ...]) -> None:
    missing = [key for key in keys if key not in ctx]
    if missing:
        raise KeyError(f"{label} missing required context keys: {missing}")


SOLUTION_OUTPUT_CONTEXT_KEYS: tuple[str, ...] = (
    "years",
    "weeks",
    "countries",
    "peak_load",
    "weather_weight",
    "power_scale_to_mw",
    "max_line_maint_units_per_country_week",
    "max_line_maint_units_per_country_week_by_country",
    "max_line_maint_units_per_country_week_by_source_country",
    "fr_req",
    "groups",
    "group_country",
    "group_bus",
    "group_fuel",
    "group_tech",
    "group_chp",
    "n_units",
    "cap_unit_mw",
    "cap_total_mw",
    "dur_rev_group",
    "dur_rev_group_long",
    "group_members",
    "buses",
    "bus_country",
    "ac_corr",
    "ac_ends",
    "ac_fmax",
    "ac_npar",
    "dc_links",
    "dc_ends",
    "dc_pmax",
    "dc_poles",
    "freq_corr",
    "dur_corr",
    "freq_dc",
    "dur_dc",
    "peak_load_bus",
    "peak_load_cn_bus",
    "bess_cap_cn_bus",
    "hydro_stor_cn_bus",
    "hydro_ror_cn_bus",
    "res_avail_cn_bus",
    "other_res_cn_bus",
    "other_nonres_cn_bus",
    "dsr_cap_cn_bus",
    "bus_by_country",
    "sync_areas",
    "sync_area_buses",
    "sync_area_countries",
    "bus_sync_area",
    "inertia_proximity",
    "group_inertia_h",
    "group_inertia_loading_factor",
    "hydro_stor_inertia_h",
    "hydro_ror_inertia_h",
    "gas_fuel_codes",
    "omega",
    "load_exp",
    "capacity_reserve_support_exp",
    "europe_gross_reserve",
    "capacity_reserve_slack_penalty_m",
    "country_self_supply_min_margin",
    "country_self_supply_hard",
    "country_self_supply_slack_penalty_m",
    "network_mode",
    "flow_formulation",
    "line_maint_max_border_maint_capacity_share",
    "line_max_loading_factor",
    "allow_ens",
    "long_revision_min_share",
    "long_revision_max_share",
    "bess_avail",
)


BENDERS_ITERATION_COLUMNS: list[str] = [
    "objective_stage",
    "objective_key",
    "stage_iteration",
    "iteration",
    "master_status",
    "master_status_name",
    "master_sol_count",
    "master_obj",
    "master_obj_bound",
    "master_mip_gap",
    "master_mip_gap_target",
    "master_solve_certified",
    "upper_bound_source",
    "lower_bound_source",
    "lower_bound",
    "best_upper_bound",
    "stage_objective_value",
    "stage_objective_optimization_value",
    "prior_stage_caps_satisfied",
    "recourse_feasible",
    "country_self_supply_slack_total",
    "country_self_supply_slack_rel",
    "recourse_total",
    "cuts_added",
    "aggregate_cuts_added",
    "cuts_removed",
    "cuts_candidate",
    "max_violation",
    "max_feasibility_slack",
    "relative_gap",
    "absolute_gap",
    "gap_threshold",
    "runtime_s",
    "node_count",
    "objective_mode",
    "n_workers",
    "top_k_cuts",
    "hard_violation_tol",
    "benders_beta_tolerance",
    "stabilization",
    "stabilization_active",
    "center_updated",
    "upper_bound_improved",
    "trust_radius",
    "trust_radius_min",
    "trust_radius_max",
]


BENDERS_SUBPROBLEM_COLUMNS: list[str] = [
    "objective_stage",
    "objective_key",
    "stage_iteration",
    "iteration",
    "cut_type",
    "year",
    "week",
    "eta_master",
    "subproblem_obj",
    "weighted_subproblem_obj",
    "violation",
    "weighted_violation",
    "feasibility_slack",
    "balance_feasibility_slack",
    "big_m_flow_factor",
    "subproblem_big_m_retry_count",
]


BENDERS_CUT_COLUMNS: list[str] = [
    "objective_stage",
    "objective_key",
    "stage_iteration",
    "iteration",
    "cut_type",
    "year",
    "week",
    "alpha",
    "n_beta_group",
    "n_beta_country_export_allowed",
    "n_beta_m_corr",
    "n_beta_m_dc",
    "subproblem_obj",
    "eta_master",
    "violation",
    "weighted_violation",
    "selected",
    "selection_reason",
    "selection_rank",
    "big_m_flow_factor",
    "subproblem_big_m_retry_count",
]


def _convert_output_power_columns_to_mw(df: pd.DataFrame | None, factor: float) -> pd.DataFrame | None:
    if df is None or df.empty or abs(float(factor) - 1.0) <= 1e-12:
        return df
    out = df.copy()
    explicit_power_cols = {
        "weighted_ens",
        "reserve_weighted",
        "installed_capacity",
    }
    for col in out.columns:
        col_l = str(col).lower()
        if col_l.startswith("power_scale"):
            continue
        if col_l.endswith(("_mw", "_mws")) or col_l in explicit_power_cols:
            out[col] = pd.to_numeric(out[col], errors="coerce") * float(factor)
    return out


def _optional_float_output(value: Any) -> float:
    if value is None:
        return float(np.nan)
    return float(value)


def _build_output_suffix(
    *,
    ntc: bool,
    line_maint: bool,
    output_suffix: str | None = None,
) -> str:
    if output_suffix is not None:
        return str(output_suffix)
    suffix = ""
    if ntc:
        suffix += "_ntc"
    if line_maint:
        suffix += "_linemaint"
    return suffix


def _apply_gurobi_parameters(
    *,
    m: gp.Model,
    mip_gap: float,
    time_limit_s: float,
    cuts: int,
    mip_focus: int,
    heuristics: float,
    method: int,
    presolve: int,
    integrality_focus: int,
    numeric_focus: int = 0,
    threads: int | None = None,
    crossover: int | None = None,
    node_method: int | None = None,
    no_rel_heur_work: float | None = None,
) -> None:
    m.Params.OutputFlag = 1
    m.Params.DisplayInterval = 1
    m.Params.MIPGap = float(mip_gap)
    m.Params.TimeLimit = float(time_limit_s)
    m.Params.Cuts = int(cuts)
    if int(mip_focus) >= 0:
        m.Params.MIPFocus = int(mip_focus)
    if float(heuristics) >= 0.0:
        m.Params.Heuristics = float(heuristics)
    m.Params.Method = int(method)
    if node_method is not None:
        m.Params.NodeMethod = int(node_method)
    if crossover is not None:
        m.Params.Crossover = int(crossover)
    m.Params.Presolve = int(presolve)
    if int(integrality_focus) >= 0:
        m.Params.IntegralityFocus = int(integrality_focus)
    m.Params.NumericFocus = int(numeric_focus)
    if no_rel_heur_work is not None:
        m.Params.NoRelHeurWork = float(no_rel_heur_work)
    if threads is not None and int(threads) > 0:
        m.Params.Threads = int(threads)


def _write_solution_checkpoint(*, m: gp.Model, output_dir: Path) -> Path:
    """Atomically persist the incumbent before any result extraction runs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "gurobi_incumbent.sol"
    temporary_path = output_dir / ".gurobi_incumbent.tmp.sol"
    try:
        temporary_path.unlink(missing_ok=True)
        m.write(str(temporary_path))
        os.replace(temporary_path, checkpoint_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    _opf_log(f"Gurobi incumbent checkpoint written: {checkpoint_path}")
    return checkpoint_path


def _optimize_configured_model(
    *,
    m: gp.Model,
    obj_expr: dict[str, gp.LinExpr],
    objective_mode: str,
    stage_values: dict[str, Any],
    compute_iis: bool,
    write_outputs: bool,
    output_dir: Path,
    callback=None,
) -> dict[str, Any]:
    _opf_log(f"Starting Gurobi optimize: model={m.ModelName}, objective_mode={objective_mode}")
    optimize_start = time.perf_counter()
    cycle_flow = getattr(m, "_cycle_formulation", None)
    if cycle_flow is not None:
        from .cycle_flow import CombinedFlowCallback

        cycle_flow.prepare()
        callback = CombinedFlowCallback(cycle_flow, callback)

    def optimize_once():
        try:
            if callback is None:
                m.optimize()
            else:
                m.optimize(callback)
                if callback.error is not None:
                    raise RuntimeError("AC cycle-flow/cycle-cut separation failed") from callback.error
            if cycle_flow is not None and m.SolCount > 0:
                cycle_flow.validate_incumbent()
        finally:
            if cycle_flow is not None and write_outputs:
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                (Path(output_dir) / "cycle_formulation_diagnostics.json").write_text(
                    json.dumps(cycle_flow.stats, indent=2), encoding="utf-8"
                )

    optimize_once()
    optimize_wall_s = time.perf_counter() - optimize_start

    sol_count = int(getattr(m, "SolCount", 0))
    has_solution = sol_count > 0
    solution_checkpoint = (
        _write_solution_checkpoint(m=m, output_dir=Path(output_dir))
        if has_solution and write_outputs
        else None
    )
    objective_values = _eval_objectives(obj_expr) if has_solution else {}
    _opf_log(
        f"Gurobi optimize complete: model={m.ModelName}, status={_status_str(int(m.Status))}, "
        f"sol_count={sol_count}, gurobi_runtime={float(getattr(m, 'Runtime', np.nan)):.3f}s, "
        f"wall_runtime={optimize_wall_s:.3f}s"
    )
    if write_outputs:
        _append_phase_time(
            Path(output_dir),
            ref_year=None,
            phase="gurobi_optimize",
            runtime_s=optimize_wall_s,
            details={
                "model": str(m.ModelName),
                "status": _status_str(int(m.Status)),
                "sol_count": sol_count,
                "gurobi_runtime_s": float(getattr(m, "Runtime", np.nan)),
            },
        )
    if (not has_solution) and compute_iis and m.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
        _opf_log(f"No solution found; starting IIS check for model={m.ModelName}")
        m.Params.DualReductions = 0
        optimize_once()
        if m.Status == GRB.INFEASIBLE:
            _opf_log(f"Computing IIS for model={m.ModelName}")
            m.computeIIS()
            if write_outputs:
                iis_info = _write_iis_diagnostics(m=m, output_dir=Path(output_dir))
                _opf_log(
                    "IIS written: "
                    f"{iis_info['iis_ilp']}, iis_summary.csv, iis_constraints.csv, "
                    f"iis_variable_bounds.csv, iis_by_family.csv "
                    f"(constraints={iis_info['iis_constraints']}, "
                    f"variable_bounds={iis_info['iis_variable_bounds']})"
                )

    return {
        "sol_count": int(getattr(m, "SolCount", 0)),
        "has_solution": int(getattr(m, "SolCount", 0)) > 0,
        "solution_checkpoint": (
            None if solution_checkpoint is None else str(solution_checkpoint)
        ),
        "objective_values": objective_values if int(getattr(m, "SolCount", 0)) > 0 else {},
        "stage_values": stage_values,
    }


def _coerce_output_frame(
    df: pd.DataFrame | None,
    *,
    label: str,
    columns: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    if df is None:
        _opf_log(f"Output frame missing for {label}; writing empty CSV.")
        out = pd.DataFrame()
    elif isinstance(df, pd.DataFrame):
        out = df.copy()
    else:
        _opf_log(f"Output frame {label} is {type(df).__name__}; coercing to DataFrame.")
        try:
            out = pd.DataFrame(df)
        except ValueError:
            out = pd.DataFrame([df]) if isinstance(df, dict) else pd.DataFrame()

    if columns:
        expected = [str(col) for col in columns]
        for col in expected:
            if col not in out.columns:
                out[col] = np.nan
        extra = [col for col in out.columns if col not in expected]
        out = out.loc[:, expected + extra]
    return out


def _write_output_frame(
    output_dir: Path,
    filename: str,
    df: pd.DataFrame | None,
    *,
    columns: list[str] | tuple[str, ...] | None = None,
) -> None:
    frame = _coerce_output_frame(df, label=filename, columns=columns)
    # Publish only a complete CSV. A failed SMB write must not leave an empty
    # final result that downstream code could mistake for a completed export.
    target = output_dir / filename
    for attempt in range(3):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=output_dir,
                prefix=".result_", suffix=".tmp", delete=False,
            ) as handle:
                temporary = Path(handle.name)
                frame.to_csv(handle, index=False, sep=";")
            os.replace(temporary, target)
            return
        except OSError as exc:
            if os.name != "nt" or exc.errno not in {13, 16, 22} or attempt == 2:
                raise
            _opf_log(f"Retrying result export after filesystem error: {target}: {exc}")
            time.sleep(attempt + 1)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
