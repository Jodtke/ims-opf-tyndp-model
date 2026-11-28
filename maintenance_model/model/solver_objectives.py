"""Adequacy, maintenance-margin, inertia, and lexicographic objective terms.

Objective expressions use the solver power scale. Relative objectives normalize
by their documented demand/capacity denominators; ENS is not annualized here.
See docs/methods.md for mathematical conventions and method attribution."""

from __future__ import annotations

from typing import Any

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .solver_common import (
    BASE_OBJECTIVE_KEYS,
    COST_OBJECTIVE_KEYS,
    ENS_DEPENDENT_OBJECTIVE_KEYS,
    EUROPE_RELIABILITY_OBJECTIVE_KEYS,
    MAXIMIZED_OBJECTIVE_KEYS,
    OBJECTIVE_ALIASES,
    _cost_recourse_weights,
    _dispatch_cost_coefficients,
    _safe_float_value,
)


def _default_objective_order(*, include_f2: bool) -> tuple[str, ...]:
    return (
        ("ens",)
        if include_f2
        else ("europe_reliability_index",)
    )


def _canonical_objective_key(key: str) -> str:
    raw = str(key)
    return OBJECTIVE_ALIASES.get(raw, raw)


def _objective_value_from_dict(values: dict[str, Any], key: str, default: float = np.nan) -> float:
    canonical = _canonical_objective_key(key)
    if canonical in values:
        return _safe_float_value(values.get(canonical), default=default)
    for alias, target in OBJECTIVE_ALIASES.items():
        if target == canonical and alias in values:
            return _safe_float_value(values.get(alias), default=default)
    return float(default)


def _validate_objective_keys(
    *,
    include_f2: bool,
    primary_obj: str,
    objective_order: tuple[str, ...] | list[str] | None,
) -> tuple[str, ...] | list[str] | None:
    # The cost objective prices shortage with VOLL, so it needs the same ENS
    # variables as the scarcity objectives.
    recourse_keys = (set(ENS_DEPENDENT_OBJECTIVE_KEYS) | set(COST_OBJECTIVE_KEYS)) if include_f2 else set()
    allowed_primary = set(BASE_OBJECTIVE_KEYS) | recourse_keys
    primary = _canonical_objective_key(primary_obj)
    if primary not in allowed_primary:
        raise ValueError(f"primary_obj={primary_obj!r} is not allowed for the enabled objectives {sorted(allowed_primary)}.")
    if objective_order is None:
        return None
    order = tuple(_canonical_objective_key(str(key)) for key in objective_order)
    if not order:
        raise ValueError("objective_order must not be empty.")
    duplicates = sorted({key for key in order if order.count(key) > 1})
    if duplicates:
        raise ValueError(f"objective_order contains duplicate objective keys: {duplicates}.")
    allowed = set(BASE_OBJECTIVE_KEYS) | recourse_keys
    unknown = [key for key in order if key not in allowed]
    if unknown:
        raise ValueError(f"objective_order contains disabled/unknown objective keys: {unknown}.")
    return order


def _requested_objective_keys(
    *,
    primary_obj: str,
    objective_order: tuple[str, ...] | list[str] | None,
    objective_caps: dict[str, float] | None = None,
) -> set[str]:
    keys = {_canonical_objective_key(primary_obj)}
    if objective_order is not None:
        keys.update(_canonical_objective_key(str(key)) for key in objective_order)
    if objective_caps:
        keys.update(_canonical_objective_key(str(key)) for key in objective_caps)
    return keys


def _recourse_objective_for_keys(
    *,
    primary_obj: str,
    objective_order: tuple[str, ...] | list[str] | None,
    objective_caps: dict[str, float] | None = None,
    single_recourse_function: bool = False,
) -> str:
    """Return which quantity the weekly dispatch recourse minimizes.

    The compact MIP holds dispatch variables and can express ENS and cost side
    by side. A decomposition estimates one recourse function per scenario
    week, so there the two families must not be mixed.
    """
    keys = _requested_objective_keys(
        primary_obj=primary_obj,
        objective_order=objective_order,
        objective_caps=objective_caps,
    )
    uses_cost = bool(keys & COST_OBJECTIVE_KEYS)
    if single_recourse_function and uses_cost and keys & ENS_DEPENDENT_OBJECTIVE_KEYS:
        raise ValueError(
            "The decomposition estimates a single recourse function: objective keys "
            f"{sorted(keys & COST_OBJECTIVE_KEYS)} cannot be combined with "
            f"{sorted(keys & ENS_DEPENDENT_OBJECTIVE_KEYS)}."
        )
    return "system_cost" if uses_cost else "ens"


def _objective_uses_europe_reliability(
    *,
    primary_obj: str,
    objective_order: tuple[str, ...] | list[str] | None,
    objective_caps: dict[str, float] | None = None,
) -> bool:
    keys = {_canonical_objective_key(primary_obj)}
    if objective_order is not None:
        keys.update(_canonical_objective_key(str(key)) for key in objective_order)
    if objective_caps:
        keys.update(_canonical_objective_key(str(key)) for key in objective_caps)
    return bool(keys & EUROPE_RELIABILITY_OBJECTIVE_KEYS)


def _capacity_reserve_total_expected_load(
    *,
    load_exp: dict[tuple[str, int], float],
    countries: list[str],
    weeks: list[int],
) -> float:
    return max(1.0e-6, sum(max(0.0, float(load_exp.get((c, w), 0.0))) for c in countries for w in weeks))


def _capacity_margin_load_denom(load_exp: dict[tuple[str, int], float], country: str, week: int) -> float:
    return max(1.0e-6, float(load_exp.get((country, week), 0.0)))


def _build_europe_gross_reserve(
    *,
    weeks: list[int],
    countries: list[str],
    groups: list[str],
    n_units: dict[str, int],
    cap_unit_mw: dict[str, float],
    load_exp: dict[tuple[str, int], float],
    capacity_reserve_support_exp: dict[tuple[str, int], float],
    fr_req: dict[str, float],
    require_positive: bool = True,
) -> dict[int, float]:
    """Compute the pre-maintenance Europe-wide reserve denominator by week.

    Installed thermal capacity plus expected nonthermal support is reduced
    by demand and reserve requirements. A positive denominator is necessary
    for the net/gross reliability ratio; it is not installed-capacity
    availability and must not be interpreted as a percentage bounded by one.
    """
    installed_thermal = sum(float(cap_unit_mw[g]) * int(n_units[g]) for g in groups)
    gross_reserve: dict[int, float] = {}
    for w in weeks:
        # Non-thermal support reduces residual demand; only thermal availability
        # changes between gross and maintenance-adjusted net reserve.
        value = (
            float(installed_thermal)
            + sum(float(capacity_reserve_support_exp[(c, w)]) for c in countries)
            - sum(float(load_exp[(c, w)]) for c in countries)
            - sum(float(fr_req.get(c, 0.0)) for c in countries)
        )
        if require_positive and value <= 1.0e-6:
            raise RuntimeError(
                "The Europe-wide gross reserve required by the reliability index "
                f"is non-positive in week {int(w) + 1}: {value:.6g}."
            )
        gross_reserve[int(w)] = float(value)
    return gross_reserve


def _installed_line_capacity_total(
    *,
    ac_corr: list[str],
    ac_fmax: dict[str, float],
    dc_links: list[str],
    dc_pmax: dict[str, float],
) -> float:
    total = sum(max(0.0, float(ac_fmax.get(l, 0.0))) for l in ac_corr)
    total += sum(max(0.0, float(dc_pmax.get(k, 0.0))) for k in dc_links)
    return float(total)


def _line_available_capacity_expr(
    *,
    week: int,
    ac_corr: list[str],
    ac_fmax: dict[str, float],
    ac_npar: dict[str, int],
    m_corr: gp.tupledict,
    dc_links: list[str],
    dc_pmax: dict[str, float],
    dc_poles: dict[str, int],
    m_dc: gp.tupledict,
) -> gp.LinExpr:
    expr = gp.LinExpr()
    for l in ac_corr:
        total_cap = max(0.0, float(ac_fmax.get(l, 0.0)))
        single_cap = total_cap / max(1, int(ac_npar.get(l, 1)))
        expr += total_cap - single_cap * m_corr[l, week]
    for k in dc_links:
        total_cap = max(0.0, float(dc_pmax.get(k, 0.0)))
        single_cap = total_cap / max(1, int(dc_poles.get(k, 1)))
        expr += total_cap - single_cap * m_dc[k, week]
    return expr


def _installed_thermal_inertia_potential(
    *,
    groups: list[str],
    n_units: dict[str, int],
    cap_unit_mw: dict[str, float],
    group_inertia_h: dict[str, float],
    group_inertia_loading_factor: dict[str, float],
) -> float:
    return float(
        sum(
            max(0.0, float(group_inertia_h.get(g, 0.0)))
            * min(1.0, max(0.0, float(group_inertia_loading_factor.get(g, 1.0))))
            * max(0.0, float(cap_unit_mw.get(g, 0.0)))
            * max(0, int(n_units.get(g, 0)))
            for g in groups
        )
    )


def _available_thermal_inertia_expr(
    *,
    week: int,
    groups: list[str],
    cap_unit_mw: dict[str, float],
    group_inertia_h: dict[str, float],
    group_inertia_loading_factor: dict[str, float],
    a_group: gp.tupledict,
) -> gp.LinExpr:
    return gp.quicksum(
        max(0.0, float(group_inertia_h.get(g, 0.0)))
        * min(1.0, max(0.0, float(group_inertia_loading_factor.get(g, 1.0))))
        * max(0.0, float(cap_unit_mw.get(g, 0.0)))
        * a_group[g, int(week)]
        for g in groups
    )


def _line_capacity_margin_metrics(
    *, weeks, ac_corr, ac_fmax, ac_npar, dc_links, dc_pmax, dc_poles,
    maintained_ac, maintained_dc,
) -> dict[str, float]:
    """Subtract offline circuits or poles from their full corridor ratings in each week."""
    installed = _installed_line_capacity_total(
        ac_corr=ac_corr,
        ac_fmax=ac_fmax,
        dc_links=dc_links,
        dc_pmax=dc_pmax,
    )
    if installed <= 0.0:
        return {
            "installed_capacity_mw": 0.0,
            "min_available_capacity_mw": 0.0,
            "mean_available_capacity_mw": 0.0,
            "z": 0.0,
            "weighted_margin": 0.0,
        }
    weekly_available: list[float] = []
    for week in weeks:
        offline_ac_capacity = sum(
            max(0.0, float(ac_fmax.get(line, 0.0))) / max(1, int(ac_npar.get(line, 1)))
            * float(maintained_ac(line, week))
            for line in ac_corr
        )
        offline_dc_capacity = sum(
            max(0.0, float(dc_pmax.get(link, 0.0))) / max(1, int(dc_poles.get(link, 1)))
            * float(maintained_dc(link, week))
            for link in dc_links
        )
        weekly_available.append(max(0.0, installed - offline_ac_capacity - offline_dc_capacity))
    min_available = min(weekly_available) if weekly_available else 0.0
    mean_available = float(np.mean(weekly_available)) if weekly_available else 0.0
    return {
        "installed_capacity_mw": float(installed),
        "min_available_capacity_mw": float(min_available),
        "mean_available_capacity_mw": float(mean_available),
        "z": float(min_available) / float(installed),
        "weighted_margin": float(mean_available) / float(installed),
    }


def _line_capacity_margin_solution_metrics(
    *,
    weeks: list[int],
    ac_corr: list[str],
    ac_fmax: dict[str, float],
    ac_npar: dict[str, int],
    m_corr: gp.tupledict,
    dc_links: list[str],
    dc_pmax: dict[str, float],
    dc_poles: dict[str, int],
    m_dc: gp.tupledict,
) -> dict[str, float]:
    return _line_capacity_margin_metrics(
        weeks=weeks, ac_corr=ac_corr, ac_fmax=ac_fmax, ac_npar=ac_npar,
        dc_links=dc_links, dc_pmax=dc_pmax, dc_poles=dc_poles,
        maintained_ac=lambda line, week: m_corr[line, week].X,
        maintained_dc=lambda link, week: m_dc[link, week].X,
    )


def _line_capacity_margin_fixed_state_metrics(
    *,
    ctx: dict[str, Any],
    fixed_state: dict[str, dict[Any, float]],
) -> dict[str, float]:
    offline_ac = fixed_state.get("m_corr", {})
    offline_dc = fixed_state.get("m_dc", {})
    return _line_capacity_margin_metrics(
        weeks=ctx["weeks"], ac_corr=ctx["ac_corr"], ac_fmax=ctx["ac_fmax"], ac_npar=ctx["ac_npar"],
        dc_links=ctx["dc_links"], dc_pmax=ctx["dc_pmax"], dc_poles=ctx["dc_poles"],
        maintained_ac=lambda line, week: offline_ac.get((line, week), 0.0),
        maintained_dc=lambda link, week: offline_dc.get((link, week), 0.0),
    )


def _normalize_optional_nonnegative_float(value: Any, *, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be None or a non-negative float.") from exc
    if not np.isfinite(normalized):
        return None
    if normalized < 0.0:
        raise ValueError(f"{name} must be non-negative.")
    return float(normalized)


def _normalize_optional_share(value: Any, *, name: str) -> float | None:
    share = _normalize_optional_nonnegative_float(value, name=name)
    if share is None:
        return None
    if share > 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")
    return float(share)


def _reachable_long_revision_cap_values(
    *,
    groups: list[str],
    cap_unit_mw: dict[str, float],
    n_units: dict[str, int],
) -> list[float]:
    reachable = {0.0}
    for g in groups:
        unit_cap = float(cap_unit_mw[g])
        group_units = int(n_units[g])
        next_reachable: set[float] = set()
        for base in reachable:
            for n_long in range(group_units + 1):
                next_reachable.add(round(float(base) + float(n_long) * unit_cap, 9))
        reachable = next_reachable
    return sorted(reachable)


def _build_long_revision_target_plan(
    *,
    countries: list[str],
    fuels: list[str],
    groups_by_country: dict[str, list[str]],
    group_fuel: dict[str, str],
    cap_unit_mw: dict[str, float],
    n_units: dict[str, int],
    target_share: float | None,
) -> tuple[dict[tuple[str, str], float], list[dict[str, Any]]]:
    if target_share is None:
        return {}, []

    target_by_bucket: dict[tuple[str, str], float] = {}
    rows: list[dict[str, Any]] = []
    for country in countries:
        for fuel in fuels:
            bucket_groups = [
                g for g in groups_by_country.get(country, [])
                if str(group_fuel.get(g, "")).strip().upper() == str(fuel).strip().upper()
            ]
            if not bucket_groups:
                continue
            total_cap = float(sum(float(cap_unit_mw[g]) * int(n_units[g]) for g in bucket_groups))
            if total_cap <= 0.0:
                continue
            target_cap = float(target_share) * total_cap
            reachable_values = _reachable_long_revision_cap_values(
                groups=bucket_groups,
                cap_unit_mw=cap_unit_mw,
                n_units=n_units,
            )
            selected_cap = min(reachable_values, key=lambda value: (abs(float(value) - target_cap), float(value)))
            fuel_key = str(fuel).strip().upper()
            target_by_bucket[(str(country), fuel_key)] = float(selected_cap)
            rows.append(
                {
                    "country": str(country),
                    "fuel_code": fuel_key,
                    "groups": len(bucket_groups),
                    "units": int(sum(int(n_units[g]) for g in bucket_groups)),
                    "total_cap_mw": float(total_cap),
                    "target_share": float(target_share),
                    "target_cap_mw": float(target_cap),
                    "selected_cap_mw": float(selected_cap),
                    "selected_share": float(selected_cap) / float(total_cap),
                    "abs_gap_mw": abs(float(selected_cap) - float(target_cap)),
                    "group_ids": ",".join(str(g) for g in bucket_groups),
                }
            )
    return target_by_bucket, rows


def _country_self_supply_slack_rel_expression(
    *,
    slack_country_self_supply: gp.tupledict | None,
    load_exp: dict[tuple[str, int], float],
    omega: dict[tuple[str, int], float],
    countries: list[str],
    weeks: list[int],
) -> gp.LinExpr:
    if slack_country_self_supply is None:
        return gp.LinExpr(0.0)
    return gp.quicksum(
        float(omega.get((c, w), 0.0))
        * slack_country_self_supply[c, w]
        / _capacity_margin_load_denom(load_exp, c, w)
        for c in countries
        for w in weeks
    )


def _country_self_supply_slack_power_expression(
    *,
    slack_country_self_supply: gp.tupledict | None,
    countries: list[str],
    weeks: list[int],
) -> gp.LinExpr:
    if slack_country_self_supply is None:
        return gp.LinExpr(0.0)
    return gp.quicksum(slack_country_self_supply[c, w] for c in countries for w in weeks)


def _country_self_supply_slack_solution_metrics(
    *,
    slack_country_self_supply: gp.tupledict | None,
    load_exp: dict[tuple[str, int], float],
    omega: dict[tuple[str, int], float],
    countries: list[str],
    weeks: list[int],
) -> dict[str, float]:
    if slack_country_self_supply is None:
        return {"total": 0.0, "rel": 0.0}
    total = 0.0
    rel = 0.0
    for c in countries:
        for w in weeks:
            value = float(slack_country_self_supply[c, w].X)
            total += value
            rel += float(omega.get((c, w), 0.0)) * value / _capacity_margin_load_denom(load_exp, c, w)
    return {"total": float(total), "rel": float(rel)}


def _country_self_supply_slack_fixed_state_metrics(
    *,
    ctx: dict[str, Any],
    fixed_state: dict[str, dict[Any, float]],
) -> dict[str, float]:
    values = fixed_state.get("slack_country_self_supply", {})
    if not values:
        return {"total": 0.0, "rel": 0.0}
    total = 0.0
    rel = 0.0
    for c in ctx["countries"]:
        for w in ctx["weeks"]:
            value = float(values.get((c, w), 0.0))
            total += value
            rel += (
                float(ctx["omega"].get((c, w), 0.0))
                * value
                / _capacity_margin_load_denom(ctx["load_exp"], c, w)
            )
    return {"total": float(total), "rel": float(rel)}


def _europe_reliability_from_fixed_state(
    *,
    ctx: dict[str, Any],
    fixed_state: dict[str, dict[Any, float]],
) -> dict[str, float]:
    countries = list(ctx["countries"])
    weeks = list(ctx["weeks"])
    groups = list(ctx["groups"])
    group_country = ctx["group_country"]
    cap_unit_mw = ctx["cap_unit_mw"]
    load_exp = ctx["load_exp"]
    support_exp = ctx["capacity_reserve_support_exp"]
    fr_req = ctx["fr_req"]
    omega = ctx["omega"]
    a_group = fixed_state.get("a_group", {})
    country_self_supply_min_margin = _normalize_optional_nonnegative_float(
        ctx.get("country_self_supply_min_margin"),
        name="country_self_supply_min_margin",
    )
    europe_net_reserve = {int(w): 0.0 for w in weeks}
    self_supply_slack_total = 0.0
    self_supply_slack_rel = 0.0
    for c in countries:
        for w in weeks:
            avail_therm = sum(
                float(cap_unit_mw[g]) * float(a_group.get((g, w), 0.0))
                for g in groups
                if group_country[g] == c
            )
            sys_res = (
                avail_therm
                + float(support_exp.get((c, w), 0.0))
                - float(load_exp.get((c, w), 0.0))
                - float(fr_req.get(c, 0.0))
            )
            denom = _capacity_margin_load_denom(load_exp, c, w)
            europe_net_reserve[int(w)] += float(sys_res)
            if country_self_supply_min_margin is not None:
                shortfall = max(0.0, float(country_self_supply_min_margin) * denom - float(sys_res))
                self_supply_slack_total += shortfall
                self_supply_slack_rel += float(omega.get((c, w), 0.0)) * shortfall / denom
    if ctx.get("europe_gross_reserve"):
        europe_reliability_index = sum(
            float(europe_net_reserve[int(w)]) / float(ctx["europe_gross_reserve"][int(w)])
            for w in weeks
        ) / float(max(1, len(weeks)))
    else:
        europe_reliability_index = np.nan
    return {
        "europe_reliability_index": float(europe_reliability_index),
        "europe_net_reserve": europe_net_reserve,
        "self_supply_slack_total": float(self_supply_slack_total),
        "self_supply_slack_rel": float(self_supply_slack_rel),
    }


def _self_supply_constraint_rhs(
    *,
    country_self_supply_min_margin: float | None,
    load_exp: dict[tuple[str, int], float],
    country: str,
    week: int,
) -> float:
    if country_self_supply_min_margin is None:
        return 0.0
    return float(country_self_supply_min_margin) * _capacity_margin_load_denom(load_exp, country, week)


def _add_country_self_supply_constraint(
    *,
    m: gp.Model,
    sys_res: gp.tupledict,
    slack_country_self_supply: gp.tupledict | None,
    load_exp: dict[tuple[str, int], float],
    country_self_supply_min_margin: float | None,
    country: str,
    week: int,
) -> None:
    if country_self_supply_min_margin is None:
        return
    lhs = (
        sys_res[country, week] + slack_country_self_supply[country, week]
        if slack_country_self_supply is not None
        else sys_res[country, week]
    )
    m.addConstr(
        lhs >= _self_supply_constraint_rhs(
            country_self_supply_min_margin=country_self_supply_min_margin,
            load_exp=load_exp,
            country=country,
            week=week,
        ),
        name=f"c_country_self_supply_{country}_{week}",
    )


def _objective_is_maximized(key: str) -> bool:
    return _canonical_objective_key(str(key)) in MAXIMIZED_OBJECTIVE_KEYS


def _objective_optimization_expression(key: str, expr: gp.LinExpr) -> gp.LinExpr:
    return expr if _objective_is_maximized(key) else -expr


def _objective_optimization_value(key: str, value: float) -> float:
    value = float(value)
    return value if _objective_is_maximized(key) else -value


def _objective_value_from_optimization_value(key: str, value: float) -> float:
    value = float(value)
    return value if _objective_is_maximized(key) else -value


def _objective_cap_value_for_lexicographic_stage(
    *,
    key: str,
    objective_value: float,
    cut_tolerance: float,
) -> float:
    value = float(objective_value)
    pad = max(float(cut_tolerance), 1.0e-6 * max(1.0, abs(value)), 1.0e-8)
    return value - pad if _objective_is_maximized(key) else value + pad


def _add_objective_bound(m: gp.Model, obj_expr: dict[str, gp.LinExpr], key: str, value: float) -> gp.Constr:
    """Preserve a preceding lexicographic stage in its physical direction.

    Maximized metrics receive a lower bound; minimized metrics receive an
    upper bound. The caller supplies any permitted numerical degradation.
    """
    key = _canonical_objective_key(key)
    if key not in obj_expr:
        raise ValueError(f"Unknown objective key in objective_caps: {key}")
    if _objective_is_maximized(key):
        return m.addConstr(obj_expr[key] >= float(value), name=f"c_objfloor_{key}")
    return m.addConstr(obj_expr[key] <= float(value), name=f"c_objcap_{key}")


def _configure_objective(
    *,
    m: gp.Model,
    obj_expr: dict[str, gp.LinExpr],
    objective_mode: str,
    primary_obj: str,
    objective_order: tuple[str, ...] | list[str] | None,
) -> dict[str, Any]:
    """Apply physical objective terms using one maximization sign convention.

    ENS-like terms are negated internally; reported metric values retain
    their physical sign. Multiple terms use ordered Gurobi priorities, not
    a weighted sum. See the Gurobi multi-objective documentation and
    docs/methods.md for the distinction from epsilon-constraint methods.
    """
    stage_values: dict[str, Any] = {}

    m.ModelSense = GRB.MAXIMIZE
    primary_obj = _canonical_objective_key(primary_obj)
    if objective_mode == "multiobj":
        order = tuple(_canonical_objective_key(key) for key in (objective_order or ("ens",)))
        if not order:
            raise ValueError("objective_order must not be empty when objective_mode='multiobj'")
        for key in order:
            if key not in obj_expr:
                raise ValueError(f"Unknown objective key in objective_order: {key}")
        if len(order) == 1:
            key = order[0]
            m.setObjective(_objective_optimization_expression(key, obj_expr[key]), GRB.MAXIMIZE)
            stage_values["objective_order"] = [key]
            return stage_values
        for index, key in enumerate(order):
            priority = len(order) - index
            m.setObjectiveN(
                _objective_optimization_expression(key, obj_expr[key]),
                index=index,
                priority=priority,
                weight=1.0,
                abstol=1e-6,
                reltol=0.0,
                name=f"{'max' if _objective_is_maximized(key) else 'min'}_{key}",
            )
        stage_values["objective_order"] = list(order)
    elif objective_mode == "singleobj":
        if primary_obj not in obj_expr:
            raise ValueError(f"primary_obj must be one of {list(obj_expr)}")
        m.setObjective(_objective_optimization_expression(primary_obj, obj_expr[primary_obj]), GRB.MAXIMIZE)
        stage_values["objective_order"] = [primary_obj]
    else:
        raise ValueError("objective_mode must be 'multiobj' or 'singleobj'")

    return stage_values


def _system_cost_expression(
    *,
    years: list[int],
    weeks: list[int],
    countries: list[str],
    groups: list[str],
    bus_by_country: dict[str, list[str]],
    recourse_weight: dict[int, float],
    cost_coefficients: dict[str, Any],
    gen_therm_group: gp.tupledict,
    other_nonres_cn_node: gp.tupledict,
    dsr_cn_node: gp.tupledict,
    ens: gp.tupledict,
) -> gp.LinExpr:
    """Expected dispatch cost plus VOLL-priced shortage, in million EUR.

    Scenario weights carry probability and represented hours. Thermal output,
    other non-renewable output and demand response are priced; renewable,
    hydro and storage output is free.
    """
    group_cost = cost_coefficients["group"]
    other_nonres_cost = cost_coefficients["other_nonres"]
    dsr_cost = float(cost_coefficients["dsr"])
    ens_cost = float(cost_coefficients["ens"])
    index_cn = [(c, n) for c in countries for n in bus_by_country.get(c, [])]
    expr = gp.LinExpr(0.0)
    for y in years:
        weight = float(recourse_weight[y])
        if weight == 0.0:
            continue
        for w in weeks:
            expr.addTerms(
                [weight * float(group_cost[g]) for g in groups],
                [gen_therm_group[y, g, w] for g in groups],
            )
            expr.addTerms(
                [weight * float(other_nonres_cost[(c, n)]) for c, n in index_cn],
                [other_nonres_cn_node[y, c, n, w] for c, n in index_cn],
            )
            expr.addTerms(
                [weight * dsr_cost] * len(index_cn),
                [dsr_cn_node[y, c, n, w] for c, n in index_cn],
            )
            expr.addTerms(
                [weight * ens_cost] * len(countries),
                [ens[y, c, w] for c in countries],
            )
    return expr


def _build_objective_expressions(
    *,
    years: list[int],
    weeks: list[int],
    countries: list[str],
    weather_weight: dict[int, float],
    ens: gp.tupledict | None,
    sys_res: gp.tupledict,
    europe_gross_reserve: dict[int, float] | None,
    load_exp: dict[tuple[str, int], float],
    omega: dict[tuple[str, int], float],
    capacity_reserve_slack_penalty_m: float,
    z_line_capacity_margin: gp.Var | None = None,
    z_inertia_availability: gp.Var | None = None,
    slack_country_self_supply: gp.tupledict | None = None,
    country_self_supply_slack_penalty_m: float = 0.0,
    include_f2: bool = True,
    system_cost_inputs: dict[str, Any] | None = None,
) -> dict[str, gp.LinExpr]:
    """Build objective expressions used by the compact MIP.

    ``europe_reliability_index`` is the mean weekly ratio of Europe-wide net
    reserve to gross reserve. ``europe_reliability_ens`` subtracts the
    load-normalized ENS penalty from this index. The self-supply objectives
    remain available as optional lexicographic stages. ``system_cost`` is
    built when ``system_cost_inputs`` supplies the dispatch variables and the
    cost coefficients; see ``_system_cost_expression``.
    """
    if include_f2 and ens is None:
        raise ValueError("include_f2=True requires allow_ens=True.")
    weighted_ens = gp.LinExpr(0.0)
    if include_f2 and ens is not None:
        f2_recourse_year = {
            int(y): gp.quicksum(ens[y, c, w] for c in countries for w in weeks)
            for y in years
        }
        weighted_ens += gp.quicksum(float(weather_weight[y]) * f2_recourse_year[y] for y in years)
    self_supply_slack_rel = _country_self_supply_slack_rel_expression(
        slack_country_self_supply=slack_country_self_supply,
        load_exp=load_exp,
        omega=omega,
        countries=countries,
        weeks=weeks,
    )
    self_supply_slack_power = _country_self_supply_slack_power_expression(
        slack_country_self_supply=slack_country_self_supply,
        countries=countries,
        weeks=weeks,
    )
    obj_expr = {
        "self_supply_slack": self_supply_slack_rel,
        "self_supply_slack_power": self_supply_slack_power,
    }
    if europe_gross_reserve:
        total_load = _capacity_reserve_total_expected_load(load_exp=load_exp, countries=countries, weeks=weeks)
        europe_reliability_index = gp.quicksum(
            gp.quicksum(sys_res[c, w] for c in countries)
            / float(europe_gross_reserve[w])
            for w in weeks
        ) / float(max(1, len(weeks)))
        obj_expr["europe_reliability_index"] = europe_reliability_index
        if include_f2:
            obj_expr["europe_reliability_ens"] = (
                europe_reliability_index
                - float(capacity_reserve_slack_penalty_m) * weighted_ens / float(total_load)
            )
    if z_line_capacity_margin is not None:
        obj_expr["line_capacity_margin"] = z_line_capacity_margin
    if z_inertia_availability is not None:
        obj_expr["inertia_availability"] = z_inertia_availability
    if include_f2:
        obj_expr["ens"] = weighted_ens
        obj_expr["ens_self_supply"] = (
            weighted_ens + float(country_self_supply_slack_penalty_m) * self_supply_slack_power
        )
        if system_cost_inputs is not None:
            obj_expr["system_cost"] = _system_cost_expression(
                years=years,
                weeks=weeks,
                countries=countries,
                ens=ens,
                **system_cost_inputs,
            )
    return obj_expr


def _system_cost_inputs_from_base_model(*, ctx: dict[str, Any], mdl: dict[str, Any]) -> dict[str, Any] | None:
    """Collect what ``_build_objective_expressions`` needs for ``system_cost``.

    Returns ``None`` unless the run asked for a cost objective. The cost of an
    ENS-minimal dispatch is arbitrary among its many optima, so reporting it
    next to an ENS objective would suggest a result the run does not have.
    """
    if mdl.get("ens") is None or str(ctx.get("recourse_objective", "ens")) != "system_cost":
        return None
    return {
        "groups": list(ctx["groups"]),
        "bus_by_country": ctx["bus_by_country"],
        "recourse_weight": _cost_recourse_weights(ctx),
        "cost_coefficients": _dispatch_cost_coefficients(ctx),
        "gen_therm_group": mdl["gen_therm_group"],
        "other_nonres_cn_node": mdl["other_nonres_cn_node"],
        "dsr_cn_node": mdl["dsr_cn_node"],
    }


def _inertia_availability_metrics(
    *, weeks, groups, n_units, cap_unit_mw, group_inertia_h, group_inertia_loading_factor, available_units,
) -> dict[str, float]:
    """Compute the lowest weekly thermal inertia potential as a fraction of the installed fleet."""
    installed = _installed_thermal_inertia_potential(
        groups=groups,
        n_units=n_units,
        cap_unit_mw=cap_unit_mw,
        group_inertia_h=group_inertia_h,
        group_inertia_loading_factor=group_inertia_loading_factor,
    )
    if installed <= 0.0:
        return {"installed_inertia_potential": 0.0, "min_available_inertia_potential": 0.0, "z": 0.0}
    weekly_available = [
        sum(
            max(0.0, float(group_inertia_h.get(g, 0.0)))
            * min(1.0, max(0.0, float(group_inertia_loading_factor.get(g, 1.0))))
            * max(0.0, float(cap_unit_mw.get(g, 0.0)))
            * float(available_units(g, w))
            for g in groups
        )
        for w in weeks
    ]
    min_available = min(weekly_available) if weekly_available else 0.0
    return {
        "installed_inertia_potential": float(installed),
        "min_available_inertia_potential": float(min_available),
        "z": float(min_available) / float(installed),
    }


def _inertia_availability_solution_metrics(
    *,
    weeks: list[int],
    groups: list[str],
    n_units: dict[str, int],
    cap_unit_mw: dict[str, float],
    group_inertia_h: dict[str, float],
    group_inertia_loading_factor: dict[str, float],
    a_group: gp.tupledict,
) -> dict[str, float]:
    return _inertia_availability_metrics(
        weeks=weeks, groups=groups, n_units=n_units, cap_unit_mw=cap_unit_mw,
        group_inertia_h=group_inertia_h, group_inertia_loading_factor=group_inertia_loading_factor,
        available_units=lambda group, week: a_group[group, week].X,
    )


def _inertia_availability_fixed_state_metrics(
    *,
    ctx: dict[str, Any],
    fixed_state: dict[str, dict[Any, float]],
) -> dict[str, float]:
    available = fixed_state.get("a_group", {})
    return _inertia_availability_metrics(
        weeks=ctx["weeks"], groups=ctx["groups"], n_units=ctx["n_units"], cap_unit_mw=ctx["cap_unit_mw"],
        group_inertia_h=ctx.get("group_inertia_h", {}),
        group_inertia_loading_factor=ctx.get("group_inertia_loading_factor", {}),
        available_units=lambda group, week: available.get((group, week), 0.0),
    )
