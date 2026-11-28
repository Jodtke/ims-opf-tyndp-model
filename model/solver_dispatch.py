"""Continuous weekly dispatch subproblems and master-state transfer.

A fixed maintenance state supplies capacities and affine constraint right-hand
sides. Phase-I artificial slacks diagnose feasibility, not physical ENS.
Dual-row identities are retained for Benders cuts; see docs/methods.md."""

from __future__ import annotations

from typing import Any, Literal

import gurobipy as gp
from gurobipy import GRB

from .cycle_flow import add_fixed_cycle_constraints

from . import solver_worker_state as worker_state
from .solver_common import (
    AC_OUTAGE_TOL,
    BENDERS_SUBPROBLEM_BIG_M_RETRY_MULTIPLIERS,
    DEFAULT_BENDERS_BETA_TOLERANCE,
    DEFAULT_BENDERS_FEASIBILITY_TOLERANCE,
    DEFAULT_BENDERS_SUBPROBLEM_CACHE_SIZE,
    DEFAULT_BIG_M_FLOW_FACTOR,
    DEFAULT_COUNTRY_EXPORT_SHORTAGE_GUARD,
    DEFAULT_DSR_ACTIVATION_COST_EUR_MWH,
    DEFAULT_LINE_MAX_LOADING_FACTOR,
    DEFAULT_MISSING_MARGINAL_COST_EUR_MWH,
    DEFAULT_THETA_BOUND_RAD,
    DEFAULT_VOLL_EUR_MWH,
    _bounded_count_value,
    _dispatch_cost_coefficients,
    _safe_float_value,
    _status_str,
)
from .solver_model import (
    _ac_ohm_big_m,
    _build_ac_components,
    _build_flow_incidence_indices,
    _build_ptdf_terms_by_line,
    _country_net_export_capacity_bound,
    _country_net_export_expr,
    _country_shortage_guard_bound,
    _theta_bounds_for_formulation,
    _zone_shortage_guard_bound,
)


def _extract_master_week_state(
    *,
    ctx: dict[str, Any],
    week: int,
    mdl: dict[str, Any] | None = None,
    a_group_week: dict[str, float] | None = None,
    country_export_allowed_week: dict[tuple[int, str], float] | None = None,
    m_corr_week: dict[str, float] | None = None,
    m_dc_week: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Collect one week of availability and export decisions for the dispatch subproblems."""
    week = int(week)
    groups = ctx["groups"]
    balance_zones = ctx["balance_zones"]
    ac_corr = ctx["ac_corr"]
    dc_links = ctx["dc_links"]
    ac_fmax = ctx["ac_fmax"]
    ac_npar = ctx["ac_npar"]
    ac_b = ctx["ac_b"]
    dc_pmax = ctx["dc_pmax"]
    dc_poles = ctx["dc_poles"]

    if mdl is not None:
        maintenance_vars = mdl.get("maintenance_vars", mdl)
        dispatch_vars = mdl.get("dispatch_vars", mdl)
        if a_group_week is None:
            a_group_var = maintenance_vars["a_group"]
            a_group_week = {str(g): float(a_group_var[g, week].X) for g in groups}
        if country_export_allowed_week is None:
            export_allowed_var = dispatch_vars.get("country_export_allowed")
            country_export_allowed_week = (
                {
                    (int(y), str(zone)): float(export_allowed_var[y, zone, week].X)
                    for y in ctx["years"]
                    for zone in balance_zones
                }
                if export_allowed_var is not None
                else {}
            )
        if m_corr_week is None:
            m_corr_var = maintenance_vars["m_corr"]
            m_corr_week = {str(l): float(m_corr_var[l, week].X) for l in ac_corr}
        if m_dc_week is None:
            m_dc_var = maintenance_vars["m_dc"]
            m_dc_week = {str(k): float(m_dc_var[k, week].X) for k in dc_links}

    if a_group_week is None or m_corr_week is None or m_dc_week is None:
        raise ValueError("Weekly master state requires either mdl or explicit week dictionaries.")

    a_group_week_clean = {
        str(g): _bounded_count_value(a_group_week.get(str(g), a_group_week.get(g, 0.0)), upper=ctx["n_units"][g])
        for g in groups
    }
    country_export_allowed_week_clean = {
        (int(y), str(zone)): min(
            1.0,
            max(
                0.0,
                _safe_float_value(
                    country_export_allowed_week.get(
                        (int(y), str(zone)),
                        country_export_allowed_week.get((str(y), str(zone)), 1.0),
                    ),
                    default=1.0,
                ),
            ),
        )
        for y in ctx.get("years", [])
        for zone in balance_zones
    } if country_export_allowed_week else {}
    m_corr_week_clean = {
        str(l): _bounded_count_value(m_corr_week.get(str(l), m_corr_week.get(l, 0.0)), upper=max(1, int(ac_npar[l])))
        for l in ac_corr
    }
    m_dc_week_clean = {
        str(k): _bounded_count_value(m_dc_week.get(str(k), m_dc_week.get(k, 0.0)), upper=max(1, int(dc_poles[k])))
        for k in dc_links
    }

    ac_capacity_week = {}
    ac_b_week = {}
    ac_available_units_week = {}
    for l in ac_corr:
        n_parallel = max(1, int(ac_npar[l]))
        maintained_units = float(m_corr_week_clean[str(l)])
        available_units = max(0.0, float(n_parallel) - maintained_units)
        available_share = available_units / float(n_parallel)
        total = float(ac_fmax[l])
        ac_capacity_week[str(l)] = total * available_share
        ac_b_week[str(l)] = float(ac_b[l]) * available_share
        ac_available_units_week[str(l)] = available_units

    dc_capacity_week = {}
    dc_available_units_week = {}
    for k in dc_links:
        n_poles = max(1, int(dc_poles[k]))
        maintained_units = float(m_dc_week_clean[str(k)])
        available_units = max(0.0, float(n_poles) - maintained_units)
        total = float(dc_pmax[k])
        dc_capacity_week[str(k)] = total * available_units / float(n_poles)
        dc_available_units_week[str(k)] = available_units

    state = {
        "week": week,
        "group_avail_units": a_group_week_clean,
        "country_export_allowed": country_export_allowed_week_clean,
        "m_corr": m_corr_week_clean,
        "m_dc": m_dc_week_clean,
        "ac_capacity_week": ac_capacity_week,
        "ac_b_week": ac_b_week,
        "ac_available_units_week": ac_available_units_week,
        "dc_capacity_week": dc_capacity_week,
        "dc_available_units_week": dc_available_units_week,
    }
    if bool(ctx.get("fixed_line_topology", False)):
        # A fixed line schedule gives every week one known topology, so the LP
        # can drop outaged elements instead of relaxing Ohm's law with big M.
        state["exact_fixed_topology"] = True
    return state


def _build_weekly_dispatch_subproblem(
    *,
    ctx: dict[str, Any],
    week_state: dict[str, Any],
    year: int,
    week: int,
    ref_year: int,
    objective_kind: Literal["ens", "feasibility"] = "ens",
    name_suffix: str | None = None,
) -> dict[str, Any]:
    """Build one weather-year/week LP recourse problem for a fixed master state.

    The subproblem evaluates dispatch, ENS, and network flows after generator
    availability and line-maintenance states have been fixed. In Benders mode,
    its dual multipliers generate the
    cut coefficients added to the master problem.
    """
    year = int(year)
    week = int(week)
    if int(week_state.get("week", week)) != week:
        raise ValueError("week_state and requested week do not match.")

    countries = ctx["countries"]
    buses = ctx["buses"]
    bus_country = ctx["bus_country"]
    balance_zones = ctx["balance_zones"]
    balance_zone_sources = ctx["balance_zone_sources"]
    ac_corr = ctx["ac_corr"]
    dc_links = ctx["dc_links"]
    ac_ends = ctx["ac_ends"]
    dc_ends = ctx["dc_ends"]
    ac_b = ctx["ac_b"]
    ac_fmax = ctx["ac_fmax"]
    ac_npar = ctx["ac_npar"]
    dc_pmax = ctx["dc_pmax"]
    flow_incidence = (
        {
            key: ctx[key]
            for key in ("ac_in_by_bus", "ac_out_by_bus", "dc_in_by_bus", "dc_out_by_bus")
        }
        if all(key in ctx for key in ("ac_in_by_bus", "ac_out_by_bus", "dc_in_by_bus", "dc_out_by_bus"))
        else _build_flow_incidence_indices(
            buses=buses,
            ac_corr=ac_corr,
            ac_ends=ac_ends,
            dc_links=dc_links,
            dc_ends=dc_ends,
        )
    )
    ac_in_by_bus = flow_incidence["ac_in_by_bus"]
    ac_out_by_bus = flow_incidence["ac_out_by_bus"]
    dc_in_by_bus = flow_incidence["dc_in_by_bus"]
    dc_out_by_bus = flow_incidence["dc_out_by_bus"]
    peak_load_cn_bus = ctx["peak_load_cn_bus"]
    bess_cap_cn_bus = ctx["bess_cap_cn_bus"]
    hydro_stor_cn_bus = ctx["hydro_stor_cn_bus"]
    hydro_ror_cn_bus = ctx["hydro_ror_cn_bus"]
    res_avail_cn_bus = ctx["res_avail_cn_bus"]
    other_res_cn_bus = ctx["other_res_cn_bus"]
    other_nonres_cn_bus = ctx["other_nonres_cn_bus"]
    dsr_cap_cn_bus = ctx["dsr_cap_cn_bus"]
    fr_req = ctx["fr_req"]
    ntc = ctx["ntc"]
    line_maint = bool(ctx.get("line_maint", False))
    ntc_map = ctx["ntc_map"]
    border_ac = ctx["border_ac"]
    border_dc = ctx["border_dc"]
    network_mode = str(ctx.get("network_mode", "opf"))
    flow_formulation = ctx["flow_formulation"]
    ptdf_terms_by_line = ctx.get("ptdf_terms_by_line")
    if flow_formulation == "ptdf" and ptdf_terms_by_line is None:
        ptdf_terms_by_line = _build_ptdf_terms_by_line(
            buses=buses,
            ac_corr=ac_corr,
            ac_ends=ac_ends,
            ac_b=ac_b,
        )
    bus_by_country = ctx["bus_by_country"]
    countries_on_bus = ctx["countries_on_bus"]
    groups = ctx["groups"]
    cap_unit_mw = ctx["cap_unit_mw"]
    gas_groups_by_country_bus = ctx["gas_groups_by_country_bus"]
    other_therm_groups_by_country_bus = ctx["other_therm_groups_by_country_bus"]
    bess_avail = ctx["bess_avail"]
    exact_single_line_outage = bool(ctx.get("exact_single_line_outage", False))
    theta_bound_rad = ctx.get("theta_bound_rad", DEFAULT_THETA_BOUND_RAD)
    big_m_flow_factor = float(ctx.get("big_m_flow_factor", DEFAULT_BIG_M_FLOW_FACTOR))
    country_export_shortage_guard = bool(ctx.get("country_export_shortage_guard", DEFAULT_COUNTRY_EXPORT_SHORTAGE_GUARD))
    # ENS is legitimate physical recourse in both phases. FR is part of demand,
    # so Phase I only needs artificial nodal balance slacks.
    allow_ens = bool(ctx.get("allow_ens", True))
    ac_capacity_week = week_state["ac_capacity_week"]
    ac_b_week = week_state.get("ac_b_week", {})
    m_corr_week = week_state.get("m_corr", {})
    dc_capacity_week = week_state["dc_capacity_week"]
    exact_fixed_topology = bool(week_state.get("exact_fixed_topology", False))

    index_cn = gp.tuplelist((c, n) for c in countries for n in bus_by_country.get(c, []))
    model_name = f"weekly_dispatch_opf_{ref_year}_{year}_{week}"
    if name_suffix:
        model_name = f"{model_name}_{name_suffix}"
    m = gp.Model(model_name)

    ens = m.addVars(countries, lb=0.0, name="ens") if allow_ens else None
    gen_gas_cn_node = m.addVars(index_cn, lb=0.0, name="gen_gas_cn_node")
    gen_other_cn_node = m.addVars(index_cn, lb=0.0, name="gen_other_cn_node")
    p_ror_cn_node = m.addVars(index_cn, lb=0.0, name="p_ror_cn_node")
    p_hyd_cn_node = m.addVars(index_cn, lb=0.0, name="p_hyd_cn_node")
    bess_cn_node = m.addVars(index_cn, lb=0.0, name="bess_cn_node")
    res_cn_node = m.addVars(index_cn, lb=0.0, name="res_cn_node")
    other_res_cn_node = m.addVars(index_cn, lb=0.0, name="other_res_cn_node")
    other_nonres_cn_node = m.addVars(index_cn, lb=0.0, name="other_nonres_cn_node")
    dsr_cn_node = m.addVars(index_cn, lb=0.0, name="dsr_cn_node")
    ens_cn_node = m.addVars(index_cn, lb=0.0, name="ens_cn_node") if allow_ens else None
    gen_therm_group = m.addVars(groups, lb=0.0, name="gen_therm_group")
    fr_load_cn_node = m.addVars(index_cn, lb=0.0, name="fr_load_cn_node")
    theta_lb, theta_ub = _theta_bounds_for_formulation(
        flow_formulation=flow_formulation,
        theta_bound_rad=theta_bound_rad,
    )
    f_ac = m.addVars(ac_corr, lb=-GRB.INFINITY, name="flow_ac")
    f_dc = m.addVars(dc_links, lb=-GRB.INFINITY, name="flow_dc")
    theta = m.addVars(buses, lb=theta_lb, ub=theta_ub, name="theta") if flow_formulation != "cycle" else {}
    inj_bus = m.addVars(buses, lb=-GRB.INFINITY, name="inj_bus")
    balance_slack_pos = m.addVars(buses, lb=0.0, name="benders_balance_slack_pos")
    balance_slack_neg = m.addVars(buses, lb=0.0, name="benders_balance_slack_neg")
    constraint_maps: dict[str, dict[Any, gp.Constr]] = {
        "group_cap": {},
        "fr_load_alloc": {},
        "country_net_export_guard": {},
        "country_shortage_export_guard": {},
        "ac_cap_pos": {},
        "ac_cap_neg": {},
        "ac_ohm_pos": {},
        "ac_ohm_neg": {},
        "dc_cap_pos": {},
        "dc_cap_neg": {},
    }

    # Fixed-topology evaluation must classify outages identically for both
    # formulations, including numerical remnants of capacity/susceptance.
    exact_active_ac = {
        l for l in ac_corr
        if float(ac_capacity_week.get(l, 0.0)) > AC_OUTAGE_TOL
        and abs(float(ac_b_week.get(l, ac_b[l]))) > AC_OUTAGE_TOL
    } if exact_fixed_topology else set(ac_corr)

    if network_mode == "opf" and flow_formulation == "theta":
        component_ac_corr = [l for l in ac_corr if l in exact_active_ac]
        for component in _build_ac_components(buses, component_ac_corr, ac_ends):
            if component:
                m.addConstr(theta[component[0]] == 0.0, name=f"c_theta_ref_{year}_{week}_{component[0]}")

    if ntc:
        for (i, j), cap in ntc_map.items():
            expr = gp.LinExpr()
            for l, sign in border_ac.get((i, j), []):
                expr += sign * f_ac[l]
            for k, sign in border_dc.get((i, j), []):
                expr += sign * f_dc[k]
            m.addConstr(expr <= float(cap), name=f"c_ntc_{year}_{week}_{i}_{j}")

    for l in ac_corr:
        n_from, n_to = ac_ends[l]
        cap = float(ac_capacity_week.get(l, 0.0))
        if network_mode == "opf" and flow_formulation == "theta":
            bval = float(ac_b_week.get(l, ac_b[l])) if exact_fixed_topology else float(ac_b[l])
            theta_diff = theta[n_from] - theta[n_to]
            if exact_fixed_topology:
                if l in exact_active_ac:
                    m.addConstr(f_ac[l] == bval * theta_diff, name=f"c_ohm_{year}_{week}_{l}")
                else:
                    m.addConstr(f_ac[l] == 0.0, name=f"c_ohm_outaged_{year}_{week}_{l}")
            elif line_maint and exact_single_line_outage and int(ac_npar[l]) <= 1:
                residual = f_ac[l] - bval * theta_diff
                full_cap = float(ac_fmax[l])
                big_m = _ac_ohm_big_m(flow_capacity=full_cap, big_m_flow_factor=big_m_flow_factor)
                maintained_units = _bounded_count_value(
                    m_corr_week.get(str(l), m_corr_week.get(l, 0.0)),
                    upper=max(1, int(ac_npar[l])),
                )
                constraint_maps["ac_ohm_pos"][str(l)] = m.addConstr(
                    residual <= big_m * maintained_units,
                    name=f"c_ohm_outage_pos_{year}_{week}_{l}",
                )
                constraint_maps["ac_ohm_neg"][str(l)] = m.addConstr(
                    -residual <= big_m * maintained_units,
                    name=f"c_ohm_outage_neg_{year}_{week}_{l}",
                )
            else:
                m.addConstr(f_ac[l] == bval * theta_diff, name=f"c_ohm_{year}_{week}_{l}")
        constraint_maps["ac_cap_pos"][str(l)] = m.addConstr(f_ac[l] <= cap, name=f"c_ac_cap_pos_{year}_{week}_{l}")
        constraint_maps["ac_cap_neg"][str(l)] = m.addConstr(-f_ac[l] <= cap, name=f"c_ac_cap_neg_{year}_{week}_{l}")
        if network_mode == "ed_national" and str(bus_country.get(n_from, "")) == str(bus_country.get(n_to, "")):
            m.addConstr(f_ac[l] == 0.0, name=f"c_ed_national_internal_ac_{year}_{week}_{l}")

    if network_mode == "opf" and flow_formulation == "cycle":
        active = [l for l in ac_corr if (
            l in exact_active_ac
            if exact_fixed_topology else not line_maint or float(m_corr_week.get(l, 0)) < 0.5
        )]
        if exact_fixed_topology:
            for l in ac_corr:
                if l not in exact_active_ac:
                    m.addConstr(f_ac[l] == 0.0, name=f"c_ac_outaged_{year}_{week}_{l}")
        add_fixed_cycle_constraints(
            model=m, ends={l: ac_ends[l] for l in active},
            susceptance={l: ac_b_week.get(l, ac_b[l]) if exact_fixed_topology else ac_b[l] for l in active},
            capacity=ac_capacity_week, flows=f_ac, prefix=f"c_kvl_{year}_{week}",
        )

    for k in dc_links:
        cap = float(dc_capacity_week.get(k, 0.0))
        constraint_maps["dc_cap_pos"][str(k)] = m.addConstr(f_dc[k] <= cap, name=f"c_dc_cap_pos_{year}_{week}_{k}")
        constraint_maps["dc_cap_neg"][str(k)] = m.addConstr(-f_dc[k] <= cap, name=f"c_dc_cap_neg_{year}_{week}_{k}")
        n_from, n_to = dc_ends[k]
        if network_mode == "ed_national" and str(bus_country.get(n_from, "")) == str(bus_country.get(n_to, "")):
            m.addConstr(f_dc[k] == 0.0, name=f"c_ed_national_internal_dc_{year}_{week}_{k}")

    for g in groups:
        avail_units = float(week_state["group_avail_units"].get(g, 0.0))
        avail_mw = float(cap_unit_mw[g]) * max(0.0, avail_units)
        constraint_maps["group_cap"][str(g)] = m.addConstr(
            gen_therm_group[g] <= avail_mw,
            name=f"c_group_therm_cap_{year}_{week}_{g}",
        )

    for c in countries:
        for n in bus_by_country.get(c, []):
            avail_ror = float(hydro_ror_cn_bus.get((year, c, n, week), 0.0))
            avail_hstor = float(hydro_stor_cn_bus.get((year, c, n, week), 0.0))
            avail_bess = float(bess_cap_cn_bus.get((year, c, n, week), 0.0)) * float(bess_avail)
            avail_res = float(res_avail_cn_bus.get((year, c, n, week), 0.0))
            avail_other_res = float(other_res_cn_bus.get((year, c, n, week), 0.0))
            avail_other_nonres = float(other_nonres_cn_bus.get((year, c, n, week), 0.0))
            avail_dsr = float(dsr_cap_cn_bus.get((year, c, n, week), 0.0))
            gas_groups_cn_bus = gas_groups_by_country_bus.get((c, n), [])
            other_groups_cn_bus = other_therm_groups_by_country_bus.get((c, n), [])

            m.addConstr(p_ror_cn_node[c, n] <= avail_ror, name=f"c_ror_cap_{year}_{week}_{c}_{n}")
            m.addConstr(p_hyd_cn_node[c, n] <= avail_hstor, name=f"c_hydro_cap_{year}_{week}_{c}_{n}")
            m.addConstr(bess_cn_node[c, n] <= avail_bess, name=f"c_bess_cap_{year}_{week}_{c}_{n}")
            m.addConstr(res_cn_node[c, n] <= avail_res, name=f"c_res_cap_{year}_{week}_{c}_{n}")
            m.addConstr(other_res_cn_node[c, n] <= avail_other_res, name=f"c_other_res_cap_{year}_{week}_{c}_{n}")
            m.addConstr(other_nonres_cn_node[c, n] <= avail_other_nonres, name=f"c_other_nonres_cap_{year}_{week}_{c}_{n}")
            m.addConstr(dsr_cn_node[c, n] <= avail_dsr, name=f"c_dsr_cap_{year}_{week}_{c}_{n}")
            m.addConstr(
                gen_gas_cn_node[c, n] == gp.quicksum(gen_therm_group[g] for g in gas_groups_cn_bus),
                name=f"c_gas_link_{year}_{week}_{c}_{n}",
            )
            m.addConstr(
                gen_other_cn_node[c, n] == gp.quicksum(gen_therm_group[g] for g in other_groups_cn_bus),
                name=f"c_other_therm_link_{year}_{week}_{c}_{n}",
            )

    for c in countries:
        constraint_maps["fr_load_alloc"][str(c)] = m.addConstr(
            gp.quicksum(fr_load_cn_node[c, n] for n in bus_by_country.get(c, []))
            == max(0.0, float(fr_req.get(c, 0.0))),
            name=f"c_fr_load_alloc_{year}_{week}_{c}",
        )

    if flow_formulation == "ptdf":
        for n in buses:
            dc_in = gp.quicksum(f_dc[k] for k in dc_in_by_bus[n])
            dc_out = gp.quicksum(f_dc[k] for k in dc_out_by_bus[n])
            demand = sum(float(peak_load_cn_bus.get((year, c, n, week), 0.0)) for c in countries_on_bus.get(n, []))
            demand += gp.quicksum(fr_load_cn_node[c, n] for c in countries_on_bus.get(n, []))
            gen_net = gp.quicksum(
                gen_gas_cn_node[c, n]
                + gen_other_cn_node[c, n]
                + p_ror_cn_node[c, n]
                + p_hyd_cn_node[c, n]
                + bess_cn_node[c, n]
                + res_cn_node[c, n]
                + other_res_cn_node[c, n]
                + other_nonres_cn_node[c, n]
                + dsr_cn_node[c, n]
                for c in countries_on_bus.get(n, [])
            )
            ens_node_sum = (
                gp.quicksum(ens_cn_node[c, n] for c in countries_on_bus.get(n, []))
                if ens_cn_node is not None
                else 0.0
            )
            m.addConstr(
                inj_bus[n]
                == gen_net
                + dc_in
                - dc_out
                + ens_node_sum
                + balance_slack_pos[n]
                - balance_slack_neg[n]
                - demand,
                name=f"c_inj_bus_{year}_{week}_{n}",
            )
        m.addConstr(gp.quicksum(inj_bus[n] for n in buses) == 0.0, name=f"c_inj_balance_{year}_{week}")
        for l in ac_corr:
            expr = gp.quicksum(
                float(coeff) * inj_bus[n]
                for n, coeff in (ptdf_terms_by_line or {}).get(str(l), [])
            )
            m.addConstr(f_ac[l] == expr, name=f"c_ptdf_{year}_{week}_{l}")
    else:
        for n in buses:
            ac_in = gp.quicksum(f_ac[l] for l in ac_in_by_bus[n])
            ac_out = gp.quicksum(f_ac[l] for l in ac_out_by_bus[n])
            dc_in = gp.quicksum(f_dc[k] for k in dc_in_by_bus[n])
            dc_out = gp.quicksum(f_dc[k] for k in dc_out_by_bus[n])
            demand = sum(float(peak_load_cn_bus.get((year, c, n, week), 0.0)) for c in countries_on_bus.get(n, []))
            demand += gp.quicksum(fr_load_cn_node[c, n] for c in countries_on_bus.get(n, []))
            gen_net = gp.quicksum(
                gen_gas_cn_node[c, n]
                + gen_other_cn_node[c, n]
                + p_ror_cn_node[c, n]
                + p_hyd_cn_node[c, n]
                + bess_cn_node[c, n]
                + res_cn_node[c, n]
                + other_res_cn_node[c, n]
                + other_nonres_cn_node[c, n]
                + dsr_cn_node[c, n]
                for c in countries_on_bus.get(n, [])
            )
            ens_node_sum = (
                gp.quicksum(ens_cn_node[c, n] for c in countries_on_bus.get(n, []))
                if ens_cn_node is not None
                else 0.0
            )
            m.addConstr(
                gen_net
                + (ac_in + dc_in)
                - (ac_out + dc_out)
                + ens_node_sum
                + balance_slack_pos[n]
                - balance_slack_neg[n]
                == demand,
                name=f"c_node_balance_{year}_{week}_{n}",
            )

    for c in countries:
        if ens is not None and ens_cn_node is not None:
            m.addConstr(
                ens[c] == gp.quicksum(ens_cn_node[c, n] for n in bus_by_country.get(c, [])),
                name=f"c_ens_agg_{year}_{week}_{c}",
            )

    export_allowed_week = week_state.get("country_export_allowed", {})
    if country_export_shortage_guard and export_allowed_week:
        for export_zone in balance_zones:
            source_countries = balance_zone_sources[export_zone]
            export_allowed_value = _safe_float_value(
                export_allowed_week.get(
                    (int(year), str(export_zone)),
                    export_allowed_week.get((str(year), str(export_zone)), 1.0),
                ),
                default=1.0,
            )
            export_allowed_value = min(1.0, max(0.0, float(export_allowed_value)))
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
            net_export = _country_net_export_expr(
                country=export_zone,
                bus_country=bus_country,
                ac_corr=ac_corr,
                ac_ends=ac_ends,
                ac_flow=lambda line: f_ac[line],
                dc_links=dc_links,
                dc_ends=dc_ends,
                dc_flow=lambda link: f_dc[link],
            )
            constraint_maps["country_net_export_guard"][str(export_zone)] = m.addConstr(
                net_export <= float(export_bound) * export_allowed_value,
                name=f"c_country_net_export_guard_{year}_{week}_{export_zone}",
            )
            if ens is not None:
                shortage_bound = _zone_shortage_guard_bound(
                    source_countries=source_countries,
                    peak_load_cn_bus=peak_load_cn_bus,
                    bus_by_country=bus_by_country,
                    fr_req=fr_req,
                    year=int(year),
                    week=int(week),
                )
                rhs = float(shortage_bound) * (1.0 - export_allowed_value)
                constraint_maps["country_shortage_export_guard"][str(export_zone)] = m.addConstr(
                    gp.quicksum(ens[c] for c in source_countries) <= rhs,
                    name=f"c_country_shortage_export_guard_{year}_{week}_{export_zone}",
                )

    ens_expr = gp.quicksum(ens[c] for c in countries) if ens is not None else gp.LinExpr(0.0)
    balance_feasibility_slack_expr = gp.quicksum(balance_slack_pos[n] + balance_slack_neg[n] for n in buses)
    feasibility_slack_expr = balance_feasibility_slack_expr
    # The physical recourse is ENS or, for the cost objective, dispatch cost
    # plus VOLL-priced ENS. Both use the "ens" objective kind: it marks the
    # optimality phase as opposed to the Phase-I feasibility problem.
    cost_coefficients = _dispatch_cost_coefficients(ctx)
    cost_expr = gp.LinExpr(0.0)
    cost_expr.addTerms(
        [float(cost_coefficients["group"][str(g)]) for g in groups],
        [gen_therm_group[g] for g in groups],
    )
    cost_expr.addTerms(
        [float(cost_coefficients["other_nonres"][(str(c), str(n))]) for c, n in index_cn],
        [other_nonres_cn_node[c, n] for c, n in index_cn],
    )
    cost_expr.addTerms(
        [float(cost_coefficients["dsr"])] * len(index_cn),
        [dsr_cn_node[c, n] for c, n in index_cn],
    )
    cost_expr += float(cost_coefficients["ens"]) * ens_expr
    physical_recourse_expr = (
        cost_expr if str(ctx.get("recourse_objective", "ens")) == "system_cost" else ens_expr
    )
    if objective_kind == "ens":
        recourse_expr = physical_recourse_expr
    elif objective_kind == "feasibility":
        recourse_expr = feasibility_slack_expr
    else:
        raise ValueError(f"Unsupported Benders subproblem objective_kind: {objective_kind}")
    m.setObjective(recourse_expr, GRB.MINIMIZE)

    dispatch_vars = {
        "ens": ens,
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
        "balance_slack_pos": balance_slack_pos,
        "balance_slack_neg": balance_slack_neg,
    }
    network_vars = {
        "f_ac": f_ac,
        "f_dc": f_dc,
        "theta": theta,
        "inj_bus": inj_bus,
    }
    return {
        "m": m,
        "dispatch_vars": dispatch_vars,
        "network_vars": network_vars,
        "constraints": constraint_maps,
        "objective_expr": recourse_expr,
        "physical_recourse_expr": physical_recourse_expr,
        "ens_expr": ens_expr,
        "cost_expr": cost_expr,
        "feasibility_slack_expr": feasibility_slack_expr,
        "balance_feasibility_slack_expr": balance_feasibility_slack_expr,
        "objective_kind": str(objective_kind),
        "year": year,
        "week": week,
        "master_week_state": week_state,
    }


def _configure_weekly_subproblem_objective(
    bundle: dict[str, Any],
    objective_kind: Literal["ens", "feasibility"],
) -> None:
    """Switch a cached LP between Phase I and the physical recourse objective."""
    sp = bundle["m"]
    artificial_vars = []
    artificial_vars.extend(bundle["dispatch_vars"]["balance_slack_pos"].values())
    artificial_vars.extend(bundle["dispatch_vars"]["balance_slack_neg"].values())
    artificial_ub = 0.0 if objective_kind == "ens" else GRB.INFINITY
    for var in artificial_vars:
        var.ub = artificial_ub
    if objective_kind == "ens":
        sp.setObjective(bundle["physical_recourse_expr"], GRB.MINIMIZE)
        bundle["objective_expr"] = bundle["physical_recourse_expr"]
    elif objective_kind == "feasibility":
        sp.setObjective(bundle["feasibility_slack_expr"], GRB.MINIMIZE)
        bundle["objective_expr"] = bundle["feasibility_slack_expr"]
    else:
        raise ValueError(f"Unsupported Benders subproblem objective_kind: {objective_kind}")
    bundle["objective_kind"] = str(objective_kind)
    sp.update()


def _refresh_weekly_dispatch_subproblem(
    *,
    ctx: dict[str, Any],
    bundle: dict[str, Any],
    week_state: dict[str, Any],
) -> None:
    """Update all master-dependent RHS values of a cached weekly LP."""
    year = int(bundle["year"])
    week = int(bundle["week"])
    cons = bundle["constraints"]
    cap_unit_mw = ctx["cap_unit_mw"]
    fr_req = ctx["fr_req"]

    for g in ctx["groups"]:
        cons["group_cap"][str(g)].RHS = (
            float(cap_unit_mw[g]) * max(0.0, float(week_state["group_avail_units"].get(g, 0.0)))
        )
    for l in ctx["ac_corr"]:
        cap = float(week_state["ac_capacity_week"].get(l, 0.0))
        cons["ac_cap_pos"][l].RHS = cap
        cons["ac_cap_neg"][l].RHS = cap
        maintained_units = float(week_state.get("m_corr", {}).get(l, 0.0))
        big_m = _ac_ohm_big_m(
            flow_capacity=float(ctx["ac_fmax"][l]),
            big_m_flow_factor=float(ctx.get("big_m_flow_factor", DEFAULT_BIG_M_FLOW_FACTOR)),
        )
        if l in cons.get("ac_ohm_pos", {}):
            cons["ac_ohm_pos"][l].RHS = big_m * maintained_units
        if l in cons.get("ac_ohm_neg", {}):
            cons["ac_ohm_neg"][l].RHS = big_m * maintained_units
    for k in ctx["dc_links"]:
        cap = float(week_state["dc_capacity_week"].get(k, 0.0))
        cons["dc_cap_pos"][k].RHS = cap
        cons["dc_cap_neg"][k].RHS = cap

    export_allowed_week = week_state.get("country_export_allowed", {})
    for c in ctx["countries"]:
        export_allowed = min(
            1.0,
            max(0.0, float(export_allowed_week.get((year, c), 1.0))),
        )
        if c in cons.get("country_net_export_guard", {}):
            export_zone = str(ctx.get("country_balance_zone", {}).get(c, c))
            export_bound = _country_net_export_capacity_bound(
                country=export_zone,
                bus_country=ctx["bus_country"],
                ac_corr=ctx["ac_corr"],
                ac_ends=ctx["ac_ends"],
                ac_fmax=ctx["ac_fmax"],
                dc_links=ctx["dc_links"],
                dc_ends=ctx["dc_ends"],
                dc_pmax=ctx["dc_pmax"],
            )
            cons["country_net_export_guard"][c].RHS = float(export_bound) * export_allowed
        if c in cons.get("country_shortage_export_guard", {}):
            shortage_bound = _country_shortage_guard_bound(
                peak_load_cn_bus=ctx["peak_load_cn_bus"],
                bus_by_country=ctx["bus_by_country"],
                fr_req=fr_req,
                year=year,
                country=c,
                week=week,
            )
            cons["country_shortage_export_guard"][c].RHS = (
                float(shortage_bound) * (1.0 - export_allowed)
            )

    bundle["master_week_state"] = week_state
    bundle["m"].update()


def _benders_subproblem_attempt_contexts(ctx: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    base_big_m = float(ctx.get("big_m_flow_factor", DEFAULT_BIG_M_FLOW_FACTOR))
    attempts: list[tuple[int, dict[str, Any]]] = [(0, ctx)]
    if (
        not bool(ctx.get("line_maint", False))
        or not bool(ctx.get("exact_single_line_outage", False))
        or str(ctx.get("flow_formulation", "")).lower() != "theta"
    ):
        return attempts

    seen = {round(base_big_m, 12)}
    for retry_count, multiplier in enumerate(BENDERS_SUBPROBLEM_BIG_M_RETRY_MULTIPLIERS, start=1):
        retry_big_m = max(base_big_m * float(multiplier), float(multiplier))
        retry_key = round(retry_big_m, 12)
        if retry_key in seen or retry_big_m <= base_big_m:
            continue
        retry_ctx = dict(ctx)
        retry_ctx["big_m_flow_factor"] = float(retry_big_m)
        attempts.append((retry_count, retry_ctx))
        seen.add(retry_key)
    return attempts


def _solve_weekly_dispatch_subproblem_lp(
    *,
    ctx: dict[str, Any],
    week_state: dict[str, Any],
    year: int,
    week: int,
    ref_year: int,
    objective_kind: Literal["ens", "feasibility"] = "ens",
) -> dict[str, Any]:
    """Evaluate a fixed week and scenario with the matching topology and LP objective."""
    attempt_statuses: list[str] = []
    for retry_count, attempt_ctx in _benders_subproblem_attempt_contexts(ctx):
        name_suffix = None if retry_count == 0 else f"bigm_retry{retry_count}"
        # An exact topology is built into the LP, so a cached LP may only be
        # reused when the line schedule is fixed for the whole run.
        topology_is_stable = (
            not bool(week_state.get("exact_fixed_topology", False))
            or bool(attempt_ctx.get("fixed_line_topology", False))
        )
        cache_enabled = (
            bool(attempt_ctx.get("benders_reuse_subproblems", True))
            and topology_is_stable
            and not (
                attempt_ctx.get("flow_formulation") == "cycle"
                and attempt_ctx.get("line_maint")
                and not attempt_ctx.get("fixed_line_topology")
            )
        )
        cache_key = (
            int(ref_year),
            int(year),
            int(week),
            round(float(attempt_ctx.get("big_m_flow_factor", DEFAULT_BIG_M_FLOW_FACTOR)), 12),
        )
        bundle = worker_state._BENDERS_WORKER_SUBPROBLEM_CACHE.pop(cache_key, None) if cache_enabled else None
        if bundle is None:
            bundle = _build_weekly_dispatch_subproblem(
                ctx=attempt_ctx,
                week_state=week_state,
                year=year,
                week=week,
                ref_year=ref_year,
                objective_kind="feasibility",
                name_suffix=name_suffix,
            )
        else:
            _refresh_weekly_dispatch_subproblem(ctx=attempt_ctx, bundle=bundle, week_state=week_state)
        _configure_weekly_subproblem_objective(bundle, objective_kind)
        sp = bundle["m"]
        sp.Params.OutputFlag = 0
        sp.Params.Threads = 1
        sp.Params.Method = 1
        sp.Params.Presolve = 2
        sp.Params.LPWarmStart = 2
        sp.Params.NumericFocus = int(attempt_ctx.get("numeric_focus", 0))
        sp.optimize()
        big_m_flow_factor = float(attempt_ctx.get("big_m_flow_factor", DEFAULT_BIG_M_FLOW_FACTOR))
        if sp.Status == GRB.OPTIMAL:
            bundle["objective_value"] = float(sp.ObjVal)
            bundle["ens_value"] = float(bundle["ens_expr"].getValue())
            # Only meaningful when cost was minimized; an ENS-optimal dispatch
            # is not cost-optimal, so its cost is an upper bound at best.
            bundle["cost_value"] = float(bundle["cost_expr"].getValue())
            bundle["feasibility_slack_value"] = float(bundle["feasibility_slack_expr"].getValue())
            bundle["balance_feasibility_slack_value"] = float(bundle["balance_feasibility_slack_expr"].getValue())
            bundle["effective_ctx"] = attempt_ctx
            bundle["big_m_flow_factor"] = big_m_flow_factor
            bundle["subproblem_big_m_retry_count"] = int(retry_count)
            if cache_enabled:
                worker_state._BENDERS_WORKER_SUBPROBLEM_CACHE[cache_key] = bundle
                max_cache_size = max(
                    1,
                    int(attempt_ctx.get("benders_subproblem_cache_size", DEFAULT_BENDERS_SUBPROBLEM_CACHE_SIZE)),
                )
                while len(worker_state._BENDERS_WORKER_SUBPROBLEM_CACHE) > max_cache_size:
                    oldest_key = next(iter(worker_state._BENDERS_WORKER_SUBPROBLEM_CACHE))
                    evicted = worker_state._BENDERS_WORKER_SUBPROBLEM_CACHE.pop(oldest_key)
                    evicted["m"].dispose()
            return bundle
        attempt_statuses.append(f"big_m_flow_factor={big_m_flow_factor:g}:status={_status_str(sp.Status)}")
        sp.dispose()

    attempts = ", ".join(attempt_statuses) if attempt_statuses else "none"
    raise RuntimeError(
        f"Weekly dispatch subproblem not optimal for year={year}, week={week}, "
        f"objective_kind={objective_kind}, attempts=[{attempts}]"
    )


def _build_benders_subproblem_context(*, ctx: dict[str, Any]) -> dict[str, Any]:
    """Serialize numerical inputs for worker processes, excluding solver objects.

    Balance-zone membership is required even in OPF mode: the export guard uses
    aggregate zones such as DE+LU rather than independent country decisions.
    """
    flow_incidence = (
        {
            key: ctx[key]
            for key in ("ac_in_by_bus", "ac_out_by_bus", "dc_in_by_bus", "dc_out_by_bus")
        }
        if all(key in ctx for key in ("ac_in_by_bus", "ac_out_by_bus", "dc_in_by_bus", "dc_out_by_bus"))
        else _build_flow_incidence_indices(
            buses=list(ctx["buses"]),
            ac_corr=list(ctx["ac_corr"]),
            ac_ends=dict(ctx["ac_ends"]),
            dc_links=list(ctx["dc_links"]),
            dc_ends=dict(ctx["dc_ends"]),
        )
    )
    return {
        "countries": list(ctx["countries"]),
        "buses": list(ctx["buses"]),
        "bus_country": dict(ctx["bus_country"]),
        "balance_zones": list(ctx["balance_zones"]),
        "balance_zone_sources": {str(zone): list(countries) for zone, countries in ctx["balance_zone_sources"].items()},
        "ac_corr": list(ctx["ac_corr"]),
        "dc_links": list(ctx["dc_links"]),
        "ac_ends": dict(ctx["ac_ends"]),
        "dc_ends": dict(ctx["dc_ends"]),
        "ac_b": dict(ctx["ac_b"]),
        "ac_in_by_bus": {str(key): list(value) for key, value in flow_incidence["ac_in_by_bus"].items()},
        "ac_out_by_bus": {str(key): list(value) for key, value in flow_incidence["ac_out_by_bus"].items()},
        "dc_in_by_bus": {str(key): list(value) for key, value in flow_incidence["dc_in_by_bus"].items()},
        "dc_out_by_bus": {str(key): list(value) for key, value in flow_incidence["dc_out_by_bus"].items()},
        "ptdf_terms_by_line": {
            str(key): [(str(bus), float(coeff)) for bus, coeff in value]
            for key, value in ctx.get("ptdf_terms_by_line", {}).items()
        },
        "peak_load_cn_bus": dict(ctx["peak_load_cn_bus"]),
        "bess_cap_cn_bus": dict(ctx["bess_cap_cn_bus"]),
        "hydro_stor_cn_bus": dict(ctx["hydro_stor_cn_bus"]),
        "hydro_ror_cn_bus": dict(ctx["hydro_ror_cn_bus"]),
        "res_avail_cn_bus": dict(ctx["res_avail_cn_bus"]),
        "other_res_cn_bus": dict(ctx["other_res_cn_bus"]),
        "other_nonres_cn_bus": dict(ctx["other_nonres_cn_bus"]),
        "dsr_cap_cn_bus": dict(ctx["dsr_cap_cn_bus"]),
        "fr_req": dict(ctx["fr_req"]),
        "line_maint": bool(ctx["line_maint"]),
        "ntc": bool(ctx["ntc"]),
        "ntc_map": dict(ctx["ntc_map"]),
        "border_ac": {tuple(key): list(value) for key, value in ctx["border_ac"].items()},
        "border_dc": {tuple(key): list(value) for key, value in ctx["border_dc"].items()},
        "network_mode": str(ctx.get("network_mode", "opf")),
        "flow_formulation": str(ctx["flow_formulation"]),
        "bus_by_country": {str(key): list(value) for key, value in ctx["bus_by_country"].items()},
        "countries_on_bus": {str(key): list(value) for key, value in ctx["countries_on_bus"].items()},
        "groups_by_country": {str(key): list(value) for key, value in ctx["groups_by_country"].items()},
        "gas_groups_by_country_bus": {
            tuple(key): list(value) for key, value in ctx["gas_groups_by_country_bus"].items()
        },
        "other_therm_groups_by_country_bus": {
            tuple(key): list(value) for key, value in ctx["other_therm_groups_by_country_bus"].items()
        },
        "bess_avail": float(ctx["bess_avail"]),
        "groups": list(ctx["groups"]),
        "group_country": dict(ctx["group_country"]),
        "group_bus": dict(ctx["group_bus"]),
        "group_fuel": dict(ctx["group_fuel"]),
        "cap_unit_mw": dict(ctx["cap_unit_mw"]),
        "gas_fuel_codes": set(ctx["gas_fuel_codes"]),
        "ac_fmax": dict(ctx["ac_fmax"]),
        "ac_npar": dict(ctx["ac_npar"]),
        "dc_pmax": dict(ctx["dc_pmax"]),
        "dc_poles": dict(ctx["dc_poles"]),
        "line_max_loading_factor": float(ctx.get("line_max_loading_factor", DEFAULT_LINE_MAX_LOADING_FACTOR)),
        "numeric_focus": int(ctx.get("numeric_focus", 0)),
        "include_f2": bool(ctx.get("include_f2", True)),
        "country_export_shortage_guard": bool(ctx.get("country_export_shortage_guard", DEFAULT_COUNTRY_EXPORT_SHORTAGE_GUARD)),
        "allow_ens": bool(ctx.get("allow_ens", True)),
        "benders_beta_tolerance": float(ctx.get("benders_beta_tolerance", DEFAULT_BENDERS_BETA_TOLERANCE)),
        "benders_feasibility_tolerance": float(
            ctx.get("benders_feasibility_tolerance", DEFAULT_BENDERS_FEASIBILITY_TOLERANCE)
        ),
        "benders_reuse_subproblems": bool(ctx.get("benders_reuse_subproblems", True)),
        "benders_subproblem_cache_size": int(
            ctx.get("benders_subproblem_cache_size", DEFAULT_BENDERS_SUBPROBLEM_CACHE_SIZE)
        ),
        "benders_dual_stabilization": bool(ctx.get("benders_dual_stabilization", True)),
        "benders_dual_stabilization_weight": float(ctx.get("benders_dual_stabilization_weight", 0.7)),
        "country_balance_zone": dict(ctx.get("country_balance_zone", {})),
        "exact_single_line_outage": bool(ctx.get("exact_single_line_outage", False)),
        "fixed_line_topology": bool(ctx.get("fixed_line_topology", False)),
        "theta_bound_rad": ctx.get("theta_bound_rad", DEFAULT_THETA_BOUND_RAD),
        "big_m_flow_factor": float(ctx.get("big_m_flow_factor", DEFAULT_BIG_M_FLOW_FACTOR)),
        "power_unit": str(ctx.get("power_unit", "MW")),
        "power_scaling_applied": bool(ctx.get("power_scaling_applied", False)),
        "power_scale_from_mw": float(ctx.get("power_scale_from_mw", 1.0)),
        "power_scale_to_mw": float(ctx.get("power_scale_to_mw", 1.0)),
        "recourse_objective": str(ctx.get("recourse_objective", "ens")),
        "group_marginal_cost_eur_mwh": dict(ctx.get("group_marginal_cost_eur_mwh", {})),
        "other_nonres_marginal_cost_cn_bus": {
            tuple(key): float(value)
            for key, value in ctx.get("other_nonres_marginal_cost_cn_bus", {}).items()
        },
        "missing_marginal_cost_eur_mwh": float(
            ctx.get("missing_marginal_cost_eur_mwh", DEFAULT_MISSING_MARGINAL_COST_EUR_MWH)
        ),
        "dsr_activation_cost_eur_mwh": float(
            ctx.get("dsr_activation_cost_eur_mwh", DEFAULT_DSR_ACTIVATION_COST_EUR_MWH)
        ),
        "voll_eur_mwh": float(ctx.get("voll_eur_mwh", DEFAULT_VOLL_EUR_MWH)),
    }


def _init_benders_worker(subproblem_ctx: dict[str, Any]) -> None:
    """Dispose of previous LPs and install a new dispatch context and empty caches in this process."""
    for bundle in worker_state._BENDERS_WORKER_SUBPROBLEM_CACHE.values():
        try:
            bundle["m"].dispose()
        except (KeyError, gp.GurobiError):
            pass
    worker_state._BENDERS_WORKER_SUBPROBLEM_CTX = subproblem_ctx
    worker_state._BENDERS_WORKER_SUBPROBLEM_CACHE = {}
    worker_state._BENDERS_WORKER_STABILIZED_CUT_CACHE = {}
