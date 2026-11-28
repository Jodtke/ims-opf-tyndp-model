"""TMS stage of sequential cost runs as a local search over outage weeks.

The GMS plan is fixed. A move shifts one outage of an AC circuit or a DC pole to
another feasible week, and it is evaluated exactly: the dispatch of the two
affected weeks is solved again in every scenario (weather year and, in a
load-block run, load block). Moves are ranked lexicographically, see
docs/methods.md:

1. System cost, i.e. dispatch cost plus VOLL-priced ENS, weighted as in the
   objective. A move that lowers it is accepted.
2. At equal cost (relative tolerance), the loss cost of the outage. This is the
   additional ohmic loss of the remaining parallel circuits, priced at the mean
   nodal price of the two ends. Flows and prices come from a dispatch of the
   fixed GMS plan without line outages, so every element and week has one
   fixed loss cost.

Each weekly problem is the Benders subproblem LP. It is built once with the
full topology; an outage sets the Ohm's-law coefficients and the capacity of
the element to zero. The country export-shortage guard is added as binaries,
as in the compact model, so the search prices a plan like the final
evaluation does.

In a load-block run the search decides on all load blocks, weighted by their
hours, so a move is judged by the annual cost the run reports, as in the GMS
stage. Load-block runs use the identifier ``lsb``. The compact model evaluates
the final plan and writes the stage outputs.
"""

from __future__ import annotations

import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import gurobipy as gp
import pandas as pd
from gurobipy import GRB

_MODEL_DIR = Path(__file__).resolve().parent
if str(_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(_MODEL_DIR))

from solve_tyndp_opf import (  # noqa: E402
    AC_OUTAGE_TOL,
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
    DEFAULT_THETA_BOUND_RAD,
    DEFAULT_VOLL_EUR_MWH,
    DEFAULT_WINTER_PROTECT_CHP,
    DEFAULT_WINTER_PROTECTED_FUEL_CODES,
    MAX_MAINT_LINE_UNITS_PER_COUNTRY_WEEK,
    _activate_recourse_objective,
    _build_benders_subproblem_context,
    _build_output_suffix,
    _build_weekly_dispatch_subproblem,
    _configure_weekly_subproblem_objective,
    _country_net_export_capacity_bound,
    _country_net_export_expr,
    _evaluate_fixed_master_solution,
    _extract_master_week_state,
    _normalize_weather_weights,
    _prepare_solver_context,
    _write_output_frame,
    _zone_shortage_guard_bound,
)
from solve_tyndp_opf_heuristic import (  # noqa: E402
    _apply_line_move,
    _can_place_line_ticket,
    _fixed_state_from_schedule_outputs,
    _line_country_counts,
    _line_ticket_active_weeks,
    _line_ticket_for_move,
)

from model.solver_common import COST_OBJECTIVE_EUR_PER_UNIT, _cost_recourse_weights  # noqa: E402

DEFAULT_TMS_LOCAL_SEARCH_CANDIDATE_WEEKS = 3
DEFAULT_TMS_LOCAL_SEARCH_MAX_PASSES = 3
DEFAULT_TMS_LOCAL_SEARCH_COST_REL_TOL = 1.0e-6
# Elements without a line resistance (transformers, line tables without r_eq)
# get R/X = 0.1. The factor scales all weeks of an element alike, so it does not
# change which week the tie-break prefers for that element.
R_OVER_X_PROXY = 0.1
# HVDC links: losses at rated power as a share of the rating, scaled with the
# squared flow. Again only the ranking of a link's weeks depends on it.
DC_LOSS_SHARE_AT_RATING = 0.01

MOVE_COLUMNS = [
    "pass",
    "element_type",
    "element_id",
    "old_week",
    "new_week",
    "delta_system_cost",
    "delta_loss_cost",
    "reason",
    "system_cost_after",
]
LOSS_COLUMNS = [
    "element_type",
    "element_id",
    "week",
    "loss_cost",
    "loss_cost_eur",
    "mean_abs_flow_mw",
    "loss_factor_proxy",
]


def _log(message: str) -> None:
    print(f"[TMS-LS] {message}", flush=True)


# ---------------------------------------------------------------------------
# Loss cost of an outage
# ---------------------------------------------------------------------------


def _ac_loss_factors(ctx: dict[str, Any], data: dict[str, Any]) -> tuple[dict[str, float], dict[str, bool]]:
    """Resistance of one circuit over the squared voltage (ohm per kV²) per AC element.

    The reduced line table gives the equivalent resistance of all circuits of a
    line, so one circuit has ``circuits`` times that value. ``loss_mw =
    factor * flow_mw**2``. Without a resistance the factor follows from the
    series susceptance (``b = V²/x``) and ``R_OVER_X_PROXY``.
    """
    scale_to_mw = float(ctx.get("power_scale_to_mw", 1.0))
    rows: dict[str, Any] = {}
    path = str((data.get("input_resolved_paths") or {}).get("NETWORK_LINES") or "")
    if path and Path(path).is_file():
        table = pd.read_csv(path, sep=";", low_memory=False).rename(columns=str.strip)
        if {"line_id", "voltage", "circuits", "r_eq"}.issubset(table.columns):
            for row in table.itertuples(index=False):
                rows[str(row.line_id).strip()] = row
    source_ids = data.get("ac_source_id", {})
    factors: dict[str, float] = {}
    proxy: dict[str, bool] = {}
    for element in ctx["ac_corr"]:
        element = str(element)
        row = rows.get(str(source_ids.get(element, "")).strip())
        factor = None
        if row is not None:
            r_eq = pd.to_numeric(getattr(row, "r_eq", None), errors="coerce")
            voltage = pd.to_numeric(getattr(row, "voltage", None), errors="coerce")
            circuits = pd.to_numeric(getattr(row, "circuits", None), errors="coerce")
            if all(pd.notna(value) and float(value) > 0.0 for value in (r_eq, voltage, circuits)):
                factor = float(r_eq) * float(circuits) / float(voltage) ** 2
        proxy[element] = factor is None
        if factor is None:
            beta_mw_per_rad = abs(float(ctx["ac_b"][element])) * scale_to_mw
            factor = R_OVER_X_PROXY / beta_mw_per_rad if beta_mw_per_rad > 0.0 else 0.0
        factors[element] = float(factor)
    return factors, proxy


def _ac_parallel_circuits(ctx: dict[str, Any], data: dict[str, Any]) -> dict[str, int]:
    """Physical circuits between the two buses of each AC element's corridor."""
    parent_of = {str(k): str(v) for k, v in data.get("ac_parent_corridor", {}).items()}
    reported = {str(k): int(v) for k, v in data.get("ac_parent_physical_circuits", {}).items()}
    counted: dict[str, int] = {}
    for element in ctx["ac_corr"]:
        parent = parent_of.get(str(element), str(element))
        counted[parent] = counted.get(parent, 0) + max(1, int(ctx["ac_npar"][element]))
    out = {}
    for element in ctx["ac_corr"]:
        parent = parent_of.get(str(element), str(element))
        out[str(element)] = max(1, reported.get(parent) or counted[parent])
    return out


def _additional_loss_mw(*, own_loss_mw: float, parallel: int, element_is_link: bool) -> float:
    """Extra loss of the remaining parallel circuits when one circuit or pole is out.

    For ``n`` equal AC circuits that carry the corridor flow, one circuit out
    adds ``n/(n-1)`` times the loss of that circuit. For an HVDC link of ``n``
    poles (one element), it adds ``1/(n-1)`` times the loss of the link. A
    single circuit or pole has no parallel path in the formula; its own loss
    ranks its weeks instead.
    """
    n = int(parallel)
    if n <= 1:
        return float(own_loss_mw)
    return float(own_loss_mw) * (1.0 / (n - 1) if element_is_link else n / (n - 1))


def _outage_loss_costs(
    *,
    ctx: dict[str, Any],
    baseline: dict[tuple[int, int], dict[str, Any]],
    weights: dict[int, float],
    ac_factors: dict[str, float],
    ac_proxy: dict[str, bool],
    ac_parallel: dict[str, int],
) -> tuple[dict[tuple[str, str, int], float], pd.DataFrame]:
    """Weighted loss cost (objective units) of one outage per element and week."""
    scale_to_mw = float(ctx.get("power_scale_to_mw", 1.0))
    scale_from_mw = 1.0 / scale_to_mw if scale_to_mw else 1.0
    weeks = sorted(int(w) for w in ctx["weeks"])
    ac_ends = ctx["ac_ends"]
    dc_ends = ctx["dc_ends"]
    costs: dict[tuple[str, str, int], float] = {}
    flows: dict[tuple[str, str, int], float] = {}
    for (year, week), solution in baseline.items():
        weight = float(weights.get(int(year), 0.0))
        prices = solution["prices"]
        for element, flow in solution["f_ac"].items():
            flow_mw = abs(float(flow)) * scale_to_mw
            own = float(ac_factors.get(element, 0.0)) * flow_mw**2
            extra_mw = _additional_loss_mw(own_loss_mw=own, parallel=ac_parallel.get(element, 1), element_is_link=False)
            bus_from, bus_to = ac_ends[element]
            price = max(0.0, 0.5 * (float(prices.get(bus_from, 0.0)) + float(prices.get(bus_to, 0.0))))
            key = ("ac", str(element), int(week))
            costs[key] = costs.get(key, 0.0) + weight * price * extra_mw * scale_from_mw
            flows[key] = flows.get(key, 0.0) + weight * flow_mw
        for link, flow in solution["f_dc"].items():
            if ctx.get("dc_branch_type", {}).get(str(link), "link") == "converter":
                continue
            rating_mw = float(ctx["dc_pmax"][link]) * scale_to_mw
            flow_mw = abs(float(flow)) * scale_to_mw
            own = DC_LOSS_SHARE_AT_RATING * flow_mw**2 / rating_mw if rating_mw > 0.0 else 0.0
            extra_mw = _additional_loss_mw(own_loss_mw=own, parallel=int(ctx["dc_poles"][link]), element_is_link=True)
            bus_from, bus_to = dc_ends[link]
            price = max(0.0, 0.5 * (float(prices.get(bus_from, 0.0)) + float(prices.get(bus_to, 0.0))))
            key = ("dc", str(link), int(week))
            costs[key] = costs.get(key, 0.0) + weight * price * extra_mw * scale_from_mw
            flows[key] = flows.get(key, 0.0) + weight * flow_mw
    total_weight = sum(float(weights.get(int(y), 0.0)) for y in ctx["years"]) or 1.0
    rows = []
    for element_type, elements in (("ac", ctx["ac_corr"]), ("dc", ctx["dc_links"])):
        for element in elements:
            for week in weeks:
                key = (element_type, str(element), week)
                if key not in costs:
                    continue
                rows.append(
                    {
                        "element_type": element_type,
                        "element_id": str(element),
                        "week": week + 1,
                        "loss_cost": costs[key],
                        "loss_cost_eur": costs[key] * COST_OBJECTIVE_EUR_PER_UNIT,
                        "mean_abs_flow_mw": flows[key] / total_weight,
                        "loss_factor_proxy": int(bool(ac_proxy.get(str(element), element_type == "dc"))),
                    }
                )
    return costs, pd.DataFrame(rows, columns=LOSS_COLUMNS)


# ---------------------------------------------------------------------------
# Weekly dispatch problems, kept alive in worker processes
# ---------------------------------------------------------------------------


class _WeekModel:
    """Dispatch of one scenario (weather year, load block) and week with switchable lines."""

    def __init__(self, ctx: dict[str, Any], *, ref_year: int, year: int, week: int, a_group_week: dict[str, float]):
        build_ctx = dict(ctx)
        # Plain Ohm's-law equalities for every element; outages are applied by
        # zeroing coefficients, which removes the element exactly.
        build_ctx.update(line_maint=False, exact_single_line_outage=False, fixed_line_topology=False)
        state = _extract_master_week_state(
            ctx=build_ctx,
            week=int(week),
            a_group_week=a_group_week,
            m_corr_week={str(l): 0.0 for l in ctx["ac_corr"]},
            m_dc_week={str(k): 0.0 for k in ctx["dc_links"]},
        )
        state["country_export_allowed"] = {}
        bundle = _build_weekly_dispatch_subproblem(
            ctx=build_ctx, week_state=state, year=int(year), week=int(week), ref_year=int(ref_year),
            objective_kind="ens", name_suffix="tms_ls",
        )
        _configure_weekly_subproblem_objective(bundle, "ens")
        m = bundle["m"]
        m.Params.OutputFlag = 0
        m.Params.Threads = 1
        m.Params.MIPGap = 0.0
        m.update()
        self.m = m
        self.ens_expr = bundle["ens_expr"]
        self.f_ac = bundle["network_vars"]["f_ac"]
        self.f_dc = bundle["network_vars"]["f_dc"]
        constraints = bundle["constraints"]
        self.ac_cap = (constraints["ac_cap_pos"], constraints["ac_cap_neg"])
        self.dc_cap = (constraints["dc_cap_pos"], constraints["dc_cap_neg"])
        self.group_cap = constraints["group_cap"]
        self.cap_unit = {str(g): float(ctx["cap_unit_mw"][g]) for g in ctx["groups"]}
        self.units = {str(g): float(state["group_avail_units"].get(str(g), 0.0)) for g in ctx["groups"]}
        self.full_ac = {str(l): float(c) for l, c in state["ac_capacity_week"].items()}
        self.capacity_ac = dict(self.full_ac)
        self.capacity_dc = {str(k): float(c) for k, c in state["dc_capacity_week"].items()}
        by_name = {c.ConstrName: c for c in m.getConstrs()}
        theta = bundle["network_vars"]["theta"]
        self.ohm: dict[str, tuple[gp.Constr, list[tuple[gp.Var, float]]]] = {}
        for element in ctx["ac_corr"]:
            constr = by_name.get(f"c_ohm_{int(year)}_{int(week)}_{element}")
            if constr is None:
                continue
            bus_from, bus_to = ctx["ac_ends"][element]
            terms = [(theta[bus_from], m.getCoeff(constr, theta[bus_from])), (theta[bus_to], m.getCoeff(constr, theta[bus_to]))]
            self.ohm[str(element)] = (constr, terms)
        self.share = {str(l): 1.0 for l in self.ohm}
        self.balance = {
            str(n): by_name[f"c_node_balance_{int(year)}_{int(week)}_{n}"]
            for n in ctx["buses"]
            if f"c_node_balance_{int(year)}_{int(week)}_{n}" in by_name
        }
        if bool(ctx.get("country_export_shortage_guard", DEFAULT_COUNTRY_EXPORT_SHORTAGE_GUARD)):
            self._add_export_shortage_guard(ctx, bundle=bundle, year=int(year), week=int(week))
        m.update()

    def _add_export_shortage_guard(self, ctx: dict[str, Any], *, bundle: dict[str, Any], year: int, week: int) -> None:
        """The guard of the compact model, with its binaries free."""
        m = bundle["m"]
        ens = bundle["dispatch_vars"]["ens"]
        for zone in ctx["balance_zones"]:
            allowed = m.addVar(vtype=GRB.BINARY, name=f"tms_ls_export_allowed_{zone}")
            bound = _country_net_export_capacity_bound(
                country=zone, bus_country=ctx["bus_country"], ac_corr=ctx["ac_corr"], ac_ends=ctx["ac_ends"],
                ac_fmax=ctx["ac_fmax"], dc_links=ctx["dc_links"], dc_ends=ctx["dc_ends"], dc_pmax=ctx["dc_pmax"],
            )
            net_export = _country_net_export_expr(
                country=zone, bus_country=ctx["bus_country"], ac_corr=ctx["ac_corr"], ac_ends=ctx["ac_ends"],
                ac_flow=lambda line: self.f_ac[line], dc_links=ctx["dc_links"], dc_ends=ctx["dc_ends"],
                dc_flow=lambda link: self.f_dc[link],
            )
            m.addConstr(net_export <= float(bound) * allowed, name=f"tms_ls_export_guard_{zone}")
            if ens is not None:
                shortage_bound = _zone_shortage_guard_bound(
                    source_countries=ctx["balance_zone_sources"][zone], peak_load_cn_bus=ctx["peak_load_cn_bus"],
                    bus_by_country=ctx["bus_by_country"], fr_req=ctx["fr_req"], year=year, week=week,
                )
                m.addConstr(
                    gp.quicksum(ens[c] for c in ctx["balance_zone_sources"][zone])
                    <= float(shortage_bound) * (1.0 - allowed),
                    name=f"tms_ls_shortage_guard_{zone}",
                )

    def apply(
        self,
        ac_capacity: dict[str, float],
        dc_capacity: dict[str, float],
        group_units: dict[str, float] | None = None,
    ) -> None:
        """Set the line capacities (and thermal availability) of one plan.

        Only changed elements are touched. ``group_units`` are the available
        units per thermal group; the GMS benchmark of ``simulated_annealing``
        changes them, the TMS search leaves them at the fixed GMS plan.

        An AC element out of service gets capacity zero and Ohm's-law
        coefficients zero, so its flow is zero and it no longer couples the
        angles of its ends. A partial outage would scale the susceptance with
        the available share, as the exact fixed topology does.
        """
        cap_pos, cap_neg = self.ac_cap
        for element, capacity in ac_capacity.items():
            capacity = float(capacity)
            if self.capacity_ac.get(element) != capacity:
                cap_pos[element].RHS = capacity
                cap_neg[element].RHS = capacity
                self.capacity_ac[element] = capacity
            if element not in self.ohm:
                continue
            full = self.full_ac.get(element, 0.0)
            share = 0.0 if capacity <= AC_OUTAGE_TOL or full <= 0.0 else min(1.0, capacity / full)
            if share != self.share[element]:
                constr, terms = self.ohm[element]
                for var, coefficient in terms:
                    self.m.chgCoeff(constr, var, coefficient * share)
                self.share[element] = share
        dc_pos, dc_neg = self.dc_cap
        for link, capacity in dc_capacity.items():
            capacity = float(capacity)
            if self.capacity_dc.get(link) != capacity:
                dc_pos[link].RHS = capacity
                dc_neg[link].RHS = capacity
                self.capacity_dc[link] = capacity
        for group, units in (group_units or {}).items():
            units = max(0.0, float(units))
            if self.units.get(group) != units:
                self.group_cap[group].RHS = self.cap_unit[group] * units
                self.units[group] = units

    def solve(self) -> tuple[float, float]:
        """System cost and ENS of the current plan; infinite if no solution exists."""
        self.m.optimize()
        if int(self.m.SolCount) <= 0 or int(self.m.Status) not in (GRB.OPTIMAL, GRB.SUBOPTIMAL):
            return math.inf, math.inf
        return float(self.m.ObjVal), float(self.ens_expr.getValue())

    def prices_and_flows(self) -> dict[str, Any] | None:
        """Nodal prices (dual of the balance, objective units per power unit) and flows."""
        cost, _ = self.solve()
        if not math.isfinite(cost):
            return None
        flows_ac = {str(l): float(v.X) for l, v in self.f_ac.items()}
        flows_dc = {str(k): float(v.X) for k, v in self.f_dc.items()}
        fixed = self.m.fixed() if self.m.IsMIP else self.m
        try:
            fixed.Params.OutputFlag = 0
            fixed.optimize()
            names = {c.ConstrName: c for c in fixed.getConstrs()} if fixed is not self.m else None
            prices = {}
            for bus, constr in self.balance.items():
                target = names[constr.ConstrName] if names is not None else constr
                prices[bus] = float(target.Pi)
        finally:
            if fixed is not self.m:
                fixed.dispose()
        return {"prices": prices, "f_ac": flows_ac, "f_dc": flows_dc, "cost": cost}


_WORKER: dict[str, Any] = {}


def _worker_init(payload: dict[str, Any]) -> None:
    """Store the shared inputs of one worker and drop the models of a previous run."""
    for model in _WORKER.get("models", {}).values():
        model.m.dispose()
    _WORKER.clear()
    _WORKER.update(payload)
    _WORKER["models"] = {}


def _worker_model(year: int, week: int) -> _WeekModel:
    """Weekly model of one scenario, built on first use and kept for the run."""
    key = (int(year), int(week))
    model = _WORKER["models"].get(key)
    if model is None:
        a_group = _WORKER["a_group"]
        model = _WeekModel(
            _WORKER["ctx"], ref_year=_WORKER["ref_year"], year=int(year), week=int(week),
            a_group_week={str(g): float(a_group[(g, int(week))]) for g in _WORKER["ctx"]["groups"]},
        )
        _WORKER["models"][key] = model
    return model


def _worker_evaluate(states: dict[int, tuple]) -> dict[tuple[int, int], tuple[float, float]]:
    """Cost and ENS per (scenario, week) of this worker.

    A week's state is (AC capacities, DC capacities) or, for a changed thermal
    plan, (AC capacities, DC capacities, available units per group).
    """
    out = {}
    for week, state in states.items():
        for year in _WORKER["years"]:
            model = _worker_model(year, week)
            model.apply(*state)
            out[(int(year), int(week))] = model.solve()
    return out


def _worker_baseline(states: dict[int, tuple[dict[str, float], dict[str, float]]]) -> dict[tuple[int, int], dict[str, Any] | None]:
    """Nodal prices and flows per (scenario, week) of this worker, for the loss costs."""
    out = {}
    for week, (ac_capacity, dc_capacity) in states.items():
        for year in _WORKER["years"]:
            model = _worker_model(year, week)
            model.apply(ac_capacity, dc_capacity)
            out[(int(year), int(week))] = model.prices_and_flows()
    return out


class _WeeklyEvaluator:
    """Solves weekly problems in worker processes, each owning some scenarios."""

    def __init__(
        self,
        ctx: dict[str, Any],
        *,
        ref_year: int,
        a_group: dict[tuple[str, int], float],
        n_workers: int,
        years: list[int],
    ):
        payload_ctx = _build_benders_subproblem_context(ctx=ctx)
        # The Benders worker context carries everything the weekly LPs need;
        # the week state also needs the unit counts.
        payload_ctx.update(
            n_units=dict(ctx["n_units"]),
            years=[int(y) for y in ctx["years"]],
            weeks=[int(w) for w in ctx["weeks"]],
        )
        # One process per share of the scenarios: a worker keeps the models of
        # its scenarios for all weeks, so a move re-solves warm models only.
        years = [int(y) for y in years]
        n = max(1, min(int(n_workers or 1), len(years)))
        self.payloads = [
            {"ctx": payload_ctx, "ref_year": int(ref_year), "a_group": dict(a_group), "years": years[i::n]}
            for i in range(n)
        ]
        self.executors: list[ProcessPoolExecutor] = []
        if n > 1:
            self.executors = [
                ProcessPoolExecutor(max_workers=1, initializer=_worker_init, initargs=(payload,))
                for payload in self.payloads
            ]
        else:
            _worker_init(self.payloads[0])

    def _map(self, function, states):
        """Run ``function`` on every worker and merge the per-scenario results."""
        if not self.executors:
            return function(states)
        out = {}
        for future in [executor.submit(function, states) for executor in self.executors]:
            out.update(future.result())
        return out

    def evaluate(self, states):
        """Cost and ENS per (scenario, week) for line capacities given per week."""
        return self._map(_worker_evaluate, states)

    def baseline(self, states):
        """Prices and flows per (scenario, week) for line capacities given per week."""
        return self._map(_worker_baseline, states)

    def close(self) -> None:
        """Stop the workers and free their models."""
        for executor in self.executors:
            executor.shutdown(wait=True)
        if not self.executors:
            _worker_init({})


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def move_improves(*, delta_cost: float, delta_loss: float, cost_tolerance: float) -> bool:
    """Lexicographic acceptance: lower cost, or equal cost and lower loss cost."""
    if not math.isfinite(float(delta_cost)):
        return False
    if float(delta_cost) < -float(cost_tolerance):
        return True
    return abs(float(delta_cost)) <= float(cost_tolerance) and float(delta_loss) < 0.0


def ranks_first(
    candidate: tuple[float, float], incumbent: tuple[float, float], *, cost_tolerance: float
) -> bool:
    """Order of two improving moves, each (cost change, loss change): lower cost first.

    Cost changes within the tolerance count as equal, and the loss change
    decides. Otherwise solver noise between equally good target weeks, e.g. two
    weeks where the outage costs nothing, would pick the week, not the losses.
    """
    if abs(float(candidate[0]) - float(incumbent[0])) > float(cost_tolerance):
        return float(candidate[0]) < float(incumbent[0])
    return float(candidate[1]) < float(incumbent[1])


def _week_capacities(
    ctx: dict[str, Any],
    *,
    week: int,
    a_group: dict[tuple[str, int], float],
    m_corr: dict[tuple[str, int], float],
    m_dc: dict[tuple[str, int], float],
) -> tuple[dict[str, float], dict[str, float]]:
    """AC and DC capacities of one week for a line plan, as the weekly LPs use them."""
    state = _extract_master_week_state(
        ctx=ctx,
        week=int(week),
        a_group_week={str(g): float(a_group[(g, int(week))]) for g in ctx["groups"]},
        m_corr_week={str(l): float(m_corr[(str(l), int(week))]) for l in ctx["ac_corr"]},
        m_dc_week={str(k): float(m_dc[(str(k), int(week))]) for k in ctx["dc_links"]},
    )
    return dict(state["ac_capacity_week"]), dict(state["dc_capacity_week"])


def _scheduled_outages(ctx: dict[str, Any], counts: dict[str, dict[tuple[str, int], float]]) -> list[tuple[str, str, int]]:
    """One (type, element, start week) entry per outage of the plan; converters follow their links."""
    outages = []
    for (element, week), starts in counts["s_corr"].items():
        outages.extend([("ac", str(element), int(week))] * int(round(float(starts))))
    for (link, week), starts in counts["s_dc"].items():
        if ctx.get("dc_branch_type", {}).get(str(link), "link") == "converter":
            continue
        outages.extend([("dc", str(link), int(week))] * int(round(float(starts))))
    return outages


def prepare_line_search(
    ctx: dict[str, Any],
    *,
    ref_year: int,
    a_group: dict[tuple[str, int], float],
    counts: dict[str, dict[tuple[str, int], float]],
    data: dict[str, Any],
    n_workers: int,
    years: list[int],
    weights: dict[int, float],
) -> tuple[_WeeklyEvaluator, dict[tuple[str, str, int], float], pd.DataFrame, dict[tuple[int, int], tuple[float, float]]]:
    """Workers, loss cost per outage and week, and the weekly cost of the start plan.

    Shared by the local search and the simulated annealing benchmark of the TMS
    stage (``simulated_annealing.py``). The caller closes the evaluator.
    """
    weeks = sorted(int(w) for w in ctx["weeks"])
    evaluator = _WeeklyEvaluator(ctx, ref_year=ref_year, a_group=a_group, n_workers=n_workers, years=years)
    try:
        zero_ac = {(str(l), w): 0.0 for l in ctx["ac_corr"] for w in weeks}
        zero_dc = {(str(k), w): 0.0 for k in ctx["dc_links"] for w in weeks}
        _log(f"Dispatch without line outages for loss prices: weeks={len(weeks)}, scenarios={len(years)}")
        baseline = evaluator.baseline(
            {w: _week_capacities(ctx, week=w, a_group=a_group, m_corr=zero_ac, m_dc=zero_dc) for w in weeks}
        )
        failed = [key for key, value in baseline.items() if value is None]
        if failed:
            raise RuntimeError(f"Dispatch without line outages failed for (weather year, week) {failed[:5]}.")
        ac_factors, ac_proxy = _ac_loss_factors(ctx, data)
        loss, loss_table = _outage_loss_costs(
            ctx=ctx, baseline=baseline, weights=weights, ac_factors=ac_factors, ac_proxy=ac_proxy,
            ac_parallel=_ac_parallel_circuits(ctx, data),
        )
        _log(
            f"Loss costs ready: elements={loss_table[['element_type', 'element_id']].drop_duplicates().shape[0]}, "
            f"resistance proxies={sum(ac_proxy.values())} of {len(ac_proxy)} AC elements"
        )
        cost = evaluator.evaluate(
            {
                w: _week_capacities(ctx, week=w, a_group=a_group, m_corr=counts["m_corr"], m_dc=counts["m_dc"])
                for w in weeks
            }
        )
        infeasible = [key for key, value in cost.items() if not math.isfinite(value[0])]
        if infeasible:
            raise RuntimeError(f"Weekly dispatch of the start plan failed for {infeasible[:5]}.")
    except BaseException:
        evaluator.close()
        raise
    return evaluator, loss, loss_table, cost


def run_tms_local_search(
    ctx: dict[str, Any],
    *,
    ref_year: int,
    fixed_state: dict[str, dict[Any, float]],
    data: dict[str, Any],
    n_workers: int = 1,
    time_limit_s: float | None = None,
    candidate_weeks: int = DEFAULT_TMS_LOCAL_SEARCH_CANDIDATE_WEEKS,
    max_passes: int = DEFAULT_TMS_LOCAL_SEARCH_MAX_PASSES,
    cost_rel_tol: float = DEFAULT_TMS_LOCAL_SEARCH_COST_REL_TOL,
    decision_years: list[int] | None = None,
) -> dict[str, Any]:
    """Improve the line plan of ``fixed_state`` with the GMS plan held fixed.

    ``decision_years`` are the scenarios the moves are evaluated on (default:
    all); costs reported by the search refer to them.
    """
    started = time.perf_counter()
    deadline = started + float(time_limit_s) if time_limit_s and float(time_limit_s) > 0 else math.inf
    weeks = sorted(int(w) for w in ctx["weeks"])
    years = [int(y) for y in (decision_years or ctx["years"])]
    all_weights = _cost_recourse_weights(ctx)
    weights = {y: float(all_weights.get(y, 0.0)) for y in years}
    a_group = fixed_state["a_group"]
    counts = {key: dict(fixed_state[key]) for key in ("m_corr", "s_corr", "m_dc", "s_dc")}
    country_counts = _line_country_counts(ctx, m_corr=counts["m_corr"], m_dc=counts["m_dc"])

    def capacities(week: int) -> tuple[dict[str, float], dict[str, float]]:
        # Line capacities of the current plan in one week.
        return _week_capacities(ctx, week=week, a_group=a_group, m_corr=counts["m_corr"], m_dc=counts["m_dc"])

    def move(ticket, old_week, new_week) -> None:
        # Remove an outage (new_week None), place it (old_week None) or shift it;
        # keeps the element, country and border counts of the heuristic rules.
        _apply_line_move(
            ctx, ticket=ticket, old_week=old_week, new_week=new_week, m_corr=counts["m_corr"],
            s_corr=counts["s_corr"], m_dc=counts["m_dc"], s_dc=counts["s_dc"], country_counts=country_counts,
        )

    evaluator, loss, loss_table, cost = prepare_line_search(
        ctx, ref_year=ref_year, a_group=a_group, counts=counts, data=data, n_workers=n_workers, years=years,
        weights=weights,
    )
    try:

        def total(values: dict[tuple[int, int], tuple[float, float]], week_set) -> float:
            # Weighted system cost of the given weeks over the decision scenarios.
            return sum(weights[y] * values[(y, int(w))][0] for y in years for w in week_set)

        start_cost = total(cost, weeks)
        outages = _scheduled_outages(ctx, counts)
        _log(f"Start plan: system cost {start_cost:.6f}, outages={len(outages)}")
        moves: list[dict[str, Any]] = []
        evaluations = 0
        stopped_by_time = False
        for pass_index in range(1, int(max_passes) + 1):
            accepted = 0

            def potential(outage: tuple[str, str, int]) -> float:
                # Loss cost the outage could save at best; outages are visited
                # from the largest potential down.
                element_type, element, week = outage
                best = min(loss.get((element_type, element, w), 0.0) for w in weeks)
                return loss.get(outage, 0.0) - best

            for index, (element_type, element, old_week) in enumerate(sorted(outages, key=lambda o: (-potential(o), o))):
                if time.perf_counter() > deadline:
                    stopped_by_time = True
                    break
                if (element_type, element, old_week) not in outages:
                    continue
                old_loss = loss.get((element_type, element, old_week), 0.0)
                ticket = _line_ticket_for_move(ctx, element_type, element)
                move(ticket, old_week, None)
                targets = sorted(
                    (
                        w for w in weeks
                        if w != old_week
                        and loss.get((element_type, element, w), 0.0) < old_loss
                        and _can_place_line_ticket(
                            ctx, ticket=ticket, week=w, m_corr=counts["m_corr"], m_dc=counts["m_dc"],
                            country_counts=country_counts,
                        )
                    ),
                    key=lambda w: (loss.get((element_type, element, w), 0.0), w),
                )[: max(1, int(candidate_weeks))]
                best: dict[str, Any] | None = None
                for new_week in targets:
                    move(ticket, None, new_week)
                    affected = sorted(
                        set(_line_ticket_active_weeks(ctx, ticket, old_week))
                        | set(_line_ticket_active_weeks(ctx, ticket, new_week))
                    )
                    trial = evaluator.evaluate({w: capacities(w) for w in affected})
                    evaluations += 1
                    move(ticket, new_week, None)
                    old_cost = total(cost, affected)
                    delta_cost = total(trial, affected) - old_cost
                    delta_loss = loss.get((element_type, element, new_week), 0.0) - old_loss
                    tolerance = float(cost_rel_tol) * max(1.0, abs(old_cost))
                    if not move_improves(delta_cost=delta_cost, delta_loss=delta_loss, cost_tolerance=tolerance):
                        continue
                    rank = (delta_cost if delta_cost < -tolerance else 0.0, delta_loss)
                    if best is None or ranks_first(
                        rank, best["rank"], cost_tolerance=max(tolerance, best["tolerance"])
                    ):
                        best = {
                            "rank": rank, "tolerance": tolerance, "new_week": new_week, "trial": trial,
                            "delta_cost": delta_cost, "delta_loss": delta_loss,
                            "reason": "cost" if delta_cost < -tolerance else "loss",
                        }
                move(ticket, None, old_week if best is None else best["new_week"])
                if best is None:
                    continue
                cost.update(best["trial"])
                outages.remove((element_type, element, old_week))
                outages.append((element_type, element, best["new_week"]))
                accepted += 1
                moves.append(
                    {
                        "pass": pass_index, "element_type": element_type, "element_id": element,
                        "old_week": old_week + 1, "new_week": best["new_week"] + 1,
                        "delta_system_cost": best["delta_cost"], "delta_loss_cost": best["delta_loss"],
                        "reason": best["reason"], "system_cost_after": total(cost, weeks),
                    }
                )
                if index % 50 == 0:
                    _log(
                        f"pass {pass_index}: outage {index + 1}/{len(outages)}, moves={len(moves)}, "
                        f"evaluations={evaluations}, system cost {total(cost, weeks):.6f}"
                    )
            _log(f"Pass {pass_index} finished: accepted={accepted}, system cost {total(cost, weeks):.6f}")
            if accepted == 0 or stopped_by_time:
                break
        final_cost = total(cost, weeks)
        return {
            "counts": counts,
            "moves": pd.DataFrame(moves, columns=MOVE_COLUMNS),
            "loss_table": loss_table,
            "stats": {
                # Cost over the decision scenarios (every scenario of the run).
                "tms_search_start_decision_cost": start_cost,
                "tms_search_final_decision_cost": final_cost,
                "tms_search_decision_scenarios": len(years),
                "tms_search_moves": len(moves),
                "tms_search_moves_cost": sum(1 for row in moves if row["reason"] == "cost"),
                "tms_search_moves_loss": sum(1 for row in moves if row["reason"] == "loss"),
                "tms_search_evaluations": evaluations,
                "tms_search_runtime_s": time.perf_counter() - started,
                "tms_search_stopped_by_time": int(stopped_by_time),
                "tms_search_candidate_weeks": int(candidate_weeks),
                "tms_search_cost_rel_tol": float(cost_rel_tol),
            },
        }
    finally:
        evaluator.close()


# ---------------------------------------------------------------------------
# Solver entry point
# ---------------------------------------------------------------------------


def solve_single_year_tms_local_search(
    *,
    DATA: dict,
    output_dir: Path,
    ref_year: int,
    warm_start_heuristic_dir: Path | str | None,
    warm_start_heuristic_suffix: str | None = "_heuristic",
    fix_thermal_maintenance_from_heuristic: bool = True,
    line_maint: bool = True,
    ntc: bool = False,
    seed: int | None = None,
    gurobi_parameters: dict | None = None,
    bess_avail: float,
    winter_weeks: dict | list[int] | None = None,
    network_mode: str = "opf",
    flow_formulation: str | None = None,
    long_revision_min_share: float = 0.1,
    long_revision_max_share: float = 1.0,
    long_revision_enabled: bool = DEFAULT_LONG_REVISION_ENABLED,
    long_revision_target_share: float | None = DEFAULT_LONG_REVISION_TARGET_SHARE,
    primary_obj: str = "system_cost",
    objective_order: tuple[str, ...] | list[str] | None = None,
    include_f2: bool = True,
    allow_ens: bool = True,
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
    voll_eur_mwh: float = DEFAULT_VOLL_EUR_MWH,
    dsr_activation_cost_eur_mwh: float = DEFAULT_DSR_ACTIVATION_COST_EUR_MWH,
    write_outputs: bool = True,
    n_workers: int = 1,
    candidate_weeks: int = DEFAULT_TMS_LOCAL_SEARCH_CANDIDATE_WEEKS,
    max_passes: int = DEFAULT_TMS_LOCAL_SEARCH_MAX_PASSES,
    cost_rel_tol: float = DEFAULT_TMS_LOCAL_SEARCH_COST_REL_TOL,
    output_suffix: str | None = None,
    **_unused: Any,
) -> dict[str, Any]:
    """TMS stage with the GMS plan fixed: local search, then the standard outputs.

    The schedule directory is the sequential hand-off: optimized GMS plus the
    heuristic line plan as start. The search budget is the Gurobi time limit.
    Moves are decided on all scenarios of the run (all load blocks), i.e. on
    the annual cost the run reports. The final plan is evaluated with the
    compact model, which writes the same outputs as the MIP TMS stage.
    """
    _ = seed
    if not bool(line_maint):
        raise ValueError("The TMS local search schedules line maintenance; line_maint must be true.")
    if warm_start_heuristic_dir is None or not bool(fix_thermal_maintenance_from_heuristic):
        raise ValueError("The TMS local search needs the fixed GMS plan and a start line plan (warm start).")
    if str(network_mode) != "opf" or str(flow_formulation or "theta") != "theta":
        raise ValueError("The TMS local search supports the OPF theta formulation only.")
    if str(primary_obj) != "system_cost" or (objective_order and list(objective_order) != ["system_cost"]):
        raise ValueError("The TMS local search ranks plans by system_cost; use the cost objective preset.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ctx = _prepare_solver_context(
        DATA=DATA, line_maint=True, ntc=ntc, gurobi_parameters=gurobi_parameters, bess_avail=bess_avail,
        winter_weeks=winter_weeks, network_mode=network_mode, flow_formulation="theta",
        long_revision_min_share=long_revision_min_share, long_revision_max_share=long_revision_max_share,
        long_revision_enabled=long_revision_enabled, long_revision_target_share=long_revision_target_share,
        benders_beta_tolerance=DEFAULT_BENDERS_BETA_TOLERANCE, exact_single_line_outage=exact_single_line_outage,
        theta_bound_rad=theta_bound_rad, big_m_flow_factor=big_m_flow_factor,
        max_line_maint_units_per_country_week=max_line_maint_units_per_country_week,
        line_maint_max_border_maint_capacity_share=line_maint_max_border_maint_capacity_share,
        line_max_loading_factor=line_max_loading_factor, capacity_reserve_slack_penalty_m=capacity_reserve_slack_penalty_m,
        country_self_supply_min_margin=country_self_supply_min_margin, country_self_supply_hard=country_self_supply_hard,
        country_self_supply_slack_penalty_m=country_self_supply_slack_penalty_m,
        winter_protected_fuel_codes=winter_protected_fuel_codes, winter_protect_chp=winter_protect_chp,
        country_export_shortage_guard=country_export_shortage_guard, allow_ens=allow_ens,
        build_europe_gross_reserve=False, require_positive_europe_gross_reserve=False,
        voll_eur_mwh=voll_eur_mwh, dsr_activation_cost_eur_mwh=dsr_activation_cost_eur_mwh,
    )
    ctx["weather_weight"] = _normalize_weather_weights(ctx["years"], ctx["weather_weight"])
    ctx["include_f2"] = bool(include_f2)
    _activate_recourse_objective(ctx, "system_cost")
    fixed_state = _fixed_state_from_schedule_outputs(
        ctx=ctx, schedule_dir=Path(warm_start_heuristic_dir), schedule_suffix=str(warm_start_heuristic_suffix or ""),
        line_maint=True,
    )
    time_limit_s = float((gurobi_parameters or {}).get("TIME_LIMIT_S", 0.0) or 0.0)
    # Decide on every scenario (all load blocks): the annual cost the run reports.
    decision_years = [int(y) for y in ctx["years"]]
    _log(
        f"TMS local search started: ref_year={ref_year}, schedule={warm_start_heuristic_dir}, workers={n_workers}, "
        f"candidate_weeks={candidate_weeks}, max_passes={max_passes}, time_limit_s={time_limit_s:g}, "
        f"decision scenarios={len(decision_years)} of {len(ctx['years'])}"
    )
    search = run_tms_local_search(
        ctx, ref_year=int(ref_year), fixed_state=fixed_state, data=DATA, n_workers=int(n_workers),
        time_limit_s=time_limit_s, candidate_weeks=int(candidate_weeks), max_passes=int(max_passes),
        cost_rel_tol=float(cost_rel_tol), decision_years=decision_years,
    )
    fixed_state.update({key: dict(values) for key, values in search["counts"].items()})
    suffix = _build_output_suffix(ntc=ntc, line_maint=True, output_suffix=output_suffix)
    if write_outputs:
        _write_output_frame(output_dir, f"tms_local_search_moves{suffix}.csv", search["moves"], columns=MOVE_COLUMNS)
        _write_output_frame(output_dir, f"tms_outage_loss_cost{suffix}.csv", search["loss_table"], columns=LOSS_COLUMNS)
    stats = dict(search["stats"], tms_search_evaluated_scenarios=len(ctx["years"]))
    _log(
        f"TMS local search finished: moves={stats['tms_search_moves']} (cost {stats['tms_search_moves_cost']}, "
        f"loss {stats['tms_search_moves_loss']}), decision-scenario cost {stats['tms_search_start_decision_cost']:.6f} -> "
        f"{stats['tms_search_final_decision_cost']:.6f}, runtime={stats['tms_search_runtime_s']:.1f}s; "
        f"evaluating the final plan over {len(ctx['years'])} scenarios"
    )
    evaluation = _evaluate_fixed_master_solution(
        ctx=ctx, ref_year=int(ref_year), fixed_state=fixed_state, output_dir=output_dir, ntc=ntc, line_maint=True,
        objective_mode="singleobj", primary_obj="system_cost", objective_order=None, objective_caps=None,
        output_suffix=output_suffix, write_outputs=write_outputs, compute_iis=False, include_f2=include_f2,
        run_metrics_extra={"run_status_scope": "tms_local_search", **stats},
    )
    return {**evaluation, "fixed_master_state": fixed_state, "solver_context": ctx, "tms_local_search": stats}
