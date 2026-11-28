"""Weather-year multicut Benders for the continuous CEP LP.

Investments are shared; each complete weather year is an independent recourse
LP. Sparse annual templates are cached, but only one native recourse model is
resident at a time. Cuts use a bounded Lagrangian certificate, not an assumed
identity between a rounded primal objective and its dual support plane.

This module owns the mathematical primitives and the public ``solve_benders``
entry point. The restartable/adaptive controller lives in ``benders_driver``;
``benders_annual`` handles inexact barrier evaluations. The basic controller
below remains the compatibility path for configurations without these features.
Both controllers use the same annual matrix and certificate construction.
"""

# Method and data references
# - rahmaniani2017: Rahmaniani et al. (2017), Benders decomposition review; background
#   of the weather-year multicut Benders.
# - gurobioptimizationllc2026: Gurobi Optimization (2026), reference manual; LP and PDHG
#   solver.
# Related work (not implemented here):
# - constante-flores2021: Constante-Flores and Conejo (2021), relaxation and
#   decomposition for large-scale problems.
# - tonissen2021: Toenissen et al. (2021), column-and-constraint generation for
#   two-stage stochastic programs.

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import logging
import math
import time

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pandas as pd
from scipy import sparse

from planning.horizon import HorizonInputs
from planning.model import CEPModel, INF, _Rows
from planning.scaling import SolverScaling
from planning.benders_budget import allocate_annual_budget, AnnualBudgetExceeded, bounded_wall_budget
from planning.benders_warmstart import LPWarmStart
from planning.benders_result_cache import CandidateResultCache, AnnualResultCacheError

LOG = logging.getLogger(__name__)
CAPACITY_FAMILIES = ("P_res", "P_gas", "P_bess", "S_line", "P_link", "SI", "P_el")
# This order defines every flat capacity vector, cut gradient and saved point.
# Changing it requires a checkpoint/layout migration, not merely a new label.


class BendersFailure(RuntimeError):
    """No globally certified CEP result may be exported from this solve."""


def annual_inputs(x: HorizonInputs, year_index: int) -> HorizonInputs:
    """Slice, without time aggregation; annual cycles and calendar weeks remain."""
    start = year_index * x.blocks_per_year
    stop = start + x.blocks_per_year
    arrays = {name: getattr(x, name)[:, start:stop] for name in (
        "load", "res_cf", "exo_avail", "exo_cost", "hydro_inflow", "dsr_avail"
    )}
    for name in ("line_availability", "line_susceptance_factor", "line_resistance_factor", "link_availability"):
        value = getattr(x, name)
        arrays[name] = None if value is None else value[:, start:stop]
    return replace(x, weather_years=[x.weather_years[year_index]], year_weights=np.array([1.]),
                   thermal_availability=None if x.thermal_availability is None else x.thermal_availability[:, start:stop],
                   h2_demand_week=x.h2_demand_week[year_index:year_index + 1],
                   h2_demand_block=None if x.h2_demand_block is None else x.h2_demand_block[year_index:year_index + 1],
                   **arrays)


class CapacityMaster(CEPModel):
    """The same physical investment bounds, costs and static constraints."""
    def build(self):
        x = self.x
        res, th, bs, lines, links, eb, areas = x.res, x.thermal, x.bess, x.lines, x.links, x.electrolyser_buses, x.areas
        planned = th[th.planned.astype(bool)]
        self._var("P_res", len(res), lb=res.existing_mw.to_numpy(float), ub=res.p_max_mw.to_numpy(float))
        self._cost("P_res", res.capex_eur_per_mw.to_numpy(float))
        self._var("P_gas", len(planned), lb=planned.capacity_mw.to_numpy(float))
        self._cost("P_gas", planned.capex_eur_per_mw.to_numpy(float))
        self._var("P_bess", len(bs), lb=bs.brownfield_mw.to_numpy(float))
        self._cost("P_bess", bs.capex_eur_per_mw.to_numpy(float))
        self._var("S_line", len(lines), lb=lines.s_nom_mw.to_numpy(float), ub=np.maximum(lines.s_nom_max_mw, lines.s_nom_mw).to_numpy(float))
        self._cost("S_line", lines.capex_eur_per_mw.to_numpy(float))
        self._var("P_link", len(links), lb=links.p_nom_mw.to_numpy(float), ub=np.maximum(links.p_nom_max_mw, links.p_nom_mw).to_numpy(float))
        self._cost("P_link", links.capex_eur_per_mw.to_numpy(float))
        existing = areas.si_existing_mws.fillna(0.).to_numpy(float)
        self._var("SI", len(areas), lb=existing, ub=np.where(areas.si_enabled.fillna(False).to_numpy(bool), INF, existing))
        self._cost("SI", areas.si_cost_eur_per_mws.fillna(0.).to_numpy(float))
        if "power_mw" in eb:
            fixed = eb.power_mw.to_numpy(float)
            self._var("P_el", len(eb), lb=fixed, ub=fixed)
        elif "max_mw" in eb:
            self._var("P_el", len(eb), ub=eb.max_mw.to_numpy(float))
        else:
            self._var("P_el", len(eb))
        countries = eb.country.astype(str).to_numpy()
        unique = sorted(set(countries))
        rows = _Rows(len(unique))
        rows.add("P_el", [unique.index(c) for c in countries], np.arange(len(eb)), 1.)
        self._add("electrolyser_country", rows, "==", x.electrolyser_power.reindex(unique).fillna(0.).to_numpy())
        self._build_bands()
        self._build_volume_limit()
        self.cap_objective = sum((coef @ self.vars[name] for name, coef in self.objective), gp.LinExpr())
        self.model.setObjective(self.cap_objective, GRB.MINIMIZE)
        self.model.update()
        if any(np.any(np.asarray(v.LB) < 0.) for v in self.vars.values()):
            raise ValueError("Benders investments must be nonnegative physical capacities")
        return self

    def capacity_vector(self):
        """Return the current master point in the canonical solver-unit order."""
        return np.concatenate([np.asarray(self.vars[k].X) for k in CAPACITY_FAMILIES])

    def capacity_expression(self, gradient):
        """Lift a flat cut gradient back onto the master's capacity variables."""
        offset, expression = 0, gp.LinExpr()
        for name in CAPACITY_FAMILIES:
            n = self.sizes[name]
            if n:
                expression = expression + gradient[offset:offset + n] @ self.vars[name]
            offset += n
        return expression


@dataclass
class Cut:
    """Affine support in solver units: ``intercept + gradient @ capacities``.

    Optimality cuts underestimate annual operating cost. Feasibility cuts
    instead require this expression to be nonpositive. The caller records the
    kind; the same compact representation is used in version-1 checkpoints.
    """

    intercept: float
    gradient: np.ndarray
    roundoff_allowance: float = 0.

    def at(self, point):
        return float(self.intercept + self.gradient @ point)


@dataclass
class AnnualTemplate:
    """Reusable sparse annual LP and the data needed to certify its cuts.

    Numerical arrays retain the compiled row/column order and solver units.
    Only investment bounds vary between annual solves; CAPEX is zero here
    because the master pays it once. ``box_*`` bounds certify Lagrangian
    residuals without tightening the original physical LP. Warm-start and
    unit-column metadata are disposable caches, never part of a result proof.
    """

    x: HorizonInputs
    matrix: sparse.csr_matrix
    rhs: np.ndarray
    senses: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    costs: np.ndarray
    slices: dict
    row_slices: dict
    column_scales: dict
    row_scales: dict
    scaling: SolverScaling
    res_dispatch_mode: str
    res_dispatch_groups: object
    box_lower: np.ndarray
    box_upper: np.ndarray
    capacities: np.ndarray
    col_nnz: np.ndarray
    unit_columns: np.ndarray | None = None
    unit_rows: np.ndarray | None = None
    unit_signs: np.ndarray | None = None
    warm_start: object | None = None

    @classmethod
    def compile(cls, x, *, scaling="native", res_dispatch="classes"):
        """Assemble once, retain sparse data, then release the native model."""
        from planning.benders_bounds import operational_box
        source = CEPModel(x, {"OutputFlag": 0}, scaling=scaling, res_dispatch=res_dispatch)
        try:
            source.build()
            m = source.model
            offset, slices = 0, {}
            for name, n in source.sizes.items():
                slices[name] = slice(offset, offset + n)
                offset += n
            assert offset == m.NumVars
            offset, row_slices = 0, {}
            for name, constr in source.cons.items():
                n = int(constr.size)
                row_slices[name] = slice(offset, offset + n)
                offset += n
            assert offset == m.NumConstrs
            caps = np.concatenate([np.arange(slices[k].start, slices[k].stop) for k in CAPACITY_FAMILIES])
            costs = np.asarray(m.Obj, float)
            costs[caps] = 0.  # CAPEX is charged once, in the master.
            lower, upper = np.asarray(m.LB, float), np.asarray(m.UB, float)
            box_l, box_u = operational_box(x, source.sizes, source.scaling)
            box_l, box_u = np.maximum(box_l, lower), np.minimum(box_u, upper)
            operational = np.ones(m.NumVars, bool)
            operational[caps] = False
            if not (np.isfinite(box_l[operational]).all() and np.isfinite(box_u[operational]).all()):
                raise ValueError("Finite equivalent operational box is required for dual certificates")
            if np.any(box_l[operational] > box_u[operational]):
                raise BendersFailure("Contradictory operational bounds")
            matrix = m.getA().tocsr()
            counts = np.bincount(matrix.indices, minlength=m.NumVars)
            return cls(x, matrix, np.asarray(m.RHS, float), np.asarray(m.Sense), lower, upper, costs,
                       slices, row_slices, dict(source.column_scales), dict(source.row_scales), source.scaling,
                       source.res_dispatch_mode, getattr(source, "res_dispatch_groups", None),
                       box_l, box_u, caps, counts)
        finally:
            source.model.dispose()
            source.vars.clear()
            source.cons.clear()
            source.objective.clear()
            gc.collect()

    @property
    def operational(self):
        mask = np.ones(len(self.costs), bool)
        mask[self.capacities] = False
        return mask

    def objective_floor(self):
        """Initial recourse lower bound before the first weather-specific cut."""
        keep = self.operational
        c, lo, hi = self.costs[keep], self.box_lower[keep], self.box_upper[keep]
        terms = np.nextafter(np.minimum(c * lo, c * hi), -np.inf)
        return _sum_interval(terms)[0]

    def _dual_product(self, dual):
        """Sparse product enclosure, preserving exact unit cancellations."""
        product = np.asarray(self.matrix.T @ dual).ravel()
        magnitude = np.asarray(abs(self.matrix).T @ np.abs(dual)).ravel()
        eps = np.finfo(float).eps
        operations = 2. * self.col_nnz + 8.
        gamma = operations * eps / (1. - operations * eps)
        error = 4. * gamma * magnitude / (1. - gamma) + 4. * eps * np.abs(product)
        if self.unit_columns is None:
            # SOC differences and one-row slacks have exact +/-1 products.
            # Keeping their true cancellation avoids multiplying a fictitious
            # residual by a reservoir bound of tens of millions of MWh.
            csc = self.matrix.tocsc()
            columns = np.flatnonzero((self.col_nnz >= 1) & (self.col_nnz <= 2))
            first = csc.indptr[columns]
            paired = self.col_nnz[columns] == 2
            second = np.minimum(first + 1, max(0, csc.nnz - 1))
            valid = (np.abs(csc.data[first]) == 1.) & (~paired | (np.abs(csc.data[second]) == 1.))
            columns, first, second, paired = columns[valid], first[valid], second[valid], paired[valid]
            self.unit_columns = columns.astype(self.matrix.indices.dtype, copy=False)
            self.unit_rows = np.column_stack((csc.indices[first], csc.indices[second]))
            self.unit_signs = np.column_stack((csc.data[first], np.where(paired, csc.data[second], 0.))).astype(np.int8)
        if len(self.unit_columns):
            terms = dual[self.unit_rows] * self.unit_signs
            precise = terms[:, 0] + terms[:, 1]
            product[self.unit_columns] = precise
            pair_error = np.where(self.unit_signs[:, 1] == 0., 0., np.abs(np.spacing(np.abs(precise))))
            pair_error[precise == 0.] = 0.  # exact cancellation of two binary floats
            error[self.unit_columns] = pair_error
        return product, error

    def optimality_cut(self, dual):
        """Certify a lower support even when the dual is only approximate.

        Project row multipliers onto their valid signs and minimize the
        remaining Lagrangian over finite operational bounds. Outward rounding
        makes numerical stationarity errors weaken the cut rather than turn
        it into an invalid lower bound.
        """
        dual = np.asarray(dual, float).copy()
        if dual.shape != self.rhs.shape or not np.isfinite(dual).all():
            raise BendersFailure("Nonfinite or wrongly shaped annual dual vector")
        dual[self.senses == "<"] = np.minimum(dual[self.senses == "<"], 0.)
        dual[self.senses == ">"] = np.maximum(dual[self.senses == ">"], 0.)
        if not np.isfinite(dual).all():
            raise BendersFailure("Nonfinite annual dual vector")
        product, error = self._dual_product(dual)
        reduced = self.costs - product
        subtract = (self.costs != 0.) & (product != 0.)
        error[subtract] += np.abs(np.spacing(np.abs(reduced[subtract])))
        keep = self.operational
        constant_terms = _interval_min_product(reduced[keep] - error[keep], reduced[keep] + error[keep],
                                               self.box_lower[keep], self.box_upper[keep])
        intercept = _dot_interval(dual, self.rhs)[0] + _sum_interval(constant_terms)[0]
        gradient = np.nextafter(reduced[self.capacities] - error[self.capacities], -np.inf)  # investments >=0
        return Cut(float(np.nextafter(intercept, -np.inf)), gradient, float(np.max(error, initial=0.)))

    def feasibility_cut(self, farkas):
        """Convert an infeasibility ray into a necessary capacity inequality."""
        lam = np.asarray(farkas, float).copy()
        if lam.shape != self.rhs.shape or not np.isfinite(lam).all():
            raise BendersFailure("Nonfinite or wrongly shaped Farkas vector")
        lam[self.senses == "<"] = np.maximum(lam[self.senses == "<"], 0.)
        lam[self.senses == ">"] = np.minimum(lam[self.senses == ">"], 0.)
        if not np.isfinite(lam).all():
            raise BendersFailure("Nonfinite Farkas vector")
        product, error = self._dual_product(lam)
        keep = self.operational
        terms = _interval_min_product(product[keep] - error[keep], product[keep] + error[keep],
                                      self.box_lower[keep], self.box_upper[keep])
        # Necessary condition: gradient*x + intercept <= 0.
        intercept = _sum_interval(terms)[0] - _dot_interval(lam, self.rhs)[1]
        gradient = np.nextafter(product[self.capacities] - error[self.capacities], -np.inf)
        norm = float(np.max(np.abs(gradient), initial=0.))
        if norm == 0.:
            norm = max(abs(intercept), 1.)
        # Normalize arbitrary ray scaling so the master feasibility tolerance
        # is not amplified by tiny cut coefficients.
        return Cut(float(np.nextafter(intercept / norm, -np.inf)), np.nextafter(gradient / norm, -np.inf))


def _interval_min_product(a_lo, a_hi, x_lo, x_hi):
    """Outward-rounded lower product bound over two scalar interval arrays."""
    result = np.minimum(np.minimum(a_lo * x_lo, a_lo * x_hi), np.minimum(a_hi * x_lo, a_hi * x_hi))
    return np.nextafter(result, -np.inf)


def _sum_interval(terms):
    """Enclose the sum while retaining accuracy under strong cancellation."""
    # math.fsum compensates cancellation and avoids the platform-dependent
    # precision of longdouble (which is float64 on Windows).
    terms = np.asarray(terms, float)
    total = math.fsum(terms)
    error = 2. * abs(float(np.spacing(abs(total))))
    return float(np.nextafter(total - error, -np.inf)), float(np.nextafter(total + error, np.inf))


def _dot_interval(a, b):
    """Enclose a dot product, including multiplication and summation error."""
    products = np.asarray(a, float) * np.asarray(b, float)
    lo, hi = _sum_interval(products)
    magnitude = math.fsum(np.abs(products))
    eps = np.finfo(float).eps
    multiplication_error = 4. * eps * magnitude / (1. - eps)
    return float(np.nextafter(lo - multiplication_error, -np.inf)), float(np.nextafter(hi + multiplication_error, np.inf))


class AnnualModel(CEPModel):
    """Rehydrate a compiled annual matrix without repeating Python row assembly."""
    def __init__(self, template: AnnualTemplate, capacities, options):
        self.template, self.x = template, template.x
        self.scaling = template.scaling
        self.column_scales, self.row_scales = template.column_scales, template.row_scales
        self.res_dispatch_mode = template.res_dispatch_mode
        self.res_dispatch_groups = template.res_dispatch_groups
        self.res_dispatch_reconstruction = {}
        self.T, self.W, self.S = self.x.blocks_per_year, 1, self.x.blocks_per_year
        self.model = gp.Model("cep_annual_recourse")
        try:
            if "OutputFlag" in options:
                self.model.setParam("OutputFlag", options["OutputFlag"])
            for key, value in options.items():
                if key != "OutputFlag":
                    self.model.setParam(key, value)
            lo, hi = template.lower.copy(), template.upper.copy()
            lo[template.capacities] = capacities
            hi[template.capacities] = capacities
            self.flat = self.model.addMVar(len(lo), lb=lo, ub=hi, obj=template.costs)
            self.rows = self.model.addMConstr(template.matrix, self.flat, template.senses, template.rhs)
            self.vars = {k: self.flat[sl] for k, sl in template.slices.items()}
            self.cons = {k: self.rows[sl] for k, sl in template.row_slices.items()}
            self.sizes = {k: sl.stop - sl.start for k, sl in template.slices.items()}
            offset, self.capacity_values = 0, {}
            for name in CAPACITY_FAMILIES:
                n = self.sizes[name]
                self.capacity_values[name] = np.asarray(capacities[offset:offset + n], float).copy()
                offset += n
            self.model.update()
        except BaseException:
            self.model.dispose()
            raise

    def value(self, name):
        if name in self.capacity_values:
            # These are fixed parameters, not independent annual investments.
            return self.capacity_values[name] * self.column_scales[name]
        return super().value(name)

    def dispose(self):
        self.model.dispose()
        self.vars.clear()
        self.cons.clear()


def _remaining(deadline):
    """Enforce a monotonic deadline shared by construction and all solves."""
    remaining = deadline - time.monotonic()
    if remaining <= 0.:
        raise BendersFailure("Benders time budget exhausted; no export or carry-over permitted")
    return remaining


def _barrier_without_crossover(options):
    """An explicit barrier-only LP must never acquire an implicit basis solve."""
    return int(options.get("Method", -1)) == 2 and int(options.get("Crossover", -1)) == 0


def _solver_options(options, *, master, remaining, logfile=None):
    """Apply role-specific settings without extending the caller's allowance.

    The small bound master uses one-thread dual simplex. Annual LPs retain
    their requested method; a crossover-free barrier run suppresses vector
    warm starts because processing those vectors can otherwise invoke crossover.
    """
    result = dict(options)
    if master:
        result = {k: v for k, v in result.items() if not k.startswith("PDHG")}
        result["Method"] = 1
        result["Threads"] = 1
        result["FeasibilityTol"] = min(float(result.get("FeasibilityTol", 1e-6)), 1e-9)
        result["OptimalityTol"] = min(float(result.get("OptimalityTol", 1e-6)), 1e-9)
    if not master and _barrier_without_crossover(result):
        # Gurobi's barrier warm-start vectors are processed through crossover.
        # Keep them stored, but do not feed them to a pure barrier solve.
        result["LPWarmStart"] = 0
    result["TimeLimit"] = min(float(result.get("TimeLimit", remaining)), remaining)
    if logfile is not None:
        result["LogFile"] = str(logfile)
    return result


def _require_quality(model, *, tolerance):
    """Check native residuals for the non-adaptive annual compatibility path."""
    values = {k: float(model.model.getAttr(k)) for k in ("BoundVio", "ConstrVio")}
    if not all(np.isfinite(v) and v <= tolerance for v in values.values()):
        raise BendersFailure(f"Annual primal residuals exceed the reviewed tolerance: {values}")
    return values


def _pdhg_iterations(model):
    """Read optional PDHG diagnostics without requiring that solver method."""
    try:
        return int(model.getAttr("PDHGIterCount"))
    except (AttributeError, gp.GurobiError):
        return 0


def _solve_annual(template, point, options, deadline, config, *, extract=False, settings=None):
    """Route annual evaluation while sharing one fixed per-weather deadline.

    Adaptive barrier solves return independently checked primal/dual evidence.
    The compatibility path below requires a native optimum and can use the
    explicitly selected PDHG/simplex fallback rules. Neither path may silently
    polish an explicitly crossover-free barrier solution with simplex.
    """
    if config.get("adaptive_annual", {}).get("enabled", False) and _barrier_without_crossover(options):
        from planning.benders_annual import solve_annual
        return solve_annual(template, point, options, deadline, config, extract=extract, settings=settings)
    try:
        annual = allocate_annual_budget(deadline, config, config.get("_remaining_weather", 1))
        active_options = _solver_options(options, master=False, remaining=annual.remaining())
        native = AnnualModel(template, point, active_options)
        requested_method = int(options.get("Method", -1))
        barrier_only = _barrier_without_crossover(active_options)
        pdhg_iterations, fallback_reason, calls = 0, None, 0
        warm_applied = False
        try:
            previous = getattr(template, "warm_start", None)
            if previous is not None and config.get("warm_start", True) and not barrier_only:
                previous.apply(native.model, native.flat, native.rows, key=id(template),
                               fixed_indices=template.capacities, fixed_values=point)
                warm_applied = True
            primary = annual.primary_limit(requested_method == 6)
            if primary <= 0.:
                native.model.setParam("Method", 1)
                fallback_reason = "construction_used_primary_budget"
                primary = annual.remaining()
            native.model.setParam("TimeLimit", min(float(options.get("TimeLimit", primary)), primary))

            def optimize(method=None, *, infeasibility_diagnostic=False):
                nonlocal calls, pdhg_iterations
                if barrier_only and method == 1 and not infeasibility_diagnostic:
                    raise BendersFailure("Barrier-only mode forbids automatic Simplex polishing")
                if method is not None:
                    native.model.setParam("Method", method)
                    native.model.setParam("TimeLimit", min(float(options.get("TimeLimit", annual.remaining())), annual.remaining()))
                native.model.optimize()
                calls += 1
                pdhg_iterations = max(pdhg_iterations, _pdhg_iterations(native.model))
                annual.remaining()
                return int(native.model.Status)

            status = optimize()
            if status == GRB.INF_OR_UNBD:
                native.model.setParam("DualReductions", 0)
                fallback_reason = "ambiguous_status"
                status = optimize(2 if barrier_only else 1)
            if requested_method == 6 and status in (GRB.TIME_LIMIT, GRB.MEM_LIMIT, GRB.NUMERIC,
                                                    GRB.SUBOPTIMAL, GRB.ITERATION_LIMIT):
                fallback_reason = status
                status = optimize(1)
            if status == GRB.INFEASIBLE:
                native.model.setParam("InfUnbdInfo", 1)
                status = optimize(1, infeasibility_diagnostic=True)
                if status != GRB.INFEASIBLE:
                    raise BendersFailure("Annual infeasibility was not confirmed by certificate solve")
                cut = template.feasibility_cut(native.rows.FarkasDual)
                annual.remaining()
                if cut.at(point) <= float(config.get("certificate_tolerance", 1e-9)):
                    raise BendersFailure(f"Annual Farkas cut does not exclude the infeasible incumbent (support={cut.at(point):.12g}, native_proof={native.model.FarkasProof:.12g})")
                return {"feasible": False, "cut": cut, "status": status,
                        "pdhg_iterations": pdhg_iterations, "fallback_reason": fallback_reason,
                        "solver_calls": calls, "method": 1, "annual_budget_s": annual.seconds,
                        "warm_start_applied": warm_applied}
            if status != GRB.OPTIMAL:
                raise BendersFailure(f"Annual LP did not finish OPTIMAL (status {status}); no partial export")
            try:
                quality = _require_quality(native, tolerance=float(config.get("primal_tolerance", 1e-6)))
            except BendersFailure as error:
                if barrier_only:
                    raise BendersFailure("Barrier-only solution fails primal quality; no automatic Crossover/Simplex, no export: " + str(error)) from error
                if int(native.model.Params.Method) == 1:
                    raise
                fallback_reason = "primal_quality"
                if optimize(1) != GRB.OPTIMAL:
                    raise BendersFailure("Annual primal-quality polishing did not finish OPTIMAL")
                quality = _require_quality(native, tolerance=float(config.get("primal_tolerance", 1e-6)))
            value = float(native.model.ObjVal)
            cut = template.optimality_cut(native.rows.Pi)
            if not math.isfinite(value) or not math.isfinite(cut.at(point)):
                raise BendersFailure("Nonfinite annual primal or dual certificate")
            scale = template.scaling.objective_scale
            allowance = max(float(config.get("absolute_gap_eur", .01)) / scale,
                            float(config.get("relative_gap", 1e-6)) * max(abs(value), 1. / scale))
            if cut.at(point) > value + allowance:
                raise BendersFailure("Dual lower certificate exceeds the feasible annual objective")
            polished = False
            # A valid conservative cut need not touch the current primal point.
            # Keep it in pure barrier mode; the unchanged GLOBAL LB/UB gap is
            # still required before any result is returned or exported.
            if value - cut.at(point) > allowance * .1 and int(native.model.Params.Method) != 1 and not barrier_only:
                if optimize(1) != GRB.OPTIMAL:
                    raise BendersFailure("Annual dual-certificate polishing did not finish OPTIMAL")
                polished = True
                quality = _require_quality(native, tolerance=float(config.get("primal_tolerance", 1e-6)))
                value = float(native.model.ObjVal)
                cut = template.optimality_cut(native.rows.Pi)
                if cut.at(point) > value + allowance:
                    raise BendersFailure("Polished dual certificate exceeds annual primal objective")
            if config.get("warm_start", True):
                template.warm_start = LPWarmStart.capture(native.model, native.flat, native.rows, key=id(template))
            result = None
            if extract:
                from planning.solve import extract_results
                result = extract_results(native, template.x, settings or {})
            annual.remaining()
            return {"feasible": True, "cut": cut, "value": value, "quality": quality,
                    "result": result, "status": GRB.OPTIMAL, "method": int(native.model.Params.Method),
                    "pdhg_iterations": pdhg_iterations, "fallback_reason": fallback_reason,
                    "polished": polished, "solver_calls": calls, "annual_budget_s": annual.seconds,
                    "warm_start_applied": warm_applied,
                    "barrier_no_crossover": barrier_only,
                    "warm_start_vectors_suppressed": bool(barrier_only and previous is not None),
                    "certificate_gap_eur": (value - cut.at(point)) * scale,
                    "warm_start_bytes": getattr(getattr(template, "warm_start", None), "nbytes", 0)}
        finally:
            native.dispose()
            gc.collect()
    except AnnualBudgetExceeded as error:
        raise BendersFailure(str(error)) from error


def _assert_eu_totals(master, required):
    """Verify that constructing the master preserved configured EU equalities."""
    actual = dict(zip(master.eu_totals_used.carrier.astype(str), master.eu_totals_used.eu_total_mw))
    for row in required.dropna(subset=["eu_total_mw"]).itertuples(index=False):
        value = actual.get(str(row.carrier))
        if value is None or not np.isclose(value, row.eu_total_mw, rtol=1e-10, atol=1e-6):
            raise BendersFailure(f"European capacity equality changed for {row.carrier}")


def solve_benders(inputs: HorizonInputs, settings: dict, *, solver_options=None):
    """Solve one fixed-impedance horizon, returning only a certified result.

    Enabling checkpointing, stabilization or adaptive annual accuracy selects
    the restartable controller. Keeping the basic path explicit preserves old
    configurations' fallback preferences, diagnostics and convergence defaults.
    Impedance updates and myopic carry-over belong to the outer solve pipeline.
    """
    policy = settings.get("benders", {})
    if any(policy.get(key, {}).get("enabled", False) for key in
           ("stabilization", "adaptive_annual", "checkpoint")):
        from planning.benders_driver import solve
        return solve(inputs, settings, solver_options=solver_options)
    inputs.validate()
    if not np.isfinite(inputs.year_weights).all() or np.any(inputs.year_weights < 0.):
        raise ValueError("Benders weather probabilities must be finite and nonnegative")
    config = dict(settings.get("benders", {}))
    options = dict(settings["solver"] if solver_options is None else solver_options)
    from planning.solve import require_solver_runtime
    require_solver_runtime(options)
    budget = float(config.get("time_limit_s", options.get("TimeLimit", 86400.)))
    if not np.isfinite(budget) or budget <= 0.:
        raise ValueError("Benders time_limit_s must be positive and finite")
    try:
        budget = bounded_wall_budget(budget, config.get("deadline_epoch"))
    except AnnualBudgetExceeded as error:
        raise BendersFailure(str(error)) from error
    rel_gap = float(config.get("relative_gap", 1e-6))
    abs_gap = float(config.get("absolute_gap_eur", .01))
    max_iter = int(config.get("max_iterations", 200))
    if not (np.isfinite(rel_gap) and np.isfinite(abs_gap) and 0. <= rel_gap < 1. and 0. <= abs_gap and max_iter > 0):
        raise ValueError("Invalid Benders gap or iteration budget")
    # Validate annual quotas before constructing any native models.
    config["_weather_count"] = len(inputs.weather_years)
    allocate_annual_budget(budget, config, len(inputs.weather_years), now=0.)
    deadline = time.monotonic() + budget
    scaling = settings.get("numerics", {}).get("unit_system", "native")
    formulation = settings.get("formulation", {}).get("res_dispatch", "classes")
    master = CapacityMaster(inputs, _solver_options(options, master=True, remaining=_remaining(deadline)), scaling=scaling)
    templates, trace, best_point = [], [], None
    log_dir = None
    lower_bound, upper_bound = -np.inf, np.inf
    cuts, feasibility_cuts = 0, 0
    try:
        master.build()
        if config.get("log_dir"):
            from planning.common import format_path
            log_dir = format_path(config["log_dir"], settings, year=inputs.target_year)
            log_dir.mkdir(parents=True, exist_ok=True)
            master.model.setParam("LogFile", str(log_dir / "benders_master.log"))
        if config.get("require_unchanged_eu_totals", False):
            _assert_eu_totals(master, inputs.eu_totals)
        for index in range(len(inputs.weather_years)):
            _remaining(deadline)
            LOG.info("compile Benders annual template weather=%s", inputs.weather_years[index])
            templates.append(AnnualTemplate.compile(annual_inputs(inputs, index), scaling=scaling, res_dispatch=formulation))
        if not templates:
            raise ValueError("Benders needs at least one weather year")
        floors = np.array([t.objective_floor() for t in templates])
        eta = master.model.addMVar(len(templates), lb=floors, name="annual_operating_cost")
        master.model.setObjective(master.cap_objective + inputs.year_weights @ eta, GRB.MINIMIZE)
        master.model.update()
        cost_scale = master.scaling.objective_scale
        cap_costs = np.concatenate([np.asarray(master.vars[k].Obj) for k in CAPACITY_FAMILIES])
        config["_weather_count"] = len(templates)
        result_cache = CandidateResultCache(templates, primal_tolerance=float(config.get("primal_tolerance", 1e-6)), relative_gap=rel_gap, absolute_gap_eur=abs_gap)
        preferred_methods = [int(options.get("Method", -1))] * len(templates)
        for iteration in range(1, max_iter + 1):
            master.model.setParam("TimeLimit", _remaining(deadline))
            master.model.optimize()
            if master.model.Status != GRB.OPTIMAL:
                raise BendersFailure(f"Capacity master not OPTIMAL (status {master.model.Status})")
            candidate_lower = float(master.model.ObjBound)
            if not np.isfinite(candidate_lower):
                raise BendersFailure("Capacity master has no finite native objective bound")
            candidate_lower = float(np.nextafter(candidate_lower, -np.inf))
            lower_bound = max(lower_bound, candidate_lower)
            # Static rows are power/volume constraints; cuts are cost rows.
            # Do not judge a residual in EUR by a power-unit threshold.
            power_tol = float(config.get("primal_tolerance", 1e-6))
            if float(master.model.BoundVio) > power_tol:
                raise BendersFailure("Master capacity bound violation")
            for constraint in master.cons.values():
                slack, sense = np.asarray(constraint.Slack), np.asarray(constraint.Sense)
                violation = np.where(sense == "=", np.abs(slack), np.where(sense == "<", -slack, slack))
                if np.max(violation, initial=0.) > power_tol:
                    raise BendersFailure("Master static capacity constraints violate tolerance")
            cost_tol = max(power_tol, abs_gap / cost_scale * .1)
            if float(master.model.ConstrVio) > cost_tol:
                raise BendersFailure("Master cost cuts violate tolerance")
            point = master.capacity_vector()
            # A rounded master solution must never expand a recourse bound.
            cap_lower = np.concatenate([np.asarray(master.vars[k].LB) for k in CAPACITY_FAMILIES])
            cap_upper = np.concatenate([np.asarray(master.vars[k].UB) for k in CAPACITY_FAMILIES])
            point = np.clip(point, cap_lower, cap_upper)
            outcomes = []
            for index, template in enumerate(templates):
                LOG.info("Benders iteration=%d weather=%s", iteration, template.x.weather_years[0])
                annual_options = dict(options)
                annual_options["Method"] = preferred_methods[index]
                if log_dir is not None:
                    annual_options["LogFile"] = str(log_dir / f"benders_{iteration:04d}_weather_{template.x.weather_years[0]}.log")
                annual_config = dict(config, _remaining_weather=len(templates) - index)
                outcome = _solve_annual(template, point, annual_options, deadline, annual_config, extract=True, settings=settings)
                outcomes.append(outcome)
                if outcome.get("fallback_reason") is not None and not _barrier_without_crossover(options):
                    preferred_methods[index] = int(outcome["method"])
                cut = outcome["cut"]
                expression = master.capacity_expression(cut.gradient) + cut.intercept
                if outcome["feasible"]:
                    master.model.addConstr(eta[index] >= expression)
                    cuts += 1
                else:
                    master.model.addConstr(expression <= 0.)
                    feasibility_cuts += 1
            feasible = all(o["feasible"] for o in outcomes)
            if feasible:
                candidate_upper = float(cap_costs @ point + sum(float(w) * o["value"] for w, o in zip(inputs.year_weights, outcomes)))
                if candidate_upper < upper_bound:
                    try:
                        result_cache.commit(point, outcomes, templates=templates)
                    except AnnualResultCacheError as error:
                        raise BendersFailure("Annual result cache verification failed: " + str(error)) from error
                    upper_bound, best_point = candidate_upper, point.copy()
            absolute = (upper_bound - lower_bound) * cost_scale
            relative = (upper_bound - lower_bound) / max(abs(upper_bound), 1. / cost_scale) if np.isfinite(upper_bound) else np.inf
            if np.isfinite(upper_bound) and upper_bound < lower_bound - max(abs_gap / cost_scale, rel_gap * max(abs(upper_bound), 1. / cost_scale)):
                raise BendersFailure("Global lower certificate exceeds feasible incumbent")
            trace.append({"benders_iteration": iteration, "lower_bound_eur": lower_bound * cost_scale,
                          "upper_bound_eur": None if not np.isfinite(upper_bound) else upper_bound * cost_scale,
                          "absolute_gap_eur": None if not np.isfinite(absolute) else max(0., absolute),
                          "relative_gap": None if not np.isfinite(relative) else max(0., relative),
                          "optimality_cuts": cuts, "feasibility_cuts": feasibility_cuts,
                          "pdhg_iterations": sum(o.get("pdhg_iterations", 0) for o in outcomes),
                          "solver_calls": sum(o.get("solver_calls", 1) for o in outcomes),
                          "simplex_fallbacks": sum(o.get("fallback_reason") is not None and o.get("method") == 1 for o in outcomes),
                          "annual_budget_s_max": max(o.get("annual_budget_s", 0.) for o in outcomes),
                          "annual_warm_starts": sum(o.get("warm_start_applied", False) for o in outcomes),
                          "annual_barrier_no_crossover": sum(o.get("barrier_no_crossover", False) for o in outcomes),
                          "annual_warm_start_vectors_suppressed": sum(o.get("warm_start_vectors_suppressed", False) for o in outcomes),
                          "elapsed_s": budget - _remaining(deadline)})
            LOG.info("Benders %d: LB=%.9g EUR UB=%.9g EUR gap=%.3g", iteration, lower_bound * cost_scale, upper_bound * cost_scale, relative)
            if best_point is not None and (absolute <= abs_gap or relative <= rel_gap):
                break
        else:
            raise BendersFailure(f"Benders reached max_iterations={max_iter} before certification")
        # Reuse certified tables for this exact incumbent; never re-optimize for export.
        try:
            final_outcomes = result_cache.restore(best_point, templates=templates)
        except AnnualResultCacheError as error:
            raise BendersFailure("Annual result cache verification failed: " + str(error)) from error
        annual_results = [outcome["result"] for outcome in final_outcomes]
        final_values = [outcome["value"] for outcome in final_outcomes]
        final_upper = float(cap_costs @ best_point + np.asarray(inputs.year_weights) @ np.array(final_values))
        if final_upper < lower_bound - max(abs_gap / cost_scale, rel_gap * max(abs(final_upper), 1. / cost_scale)):
            raise BendersFailure("Final feasible objective is below the global lower certificate")
        absolute = max(0., (final_upper - lower_bound) * cost_scale)
        relative = max(0., (final_upper - lower_bound) / max(abs(final_upper), 1. / cost_scale))
        if absolute > abs_gap and relative > rel_gap:
            raise BendersFailure("Final dispatch validation does not meet global Benders gap")
        result = merge_annual_results(annual_results, inputs)
        result.objective = {"objective_eur": final_upper * cost_scale, "status": GRB.OPTIMAL,
                            "solver_unit_system": scaling, "solver_objective": final_upper,
                            "algorithm": "weather_benders", "gurobi_version": list(gp.gurobi.version()),
                            "benders": {"converged": True, "lower_bound_eur": lower_bound * cost_scale,
                                        "upper_bound_eur": final_upper * cost_scale,
                                        "absolute_gap_eur": absolute, "relative_gap": relative,
                                        "relative_gap_limit": rel_gap, "absolute_gap_limit_eur": abs_gap,
                                        "iterations": len(trace), "optimality_cuts": cuts,
                                        "feasibility_cuts": feasibility_cuts, "runtime_s": budget - _remaining(deadline),
                                        "resident_native_annual_models_max": 1,
                                        "annual_variables": [len(t.costs) for t in templates],
                                        "requested_annual_method": int(options.get("Method", -1)),
                                        "final_annual_methods": [o["method"] for o in final_outcomes],
                                        "annual_time_limit_s": float(config.get("annual_time_limit_s", 3600.)),
                                        "annual_warm_starts": sum(r["annual_warm_starts"] for r in trace),
                                        "barrier_without_crossover": _barrier_without_crossover(options),
                                        "annual_warm_start_vectors_suppressed": sum(r["annual_warm_start_vectors_suppressed"] for r in trace),
                                        "final_annual_resolves": 0, "final_results_reused": len(final_outcomes),
                                        "pdhg_iterations": sum(r["pdhg_iterations"] for r in trace),
                                        "simplex_fallbacks": sum(r["simplex_fallbacks"] for r in trace)}}
        result.benders_iterations = trace
        return result
    finally:
        master.model.dispose()
        master.vars.clear()
        master.cons.clear()
        for template in templates:
            template.warm_start = None
        templates.clear()
        gc.collect()


def merge_annual_results(results, inputs):
    """Merge extracted weather tables; mutate only caller-owned result copies.

    Shared capacity tables come from the common master point. Weather-specific
    summaries retain their probabilities and chronology. The result cache must
    therefore return copies before this function mutates the first result.
    """
    for annual, weight in zip(results, inputs.year_weights):
        if weight == 0. and not annual.bus_prices.empty:
            annual.bus_prices.loc[:, ["mean_price_eur_per_mwh", "max_price_eur_per_mwh"]] = 0.
    result = results[0]
    result.summary = pd.concat([r.summary.assign(weight=float(w)) for r, w in zip(results, inputs.year_weights)], ignore_index=True)
    result.h2_weeks = pd.concat([r.h2_weeks for r in results], ignore_index=True)
    if all(not r.bus_prices.empty for r in results):
        prices = pd.concat([r.bus_prices for r in results], ignore_index=True)
        result.bus_prices = prices.groupby("bus_id", sort=False).agg(
            mean_price_eur_per_mwh=("mean_price_eur_per_mwh", "mean"),
            max_price_eur_per_mwh=("max_price_eur_per_mwh", "max")).reset_index()
    else:
        result.bus_prices = pd.DataFrame()
    inertia = pd.concat([r.inertia for r in results], ignore_index=True)
    if not inertia.empty:
        result.inertia = inertia.groupby("area", sort=False).agg(
            required_mws=("required_mws", "first"), synthetic_inertia_mws=("synthetic_inertia_mws", "first"),
            min_synchronous_mws=("min_synchronous_mws", "min"), mean_synchronous_mws=("mean_synchronous_mws", "mean"),
            binding_share=("binding_share", "mean")).reset_index()
    return result
