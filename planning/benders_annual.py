"""Certified, adaptively accurate barrier evaluations of one weather year.

Solver status is kept separate from primal feasibility and dual validity.
A conservative dual cut can survive an interrupted solve; an upper bound can
only use a vector checked against the unchanged original sparse LP.  This
module is used only by the explicitly enabled, crossover-free barrier path.
"""
from __future__ import annotations

import gc
import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace
import time

import gurobipy as gp
from gurobipy import GRB
import numpy as np

from planning.primal_quality import (physical_tolerances, physical_quality,
                                     quality_accepted, validation_diagnostics)

LOG = logging.getLogger(__name__)


def _finite_vector(owner, name, size):
    """Copy an available solver vector; interrupted solves may expose none."""
    try:
        value = np.asarray(getattr(owner, name), dtype=float)
    except (AttributeError, gp.GurobiError):
        return None
    if value.shape != (size,) or not np.isfinite(value).all():
        return None
    return value.copy()


def _attribute(owner, name):
    """Return optional finite diagnostics without treating absence as evidence."""
    try:
        value = float(getattr(owner, name))
    except (AttributeError, gp.GurobiError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def validate_primal(template, point, values, tolerance, *, config=None):
    """Check the vector actually used for extraction, including exact parameters.

    The fixed investment columns are restored to the master point before the row
    test. Thus a rounded solver investment cannot enlarge operational capacity.
    No dispatch, storage or other operational variable is clipped or repaired.
    With physical tolerances, row and bound residuals are converted back to their
    declared physical units; cost tolerances are not used as MW/MWh tolerances.
    """
    if values is None:
        return None, None
    values = np.asarray(values, dtype=float).copy()
    if values.shape != template.costs.shape or not np.isfinite(values).all():
        return None, None
    point = np.asarray(point, dtype=float)
    if point.shape != template.capacities.shape or not np.isfinite(point).all():
        return None, None
    physical = physical_tolerances(config or {})
    original = values.copy() if physical is not None else None
    fixed_error = float(np.max(np.abs(values[template.capacities] - point), initial=0.))
    values[template.capacities] = point
    lower_error = float(np.max(template.lower - values, initial=0.))
    upper_error = float(np.max(values - template.upper, initial=0.))
    residual = np.asarray(template.matrix @ values).ravel() - template.rhs
    if not np.isfinite(residual).all():
        return None, None
    violation = np.where(template.senses == "=", np.abs(residual),
                         np.where(template.senses == "<", residual, -residual))
    quality = {"BoundVio": max(0., fixed_error, lower_error, upper_error),
               "ConstrVio": max(0., float(np.max(violation, initial=0.)))}
    if physical is not None:
        quality = physical_quality(template, point, original, values, residual, tolerance, physical)
    if not quality_accepted(quality, tolerance, physical):
        return None, quality
    return values, quality


class _PrimalView:
    """Extract tables from precisely the verified vector, including BarX-only LPs."""
    def __init__(self, native, template, point, values, dual, value, status, power_tolerance_mw=None):
        self._native, self.template = native, template
        self._values, self._dual = values, dual
        self._power_tolerance_mw = power_tolerance_mw
        self.capacity_values = {}
        offset = 0
        from planning.benders import CAPACITY_FAMILIES
        for name in CAPACITY_FAMILIES:
            size = template.slices[name].stop - template.slices[name].start
            self.capacity_values[name] = point[offset:offset + size]
            offset += size
        self.model = SimpleNamespace(Status=status, ObjVal=value, Params=native.model.Params)

    def __getattr__(self, name):
        return getattr(self._native, name)

    @property
    def objective_value(self):
        return self.model.ObjVal * self.scaling.objective_scale

    def value(self, name):
        if name == "p_res" and self.res_dispatch_groups is not None:
            if self._power_tolerance_mw is not None:
                dispatch = self.value("p_res_group").reshape(self.res_dispatch_groups.n_groups, self.S)
                restored, diagnostics = self.res_dispatch_groups.reconstruct(
                    self.value("P_res"), self.x.res_cf, dispatch, tolerance_mw=self._power_tolerance_mw)
                self.res_dispatch_reconstruction = diagnostics
                return restored.ravel()
            from planning.model import CEPModel
            return CEPModel.value(self, name)
        if name in self.capacity_values:
            return self.capacity_values[name] * self.column_scales[name]
        if name not in self.template.slices:
            return np.zeros(0)
        return self._values[self.template.slices[name]] * self.column_scales[name]

    def series(self, name):
        values = self.value(name)
        return values.reshape(-1, self.S) if values.size else np.zeros((0, self.S))

    def dual(self, name):
        if self._dual is None:
            raise AttributeError("No certified annual dual prices")
        return (self._dual[self.template.row_slices[name]]
                * self.scaling.objective_scale * self.row_scales[name])


def _options(config, solver_options):
    """Validate annual accuracy policy independently of the global Benders gap.

    The optional cost target is in EUR. Barrier convergence remains a solver
    stopping criterion and cannot substitute for primal or cut validation.
    """
    raw = config.get("adaptive_annual", {})
    if not isinstance(raw, dict):
        raise ValueError("adaptive_annual must be a mapping")
    result = {"max_barrier_tolerance": 1e-4, "min_barrier_tolerance": 1e-10,
              "max_attempts": 3, "initial_relative_gap": .01,
              "validation_reserve_fraction": .1, "validation_reserve_s": 5.}
    result.update(raw)
    for key in ("max_barrier_tolerance", "min_barrier_tolerance", "initial_relative_gap",
                "validation_reserve_fraction", "validation_reserve_s"):
        value = result[key]
        if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0.:
            raise ValueError(f"Invalid adaptive_annual.{key}")
        result[key] = float(value)
    if not (1e-12 <= result["min_barrier_tolerance"] <= result["max_barrier_tolerance"] <= 1e-2):
        raise ValueError("Invalid adaptive annual barrier tolerance range")
    if not (0. <= result["validation_reserve_fraction"] < 1.):
        raise ValueError("Invalid adaptive annual validation reserve")
    attempts = result["max_attempts"]
    if isinstance(attempts, bool) or int(attempts) != attempts or not 1 <= int(attempts) <= 10:
        raise ValueError("adaptive_annual.max_attempts must be in 1..10")
    result["max_attempts"] = int(attempts)
    result["base_tolerance"] = float(solver_options.get("BarConvTol", 1e-6))
    target = config.get("_annual_cost_gap_target_eur")
    if target is not None:
        if isinstance(target, bool) or not math.isfinite(float(target)) or float(target) < 0.:
            raise ValueError("Annual cost gap target must be finite and nonnegative")
        target = float(target)
    result["target_eur"] = target
    return result


def solve_annual(template, point, options, deadline, config, *, extract=False, settings=None):
    """Return independently validated primal/dual information within one quota.

    ``feasible`` means a verified primal is available, not that the solver proved
    an annual optimum. ``cut_kind`` distinguishes a dual-only optimality cut from
    a Farkas feasibility cut. ``retryable`` is explicit so the caller can persist
    the round before attempting a larger quota, without losing valid cuts.
    """
    from planning import benders as bd
    if not bd._barrier_without_crossover(options):
        raise ValueError("Adaptive annual evaluations require barrier with Crossover=0")
    adaptive = _options(config, options)
    started = time.monotonic()
    phase = {"build_s": 0., "solver_s": 0., "certificate_s": 0., "extraction_s": 0.}
    result = {"feasible": False, "validated_primal": False, "certified_dual": False,
              "annual_complete": False, "retryable": True, "cut_kind": None,
              "cut": None, "value": None, "result": None, "quality": {},
              "status": GRB.LOADED, "method": 2, "solver_calls": 0,
              "pdhg_iterations": 0, "fallback_reason": None, "polished": False,
              "warm_start_applied": False, "barrier_no_crossover": True,
              "warm_start_vectors_suppressed": getattr(template, "warm_start", None) is not None,
              "warm_start_bytes": 0, "adaptive_annual": True,
              "threads": int(options.get("Threads", 0)), "attempts": []}
    native = None
    annual = None
    best_primal = None
    best_dual = None
    best_support = -math.inf
    scale = float(template.scaling.objective_scale)
    tolerance = float(config.get("primal_tolerance", 1e-6))
    defer_primal = bool(config.get("adaptive_annual", {}).get("defer_primal_retries", False))
    require_primal = bool(config.get("_annual_require_primal", not defer_primal))

    def record_attempt(item, decision, reason):
        item.update(decision=decision, reason=reason)
        payload = {"weather_year": int(template.x.weather_years[0]) if hasattr(template, "x") else None,
                   "attempt": len(result["attempts"]), **item}
        LOG.info("Annual barrier decision: %s", json.dumps(payload, allow_nan=False, sort_keys=True))
        if options.get("LogFile"):
            path = Path(options["LogFile"]).with_suffix(".attempts.jsonl")
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, allow_nan=False, sort_keys=True) + "\n")
                handle.flush()

    def remaining():
        return max(0., min(float(deadline), annual.deadline) - time.monotonic()) if annual else 0.

    def finish(reason=None):
        if reason:
            result["reason"] = reason
        result.update(phase)
        result["elapsed_s"] = time.monotonic() - started
        result["remaining_s"] = remaining()
        result["annual_budget_s"] = annual.seconds if annual else 0.
        result["primal_cost_eur"] = None if result["value"] is None else result["value"] * scale
        result["dual_lower_eur"] = best_support * scale if result["certified_dual"] else None
        if result["attempts"]:
            result["native_dual_gap_eur"] = result["attempts"][-1].get("native_dual_gap_eur")
            result["numeric_focus"] = result["attempts"][-1].get("numeric_focus")
            result["scale_flag"] = result["attempts"][-1].get("scale_flag")
        if not result["validated_primal"] and result.get("last_quality"):
            result["quality"] = result["last_quality"]
        return result

    try:
        try:
            annual = bd.allocate_annual_budget(deadline, config, config.get("_remaining_weather", 1))
        except bd.AnnualBudgetExceeded:
            return finish("annual_budget_exhausted_before_build")
        active = bd._solver_options(options, master=False, remaining=remaining())
        active.update(Method=2, Crossover=0, LPWarmStart=0)
        target = adaptive["target_eur"]
        if config.get("_annual_force_strict", False):
            barrier_tolerance = min(adaptive["base_tolerance"], 1e-8)
        elif target is None:
            barrier_tolerance = adaptive["max_barrier_tolerance"]
        else:
            reference = max(float(config.get("_annual_reference_cost_eur", 1e11)), 1.)
            barrier_tolerance = min(adaptive["max_barrier_tolerance"],
                                    max(adaptive["base_tolerance"], .1 * target / reference))
        active["BarConvTol"] = barrier_tolerance
        if config.get("_annual_force_strict", False):
            active["NumericFocus"] = max(2, int(active.get("NumericFocus", 0)))
            active["ScaleFlag"] = 2
        build_start = time.monotonic()
        native = bd.AnnualModel(template, point, active)
        phase["build_s"] = time.monotonic() - build_start
        reserve = min(.5 * annual.seconds,
                      max(adaptive["validation_reserve_s"],
                          adaptive["validation_reserve_fraction"] * annual.seconds))

        for attempt in range(adaptive["max_attempts"]):
            solve_seconds = remaining() - reserve
            if solve_seconds <= 0.:
                break
            if attempt:
                # A new barrier attempt is explicit; no basis construction or
                # hidden crossover is used to repair the previous vector.
                native.model.reset()
            native.model.setParam("BarConvTol", barrier_tolerance)
            native.model.setParam("TimeLimit", min(float(options.get("TimeLimit", solve_seconds)), solve_seconds))
            solve_start = time.monotonic()
            native.model.optimize()
            phase["solver_s"] += time.monotonic() - solve_start
            result["solver_calls"] += 1
            status = int(native.model.Status)
            result["status"] = status
            item = {"status": status, "barrier_tolerance": barrier_tolerance,
                    "solver_limit_s": solve_seconds, "remaining_s": remaining(),
                    "numeric_focus": int(getattr(native.model.Params, "NumericFocus", active.get("NumericFocus", 0))),
                    "scale_flag": int(getattr(native.model.Params, "ScaleFlag", active.get("ScaleFlag", 1)))}
            result["attempts"].append(item)
            if remaining() <= 0.:
                break
            if status == GRB.INF_OR_UNBD:
                native.model.setParam("DualReductions", 0)
                barrier_tolerance = min(barrier_tolerance, adaptive["base_tolerance"])
                continue
            if status == GRB.INFEASIBLE:
                # Retain the existing separately verified infeasibility-only
                # Simplex path. It is never a primal/cost polishing fallback.
                native.model.setParam("Method", 1)
                native.model.setParam("InfUnbdInfo", 1)
                native.model.setParam("TimeLimit", max(1e-6, remaining() - min(reserve, .5 * remaining())))
                diagnose_start = time.monotonic()
                native.model.optimize()
                phase["solver_s"] += time.monotonic() - diagnose_start
                result["solver_calls"] += 1
                result["status"] = int(native.model.Status)
                result["method"] = 1
                if native.model.Status != GRB.INFEASIBLE or remaining() <= 0.:
                    return finish("infeasibility_certificate_unavailable")
                cert_start = time.monotonic()
                cut = template.feasibility_cut(native.rows.FarkasDual)
                phase["certificate_s"] += time.monotonic() - cert_start
                if not math.isfinite(cut.at(point)) or cut.at(point) <= float(config.get("certificate_tolerance", 1e-9)):
                    raise bd.BendersFailure("Annual Farkas cut does not exclude the infeasible incumbent")
                result.update(cut=cut, cut_kind="feasibility", certified_dual=True,
                              annual_complete=True, retryable=False)
                return finish()
            if status not in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.INTERRUPTED, GRB.SUBOPTIMAL,
                              GRB.ITERATION_LIMIT, GRB.NUMERIC, GRB.MEM_LIMIT):
                return finish("unsupported_annual_solver_status")

            cert_start = time.monotonic()
            values = _finite_vector(native.flat, "X", len(template.costs))
            primal_source = "X"
            if values is None:
                values = _finite_vector(native.flat, "BarX", len(template.costs))
                primal_source = "BarX"
            values, quality = validate_primal(template, point, values, tolerance, config=config)
            result["last_quality"] = quality or {}
            item["quality"] = quality or {}
            if physical_tolerances(config) is not None and quality is not None:
                item["physical_validation"] = validation_diagnostics(template, quality)
            item["primal_source"] = primal_source if values is not None else None
            item["native_bound_violation"] = _attribute(native.model, "BoundVio")
            item["native_constraint_violation"] = _attribute(native.model, "ConstrVio")
            value = bd._dot_interval(template.costs, values)[1] if values is not None else None
            dual = None
            for attribute in (("Pi", "BarPi") if status == GRB.OPTIMAL else ("BarPi", "Pi")):
                dual = _finite_vector(native.rows, attribute, len(template.rhs))
                if dual is not None:
                    item["dual_source"] = attribute
                    break
            cut = template.optimality_cut(dual) if dual is not None else None
            support = float(cut.at(point)) if cut is not None else -math.inf
            if cut is not None and (not math.isfinite(support) or not np.isfinite(cut.gradient).all()):
                cut = None
            allowance = max(float(config.get("absolute_gap_eur", .01)) / scale,
                            64. * np.finfo(float).eps * max(abs(value or 0.), abs(support) if math.isfinite(support) else 0., 1.))
            if cut is not None and value is not None and support > value + allowance:
                item["primal_certificate_conflict_eur"] = (support - value) * scale
                if not any(float(quality.get(key, 0.)) > 0. for key in ("BoundVio", "ConstrVio")):
                    raise bd.BendersFailure("Dual lower certificate exceeds the independently verified annual objective")
                # Physical residuals within the reviewed tolerance may still
                # lower the apparent cost slightly. Retighten instead of using
                # that vector as a cost upper bound below a valid dual support.
                values, value = None, None
            if values is not None and (result["value"] is None or value < result["value"]):
                result.update(feasible=True, validated_primal=True, value=value, quality=quality,
                              primal_status=status)
                best_primal = values
            if cut is not None and support > best_support:
                best_support, best_dual = support, dual
                result.update(cut=cut, cut_kind="optimality", certified_dual=True)
            if result["validated_primal"] and best_support > result["value"] + allowance:
                if not any(float(result["quality"].get(key, 0.)) > 0. for key in ("BoundVio", "ConstrVio")):
                    raise bd.BendersFailure("Dual lower certificate exceeds the best verified annual objective")
                result.update(feasible=False, validated_primal=False, value=None, quality={})
                best_primal = None
            native_value = _attribute(native.model, "ObjVal")
            native_bound = _attribute(native.model, "ObjBound")
            item.update(primal_cost_eur=None if value is None else value * scale,
                        cut_value_eur=None if cut is None else support * scale,
                        native_primal_eur=None if native_value is None else native_value * scale,
                        native_dual_gap_eur=None if native_value is None or native_bound is None
                        else max(0., native_value - native_bound) * scale)
            phase["certificate_s"] += time.monotonic() - cert_start
            if result["validated_primal"] and result["certified_dual"]:
                gap = max(0., result["value"] - best_support) * scale
                target = adaptive["target_eur"]
                if target is None:
                    target = max(float(config.get("absolute_gap_eur", .01)),
                                 adaptive["initial_relative_gap"] * max(abs(result["value"] * scale), 1.))
                result.update(certificate_gap_eur=gap, annual_cost_gap_target_eur=target,
                              annual_cost_target_met=gap <= target)
                if gap <= target:
                    result.update(annual_complete=True, retryable=False)
                    record_attempt(item, "accept", "validated_primal_and_dual")
                    break
            if item.get("primal_certificate_conflict_eur") is not None:
                rejection = "primal_cost_below_valid_lower_certificate"
            elif not result["validated_primal"]:
                rejection = "primal_tolerance_exceeded" if quality else "primal_vector_unavailable"
            elif not result["certified_dual"]:
                rejection = "dual_certificate_unavailable"
            else:
                rejection = "annual_cost_accuracy_target_not_met"
            if defer_primal and result["certified_dual"] and (result["validated_primal"] or not require_primal):
                result["primal_deferred"] = not result["validated_primal"]
                result["refinement_reason"] = rejection
                record_attempt(item, "continue_benders", rejection)
                break
            if status != GRB.OPTIMAL or remaining() <= reserve:
                record_attempt(item, "return_available_certificates", rejection)
                break
            if values is None and quality is not None and any(float(quality.get(key, 0.)) > 0. for key in ("BoundVio", "ConstrVio")):
                # Tighter optimality tolerance alone can repeat a poor bound
                # solution on ill-conditioned storage models. Use the same
                # numerical care as production before the next cold barrier
                # attempt, preserving stronger user NumericFocus settings.
                native.model.setParam("NumericFocus", max(2, int(getattr(
                    native.model.Params, "NumericFocus", active.get("NumericFocus", 0)))))
                native.model.setParam("ScaleFlag", 2)
            next_tolerance = max(adaptive["min_barrier_tolerance"], barrier_tolerance * .1)
            if next_tolerance >= barrier_tolerance or attempt + 1 >= adaptive["max_attempts"]:
                record_attempt(item, "return_available_certificates", rejection)
                break
            record_attempt(item, "retry_barrier", rejection)
            barrier_tolerance = next_tolerance

        if result["certified_dual"]:
            # A valid weak lower support is still useful after a time limit.
            result["annual_complete"] = True
        if best_primal is not None and extract and remaining() > 0.:
            from planning.solve import extract_results
            extraction_start = time.monotonic()
            view = _PrimalView(native, template, point, best_primal, best_dual,
                               result["value"], result["primal_status"],
                               power_tolerance_mw=(physical_tolerances(config) or {}).get("power_mw"))
            tables = extract_results(view, template.x, settings or {})
            reconstruction = getattr(view, "res_dispatch_reconstruction", None)
            if reconstruction is not None:
                tables.objective["res_dispatch_reconstruction"] = reconstruction
            tables.objective.update(validated_primal=True, certified_dual=result["certified_dual"],
                                    native_solver_status=result["primal_status"])
            result["result"] = tables
            phase["extraction_s"] = time.monotonic() - extraction_start
        if best_primal is not None and extract and result["result"] is None:
            # A vector whose tables could not be retained is not an incumbent
            # the master can later export or restore from its small cache.
            result.update(feasible=False, validated_primal=False, value=None,
                          retryable=True)
        if result["certified_dual"] and result["validated_primal"]:
            result["certificate_gap_eur"] = max(0., result["value"] - best_support) * scale
            # Missing the requested cost accuracy is diagnostic. Both certified
            # bounds remain useful; the global master gap is the final guard.
            result["retryable"] = False
        return finish(None if result["annual_complete"] else "no_usable_annual_certificate")
    finally:
        if native is not None:
            native.dispose()
            gc.collect()
