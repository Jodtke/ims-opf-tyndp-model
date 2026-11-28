"""Deadline-limited, crossover-free direct LP with independent certificates.

``BarConvTol`` controls the solver's stopping criterion. It is separate from
the cost certificate's relative gap and the MW/MWh admissibility limits.
Only a rejected certificate can trigger a tighter solve, and every attempt
shares the same horizon deadline. The production YAML selects the actual
attempt count and tolerance floor; this module does not reset that policy.
"""
from __future__ import annotations

import logging
import json
import math
import time
from copy import deepcopy

import numpy as np

from planning.primal_quality import physical_tolerances, quality_accepted, validation_diagnostics

LOG = logging.getLogger(__name__)


def policy(settings):
    """Validate the effective certificate policy against the shared defaults."""
    from planning.common import DEFAULTS

    # A fresh nested copy prevents a caller's edits from changing later runs.
    config = deepcopy(DEFAULTS["direct_lp"])
    config.update(deepcopy(settings.get("direct_lp", {})))
    if physical_tolerances(config) is None:
        raise ValueError("Direct LP requires explicit physical primal tolerances")
    for key in ("relative_gap", "absolute_gap_eur", "primal_tolerance", "min_barrier_tolerance"):
        value = config[key]
        if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0.:
            raise ValueError(f"Invalid direct_lp.{key}")
        config[key] = float(value)
    if not 0. < config["relative_gap"] < 1. or not 1e-12 <= config["min_barrier_tolerance"] <= 1e-2:
        raise ValueError("Invalid direct LP gap/barrier tolerance")
    if isinstance(config["max_attempts"], bool) or int(config["max_attempts"]) != config["max_attempts"] or not 1 <= config["max_attempts"] <= 10:
        raise ValueError("direct_lp.max_attempts must be an integer from 1 to 10")
    return config


class SolveBudget:
    """One budget for all model builds, impedance iterations and refinements."""
    def __init__(self, settings, options):
        from planning.production import ProductionTimeLimit
        self.error = ProductionTimeLimit
        production = settings.get("production", {})
        ends = [float(production[key]) for key in ("deadline_epoch", "_global_deadline_epoch")
                if production.get(key) is not None]
        limit = float(options.get("TimeLimit", 604800.))
        if ends:
            limit = min(limit, min(ends) - time.time())
        if not math.isfinite(limit) or limit <= 0.:
            raise self.error("Direct LP horizon deadline exhausted before model build")
        self.epoch = min(ends) if ends else time.time() + limit
        self.monotonic_end = time.monotonic() + limit

    def remaining(self):
        """Return seconds left under both wall-clock and monotonic deadlines."""
        value = min(self.epoch - time.time(), self.monotonic_end - time.monotonic())
        if value <= 0.:
            raise self.error("Direct LP horizon deadline exhausted")
        return value


def certificate(model, config):
    """Check the unmodified primal and a conservative bounded-Lagrangian dual.

    Reuse the validated numerical routines of annual certificates, with ALL
    investment costs/columns retained. No Benders master, cuts or second LP.
    """
    from planning.benders import AnnualTemplate
    from planning.benders_annual import validate_primal
    from planning.benders_bounds import operational_box

    native = model.model
    slices, offset = {}, 0
    for name, size in model.sizes.items():
        slices[name] = slice(offset, offset + size)
        offset += size
    if offset != native.NumVars:
        raise RuntimeError("Direct LP variable ordering changed")
    row_slices, offset = {}, 0
    for name, constraint in model.cons.items():
        size = int(constraint.size)
        row_slices[name] = slice(offset, offset + size)
        offset += size
    if offset != native.NumConstrs:
        raise RuntimeError("Direct LP row ordering changed")
    matrix = native.getA().tocsr()
    lower, upper = np.asarray(native.LB, float), np.asarray(native.UB, float)
    box_l, box_u = operational_box(model.x, model.sizes, model.scaling)
    box_l, box_u = np.maximum(box_l, lower), np.minimum(box_u, upper)
    if not np.isfinite(box_l).all() or not np.isfinite(box_u).all() or np.any(box_l > box_u):
        raise RuntimeError("Invalid direct LP certificate domain")
    template = AnnualTemplate(
        model.x, matrix, np.asarray(native.RHS, float), np.asarray(native.Sense),
        lower, upper, np.asarray(native.Obj, float), slices, row_slices,
        dict(model.column_scales), dict(model.row_scales), model.scaling,
        model.res_dispatch_mode, model.res_dispatch_groups, box_l, box_u,
        np.array([], dtype=int), np.bincount(matrix.indices, minlength=native.NumVars))
    values = np.asarray(native.X, float)
    checked, quality = validate_primal(template, np.array([]), values, config["primal_tolerance"], config=config)
    scale = model.scaling.objective_scale
    upper_cost = float(template.costs @ values + native.ObjCon) * scale
    lower_cost = float(template.optimality_cut(np.asarray(native.Pi, float)).intercept + native.ObjCon) * scale
    absolute = max(0., upper_cost - lower_cost)
    relative = absolute / max(abs(upper_cost), 1.)
    return {"status": int(native.Status), "requested_method": int(native.Params.Method),
            "crossover": int(native.Params.Crossover), "lp_warm_start": int(native.Params.LPWarmStart),
            "barrier_without_crossover": int(native.Params.Method) == 2 and int(native.Params.Crossover) == 0,
            "barrier_tolerance": float(native.Params.BarConvTol),
            "primal_validated": checked is not None, "primal_quality": quality,
            "physical_primal_tolerance": physical_tolerances(config),
            "primal_tolerance": config["primal_tolerance"],
            "primal_diagnostics": validation_diagnostics(template, quality or {}),
            "lower_bound_eur": lower_cost, "upper_bound_eur": upper_cost,
            "solver_objective_eur": float(native.ObjVal) * scale,
            "relative_gap": relative, "absolute_gap_eur": absolute,
            "relative_gap_limit": config["relative_gap"], "absolute_gap_limit_eur": config["absolute_gap_eur"],
            "certificate_method": "bounded_lagrangian_full_lp"}


def require_certificate(objective, settings):
    """Reject stale, inconsistent or insufficient certificates before export.

    Recompute the reported gap from EUR bounds and compare the recorded policy
    with the requested one. An OPTIMAL solver status alone is insufficient.
    """
    from planning.audit_cep_export import require
    config = policy(settings)
    cert = objective.get("direct_lp", {})
    require(objective.get("algorithm") == "deterministic_lp" and objective.get("status") == 2
            and cert.get("status") == 2, "Direct CEP LP is not OPTIMAL")
    require(cert.get("requested_method") == 2 and cert.get("crossover") == 0
            and cert.get("lp_warm_start") == 0 and cert.get("barrier_without_crossover") is True,
            "Direct LP requires barrier without crossover or warm-start crossover")
    require(cert.get("certificate_method") == "bounded_lagrangian_full_lp", "Missing direct LP cost certificate")
    physical = physical_tolerances(config)
    require(cert.get("primal_validated") is True and cert.get("physical_primal_tolerance") == physical
            and cert.get("primal_tolerance") == config["primal_tolerance"]
            and quality_accepted(cert.get("primal_quality", {}), config["primal_tolerance"], physical),
            "Direct LP exceeds configured physical tolerances")
    require(cert.get("relative_gap_limit") == config["relative_gap"]
            and cert.get("absolute_gap_limit_eur") == config["absolute_gap_eur"], "Direct LP certificate limits changed")
    lower, upper, reported, solver, rel, gap = [float(value) for value in (
        cert.get("lower_bound_eur", math.nan), cert.get("upper_bound_eur", math.nan),
        objective.get("objective_eur", math.nan), cert.get("solver_objective_eur", math.nan),
        cert.get("relative_gap", math.nan), cert.get("absolute_gap_eur", math.nan))]
    require(all(math.isfinite(value) for value in (lower, upper, reported, solver, rel, gap)), "Nonfinite direct LP certificate")
    allowance = max(config["absolute_gap_eur"], 64. * math.ulp(max(abs(lower), abs(upper), 1.)))
    require(lower <= upper + allowance, "Inconsistent direct LP bounds")
    absolute = max(0., upper - lower)
    relative = absolute / max(abs(upper), 1.)
    require(math.isclose(gap, absolute, rel_tol=1e-12, abs_tol=.01)
            and math.isclose(rel, relative, rel_tol=1e-12, abs_tol=1e-12), "Incorrect direct LP reported gap")
    require(relative <= config["relative_gap"] or absolute <= config["absolute_gap_eur"],
            "Direct LP bounds exceed configured gap")
    require(all(math.isclose(value, upper, rel_tol=1e-12, abs_tol=.01) for value in (reported, solver)),
            "Direct LP objective does not match verified cost")
    return cert


def optimize(model, settings, budget, iteration):
    """Refine rejected certificates within the deadline and retain one compact log.

    Compact production already writes the accepted certificate into the result
    and checkpoint. Attempt diagnostics belong in the solver log, rather than a
    second set of per-iteration JSON files. Legacy runs keep their old layout.
    """
    from planning.common import format_path
    from planning.artifacts import atomic_write_json as write_json
    config = policy(settings)
    root = format_path(config.get("log_dir"), settings, year=model.x.target_year)
    compact = settings.get("storage_layout") == "compact"
    log_path = None
    if root is not None:
        root.mkdir(parents=True, exist_ok=True)
        log_path = root / ("solver.log" if compact else f"direct_lp_iteration_{iteration:02d}_{time.time_ns()}.log")
        if not compact:
            model.model.setParam("LogFile", str(log_path))

    def record(event, **details):
        if compact and log_path is not None:
            # Gurobi's handle is closed at these points. Append across retries,
            # impedance rounds and resumed processes instead of overwriting.
            row = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "year": model.x.target_year, "iteration": iteration, "event": event, **details}
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write("\nCEP " + json.dumps(row) + "\n")
    attempts = []
    tolerance = float(model.model.Params.BarConvTol)
    for attempt in range(1, int(config["max_attempts"]) + 1):
        budget.remaining()
        if attempt > 1:
            model.model.reset()
        model.model.setParam("TimeLimit", budget.remaining())
        model.model.setParam("BarConvTol", tolerance)
        if compact and log_path is not None:
            model.model.setParam("LogFile", "")
            record("attempt_start", attempt=attempt, barrier_tolerance=tolerance)
            model.model.setParam("LogFile", str(log_path))
        try:
            status = model.optimize()
        finally:
            if compact and log_path is not None:
                model.model.setParam("LogFile", "")
        budget.remaining()
        if status != 2:
            raise RuntimeError(f"Direct CEP LP is not OPTIMAL (status {status}); export/carry-over forbidden")
        cert = certificate(model, config)
        error = None
        try:
            require_certificate({"algorithm": "deterministic_lp", "status": status,
                                 "objective_eur": model.objective_value, "direct_lp": cert}, settings)
        except RuntimeError as exc:
            error = str(exc)
        attempts.append({"attempt": attempt, **cert, "rejection": error})
        record("certificate", **attempts[-1])
        if root is not None and not compact:
            write_json(root / f"direct_lp_iteration_{iteration:02d}.json", {"attempts": attempts})
        budget.remaining()
        if error is None:
            return cert
        LOG.warning("Direct LP certificate rejected: %s; diagnostics=%s", error, cert["primal_diagnostics"])
        if tolerance <= config["min_barrier_tolerance"]:
            break
        tolerance = max(config["min_barrier_tolerance"], tolerance / 10.)
    raise RuntimeError(f"Direct LP certificate rejected after {len(attempts)} attempts: {error}")
