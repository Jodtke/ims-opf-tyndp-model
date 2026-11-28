"""Stabilized, restartable weather-year Benders with certified inexact recourse.

The unrestricted master supplies the global lower bound. Annual solves at one
shared capacity point supply cuts and, only when every weather has a verified
primal, a candidate upper bound. A stabilized point is a search decision, never
a replacement for the unrestricted master bound.

Persisted ``pending_point``/``pending_outcomes`` allow a restart halfway through
a round. The best incumbent and its extracted tables are stored separately, so
partial progress cannot overwrite a complete exportable candidate. All costs
inside the loop use solver units; diagnostics multiply by ``objective_scale``
to report EUR. The outer pipeline owns impedance iteration and myopic carry-over.
"""
from __future__ import annotations

import gc
import logging
import math
from pathlib import Path
import time

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pandas as pd

from planning.benders_budget import adaptive_annual_cap, bounded_wall_budget
from planning.benders_result_cache import CandidateResultCache, AnnualResultCacheError
from planning.benders_stabilization import select_trial_point, StabilizationState, capacity_normalization
from planning.primal_quality import physical_tolerances
from planning.spatial_stability import record_incumbent, best_iteration

LOG = logging.getLogger(__name__)


def _gap(lower, upper, scale):
    """Return absolute EUR and relative gaps, using a one-EUR denominator floor."""
    if not math.isfinite(upper):
        return math.inf, math.inf
    difference = max(0., upper - lower)
    return difference * scale, difference / max(abs(upper), 1. / scale)


def _check_bounds(lower, upper, scale, absolute_limit):
    """Reject contradictory certificates beyond the numerical cost allowance."""
    if math.isfinite(upper):
        allowance = max(absolute_limit / scale,
                        128. * np.finfo(float).eps * max(abs(lower), abs(upper), 1.))
        if lower > upper + allowance:
            from planning.benders import BendersFailure
            raise BendersFailure("Global lower certificate exceeds the feasible incumbent")


def _static_quality(master, point, rows, tolerance):
    """Check physical investment rows separately from the added cost-cut rows."""
    lo = np.concatenate([np.asarray(master.vars[k].LB) for k in master.capacity_families])
    hi = np.concatenate([np.asarray(master.vars[k].UB) for k in master.capacity_families])
    if point.shape != lo.shape or not np.isfinite(point).all():
        raise ValueError("Invalid trial capacity vector")
    if np.max(np.maximum(lo - point, point - hi), initial=0.) > tolerance:
        raise ValueError("Trial capacity bounds violated")
    point = np.clip(point, lo, hi)
    activity = np.asarray(master.model.getA()[:rows, :len(point)] @ point).ravel()
    rhs = np.asarray(master.model.RHS)[:rows]
    senses = np.asarray(master.model.Sense)[:rows]
    residual = activity - rhs
    violation = np.where(senses == "=", abs(residual), np.where(senses == "<", residual, -residual))
    if np.max(violation, initial=0.) > tolerance:
        raise ValueError("Trial violates original static capacity constraints")
    return point


def _write_progress(directory, state):
    """Publish readable diagnostics; the checkpoint store remains authoritative."""
    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    for filename, key in (("benders_iterations.csv", "trace"), ("benders_annual.csv", "annual_diagnostics"),
                          ("spatial_stability.csv", "spatial_diagnostics")):
        if key not in state:
            continue
        path = directory / filename
        temporary = path.with_suffix(".csv.tmp")
        pd.DataFrame(state[key]).to_csv(temporary, index=False)
        temporary.replace(path)


def solve(inputs, settings, *, solver_options=None):
    """Run or resume one fixed-impedance problem without extending its budget.

    Checkpoint headers may guide scheduling, but cuts and results are reused
    only after recompiling and fingerprinting the current numerical model.
    A completed checkpoint skips recourse optimization while still undergoing
    the same cache and global-cost certificate checks as a fresh completion.
    """
    from planning import benders as bd
    from planning.benders_checkpoint import CheckpointStore, fingerprint_templates, CheckpointError, peek_checkpoint
    from planning.common import format_path
    from planning.solve import require_solver_runtime

    inputs.validate()
    if not np.isfinite(inputs.year_weights).all() or np.any(inputs.year_weights < 0.):
        raise ValueError("Invalid weather probabilities")
    config = dict(settings.get("benders", {}))
    spatial_enabled = bool(config.get("spatial_stability", {}).get("enabled", False))
    options = dict(settings["solver"] if solver_options is None else solver_options)
    require_solver_runtime(options)
    started = time.monotonic()
    limit = float(config.get("time_limit_s", 604800.))
    checkpoint = config.get("checkpoint", {})
    checkpoint_path = None
    header = None
    def resolved_path(raw):
        return format_path(raw, settings, year=inputs.target_year) if "{" in str(raw) else Path(raw)
    if checkpoint.get("enabled", False):
        if not checkpoint.get("directory"):
            raise ValueError("Checkpoint directory required")
        checkpoint_path = resolved_path(checkpoint["directory"]) / f"impedance_{int(config.get('_impedance_iteration', 1)):02d}"
        if checkpoint.get("resume", True):
            try:
                header = peek_checkpoint(checkpoint_path)
                if header is None and checkpoint.get("policy_revision"):
                    from planning.benders_revision import previous_checkpoint_path
                    header = peek_checkpoint(previous_checkpoint_path(settings, inputs.target_year))
            except CheckpointError as error:
                raise bd.BendersFailure("Checkpoint verification failed: " + str(error)) from error
    completed_restore = header is not None and header.get("complete") is True
    build_end = config.get("_global_deadline_epoch") if completed_restore else config.get("deadline_epoch")
    deadline = started + bounded_wall_budget(limit, build_end)
    relative_limit = float(config.get("relative_gap", 1e-3))
    absolute_limit = float(config.get("absolute_gap_eur", .01))
    maximum = int(config.get("max_iterations", 200))
    if not (0. <= relative_limit < 1. and math.isfinite(absolute_limit) and absolute_limit >= 0. and maximum > 0):
        raise ValueError("Invalid Benders convergence settings")
    tolerance = float(config.get("primal_tolerance", 1e-6))
    scaling = settings.get("numerics", {}).get("unit_system", "native")
    dispatch = settings.get("formulation", {}).get("res_dispatch", "classes")
    master = bd.CapacityMaster(inputs, bd._solver_options(options, master=True, remaining=bd._remaining(deadline)), scaling=scaling)
    master.capacity_families = bd.CAPACITY_FAMILIES
    templates, store, progress = [], None, None
    previous_elapsed = 0.
    resumed = False
    state = None
    try:
        master.build()
        static_rows = master.model.NumConstrs
        if config.get("require_unchanged_eu_totals", False):
            bd._assert_eu_totals(master, inputs.eu_totals)
        if config.get("log_dir"):
            progress = resolved_path(config["log_dir"]) / f"impedance_{int(config.get('_impedance_iteration', 1)):02d}"
            progress.mkdir(parents=True, exist_ok=True)
            master.model.setParam("LogFile", str(progress / "benders_master.log"))
        for index in range(len(inputs.weather_years)):
            bd._remaining(deadline)
            LOG.info("compile Benders annual template weather=%s", inputs.weather_years[index])
            templates.append(bd.AnnualTemplate.compile(bd.annual_inputs(inputs, index), scaling=scaling, res_dispatch=dispatch))
        if not templates:
            raise ValueError("Benders needs at least one weather year")
        count = len(templates)
        scale = master.scaling.objective_scale
        eta = master.model.addMVar(count, lb=np.array([t.objective_floor() for t in templates]), name="annual_operating_cost")
        master.model.setObjective(master.cap_objective + inputs.year_weights @ eta, GRB.MINIMIZE)
        master.model.update()
        costs = np.concatenate([np.asarray(master.vars[k].Obj) for k in bd.CAPACITY_FAMILIES])
        adaptive = bool(config.get("adaptive_annual", {}).get("enabled", False))
        cache = CandidateResultCache(templates, primal_tolerance=tolerance, relative_gap=relative_limit,
                                     absolute_gap_eur=absolute_limit, allow_inexact=adaptive,
                                     physical_primal_tolerance=physical_tolerances(config))
        state = {"next_iteration": 1, "lower": -math.inf, "upper": math.inf, "best_point": None,
                 "best_outcomes": None, "cuts": [], "trace": [], "annual_diagnostics": [],
                 "pending_point": None, "pending_outcomes": [], "annual_runtimes": [None] * count,
                 "annual_retries": [0] * count, "stabilization": StabilizationState(
                     fraction=float(config.get("stabilization", {}).get("level_fraction", .5))).as_dict(),
                 "elapsed_s": 0., "deadline_epoch": config.get("deadline_epoch", time.time() + limit),
                 "last_observed_epoch": time.time(), "complete": False}
        if checkpoint.get("enabled", False):
            store = CheckpointStore(checkpoint_path, fingerprint_templates(templates, settings))
            if progress is None:
                progress = checkpoint_path / "diagnostics"
            if checkpoint.get("resume", True):
                from planning.benders_revision import load_revised_checkpoint
                restored = load_revised_checkpoint(store, templates, settings)
                if restored is not None:
                    state = restored
                    resumed = True
                    previous_elapsed = float(state["elapsed_s"])
                    if not math.isfinite(previous_elapsed) or previous_elapsed < 0.:
                        raise bd.BendersFailure("Invalid checkpoint elapsed time")
                    deadline = min(deadline, started + limit - previous_elapsed)
                    if time.time() < float(state.get("last_observed_epoch", 0.)):
                        raise bd.BendersFailure("Wall clock moved backwards since checkpoint")
                    if state.get("deadline_epoch") is not None and not state.get("complete"):
                        deadline = min(deadline, time.monotonic() + float(state["deadline_epoch"]) - time.time())
                    bd._remaining(deadline)
                    LOG.info("Resuming Benders iteration %s after %.1f used seconds", state["next_iteration"], previous_elapsed)

        def elapsed():
            return previous_elapsed + time.monotonic() - started

        def save():
            state["elapsed_s"] = elapsed()
            state["last_observed_epoch"] = max(float(state.get("last_observed_epoch", 0.)), time.time())
            if store is not None:
                store.save(state)
            _write_progress(progress, state)

        def add_cut(entry):
            """Attach both freshly certified and restored cuts by the same rules."""
            cut = entry["cut"]
            if not np.isfinite(cut.gradient).all() or not math.isfinite(cut.intercept) or cut.gradient.shape != costs.shape:
                raise bd.BendersFailure("Invalid saved annual cut")
            expression = master.capacity_expression(cut.gradient) + cut.intercept
            if entry["kind"] == "optimality":
                master.model.addConstr(eta[int(entry["year_index"])] >= expression)
            elif entry["kind"] == "feasibility":
                master.model.addConstr(expression <= 0.)
            else:
                raise bd.BendersFailure("Unknown annual cut kind")

        # Rebuild the small master from saved cuts. Native solver objects are
        # never serialized, and an archived optimum alone is not a certificate.
        for entry in state["cuts"]:
            add_cut(entry)
        if state["best_point"] is not None:
            state["best_point"] = _static_quality(master, np.asarray(state["best_point"]), static_rows, tolerance)
            cache.commit(state["best_point"], state["best_outcomes"], templates=templates)
            restored_upper = float(costs @ state["best_point"] + sum(w * o["value"] for w, o in zip(inputs.year_weights, state["best_outcomes"])))
            if not math.isclose(restored_upper, state["upper"], rel_tol=1e-12, abs_tol=1e-6 / scale):
                raise bd.BendersFailure("Checkpoint incumbent objective mismatch")
            if spatial_enabled and "spatial_stability" not in state:
                record_incumbent(state, templates[0], state["best_point"],
                                 best_iteration(state, state["upper"] * scale), state["upper"] * scale, progress)
                state["_revision_needs_save"] = True
        if state.pop("_revision_needs_save", False):
            save()

        stabilization = StabilizationState.from_dict(state["stabilization"])
        iteration = int(state["next_iteration"])
        while not state["complete"] and iteration <= maximum:
            bd._remaining(deadline)
            trial_diagnostics = {}
            if state["pending_point"] is None:
                master.model.setParam("TimeLimit", bd._remaining(deadline))
                master.model.optimize()
                if master.model.Status != GRB.OPTIMAL:
                    raise bd.BendersFailure("Capacity master not OPTIMAL")
                bound = float(master.model.ObjBound)
                if not math.isfinite(bound):
                    raise bd.BendersFailure("Nonfinite master lower bound")
                state["lower"] = max(state["lower"], float(np.nextafter(bound, -np.inf)))
                _check_bounds(state["lower"], state["upper"], scale, absolute_limit)
                absolute, relative = _gap(state["lower"], state["upper"], scale)
                if state["best_point"] is not None and (absolute <= absolute_limit or relative <= relative_limit):
                    state["trace"].append({"benders_iteration": iteration, "event": "master_gap_closed",
                                           "lower_bound_eur": state["lower"] * scale,
                                           "upper_bound_eur": state["upper"] * scale,
                                           "absolute_gap_eur": absolute, "relative_gap": relative,
                                           "solver_calls": 0, "elapsed_s": elapsed()})
                    state["complete"] = True
                    save()
                    break
                stabilization_config = dict(config.get("stabilization", {}), level_fraction=stabilization.fraction,
                                            primal_tolerance=tolerance, force_unrestricted=stabilization.stall_count >= 3)
                point, trial_diagnostics = select_trial_point(master, eta, costs, state["lower"], state["upper"],
                                                              state["best_point"], stabilization_config, iteration,
                                                              bd._remaining(deadline))
                point = _static_quality(master, np.asarray(point), static_rows, tolerance)
                previous_point = state.get("last_point")
                movement = 0.
                if previous_point is not None:
                    normal, weights = capacity_normalization(master, np.asarray(previous_point))
                    movement = float(np.sum(weights * np.abs(point - previous_point) / normal))
                trial_diagnostics["capacity_movement_norm_l1"] = movement
                state["pending_point"] = point
                state["pending_started_elapsed_s"] = elapsed()
                state["pending_outcomes"] = [None] * count
                state["pending_refinements"] = []
                state["pending_trial_diagnostics"] = trial_diagnostics
                save()
            point = np.asarray(state["pending_point"])
            point = _static_quality(master, point, static_rows, tolerance)
            outcomes = state["pending_outcomes"]
            trial_diagnostics = state.get("pending_trial_diagnostics", {})
            defer_primals = bool(config.get("adaptive_annual", {}).get("defer_primal_retries", False))

            def evaluate_year(index, *, require_primal, refinement=False):
                template = templates[index]
                attempts = 0
                while True:
                    bd._remaining(deadline)
                    annual_config = dict(config, _weather_count=count, _remaining_weather=count - index)
                    annual_config["_annual_require_primal"] = require_primal
                    annual_config["annual_time_limit_s"] = adaptive_annual_cap(config, state["annual_runtimes"][index], state["annual_retries"][index])
                    if math.isfinite(state["upper"]):
                        target = max(.1 * max(absolute_limit, relative_limit * abs(state["upper"]) * scale),
                                     float(config.get("adaptive_annual", {}).get("gap_fraction", .05)) * max(0., state["upper"] - state["lower"]) * scale)
                        annual_config["_annual_cost_gap_target_eur"] = target / (count * max(float(inputs.year_weights[index]), 1e-12))
                    if state.get("best_outcomes") is not None:
                        annual_config["_annual_reference_cost_eur"] = max(1., abs(float(state["best_outcomes"][index]["value"]) * scale))
                    if attempts:
                        annual_config["_annual_force_strict"] = True
                        annual_config["adaptive_annual"] = dict(config.get("adaptive_annual", {}), max_barrier_tolerance=float(options.get("BarConvTol", 1e-6)))
                    annual_options = dict(options)
                    if progress is not None:
                        annual_options["LogFile"] = str(progress / f"benders_{iteration:04d}_weather_{template.x.weather_years[0]}_attempt_{state['annual_retries'][index]:02d}.log")
                    annual_started = time.monotonic()
                    outcome = bd._solve_annual(template, point, annual_options, deadline, annual_config, extract=True, settings=settings)
                    wall = time.monotonic() - annual_started
                    outcome["annual_wall_s"] = wall
                    for key, source in (("build_wall_s", "build_s"), ("solver_wall_s", "solver_s"),
                                        ("certificate_wall_s", "certificate_s"), ("extraction_wall_s", "extraction_s"),
                                        ("native_gap", "native_dual_gap_eur")):
                        if source in outcome:
                            outcome[key] = outcome[source]
                    kind = outcome.get("cut_kind", "optimality" if outcome["feasible"] else "feasibility")
                    diagnostic = {"benders_iteration": iteration, "weather_year": int(template.x.weather_years[0]),
                                  "weight": float(inputs.year_weights[index]), "attempt": state["annual_retries"][index],
                                  "wall_s": wall, "annual_budget_s": annual_config["annual_time_limit_s"],
                                  "cost_gap_target_eur": annual_config.get("_annual_cost_gap_target_eur"),
                                  "status": outcome.get("status"), "method": outcome.get("method"),
                                  "threads": int(options.get("Threads", 0)), "validated_primal": outcome.get("validated_primal", outcome["feasible"]),
                                  "cut_kind": kind, "primal_cost_eur": None if outcome.get("value") is None else outcome["value"] * scale,
                                  "certificate_gap_eur": outcome.get("certificate_gap_eur"),
                                  "certificate_target_met": outcome.get("annual_cost_target_met"),
                                  "primal_native_status": outcome.get("primal_status", outcome.get("status")),
                                  "barrier_attempts": len(outcome.get("attempts", [])),
                                  "numeric_focus": outcome.get("numeric_focus", options.get("NumericFocus", 0)),
                                  "scale_flag": outcome.get("scale_flag", options.get("ScaleFlag", -1)),
                                  "barrier_tolerance": (outcome["attempts"][-1].get("barrier_tolerance")
                                                        if outcome.get("attempts") else None),
                                  "reason": outcome.get("reason"),
                                  "primal_deferred": bool(outcome.get("primal_deferred", False)),
                                  "primal_refinement": refinement,
                                  "refinement_reason": outcome.get("refinement_reason"),
                                  "elapsed_s": elapsed()}
                    if outcome.get("attempts"):
                        import json
                        diagnostic["barrier_attempt_diagnostics"] = json.dumps(outcome["attempts"], allow_nan=False, sort_keys=True)
                    if outcome.get("cut") is not None:
                        entry = {"year_index": index, "kind": kind, "cut": outcome["cut"]}
                        add_cut(entry)
                        state["cuts"].append(entry)
                        diagnostic["cut_at_point_eur"] = outcome["cut"].at(point) * scale
                        diagnostic["weighted_certificate_gap_eur"] = (float(inputs.year_weights[index]) * outcome["certificate_gap_eur"]
                                                                       if outcome.get("certificate_gap_eur") is not None else None)
                    for key in ("native_gap", "build_wall_s", "solver_wall_s", "certificate_wall_s", "extraction_wall_s"):
                        diagnostic[key] = outcome.get(key)
                    diagnostic.update(outcome.get("quality", {}))
                    state["annual_diagnostics"].append(diagnostic)
                    state["annual_runtimes"][index] = max(float(state["annual_runtimes"][index] or 0.), wall)
                    usable = outcome.get("cut") is not None
                    needs_retry = not usable or (require_primal and kind == "optimality" and not outcome.get("feasible"))
                    maximum_retries = int(config.get("annual_budget", {}).get("max_retries", 1))
                    if needs_retry and attempts < maximum_retries:
                        attempts += 1
                        state["annual_retries"][index] += 1
                        save()
                        continue
                    if not usable:
                        state["annual_retries"][index] += 1
                        save()
                        raise bd.BendersFailure("Annual solve has no usable certificate; progress checkpointed for resume")
                    return outcome

            for index in range(count):
                if outcomes[index] is None:
                    outcomes[index] = evaluate_year(index, require_primal=not defer_primals or not math.isfinite(state["upper"]))
                    save()

            missing = [index for index, outcome in enumerate(outcomes)
                       if outcome.get("cut_kind") == "optimality" and not outcome.get("feasible")]
            interval = int(config.get("adaptive_annual", {}).get("primal_refinement_interval", 5))
            if interval <= 0:
                raise ValueError("Positive primal_refinement_interval required")
            trial_lower = math.inf
            if all(outcome.get("cut_kind") == "optimality" and outcome.get("cut") is not None for outcome in outcomes):
                trial_lower = float(costs @ point + sum(w * outcome["cut"].at(point)
                                                        for w, outcome in zip(inputs.year_weights, outcomes)))
            _, current_gap = _gap(state["lower"], state["upper"], scale)
            promising = trial_lower < state["upper"] - max(absolute_limit / scale, relative_limit * abs(state["upper"]))
            near_convergence = current_gap <= max(10. * relative_limit, .01)
            refine = (math.isfinite(state["upper"]) and
                      promising and (iteration % interval == 0 or near_convergence))
            if defer_primals and missing and refine:
                reason = "first_incumbent" if not math.isfinite(state["upper"]) else (
                    "near_global_gap" if near_convergence else "periodic_promising_candidate")
                for index in missing:
                    if index in state.setdefault("pending_refinements", []):
                        continue
                    LOG.info("Targeted annual primal refinement: iteration=%s weather=%s reason=%s",
                             iteration, templates[index].x.weather_years[0], reason)
                    refined = evaluate_year(index, require_primal=True, refinement=True)
                    # A weaker repeated cut must not replace the stronger saved one.
                    if refined.get("cut") is not None and outcomes[index]["cut"].at(point) > refined["cut"].at(point):
                        refined["cut"] = outcomes[index]["cut"]
                    if refined.get("feasible") and refined["cut"].at(point) > refined["value"] + max(
                            absolute_limit / scale, 64. * np.finfo(float).eps * max(abs(refined["value"]), 1.)):
                        conflict = (refined["cut"].at(point) - refined["value"]) * scale
                        refined.update(feasible=False, validated_primal=False, value=None, result=None,
                                       primal_deferred=True, certificate_gap_eur=None,
                                       refinement_reason="saved_lower_certificate_exceeds_new_primal")
                        state["annual_diagnostics"][-1].update(
                            validated_primal=False, primal_deferred=True, primal_cost_eur=None,
                            refinement_reason="saved_lower_certificate_exceeds_new_primal",
                            saved_certificate_conflict_eur=conflict)
                        LOG.warning("Primal refinement rejected: weather=%s saved certificate exceeds cost by %.9g EUR",
                                    templates[index].x.weather_years[0], conflict)
                    outcomes[index] = refined
                    state["pending_refinements"].append(index)
                    save()
            # Only a complete, verified set of weather-year primal solutions
            # can replace the incumbent. Dual-only years still improved cuts.
            previous_upper = state["upper"]
            candidate = math.inf
            if all(outcome.get("feasible") and outcome.get("result") is not None for outcome in outcomes):
                candidate = float(costs @ point + sum(w * outcome["value"] for w, outcome in zip(inputs.year_weights, outcomes)))
                if candidate < state["upper"]:
                    cache.commit(point, outcomes, templates=templates)
                    state["upper"], state["best_point"] = candidate, point.copy()
                    state["best_outcomes"] = cache.restore(point, templates=templates)
                    if spatial_enabled:
                        record_incumbent(state, templates[0], point, iteration, candidate * scale, progress)
            absolute, relative = _gap(state["lower"], state["upper"], scale)
            _check_bounds(state["lower"], state["upper"], scale, absolute_limit)
            stabilization.observe(previous_upper, candidate)
            state["stabilization"] = stabilization.as_dict()
            annual_rows = [row for row in state["annual_diagnostics"] if row["benders_iteration"] == iteration]
            round_wall = max(elapsed() - state.get("pending_started_elapsed_s", elapsed()), 1e-9)
            previous_gap = state["trace"][-1].get("absolute_gap_eur") if state["trace"] else None
            row = {"benders_iteration": iteration, "lower_bound_eur": state["lower"] * scale,
                   "upper_bound_eur": state["upper"] * scale if math.isfinite(state["upper"]) else None,
                   "absolute_gap_eur": absolute if math.isfinite(absolute) else None,
                   "relative_gap": relative if math.isfinite(relative) else None,
                   "optimality_cuts": sum(c["kind"] == "optimality" for c in state["cuts"]),
                   "feasibility_cuts": sum(c["kind"] == "feasibility" for c in state["cuts"]),
                   "solver_calls": sum(o.get("solver_calls", 1) for o in outcomes),
                   "annual_wall_s": sum(r["wall_s"] for r in annual_rows), "round_wall_s": round_wall, "elapsed_s": elapsed(),
                   "gap_reduction_eur_per_hour": (max(0., previous_gap - absolute) * 3600. / round_wall
                                                   if previous_gap is not None and math.isfinite(absolute) else None),
                   "deferred_primal_years": sum(bool(outcome.get("primal_deferred")) for outcome in outcomes),
                   "primal_refinement_years": len(state.get("pending_refinements", [])),
                   "incumbent_improved": candidate < previous_upper,
                   **{"stabilization_" + key: value for key, value in trial_diagnostics.items()}}
            state["trace"].append(row)
            LOG.info("Benders %d: LB=%.9g EUR UB=%.9g EUR gap=%.5g", iteration, state["lower"] * scale, state["upper"] * scale, relative)
            state["pending_point"], state["pending_outcomes"] = None, []
            state["last_point"] = point.copy()
            state["next_iteration"] = iteration + 1
            state["complete"] = state["best_point"] is not None and (absolute <= absolute_limit or relative <= relative_limit)
            save()
            iteration += 1
        if not state["complete"]:
            raise bd.BendersFailure(f"Benders reached max_iterations={maximum}; checkpoint retained")
        # Export the exact certified incumbent. Re-solving annual LPs here can
        # produce a different dispatch and would require a fresh certificate.
        final = cache.restore(state["best_point"], templates=templates)
        final_upper = float(costs @ state["best_point"] + sum(w * o["value"] for w, o in zip(inputs.year_weights, final)))
        absolute, relative = _gap(state["lower"], final_upper, scale)
        _check_bounds(state["lower"], final_upper, scale, absolute_limit)
        if absolute > absolute_limit and relative > relative_limit:
            raise bd.BendersFailure("Final global cost gap is uncertified")
        result = bd.merge_annual_results([o["result"] for o in final], inputs)
        result.objective = {"objective_eur": final_upper * scale, "status": GRB.OPTIMAL,
                            "solver_unit_system": scaling, "solver_objective": final_upper,
                            "algorithm": "weather_benders", "gurobi_version": list(gp.gurobi.version()),
                            "benders": {"converged": True, "lower_bound_eur": state["lower"] * scale,
                                        "upper_bound_eur": final_upper * scale, "absolute_gap_eur": absolute,
                                        "relative_gap": relative, "relative_gap_limit": relative_limit,
                                        "absolute_gap_limit_eur": absolute_limit, "iterations": len(state["trace"]),
                                        "optimality_cuts": sum(c["kind"] == "optimality" for c in state["cuts"]),
                                        "feasibility_cuts": sum(c["kind"] == "feasibility" for c in state["cuts"]),
                                        "runtime_s": elapsed(), "resident_native_annual_models_max": 1,
                                        "annual_variables": [len(t.costs) for t in templates],
                                        "requested_annual_method": int(options.get("Method", -1)),
                                        "barrier_without_crossover": bd._barrier_without_crossover(options),
                                        "final_annual_methods": [o["method"] for o in final],
                                        "final_annual_statuses": [o["status"] for o in final],
                                        "final_annual_primal_validated": [bool(o.get("validated_primal", o["feasible"])) for o in final],
                                        "all_annual_primal_certified": True, "adaptive_annual": adaptive,
                                        "physical_primal_tolerance": physical_tolerances(config),
                                        "final_annual_primal_quality": [o["quality"] for o in final],
                                        "final_annual_res_dispatch_reconstruction": [o["result"].objective.get("res_dispatch_reconstruction") for o in final],
                                        "checkpoint_resumed": resumed, "checkpoint_directory": str(store.path) if store else None,
                                        "final_annual_resolves": 0, "final_results_reused": len(final)}}
        result.benders_iterations = state["trace"]
        result.annual_diagnostics = state["annual_diagnostics"]
        result.spatial_stability = state.get("spatial_diagnostics", [])
        if spatial_enabled:
            info = state["spatial_stability"]
            result.objective["benders"]["spatial_stability"] = {
                "baseline_iteration": info["baseline_iteration"],
                "last_incumbent_iteration": info["previous_iteration"],
                "comparison_rows": len(result.spatial_stability),
                "snapshots_directory": str(progress / "spatial_incumbents") if progress else None,
                "scope": "bus/connection and technology; annualisation and constraints unchanged"}
        return result
    except (CheckpointError, AnnualResultCacheError) as error:
        raise bd.BendersFailure("Benders checkpoint/cache verification failed: " + str(error)) from error
    finally:
        master.model.dispose()
        master.vars.clear()
        master.cons.clear()
        for template in templates:
            template.warm_start = None
        templates.clear()
        gc.collect()
