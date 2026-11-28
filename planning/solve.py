"""Solve one horizon: impedance iteration, discretisation and result tables.

Line susceptances scale with the built capacity (parallel circuits): after
each solve ``b = b0 * S / S0`` and ``r = r0 * S0 / S``, then the LP is solved
again, as in PyPSA's ``optimize_transmission_expansion_iteratively``. The
deterministic policy stops on a network-wide capacity RMS or its round limit,
then certifies a separate LP with AC/HVDC investment fixed and updated b/r.
The LP result stays continuous; ``discretise_lines`` rounds it to standard
circuits for the export (PyPSA-Eur post-discretisation rule).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from planning.horizon import HorizonInputs
from planning.model import CEPModel

LOG = logging.getLogger(__name__)


def network_capacity_rms(previous, current) -> float:
    """PyPSA's dimensionless RMS MW change divided by mean current line MW.

    All AC line rows participate, including fixed corridors. This is neither
    the mean of per-line percentages nor a cost/optimality gap. Keep the worst
    individual susceptance change separately so a local oscillation is visible.
    """
    previous, current = np.asarray(previous, dtype=float), np.asarray(current, dtype=float)
    if previous.shape != current.shape or not np.isfinite(previous).all() or not np.isfinite(current).all():
        raise ValueError("Invalid network capacity vectors")
    if not current.size:
        return 0.0
    return float(np.sqrt(np.mean((current - previous) ** 2)) / max(float(current.mean()), 1e-6))


def project_fixed_network_volume(inputs, line_mw, link_mw, *, tolerance_mw_km):
    """Remove admitted volume roundoff before turning capacities into equalities.

    A barrier point may exceed the MW-km limit within the physical admission
    tolerance. Fixing that point makes the volume row constant and can make
    presolve infeasible. Reduce only chosen additions, proportionally across
    AC/DC assets with positive lengths. Nominal capacity and the budget RHS
    remain unchanged. Larger violations are errors, never silently repaired.
    """
    selected = np.concatenate((np.asarray(line_mw, float), np.asarray(link_mw, float)))
    lower = np.concatenate((inputs.lines.s_nom_mw, inputs.links.p_nom_mw)).astype(float)
    upper = np.concatenate((inputs.lines.s_nom_max_mw, inputs.links.p_nom_max_mw)).astype(float)
    lengths = np.concatenate((inputs.lines.length_km, inputs.links.length_km)).astype(float)
    if (selected.shape != lower.shape or not np.isfinite(selected).all()
            or not np.isfinite(lengths).all() or np.any(lengths < 0.)
            or np.any(selected < lower) or np.any(selected > upper)
            or not np.isfinite(tolerance_mw_km) or tolerance_mw_km < 0.):
        raise ValueError("Invalid fixed-network volume projection inputs")
    count = len(inputs.lines)
    if inputs.volume_factor is None:
        return selected[:count], selected[count:], None
    reference = float(lengths @ lower)
    limit = float(inputs.volume_factor) * reference
    volume = float(lengths @ selected)
    excess = volume - limit
    if not np.isfinite(limit):
        raise ValueError("Nonfinite fixed-network volume limit")
    if excess <= 0.:
        return selected[:count], selected[count:], None
    # Leave enough floating-point headroom for the solver's summation order.
    margin = 64. * np.spacing(max(abs(volume), abs(limit), 1.))
    if excess > tolerance_mw_km + margin:
        raise ValueError(f"Fixed-network volume exceeds admitted tolerance: {excess:.9g} MW km")
    additions = selected - lower
    addition_volume = float(lengths @ additions)
    if limit < reference or addition_volume <= 0.:
        raise ValueError("Fixed-network volume cannot be repaired without removing nominal capacity")
    factor = max(0., (limit - reference - margin) / addition_volume)
    corrected = lower + additions * np.where(lengths > 0., factor, 1.)
    after = float(lengths @ corrected)
    if after > limit:
        raise ValueError("Fixed-network volume projection did not satisfy the original budget")
    proof = {"volume_before_mw_km": volume, "volume_limit_mw_km": limit,
             "volume_after_mw_km": after, "excess_before_mw_km": excess,
             "tolerance_mw_km": float(tolerance_mw_km),
             "max_capacity_reduction_mw": float(np.max(selected - corrected, initial=0.))}
    return corrected[:count], corrected[count:], proof


def require_solver_runtime(options: dict) -> None:
    """Reject requested PDHG on runtimes predating its Gurobi 13 introduction.

    This compatibility check does not select a method or override parameters.
    Production applies its separate barrier-without-crossover policy.
    """
    import gurobipy as gp

    version = gp.gurobi.version()
    method = int(options.get("Method", -1))
    if method == 6 and version[0] < 13:
        raise RuntimeError(
            f"PDHG (Method=6) requires Gurobi >=13; installed {version}. "
            "Install the documented Gurobi version in the existing frequency-response Conda environment."
        )


@dataclass
class HorizonResult:
    """Physical-unit result tables plus numerical and algorithmic evidence.

    The continuous LP capacities and the exported circuit counts are distinct;
    both are kept so downstream consumers can audit post-discretisation.
    """
    res: pd.DataFrame
    gas: pd.DataFrame
    bess: pd.DataFrame
    lines: pd.DataFrame
    links: pd.DataFrame
    synthetic_inertia: pd.DataFrame
    electrolysers: pd.DataFrame
    bands: pd.DataFrame
    summary: pd.DataFrame
    bus_prices: pd.DataFrame
    inertia: pd.DataFrame
    objective: dict = field(default_factory=dict)
    iterations: list = field(default_factory=list)
    h2_weeks: pd.DataFrame = field(default_factory=pd.DataFrame)
    benders_iterations: list = field(default_factory=list)
    annual_diagnostics: list = field(default_factory=list)
    spatial_stability: list = field(default_factory=list)
    network_changes: pd.DataFrame = field(default_factory=pd.DataFrame)


def solve_horizon(inputs: HorizonInputs, settings: dict, *, solver_options: dict | None = None) -> HorizonResult:
    """Solve a target year, update AC impedances and finalize the chosen network.

    Direct LP and stochastic Benders share this outer network iteration and
    result contract. A fixed network needs only one solve. The direct path
    shares one budget across all rounds, the final LP and certificate refinements, and
    disposes the large native model even if certification raises an error.
    """
    if settings.get("thermal_outages", {}).get("enabled", False) and inputs.thermal_availability is None:
        raise ValueError("Enabled thermal outages require preprocessed chronological availability")
    if settings.get("network", {}).get("maintenance", {}).get("enabled", False) and any(
            getattr(inputs, name) is None for name in
            ("line_availability", "line_susceptance_factor", "line_resistance_factor", "link_availability")):
        raise ValueError("Enabled TMS requires all preprocessed chronological network factors")
    if settings.get("deterministic", {}).get("enabled", False):
        if settings.get("benders", {}).get("enabled", False):
            raise ValueError("Deterministic CEP requires the direct LP, with Benders disabled")
        if len(inputs.weather_years) != 1 or not np.allclose(inputs.year_weights, [1.], rtol=0., atol=1e-12):
            raise ValueError("Deterministic CEP requires exactly one weather year with weight one")
    iterations = settings["network"]["impedance_iterations"]
    # Missing keys retain the meaning of archived configurations/certificates.
    metric = iterations.get("metric", "max_relative_susceptance")
    final_fixed = bool(iterations.get("final_fixed_network", False))
    if metric not in {"max_relative_susceptance", "relative_capacity_rms"}:
        raise ValueError(f"Unknown network convergence metric: {metric}")
    if final_fixed and settings.get("benders", {}).get("enabled", False):
        raise ValueError("Final fixed-network optimization currently requires the direct LP")
    if (int(iterations["min"]) < 1 or int(iterations["max"]) < int(iterations["min"])
            or not np.isfinite(iterations["tolerance"]) or iterations["tolerance"] < 0.):
        raise ValueError("Invalid network impedance iteration limits")
    extendable = bool((inputs.lines["s_nom_max_mw"] > inputs.lines["s_nom_mw"] + 1e-6).any())
    base = inputs.lines[["b_mw_per_rad", "r_ohm", "s_nom_mw"]].copy()
    history = []
    benders_history = []
    annual_history = []
    spatial_history = []
    model = None
    result = None
    options = solver_options if solver_options is not None else settings["solver"]
    require_solver_runtime(options)
    budget, direct_certificate = None, None
    if not settings.get("benders", {}).get("enabled", False):
        from planning.direct_lp import SolveBudget
        budget = SolveBudget(settings, options)
    max_iter = int(iterations["max"]) if extendable else 1
    store, saved = None, None
    line_history = pd.DataFrame()
    final_pending = False
    selected_lines, selected_links = None, None
    if extendable and settings.get("deterministic", {}).get("enabled", False):
        from planning.production_horizons import network_iteration_store, import_network_iteration_seed
        store = network_iteration_store(inputs, settings)
        saved = store.load() if store is not None else None
        if saved is None:
            saved = import_network_iteration_seed(inputs, settings)
        if saved is not None:
            if saved.get("kind") != "network_iterations":
                raise ValueError("Wrong network checkpoint kind")
            history, line_history = saved["history"], saved["line_history"]
            direct_certificate = saved.get("lp_certificate")
            if saved.get("result") is not None:
                from planning.production_checks import require_production_certificate
                require_production_certificate(saved["result"].objective, settings)
                budget.remaining()
                LOG.info("Restored completed network solve after %s expansion rounds", history[-1]["iteration"])
                return saved["result"]
            final_pending = saved.get("phase") == "final_pending"
            if final_pending and len(history) < max_iter:
                key = "relative_capacity_rms" if metric == "relative_capacity_rms" else "max_susceptance_change"
                # A reviewed increase of max may continue a limit-stopped run;
                # an already converged run still resumes its pending final LP.
                final_pending = history[-1][key] <= float(iterations["tolerance"])
            if len(history) >= max_iter and not final_pending:
                raise RuntimeError("Network iteration ceiling reached; review and increase max to continue")
            rows = saved["next_lines"]
            if not np.array_equal(rows.line_id.astype(str), inputs.lines.line_id.astype(str)):
                raise ValueError("Network checkpoint line order differs")
            inputs.lines.loc[:, ["b_mw_per_rad", "r_ohm"]] = rows[["b_mw_per_rad", "r_ohm"]].to_numpy()
            selected_lines, selected_links = saved.get("selected_lines"), saved.get("selected_links")
            if final_pending and (not final_fixed or selected_lines is None or selected_links is None):
                raise ValueError("Incomplete fixed-network checkpoint")
            LOG.info("Continuing network iteration %d after %d completed rounds", len(history) + 1, len(history))
    try:
        for iteration in range(len(history) + 1, (len(history) if final_pending else max_iter) + 1):
            if settings.get("benders", {}).get("enabled", False):
                from planning.benders import solve_benders
                iteration_settings = dict(settings, benders=dict(settings["benders"], _impedance_iteration=iteration))
                result = solve_benders(inputs, iteration_settings, solver_options=options)
                benders_history.extend(dict(row, impedance_iteration=iteration) for row in result.benders_iterations)
                annual_history.extend(dict(row, impedance_iteration=iteration) for row in result.annual_diagnostics)
                spatial_history.extend(dict(row, impedance_iteration=iteration) for row in getattr(result, "spatial_stability", []))
                built = result.lines["s_opt_mw"].to_numpy(float)
                objective = float(result.objective["objective_eur"])
            else:
                budget.remaining()
                if model is not None:
                    model.model.dispose()
                    model.vars.clear()
                    model.cons.clear()
                model = CEPModel(
                    inputs, options,
                    scaling=settings.get("numerics", {}).get("unit_system", "native"),
                    res_dispatch=settings.get("formulation", {}).get("res_dispatch", "classes"),
                ).build()
                if settings.get("deterministic", {}).get("enabled", False):
                    from planning.direct_lp import optimize, policy
                    model.primal_power_tolerance_mw = policy(settings)["physical_primal_tolerance"]["power_mw"]
                    direct_certificate = optimize(model, settings, budget, iteration)
                    status = direct_certificate["status"]
                else:
                    model.model.setParam("TimeLimit", budget.remaining())
                    status = model.optimize()
                    budget.remaining()
                if status != 2:
                    raise RuntimeError(f"CEP LP is not OPTIMAL (status {status}); export/carry-over forbidden")
                built = model.value("S_line")
                objective = float(model.objective_value)
            # Project numerical bound deviations before making exact investment
            # bounds in the final LP. Nominal input MW and volume RHS stay intact.
            selected_lines = np.clip(built, inputs.lines.s_nom_mw.to_numpy(float), inputs.lines.s_nom_max_mw.to_numpy(float))
            link_built = (result.links.p_opt_mw.to_numpy(float) if settings.get("benders", {}).get("enabled", False)
                          else model.value("P_link"))
            selected_links = np.clip(link_built, inputs.links.p_nom_mw.to_numpy(float),
                                     inputs.links.p_nom_max_mw.to_numpy(float))
            change = 0.0
            capacity_rms = 0.0
            worst_line = None
            next_lines = inputs.lines[["line_id", "b_mw_per_rad", "r_ohm"]].copy()
            if extendable:
                updated_capacity = selected_lines if final_fixed else np.maximum(built, base["s_nom_mw"].to_numpy())
                ratio = updated_capacity / np.maximum(base["s_nom_mw"].to_numpy(), 1e-6)
                previous = inputs.lines["b_mw_per_rad"].to_numpy() / base["b_mw_per_rad"].to_numpy().clip(min=1e-12)
                previous_capacity = previous * base.s_nom_mw.to_numpy(float)
                capacity_rms = network_capacity_rms(previous_capacity, updated_capacity)
                changes = np.abs(ratio - previous) / np.maximum(previous, 1e-6)
                change = float(np.max(changes)) if len(changes) else 0.0
                worst_line = str(inputs.lines.iloc[int(np.argmax(changes))].line_id) if len(changes) else None
                next_lines["b_mw_per_rad"] = base["b_mw_per_rad"].to_numpy() * ratio
                next_lines["r_ohm"] = base["r_ohm"].to_numpy() / ratio
                details = inputs.lines[["line_id", "bus0", "bus1"]].assign(
                    iteration=iteration, built_mw=built, selected_mw=updated_capacity,
                    previous_capacity_mw=previous_capacity, previous_b=inputs.lines.b_mw_per_rad.to_numpy(),
                    next_b=next_lines.b_mw_per_rad.to_numpy(), next_r=next_lines.r_ohm.to_numpy(), relative_change=changes)
                line_history = pd.concat([line_history, details], ignore_index=True)
            history.append({"iteration": iteration, "objective": objective, "max_susceptance_change": change,
                            "relative_capacity_rms": capacity_rms, "worst_line_id": worst_line})
            LOG.info("iteration %d: objective %.4e EUR, network capacity RMS %.6f, max susceptance change %.6f, worst line %s",
                     iteration, objective, capacity_rms, change, worst_line)
            measure = capacity_rms if metric == "relative_capacity_rms" else change
            converged = not extendable or (iteration >= int(iterations["min"]) and measure <= float(iterations["tolerance"]))
            if converged or iteration == max_iter:
                if not settings.get("benders", {}).get("enabled", False):
                    # Preserve the exact b/r values used by the certified LP.
                    # The next-round guess is a separate checkpoint field.
                    result = extract_results(model, inputs, settings)
                result.iterations = history
                result.network_changes = line_history
                result.objective["network_iteration"] = {
                    "converged": bool(converged), "extendable": extendable, "iterations": iteration,
                    "max_susceptance_change": change, "tolerance": float(iterations["tolerance"]),
                    "relative_capacity_rms": capacity_rms, "metric": metric,
                    "worst_line_id": worst_line}
                if direct_certificate is not None:
                    result.objective["direct_lp"] = direct_certificate
                    result.objective["chronology"] = inputs.diagnostics.get("chronology", [])
            if store is not None:
                final_pending = final_fixed and (converged or iteration == max_iter)
                store.save({"kind": "network_iterations", "history": history, "next_lines": next_lines,
                            "phase": "final_pending" if final_pending else "iterating",
                            "selected_lines": selected_lines, "selected_links": selected_links,
                            "line_history": line_history, "result": result if converged and not final_fixed else None,
                            "lp_certificate": direct_certificate, "deadline_epoch": budget.epoch})
            inputs.lines.loc[:, ["b_mw_per_rad", "r_ohm"]] = next_lines[["b_mw_per_rad", "r_ohm"]].to_numpy()
            if converged:
                break
        # Also repair older final_pending checkpoints: their accepted barrier
        # point can have a sub-tolerance volume excess. Keep the last trace and
        # updated impedances consistent with the exact capacities we will fix.
        projection = saved.get("final_projection") if saved is not None else None
        if final_fixed and extendable:
            from planning.direct_lp import policy
            volume_tolerance = policy(settings)["physical_primal_tolerance"].get("transmission_volume_mw_km", 0.)
            selected_lines, selected_links, correction = project_fixed_network_volume(
                inputs, selected_lines, selected_links, tolerance_mw_km=volume_tolerance)
            if correction is not None:
                projection = correction
                ratio = selected_lines / np.maximum(base.s_nom_mw.to_numpy(float), 1e-6)
                inputs.lines["b_mw_per_rad"] = base.b_mw_per_rad.to_numpy(float) * ratio
                inputs.lines["r_ohm"] = base.r_ohm.to_numpy(float) / ratio
                mask = line_history.iteration == history[-1]["iteration"]
                line_history.loc[mask, "selected_mw"] = selected_lines
                line_history.loc[mask, "next_b"] = inputs.lines.b_mw_per_rad.to_numpy(float)
                line_history.loc[mask, "next_r"] = inputs.lines.r_ohm.to_numpy(float)
                previous = line_history.loc[mask, "previous_capacity_mw"].to_numpy(float)
                changes = np.abs(selected_lines - previous) / np.maximum(previous, 1e-6)
                line_history.loc[mask, "relative_change"] = changes
                history[-1].update(relative_capacity_rms=network_capacity_rms(previous, selected_lines),
                                   max_susceptance_change=float(np.max(changes, initial=0.)),
                                   worst_line_id=str(inputs.lines.iloc[int(np.argmax(changes))].line_id))
                LOG.info("Projected fixed-network volume by %.9g MW-km; largest capacity reduction %.9g MW",
                         correction["excess_before_mw_km"], correction["max_capacity_reduction_mw"])
                if store is not None:
                    store.save({"kind": "network_iterations", "phase": "final_pending", "history": history,
                                "next_lines": inputs.lines[["line_id", "b_mw_per_rad", "r_ohm"]].copy(),
                                "line_history": line_history, "result": None, "lp_certificate": direct_certificate,
                                "selected_lines": selected_lines, "selected_links": selected_links,
                                "final_projection": projection, "deadline_epoch": budget.epoch})
        # A resumed final_pending checkpoint may skip the expansion loop entirely.
        last = history[-1]
        change = last["relative_capacity_rms"] if metric == "relative_capacity_rms" else last["max_susceptance_change"]
        converged = not extendable or (len(history) >= int(iterations["min"]) and change <= float(iterations["tolerance"]))
        if extendable and iterations.get("require_convergence", False) and not converged:
            raise RuntimeError(f"Network impedance iteration did not converge after {max_iter} rounds: "
                               f"change={change:.6g}, tolerance={iterations['tolerance']}; checkpoint retained")
        if final_fixed and extendable:
            # Build with the last selected network's b/r, while preserving the
            # original nominal MW, CAPEX accounting and MW-km volume constraint.
            budget.remaining()
            if model is not None:
                model.model.dispose()
                model.vars.clear()
                model.cons.clear()
                model = None
            LOG.info("Final fixed-network optimization after %d expansion rounds (%s)",
                     len(history), "RMS threshold" if converged else "iteration limit")
            model = CEPModel(inputs, options,
                             scaling=settings.get("numerics", {}).get("unit_system", "native"),
                             res_dispatch=settings.get("formulation", {}).get("res_dispatch", "classes")).build()
            model.fix_network_capacities(selected_lines, selected_links)
            from planning.direct_lp import optimize, policy
            model.primal_power_tolerance_mw = policy(settings)["physical_primal_tolerance"]["power_mw"]
            direct_certificate = optimize(model, settings, budget, len(history) + 1)
            result = extract_results(model, inputs, settings)
            result.lines["s_fixed_mw"] = selected_lines
            result.links["p_fixed_mw"] = selected_links
            deviation = max(float(np.max(np.abs(result.lines.s_opt_mw.to_numpy(float) - selected_lines), initial=0.)),
                            float(np.max(np.abs(result.links.p_opt_mw.to_numpy(float) - selected_links), initial=0.)))
            result.objective["network_iteration"] = {
                "metric": metric, "converged": bool(converged), "extendable": True,
                "iterations": len(history), "tolerance": float(iterations["tolerance"]),
                "relative_capacity_rms": last["relative_capacity_rms"],
                "max_susceptance_change": last["max_susceptance_change"],
                "worst_line_id": last["worst_line_id"],
                "stop_reason": "converged" if converged else "iteration_limit",
                "final_fixed_network": {"completed": True, "solve_iteration": len(history) + 1,
                    "ac_lines": len(inputs.lines), "dc_links": len(inputs.links),
                    "max_capacity_deviation_mw": deviation, "capacity_basis": "continuous",
                    "cost_certificate_scope": "fixed_network_lp", "volume_projection": projection}}
        if result is None:
            result = extract_results(model, inputs, settings)
        if direct_certificate is not None:
            result.objective["direct_lp"] = direct_certificate
            result.objective["chronology"] = inputs.diagnostics.get("chronology", [])
        result.iterations = history
        result.benders_iterations = benders_history
        result.annual_diagnostics = annual_history
        result.spatial_stability = spatial_history
        result.network_changes = line_history
        if budget is not None:
            budget.remaining()
        if store is not None and final_fixed:
            from planning.production_checks import require_production_certificate
            require_production_certificate(result.objective, settings)
            store.save({"kind": "network_iterations", "phase": "complete", "history": history,
                        "next_lines": inputs.lines[["line_id", "b_mw_per_rad", "r_ohm"]].copy(),
                        "line_history": line_history, "result": result, "lp_certificate": direct_certificate,
                        "selected_lines": selected_lines, "selected_links": selected_links,
                        "final_projection": projection, "deadline_epoch": budget.epoch})
        return result
    finally:
        if model is not None:
            model.model.dispose()
            model.vars.clear()
            model.cons.clear()


def discretise_lines(lines: pd.DataFrame, unit_size: pd.Series | float, threshold: float) -> pd.Series:
    """Number of added standard circuits per line, PyPSA-Eur post-discretisation rule."""
    added = (lines["s_opt_mw"] - lines["s_nom_mw"]).clip(lower=0.0)
    unit = np.broadcast_to(np.asarray(unit_size, dtype=float), (len(lines),))
    units = added.to_numpy() / np.maximum(unit, 1e-6)
    whole = np.floor(units)
    return pd.Series(whole + (units - whole > threshold), index=lines.index).astype(int)


def extract_results(model: CEPModel, inputs: HorizonInputs, settings: dict) -> HorizonResult:
    """Convert native solver values to auditable MW/MWh/EUR result tables."""
    x = inputs
    res = x.res.copy()
    res["optimal_mw"] = model.value("P_res")
    res["added_mw"] = res["optimal_mw"] - res["existing_mw"]
    res_dispatch = model.series("p_res")
    res_available = x.res_cf * res["optimal_mw"].to_numpy()[:, None]

    th = x.thermal.copy()
    planned = th["planned"].to_numpy(bool)
    gas = th[planned].copy()
    gas["brownfield_mw"] = gas["capacity_mw"]
    gas["optimal_mw"] = model.value("P_gas")
    gas["added_mw"] = gas["optimal_mw"] - gas["brownfield_mw"]

    bess = x.bess.copy()
    bess["optimal_mw"] = model.value("P_bess")
    bess["added_mw"] = bess["optimal_mw"] - bess["brownfield_mw"]
    bess["energy_mwh"] = bess["optimal_mw"] * bess["max_hours"]

    lines = x.lines.copy()
    lines["s_opt_mw"] = model.value("S_line")
    links = x.links.copy()
    links["p_opt_mw"] = model.value("P_link")

    areas = x.areas.copy()
    areas["si_optimal_mws"] = model.value("SI")

    electrolysers = x.electrolyser_buses.copy()
    electrolysers["power_mw"] = model.value("P_el")

    bands = _band_table(x, res, gas, bess)
    summary = _summary(model, x, res_dispatch, res_available)
    prices = _bus_prices(model, x)
    inertia = _inertia_table(model, x)
    h2_weeks = _h2_week_table(model, x)
    objective = {
        "objective_eur": float(model.objective_value),
        "status": int(model.model.Status),
        "solver_unit_system": model.scaling.name,
        "solver_objective": float(model.model.ObjVal),
    }
    if "transmission_expansion" in x.diagnostics:
        objective["transmission_expansion"] = x.diagnostics["transmission_expansion"]
    if "tyndp_projects" in x.diagnostics:
        objective["tyndp_projects"] = x.diagnostics["tyndp_projects"]
    if "network_maintenance" in x.diagnostics:
        objective["network_maintenance"] = x.diagnostics["network_maintenance"]
    if settings.get("deterministic", {}).get("enabled", False):
        objective.update(algorithm="deterministic_lp", weather_years=list(x.weather_years),
                         weather_weights=x.year_weights.tolist(),
                         weather_selection_method=settings["weather_years"].get("method"),
                         thermal_availability_model=inputs.diagnostics.get("thermal_availability", {}).get(
                             "model", "chronological_availability" if inputs.thermal_availability is not None
                             else "constant_mean_for_derating"))
    return HorizonResult(
        res=res,
        gas=gas,
        bess=bess,
        lines=lines,
        links=links,
        synthetic_inertia=areas,
        electrolysers=electrolysers,
        bands=bands,
        summary=summary,
        bus_prices=prices,
        inertia=inertia,
        objective=objective,
        h2_weeks=h2_weeks,
    )


def _h2_week_table(model: CEPModel, x: HorizonInputs) -> pd.DataFrame:
    """Weekly H2 balance and the intra-week storage swing it implies.

    The weekly balance lets electrolysis run in any block of the week. The
    swing is the range of the cumulative surplus within the week when the
    weekly import is spread over the blocks in proportion to the demand, as the
    FC-RUC buys at most the hourly demand.
    """
    columns = ["weather_year", "week", "demand_mwh", "production_mwh", "import_mwh", "swing_up_mwh", "swing_down_mwh"]
    if x.h2_demand_block is None or x.electrolyser_buses.empty:
        return pd.DataFrame(columns=columns)
    W, T = len(x.weather_years), x.blocks_per_year
    efficiency = x.electrolyser_buses["efficiency"].to_numpy(float)
    production = (efficiency[:, None] * model.series("p_el")).sum(axis=0).reshape(W, T) * x.block_hours
    weeks = x.h2_demand_week.shape[1]
    imports = model.value("h2_import").reshape(W, weeks)
    index = np.asarray(x.block_week, dtype=int) - 1
    rows = []
    for w, weather_year in enumerate(x.weather_years):
        demand = x.h2_demand_block[w]
        weekly = x.h2_demand_week[w][index]
        share = np.divide(demand, weekly, out=np.zeros(T), where=weekly > 0.0)
        surplus = production[w] + imports[w][index] * share - demand
        for week in range(weeks):
            members = index == week
            path = np.cumsum(surplus[members])
            rows.append(
                {
                    "weather_year": weather_year,
                    "week": week + 1,
                    "demand_mwh": float(x.h2_demand_week[w, week]),
                    "production_mwh": float(production[w, members].sum()),
                    "import_mwh": float(imports[w, week]),
                    "swing_up_mwh": float(max(0.0, path.max(initial=0.0))),
                    "swing_down_mwh": float(max(0.0, -path.min(initial=0.0))),
                }
            )
    return pd.DataFrame(rows, columns=columns)


def _band_table(x: HorizonInputs, res: pd.DataFrame, gas: pd.DataFrame, bess: pd.DataFrame) -> pd.DataFrame:
    """Compare optimized national MW with the effective input capacity bands."""
    built = pd.concat(
        [
            res.groupby(["model_country", "technology"])["optimal_mw"].sum().rename_axis(["model_country", "carrier"]),
            gas.groupby(["model_country", "carrier"])["optimal_mw"].sum(),
            bess.assign(carrier="bess").groupby(["model_country", "carrier"])["optimal_mw"].sum(),
        ]
    )
    bands = x.targets.copy()
    keys = pd.MultiIndex.from_frame(bands[["model_country", "carrier"]])
    bands["optimal_mw"] = built.groupby(level=[0, 1]).sum().reindex(keys).fillna(0.0).to_numpy()
    tolerance = 1e-3 * np.maximum(bands["nt_mw"].abs(), 1.0)
    bands["at_lower"] = (bands["optimal_mw"] - bands["lower_mw"]).abs() <= tolerance
    bands["at_upper"] = (bands["optimal_mw"] - bands["upper_mw"]).abs() <= tolerance
    bands["deviation_from_nt"] = bands["optimal_mw"] / bands["nt_mw"].where(bands["nt_mw"] > 0.0) - 1.0
    return bands


def _year_sum(values: np.ndarray, x: HorizonInputs) -> np.ndarray:
    """Energy (MWh) per weather year of an (items, S) MW array."""
    totals = values.sum(axis=0).reshape(len(x.weather_years), x.blocks_per_year).sum(axis=1)
    return totals * x.block_hours


def _summary(model: CEPModel, x: HorizonInputs, res_dispatch: np.ndarray, res_available: np.ndarray) -> pd.DataFrame:
    """Aggregate energy/cost indicators without merging weather scenarios."""
    rows = []
    exo = model.series("p_exo")
    families = {
        "res_planned": res_dispatch,
        "thermal": model.series("p_th"),
        "hydro": model.series("p_hy"),
        "pumping": model.series("pump_hy"),
        "bess_discharge": model.series("discharge_bess"),
        "bess_charge": model.series("charge_bess"),
        "dsr": model.series("p_dsr"),
        "load_shedding": model.series("shed"),
        "electrolysis": model.series("p_el"),
        "line_losses": model.series("loss"),
    }
    for kind in sorted(x.exo["kind"].unique()):
        families[f"exo_{kind}"] = exo[x.exo["kind"].eq(kind).to_numpy()]
    for technology in sorted(x.res["technology"].unique()):
        mask = x.res["technology"].eq(technology).to_numpy()
        families[f"res_{technology}"] = res_dispatch[mask]
        families[f"res_{technology}_curtailed"] = res_available[mask] - res_dispatch[mask]
    energy = {name: _year_sum(values, x) for name, values in families.items() if values.size}
    imports = model.value("h2_import").reshape(x.h2_demand_week.shape).sum(axis=1)
    load = _year_sum(x.load, x)
    for i, wy in enumerate(x.weather_years):
        row = {"weather_year": wy, "weight": float(x.year_weights[i]), "load_twh": load[i] / 1e6}
        row.update({f"{name}_twh": values[i] / 1e6 for name, values in energy.items()})
        row["h2_import_twh"] = imports[i] / 1e6
        rows.append(row)
    return pd.DataFrame(rows)


def _bus_prices(model: CEPModel, x: HorizonInputs) -> pd.DataFrame:
    """Undo block-hour/scenario weighting to obtain balance prices in EUR/MWh."""
    constraint = model.cons.get("balance")
    if constraint is None:
        return pd.DataFrame()
    try:
        duals = model.dual("balance").reshape(len(x.buses), -1)
    except Exception:  # duals are unavailable without a basis or barrier solution
        return pd.DataFrame()
    weight = np.repeat(x.year_weights, x.blocks_per_year) * x.block_hours
    # Balance rows are weighted by year weight x block length in the objective.
    prices = duals / np.where(weight > 0.0, weight, 1.0)
    return pd.DataFrame(
        {
            "bus_id": x.buses["bus_id"],
            "mean_price_eur_per_mwh": prices.mean(axis=1),
            "max_price_eur_per_mwh": prices.max(axis=1),
        }
    )


def _inertia_table(model: CEPModel, x: HorizonInputs) -> pd.DataFrame:
    """Report synchronous and synthetic MWs by area and chronological block."""
    rows = []
    areas = x.areas.reset_index(drop=True)
    online_th = model.series("b_th")
    online_hy = model.series("b_hy")
    exo = model.series("p_exo")
    si = model.value("SI")
    for i, area in enumerate(areas["area"].astype(str)):
        total = np.zeros(x.steps)
        for frame, values in ((x.thermal, online_th), (x.hydro, online_hy), (x.exo, exo)):
            if not len(frame):
                continue
            mask = frame["sync_area"].astype(str).eq(area).to_numpy()
            k = frame["inertia_mws_per_mw"].fillna(0.0).to_numpy(float)
            total += (values[mask] * k[mask, None]).sum(axis=0)
        required = float(areas.at[i, "inertia_required_mws"])
        margin = total + si[i] - required
        rows.append(
            {
                "area": area,
                "required_mws": required,
                "synthetic_inertia_mws": float(si[i]),
                "min_synchronous_mws": float(total.min()) if total.size else 0.0,
                "mean_synchronous_mws": float(total.mean()) if total.size else 0.0,
                "binding_share": float(np.mean(margin <= 1e-3 * max(required, 1.0))) if required > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)
