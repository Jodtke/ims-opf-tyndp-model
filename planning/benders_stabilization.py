"""Choose Benders trial investments without changing the global bound master.

The unrestricted master remains the only source of a global lower bound.
A disposable copy minimizes normalized L1 movement from the incumbent under
a cost-level constraint. Its objective is a distance, never a cost bound.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time

import gurobipy as gp
from gurobipy import GRB
import numpy as np

# Trial points and checkpointed incumbent vectors must use the master's exact
# capacity order; keeping a second definition here can silently misalign them.
from planning.benders import CAPACITY_FAMILIES


@dataclass
class StabilizationState:
    """Small, serializable adaptation state; the incumbent itself is external."""

    fraction: float = .5
    stall_count: int = 0
    rounds: int = 0

    def __post_init__(self):
        self.fraction = float(self.fraction)
        if not math.isfinite(self.fraction) or not .1 <= self.fraction <= .9:
            raise ValueError("Stabilization fraction must be between 0.1 and 0.9")
        for name in ("stall_count", "rounds"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or int(value) != value or value < 0):
                raise ValueError(f"Stabilization {name} must be a nonnegative integer")
            setattr(self, name, int(value))

    def observe(self, previous_upper, candidate_upper):
        """Adapt only from measured feasible costs, never from predicted costs."""
        previous, candidate = float(previous_upper), float(candidate_upper)
        improved = math.isfinite(candidate) and (
            not math.isfinite(previous)
            or candidate < previous - 1e-8 * max(abs(previous), 1.)
        )
        self.rounds += 1
        if improved:
            self.stall_count = 0
            self.fraction = max(.1, self.fraction * .9)
        else:
            self.stall_count += 1
            # A larger fraction relaxes the requested cost improvement and
            # permits a smaller step near the incumbent after poor trials.
            self.fraction = min(.9, self.fraction + .1)
        return improved

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        """Restore only known adaptation fields; never infer a new incumbent."""
        if values is None:
            return cls()
        if set(values) - {"fraction", "stall_count", "rounds"}:
            raise ValueError("Unknown stabilization checkpoint fields")
        return cls(**values)


def _capacity_bounds(master):
    """Flatten native bounds in the canonical investment-family order."""
    lower, upper = [], []
    for family in CAPACITY_FAMILIES:
        if int(master.sizes[family]):
            lower.append(np.asarray(master.vars[family].LB, dtype=float))
            upper.append(np.asarray(master.vars[family].UB, dtype=float))
    if not lower:
        return np.empty(0), np.empty(0)
    return np.concatenate(lower), np.concatenate(upper)


def _country_scales(master, family, size):
    """Useful finite scales even where native investment bounds are infinite."""
    x = getattr(master, "x", None)
    result = np.full(size, np.nan)
    if x is None:
        return result
    frames = {
        "P_res": getattr(x, "res", None),
        "P_gas": None if not hasattr(x, "thermal") else x.thermal[x.thermal.planned.astype(bool)],
        "P_bess": getattr(x, "bess", None),
        "P_el": getattr(x, "electrolyser_buses", None),
    }
    frame = frames.get(family)
    if frame is None or len(frame) != size:
        return result
    factor = float(master.column_scales.get(family, 1.))
    targets = getattr(x, "targets", None)
    bands = {} if targets is None else {
        (str(row.model_country), str(row.carrier)): float(row.upper_mw)
        for row in targets.itertuples(index=False)
    }
    for i, row in enumerate(frame.itertuples(index=False)):
        if family == "P_el":
            totals = getattr(x, "electrolyser_power", None)
            if totals is not None:
                result[i] = float(totals.get(str(row.country), np.nan)) / factor
        else:
            carrier = "bess" if family == "P_bess" else str(
                row.technology if family == "P_res" else row.carrier
            )
            result[i] = bands.get((str(row.model_country), carrier), np.nan) / factor
    return result


def capacity_normalization(master, incumbent):
    """Return scales/weights in solver units; fixed variables have zero weight.

    Finite investment widths are limited by national technology bounds where
    available. Dividing by the number of movable variables per family avoids
    giving a technology more influence merely because it has more classes.
    """
    incumbent = np.asarray(incumbent, dtype=float)
    lower, upper = _capacity_bounds(master)
    if incumbent.shape != lower.shape or not np.isfinite(incumbent).all():
        raise ValueError("Invalid stabilization incumbent capacity vector")
    active = upper > lower
    scales = np.maximum(np.maximum(np.abs(incumbent), np.abs(lower)), 1.)
    finite_width = active & np.isfinite(upper) & (upper < .5 * GRB.INFINITY)
    scales[finite_width] = upper[finite_width] - lower[finite_width]
    weights = np.zeros(len(lower))
    offset = 0
    for family in CAPACITY_FAMILIES:
        size = int(master.sizes[family])
        sl = slice(offset, offset + size)
        country = _country_scales(master, family, size)
        useful = np.isfinite(country) & (country > 0.)
        local = scales[sl]
        bounded = finite_width[sl]
        local[useful & bounded] = np.minimum(local[useful & bounded], country[useful & bounded])
        local[useful & ~bounded] = country[useful & ~bounded]
        # A normalization floor changes only the trial-point metric, not the
        # investment domain, and prevents tiny residual widths producing huge
        # distance coefficients. The floor is 0.001 in physical family units.
        factor = float(master.column_scales.get(family, 1.))
        scales[sl] = np.maximum(local, .001 / factor)
        count = int(np.count_nonzero(active[sl]))
        if count:
            weights[sl] = active[sl] / count
        offset += size
    return scales, weights


def select_trial_point(master, eta, cap_costs, lower_bound, upper_bound,
                       incumbent, config, iteration, remaining_s):
    """Return trial capacities and diagnostics, leaving ``master`` untouched.

    ``lower_bound`` and ``upper_bound`` use the master's solver cost units.
    Configuration belongs to ``benders.stabilization``. A failed or expired
    proximity solve falls back to the already solved unrestricted master.
    """
    start = time.monotonic()
    unrestricted = np.asarray(master.capacity_vector(), dtype=float).copy()
    n_capacity = sum(int(master.sizes[name]) for name in CAPACITY_FAMILIES)
    if unrestricted.shape != (n_capacity,) or not np.isfinite(unrestricted).all():
        raise ValueError("Invalid unrestricted master capacity vector")
    if np.asarray(cap_costs).shape != (n_capacity,):
        raise ValueError("Stabilization investment cost layout mismatch")
    diagnostic = {"applied": False, "reason": None, "level_fraction": None,
                  "cost_level": None, "trial_status": None,
                  "movement_norm_l1": None, "runtime_s": 0.}

    def fallback(reason):
        diagnostic.update(reason=reason, runtime_s=time.monotonic() - start)
        return unrestricted, diagnostic

    if not config.get("enabled", True):
        return fallback("disabled")
    fraction = float(config.get("level_fraction", .5))
    interval = config.get("unrestricted_interval", 5)
    if not math.isfinite(fraction) or not 0. < fraction < 1.:
        raise ValueError("Stabilization level_fraction must be strictly between zero and one")
    if isinstance(interval, bool) or int(interval) != interval or interval < 1:
        raise ValueError("Stabilization unrestricted_interval must be a positive integer")
    diagnostic["level_fraction"] = fraction
    if config.get("force_unrestricted", False) or int(iteration) % int(interval) == 0:
        return fallback("unrestricted_refresh")
    if incumbent is None or not math.isfinite(float(upper_bound)):
        return fallback("no_feasible_incumbent")
    if not math.isfinite(float(lower_bound)) or float(upper_bound) <= float(lower_bound):
        return fallback("closed_or_nonfinite_bounds")
    incumbent = np.asarray(incumbent, dtype=float)
    scales, weights = capacity_normalization(master, incumbent)
    active = np.flatnonzero(weights > 0.)
    if not len(active):
        return fallback("fixed_capacities")
    time_limit = float(config.get("time_limit_s", 30.))
    if not math.isfinite(time_limit) or time_limit <= 0.:
        raise ValueError("Stabilization time_limit_s must be positive and finite")
    if math.isnan(float(remaining_s)) or float(remaining_s) <= 0.:
        return fallback("no_remaining_time")
    level = float(lower_bound) + fraction * (float(upper_bound) - float(lower_bound))
    diagnostic["cost_level"] = level
    if not math.isfinite(level):
        return fallback("nonfinite_cost_level")

    trial = None
    try:
        master.model.update()
        trial = master.model.copy()
        trial.Params.OutputFlag = 0
        trial.Params.LogFile = ""
        trial.Params.Method = 1
        trial.Params.Threads = 1
        trial.Params.LPWarmStart = 0
        trial.Params.TimeLimit = min(time_limit, float(remaining_s))
        copied = trial.getVars()
        if len(copied) != n_capacity + int(eta.size):
            raise ValueError("Unexpected master column layout for stabilization")
        cost_expression = trial.getObjective()
        trial.addConstr(cost_expression <= level, name="stabilization_cost_level")
        selected = gp.MVar.fromlist([copied[int(i)] for i in active])
        distance = trial.addMVar(len(active), lb=0., name="stabilization_distance")
        delta = (selected - incumbent[active]) / scales[active]
        trial.addConstr(distance >= delta)
        trial.addConstr(distance >= -delta)
        trial.setObjective(weights[active] @ distance, GRB.MINIMIZE)
        trial.optimize()
        diagnostic["trial_status"] = int(trial.Status)
        if trial.Status != GRB.OPTIMAL:
            return fallback("trial_not_optimal")
        tolerance = float(config.get("primal_tolerance", 1e-6))
        if (not math.isfinite(tolerance) or tolerance < 0.
                or float(trial.BoundVio) > tolerance or float(trial.ConstrVio) > tolerance):
            return fallback("trial_quality")
        point = np.asarray([variable.X for variable in copied[:n_capacity]], dtype=float)
        if not np.isfinite(point).all():
            return fallback("nonfinite_trial")
        lower, upper = _capacity_bounds(master)
        point = np.clip(point, lower, upper)
        diagnostic.update(applied=True, reason="stabilized", runtime_s=time.monotonic() - start,
                          movement_norm_l1=float(np.sum(weights * np.abs(point - incumbent) / scales)))
        return point, diagnostic
    except gp.GurobiError as error:
        diagnostic["solver_error"] = int(error.errno)
        return fallback("trial_solver_error")
    finally:
        if trial is not None:
            trial.dispose()
