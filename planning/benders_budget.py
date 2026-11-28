"""Per-weather wall budgets inside a shared Benders deadline.

A child's deadline is allocated once, before native model construction. Every
solver call for that weather (primary, fallback, Farkas, or polishing) shares
that same deadline; a new optimize call must never reset it.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time


class AnnualBudgetExceeded(RuntimeError):
    """No time remains for the allocated annual subproblem."""


def _number(config: dict, name: str, default: float, *, positive: bool = False) -> float:
    raw = config.get(name, default)
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(value) or value < 0. or (positive and value == 0.):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return value


def _count(value, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        integer = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if integer <= 0 or integer != value:
        raise ValueError(f"{name} must be a positive integer")
    return integer


@dataclass(frozen=True)
class AnnualBudget:
    """One immutable annual allocation, measured on the monotonic clock.

    Construction, optimization, fallback and certification all consume this
    allowance. Absolute production deadlines are converted separately because
    monotonic clock values cannot be persisted across process restarts.
    """

    deadline: float
    seconds: float
    fallback_reserve_seconds: float
    pdhg_trial_time_limit_s: float | None = None

    def remaining(self, *, now: float | None = None) -> float:
        """Return unused seconds, raising instead of authorizing a partial result."""
        current = time.monotonic() if now is None else float(now)
        if not math.isfinite(current):
            raise ValueError("Current monotonic time must be finite")
        remaining = self.deadline - current
        if remaining <= 0.:
            raise AnnualBudgetExceeded("Annual Benders time budget exhausted; no partial result permitted")
        return remaining

    def primary_limit(self, is_pdhg: bool, *, now: float | None = None) -> float:
        """Time for the first optimize call; zero means skip directly to fallback.

        Fallback and validation use ``remaining()``, not this primary allowance.
        The reserve is measured from the original allocation, so construction
        time cannot silently consume the fallback's reserved share.
        """
        remaining = self.remaining(now=now)
        if not is_pdhg:
            return remaining
        primary = max(0., remaining - self.fallback_reserve_seconds)
        if self.pdhg_trial_time_limit_s is not None:
            primary = min(primary, self.pdhg_trial_time_limit_s)
        return primary


def allocate_annual_budget(global_deadline: float, config: dict, remaining_weather: int,
                           *, now: float | None = None) -> AnnualBudget:
    """Reserve a fair annual share without consuming the whole global budget.

    ``annual_time_limit_s`` defaults to 3600 seconds. Five percent of remaining
    global time is held outside all currently outstanding annual shares via
    ``annual_global_reserve_fraction``. If there is only one weather year in the
    entire model, its allocation is additionally capped at 90 percent of the
    global remainder. ``_weather_count`` may supply that total weather count.
    """
    weather_left = _count(remaining_weather, "remaining_weather")
    weather_count = _count(config.get("_weather_count", weather_left), "_weather_count")
    if weather_count < weather_left:
        raise ValueError("_weather_count cannot be smaller than remaining_weather")
    annual_cap = _number(config, "annual_time_limit_s", 3600., positive=True)
    global_reserve = _number(config, "annual_global_reserve_fraction", .05)
    fallback_fraction = _number(config, "fallback_reserve_fraction", .3)
    fallback_seconds = _number(config, "fallback_reserve_s", 0.)
    if global_reserve >= 1. or fallback_fraction >= 1.:
        raise ValueError("Reserve fractions must be in [0, 1)")
    trial = None
    if config.get("pdhg_trial_time_limit_s") is not None:
        trial = _number(config, "pdhg_trial_time_limit_s", 0., positive=True)
    current = time.monotonic() if now is None else float(now)
    if not math.isfinite(current) or not math.isfinite(float(global_deadline)):
        raise ValueError("Monotonic times must be finite")
    available = float(global_deadline) - current
    if available <= 0.:
        raise AnnualBudgetExceeded("Global Benders time budget exhausted before annual allocation")
    share = available * (1. - global_reserve) / weather_left
    # Even an explicitly disabled global reserve must not give the only annual
    # LP the entire global budget; later master/certificate work still exists.
    if weather_count == 1:
        share = min(share, .9 * available)
    elif global_reserve == 0. and weather_left == 1:
        share = min(share, .95 * available)
    seconds = min(annual_cap, share)
    deadline = min(float(global_deadline), current + seconds)
    if deadline <= current:
        raise AnnualBudgetExceeded("Annual time allocation is below clock resolution")
    return AnnualBudget(deadline, seconds,
                        max(fallback_seconds, fallback_fraction * seconds), trial)


def bounded_wall_budget(budget_s, deadline_epoch=None, *, now_epoch=None):
    """Cap repeated solves by the same persisted, absolute horizon deadline.

    The return value is a duration, suitable for starting a local monotonic
    timer. Returning to a new impedance iteration cannot renew the epoch limit.
    """
    budget = float(budget_s)
    if not math.isfinite(budget) or budget <= 0.:
        raise ValueError("Positive finite solve budget required")
    if deadline_epoch is None:
        return budget
    if isinstance(deadline_epoch, bool):
        raise ValueError("Finite epoch deadline required")
    end = float(deadline_epoch)
    now = time.time() if now_epoch is None else float(now_epoch)
    if not math.isfinite(end) or not math.isfinite(now):
        raise ValueError("Finite epoch times required")
    remaining = end - now
    if remaining <= 0.:
        raise AnnualBudgetExceeded("Absolute production/horizon deadline exhausted")
    return min(budget, remaining)


def horizon_solve_deadline(global_deadline_epoch, remaining_horizons, *, now_epoch=None, reserve_s=3600.):
    """Allocate an epoch deadline while reserving time for exports and audits.

    The production controller persists this value on first use. Calling this
    helper again after a restart must not replace an already stored deadline.
    """
    count = _count(remaining_horizons, "remaining_horizons")
    now = time.time() if now_epoch is None else float(now_epoch)
    remaining = bounded_wall_budget(float("1e100"), global_deadline_epoch, now_epoch=now)
    reserve = float(reserve_s)
    if not math.isfinite(reserve) or reserve < 0.:
        raise ValueError("Nonnegative finite export/audit reserve required")
    hold = min(reserve, .2 * remaining)
    return min(float(global_deadline_epoch), now + (remaining - hold) / count)


def adaptive_annual_cap(config, observed_s=None, retries=0):
    """Use measured complete annual wall time, without changing any deadline."""
    policy = config.get("annual_budget", {})
    initial = _number(config, "annual_time_limit_s", 3600., positive=True)
    if not policy.get("adaptive", False):
        return initial
    minimum = _number(policy, "minimum_s", 900., positive=True)
    maximum = _number(policy, "maximum_s", 14400., positive=True)
    factor = _number(policy, "runtime_factor", 1.5, positive=True)
    retry_factor = _number(policy, "retry_factor", 1.75, positive=True)
    if maximum < minimum or retry_factor < 1.:
        raise ValueError("Invalid adaptive annual budget limits")
    observed = float(observed_s or 0.)
    if not math.isfinite(observed) or observed < 0. or int(retries) != retries or retries < 0:
        raise ValueError("Invalid annual runtime/retry observation")
    base = max(minimum, factor * observed) if observed > 0. else max(minimum, initial)
    return min(maximum, base * retry_factor ** min(int(retries), 20))
