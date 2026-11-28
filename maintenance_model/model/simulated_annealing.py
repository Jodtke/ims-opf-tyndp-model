"""Simulated annealing benchmarks for the GMS and TMS stages.

Two variants can replace the solver of one stage of a sequential run. They
are benchmarks for the Benders GMS stage and the TMS local search, see
docs/methods.md.

A. ``margin`` (GMS only): the maintenance planning of the ACER EU-Flex model
   (ACER 2026, section 3.2.2), which follows the ENTSO-E methodology. The
   thermal plan levels the capacity margin per country and week. The margin
   is the available thermal capacity minus a worst-case residual load: the
   largest weekly peak demand over all weather years minus the smallest
   renewable infeed (wind, solar, run-of-river, other renewables) over the same
   years, without interconnection. The objective is the sum of squared
   margins. Each country's total maintenance is fixed, so this is the margin
   variance up to a constant; Lindner et al. (2018) use the same sum of
   squared reserves. The objective separates by country, so each country is
   annealed on its own, with its own temperature schedule. No dispatch is
   solved during the search. EU-Flex plans days; the model plans weeks.

B. ``system_cost`` (GMS and TMS): the objective of the cost runs, system cost =
   dispatch cost + VOLL * ENS, computed exactly with the weekly dispatch
   problems of the TMS local search (``tms_local_search.py``).
   All scenarios (all load blocks) count, as in the annual cost the run
   reports. GMS: the line plan is fixed. TMS: the GMS plan is fixed; at equal
   cost the loss cost of the outage decides, as in the local search.

C. ``balance`` (TMS only): the analogue of A for lines, without dispatch. The
   outaged share of each country's line capacity is levelled against its
   residual-load stress (``LineBalanceProblem``); an own setting, as EU-Flex
   does not plan transmission maintenance.

As stage solvers the variants start from the warm-start plan. A and C also make
up a schedule heuristic that replaces the constructive one
(``solve_single_year_sa_schedule``, ``--schedule-heuristic sa``): it starts from
a random plan in the low-load weeks of each country, as EU-Flex does, anneals
the thermal plan with A and the line plan with C, and writes the schedule files
of the constructive heuristic, so evaluation, warm start and optimization
stages follow unchanged.

Every variant keeps every rule of the model.
GMS: one revision per unit, the year horizon, winter protection, and the
maximum number of parallel revisions per country.
TMS: element, country and border limits, and converters coupled to their
links. Only feasible moves are proposed. The final plan is evaluated with the
compact model over all scenarios, like the other stages.

Annealing: Metropolis acceptance exp(-delta/T). The initial temperature
accepts a worsening move of mean size with probability ``initial_acceptance``.
Cooling is geometric, the moves per temperature level follow from the move
budget, and the best plan seen is returned.
Moves:
- shift one revision or outage by a few weeks (``small_shift_share``) or to a
  random week;
- GMS only: swap the start weeks of two units of one country (``swap_share``).
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd

_MODEL_DIR = Path(__file__).resolve().parent
if str(_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(_MODEL_DIR))

from solve_tyndp_opf import (  # noqa: E402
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
    _build_output_suffix,
    _chp_revision_start_allowed,
    _evaluate_fixed_master_solution,
    _normalize_weather_weights,
    _objective_uses_europe_reliability,
    _prepare_solver_context,
    _recourse_objective_for_keys,
    _validate_line_maintenance_country_capacity,
    _validate_objective_keys,
    _write_output_frame,
)
from solve_tyndp_opf_heuristic import (  # noqa: E402
    LineTicket,
    _apply_line_move,
    _build_line_tickets,
    _build_thermal_tickets,
    _can_place_line_ticket,
    _empty_line_counts,
    _fixed_state_from_schedule_outputs,
    _line_country_counts,
    _line_ticket_active_weeks,
    _line_ticket_for_move,
    _write_schedule_only_maintenance_outputs,
)
from tms_local_search import (  # noqa: E402
    DEFAULT_TMS_LOCAL_SEARCH_COST_REL_TOL,
    LOSS_COLUMNS,
    _scheduled_outages,
    _week_capacities,
    _WeeklyEvaluator,
    prepare_line_search,
)

from model.solver_common import _cost_recourse_weights  # noqa: E402

SA_OBJECTIVES = ("margin", "system_cost", "balance")
# The margin and balance objectives cost microseconds per move, the cost
# objective one set of weekly dispatch problems per move.
DEFAULT_SA_MAX_MOVES = {"margin": 200_000, "system_cost": 5_000, "balance": 200_000}
# Share of the year, by lowest worst-case residual load, of the random start.
LOW_LOAD_SHARE = 0.5
# Bounded redraws keep a saturated country pair from blocking a feasible initial plan.
MAX_LINE_START_ATTEMPTS = 5
# Maximum parallel revisions per country if the input gives none, as in the model.
DEFAULT_MAX_PARALLEL_REVISIONS = 15
# Attempts to draw a feasible move before a proposal counts as empty.
MAX_PROPOSAL_ATTEMPTS = 50
# Smallest move budget of one country in the margin variant.
MIN_COUNTRY_MOVES = 1_000

TRACE_COLUMNS = [
    "level",
    "temperature",
    "proposals",
    "accepted_in_level",
    "objective",
    "best_objective",
    "secondary",
    "best_secondary",
    "elapsed_s",
]
MARGIN_COLUMNS = [
    "country",
    "week",
    "worst_case_residual_load_mw",
    "available_thermal_mw_start",
    "available_thermal_mw_final",
    "margin_mw_start",
    "margin_mw_final",
]


def _log(message: str) -> None:
    print(f"[SA] {message}", flush=True)


@dataclass(frozen=True)
class AnnealingSettings:
    """Control parameters of the annealing.

    ``max_moves`` is the budget of proposed moves; with ``cooling`` and
    ``min_temperature_ratio`` it sets the moves per temperature level, so that
    the schedule reaches its final temperature with the budget. The search
    also stops after ``frozen_levels`` levels without an accepted move or at
    ``time_limit_s``.
    """

    seed: int = 1
    max_moves: int = DEFAULT_SA_MAX_MOVES["system_cost"]
    cooling: float = 0.95
    initial_acceptance: float = 0.6
    calibration_moves: int = 100
    min_temperature_ratio: float = 1.0e-4
    frozen_levels: int = 25
    small_shift_share: float = 0.5
    max_shift_weeks: int = 3
    swap_share: float = 0.2
    time_limit_s: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 < float(self.cooling) < 1.0:
            raise ValueError("cooling must lie in (0, 1).")
        if not 0.0 < float(self.initial_acceptance) < 1.0:
            raise ValueError("initial_acceptance must lie in (0, 1).")
        if not 0.0 < float(self.min_temperature_ratio) < 1.0:
            raise ValueError("min_temperature_ratio must lie in (0, 1).")
        if int(self.max_moves) < 1 or int(self.max_shift_weeks) < 1:
            raise ValueError("max_moves and max_shift_weeks must be positive.")

    def levels(self) -> int:
        """Temperature levels from the initial to the final temperature."""
        return max(1, math.ceil(math.log(float(self.min_temperature_ratio)) / math.log(float(self.cooling))))

    def moves_per_level(self) -> int:
        return max(1, math.ceil(int(self.max_moves) / self.levels()))

    def calibration_budget(self) -> int:
        """Moves sampled for the initial temperature (at most 5 % of the budget, at least 10)."""
        return max(0, min(int(self.calibration_moves), max(10, int(self.max_moves) // 20)))


@dataclass
class _Move:
    """Steps (item, old week, new week) of one move and what its evaluation found."""

    steps: list[tuple[int, int, int]]
    delta: float = 0.0
    data: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Annealing core
# ---------------------------------------------------------------------------


def anneal(problem: Any, settings: AnnealingSettings, *, label: str = "") -> dict[str, Any]:
    """Minimise ``problem`` with simulated annealing and leave it at the best plan.

    The problem provides ``propose(rng)``, ``delta(move)`` (effective change,
    infinite if the plan cannot be dispatched), ``accept(move)``, ``score()``,
    ``score_after(move)``, ``is_better(a, b)``, ``objective()`` (primary,
    secondary), ``snapshot()`` and ``restore(snapshot)``.

    The best plan is copied only when the search leaves it, judged by the
    score after the move: a TMS move can count as neutral (equal cost, lower
    loss) while its cost rises within the tolerance, and such moves add up.
    """
    started = time.perf_counter()
    limit = float(settings.time_limit_s or 0.0)
    deadline = started + limit if limit > 0.0 else math.inf
    rng = random.Random(int(settings.seed))
    start_objective = problem.objective()

    increases: list[float] = []
    calibration = 0
    for _ in range(settings.calibration_budget()):
        if time.perf_counter() > deadline:
            break
        move = problem.propose(rng)
        if move is None:
            continue
        calibration += 1
        delta = problem.delta(move)
        if math.isfinite(delta) and delta > 0.0:
            increases.append(delta)
    if increases:
        initial_temperature = -statistics.fmean(increases) / math.log(float(settings.initial_acceptance))
    else:
        # Only improving or neutral moves were drawn: start almost greedy.
        initial_temperature = 1.0e-9 * max(1.0, abs(float(start_objective[0])))
    final_temperature = initial_temperature * float(settings.min_temperature_ratio)
    per_level = settings.moves_per_level()
    prefix = f"{label}: " if label else ""
    _log(
        f"{prefix}Annealing: T0={initial_temperature:.6g} from {len(increases)} worsening of {calibration} sampled moves, "
        f"moves per level={per_level}, budget={settings.max_moves}, seed={settings.seed}"
    )

    temperature = initial_temperature
    best_score = problem.score()
    best_snapshot = None  # None: the current plan is as good as the best one
    trace: list[dict[str, Any]] = []
    proposals = accepted_total = improvements = level = quiet = 0
    stop_reason = "budget"
    last_log = started
    while True:
        if proposals >= int(settings.max_moves):
            stop_reason = "budget"
            break
        if temperature < final_temperature:
            stop_reason = "temperature"
            break
        if quiet >= int(settings.frozen_levels):
            stop_reason = "frozen"
            break
        if time.perf_counter() > deadline:
            stop_reason = "time"
            break
        level += 1
        accepted = 0
        for _ in range(per_level):
            if proposals >= int(settings.max_moves) or time.perf_counter() > deadline:
                break
            proposals += 1
            move = problem.propose(rng)
            if move is None:
                continue
            delta = problem.delta(move)
            if not math.isfinite(delta):
                continue
            if delta > 0.0 and rng.random() >= math.exp(-delta / temperature):
                continue
            score = problem.score_after(move)
            if best_snapshot is None and problem.is_better(best_score, score):
                # Leaving the best plan: keep a copy to return to.
                best_snapshot = problem.snapshot()
            problem.accept(move)
            accepted += 1
            if problem.is_better(score, best_score):
                best_score = score
                best_snapshot = None
                improvements += 1
        accepted_total += accepted
        quiet = quiet + 1 if accepted == 0 else 0
        current = problem.objective()
        best = best_score if isinstance(best_score, tuple) else (best_score, math.nan)
        trace.append(
            {
                "level": level,
                "temperature": temperature,
                "proposals": proposals,
                "accepted_in_level": accepted,
                "objective": current[0],
                "best_objective": best[0],
                "secondary": current[1],
                "best_secondary": best[1],
                "elapsed_s": time.perf_counter() - started,
            }
        )
        if time.perf_counter() - last_log > 60.0:
            last_log = time.perf_counter()
            _log(
                f"{prefix}level {level}: T={temperature:.4g}, proposals={proposals}, accepted={accepted_total}, "
                f"objective={current[0]:.6g}, best={best[0]:.6g}"
            )
        temperature *= float(settings.cooling)
    if best_snapshot is not None:
        problem.restore(best_snapshot)
    final_objective = problem.objective()
    stats = {
        "sa_seed": int(settings.seed),
        "sa_max_moves": int(settings.max_moves),
        "sa_moves_per_level": int(per_level),
        "sa_cooling": float(settings.cooling),
        "sa_initial_acceptance": float(settings.initial_acceptance),
        "sa_initial_temperature": float(initial_temperature),
        "sa_final_temperature": float(temperature),
        "sa_levels": int(level),
        "sa_calibration_moves": int(calibration),
        "sa_proposals": int(proposals),
        "sa_accepted": int(accepted_total),
        "sa_improvements": int(improvements),
        "sa_stop_reason": stop_reason,
        "sa_start_objective": float(start_objective[0]),
        "sa_best_objective": float(final_objective[0]),
        "sa_start_secondary": float(start_objective[1]),
        "sa_best_secondary": float(final_objective[1]),
        "sa_runtime_s": time.perf_counter() - started,
    }
    _log(
        f"{prefix}Annealing finished ({stop_reason}): objective {start_objective[0]:.6g} -> {final_objective[0]:.6g}, "
        f"levels={level}, proposals={proposals}, accepted={accepted_total}, runtime={stats['sa_runtime_s']:.1f}s"
    )
    return {"stats": stats, "trace": pd.DataFrame(trace, columns=TRACE_COLUMNS)}


# ---------------------------------------------------------------------------
# GMS: thermal revision plan
# ---------------------------------------------------------------------------


class ThermalPlan:
    """Start week of every unit revision and the counts the model rules need.

    One ticket per unit (as in the heuristic). Static rules fix the feasible
    start weeks of a ticket: the revision ends within the year, and units of
    winter-protected groups avoid the winter weeks of their country. The
    country limit on parallel revisions is checked per move.

    Without ``y_group_std`` the plan starts at random: units are placed one
    after the other, in random order, each in a random feasible start week
    whose revision weeks lie, as far as possible, in ``preferred_weeks`` of its
    country (the low-load weeks, see ``low_load_weeks``).
    """

    def __init__(
        self,
        ctx: dict[str, Any],
        y_group_std: dict[tuple[str, int], float] | None,
        *,
        rng: random.Random | None = None,
        preferred_weeks: dict[str, set[int]] | None = None,
    ):
        if bool(ctx.get("long_revision_enabled", False)):
            raise ValueError(
                "Simulated annealing moves standard revisions only; disable long revisions (--no-long-revisions)."
            )
        self.num_weeks = int(ctx["num_weeks"])
        self.tickets = _build_thermal_tickets(ctx)
        self.group = [t.group for t in self.tickets]
        self.country = [t.country for t in self.tickets]
        self.cap = [float(t.cap) for t in self.tickets]
        self.duration = [int(t.dur_std) for t in self.tickets]
        winter = ctx.get("winter_weeks_by_country", {})
        self.valid: list[list[int]] = []
        for t in self.tickets:
            winter_set = set(winter.get(t.country, set())) if t.winter_protected else set()
            self.valid.append(
                [
                    w for w in range(self.num_weeks - int(t.dur_std) + 1)
                    if _chp_revision_start_allowed(start_week=w, duration_weeks=int(t.dur_std), winter_weeks=winter_set)
                ]
            )
        self.valid_set = [set(v) for v in self.valid]
        self.max_rev = {
            str(c): int(ctx["max_rev_plants"].get(c, DEFAULT_MAX_PARALLEL_REVISIONS)) for c in ctx["countries"]
        }
        self.start = [0] * len(self.tickets)
        self.out: dict[tuple[str, int], int] = defaultdict(int)
        self.active: dict[tuple[str, int], int] = defaultdict(int)
        if y_group_std is None:
            self._random_start(rng or random.Random(1), preferred_weeks or {})
        else:
            self._assign_start(y_group_std)
        over = [key for key, n in self.out.items() if n > self.max_rev.get(key[0], DEFAULT_MAX_PARALLEL_REVISIONS)]
        if over:
            _log(f"Warning: the start plan exceeds the parallel-revision limit in {len(over)} country-weeks.")
        self.movable = [i for i, starts in enumerate(self.valid) if len(starts) > 1]
        by_country: dict[str, list[int]] = defaultdict(list)
        for index in self.movable:
            by_country[self.country[index]].append(index)
        self.country_tickets = dict(by_country)

    def _random_start(self, rng: random.Random, preferred: dict[str, set[int]]) -> None:
        order = list(range(len(self.tickets)))
        rng.shuffle(order)
        for index in order:
            country = self.country[index]
            limit = self.max_rev.get(country, DEFAULT_MAX_PARALLEL_REVISIONS)
            fits = [
                s for s in self.valid[index] if all(self.out[(country, w)] + 1 <= limit for w in self.weeks(index, s))
            ]
            if not fits:
                raise ValueError(
                    f"No feasible start week for the revision {self.tickets[index].ticket_id} in the random start plan."
                )
            low = preferred.get(country, set())
            in_low = {s: sum(w in low for w in self.weeks(index, s)) for s in fits}
            best = max(in_low.values())
            self.start[index] = rng.choice([s for s in fits if in_low[s] == best])
            self._count(index, self.start[index], +1)

    def _assign_start(self, y_group_std: dict[tuple[str, int], float]) -> None:
        by_group: dict[str, list[int]] = defaultdict(list)
        for index, ticket in enumerate(self.tickets):
            by_group[ticket.group].append(index)
        starts_by_group: dict[str, list[int]] = defaultdict(list)
        for (group, week), starts in y_group_std.items():
            starts_by_group[str(group)].extend([int(week)] * int(round(float(starts))))
        for group, indices in by_group.items():
            starts = sorted(starts_by_group.get(group, []))
            if len(starts) != len(indices):
                raise ValueError(
                    f"Start plan has {len(starts)} revisions for group {group!r}; the model needs {len(indices)}."
                )
            for index, week in zip(indices, starts):
                if week not in self.valid_set[index]:
                    raise ValueError(
                        f"Start plan places a revision of group {group!r} in week {week + 1}, which breaks the "
                        "horizon or the winter rule."
                    )
                self.start[index] = int(week)
        for index in range(len(self.tickets)):
            self._count(index, self.start[index], +1)

    def weeks(self, index: int, start: int) -> range:
        return range(int(start), int(start) + self.duration[index])

    def _count(self, index: int, start: int, sign: int) -> None:
        for week in self.weeks(index, start):
            self.out[(self.country[index], week)] += sign
            self.active[(self.group[index], week)] += sign

    def set_start(self, index: int, start: int) -> None:
        self._count(index, self.start[index], -1)
        self.start[index] = int(start)
        self._count(index, self.start[index], +1)

    def apply(self, steps: list[tuple[int, int, int]]) -> None:
        for index, _old, new in steps:
            self.set_start(index, new)

    def revert(self, steps: list[tuple[int, int, int]]) -> None:
        for index, old, _new in reversed(steps):
            self.set_start(index, old)

    def _within_country_limit(self, country: str, change: dict[int, int]) -> bool:
        limit = self.max_rev.get(country, DEFAULT_MAX_PARALLEL_REVISIONS)
        return all(self.out[(country, w)] + n <= limit for w, n in change.items() if n > 0)

    def shift_allowed(self, index: int, new: int) -> bool:
        old = self.start[index]
        if new == old or new not in self.valid_set[index]:
            return False
        change: dict[int, int] = defaultdict(int)
        for week in self.weeks(index, old):
            change[week] -= 1
        for week in self.weeks(index, new):
            change[week] += 1
        return self._within_country_limit(self.country[index], change)

    def swap_allowed(self, i: int, j: int) -> bool:
        if self.country[i] != self.country[j] or self.group[i] == self.group[j]:
            return False
        si, sj = self.start[i], self.start[j]
        if si == sj or sj not in self.valid_set[i] or si not in self.valid_set[j]:
            return False
        change: dict[int, int] = defaultdict(int)
        for index, old, new in ((i, si, sj), (j, sj, si)):
            for week in self.weeks(index, old):
                change[week] -= 1
            for week in self.weeks(index, new):
                change[week] += 1
        return self._within_country_limit(self.country[i], change)

    def snapshot(self) -> list[int]:
        return list(self.start)

    def restore(self, starts: list[int]) -> None:
        for index, week in enumerate(starts):
            if self.start[index] != week:
                self.set_start(index, week)

    def group_units(self, ctx: dict[str, Any], week: int) -> dict[str, float]:
        """Available units per group in one week."""
        return {str(g): float(ctx["n_units"][g]) - float(self.active.get((str(g), int(week)), 0)) for g in ctx["groups"]}

    def fixed_state(self, ctx: dict[str, Any], template: dict[str, dict[Any, float]] | None = None) -> dict[str, dict[Any, float]]:
        """Thermal part of a fixed master state (standard revisions only) for the compact evaluation."""
        weeks = [int(w) for w in ctx["weeks"]]
        groups = [str(g) for g in ctx["groups"]]
        y_group_std = {(g, w): 0.0 for g in groups for w in weeks}
        for index, ticket in enumerate(self.tickets):
            y_group_std[(ticket.group, self.start[index])] += 1.0
        return {
            "a_group": {(g, w): float(ctx["n_units"][g]) - float(self.active.get((g, w), 0)) for g in groups for w in weeks},
            "y_group_std": y_group_std,
            "y_group_long": {key: 0.0 for key in (template or {}).get("y_group_long", y_group_std)},
            "n_long": {key: 0.0 for key in (template or {}).get("n_long", groups)},
        }


class _ThermalProblem:
    """Moves of the thermal plan; subclasses price them."""

    def __init__(self, plan: ThermalPlan, settings: AnnealingSettings):
        self.plan = plan
        self.settings = settings
        # Units the moves draw from: all movable units, or one country's.
        self.candidates = plan.movable

    def propose(self, rng: random.Random) -> _Move | None:
        plan = self.plan
        if not self.candidates:
            return None
        for _ in range(MAX_PROPOSAL_ATTEMPTS):
            index = rng.choice(self.candidates)
            if rng.random() < float(self.settings.swap_share):
                partner = rng.choice(plan.country_tickets[plan.country[index]])
                if plan.swap_allowed(index, partner):
                    si, sj = plan.start[index], plan.start[partner]
                    return _Move(steps=[(index, si, sj), (partner, sj, si)])
                continue
            old = plan.start[index]
            if rng.random() < float(self.settings.small_shift_share):
                step = rng.randint(1, int(self.settings.max_shift_weeks))
                new = old + step if rng.random() < 0.5 else old - step
            else:
                new = rng.choice(plan.valid[index])
            if plan.shift_allowed(index, new):
                return _Move(steps=[(index, old, new)])
        return None

    def affected_weeks(self, move: _Move) -> list[int]:
        weeks: set[int] = set()
        for index, old, new in move.steps:
            weeks.update(self.plan.weeks(index, old))
            weeks.update(self.plan.weeks(index, new))
        return sorted(weeks)

    @staticmethod
    def is_better(a: float, b: float) -> bool:
        return float(a) < float(b) - 1.0e-12 * max(1.0, abs(float(b)))

    def score_after(self, move: _Move) -> float:
        return self.value + move.delta


def worst_case_residual_load(ctx: dict[str, Any], years: list[int]) -> dict[tuple[str, int], float]:
    """Largest peak demand minus smallest renewable infeed over the weather years, per country and week.

    As in EU-Flex and the ENTSO-E methodology, each country stands alone (no
    interconnection). Renewables are wind and solar, run-of-river and other
    renewables. Model power units.
    """
    selected = {int(y) for y in years}
    load: dict[tuple[int, str, int], float] = defaultdict(float)
    renewables: dict[tuple[int, str, int], float] = defaultdict(float)
    for (y, c, _n, w), value in ctx["peak_load_cn_bus"].items():
        if int(y) in selected:
            load[(int(y), str(c), int(w))] += float(value)
    for key in ("res_avail_cn_bus", "hydro_ror_cn_bus", "other_res_cn_bus"):
        for (y, c, _n, w), value in (ctx.get(key) or {}).items():
            if int(y) in selected:
                renewables[(int(y), str(c), int(w))] += float(value)
    out = {}
    for c in ctx["countries"]:
        for w in ctx["weeks"]:
            demand = max(load.get((y, str(c), int(w)), 0.0) for y in selected)
            infeed = min(renewables.get((y, str(c), int(w)), 0.0) for y in selected)
            out[(str(c), int(w))] = demand - infeed
    return out


def available_thermal(ctx: dict[str, Any], plan: ThermalPlan) -> dict[tuple[str, int], float]:
    """Available thermal capacity per country and week (model power units)."""
    out = {(str(c), int(w)): 0.0 for c in ctx["countries"] for w in ctx["weeks"]}
    for g in ctx["groups"]:
        country = str(ctx["group_country"][g])
        for w in ctx["weeks"]:
            units = float(ctx["n_units"][g]) - float(plan.active.get((str(g), int(w)), 0))
            out[(country, int(w))] += float(ctx["cap_unit_mw"][g]) * units
    return out


class MarginProblem(_ThermalProblem):
    """Variant A: sum over countries and weeks of the squared capacity margin (model power units).

    Anneal it with ``anneal_by_country``: a move changes one country's margins
    only, so the countries are independent problems of very different scale.
    """

    def __init__(self, ctx: dict[str, Any], plan: ThermalPlan, settings: AnnealingSettings, *, years: list[int]):
        super().__init__(plan, settings)
        self.residual_load = worst_case_residual_load(ctx, years)
        thermal = available_thermal(ctx, plan)
        self.margin = {key: thermal[key] - self.residual_load[key] for key in thermal}
        self.value = self._total()

    def _total(self) -> float:
        return sum(m * m for m in self.margin.values())

    def _changes(self, move: _Move) -> dict[tuple[str, int], float]:
        changes: dict[tuple[str, int], float] = defaultdict(float)
        for index, old, new in move.steps:
            country, cap = self.plan.country[index], self.plan.cap[index]
            for week in self.plan.weeks(index, old):
                changes[(country, week)] += cap
            for week in self.plan.weeks(index, new):
                changes[(country, week)] -= cap
        return changes

    def delta(self, move: _Move) -> float:
        changes = self._changes(move)
        total = 0.0
        for key, change in changes.items():
            if change:
                margin = self.margin[key]
                total += (margin + change) ** 2 - margin**2
        move.data["changes"] = changes
        move.delta = total
        return total

    def accept(self, move: _Move) -> None:
        self.plan.apply(move.steps)
        for key, change in move.data["changes"].items():
            self.margin[key] += change
        self.value += move.delta

    def score(self) -> float:
        return self.value

    def objective(self) -> tuple[float, float]:
        return self.value, math.nan

    def snapshot(self) -> Any:
        return self.plan.snapshot()

    def restore(self, snapshot: Any) -> None:
        before = self.plan.snapshot()
        for index, week in enumerate(snapshot):
            if before[index] != week:
                country, cap = self.plan.country[index], self.plan.cap[index]
                for w in self.plan.weeks(index, before[index]):
                    self.margin[(country, w)] += cap
                for w in self.plan.weeks(index, week):
                    self.margin[(country, w)] -= cap
        self.plan.restore(snapshot)
        self.value = self._total()


def anneal_by_country(problem: MarginProblem, settings: AnnealingSettings) -> dict[str, Any]:
    """Variant A country by country, each with a temperature schedule of its own.

    The margin objective separates by country: a move changes one country's
    margins, and the rules are national. Annealing the countries one after the
    other solves the same problem, with each temperature calibrated on the
    country's own moves, so that no temperature has to fit countries of very
    different size. (On the actual-2025 k128 test case, one common temperature
    gave the same margins.) The move budget is shared out by movable units, at
    least ``MIN_COUNTRY_MOVES`` per country; the time limit covers all.
    """
    plan = problem.plan
    started = time.perf_counter()
    limit = float(settings.time_limit_s or 0.0)
    countries = sorted(plan.country_tickets)
    movable = max(1, sum(len(plan.country_tickets[c]) for c in countries))
    start_objective = problem.objective()
    results, traces = [], []
    for country in countries:
        tickets = plan.country_tickets[country]
        budget = max(MIN_COUNTRY_MOVES, round(int(settings.max_moves) * len(tickets) / movable))
        remaining = max(1.0e-3, limit - (time.perf_counter() - started)) if limit > 0.0 else None
        problem.candidates = tickets
        result = anneal(problem, replace(settings, max_moves=budget, time_limit_s=remaining), label=country)
        results.append(result["stats"])
        trace = result["trace"]
        trace.insert(0, "country", country)
        traces.append(trace)
    problem.candidates = plan.movable
    final_objective = problem.objective()

    def total(key: str) -> int:
        return int(sum(r[key] for r in results))

    reasons = Counter(r["sa_stop_reason"] for r in results)
    stats = {
        "sa_seed": int(settings.seed),
        "sa_max_moves": int(settings.max_moves),
        "sa_moves_per_level": math.nan,
        "sa_cooling": float(settings.cooling),
        "sa_initial_acceptance": float(settings.initial_acceptance),
        "sa_initial_temperature": math.nan,
        "sa_final_temperature": math.nan,
        "sa_levels": total("sa_levels"),
        "sa_calibration_moves": total("sa_calibration_moves"),
        "sa_proposals": total("sa_proposals"),
        "sa_accepted": total("sa_accepted"),
        "sa_improvements": total("sa_improvements"),
        "sa_stop_reason": ";".join(f"{reason}:{n}" for reason, n in sorted(reasons.items())),
        "sa_start_objective": float(start_objective[0]),
        "sa_best_objective": float(final_objective[0]),
        "sa_start_secondary": math.nan,
        "sa_best_secondary": math.nan,
        "sa_runtime_s": time.perf_counter() - started,
        "sa_countries": len(countries),
    }
    _log(
        f"Margin annealing over {len(countries)} countries: objective {start_objective[0]:.6g} -> "
        f"{final_objective[0]:.6g}, proposals={stats['sa_proposals']}, stops={stats['sa_stop_reason']}, "
        f"runtime={stats['sa_runtime_s']:.1f}s"
    )
    trace = pd.concat(traces, ignore_index=True) if traces else pd.DataFrame(columns=["country", *TRACE_COLUMNS])
    return {"stats": stats, "trace": trace}


class ThermalCostProblem(_ThermalProblem):
    """Variant B for GMS: weighted system cost of the weekly dispatch, line plan fixed."""

    def __init__(
        self,
        ctx: dict[str, Any],
        plan: ThermalPlan,
        settings: AnnealingSettings,
        *,
        evaluator: _WeeklyEvaluator,
        line_capacity: dict[int, tuple[dict[str, float], dict[str, float]]],
        weights: dict[int, float],
    ):
        super().__init__(plan, settings)
        self.ctx = ctx
        self.evaluator = evaluator
        self.line_capacity = line_capacity
        self.weights = weights
        weeks = sorted(int(w) for w in ctx["weeks"])
        self.cost = evaluator.evaluate({w: self._state(w) for w in weeks})
        failed = [key for key, value in self.cost.items() if not math.isfinite(value[0])]
        if failed:
            raise RuntimeError(f"Weekly dispatch of the start plan failed for {failed[:5]}.")
        self.value = sum(self.weights[y] * value[0] for (y, _w), value in self.cost.items())

    def _state(self, week: int) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        ac, dc = self.line_capacity[int(week)]
        return ac, dc, self.plan.group_units(self.ctx, week)

    def delta(self, move: _Move) -> float:
        weeks = self.affected_weeks(move)
        self.plan.apply(move.steps)
        states = {w: self._state(w) for w in weeks}
        self.plan.revert(move.steps)
        trial = self.evaluator.evaluate(states)
        if any(not math.isfinite(value[0]) for value in trial.values()):
            move.delta = math.inf
            return math.inf
        move.data["trial"] = trial
        move.delta = sum(self.weights[y] * (value[0] - self.cost[(y, w)][0]) for (y, w), value in trial.items())
        return move.delta

    def accept(self, move: _Move) -> None:
        self.plan.apply(move.steps)
        self.cost.update(move.data["trial"])
        self.value += move.delta

    def score(self) -> float:
        return self.value

    def objective(self) -> tuple[float, float]:
        return self.value, math.nan

    def snapshot(self) -> Any:
        return self.plan.snapshot(), dict(self.cost), self.value

    def restore(self, snapshot: Any) -> None:
        starts, cost, value = snapshot
        self.plan.restore(starts)
        self.cost = dict(cost)
        self.value = value


# ---------------------------------------------------------------------------
# TMS: line outage plan
# ---------------------------------------------------------------------------


def low_load_weeks(
    ctx: dict[str, Any], residual_load: dict[tuple[str, int], float], share: float = None
) -> dict[str, set[int]]:
    """The weeks of each country with the lowest worst-case residual load (``share`` of the year).

    EU-Flex starts its search from maintenance "randomly distributed in the
    summer months, when scarcity risks are generally lowest". The model's
    maintenance year need not start in January, so the low-load half of the
    year is taken from the data instead of the calendar.
    """
    share = LOW_LOAD_SHARE if share is None else float(share)
    weeks = sorted(int(w) for w in ctx["weeks"])
    count = max(1, math.ceil(share * len(weeks)))
    return {
        str(c): set(sorted(weeks, key=lambda w: (residual_load[(str(c), w)], w))[:count]) for c in ctx["countries"]
    }


def line_region_residual_load(
    ctx: dict[str, Any], residual_load: dict[tuple[str, int], float]
) -> dict[tuple[str, int], float]:
    """Worst-case residual load of the regions that lines belong to.

    A line belongs to the regions of its end buses (``bus_country``). These are
    countries or bidding zones of several countries, such as DE-LU (``A2``); a
    zone gets the sum of its countries' residual load.
    """
    out = dict(residual_load)
    weeks = [int(w) for w in ctx["weeks"]]
    for zone, sources in (ctx.get("balance_zone_sources") or {}).items():
        zone = str(zone).strip().upper()
        members = [str(s) for s in sources if (str(s), weeks[0]) in residual_load]
        if members and (zone, weeks[0]) not in out:
            for w in weeks:
                out[(zone, w)] = sum(residual_load[(s, w)] for s in members)
    return out


def normalised_stress(ctx: dict[str, Any], residual_load: dict[tuple[str, int], float]) -> dict[tuple[str, int], float]:
    """Worst-case residual load of each region and week over its largest weekly value (0 if never positive)."""
    by_region: dict[str, dict[int, float]] = defaultdict(dict)
    for (region, week), value in residual_load.items():
        by_region[str(region)][int(week)] = float(value)
    out = {}
    for region, values in by_region.items():
        peak = max(values.values())
        for week, value in values.items():
            out[(region, week)] = value / peak if peak > 0.0 else 0.0
    return out


def random_line_start(
    ctx: dict[str, Any], *, residual_load: dict[tuple[str, int], float], rng: random.Random, share: float = None
) -> dict[str, dict[tuple[str, int], float]]:
    """Random feasible line plan in the low-stress weeks of each element's countries (the EU-Flex start for lines).

    Outages are placed one after the other in random order, each in a random
    week that keeps the line rules (element, country and border limits, the
    converter coupling) and lies, as far as possible, in the weeks of lowest
    summed stress of the element's countries.
    """
    share = LOW_LOAD_SHARE if share is None else float(share)
    weeks = sorted(int(w) for w in ctx["weeks"])
    count = max(1, math.ceil(share * len(weeks)))
    stress = normalised_stress(ctx, line_region_residual_load(ctx, residual_load))
    tickets = _build_line_tickets(ctx)
    low_by_region = {}
    for countries in {ticket.countries for ticket in tickets}:
        ranked = sorted(weeks, key=lambda w: (sum(stress.get((c, w), 0.0) for c in countries), w))
        low_by_region[countries] = set(ranked[:count])
    for attempt in range(1, MAX_LINE_START_ATTEMPTS + 1):
        rng.shuffle(tickets)
        if attempt > 1:
            # Border outages need free slots at both ends. Reserve them before domestic outages.
            # Stable sorting keeps the seeded, random tie order within each priority class.
            tickets.sort(key=lambda ticket: (-len(ticket.countries), -ticket.duration_weeks))
        counts, blocked = _draw_line_start(ctx, tickets, weeks, low_by_region, rng)
        if blocked is None:
            _log(f"Random line start placed all {len(tickets)} outages on draw {attempt}.")
            return counts
        _log(f"Random line start draw {attempt} blocked at {blocked.ticket_id}.")
    raise ValueError(f"No feasible week for the outage {blocked.ticket_id} after {MAX_LINE_START_ATTEMPTS} random starts.")


def _draw_line_start(
    ctx: dict[str, Any], tickets: list[LineTicket], weeks: list[int],
    low_by_region: dict[tuple[str, ...], set[int]], rng: random.Random,
) -> tuple[dict[str, dict[tuple[str, int], float]], LineTicket | None]:
    """Try one ordering from an empty calendar. Discard the partial plan on a dead end."""
    counts = _empty_line_counts(ctx)
    country_counts = _line_country_counts(ctx, m_corr=counts["m_corr"], m_dc=counts["m_dc"])
    for ticket in tickets:
        low = low_by_region[ticket.countries]
        fits = [
            w for w in weeks
            if _can_place_line_ticket(
                ctx, ticket=ticket, week=w, m_corr=counts["m_corr"], m_dc=counts["m_dc"], country_counts=country_counts
            )
        ]
        if not fits:
            return counts, ticket
        in_low = {w: sum(a in low for a in _line_ticket_active_weeks(ctx, ticket, w)) for w in fits}
        best = max(in_low.values())
        week = rng.choice([w for w in fits if in_low[w] == best])
        _apply_line_move(
            ctx, ticket=ticket, old_week=None, new_week=week, m_corr=counts["m_corr"], s_corr=counts["s_corr"],
            m_dc=counts["m_dc"], s_dc=counts["s_dc"], country_counts=country_counts,
        )
    return counts, None


class _LineMoves:
    """Shift moves of single outages (AC circuit or DC pole) that keep the line rules."""

    def __init__(self, ctx: dict[str, Any], settings: AnnealingSettings, *, counts: dict[str, dict[tuple[str, int], float]]):
        self.ctx = ctx
        self.settings = settings
        self.counts = counts
        self.country_counts = _line_country_counts(ctx, m_corr=counts["m_corr"], m_dc=counts["m_dc"])
        self.weeks = sorted(int(w) for w in ctx["weeks"])
        self.week_set = set(self.weeks)
        self.outages = _scheduled_outages(ctx, counts)
        self.tickets: dict[tuple[str, str], Any] = {}

    def _ticket(self, element_type: str, element: str):
        key = (element_type, element)
        if key not in self.tickets:
            self.tickets[key] = _line_ticket_for_move(self.ctx, element_type, element)
        return self.tickets[key]

    def _move(self, ticket, old_week: int | None, new_week: int | None) -> None:
        _apply_line_move(
            self.ctx, ticket=ticket, old_week=old_week, new_week=new_week, m_corr=self.counts["m_corr"],
            s_corr=self.counts["s_corr"], m_dc=self.counts["m_dc"], s_dc=self.counts["s_dc"],
            country_counts=self.country_counts,
        )

    def _capacities(self, week: int) -> tuple[dict[str, float], dict[str, float]]:
        return _week_capacities(
            self.ctx, week=week, a_group=self.a_group, m_corr=self.counts["m_corr"], m_dc=self.counts["m_dc"]
        )

    def propose(self, rng: random.Random) -> _Move | None:
        if not self.outages:
            return None
        for _ in range(MAX_PROPOSAL_ATTEMPTS):
            index = rng.randrange(len(self.outages))
            element_type, element, old = self.outages[index]
            if rng.random() < float(self.settings.small_shift_share):
                step = rng.randint(1, int(self.settings.max_shift_weeks))
                new = old + step if rng.random() < 0.5 else old - step
            else:
                new = rng.choice(self.weeks)
            if new == old or new not in self.week_set:
                continue
            ticket = self._ticket(element_type, element)
            self._move(ticket, old, None)
            allowed = _can_place_line_ticket(
                self.ctx, ticket=ticket, week=new, m_corr=self.counts["m_corr"], m_dc=self.counts["m_dc"],
                country_counts=self.country_counts,
            )
            self._move(ticket, None, old)
            if allowed:
                return _Move(steps=[(index, old, new)], data={"ticket": ticket})
        return None

    def _snapshot_lines(self) -> tuple[list, dict, dict]:
        return list(self.outages), {key: dict(values) for key, values in self.counts.items()}, dict(self.country_counts)

    def _restore_lines(self, outages: list, counts: dict, country_counts: dict) -> None:
        self.outages = list(outages)
        for key, values in counts.items():
            self.counts[key].clear()
            self.counts[key].update(values)
        self.country_counts.clear()
        self.country_counts.update(country_counts)


class LineBalanceProblem(_LineMoves):
    """TMS without dispatch: outaged line capacity of each country against its residual-load stress.

    For a country and week, ``level = outaged share of the country's line
    capacity + stress``, where the stress is the worst-case residual load over
    its largest weekly value. Countries are the regions of the end buses, so a
    bidding zone of several countries counts as one (``line_region_residual_load``).
    The objective is the sum of squared levels, the
    analogue of variant A for lines: with the outages fixed in number it
    levels the outaged share against the stress, so outages go to low-stress
    weeks and spread out. A cross-border element counts for both countries.
    This is an own setting; EU-Flex does not plan transmission maintenance.
    """

    def __init__(
        self,
        ctx: dict[str, Any],
        settings: AnnealingSettings,
        *,
        counts: dict[str, dict[tuple[str, int], float]],
        residual_load: dict[tuple[str, int], float],
    ):
        super().__init__(ctx, settings, counts=counts)
        installed: dict[str, float] = defaultdict(float)
        elements = [("ac", str(l)) for l in ctx["ac_corr"]] + [
            ("dc", str(k)) for k in ctx["dc_links"] if ctx.get("dc_branch_type", {}).get(str(k), "link") != "converter"
        ]
        for element_type, element in elements:
            ticket = self._ticket(element_type, element)
            for c in ticket.countries:
                installed[str(c)] += float(ticket.cap_single) * int(ticket.n_parallel)
        self.installed = dict(installed)
        stress = normalised_stress(ctx, line_region_residual_load(ctx, residual_load))
        self.level = {
            (c, w): stress.get((c, w), 0.0) for c in self.installed if self.installed[c] > 0.0 for w in self.weeks
        }
        for element_type, element, start in self.outages:
            for key, change in self._shares(self._ticket(element_type, element), None, start).items():
                self.level[key] += change
        self.value = self._total()

    def _total(self) -> float:
        return sum(v * v for v in self.level.values())

    def _shares(self, ticket, old: int | None, new: int | None) -> dict[tuple[str, int], float]:
        changes: dict[tuple[str, int], float] = defaultdict(float)
        for c in ticket.countries:
            capacity = self.installed.get(str(c), 0.0)
            if capacity <= 0.0:
                continue
            share = float(ticket.cap_single) / capacity
            if old is not None:
                for w in _line_ticket_active_weeks(self.ctx, ticket, old):
                    changes[(str(c), w)] -= share
            if new is not None:
                for w in _line_ticket_active_weeks(self.ctx, ticket, new):
                    changes[(str(c), w)] += share
        return changes

    def delta(self, move: _Move) -> float:
        _index, old, new = move.steps[0]
        changes = self._shares(move.data["ticket"], old, new)
        move.data["changes"] = changes
        move.delta = sum((self.level[key] + change) ** 2 - self.level[key] ** 2 for key, change in changes.items())
        return move.delta

    def accept(self, move: _Move) -> None:
        index, old, new = move.steps[0]
        element_type, element, _ = self.outages[index]
        self._move(move.data["ticket"], old, new)
        self.outages[index] = (element_type, element, new)
        for key, change in move.data["changes"].items():
            self.level[key] += change
        self.value += move.delta

    def score(self) -> float:
        return self.value

    def score_after(self, move: _Move) -> float:
        return self.value + move.delta

    @staticmethod
    def is_better(a: float, b: float) -> bool:
        return float(a) < float(b) - 1.0e-12 * max(1.0, abs(float(b)))

    def objective(self) -> tuple[float, float]:
        return self.value, math.nan

    def snapshot(self) -> Any:
        return (*self._snapshot_lines(), dict(self.level), self.value)

    def restore(self, snapshot: Any) -> None:
        outages, counts, country_counts, level, value = snapshot
        self._restore_lines(outages, counts, country_counts)
        self.level = dict(level)
        self.value = value


class LineCostProblem(_LineMoves):
    """Variant B for TMS: system cost first, loss cost of the outages at equal cost.

    The effective change of a move is its cost change, or its loss-cost change
    if the cost changes by no more than the relative tolerance (the rule of the
    local search).
    """

    def __init__(
        self,
        ctx: dict[str, Any],
        settings: AnnealingSettings,
        *,
        a_group: dict[tuple[str, int], float],
        counts: dict[str, dict[tuple[str, int], float]],
        evaluator: _WeeklyEvaluator,
        loss: dict[tuple[str, str, int], float],
        cost: dict[tuple[int, int], tuple[float, float]],
        weights: dict[int, float],
        cost_rel_tol: float,
    ):
        super().__init__(ctx, settings, counts=counts)
        self.a_group = a_group
        self.evaluator = evaluator
        self.loss = loss
        self.cost = cost
        self.weights = weights
        self.cost_rel_tol = float(cost_rel_tol)
        self.cost_total = sum(self.weights[y] * value[0] for (y, _w), value in cost.items())
        self.loss_total = sum(self.loss.get(outage, 0.0) for outage in self.outages)

    def _capacities(self, week: int) -> tuple[dict[str, float], dict[str, float]]:
        return _week_capacities(
            self.ctx, week=week, a_group=self.a_group, m_corr=self.counts["m_corr"], m_dc=self.counts["m_dc"]
        )

    def delta(self, move: _Move) -> float:
        index, old, new = move.steps[0]
        ticket = move.data["ticket"]
        element_type, element, _ = self.outages[index]
        weeks = sorted(
            set(_line_ticket_active_weeks(self.ctx, ticket, old)) | set(_line_ticket_active_weeks(self.ctx, ticket, new))
        )
        self._move(ticket, old, new)
        states = {w: self._capacities(w) for w in weeks}
        self._move(ticket, new, old)
        trial = self.evaluator.evaluate(states)
        old_cost = sum(self.weights[y] * self.cost[(y, w)][0] for (y, w) in trial)
        new_cost = sum(self.weights[y] * value[0] for (y, _w), value in trial.items())
        if not math.isfinite(new_cost):
            move.delta = math.inf
            return math.inf
        delta_cost = new_cost - old_cost
        delta_loss = self.loss.get((element_type, element, new), 0.0) - self.loss.get((element_type, element, old), 0.0)
        tolerance = self.cost_rel_tol * max(1.0, abs(old_cost))
        move.data.update(trial=trial, delta_cost=delta_cost, delta_loss=delta_loss)
        move.delta = delta_cost if abs(delta_cost) > tolerance else delta_loss
        return move.delta

    def accept(self, move: _Move) -> None:
        index, old, new = move.steps[0]
        element_type, element, _ = self.outages[index]
        self._move(move.data["ticket"], old, new)
        self.outages[index] = (element_type, element, new)
        self.cost.update(move.data["trial"])
        self.cost_total += move.data["delta_cost"]
        self.loss_total += move.data["delta_loss"]

    def score(self) -> tuple[float, float]:
        return self.cost_total, self.loss_total

    def score_after(self, move: _Move) -> tuple[float, float]:
        return self.cost_total + move.data["delta_cost"], self.loss_total + move.data["delta_loss"]

    def is_better(self, a: tuple[float, float], b: tuple[float, float]) -> bool:
        tolerance = self.cost_rel_tol * max(1.0, abs(float(b[0])))
        if float(a[0]) < float(b[0]) - tolerance:
            return True
        return abs(float(a[0]) - float(b[0])) <= tolerance and float(a[1]) < float(b[1]) - 1.0e-12 * max(
            1.0, abs(float(b[1]))
        )

    def objective(self) -> tuple[float, float]:
        return self.cost_total, self.loss_total

    def snapshot(self) -> Any:
        return (*self._snapshot_lines(), dict(self.cost), self.cost_total, self.loss_total)

    def restore(self, snapshot: Any) -> None:
        outages, counts, country_counts, cost, cost_total, loss_total = snapshot
        self._restore_lines(outages, counts, country_counts)
        self.cost = dict(cost)
        self.cost_total = cost_total
        self.loss_total = loss_total


# ---------------------------------------------------------------------------
# Solver entry point
# ---------------------------------------------------------------------------


def _margin_table(
    ctx: dict[str, Any],
    residual_load: dict[tuple[str, int], float],
    start: dict[tuple[str, int], float],
    final: dict[tuple[str, int], float],
) -> pd.DataFrame:
    """Capacity margin per country and week of the start and the final plan, in MW."""
    to_mw = float(ctx.get("power_scale_to_mw", 1.0))
    rows = []
    for (country, week), load in sorted(residual_load.items()):
        rows.append(
            {
                "country": country,
                "week": week + 1,
                "worst_case_residual_load_mw": load * to_mw,
                "available_thermal_mw_start": start[(country, week)] * to_mw,
                "available_thermal_mw_final": final[(country, week)] * to_mw,
                "margin_mw_start": (start[(country, week)] - load) * to_mw,
                "margin_mw_final": (final[(country, week)] - load) * to_mw,
            }
        )
    return pd.DataFrame(rows, columns=MARGIN_COLUMNS)


def solve_single_year_simulated_annealing(
    *,
    DATA: dict,
    output_dir: Path,
    ref_year: int,
    warm_start_heuristic_dir: Path | str | None,
    warm_start_heuristic_suffix: str | None = "_heuristic",
    fix_thermal_maintenance_from_heuristic: bool = False,
    fix_line_maintenance_from_heuristic: bool = False,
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
    primary_obj: str = "ens",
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
    sa_objective: str = "margin",
    sa_seed: int = 1,
    sa_max_moves: int | None = None,
    cost_rel_tol: float = DEFAULT_TMS_LOCAL_SEARCH_COST_REL_TOL,
    output_suffix: str | None = None,
    **_unused: Any,
) -> dict[str, Any]:
    """One stage of a sequential run with simulated annealing, then the standard outputs.

    The stage follows from the fixed plan: fixed lines (or no line maintenance)
    make it the GMS stage, a fixed thermal plan the TMS stage. The warm start
    is the start plan. The search budget is ``sa_max_moves`` and the Gurobi
    time limit. The final plan is evaluated with the compact model over all
    scenarios of the run, as the other stages are.
    """
    _ = seed
    objective = str(sa_objective)
    if objective not in SA_OBJECTIVES:
        raise ValueError(f"sa_objective must be one of {SA_OBJECTIVES}.")
    if warm_start_heuristic_dir is None:
        raise ValueError("Simulated annealing starts from the warm-start plan; give warm_start_heuristic_dir.")
    if bool(fix_thermal_maintenance_from_heuristic) and bool(fix_line_maintenance_from_heuristic):
        raise ValueError("Simulated annealing needs one free stage; both plans are fixed.")
    stage = "tms" if bool(fix_thermal_maintenance_from_heuristic) else "gms"
    if stage == "tms" and not bool(line_maint):
        raise ValueError("The TMS stage schedules line maintenance; line_maint must be true.")
    if stage == "gms" and bool(line_maint) and not bool(fix_line_maintenance_from_heuristic):
        raise ValueError("The GMS stage of simulated annealing needs the line plan fixed.")
    if objective == "margin" and stage == "tms":
        raise ValueError("The margin objective (variant A) plans thermal maintenance only; use it for GMS.")
    if objective == "balance" and stage == "gms":
        raise ValueError("The balance objective plans line maintenance only; use it for TMS.")
    if objective == "system_cost":
        if str(primary_obj) != "system_cost" or (objective_order and list(objective_order) != ["system_cost"]):
            raise ValueError("sa_objective='system_cost' prices plans by system_cost; use the cost objective preset.")
        if str(network_mode) != "opf" or str(flow_formulation or "theta") != "theta":
            raise ValueError("sa_objective='system_cost' supports the OPF theta formulation only.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    objective_order = _validate_objective_keys(include_f2=include_f2, primary_obj=primary_obj, objective_order=objective_order)
    uses_europe_reliability = _objective_uses_europe_reliability(
        primary_obj=primary_obj, objective_order=objective_order, objective_caps=None
    )
    ctx = _prepare_solver_context(
        DATA=DATA, line_maint=line_maint, ntc=ntc, gurobi_parameters=gurobi_parameters, bess_avail=bess_avail,
        winter_weeks=winter_weeks, network_mode=network_mode, flow_formulation=flow_formulation,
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
        build_europe_gross_reserve=uses_europe_reliability,
        require_positive_europe_gross_reserve=bool(uses_europe_reliability),
        voll_eur_mwh=voll_eur_mwh, dsr_activation_cost_eur_mwh=dsr_activation_cost_eur_mwh,
    )
    ctx["weather_weight"] = _normalize_weather_weights(ctx["years"], ctx["weather_weight"])
    ctx["include_f2"] = bool(include_f2)
    _activate_recourse_objective(
        ctx, _recourse_objective_for_keys(primary_obj=primary_obj, objective_order=objective_order, objective_caps=None)
    )
    fixed_state = _fixed_state_from_schedule_outputs(
        ctx=ctx, schedule_dir=Path(warm_start_heuristic_dir), schedule_suffix=str(warm_start_heuristic_suffix or ""),
        line_maint=bool(line_maint),
    )
    time_limit_s = float((gurobi_parameters or {}).get("TIME_LIMIT_S", 0.0) or 0.0)
    settings = AnnealingSettings(
        seed=int(sa_seed),
        max_moves=int(sa_max_moves or DEFAULT_SA_MAX_MOVES[objective]),
        time_limit_s=time_limit_s or None,
    )
    # Adequacy scenarios (the peak block in a load-block run) for the margin and
    # the line balance; the cost variant counts every scenario in both stages.
    scenario_block = {int(k): int(v) for k, v in (DATA.get("scenario_block") or {}).items()}
    adequacy_block = int((DATA.get("load_blocks") or {}).get("adequacy_block", 1))
    peak_years = [int(y) for y in ctx["years"] if scenario_block.get(int(y), adequacy_block) == adequacy_block]
    all_weights = _cost_recourse_weights(ctx) if objective == "system_cost" else {}
    _log(
        f"Simulated annealing started: stage={stage}, objective={objective}, ref_year={ref_year}, "
        f"schedule={warm_start_heuristic_dir}, workers={n_workers}, max_moves={settings.max_moves}, "
        f"time_limit_s={time_limit_s:g}, scenarios={len(ctx['years'])} (peak block {len(peak_years)})"
    )
    suffix = _build_output_suffix(ntc=ntc, line_maint=line_maint, output_suffix=output_suffix)
    extra_tables: list[tuple[str, pd.DataFrame, list[str]]] = []
    if stage == "gms":
        plan = ThermalPlan(ctx, fixed_state["y_group_std"])
        start_thermal = available_thermal(ctx, plan)
        if objective == "margin":
            problem = MarginProblem(ctx, plan, settings, years=peak_years)
            search = anneal_by_country(problem, settings)
        else:
            weeks = sorted(int(w) for w in ctx["weeks"])
            years = [int(y) for y in ctx["years"]]
            line_capacity = {
                w: _week_capacities(
                    ctx, week=w, a_group=fixed_state["a_group"], m_corr=fixed_state["m_corr"], m_dc=fixed_state["m_dc"]
                )
                for w in weeks
            }
            evaluator = _WeeklyEvaluator(
                ctx, ref_year=int(ref_year), a_group=fixed_state["a_group"], n_workers=int(n_workers), years=years
            )
            try:
                problem = ThermalCostProblem(
                    ctx, plan, settings, evaluator=evaluator, line_capacity=line_capacity,
                    weights={y: float(all_weights.get(y, 0.0)) for y in years},
                )
                search = anneal(problem, settings)
            finally:
                evaluator.close()
        fixed_state.update(plan.fixed_state(ctx, fixed_state))
        extra_tables.append(
            (
                f"sa_capacity_margin{suffix}.csv",
                _margin_table(ctx, worst_case_residual_load(ctx, peak_years), start_thermal, available_thermal(ctx, plan)),
                MARGIN_COLUMNS,
            )
        )
    elif objective == "balance":
        counts = {key: dict(fixed_state[key]) for key in ("m_corr", "s_corr", "m_dc", "s_dc")}
        problem = LineBalanceProblem(ctx, settings, counts=counts, residual_load=worst_case_residual_load(ctx, peak_years))
        search = anneal(problem, settings)
        fixed_state.update({key: dict(values) for key, values in problem.counts.items()})
    else:
        counts = {key: dict(fixed_state[key]) for key in ("m_corr", "s_corr", "m_dc", "s_dc")}
        years = [int(y) for y in ctx["years"]]
        weights = {y: float(all_weights.get(y, 0.0)) for y in years}
        evaluator, loss, loss_table, cost = prepare_line_search(
            ctx, ref_year=int(ref_year), a_group=fixed_state["a_group"], counts=counts, data=DATA,
            n_workers=int(n_workers), years=years, weights=weights,
        )
        try:
            problem = LineCostProblem(
                ctx, settings, a_group=fixed_state["a_group"], counts=counts, evaluator=evaluator, loss=loss,
                cost=cost, weights=weights, cost_rel_tol=float(cost_rel_tol),
            )
            search = anneal(problem, settings)
        finally:
            evaluator.close()
        fixed_state.update({key: dict(values) for key, values in problem.counts.items()})
        extra_tables.append((f"tms_outage_loss_cost{suffix}.csv", loss_table, LOSS_COLUMNS))
    stats = {
        "sa_stage": stage,
        "sa_objective": objective,
        "sa_decision_scenarios": len(ctx["years"]) if objective == "system_cost" else len(peak_years),
        "sa_evaluated_scenarios": len(ctx["years"]),
        **search["stats"],
    }
    if write_outputs:
        _write_output_frame(output_dir, f"sa_trace{suffix}.csv", search["trace"], columns=list(search["trace"].columns))
        for name, frame, columns in extra_tables:
            _write_output_frame(output_dir, name, frame, columns=columns)
    _log(f"Evaluating the final plan over {len(ctx['years'])} scenarios")
    evaluation = _evaluate_fixed_master_solution(
        ctx=ctx, ref_year=int(ref_year), fixed_state=fixed_state, output_dir=output_dir, ntc=ntc, line_maint=line_maint,
        objective_mode="singleobj", primary_obj=primary_obj, objective_order=objective_order, objective_caps=None,
        output_suffix=output_suffix, write_outputs=write_outputs, compute_iis=False, include_f2=include_f2,
        run_metrics_extra={"run_status_scope": f"simulated_annealing_{stage}", **stats},
    )
    return {**evaluation, "fixed_master_state": fixed_state, "solver_context": ctx, "simulated_annealing": stats}


# ---------------------------------------------------------------------------
# Schedule heuristic: replaces the constructive heuristic
# ---------------------------------------------------------------------------


def solve_single_year_sa_schedule(
    *,
    DATA: dict,
    output_dir: Path,
    ref_year: int,
    line_maint: bool = True,
    ntc: bool = False,
    gurobi_parameters: dict | None = None,
    bess_avail: float,
    winter_weeks: dict | list[int] | None = None,
    network_mode: str = "opf",
    flow_formulation: str | None = None,
    long_revision_min_share: float = 0.1,
    long_revision_max_share: float = 1.0,
    long_revision_enabled: bool = DEFAULT_LONG_REVISION_ENABLED,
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
    allow_ens: bool = True,
    write_outputs: bool = True,
    sa_seed: int = 1,
    sa_max_moves: int | None = None,
    output_suffix: str | None = "_heuristic",
    **_unused: Any,
) -> dict[str, Any]:
    """Schedule-only heuristic by simulated annealing; replaces the constructive heuristic.

    1. Random start: every revision and outage in a random feasible week of
       the low-load half of the year of its country (EU-Flex initialisation).
    2. Thermal plan: variant A, margin levelling, country by country.
    3. Line plan: variant C, the outaged line share against the residual-load
       stress.

    No dispatch is solved. The schedule files have the names and columns of
    the constructive heuristic's schedule-only run, so the heuristic
    evaluation, the warm start and the optimization stages take them as they
    are. The seed drives both the start and the annealing; ``sa_max_moves``
    (default 200,000) applies to each of steps 2 and 3, and the Gurobi time
    limit bounds each of them.
    """
    started = time.perf_counter()
    if bool(long_revision_enabled):
        raise ValueError("The SA schedule heuristic plans standard revisions only; disable long revisions.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ctx = _prepare_solver_context(
        DATA=DATA, line_maint=line_maint, ntc=ntc, gurobi_parameters=gurobi_parameters, bess_avail=bess_avail,
        winter_weeks=winter_weeks, network_mode=network_mode, flow_formulation=flow_formulation,
        long_revision_min_share=long_revision_min_share, long_revision_max_share=long_revision_max_share,
        long_revision_enabled=False, long_revision_target_share=None,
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
    suffix = _build_output_suffix(ntc=ntc, line_maint=line_maint, output_suffix=output_suffix)
    if bool(line_maint):
        _validate_line_maintenance_country_capacity(
            ctx, output_dir=output_dir, output_suffix=suffix, write_outputs=write_outputs
        )
    scenario_block = {int(k): int(v) for k, v in (DATA.get("scenario_block") or {}).items()}
    adequacy_block = int((DATA.get("load_blocks") or {}).get("adequacy_block", 1))
    years = [int(y) for y in ctx["years"] if scenario_block.get(int(y), adequacy_block) == adequacy_block]
    residual_load = worst_case_residual_load(ctx, years)
    time_limit_s = float((gurobi_parameters or {}).get("TIME_LIMIT_S", 0.0) or 0.0)
    settings = AnnealingSettings(
        seed=int(sa_seed), max_moves=int(sa_max_moves or DEFAULT_SA_MAX_MOVES["margin"]),
        time_limit_s=time_limit_s or None,
    )
    rng = random.Random(int(sa_seed))
    _log(
        f"SA schedule heuristic started: ref_year={ref_year}, seed={sa_seed}, max_moves={settings.max_moves}, "
        f"scenarios={len(years)}, line_maint={bool(line_maint)}"
    )
    plan = ThermalPlan(ctx, None, rng=rng, preferred_weeks=low_load_weeks(ctx, residual_load))
    start_thermal = available_thermal(ctx, plan)
    thermal = anneal_by_country(MarginProblem(ctx, plan, settings, years=years), settings)
    counts = random_line_start(ctx, residual_load=residual_load, rng=rng) if bool(line_maint) else _empty_line_counts(ctx)
    lines = None
    if bool(line_maint):
        balance = LineBalanceProblem(ctx, settings, counts=counts, residual_load=residual_load)
        lines = anneal(balance, settings, label="lines")
        counts = balance.counts
    fixed_state = {**plan.fixed_state(ctx), **{key: dict(values) for key, values in counts.items()}}
    stats = {
        "method": "simulated_annealing_schedule",
        "schedule_only": 1,
        "ref_year": int(ref_year),
        "sa_seed": int(sa_seed),
        "sa_max_moves": int(settings.max_moves),
        "low_load_share": LOW_LOAD_SHARE,
        "thermal": thermal["stats"],
        "lines": lines["stats"] if lines else None,
        "runtime_s": time.perf_counter() - started,
    }
    schedule_outputs: dict[str, Any] = {}
    if write_outputs:
        schedule_outputs = _write_schedule_only_maintenance_outputs(
            ctx=ctx, output_dir=output_dir, suffix=suffix, line_maint=bool(line_maint), fixed_state=fixed_state
        ) or {}
        _write_output_frame(
            output_dir, f"sa_trace_thermal{suffix}.csv", thermal["trace"], columns=list(thermal["trace"].columns)
        )
        if lines:
            _write_output_frame(output_dir, f"sa_trace_lines{suffix}.csv", lines["trace"], columns=TRACE_COLUMNS)
        _write_output_frame(
            output_dir, f"sa_capacity_margin{suffix}.csv",
            _margin_table(ctx, residual_load, start_thermal, available_thermal(ctx, plan)), columns=MARGIN_COLUMNS,
        )
        (output_dir / f"heuristic_stats{suffix}.json").write_text(
            json.dumps(stats, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
        )
    _log(f"SA schedule heuristic finished: runtime={stats['runtime_s']:.1f}s")
    return {
        "status_name": "SCHEDULE_ONLY",
        "sol_count": 0,
        "objective_values": {},
        "objective_metrics": {},
        "solver_context": ctx,
        "fixed_master_state": fixed_state,
        "heuristic_runtime_s": float(stats["runtime_s"]),
        "heuristic_feasibility_recourse": pd.DataFrame(),
        "exact_fixed_schedule_evaluation": None,
        "schedule_only": True,
        "simulated_annealing": stats,
        **schedule_outputs,
    }
