"""Small, exact-incumbent annual result cache for weather-year Benders.

The cache retains extracted tables, not native Gurobi models or full dispatch
vectors. It is deliberately local to one fixed-impedance solve. A complete,
validated candidate replaces the old candidate atomically. Final extraction
can reuse this incumbent without issuing another native optimize call.
"""
from __future__ import annotations

from copy import deepcopy
import math
import numpy as np


class AnnualResultCacheError(RuntimeError):
    """Missing, stale or non-certified annual incumbent."""


def _template_token(template):
    """Identity/layout token for the same immutable compiled annual template.

    New templates (including a subsequent impedance iteration) never match,
    even if their dimensions happen to agree. No large matrices are copied or
    retained by the token. Template numerical arrays are immutable during a
    fixed-impedance solve, as required by AnnualTemplate itself.
    """
    x = template.x
    arrays = tuple((name, id(getattr(template, name)), np.shape(getattr(template, name)))
                   for name in ("rhs", "lower", "upper", "costs", "capacities"))
    matrix = getattr(template, "matrix", None)
    return (id(template), int(x.target_year), tuple(map(int, x.weather_years)),
            int(x.steps), id(matrix), getattr(matrix, "shape", None), arrays,
            template.scaling.name, float(template.scaling.objective_scale))


class CandidateResultCache:
    """Keep only the complete certified results at one exact capacity vector.

    ``commit`` is called only when that candidate becomes the best incumbent.
    ``restore`` returns independent copies, because merge_annual_results mutates
    its inputs. Caller-owned candidate arrays and result tables remain isolated.
    """
    def __init__(self, templates, *, primal_tolerance=1e-6,
                 relative_gap=1e-6, absolute_gap_eur=.01, allow_inexact=False,
                 physical_primal_tolerance=None):
        templates = list(templates)
        if not templates:
            raise AnnualResultCacheError("Annual result cache needs templates")
        self._tokens = tuple(_template_token(t) for t in templates)
        self._years = tuple(int(t.x.weather_years[0]) for t in templates)
        if any(len(t.x.weather_years) != 1 for t in templates) or len(set(self._years)) != len(self._years):
            raise AnnualResultCacheError("Expected exactly one distinct weather year per template")
        self._n_capacity = len(templates[0].capacities)
        if any(len(t.capacities) != self._n_capacity for t in templates):
            raise AnnualResultCacheError("Annual investment layouts differ")
        self._scales = tuple(float(t.scaling.objective_scale) for t in templates)
        self.primal_tolerance = float(primal_tolerance)
        self.relative_gap = float(relative_gap)
        self.absolute_gap_eur = float(absolute_gap_eur)
        self.allow_inexact = bool(allow_inexact)
        self.physical_primal_tolerance = physical_primal_tolerance
        if not all(math.isfinite(v) and v >= 0. for v in
                   (self.primal_tolerance, self.relative_gap, self.absolute_gap_eur)):
            raise AnnualResultCacheError("Cache tolerances must be finite and nonnegative")
        self._point = None
        self._outcomes = None

    @property
    def populated(self):
        return self._point is not None

    def _check_templates(self, templates):
        if templates is not None and tuple(_template_token(t) for t in templates) != self._tokens:
            raise AnnualResultCacheError("Annual cache belongs to different compiled templates")

    def _capacity_point(self, point):
        point = np.asarray(point, dtype=float)
        if point.shape != (self._n_capacity,) or not np.isfinite(point).all():
            raise AnnualResultCacheError("Invalid incumbent capacity vector")
        return point

    def commit(self, point, outcomes, *, templates=None):
        """Validate all years before replacing the previously valid incumbent."""
        self._check_templates(templates)
        point = self._capacity_point(point)
        outcomes = list(outcomes)
        if len(outcomes) != len(self._years):
            raise AnnualResultCacheError("Cannot cache a partial set of annual results")
        saved = []
        for year, scale, outcome in zip(self._years, self._scales, outcomes):
            inexact = (self.allow_inexact and outcome.get("validated_primal") is True
                       and outcome.get("certified_dual") is True
                       and outcome.get("cut_kind") == "optimality"
                       and outcome.get("status") in (2, 7, 9, 11, 12, 13, 17))
            if outcome.get("feasible") is not True or (outcome.get("status") != 2 and not inexact):
                raise AnnualResultCacheError("Only feasible OPTIMAL annual results can be cached")
            value = float(outcome.get("value", math.nan))
            quality = outcome.get("quality", {})
            from planning.primal_quality import quality_accepted
            if not math.isfinite(value) or not quality_accepted(quality, self.primal_tolerance, self.physical_primal_tolerance):
                raise AnnualResultCacheError("Annual objective or primal quality is uncertified")
            cut = outcome.get("cut")
            support = float(cut.at(point)) if cut is not None else math.nan
            allowance = max(self.absolute_gap_eur / scale,
                            self.relative_gap * max(abs(value), 1. / scale))
            if not math.isfinite(support) or support > value + allowance:
                raise AnnualResultCacheError("Annual lower certificate exceeds the feasible objective")
            result = outcome.get("result")
            if result is None or (result.objective.get("status") != 2 and not inexact):
                raise AnnualResultCacheError("Missing extracted OPTIMAL annual result tables")
            if inexact and result.objective.get("validated_primal") is not True:
                raise AnnualResultCacheError("Extracted inexact result lacks primal certification")
            objective_eur = float(result.objective.get("objective_eur", math.nan))
            if not math.isfinite(objective_eur) or not math.isclose(
                objective_eur, value * scale, rel_tol=1e-12, abs_tol=1e-6
            ):
                raise AnnualResultCacheError("Extracted annual objective does not match certified dispatch")
            if "weather_year" not in result.summary or result.summary.weather_year.tolist() != [year]:
                raise AnnualResultCacheError("Extracted result belongs to another weather year")
            if not result.h2_weeks.empty and (
                "weather_year" not in result.h2_weeks
                or set(result.h2_weeks.weather_year) != {year}
            ):
                raise AnnualResultCacheError("Hydrogen output belongs to another weather year")
            # Retain only known small diagnostics and extracted tables. An
            # accidental future outcome['model'] or flat dispatch is not kept.
            keys = ("feasible", "status", "value", "quality", "cut", "result", "method",
                    "pdhg_iterations", "fallback_reason", "polished", "solver_calls",
                    "barrier_no_crossover", "warm_start_vectors_suppressed", "certificate_gap_eur",
                    "validated_primal", "certified_dual", "cut_kind", "annual_budget_s",
                    "annual_wall_s", "threads", "native_gap", "build_wall_s", "solver_wall_s",
                    "certificate_wall_s", "extraction_wall_s")
            saved.append(deepcopy({k: outcome[k] for k in keys if k in outcome}))
        self._point = point.copy()
        self._outcomes = saved

    def restore(self, point, *, templates=None):
        """Return isolated tables only for this exact capacity vector/template.

        Approximate equality is insufficient: even a small capacity change can
        invalidate dispatch feasibility or its certified objective value.
        """
        self._check_templates(templates)
        point = self._capacity_point(point)
        if self._point is None or not np.array_equal(point, self._point):
            raise AnnualResultCacheError("No annual results for the exact requested incumbent")
        return deepcopy(self._outcomes)

    def clear(self):
        """Release the incumbent tables without changing template compatibility."""
        self._point = None
        self._outcomes = None
