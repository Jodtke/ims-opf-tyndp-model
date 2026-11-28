"""Angle-free DC power flow, including topology changes from AC maintenance.

Kocuk et al. (2016), doi:10.1287/opre.2015.1471, arXiv:1412.6245v3,
equation (10). Maintenance m=1 means offline (the paper uses online x=1).
For switching, an initial cycle basis alone is NOT sufficient: every integer
candidate is checked on its active graph and missing KVL rows are added lazily.
This mandatory physics has no cut budget and is independent of the optional
root relaxation inequalities in tms_strengthening.py.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass

import gurobipy as gp
from gurobipy import GRB


@dataclass(frozen=True)
class FlowCycle:
    """AC branch identifiers and orientation signs for one Kirchhoff voltage equation."""
    lines: tuple[str, ...]
    signs: tuple[int, ...]


def fundamental_cycles(ends: dict) -> tuple[FlowCycle, ...]:
    """A deterministic signed basis for a multigraph, including two-cycles.

    A spanning forest handles disconnected components; chords close the unique
    tree path. Edge identity is preserved, including oppositely oriented lines.
    """
    roots = {}

    def root(node):
        roots.setdefault(node, node)
        while roots[node] != node:
            roots[node] = roots[roots[node]]
            node = roots[node]
        return node

    tree = defaultdict(list)
    chords = []
    for line, (u, v) in sorted(ends.items()):
        ru, rv = root(u), root(v)
        if ru == rv:
            chords.append((line, u, v))
        else:
            roots[ru] = rv
            tree[u].append((v, line, 1))
            tree[v].append((u, line, -1))

    parent, depth, parent_edge = {}, {}, {}
    for start in roots:
        if start in parent:
            continue
        parent[start], depth[start] = start, 0
        stack = [start]
        while stack:
            u = stack.pop()
            for v, line, sign in tree[u]:
                if v in parent:
                    continue
                parent[v], depth[v] = u, depth[u] + 1
                parent_edge[v] = (line, sign)  # orientation parent -> child
                stack.append(v)

    cycles = []
    for line, u, v in chords:
        lines, signs = [line], [1]  # chord u -> v, then tree path v -> u
        while u != v:
            if depth[v] >= depth[u]:
                edge, sign = parent_edge[v]
                lines.append(edge)
                signs.append(-sign)
                v = parent[v]
            else:
                edge, sign = parent_edge[u]
                lines.append(edge)
                signs.append(sign)
                u = parent[u]
        cycles.append(FlowCycle(tuple(lines), tuple(signs)))
    return tuple(cycles)


def validate_cycle_data(ends, susceptance, capacity):
    """Check the series susceptances and thermal limits required by the cycle equations."""
    for line in ends:
        b, cap = float(susceptance[line]), float(capacity[line])
        if not math.isfinite(b) or b == 0:
            raise ValueError(f"Cycle flow requires finite nonzero AC susceptance: {line}")
        if not math.isfinite(cap) or cap < 0:
            raise ValueError(f"Cycle flow requires finite nonnegative AC capacity: {line}")


def cycle_coefficients(cycle, susceptance, capacity):
    """Scaled KVL coefficients and a valid switching bound sum(F/abs(b))."""
    weights = [float(capacity[l]) / abs(float(susceptance[l])) for l in cycle.lines]
    scale = max(weights)
    if scale == 0:
        scale = max(1 / abs(float(susceptance[l])) for l in cycle.lines)
    coefficients = tuple(
        sign / (float(susceptance[line]) * scale)
        for line, sign in zip(cycle.lines, cycle.signs)
    )
    return coefficients, math.fsum(weights) / scale


def add_fixed_cycle_constraints(*, model, ends, susceptance, capacity, flows, prefix="c_kvl"):
    """Exact KVL for a fixed active AC topology; DC links must not be supplied."""
    validate_cycle_data(ends, susceptance, capacity)
    cycles = fundamental_cycles(ends)
    for i, cycle in enumerate(cycles):
        coeffs, _ = cycle_coefficients(cycle, susceptance, capacity)
        model.addConstr(
            gp.LinExpr(coeffs, [flows[l] for l in cycle.lines]) == 0,
            name=f"{prefix}_{i}",
        )
    return len(cycles)


class CycleFlowFormulation:
    """Required KVL separator, attached to the model and installed before solve."""

    def __init__(self, *, model, ends, susceptance, capacity, flows, maintenance, years, weeks):
        validate_cycle_data(ends, susceptance, capacity)
        self.model, self.ends = model, ends
        self.susceptance, self.capacity = susceptance, capacity
        self.flows, self.maintenance = flows, maintenance
        self.years, self.weeks = tuple(years), tuple(weeks)
        self.lines = tuple(sorted(ends))
        self.error = None
        self.prepared = False
        self.free_weeks = []
        self.cache = OrderedDict()
        self.stats = {
            "formulation": "cycle", "reference": "10.1287/opre.2015.1471, eq. (10)",
            "initial_constraints": 0, "fixed_weeks": 0, "switching_weeks": 0,
            "integer_candidates": 0, "topologies_checked": 0, "cycles_checked": 0,
            "lazy_constraints": 0, "separation_s": 0.0, "error": None,
            "incumbent_validated": False, "max_scaled_kvl_residual": None,
        }

    def _cycles(self, active):
        key = tuple(active)
        if key not in self.cache:
            self.cache[key] = tuple(
                (cycle, *cycle_coefficients(cycle, self.susceptance, self.capacity))
                for cycle in fundamental_cycles({l: self.ends[l] for l in active})
            )
            if len(self.cache) > 128:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def prepare(self):
        """Called after schedule fixing and solver parameter overrides."""
        if self.prepared:
            if self.free_weeks:
                self.model.Params.LazyConstraints = 1
            return
        self.model.update()
        self.tolerance = float(self.model.Params.FeasibilityTol)
        self.stats["scaled_kvl_tolerance"] = self.tolerance
        for week in self.weeks:
            fixed = self.maintenance is None or all(
                self.maintenance[l, week].LB == self.maintenance[l, week].UB
                for l in self.lines
            )
            active = tuple(l for l in self.lines if self.maintenance is None
                           or self.maintenance[l, week].LB < 0.5)
            if fixed:
                self.stats["fixed_weeks"] += 1
            else:
                self.free_weeks.append(week)
                self.stats["switching_weeks"] += 1
            for i, (cycle, coeffs, bound) in enumerate(self._cycles(active)):
                for year in self.years:
                    lhs = gp.LinExpr(coeffs, [self.flows[year, l, week] for l in cycle.lines])
                    name = f"c_kvl_{year}_{week}_{i}"
                    if fixed:
                        self.model.addConstr(lhs == 0, name=name)
                        self.stats["initial_constraints"] += 1
                    else:
                        rhs = bound * gp.quicksum(self.maintenance[l, week] for l in cycle.lines)
                        self.model.addConstr(lhs <= rhs, name=name + "_pos")
                        self.model.addConstr(-lhs <= rhs, name=name + "_neg")
                        self.stats["initial_constraints"] += 2
        if self.free_weeks:
            self.model.Params.LazyConstraints = 1
        self.prepared = True

    def __call__(self, model, where):
        if where != GRB.Callback.MIPSOL or self.error is not None:
            return
        start = time.perf_counter()
        try:
            self.stats["integer_candidates"] += 1
            for week in self.free_weeks:
                values = model.cbGetSolution([self.maintenance[l, week] for l in self.lines])
                outages = dict(zip(self.lines, values))
                active = tuple(l for l in self.lines if outages[l] < 0.5)
                cycles = self._cycles(active)
                self.stats["topologies_checked"] += 1
                if not cycles:
                    continue
                keys = [(y, l, week) for y in self.years for l in active]
                flows = dict(zip(keys, model.cbGetSolution([self.flows[k] for k in keys])))
                for cycle, coeffs, bound in cycles:
                    rhs_value = bound * math.fsum(outages[l] for l in cycle.lines)
                    for year in self.years:
                        self.stats["cycles_checked"] += 1
                        residual = math.fsum(c * flows[year, l, week] for l, c in zip(cycle.lines, coeffs))
                        if abs(residual) - rhs_value <= self.tolerance:
                            continue
                        lhs = gp.LinExpr(coeffs, [self.flows[year, l, week] for l in cycle.lines])
                        rhs = bound * gp.quicksum(self.maintenance[l, week] for l in cycle.lines)
                        # Re-submit violated rows even if they were added before.
                        model.cbLazy((lhs if residual > 0 else -lhs) <= rhs)
                        self.stats["lazy_constraints"] += 1
        except Exception as exc:
            self.error = exc
            self.stats["error"] = repr(exc)
            model.terminate()
        finally:
            self.stats["separation_s"] += time.perf_counter() - start

    def validate_incumbent(self):
        """Fail closed before export if the incumbent violates active-graph KVL."""
        maximum = 0.0
        for week in self.weeks:
            active = tuple(l for l in self.lines if self.maintenance is None
                           or self.maintenance[l, week].X < 0.5)
            for cycle, coeffs, _ in self._cycles(active):
                for year in self.years:
                    residual = abs(math.fsum(
                        c * self.flows[year, l, week].X for l, c in zip(cycle.lines, coeffs)
                    ))
                    maximum = max(maximum, residual)
        self.stats["max_scaled_kvl_residual"] = maximum
        if maximum > self.tolerance * 1.01:
            self.stats["error"] = f"Incumbent violates cycle KVL: {maximum:g} > {self.tolerance:g}"
            raise RuntimeError(self.stats["error"])
        self.stats["incumbent_validated"] = True


class CombinedFlowCallback:
    """Compose mandatory KVL and optional strengthening, preserving failures."""

    def __init__(self, *callbacks):
        self.callbacks = tuple(c for c in callbacks if c is not None)
        self.error = None

    def __call__(self, model, where):
        if self.error is not None:
            model.terminate()
            return
        for callback in self.callbacks:
            try:
                callback(model, where)
                self.error = getattr(callback, "error", None)
            except Exception as exc:
                self.error = exc
            if self.error is not None:
                model.terminate()
                return
