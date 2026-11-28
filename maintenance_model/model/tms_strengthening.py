"""Optional exact AC-TMS strengthening; no changes to objectives or DC links.

Cycle cuts implement Kocuk et al., Operations Research 64(4), 2016,
doi:10.1287/opre.2015.1471, equation (12) of arXiv:1412.6245v3.
Physics is supplied independently by theta/indicator constraints or the full
cycle formulation. These optional cuts do not replace either physics model.
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass(frozen=True)
class TMSStrengtheningOptions:
    """Symmetry settings and budgets for optional cuts at the root relaxation."""
    symmetry_breaking: bool = False
    cycle_cuts: bool = False
    cycle_max_length: int = 4
    cycle_max_cycles: int = 128
    cycle_max_rounds: int = 5
    cycle_cuts_per_round: int = 200
    cycle_max_cuts: int = 1000
    cycle_violation_tol: float = 1.0e-6

    def __post_init__(self):
        for key in ("symmetry_breaking", "cycle_cuts"):
            if not isinstance(getattr(self, key), bool):
                raise TypeError(f"{key} must be a boolean")
        for key in (
            "cycle_max_length",
            "cycle_max_cycles",
            "cycle_max_rounds",
            "cycle_cuts_per_round",
            "cycle_max_cuts",
        ):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if not 2 <= self.cycle_max_length <= 4:
            raise ValueError("cycle_max_length must be 2, 3, or 4")
        if not math.isfinite(self.cycle_violation_tol) or self.cycle_violation_tol <= 0:
            raise ValueError("cycle_violation_tol must be finite and positive")

    @classmethod
    def from_value(cls, value=None):
        return value if isinstance(value, cls) else cls(**(value or {}))


def tms_options_for_run(run_kind: str, overrides=None) -> dict:
    """Select strengthening defaults for a TMS optimization and apply explicit overrides."""
    enabled = run_kind == "opt_tms_warm"
    values = asdict(
        TMSStrengtheningOptions(symmetry_breaking=enabled, cycle_cuts=enabled)
    )
    values.update(overrides or {})
    return asdict(TMSStrengtheningOptions(**values))


def add_tms_arguments(parser: argparse.ArgumentParser) -> None:
    for field in fields(TMSStrengtheningOptions):
        option = "--tms-" + field.name.replace("_", "-")
        if isinstance(field.default, bool):
            parser.add_argument(
                option,
                action=argparse.BooleanOptionalAction,
                default=None,
                help="Optional AC-TMS strengthening; enabled by default in the sequential TMS stage.",
            )
        else:
            parser.add_argument(
                option,
                type=type(field.default),
                default=None,
                help=f"AC-TMS strengthening budget/tolerance (default: {field.default}).",
            )


def tms_options_from_args(args: argparse.Namespace) -> dict:
    overrides = {
        field.name: value
        for field in fields(TMSStrengtheningOptions)
        if (value := getattr(args, "tms_" + field.name, None)) is not None
    }
    TMSStrengtheningOptions(**overrides)
    return overrides


def tms_cli_args(overrides: dict | None) -> list[str]:
    result = []
    for key, value in (overrides or {}).items():
        name = "tms-" + key.replace("_", "-")
        if isinstance(value, bool):
            result.append("--" + ("" if value else "no-") + name)
        else:
            result.extend(["--" + name, str(value)])
    return result


@dataclass(frozen=True)
class ACCycle:
    """Oriented AC circuit identifiers in one candidate cycle for root separation."""
    lines: tuple[str, ...]
    signs: tuple[int, ...]


def short_ac_cycles(
    ends: dict, *, max_length: int, max_cycles: int, free_lines: set[str]
) -> list[ACCycle]:
    """Deterministic bounded selection, including parallel-edge two-cycles.

    Round-robin selection reserves space for each length instead of letting
    parallel circuits consume the entire cycle budget.
    """
    edges = defaultdict(list)
    neighbors = defaultdict(set)
    for line, (u, v) in sorted(ends.items()):
        if u != v:
            edges[tuple(sorted((u, v)))].append(line)
            neighbors[u].add(v)
            neighbors[v].add(u)

    def pairs():
        for (u, v), lines in sorted(edges.items()):
            for a, b in itertools.combinations(lines, 2):
                if {a, b} & free_lines:
                    yield ACCycle(
                        (a, b),
                        (
                            1 if ends[a] == (u, v) else -1,
                            1 if ends[b] == (v, u) else -1,
                        ),
                    )

    def cycles_of_length(length):
        def walks(path):
            if len(path) == length:
                if path[0] not in neighbors[path[-1]] or path[1] >= path[-1]:
                    return
                directed = list(zip(path, path[1:] + path[:1]))
                choices = [edges[tuple(sorted(pair))] for pair in directed]
                for selected in itertools.product(*choices):
                    if set(selected) & free_lines:
                        yield ACCycle(
                            tuple(selected),
                            tuple(
                                1 if ends[line] == pair else -1
                                for line, pair in zip(selected, directed)
                            ),
                        )
                return
            for node in sorted(neighbors[path[-1]]):
                if node > path[0] and node not in path:
                    yield from walks(path + [node])

        for node in sorted(neighbors):
            yield from walks([node])

    generators = [iter(pairs())] + [
        iter(cycles_of_length(n)) for n in range(3, max_length + 1)
    ]
    result = []
    while generators and len(result) < max_cycles:
        remaining = []
        for generator in generators:
            cycle = next(generator, None)
            if cycle is not None:
                result.append(cycle)
                remaining.append(generator)
                if len(result) == max_cycles:
                    break
        generators = remaining
    return result


@dataclass(frozen=True)
class CycleCut:
    """Coefficients and right-hand side of a valid inequality in flow and maintenance variables."""
    flow_coefficients: tuple[float, ...]
    maintenance_coefficients: tuple[float, ...]
    rhs: float

    def violation(self, flows, maintenance) -> float:
        return (
            sum(c * f for c, f in zip(self.flow_coefficients, flows))
            + sum(c * m for c, m in zip(self.maintenance_coefficients, maintenance))
            - self.rhs
        )


def cycle_cut_templates(cycle: ACCycle, beta: dict, capacity: dict) -> list[CycleCut]:
    """Adapt Kocuk et al. (2016), equation (12) of arXiv:1412.6245v3.

    Reference: doi:10.1287/opre.2015.1471. Substitute x=1-m, retaining
    both signs, and normalize by sum(F/b), in radians. Unlike the paper's
    full switching framework, the caller only separates bounded short-cycle
    candidates at the root of the existing theta/indicator maintenance MIP.

    Only positive series beta is supported (the preprocessing contract).
    capacity is the effective online rating, already including loading factor.
    Scaling flow, capacity and beta together from MW to GW leaves violations
    unchanged. Both signs are ordinary linear inequalities, not absolute values.
    """
    b = [float(beta[line]) for line in cycle.lines]
    f = [float(capacity[line]) for line in cycle.lines]
    if any(not math.isfinite(v) or v <= 0 for v in b) or any(
        not math.isfinite(v) or v < 0 for v in f
    ):
        raise ValueError(
            "Cycle cuts require positive series beta and nonnegative online capacities"
        )
    total = math.fsum(limit / value for limit, value in zip(f, b))
    if total == 0:
        return []
    h = [limit / value / total for limit, value in zip(f, b)]
    result = []
    for mask in range(1, 1 << len(b)):
        selected = [bool(mask & (1 << i)) for i in range(len(b))]
        inside = math.fsum(value for value, use in zip(h, selected) if use)
        outside = math.fsum(value for value, use in zip(h, selected) if not use)
        delta = inside - outside
        if delta <= 1e-14:
            continue
        m_coefs = tuple((h[i] if selected[i] else 0.0) - delta for i in range(len(b)))
        for sign in (1, -1):
            result.append(
                CycleCut(
                    tuple(
                        sign * cycle.signs[i] / b[i] / total if selected[i] else 0.0
                        for i in range(len(b))
                    ),
                    m_coefs,
                    outside,
                )
            )
    return result


def add_ac_symmetry_constraints(*, ctx, mdl) -> dict:
    """Order start-week sums only within exactly interchangeable circuits."""
    import gurobipy as gp
    from gurobipy import GRB

    model, starts, active = mdl["m"], mdl["s_corr"], mdl["m_corr"]
    weeks = list(ctx["weeks"])
    groups = defaultdict(list)
    stats = {
        "groups": 0,
        "constraints": 0,
        "warm_start_relabelled": 0,
        "partial_warm_start_cleared": 0,
    }
    model.update()
    for line in ctx["ac_corr"]:
        source = ctx.get("ac_source_id", {}).get(line)
        if not source or ctx["ac_npar"][line] != 1 or ctx["freq_corr"][line] <= 0:
            continue
        if all(active[line, w].LB == active[line, w].UB for w in weeks):
            continue
        bounds = tuple(
            (v.LB, v.UB, v.VType)
            for w in weeks
            for v in (starts[line, w], active[line, w])
        )
        signature = (
            source,
            ctx["ac_ends"][line],
            ctx["ac_b"][line],
            ctx["ac_fmax"][line],
            ctx["dur_corr"][line],
            ctx["freq_corr"][line],
            ctx.get("ac_parent_corridor", {}).get(line),
            bounds,
        )
        groups[signature].append(line)

    for lines in groups.values():
        if len(lines) < 2:
            continue
        lines.sort()
        stats["groups"] += 1
        # Gurobi may hold multiple starts. Permute the entire AC start block
        # (starts, active maintenance, and any flow starts) in each one.
        old_start_number = model.Params.StartNumber
        for start_number in range(model.NumStart):
            model.Params.StartNumber = start_number
            start_vectors = {
                line: [starts[line, w].Start for w in weeks] for line in lines
            }
            any_start = any(
                abs(v) < GRB.INFINITY
                for values in start_vectors.values()
                for v in values
            )
            complete = all(
                abs(v) < GRB.INFINITY
                for values in start_vectors.values()
                for v in values
            )
            blocks = [starts, active]
            flow = mdl.get("f_ac", {})
            if any_start and not complete:
                for line in lines:
                    for w in weeks:
                        for block in blocks:
                            block[line, w].Start = GRB.UNDEFINED
                        for year in ctx["years"]:
                            if (year, line, w) in flow:
                                flow[year, line, w].Start = GRB.UNDEFINED
                stats["partial_warm_start_cleared"] += 1
            elif complete:
                ordered = sorted(
                    lines,
                    key=lambda line: (
                        sum(w * v for w, v in zip(weeks, start_vectors[line])),
                        line,
                    ),
                )
                for block in blocks:
                    values = {
                        (line, w): block[line, w].Start for line in lines for w in weeks
                    }
                    for target, source in zip(lines, ordered):
                        for w in weeks:
                            block[target, w].Start = values[source, w]
                values = {
                    (y, line, w): flow[y, line, w].Start
                    for line in lines
                    for y in ctx["years"]
                    for w in weeks
                    if (y, line, w) in flow
                }
                for target, source in zip(lines, ordered):
                    for y in ctx["years"]:
                        for w in weeks:
                            if (y, target, w) in flow:
                                flow[y, target, w].Start = values[y, source, w]
                stats["warm_start_relabelled"] += sum(
                    a != b for a, b in zip(lines, ordered)
                )
            model.update()
        model.Params.StartNumber = old_start_number
        for left, right in itertools.pairwise(lines):
            model.addConstr(
                gp.quicksum(w * starts[left, w] for w in weeks)
                <= gp.quicksum(w * starts[right, w] for w in weeks),
                name=f"c_tms_symmetry_{left}_{right}",
            )
            stats["constraints"] += 1
    model.update()
    return stats


class RootCycleSeparator:
    """Separate violated inequalities from the root LP within the configured round and cut limits."""
    def __init__(self, *, ctx, mdl, options: TMSStrengtheningOptions):
        self.options = options
        self.error = None
        self.added = set()
        self.stats = {
            "cycles": 0,
            "rounds": 0,
            "cuts_added": 0,
            "separation_s": 0.0,
            "root_bounds": [],
            "error": None,
        }
        free_lines = {
            line
            for line in ctx["ac_corr"]
            if any(
                mdl["m_corr"][line, w].LB != mdl["m_corr"][line, w].UB
                for w in ctx["weeks"]
            )
        }
        cycles = short_ac_cycles(
            ctx["ac_ends"],
            max_length=options.cycle_max_length,
            max_cycles=options.cycle_max_cycles,
            free_lines=free_lines,
        )
        self.cycles = [
            (cycle, cycle_cut_templates(cycle, ctx["ac_b"], ctx["ac_fmax"]))
            for cycle in cycles
        ]
        self.stats["cycles"] = len(cycles)
        lines = sorted({line for cycle in cycles for line in cycle.lines})
        self.indices = {line: i for i, line in enumerate(lines)}
        self.blocks = []
        for w in ctx["weeks"]:
            maintenance = [mdl["m_corr"][line, w] for line in lines]
            for y in ctx["years"]:
                flows = [mdl["f_ac"][y, line, w] for line in lines]
                self.blocks.append((maintenance, flows))

    def __call__(self, model, where):
        from gurobipy import GRB

        if (
            where != GRB.Callback.MIPNODE
            or self.error is not None
            or self.stats["rounds"] >= self.options.cycle_max_rounds
            or self.stats["cuts_added"] >= self.options.cycle_max_cuts
            or not self.cycles
        ):
            return
        start = time.perf_counter()
        try:
            if model.cbGet(GRB.Callback.MIPNODE_NODCNT) != 0:
                return
            if model.cbGet(GRB.Callback.MIPNODE_STATUS) != GRB.OPTIMAL:
                return
            self.stats["rounds"] += 1
            bound = float(model.cbGet(GRB.Callback.MIPNODE_OBJBND))
            self.stats["root_bounds"].append(bound if math.isfinite(bound) else None)
            limit = min(
                self.options.cycle_cuts_per_round,
                self.options.cycle_max_cuts - self.stats["cuts_added"],
            )
            best = []
            for bi, (m_vars, f_vars) in enumerate(self.blocks):
                m_vals = model.cbGetNodeRel(m_vars)
                f_vals = model.cbGetNodeRel(f_vars)
                for ci, (cycle, templates) in enumerate(self.cycles):
                    indices = [self.indices[line] for line in cycle.lines]
                    maintenance = [m_vals[i] for i in indices]
                    flows = [f_vals[i] for i in indices]
                    for ti, cut in enumerate(templates):
                        key = (bi, ci, ti)
                        if key in self.added:
                            continue
                        violation = cut.violation(flows, maintenance)
                        if violation <= self.options.cycle_violation_tol:
                            continue
                        entry = (violation, key)
                        if len(best) < limit:
                            heapq.heappush(best, entry)
                        elif entry > best[0]:
                            heapq.heapreplace(best, entry)
            import gurobipy as gp

            for _, key in sorted(best, reverse=True):
                bi, ci, ti = key
                cycle, templates = self.cycles[ci]
                cut = templates[ti]
                m_vars, f_vars = self.blocks[bi]
                indices = [self.indices[line] for line in cycle.lines]
                expr = gp.LinExpr(cut.flow_coefficients, [f_vars[i] for i in indices])
                expr += gp.LinExpr(
                    cut.maintenance_coefficients, [m_vars[i] for i in indices]
                )
                model.cbCut(expr <= cut.rhs)
                self.added.add(key)
                self.stats["cuts_added"] += 1
        except Exception as exc:  # noqa: BLE001 - propagate callback failures after optimize.
            self.error = exc
            self.stats["error"] = repr(exc)
            model.terminate()
        finally:
            self.stats["separation_s"] += time.perf_counter() - start


def install_tms_strengthening(*, ctx, mdl, options=None, fixed_tms=False):
    """Attach the requested constraints and root separator to a model with eligible AC maintenance decisions."""
    options = TMSStrengtheningOptions.from_value(options)
    stats: dict[str, Any] = {
        "options": asdict(options),
        "active": False,
        "reason": None,
    }
    if not (options.symmetry_breaking or options.cycle_cuts):
        stats["reason"] = "disabled"
    elif fixed_tms:
        stats["reason"] = "fixed_tms"
    elif (
        not ctx.get("line_maint")
        or ctx.get("network_mode") != "opf"
        or ctx.get("flow_formulation") not in {"theta", "cycle"}
    ):
        stats["reason"] = "requires_free_ac_maintenance_theta_or_cycle_opf"
    elif not ctx.get("disaggregate_parallel_ac_lines") or any(
        ctx["ac_npar"][l] != 1 for l in ctx["ac_corr"]
    ):
        raise ValueError("TMS strengthening requires disaggregated single AC circuits")
    else:
        mdl["m"].update()
        stats["active"] = True
        if options.symmetry_breaking:
            stats["symmetry"] = add_ac_symmetry_constraints(ctx=ctx, mdl=mdl)
        if options.cycle_cuts:
            separator = RootCycleSeparator(ctx=ctx, mdl=mdl, options=options)
            stats["cycle_cuts"] = separator.stats
            if separator.cycles:
                mdl["m"].Params.PreCrush = 1
                return separator, stats
    return None, stats
