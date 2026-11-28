"""Equivalent RES dispatch aggregation with the investment classes retained.

At one bus and technology, class dispatches have no operating cost and occur
only in their availability upper bounds and the bus balance. Therefore
``0 <= p_group <= sum(CF_i * P_i)`` is exactly their projection onto total
infeed. Every feasible aggregate dispatch can be disaggregated proportionally
to class availability. Investment limits, costs and national bands continue
to use every original class separately.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


RES_DISPATCH_MODES = ("classes", "bus_technology")


def validate_res_dispatch_mode(mode: str) -> str:
    """Accept only supported spatial dispatch layouts; time steps stay intact."""
    if mode not in RES_DISPATCH_MODES:
        raise ValueError(f"Unknown RES dispatch formulation {mode!r}; expected one of {RES_DISPATCH_MODES}")
    return mode


@dataclass(frozen=True)
class RESDispatchGroups:
    """Immutable positional mapping; groups follow first occurrence in inputs."""

    keys: tuple[tuple[str, str], ...]
    class_to_group: tuple[int, ...]
    members: tuple[tuple[int, ...], ...]

    @classmethod
    def from_frame(cls, res: pd.DataFrame) -> RESDispatchGroups:
        lookup: dict[tuple[str, str], int] = {}
        groups: list[list[int]] = []
        mapping: list[int] = []
        for position, (bus, technology) in enumerate(zip(res["bus_id"].astype(str), res["technology"].astype(str))):
            key = (bus, technology)
            if key not in lookup:
                lookup[key] = len(lookup)
                groups.append([])
            group = lookup[key]
            mapping.append(group)
            groups[group].append(position)
        return cls(tuple(lookup), tuple(mapping), tuple(tuple(items) for items in groups))

    @property
    def n_groups(self) -> int:
        return len(self.keys)

    @property
    def n_classes(self) -> int:
        return len(self.class_to_group)

    def reconstruct(
        self,
        capacity_mw: np.ndarray,
        capacity_factors: np.ndarray,
        group_dispatch_mw: np.ndarray,
        *,
        tolerance_mw: float,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Return class dispatches in original order and numerical diagnostics.

        For positive group availability the raw group total is preserved; any
        accepted solver bound residual is carried into the class dispatch,
        not hidden by clipping. A zero-availability group's dispatch must be
        within ``tolerance_mw`` of zero. Only that unallocatable tiny value is
        replaced by zero and its correction is reported. Material violations
        raise instead of inventing a physically unsupported allocation.

        Work arrays are limited to one group at a time; no full availability
        matrix is retained in addition to the returned class dispatch array.
        """
        if not np.isfinite(tolerance_mw) or tolerance_mw < 0.0:
            raise ValueError("RES reconstruction tolerance must be finite and non-negative")
        capacity = np.asarray(capacity_mw, dtype=float)
        cf = np.asarray(capacity_factors, dtype=float)
        dispatch = np.asarray(group_dispatch_mw, dtype=float)
        if capacity.shape != (self.n_classes,) or cf.ndim != 2 or cf.shape[0] != self.n_classes:
            raise ValueError("RES reconstruction capacity/CF shape does not match the investment classes")
        if dispatch.shape != (self.n_groups, cf.shape[1]):
            raise ValueError("RES reconstruction dispatch shape does not match the groups and steps")
        if not np.all(np.isfinite(capacity)) or not np.all(np.isfinite(cf)) or not np.all(np.isfinite(dispatch)):
            raise ValueError("RES reconstruction requires finite capacity, CF and dispatch values")
        if np.any(cf < 0.0) or np.any(capacity < -tolerance_mw):
            raise ValueError("RES reconstruction requires non-negative capacity factors and feasible capacities")
        result = np.zeros_like(cf)
        diagnostics = {
            "max_group_bound_violation_mw": 0.0,
            "max_zero_availability_correction_mw": 0.0,
            "max_class_bound_violation_mw": 0.0,
            "max_group_sum_residual_mw": 0.0,
            "tolerance_mw": float(tolerance_mw),
        }
        for group, member_tuple in enumerate(self.members):
            members = np.asarray(member_tuple, dtype=np.int64)
            available = cf[members] * capacity[members, None]
            total = available.sum(axis=0)
            value = dispatch[group]
            violation = max(float(np.max(-value, initial=0.0)), float(np.max(value - total, initial=0.0)))
            diagnostics["max_group_bound_violation_mw"] = max(diagnostics["max_group_bound_violation_mw"], violation)
            # A small relative allowance covers round-off in availability sums,
            # independent of the physical solver feasibility tolerance.
            roundoff = 32.0 * np.finfo(float).eps * max(float(np.max(np.abs(total), initial=0.0)), 1.0)
            if violation > tolerance_mw + roundoff:
                raise ValueError(f"RES group {self.keys[group]!r} violates availability by {violation:.6g} MW")
            positive = total > 0.0
            # Divide availability first: its share is bounded by one for
            # feasible capacities, avoiding overflow for very small totals.
            restored = np.divide(available, total[None, :], out=np.zeros_like(available), where=positive[None, :])
            restored *= value[None, :]
            correction = float(np.max(np.abs(value[~positive]), initial=0.0))
            diagnostics["max_zero_availability_correction_mw"] = max(
                diagnostics["max_zero_availability_correction_mw"], correction
            )
            if correction > tolerance_mw + roundoff:
                raise ValueError(f"RES group {self.keys[group]!r} dispatches power with no positive availability")
            residual = float(np.max(np.abs(restored.sum(axis=0) - value), initial=0.0))
            class_violation = max(float(np.max(-restored, initial=0.0)), float(np.max(restored - available, initial=0.0)))
            diagnostics["max_group_sum_residual_mw"] = max(diagnostics["max_group_sum_residual_mw"], residual)
            diagnostics["max_class_bound_violation_mw"] = max(diagnostics["max_class_bound_violation_mw"], class_violation)
            if class_violation > tolerance_mw + roundoff:
                raise ValueError(f"RES group {self.keys[group]!r} cannot be reconstructed within class limits")
            result[members] = restored
        return result, diagnostics
