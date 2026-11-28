"""Portable annual LP starts without retaining a second native Gurobi model.

The caller's key must identify an unchanged annual matrix, objective, row order
and operational bounds. Only the fixed investment bounds may change between
applications. A start is a solver hint, never a feasibility or optimality proof.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable

import gurobipy as gp
import numpy as np


def _optional_array(owner, attribute, size, dtype):
    """Snapshot a finite solver attribute as an immutable, independently owned array."""
    try:
        values = np.asarray(getattr(owner, attribute), dtype=dtype)
    except (AttributeError, gp.GurobiError):
        return None
    if values.shape != (size,) or not np.isfinite(values).all():
        return None
    values = np.array(values, dtype=dtype, copy=True, order="C")
    values.flags.writeable = False
    return values


@dataclass(frozen=True, slots=True)
class LPWarmStart:
    """Compact primal/dual vectors and, when available, an LP basis.

    ``key`` is a caller-owned structural identifier, for example the identity
    of an AnnualTemplate retained for one fixed-impedance Benders solve.
    Keys must not be reused for a changed matrix or different weather year.
    """

    key: Hashable
    primal: np.ndarray
    dual: np.ndarray
    variable_basis: np.ndarray | None = None
    constraint_basis: np.ndarray | None = None

    @classmethod
    def capture(cls, model, variables, constraints, *, key: Hashable):
        """Return a self-contained start, or None if primal/dual data is absent.

        Query before disposing the native LP. Infeasible or interrupted LPs
        may not expose both vectors; that is a cold-start opportunity rather
        than a reason to relax any scientific or result-quality requirement.
        """
        model.update()
        n, m = int(model.NumVars), int(model.NumConstrs)
        primal = _optional_array(variables, "X", n, np.float64)
        dual = _optional_array(constraints, "Pi", m, np.float64)
        if primal is None or dual is None:
            return None
        vb = _optional_array(variables, "VBasis", n, np.int32)
        cb = _optional_array(constraints, "CBasis", m, np.int32)
        if vb is None or cb is None:
            vb = cb = None
        elif not (np.isin(vb, (0, -1, -2, -3)).all()
                  and np.isin(cb, (0, -1)).all()):
            vb = cb = None
        return cls(key, primal, dual, vb, cb)

    @property
    def nbytes(self):
        """Memory retained by portable vectors/bases, excluding the native LP."""
        return sum(a.nbytes for a in (self.primal, self.dual,
                                     self.variable_basis, self.constraint_basis)
                   if a is not None)

    @property
    def has_basis(self):
        """A basis is usable only when both variable and constraint parts exist."""
        return self.variable_basis is not None and self.constraint_basis is not None

    def apply(self, model, variables, constraints, *, key: Hashable,
              fixed_indices=(), fixed_values=()):
        """Apply after every model modification, without changing any LP data.

        Update primal values at the newly fixed investment columns. Operating
        values are intentionally allowed to be infeasible for the new capacity
        point: Gurobi repairs a warm start; the normal solve and certificate
        checks remain mandatory. LPWarmStart=2 preserves the use of presolve.
        """
        model.update()
        if key != self.key:
            raise ValueError("Warm-start structural key does not match annual template")
        n, m = int(model.NumVars), int(model.NumConstrs)
        if self.primal.shape != (n,) or self.dual.shape != (m,):
            raise ValueError("Warm-start vector dimensions do not match annual LP")
        raw_indices = np.asarray(fixed_indices)
        if raw_indices.ndim != 1 or (raw_indices.size and raw_indices.dtype.kind not in "iu"):
            raise ValueError("Fixed investment indices must be a one-dimensional integer array")
        indices = raw_indices.astype(np.intp, copy=False)
        values = np.asarray(fixed_values, dtype=np.float64)
        if values.shape != indices.shape or not np.isfinite(values).all():
            raise ValueError("Fixed investment start values must be finite and match indices")
        if np.any(indices < 0) or np.any(indices >= n) or len(np.unique(indices)) != len(indices):
            raise ValueError("Fixed investment indices are outside the LP or duplicated")
        if indices.size:
            lower = np.asarray(variables[indices].LB, dtype=np.float64)
            upper = np.asarray(variables[indices].UB, dtype=np.float64)
            if not (np.array_equal(lower, values) and np.array_equal(upper, values)):
                raise ValueError("Investment warm start must equal already fixed LP bounds")
        # Prepare a separate vector so cached starts remain reusable and the
        # capacity update never mutates the snapshot or another weather year.
        primal = self.primal.copy()
        primal[indices] = values
        model.setParam("LPWarmStart", 2)
        if self.has_basis:
            if self.variable_basis.shape != (n,) or self.constraint_basis.shape != (m,):
                raise ValueError("Warm-start basis dimensions do not match annual LP")
            variables.VBasis = self.variable_basis
            constraints.CBasis = self.constraint_basis
        variables.PStart = primal
        constraints.DStart = self.dual
        model.update()
        return {"applied": True, "vectors": True, "basis": self.has_basis,
                "fixed_investments_updated": int(indices.size), "bytes": self.nbytes}
