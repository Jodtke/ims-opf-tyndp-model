"""Process-local dispatch context and reusable LP caches.

Import this module, not individual attributes: initialization replaces the
context and cache dictionaries. Gurobi model objects must stay in their owning
worker process and are disposed before a new context is installed.
"""

from __future__ import annotations

from typing import Any

_BENDERS_WORKER_SUBPROBLEM_CTX: dict[str, Any] | None = None


_BENDERS_WORKER_SUBPROBLEM_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


_BENDERS_WORKER_STABILIZED_CUT_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
