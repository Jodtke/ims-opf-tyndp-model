"""Explicit checkpoint migration for an audited relaxation of recourse policy.

The old fingerprint is recomputed from newly compiled, unchanged models and
the old configuration. A revision never substitutes a supplied fingerprint.
"""
from __future__ import annotations

from copy import deepcopy
import logging
from pathlib import Path

from planning.artifacts import file_sha256
from planning.primal_quality import physical_tolerances

LOG = logging.getLogger(__name__)
POLICY_PATHS = (("benders", "physical_primal_tolerance"),
                ("benders", "relative_gap"),
                ("benders", "spatial_stability"),
                ("benders", "adaptive_annual", "defer_primal_retries"),
                ("benders", "adaptive_annual", "primal_refinement_interval"),
                ("benders", "adaptive_annual", "max_barrier_tolerance"))


def copy_policy(destination, source):
    """Copy only the explicitly migratable policy fields into a settings copy."""
    for path in POLICY_PATHS:
        source_node, destination_node = source, destination
        for key in path[:-1]:
            source_node = source_node.get(key, {})
            destination_node = destination_node.setdefault(key, {})
        if path[-1] in source_node:
            destination_node[path[-1]] = deepcopy(source_node[path[-1]])
        else:
            destination_node.pop(path[-1], None)
    return destination


def validate_policy_revision(previous, current):
    """Permit the reviewed tolerance relaxation while protecting model meaning.

    The allow-list also covers diagnostic spatial reporting and the timing of
    primal refinements. It does not authorize changed weather, matrices, costs,
    solver methods or budgets. Recompilation still has to prove that the old
    cuts belong to the exact current numerical model.
    """
    from planning.benders_checkpoint import _semantic_settings
    left, right = deepcopy(previous), deepcopy(current)
    for path in POLICY_PATHS:
        for settings in (left, right):
            node = settings
            for key in path[:-1]:
                node = node.get(key, {})
            node.pop(path[-1], None)
    for settings in (left, right):
        settings.get("benders", {}).pop("_impedance_iteration", None)
    if _semantic_settings(left) != _semantic_settings(right):
        raise ValueError("Policy revision changes protected model, solver, gap or budget settings")
    old_gap = float(previous["benders"]["relative_gap"])
    new_gap = float(current["benders"]["relative_gap"])
    if not old_gap <= new_gap <= .01:
        raise ValueError("Revision changes protected Benders gap outside the authorised relaxation to 1 percent")
    old_barrier = float(previous["benders"].get("adaptive_annual", {}).get("max_barrier_tolerance", 1e-4))
    new_barrier = float(current["benders"].get("adaptive_annual", {}).get("max_barrier_tolerance", 1e-4))
    if not old_barrier <= new_barrier <= .01:
        raise ValueError("Revision changes protected annual barrier accuracy outside the authorised upper bound")
    physical = physical_tolerances(current["benders"])
    if physical is None:
        raise ValueError("Revised run requires explicit physical tolerances")
    old_physical = physical_tolerances(previous["benders"])
    factor = 1000. if previous.get("numerics", {}).get("unit_system") == "gw_gwh" else 1.
    for key in ("power_mw", "energy_mwh"):
        old = old_physical[key] if old_physical else factor * float(previous["benders"].get("primal_tolerance", 1e-6))
        if physical[key] < old:
            raise ValueError("Checkpoint policy migration permits tolerance relaxation only")
    adaptive = current["benders"].get("adaptive_annual", {})
    if adaptive.get("defer_primal_retries") is not True:
        raise ValueError("Revised run must enable certified-cut-first evaluations")
    interval = adaptive.get("primal_refinement_interval")
    if isinstance(interval, bool) or not isinstance(interval, int) or interval <= 0:
        raise ValueError("Positive integer primal_refinement_interval required")
    spatial = current["benders"].get("spatial_stability", {})
    if not isinstance(spatial, dict) or set(spatial) - {"enabled"} or not isinstance(spatial.get("enabled", False), bool):
        raise ValueError("spatial_stability accepts only the diagnostic enabled flag")


def previous_checkpoint_path(settings, year):
    """Locate the old generation store for the same impedance iteration."""
    from planning.common import format_path
    revision = settings.get("benders", {}).get("checkpoint", {}).get("policy_revision")
    if not revision:
        return None
    root = format_path(revision["directory_before"], settings, year=year)
    return root / f"impedance_{int(settings['benders'].get('_impedance_iteration', 1)):02d}"


def load_revised_checkpoint(store, templates, settings):
    """Load current state, or verify a separately archived policy migration.

    The original store is read-only. A successfully migrated state is marked
    for a new save by the driver, retaining consumed time and epoch deadlines.
    """
    from planning.benders_checkpoint import CheckpointError, CheckpointStore, fingerprint_templates
    from planning.common import load_settings
    restored = store.load()
    if restored is not None:
        return restored
    revision = settings.get("benders", {}).get("checkpoint", {}).get("policy_revision")
    if not revision:
        return None
    old_path = previous_checkpoint_path(settings, templates[0].x.target_year)
    if old_path.resolve() == store.path.resolve():
        raise CheckpointError("Policy revision requires a separate checkpoint directory")
    if not (old_path / "CURRENT.json").exists():
        return None
    previous_path = Path(revision["config_before"])
    if file_sha256(previous_path) != revision["config_before_sha256"]:
        raise CheckpointError("Previous policy configuration checksum mismatch")
    previous = load_settings(previous_path)
    try:
        validate_policy_revision(previous, settings)
    except ValueError as error:
        raise CheckpointError(str(error)) from error
    # Runtime/impedance fields are from this exact solve, policy from the old
    # snapshot. Hashing fresh templates still rejects any changed model/data.
    old_settings = copy_policy(deepcopy(settings), previous)
    old_fingerprint = fingerprint_templates(templates, old_settings)
    restored = CheckpointStore(old_path, old_fingerprint).load()
    if restored is None:
        raise CheckpointError("Policy migration has no original checkpoint")
    restored.setdefault("policy_revisions", []).append({
        "previous_fingerprint": old_fingerprint, "fingerprint": store.fingerprint,
        "config_before_sha256": revision["config_before_sha256"],
        "reason": revision["reason"]})
    restored["_revision_needs_save"] = True
    LOG.info("Verified checkpoint policy migration: %s -> %s; original deadlines retained",
             old_fingerprint, store.fingerprint)
    return restored
