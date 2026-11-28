"""Shared experiment-stage orchestration for Actual and TYNDP datasets.

Dataset adapters provide path resolution, parameter preparation, and evaluation.
This module owns ordering and error isolation. A failed stage or schedule
handoff must never silently start the dependent optimization with another plan.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol


from .maintenance_year import (
    DEFAULT_MAINTENANCE_YEAR_PROFILE,
    normalize_maintenance_year_profile,
)
from .matrix_common import (
    WARM_START_FILES_OPTIONAL,
    _current_ac_model_semantics,
    _jsonable,
    _normalise_national_capacity_source,
    _normalise_network_mode,
    _read_current_ac_semantic_json,
    _warm_start_files_required,
    _validate_manifest_batch_id,
    parse_schedule_heuristic,
    schedule_heuristic_label,
)


class MatrixScenario(Protocol):
    """Only the scenario properties needed to control execution."""

    @property
    def short_label(self) -> str: ...

    @property
    def line_maint(self) -> bool: ...


@dataclass(frozen=True)
class StagePlan:
    """Selected actions, not solver parameters; sequence is gms_tms or tms_gms."""

    pure: bool = False
    repair: bool = False
    evaluate: bool = False
    prepare_warm: bool = False
    cold: bool = False
    warm: bool = False
    sequence: str | None = None
    dry_run: bool = False
    continue_on_error: bool = False
    label: str = "matrix"


@dataclass(frozen=True)
class StageActions:
    """Dataset-specific operations bound to one batch's validated configuration."""

    run: Callable[..., Path]
    evaluate: Callable[..., Any]
    find_pure: Callable[..., Path | None]
    copy_warm: Callable[..., Any]
    validate_warm: Callable[..., Any]
    optimize: Callable[..., Path]
    prepare_tms: Callable[..., Path]
    prepare_gms: Callable[..., Path]


def execute_matrix_stage(
    scenarios: Sequence[MatrixScenario], plan: StagePlan, actions: StageActions
) -> None:
    """Execute selected phases in order, keeping prerequisites batch-specific.

    National ED has no TMS phase. With continue_on_error, independent scenarios
    proceed, but all errors are reported together and dependent phases are skipped.
    """
    if plan.sequence not in {None, "", "gms_tms", "tms_gms"}:
        raise ValueError(f"Unknown maintenance sequence {plan.sequence!r}")
    errors: list[str] = []

    def guarded(label: str, operation: Callable[[], Any]) -> Any:
        try:
            return operation()
        except Exception as exc:
            if not plan.continue_on_error:
                raise
            message = f"{label}: {exc}"
            print(f"[{plan.label}] ERROR {message}", flush=True)
            errors.append(message)
            return None

    pure_runs: dict[str, Path] = {}
    for enabled, kind in ((plan.pure, "heuristic_pure"), (plan.repair, "heuristic_repair")):
        if not enabled:
            continue
        for scenario in scenarios:
            path = guarded(
                f"{kind} {scenario.short_label}",
                lambda scenario=scenario, kind=kind: actions.run(scenario=scenario, run_kind=kind),
            )
            if kind == "heuristic_pure" and path is not None:
                pure_runs[scenario.short_label] = path

    if plan.evaluate:
        for scenario in scenarios:
            guarded(
                f"evaluate-heuristic {scenario.short_label}",
                lambda scenario=scenario: actions.evaluate(scenario=scenario),
            )

    if plan.prepare_warm:
        for scenario in scenarios:
            def prepare(scenario=scenario):
                path = pure_runs.get(scenario.short_label)
                if path is None:
                    path = actions.find_pure(scenario=scenario)
                if path is None and plan.dry_run:
                    path = Path("<dry-run-pure-heuristic-output>")
                if path is None:
                    raise FileNotFoundError(f"No pure heuristic output found for {scenario.short_label}.")
                return actions.copy_warm(scenario=scenario, pure_run_dir=path)
            guarded(f"prepare-warm-start {scenario.short_label}", prepare)

    if plan.cold:
        for scenario in scenarios:
            guarded(
                f"opt_cold {scenario.short_label}",
                lambda scenario=scenario: actions.optimize(scenario=scenario, run_kind="opt_cold"),
            )

    if plan.warm:
        for scenario in scenarios:
            valid = guarded(
                f"validate warm-start {scenario.short_label}",
                lambda scenario=scenario: True if plan.dry_run else (actions.validate_warm(scenario=scenario) or True),
            )
            if valid is not True:
                continue
            if plan.sequence and scenario.line_maint:
                first_kind, second_kind, handoff = (
                    ("opt_gms_warm", "opt_tms_warm", actions.prepare_tms)
                    if plan.sequence == "gms_tms"
                    else ("opt_tms_warm", "opt_gms_warm", actions.prepare_gms)
                )
                first = guarded(
                    f"{first_kind} {scenario.short_label}",
                    lambda scenario=scenario, kind=first_kind: actions.optimize(scenario=scenario, run_kind=kind),
                )
                if first is None:
                    continue
                schedule = guarded(
                    f"prepare sequential input {scenario.short_label}",
                    lambda scenario=scenario, first=first, handoff=handoff: handoff(scenario, first),
                )
                if schedule is None:
                    continue
                guarded(
                    f"{second_kind} {scenario.short_label}",
                    lambda scenario=scenario, kind=second_kind, schedule=schedule: actions.optimize(
                        scenario=scenario, run_kind=kind, warm_start_dir_override=schedule
                    ),
                )
            else:
                if plan.sequence:
                    print(f"[{plan.label}] No TMS for {scenario.short_label}; running warm GMS only.", flush=True)
                guarded(
                    f"opt_warm {scenario.short_label}",
                    lambda scenario=scenario: actions.optimize(scenario=scenario, run_kind="opt_warm"),
                )

    if errors:
        raise RuntimeError(f"{plan.label} finished with errors:\n" + "\n".join(errors))


def find_pure_heuristic_run(
    *, directories: Iterable[Path], scenario: Any, batch_id: str | None,
    batch_in_params: bool, timestamp_from_config: bool,
) -> Path | None:
    """Return the latest matching, semantically compatible schedule-only run."""
    expected_batch = str(batch_id or "").strip().lower()
    expected_heuristic = parse_schedule_heuristic(scenario.schedule_heuristic)
    matches: list[tuple[float, Path]] = []
    for directory in directories:
        for path in directory.glob("*/run_config.json"):
            try:
                config = _read_current_ac_semantic_json(path, label="Pure-heuristic run_config.json")
            except (OSError, ValueError):
                continue
            params = dict(config.get("params", {}))
            stored_batch = params.get("MATRIX_BATCH_ID", "") if batch_in_params else config.get("batch_id", "")
            if expected_batch and str(stored_batch).strip().lower() != expected_batch:
                continue
            if not params.get("HEURISTIC", False) or not params.get("HEURISTIC_SCHEDULE_ONLY", False):
                continue
            stored = config.get("scenario", {})
            # Actual and planning-year runners record the fleet in different places.
            if stored.get("thermal_cost_model", params.get("THERMAL_COST_MODEL", "flat")) != scenario.thermal_cost_model:
                continue
            label = stored.get("schedule_heuristic") or schedule_heuristic_label(
                params.get("SCHEDULE_HEURISTIC"), seed=params.get("SA_SEED"), max_moves=params.get("SA_MAX_MOVES")
            )
            if parse_schedule_heuristic(label) != expected_heuristic:
                continue
            if int(params.get("YEAR", -1)) != int(scenario.year):
                continue
            profile = normalize_maintenance_year_profile(params.get("MAINTENANCE_YEAR_PROFILE", DEFAULT_MAINTENANCE_YEAR_PROFILE))
            if profile != scenario.maintenance_year_profile:
                continue
            if str(params.get("INPUT_MODEL_NAME", "")) != scenario.input_model_name:
                continue
            if str(params.get("WEATHER_SCENARIO_LABEL", "")) != scenario.weather_label:
                continue
            if _normalise_network_mode(params.get("NETWORK_MODE", "opf")) != scenario.network_mode:
                continue
            if scenario.network_mode == "ed_national":
                capacity_source = _normalise_national_capacity_source(
                    params.get("NATIONAL_ED_CAPACITY_SOURCE", "ntc" if params.get("NTC") else "line_aggregate")
                )
                if capacity_source != scenario.national_capacity_source:
                    continue
            if bool(params.get("LINE_MAINT", scenario.line_maint)) != bool(scenario.line_maint):
                continue
            if not all((path.parent / name).exists() for name in _warm_start_files_required(scenario)):
                continue
            try:
                stamp = (path if timestamp_from_config else path.parent).stat().st_mtime
            except OSError:
                stamp = 0.0
            matches.append((stamp, path.parent))
    return max(matches, key=lambda item: item[0])[1] if matches else None


def copy_pure_heuristic_schedule(
    *, scenario: Any, pure_run_dir: Path, destination: Path, batch_id: str,
    dry_run: bool, backup_existing: bool, backup_name: str, log_prefix: str,
) -> Path:
    """Validate required files, preserve requested backups, and record provenance.

    This copies a starting schedule. Fixing GMS or TMS is a separate solver
    option; a copied warm start alone imposes no maintenance constraint.
    """
    print(f"[{log_prefix}] warm-start copy {scenario.short_label}: {pure_run_dir} -> {destination}", flush=True)
    if dry_run:
        return destination
    source_config = pure_run_dir / "run_config.json"
    _read_current_ac_semantic_json(source_config, label="Pure-heuristic source run_config.json")
    required = _warm_start_files_required(scenario)
    missing = [name for name in required if not (pure_run_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Pure heuristic output is missing required warm-start files: {missing}")
    destination.mkdir(parents=True, exist_ok=True)
    backup_dir = destination / backup_name
    for name in (*required, *WARM_START_FILES_OPTIONAL):
        source, target = pure_run_dir / name, destination / name
        if not source.exists():
            continue
        if target.exists() and backup_existing:
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, backup_dir / name)
        shutil.copy2(source, target)
    manifest = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "batch_id": batch_id,
        "model_semantics": _current_ac_model_semantics(),
        "source_run_dir": str(pure_run_dir),
        "source_run_config": str(source_config),
        "destination": str(destination),
        "scenario": _jsonable(scenario.__dict__),
        "copied_files": [name for name in (*required, *WARM_START_FILES_OPTIONAL) if (destination / name).exists()],
    }
    (destination / "warm_start_source.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return destination


def validate_prepared_schedule(warm_dir: Path, scenario: Any, batch_id: str) -> None:
    """Check AC semantics, batch identity and required schedule files before optimization."""
    manifest = _read_current_ac_semantic_json(
        warm_dir / "warm_start_source.json",
        label="Warm-start provenance manifest",
    )
    _validate_manifest_batch_id(
        manifest,
        expected_batch_id=batch_id,
        label="Warm-start provenance manifest",
    )
    missing = [name for name in _warm_start_files_required(scenario) if not (warm_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Warm-start input missing for {scenario.short_label}: {warm_dir}; missing={missing}. "
            "Run --stage prepare-warm-start or --stage all first."
        )
