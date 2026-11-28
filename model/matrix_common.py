"""Shared parsing, naming, and workflow helpers for experiment matrix runners."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any


if __package__:
    from .network_build import AC_NETWORK_PARAMETERIZATION_ID, AC_NETWORK_PARAMETERIZATION_PATH_TAG
    from .network_reduction import (
        DEFAULT_NETWORK_REDUCTION_VARIANT,
        normalize_model_alias,
    )
else:
    from network_build import AC_NETWORK_PARAMETERIZATION_ID, AC_NETWORK_PARAMETERIZATION_PATH_TAG
    from network_reduction import (
        DEFAULT_NETWORK_REDUCTION_VARIANT,
        normalize_model_alias,
    )


def add_flow_arguments(parser):
    parser.add_argument(
        "--flow-formulation", choices=("theta", "cycle"), default="theta",
        help="AC OPF physics: angle/indicator or full cycle KVL (default: theta).",
    )


def flow_batch_id(batch_id: str, flow_formulation: str) -> str:
    """Keep cycle results separate from existing angle-formulation batches."""
    if flow_formulation not in {"theta", "cycle"}:
        raise ValueError(f"Unsupported matrix flow formulation: {flow_formulation}")
    if flow_formulation == "cycle" and not batch_id.endswith("_cycle"):
        return batch_id + "_cycle"
    return batch_id


NETWORK_MODES = {"opf", "ed_national"}
NATIONAL_CAPACITY_SOURCES = {"ntc", "line_aggregate"}
DEFAULT_NATIONAL_CAPACITY_SOURCE = "line_aggregate"
DEFAULT_NATIONAL_RESOURCE_MODEL_ALIAS = "k256"
TMS_GUROBI_PARAMETERS = {"MIP_FOCUS": 3, "HEURISTICS": 0.01}
CALENDAR_WINTER_WEEKS = [46, 47, 48, 49, 50, 51, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
WARM_START_FILES_REQUIRED_THERMAL = ("maint_groups_heuristic.csv",)
WARM_START_FILES_REQUIRED_LINE = (
    "maint_ac_corridors_heuristic.csv",
    "maint_dc_links_heuristic.csv",
)
WARM_START_FILES_OPTIONAL = (
    "maint_units_heuristic.csv",
    "heuristic_stats_heuristic.json",
    "heuristic_line_scores_heuristic.csv",
    "sa_trace_thermal_heuristic.csv",
    "sa_trace_lines_heuristic.csv",
    "sa_capacity_margin_heuristic.csv",
)


def _normalise_model_alias(
    value: str,
    *,
    network_reduction_variant: str = DEFAULT_NETWORK_REDUCTION_VARIANT,
) -> str:
    return normalize_model_alias(value, network_reduction_variant=network_reduction_variant)


def _normalise_national_capacity_source(value: str) -> str:
    raw = str(value).strip().lower().replace("-", "_")
    aliases = {
        "ntc": "ntc",
        "line": "line_aggregate",
        "lines": "line_aggregate",
        "line_capacity": "line_aggregate",
        "line_capacities": "line_aggregate",
        "line_aggregate": "line_aggregate",
        "aggregate": "line_aggregate",
        "aggregate_lines": "line_aggregate",
    }
    if raw not in aliases:
        allowed = ", ".join(sorted(NATIONAL_CAPACITY_SOURCES))
        raise ValueError(f"Unknown national capacity source {value!r}; use one of {allowed}.")
    return aliases[raw]


def _warm_start_files_required(scenario: Any) -> tuple[str, ...]:
    """Return the heuristic schedule files a warm start of ``scenario`` needs."""
    if bool(scenario.line_maint):
        return WARM_START_FILES_REQUIRED_THERMAL + WARM_START_FILES_REQUIRED_LINE
    return WARM_START_FILES_REQUIRED_THERMAL


def _current_ac_model_semantics() -> dict[str, str]:
    return {"ac_network_parameterization": AC_NETWORK_PARAMETERIZATION_ID}


def _read_current_ac_semantic_json(path: Path, *, label: str) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{label} is missing: {path}. Refusing an unversioned or legacy AC input."
        )
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"{label} must contain a JSON object: {path}")  # noqa: TRY004 - invalid file content

    semantics = document.get("model_semantics")
    marker = (
        semantics.get("ac_network_parameterization")
        if isinstance(semantics, dict)
        else None
    )
    if not marker:
        raise ValueError(
            f"{label} has no model_semantics.ac_network_parameterization marker: "
            f"{path}. Refusing an unversioned or legacy AC input."
        )
    if str(marker) != AC_NETWORK_PARAMETERIZATION_ID:
        raise ValueError(
            f"{label} uses incompatible AC network parameterization {marker!r}: "
            f"{path}; expected {AC_NETWORK_PARAMETERIZATION_ID!r}."
        )
    return document


def _validate_manifest_batch_id(
    document: dict[str, Any],
    *,
    expected_batch_id: str,
    label: str,
) -> None:
    expected = str(expected_batch_id).strip()
    actual = str(document.get("batch_id", "")).strip()
    if not actual:
        raise ValueError(f"{label} has no batch_id. Refusing an unversioned warm start.")
    if actual.casefold() != expected.casefold():
        raise ValueError(
            f"{label} belongs to batch_id {actual!r}; expected {expected!r}. "
            "Refusing a warm start from another batch."
        )


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(val) for key, val in value.items()}
    return value


def _normalise_network_mode(value: str) -> str:
    raw = str(value).strip().lower().replace("-", "_")
    aliases = {
        "opf": "opf",
        "dcopf": "opf",
        "national": "ed_national",
        "national_ed": "ed_national",
        "ed_national": "ed_national",
    }
    if raw not in aliases:
        allowed = ", ".join(sorted(NETWORK_MODES))
        raise ValueError(f"Unknown network mode {value!r}; use one of {allowed}.")
    return aliases[raw]




def _normalise_warm_start_namespace(value: str | None) -> tuple[str, ...]:
    if value is None:
        return ()
    raw = str(value).strip().replace("\\", "/").strip("/")
    if not raw:
        return ()
    invalid_chars = set('<>:"|?*')
    parts = tuple(raw.split("/"))
    if any(not part or part in {".", ".."} for part in parts):
        raise ValueError(f"Invalid warm-start namespace {value!r}.")
    if any(any(ch in invalid_chars for ch in part) for part in parts):
        raise ValueError(f"Invalid warm-start namespace {value!r}.")
    return parts


def _compact_label_token(value: str, *, max_len: int | None = None) -> str:
    token = "".join(ch if ch.isalnum() else "_" for ch in str(value).strip().lower())
    token = "_".join(part for part in token.split("_") if part)
    if max_len is not None:
        token = token[:max_len].rstrip("_")
    return token or "x"


def _warm_start_namespace_code(scenario: Any) -> str | None:
    """Keep historical result IDs stable independently of the input folder layout."""
    parts = [str(part).strip().lower() for part in scenario.warm_start_namespace]
    if scenario.thermal_cost_model != "flat":
        parts.append("eraa")
    token = schedule_heuristic_token(scenario.schedule_heuristic)
    if token:
        parts.append(token)
    if not parts:
        return None
    joined = "_".join(parts)
    aliases = {
        "export_guard": "eg",
        "no_export_guard": "ng",
    }
    return aliases.get(joined, _compact_label_token(joined, max_len=12))


def _objective_code(value: str) -> str:
    normalized = str(value).strip().lower().replace("-", "_")
    aliases = {
        "ens": "ens",
        "ens_self_supply": "ensss",
        "europe_reliability_index": "eri",
        "europe_reliability_ens": "eriens",
        "system_cost": "cost",
    }
    return aliases.get(normalized, _compact_label_token(normalized, max_len=12))


def _is_run_complete(run_dir: Path) -> bool:
    phase_times = run_dir / "phase_times.csv"
    if not phase_times.exists():
        return False
    try:
        return "optimization_total" in phase_times.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False


# Share of a border's transfer capacity that may be in maintenance at the same
# time, in every matrix run (2025, 2030, 2040). 1.0 allows the whole border, so
# the border rule does not restrict concurrent outages.
LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE = 1.0

# Parameters that change the results but are not part of the run names. A
# complete run computed with another value must not be skipped as done.
UNNAMED_RUN_PARAMETERS = ("LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE",)


def check_reusable_run(run_dir: Path, params: dict[str, Any]) -> None:
    """Refuse to reuse a complete run made with other unnamed parameters.

    ``params`` are the parameters the run would get now. Runs without a
    readable ``run_config.json`` or without the parameter pass unchecked.
    """
    try:
        stored = json.loads((Path(run_dir) / "run_config.json").read_text(encoding="utf-8")).get("params", {})
    except (OSError, ValueError, AttributeError):
        return
    changed = [
        f"{key}={stored[key]} (now {params[key]})"
        for key in UNNAMED_RUN_PARAMETERS
        if key in stored and key in params and stored[key] != params[key]
    ]
    if changed:
        raise RuntimeError(
            f"Complete run {run_dir} was computed with {', '.join(changed)}, which the run name does not show. "
            "Move the run directory away (or use --rerun-existing) so that it is computed again."
        )


def _is_heuristic_evaluation_complete(run_dir: Path, evaluation_suffix: str) -> bool:
    suffix = str(evaluation_suffix or "")
    return (Path(run_dir) / f"run_metrics{suffix}.csv").exists()


def _parse_scalar(value: str) -> Any:
    text = str(value).strip()
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        if any(token in text for token in (".", "e", "E")):
            return float(text)
        return int(text)
    except ValueError:
        return text


def _parse_gurobi_param_overrides(raw_values: Iterable[str] | None) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for raw in raw_values or []:
        if "=" not in str(raw):
            raise ValueError(f"Expected KEY=VALUE for --gurobi-param, got {raw!r}.")
        key, value = str(raw).split("=", 1)
        key = key.strip().upper()
        if not key:
            raise ValueError(f"Expected non-empty key for --gurobi-param, got {raw!r}.")
        overrides[key] = _parse_scalar(value)
    return overrides


def _apply_network_mode(params: dict[str, Any]) -> None:
    network_mode = _normalise_network_mode(params.get("NETWORK_MODE", "opf"))
    params["NETWORK_MODE"] = network_mode
    if network_mode == "opf":
        if params.get("FLOW_FORMULATION") is None:
            params["FLOW_FORMULATION"] = "theta" if bool(params.get("LINE_MAINT", False)) else "ptdf"
        return

    capacity_source = _normalise_national_capacity_source(
        params.get("NATIONAL_ED_CAPACITY_SOURCE", DEFAULT_NATIONAL_CAPACITY_SOURCE)
    )
    params["NATIONAL_ED_CAPACITY_SOURCE"] = capacity_source
    params["NTC"] = capacity_source == "ntc"
    params["LINE_MAINT"] = False
    params["FLOW_FORMULATION"] = "transport"
    params["EXACT_SINGLE_LINE_OUTAGE"] = False
    params["DISAGGREGATE_PARALLEL_AC_LINES"] = False
    params["FIX_THERMAL_MAINTENANCE_FROM_HEURISTIC"] = False
    params["FIX_LINE_MAINTENANCE_FROM_HEURISTIC"] = False
    params["EXACT_FIXED_SCHEDULE_EVALUATION"] = False
    params["N1_EVALUATION"] = False
    params["HEURISTIC_LINE_FLOW_SAMPLE_YEARS"] = 0
    params["HEURISTIC_FEASIBILITY_RECOURSE_LINE_REPAIR_MAX_ITER"] = 0


def _apply_fixed_tms_n1_overrides(
    params: dict[str, Any],
    *,
    scenario: Any,
    run_kind: str,
    fix_line_maintenance_from_heuristic: bool | None,
    n1_evaluation: bool | None,
    n1_evaluation_weather_years: list[int] | tuple[int, ...] | None,
    n1_evaluation_n_workers: int | None,
    n1_screening: bool | None,
    n1_screening_top_k_ac_corridors: int | None,
    n1_screening_loading_threshold: float | None,
    n1_include_ac_lines: bool | None,
    n1_include_dc_links: bool | None,
    sequence: str | None = None,
) -> None:
    is_opf_line_maintenance = _normalise_network_mode(scenario.network_mode) == "opf" and bool(
        scenario.line_maint
    )
    is_warm_optimization = run_kind == "opt_warm"
    final_kind = "opt_tms_warm" if sequence == "gms_tms" else "opt_gms_warm"
    is_n1_optimization = run_kind in {"opt_cold", "opt_warm", final_kind}

    if fix_line_maintenance_from_heuristic is not None and is_warm_optimization:
        params["FIX_LINE_MAINTENANCE_FROM_HEURISTIC"] = (
            bool(fix_line_maintenance_from_heuristic) and is_opf_line_maintenance and is_warm_optimization
        )
    if n1_evaluation is not None:
        params["N1_EVALUATION"] = bool(n1_evaluation) and is_opf_line_maintenance and is_n1_optimization
    if n1_evaluation_weather_years is not None:
        selected_years = [int(year) for year in n1_evaluation_weather_years]
        params["N1_EVALUATION_WEATHER_YEARS"] = selected_years or None
    if n1_evaluation_n_workers is not None:
        params["N1_EVALUATION_N_WORKERS"] = int(n1_evaluation_n_workers)
    if n1_screening is not None:
        params["N1_SCREENING"] = bool(n1_screening)
    if n1_screening_top_k_ac_corridors is not None:
        params["N1_SCREENING_TOP_K_AC_CORRIDORS"] = int(n1_screening_top_k_ac_corridors)
    if n1_screening_loading_threshold is not None:
        params["N1_SCREENING_LOADING_THRESHOLD"] = float(n1_screening_loading_threshold)
    if n1_include_ac_lines is not None:
        params["N1_INCLUDE_AC_LINES"] = bool(n1_include_ac_lines)
    if n1_include_dc_links is not None:
        params["N1_INCLUDE_DC_LINKS"] = bool(n1_include_dc_links)


# Cost-objective parameters in EUR/MWh. They mirror the solver defaults in
# solver_common.py; this module stays free of the solver import chain.
DEFAULT_VOLL_EUR_MWH = 7300.0
DEFAULT_DSR_ACTIVATION_COST_EUR_MWH = 500.0


LOAD_BLOCK_MANIFEST_NAME = "load_blocks_manifest.json"


def load_block_manifest_path(*, year: int, model_name: str) -> Path:
    """Manifest of the per-block load, RES and hydro inputs, relative to the input root."""
    return Path("load") / f"target_year_{int(year)}" / str(model_name) / "load_blocks" / LOAD_BLOCK_MANIFEST_NAME


def dispatched_load_blocks(
    load_blocks: int,
    *,
    line_maint: bool,
    heuristic: bool = False,
    fixed_lines: bool = False,
    tms_local_search: bool = False,
) -> int:
    """Load blocks a run dispatches; 0 is the weekly peak snapshot.

    A load-block batch covers several kinds of runs, and two of them keep the
    peak snapshot: the schedule heuristic, which builds its plan on that
    snapshot, and the compact MIP that schedules line maintenance (TMS). The
    network is planned for its most heavily loaded hour. Runs whose line
    schedule is fixed dispatch the blocks: the GMS stage of a sequential run and
    the evaluation of a heuristic schedule. The TMS local search dispatches them
    as well and decides on all of them, the annual cost every stage reports.
    Pass ``tms_local_search=True`` for the TMS annealing benchmarks too.
    """
    if bool(heuristic):
        return 0
    if bool(line_maint) and not (bool(fixed_lines) or bool(tms_local_search)):
        return 0
    return int(load_blocks or 0)


# Simulated annealing benchmarks (simulated_annealing.py), by objective.
ANNEALING_WORKFLOWS = {"sa_margin": "margin", "sa_cost": "system_cost", "sa_balance": "balance"}
GMS_STAGE_WORKFLOWS = ("benders", "mip", "sa_margin", "sa_cost")
TMS_STAGE_WORKFLOWS = ("local_search", "mip", "sa_cost", "sa_balance")
_ANNEALING_LABEL = re.compile(r"(sa_margin|sa_cost|sa_balance)(?:_s(\d+))?(?:_m(\d+))?")
_ANNEALING_TOKEN = {"margin": "m", "system_cost": "c", "balance": "b"}
# Schedule heuristics: the constructive heuristic, or simulated annealing from a
# random low-load start (simulated_annealing.solve_single_year_sa_schedule).
SCHEDULE_HEURISTICS = ("constructive", "sa")
_SCHEDULE_HEURISTIC_LABEL = re.compile(r"sa(?:_s(\d+))?(?:_m(\d+))?")


def schedule_heuristic_label(name: str | None, *, seed: int | None = None, max_moves: int | None = None) -> str:
    """Label of the schedule heuristic with the seed and budget of the SA heuristic."""
    if str(name or "constructive") == "constructive":
        return "constructive"
    if str(name) != "sa":
        raise ValueError(f"Unknown schedule heuristic {name!r}; use one of {SCHEDULE_HEURISTICS}.")
    label = f"sa_s{int(1 if seed is None else seed)}"
    return f"{label}_m{int(max_moves)}" if max_moves is not None else label


def parse_schedule_heuristic(label: str | None) -> tuple[str, int, int | None]:
    """(method, seed, move budget) of a schedule heuristic label."""
    if str(label or "constructive") == "constructive":
        return "constructive", 1, None
    match = _SCHEDULE_HEURISTIC_LABEL.fullmatch(str(label))
    if match is None:
        raise ValueError(f"Unknown schedule heuristic label {label!r}.")
    return "sa", int(match[1] or 1), (int(match[2]) if match[2] else None)


def schedule_heuristic_token(label: str | None) -> str:
    """Batch-id and warm-start token of the SA heuristic (``sa1``, ``sa1m5000``); empty for the constructive one."""
    method, seed, max_moves = parse_schedule_heuristic(label)
    if method == "constructive":
        return ""
    return f"sa{seed}m{max_moves}" if max_moves is not None else f"sa{seed}"


def schedule_warm_start_path(scenario: Any, input_namespace: str) -> Path:
    """Locate the schedule for this grid, weather sample, guard and heuristic."""
    path = (Path("warm_start/scenarios") / scenario.maintenance_year_profile
            / f"target_year_{scenario.year}" / input_namespace / scenario.weather_label)
    if scenario.network_mode != "opf":
        path = path / scenario.network_mode / str(scenario.national_capacity_source)
    path = path.joinpath(*scenario.warm_start_namespace)
    token = schedule_heuristic_token(scenario.schedule_heuristic)
    path /= "sa" if token else "own"
    # The flat fleet has different thermal group IDs from the class-based paper fleet.
    if scenario.thermal_cost_model == "flat":
        path /= "flat"
    if token and token != "sa1":
        path /= token
    return path


def existing_schedule_directory(directory: Path) -> Path:
    """Read an unmigrated constructive schedule, e.g. from an earlier FCR study."""
    if directory.parts[-2:] == ("own", "flat"):
        previous = directory.parent.parent
        fleet = "flat"
    elif directory.name == "own":
        previous = directory.parent / "eraa"
        fleet = "eraa_age_classes"
    else:
        return directory
    if directory.is_dir():
        return directory
    try:
        manifest = _read_current_ac_semantic_json(previous / "warm_start_source.json", label="Legacy warm start")
    except (OSError, ValueError):
        return directory
    scenario = manifest.get("scenario", {})
    if scenario.get("schedule_heuristic", "constructive") == "constructive" and scenario.get("thermal_cost_model", "flat") == fleet:
        return previous
    return directory


def apply_schedule_heuristic(params: dict[str, Any], label: str | None, *, run_kind: str) -> None:
    """Set the schedule heuristic of a run; a pure SA heuristic run takes its seed and budget."""
    method, seed, max_moves = parse_schedule_heuristic(label)
    params["SCHEDULE_HEURISTIC"] = method
    if run_kind == "heuristic_pure" and method == "sa":
        params.update(SA_SEED=seed, SA_MAX_MOVES=max_moves)


def annealing_workflow(workflow: str | None, *, seed: int | None = None, max_moves: int | None = None) -> str | None:
    """Stage workflow label with the seed and move budget of an annealing benchmark.

    Both are part of the label, so that runs with other seeds or budgets get
    their own run ids. Other workflows pass unchanged.
    """
    if workflow is None or str(workflow) not in ANNEALING_WORKFLOWS:
        return workflow
    label = f"{workflow}_s{int(1 if seed is None else seed)}"
    return f"{label}_m{int(max_moves)}" if max_moves is not None else label


def parse_annealing_workflow(workflow: str | None) -> tuple[str, int, int | None] | None:
    """(objective, seed, move budget) of an annealing label, None for other workflows."""
    match = _ANNEALING_LABEL.fullmatch(str(workflow or ""))
    if match is None:
        return None
    return ANNEALING_WORKFLOWS[match[1]], int(match[2] or 1), (int(match[3]) if match[3] else None)


def is_annealing_workflow(workflow: str | None) -> bool:
    return parse_annealing_workflow(workflow) is not None


def resolve_stage_workflows(args) -> None:
    """Put ``--sa-seed`` and ``--sa-max-moves`` into the stage workflow labels."""
    seed, max_moves = getattr(args, "sa_seed", None), getattr(args, "sa_max_moves", None)
    labels = [getattr(args, "gms_workflow", None), getattr(args, "tms_workflow", None)]
    heuristic = str(getattr(args, "schedule_heuristic", None) or "constructive")
    annealing = any(str(l) in ANNEALING_WORKFLOWS for l in labels) or heuristic == "sa"
    if (seed is not None or max_moves is not None) and not annealing:
        raise ValueError(
            "--sa-seed and --sa-max-moves need --schedule-heuristic sa or an sa_* --gms-workflow/--tms-workflow."
        )
    args.schedule_heuristic = schedule_heuristic_label(heuristic, seed=seed, max_moves=max_moves)
    if max_moves is not None and int(max_moves) < 1:
        raise ValueError("--sa-max-moves must be positive.")
    args.gms_workflow = annealing_workflow(labels[0], seed=seed, max_moves=max_moves)
    args.tms_workflow = annealing_workflow(labels[1], seed=seed, max_moves=max_moves)


def add_load_block_files(
    files: dict[str, Any],
    *,
    load_blocks: int,
    year: int,
    model_name: str,
) -> dict[str, Any]:
    """Point a run at its load-block inputs; ``load_blocks=0`` leaves ``files`` alone."""
    if int(load_blocks) <= 0:
        return files
    if int(load_blocks) == 1:
        raise ValueError("One load block is the single-snapshot model; use load_blocks=0.")
    return {
        **files, "LOAD_BLOCK_MANIFEST": str(load_block_manifest_path(year=year, model_name=model_name)),
        "LOAD_BLOCK_COUNT": int(load_blocks),
    }


def _apply_workflow(params: dict[str, Any], workflow: str) -> None:
    value = str(workflow).strip().lower()
    params["TMS_LOCAL_SEARCH"] = False
    params["SIMULATED_ANNEALING"] = False
    annealing = parse_annealing_workflow(value)
    if annealing is not None:
        # Benchmark for one stage of a sequential run; see simulated_annealing.py.
        objective, seed, max_moves = annealing
        params["BENDERS"] = False
        params.update(SIMULATED_ANNEALING=True, SA_OBJECTIVE=objective, SA_SEED=seed, SA_MAX_MOVES=max_moves)
    elif value == "benders":
        params["BENDERS"] = True
    elif value == "mip":
        params["BENDERS"] = False
    elif value == "local_search":
        # Only the TMS stage of a sequential cost run uses it; see tms_local_search.py.
        params["BENDERS"] = False
        params["TMS_LOCAL_SEARCH"] = True
    else:
        raise ValueError("workflow must be 'benders', 'mip', 'local_search' or an sa_margin/sa_cost label.")


def _workflow_token(workflow: str) -> str:
    """Short workflow name in run ids; Windows paths keep their length budget.

    Annealing labels become ``sam<seed>`` (margin), ``sac<seed>`` (cost) or
    ``sab<seed>`` (balance), followed by ``m<budget>`` if a move budget was given.
    """
    annealing = parse_annealing_workflow(workflow)
    if annealing is not None:
        objective, seed, max_moves = annealing
        token = f"sa{_ANNEALING_TOKEN[objective]}{seed}"
        return f"{token}m{max_moves}" if max_moves is not None else token
    return {"local_search": "ls"}.get(str(workflow), str(workflow))


def tms_stage_token(workflow: str, *, load_blocks: int = 0) -> str:
    """Run-id token of a TMS stage.

    The TMS stages that rank moves by dispatch (the local search and the cost
    annealing) decide on all load blocks. In a load-block run
    their token ends in ``b`` (``lsb``, ``sac1b``): earlier runs decided on the
    peak block only, and a rerun must not skip them as complete. Runs with the
    peak snapshot only are unchanged.
    """
    token = _workflow_token(workflow)
    annealing = parse_annealing_workflow(workflow)
    by_dispatch = str(workflow) == "local_search" or (annealing is not None and annealing[0] == "system_cost")
    return token + "b" if by_dispatch and int(load_blocks or 0) > 0 else token


def first_stage_token(
    run_kind: str, sequence: str | None, gms: str | None, tms: str | None, *, load_blocks: int = 0
) -> str:
    """Run-id token of an annealing first stage, for the second stage of a sequential run.

    The second stage reads the first stage's plan, so runs built on an
    annealing plan must not share a directory with runs built on the default
    solver's plan. A TMS first stage is named as in its own run id.
    """
    key = (run_kind, sequence)
    first = {("opt_tms_warm", "gms_tms"): gms, ("opt_gms_warm", "tms_gms"): tms}.get(key)
    if not is_annealing_workflow(first):
        return ""
    if key == ("opt_gms_warm", "tms_gms"):
        return tms_stage_token(first, load_blocks=load_blocks)
    return _workflow_token(first)


def add_stage_workflow_arguments(parser) -> None:
    parser.add_argument(
        "--gms-workflow",
        choices=list(GMS_STAGE_WORKFLOWS),
        default=None,
        help=(
            "Solver for the GMS stage with a fixed line schedule. Defaults to the configured workflow. "
            "sa_margin and sa_cost are simulated annealing benchmarks: sa_margin levels the capacity "
            "margin per country (EU-Flex), sa_cost minimizes system cost and needs --objective-preset system_cost."
        ),
    )
    parser.add_argument(
        "--tms-workflow",
        choices=list(TMS_STAGE_WORKFLOWS),
        default=None,
        help=(
            "Solver of the TMS stage of a sequential run, whose GMS plan is fixed "
            "(default: configured workflow). local_search moves single outages and accepts lower "
            "system cost, at equal cost lower loss cost; it needs --objective-preset system_cost. "
            "sa_cost ranks plans the same way with simulated annealing; sa_balance levels the outaged line "
            "capacity against the residual load without dispatch."
        ),
    )
    parser.add_argument(
        "--schedule-heuristic",
        choices=list(SCHEDULE_HEURISTICS),
        default="constructive",
        help=(
            "Heuristic that writes the schedule of the pure-heuristics stage. sa: simulated annealing from a "
            "random start in the low-load weeks (margin levelling for generators, line balance for lines); its "
            "runs get a batch-id suffix (sa<seed>) and their own warm-start namespace."
        ),
    )
    parser.add_argument(
        "--sa-seed",
        type=int,
        default=None,
        help="Random seed of the simulated annealing stages (default: 1); part of the run id.",
    )
    parser.add_argument(
        "--sa-max-moves",
        type=int,
        default=None,
        help=(
            "Move budget of the simulated annealing stages (default: 200000 for sa_margin, 5000 for "
            "sa_cost); the Gurobi time limit also stops the search. Part of the run id."
        ),
    )


def stage_workflow(run_kind: str, default: str, gms: str | None, tms: str | None) -> str:
    """Select a solver for the stage that has the complementary schedule fixed."""
    return {"opt_gms_warm": gms, "opt_tms_warm": tms}.get(run_kind) or default


THERMAL_COST_MODELS = ("flat", "eraa_age_classes")


def thermal_units_file_stem(thermal_cost_model: str = "flat") -> str:
    """File stem of the thermal unit table of a cost model.

    Class-based costs regroup the units, so their table gets its own file
    and leaves the flat-cost inputs and every schedule built on them intact.
    """
    model = str(thermal_cost_model or "flat")
    if model not in THERMAL_COST_MODELS:
        raise ValueError(f"Unknown thermal cost model {model!r}; use one of {THERMAL_COST_MODELS}.")
    return "thermal_units" if model == "flat" else f"thermal_units_{model}"


def cost_batch_id(
    batch_id: str,
    *,
    load_blocks: int = 0,
    voll_eur_mwh: float | None = None,
    thermal_cost_model: str = "flat",
    schedule_heuristic: str | None = None,
) -> str:
    """Keep load-block, VOLL-sensitivity, class-cost and SA-heuristic runs apart from the base batch.

    Run ids are built from the batch id, so without the suffix such runs would
    be skipped as complete or overwrite the single-snapshot results.
    """
    parts = [str(batch_id)]
    if str(thermal_cost_model or "flat") != "flat":
        parts.append({"eraa_age_classes": "eraa"}.get(str(thermal_cost_model), str(thermal_cost_model)))
    if int(load_blocks or 0) > 0:
        parts.append(f"lb{int(load_blocks)}")
    if voll_eur_mwh is not None:
        parts.append(f"voll{float(voll_eur_mwh):g}")
    token = schedule_heuristic_token(schedule_heuristic)
    if token:
        parts.append(token)
    return "_".join(parts)


# Canonical solver keys in lexicographic priority order. The Actual adapter
# explicitly restricts the set available in experiments on the observed fleet.
OBJECTIVE_ORDERS = {
    "ens": ("ens",),
    "ens_self_supply": ("ens_self_supply",),
    "ens_inertia": ("ens", "inertia_availability"),
    "europe_reliability_index": ("europe_reliability_index",),
    "europe_reliability_ens": ("europe_reliability_ens",),
    "europe_reliability_ens_inertia": ("europe_reliability_ens", "inertia_availability"),
    "inertia_availability": ("inertia_availability",),
    "system_cost": ("system_cost",),
}
TYNDP_OBJECTIVE_PRESETS = set(OBJECTIVE_ORDERS)

def _normalise_objective_preset(value: str, allowed_presets: set[str] = TYNDP_OBJECTIVE_PRESETS) -> str:
    """Normalize a preset without broadening a dataset's supported objectives."""
    preset = str(value).strip().lower().replace("-", "_")
    if preset not in allowed_presets:
        allowed = ", ".join(sorted(allowed_presets))
        raise ValueError(f"Unknown objective preset {value!r}; use one of {allowed}.")
    return preset


def matrix_run_id(*, model_code: str, scenario: Any, run_kind: str, stage: str, batch_id: str,
                  objective_preset: str, sequence: str | None, gms: str | None, tms: str | None,
                  fix_line_maintenance_from_heuristic: bool | None, n1_evaluation: bool | None) -> str:
    """Identify a schedule or solver stage, including the plan consumed by its successor."""
    suffix = [_compact_label_token(batch_id), _compact_label_token(AC_NETWORK_PARAMETERIZATION_PATH_TAG)]
    if run_kind in {"heuristic_pure", "heuristic_repair"}:
        token = "heur_sched" if run_kind == "heuristic_pure" else "heur_repair"
        return "_".join([model_code, token, *suffix])

    blocks = int(scenario.load_blocks or 0)
    workflow = tms_stage_token(stage, load_blocks=blocks) if run_kind == "opt_tms_warm" else _workflow_token(stage)
    workflow += first_stage_token(run_kind, sequence, gms, tms, load_blocks=blocks)
    parts = [model_code, workflow, _objective_code(objective_preset)]
    if run_kind == "opt_cold":
        return "_".join([*parts, "cold", *suffix])
    if run_kind in {"opt_tms_warm", "opt_gms_warm"}:
        if sequence == "gms_tms":
            parts.append("gmstms")
        tms_stage = run_kind == "opt_tms_warm"
        parts.extend(("seqtms", "fixedgms") if tms_stage else ("seqgms", "fixedtms"))
        # The N-1 report belongs to the final stage of the sequential experiment.
        if n1_evaluation and tms_stage == (sequence == "gms_tms"):
            parts.append("n1")
    elif run_kind == "opt_warm":
        if _normalise_network_mode(scenario.network_mode) == "opf" and scenario.line_maint:
            if fix_line_maintenance_from_heuristic:
                parts.append("fixedtms")
            if n1_evaluation:
                parts.append("n1")
    else:
        raise AssertionError(f"Unhandled run kind: {run_kind}")
    namespace = _warm_start_namespace_code(scenario)
    if namespace:
        parts.append(namespace)
    return "_".join([*parts, *suffix])


def add_solver_arguments(parser):
    """Configure Gurobi overrides and the Benders master/subproblem solve."""
    parser.add_argument(
        "--gurobi-threads",
        type=int,
        default=None,
        help="Set Gurobi Threads for each model solve. Useful when running multiple terminals.",
    )
    parser.add_argument(
        "--gurobi-method",
        type=int,
        default=None,
        help="Override Gurobi Method for each model solve, e.g. -1 default, 1 dual simplex, 2 barrier.",
    )
    parser.add_argument(
        "--gurobi-crossover",
        type=int,
        default=None,
        help="Override Gurobi Crossover for each model solve, e.g. 0 disables barrier crossover.",
    )
    parser.add_argument(
        "--gurobi-node-method",
        type=int,
        default=None,
        help="Override Gurobi NodeMethod for each model solve, e.g. 2 uses barrier at MIP nodes.",
    )
    parser.add_argument(
        "--gurobi-mip-focus",
        type=int,
        default=None,
        help="Override Gurobi MIPFocus for each model solve, e.g. 1 prioritizes feasible solutions.",
    )
    parser.add_argument(
        "--gurobi-cuts",
        type=int,
        default=None,
        help="Override Gurobi Cuts for each model solve.",
    )
    parser.add_argument(
        "--gurobi-heuristics",
        type=float,
        default=None,
        help="Override Gurobi Heuristics for each model solve, e.g. 0.1.",
    )
    parser.add_argument(
        "--gurobi-no-rel-heur-work",
        type=float,
        default=None,
        help="Override Gurobi NoRelHeurWork for each model solve.",
    )
    parser.add_argument(
        "--gurobi-param",
        action="append",
        default=[],
        help=(
            "Additional GUROBI_PARAMETERS override in KEY=VALUE form. "
            "May be repeated, e.g. --gurobi-param MIP_GAP=0.01."
        ),
    )
    parser.add_argument(
        "--benders-workers",
        type=int,
        default=None,
        help="Override BENDERS_N_WORKERS.",
    )
    parser.add_argument(
        "--benders-max-iterations",
        type=int,
        default=None,
        help="Override BENDERS_MAX_ITERATIONS for Benders optimization runs.",
    )
    parser.add_argument(
        "--benders-stabilization",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable trust-region stabilization for Benders master iterations.",
    )


def add_sequential_evaluation_arguments(parser):
    """Select the fixed schedule, sequential order and post-solve contingency evaluation."""
    sequence_group = parser.add_mutually_exclusive_group()
    sequence_group.add_argument(
        "--sequential-tms-gms",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "For OPF warm runs, first optimize TMS with heuristic GMS fixed and then optimize GMS "
            "with the resulting TMS fixed. National ED continues as one standard warm GMS run."
        ),
    )
    sequence_group.add_argument(
        "--sequential-gms-tms",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "For OPF warm runs, optimize GMS with heuristic TMS fixed, then optimize TMS "
            "with the optimized GMS fixed. National ED remains one warm GMS run."
        ),
    )
    parser.add_argument(
        "--fix-line-maintenance-from-heuristic",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override FIX_LINE_MAINTENANCE_FROM_HEURISTIC for OPF warm optimization runs. "
            "Sequential workflows always fix TMS in the GMS stage and free TMS in the TMS stage. "
            "National economic-dispatch scenarios always keep transmission maintenance disabled."
        ),
    )
    parser.add_argument(
        "--n1-evaluation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Run fixed-schedule N-1 postprocessing for OPF optimization runs. "
            "National economic-dispatch scenarios are skipped."
        ),
    )
    parser.add_argument(
        "--n1-evaluation-weather-years",
        nargs="*",
        type=int,
        default=None,
        help=(
            "Weather years for N-1 postprocessing. Omit the option, or pass it without values, "
            "to evaluate all configured weather years."
        ),
    )
    parser.add_argument(
        "--n1-evaluation-workers",
        type=int,
        default=None,
        help="Override N1_EVALUATION_N_WORKERS.",
    )
    parser.add_argument(
        "--n1-screening",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable N-1 contingency screening.",
    )
    parser.add_argument(
        "--n1-screening-top-k-ac-corridors",
        type=int,
        default=None,
        help="Override N1_SCREENING_TOP_K_AC_CORRIDORS.",
    )
    parser.add_argument(
        "--n1-screening-loading-threshold",
        type=float,
        default=None,
        help="Override N1_SCREENING_LOADING_THRESHOLD.",
    )
    parser.add_argument(
        "--n1-include-ac-lines",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include or exclude AC-line contingencies in N-1 postprocessing.",
    )
    parser.add_argument(
        "--n1-include-dc-links",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include or exclude DC-link contingencies in N-1 postprocessing.",
    )

def reuse_complete_run(run_dir: Path, params: dict[str, Any], *, rerun_existing: bool, label: str) -> bool:
    """Skip a finished compatible run and reject a partial directory before writing to it."""
    if rerun_existing or not run_dir.exists() or not any(run_dir.iterdir()):
        return False
    if _is_run_complete(run_dir):
        check_reusable_run(run_dir, params)
        print(f"[{label}] skip complete run: {run_dir}", flush=True)
        return True
    raise RuntimeError(
        f"Run directory already exists but does not look complete: {run_dir}. "
        "Use --rerun-existing to append/overwrite outputs in that directory, or use a new --batch-id."
    )
