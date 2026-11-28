"""Run the complete maintenance matrix for one network-reduction method.

The expansion workflow uses this matrix with the single-snapshot expected
energy-not-served (ENS) objective to supply maintenance schedules to GTEP.
For the six fixed-investment cost cases, use ``run_paper_cost.py``.

The phases call ``model/run_tyndp2024_matrix.py`` (2030/2040) and
``model/run_actual_2025_matrix.py`` (2025) on the input tree written by
``network_disaggregation/grid/run_requested_pipeline.py``. Outputs follow the
layout ``<output-root>/<network>/<year>/<profile>/<run>`` for all years.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from model.data_roots import (
    MAINTENANCE_INPUT_ROOT,
    MAINTENANCE_OUTPUT_ROOT,
)
from model.matrix_common import (
    ANNEALING_WORKFLOWS,
    DEFAULT_VOLL_EUR_MWH,
    GMS_STAGE_WORKFLOWS,
    SCHEDULE_HEURISTICS,
    TMS_GUROBI_PARAMETERS,
    TMS_STAGE_WORKFLOWS,
    add_flow_arguments,
    flow_batch_id,
)
from model.network_reduction import NETWORK_REDUCTION_VARIANTS
from model.tms_strengthening import add_tms_arguments, tms_cli_args, tms_options_from_args

DEFAULT_INPUT_ROOT = MAINTENANCE_INPUT_ROOT
DEFAULT_OUTPUT_ROOT = MAINTENANCE_OUTPUT_ROOT
PROFILES = ("jan_dec", "w17_w16")
GUARD_MODES = (
    ("export_guard", "eg", "--country-export-shortage-guard"),
    ("no_export_guard", "ng", "--no-country-export-shortage-guard"),
)
GUARD_KEYS = tuple(guard[0] for guard in GUARD_MODES)
PHASES = (
    ("tyndp", "opf"),
    ("tyndp", "ed_national"),
    ("actual", "opf"),
    ("actual", "ed_national"),
)
PHASE_KEYS = tuple(f"{dataset}_{network_mode}" for dataset, network_mode in PHASES)
STEP_KEYS = (
    "pure_heuristics",
    "evaluate_export_guard",
    "prepare_export_guard",
    "optimize_export_guard",
    "evaluate_no_export_guard",
    "prepare_no_export_guard",
    "optimize_no_export_guard",
)

COMMON_GUROBI_PARAMETERS: tuple[tuple[str, str], ...] = (
    ("MIP_GAP", "0.005"),
    ("METHOD", "2"),
    ("PRESOLVE", "2"),
    ("INTEGRALITY_FOCUS", "0"),
    ("NUMERIC_FOCUS", "1"),
)
# Let the OPF runners select MIP_FOCUS and HEURISTICS separately for TMS and GMS.
OPF_GUROBI_PARAMETERS = (*COMMON_GUROBI_PARAMETERS, ("CUTS", "3"))
NATIONAL_GUROBI_PARAMETERS = (*COMMON_GUROBI_PARAMETERS, ("MIP_FOCUS", "3"), ("CUTS", "2"))


@dataclass(frozen=True)
class Step:
    """One matrix invocation and the log that records its output."""
    key: str
    label: str
    command: list[str]
    log_path: Path


class StatusWriter:
    """Serialize concurrent stage updates and replace the status file atomically for readers."""
    def __init__(self, path: Path, data: dict[str, Any]) -> None:
        self.path = path
        self.data = data
        self.lock = threading.Lock()
        self.write()

    def update(self, callback) -> None:
        with self.lock:
            callback(self.data)
            self.data["updated_at"] = _now()
            self.write()

    def write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.data, indent=2, ensure_ascii=True)
        tmp = self.path.with_name(
            f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.{time.monotonic_ns()}.tmp"
        )
        tmp.write_text(payload, encoding="utf-8")
        for attempt in range(21):
            try:
                tmp.replace(self.path)
                break
            except PermissionError:
                if attempt == 20:
                    raise
                time.sleep(0.1)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _profile_code(profile: str) -> str:
    return "jd" if profile == "jan_dec" else "w17"


def _batch_base(
    run_tag: str,
    *,
    dataset: str,
    network_mode: str,
    profile: str,
    compact: bool,
) -> str:
    if not compact:
        mode_code = "opf" if network_mode == "opf" else "nat"
        return f"{run_tag}_{dataset}_{mode_code}_{_profile_code(profile)}"
    dataset_code = "t" if dataset == "tyndp" else "a"
    mode_code = "o" if network_mode == "opf" else "n"
    profile_code = "j" if profile == "jan_dec" else "w"
    return f"{run_tag}_{dataset_code}{mode_code}{profile_code}"


def _phase_key(dataset: str, network_mode: str) -> str:
    return f"{dataset}_{network_mode}"


def _gurobi_args(network_mode: str) -> list[str]:
    is_opf = network_mode == "opf"
    parameters = OPF_GUROBI_PARAMETERS if is_opf else NATIONAL_GUROBI_PARAMETERS
    args = [
        "--gurobi-time-limit-s",
        "14400",
        "--gurobi-threads",
        "12",
    ]
    if not is_opf:
        args.extend(["--gurobi-heuristics", "0.01"])
    for key, value in parameters:
        args.extend(["--gurobi-param", f"{key}={value}"])
    return args


def stage_workflows(
    network_mode: str, objective_preset: str, gms_workflow: str | None = None, tms_workflow: str | None = None
) -> tuple[str | None, str | None]:
    """Solvers of the two stages of a sequential OPF run (None: the runner's default).

    Cost runs default to Benders for the GMS stage (line schedule fixed, load
    blocks dispatched) and the local search for the TMS stage (GMS plan fixed,
    all selected load blocks). ``--gms-workflow`` and ``--tms-workflow`` override them,
    e.g. with the simulated annealing benchmarks.
    """
    if network_mode != "opf":
        return None, None
    cost = str(objective_preset) == "system_cost"
    return gms_workflow or ("benders" if cost else None), tms_workflow or ("local_search" if cost else None)


def _common_command(
    *,
    python_exe: Path,
    input_root: Path,
    output_root: Path,
    dataset: str,
    network_mode: str,
    profile: str,
    network_reduction_variant: str,
    models: Sequence[str],
    years: Sequence[int],
    model_name_k128: str | None = None,
    model_name_k256: str | None = None,
    national_resource_model: str = "k256",
    line_max_loading_factor: float = 0.7,
    flow_formulation: str = "theta",
    objective_preset: str = "ens",
    thermal_cost_model: str = "flat",
    load_blocks: int = 0,
    voll_eur_mwh: float | None = None,
    gms_workflow: str | None = None,
    tms_workflow: str | None = None,
    sa_seed: int | None = None,
    sa_max_moves: int | None = None,
    schedule_heuristic: str = "constructive",
) -> list[str]:
    # The matrix runners append a batch suffix for each of these options, to
    # --batch-id and --warm-start-source-batch-id alike, so every step of a
    # phase must receive the same set.
    cost_options: list[str] = []
    if int(load_blocks) > 0:
        cost_options.extend(["--load-blocks", str(int(load_blocks))])
    if voll_eur_mwh is not None:
        cost_options.extend(["--voll-eur-mwh", f"{float(voll_eur_mwh):g}"])
    if str(thermal_cost_model) != "flat":
        cost_options.extend(["--thermal-cost-model", str(thermal_cost_model)])
    gms, tms = stage_workflows(network_mode, objective_preset, gms_workflow, tms_workflow)
    if gms:
        cost_options.extend(["--gms-workflow", gms])
    if tms:
        cost_options.extend(["--tms-workflow", tms])
    # Seed and budget of the annealing benchmarks go into the run ids, not the
    # batch ids, so the heuristic warm start of the batch stays shared.
    if str(schedule_heuristic) != "constructive":
        cost_options.extend(["--schedule-heuristic", str(schedule_heuristic)])
    if sa_seed is not None:
        cost_options.extend(["--sa-seed", str(int(sa_seed))])
    if sa_max_moves is not None:
        cost_options.extend(["--sa-max-moves", str(int(sa_max_moves))])
    common = [
        "--models",
        *models,
        "--network-modes",
        network_mode,
        "--maintenance-year-profiles",
        profile,
        "--network-reduction-variant",
        network_reduction_variant,
        "--national-capacity-source",
        "line_aggregate",
        "--national-resource-model",
        national_resource_model,
        "--objective-preset",
        str(objective_preset),
        *cost_options,
        "--line-max-loading-factor",
        str(float(line_max_loading_factor)),
        "--flow-formulation",
        flow_formulation,
        "--exact-evaluation-workers",
        "48",
        "--no-n1-evaluation",
        *_gurobi_args(network_mode),
    ]
    if model_name_k128:
        common.extend(["--model-name-k128", model_name_k128])
    if model_name_k256:
        common.extend(["--model-name-k256", model_name_k256])
    if dataset == "tyndp":
        return [
            str(python_exe),
            "model/run_tyndp2024_matrix.py",
            "--years",
            *(str(year) for year in years),
            "--weather",
            "k07",
            *common,
            "--dir-base",
            str(input_root),
            "--dir-out",
            str(output_root),
        ]
    if dataset == "actual":
        return [
            str(python_exe),
            "model/run_actual_2025_matrix.py",
            *common,
            "--weather-years",
            *(str(year) for year in range(2016, 2026)),
            "--workflow",
            "mip",
            "--run-kinds",
            "warm",
            "--line-maint",
            "--no-long-revisions",
            "--input-root",
            str(input_root),
            "--output-root",
            str(output_root),
        ]
    raise ValueError(f"Unsupported dataset: {dataset}")


def build_steps(
    *,
    python_exe: Path,
    input_root: Path,
    output_root: Path,
    log_root: Path,
    run_tag: str,
    dataset: str,
    network_mode: str,
    profile: str,
    network_reduction_variant: str,
    dry_run: bool,
    models: Sequence[str] = ("k128", "k256"),
    years: Sequence[int] = (2030, 2040),
    model_name_k128: str | None = None,
    model_name_k256: str | None = None,
    national_resource_model: str = "k256",
    guards: Sequence[str] = GUARD_KEYS,
    rerun_existing: bool = False,
    backup_existing_warm_start: bool = True,
    line_max_loading_factor: float = 0.7,
    warm_start_source_run_tag: str | None = None,
    compact_batch_ids: bool = False,
    tms_strengthening: dict | None = None,
    flow_formulation: str = "theta",
    objective_preset: str = "ens",
    thermal_cost_model: str = "flat",
    load_blocks: int = 0,
    voll_eur_mwh: float | None = None,
    gms_workflow: str | None = None,
    tms_workflow: str | None = None,
    sa_seed: int | None = None,
    sa_max_moves: int | None = None,
    schedule_heuristic: str = "constructive",
) -> list[Step]:
    """Build the ordered matrix commands for one dataset, network mode and maintenance calendar."""
    common = _common_command(
        python_exe=python_exe,
        input_root=input_root,
        output_root=output_root,
        dataset=dataset,
        network_mode=network_mode,
        profile=profile,
        network_reduction_variant=network_reduction_variant,
        models=models,
        years=years,
        model_name_k128=model_name_k128,
        model_name_k256=model_name_k256,
        national_resource_model=national_resource_model,
        line_max_loading_factor=line_max_loading_factor,
        flow_formulation=flow_formulation,
        objective_preset=objective_preset,
        thermal_cost_model=thermal_cost_model,
        load_blocks=load_blocks,
        voll_eur_mwh=voll_eur_mwh,
        gms_workflow=gms_workflow,
        tms_workflow=tms_workflow,
        sa_seed=sa_seed,
        sa_max_moves=sa_max_moves,
        schedule_heuristic=schedule_heuristic,
    )
    if rerun_existing:
        common = [*common, "--rerun-existing"]
    if not backup_existing_warm_start:
        common = [*common, "--no-backup-existing-warm-start"]
    batch_base = _batch_base(
        run_tag,
        dataset=dataset,
        network_mode=network_mode,
        profile=profile,
        compact=compact_batch_ids,
    )
    heuristic_suffix = "h" if compact_batch_ids else "heur"
    heuristic_batch = flow_batch_id(f"{batch_base}_{heuristic_suffix}", flow_formulation)
    warm_start_batch_base = _batch_base(
        warm_start_source_run_tag or run_tag,
        dataset=dataset,
        network_mode=network_mode,
        profile=profile,
        compact=compact_batch_ids,
    )
    warm_start_source_batch = f"{warm_start_batch_base}_{heuristic_suffix}"
    if warm_start_source_run_tag is None:
        warm_start_source_batch = flow_batch_id(warm_start_source_batch, flow_formulation)
    phase_log_dir = log_root / _phase_key(dataset, network_mode) / profile
    raw_steps: list[tuple[str, str, list[str]]] = [
        (
            "pure_heuristics",
            f"{dataset} {network_mode} {profile} pure-heuristics",
            [*common, "--stage", "pure-heuristics", "--batch-id", heuristic_batch],
        )
    ]
    selected_guards = set(guards)
    for guard_name, guard_code, guard_flag in GUARD_MODES:
        if guard_name not in selected_guards:
            continue
        raw_steps.extend(
            [
                (
                    f"evaluate_{guard_name}",
                    f"{dataset} {network_mode} {profile} evaluate-heuristics {guard_name}",
                    [
                        *common,
                        guard_flag,
                        "--stage",
                        "evaluate-heuristics",
                        "--batch-id",
                        heuristic_batch,
                        "--heuristic-evaluation-suffix",
                        f"_heuristic_eval_{guard_name}",
                    ],
                ),
                (
                    f"prepare_{guard_name}",
                    f"{dataset} {network_mode} {profile} prepare-warm-start {guard_name}",
                    [
                        *common,
                        guard_flag,
                        "--stage",
                        "prepare-warm-start",
                        "--batch-id",
                        heuristic_batch,
                        "--warm-start-namespace",
                        guard_name,
                    ],
                ),
                (
                    f"optimize_{guard_name}",
                    f"{dataset} {network_mode} {profile} warm-optimizations {guard_name}",
                    [
                        *common,
                        *(["--sequential-gms-tms", *tms_cli_args(tms_strengthening)] if network_mode == "opf" else []),
                        guard_flag,
                        "--stage",
                        "warm-optimizations",
                        "--batch-id",
                        f"{batch_base}_{guard_code}",
                        "--warm-start-source-batch-id",
                        warm_start_source_batch,
                        "--warm-start-namespace",
                        guard_name,
                    ],
                ),
            ]
        )
    steps: list[Step] = []
    for index, (key, label, command) in enumerate(raw_steps, start=1):
        if dry_run:
            command = [*command, "--dry-run"]
        steps.append(
            Step(
                key=key,
                label=label,
                command=command,
                log_path=phase_log_dir / f"{index:02d}_{key}.log",
            )
        )
    return steps


def _set_step_state(
    data: dict[str, Any],
    *,
    phase_key: str,
    profile: str,
    step_key: str,
    state: str,
    returncode: int | None = None,
) -> None:
    profile_data = data["phases"][phase_key]["profiles"][profile]
    if state in {"running", "failed"}:
        profile_data["state"] = state
    for step in profile_data["steps"]:
        if step["key"] != step_key:
            continue
        step["state"] = state
        if state == "running":
            step["started_at"] = _now()
            profile_data["current_step"] = step_key
        else:
            step["ended_at"] = _now()
            step["returncode"] = returncode
            profile_data["current_step"] = None
        break


def _run_profile(
    *,
    repo_root: Path,
    phase_key: str,
    profile: str,
    steps: list[Step],
    status: StatusWriter,
) -> None:
    """Run the steps of one calendar in order and record the outcome of each command."""
    for step in steps:
        step.log_path.parent.mkdir(parents=True, exist_ok=True)
        status.update(
            lambda data, step=step: _set_step_state(
                data,
                phase_key=phase_key,
                profile=profile,
                step_key=step.key,
                state="running",
            )
        )
        with step.log_path.open("w", encoding="utf-8") as log:
            log.write(f"[{_now()}] COMMAND {' '.join(step.command)}\n")
            log.flush()
            completed = subprocess.run(
                step.command,
                cwd=repo_root,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        state = "completed" if completed.returncode == 0 else "failed"
        status.update(
            lambda data, step=step, state=state, rc=completed.returncode: _set_step_state(
                data,
                phase_key=phase_key,
                profile=profile,
                step_key=step.key,
                state=state,
                returncode=rc,
            )
        )
        if completed.returncode != 0:
            raise RuntimeError(f"{step.label} failed with return code {completed.returncode}")
    status.update(
        lambda data: data["phases"][phase_key]["profiles"][profile].update(
            {"state": "completed", "ended_at": _now(), "current_step": None}
        )
    )


def _initial_status(args: argparse.Namespace, phase_steps: dict[str, dict[str, list[Step]]]) -> dict[str, Any]:
    phases: dict[str, Any] = {}
    for dataset, network_mode in PHASES:
        key = _phase_key(dataset, network_mode)
        phases[key] = {
            "dataset": dataset,
            "network_mode": network_mode,
            "state": "pending",
            "profiles": {
                profile: {
                    "state": "pending",
                    "current_step": None,
                    "steps": [
                        {
                            "key": step.key,
                            "label": step.label,
                            "state": "pending",
                            "command": step.command,
                            "log_file": str(step.log_path),
                        }
                        for step in phase_steps[key][profile]
                    ],
                }
                for profile in args.profiles
            },
        }
    return {
        "run_tag": args.run_tag,
        "source_run_tag": args.source_run_tag,
        "state": "pending",
        "created_at": _now(),
        "updated_at": _now(),
        "repo_root": str(args.repo_root),
        "python_exe": str(args.python_exe),
        "input_root": str(args.input_root),
        "output_root": str(args.output_root),
        "network_reduction_variant": args.network_reduction_variant,
        "log_root": str(args.log_root),
        "dry_run": bool(args.dry_run),
        "rerun_existing": bool(args.rerun_existing),
        "backup_existing_warm_start": bool(args.backup_existing_warm_start),
        "resume_from_phase": args.resume_from_phase,
        "resume_from_step": args.resume_from_step,
        "resume_warm_start_source_run_tag": args.resume_warm_start_source_run_tag,
        "compact_batch_ids": bool(args.compact_batch_ids),
        "configuration": {
            "output_layout": "network/year/profile/run",
            "profiles": list(args.profiles),
            "phases": list(args.phases),
            "models": list(args.models),
            "tyndp_years": list(args.years),
            "model_name_k128": args.model_name_k128,
            "model_name_k256": args.model_name_k256,
            "national_resource_model": args.national_resource_model,
            "network_reduction_variant": args.network_reduction_variant,
            "guards": list(args.guards),
            "objective": str(args.objective_preset),
            "thermal_cost_model": str(args.thermal_cost_model),
            "load_blocks": int(args.load_blocks),
            "voll_eur_mwh": DEFAULT_VOLL_EUR_MWH if args.voll_eur_mwh is None else float(args.voll_eur_mwh),
            "opf_gms_workflow": stage_workflows("opf", args.objective_preset, args.gms_workflow, None)[0] or "mip",
            "opf_tms_workflow": stage_workflows("opf", args.objective_preset, None, args.tms_workflow)[1] or "mip",
            "schedule_heuristic": args.schedule_heuristic,
            "sa_seed": args.sa_seed,
            "sa_max_moves": args.sa_max_moves,
            "line_max_loading_factor": float(args.line_max_loading_factor),
            "compact_batch_ids": bool(args.compact_batch_ids),
            "n1_evaluation": False,
            "opf_sequential_order": "gms_tms",
            "time_limit_s_per_solve": 14400,
            "threads_per_solve": 12,
            "opf_gurobi": {
                "MIP_GAP": 0.005,
                "METHOD": 2,
                "PRESOLVE": 2,
                "HEURISTICS": 0.1,
                "MIP_FOCUS": 1,
                "INTEGRALITY_FOCUS": 0,
                "NUMERIC_FOCUS": 1,
                "CUTS": 3,
            },
            "opf_tms_gurobi_overrides": dict(TMS_GUROBI_PARAMETERS),
            "tms_strengthening_overrides": tms_options_from_args(args),
            "opf_flow_formulation": args.flow_formulation,
            "national_gurobi": {
                "MIP_GAP": 0.005,
                "METHOD": 2,
                "PRESOLVE": 2,
                "HEURISTICS": 0.01,
                "MIP_FOCUS": 3,
                "INTEGRALITY_FOCUS": 0,
                "NUMERIC_FOCUS": 1,
                "CUTS": 2,
            },
        },
        "phases": phases,
    }


def _parse_args() -> argparse.Namespace:
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_tms_arguments(parser)
    add_flow_arguments(parser)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--python-exe", type=Path, default=Path(sys.executable))
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Store runs below <network>/<year>/<profile>. Default: {DEFAULT_OUTPUT_ROOT}.",
    )
    parser.add_argument(
        "--network-reduction-variant",
        choices=NETWORK_REDUCTION_VARIANTS,
        required=True,
        help=(
            "Network-reduction input family to use for k128, k256, and the "
            "national resource aggregation."
        ),
    )
    parser.add_argument("--run-tag", default=f"maintenance_{timestamp}")
    parser.add_argument(
        "--source-run-tag",
        default=None,
        help="Batch-ID prefix used to locate existing outputs when resuming (defaults to --run-tag).",
    )
    parser.add_argument(
        "--resume-warm-start-source-run-tag",
        default=None,
        help=(
            "Heuristic batch prefix used by optimizations in the resumed phase. "
            "This allows short new output ids to reuse already exported warm starts."
        ),
    )
    parser.add_argument("--log-root", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rerun-existing", action="store_true")
    parser.add_argument(
        "--no-backup-existing-warm-start",
        dest="backup_existing_warm_start",
        action="store_false",
        help="Replace existing warm-start files with the current pure-heuristic schedules without creating backups.",
    )
    parser.set_defaults(backup_existing_warm_start=True)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--guards", nargs="+", choices=GUARD_KEYS, default=list(GUARD_KEYS))
    parser.add_argument(
        "--objective-preset",
        default="ens",
        help=(
            "Objective preset passed to every matrix step (general matrix default: ens). "
            "system_cost minimizes dispatch cost plus VOLL-priced ENS."
        ),
    )
    parser.add_argument(
        "--thermal-cost-model",
        choices=("flat", "eraa_age_classes"),
        default="flat",
        help="Thermal unit table for the selected case; eraa_age_classes needs its prepared unit file.",
    )
    parser.add_argument(
        "--load-blocks",
        type=int,
        default=0,
        help="Dispatch this many load blocks per week (0: peak snapshot); needs the prepared block inputs.",
    )
    parser.add_argument(
        "--voll-eur-mwh",
        type=float,
        default=None,
        help="Value of lost load of the system_cost objective in EUR/MWh (matrix default: 7300).",
    )
    parser.add_argument(
        "--gms-workflow",
        choices=list(GMS_STAGE_WORKFLOWS),
        default=None,
        help=(
            "Solver of the GMS stage of the OPF phases (default: benders for system_cost, else the runner's mip). "
            "sa_margin and sa_cost are the simulated annealing benchmarks."
        ),
    )
    parser.add_argument(
        "--tms-workflow",
        choices=list(TMS_STAGE_WORKFLOWS),
        default=None,
        help="Solver of the TMS stage of the OPF phases (default: local_search for system_cost, else mip).",
    )
    parser.add_argument(
        "--schedule-heuristic",
        choices=list(SCHEDULE_HEURISTICS),
        default="constructive",
        help="Schedule heuristic of the pure-heuristics step; sa replaces the constructive heuristic by annealing.",
    )
    parser.add_argument("--sa-seed", type=int, default=None, help="Seed of the annealing stages (default: 1).")
    parser.add_argument(
        "--sa-max-moves", type=int, default=None, help="Move budget of the annealing stages (runner default)."
    )
    parser.add_argument(
        "--line-max-loading-factor",
        type=float,
        default=0.7,
        help="Fraction of nominal line capacity available to the optimization (default: 0.7; 0 < value <= 1).",
    )
    parser.add_argument(
        "--compact-batch-ids",
        action="store_true",
        help="Use short, collision-safe matrix batch IDs for path-length-constrained output roots.",
    )
    parser.add_argument(
        "--phases",
        nargs="+",
        choices=PHASE_KEYS,
        default=list(PHASE_KEYS),
        help="Pipeline phases to execute, in the standard phase order.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("k128", "k256"),
        default=["k128", "k256"],
        help="Reduced-network models used by OPF phases.",
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        choices=(2030, 2040),
        default=[2030, 2040],
        help="TYNDP target years used by TYNDP phases.",
    )
    parser.add_argument(
        "--model-name-k128",
        default=None,
        help="Optional k128 input-directory override forwarded to the matrix runners.",
    )
    parser.add_argument(
        "--model-name-k256",
        default=None,
        help="Optional k256 input-directory override forwarded to the matrix runners.",
    )
    parser.add_argument(
        "--national-resource-model",
        choices=("k128", "k256"),
        default="k256",
        help="Input model aggregated for national ED (k128 for input families without a k256 case).",
    )
    parser.add_argument("--resume-from-phase", choices=PHASE_KEYS)
    parser.add_argument("--resume-from-step", choices=STEP_KEYS)
    args = parser.parse_args()
    if args.resume_from_step and not args.resume_from_phase:
        parser.error("--resume-from-step requires --resume-from-phase")
    if args.resume_warm_start_source_run_tag and not args.resume_from_phase:
        parser.error("--resume-warm-start-source-run-tag requires --resume-from-phase")
    if args.resume_warm_start_source_run_tag and not str(args.resume_from_step or "").startswith("optimize_"):
        parser.error("--resume-warm-start-source-run-tag requires an optimize_* --resume-from-step")
    if not 0.0 < args.line_max_loading_factor <= 1.0:
        parser.error("--line-max-loading-factor must be greater than 0 and at most 1")
    annealing = [w for w in (args.gms_workflow, args.tms_workflow) if w in ANNEALING_WORKFLOWS]
    if (args.sa_seed is not None or args.sa_max_moves is not None) and not (
            annealing or args.schedule_heuristic == "sa"):
        parser.error("--sa-seed and --sa-max-moves need --schedule-heuristic sa or an sa_* stage workflow")
    if "sa_cost" in annealing and args.objective_preset != "system_cost":
        parser.error("sa_cost ranks plans by cost; it needs --objective-preset system_cost")
    if args.tms_workflow == "local_search" and args.objective_preset != "system_cost":
        parser.error("--tms-workflow local_search needs --objective-preset system_cost")
    args.phases = list(dict.fromkeys(args.phases))
    args.guards = list(dict.fromkeys(args.guards))
    args.models = list(dict.fromkeys(args.models))
    args.years = list(dict.fromkeys(args.years))
    if args.resume_from_phase and args.resume_from_phase not in args.phases:
        parser.error("--resume-from-phase must be included in --phases")
    if args.source_run_tag is None:
        args.source_run_tag = args.run_tag
    args.repo_root = args.repo_root.resolve()
    if args.log_root is None:
        args.log_root = args.repo_root / "run_logs" / "maintenance_pipeline" / args.run_tag
    else:
        args.log_root = args.log_root.resolve()
    return args


def _execution_plan(
    phase_steps: dict[str, dict[str, list[Step]]],
    *,
    selected_phase_keys: Sequence[str] = PHASE_KEYS,
    resume_from_phase: str | None = None,
    resume_from_step: str | None = None,
) -> tuple[list[tuple[str, str]], dict[str, dict[str, list[Step]]]]:
    selected_key_set = set(selected_phase_keys)
    selected_phases = [
        phase for phase in PHASES if _phase_key(*phase) in selected_key_set
    ]
    if resume_from_phase:
        phase_index = next(
            index
            for index, phase in enumerate(selected_phases)
            if _phase_key(*phase) == resume_from_phase
        )
        selected_phases = selected_phases[phase_index:]
    execution_steps = {
        key: {profile: list(steps) for profile, steps in profiles.items()}
        for key, profiles in phase_steps.items()
    }
    if resume_from_step:
        phase_key = resume_from_phase
        assert phase_key is not None
        for profile in execution_steps[phase_key]:
            steps = execution_steps[phase_key][profile]
            step_index = next(index for index, step in enumerate(steps) if step.key == resume_from_step)
            execution_steps[phase_key][profile] = steps[step_index:]
    return selected_phases, execution_steps


def _mark_skipped_work(
    status_data: dict[str, Any],
    *,
    selected_phases: list[tuple[str, str]],
    execution_steps: dict[str, dict[str, list[Step]]],
) -> None:
    selected_keys = {_phase_key(dataset, network_mode) for dataset, network_mode in selected_phases}
    for phase_key, phase_data in status_data["phases"].items():
        if phase_key not in selected_keys:
            phase_data["state"] = "skipped"
            for profile_data in phase_data["profiles"].values():
                profile_data["state"] = "skipped"
                for step_data in profile_data["steps"]:
                    step_data["state"] = "skipped"
            continue
        for profile in phase_data["profiles"]:
            selected_step_keys = {step.key for step in execution_steps[phase_key][profile]}
            for step_data in phase_data["profiles"][profile]["steps"]:
                if step_data["key"] not in selected_step_keys:
                    step_data["state"] = "skipped"


def main() -> int:
    args = _parse_args()
    if not args.input_root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {args.input_root}")
    args.log_root.mkdir(parents=True, exist_ok=False)

    phase_steps: dict[str, dict[str, list[Step]]] = {}
    for dataset, network_mode in PHASES:
        key = _phase_key(dataset, network_mode)
        phase_steps[key] = {
            profile: build_steps(
                tms_strengthening=tms_options_from_args(args),
                flow_formulation=args.flow_formulation,
                python_exe=args.python_exe,
                input_root=args.input_root,
                output_root=args.output_root,
                log_root=args.log_root,
                run_tag=args.source_run_tag,
                dataset=dataset,
                network_mode=network_mode,
                profile=profile,
                network_reduction_variant=args.network_reduction_variant,
                models=args.models,
                years=args.years,
                model_name_k128=args.model_name_k128,
                model_name_k256=args.model_name_k256,
                national_resource_model=args.national_resource_model,
                guards=args.guards,
                dry_run=bool(args.dry_run),
                rerun_existing=bool(args.rerun_existing),
                backup_existing_warm_start=bool(args.backup_existing_warm_start),
                line_max_loading_factor=float(args.line_max_loading_factor),
                warm_start_source_run_tag=(
                    args.resume_warm_start_source_run_tag
                    if key == args.resume_from_phase
                    else None
                ),
                compact_batch_ids=bool(args.compact_batch_ids),
                objective_preset=str(args.objective_preset),
                thermal_cost_model=str(args.thermal_cost_model),
                load_blocks=int(args.load_blocks),
                voll_eur_mwh=args.voll_eur_mwh,
                gms_workflow=args.gms_workflow,
                tms_workflow=args.tms_workflow,
                sa_seed=args.sa_seed,
                sa_max_moves=args.sa_max_moves,
                schedule_heuristic=args.schedule_heuristic,
            )
            for profile in args.profiles
        }

    selected_phases, execution_steps = _execution_plan(
        phase_steps,
        selected_phase_keys=args.phases,
        resume_from_phase=args.resume_from_phase,
        resume_from_step=args.resume_from_step,
    )
    status_data = _initial_status(args, phase_steps)
    _mark_skipped_work(
        status_data,
        selected_phases=selected_phases,
        execution_steps=execution_steps,
    )
    status = StatusWriter(args.log_root / "status.json", status_data)
    status.update(lambda data: data.update({"state": "running", "started_at": _now()}))
    print(f"[{_now()}] pipeline started: {args.run_tag}", flush=True)
    print(f"[{_now()}] status: {status.path}", flush=True)

    try:
        for dataset, network_mode in selected_phases:
            key = _phase_key(dataset, network_mode)
            status.update(
                lambda data, key=key: data["phases"][key].update(
                    {"state": "running", "started_at": _now()}
                )
            )
            print(f"[{_now()}] phase started: {key}", flush=True)
            errors: list[Exception] = []
            with ThreadPoolExecutor(max_workers=len(args.profiles)) as executor:
                futures = {
                    executor.submit(
                        _run_profile,
                        repo_root=args.repo_root,
                        phase_key=key,
                        profile=profile,
                        steps=execution_steps[key][profile],
                        status=status,
                    ): profile
                    for profile in args.profiles
                }
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as exc:  # noqa: BLE001 - collect every worker failure.
                        errors.append(exc)
            if errors:
                error_messages = [str(error) for error in errors]
                status.update(
                    lambda data, key=key, error_messages=error_messages: data[
                        "phases"
                    ][key].update(
                        {
                            "state": "failed",
                            "ended_at": _now(),
                            "errors": error_messages,
                        }
                    )
                )
                raise RuntimeError("; ".join(str(error) for error in errors))
            status.update(
                lambda data, key=key: data["phases"][key].update(
                    {"state": "completed", "ended_at": _now()}
                )
            )
            print(f"[{_now()}] phase completed: {key}", flush=True)
    except Exception as exc:  # noqa: BLE001 - persist any pipeline failure.
        error_message = str(exc)
        status.update(
            lambda data, error_message=error_message: data.update(
                {
                    "state": "failed",
                    "ended_at": _now(),
                    "error": error_message,
                }
            )
        )
        print(f"[{_now()}] pipeline failed: {error_message}", file=sys.stderr, flush=True)
        return 1

    status.update(lambda data: data.update({"state": "completed", "ended_at": _now()}))
    print(f"[{_now()}] pipeline completed: {args.run_tag}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
