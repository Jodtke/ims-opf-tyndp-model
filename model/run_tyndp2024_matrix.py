"""Run the TYNDP 2024 outage-revision experiment matrix.

The matrix selects the target year, weather scenarios, grid and solver stages.
The expansion handoff uses the single-snapshot ENS objective. The paper cost
runner supplies three weekly load blocks and the system-cost objective. The
matrix can run the following stages:

1. run pure and repaired heuristics,
2. optionally evaluate existing schedule-only heuristic runs in-place,
3. copy pure heuristic schedules into ``input/warm_start``,
4. run cold-start and warm-start optimizations, optionally as sequential GMS
   and TMS stages in either order.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parents[0]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data_roots import MAINTENANCE_INPUT_ROOT, MAINTENANCE_OUTPUT_ROOT
from maintenance_year import (
    DEFAULT_MAINTENANCE_YEAR_PROFILE,
    get_maintenance_year_profile,
    normalize_maintenance_year_profile,
    rotate_calendar_weeks_to_model,
)
from matrix_common import (
    add_solver_arguments,
    add_sequential_evaluation_arguments,
    matrix_run_id,
    add_flow_arguments,
    flow_batch_id,
    CALENDAR_WINTER_WEEKS,
    DEFAULT_NATIONAL_CAPACITY_SOURCE,
    DEFAULT_NATIONAL_RESOURCE_MODEL_ALIAS,
    NATIONAL_CAPACITY_SOURCES,
    _apply_fixed_tms_n1_overrides,
    _apply_network_mode,
    _compact_label_token,
    _current_ac_model_semantics,
    _is_heuristic_evaluation_complete,
    _jsonable,
    _normalise_model_alias,
    _normalise_national_capacity_source,
    _normalise_network_mode,
    _normalise_objective_preset,
    _normalise_warm_start_namespace,
    _parse_gurobi_param_overrides,
    _read_current_ac_semantic_json as _read_current_ac_semantic_json,
    _warm_start_files_required as _warm_start_files_required,
    _apply_workflow,
    apply_schedule_heuristic,
    existing_schedule_directory,
    resolve_stage_workflows,
    schedule_warm_start_path,
    stage_workflow,
    add_stage_workflow_arguments,
    THERMAL_COST_MODELS,
    thermal_units_file_stem,
    add_load_block_files,
    cost_batch_id,
    dispatched_load_blocks,
    LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE as LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE,
    reuse_complete_run,
)
from matrix_common import (
    TYNDP_OBJECTIVE_PRESETS as OBJECTIVE_PRESETS,
)
from network_reduction import (
    DEFAULT_NETWORK_REDUCTION_VARIANT,
    NETWORK_REDUCTION_VARIANTS,
    model_names_for_variant,
    normalize_network_reduction_variant,
    warm_start_input_namespace,
)
from optimization_tyndp_opf import (
    build_io,
    load_weather_year_selection,
    normalize_revision_duration_source,
    optimize_revisions_singleyear,
    revision_duration_files,
    weather_scenario_label,
)
from sequential_tms_gms import (
    prepare_sequential_gms_warm_start,
    prepare_sequential_tms_warm_start,
    sequential_order,
)
from tms_strengthening import (
    add_tms_arguments,
    tms_options_for_run,
    tms_options_from_args,
)

from model.matrix_parameters import (
    apply_gurobi_overrides, configure_objective, configure_schedule_stage,
    gurobi_defaults, shared_parameters, solver_arguments,
)
from model.matrix_execution import (
    StageActions, StagePlan, copy_pure_heuristic_schedule, execute_matrix_stage,
    find_pure_heuristic_run, validate_prepared_schedule,
)
from model.data_roots import scenario_root

DIR_BASE_DEFAULT = MAINTENANCE_INPUT_ROOT
DIR_OUT_DEFAULT = MAINTENANCE_OUTPUT_ROOT

MODEL_NAMES = model_names_for_variant(DEFAULT_NETWORK_REDUCTION_VARIANT)


RUN_KIND_LABELS = {
    "heuristic_pure": "heuristic-pure",
    "heuristic_repair": "heuristic-repair",
    "opt_cold": "optimization-cold",
    "opt_warm": "optimization-warm",
    "opt_tms_warm": "optimization-tms-warm-fixed-gms",
    "opt_gms_warm": "optimization-gms-warm-fixed-tms",
}
OPTIMIZATION_RUN_KINDS = {"opt_cold", "opt_warm", "opt_tms_warm", "opt_gms_warm"}

@dataclass(frozen=True)
class Scenario:
    """Dataset-specific grid, weather calendar and maintenance options used to identify a case."""
    maintenance_year_profile: str
    maintenance_year_start_week: int
    year: int
    model_alias: str
    input_model_name: str
    network_mode: str
    weather_alias: str
    weather_label: str
    weather_year_selection: str | None
    weather_weights_file: str
    weather_years: list[int]
    national_capacity_source: str | None = None
    warm_start_namespace: tuple[str, ...] = ()
    network_reduction_variant: str = DEFAULT_NETWORK_REDUCTION_VARIANT
    load_blocks: int = 0
    thermal_cost_model: str = "flat"
    gms_workflow: str | None = None
    tms_workflow: str | None = None
    schedule_heuristic: str = "constructive"

    @property
    def short_label(self) -> str:
        base = f"{self.maintenance_year_profile}_y{self.year}_{self.model_alias}_{self.weather_label}"
        if self.network_mode == "opf":
            return base
        return f"{base}_{self.network_mode}_{self.national_capacity_source}"

    @property
    def line_maint(self) -> bool:
        return self.network_mode == "opf"


def _normalise_weather_alias(value: str) -> str:
    raw = str(value).strip().lower().replace("_", "").replace("-", "")
    aliases = {
        "7": "k07",
        "07": "k07",
        "k7": "k07",
        "k07": "k07",
        "all": "all",
    }
    if raw not in aliases:
        raise ValueError(f"Unknown weather alias {value!r}; use k07 or all.")
    return aliases[raw]


def _weather_config(
    *,
    year: int,
    weather_alias: str,
    dir_base: Path,
    maintenance_year_profile: str,
) -> tuple[str | None, str, list[int], str]:
    maintenance_profile = get_maintenance_year_profile(maintenance_year_profile)
    if maintenance_profile.key == "jan_dec":
        weight_dir = Path("weather_year_reduction") / f"target_year_{int(year)}"
        full_weights = str(weight_dir / "weatherYears_weights_resload_1982_2016.csv")
    else:
        weight_dir = (
            Path("weather_year_reduction")
            / "scenarios"
            / maintenance_profile.key
            / f"target_year_{int(year)}"
        )
        full_weights = str(weight_dir / "weather_year_weights.csv")
    if weather_alias == "k07":
        selection = str(weight_dir / "k07" / f"weather_year_selection_target_year_{int(year)}_k07.csv")
        weights = str(weight_dir / "k07" / f"weatherYears_weights_reduced_target_year_{int(year)}_k07.csv")
    elif weather_alias == "all":
        selection = None
        weights = full_weights
    else:
        raise AssertionError(f"Unhandled weather alias: {weather_alias}")

    if selection is None:
        years = maintenance_profile.weather_years
    else:
        selection_path = Path(selection)
        if not selection_path.is_absolute():
            selection_path = dir_base / selection_path
        years = load_weather_year_selection(selection_path)
    label = weather_scenario_label(selection, years)
    return selection, weights, years, label


def _build_scenarios(
    *,
    years: Iterable[int],
    model_aliases: Iterable[str],
    weather_aliases: Iterable[str],
    network_modes: Iterable[str],
    maintenance_year_profiles: Iterable[str],
    dir_base: Path,
    national_capacity_source: str = DEFAULT_NATIONAL_CAPACITY_SOURCE,
    national_resource_model_alias: str = DEFAULT_NATIONAL_RESOURCE_MODEL_ALIAS,
    warm_start_namespace: str | None = None,
    model_names: dict[str, str] | None = None,
    network_reduction_variant: str = DEFAULT_NETWORK_REDUCTION_VARIANT,
) -> list[Scenario]:
    scenarios: list[Scenario] = []
    network_reduction_variant = normalize_network_reduction_variant(
        network_reduction_variant
    )
    selected_model_names = model_names_for_variant(network_reduction_variant)
    if model_names:
        selected_model_names.update(
            {
                alias: str(model_name)
                for alias, model_name in model_names.items()
                if model_name
            }
        )
    network_mode_values = list(dict.fromkeys(_normalise_network_mode(value) for value in network_modes))
    model_alias_values = list(
        dict.fromkeys(
            _normalise_model_alias(
                value,
                network_reduction_variant=network_reduction_variant,
            )
            for value in model_aliases
        )
    )
    national_capacity_source = _normalise_national_capacity_source(national_capacity_source)
    national_resource_model_alias = _normalise_model_alias(
        national_resource_model_alias,
        network_reduction_variant=network_reduction_variant,
    )
    warm_start_namespace_parts = _normalise_warm_start_namespace(warm_start_namespace)
    maintenance_profiles = list(
        dict.fromkeys(normalize_maintenance_year_profile(value) for value in maintenance_year_profiles)
    )
    for maintenance_year_profile in maintenance_profiles:
        maintenance_profile = get_maintenance_year_profile(maintenance_year_profile)
        for year in years:
            for weather_alias_raw in weather_aliases:
                weather_alias = _normalise_weather_alias(weather_alias_raw)
                selection, weights, weather_years, label = _weather_config(
                    year=int(year),
                    weather_alias=weather_alias,
                    dir_base=dir_base,
                    maintenance_year_profile=maintenance_profile.key,
                )
                for network_mode in network_mode_values:
                    if network_mode == "ed_national":
                        scenarios.append(
                            Scenario(
                                maintenance_year_profile=maintenance_profile.key,
                                maintenance_year_start_week=int(maintenance_profile.start_week),
                                year=int(year),
                                model_alias="national",
                                input_model_name=selected_model_names[national_resource_model_alias],
                                network_mode=network_mode,
                                weather_alias=weather_alias,
                                weather_label=label,
                                weather_year_selection=selection,
                                weather_weights_file=weights,
                                weather_years=weather_years,
                                national_capacity_source=national_capacity_source,
                                warm_start_namespace=warm_start_namespace_parts,
                                network_reduction_variant=network_reduction_variant,
                            )
                        )
                        continue
                    for model_alias in model_alias_values:
                        scenarios.append(
                            Scenario(
                                maintenance_year_profile=maintenance_profile.key,
                                maintenance_year_start_week=int(maintenance_profile.start_week),
                                year=int(year),
                                model_alias=model_alias,
                                input_model_name=selected_model_names[model_alias],
                                network_mode=network_mode,
                                weather_alias=weather_alias,
                                weather_label=label,
                                weather_year_selection=selection,
                                weather_weights_file=weights,
                                weather_years=weather_years,
                                warm_start_namespace=warm_start_namespace_parts,
                                network_reduction_variant=network_reduction_variant,
                            )
                        )
    return scenarios


def _build_files(
    *,
    scenario: Scenario,
    revision_duration_source: str,
) -> dict[str, Any]:
    """Select the physical inputs and resource tables for this scenario and revision-duration source."""
    year = scenario.year
    profile = get_maintenance_year_profile(scenario.maintenance_year_profile)
    weather_week_schedule = None
    if profile.key != "jan_dec":
        weather_week_schedule = str(
            Path("weather_year_reduction")
            / "scenarios"
            / profile.key
            / f"target_year_{int(year)}"
            / "source_weather_week_schedule.csv"
        )
    files = {
        "NTC": "ntc_tyndp2024.csv",
        # Resolve the map from the selected network's year-specific input folder.
        "COUNTRY_AGGREGATION_MAP": None,
        "FR": f"frequency_reserves_{int(year)}_tyndp2024.csv",
        "INERTIA_FACTORS": "inertia_factors_entsoe.csv",
        "WEATHER_WEIGHTS": scenario.weather_weights_file,
        "WEATHER_WEEK_SCHEDULE": weather_week_schedule,
        "MAX_REV_PLANTS": "plants_max_weekly_revisions_country.csv",
        **revision_duration_files(revision_duration_source),
        "NETWORK_BUSES": None,
        "NETWORK_PLANTS": None,
        "NETWORK_LINES": None,
        "NETWORK_TRANSFORMERS": None,
        "NETWORK_LINKS": None,
        "NETWORK_CONVERTERS": None,
        "NETWORK_BUSES_WITH_CLUSTERS": None,
    }
    if scenario.thermal_cost_model != "flat":
        files["DIRECT_THERMAL_UNITS"] = str(
            Path("powerplants") / f"target_year_{year}" / scenario.input_model_name
            / "thermal" / f"{thermal_units_file_stem(scenario.thermal_cost_model)}.csv"
        )
    return files


def _warm_start_dir_param(scenario: Scenario) -> str:
    input_namespace = (
        warm_start_input_namespace(
            network_reduction_variant=scenario.network_reduction_variant,
            model_alias=scenario.model_alias,
            national=True,
        )
        if scenario.network_mode == "ed_national"
        else scenario.input_model_name
    )
    return str(schedule_warm_start_path(scenario, input_namespace))


def _base_params(scenario: Scenario) -> dict[str, Any]:
    """Combine shared solver settings with this dataset's calendar, revision inputs and operating assumptions."""

    year = int(scenario.year)
    network_mode = _normalise_network_mode(scenario.network_mode)
    line_maint = bool(scenario.line_maint)
    winter_weeks = rotate_calendar_weeks_to_model(
        CALENDAR_WINTER_WEEKS,
        start_week=int(scenario.maintenance_year_start_week),
        num_weeks=52,
    )
    return {
        **shared_parameters(scenario),
        "YEAR": year,
        "WEATHER_YEAR_SELECTION": scenario.weather_year_selection,
        "WEATHER_WEIGHTS_FILE": scenario.weather_weights_file,
        "MAINTENANCE_YEAR_PROFILE": scenario.maintenance_year_profile,
        "MAINTENANCE_YEAR_START_WEEK": int(scenario.maintenance_year_start_week),
        "WINTER_WEEKS": winter_weeks,
        "LINE_MAINT": line_maint,
        "NTC": bool(network_mode == "ed_national" and scenario.national_capacity_source == "ntc"),
        "NETWORK_MODE": network_mode,
        "NATIONAL_ED_CAPACITY_SOURCE": scenario.national_capacity_source,
        "BENDERS": False,
        "FLOW_FORMULATION": "theta" if network_mode == "opf" else "transport",
        "WARM_START_HEURISTIC_DIR": _warm_start_dir_param(scenario),
        "LONG_REVISION_MIN_SHARE": 0.1,
        "LONG_REVISION_MAX_SHARE": 0.5,
        "LONG_REVISION_ENABLED": False,
        "REVISION_DURATION_SOURCE": "tyndp2024",
        "EXACT_SINGLE_LINE_OUTAGE": line_maint,
        "DISAGGREGATE_PARALLEL_AC_LINES": line_maint,
        "LINE_MAX_LOADING_FACTOR": 1.0 if bool(network_mode == "ed_national" and scenario.national_capacity_source == "ntc") else 0.7,
        "COUNTRY_EXPORT_SHORTAGE_GUARD": True,
        "EXACT_EVALUATION_N_WORKERS": 48,
        "EXACT_FIXED_SCHEDULE_EVALUATION": False,
        "HEURISTIC_LINE_FLOW_SAMPLE_YEARS": 7,
        "HEURISTIC_FEASIBILITY_RECOURSE_MAX_ROUNDS": 5,
        "HEURISTIC_FEASIBILITY_RECOURSE_LINE_REPAIR_MAX_ITER": 5,
        "HEURISTIC_FEASIBILITY_RECOURSE_CANDIDATE_WEEKS": 8,
        "HEURISTIC_FEASIBILITY_RECOURSE_SAMPLE_YEARS": 7,
        "HEURISTIC_LONG_REVISION_SELECTION_MODE": "none",
        "HEURISTIC_VALIDATE_LONG_REVISION_FEASIBILITY": False,
        "GUROBI_PARAMETERS": gurobi_defaults(600),
    }


def _apply_objective_preset(params: dict[str, Any], preset: str) -> None:
    configure_objective(params, _normalise_objective_preset(preset))


def _apply_long_revision_mode(params: dict[str, Any], *, enable_long_revisions: bool) -> None:
    enabled = bool(enable_long_revisions)
    params["LONG_REVISION_ENABLED"] = enabled
    if enabled:
        params["HEURISTIC_LONG_REVISION_SELECTION_MODE"] = "capacity_share"
        params["HEURISTIC_VALIDATE_LONG_REVISION_FEASIBILITY"] = True
    else:
        params["LONG_REVISION_TARGET_SHARE"] = None
        params["HEURISTIC_LONG_REVISION_SELECTION_MODE"] = "none"
        params["HEURISTIC_VALIDATE_LONG_REVISION_FEASIBILITY"] = False


def _apply_run_kind(params: dict[str, Any], *, run_kind: str) -> None:
    if run_kind not in RUN_KIND_LABELS:
        raise ValueError(f"Unknown run kind: {run_kind}")
    configure_schedule_stage(params, run_kind)
    params["EXACT_FIXED_SCHEDULE_EVALUATION"] = run_kind == "heuristic_repair"


def _model_weather_run_code(scenario: Scenario) -> str:
    weather_code = _compact_label_token(scenario.weather_label, max_len=8)
    if _normalise_network_mode(scenario.network_mode) == "opf":
        model_code = _compact_label_token(scenario.model_alias, max_len=8)
        return f"{model_code}_{weather_code}"

    source_codes = {
        "line_aggregate": "nat_la",
        "ntc": "nat_ntc",
    }
    source_code = source_codes.get(
        str(scenario.national_capacity_source),
        f"nat_{_compact_label_token(str(scenario.national_capacity_source), max_len=8)}",
    )
    return f"{source_code}_{weather_code}"


def _run_id(
    *,
    batch_id: str,
    run_kind: str,
    scenario: Scenario,
    benders: bool = False,
    objective_preset: str = "ens",
    fix_line_maintenance_from_heuristic: bool | None = None,
    n1_evaluation: bool | None = None,
    sequence: str | None = None,
) -> str:
    stage = stage_workflow(run_kind, "benders" if benders else "mip", scenario.gms_workflow, scenario.tms_workflow)
    return matrix_run_id(
        model_code=_model_weather_run_code(scenario), scenario=scenario, run_kind=run_kind,
        stage=stage, batch_id=batch_id, objective_preset=objective_preset,
        sequence=sequence, gms=scenario.gms_workflow, tms=scenario.tms_workflow,
        fix_line_maintenance_from_heuristic=fix_line_maintenance_from_heuristic, n1_evaluation=n1_evaluation,
    )


def _scenario_output_root(*, dir_out: Path, scenario: Scenario) -> Path:
    return scenario_root(dir_out, scenario)


def _run_dir(*, dir_out: Path, scenario: Scenario, run_id: str) -> Path:
    return _scenario_output_root(dir_out=dir_out, scenario=scenario) / run_id


def _warm_start_dir(*, dir_base: Path, scenario: Scenario) -> Path:
    return existing_schedule_directory(dir_base / _warm_start_dir_param(scenario))


def _write_run_config(
    *,
    dir_base: Path,
    dir_out: Path,
    files: dict[str, Any],
    params: dict[str, Any],
    run_id: str,
    run_dir: Path,
    run_kind: str,
    batch_id: str,
    scenario: Scenario,
) -> None:
    network_dir = dir_base / "grid"
    config_params = dict(params)
    config_params.update(
        {
            "RUN_KIND": run_kind,
            "RUN_KIND_LABEL": RUN_KIND_LABELS[run_kind],
            "MATRIX_BATCH_ID": batch_id,
            "MATRIX_MAINTENANCE_YEAR_PROFILE": scenario.maintenance_year_profile,
            "MATRIX_MAINTENANCE_YEAR_START_WEEK": int(scenario.maintenance_year_start_week),
            "MATRIX_MODEL_ALIAS": scenario.model_alias,
            "MATRIX_NETWORK_REDUCTION_VARIANT": scenario.network_reduction_variant,
            "MATRIX_NETWORK_MODE": scenario.network_mode,
            "MATRIX_NATIONAL_CAPACITY_SOURCE": scenario.national_capacity_source,
            "MATRIX_WEATHER_ALIAS": scenario.weather_alias,
            "THERMAL_COST_MODEL": scenario.thermal_cost_model,
            "REQUESTED_LOAD_BLOCKS": scenario.load_blocks,
            "OBJECTIVE_ORDER": list(params["OBJECTIVE_ORDER"]) if params["OBJECTIVE_ORDER"] is not None else None,
            "WINTER_PROTECTED_FUEL_CODES": sorted(
                str(code).upper() for code in params["WINTER_PROTECTED_FUEL_CODES"]
            ),
            "REVISION_DURATION_SOURCE": normalize_revision_duration_source(params["REVISION_DURATION_SOURCE"]),
        }
    )
    run_config = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_semantics": _current_ac_model_semantics(),
        "dirs": {
            "DIR_BASE": str(dir_base),
            "NETWORK_DIR": str(network_dir),
            "DIR_OUT": str(dir_out),
            "RUN_ID": run_id,
            "RUN_DIR": str(run_dir),
        },
        "params": _jsonable(config_params),
        "io": build_io(dir_base=dir_base, dir_out=dir_out, files=files, ref_years=[int(scenario.year)]),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _execute_run(
    *,
    scenario: Scenario,
    run_kind: str,
    batch_id: str,
    dir_base: Path,
    dir_out: Path,
    dry_run: bool,
    rerun_existing: bool,
    gurobi_threads: int | None,
    gurobi_method: int | None,
    gurobi_crossover: int | None,
    gurobi_node_method: int | None,
    gurobi_mip_focus: int | None,
    gurobi_cuts: int | None,
    gurobi_heuristics: float | None,
    gurobi_no_rel_heur_work: float | None,
    gurobi_param_overrides: dict[str, Any] | None,
    gurobi_time_limit_s: float | None,
    objective_preset: str,
    enable_long_revisions: bool,
    country_export_shortage_guard: bool,
    line_max_loading_factor: float | None,
    voll_eur_mwh: float | None = None,
    benders: bool,
    benders_max_iterations: int | None,
    benders_stabilization: bool | None,
    benders_workers: int | None,
    exact_evaluation_workers: int | None,
    fix_line_maintenance_from_heuristic: bool | None,
    n1_evaluation: bool | None,
    n1_evaluation_weather_years: list[int] | None,
    n1_evaluation_n_workers: int | None,
    n1_screening: bool | None,
    n1_screening_top_k_ac_corridors: int | None,
    n1_screening_loading_threshold: float | None,
    n1_include_ac_lines: bool | None,
    n1_include_dc_links: bool | None,
    warm_start_dir_override: Path | None = None,
    tms_strengthening: dict | None = None,
    sequence: str | None = None,
    flow_formulation: str = "theta",
) -> Path:
    """Resolve the stage, record its effective configuration and invoke the single-year solver."""
    run_id = _run_id(
        batch_id=batch_id,
        run_kind=run_kind,
        scenario=scenario,
        benders=benders,
        objective_preset=objective_preset,
        fix_line_maintenance_from_heuristic=fix_line_maintenance_from_heuristic,
        n1_evaluation=n1_evaluation,
        sequence=sequence,
    )
    scenario_output_root = _scenario_output_root(dir_out=dir_out, scenario=scenario)
    run_dir = _run_dir(dir_out=dir_out, scenario=scenario, run_id=run_id)
    print(f"[matrix] {RUN_KIND_LABELS[run_kind]} {scenario.short_label} -> {run_dir}", flush=True)

    if dry_run:
        return run_dir

    params = _base_params(scenario)
    if reuse_complete_run(run_dir, params, rerun_existing=rerun_existing, label="matrix"):
        return run_dir

    _apply_objective_preset(params, objective_preset)
    _apply_long_revision_mode(params, enable_long_revisions=enable_long_revisions)
    _apply_run_kind(params, run_kind=run_kind)
    apply_schedule_heuristic(params, scenario.schedule_heuristic, run_kind=run_kind)
    params["TMS_STRENGTHENING"] = tms_options_for_run(run_kind, tms_strengthening)
    params["FLOW_FORMULATION"] = flow_formulation if scenario.network_mode == "opf" else "transport"
    params["SEQUENTIAL_ORDER"] = sequence
    params["COUNTRY_EXPORT_SHORTAGE_GUARD"] = bool(country_export_shortage_guard)
    if line_max_loading_factor is not None:
        params["LINE_MAX_LOADING_FACTOR"] = float(line_max_loading_factor)
    if voll_eur_mwh is not None:
        params["VOLL_EUR_MWH"] = float(voll_eur_mwh)
    if run_kind in OPTIMIZATION_RUN_KINDS:
        _apply_workflow(params, stage_workflow(run_kind, "benders" if benders else "mip",
                                               scenario.gms_workflow, scenario.tms_workflow))
    if benders_max_iterations is not None:
        params["BENDERS_MAX_ITERATIONS"] = int(benders_max_iterations)
    if benders_stabilization is not None:
        params["BENDERS_STABILIZATION"] = bool(benders_stabilization)
    if gurobi_threads is not None:
        params["GUROBI_PARAMETERS"]["THREADS"] = int(gurobi_threads)
    apply_gurobi_overrides(
        params, gurobi_param_overrides, method=gurobi_method, crossover=gurobi_crossover,
        node_method=gurobi_node_method, mip_focus=gurobi_mip_focus, cuts=gurobi_cuts,
        heuristics=gurobi_heuristics, no_rel_heur_work=gurobi_no_rel_heur_work,
    )
    if gurobi_time_limit_s is not None:
        params["GUROBI_PARAMETERS"]["TIME_LIMIT_S"] = float(gurobi_time_limit_s)
    if benders_workers is not None:
        params["BENDERS_N_WORKERS"] = int(benders_workers)
    if exact_evaluation_workers is not None:
        params["EXACT_EVALUATION_N_WORKERS"] = int(exact_evaluation_workers)
    _apply_fixed_tms_n1_overrides(
        params,
        scenario=scenario,
        run_kind=run_kind,
        fix_line_maintenance_from_heuristic=fix_line_maintenance_from_heuristic,
        n1_evaluation=n1_evaluation,
        n1_evaluation_weather_years=n1_evaluation_weather_years,
        n1_evaluation_n_workers=n1_evaluation_n_workers,
        n1_screening=n1_screening,
        n1_screening_top_k_ac_corridors=n1_screening_top_k_ac_corridors,
        n1_screening_loading_threshold=n1_screening_loading_threshold,
        n1_include_ac_lines=n1_include_ac_lines,
        n1_include_dc_links=n1_include_dc_links,
        sequence=sequence,
    )
    if warm_start_dir_override is not None:
        params["WARM_START_HEURISTIC_DIR"] = str(Path(warm_start_dir_override))
    elif run_kind in {"opt_warm", "opt_gms_warm", "opt_tms_warm"}:
        warm_dir = _warm_start_dir(dir_base=dir_base, scenario=scenario)
        params["WARM_START_HEURISTIC_DIR"] = str(warm_dir.relative_to(dir_base))
    _apply_network_mode(params)
    files = _build_files(scenario=scenario, revision_duration_source=params["REVISION_DURATION_SOURCE"])
    files = add_load_block_files(
        files,
        load_blocks=dispatched_load_blocks(
            scenario.load_blocks,
            line_maint=params["LINE_MAINT"],
            heuristic=params["HEURISTIC"],
            fixed_lines=params["FIX_LINE_MAINTENANCE_FROM_HEURISTIC"],
            tms_local_search=params["TMS_LOCAL_SEARCH"] or params["SIMULATED_ANNEALING"],
        ),
        year=scenario.year,
        model_name=scenario.input_model_name,
    )
    _write_run_config(
        dir_base=dir_base,
        dir_out=scenario_output_root,
        files=files,
        params=params,
        run_id=run_id,
        run_dir=run_dir,
        run_kind=run_kind,
        batch_id=batch_id,
        scenario=scenario,
    )
    optimize_revisions_singleyear(
        base_input_dir=dir_base,
        base_output_dir=scenario_output_root,
        files=files,
        run_id=run_id,
        **solver_arguments(params),
    )
    return run_dir


def _find_latest_pure_heuristic_run(*, dir_out: Path, scenario: Scenario, batch_id: str | None = None) -> Path | None:
    return find_pure_heuristic_run(
        directories=[_run_dir(dir_out=dir_out, scenario=scenario, run_id="")], scenario=scenario, batch_id=batch_id,
        batch_in_params=True, timestamp_from_config=True,
    )


def _execute_existing_heuristic_evaluation(
    *,
    scenario: Scenario,
    batch_id: str,
    dir_base: Path,
    dir_out: Path,
    dry_run: bool,
    rerun_existing: bool,
    gurobi_threads: int | None,
    gurobi_method: int | None,
    gurobi_crossover: int | None,
    gurobi_node_method: int | None,
    gurobi_mip_focus: int | None,
    gurobi_cuts: int | None,
    gurobi_heuristics: float | None,
    gurobi_no_rel_heur_work: float | None,
    gurobi_param_overrides: dict[str, Any] | None,
    gurobi_time_limit_s: float | None,
    objective_preset: str,
    enable_long_revisions: bool,
    country_export_shortage_guard: bool,
    line_max_loading_factor: float | None,
    voll_eur_mwh: float | None = None,
    benders_stabilization: bool | None,
    exact_evaluation_workers: int | None,
    schedule_suffix: str,
    evaluation_suffix: str,
    flow_formulation: str = "theta",
) -> Path:
    """Dispatch an existing schedule under the selected guard and write suffixed outputs in its source directory."""
    pure_run_dir = _find_latest_pure_heuristic_run(dir_out=dir_out, scenario=scenario, batch_id=batch_id)
    if pure_run_dir is None and dry_run:
        pure_run_dir = _run_dir(
            dir_out=dir_out,
            scenario=scenario,
            run_id=_run_id(batch_id=batch_id, run_kind="heuristic_pure", scenario=scenario),
        )
    if pure_run_dir is None:
        raise FileNotFoundError(f"No pure schedule-only heuristic output found for {scenario.short_label}.")
    print(
        f"[matrix] evaluate-heuristic {scenario.short_label}: {pure_run_dir} "
        f"-> *{evaluation_suffix}.csv",
        flush=True,
    )

    if dry_run:
        return pure_run_dir

    if _is_heuristic_evaluation_complete(pure_run_dir, evaluation_suffix) and not rerun_existing:
        print(f"[matrix] skip evaluated heuristic: {pure_run_dir}", flush=True)
        return pure_run_dir

    params = _base_params(scenario)
    _apply_objective_preset(params, objective_preset)
    _apply_long_revision_mode(params, enable_long_revisions=enable_long_revisions)
    params["COUNTRY_EXPORT_SHORTAGE_GUARD"] = bool(country_export_shortage_guard)
    if line_max_loading_factor is not None:
        params["LINE_MAX_LOADING_FACTOR"] = float(line_max_loading_factor)
    if voll_eur_mwh is not None:
        params["VOLL_EUR_MWH"] = float(voll_eur_mwh)
    params["FLOW_FORMULATION"] = flow_formulation if scenario.network_mode == "opf" else "transport"
    params["EXACT_FIXED_SCHEDULE_EVALUATION"] = True
    if gurobi_threads is not None:
        params["GUROBI_PARAMETERS"]["THREADS"] = int(gurobi_threads)
    apply_gurobi_overrides(
        params, gurobi_param_overrides, method=gurobi_method, crossover=gurobi_crossover,
        node_method=gurobi_node_method, mip_focus=gurobi_mip_focus, cuts=gurobi_cuts,
        heuristics=gurobi_heuristics, no_rel_heur_work=gurobi_no_rel_heur_work,
    )
    if gurobi_time_limit_s is not None:
        params["GUROBI_PARAMETERS"]["TIME_LIMIT_S"] = float(gurobi_time_limit_s)
    if benders_stabilization is not None:
        params["BENDERS_STABILIZATION"] = bool(benders_stabilization)
    if exact_evaluation_workers is not None:
        params["EXACT_EVALUATION_N_WORKERS"] = int(exact_evaluation_workers)
    _apply_network_mode(params)

    files = _build_files(scenario=scenario, revision_duration_source=params["REVISION_DURATION_SOURCE"])
    files = add_load_block_files(
        files,
        # The evaluation fixes every schedule, so it can dispatch the blocks.
        load_blocks=dispatched_load_blocks(scenario.load_blocks, line_maint=params["LINE_MAINT"], fixed_lines=True),
        year=scenario.year,
        model_name=scenario.input_model_name,
    )
    scenario_output_root = _scenario_output_root(dir_out=dir_out, scenario=scenario)
    optimize_revisions_singleyear(
        base_input_dir=dir_base,
        base_output_dir=scenario_output_root,
        files=files,
        existing_heuristic_schedule_dir=pure_run_dir,
        existing_heuristic_schedule_suffix=schedule_suffix,
        heuristic_evaluation_output_suffix=evaluation_suffix,
        run_id=pure_run_dir.name,
        **solver_arguments(params, evaluate_schedule=True),
    )
    return pure_run_dir


def _copy_warm_start_from_pure_run(
    *,
    scenario: Scenario,
    pure_run_dir: Path,
    dir_base: Path,
    batch_id: str,
    dry_run: bool,
    backup_existing: bool,
) -> Path:
    return copy_pure_heuristic_schedule(
        scenario=scenario, pure_run_dir=pure_run_dir,
        destination=dir_base / _warm_start_dir_param(scenario),
        batch_id=batch_id, dry_run=dry_run, backup_existing=backup_existing,
        backup_name=f"_backup_before_matrix_{batch_id}",
        log_prefix="matrix",
    )


def _validate_warm_start_available(
    *,
    scenario: Scenario,
    dir_base: Path,
    batch_id: str,
) -> None:
    warm_dir = _warm_start_dir(dir_base=dir_base, scenario=scenario)
    validate_prepared_schedule(warm_dir, scenario, batch_id)


def _prepare_sequential_gms_input(
    *,
    scenario: Scenario,
    tms_run_dir: Path,
    dir_base: Path,
    batch_id: str,
    dry_run: bool,
) -> Path:
    heuristic_dir = _warm_start_dir(dir_base=dir_base, scenario=scenario)
    destination = Path(tms_run_dir) / "gms_warm_start"
    print(
        f"[matrix] sequential handoff {scenario.short_label}: "
        f"heuristic GMS={heuristic_dir}, optimized TMS={tms_run_dir} -> {destination}",
        flush=True,
    )
    return prepare_sequential_gms_warm_start(
        heuristic_warm_start_dir=heuristic_dir,
        tms_run_dir=tms_run_dir,
        batch_id=batch_id,
        scenario=_jsonable(scenario.__dict__),
        dry_run=dry_run,
    )


def _write_batch_manifest(
    *,
    dir_out: Path,
    batch_id: str,
    stage: str,
    scenarios: list[Scenario],
    dry_run: bool,
    enable_long_revisions: bool,
    objective_preset: str,
    benders: bool,
    country_export_shortage_guard: bool,
    line_max_loading_factor: float | None,
    voll_eur_mwh: float | None = None,
    gurobi_time_limit_s: float | None,
    benders_max_iterations: int | None,
    benders_stabilization: bool | None,
    sequential_tms_gms: bool,
    fix_line_maintenance_from_heuristic: bool | None,
    n1_evaluation: bool | None,
    n1_evaluation_weather_years: list[int] | None,
    n1_evaluation_n_workers: int | None,
    n1_screening: bool | None,
    n1_screening_top_k_ac_corridors: int | None,
    n1_screening_loading_threshold: float | None,
    n1_include_ac_lines: bool | None,
    n1_include_dc_links: bool | None,
    sequence: str | None = None,
    flow_formulation: str = "theta",
) -> None:
    if dry_run:
        return
    manifest = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "batch_id": batch_id,
        "stage": stage,
        "objective_preset": objective_preset,
        "workflow": "benders" if benders else "mip",
        "opf_flow_formulation": flow_formulation,
        "long_revision_enabled": bool(enable_long_revisions),
        "country_export_shortage_guard": bool(country_export_shortage_guard),
        "line_max_loading_factor_override": (
            None if line_max_loading_factor is None else float(line_max_loading_factor)
        ),
        "voll_eur_mwh_override": None if voll_eur_mwh is None else float(voll_eur_mwh),
        "gurobi_time_limit_s_override": (
            None if gurobi_time_limit_s is None else float(gurobi_time_limit_s)
        ),
        "benders_max_iterations_override": (
            None if benders_max_iterations is None else int(benders_max_iterations)
        ),
        "benders_stabilization_override": (
            None if benders_stabilization is None else bool(benders_stabilization)
        ),
        "sequential_tms_gms": bool(sequential_tms_gms),
        "sequential_order": sequence,
        "fix_line_maintenance_from_heuristic_override": (
            None
            if fix_line_maintenance_from_heuristic is None
            else bool(fix_line_maintenance_from_heuristic)
        ),
        "n1_evaluation_override": None if n1_evaluation is None else bool(n1_evaluation),
        "n1_evaluation_weather_years_override": (
            None if n1_evaluation_weather_years is None else [int(year) for year in n1_evaluation_weather_years]
        ),
        "n1_evaluation_n_workers_override": (
            None if n1_evaluation_n_workers is None else int(n1_evaluation_n_workers)
        ),
        "n1_screening_override": None if n1_screening is None else bool(n1_screening),
        "n1_screening_top_k_ac_corridors_override": (
            None if n1_screening_top_k_ac_corridors is None else int(n1_screening_top_k_ac_corridors)
        ),
        "n1_screening_loading_threshold_override": (
            None if n1_screening_loading_threshold is None else float(n1_screening_loading_threshold)
        ),
        "n1_include_ac_lines_override": None if n1_include_ac_lines is None else bool(n1_include_ac_lines),
        "n1_include_dc_links_override": None if n1_include_dc_links is None else bool(n1_include_dc_links),
        "network_modes": sorted({scenario.network_mode for scenario in scenarios}),
        "scenarios": [_jsonable(scenario.__dict__) for scenario in scenarios],
    }
    path = dir_out / "batches" / f"matrix_batch_{batch_id}_{stage}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def _run_stage(
    *,
    stage: str,
    scenarios: list[Scenario],
    batch_id: str,
    warm_start_source_batch_id: str | None,
    dir_base: Path,
    dir_out: Path,
    dry_run: bool,
    rerun_existing: bool,
    continue_on_error: bool,
    backup_existing_warm_start: bool,
    gurobi_threads: int | None,
    gurobi_method: int | None,
    gurobi_crossover: int | None,
    gurobi_node_method: int | None,
    gurobi_mip_focus: int | None,
    gurobi_cuts: int | None,
    gurobi_heuristics: float | None,
    gurobi_no_rel_heur_work: float | None,
    gurobi_param_overrides: dict[str, Any] | None,
    gurobi_time_limit_s: float | None,
    objective_preset: str,
    enable_long_revisions: bool,
    country_export_shortage_guard: bool,
    line_max_loading_factor: float | None,
    voll_eur_mwh: float | None = None,
    benders: bool,
    benders_max_iterations: int | None,
    benders_stabilization: bool | None,
    benders_workers: int | None,
    exact_evaluation_workers: int | None,
    sequential_tms_gms: bool,
    fix_line_maintenance_from_heuristic: bool | None,
    n1_evaluation: bool | None,
    n1_evaluation_weather_years: list[int] | None,
    n1_evaluation_n_workers: int | None,
    n1_screening: bool | None,
    n1_screening_top_k_ac_corridors: int | None,
    n1_screening_loading_threshold: float | None,
    n1_include_ac_lines: bool | None,
    n1_include_dc_links: bool | None,
    heuristic_schedule_suffix: str,
    heuristic_evaluation_suffix: str,
    tms_strengthening: dict | None = None,
    sequential_gms_tms: bool = False,
    flow_formulation: str = "theta",
) -> None:
    """Bind dataset IO/parameters to the shared, failure-aware stage engine."""
    batch_id = flow_batch_id(batch_id, flow_formulation)
    sequence = sequential_order(tms_gms=sequential_tms_gms, gms_tms=sequential_gms_tms)
    _write_batch_manifest(
            dir_out=dir_out,
            batch_id=batch_id,
            stage=stage,
            scenarios=scenarios,
            dry_run=dry_run,
            enable_long_revisions=enable_long_revisions,
            objective_preset=objective_preset,
            benders=benders,
            country_export_shortage_guard=country_export_shortage_guard,
            line_max_loading_factor=line_max_loading_factor,
            voll_eur_mwh=voll_eur_mwh,
            gurobi_time_limit_s=gurobi_time_limit_s,
            benders_max_iterations=benders_max_iterations,
            benders_stabilization=benders_stabilization,
            sequential_tms_gms=sequential_tms_gms,
            sequence=sequence,
            flow_formulation=flow_formulation,
            fix_line_maintenance_from_heuristic=fix_line_maintenance_from_heuristic,
            n1_evaluation=n1_evaluation,
            n1_evaluation_weather_years=n1_evaluation_weather_years,
            n1_evaluation_n_workers=n1_evaluation_n_workers,
            n1_screening=n1_screening,
            n1_screening_top_k_ac_corridors=n1_screening_top_k_ac_corridors,
            n1_screening_loading_threshold=n1_screening_loading_threshold,
            n1_include_ac_lines=n1_include_ac_lines,
            n1_include_dc_links=n1_include_dc_links,
        )
    # Share solver and path overrides with the fixed-schedule benchmark.
    common = dict(
        flow_formulation=flow_formulation,
        batch_id=batch_id,
        dir_base=dir_base,
        dir_out=dir_out,
        dry_run=dry_run,
        rerun_existing=rerun_existing,
        gurobi_threads=gurobi_threads,
        gurobi_method=gurobi_method,
        gurobi_crossover=gurobi_crossover,
        gurobi_node_method=gurobi_node_method,
        gurobi_mip_focus=gurobi_mip_focus,
        gurobi_cuts=gurobi_cuts,
        gurobi_heuristics=gurobi_heuristics,
        gurobi_no_rel_heur_work=gurobi_no_rel_heur_work,
        gurobi_param_overrides=gurobi_param_overrides,
        gurobi_time_limit_s=gurobi_time_limit_s,
        objective_preset=objective_preset,
        enable_long_revisions=enable_long_revisions,
        country_export_shortage_guard=country_export_shortage_guard,
        line_max_loading_factor=line_max_loading_factor,
        voll_eur_mwh=voll_eur_mwh,
        benders_stabilization=benders_stabilization,
        exact_evaluation_workers=exact_evaluation_workers,
    )
    run = partial(
        _execute_run, **common,
        benders=benders,
        benders_max_iterations=benders_max_iterations,
        benders_workers=benders_workers,
        fix_line_maintenance_from_heuristic=fix_line_maintenance_from_heuristic,
        n1_evaluation=n1_evaluation,
        n1_evaluation_weather_years=n1_evaluation_weather_years,
        n1_evaluation_n_workers=n1_evaluation_n_workers,
        n1_screening=n1_screening,
        n1_screening_top_k_ac_corridors=n1_screening_top_k_ac_corridors,
        n1_screening_loading_threshold=n1_screening_loading_threshold,
        n1_include_ac_lines=n1_include_ac_lines,
        n1_include_dc_links=n1_include_dc_links,
    )
    evaluate = partial(
        _execute_existing_heuristic_evaluation, **common,
        schedule_suffix=heuristic_schedule_suffix,
        evaluation_suffix=heuristic_evaluation_suffix,
    )

    def optimize(*, scenario, run_kind, warm_start_dir_override=None):
        options = {"tms_strengthening": tms_strengthening}
        if run_kind in {"opt_gms_warm", "opt_tms_warm"}:
            options.update(sequence=sequence, warm_start_dir_override=warm_start_dir_override)
        return run(scenario=scenario, run_kind=run_kind, **options)

    actions = StageActions(
        run=run,
        evaluate=evaluate,
        find_pure=partial(_find_latest_pure_heuristic_run, dir_out=dir_out, batch_id=batch_id),
        copy_warm=partial(_copy_warm_start_from_pure_run, dir_base=dir_base, batch_id=batch_id,
                          dry_run=dry_run, backup_existing=backup_existing_warm_start),
        validate_warm=partial(_validate_warm_start_available, dir_base=dir_base,
                              batch_id=warm_start_source_batch_id or batch_id),
        optimize=optimize,
        prepare_tms=lambda scenario, first: prepare_sequential_tms_warm_start(
            heuristic_warm_start_dir=_warm_start_dir(dir_base=dir_base, scenario=scenario),
            gms_run_dir=first, batch_id=batch_id, scenario=_jsonable(scenario.__dict__), dry_run=dry_run,
        ),
        prepare_gms=lambda scenario, first: _prepare_sequential_gms_input(
            scenario=scenario, tms_run_dir=first, dir_base=dir_base, batch_id=batch_id, dry_run=dry_run,
        ),
    )
    plan = StagePlan(
        pure=stage in {"heuristics", "pure-heuristics", "all"},
        repair=stage in {"heuristics", "repair-heuristics", "all"},
        evaluate=stage in {"evaluate-heuristics", "all"},
        cold=stage in {"optimizations", "cold-optimizations", "all"},
        warm=stage in {"optimizations", "warm-optimizations", "all"},
        prepare_warm=stage in {"prepare-warm-start", "all"},
        sequence=sequence,
        dry_run=dry_run,
        continue_on_error=continue_on_error,
    )
    execute_matrix_stage(scenarios, plan, actions)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_tms_arguments(parser)
    add_flow_arguments(parser)
    parser.add_argument(
        "--stage",
        choices=[
            "heuristics",
            "prepare-warm-start",
            "evaluate-heuristics",
            "optimizations",
            "all",
            "pure-heuristics",
            "repair-heuristics",
            "cold-optimizations",
            "warm-optimizations",
        ],
        default="heuristics",
        help="Workflow stage to run. Default: heuristics.",
    )
    parser.add_argument("--years", nargs="+", type=int, default=[2030, 2040])
    parser.add_argument("--weather", nargs="+", default=["k07", "all"], help="Use k07 and/or all years.")
    parser.add_argument("--models", nargs="+", default=["k128", "k256"], help="Use k128 and/or k256.")
    parser.add_argument(
        "--model-name-k128",
        default=None,
        help="Optional k128 input-directory override for the selected reduction variant.",
    )
    parser.add_argument(
        "--model-name-k256",
        default=None,
        help="Optional k256 input-directory override for the selected reduction variant.",
    )
    parser.add_argument(
        "--network-reduction-variant",
        choices=NETWORK_REDUCTION_VARIANTS,
        default=DEFAULT_NETWORK_REDUCTION_VARIANT,
        help=(
            "Network-reduction input family below each target-year directory. "
            f"Default: {DEFAULT_NETWORK_REDUCTION_VARIANT}."
        ),
    )
    parser.add_argument(
        "--maintenance-year-profiles",
        nargs="+",
        default=[DEFAULT_MAINTENANCE_YEAR_PROFILE],
        help=(
            "Maintenance-year calendars: jan_dec and/or w17_w16. "
            "The shifted profile uses week 17 through week 16 of the next calendar year."
        ),
    )
    parser.add_argument(
        "--network-modes",
        nargs="+",
        default=["opf"],
        help=(
            "Use opf and/or ed_national. Alias: national. "
            "The national economic-dispatch mode automatically runs without line maintenance."
        ),
    )
    parser.add_argument(
        "--national-capacity-source",
        choices=sorted(NATIONAL_CAPACITY_SOURCES),
        default=DEFAULT_NATIONAL_CAPACITY_SOURCE,
        help=(
            "Cross-border capacities for ed_national: directed TYNDP NTCs or "
            "aggregated AC/DC line capacities. Default: line_aggregate."
        ),
    )
    parser.add_argument(
        "--national-resource-model",
        choices=sorted(MODEL_NAMES),
        default=DEFAULT_NATIONAL_RESOURCE_MODEL_ALIAS,
        help=(
            "Network-specific input set used only to read and aggregate country resources "
            "for ed_national; its nodal topology is not used. Default: k256."
        ),
    )
    parser.add_argument("--dir-base", type=Path, default=DIR_BASE_DEFAULT)
    parser.add_argument("--dir-out", type=Path, default=DIR_OUT_DEFAULT)
    parser.add_argument(
        "--batch-id",
        default=datetime.now(UTC).strftime("%Y%m%d_%H%M%S"),
        help="Stable id used in output run ids. Reuse it across staged commands if desired.",
    )
    parser.add_argument(
        "--warm-start-source-batch-id",
        default=None,
        help=(
            "Expected batch_id in warm_start_source.json. Defaults to --batch-id; "
            "set this when the optimization output uses a distinct batch id."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned actions without running or copying.")
    parser.add_argument(
        "--rerun-existing",
        action="store_true",
        help="Allow writing into an existing matrix run directory.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue with remaining scenarios after a scenario fails.",
    )
    parser.add_argument(
        "--heuristic-schedule-suffix",
        default="_heuristic",
        help="Suffix of schedule-only heuristic CSV files to read for --stage evaluate-heuristics.",
    )
    parser.add_argument(
        "--heuristic-evaluation-suffix",
        default="_heuristic_eval",
        help="Suffix used for evaluated heuristic output CSV files written in-place.",
    )
    parser.add_argument(
        "--no-backup-existing-warm-start",
        action="store_true",
        help="Overwrite existing warm-start CSV files without copying them to a backup folder first.",
    )
    parser.add_argument(
        "--warm-start-namespace",
        default=None,
        help=(
            "Optional subdirectory below each scenario warm_start folder. "
            "Use this to keep parallel exportguard/noexport pipelines separated."
        ),
    )
    add_solver_arguments(parser)
    parser.add_argument(
        "--gurobi-time-limit-s",
        type=float,
        default=None,
        help="Override Gurobi TimeLimit in seconds for each model solve, e.g. 28800 for 8 hours.",
    )
    parser.add_argument(
        "--benders",
        action="store_true",
        help="Use Benders instead of compact MIP for optimization run kinds.",
    )
    parser.add_argument(
        "--enable-long-revisions",
        action="store_true",
        help="Enable long-revision variables, constraints, heuristic selection, and share constraints.",
    )
    parser.add_argument(
        "--country-export-shortage-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable the country export-shortage guard. Use "
            "--no-country-export-shortage-guard to allow exports and shortage/slack simultaneously."
        ),
    )
    parser.add_argument(
        "--voll-eur-mwh",
        type=float,
        default=None,
        help=(
            "Override the value of lost load of the system_cost objective (EUR/MWh, default 7300). "
            "The batch id gets a _voll<value> suffix."
        ),
    )
    parser.add_argument(
        "--load-blocks",
        type=int,
        default=0,
        help=(
            "Dispatch this many load blocks per week instead of the peak snapshot only. "
            "The CEP inputs must provide the block files and manifest (load/<year>/<model>/load_blocks). The batch id gets a _lb<n> suffix."
        ),
    )
    parser.add_argument(
        "--line-max-loading-factor",
        type=float,
        default=None,
        help=(
            "Override LINE_MAX_LOADING_FACTOR for AC/DC transfer capacities. "
            "Use 1.0 for full nominal line loading instead of the TYNDP matrix default 0.7."
        ),
    )
    parser.add_argument(
        "--objective-preset",
        choices=sorted(OBJECTIVE_PRESETS),
        default="ens",
        help=(
            "Objective preset for optimization runs. "
            "ens is single-objective expected-ENS minimization; "
            "ens_self_supply adds absolute national self-supply slack; "
            "europe_reliability_index maximizes the mean weekly Europe-wide "
            "net-to-gross reserve ratio; "
            "europe_reliability_ens maximizes the mean weekly Europe-wide net-to-gross "
            "reserve ratio with expected ENS penalty."
        ),
    )
    parser.add_argument(
        "--exact-evaluation-workers",
        type=int,
        default=None,
        help="Override EXACT_EVALUATION_N_WORKERS.",
    )
    add_sequential_evaluation_arguments(parser)
    add_stage_workflow_arguments(parser)
    parser.add_argument("--thermal-cost-model", choices=THERMAL_COST_MODELS, default="flat")
    args = parser.parse_args()
    if args.tms_workflow == "local_search" and (args.objective_preset != "system_cost" or args.flow_formulation != "theta"):
        parser.error("TMS local search requires system_cost and theta flow.")
    if "sa_cost" in (args.gms_workflow, args.tms_workflow) and args.objective_preset != "system_cost":
        parser.error("sa_cost ranks plans by cost; it needs --objective-preset system_cost.")
    if (str(args.gms_workflow).startswith("sa_") or args.schedule_heuristic == "sa") and args.enable_long_revisions:
        parser.error("Simulated annealing moves standard revisions only; run without long revisions.")
    try:
        resolve_stage_workflows(args)
    except ValueError as error:
        parser.error(str(error))
    return args


def main() -> None:
    args = _parse_args()
    scenarios = _build_scenarios(
        years=args.years,
        model_aliases=args.models,
        weather_aliases=args.weather,
        network_modes=args.network_modes,
        maintenance_year_profiles=args.maintenance_year_profiles,
        dir_base=args.dir_base,
        national_capacity_source=args.national_capacity_source,
        national_resource_model_alias=args.national_resource_model,
        warm_start_namespace=args.warm_start_namespace,
        model_names={"k128": args.model_name_k128, "k256": args.model_name_k256},
        network_reduction_variant=args.network_reduction_variant,
    )
    scenarios = [
        replace(scenario, load_blocks=args.load_blocks, thermal_cost_model=args.thermal_cost_model,
                gms_workflow=args.gms_workflow, tms_workflow=args.tms_workflow,
                schedule_heuristic=args.schedule_heuristic)
        for scenario in scenarios
    ]
    print(
        f"[matrix] stage={args.stage}, batch_id={args.batch_id}, scenarios={len(scenarios)}, "
        f"dry_run={bool(args.dry_run)}, long_revisions={bool(args.enable_long_revisions)}, "
        f"maintenance_year_profiles={args.maintenance_year_profiles}, "
        f"network_reduction_variant={args.network_reduction_variant}, "
        f"country_export_shortage_guard={bool(args.country_export_shortage_guard)}, "
        f"national_capacity_source={args.national_capacity_source}, "
        f"national_resource_model={args.national_resource_model}, "
        f"line_max_loading_factor_override={args.line_max_loading_factor}, "
        f"gurobi_time_limit_s_override={args.gurobi_time_limit_s}, "
        f"gurobi_param_overrides={_parse_gurobi_param_overrides(args.gurobi_param)}, "
        f"benders_max_iterations_override={args.benders_max_iterations}, "
        f"benders_stabilization_override={args.benders_stabilization}, "
        f"sequential_tms_gms={bool(args.sequential_tms_gms)}, "
        f"sequential_gms_tms={bool(args.sequential_gms_tms)}, "
        f"fix_line_maintenance_from_heuristic_override={args.fix_line_maintenance_from_heuristic}, "
        f"n1_evaluation_override={args.n1_evaluation}, "
        f"n1_evaluation_weather_years_override={args.n1_evaluation_weather_years}, "
        f"n1_evaluation_workers_override={args.n1_evaluation_workers}, "
        f"n1_screening_override={args.n1_screening}",
        flush=True,
    )
    for scenario in scenarios:
        print(
            "[matrix] scenario "
            f"{scenario.short_label}: model={scenario.input_model_name}, "
            f"maintenance_year_start_week={scenario.maintenance_year_start_week}, "
            f"network_mode={scenario.network_mode}, line_maint={int(scenario.line_maint)}, "
            f"weather_selection={scenario.weather_year_selection}, "
            f"weather_weights={scenario.weather_weights_file}",
            flush=True,
        )
    _run_stage(
        stage=args.stage,
        scenarios=scenarios,
        batch_id=cost_batch_id(args.batch_id, load_blocks=args.load_blocks, voll_eur_mwh=args.voll_eur_mwh,
                              thermal_cost_model=args.thermal_cost_model, schedule_heuristic=args.schedule_heuristic),
        # The source batch belongs to the same run family and is given without
        # its suffix as well, as the pipeline supervisor does for every step.
        warm_start_source_batch_id=(
            cost_batch_id(
                str(args.warm_start_source_batch_id),
                load_blocks=args.load_blocks,
                voll_eur_mwh=args.voll_eur_mwh,
                thermal_cost_model=args.thermal_cost_model,
                schedule_heuristic=args.schedule_heuristic,
            )
            if args.warm_start_source_batch_id
            else None
        ),
        dir_base=args.dir_base,
        dir_out=args.dir_out,
        dry_run=args.dry_run,
        rerun_existing=args.rerun_existing,
        continue_on_error=args.continue_on_error,
        backup_existing_warm_start=not bool(args.no_backup_existing_warm_start),
        gurobi_threads=args.gurobi_threads,
        gurobi_method=args.gurobi_method,
        gurobi_crossover=args.gurobi_crossover,
        gurobi_node_method=args.gurobi_node_method,
        gurobi_mip_focus=args.gurobi_mip_focus,
        gurobi_cuts=args.gurobi_cuts,
        gurobi_heuristics=args.gurobi_heuristics,
        gurobi_no_rel_heur_work=args.gurobi_no_rel_heur_work,
        gurobi_param_overrides=_parse_gurobi_param_overrides(args.gurobi_param),
        gurobi_time_limit_s=args.gurobi_time_limit_s,
        objective_preset=args.objective_preset,
        enable_long_revisions=args.enable_long_revisions,
        country_export_shortage_guard=args.country_export_shortage_guard,
        line_max_loading_factor=args.line_max_loading_factor,
        voll_eur_mwh=args.voll_eur_mwh,
        benders=args.benders,
        benders_max_iterations=args.benders_max_iterations,
        benders_stabilization=args.benders_stabilization,
        benders_workers=args.benders_workers,
        exact_evaluation_workers=args.exact_evaluation_workers,
        sequential_tms_gms=bool(args.sequential_tms_gms),
        sequential_gms_tms=bool(args.sequential_gms_tms),
        fix_line_maintenance_from_heuristic=args.fix_line_maintenance_from_heuristic,
        n1_evaluation=args.n1_evaluation,
        n1_evaluation_weather_years=args.n1_evaluation_weather_years,
        n1_evaluation_n_workers=args.n1_evaluation_workers,
        n1_screening=args.n1_screening,
        n1_screening_top_k_ac_corridors=args.n1_screening_top_k_ac_corridors,
        n1_screening_loading_threshold=args.n1_screening_loading_threshold,
        n1_include_ac_lines=args.n1_include_ac_lines,
        n1_include_dc_links=args.n1_include_dc_links,
        heuristic_schedule_suffix=args.heuristic_schedule_suffix,
        heuristic_evaluation_suffix=args.heuristic_evaluation_suffix,
        tms_strengthening=tms_options_from_args(args),
        flow_formulation=args.flow_formulation,
    )


if __name__ == "__main__":
    main()
