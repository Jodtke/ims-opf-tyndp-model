"""Run an actual-2025 OPF matrix for cold and heuristic warm-start solves.

The runner is intentionally narrower than ``run_tyndp2024_matrix.py``:

* target year is fixed to 2025,
* weather years default to historical 2016-2025 actual-load weights,
* network choices default to the 128k and 256k actual reduced grids,
* optimization runs support the compact MIP and optional Benders workflow,
* winter protection defaults to CHP units only and long revisions are opt-in,
* warm runs can optionally optimize GMS and TMS sequentially in either order.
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
    _normalise_warm_start_namespace,
    _parse_gurobi_param_overrides,
    _read_current_ac_semantic_json as _read_current_ac_semantic_json,
    _warm_start_files_required as _warm_start_files_required,
    THERMAL_COST_MODELS,
    _apply_workflow,
    apply_schedule_heuristic,
    existing_schedule_directory,
    resolve_stage_workflows,
    schedule_warm_start_path,
    stage_workflow,
    add_stage_workflow_arguments,
    add_load_block_files,
    cost_batch_id,
    dispatched_load_blocks,
    thermal_units_file_stem,
    LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE as LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE,
    reuse_complete_run,
)
from matrix_common import (
    _normalise_objective_preset as _parse_objective_preset,
)
from network_reduction import (
    DEFAULT_NETWORK_REDUCTION_VARIANT,
    NETWORK_REDUCTION_VARIANTS,
    model_names_for_variant,
    normalize_network_reduction_variant,
    warm_start_input_namespace,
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

DEFAULT_INPUT_ROOT = MAINTENANCE_INPUT_ROOT
DEFAULT_OUTPUT_ROOT = MAINTENANCE_OUTPUT_ROOT
DEFAULT_WEATHER_YEARS = list(range(2016, 2026))
MODEL_NAMES = model_names_for_variant(DEFAULT_NETWORK_REDUCTION_VARIANT)


OBJECTIVE_PRESETS = {
    "ens",
    "ens_self_supply",
    "europe_reliability_index",
    "europe_reliability_ens",
    "system_cost",
}


def _normalise_objective_preset(value: str) -> str:
    return _parse_objective_preset(value, OBJECTIVE_PRESETS)


RUN_KIND_LABELS = {
    "heuristic_pure": "heuristic-schedule-only",
    "opt_cold": "optimization-cold",
    "opt_warm": "optimization-warm",
    "opt_tms_warm": "optimization-tms-warm-fixed-gms",
    "opt_gms_warm": "optimization-gms-warm-fixed-tms",
}

@dataclass(frozen=True)
class Scenario:
    """Dataset-specific grid, weather calendar and maintenance options used to identify a case."""
    maintenance_year_profile: str
    maintenance_year_start_week: int
    year: int
    model_alias: str
    input_model_name: str
    weather_label: str
    weather_years: list[int]
    weather_weights_file: str
    network_mode: str
    line_maint: bool
    national_capacity_source: str | None = None
    warm_start_namespace: tuple[str, ...] = ()
    network_reduction_variant: str = DEFAULT_NETWORK_REDUCTION_VARIANT
    load_blocks: int = 0
    thermal_cost_model: str = "flat"
    schedule_heuristic: str = "constructive"

    @property
    def short_label(self) -> str:
        base = f"{self.maintenance_year_profile}_y{self.year}_{self.model_alias}_{self.weather_label}"
        if self.network_mode != "opf":
            return f"{base}_{self.network_mode}_{self.national_capacity_source}"
        return base if self.line_maint else f"{base}_no_line_maint"


def _weather_label(weather_years: Iterable[int]) -> str:
    years = sorted({int(year) for year in weather_years})
    if not years:
        raise ValueError("At least one weather year is required.")
    return f"hist{min(years)}_{max(years)}"


def _weather_weights_file(weather_years: Iterable[int], *, maintenance_year_profile: str) -> str:
    years = sorted({int(year) for year in weather_years})
    if not years:
        raise ValueError("At least one weather year is required.")
    profile = normalize_maintenance_year_profile(maintenance_year_profile)
    base = Path("weather_year_reduction")
    if profile != "jan_dec":
        base = base / "scenarios" / profile
    return str(
        base
        / "target_year_2025"
        / f"historical_{min(years)}_{max(years)}"
        / f"weatherYears_weights_actual_load_{min(years)}_{max(years)}.csv"
    )


def _scenario_weather_years(
    source_weather_years: Iterable[int],
    *,
    maintenance_year_profile: str,
) -> list[int]:
    source_years = sorted({int(year) for year in source_weather_years})
    if not source_years:
        raise ValueError("At least one source weather year is required.")
    profile = get_maintenance_year_profile(maintenance_year_profile)
    if int(profile.start_week) == 1:
        return source_years
    source_year_set = set(source_years)
    scenario_years = [year for year in source_years if year + 1 in source_year_set]
    if not scenario_years:
        raise ValueError(
            f"Maintenance-year profile {profile.key!r} requires at least two consecutive source weather years."
        )
    return scenario_years


def _ensure_weather_weight_files(*, input_root: Path, scenarios: Iterable[Scenario], dry_run: bool) -> None:
    unique: dict[str, list[int]] = {}
    for scenario in scenarios:
        unique.setdefault(str(scenario.weather_weights_file), list(scenario.weather_years))
    for relative_path, years in unique.items():
        target = Path(input_root) / relative_path
        if target.exists() or dry_run:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        weight = 1.0 / float(len(years))
        rows = ["year;weight", *(f"{int(year)};{weight:.17g}" for year in years)]
        target.write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"[actual-matrix] wrote equal shifted weather weights: {target}", flush=True)


def _build_scenarios(
    *,
    models: Iterable[str],
    weather_years: Iterable[int],
    network_modes: Iterable[str],
    maintenance_year_profiles: Iterable[str],
    line_maint: bool,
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
                model,
                network_reduction_variant=network_reduction_variant,
            )
            for model in models
        )
    )
    national_capacity_source = _normalise_national_capacity_source(national_capacity_source)
    national_resource_model_alias = _normalise_model_alias(
        national_resource_model_alias,
        network_reduction_variant=network_reduction_variant,
    )
    maintenance_profiles = list(
        dict.fromkeys(normalize_maintenance_year_profile(value) for value in maintenance_year_profiles)
    )
    warm_start_namespace_parts = _normalise_warm_start_namespace(warm_start_namespace)
    for maintenance_year_profile in maintenance_profiles:
        profile = get_maintenance_year_profile(maintenance_year_profile)
        years = _scenario_weather_years(
            weather_years,
            maintenance_year_profile=profile.key,
        )
        label = _weather_label(years)
        weights = _weather_weights_file(years, maintenance_year_profile=profile.key)
        for network_mode in network_mode_values:
            if network_mode == "ed_national":
                scenarios.append(
                    Scenario(
                        maintenance_year_profile=profile.key,
                        maintenance_year_start_week=int(profile.start_week),
                        year=2025,
                        model_alias="national",
                        input_model_name=selected_model_names[national_resource_model_alias],
                        weather_label=label,
                        weather_years=years,
                        weather_weights_file=weights,
                        network_mode=network_mode,
                        line_maint=False,
                        national_capacity_source=national_capacity_source,
                        warm_start_namespace=warm_start_namespace_parts,
                        network_reduction_variant=network_reduction_variant,
                    )
                )
                continue
            for alias in model_alias_values:
                scenarios.append(
                    Scenario(
                        maintenance_year_profile=profile.key,
                        maintenance_year_start_week=int(profile.start_week),
                        year=2025,
                        model_alias=alias,
                        input_model_name=selected_model_names[alias],
                        weather_label=label,
                        weather_years=years,
                        weather_weights_file=weights,
                        network_mode=network_mode,
                        line_maint=bool(line_maint),
                        warm_start_namespace=warm_start_namespace_parts,
                        network_reduction_variant=network_reduction_variant,
                    )
                )
    return scenarios


def _build_files(*, scenario: Scenario, fr_file: str, revision_duration_source: str) -> dict[str, Any]:
    """Select the physical inputs and resource tables for this scenario and revision-duration source."""
    from optimization_tyndp_opf import revision_duration_files

    year_tag = f"target_year_{int(scenario.year)}"
    model_name = scenario.input_model_name
    return {
        "NTC": str(Path("transmission") / year_tag / model_name / "ntc_tyndp2024.csv"),
        "DIRECT_NTC": str(Path("transmission") / year_tag / model_name / "ntc_tyndp2024.csv"),
        "COUNTRY_AGGREGATION_MAP": str(
            Path("transmission")
            / year_tag
            / model_name
            / f"country_aggregation_map_{int(scenario.year)}_tyndp2024.csv"
        ),
        "INERTIA_FACTORS": "inertia_factors_entsoe.csv",
        "DIRECT_LOAD": str(
            Path("load") / year_tag / model_name / "disaggregated_load_country_bus_load_pop40_gdp60.csv"
        ),
        "DIRECT_BESS": str(Path("bess") / year_tag / model_name / "bess_capacity_country_bus.csv"),
        "DIRECT_HYDRO_CAPACITIES": str(
            Path("hydro") / year_tag / model_name / "disaggregated_hydro_bus_capacities.csv"
        ),
        "DIRECT_HYDRO_CONSTRAINTS": str(
            Path("hydro") / year_tag / model_name / "disaggregated_hydro_bus_constraints_weekly.csv"
        ),
        "DIRECT_RES": str(
            Path("renewables")
            / year_tag
            / model_name
            / "jrc_entsoe_actual_2025"
            / "disaggregated"
            / "disaggregated_res_country_bus.csv"
        ),
        "DIRECT_THERMAL_UNITS": str(
            Path("powerplants")
            / year_tag
            / model_name
            / "thermal"
            / f"{thermal_units_file_stem(getattr(scenario, 'thermal_cost_model', 'flat'))}.csv"
        ),
        "DIRECT_OTHER_RES": str(
            Path("powerplants") / year_tag / model_name / "other_res" / "other_res_capacity_country_bus.csv"
        ),
        "DIRECT_OTHER_NONRES": str(
            Path("powerplants") / year_tag / model_name / "other_nonres" / "other_nonres_capacity_country_bus.csv"
        ),
        "DIRECT_OTHER_RES_AVAILABILITY": str(
            Path("powerplants")
            / year_tag
            / model_name
            / "other_res"
            / "other_res_availability_country_bus_weekly.csv"
        ),
        "DIRECT_OTHER_NONRES_AVAILABILITY": str(
            Path("powerplants")
            / year_tag
            / model_name
            / "other_nonres"
            / "other_nonres_availability_country_bus_weekly.csv"
        ),
        "DIRECT_DSR_CAPACITY": str(Path("dsr") / year_tag / model_name / "dsr_capacity_country_bus.csv"),
        "DIRECT_DSR_AVAILABILITY": str(
            Path("dsr") / year_tag / model_name / "dsr_availability_country_bus_weekly.csv"
        ),
        "FR": str(fr_file),
        "WEATHER_WEIGHTS": scenario.weather_weights_file,
        "WEATHER_WEEK_SCHEDULE": None,
        "MAX_REV_PLANTS": "plants_max_weekly_revisions_country.csv",
        **revision_duration_files(revision_duration_source),
        "NETWORK_BUSES": str(Path("grid") / year_tag / model_name / "buses.csv"),
        "NETWORK_PLANTS": str(Path("grid") / year_tag / model_name / "plants.csv"),
        "NETWORK_LINES": str(Path("grid") / year_tag / model_name / "lines.csv"),
        "NETWORK_TRANSFORMERS": str(Path("grid") / year_tag / model_name / "transformers.csv"),
        "NETWORK_LINKS": str(Path("grid") / year_tag / model_name / "links.csv"),
        "NETWORK_CONVERTERS": str(Path("grid") / year_tag / model_name / "converters.csv"),
        "NETWORK_BUSES_WITH_CLUSTERS": str(
            Path("grid") / year_tag / model_name / "buses_with_clusters.csv"
        ),
    }


def _warm_start_input_namespace(scenario: Scenario) -> str:
    return warm_start_input_namespace(
        network_reduction_variant=scenario.network_reduction_variant,
        model_alias=scenario.model_alias,
        national=scenario.network_mode == "ed_national",
    )


def _warm_start_dir_param(scenario: Scenario) -> str:
    return str(schedule_warm_start_path(scenario, _warm_start_input_namespace(scenario)))


def _warm_start_dir(*, input_root: Path, scenario: Scenario) -> Path:
    return existing_schedule_directory(input_root / _warm_start_dir_param(scenario))


def _model_run_code(scenario: Scenario) -> str:
    if _normalise_network_mode(scenario.network_mode) == "ed_national":
        source_codes = {
            "line_aggregate": "nat_la",
            "ntc": "nat_ntc",
        }
        return source_codes.get(
            str(scenario.national_capacity_source),
            f"nat_{_compact_label_token(str(scenario.national_capacity_source), max_len=8)}",
        )
    return _compact_label_token(str(scenario.model_alias), max_len=8)


def _run_id(
    *,
    batch_id: str,
    run_kind: str,
    scenario: Scenario,
    workflow: str,
    objective_preset: str = "ens",
    fix_line_maintenance_from_heuristic: bool | None = None,
    n1_evaluation: bool | None = None,
    sequence: str | None = None,
    gms_workflow: str | None = None,
    tms_workflow: str | None = None,
) -> str:
    if run_kind not in RUN_KIND_LABELS:
        raise AssertionError(f"Unhandled run kind: {run_kind}")
    return matrix_run_id(
        model_code=_model_run_code(scenario), scenario=scenario, run_kind=run_kind,
        stage=workflow, batch_id=batch_id, objective_preset=objective_preset,
        sequence=sequence, gms=gms_workflow, tms=tms_workflow,
        fix_line_maintenance_from_heuristic=fix_line_maintenance_from_heuristic, n1_evaluation=n1_evaluation,
    )


def _scenario_output_root(*, output_root: Path, scenario: Scenario) -> Path:
    return scenario_root(output_root, scenario)


def _run_dir(*, output_root: Path, scenario: Scenario, run_id: str) -> Path:
    return _scenario_output_root(output_root=output_root, scenario=scenario) / run_id


def _base_params(
    *,
    scenario: Scenario,
    time_limit_s: float,
    gurobi_threads: int | None,
    long_revisions: bool,
    validate_long_revision_feasibility: bool,
    exact_fixed_schedule_evaluation: bool,
    exact_evaluation_workers: int,
    self_supply_guard: bool,
    country_export_shortage_guard: bool,
) -> dict[str, Any]:
    """Combine shared solver settings with this dataset's calendar, revision inputs and operating assumptions."""
    long_revision_min_share = 0.1 if bool(long_revisions) else 0.0
    long_revision_max_share = 0.5 if bool(long_revisions) else 0.0
    gurobi_parameters = gurobi_defaults(float(time_limit_s))
    if gurobi_threads is not None and int(gurobi_threads) > 0:
        gurobi_parameters["THREADS"] = int(gurobi_threads)

    sample_years = min(7, len(scenario.weather_years))

    network_mode = _normalise_network_mode(scenario.network_mode)
    maintenance_profile = get_maintenance_year_profile(scenario.maintenance_year_profile)
    line_maint = bool(scenario.line_maint)
    national_capacity_source = (
        _normalise_national_capacity_source(scenario.national_capacity_source or DEFAULT_NATIONAL_CAPACITY_SOURCE)
        if network_mode == "ed_national"
        else None
    )
    params = {
        **shared_parameters(scenario),
        "YEAR": int(scenario.year),
        "MAINTENANCE_YEAR_PROFILE": maintenance_profile.key,
        "MAINTENANCE_YEAR_START_WEEK": int(maintenance_profile.start_week),
        "MAINTENANCE_YEAR_FIRST_WEATHER_YEAR": min(scenario.weather_years),
        "MAINTENANCE_YEAR_LAST_WEATHER_YEAR": max(scenario.weather_years),
        "WINTER_WEEKS": rotate_calendar_weeks_to_model(
            CALENDAR_WINTER_WEEKS,
            start_week=int(maintenance_profile.start_week),
        ),
        "LINE_MAINT": line_maint,
        "NTC": bool(network_mode == "ed_national" and national_capacity_source == "ntc"),
        "NETWORK_MODE": network_mode,
        "NATIONAL_ED_CAPACITY_SOURCE": national_capacity_source,
        "FLOW_FORMULATION": "theta" if network_mode == "opf" else "transport",
        "BENDERS": True,
        "WARM_START_HEURISTIC_DIR": _warm_start_dir_param(scenario),
        "LONG_REVISION_MIN_SHARE": long_revision_min_share,
        "LONG_REVISION_MAX_SHARE": long_revision_max_share,
        "LONG_REVISION_ENABLED": bool(long_revisions),
        "HEURISTIC_LONG_REVISION_SELECTION_MODE": "capacity_share" if bool(long_revisions) else "none",
        "REVISION_DURATION_SOURCE": "historical",
        "EXACT_SINGLE_LINE_OUTAGE": line_maint,
        "DISAGGREGATE_PARALLEL_AC_LINES": line_maint,
        "LINE_MAX_LOADING_FACTOR": 1.0 if national_capacity_source == "ntc" else 0.7,
        "COUNTRY_EXPORT_SHORTAGE_GUARD": bool(country_export_shortage_guard),
        "EXACT_EVALUATION_N_WORKERS": max(1, int(exact_evaluation_workers)),
        "EXACT_FIXED_SCHEDULE_EVALUATION": bool(exact_fixed_schedule_evaluation),
        "HEURISTIC_LINE_FLOW_SAMPLE_YEARS": sample_years,
        "HEURISTIC_FEASIBILITY_RECOURSE_MAX_ROUNDS": 0,
        "HEURISTIC_FEASIBILITY_RECOURSE_LINE_REPAIR_MAX_ITER": 0,
        "HEURISTIC_FEASIBILITY_RECOURSE_CANDIDATE_WEEKS": 0,
        "HEURISTIC_FEASIBILITY_RECOURSE_SAMPLE_YEARS": sample_years,
        "HEURISTIC_VALIDATE_LONG_REVISION_FEASIBILITY": bool(validate_long_revision_feasibility),
        "GUROBI_PARAMETERS": gurobi_parameters,
    }
    if bool(self_supply_guard):
        params["COUNTRY_SELF_SUPPLY_MIN_MARGIN"] = 0.0
        params["COUNTRY_SELF_SUPPLY_HARD"] = True
        params["COUNTRY_SELF_SUPPLY_SLACK_PENALTY_M"] = 0.0
    _apply_network_mode(params)
    return params


def _apply_objective_preset(params: dict[str, Any], preset: str) -> None:
    configure_objective(params, _normalise_objective_preset(preset))


def _apply_run_kind(params: dict[str, Any], *, run_kind: str) -> None:
    if run_kind not in RUN_KIND_LABELS:
        raise ValueError(f"Unknown run kind: {run_kind}")
    configure_schedule_stage(params, run_kind)
    if run_kind == "heuristic_pure":
        params["BENDERS"] = False


def _write_run_config(
    *,
    input_root: Path,
    output_root: Path,
    files: dict[str, Any],
    params: dict[str, Any],
    run_id: str,
    run_dir: Path,
    run_kind: str,
    batch_id: str,
    scenario: Scenario,
) -> None:
    from optimization_tyndp_opf import build_io

    run_config = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_semantics": _current_ac_model_semantics(),
        "batch_id": batch_id,
        "run_kind": run_kind,
        "scenario": _jsonable(scenario.__dict__),
        "paths": {
            "input_root": str(input_root),
            "output_root": str(output_root),
            "run_id": run_id,
            "run_dir": str(run_dir),
        },
        "files": _jsonable(files),
        "params": _jsonable(params),
        "io": build_io(
            dir_base=input_root,
            dir_out=_scenario_output_root(output_root=output_root, scenario=scenario),
            files=files,
            ref_years=[int(scenario.year)],
        ),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_config.json").write_text(json.dumps(_jsonable(run_config), indent=2), encoding="utf-8")


def _copy_warm_start_from_pure_run(
    *,
    scenario: Scenario,
    pure_run_dir: Path,
    input_root: Path,
    batch_id: str,
    dry_run: bool,
    backup_existing: bool,
) -> Path:
    return copy_pure_heuristic_schedule(
        scenario=scenario, pure_run_dir=pure_run_dir,
        destination=input_root / _warm_start_dir_param(scenario),
        batch_id=batch_id, dry_run=dry_run, backup_existing=backup_existing,
        backup_name=f"_backup_before_actual_matrix_{batch_id}",
        log_prefix="actual-matrix",
    )


def _validate_warm_start_available(
    *,
    scenario: Scenario,
    input_root: Path,
    batch_id: str,
) -> None:
    warm_dir = _warm_start_dir(input_root=input_root, scenario=scenario)
    validate_prepared_schedule(warm_dir, scenario, batch_id)


def _prepare_sequential_gms_input(
    *,
    scenario: Scenario,
    tms_run_dir: Path,
    input_root: Path,
    batch_id: str,
    dry_run: bool,
) -> Path:
    heuristic_dir = _warm_start_dir(input_root=input_root, scenario=scenario)
    destination = Path(tms_run_dir) / "gms_warm_start"
    print(
        f"[actual-matrix] sequential handoff {scenario.short_label}: "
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


def _find_latest_pure_heuristic_run(*, output_root: Path, scenario: Scenario, batch_id: str | None = None) -> Path | None:
    scenario_root = _scenario_output_root(output_root=output_root, scenario=scenario)
    return find_pure_heuristic_run(
        directories=[scenario_root, scenario_root / str(int(scenario.year))], scenario=scenario, batch_id=batch_id,
        batch_in_params=False, timestamp_from_config=False,
    )


def _execute_existing_heuristic_evaluation(
    *,
    scenario: Scenario,
    input_root: Path,
    output_root: Path,
    fr_file: str,
    dry_run: bool,
    rerun_existing: bool,
    time_limit_s: float,
    gurobi_threads: int | None,
    gurobi_method: int | None,
    gurobi_crossover: int | None,
    gurobi_node_method: int | None,
    gurobi_mip_focus: int | None,
    gurobi_cuts: int | None,
    gurobi_heuristics: float | None,
    gurobi_no_rel_heur_work: float | None,
    gurobi_param_overrides: dict[str, Any] | None,
    objective_preset: str,
    benders_workers: int | None,
    benders_max_iterations: int | None,
    benders_stabilization: bool | None,
    exact_evaluation_workers: int,
    long_revisions: bool,
    validate_long_revision_feasibility: bool,
    self_supply_guard: bool,
    country_export_shortage_guard: bool,
    line_max_loading_factor: float | None,
    voll_eur_mwh: float | None = None,
    schedule_suffix: str,
    evaluation_suffix: str,
    batch_id: str | None = None,
    flow_formulation: str = "theta",
) -> Path:
    """Dispatch an existing schedule under the selected guard and write suffixed outputs in its source directory."""
    pure_run_dir = _find_latest_pure_heuristic_run(output_root=output_root, scenario=scenario, batch_id=batch_id)
    if pure_run_dir is None and dry_run:
        pure_run_dir = _run_dir(
            output_root=output_root,
            scenario=scenario,
            run_id=_run_id(
                batch_id=str(batch_id or "dry_run"),
                run_kind="heuristic_pure",
                scenario=scenario,
                workflow="mip",
            ),
        )
    if pure_run_dir is None:
        raise FileNotFoundError(f"No pure schedule-only heuristic output found for {scenario.short_label}.")

    print(
        f"[actual-matrix] evaluate-heuristic {scenario.short_label}: {pure_run_dir} "
        f"-> *{evaluation_suffix}.csv",
        flush=True,
    )

    if dry_run:
        return pure_run_dir

    if _is_heuristic_evaluation_complete(pure_run_dir, evaluation_suffix) and not rerun_existing:
        print(f"[actual-matrix] skip evaluated heuristic: {pure_run_dir}", flush=True)
        return pure_run_dir

    params = _base_params(
        scenario=scenario,
        time_limit_s=time_limit_s,
        gurobi_threads=gurobi_threads,
        long_revisions=long_revisions,
        validate_long_revision_feasibility=validate_long_revision_feasibility,
        exact_fixed_schedule_evaluation=True,
        exact_evaluation_workers=exact_evaluation_workers,
        self_supply_guard=self_supply_guard,
        country_export_shortage_guard=country_export_shortage_guard,
    )
    _apply_objective_preset(params, objective_preset)
    if line_max_loading_factor is not None:
        params["LINE_MAX_LOADING_FACTOR"] = float(line_max_loading_factor)
    if voll_eur_mwh is not None:
        params["VOLL_EUR_MWH"] = float(voll_eur_mwh)
    params["FLOW_FORMULATION"] = flow_formulation if scenario.network_mode == "opf" else "transport"
    params["EXACT_FIXED_SCHEDULE_EVALUATION"] = scenario.network_mode == "opf"
    apply_gurobi_overrides(
        params, gurobi_param_overrides, method=gurobi_method, crossover=gurobi_crossover,
        node_method=gurobi_node_method, mip_focus=gurobi_mip_focus, cuts=gurobi_cuts,
        heuristics=gurobi_heuristics, no_rel_heur_work=gurobi_no_rel_heur_work,
    )
    if benders_workers is not None:
        params["BENDERS_N_WORKERS"] = int(benders_workers)
    if benders_max_iterations is not None:
        params["BENDERS_MAX_ITERATIONS"] = int(benders_max_iterations)
    if benders_stabilization is not None:
        params["BENDERS_STABILIZATION"] = bool(benders_stabilization)

    files = _build_files(
        scenario=scenario,
        fr_file=fr_file,
        revision_duration_source=params["REVISION_DURATION_SOURCE"],
    )
    files = add_load_block_files(
        files,
        # The evaluation fixes every schedule, so it can dispatch the blocks
        # and report annual costs like the GMS stage of the same batch.
        load_blocks=dispatched_load_blocks(scenario.load_blocks, line_maint=params["LINE_MAINT"], fixed_lines=True),
        year=scenario.year,
        model_name=scenario.input_model_name,
    )

    from optimization_tyndp_opf import optimize_revisions_singleyear

    optimize_revisions_singleyear(
        base_input_dir=input_root,
        base_output_dir=_scenario_output_root(output_root=output_root, scenario=scenario),
        files=files,
        maintenance_year_first_weather_year=params["MAINTENANCE_YEAR_FIRST_WEATHER_YEAR"],
        maintenance_year_last_weather_year=params["MAINTENANCE_YEAR_LAST_WEATHER_YEAR"],
        existing_heuristic_schedule_dir=pure_run_dir,
        existing_heuristic_schedule_suffix=schedule_suffix,
        heuristic_evaluation_output_suffix=evaluation_suffix,
        run_id=pure_run_dir.name,
        **solver_arguments(params, evaluate_schedule=True),
    )
    return pure_run_dir


def _execute_run(
    *,
    scenario: Scenario,
    run_kind: str,
    batch_id: str,
    workflow: str,
    input_root: Path,
    output_root: Path,
    fr_file: str,
    dry_run: bool,
    rerun_existing: bool,
    time_limit_s: float,
    gurobi_threads: int | None,
    gurobi_method: int | None,
    gurobi_crossover: int | None,
    gurobi_node_method: int | None,
    gurobi_mip_focus: int | None,
    gurobi_cuts: int | None,
    gurobi_heuristics: float | None,
    gurobi_no_rel_heur_work: float | None,
    gurobi_param_overrides: dict[str, Any] | None,
    objective_preset: str,
    benders_workers: int | None,
    benders_max_iterations: int | None,
    benders_stabilization: bool | None,
    exact_fixed_schedule_evaluation: bool,
    exact_evaluation_workers: int,
    long_revisions: bool,
    validate_long_revision_feasibility: bool,
    self_supply_guard: bool,
    country_export_shortage_guard: bool,
    line_max_loading_factor: float | None,
    voll_eur_mwh: float | None = None,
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
    gms_workflow: str | None = None,
    tms_workflow: str | None = None,
) -> Path:
    """Resolve the stage, record its effective configuration and invoke the single-year solver."""
    workflow = stage_workflow(run_kind, workflow, gms_workflow, tms_workflow)
    run_id = _run_id(
        batch_id=batch_id,
        run_kind=run_kind,
        scenario=scenario,
        workflow=workflow,
        objective_preset=objective_preset,
        fix_line_maintenance_from_heuristic=fix_line_maintenance_from_heuristic,
        n1_evaluation=n1_evaluation,
        sequence=sequence,
        gms_workflow=gms_workflow,
        tms_workflow=tms_workflow,
    )
    run_dir = _run_dir(output_root=output_root, scenario=scenario, run_id=run_id)
    print(f"[actual-matrix] {RUN_KIND_LABELS[run_kind]} {scenario.short_label} -> {run_dir}", flush=True)

    if dry_run:
        return run_dir

    params = _base_params(
        scenario=scenario,
        time_limit_s=time_limit_s,
        gurobi_threads=gurobi_threads,
        long_revisions=long_revisions,
        validate_long_revision_feasibility=validate_long_revision_feasibility,
        exact_fixed_schedule_evaluation=exact_fixed_schedule_evaluation,
        exact_evaluation_workers=exact_evaluation_workers,
        self_supply_guard=self_supply_guard,
        country_export_shortage_guard=country_export_shortage_guard,
    )
    if reuse_complete_run(run_dir, params, rerun_existing=rerun_existing, label="actual-matrix"):
        return run_dir

    _apply_objective_preset(params, objective_preset)
    _apply_workflow(params, workflow)
    _apply_run_kind(params, run_kind=run_kind)
    apply_schedule_heuristic(params, scenario.schedule_heuristic, run_kind=run_kind)
    params["TMS_STRENGTHENING"] = tms_options_for_run(run_kind, tms_strengthening)
    params["FLOW_FORMULATION"] = flow_formulation if scenario.network_mode == "opf" else "transport"
    params["SEQUENTIAL_ORDER"] = sequence
    if line_max_loading_factor is not None:
        params["LINE_MAX_LOADING_FACTOR"] = float(line_max_loading_factor)
    if voll_eur_mwh is not None:
        params["VOLL_EUR_MWH"] = float(voll_eur_mwh)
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
        warm_dir = _warm_start_dir(input_root=input_root, scenario=scenario)
        params["WARM_START_HEURISTIC_DIR"] = str(warm_dir.relative_to(input_root))
    apply_gurobi_overrides(
        params, gurobi_param_overrides, method=gurobi_method, crossover=gurobi_crossover,
        node_method=gurobi_node_method, mip_focus=gurobi_mip_focus, cuts=gurobi_cuts,
        heuristics=gurobi_heuristics, no_rel_heur_work=gurobi_no_rel_heur_work,
    )
    if benders_workers is not None:
        params["BENDERS_N_WORKERS"] = int(benders_workers)
    if benders_max_iterations is not None:
        params["BENDERS_MAX_ITERATIONS"] = int(benders_max_iterations)
    if benders_stabilization is not None:
        params["BENDERS_STABILIZATION"] = bool(benders_stabilization)

    files = _build_files(
        scenario=scenario,
        fr_file=fr_file,
        revision_duration_source=params["REVISION_DURATION_SOURCE"],
    )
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
        input_root=input_root,
        output_root=output_root,
        files=files,
        params=params,
        run_id=run_id,
        run_dir=run_dir,
        run_kind=run_kind,
        batch_id=batch_id,
        scenario=scenario,
    )

    from optimization_tyndp_opf import optimize_revisions_singleyear

    optimize_revisions_singleyear(
        base_input_dir=input_root,
        base_output_dir=_scenario_output_root(output_root=output_root, scenario=scenario),
        files=files,
        maintenance_year_first_weather_year=params["MAINTENANCE_YEAR_FIRST_WEATHER_YEAR"],
        maintenance_year_last_weather_year=params["MAINTENANCE_YEAR_LAST_WEATHER_YEAR"],
        run_id=run_id,
        **solver_arguments(params),
    )
    return run_dir


def _write_batch_manifest(
    *,
    output_root: Path,
    batch_id: str,
    stage: str,
    workflow: str,
    scenarios: list[Scenario],
    dry_run: bool,
    line_max_loading_factor: float | None,
    objective_preset: str,
    voll_eur_mwh: float | None = None,
    benders_stabilization: bool | None,
    country_export_shortage_guard: bool,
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
    gms_workflow: str | None = None,
    tms_workflow: str | None = None,
) -> None:
    if dry_run:
        return
    manifest = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "batch_id": batch_id,
        "stage": stage,
        "objective_preset": objective_preset,
        "opf_flow_formulation": flow_formulation,
        "workflow": workflow,
        "gms_stage_workflow": str(gms_workflow or workflow),
        "tms_stage_workflow": str(tms_workflow or workflow),
        "line_max_loading_factor_override": (
            None if line_max_loading_factor is None else float(line_max_loading_factor)
        ),
        "voll_eur_mwh_override": None if voll_eur_mwh is None else float(voll_eur_mwh),
        "benders_stabilization_override": (
            None if benders_stabilization is None else bool(benders_stabilization)
        ),
        "country_export_shortage_guard": bool(country_export_shortage_guard),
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
    manifest_dir = output_root / "batches"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / f"{batch_id}_{stage}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _run_stage(
    *,
    stage: str,
    run_kinds: set[str],
    scenarios: list[Scenario],
    batch_id: str,
    warm_start_source_batch_id: str | None,
    workflow: str,
    input_root: Path,
    output_root: Path,
    fr_file: str,
    dry_run: bool,
    rerun_existing: bool,
    continue_on_error: bool,
    backup_existing_warm_start: bool,
    time_limit_s: float,
    gurobi_threads: int | None,
    gurobi_method: int | None,
    gurobi_crossover: int | None,
    gurobi_node_method: int | None,
    gurobi_mip_focus: int | None,
    gurobi_cuts: int | None,
    gurobi_heuristics: float | None,
    gurobi_no_rel_heur_work: float | None,
    gurobi_param_overrides: dict[str, Any] | None,
    objective_preset: str,
    benders_workers: int | None,
    benders_max_iterations: int | None,
    benders_stabilization: bool | None,
    exact_fixed_schedule_evaluation: bool,
    exact_evaluation_workers: int,
    long_revisions: bool,
    validate_long_revision_feasibility: bool,
    self_supply_guard: bool,
    country_export_shortage_guard: bool,
    line_max_loading_factor: float | None,
    voll_eur_mwh: float | None = None,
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
    gms_workflow: str | None = None,
    tms_workflow: str | None = None,
) -> None:
    """Bind dataset IO/parameters to the shared, failure-aware stage engine."""
    batch_id = flow_batch_id(batch_id, flow_formulation)
    sequence = sequential_order(tms_gms=sequential_tms_gms, gms_tms=sequential_gms_tms)
    _write_batch_manifest(
            output_root=output_root,
            batch_id=batch_id,
            stage=stage,
            workflow=workflow,
            gms_workflow=gms_workflow,
            tms_workflow=tms_workflow,
            scenarios=scenarios,
            objective_preset=objective_preset,
            dry_run=dry_run,
            line_max_loading_factor=line_max_loading_factor,
            voll_eur_mwh=voll_eur_mwh,
            benders_stabilization=benders_stabilization,
            country_export_shortage_guard=country_export_shortage_guard,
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
        input_root=input_root,
        output_root=output_root,
        fr_file=fr_file,
        dry_run=dry_run,
        rerun_existing=rerun_existing,
        time_limit_s=time_limit_s,
        gurobi_threads=gurobi_threads,
        gurobi_method=gurobi_method,
        gurobi_crossover=gurobi_crossover,
        gurobi_node_method=gurobi_node_method,
        gurobi_mip_focus=gurobi_mip_focus,
        gurobi_cuts=gurobi_cuts,
        gurobi_heuristics=gurobi_heuristics,
        gurobi_no_rel_heur_work=gurobi_no_rel_heur_work,
        gurobi_param_overrides=gurobi_param_overrides,
        objective_preset=objective_preset,
        benders_workers=benders_workers,
        benders_max_iterations=benders_max_iterations,
        benders_stabilization=benders_stabilization,
        exact_evaluation_workers=exact_evaluation_workers,
        long_revisions=long_revisions,
        validate_long_revision_feasibility=validate_long_revision_feasibility,
        self_supply_guard=self_supply_guard,
        country_export_shortage_guard=country_export_shortage_guard,
        line_max_loading_factor=line_max_loading_factor,
        voll_eur_mwh=voll_eur_mwh,
    )
    run = partial(
        _execute_run, **common,
        workflow=workflow,
        gms_workflow=gms_workflow,
        tms_workflow=tms_workflow,
        exact_fixed_schedule_evaluation=exact_fixed_schedule_evaluation,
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
        find_pure=partial(_find_latest_pure_heuristic_run, output_root=output_root, batch_id=batch_id),
        copy_warm=partial(_copy_warm_start_from_pure_run, input_root=input_root, batch_id=batch_id,
                          dry_run=dry_run, backup_existing=backup_existing_warm_start),
        validate_warm=partial(_validate_warm_start_available, input_root=input_root,
                              batch_id=warm_start_source_batch_id or batch_id),
        optimize=optimize,
        prepare_tms=lambda scenario, first: prepare_sequential_tms_warm_start(
            heuristic_warm_start_dir=_warm_start_dir(input_root=input_root, scenario=scenario),
            gms_run_dir=first, batch_id=batch_id, scenario=_jsonable(scenario.__dict__), dry_run=dry_run,
        ),
        prepare_gms=lambda scenario, first: _prepare_sequential_gms_input(
            scenario=scenario, tms_run_dir=first, input_root=input_root, batch_id=batch_id, dry_run=dry_run,
        ),
    )
    plan = StagePlan(
        pure=stage in {"heuristic-pure", "pure-heuristics", "all"},
        evaluate=stage in {"evaluate-heuristic", "evaluate-heuristics", "all"},
        cold=stage in {"optimizations", "cold-optimizations", "all"} and "cold" in run_kinds,
        warm=stage in {"optimizations", "warm-optimizations", "all"} and "warm" in run_kinds,
        label="actual-matrix",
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
            "heuristic-pure",
            "pure-heuristics",
            "evaluate-heuristic",
            "evaluate-heuristics",
            "prepare-warm-start",
            "optimizations",
            "cold-optimizations",
            "warm-optimizations",
            "all",
        ],
        default="optimizations",
        help="Stage to execute. Use all to create heuristic warm starts and then run cold+warm optimizations.",
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--models", nargs="+", default=["128k", "256k"], help="Model aliases or full model names.")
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
            "Maintenance-year calendars: jan_dec and/or w17_w16. For w17_w16, "
            "the final source year is used only for weeks 1-16 of the preceding start year."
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
    parser.add_argument("--weather-years", type=int, nargs="+", default=DEFAULT_WEATHER_YEARS)
    parser.add_argument(
        "--national-capacity-source",
        choices=sorted(NATIONAL_CAPACITY_SOURCES),
        default=DEFAULT_NATIONAL_CAPACITY_SOURCE,
        help="Cross-border capacities for ed_national. Default: line_aggregate.",
    )
    parser.add_argument(
        "--national-resource-model",
        choices=sorted(MODEL_NAMES),
        default=DEFAULT_NATIONAL_RESOURCE_MODEL_ALIAS,
        help="Input model used to aggregate national resources. Default: k256.",
    )
    parser.add_argument("--batch-id", default=f"actual2025_matrix_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}")
    parser.add_argument(
        "--warm-start-source-batch-id",
        default=None,
        help=(
            "Expected batch_id in warm_start_source.json. Defaults to --batch-id; "
            "set this when the optimization output uses a distinct batch id."
        ),
    )
    parser.add_argument("--workflow", choices=["benders", "mip"], default="mip")
    parser.add_argument("--benders", dest="workflow", action="store_const", const="benders", help="Alias for --workflow benders.")
    parser.add_argument("--no-benders", dest="workflow", action="store_const", const="mip", help="Alias for --workflow mip.")
    add_stage_workflow_arguments(parser)
    parser.add_argument("--run-kinds", nargs="+", choices=["cold", "warm"], default=["cold", "warm"])
    parser.add_argument(
        "--objective-preset",
        choices=sorted(OBJECTIVE_PRESETS),
        default="ens",
    )
    parser.add_argument("--fr-file", default="frequency_reserves_2025_tyndp2024.csv")
    parser.add_argument("--time-limit-s", "--gurobi-time-limit-s", dest="time_limit_s", type=float, default=8 * 3600)
    add_solver_arguments(parser)
    parser.add_argument("--exact-fixed-schedule-evaluation", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--exact-evaluation-workers", type=int, default=1)
    add_sequential_evaluation_arguments(parser)
    parser.add_argument(
        "--thermal-cost-model",
        choices=THERMAL_COST_MODELS,
        default="flat",
        help=(
            "Thermal unit table to run on. eraa_age_classes reads thermal_units_eraa_age_classes.csv, written by "
            "prepare_actual_2025_opf_inputs.py --thermal-cost-model eraa_age_classes; such runs get a batch id "
            "suffix _eraa and their own warm-start namespace."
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
            "Prepare the block inputs with prepare_actual_2025_opf_inputs.py --load-blocks first. The batch id gets a _lb<n> suffix."
        ),
    )
    parser.add_argument(
        "--line-max-loading-factor",
        type=float,
        default=None,
        help=(
            "Override LINE_MAX_LOADING_FACTOR for AC/DC transfer capacities. "
            "The actual-2025 matrix default is 0.7, except for NTC capacities."
        ),
    )
    parser.add_argument(
        "--heuristic-schedule-suffix",
        default="_heuristic",
        help="Suffix of schedule-only heuristic CSV files to read for --stage evaluate-heuristic.",
    )
    parser.add_argument(
        "--heuristic-evaluation-suffix",
        default="_heuristic_eval",
        help="Suffix used for evaluated heuristic output CSV files written in-place.",
    )
    parser.add_argument("--line-maint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--long-revisions", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--self-supply-guard",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Activate the hard national self-supply margin constraint "
            "COUNTRY_SELF_SUPPLY_MIN_MARGIN=0 without adding self-supply slack to the objective."
        ),
    )
    parser.add_argument(
        "--country-export-shortage-guard",
        "--export-shortage-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Prevent simultaneous country net export and ENS/FR shortage. "
            "Use --no-country-export-shortage-guard for the no-guard variant."
        ),
    )
    parser.add_argument(
        "--validate-long-revision-feasibility",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable the capacity-share long-revision feasibility pre-check during heuristic warm-start generation.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned runs without executing solver calls.")
    parser.add_argument("--rerun-existing", action="store_true", help="Allow appending/overwriting an existing run directory.")
    parser.add_argument("--continue-on-error", action="store_true", help="Continue with remaining scenarios after a scenario fails.")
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
    args = parser.parse_args()
    if args.tms_workflow == "local_search" and args.objective_preset != "system_cost":
        parser.error("--tms-workflow local_search ranks plans by cost; it needs --objective-preset system_cost.")
    if "sa_cost" in (args.gms_workflow, args.tms_workflow) and args.objective_preset != "system_cost":
        parser.error("sa_cost ranks plans by cost; it needs --objective-preset system_cost.")
    if (str(args.gms_workflow).startswith("sa_") or args.schedule_heuristic == "sa") and args.long_revisions:
        parser.error("Simulated annealing moves standard revisions only; run without long revisions.")
    try:
        resolve_stage_workflows(args)
    except ValueError as error:
        parser.error(str(error))
    return args


def main() -> None:
    args = _parse_args()
    scenarios = _build_scenarios(
        models=args.models,
        weather_years=args.weather_years,
        network_modes=args.network_modes,
        maintenance_year_profiles=args.maintenance_year_profiles,
        line_maint=bool(args.line_maint),
        national_capacity_source=args.national_capacity_source,
        national_resource_model_alias=args.national_resource_model,
        warm_start_namespace=args.warm_start_namespace,
        model_names={"k128": args.model_name_k128, "k256": args.model_name_k256},
        network_reduction_variant=args.network_reduction_variant,
    )
    scenarios = [
        replace(scenario, load_blocks=args.load_blocks, thermal_cost_model=args.thermal_cost_model,
                schedule_heuristic=args.schedule_heuristic)
        for scenario in scenarios
    ]
    _ensure_weather_weight_files(
        input_root=Path(args.input_root),
        scenarios=scenarios,
        dry_run=bool(args.dry_run),
    )
    print(
        f"[actual-matrix] stage={args.stage}, batch_id={args.batch_id}, scenarios={len(scenarios)}, "
        f"maintenance_year_profiles={args.maintenance_year_profiles}, "
        f"network_reduction_variant={args.network_reduction_variant}, "
        f"country_export_shortage_guard={bool(args.country_export_shortage_guard)}, "
        f"national_capacity_source={args.national_capacity_source}, "
        f"national_resource_model={args.national_resource_model}, "
        f"sequential_tms_gms={bool(args.sequential_tms_gms)}, "
        f"sequential_gms_tms={bool(args.sequential_gms_tms)}, "
        f"fix_line_maintenance_from_heuristic_override={args.fix_line_maintenance_from_heuristic}, "
        f"n1_evaluation_override={args.n1_evaluation}, "
        f"n1_evaluation_weather_years_override={args.n1_evaluation_weather_years}, "
        f"n1_evaluation_workers_override={args.n1_evaluation_workers}, "
        f"n1_screening_override={args.n1_screening}",
        flush=True,
    )
    run_kinds = {str(value).strip().lower() for value in args.run_kinds}
    _run_stage(
        stage=str(args.stage),
        run_kinds=run_kinds,
        scenarios=scenarios,
        batch_id=cost_batch_id(
            str(args.batch_id),
            load_blocks=args.load_blocks,
            voll_eur_mwh=args.voll_eur_mwh,
            thermal_cost_model=args.thermal_cost_model,
            schedule_heuristic=args.schedule_heuristic,
        ),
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
        workflow=str(args.workflow),
        input_root=Path(args.input_root),
        output_root=Path(args.output_root),
        fr_file=str(args.fr_file),
        dry_run=bool(args.dry_run),
        rerun_existing=bool(args.rerun_existing),
        continue_on_error=bool(args.continue_on_error),
        backup_existing_warm_start=not bool(args.no_backup_existing_warm_start),
        time_limit_s=float(args.time_limit_s),
        gurobi_threads=args.gurobi_threads,
        gurobi_method=args.gurobi_method,
        gurobi_crossover=args.gurobi_crossover,
        gurobi_node_method=args.gurobi_node_method,
        gurobi_mip_focus=args.gurobi_mip_focus,
        gurobi_cuts=args.gurobi_cuts,
        gurobi_heuristics=args.gurobi_heuristics,
        gurobi_no_rel_heur_work=args.gurobi_no_rel_heur_work,
        gurobi_param_overrides=_parse_gurobi_param_overrides(args.gurobi_param),
        objective_preset=str(args.objective_preset),
        benders_workers=args.benders_workers,
        benders_max_iterations=args.benders_max_iterations,
        benders_stabilization=args.benders_stabilization,
        exact_fixed_schedule_evaluation=bool(args.exact_fixed_schedule_evaluation),
        exact_evaluation_workers=int(args.exact_evaluation_workers),
        long_revisions=bool(args.long_revisions),
        validate_long_revision_feasibility=bool(args.validate_long_revision_feasibility),
        self_supply_guard=bool(args.self_supply_guard),
        country_export_shortage_guard=bool(args.country_export_shortage_guard),
        line_max_loading_factor=args.line_max_loading_factor,
        voll_eur_mwh=args.voll_eur_mwh,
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
        heuristic_schedule_suffix=str(args.heuristic_schedule_suffix),
        heuristic_evaluation_suffix=str(args.heuristic_evaluation_suffix),
        tms_strengthening=tms_options_from_args(args),
        flow_formulation=args.flow_formulation,
        gms_workflow=args.gms_workflow,
        tms_workflow=args.tms_workflow,
    )


if __name__ == "__main__":
    main()
