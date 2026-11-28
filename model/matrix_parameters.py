"""Numerical settings shared by observed and planning-year maintenance experiments.

Each dataset adapter fills in its calendar, input files and stage-specific choices.
The effective dictionary is recorded in run_config.json before it reaches the solver.
"""
from __future__ import annotations

from typing import Any

from .matrix_common import (
    DEFAULT_DSR_ACTIVATION_COST_EUR_MWH, DEFAULT_VOLL_EUR_MWH,
    LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE, OBJECTIVE_ORDERS, TMS_GUROBI_PARAMETERS,
)


def shared_parameters(scenario) -> dict[str, Any]:
    """Build independent per-run defaults, including solver options and maintenance crew limits."""
    # Each value counts simultaneous transmission maintenance units in one country-week.
    # At k256 in 2040, Norway's 53 required maintenance-weeks need a second crew slot.
    crew_limits = {
        "__default__": 0, "A2": 9, "A4": 1, "FR": 7, "ES": 4, "CH": 3, "IT": 3, "AT": 2,
        "CZ": 2, "GB": 4, "HU": 2, "NL": 2, "PL": 2, "PT": 2, "RO": 2, "SE": 2,
        "AL": 1, "BA": 1, "BE": 2, "BG": 1, "DK": 1, "EE": 1, "FI": 1, "GR": 1,
        "HR": 1, "IE": 1, "LT": 1, "LV": 1, "ME": 1, "MK": 1, "NI": 1, "NO": 1,
        "SI": 1, "SK": 1,
    }
    if int(scenario.year) == 2040 and scenario.input_model_name == "res_ward_without_A3_256k":
        crew_limits["NO"] = 2
    return {
        "LINE_MAINT_MAX_UNITS_PER_COUNTRY_WEEK": crew_limits,
        # Scenario and power-unit conventions. The optimization works in GW and exports MW.
        "SEED": 131295,
        "INPUT_MODEL_NAME": scenario.input_model_name,
        "NETWORK_REDUCTION_VARIANT": scenario.network_reduction_variant,
        "WEATHER_YEARS": list(scenario.weather_years),
        "WEATHER_SCENARIO_LABEL": scenario.weather_label,
        "NUM_WEEKS": 52,
        "WINTER_PROTECTED_FUEL_CODES": set(),
        "WINTER_PROTECT_CHP": True,
        "COUNTRIES_USE": [],
        "COUNTRIES_EXCLUDE": [],
        "BESS_AVAIL": 1.0,
        "INCLUDE_OTHER_RES": True,
        "INCLUDE_OTHER_NONRES": True,
        "SCALE_POWER_TO_GW": True,
        "POWER_ZERO_TOL_GW": 1.0e-4,
        # Solver-stage flags. Each matrix stage sets which decisions are free or fixed.
        "HEURISTIC": False,
        "TMS_LOCAL_SEARCH": False,
        "SIMULATED_ANNEALING": False,
        "SA_OBJECTIVE": "margin",
        "SA_SEED": 1,
        "SA_MAX_MOVES": None,
        "SCHEDULE_HEURISTIC": "constructive",
        "OBJECTIVE_ORDER": ("ens",),
        "PRIMARY_OBJECTIVE": "ens",
        "INCLUDE_ENS_OBJECTIVE": True,
        "ALLOW_ENS": True,
        "WARM_START_HEURISTIC": False,
        "WARM_START_HEURISTIC_SUFFIX": "_heuristic",
        "FIX_THERMAL_MAINTENANCE_FROM_HEURISTIC": False,
        "FIX_LINE_MAINTENANCE_FROM_HEURISTIC": False,
        "LONG_REVISION_TARGET_SHARE": None,
        # Grid security and annual revision requirements.
        "EXEMPT_SINGLE_AC_CONNECTIONS_FROM_MAINTENANCE": True,
        "LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE": LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE,
        "THETA_BOUND_RAD": None,
        "BIG_M_FLOW_FACTOR": 2.0,
        "CAPACITY_RESERVE_SLACK_PENALTY_M": 10.0,
        "COUNTRY_SELF_SUPPLY_MIN_MARGIN": None,
        "COUNTRY_SELF_SUPPLY_HARD": False,
        "COUNTRY_SELF_SUPPLY_SLACK_PENALTY_M": 0.0,
        "VOLL_EUR_MWH": DEFAULT_VOLL_EUR_MWH,
        "DSR_ACTIVATION_COST_EUR_MWH": DEFAULT_DSR_ACTIVATION_COST_EUR_MWH,
        "AC_LINE_MAINTENANCE_FREQUENCY_PER_YEAR": 1,
        "AC_LINE_MAINTENANCE_DURATION_WEEKS": 1,
        "DC_LINK_MAINTENANCE_FREQUENCY_PER_YEAR": 2,
        "DC_LINK_MAINTENANCE_DURATION_WEEKS": 1,
        # Decomposition, cut management and subproblem reuse.
        "BENDERS_MAX_ITERATIONS": 50,
        "BENDERS_CUT_TOLERANCE": 0.0001,
        "BENDERS_RELATIVE_GAP_TOLERANCE": 0.01,
        "BENDERS_ABSOLUTE_GAP_TOLERANCE": 0.0001,
        "BENDERS_FEASIBILITY_TOLERANCE": 0.000001,
        "BENDERS_N_WORKERS": 48,
        "BENDERS_TOP_K_CUTS": 25,
        "BENDERS_HARD_VIOLATION_TOL": 0.001,
        "BENDERS_BETA_TOLERANCE": 1.0e-10,
        "BENDERS_WEEKLY_AGGREGATE_CUTS": True,
        "BENDERS_CUT_MAX_INACTIVE_AGE": 25,
        "BENDERS_REUSE_SUBPROBLEMS": True,
        "BENDERS_SUBPROBLEM_CACHE_SIZE": 8,
        "BENDERS_SEED_HEURISTIC_INCUMBENT": True,
        "BENDERS_ROOT_LP_ITERATIONS": 5,
        "BENDERS_BRANCH_AND_BENDERS": True,
        "BENDERS_BRANCH_AND_BENDERS_MAX_INCUMBENTS": 3,
        "BENDERS_DUAL_STABILIZATION": True,
        "BENDERS_DUAL_STABILIZATION_WEIGHT": 0.7,
        "BENDERS_STABILIZATION": False,
        "BENDERS_TRUST_RADIUS_INIT_FRAC": 0.05,
        "BENDERS_TRUST_RADIUS_MIN_FRAC": 0.01,
        "BENDERS_TRUST_RADIUS_MAX_FRAC": 1.0,
        "BENDERS_TRUST_EXPAND_FACTOR": 1.25,
        "BENDERS_TRUST_SHRINK_FACTOR": 0.5,
        "BENDERS_TRUST_IMPROVEMENT_TOL": 0.0001,
        "BENDERS_GLOBAL_BOUND_INTERVAL": 5,
        "BENDERS_SUBPROBLEM_PARAMETERS": {
            "THREADS": 1,
            "METHOD": 1,
            "PRESOLVE": 2,
            "LP_WARM_START": 2,
            "OUTPUT_FLAG": 0,
        },
        # Contingency screening and exact post-solve tolerances.
        "N1_EVALUATION": False,
        "N1_EVALUATION_WEATHER_YEARS": None,
        "N1_EVALUATION_N_WORKERS": 12,
        "N1_SCREENING": True,
        "N1_SCREENING_TOP_K_AC_CORRIDORS": 5,
        "N1_SCREENING_LOADING_THRESHOLD": 0.90,
        "N1_INCLUDE_AC_LINES": True,
        "N1_INCLUDE_DC_LINKS": True,
        "N1_EXACT_ENS_TOL": 1.0e-7,
        "N1_EXACT_FEASIBILITY_TOL": 1.0e-8,
        "N1_EXACT_OVERLOAD_TOL": 1.0e-6,
        # Constructive scheduling and its optional repair passes.
        "HEURISTIC_OUTPUT_SUFFIX": "_heuristic",
        "HEURISTIC_SCHEDULE_ONLY": False,
        "HEURISTIC_LINE_ENDPOINT_STRESS_WEIGHT": 1.0,
        "HEURISTIC_LINE_FLOW_WEIGHT": 2.0,
        "HEURISTIC_LINE_SINGLE_OUTAGE_WEIGHT": 0.5,
        "HEURISTIC_FEASIBILITY_RECOURSE_PRIORITY_WEEKS": 8,
        "HEURISTIC_FEASIBILITY_RECOURSE_ENS_TOL": 1.0e-7,
        "HEURISTIC_FEASIBILITY_RECOURSE_SLACK_TOL": 1.0e-8,
        "HEURISTIC_COMPUTE_IIS": False,
    }


def configure_objective(params: dict[str, Any], preset: str) -> None:
    """Set the priority order and the shortage variables required by the selected objective."""
    order = OBJECTIVE_ORDERS[preset]
    allow_ens = preset not in {"europe_reliability_index", "inertia_availability"}
    params.update(OBJECTIVE_ORDER=order, PRIMARY_OBJECTIVE=order[0],
                  INCLUDE_ENS_OBJECTIVE=allow_ens, ALLOW_ENS=allow_ens)
    if preset == "ens_self_supply":
        params.update(COUNTRY_SELF_SUPPLY_MIN_MARGIN=0.0, COUNTRY_SELF_SUPPLY_HARD=False,
                      COUNTRY_SELF_SUPPLY_SLACK_PENALTY_M=10.0)


def configure_schedule_stage(params: dict[str, Any], run_kind: str) -> None:
    """Fix lines during GMS and thermal outages during TMS. A warm start alone fixes neither."""
    pure = run_kind == "heuristic_pure"
    repair = run_kind == "heuristic_repair"
    tms = run_kind == "opt_tms_warm"
    params.update(
        HEURISTIC=pure or repair,
        HEURISTIC_SCHEDULE_ONLY=pure,
        WARM_START_HEURISTIC=run_kind in {"opt_warm", "opt_tms_warm", "opt_gms_warm"},
        FIX_THERMAL_MAINTENANCE_FROM_HEURISTIC=tms,
        FIX_LINE_MAINTENANCE_FROM_HEURISTIC=run_kind == "opt_gms_warm",
    )
    if pure or tms:
        params["EXACT_FIXED_SCHEDULE_EVALUATION"] = False
    if tms:
        params["GUROBI_PARAMETERS"].update(TMS_GUROBI_PARAMETERS)
        params["N1_EVALUATION"] = False
    if repair:
        params.update(EXACT_FIXED_SCHEDULE_EVALUATION=True, PRIMARY_OBJECTIVE="ens", OBJECTIVE_ORDER=None)


def gurobi_defaults(time_limit_s: float) -> dict[str, Any]:
    """Create the per-run Gurobi profile before stage and command-line overrides."""
    return {
        "MIP_GAP": 0.005, "TIME_LIMIT_S": time_limit_s, "METHOD": 2, "PRESOLVE": 2,
        "HEURISTICS": 0.1, "MIP_FOCUS": 1, "INTEGRALITY_FOCUS": 0, "NUMERIC_FOCUS": 1, "CUTS": 3,
    }


def apply_gurobi_overrides(params, extra, *, method, crossover, node_method, mip_focus, cuts,
                           heuristics, no_rel_heur_work):
    """Apply named overrides to the stage defaults, then honor explicit KEY=VALUE pairs."""
    solver = params["GUROBI_PARAMETERS"]
    integer_options = {"METHOD": method, "CROSSOVER": crossover, "NODE_METHOD": node_method,
                       "MIP_FOCUS": mip_focus, "CUTS": cuts}
    float_options = {"HEURISTICS": heuristics, "NO_REL_HEUR_WORK": no_rel_heur_work}
    solver.update({key: int(value) for key, value in integer_options.items() if value is not None})
    solver.update({key: float(value) for key, value in float_options.items() if value is not None})
    if extra:
        solver.update(extra)


# The run manifest also contains provenance and dataset-only options. Only these
# fields enter the numerical model. Missing entries are errors in the dataset adapter.
_COMMON_SOLVER_PARAMETERS = (
    "YEAR", "SEED", "NUM_WEEKS", "WINTER_WEEKS", "WINTER_PROTECTED_FUEL_CODES",
    "WINTER_PROTECT_CHP", "COUNTRIES_USE", "COUNTRIES_EXCLUDE", "WEATHER_YEARS",
    "MAINTENANCE_YEAR_PROFILE", "WEATHER_SCENARIO_LABEL", "INPUT_MODEL_NAME", "BESS_AVAIL",
    "GUROBI_PARAMETERS", "INCLUDE_OTHER_RES", "INCLUDE_OTHER_NONRES", "SCALE_POWER_TO_GW",
    "POWER_ZERO_TOL_GW", "LINE_MAINT", "NTC", "NETWORK_MODE", "FLOW_FORMULATION",
    "LINE_MAINT_MAX_UNITS_PER_COUNTRY_WEEK", "AC_LINE_MAINTENANCE_FREQUENCY_PER_YEAR",
    "AC_LINE_MAINTENANCE_DURATION_WEEKS", "DC_LINK_MAINTENANCE_FREQUENCY_PER_YEAR",
    "DC_LINK_MAINTENANCE_DURATION_WEEKS", "DISAGGREGATE_PARALLEL_AC_LINES",
    "EXEMPT_SINGLE_AC_CONNECTIONS_FROM_MAINTENANCE", "LONG_REVISION_MIN_SHARE",
    "LONG_REVISION_MAX_SHARE", "LONG_REVISION_ENABLED", "LONG_REVISION_TARGET_SHARE",
    "REVISION_DURATION_SOURCE", "BENDERS_MAX_ITERATIONS", "BENDERS_CUT_TOLERANCE",
    "BENDERS_RELATIVE_GAP_TOLERANCE", "BENDERS_ABSOLUTE_GAP_TOLERANCE",
    "BENDERS_FEASIBILITY_TOLERANCE", "BENDERS_N_WORKERS", "BENDERS_TOP_K_CUTS",
    "BENDERS_HARD_VIOLATION_TOL", "BENDERS_BETA_TOLERANCE", "BENDERS_WEEKLY_AGGREGATE_CUTS",
    "BENDERS_CUT_MAX_INACTIVE_AGE", "BENDERS_REUSE_SUBPROBLEMS", "BENDERS_SUBPROBLEM_CACHE_SIZE",
    "BENDERS_SEED_HEURISTIC_INCUMBENT", "BENDERS_ROOT_LP_ITERATIONS",
    "BENDERS_BRANCH_AND_BENDERS", "BENDERS_BRANCH_AND_BENDERS_MAX_INCUMBENTS",
    "BENDERS_DUAL_STABILIZATION", "BENDERS_DUAL_STABILIZATION_WEIGHT", "BENDERS_STABILIZATION",
    "BENDERS_TRUST_RADIUS_INIT_FRAC", "BENDERS_TRUST_RADIUS_MIN_FRAC",
    "BENDERS_TRUST_RADIUS_MAX_FRAC", "BENDERS_TRUST_EXPAND_FACTOR", "BENDERS_TRUST_SHRINK_FACTOR",
    "BENDERS_TRUST_IMPROVEMENT_TOL", "BENDERS_GLOBAL_BOUND_INTERVAL",
    "EXACT_FIXED_SCHEDULE_EVALUATION", "EXACT_EVALUATION_N_WORKERS", "N1_EVALUATION",
    "N1_EVALUATION_WEATHER_YEARS", "N1_EVALUATION_N_WORKERS", "N1_SCREENING",
    "N1_SCREENING_TOP_K_AC_CORRIDORS", "N1_SCREENING_LOADING_THRESHOLD", "N1_INCLUDE_AC_LINES",
    "N1_INCLUDE_DC_LINKS", "N1_EXACT_ENS_TOL", "N1_EXACT_FEASIBILITY_TOL",
    "N1_EXACT_OVERLOAD_TOL", "EXACT_SINGLE_LINE_OUTAGE", "THETA_BOUND_RAD", "BIG_M_FLOW_FACTOR",
    "LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE", "LINE_MAX_LOADING_FACTOR",
    "CAPACITY_RESERVE_SLACK_PENALTY_M", "COUNTRY_SELF_SUPPLY_MIN_MARGIN",
    "COUNTRY_SELF_SUPPLY_HARD", "COUNTRY_SELF_SUPPLY_SLACK_PENALTY_M",
    "COUNTRY_EXPORT_SHORTAGE_GUARD", "VOLL_EUR_MWH", "DSR_ACTIVATION_COST_EUR_MWH",
    "OBJECTIVE_ORDER", "ALLOW_ENS", "HEURISTIC_OUTPUT_SUFFIX", "HEURISTIC_LINE_FLOW_SAMPLE_YEARS",
    "HEURISTIC_LINE_ENDPOINT_STRESS_WEIGHT", "HEURISTIC_LINE_FLOW_WEIGHT",
    "HEURISTIC_LINE_SINGLE_OUTAGE_WEIGHT", "HEURISTIC_COMPUTE_IIS",
    "HEURISTIC_FEASIBILITY_RECOURSE_MAX_ROUNDS",
    "HEURISTIC_FEASIBILITY_RECOURSE_LINE_REPAIR_MAX_ITER",
    "HEURISTIC_FEASIBILITY_RECOURSE_CANDIDATE_WEEKS",
    "HEURISTIC_FEASIBILITY_RECOURSE_SAMPLE_YEARS",
    "HEURISTIC_FEASIBILITY_RECOURSE_PRIORITY_WEEKS", "HEURISTIC_FEASIBILITY_RECOURSE_ENS_TOL",
    "HEURISTIC_FEASIBILITY_RECOURSE_SLACK_TOL", "HEURISTIC_LONG_REVISION_SELECTION_MODE",
    "HEURISTIC_VALIDATE_LONG_REVISION_FEASIBILITY", "WARM_START_HEURISTIC_DIR",
    "WARM_START_HEURISTIC_SUFFIX",
)
_SEARCH_PARAMETERS = (
    "HEURISTIC", "BENDERS", "HEURISTIC_SCHEDULE_ONLY", "WARM_START_HEURISTIC",
    "FIX_THERMAL_MAINTENANCE_FROM_HEURISTIC", "FIX_LINE_MAINTENANCE_FROM_HEURISTIC",
    "TMS_STRENGTHENING", "TMS_LOCAL_SEARCH", "SIMULATED_ANNEALING", "SA_OBJECTIVE", "SA_SEED",
    "SA_MAX_MOVES", "SCHEDULE_HEURISTIC",
)


def solver_arguments(params: dict[str, Any], *, evaluate_schedule: bool = False) -> dict[str, Any]:
    """Translate the recorded configuration into the single-year solver's keyword arguments.

    An evaluation reads both maintenance calendars from disk and dispatches them.
    Search settings apply only when constructing or improving a schedule.
    """
    options = {key.lower(): params[key] for key in _COMMON_SOLVER_PARAMETERS}
    options.update(primary_obj=params["PRIMARY_OBJECTIVE"], include_f2=params["INCLUDE_ENS_OBJECTIVE"])
    if evaluate_schedule:
        options.update(heuristic=False, benders=False, heuristic_schedule_only=False,
                       warm_start_heuristic=False, fix_line_maintenance_from_heuristic=False)
    else:
        options.update({key.lower(): params[key] for key in _SEARCH_PARAMETERS})
    return options
