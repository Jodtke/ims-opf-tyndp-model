"""Solve the extensive-form maintenance MIP with scenario dispatch blocks.

Warm starts initialize variables; fixed schedules additionally constrain them.
Optional evaluation and output extraction use the same physical conventions.
Public callers continue to use solve_tyndp_opf.solve_single_year."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .solver_benders import (
    _extract_fixed_master_solution,
)
from .solver_common import (
    DEFAULT_BIG_M_FLOW_FACTOR,
    DEFAULT_CAPACITY_RESERVE_SLACK_PENALTY_M,
    DEFAULT_COUNTRY_EXPORT_SHORTAGE_GUARD,
    DEFAULT_COUNTRY_SELF_SUPPLY_HARD,
    DEFAULT_COUNTRY_SELF_SUPPLY_MIN_MARGIN,
    DEFAULT_COUNTRY_SELF_SUPPLY_SLACK_PENALTY_M,
    DEFAULT_DSR_ACTIVATION_COST_EUR_MWH,
    DEFAULT_LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE,
    DEFAULT_LINE_MAX_LOADING_FACTOR,
    DEFAULT_LONG_REVISION_ENABLED,
    DEFAULT_LONG_REVISION_TARGET_SHARE,
    DEFAULT_THETA_BOUND_RAD,
    DEFAULT_VOLL_EUR_MWH,
    DEFAULT_WINTER_PROTECT_CHP,
    DEFAULT_WINTER_PROTECTED_FUEL_CODES,
    MAX_MAINT_LINE_UNITS_PER_COUNTRY_WEEK,
    SOLUTION_OUTPUT_CONTEXT_KEYS,
    _activate_recourse_objective,
    _append_phase_time,
    _apply_gurobi_parameters,
    _build_output_suffix,
    _finish_phase,
    _objective_output_columns,
    _opf_log,
    _optimize_configured_model,
    _optional_float_output,
    _require_context_keys,
    _result_sol_count,
    _status_str,
    _validate_long_revision_share_feasibility,
)
from .solver_evaluation import (
    _evaluate_fixed_schedule_exact_topology,
)
from .solver_model import (
    _apply_heuristic_warm_start,
    _build_base_model_from_ctx,
    _prepare_solver_context,
    _validate_line_maintenance_country_capacity,
    _write_national_ed_capacity_diagnostics,
)
from .solver_objectives import (
    _add_objective_bound,
    _build_objective_expressions,
    _configure_objective,
    _default_objective_order,
    _objective_uses_europe_reliability,
    _recourse_objective_for_keys,
    _system_cost_inputs_from_base_model,
    _validate_objective_keys,
)
from .solver_outputs import (
    _extract_solution_outputs,
)
from .tms_strengthening import install_tms_strengthening


def solve_single_year(
    *,
    DATA: dict,
    output_dir: Path,
    ref_year: int,
    line_maint: bool = False,
    ntc: bool = False,
    seed: int,
    gurobi_parameters: dict | None = None,
    bess_avail: float,
    winter_weeks: dict | list[int] | None = None,
    network_mode: str = "opf",
    flow_formulation: str | None = None,
    long_revision_min_share: float = 0.1,
    long_revision_max_share: float = 1.0,
    long_revision_enabled: bool = DEFAULT_LONG_REVISION_ENABLED,
    long_revision_target_share: float | None = DEFAULT_LONG_REVISION_TARGET_SHARE,
    objective_mode: Literal["multiobj", "singleobj"] = "multiobj",
    primary_obj: str = "ens",
    objective_order: tuple[str, ...] | list[str] | None = None,
    objective_caps: dict[str, float] | None = None,
    output_suffix: str | None = None,
    write_outputs: bool = True,
    compute_iis: bool = True,
    exact_fixed_schedule_evaluation: bool = False,
    exact_evaluation_n_workers: int = 1,
    exact_single_line_outage: bool = False,
    theta_bound_rad: float | None = DEFAULT_THETA_BOUND_RAD,
    big_m_flow_factor: float = DEFAULT_BIG_M_FLOW_FACTOR,
    max_line_maint_units_per_country_week: int | dict[str, int] = MAX_MAINT_LINE_UNITS_PER_COUNTRY_WEEK,
    line_maint_max_border_maint_capacity_share: float = DEFAULT_LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE,
    line_max_loading_factor: float = DEFAULT_LINE_MAX_LOADING_FACTOR,
    capacity_reserve_slack_penalty_m: float = DEFAULT_CAPACITY_RESERVE_SLACK_PENALTY_M,
    country_self_supply_min_margin: float | None = DEFAULT_COUNTRY_SELF_SUPPLY_MIN_MARGIN,
    country_self_supply_hard: bool = DEFAULT_COUNTRY_SELF_SUPPLY_HARD,
    country_self_supply_slack_penalty_m: float = DEFAULT_COUNTRY_SELF_SUPPLY_SLACK_PENALTY_M,
    winter_protected_fuel_codes: set[str] | list[str] | tuple[str, ...] | str | None = DEFAULT_WINTER_PROTECTED_FUEL_CODES,
    winter_protect_chp: bool = DEFAULT_WINTER_PROTECT_CHP,
    country_export_shortage_guard: bool = DEFAULT_COUNTRY_EXPORT_SHORTAGE_GUARD,
    include_f2: bool = True,
    allow_ens: bool = True,
    warm_start_heuristic_dir: Path | str | None = None,
    warm_start_heuristic_suffix: str | None = "_heuristic",
    fix_thermal_maintenance_from_heuristic: bool = False,
    fix_line_maintenance_from_heuristic: bool = False,
    warm_start_thermal_maintenance_from_heuristic: bool = True,
    tms_strengthening: dict | None = None,
    voll_eur_mwh: float = DEFAULT_VOLL_EUR_MWH,
    dsr_activation_cost_eur_mwh: float = DEFAULT_DSR_ACTIVATION_COST_EUR_MWH,
) -> dict:
    """Solve one target year as a compact MIP.

    This is the direct model counterpart to the mathematical formulation. It is
    useful for smaller instances, fixed-schedule evaluation, and validation of
    the Benders implementation, but it can become large when many weather years
    and weeks are included.
    """
    solve_total_start = time.perf_counter()
    output_dir = Path(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    _opf_log(
        f"solve_single_year started: ref_year={ref_year}, output_dir={output_dir}, "
        f"network_mode={network_mode}, line_maint={line_maint}, ntc={ntc}, flow_formulation={flow_formulation}, "
        f"include_f2={bool(include_f2)}, "
        f"allow_ens={bool(allow_ens)}, "
        f"heuristic_schedule_input={warm_start_heuristic_dir is not None}, "
        f"warm_start_thermal_maintenance_from_heuristic={bool(warm_start_thermal_maintenance_from_heuristic)}, "
        f"fix_thermal_maintenance_from_heuristic={bool(fix_thermal_maintenance_from_heuristic)}, "
        f"fix_line_maintenance_from_heuristic={bool(fix_line_maintenance_from_heuristic)}, "
        f"exact_single_line_outage={bool(exact_single_line_outage)}, "
        f"line_maint_max_border_maint_capacity_share={float(line_maint_max_border_maint_capacity_share):g}, "
        f"line_max_loading_factor={float(line_max_loading_factor):g}, "
        f"exact_fixed_schedule_evaluation={bool(exact_fixed_schedule_evaluation)}, "
        f"big_m_flow_factor={float(big_m_flow_factor):g}, "
        f"capacity_reserve_slack_penalty_m={float(capacity_reserve_slack_penalty_m):g}, "
        f"country_self_supply_min_margin={country_self_supply_min_margin}, "
        f"country_self_supply_hard={bool(country_self_supply_hard)}, "
        f"country_self_supply_slack_penalty_m={float(country_self_supply_slack_penalty_m):g}, "
        f"long_revision_enabled={bool(long_revision_enabled)}, "
        f"country_export_shortage_guard={bool(country_export_shortage_guard)}"
    )
    np.random.seed(seed)
    if bool(include_f2) and not bool(allow_ens):
        raise ValueError("include_f2=True requires allow_ens=True.")
    objective_order = _validate_objective_keys(
        include_f2=include_f2,
        primary_obj=primary_obj,
        objective_order=objective_order,
    )
    if objective_mode == "multiobj" and objective_order is None:
        objective_order = _default_objective_order(include_f2=include_f2)
        if len(objective_order) == 1:
            objective_mode = "singleobj"
            primary_obj = objective_order[0]
    elif objective_mode == "multiobj" and objective_order is not None and len(objective_order) == 1:
        objective_mode = "singleobj"
        primary_obj = objective_order[0]
    uses_europe_reliability = _objective_uses_europe_reliability(
        primary_obj=primary_obj,
        objective_order=objective_order,
        objective_caps=objective_caps,
    )
    require_positive_europe_gross_reserve = bool(uses_europe_reliability)

    phase_start = time.perf_counter()
    _opf_log("Preparing solver context")
    ctx = _prepare_solver_context(
        DATA=DATA,
        line_maint=line_maint,
        ntc=ntc,
        gurobi_parameters=gurobi_parameters,
        bess_avail=bess_avail,
        winter_weeks=winter_weeks,
        network_mode=network_mode,
        flow_formulation=flow_formulation,
        long_revision_min_share=long_revision_min_share,
        long_revision_max_share=long_revision_max_share,
        long_revision_enabled=long_revision_enabled,
        long_revision_target_share=long_revision_target_share,
        exact_single_line_outage=exact_single_line_outage,
        theta_bound_rad=theta_bound_rad,
        big_m_flow_factor=big_m_flow_factor,
        max_line_maint_units_per_country_week=max_line_maint_units_per_country_week,
        line_maint_max_border_maint_capacity_share=line_maint_max_border_maint_capacity_share,
        line_max_loading_factor=line_max_loading_factor,
        capacity_reserve_slack_penalty_m=capacity_reserve_slack_penalty_m,
        country_self_supply_min_margin=country_self_supply_min_margin,
        country_self_supply_hard=country_self_supply_hard,
        country_self_supply_slack_penalty_m=country_self_supply_slack_penalty_m,
        winter_protected_fuel_codes=winter_protected_fuel_codes,
        winter_protect_chp=winter_protect_chp,
        country_export_shortage_guard=country_export_shortage_guard,
        allow_ens=allow_ens,
        build_europe_gross_reserve=uses_europe_reliability,
        require_positive_europe_gross_reserve=require_positive_europe_gross_reserve,
        voll_eur_mwh=voll_eur_mwh,
        dsr_activation_cost_eur_mwh=dsr_activation_cost_eur_mwh,
    )
    ctx["include_f2"] = bool(include_f2)
    # The compact MIP states its objectives explicitly; this only tells the
    # weekly dispatch problems of the exact evaluation what to minimize.
    _activate_recourse_objective(
        ctx,
        _recourse_objective_for_keys(
            primary_obj=primary_obj,
            objective_order=objective_order,
            objective_caps=objective_caps,
        ),
    )
    ctx["objective_mode_for_suffix"] = objective_mode
    if write_outputs:
        _write_national_ed_capacity_diagnostics(ctx=ctx, output_dir=output_dir)
    if bool(line_maint):
        _validate_line_maintenance_country_capacity(
            ctx,
            output_dir=output_dir,
            output_suffix=_build_output_suffix(
                ntc=ntc,
                line_maint=line_maint,
                output_suffix=output_suffix,
            ),
            write_outputs=write_outputs,
        )
    _require_context_keys(
        ctx,
        label="Solver context",
        keys=SOLUTION_OUTPUT_CONTEXT_KEYS,
    )
    _validate_long_revision_share_feasibility(
        ctx=ctx,
        output_dir=output_dir,
        write_outputs=write_outputs,
        label="Full OPF model",
    )
    phase_runtime = _finish_phase("Solver context preparation", phase_start)
    _append_phase_time(
        output_dir,
        ref_year=ref_year,
        phase="prepare_solver_context",
        runtime_s=phase_runtime,
        details={
            "countries": len(ctx.get("countries", [])),
            "buses": len(ctx.get("buses", [])),
            "groups": len(ctx.get("groups", [])),
            "flow_formulation": ctx.get("flow_formulation"),
            "power_unit": ctx.get("power_unit", "MW"),
            "power_scaling_applied": bool(ctx.get("power_scaling_applied", False)),
            "include_f2": bool(ctx.get("include_f2", True)),
            "allow_ens": bool(ctx.get("allow_ens", True)),
            "long_revision_enabled": bool(ctx.get("long_revision_enabled", DEFAULT_LONG_REVISION_ENABLED)),
            "exact_single_line_outage": bool(ctx.get("exact_single_line_outage", False)),
            "line_maint_max_border_maint_capacity_share": float(
                ctx.get(
                    "line_maint_max_border_maint_capacity_share",
                    DEFAULT_LINE_MAINT_MAX_BORDER_MAINT_CAPACITY_SHARE,
                )
            ),
            "line_max_loading_factor": float(ctx.get("line_max_loading_factor", DEFAULT_LINE_MAX_LOADING_FACTOR)),
            "theta_bound_rad": _optional_float_output(ctx.get("theta_bound_rad", DEFAULT_THETA_BOUND_RAD)),
            "big_m_flow_factor": float(ctx.get("big_m_flow_factor", DEFAULT_BIG_M_FLOW_FACTOR)),
            "capacity_reserve_slack_penalty_m": float(
                ctx.get("capacity_reserve_slack_penalty_m", DEFAULT_CAPACITY_RESERVE_SLACK_PENALTY_M)
            ),
            "country_self_supply_min_margin": _optional_float_output(ctx.get("country_self_supply_min_margin")),
            "country_self_supply_hard": bool(ctx.get("country_self_supply_hard", DEFAULT_COUNTRY_SELF_SUPPLY_HARD)),
            "country_self_supply_slack_penalty_m": float(
                ctx.get("country_self_supply_slack_penalty_m", DEFAULT_COUNTRY_SELF_SUPPLY_SLACK_PENALTY_M)
            ),
        },
    )
    phase_start = time.perf_counter()
    _opf_log("Building base model")
    mdl = _build_base_model_from_ctx(ctx=ctx, ref_year=ref_year, soft_max_revision_slack=False)
    m = mdl["m"]
    m.update()
    if warm_start_heuristic_dir is not None:
        _opf_log(f"Applying heuristic schedule input to base model: dir={warm_start_heuristic_dir}")
        _apply_heuristic_warm_start(
            mdl=mdl,
            ctx=ctx,
            warm_start_dir=warm_start_heuristic_dir,
            warm_start_suffix=warm_start_heuristic_suffix,
            line_maint=line_maint,
            output_dir=output_dir,
            output_suffix=output_suffix,
            fix_thermal_maintenance=fix_thermal_maintenance_from_heuristic,
            fix_line_maintenance=fix_line_maintenance_from_heuristic,
            warm_start_thermal_maintenance=warm_start_thermal_maintenance_from_heuristic,
        )
        m.update()
    cycle_separator, strengthening_stats = install_tms_strengthening(
        ctx=ctx, mdl=mdl, options=tms_strengthening,
        fixed_tms=bool(fix_line_maintenance_from_heuristic),
    )
    _opf_log(f"AC-TMS strengthening: {strengthening_stats}")
    phase_runtime = _finish_phase(
        f"Base model build: vars={m.NumVars}, constrs={m.NumConstrs}",
        phase_start,
    )
    _append_phase_time(
        output_dir,
        ref_year=ref_year,
        phase="build_base_model",
        runtime_s=phase_runtime,
        details={"num_vars": int(m.NumVars), "num_constrs": int(m.NumConstrs)},
    )
    ens = mdl["ens"]
    sys_res = mdl["sys_res"]

    phase_start = time.perf_counter()
    _opf_log("Building objective expressions")
    obj_expr = _build_objective_expressions(
        years=ctx["years"],
        weeks=ctx["weeks"],
        countries=ctx["countries"],
        weather_weight=ctx["weather_weight"],
        ens=ens,
        sys_res=sys_res,
        europe_gross_reserve=ctx["europe_gross_reserve"],
        load_exp=ctx["load_exp"],
        omega=ctx["omega"],
        capacity_reserve_slack_penalty_m=ctx["capacity_reserve_slack_penalty_m"],
        z_line_capacity_margin=mdl.get("z_line_capacity_margin"),
        z_inertia_availability=mdl.get("z_inertia_availability"),
        slack_country_self_supply=mdl.get("slack_country_self_supply"),
        country_self_supply_slack_penalty_m=ctx["country_self_supply_slack_penalty_m"],
        include_f2=include_f2,
        system_cost_inputs=_system_cost_inputs_from_base_model(ctx=ctx, mdl=mdl),
    )
    if objective_caps:
        _opf_log(f"Adding objective caps: keys={sorted(objective_caps.keys())}")
        for key, cap_value in objective_caps.items():
            _add_objective_bound(m, obj_expr, str(key), float(cap_value))

    _opf_log(f"Configuring objective: mode={objective_mode}, order={objective_order}")
    stage_values = _configure_objective(
        m=m,
        obj_expr=obj_expr,
        objective_mode=objective_mode,
        primary_obj=primary_obj,
        objective_order=objective_order,
    )
    phase_runtime = _finish_phase("Objective configuration", phase_start)
    _append_phase_time(
        output_dir,
        ref_year=ref_year,
        phase="configure_objective",
        runtime_s=phase_runtime,
        details={"objective_mode": objective_mode, "objective_order": list(objective_order or [])},
    )

    _opf_log("Applying Gurobi parameters")
    _apply_gurobi_parameters(
        m=m,
        **ctx["gurobi_settings"],
    )

    phase_start = time.perf_counter()
    try:
        solve_info = _optimize_configured_model(
            m=m,
            obj_expr=obj_expr,
            objective_mode=objective_mode,
            stage_values=stage_values,
            compute_iis=compute_iis,
            write_outputs=write_outputs,
            output_dir=output_dir,
            callback=cycle_separator,
        )
    finally:
        if write_outputs:
            (output_dir / "tms_strengthening_diagnostics.json").write_text(
                json.dumps(strengthening_stats, indent=2), encoding="utf-8"
            )
    phase_runtime = time.perf_counter() - phase_start
    _append_phase_time(
        output_dir,
        ref_year=ref_year,
        phase="optimize_configured_model",
        runtime_s=phase_runtime,
        details={"status": _status_str(int(m.Status)), "sol_count": int(getattr(m, "SolCount", 0))},
    )
    sol_count = _result_sol_count(solve_info)
    objective_values = dict(solve_info.get("objective_values", {}))
    stage_values = dict(solve_info.get("stage_values", {}))
    phase_start = time.perf_counter()
    _opf_log("Extracting and writing solution outputs")
    extracted_outputs = _extract_solution_outputs(
        ctx=ctx,
        mdl=mdl,
        m=m,
        ref_year=ref_year,
        output_dir=output_dir,
        ntc=ntc,
        line_maint=line_maint,
        objective_mode=objective_mode,
        primary_obj=primary_obj,
        objective_caps=objective_caps,
        output_suffix=output_suffix,
        write_outputs=write_outputs,
        sol_count=sol_count,
        objective_values=objective_values,
        stage_values=stage_values,
    )
    exact_evaluation_result: dict[str, pd.DataFrame] = {}
    if bool(exact_fixed_schedule_evaluation) and bool(write_outputs) and sol_count > 0:
        fixed_state = _extract_fixed_master_solution(ctx=ctx, master_bundle=mdl)
        exact_evaluation_result = _evaluate_fixed_schedule_exact_topology(
            ctx=ctx,
            ref_year=ref_year,
            fixed_state=fixed_state,
            output_dir=output_dir,
            ntc=ntc,
            line_maint=line_maint,
            output_suffix=output_suffix,
            write_outputs=write_outputs,
            n_workers=int(exact_evaluation_n_workers),
            approx_objective_values=objective_values,
            approx_df_adequacy=extracted_outputs.get("df_adequacy"),
        )
    phase_runtime = _finish_phase("Solution output extraction", phase_start)
    _append_phase_time(
        output_dir,
        ref_year=ref_year,
        phase="extract_solution_outputs",
        runtime_s=phase_runtime,
        details={"write_outputs": bool(write_outputs), "sol_count": int(sol_count)},
    )
    total_runtime = time.perf_counter() - solve_total_start
    _append_phase_time(
        output_dir,
        ref_year=ref_year,
        phase="solve_single_year_total",
        runtime_s=total_runtime,
        details={"status": _status_str(int(m.Status)), "sol_count": int(sol_count)},
    )
    _opf_log(
        f"solve_single_year finished: ref_year={ref_year}, status={_status_str(int(m.Status))}, "
        f"sol_count={sol_count}, runtime={total_runtime:.3f}s"
    )

    return {
        **extracted_outputs,
        **exact_evaluation_result,
        "gurobi_model": m,
        "status": int(m.Status),
        "status_name": _status_str(int(m.Status)),
        "sol_count": sol_count,
        "objective_values": objective_values,
        "objective_metrics": _objective_output_columns(objective_values),
        "stage_values": stage_values,
        "output_dir": output_dir,
        "solver_context": ctx,
        "base_model": mdl,
        "tms_strengthening": strengthening_stats,
    }
