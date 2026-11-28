"""Myopic capacity and transmission expansion planning, 2025 -> 2030 -> 2040.

Steps per horizon:

1. weather years from ``weather_years.selection_csv`` (``weather_years.py``),
2. inputs: normal variant via fc-ruc-dcopf, brownfield, NT bands, costs,
   resource classes with calibrated profiles (``inputs.py``),
3. LP with impedance iteration (``solve.py``),
4. result tables below ``<output_root>/target_year_<j>/<network_case>``,
5. optional export of the ``_cep`` domains (``export_cep.py``),
6. carry-over of built capacity to the next horizon (via raw buses and cells).

Example:
    py -3.11 planning/run_cep.py --config planning/configs/cep_maintenance_paper_k128.yaml --export
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planning import export_cep  # noqa: E402
from planning import res_classes as rc  # noqa: E402
from planning.common import load_settings, network_country_map, output_dir, model_inputs_dir, write_json  # noqa: E402
from planning.inputs import Carryover, HorizonContext, build_horizon  # noqa: E402
from planning.solve import HorizonResult, solve_horizon  # noqa: E402
from planning.weather_years import read_selection  # noqa: E402

LOG = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse the direct workflow CLI; bounded production uses production.py."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--horizons", type=int, nargs="+", default=None)
    parser.add_argument(
        "--weather-years",
        type=int,
        nargs="+",
        default=None,
        help="Override the selection with equally weighted weather years (tests, sensitivities).",
    )
    parser.add_argument("--prepare-only", action="store_true", help="Build and summarise inputs without solving.")
    parser.add_argument("--export", action="store_true", help="Write the _cep variant domains.")
    parser.add_argument(
        "--export-weather-years",
        type=int,
        nargs="+",
        default=None,
        help="Weather years of the _cep time-series store (default: the planning weather years).",
    )
    return parser.parse_args()


def cell_capacities(context: HorizonContext, result: HorizonResult) -> pd.DataFrame:
    """Distribute optimized class additions back to their original RES cells."""
    additions = result.res.set_index("res_id")["added_mw"].clip(lower=0.0)
    cells = rc.distribute_to_cells(context.cells, context.existing_cells, additions)
    return cells.merge(context.cells[["cell_id", "model_country"]], on="cell_id", how="left")


def next_carryover(
    previous: Carryover, context: HorizonContext, result: HorizonResult, cells: pd.DataFrame
) -> Carryover:
    """Capacity built in this horizon, located on raw buses or cells for the next network."""
    members = context.bus_map.groupby("bus_id_red")["bus_id"].apply(list)

    def spread(frame: pd.DataFrame, value: str, extra: list[str]) -> pd.DataFrame:
        rows = []
        for row in frame.itertuples(index=False):
            raw = members.get(str(row.bus_id), [])
            for bus in raw:
                rows.append(
                    {"raw_bus": bus, "added_mw": getattr(row, value) / len(raw), **{c: getattr(row, c) for c in extra}}
                )
        return pd.DataFrame(rows, columns=["raw_bus", "added_mw", *extra])

    gas = result.gas[result.gas["added_mw"] > 1e-6]
    bess = result.bess[result.bess["added_mw"] > 1e-6]
    lines = result.lines[(result.lines["s_opt_mw"] - result.lines["s_nom_mw"]) > 1e-6]
    line_rows = []
    for row in lines.itertuples(index=False):
        raw0, raw1 = members.get(str(row.bus0), []), members.get(str(row.bus1), [])
        if raw0 and raw1:
            line_rows.append({"raw_bus0": raw0[0], "raw_bus1": raw1[0], "added_mw": row.s_opt_mw - row.s_nom_mw})
    res_added = cells.loc[cells["added_mw"] > 1e-6, ["cell_id", "added_mw"]]
    profile_sources = dict(previous.gas_profile_sources)
    availability = getattr(context, "diagnostics", {}).get("thermal_availability", {})
    if availability.get("model") == "empirical_full_forced_outages_with_priority_maintenance":
        for country, carrier in gas[["model_country", "carrier"]].drop_duplicates().itertuples(index=False):
            key = f"{country}|{carrier}"
            profile_sources[key] = int(availability.get("gas_profile_sources", {}).get(key, context.year))
    return Carryover(
        res_cells=_stack(previous.res_cells, res_added),
        gas_raw=_stack(previous.gas_raw, spread(gas, "added_mw", ["carrier"])),
        bess_raw=_stack(previous.bess_raw, spread(bess, "added_mw", [])),
        line_raw=_stack(previous.line_raw, pd.DataFrame(line_rows, columns=previous.line_raw.columns)),
        synthetic_inertia_mws=dict(zip(result.synthetic_inertia["area"], result.synthetic_inertia["si_optimal_mws"])),
        gas_profile_sources=profile_sources,
    )


def _stack(previous: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Accumulate additions while preserving the empty carry-over schema."""
    frames = [frame for frame in (previous, new) if not frame.empty]
    if not frames:
        return previous
    return pd.concat(frames, ignore_index=True)


def write_inputs_summary(path: Path, inputs, context: HorizonContext) -> None:
    """Persist the effective targets, chronology and mapping diagnostics."""
    path.mkdir(parents=True, exist_ok=True)
    context.targets.to_csv(path / "targets.csv", index=False)
    context.eu_totals.to_csv(path / "eu_totals.csv", index=False)
    context.alpha.to_csv(path / "calibration_factors.csv", index=False)
    context.gas_templates.to_csv(path / "gas_templates.csv", index=False)
    if getattr(context, "tyndp_projects", None) is not None:
        context.tyndp_projects.to_csv(path / "tyndp_projects.csv", index=False)
    inputs.res.to_csv(path / "res_classes_input.csv", index=False)
    if inputs.line_availability is not None:
        from planning.network_maintenance import FACTOR_NAMES
        # One self-contained archive, in model row/time order, for inspecting
        # partial and full outages without reopening the maintenance run.
        np.savez_compressed(path / "network_maintenance.npz", line_id=inputs.lines.line_id.to_numpy(str),
                            link_id=inputs.links.link_id.to_numpy(str), weather_years=inputs.weather_years,
                            block_hours=inputs.block_hours, **dict(zip(FACTOR_NAMES, inputs.network_factors())))
    write_json(
        path / "inputs_summary.json",
        {
            "target_year": inputs.target_year,
            "weather_years": inputs.weather_years,
            "year_weights": inputs.year_weights.tolist(),
            "block_hours": inputs.block_hours,
            "steps": inputs.steps,
            "buses": len(inputs.buses),
            "lines": len(inputs.lines),
            "links": len(inputs.links),
            "res_classes": len(inputs.res),
            "thermal_rows": len(inputs.thermal),
            "planned_gas_rows": int(inputs.thermal["planned"].sum()),
            "exogenous_rows": len(inputs.exo),
            "hydro_rows": len(inputs.hydro),
            "bess_buses": len(inputs.bess),
            "dsr_units": len(inputs.dsr),
            "electrolyser_buses": len(inputs.electrolyser_buses),
            "annual_load_twh": float(inputs.load.sum() * inputs.block_hours / len(inputs.weather_years) / 1e6),
            "h2_price_eur_per_mwh": inputs.h2_price_eur_per_mwh,
            "volume_factor": inputs.volume_factor,
            "diagnostics": inputs.diagnostics,
        },
    )


def write_results(path: Path, result: HorizonResult, cells: pd.DataFrame) -> None:
    """Persist solution tables and certificates before the downstream export."""
    path.mkdir(parents=True, exist_ok=True)
    tables = {
        "res_classes.csv": result.res,
        "res_cells.csv": cells,
        "gas.csv": result.gas,
        "bess.csv": result.bess,
        "lines.csv": result.lines,
        "links.csv": result.links,
        "synthetic_inertia.csv": result.synthetic_inertia,
        "electrolysers.csv": result.electrolysers,
        "h2_weeks.csv": result.h2_weeks,
        "bands.csv": result.bands,
        "summary.csv": result.summary,
        "bus_prices.csv": result.bus_prices,
        "inertia.csv": result.inertia,
        "iterations.csv": pd.DataFrame(result.iterations),
    }
    for name, frame in tables.items():
        frame.to_csv(path / name, index=False)
    write_json(path / "objective.json", result.objective)
    if not result.network_changes.empty:
        result.network_changes.to_csv(path / "network_iteration_changes.csv", index=False)
    if result.benders_iterations:
        pd.DataFrame(result.benders_iterations).to_csv(path / "benders_iterations.csv", index=False)
    if result.annual_diagnostics:
        pd.DataFrame(result.annual_diagnostics).to_csv(path / "benders_annual.csv", index=False)
    if getattr(result, "spatial_stability", []):
        pd.DataFrame(result.spatial_stability).to_csv(path / "spatial_stability.csv", index=False)


def run(settings: dict, args: argparse.Namespace) -> None:
    """Execute the myopic horizon chain, restoring verified completed steps.

    Carry-over uses original cells/raw buses because reduced bus IDs can differ
    between 2030 and 2040. A completed checkpoint is accepted only after its
    inputs, certificate and exported bytes have been verified; incomplete
    output files alone never authorize skipping a horizon.
    """
    if not args.prepare_only:
        from planning.solve import require_solver_runtime
        require_solver_runtime(settings["solver"])
    from planning.production_horizons import initial_carryover
    horizons = list(args.horizons or settings["horizons"])
    carryover, predecessor = initial_carryover(settings, horizons, args.export_weather_years)
    for year in horizons:
        start = time.time()
        year = int(year)
        from planning.production_horizons import restore_completed_horizon, save_completed_horizon
        previous = carryover
        if not args.prepare_only:
            restored = restore_completed_horizon(settings, year, previous, args.export_weather_years,
                                                 export=bool(args.export))
            if restored is not None:
                carryover = restored
                LOG.info("horizon %d: restored certified result, exports and myopic carry-over", year)
                continue
        if args.weather_years:
            if settings["weather_years"].get("method") == "otero22":
                raise ValueError("For Otero selection set weather_years.otero.selected_year and regenerate the ranking")
            selection = pd.DataFrame(
                {"weather_year": args.weather_years, "weight": 1.0 / len(args.weather_years), "role": "override"}
            )
        else:
            selection = read_selection(settings, year)
        LOG.info("horizon %d: weather years %s", year, selection["weather_year"].tolist())
        inputs, context = build_horizon(settings, year, selection, carryover)
        # Preparation must exercise the same chronology, bus references and
        # outage-array checks as the solver, before reporting usable inputs.
        inputs.validate()
        target = output_dir(settings, year)
        write_inputs_summary(model_inputs_dir(settings, year, for_write=True), inputs, context)
        if args.prepare_only:
            if settings["network"]["impedance_iterations"].get("resume_from"):
                from planning.production_horizons import import_network_iteration_seed
                seed = import_network_iteration_seed(inputs, settings)
                LOG.info("Validated network continuation after %d completed rounds", len(seed["history"]))
            continue
        result = solve_horizon(inputs, settings)
        cells = cell_capacities(context, result)
        write_results(target, result, cells)
        # An export retry may already have folded inherited sidecars into this
        # manifest. Retain them when refreshing the solved-horizon summary.
        source_metadata = {}
        if settings.get("model_layout") == "flat" and (target / "manifest.json").is_file():
            try:
                source_metadata = json.loads((target / "manifest.json").read_text(encoding="utf-8")).get(
                    "source_metadata", {})
            except (OSError, ValueError, AttributeError) as error:
                LOG.warning("Could not retain prior source metadata: %s", error)
        write_json(
            target / "manifest.json",
            {
                "config_path": settings["config_path"],
                "target_year": year,
                "network_case": settings["network_case"],
                "weather_years": inputs.weather_years,
                "year_weights": inputs.year_weights.tolist(),
                "runtime_s": time.time() - start,
                "objective": result.objective,
                "predecessor": predecessor,
                **({"source_metadata": source_metadata} if source_metadata else {}),
            },
        )
        if args.export:
            export_cep.export_grid(settings, year, result)
            export_cep.export_renewables(settings, year, cells)
            export_cep.export_bess(settings, year, result)
            export_cep.export_powerplants(settings, year, result)
            export_cep.export_electrolysers(settings, year, result)
            export_years = args.export_weather_years or inputs.weather_years
            alpha = context.alpha
            missing = sorted(set(export_years) - set(alpha.get("weather_year", pd.Series(dtype=int))))
            if missing:
                alpha = pd.concat(
                    [
                        alpha,
                        export_cep.calibration_for_years(
                            settings, year, context.cells, network_country_map(context.grid_dir), missing
                        ),
                    ],
                    ignore_index=True,
                )
            export_cep.export_timeseries(settings, year, cells, alpha, list(export_years))
            export_cep.consolidate_source_metadata(settings, year)
        carryover = next_carryover(carryover, context, result, cells)
        if args.export:
            save_completed_horizon(settings, year, previous, carryover, list(export_years))


def main() -> None:
    """Load one configuration and run the explicitly requested CLI workflow."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    run(load_settings(args.config), args)


if __name__ == "__main__":
    main()
