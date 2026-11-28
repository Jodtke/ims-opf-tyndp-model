"""Audit completed CEP products; never starts weather selection or a model."""
from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from timeseries.timeseries_store import parquet_source, read_parquet_partition, partition_rows
from planning.artifacts import file_sha256
from planning.common import load_settings, output_dir, model_inputs_dir, read_table, year_path, export_project_root, export_domain_root, variant_domain_dir, variant_timeseries_root


def require(condition, message):
    """Fail an audit explicitly instead of relying on removable assertions."""
    if not condition:
        raise RuntimeError(message)


def load_json(path):
    """Read an existing UTF-8 report; accept a BOM from external Windows tools."""
    require(path.is_file(), f"Missing JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_export_metadata(sidecar, manifest_path, *keys):
    """Read embedded export evidence and return the file that must be pinned.

    Older exports retain their standalone sidecar. New exports put the same
    payload in an existing manifest, so an audit must hash that containing file,
    not a removed filename. Malformed embedded records are never silently
    replaced by a legacy copy.
    """
    sidecar, manifest_path = Path(sidecar), Path(manifest_path)
    if manifest_path.is_file():
        value = load_json(manifest_path)
        for key in keys:
            require(isinstance(value, dict), f"Invalid embedded export metadata: {manifest_path}")
            if key not in value:
                break
            value = value[key]
        else:
            require(isinstance(value, dict), f"Invalid embedded export metadata: {manifest_path}")
            return value, manifest_path
    return load_json(sidecar), sidecar


def expected_iterations(lines: pd.DataFrame, settings: dict, count: int) -> bool:
    """A fixed AC network is solved once; an extendable one min..max times."""
    extendable = bool((pd.to_numeric(lines["s_nom_max_mw"]) > pd.to_numeric(lines["s_nom_mw"]) + 1e-6).any())
    if not extendable:
        return count == 1
    limits = settings["network"]["impedance_iterations"]
    return int(limits["min"]) <= count <= int(limits["max"])


def exported_capacity_totals(res, gas, bess, bands):
    """EU rows include fixed assets even when their country/carrier has no NT band."""
    capacities = pd.concat([
        res[["model_country", "technology", "optimal_mw"]].rename(columns={"technology": "carrier"}),
        gas[["model_country", "carrier", "optimal_mw"]],
        bess[["model_country", "optimal_mw"]].assign(carrier="bess"),
    ], ignore_index=True)
    selected = capacities.model_country.isin(set(bands.model_country))
    return capacities.loc[selected].groupby("carrier").optimal_mw.sum()


def reviewed_capacity_targets(settings, year, bands, res, gas, bess, eu_totals):
    """Apply the configured site exceptions to the capacities actually exported.

    This also permits an explicitly reviewed historical solution whose LP had
    already excluded an unlocated target. Solution tables are never rewritten;
    the audit records nominal and effective totals and checks the new minima.
    """
    from planning.targets import apply_site_limited_lower_bounds, effective_european_totals
    reviewed = apply_site_limited_lower_bounds(
        bands, res, settings["targets"].get("site_limited_lower_bounds", []), year=year)
    located = set(zip(res.model_country.astype(str), res.technology.astype(str)))
    located.update(zip(gas.model_country.astype(str), gas.carrier.astype(str)))
    located.update((str(country), "bess") for country in bess.model_country)
    return reviewed, effective_european_totals(reviewed, eu_totals, located)


def require_ac_capacity_siting(settings, year, *, relocate=None, verified_paths=None):
    """Recheck AC-only siting, including for certificates issued before this guard.

    Relocated predecessors must use their verified copies of both the bus flags
    and capacity tables. Never infer AC/DC from a bus name or an island label.
    """
    move = relocate or (lambda path: Path(path).resolve())
    root, case, suffix = export_project_root(settings), settings["network_case"], settings["variant_suffix"]
    target = output_dir(settings, year)

    def read(path):
        path = Path(move(path)).resolve()
        require(path.is_file(), f"Missing AC siting evidence: {path}")
        if verified_paths is not None:
            require(str(path) in verified_paths, f"Unpinned AC siting evidence: {path}")
        return read_table(path)

    buses = read(variant_domain_dir(settings, "grid", year) / "buses.csv")
    flags = buses["dc"].astype(str).str.strip().str.lower()
    require(flags.isin(["t", "f", "true", "false", "1", "0", "1.0", "0.0"]).all(),
            "Invalid AC/DC flags in exported grid")
    dc = flags.isin(["t", "true", "1", "1.0"])
    known = set(buses["bus_id"].astype(str))
    dc_ids = set(buses.loc[dc, "bus_id"].astype(str))
    for filename, capacity in (("res_classes.csv", "optimal_mw"), ("gas.csv", "optimal_mw"),
                               ("bess.csv", "optimal_mw"), ("electrolysers.csv", "power_mw")):
        frame = read(target / filename)
        values = pd.to_numeric(frame[capacity], errors="raise")
        require(np.isfinite(values.to_numpy()).all(), f"Nonfinite siting capacities: {filename}")
        active = set(frame.loc[values.abs().gt(1e-9), "bus_id"].astype(str))
        require(active <= known, f"Unknown capacity buses in {filename}: {sorted(active - known)[:5]}")
        require(not active & dc_ids, f"Capacity on DC terminals in {filename}: {sorted(active & dc_ids)[:5]}")
    inertia = read(target / "synthetic_inertia.csv")
    active_areas = set(inertia.loc[pd.to_numeric(inertia["si_optimal_mws"]).abs().gt(1e-9), "area"].astype(str))
    require(active_areas <= set(buses.loc[~dc, "sync_area"].astype(str)),
            "Synthetic inertia assigned to an area without an AC bus")


def audit(config_path, *, horizons=None):
    """Check certificates, capacities and all exported weather-year partitions.

    ``horizons`` permits the production controller to checkpoint one completed
    myopic step before the next step starts. The default audits both years.
    Every admitted result/export is bound to its byte hash for later staging;
    this function never repairs or regenerates a failed artifact.
    """
    config_path = Path(config_path).resolve()
    settings = load_settings(config_path)
    deterministic = settings.get("deterministic", {}).get("enabled", False)
    weather_count = 1 if deterministic else 4
    block_hours = settings["time"]["block_hours"]
    project = export_project_root(settings)
    case = settings["network_case"]
    suffix = settings["variant_suffix"]
    normal_ts_root = year_path(settings, "normal.timeseries_root")
    ts_root = variant_timeseries_root(settings)
    report = {
        "status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path), "config_sha256": file_sha256(config_path), "horizons": {},
        "checked_files": [],
        "planning_weather_year_count": weather_count, "block_hours": block_hours,
        "export_weather_years": list(range(1982, 2017)),
        "planned_res_partitions_checked": 0, "inherited_res_partitions_checked": 0,
    }
    require(settings["horizons"] in ([2030], [2040], [2030, 2040]), "Invalid configured CEP horizons")
    checked_horizons = list(settings["horizons"]) if horizons is None else list(horizons)
    require(bool(checked_horizons) and len(set(checked_horizons)) == len(checked_horizons)
            and set(checked_horizons) <= set(settings["horizons"]), "Invalid export audit horizons")
    require(block_hours in ((3, 24) if deterministic else (3,)), "Unsupported CEP time resolution")
    require(settings["stability"]["enabled"] is False, "CEP stability sensitivity was enabled")
    required_tables = (
        "res_classes.csv", "res_cells.csv", "gas.csv", "bess.csv", "lines.csv", "links.csv",
        "synthetic_inertia.csv", "electrolysers.csv", "h2_weeks.csv", "bands.csv", "summary.csv",
        "bus_prices.csv", "inertia.csv", "iterations.csv",
    )
    if settings.get("benders", {}).get("enabled", False) and settings["benders"].get("spatial_stability", {}).get("enabled", False):
        required_tables += ("spatial_stability.csv",)
    for year in checked_horizons:
        target = output_dir(settings, year)
        manifest = load_json(target / "manifest.json")
        objective = load_json(target / "objective.json")
        input_snapshot = model_inputs_dir(settings, year)
        inputs = load_json(input_snapshot / "inputs_summary.json")
        from planning.weather_years import read_selection
        selection = read_selection(settings, year)
        weather = list(map(int, manifest["weather_years"]))
        require(int(manifest["target_year"]) == year and manifest["network_case"] == case, f"Wrong case/year: {target}")
        require(Path(manifest["config_path"]).resolve() == config_path, f"Stale CEP config: {target}")
        require(int(objective["status"]) == 2 and int(manifest["objective"]["status"]) == 2, f"CEP {year} is not optimal")
        require(math.isfinite(float(objective["objective_eur"])), f"Nonfinite objective: {year}")
        require(len(weather) == weather_count and len(set(weather)) == weather_count, f"Wrong planning weather period count: {year}")
        require(weather == list(map(int, selection["weather_year"])) == list(map(int, inputs["weather_years"])), f"Weather selection mismatch: {year}")
        weights = np.asarray(manifest["year_weights"], dtype=float)
        require(np.allclose(weights, np.asarray(inputs["year_weights"], dtype=float)), f"Weight mismatch: {year}")
        require(np.isclose(weights.sum(), 1.0) and np.allclose(sorted(weights), [1.] if deterministic else [.1, .1, .1, .7]), f"Scientific weather weights changed: {year}")
        require(inputs["block_hours"] == block_hours and int(inputs["steps"]) == (8760 // block_hours) * weather_count,
                f"CEP time resolution differs from the reviewed configuration: {year}")
        power_tolerance, energy_tolerance = .1, .1
        if deterministic:
            from planning.chronology import calendar, period_metadata
            from planning.production_checks import require_production_certificate
            require_production_certificate(objective, settings)
            expected_periods = [period_metadata(wy, calendar(settings)) for wy in weather]
            require(inputs.get("diagnostics", {}).get("chronology") == objective.get("chronology") == expected_periods,
                    f"Planning chronology mismatch: {year}")
            physical = objective["direct_lp"]["physical_primal_tolerance"]
            power_tolerance, energy_tolerance = physical["power_mw"], physical["energy_mwh"]
        for table in required_tables:
            require((target / table).is_file() and (target / table).stat().st_size > 0, f"Missing result: {target / table}")
        require_ac_capacity_siting(settings, year)
        iterations = read_table(target / "iterations.csv")
        require(expected_iterations(read_table(target / "lines.csv"), settings, len(iterations)),
                f"Unexpected impedance iteration count: {year}")
        network_proof = objective.get("network_iteration")
        if network_proof is not None:
            require(network_proof["iterations"] == len(iterations)
                    and np.isclose(network_proof["max_susceptance_change"], iterations.iloc[-1].max_susceptance_change),
                    f"Network convergence trace differs from its certificate: {year}")
            if network_proof["extendable"]:
                changes_path = target / "network_iteration_changes.csv"
                require(changes_path.is_file(), f"Missing network parameter changes: {year}")
                changes = read_table(changes_path)
                last = changes.loc[changes.iteration.eq(len(iterations))]
                line_ids = set(read_table(target / "lines.csv").line_id.astype(str))
                require(set(last.line_id.astype(str)) == line_ids and not last.line_id.duplicated().any(),
                        f"Incomplete final network parameter changes: {year}")
                recalculated = ((last.next_b - last.previous_b).abs() / last.previous_b.abs().clip(lower=1e-12)).max()
                require(np.isclose(recalculated, network_proof["max_susceptance_change"], rtol=1e-8, atol=1e-10),
                        f"Incorrect network convergence measure: {year}")
                if settings["network"]["impedance_iterations"].get("final_fixed_network", False):
                    from planning.solve import network_capacity_rms
                    rms = network_capacity_rms(last.previous_capacity_mw, last.selected_mw)
                    require(np.isclose(rms, network_proof["relative_capacity_rms"], rtol=1e-8, atol=1e-10)
                            and np.isclose(rms, iterations.iloc[-1].relative_capacity_rms, rtol=1e-8, atol=1e-10),
                            f"Incorrect network capacity RMS: {year}")
                    lines, links = read_table(target / "lines.csv"), read_table(target / "links.csv")
                    last = last.set_index(last.line_id.astype(str)).loc[lines.line_id.astype(str)]
                    for actual, expected in ((lines.b_mw_per_rad, last.next_b), (lines.r_ohm, last.next_r),
                                             (lines.s_fixed_mw, last.selected_mw)):
                        require(np.allclose(actual, expected, rtol=1e-10, atol=1e-8),
                                f"Final LP did not use the selected network: {year}")
                    deviation = max(float((lines.s_opt_mw - lines.s_fixed_mw).abs().max()) if len(lines) else 0.,
                                    float((links.p_opt_mw - links.p_fixed_mw).abs().max()) if len(links) else 0.)
                    final = network_proof["final_fixed_network"]
                    require(final["ac_lines"] == len(lines) and final["dc_links"] == len(links)
                            and deviation <= power_tolerance
                            and np.isclose(deviation, final["max_capacity_deviation_mw"], atol=1e-8, rtol=1e-8),
                            f"Final fixed-network capacity evidence differs: {year}")
        from planning.common import tyndp_project_policy
        project_mode = tyndp_project_policy(settings, year)["mode"]
        require(objective.get("tyndp_projects", {"mode": "all"}).get("mode") == project_mode,
                f"TYNDP project policy of the result differs from the configuration: {year}")
        capacity_tables = {}
        for table, capacity, lower, upper in (
            ("res_classes.csv", "optimal_mw", "existing_mw", "p_max_mw"),
            ("gas.csv", "optimal_mw", "brownfield_mw", None),
            ("bess.csv", "optimal_mw", "brownfield_mw", None),
            ("lines.csv", "s_opt_mw", "s_nom_mw", "s_nom_max_mw"),
            ("links.csv", "p_opt_mw", "p_nom_mw", "p_nom_max_mw"),
        ):
            frame = read_table(target / table)
            capacity_tables[table] = frame
            values = pd.to_numeric(frame[capacity], errors="raise").to_numpy(float)
            baseline = pd.to_numeric(frame[lower], errors="raise").to_numpy(float)
            tolerance = power_tolerance + 1e-6 * np.abs(baseline)
            require(np.isfinite(values).all(), f"Nonfinite capacities in {table}/{year}")
            require(np.all(values >= baseline - tolerance), f"Capacity below brownfield in {table}/{year}")
            if upper:
                maximum = pd.to_numeric(frame[upper], errors="raise").to_numpy(float)
                require(np.all(values <= maximum + power_tolerance + 1e-6 * np.abs(maximum)), f"Capacity above bound in {table}/{year}")
        bands = read_table(target / "bands.csv")
        expected_eu = read_table(input_snapshot / "eu_totals.csv")
        bands, expected_eu = reviewed_capacity_targets(
            settings, year, bands, capacity_tables["res_classes.csv"],
            capacity_tables["gas.csv"], capacity_tables["bess.csv"], expected_eu)
        actual_eu = exported_capacity_totals(capacity_tables["res_classes.csv"],
                                             capacity_tables["gas.csv"], capacity_tables["bess.csv"], bands)
        for goal in expected_eu.itertuples(index=False):
            require(np.isclose(float(actual_eu.get(goal.carrier, 0.0)), float(goal.eu_total_mw), rtol=1e-6, atol=power_tolerance),
                    f"Exported European total differs for {year}/{goal.carrier}")
        minimum = bands["lower_mw"].to_numpy(float)
        maximum = bands["upper_mw"].to_numpy(float)
        built = bands["optimal_mw"].to_numpy(float)
        require(np.all(built >= minimum - power_tolerance - 1e-6*np.abs(minimum)), f"National capacity below applied lower bound: {year}")
        require(np.all(built <= maximum + power_tolerance + 1e-6*np.abs(maximum)), f"National capacity above unchanged upper bound: {year}")
        h2 = read_table(target / "h2_weeks.csv")
        require(len(h2) > 0, f"Missing H2 weekly results: {year}")
        demand = h2["demand_mwh"].to_numpy(float)
        residual = h2["production_mwh"].to_numpy(float) + h2["import_mwh"].to_numpy(float) - demand
        require(np.isfinite(residual).all() and np.all(np.abs(residual) <= energy_tolerance + 1e-6 * np.abs(demand)), f"H2 weekly balance mismatch: {year}")
        required = max(float(h2["swing_up_mwh"].max()) / .5, float(h2["swing_down_mwh"].max()) / .5)
        h2_json, h2_metadata_path = load_export_metadata(
            variant_domain_dir(settings, "electrolyser", year, include_case=False) / "h2_storage.json",
            target / "manifest.json", "source_metadata", "hydrogen/h2_storage.json", "content")
        require(np.isclose(float(h2_json["required_capacity_mwh"]), required), f"H2 storage requirement mismatch: {year}")
        from planning.export_cep import variant_path
        res_export = variant_path(year_path(settings, "res.cells_dir", year), settings)
        expected_exports = (
            variant_domain_dir(settings, "grid", year) / "buses.csv",
            variant_domain_dir(settings, "grid", year) / "lines.csv",
            res_export / "res_capacity_cells.nc",
            res_export / "res_capacity_bus.csv",
            variant_domain_dir(settings, "bess", year) / "bess_capacity_country_bus.csv",
            variant_domain_dir(settings, "powerplants", year) / "thermal/thermal_groups.csv",
            export_domain_root(settings, "powerplants") / f"thermal_parameters_{year}_consolidated.csv",
            h2_metadata_path,
            variant_domain_dir(settings, "electrolyser", year) / "electrolyser_bus.csv",
            variant_domain_dir(settings, "electrolyser", year, include_case=False) / "electrolyser_power.csv",
        )
        for path in expected_exports:
            require(path.is_file() and path.stat().st_size > 0, f"Missing CEP export: {path}")
        export_manifest, export_metadata_path = load_export_metadata(
            ts_root / f"cep_manifest_{year}.json", ts_root / "manifest.json", "cep_exports", str(year))
        require(export_manifest["network_case"] == case and export_manifest["weather_years"] == list(range(1982, 2017)), f"Incomplete 35-year export: {year}")
        for technology in ("pv", "onwind", "offwind", *settings["normal"]["exogenous_res_technologies"]):
            for wy in range(1982, 2017):
                path = ts_root / f"hourly/res/target_year={year}/network_case={case}/technology={technology}/weather_year={wy}/data.parquet"
                require(parquet_source(path)[0].is_file(), f"Missing RES partition: {path}")
                parquet = pq.ParquetFile(parquet_source(path)[0])
                require(partition_rows(path) == 8760, f"Wrong RES row count: {path}")
                require("timestep" in parquet.schema.names, f"RES time index absent: {path}")
                planned = technology in ("pv", "onwind", "offwind")
                if planned:
                    frame = read_parquet_partition(path)
                    steps = pd.to_numeric(frame["timestep"], errors="raise").to_numpy()
                    require(np.array_equal(steps, np.arange(1, 8761)), f"Invalid/duplicate/unsorted timesteps: {path}")
                    if "timestamp" in frame:
                        stamps = pd.to_datetime(frame["timestamp"], errors="raise")
                        require(stamps.is_unique and stamps.is_monotonic_increasing, f"Invalid timestamps: {path}")
                    value_columns = [column for column in frame if column not in ("timestamp", "timestep")]
                    values = frame[value_columns].to_numpy(dtype=float)
                    require(np.isfinite(values).all() and np.all(values >= -1e-3), f"Invalid RES generation: {path}")
                    del frame, values
                else:
                    source = normal_ts_root / path.relative_to(ts_root)
                    # Compaction changes Parquet bytes, never inherited values.
                    pd.testing.assert_frame_equal(read_parquet_partition(path),
                                                  read_parquet_partition(source), check_exact=True)
                key = "planned_res_partitions_checked" if planned else "inherited_res_partitions_checked"
                report[key] += 1
        report["horizons"][str(year)] = {
            "objective_eur": float(objective["objective_eur"]), "status": int(objective["status"]),
            "weather_years": weather, "weights": weights.tolist(), "steps": int(inputs["steps"]),
            "iterations": len(iterations), "runtime_s": float(manifest["runtime_s"]),
            "h2_required_capacity_mwh": required, "outputs": str(target),
            "effective_european_totals": expected_eu.to_dict(orient="records"),
            "site_limited_lower_bounds": bands.attrs.get("site_limited_lower_bounds", []),
        }
        # Bind an audit to the actual exported bytes, so staging can reject stale approval.
        pinned = [target / name for name in (*required_tables, "manifest.json", "objective.json")]
        pinned.append(input_snapshot / "inputs_summary.json")
        if network_proof is not None and network_proof["extendable"]:
            pinned.append(target / "network_iteration_changes.csv")
        pinned += [year_path(settings,"weather_years.selection_csv",year), export_metadata_path]
        if settings["weather_years"].get("method") == "otero22":
            pinned.append(year_path(settings, "weather_years.selection_csv", year).with_suffix(".json"))
        pinned += list(expected_exports)
        for domain in ("grid", "bess", "powerplants", "electrolyser"):
            directory = variant_domain_dir(settings, domain, year)
            pinned.extend(path for path in directory.rglob("*") if path.is_file())
        for technology in ("pv","onwind","offwind",*settings["normal"]["exogenous_res_technologies"]):
            pinned.extend(ts_root / f"hourly/res/target_year={year}/network_case={case}/technology={technology}/weather_year={wy}/data.parquet" for wy in range(1982,2017))
        pinned = [parquet_source(path)[0] if path.suffix == ".parquet" else path for path in pinned]
        if (ts_root / "manifest.json").is_file():
            pinned.append(ts_root / "manifest.json")  # pins weather selectors as well as data
        for path in sorted(set(pinned)):
            report["checked_files"].append({"path": str(path.resolve()), "sha256": file_sha256(path)})
    require(report["planned_res_partitions_checked"] == 105 * len(checked_horizons), "Incomplete planned RES partitions")
    require(report["inherited_res_partitions_checked"] == 70 * len(checked_horizons), "Incomplete inherited rooftop-PV/CSP partitions")
    report["status"] = "passed"
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    return report


def main(argv=None):
    """Write an audit report and return a failing exit status on any rejection."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--horizons", type=int, nargs="+", help="Audit only selected completed horizons")
    args=parser.parse_args(argv)
    try:
        report=audit(args.config, **({"horizons": args.horizons} if args.horizons is not None else {}))
    except Exception as error:
        report={"status":"failed","error":str(error),"config":str(args.config.resolve()),
                "checked_utc":datetime.now(timezone.utc).isoformat()}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({key:report[key] for key in ("status","error") if key in report}))
    return 0 if report["status"]=="passed" else 1

if __name__=="__main__":raise SystemExit(main())
