"""Prepare, validate or run the six fixed-investment IMS cost cases.

The observed 2025 fleet and the 2030 and 2040 expansion results define the
input cases. Simulated annealing supplies the initial schedules. The generator
Benders stage and the transmission local search evaluate dispatch and unserved
energy costs over all three weekly load blocks.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from model.cep_paper_inputs import future_thermal_units, hydro_limits, write_dispatch_blocks
from model.data_roots import DATA_ROOT, RESULTS_ROOT, file_sha256 as digest, network_family
from model.matrix_common import (
    ANNEALING_WORKFLOWS,
    GMS_STAGE_WORKFLOWS,
    SCHEDULE_HEURISTICS,
    TMS_STAGE_WORKFLOWS,
    load_block_manifest_path,
    thermal_units_file_stem,
)
from model.network_reduction import model_names_for_variant
from model.thermal_cost_classes import DEFAULT_ERAA_CLASS_TABLE
from run_maintenance_pipeline import build_steps

REPO = Path(__file__).resolve().parent
MODELS = model_names_for_variant("res_ward")
PROFILE = "w17_w16"
COST_MODEL = "eraa_age_classes"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def case_input(root, model, year):
    """Resolve the observed 2025 inputs or the certified CEP snapshot for one network and horizon."""
    return root / "inputs/paper" if year == 2025 else root / "inputs/cep" / network_family(MODELS[model]) / str(year)


def thermal_path(year, case):
    """Locate the class-priced thermal fleet relative to the case input root."""
    return Path("powerplants") / f"target_year_{year}" / case / "thermal" / (thermal_units_file_stem(COST_MODEL) + ".csv")


def verify_snapshot(root, case, year):
    """Verify the frozen maintenance snapshot itself, including its original input file inventory."""
    path = root / "cep_maintenance_manifest.json"
    certificate = read_json(path)
    if (certificate.get("source_variant") != "cep" or not certificate.get("ready") or
            certificate.get("case_name") != case or certificate.get("years") != [year] or
            PROFILE not in certificate.get("profiles", [])):
        raise ValueError(f"Incompatible certified CEP input: {path}")
    rows = certificate["files"]
    if not rows or len({row["relative_path"] for row in rows}) != len(rows):
        raise ValueError(f"Invalid certified file inventory: {path}")
    for row in rows:
        name = Path(row["relative_path"])
        if name.is_absolute() or ".." in name.parts or digest(root / name) != row["sha256"]:
            raise ValueError(f"Frozen CEP input differs from its certificate: {root / name}")
    return digest(path)


def source_files(root, model, year, results_root):
    """Record all non-certified inputs used to derive operating bounds and costs."""
    case = MODELS[model]
    expansion = results_root / "planning" / network_family(case)
    files = {
        "hourly_store_manifest": expansion / str(year) / "timeseries/manifest.json",
        "observed_hydro": root / "inputs/paper/load/target_year_2025" / case / "load_blocks/hydro_block_output.csv",
        "gas_additions": expansion / str(year) / "results/gas.csv",
        "eraa_parameters": root / "raw/thermal/eraa2024" / DEFAULT_ERAA_CLASS_TABLE.name,
        "thermal_mix": root / f"raw/thermal/tyndp2024/thermal_parameters_{year}_tyndp2024.csv",
        "fuel_and_carbon_prices": root / f"prices/fuel_prices_{year}_tyndp2024.csv",
    }
    if year == 2040:
        files["previous_gas_additions"] = expansion / "2030/results/gas.csv"
    return files


def prepare_future(root, model, year, read_partition, results_root):
    """Verify the CEP snapshot and publish its class-priced units, load blocks and provenance together."""
    case = MODELS[model]
    snapshot = case_input(root, model, year)
    certificate = verify_snapshot(snapshot, case, year)
    sources = source_files(root, model, year, results_root)
    expansion = sources["gas_additions"].parents[2]
    store = sources["hourly_store_manifest"].parent
    relative = load_block_manifest_path(year=year, model_name=case)
    destination = snapshot / relative.parent
    thermal = snapshot / thermal_path(year, case)
    observed = sources["observed_hydro"]
    # Stage on the same volume. Only the derived bundle and class table are
    # replaced; a failed preparation leaves the certified snapshot usable.
    with TemporaryDirectory(prefix=".cost-", dir=destination.parent) as temp:
        work = Path(temp)
        bundle = work / "blocks"
        bundle.mkdir()
        manifest = write_dispatch_blocks(snapshot, store, year, case, bundle, read_partition)
        fleet = future_thermal_units(snapshot, year, case, expansion, root)
        prepared_fleet = work / thermal.name
        fleet.to_csv(prepared_fleet, sep=";", index=False)
        for entry in manifest["blocks"][1:]:
            block = entry["block"]
            name = Path(f"block_{block:02d}") / "hydro.csv"
            hydro_limits(snapshot, year, case, observed, block).to_csv(bundle / name, index=False)
            entry["files"]["DIRECT_HYDRO_CONSTRAINTS"] = (relative.parent / name).as_posix()
        manifest["frozen_snapshot_sha256"] = certificate
        manifest["source_sha256"] = {key: digest(path) for key, path in sources.items()}
        manifest["hydro_limits"] = "2016-2025 country/type/block mean utilisation capped by target-year TYNDP power and energy"
        manifest["thermal_cost_model"] = COST_MODEL
        manifest["inputs_sha256"] = {(relative.parent / p.relative_to(bundle)).as_posix(): digest(p)
                                     for p in bundle.rglob("*") if p.is_file()}
        manifest["inputs_sha256"][thermal.relative_to(snapshot).as_posix()] = digest(prepared_fleet)
        (bundle / relative.name).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        with ExitStack() as rollback:
            # Serialize publication on the shared volume and replace only our own inventory.
            lock = destination.with_name(".paper_cost_publication.lock")
            with lock.open("x"):
                rollback.callback(lock.unlink)
            if destination.exists() or thermal.exists():
                old = read_json(destination / relative.name)
                if (old.get("frozen_snapshot_sha256") != certificate or old.get("thermal_cost_model") != COST_MODEL
                        or old.get("model_name") != case or old.get("target_year") != year):
                    raise ValueError(f"Existing cost inputs belong to a different preparation: {destination}")
                owned = set(old["inputs_sha256"]) | {relative.as_posix()}
                existing = {p.relative_to(snapshot).as_posix() for p in destination.rglob("*") if p.is_file()}
                if not existing <= owned or thermal.relative_to(snapshot).as_posix() not in owned:
                    raise ValueError(f"Unrecognised files in the existing cost inputs: {destination}")
            for source, target in ((prepared_fleet, thermal), (bundle, destination)):
                if target.exists():
                    backup = work / ("previous_" + target.name)
                    target.rename(backup)
                    rollback.callback(backup.rename, target)
                source.rename(target)
                rollback.callback(target.rename, source)
            rollback.pop_all()
            lock.unlink()
    print(f"Prepared {model}/{year}: {len(fleet)} fixed thermal units, three load blocks.", flush=True)


def cost_input_inventory(manifest, relative):
    """List the files that define the cost overlay, independently of its stored digests."""
    year, case = manifest["target_year"], manifest["model_name"]
    paths = {thermal_path(year, case).as_posix(), (relative.parent / "load_block_hours.csv").as_posix()}
    for block in manifest["blocks"]:
        for name in block["files"].values():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"Invalid manifest path: {name}")
            paths.add(Path(name).as_posix())
    if year == 2025:
        paths.add((relative.parent / "hydro_block_output.csv").as_posix())
    return sorted(paths)


def record_actual_cost_inputs(root, case):
    """Seal the two independently built 2025 products together after both have been written."""
    relative = load_block_manifest_path(year=2025, model_name=case)
    target = root / relative
    manifest = read_json(target)
    if manifest.get("model_name") != case or manifest.get("target_year") != 2025:
        raise ValueError(f"Unexpected 2025 block manifest: {target}")
    manifest["thermal_cost_model"] = COST_MODEL
    manifest["source_variant"] = "actual"
    manifest["inputs_sha256"] = {name: digest(root / name) for name in cost_input_inventory(manifest, relative)}
    with TemporaryDirectory(dir=target.parent) as temp:
        replacement = Path(temp) / target.name
        replacement.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        replacement.replace(target)


def validate(root, model, year, results_root):
    """Check input hashes, block-hour coverage and fleet identity before any selected case runs."""
    case = MODELS[model]
    snapshot = case_input(root, model, year)
    relative = load_block_manifest_path(year=year, model_name=case)
    manifest = read_json(snapshot / relative)
    durations = [block["hours"] for block in manifest["blocks"]]
    if (manifest.get("model_name") != case or manifest.get("target_year") != year
            or manifest.get("thermal_cost_model") != COST_MODEL
            or manifest.get("adequacy_block") != 1 or [v["block"] for v in manifest["blocks"]] != [1, 2, 3]
            or not np.allclose(durations, [16.8, 100.8, 50.4])):
        raise ValueError(f"Wrong case, horizon or block weights in {snapshot / relative}")
    for block in manifest["blocks"][1:]:
        overrides = block["files"]
        required = {"DIRECT_LOAD", "DIRECT_RES", "DIRECT_HYDRO_CONSTRAINTS"}
        if year != 2025:
            required.add("WEATHER_WEEK_SCHEDULE")
        if not required <= overrides.keys():
            raise ValueError(f"Incomplete block {block['block']} in {snapshot / relative}")
    if sorted(manifest["inputs_sha256"]) != cost_input_inventory(manifest, relative):
        raise ValueError(f"Incomplete cost input inventory: {snapshot / relative}")
    for name, sha in manifest["inputs_sha256"].items():
        if digest(snapshot / name) != sha:
            raise ValueError(f"Changed cost input: {snapshot / name}")
    if year != 2025:
        certificate = verify_snapshot(snapshot, case, year)
        if manifest.get("frozen_snapshot_sha256") != certificate:
            raise ValueError("Cost inputs belong to a different frozen CEP snapshot")
        if manifest.get("source_sha256") != {key: digest(path) for key, path in source_files(root, model, year, results_root).items()}:
            raise ValueError(f"Source data changed since the cost inputs were prepared: {snapshot / relative}")
    else:
        if set(manifest["weather_years"]) != set(range(2016, 2026)):
            raise ValueError("Observed blocks must cover the full 2016-2025 input calendar")
    fleet = snapshot / thermal_path(year, case)
    classes = pd.read_csv(fleet, sep=None, engine="python")
    original = pd.read_csv(fleet.with_name("thermal_units.csv"), sep=None, engine="python")
    keys = ["country", "bus_id", "fuel_code", "tech_norm", "chp"]
    def by_site(frame):
        return frame.groupby(keys, dropna=False).installed_capacity_mw.sum().sort_index()

    pd.testing.assert_series_equal(by_site(classes), by_site(original), check_dtype=False, rtol=1e-8, atol=1e-6)
    if not classes.plant_id.is_unique or not np.isfinite(classes.marginal_cost_eur_mwh).all():
        raise ValueError(f"Missing class costs or duplicate thermal units in {fleet}")
    if year != 2025:
        # The future fleet is already unitised. Only pricing attributes may change.
        physical = original.columns.difference(["marginal_cost_eur_mwh", "plant_id"])
        pd.testing.assert_frame_equal(original.set_index("plant_id")[physical].sort_index(),
                                      classes.set_index("plant_id")[physical].sort_index(), check_dtype=False)
    print(f"Ready {model}/{year}: {len(classes)} units, {sum(durations) * 52:,.0f} model hours.", flush=True)


def steps_for(root, model, year, execute, stages=None, *, results_root=RESULTS_ROOT):
    """Use the existing matrix drivers and a separate result root for the cost study.

    Simulated annealing provides the paper benchmark and warm start.
    The seed and explicit move budget distinguish separate annealing runs.
    """
    workflows = {"schedule_heuristic": "sa", **(stages or {})}
    return build_steps(python_exe=Path(sys.executable), input_root=case_input(root, model, year),
                       output_root=results_root, log_root=results_root / "batches",
                       run_tag=f"p{model[1:]}y{str(year)[-2:]}", dataset="actual" if year == 2025 else "tyndp",
                       network_mode="opf", profile=PROFILE, network_reduction_variant="res_ward",
                       models=(model,), years=(year,), guards=("export_guard",), national_resource_model=model,
                       compact_batch_ids=True, line_max_loading_factor=.7, flow_formulation="theta",
                       objective_preset="system_cost", thermal_cost_model=COST_MODEL, load_blocks=3,
                       dry_run=not execute, **workflows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", "--root", type=Path, default=DATA_ROOT,
                        help="Root containing inputs/, raw/, prices/, network/ and external/ (PAPER_DATA_ROOT).")
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT,
                        help="GTCEP planning/ outputs and IMS result families (PAPER_RESULTS_ROOT).")
    parser.add_argument("--network-repo", type=Path, default=REPO.parent / "network_disaggregation")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--years", nargs="+", type=int, choices=(2025, 2030, 2040), default=[2025, 2030, 2040])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate inputs and exercise the matrix commands (default).")
    mode.add_argument("--prepare-inputs", action="store_true", help="Prepare paper cost inputs from frozen fleets and hourly data.")
    mode.add_argument("--execute", action="store_true", help="Run the selected maintenance optimisations.")
    parser.add_argument("--gms-workflow", choices=GMS_STAGE_WORKFLOWS, default=None,
                        help="GMS solver (default benders); sa_margin and sa_cost are simulated annealing benchmarks.")
    parser.add_argument("--tms-workflow", choices=TMS_STAGE_WORKFLOWS, default=None,
                        help="TMS solver (default local_search); sa_cost is the simulated annealing benchmark.")
    parser.add_argument("--schedule-heuristic", choices=SCHEDULE_HEURISTICS, default="sa",
                        help="Initial maintenance schedule (paper default: simulated annealing).")
    parser.add_argument("--sa-seed", type=int, default=None, help="Seed of the annealing stages (default 1).")
    parser.add_argument("--sa-max-moves", type=int, default=None, help="Move budget of the annealing stages.")
    args = parser.parse_args(argv)
    stages = {"gms_workflow": args.gms_workflow, "tms_workflow": args.tms_workflow,
              "sa_seed": args.sa_seed, "sa_max_moves": args.sa_max_moves,
              "schedule_heuristic": args.schedule_heuristic}
    if (args.sa_seed is not None or args.sa_max_moves is not None) and not (
            {args.gms_workflow, args.tms_workflow} & set(ANNEALING_WORKFLOWS) or args.schedule_heuristic == "sa"):
        parser.error("--sa-seed and --sa-max-moves need --schedule-heuristic sa or an sa_* stage workflow")
    models = list(dict.fromkeys(args.models))
    years = sorted(set(args.years))
    root = args.data_root.expanduser().resolve()
    results_root = args.results_root.expanduser().resolve()
    child_env = {**os.environ, "PAPER_DATA_ROOT": str(root), "PAPER_RESULTS_ROOT": str(results_root)}
    if args.prepare_inputs:
        if any(y != 2025 for y in years):
            sys.path.insert(0, str(args.network_repo.resolve()))
            from timeseries.timeseries_store import read_parquet_partition
        for model in models:
            case = MODELS[model]
            actual = ["--input-root", str(case_input(root, model, 2025)), "--model-name", case, "--common-system-peak-hours"]
            observed = root / "inputs/paper/load/target_year_2025" / case / "load_blocks/hydro_block_output.csv"
            for kind, option in (("thermal-units", ["--thermal-cost-model", COST_MODEL]), ("load-blocks", ["--load-blocks", "3"])):
                if 2025 in years or (kind == "load-blocks" and not observed.is_file()):
                    subprocess.run([sys.executable, str(REPO / "model/prepare_actual_2025_opf_inputs.py"), *actual,
                                    "--only", kind, *option], check=True, env=child_env)
            if 2025 in years:
                record_actual_cost_inputs(case_input(root, model, 2025), case)
            for year in years:
                if year != 2025:
                    prepare_future(root, model, year, read_parquet_partition, results_root)
    for model in models:
        for year in years:
            validate(root, model, year, results_root)
    if args.prepare_inputs:
        return
    for year in years:
        for model in models:
            for step in steps_for(root, model, year, args.execute, stages, results_root=results_root):
                print(subprocess.list2cmdline(step.command), flush=True)
                subprocess.run(step.command, cwd=REPO, check=True, env=child_env)


if __name__ == "__main__":
    main()
