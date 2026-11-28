"""Run the synthetic generation, transmission and maintenance example."""

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

from paper_paths import REPOSITORY_ROOT, RESULTS_ROOT

from .case_io import read_inputs, write_inputs, write_json
from .grid import build_grid


def run(grid, args, output):
    nodes = len(grid["buses"])
    write_inputs(grid, output / "inputs")
    block_hours = 24 if nodes in (16, 256) else 3
    summary = {
        "year": grid["year"], "nodes": nodes, "seed": grid["seed"],
        "ac_corridors": len(grid["lines"]), "dc_links": len(grid["links"]),
        "regions": len({bus["region"] for bus in grid["buses"]}),
        "synchronous_areas": len({bus["area"] for bus in grid["buses"]}),
        "gtep_block_hours": block_hours, "ims_weeks": args.weeks,
        "source": "Procedurally generated fictional network", "variants": {},
    }
    if not args.grid_only:
        # Use the same top-level module names as the native planning and IMS drivers.
        for path in ("network_disaggregation", "maintenance_model", "maintenance_model/model"):
            sys.path.insert(0, str(REPOSITORY_ROOT / path))
        from .gtep import run_gtep
        from .ims import run_ims

        variants = ("fixed", "expand") if args.variant == "both" else (args.variant,)
        comparison = []
        for variant in variants:
            case_dir = output / variant
            gtep_dir = case_dir / "gtep"
            ims_dir = case_dir / "ims"
            gtep_dir.mkdir(parents=True)
            ims_dir.mkdir()
            print(f"Solving {variant} GTEP for {nodes} buses in {grid['year']}.", flush=True)
            expansion = run_gtep(grid, gtep_dir, allow_reinforcement=variant == "expand",
                                  block_hours=block_hours)
            additions = expansion["added_mw"]
            if variant == "fixed" and any(abs(additions[key]) > 1e-3 for key in ("line", "link")):
                raise ValueError("The fixed-grid GTEP changed transmission capacity")
            handoff_path = gtep_dir / "expansion.json"
            write_json(handoff_path, expansion)
            # Re-open the exported handoff so an on-disk run is sufficient to audit the IMS inputs.
            print(f"Scheduling {args.weeks} weeks of maintenance using {handoff_path.name}.", flush=True)
            maintenance = run_ims(
                grid, json.loads(handoff_path.read_text(encoding="utf-8")), ims_dir,
                weeks=args.weeks, seed=grid["seed"], benders_iterations=args.benders_iterations,
                solve_seconds=args.solve_seconds,
            )
            write_json(ims_dir / "summary.json", maintenance)
            summary["variants"][variant] = {
                "net_capacity_added_mw": additions,
                "expansion_file": f"{variant}/gtep/expansion.json",
                "maintenance_file": f"{variant}/ims/summary.json",
            }
            comparison.append({
                "variant": variant,
                "ac_added_mw": additions["line"], "dc_added_mw": additions["link"],
                "renewable_added_mw": additions["renewable"], "thermal_added_mw": additions["thermal"],
                "gtep_annual_objective_eur": expansion["annual_objective_eur"],
                "ims_sample_hours": maintenance["hours_represented"],
                "ims_sample_operating_cost_eur": maintenance["operating_cost_eur"],
                "ims_sample_ens_mwh": maintenance["ens_mwh"],
            })
        with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(comparison[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(comparison)
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(
        prog="python run_paper.py example",
        description="Generate a fictional multi-region grid and run the paper's GTEP and IMS solvers.",
    )
    parser.add_argument("--nodes", type=int, choices=(16, 32, 128, 256),
                        help="AC buses in the example (default: 128)")
    parser.add_argument("--year", type=int, choices=(2025, 2030, 2040),
                        help="Independent pre-expansion scenario (default: 2030)")
    parser.add_argument("--seed", type=int, help="Reproducible grid and scheduling seed (default: 17)")
    parser.add_argument("--inputs", type=Path, help="Read previously exported case tables, including any edits")
    parser.add_argument("--weeks", type=int, default=4, help="Number of maintenance weeks")
    parser.add_argument("--benders-iterations", type=int, default=8,
                        help="Maximum number of IMS generator-maintenance Benders iterations")
    parser.add_argument("--solve-seconds", type=int, default=30,
                        help="IMS solver time parameter in seconds (default: 30)")
    parser.add_argument("--variant", choices=("fixed", "expand", "both"), default="expand",
                        help="Transmission investment policy; both runs the same input twice")
    parser.add_argument("--grid-only", action="store_true", help="Export the input network without running a solver")
    parser.add_argument("--output", type=Path, help="Exact output directory (new or empty)")
    args = parser.parse_args()
    if not 2 <= args.weeks <= 52:
        parser.error("--weeks must be between 2 and 52")
    if min(args.benders_iterations, args.solve_seconds) < 1:
        parser.error("--benders-iterations and --solve-seconds must be positive")
    if args.seed is not None and not 0 <= args.seed < 2**31:
        parser.error("--seed must be between 0 and 2147483647")
    if args.inputs:
        if any(value is not None for value in (args.nodes, args.year, args.seed)):
            parser.error("--inputs already specifies the network, year and seed")
        grid = read_inputs(args.inputs)
    else:
        grid = build_grid(args.nodes or 128, seed=17 if args.seed is None else args.seed,
                          year=args.year or 2030)
    if args.output is None:
        parent = RESULTS_ROOT / "example"
        parent.mkdir(parents=True, exist_ok=True)
        prefix = f"k{len(grid['buses'])}-{grid['year']}-s{grid['seed']}-"
        output = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
    else:
        output = args.output.resolve()
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            parser.error(f"Output directory already contains files: {output}")
        output.mkdir(parents=True, exist_ok=True)
    print(f"Writing example to {output}", flush=True)
    run(grid, args, output)
    print(f"Completed: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
