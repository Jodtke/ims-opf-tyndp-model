"""Render figures for the coupled GTEP and IMS study from completed model runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.data_roots import RESULTS_ROOT

GROUPS = ("results", "maintenance", "historical", "maps", "expansion", "schematics")


def commands():
    """Dependencies run first. The historical comparison and workflow diagram read the result tables."""
    selected = ["--profiles", "w17_w16", "--guards", "eg", "--families", "n128", "n256",
                "--mip-workflow", "paper-cost"]
    figures = RESULTS_ROOT / "figures"
    return {
        "results": [["build_modular_publication_figures.py", "--dataset", "all", *selected,
                     "--paper-country-panels"]],
        "maintenance": [
            [script, "--family", family, "--profile", "w17_w16", "--years", "2025", "2030"]
            for script in ("build_thermal_maintenance_duration_figures.py",
                           "build_transmission_maintenance_effort_figures.py")
            for family in ("n128", "n256")
        ],
        "historical": [
            ["build_historical_maintenance_comparison_figures.py", *selected,
             "--historical-metrics", "mw_planned"],
            ["build_historical_transmission_profiles.py"],
        ],
        "maps": [["build_supply_load_density_maps.py", "--years", "2040", "--network-levels", "256"]],
        "expansion": [["build_combined_expansion_maps.py", "--network-levels", "256", "--years", "2040"]],
        "schematics": [
            [script, "--output-dir", str(figures / "schematics")]
            for script in ("build_sa_heuristic_figure.py", "build_grid_reduction_figures.py",
                           "build_weather_scenario_figures.py", "build_model_workflow_figure.py")
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--list", action="store_true", help="Print selected commands without reading study data.")
    args = parser.parse_args(argv)
    plan = {name: jobs for name, jobs in commands().items() if name in args.groups}
    if args.list:
        print(json.dumps(plan, indent=2))
        return 0
    folder = Path(__file__).resolve().parent
    for jobs in plan.values():
        for script, *options in jobs:
            print(f"Running {script}", flush=True)
            subprocess.run([sys.executable, str(folder / script), *options], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
