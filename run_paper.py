"""Run a stage of the European GTEP and integrated maintenance case study."""

import argparse
import os
import subprocess
import sys

from paper_paths import REPOSITORY_ROOT


# Separate processes preserve the module names used by the solver's workers.
STAGES = {
    "example": (".", "examples.synthetic_grid", []),
    "grid": ("network_disaggregation", "grid.grid_reduction", ["suite"]),
    "configs": ("network_disaggregation", "grid.pipeline_config", []),
    "regionalise": ("network_disaggregation", "grid.run_requested_pipeline", []),
    "gtep-inputs": ("network_disaggregation", "planning.prepare_spatial_inputs", []),
    "gtep-weather": ("network_disaggregation", "planning.weather_years", []),
    "gtep-outages": ("network_disaggregation", "planning.prepare_thermal_availability", []),
    "gtep": ("network_disaggregation", "planning.production", []),
    "couple": ("network_disaggregation", "planning.run_coupled_cep", []),
    "ims": ("maintenance_model", "run_paper_cost", []),
    "figures": ("maintenance_model", "visualisation.run_paper_figures", []),
}


def main(argv):
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="%(prog)s STAGE [stage options]",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Synthetic example    example\n"
            "Grid preparation     grid, configs, regionalise\n"
            "Expansion inputs     gtep-inputs, gtep-weather, gtep-outages\n"
            "Expansion and IMS    gtep, couple, ims\n"
            "Paper figures        figures\n\n"
            "Use STAGE --help for its inputs, options and execution modes."
        ),
    )
    parser.add_argument("stage", choices=STAGES)
    stage = parser.parse_args(argv[:1]).stage
    component, module, defaults = STAGES[stage]
    env = os.environ.copy()
    paths = [str(REPOSITORY_ROOT / component), str(REPOSITORY_ROOT)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return subprocess.run(
        [sys.executable, "-m", module, *defaults, *argv[1:]], env=env
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
