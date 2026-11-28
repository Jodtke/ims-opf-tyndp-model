"""Run plant-related regionalisation modules in a reproducible order.

Thermal units, other non-RES, other RES, and the Other availability profiles
share intermediate allocation bases. This runner keeps the execution order
explicit (thermal, other_nonres, other_res, other_availability) so that residual
capacities and fallback bases are generated before downstream steps consume
them. BESS is disaggregated separately by ``bess/bess_disaggregation.py``.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

from powerplants_common import resolve_path

from grid.pipeline_config import load_yaml_like as load_yaml_config

LOG = logging.getLogger(__name__)

SCRIPT_BY_STEP = {
    "thermal": "thermal_disaggregation.py",
    "other_nonres": "other_nonres_disaggregation.py",
    "other_res": "other_res_disaggregation.py",
    "other_availability": "other_availability_bus_profiles.py",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the powerplants preprocessing workflow.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--steps",
        nargs="*",
        default=None,
        choices=sorted(SCRIPT_BY_STEP),
        help="Subset of steps to run. Defaults to workflow.steps in YAML or all steps.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    config_path = resolve_path(args.config, Path.cwd())
    assert config_path is not None
    cfg: dict[str, Any] = load_yaml_config(config_path)
    steps = args.steps or cfg.get("steps") or ["thermal", "other_nonres", "other_res", "other_availability"]
    step_output_dirs = cfg.get("step_output_dirs") or {}
    if not isinstance(step_output_dirs, dict):
        raise ValueError("step_output_dirs must be a mapping from step name to output directory.")
    script_dir = Path(__file__).resolve().parent
    for step in steps:
        script_name = SCRIPT_BY_STEP[str(step)]
        cmd = [sys.executable, str(script_dir / script_name), "--config", str(config_path)]
        if step in step_output_dirs and step_output_dirs[step] not in (None, ""):
            cmd.extend(["--output-dir", str(step_output_dirs[step])])
        LOG.info("running %s", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
