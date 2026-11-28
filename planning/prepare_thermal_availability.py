"""Prepare empirical outage paths; finalize only after the maintenance run ends.

python -m planning.prepare_thermal_availability --config ... --copy-statistics
python -m planning.prepare_thermal_availability --config ... --finalize-maintenance
The first command works while maintenance is pending and never starts a solver.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from planning.common import format_path, load_settings
from planning.forced_outages import copy_statistics
from planning.thermal_availability import audit_normal_fleet, freeze_maintenance, prepare_scenario
from planning.weather_years import read_selection


def main():
    """Run the explicit preparation/finalisation CLI; return 2 while incomplete.

    Finalisation is a separate flag because partially written maintenance
    results must never be admitted just because some result files exist.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--horizons", nargs="+", type=int)
    parser.add_argument("--copy-statistics", action="store_true")
    parser.add_argument("--finalize-maintenance", action="store_true",
                        help="Explicitly attest that the configured maintenance run has finished; freeze its files.")
    args = parser.parse_args()
    settings = load_settings(args.config)
    config = settings["thermal_outages"]
    if args.copy_statistics:
        copy_statistics(format_path(config["statistics_source_dir"], settings),
                        [format_path(p, settings) for p in config["statistics_copy_dirs"]])
    statuses = []
    for year in args.horizons or settings["horizons"]:
        if args.finalize_maintenance:
            freeze_maintenance(settings, year)
        selection = read_selection(settings, year)
        for wy in selection.weather_year.astype(int):
            root, status = prepare_scenario(settings, year, int(wy))
            coverage = audit_normal_fleet(settings, year, root, weather_year=int(wy))
            statuses.append({"target_year": int(year), "weather_year": int(wy), "path": str(root),
                             "coverage": coverage, **status})
    print(json.dumps(statuses, indent=2))
    # Pending is deliberately distinct from completed preprocessing for automation.
    return 2 if any(row["status"] != "ready" or row["coverage"]["uncovered_groups"] for row in statuses) else 0


if __name__ == "__main__":
    raise SystemExit(main())
