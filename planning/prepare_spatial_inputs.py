"""Prepare the hourly store and equivalent hydro units for one GTEP grid."""

import argparse
from pathlib import Path
import subprocess
import sys

from planning.common import load_settings, year_path
from planning.inputs import fcruc_loader
from tyndp_common.constants import WEATHER_YEARS
from tyndp_common.settings import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="One paper k128 or k256 study configuration.")
    parser.add_argument("--years", nargs="+", type=int, choices=(2030, 2040), default=[2030, 2040])
    args = parser.parse_args()
    settings = load_settings(args.config)
    years = list(dict.fromkeys(args.years))
    # Configure the operational reader on the same bus IDs, assets and spatial
    # sources used by the GTEP before building either horizon.
    readers = {year: fcruc_loader(settings, year, list(WEATHER_YEARS)).config for year in years}
    from fc_ruc_dcopf import build_hydro_equivalent_units

    export_script = Path(__file__).resolve().parents[1] / "timeseries" / "export_tyndp2024_timeseries.py"
    subprocess.run([
        sys.executable, str(export_script),
        "--project-root", str(settings["project_root"]), "--data-root", str(settings["data_root"]),
        "--output-root", str(year_path(settings, "normal.timeseries_root")),
        "--network-cases", settings["network_case"], "--target-years", *map(str, years),
        "--res-case-name", "res_wdpa", "--res-weather-root", str(year_path(settings, "res.atlite_dir")),
        "--nuts3-shapes", str(PROJECT_ROOT / "datashapes/nuts3_shapes_pop2021_gdp2024.geojson"),
    ], check=True)
    for year, reader in readers.items():
        build_hydro_equivalent_units(
            project_root=reader.project_root, target_year=year, network_case=reader.network_case,
            output_path=reader.resolved_hydro_equivalent_units_path,
            inertia_factors_path=reader.resolved_inertia_factors_path,
            raw_plants_path=year_path(settings, "brownfield.plants_csv", year),
            bus_map_path=reader.grid_dir / "bus_map.csv",
        )


if __name__ == "__main__":
    main()
