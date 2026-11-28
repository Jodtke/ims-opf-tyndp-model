"""Reduced model grid for the coupled workflow figure.

Reads the 2030 grid with 128 buses (RES Ward, without A3) from the maintenance
inputs, drops the excluded countries (Ukraine, Moldova), simplifies DC routes and
onshore regions by 0.02 degrees and projects everything to the equal-area map CRS.
"""

from __future__ import annotations

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import wkt
from shapely.geometry import box

from model.data_roots import MAINTENANCE_INPUT_ROOT
from visualisation.topology_projection import MAP_CRS, PROJECTION

GRID_CASE = "res_ward_without_A3_128k"
LON_LAT_BOX = (-11.0, 34.0, 33.0, 71.5)
SIMPLIFY_DEG = 0.02


def grid_folder(target_year: int = 2030, case: str = GRID_CASE) -> Path:
    return MAINTENANCE_INPUT_ROOT / "grid" / f"target_year_{target_year}" / case


def regions_file(target_year: int = 2030, case: str = GRID_CASE) -> Path:
    return (MAINTENANCE_INPUT_ROOT / "datashapes" / "generated_regions"
            / f"target_year_{target_year}_{case}_onshore_voronoi.geojson")


def load_schematic_grid(target_year: int = 2030, case: str = GRID_CASE) -> dict:
    """Buses, AC corridors, DC routes, converters and land in the map CRS."""
    folder = grid_folder(target_year, case)
    excluded = set(pd.read_csv(folder / "excluded_countries.csv", sep=";")["source_country"].str.upper())
    buses = pd.read_csv(folder / "buses.csv", sep=";")
    buses = buses[~buses["country"].astype(str).str.upper().isin(excluded)]
    x, y = PROJECTION.transform(buses["lon"].to_numpy(), buses["lat"].to_numpy())
    position = dict(zip(buses["bus_id"].astype(str), zip(x, y)))

    lines = pd.read_csv(folder / "lines.csv", sep=";")
    ac = {(u, v): (position[u], position[v]) for u, v in zip(lines["u"], lines["v"])
          if u in position and v in position}

    links = pd.read_csv(folder / "links.csv", sep=";")
    dc = []
    for bus0, bus1, geometry in zip(links["bus0"], links["bus1"], links["geometry"]):
        if bus0 not in position or bus1 not in position:
            continue
        if isinstance(geometry, str) and geometry:
            lon, lat = np.asarray(wkt.loads(geometry).simplify(SIMPLIFY_DEG).coords).T
            dc.append(np.column_stack(PROJECTION.transform(lon, lat)))
        else:  # no route geometry: straight link
            dc.append(np.array([position[bus0], position[bus1]]))
    converters = pd.read_csv(folder / "converters.csv", sep=";")
    converter_paths = [np.array([position[bus0], position[bus1]])
                       for bus0, bus1 in zip(converters["bus0"], converters["bus1"])
                       if bus0 in position and bus1 in position]

    regions = gpd.read_file(regions_file(target_year, case))
    regions = regions[~regions["country"].astype(str).str.upper().isin(excluded)].copy()
    regions["geometry"] = regions.geometry.make_valid()
    regions = gpd.clip(regions, box(*LON_LAT_BOX))
    regions["geometry"] = regions.geometry.simplify(SIMPLIFY_DEG)
    regions = regions.to_crs(MAP_CRS)
    land = regions.geometry.make_valid().buffer(0).union_all()

    ac_flag = buses["dc"].astype(str).str.lower().isin(["f", "false", "0"])
    return {
        "position": position,
        "ac": ac,
        "dc": dc,
        "converters": converter_paths,
        "regions": regions,
        "land": gpd.GeoSeries([land], crs=MAP_CRS),
        "ac_buses": np.array([position[bus] for bus in buses.loc[ac_flag, "bus_id"].astype(str)]),
        "source": {"grid": str(folder), "regions": str(regions_file(target_year, case)),
                   "excluded_countries": sorted(excluded)},
    }
