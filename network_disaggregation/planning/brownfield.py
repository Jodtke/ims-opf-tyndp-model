"""Existing capacity of the planned carriers in a target year.

Plants come from the raw plant list with build years. Retirement follows
``add_existing_baseyear`` of PyPSA-Eur: a missing ``DateOut`` becomes
``DateIn + lifetime - 1``, and a plant survives a target year when ``DateOut``
is not earlier. Plants commissioned after the base year belong to the TYNDP
additions and are not brownfield. Plants without ``DateIn`` count as built in
the base year and are flagged.
"""

# Method and data references
# - gotzens2019: Gotzens et al. (2019), powerplantmatching; existing plants and
#   lifetimes.
# - horsch2018a: Hoersch et al. (2018), PyPSA-Eur; add_existing_baseyear logic.

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from planning.common import read_table

RES_TECHNOLOGIES = ("pv", "onwind", "offwind")


def classify_plants(plants: pd.DataFrame, carrier_rules: dict[str, dict]) -> pd.Series:
    """Planning carrier of every plant ('' if not planned)."""
    fuel = plants["Fueltype"].astype(str).str.strip()
    technology = plants["Technology"].fillna("").astype(str).str.strip()
    carrier = pd.Series("", index=plants.index, dtype=object)
    for name, rule in carrier_rules.items():
        mask = fuel.isin(rule.get("Fueltype", [])) & carrier.eq("")
        if "Technology" in rule:
            mask &= technology.isin(rule["Technology"])
        if "exclude_Technology" in rule:
            mask &= ~technology.isin(rule["exclude_Technology"])
        carrier[mask] = name
    return carrier


def surviving_plants(
    plants: pd.DataFrame,
    *,
    carrier_rules: dict[str, dict],
    lifetimes: dict[str, float],
    base_year: int,
    target_year: int,
) -> pd.DataFrame:
    """Planned-carrier plants that exist in the base year and survive to the target year."""
    frame = plants.copy()
    frame["carrier"] = classify_plants(frame, carrier_rules)
    frame = frame[frame["carrier"].ne("")].copy()
    frame["Capacity"] = pd.to_numeric(frame["Capacity"], errors="coerce").fillna(0.0)
    date_in = pd.to_numeric(frame["DateIn"], errors="coerce")
    frame["date_in_imputed"] = date_in.isna()
    frame["date_in"] = date_in.fillna(base_year)
    lifetime = frame["carrier"].map(lifetimes).astype(float)
    date_out = pd.to_numeric(frame["DateOut"], errors="coerce")
    frame["date_out"] = date_out.fillna(frame["date_in"] + lifetime - 1.0)
    frame = frame[(frame["date_in"] <= base_year) & (frame["date_out"] >= target_year) & (frame["Capacity"] > 0)]
    return frame.reset_index(drop=True)


def read_raw_plants(path) -> pd.DataFrame:
    """Read only identity, location, vintage and capacity columns needed for stock."""
    usecols = ["id", "Fueltype", "Technology", "Capacity", "DateIn", "DateOut", "lat", "lon", "assigned_bus"]
    plants = read_table(path, usecols=lambda column: column in usecols)
    plants["assigned_bus"] = plants["assigned_bus"].astype(str)
    return plants


def attach_reduced_bus(plants: pd.DataFrame, bus_map: pd.DataFrame) -> pd.DataFrame:
    """Map raw buses to the reduced network; plants outside the network are dropped."""
    mapping = bus_map.assign(bus_id=bus_map["bus_id"].astype(str)).set_index("bus_id")["bus_id_red"].astype(str)
    out = plants.copy()
    out["bus_id"] = out["assigned_bus"].map(mapping)
    return out.dropna(subset=["bus_id"]).reset_index(drop=True)


def place_res_plants_in_cells(plants: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """Existing RES capacity per cell: nearest cell of the same technology and bus.

    Plants of a bus without cells of their technology use the nearest cell of
    that technology in the same model country, then anywhere.
    """
    rows = []
    for technology in RES_TECHNOLOGIES:
        tech_cells = cells[cells["technology"].eq(technology)].reset_index(drop=True)
        tech_plants = plants[plants["carrier"].eq(technology)].dropna(subset=["lat", "lon"])
        if tech_cells.empty or tech_plants.empty:
            continue
        cell_xy = _planar(tech_cells["lat"], tech_cells["lon"])
        assigned = np.full(len(tech_plants), -1, dtype=int)
        plant_xy = _planar(tech_plants["lat"], tech_plants["lon"])
        for scope_column in ("bus_id", "model_country", None):
            pending = np.flatnonzero(assigned < 0)
            if len(pending) == 0:
                break
            if scope_column is None:
                _, nearest = cKDTree(cell_xy).query(plant_xy[pending])
                assigned[pending] = nearest
                continue
            plant_scope = tech_plants[scope_column].to_numpy()[pending]
            for scope in np.unique(plant_scope):
                candidates = np.flatnonzero(tech_cells[scope_column].to_numpy() == scope)
                if len(candidates) == 0:
                    continue
                members = pending[plant_scope == scope]
                _, nearest = cKDTree(cell_xy[candidates]).query(plant_xy[members])
                assigned[members] = candidates[nearest]
        capacity = np.bincount(assigned, weights=tech_plants["Capacity"].to_numpy(float), minlength=len(tech_cells))
        rows.append(pd.DataFrame({"cell_id": tech_cells["cell_id"], "existing_mw": capacity}))
    if not rows:
        return pd.DataFrame(columns=["cell_id", "existing_mw"])
    out = pd.concat(rows, ignore_index=True)
    return out[out["existing_mw"] > 0.0].reset_index(drop=True)


def _planar(lat, lon) -> np.ndarray:
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    return np.column_stack([lat * 111.2, lon * 111.2 * np.cos(np.radians(lat))])
