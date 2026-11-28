"""Model Corsica/SACOI and reserve separate AC nodes for configured islands.

Geographic bounds identify candidates; actual AC connectivity decides whether
they can be represented as HVDC-only islands. Country labels are preserved.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

CORSICA_AC = "equivalent/corsica-lucciana-ac"
LUCCIANA_DC = "way/136594238"
SARDINIA_DC = "way/136762727"
TUSCANY_DC = "way/136789074"
SARDINIA_AC = "way/1156702013-380"
SACOI_LINKS = ("relation/3391794-200-DC", "relation/9982798-200-DC")


def corsica_mask(frame, lon="lon", lat="lat"):
    """Locate Corsican assets before any mainland bus aggregation."""
    x, y = pd.to_numeric(frame[lon], errors="coerce"), pd.to_numeric(frame[lat], errors="coerce")
    return x.between(8.4, 9.7) & y.between(41.3, 43.1)


def add_corsica(buses, lines, links, converters, *, target_year, options):
    """Add the missing AC endpoint while preserving SACOI's shared DC terminals.

    Line ratings cannot substitute for the separate Lucciana converter limit.
    SARCO is included only with explicit parameters, or deliberately omitted.
    """
    if not options.get("enabled", False):
        return buses, lines, links, converters
    b, ac, dc, cv = buses.copy(), lines.copy(), links.copy(), converters.copy()
    if CORSICA_AC in set(b.bus_id.astype(str)):
        raise ValueError("Corsica equivalent is already present; refusing duplicate augmentation")
    missing = {LUCCIANA_DC, SARDINIA_DC, TUSCANY_DC, SARDINIA_AC} - set(b.bus_id.astype(str))
    if missing or set(SACOI_LINKS) - set(dc.link_id.astype(str)):
        raise ValueError(f"SACOI source topology is incomplete: missing buses {sorted(missing)} or links")
    schedules = options.get(
        "capacity_schedule",
        [
            {"from_year": 2025, "sacoi_mw": 300.0, "corsica_mw": 50.0},
            {"from_year": 2030, "sacoi_mw": 400.0, "corsica_mw": 100.0},
        ],
    )
    eligible = [item for item in schedules if int(item["from_year"]) <= int(target_year)]
    if not eligible:
        raise ValueError(f"No SACOI capacity assumptions configured for {target_year}")
    schedule = max(eligible, key=lambda item: int(item["from_year"]))
    capacity, corsica_capacity = float(schedule["sacoi_mw"]), float(schedule["corsica_mw"])
    if not 0 < corsica_capacity <= capacity or not np.isfinite(capacity):
        raise ValueError("Invalid SACOI terminal capacities")
    source = b.loc[b.bus_id.astype(str).eq(LUCCIANA_DC)].iloc[0]
    row = {
        "bus_id": CORSICA_AC,
        "voltage": 380.0,
        "dc": "f",
        "country": "FR",
        "x": source["x"],
        "y": source["y"],
        "symbol": "substation",
        "under_construction": "f",
        "tags": "Corsica AC equivalent; FR15",
        "geometry": f"POINT ({source['x']} {source['y']})",
        "market_node": "FR15",
    }
    b = pd.concat([b, pd.DataFrame([row])], ignore_index=True)
    dc.loc[dc.link_id.astype(str).isin(SACOI_LINKS), "p_nom"] = capacity
    cv.loc[cv.converter_id.astype(str).isin(["conv-way/136762727", "conv-way/136789074"]), "p_nom"] = capacity
    cv = pd.concat(
        [
            cv,
            pd.DataFrame(
                [
                    {
                        "converter_id": "conv-corsica-lucciana",
                        "bus0": LUCCIANA_DC,
                        "bus1": CORSICA_AC,
                        "p_nom": corsica_capacity,
                        "voltage": 200.0,
                        "under_construction": "f",
                        "grid_source": "corsica_equivalent",
                        "tags": "Shared Corsica SACOI terminal limit",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    sarco = options.get("sarco", {})
    if sarco.get("enabled", False):
        required = {"r_ohm", "x_ohm", "s_nom_mva", "length_km", "voltage_kv", "source"}
        if required - set(sarco):
            raise ValueError(f"SARCO requires documented parameters: {sorted(required - set(sarco))}")
        if any(
            not np.isfinite(float(sarco[k])) or float(sarco[k]) <= 0
            for k in ["x_ohm", "s_nom_mva", "length_km", "voltage_kv"]
        ):
            raise ValueError("SARCO parameters must be finite and positive")
        if not np.isfinite(float(sarco["r_ohm"])) or float(sarco["r_ohm"]) < 0 or not str(sarco["source"]).strip():
            raise ValueError("SARCO requires nonnegative resistance and a nonempty parameter source")
        factor = (380.0 / float(sarco["voltage_kv"])) ** 2
        sarco_frame = pd.DataFrame(
            [
                {
                    "line_id": "equivalent/sarco",
                    "bus0": CORSICA_AC,
                    "bus1": SARDINIA_AC,
                    "voltage": 380.0,
                    "circuits": 1.0,
                    "r": float(sarco["r_ohm"]) * factor,
                    "x": float(sarco["x_ohm"]) * factor,
                    "b": 0.0,
                    "s_nom": float(sarco["s_nom_mva"]),
                    "length": float(sarco["length_km"]) * 1000.0,
                    "underground": "t",
                    "under_construction": "f",
                    "grid_source": "corsica_equivalent",
                    "tags": str(sarco["source"]),
                }
            ]
        )
        ac = (
            pd.concat([ac, sarco_frame], ignore_index=True)
            if not ac.empty
            else sarco_frame.reindex(columns=ac.columns.union(sarco_frame.columns, sort=False))
        )
    elif not options.get("allow_sacoi_only", False):
        raise ValueError(
            "Corsica requires SARCO parameters or allow_sacoi_only for a documented omission of the SARCO AC connection"
        )
    return b, ac, dc, cv


def enforce_corsica_plant_assignment(plants, buses):
    """Correct original plant-to-bus mappings and annotate their FR15 zone."""
    if CORSICA_AC not in set(buses.bus_id.astype(str)):
        return plants
    p = plants.copy()
    lon = "lon" if "lon" in p else "Longitude"
    lat = "lat" if "lat" in p else "Latitude"
    if lon not in p or lat not in p:
        raise ValueError("Corsica plant assignment requires geographic coordinates")
    mask = corsica_mask(p, lon, lat)
    p.loc[mask, "assigned_bus"] = CORSICA_AC
    p.loc[mask, "market_node"] = "FR15"
    # Recompute distance instead of retaining an obsolete mainland assignment.
    if "dist_km" in p:
        from sklearn.metrics.pairwise import haversine_distances

        bus = buses.loc[buses.bus_id.eq(CORSICA_AC)].iloc[0]
        p.loc[mask, "dist_km"] = (
            haversine_distances(
                np.deg2rad(p.loc[mask, [lat, lon]].to_numpy(float)), np.deg2rad([[bus.y, bus.x]])
            ).ravel()
            * 6371.0
        )
    return p


DEFAULT_REGIONS = {
    "MALLORCA": {"country": "ES", "bbox": [1.0, 38.5, 4.5, 40.5]},
    "SARDINIA": {"country": "IT", "bbox": [8.0, 38.8, 10.0, 41.4]},
    "CORSICA": {"country": "FR", "bbox": [8.4, 41.3, 9.7, 43.1]},
}


def island_regions(options):
    """Validate configured island bounds independently of a particular grid."""
    if not options.get("enabled", False):
        return {}
    regions = options.get("regions", DEFAULT_REGIONS)
    if not regions:
        raise ValueError("fixed_islands requires at least one region")
    for name, region in regions.items():
        bbox = np.asarray(region["bbox"], dtype=float)
        if not str(name).replace("_", "").isalnum() or not str(region["country"]).strip():
            raise ValueError("Island names and source countries must be nonempty identifiers")
        if bbox.shape != (4,) or not np.isfinite(bbox).all() or bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            raise ValueError(f"Invalid island bounding box: {name}")
    return regions


def mark_fixed_islands(buses, lines, transformers, options):
    """Select configured islands geographically and validate their AC topology.

    DC nodes receive area metadata, but are never part of the single AC node.
    A new AC bridge makes this assumption invalid and must not be ignored.
    """
    out = buses.copy()
    out["fixed_island"] = ""
    ac_ids = set(out.loc[~out.dc_bool, "bus_id"].astype(str))
    graph = nx.Graph()
    graph.add_nodes_from(ac_ids)
    for edges in (lines, transformers):
        graph.add_edges_from(
            (str(row.bus0), str(row.bus1))
            for row in edges.itertuples()
            if str(row.bus0) in ac_ids and str(row.bus1) in ac_ids
        )
    for name, region in island_regions(options).items():
        x0, y0, x1, y1 = region["bbox"]
        mask = (
            out.country.astype(str).str.upper().eq(region["country"])
            & out.lon.between(x0, x1)
            & out.lat.between(y0, y1)
        )
        if out.loc[mask, "fixed_island"].ne("").any():
            raise ValueError(f"Overlapping fixed island regions: {name}")
        members = set(out.loc[mask & ~out.dc_bool, "bus_id"].astype(str))
        if members:
            if any(neighbor not in members for bus in members for neighbor in graph.neighbors(bus)):
                raise ValueError(
                    f"Fixed island {name} has an AC connection outside its region; cannot collapse as an HVDC-only island"
                )
            if not nx.is_connected(graph.subgraph(members)):
                raise ValueError(f"Fixed island {name} contains disconnected AC components; define separate regions")
        out.loc[mask, "fixed_island"] = str(name)
    return out


def exclude_island_weather_cells(x, y, countries, regions):
    """Do not allocate island weather cells to mainland clustering features."""
    xx, yy = np.meshgrid(x, y)
    out = np.asarray(countries, dtype=object).copy()
    for region in regions.values():
        x0, y0, x1, y1 = region["bbox"]
        source = np.isin(out, [region["country"], "FR15"] if region["country"] == "FR" else [region["country"]])
        mask = source & (xx.ravel() >= x0) & (xx.ravel() <= x1) & (yy.ravel() >= y0) & (yy.ravel() <= y1)
        out[mask] = ""
    return out
