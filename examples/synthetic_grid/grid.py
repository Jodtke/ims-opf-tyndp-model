"""Generate a fictional transmission system and hourly profiles from arithmetic rules.

The coordinates describe two invented mainland and island meshes in arbitrary
units. All locations, assets and time series are generated here. The same seed
and node count preserve bus and asset identifiers across the three snapshots.
Each AC rating is the total over its parallel circuits. The 380 kV AC branch
resistance and reactance are given in ohms for the whole corridor. Renewable
and branch maxima are installed-capacity ceilings, including initial capacity.

Relative to 2030, stipulated demand is 0.92 in 2025 and 1.12 in 2040.
Existing renewable capacity grows across snapshots. The thermal fleet and AC
grid persist. Controllable interconnectors enter service in 2025, 2030 and
2040. Larger cases distribute transfer capacity across several cables and
include long controllable corridors within each synchronous area.

At 128 and 256 buses, hourly system demand, installed thermal and renewable
MW, renewable build ceilings and DC transfer budgets are shared. The meshes
are two independently generated spatial resolutions, without a bus crosswalk.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np


# Three resource zones run across the first mesh and a fourth on the second.
# The zones split into more operating regions at higher resolutions.
REGIONS = ("R1", "R2", "R3", "R4")
DEMAND_FACTOR = {"R1": 0.82, "R2": 0.99, "R3": 1.38, "R4": 0.96}
THERMAL_SHARE = (0.28, 0.29, 0.30, 0.13)
RENEWABLE_SHARE = {"onwind": (0.47, 0.14, 0.08, 0.31),
                   "pv": (0.10, 0.32, 0.47, 0.11)}
DEMAND_GROWTH = {2025: 0.92, 2030: 1.00, 2040: 1.12}
RENEWABLE_GROWTH = {2025: 0.80, 2030: 1.00, 2040: 1.36}
REFERENCE_SIZE = 128


def _mesh(count, start, area, bands, rng):
    """Build a staggered mesh with cross-row ties and an internal long corridor."""
    mainland = area == "A"
    nrows = max(2, int(np.sqrt(count * 0.65)))
    row_sizes = np.full(nrows, count // nrows)
    row_sizes[:count % nrows] += 1
    origin_x, width, height = (0.0, 5.0, 3.2) if mainland else (6.1, 2.2, 2.1)
    x, y = [], []
    rows = []
    for r, size in enumerate(row_sizes):
        row_x = np.linspace(0.0, 1.0, size)
        row_x += (rng.uniform(-0.09, 0.09, size) + (r % 2) * 0.13) / (size - 1)
        row_y = (r + rng.uniform(-0.09, 0.09, size)) / (nrows - 1)
        begin = len(x)
        rows.append(list(range(begin, begin + size)))
        x.extend(origin_x + width * row_x)
        y.extend((0.0 if mainland else 0.6) + height * row_y)

    edges = set()

    def add_edge(i, j):
        edges.add(tuple(sorted((start + i, start + j))))

    for row in rows:
        for i, j in zip(row, row[1:]):
            add_edge(i, j)
    for lower, upper in zip(rows, rows[1:]):
        # Adjacent rows can have different lengths. Connect from both sides
        # so the shorter final row does not leave the outermost bus hanging.
        for row, adjacent in ((lower, upper), (upper, lower)):
            for i in row:
                add_edge(i, min(adjacent, key=lambda j: abs(x[i] - x[j])))
        for i, j in zip(lower[::3], upper[1::3]):
            add_edge(i, j)
    if count >= 8:
        add_edge(rows[0][0], rows[-1][len(rows[-1]) // 2])

    region = np.full(count, "R4", dtype="U2")
    if mainland:
        for label, indices in zip(REGIONS[:3], np.array_split(np.argsort(x), 3)):
            region[indices] = label
    row_band = np.repeat(np.arange(nrows) * bands // nrows, row_sizes)
    region_ids = [REGIONS.index(zone) * bands + band + 1 for zone, band in zip(region, row_band)]
    buses = [
        {"id": f"b{start + i:04d}", "area": area, "resource_zone": str(region[i]),
         "region": f"R{region_ids[i]:02d}" if bands > 1 else str(region[i]),
         "x": round(float(x[i]), 5), "y": round(float(y[i]), 5)}
        for i in range(count)
    ]
    return buses, edges


def _distance_km(first, second):
    # Schematic coordinates only. One unit corresponds to 110 fictional km.
    return round(110 * float(np.hypot(first["x"] - second["x"], first["y"] - second["y"])), 1)


def _sites(members, count, rng):
    """Assign at least one site to every region, then spread the remaining sites."""
    counts = [1] * len(members)
    for _ in range(count - len(members)):
        region = max(range(len(members)), key=lambda i: len(members[i]) / (counts[i] + 1))
        counts[region] += 1
    return [rng.choice(indices, n, replace=False).tolist() for indices, n in zip(members, counts)]


def _dc_links(buses, mainland_size, ac_edges, seed, year):
    """Commission a stable portfolio of controllable links over the three years."""
    nodes = len(buses)
    mainland = list(range(mainland_size))
    island = list(range(mainland_size, nodes))
    a_y = sorted(mainland, key=lambda i: buses[i]["y"])
    b_y = sorted(island, key=lambda i: buses[i]["y"])
    system_size = min(nodes, REFERENCE_SIZE)
    cross_area_mw = {2025: 2.8 * system_size, 2030: 1.5 * system_size, 2040: 1.9 * system_size}
    internal_mw = {2025: 2.1 * system_size, 2030: 1.1 * system_size, 2040: 1.5 * system_size}
    # The first route of each cohort is shared by all sizes. Use a separate
    # random stream for optional routes so thermal and renewable sites stay fixed.
    routes = [(2025, a_y[0], b_y[0], 1.5), (2030, a_y[-1], b_y[-1], 1.5),
              (2040, a_y[len(a_y) // 2], b_y[len(b_y) // 2], 1.5)]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 301]))
    used = ac_edges | {tuple(sorted((i, j))) for _, i, j, _ in routes}
    build_years = (2025, 2030, 2025, 2040, 2030, 2025, 2040)
    extra_count = min(32, max(0, (nodes - 32) // 7))
    for k in range(extra_count):
        if k % 4 == 0:
            left, right = mainland, island
        else:
            area = island if k % 5 == 0 else mainland
            axis = "x" if k % 2 else "y"
            ordered = sorted(area, key=lambda i: buses[i][axis])
            size = max(2, len(area) // 4)
            left, right = ordered[:size], ordered[-size:]
        pairs = [(i, j) for i in left for j in right if tuple(sorted((i, j))) not in used]
        i, j = pairs[rng.integers(len(pairs))]
        routes.append((build_years[k % len(build_years)], i, j, rng.uniform(0.65, 1.15)))
        used.add(tuple(sorted((i, j))))

    # Adding parallel transfer paths does not remove the inter-area bottleneck.
    # Split each commissioning cohort's fixed MW budget among its AC-area ties.
    weights = {}
    for date, i, j, w in routes:
        group = (date, buses[i]["area"] != buses[j]["area"])
        weights[group] = weights.get(group, 0.0) + w
    links = []
    for k, (commissioned, i, j, weight) in enumerate(routes):
        if year < commissioned:
            continue
        a, b = buses[i], buses[j]
        cross = a["area"] != b["area"]
        budget = cross_area_mw if cross else internal_mw
        mw = round(float(budget[commissioned] * weight / weights[commissioned, cross]), 3)
        links.append({"id": f"dc{k:02d}", "bus0": a["id"], "bus1": b["id"], "mw": mw,
                      "max_mw": round(mw * 2, 3), "length_km": _distance_km(a, b),
                      "commission_year": commissioned})
    return links


def build_grid(nodes: int, seed: int = 17, year: int = 2030) -> dict:
    """Return JSON-serializable bus, AC/DC, thermal and renewable records.

    The small cases are intended for interactive solves. The same construction
    supports 128 or 256 nodes without changing the schema.
    """
    if isinstance(nodes, bool) or not isinstance(nodes, Integral) or nodes < 12:
        raise ValueError("nodes must be an integer of at least 12")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(year, Integral) or year not in DEMAND_GROWTH:
        raise ValueError("year must be 2025, 2030 or 2040")
    nodes, seed, year = int(nodes), int(seed), int(year)
    system_size = min(nodes, REFERENCE_SIZE)
    rng = np.random.default_rng(seed)
    island_size = max(4, nodes // 4)
    mainland_size = nodes - island_size
    # Each resource zone splits along complete mesh rows to keep the regional
    # AC subgraphs contiguous. k128 and k256 have 12 and 20 operating regions.
    bands = min(5, max(1, nodes // 40))
    mainland, mainland_edges = _mesh(mainland_size, 0, "A", bands, rng)
    island, island_edges = _mesh(island_size, mainland_size, "B", bands, rng)
    buses = mainland + island
    demand = np.array([DEMAND_FACTOR[b["resource_zone"]] * rng.uniform(0.62, 1.40) for b in buses])
    base_mw = 35.0 * system_size * DEMAND_GROWTH[year]
    demand *= base_mw / demand.sum()
    for bus, base in zip(buses, demand):
        bus["base_load_mw"] = round(float(base), 3)
        bus["peak_shift_hours"] = round(float(rng.uniform(-0.9, 0.9)), 3)

    members = []
    zone_of_region = []
    zone_fractions = []
    for z, label in enumerate(REGIONS):
        indices = [i for i, bus in enumerate(buses) if bus["resource_zone"] == label]
        indices.sort(key=lambda i: (buses[i]["y"], buses[i]["x"]))
        for region in sorted({buses[i]["region"] for i in indices}):
            part = [i for i in indices if buses[i]["region"] == region]
            members.append(part)
            zone_of_region.append(z)
            zone_fractions.append(len(part) / len(indices))

    lines = []
    # The number of branches crossing a mesh section grows like sqrt(nodes).
    # Ratings scale with system demand per crossing.
    scale = (system_size / 16.0) / np.sqrt(nodes / 16.0)
    for k, (i, j) in enumerate(sorted(mainland_edges | island_edges)):
        a, b = buses[i], buses[j]
        # Interregional corridors are intentionally more constrained.
        border = a["region"] != b["region"]
        circuits = 1 if border else int(rng.choice([1, 2, 3], p=[0.60, 0.32, 0.08]))
        rating = round(float(scale * circuits * rng.uniform(22, 39) * (0.84 if border else 1.15)), 1)
        length_km = _distance_km(a, b)
        lines.append({"id": f"ac{k:04d}", "bus0": a["id"], "bus1": b["id"], "mw": rating,
                      "max_mw": round(rating * (2.6 if border else 1.65), 1), "circuits": circuits,
                      "length_km": length_km, "v_kv": 380.0, "r_ohm": 0.03 * length_km / circuits,
                      "x_ohm": 0.30 * length_km / circuits})

    links = _dc_links(buses, mainland_size, mainland_edges | island_edges, seed, year)

    thermal = []
    thermal_sites = _sites(members, min(26, max(9, round(1.6 * np.sqrt(nodes)) + 3)), rng)
    for r, sites in enumerate(thermal_sites):
        weights = rng.uniform(0.78, 1.22, len(sites))
        regional_mw = 47 * system_size * THERMAL_SHARE[zone_of_region[r]] * zone_fractions[r]
        capacities = regional_mw * weights / weights.sum()
        for i, mw in zip(sites, capacities):
            # The fleet spans three distinct dispatch-cost bands.
            cost = (36.0, 68.0, 99.0)[len(thermal) % 3] + rng.uniform(-4, 4)
            thermal.append({"id": f"g{len(thermal):03d}", "bus": buses[i]["id"],
                            "mw": round(float(mw), 3), "cost": round(float(cost), 2)})

    renewables = []
    sites_per_kind = max(5, len(members), round(np.sqrt(nodes)))
    for kind, initial_mw_per_bus in (("pv", 11.0), ("onwind", 14.0)):
        for r, sites in enumerate(_sites(members, sites_per_kind, rng)):
            weights = rng.uniform(0.7, 1.3, len(sites))
            peak = system_size * initial_mw_per_bus * RENEWABLE_SHARE[kind][zone_of_region[r]] * zone_fractions[r]
            baseline = peak * weights / weights.sum()
            for i, mw in zip(sites, baseline):
                renewables.append({"id": f"{kind}{i:04d}", "bus": buses[i]["id"], "kind": kind,
                                   "mw": round(float(mw) * RENEWABLE_GROWTH[year], 3),
                                   "max_mw": round(float(mw) * 5.0, 3)})

    return {"seed": seed, "year": year, "system_base_load_mw": base_mw,
            "buses": buses, "lines": lines, "links": links,
            "thermal": thermal, "renewables": renewables}


def profiles(grid: dict, week: int, hour: int) -> tuple[np.ndarray, np.ndarray]:
    """Return demand (MW) by bus and capacity factor by renewable site.

    Week and hour are zero-based, within a 52-week year and 168-hour week.
    A common weather wave links the sites, with spatial phase shifts and a
    shorter regional wave. Load has two daily peaks and a weekend reduction.
    """
    if not isinstance(week, Integral) or not 0 <= week < 52:
        raise ValueError("week must be an integer from 0 to 51")
    if not isinstance(hour, Integral) or not 0 <= hour < 168:
        raise ValueError("hour must be an integer from 0 to 167")
    buses = grid["buses"]
    x = np.array([b["x"] for b in buses])
    y = np.array([b["y"] for b in buses])
    base = np.array([b["base_load_mw"] for b in buses])
    delay = np.array([b["peak_shift_hours"] for b in buses])
    tick = int(week) * 168 + int(hour)
    tod = tick % 24 + 0.5
    winter = np.cos(2 * np.pi * (tick / 24 - 8.0) / 364)
    phase = (grid["seed"] % 347) * 2 * np.pi / 347
    weather = np.cos(2 * np.pi * tick / 153 + phase + 0.19 * x)
    local = np.sin(2 * np.pi * tick / 89 - 0.36 * y + 0.27 * x - phase)
    morning = np.exp(-0.5 * ((tod - 8 - delay) / 2.05) ** 2)
    evening = np.exp(-0.5 * ((tod - 18.5 - delay) / 2.7) ** 2)
    weekly = 0.91 if hour // 24 >= 5 else 1.0
    load = base * (0.82 + 0.16 * morning + 0.32 * evening) * weekly
    load *= 1 + winter * (0.15 + 0.017 * y) - 0.020 * weather
    if len(buses) >= REFERENCE_SIZE:
        # Spatial profiles allocate one common, independently specified system
        # trace to the two resolutions, including at the winter evening peak.
        am = np.exp(-0.5 * ((tod - 8) / 2.05) ** 2)
        pm = np.exp(-0.5 * ((tod - 18.5) / 2.7) ** 2)
        synoptic = np.cos(2 * np.pi * tick / 153 + phase + 0.7)
        total = grid["system_base_load_mw"] * weekly * (0.82 + 0.16 * am + 0.32 * pm)
        load *= total * (1 + 0.18 * winter - 0.02 * synoptic) / load.sum()

    daylight = 12 - winter * (2.4 + 0.24 * y)
    solar_hour = tod + (x - 4) * 0.10
    solar_angle = np.pi * (0.5 + (solar_hour - 12.0) / daylight)
    sun = np.maximum(0.0, np.sin(solar_angle))
    cloud = 0.82 - 0.11 * weather - 0.06 * local
    solar = np.clip(sun * cloud * (0.78 - 0.18 * winter), 0, 1)
    wind = np.clip(0.34 + 0.085 * winter + 0.17 * weather + 0.095 * local + 0.017 * y, 0.015, 0.93)
    index = {bus["id"]: i for i, bus in enumerate(buses)}
    cf = np.array([(solar if site["kind"] == "pv" else wind)[index[site["bus"]]]
                   for site in grid["renewables"]], dtype=float)
    return load, cf
