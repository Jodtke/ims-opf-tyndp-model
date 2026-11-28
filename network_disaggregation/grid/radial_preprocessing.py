"""Recursive radial contraction with explicit boundaries and an audit trail."""

# Method and data references
# - dorfler2013: Doerfler and Bullo (2013), Kron reduction of graphs; the radial
#   contraction here is topological and not a Kron reduction.

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd


def contract_radial(buses, lines, links, converters, transformers, plants, busmap, options):
    """Contract one-neighbour AC buses, counting parallel branches only once.

    This is a topology approximation, not Kron reduction: internal branch limits
    disappear. Their original data and destination are exported for auditing.
    With injection_bounds_mw only provably nonbinding stubs are eligible.
    """
    if not options.get("enabled", False):
        return buses, lines, links, converters, transformers, plants, busmap, pd.DataFrame()
    if not options.get("accept_internal_limit_removal", False) and not options.get("injection_bounds_mw"):
        raise ValueError(
            "Radial preprocessing needs injection_bounds_mw or explicit accept_internal_limit_removal: true"
        )
    b = buses.copy().set_index("bus_id", drop=False)
    ids = b.index.astype(str)
    b.index = ids
    graph = nx.Graph()
    graph.add_nodes_from(b.index[~b.dc_bool.astype(bool)])
    for edges in (lines, transformers):
        for row in edges.itertuples(index=False):
            u, v = str(row.bus0), str(row.bus1)
            if u != v and u in graph and v in graph:
                capacity = float(getattr(row, "s_nom", np.nan)) * float(getattr(row, "circuits", 1.0))
                previous = graph.get_edge_data(u, v, {}).get("capacity", 0.0)
                graph.add_edge(u, v, capacity=previous + capacity)
    protected = set(map(str, options.get("protected_bus_ids", [])))
    for edges in (links, converters):
        if not edges.empty:
            protected.update(edges.bus0.astype(str))
            protected.update(edges.bus1.astype(str))
    protected.update(b.index[b.bus_id.astype(str).str.contains("corsica", case=False)])
    mapping = {bus: bus for bus in ids}
    bounds = options.get("injection_bounds_mw", {})
    bounds = {str(key): float(value) for key, value in bounds.items()}
    if any(not np.isfinite(value) or value < 0 for value in bounds.values()):
        raise ValueError("Injection bounds must be finite and nonnegative")
    audit = []
    allowed_boundary_columns = {"sync_area", "sub_network"}
    requested_boundary_columns = options.get("boundary_columns", ["sync_area", "sub_network"])
    if not isinstance(requested_boundary_columns, list) or set(requested_boundary_columns) - allowed_boundary_columns:
        raise ValueError("boundary_columns may contain only sync_area and sub_network")
    boundary_columns = [column for column in requested_boundary_columns if column in b]
    while True:
        changed = False
        for source in sorted(list(graph.nodes)):
            if source not in graph or source in protected or graph.degree(source) != 1:
                continue
            target = next(iter(graph.neighbors(source)))
            # A pure two-node component keeps one deterministic anchor.
            if graph.degree(target) == 1 and target not in protected and source < target:
                continue
            if any(str(b.at[source, col]) != str(b.at[target, col]) for col in boundary_columns):
                continue
            capacity = graph[source][target]["capacity"]
            if bounds and (source not in bounds or not np.isfinite(capacity) or bounds[source] > capacity):
                continue
            audit.append(
                {
                    "removed_bus": source,
                    "receiving_bus": target,
                    "removed_capacity_mw": capacity,
                    "limit_policy": "bounded_injection" if bounds else "accepted_topology_approximation",
                }
            )
            for col in options.get("sum_bus_columns", ["load_mw", "p_set", "generation_mw"]):
                if col in b:
                    b.at[target, col] = pd.to_numeric(b.loc[[source, target], col], errors="raise").sum()
            if "n_buses_merged" in b:
                b.at[target, "n_buses_merged"] += b.at[source, "n_buses_merged"]
            if bounds:
                bounds[target] = bounds.get(target, np.inf) + bounds[source]
            for original, current in mapping.items():
                if current == source:
                    mapping[original] = target
            graph.remove_node(source)
            b = b.drop(index=source)
            changed = True
        if not changed:
            break

    def remap(edges):
        result = edges.copy()
        if not result.empty:
            for col in ("bus0", "bus1"):
                result[col] = result[col].astype(str).map(lambda value: mapping.get(value, value))
            result = result.loc[result.bus0 != result.bus1].reset_index(drop=True)
        return result

    p = plants.copy()
    if "assigned_bus_380" in p:
        p["assigned_bus_380"] = p.assigned_bus_380.astype(str).map(lambda value: mapping.get(value, value))
    mapped = busmap.astype(str).map(lambda value: mapping.get(value, value))
    audit = pd.DataFrame(audit, columns=["removed_bus", "receiving_bus", "removed_capacity_mw", "limit_policy"])
    if not audit.empty:
        audit["final_bus"] = audit.receiving_bus.map(mapping)
    return (
        b.reset_index(drop=True),
        remap(lines),
        remap(links),
        remap(converters),
        remap(transformers),
        p,
        mapped,
        audit,
    )
