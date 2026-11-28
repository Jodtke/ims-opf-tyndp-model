"""Resolve Danish synchronous areas from physical AC connectivity."""

from __future__ import annotations

import networkx as nx
import pandas as pd


def resolve_danish_ac_areas(
    buses: pd.DataFrame,
    area: pd.Series,
    *,
    country: pd.Series,
    lines: pd.DataFrame | None,
    transformers: pd.DataFrame | None,
    explicit_bus_ids: set[str],
) -> pd.Series:
    """Assign each Danish AC component from its non-Danish or explicit anchors.

    Offshore nodes can lie east of a geographic DK1/DK2 boundary while remaining
    synchronously connected to Jutland. HVDC links and converter connections
    must never be passed as lines/transformers. DC buses are excluded even when
    a source line table contains DC branches. Unanchored or contradictory
    components need a corrected source topology or an explicit assignment.
    """
    if "dc_bool" in buses:
        dc = buses["dc_bool"].astype(str).str.lower().isin(["t", "true", "1", "yes", "y"])
    elif "dc" in buses:
        dc = buses["dc"].astype(str).str.lower().isin(["t", "true", "1", "yes", "y"])
    else:
        dc = pd.Series(False, index=buses.index)
    ids = buses["bus_id"].astype(str)
    danish = set(ids.loc[country.eq("DK") & ~dc])
    if not danish:
        return area.copy()
    if ids.duplicated().any():
        raise ValueError("Synchronous-area assignment requires unique bus IDs")

    ac_ids = set(ids.loc[~dc])
    all_ids = set(ids)
    graph = nx.Graph()
    graph.add_nodes_from(sorted(danish))
    for name, edges in (("lines", lines), ("transformers", transformers)):
        if edges is None or edges.empty:
            continue
        if not {"bus0", "bus1"}.issubset(edges.columns):
            raise ValueError(f"Danish AC assignment: {name} requires bus0 and bus1")
        for left, right in edges[["bus0", "bus1"]].astype(str).itertuples(index=False, name=None):
            if left not in danish and right not in danish:
                continue
            if left not in all_ids or right not in all_ids:
                raise ValueError(f"Danish AC assignment: unknown endpoint in {name}: {left}, {right}")
            if left in ac_ids and right in ac_ids:
                graph.add_edge(left, right)

    by_id = pd.Series(area.to_numpy(), index=ids)
    result = area.copy()
    for component in nx.connected_components(graph):
        members = danish.intersection(component)
        anchors = (component - danish) | (component & explicit_bus_ids)
        anchored_areas = {str(by_id.loc[bus]) for bus in anchors}
        if len(anchored_areas) != 1:
            reason = "unanchored" if not anchored_areas else "conflicting anchors"
            raise ValueError(
                f"Danish AC synchronous-area component is {reason}: "
                f"buses={sorted(members)}, anchor_areas={sorted(anchored_areas)}. "
                "Provide AC lines/transformers and resolve the topology or explicit area assignments."
            )
        result.loc[ids.isin(members)] = next(iter(anchored_areas))
    return result
