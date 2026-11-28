"""Describe incumbent regionalisation changes without changing optimisation.

A small global cost gap does not by itself guarantee a unique spatial build-out.
These reports compare successive best solutions at bus/connection level and
against the first incumbent. They are diagnostics, not another stopping rule.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def capacity_table(template, point):
    """Restore solver capacities to asset rows in MW, MWh and MWs.

    Storage energy follows the fixed energy-to-power ratio; AC/HVDC locations
    retain both endpoints. Canonical investment-family order must match the
    template so that an archived point retains its geographic interpretation.
    """
    from planning.benders import CAPACITY_FAMILIES
    x = template.x
    frames = {"P_res": x.res, "P_gas": x.thermal[x.thermal.planned.astype(bool)],
              "P_bess": x.bess, "S_line": x.lines, "P_link": x.links,
              "P_el": x.electrolyser_buses, "SI": x.areas}
    identifiers = {"P_res": "res_id", "P_gas": "gen_id", "P_bess": "bess_id",
                   "S_line": "line_id", "P_link": "link_id", "SI": "area"}
    technologies = {"P_bess": "bess", "S_line": "ac_line", "P_link": "hvdc_link",
                    "P_el": "electrolyser", "SI": "inertia"}
    countries = dict(zip(x.buses.bus_id.astype(str), x.buses.country.astype(str)))
    rows, offset = [], 0
    point = np.asarray(point, float)
    for family in CAPACITY_FAMILIES:
        section = template.slices[family]
        size = section.stop - section.start
        frame = frames[family]
        if not size:
            continue
        if len(frame) != size:
            raise ValueError(f"Spatial capacity layout mismatch: {family}")
        values = point[offset:offset + size] * template.scaling.column_factor(family)
        offset += size
        for index, (_, row) in enumerate(frame.iterrows()):
            bus = str(row.get("bus_id", row.get("bus0", row.get("area", ""))))
            bus1 = str(row.get("bus1", ""))
            technology = str(row.get("technology", row.get("carrier", technologies.get(family, family))))
            country = str(row.get("model_country", row.get("country", countries.get(bus, ""))))
            asset = str(row.get(identifiers.get(family, ""), f"{country}|{bus}|{index}"))
            record = {"family": family, "asset_id": asset, "technology": technology,
                      "country": country, "bus_id": bus, "bus1": bus1,
                      "location": bus + ("->" + bus1 if bus1 else ""),
                      "value": float(values[index]), "unit": "MWs" if family == "SI" else "MW"}
            rows.append(record)
            if family == "P_bess":
                rows.append(dict(record, family="E_bess", unit="MWh",
                                 value=float(values[index]) * float(row.max_hours)))
    if offset != len(point):
        raise ValueError("Spatial point does not match capacity vector")
    return pd.DataFrame(rows)


def compare_capacities(previous, current):
    """Compare technology totals and location changes in their physical units.

    Half the L1 difference is reported as relocated capacity only when totals
    agree: moving one MW contributes one MW at its old and its new location.
    """
    keys = ["family", "technology", "unit", "country", "location"]
    left = previous.groupby(keys, dropna=False).value.sum()
    right = current.groupby(keys, dropna=False).value.sum()
    aligned = pd.concat([left.rename("before"), right.rename("after")], axis=1).fillna(0.).reset_index()
    rows = []
    for (family, technology, unit), group in aligned.groupby(keys[:3], dropna=False):
        delta = group.after.to_numpy() - group.before.to_numpy()
        before, after = float(group.before.sum()), float(group.after.sum())
        l1 = float(np.abs(delta).sum())
        same_total = np.isclose(before, after, rtol=1e-8, atol=1e-3)
        rows.append({"family": family, "technology": technology, "unit": unit,
                     "total_before": before, "total_after": after,
                     "absolute_l1_change": l1, "relative_l1_change": l1 / max(abs(before), 1.),
                     "maximum_location_change": float(np.abs(delta).max(initial=0.)),
                     "changed_locations": int(np.count_nonzero(np.abs(delta) > 1e-6)),
                     "relocated_if_total_unchanged": .5 * l1 if same_total else None})
    return rows


def best_iteration(state, objective_eur):
    """Find the first recorded round reaching an archived incumbent cost."""
    upper = float(objective_eur)
    for row in state.get("trace", []):
        if row.get("upper_bound_eur") is not None and np.isclose(
                float(row["upper_bound_eur"]), upper, rtol=1e-12, atol=.01):
            return int(row["benders_iteration"])
    return max(0, int(state["next_iteration"]) - 1)


def record_incumbent(state, template, point, iteration, objective_eur, directory=None):
    """Keep the first observed best point and compare all later improvements.

    Points are stored in the same small checkpoint as cuts. Snapshot CSVs are
    supplementary and never participate in a bound or convergence decision.
    """
    point = np.asarray(point, float)
    current = capacity_table(template, point)
    info = state.get("spatial_stability")
    if info is None:
        info = {"baseline_point": point.copy(), "previous_point": point.copy(),
                "baseline_iteration": int(iteration), "previous_iteration": int(iteration)}
        state["spatial_stability"] = info
        comparisons = [("baseline", int(iteration), current)]
    else:
        if int(iteration) == info["previous_iteration"]:
            return
        comparisons = [("previous_best", info["previous_iteration"], capacity_table(template, info["previous_point"])),
                       ("baseline", info["baseline_iteration"], capacity_table(template, info["baseline_point"]))]
    for scope, reference_iteration, reference in comparisons:
        for row in compare_capacities(reference, current):
            state.setdefault("spatial_diagnostics", []).append({
                "target_year": int(template.x.target_year), "benders_iteration": int(iteration),
                "reference_iteration": int(reference_iteration), "comparison": scope,
                "incumbent_cost_eur": float(objective_eur), **row})
    info.update(previous_point=point.copy(), previous_iteration=int(iteration))
    if directory is not None:
        path = Path(directory) / "spatial_incumbents" / f"incumbent_{int(iteration):04d}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".csv.tmp")
        current.assign(benders_iteration=int(iteration), objective_eur=float(objective_eur)).to_csv(temporary, index=False)
        temporary.replace(path)
