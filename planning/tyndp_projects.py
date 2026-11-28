"""TYNDP 2020 NT project policy for a supplied, reduced target-year network.

The grid pipeline adds every TYNDP 2020 NT project with ``build_year`` up to
the target year to the original network before reduction. Project assets keep
``tyndp_project_id``, ``build_year`` and ``status`` (TYNDP 2020 project status)
in ``tags``. The line-equivalent reduction lifts the impedances of AC lines
inside a synchronous area to 380 kV, adds the complex admittances of all
original lines between two clusters and sums ``s_nom``, ``b`` and
``circuits``. HVDC links remain individual rows of the reduced network.

Mode ``all`` keeps every supplied project. Mode ``committed`` keeps a project
commissioned after ``after_year`` only if its status is listed in
``statuses``. A removed AC line is taken out of its reduced corridor exactly,
by aggregating the remaining original members again. A corridor without
remaining members is dropped: the DC load flow with fixed susceptances cannot
represent a new AC corridor. Removed HVDC links are marked; the CEP offers them
as expansion options with zero existing capacity.

Before anything is removed, the complete reduced line table is reproduced from
the original lines and the bus map. Any deviation stops the run, instead of
approximating the project contribution.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from planning.common import read_table

PROJECT_SOURCE_PREFIX = "tyndp"
LIFT_VOLTAGE_KV = 380.0


@dataclass
class CommittedNetwork:
    """Reduced network without the projects that do not count as built.

    ``lines`` keeps the schema of the reduced ``lines.csv`` plus
    ``tyndp_removed_s_nom`` and omits ``dropped_lines``. ``links`` keeps every
    row of ``links.csv`` plus the boolean ``tyndp_removed``. ``details`` lists
    every project asset commissioned in the filtered period and its treatment.
    """

    lines: pd.DataFrame
    dropped_lines: pd.DataFrame
    links: pd.DataFrame
    details: pd.DataFrame
    summary: dict = field(default_factory=dict)

    @property
    def removed_link_ids(self) -> set[str]:
        return set(self.links.loc[self.links["tyndp_removed"], "link_id"].astype(str))


def project_tags(tags: pd.Series) -> pd.DataFrame:
    """Parse ``tyndp_project_id``, ``build_year`` and ``status`` from asset tags."""
    text = tags.astype(str)

    def field_value(name: str) -> pd.Series:
        return text.str.extract(rf"(?:^|;){name}=([^;]*)")[0].str.strip()

    return pd.DataFrame(
        {
            "tyndp_project_id": field_value("tyndp_project_id"),
            "build_year": pd.to_numeric(field_value("build_year"), errors="coerce"),
            "status": field_value("status"),
        },
        index=tags.index,
    )


def _removed(frame: pd.DataFrame, year: int, policy: dict) -> tuple[pd.Series, pd.Series]:
    """Return (in filtered period, removed) for project assets of ``frame``."""
    is_project = frame["grid_source"].astype(str).str.startswith(PROJECT_SOURCE_PREFIX)
    period = is_project & frame["build_year"].gt(int(policy["after_year"])) & frame["build_year"].le(int(year))
    removed = period & ~frame["status"].isin(policy["statuses"])
    return period, removed


def _lifted_members(raw_lines: pd.DataFrame, bus_map: pd.Series, rescale: bool) -> pd.DataFrame:
    """Original AC lines between two clusters with the reduction's 380-kV lift."""
    members = raw_lines.copy()
    members["line_id"] = members["line_id"].astype(str)
    members["bus0_red"] = members["bus0"].astype(str).map(bus_map)
    members["bus1_red"] = members["bus1"].astype(str).map(bus_map)
    members["mapped"] = members[["bus0_red", "bus1_red"]].notna().all(axis=1)
    members["between_clusters"] = members["mapped"] & members["bus0_red"].ne(members["bus1_red"])
    for column in ("r", "x", "b", "s_nom", "circuits", "length", "voltage"):
        members[column] = pd.to_numeric(members[column], errors="coerce")
    factor = (LIFT_VOLTAGE_KV / members["voltage"]) ** 2 if rescale else pd.Series(1.0, index=members.index)
    members["r_lift"] = members["r"] * factor
    members["x_lift"] = members["x"] * factor
    members["b_lift"] = members["b"] / factor
    valid = members["r_lift"].notna() & members["x_lift"].notna() & ~(members["r_lift"].eq(0) & members["x_lift"].eq(0))
    admittance = np.full(len(members), np.nan + 1j * np.nan, dtype=complex)
    admittance[valid.to_numpy()] = 1.0 / (
        members.loc[valid, "r_lift"].to_numpy() + 1j * members.loc[valid, "x_lift"].to_numpy()
    )
    members["y_real"], members["y_imag"] = admittance.real, admittance.imag
    u, v = members["bus0_red"].astype(str), members["bus1_red"].astype(str)
    members["u"] = np.where(u <= v, u, v)
    members["v"] = np.where(u <= v, v, u)
    return members


def _aggregate(members: pd.DataFrame) -> pd.DataFrame:
    """Line-equivalent aggregation of ``grid_reduction._aggregate_lines_line_equivalent``."""

    def weighted_length(values: pd.Series) -> float:
        weights = members.loc[values.index, "s_nom"].fillna(1.0).to_numpy(float)
        length = values.to_numpy(float)
        ok = np.isfinite(length) & np.isfinite(weights) & (weights > 0)
        return float(np.sum(length[ok] * weights[ok]) / np.sum(weights[ok])) if ok.any() else np.nan

    def joined(values: pd.Series) -> str:
        return ",".join(sorted(pd.unique(values.dropna().astype(str))))

    grouped = members.groupby(["u", "v"], as_index=False).agg(
        s_nom=("s_nom", "sum"),
        circuits=("circuits", "sum"),
        b=("b_lift", "sum"),
        y_real=("y_real", "sum"),
        y_imag=("y_imag", "sum"),
        n_lines=("line_id", "count"),
        length=("length", weighted_length),
        grid_source=("grid_source", joined),
    )
    admittance = grouped["y_real"].to_numpy() + 1j * grouped["y_imag"].to_numpy()
    impedance = np.where(np.abs(admittance) > 0, 1.0 / np.where(np.abs(admittance) > 0, admittance, 1.0), np.nan)
    grouped["r_eq"], grouped["x_eq"] = impedance.real, impedance.imag
    return grouped


def _verify_reconstruction(reduced: pd.DataFrame, rebuilt: pd.DataFrame) -> float:
    """Require the reduced corridors to equal the aggregation of their members."""
    if reduced.duplicated(["u", "v"]).any():
        raise ValueError("Reduced network has parallel corridor rows; project contributions are not separable")
    merged = reduced.merge(rebuilt, on=["u", "v"], how="outer", suffixes=("", "_rebuilt"), indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("Reduced corridors and original lines do not match; project contributions are not separable")
    worst = 0.0
    for column, atol in (("s_nom", 1e-6), ("r_eq", 1e-12), ("x_eq", 1e-12), ("b", 1e-15)):
        expected = pd.to_numeric(merged[column], errors="coerce").to_numpy(float)
        actual = merged[f"{column}_rebuilt"].to_numpy(float)
        if not np.allclose(actual, expected, rtol=1e-8, atol=atol):
            raise ValueError(f"Reduced {column} cannot be reproduced from the original lines and bus map")
        scale = np.maximum(np.abs(expected), atol)
        worst = max(worst, float(np.max(np.abs(actual - expected) / scale)) if len(expected) else 0.0)
    if not np.array_equal(pd.to_numeric(merged["n_lines"]).to_numpy(int), merged["n_lines_rebuilt"].to_numpy(int)):
        raise ValueError("Reduced corridor member counts cannot be reproduced")
    return worst


def committed_network(grid_dir: Path, raw_dir: Path, year: int, policy: dict) -> CommittedNetwork:
    """Remove non-committed TYNDP projects from the reduced network of ``year``."""
    grid_dir, raw_dir = Path(grid_dir), Path(raw_dir)
    manifest_path = grid_dir / "scenario_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig")) if manifest_path.is_file() else {}
    if manifest.get("target_year") not in (None, int(year)):
        raise ValueError(f"{grid_dir} belongs to target year {manifest['target_year']}, not {year}")
    rescale = bool(manifest.get("rescale_380_impedances", False))
    reduced = read_table(grid_dir / "lines.csv")
    reduced["line_id"] = reduced["line_id"].astype(str)
    links = (
        read_table(grid_dir / "links.csv")
        if (grid_dir / "links.csv").is_file()
        else pd.DataFrame(columns=["link_id", "bus0", "bus1", "p_nom", "length", "tags", "grid_source"])
    )
    bus_map = read_table(grid_dir / "bus_map.csv").astype(str).set_index("bus_id")["bus_id_red"]
    raw = read_table(raw_dir / "lines.csv")

    members = _lifted_members(raw, bus_map, rescale)
    members = members.join(project_tags(members["tags"]))
    members["in_period"], members["removed"] = _removed(members, year, policy)
    between = members.loc[members["between_clusters"]]
    deviation = _verify_reconstruction(reduced, _aggregate(between))

    lines = reduced.copy()
    pairs = list(zip(lines["u"].astype(str), lines["v"].astype(str)))
    removed_members = between.loc[between["removed"]]
    removed_s_nom = removed_members.groupby(["u", "v"])["s_nom"].sum().to_dict() if len(removed_members) else {}
    lines["tyndp_removed_s_nom"] = [float(removed_s_nom.get(pair, 0.0)) for pair in pairs]
    affected = lines["tyndp_removed_s_nom"].gt(0.0).to_numpy()
    kept = _aggregate(between.loc[~between["removed"]]).set_index(["u", "v"])
    remaining = np.array([pair in kept.index for pair in pairs], dtype=bool)
    update = affected & remaining
    if update.any():
        # Unaffected corridors keep their supplied values bit for bit.
        rebuilt = kept.loc[[pair for pair, flag in zip(pairs, update) if flag]]
        for column in ("s_nom", "circuits", "b", "r_eq", "x_eq", "length", "n_lines", "grid_source"):
            lines.loc[update, column] = rebuilt[column].to_numpy()
    dropped = lines.loc[affected & ~remaining].drop(columns="tyndp_removed_s_nom")
    lines = lines.loc[~(affected & ~remaining)].reset_index(drop=True)

    links = links.copy()
    links["link_id"] = links["link_id"].astype(str)
    links = links.join(
        project_tags(links["tags"])
        if len(links)
        else pd.DataFrame(columns=["tyndp_project_id", "build_year", "status"])
    )
    links["build_year"] = pd.to_numeric(links["build_year"], errors="coerce")
    link_period, link_removed = (
        _removed(links, year, policy) if len(links) else (pd.Series(dtype=bool), pd.Series(dtype=bool))
    )
    links["tyndp_removed"] = link_removed.astype(bool)

    corridor = reduced.set_index(["u", "v"])["line_id"]
    dropped_keys = set(map(tuple, dropped[["u", "v"]].astype(str).to_numpy()))
    line_details = members.loc[members["in_period"]].copy()
    line_details["corridor"] = [
        corridor.get((u, v), "") if between_ else ""
        for u, v, between_ in zip(line_details["u"], line_details["v"], line_details["between_clusters"])
    ]
    line_details["action"] = np.select(
        [
            ~line_details["removed"],
            ~line_details["mapped"],
            ~line_details["between_clusters"],
            np.array([(u, v) in dropped_keys for u, v in zip(line_details["u"], line_details["v"])], dtype=bool),
        ],
        ["kept_status", "removed_unmapped", "removed_inside_cluster", "removed_drops_corridor"],
        default="removed_reduces_corridor",
    )
    link_details = links.loc[link_period.astype(bool)].copy() if len(links) else links.iloc[0:0].copy()
    link_details["corridor"] = link_details["link_id"]
    link_details["action"] = np.where(link_details["tyndp_removed"], "removed_link_option", "kept_status")
    details = pd.concat(
        [
            line_details.assign(
                kind="ac_line",
                asset_id=line_details["line_id"],
                capacity_mw=line_details["s_nom"],
                length_m=line_details["length"],
            ),
            link_details.assign(
                kind="hvdc_link",
                asset_id=link_details["link_id"],
                capacity_mw=pd.to_numeric(link_details["p_nom"], errors="coerce"),
                length_m=pd.to_numeric(link_details["length"], errors="coerce"),
            ),
        ],
        ignore_index=True,
    )[["kind", "asset_id", "tyndp_project_id", "build_year", "status", "capacity_mw", "length_m", "corridor", "action"]]

    def volume(capacity, length) -> float:
        return float(
            (
                pd.to_numeric(capacity, errors="coerce").fillna(0.0)
                * pd.to_numeric(length, errors="coerce").fillna(0.0)
                / 1000.0
            ).sum()
        )

    full = volume(reduced["s_nom"], reduced["length"]) + volume(links["p_nom"], links["length"])
    committed = volume(lines["s_nom"], lines["length"]) + volume(
        links.loc[~links["tyndp_removed"], "p_nom"], links.loc[~links["tyndp_removed"], "length"]
    )
    removed_links = links.loc[links["tyndp_removed"]]
    summary = {
        "mode": "committed",
        "after_year": int(policy["after_year"]),
        "statuses": list(policy["statuses"]),
        "status_source": "TYNDP 2020 project_status in the asset tags of the supplied network",
        "raw_network_dir": str(raw_dir),
        "rescale_380_impedances": rescale,
        "reconstruction_max_relative_deviation": deviation,
        "project_assets_in_period": int(len(details)),
        "ac_lines_removed": int(line_details["removed"].sum()),
        "ac_lines_removed_inside_clusters": int((line_details["action"] == "removed_inside_cluster").sum()),
        "ac_removed_s_nom_mw": float(lines["tyndp_removed_s_nom"].sum() + dropped["s_nom"].astype(float).sum()),
        "ac_corridors_reduced": int((lines["tyndp_removed_s_nom"] > 0).sum()),
        "ac_corridors_dropped": sorted(dropped["line_id"].astype(str)),
        "ac_dropped_s_nom_mw": float(dropped["s_nom"].astype(float).sum()),
        "hvdc_links_removed": sorted(removed_links["link_id"].astype(str)),
        "hvdc_removed_p_nom_mw": float(pd.to_numeric(removed_links["p_nom"], errors="coerce").sum()),
        "volume_supplied_mw_km": full,
        "volume_committed_mw_km": committed,
    }
    return CommittedNetwork(
        lines=lines, dropped_lines=dropped.reset_index(drop=True), links=links, details=details, summary=summary
    )
