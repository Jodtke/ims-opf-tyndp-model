"""Frozen native TMS schedules and their projection onto the GTCEP network.

The native export contains *event weeks*, not a dense availability table.
Missing weeks mean available only after starts, durations and annual required
counts have been reconciled. AC schedules are exported by parent corridor;
we accept them only when the parallel elements have equal electrical shares.

Reduced ``eq_N`` IDs are not identities across target years. For changed
clustering we reconstruct both grids from original branch IDs and bus maps,
then project the source equivalent's availability uniformly onto its members.
This is an explicit reduced-network approximation, not an identification of
the particular physical circuit maintained inside that equivalent.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from planning.artifacts import file_sha256
from planning.chronology import calendar, native_maintenance_weeks
from planning.common import read_table, year_path
from planning.maintenance_handoff import SEMANTICS
from planning.tyndp_projects import _aggregate, _lifted_members, _verify_reconstruction, project_tags

NATIVE_FILES = ("run_config.json", "phase_times.csv", "opf_input_paths.csv",
                "opf_ac_maintenance_requirements.csv", "maint_ac_corridors_linemaint.csv",
                "maint_dc_links_linemaint.csv")
FACTOR_NAMES = ("line_availability", "line_susceptance_factor", "line_resistance_factor", "link_availability")


def enabled(settings):
    return bool(settings.get("network", {}).get("maintenance", {}).get("enabled", False))


def _integers(values, name, *, minimum=0):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or np.any(values < minimum) or not np.allclose(values, np.rint(values), atol=1e-6, rtol=0):
        raise ValueError(f"TMS {name} must contain integers >= {minimum}")
    return np.rint(values).astype(int)


def weekly_availability(schedule, assets, *, id_column, total_column, units_column, duration, loading_factor=1., derived_active=None):
    """Reconstruct and independently reconcile 52 weeks of native event rows.

    ``assets`` has index=exported ID and columns capacity, units, required_starts.
    This catches truncated exports and forgotten partial/full-outage weeks.
    Circuits/poles are exchangeable equal shares, as in the native formulation.
    """
    if not np.isfinite(loading_factor) or not 0 < loading_factor <= 1:
        raise ValueError("TMS loading factor must be in (0,1]")
    duration = int(_integers([duration], "duration", minimum=1)[0])
    if duration > 52:
        raise ValueError("TMS duration exceeds the 52-week calendar")
    required = {id_column, "week_start", "starts_n", "active_n", total_column, units_column,
                "available_capacity_mw", "available_capacity_share", "event_dur_weeks"}
    if not required.issubset(schedule):
        raise ValueError(f"TMS schedule lacks columns: {sorted(required - set(schedule))}")
    if assets.index.duplicated().any() or schedule.duplicated([id_column, "week_start"]).any():
        raise ValueError("Duplicate TMS asset or asset/week")
    if set(schedule[id_column].astype(str)) - set(assets.index.astype(str)):
        raise ValueError("TMS schedule contains unknown network assets")
    fractions = np.ones((len(assets), 52))
    for i, (identity, asset) in enumerate(assets.iterrows()):
        rows = schedule.loc[schedule[id_column].astype(str).eq(str(identity))]
        weeks = _integers(rows.week_start, "week", minimum=1) - 1
        if np.any(weeks >= 52):
            raise ValueError("TMS week outside 1..52")
        count = int(_integers([asset.units], "parallel units", minimum=1)[0])
        expected_starts = int(_integers([asset.required_starts], "required starts")[0])
        starts, reported = np.zeros(52, int), np.zeros(52, int)
        starts[weeks] = _integers(rows.starts_n, "starts")
        reported[weeks] = _integers(rows.active_n, "active units")
        active = sum(np.roll(starts, lag) for lag in range(duration))
        if derived_active is not None and identity in derived_active:
            active = _integers(derived_active[identity], "derived converter outages")
            if active.shape != (52,) or expected_starts != 0:
                raise ValueError("Derived converters need 52 active counts and no independent starts")
        if starts.sum() != expected_starts or not np.array_equal(reported, active) or np.any(active > count):
            raise ValueError(f"Incomplete/inconsistent TMS events for {identity}: starts, duration or active units")
        fractions[i] = 1. - active / count
        # Native AC/DC schedule MW already include LINE_MAX_LOADING_FACTOR;
        # requirements/grid MW are nominal. Fractions must exclude that margin,
        # which GTCEP applies separately to its flow limits exactly once.
        capacity = float(asset.capacity) * loading_factor
        if not np.isfinite(capacity) or capacity <= 0:
            raise ValueError(f"Nonpositive nominal TMS capacity: {identity}")
        for column, expected in ((total_column, capacity), (units_column, count), ("event_dur_weeks", duration),
                                 ("available_capacity_share", fractions[i, weeks]),
                                 ("available_capacity_mw", capacity * fractions[i, weeks])):
            # Native event counts are rounded integers, while exported MW use
            # the raw MIP variable values. Admit only integer-feasibility-sized
            # roundoff (including a nominally zero remaining MW value), then
            # use the exact fractions reconstructed from those counts.
            tolerance = capacity * 1e-5 if column == "available_capacity_mw" else 1e-5 if column == "available_capacity_share" else 1e-6
            if not np.allclose(pd.to_numeric(rows[column]), expected, rtol=1e-6, atol=tolerance):
                raise ValueError(f"TMS {column} differs from reconstructed availability: {identity}")
    return fractions


def _dc_table(links, converters):
    """Keep native physical IDs and branch kinds, rather than a renamed CEP ID."""
    tables = []
    for frame, kind, id_column in ((links, "link", "link_id"), (converters, "converter", "converter_id")):
        if frame.empty:
            continue
        units = next((frame[c] for c in ("n_dc_links", "n_links", "n_link", "circuits") if c in frame),
                     pd.Series(1, index=frame.index)) if kind == "link" else pd.Series(1, index=frame.index)
        # The native reader treats absent pole counts as one, including blank
        # entries in the mixed explicit/collapsed-HVDC CSV schema.
        units = pd.to_numeric(units, errors="raise").fillna(1.)
        tables.append(pd.DataFrame({"source_id": frame[id_column].astype(str), "branch_type": kind,
                                    "bus0": frame.bus0.astype(str), "bus1": frame.bus1.astype(str),
                                    "capacity": pd.to_numeric(frame.p_nom).abs(), "units": _integers(units, "DC poles", minimum=1),
                                    "link_model": frame.get("link_model", ""), "collapse_case": frame.get("collapse_case", ""),
                                    "length_m": pd.to_numeric(frame.get("length", pd.Series(np.nan, index=frame.index))),
                                    "voltage_kv": pd.to_numeric(frame.get("voltage", pd.Series(np.nan, index=frame.index))),
                                    "n_converters": pd.to_numeric(frame.get("n_converters", pd.Series(np.nan, index=frame.index)))}))
    result = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(
        columns=["source_id", "branch_type", "bus0", "bus1", "capacity", "units"])
    if result.source_id.duplicated().any():
        raise ValueError("Native DC link/converter IDs collide")
    return result


def read_native_snapshot(source, maintenance):
    """Validate a completed optimized TMS run and freeze its exact network basis.

    The caller hashes the run files before/after this operation. Grid files are
    additionally hashed here and embedded in the snapshot; later rebuilding the
    input folders cannot silently change an already accepted maintenance plan.
    """
    source = Path(source)
    config = json.loads((source / "run_config.json").read_text(encoding="utf-8-sig"))
    params = config["params"]
    if (config.get("model_semantics", {}).get("ac_network_parameterization") != SEMANTICS
            or not params.get("LINE_MAINT") or params.get("HEURISTIC", False)
            or params.get("FIX_LINE_MAINTENANCE_FROM_HEURISTIC", False)):
        raise ValueError("GTCEP needs a completed optimized TMS plan with the current AC semantics")
    if "optimization_total" not in set(read_table(source / "phase_times.csv").phase):
        raise ValueError("TMS optimization completion marker is missing")
    if int(params["YEAR"]) != int(maintenance["calendar_year"]):
        raise ValueError("TMS network year differs from the configured maintenance source year")
    paths = read_table(source / "opf_input_paths.csv").set_index("input_key").path
    grid = Path(paths["NETWORK_LINES"]).parent
    files = {name: grid / name for name in ("lines.csv", "bus_map.csv", "scenario_manifest.json")}
    if (grid / "buses.csv").exists():
        files["buses.csv"] = grid / "buses.csv"
    for key, name in (("NETWORK_LINKS", "links.csv"), ("NETWORK_CONVERTERS", "converters.csv")):
        if key in paths and pd.notna(paths[key]) and str(paths[key]).strip():
            files[name] = Path(paths[key])
    hashes = {str(path): file_sha256(path) for path in files.values()}
    lines = read_table(files["lines.csv"])
    bus_map = read_table(files["bus_map.csv"])
    manifest = json.loads(files["scenario_manifest.json"].read_text(encoding="utf-8-sig"))
    if int(manifest["target_year"]) != int(maintenance["calendar_year"]):
        raise ValueError("TMS grid manifest belongs to a different source year")
    requirements = read_table(source / "opf_ac_maintenance_requirements.csv")
    ac = []
    for parent, group in requirements.groupby("parent_corridor_id", sort=True):
        # The native public schedule aggregates all circuits by bus pair. Their
        # individual identities are recoverable only for a homogeneous equivalent.
        if (group.source_ac_id.nunique() != 1 or not group.branch_type.eq("line").all()
                or not group.bus_from.nunique() == group.bus_to.nunique() == 1):
            raise ValueError(f"TMS parent {parent} needs individual electrical-element schedules")
        count = pd.to_numeric(group.physical_units_in_model_element).to_numpy(float)
        for column in ("nominal_capacity_mw", "series_beta_mw_per_rad"):
            per_unit = pd.to_numeric(group[column]).to_numpy(float) / count
            if not np.allclose(per_unit, per_unit[0], rtol=1e-8, atol=1e-8):
                raise ValueError(f"Unequal TMS circuit {column} cannot be inferred from parent availability")
        ac.append({"parent": str(parent), "source_id": str(group.source_ac_id.iloc[0]),
                   "bus0": str(group.bus_from.iloc[0]), "bus1": str(group.bus_to.iloc[0]),
                   "capacity": float(group.nominal_capacity_mw.sum()), "beta": float(group.series_beta_mw_per_rad.sum()),
                   "units": float(count.sum()), "required_starts": float(group.required_maintenance_starts_per_year.sum())})
    assets = pd.DataFrame(ac, columns=["parent", "source_id", "bus0", "bus1", "capacity", "beta", "units", "required_starts"])
    if assets.source_id.duplicated().any() or set(assets.source_id) != set(lines.line_id.astype(str)):
        raise ValueError("Native TMS requirements do not cover the exact reduced AC grid")
    by_id = assets.set_index("source_id").reindex(lines.line_id.astype(str))
    for column, expected in (("capacity", lines.s_nom), ("beta", lines.voltage**2 / lines.x_eq), ("units", lines.circuits)):
        if not np.allclose(by_id[column], expected, rtol=1e-6, atol=1e-6):
            raise ValueError(f"Native TMS {column} differs from its source grid")
    if any({str(a), str(b)} != {str(u), str(v)} for a, b, u, v in zip(by_id.bus0, by_id.bus1, lines.u, lines.v)):
        raise ValueError("Native TMS source AC endpoints differ")
    ac_fraction = weekly_availability(read_table(source / "maint_ac_corridors_linemaint.csv"), assets.set_index("parent"),
                                     id_column="corridor_id", total_column="cap_total_mw", units_column="n_parallel_total",
                                     duration=params["AC_LINE_MAINTENANCE_DURATION_WEEKS"],
                                     loading_factor=float(params["LINE_MAX_LOADING_FACTOR"]))
    positions = {identity: i for i, identity in enumerate(assets.source_id)}
    ac_fraction = ac_fraction[[positions[str(identity)] for identity in lines.line_id]]
    dc = _dc_table(*(read_table(files[name]) if name in files else pd.DataFrame() for name in ("links.csv", "converters.csv")))
    dc["required_starts"] = dc.units * int(_integers([params["DC_LINK_MAINTENANCE_FREQUENCY_PER_YEAR"]], "DC frequency")[0])
    dc_events = read_table(source / "maint_dc_links_linemaint.csv")
    converters = dc.branch_type.eq("converter")
    derived = {}
    if converters.any():
        buses = read_table(files["buses.csv"])
        dc_buses = set(buses.loc[buses.dc.astype(str).str.lower().isin(["t", "true", "1"]), "bus_id"].astype(str))
        physical = dc.loc[~converters]
        fractions = weekly_availability(dc_events.loc[dc_events.dc_id.astype(str).isin(physical.source_id)],
            physical.set_index("source_id"), id_column="dc_id", total_column="pmax_total_mw", units_column="n_poles_total",
            duration=params["DC_LINK_MAINTENANCE_DURATION_WEEKS"], loading_factor=float(params["LINE_MAX_LOADING_FACTOR"]))
        for converter in dc.loc[converters].itertuples(index=False):
            terminals = {converter.bus0, converter.bus1} & dc_buses
            adjacent = physical.bus0.isin(terminals) | physical.bus1.isin(terminals)
            if not adjacent.any():
                raise ValueError(f"Converter {converter.source_id} has no adjacent physical DC links")
            # Native converters are fully off whenever any adjacent pole is
            # maintained; they have no independent maintenance-start decision.
            derived[converter.source_id] = np.any(fractions[adjacent.to_numpy()] < 1., axis=0).astype(int)
        dc.loc[converters, "required_starts"] = 0
    dc_fraction = weekly_availability(dc_events, dc.set_index("source_id"),
                                     id_column="dc_id", total_column="pmax_total_mw", units_column="n_poles_total",
                                     duration=params["DC_LINK_MAINTENANCE_DURATION_WEEKS"],
                                     loading_factor=float(params["LINE_MAX_LOADING_FACTOR"]), derived_active=derived)
    weeks = native_maintenance_weeks(read_table(source / maintenance["week_mapping_csv"]),
                                    int(maintenance["calendar_year"]), maintenance.get("calendar", "calendar_year"))
    if hashes != {str(path): file_sha256(path) for path in files.values()}:
        raise ValueError("TMS source grid changed while freezing")
    arrays = {"source_lines": json.dumps(lines.to_dict("list")), "source_bus_map": json.dumps(bus_map.to_dict("list")),
              "source_dc": json.dumps(dc.to_dict("list")), "source_manifest": json.dumps(manifest),
              "ac_weekly": ac_fraction, "dc_weekly": dc_fraction, "model_week": weeks}
    return arrays, {"source_grid": str(grid), "source_grid_sha256": hashes,
                    "calendar": maintenance.get("calendar", "calendar_year"), "source_year": int(maintenance["calendar_year"])}


def _between(raw, bus_map, rescale):
    members = _lifted_members(raw, bus_map, rescale)
    return members, members.loc[members.between_clusters]


def project_ac(source_lines, source_map, fractions, raw, target_map, target_reduced, lines, *,
               source_year, rescale_source, rescale_target, internal_policy, removed_ids=()):
    """Project a verified source equivalent through raw branch identities.

    New project members stay available. Existing members internal to a source
    cluster had no modeled maintenance element: the explicit policy either
    reports them as available or rejects the mapping. No neighboring schedule
    is borrowed. Added MW on the *target* equivalent use its aggregate fraction.
    """
    years = project_tags(raw.tags).build_year
    project_years = dict(zip(raw.line_id.astype(str), years))
    old = years.isna() | years.le(source_year)
    source_members, source_between = _between(raw.loc[old], source_map, rescale_source)
    _verify_reconstruction(source_lines, _aggregate(source_between))
    target_members, target_between = _between(raw, target_map, rescale_target)
    _verify_reconstruction(target_reduced, _aggregate(target_between))
    lookup = {(str(r.u), str(r.v)): i for i, r in enumerate(source_lines.itertuples(index=False))}
    member_fractions = {}
    for row in source_between.itertuples(index=False):
        member_fractions[str(row.line_id)] = fractions[lookup[(str(row.u), str(row.v))]]
    all_source = source_members.set_index("line_id")
    target_between = target_between.loc[~target_between.line_id.astype(str).isin(set(removed_ids))]
    groups = dict(tuple(target_between.groupby(["u", "v"])))
    capacity, coupling, resistance = (np.ones((len(lines), 52)) for _ in range(3))
    audit = []
    for index, line in enumerate(lines.itertuples(index=False)):
        pair = tuple(sorted((str(line.bus0), str(line.bus1))))
        if pair not in groups:
            raise ValueError(f"Target AC corridor {line.line_id} has no verified original members")
        members = groups[pair]
        a = []
        for row in members.itertuples(index=False):
            identity = str(row.line_id)
            if identity in member_fractions:
                profile, kind = member_fractions[identity], "source_equivalent"
            elif identity in all_source.index:
                source = all_source.loc[identity]
                if not source.mapped or source.between_clusters or internal_policy != "available":
                    raise ValueError(f"Existing raw AC member {identity} has no TMS representation")
                profile, kind = np.ones(52), "internal_to_source_cluster"
            else:
                if pd.isna(project_years.get(identity)) or project_years[identity] <= source_year:
                    raise ValueError(f"Unidentified new AC member: {identity}")
                profile, kind = np.ones(52), "new_project"
            a.append(profile)
            audit.append({"line_id": str(line.line_id), "raw_line_id": identity, "mapping": kind})
        a = np.asarray(a)
        nominal = members.s_nom.to_numpy(float)
        y = members.y_real.to_numpy(float) + 1j * members.y_imag.to_numpy(float)
        if not np.isfinite(y).all() or np.any(nominal <= 0):
            raise ValueError("Nonfinite/nonpositive original AC parameters in TMS projection")
        available_y = y @ a
        closed = np.any(a > 0, axis=0)
        z_full = 1. / y.sum()
        z = np.zeros(52, dtype=complex)
        z[closed] = 1. / available_y[closed]
        if np.any(z.imag[closed] <= 0) or np.any(z.real[closed] < 0):
            raise ValueError("Invalid equivalent impedance after TMS projection")
        capacity[index] = nominal @ a / nominal.sum()
        coupling[index] = np.divide(z_full.imag, z.imag, out=np.zeros(52), where=closed)
        if z_full.real > 0:
            resistance[index] = z.real / z_full.real
        elif np.all(z.real == 0):
            resistance[index] = closed.astype(float)
        else:
            raise ValueError("Cannot scale zero baseline AC resistance")
        # Current carry-over rescales an equivalent homogeneously. Check this
        # before applying its profile, rather than silently using a stale grid.
        ratio = float(line.s_nom_mw) / nominal.sum()
        if ratio < 1. - 1e-7 or not np.isclose(float(line.b_mw_per_rad), float(line.v_kv)**2 / z_full.imag * ratio, rtol=1e-6):
            raise ValueError(f"Target AC capacity/coupling is inconsistent with its raw members: {line.line_id}")
        if not np.isclose(float(line.r_ohm), z_full.real / ratio, rtol=1e-6, atol=1e-10):
            raise ValueError(f"Target AC resistance is inconsistent with its raw members: {line.line_id}")
    return (np.clip(capacity, 0., 1.), coupling, resistance), audit


def _internal_dc_members(target_row, link, raw_dir, source_map, target_map, source_year):
    """Prove that a newly visible DC path lay wholly inside one source cluster.

    This is needed when a formerly internal connection (no native TMS variable)
    becomes a modeled corridor after reclustering. Match its original component
    and electrical signature; absence of a source schedule alone is not proof.
    """
    if raw_dir is None:
        return []
    import networkx as nx
    raw_dir = Path(raw_dir)
    raw_links, converters, buses = (read_table(raw_dir / name) for name in ("links.csv", "converters.csv", "buses.csv"))
    dc = set(buses.loc[buses.dc.astype(str).str.lower().isin(["t", "true", "1"]), "bus_id"].astype(str))
    # Reused-terminal TYNDP options are separate controllable AC links and must
    # not join otherwise independent baseline DC components in this check.
    base = raw_links.loc[~raw_links.grid_source.astype(str).str.startswith("tyndp")]
    base = base.loc[base.bus0.astype(str).isin(dc) & base.bus1.astype(str).isin(dc)]
    graph = nx.Graph()
    graph.add_edges_from(base[["bus0", "bus1"]].astype(str).itertuples(index=False, name=None))
    # The producer removes dangling DC branches without a converter anchor
    # before its final collapse. Reproduce that topological operation here.
    anchors = (set(converters.bus0.astype(str)) | set(converters.bus1.astype(str))) & dc
    pending = [node for node, degree in graph.degree() if degree <= 1 and node not in anchors]
    while pending:
        node = pending.pop()
        if node not in graph or graph.degree(node) > 1 or node in anchors:
            continue
        neighbors = list(graph.neighbors(node))
        graph.remove_node(node)
        pending.extend(neighbors)
    base = base.loc[base.bus0.astype(str).isin(graph) & base.bus1.astype(str).isin(graph)]
    matches = []
    for component in nx.connected_components(graph):
        members = base.loc[base.bus0.astype(str).isin(component) & base.bus1.astype(str).isin(component)]
        attached = converters.loc[converters.bus0.astype(str).isin(component) ^ converters.bus1.astype(str).isin(component)]
        ac_raw = np.where(attached.bus0.astype(str).isin(component), attached.bus1.astype(str), attached.bus0.astype(str))
        old = pd.Series(ac_raw).map(source_map)
        new = pd.Series(ac_raw).map(target_map)
        if old.isna().any() or new.isna().any() or old.nunique() != 1 or set(new) != {str(link.bus0), str(link.bus1)}:
            continue
        if (len(members) == int(target_row.units) and len(attached) == int(target_row.n_converters)
                and np.isclose(pd.to_numeric(members.length).sum(), target_row.length_m, rtol=1e-8, atol=1e-3)
                and np.isclose(pd.to_numeric(members.voltage).max(), target_row.voltage_kv)):
            years = project_tags(members.tags).build_year
            if not (years.notna() & years.gt(source_year)).any():
                matches.append(members.link_id.astype(str).tolist())
    return matches[0] if len(matches) == 1 else []


def project_dc(source, fractions, links, target_grid, source_map, target_map, *, source_year,
               raw_network_dir=None, internal_policy="error"):
    """Map explicit DC IDs and uniquely identifiable collapsed HVDC connections.

    Endpoint cluster names may change, so compare through common original buses.
    ``hvdc_ac_N`` numbering can change too. Such equivalents must match a unique
    source via endpoint members, length, voltage, pole/converter counts and kind;
    ambiguous matches are errors, never an arbitrary choice of maintenance plan.
    Standalone new link/converter IDs are accepted only with target project tags.
    """
    target = _dc_table(*(read_table(target_grid / name) if (target_grid / name).exists() else pd.DataFrame()
                         for name in ("links.csv", "converters.csv")))
    raw_tags = {}
    for name, key in (("links.csv", "link_id"), ("converters.csv", "converter_id")):
        if (target_grid / name).exists():
            frame = read_table(target_grid / name)
            if "tags" in frame:
                raw_tags.update(dict(zip(frame[key].astype(str), frame.tags.astype(str))))
    source_index = {(str(r.branch_type), str(r.source_id)): i for i, r in enumerate(source.itertuples(index=False))}
    target_index = target.set_index(["branch_type", "source_id"])
    source_members = source_map.groupby(source_map).apply(lambda s: set(s.index.astype(str))).to_dict()
    target_members = target_map.groupby(target_map).apply(lambda s: set(s.index.astype(str))).to_dict()
    result = np.ones((len(links), 52))
    audit = []
    used = set()
    def overlap(old, new):
        return bool(source_members.get(str(old), {str(old)}) & target_members.get(str(new), {str(new)}))
    def endpoints(row, link):
        return ((overlap(row.bus0, link.bus0) and overlap(row.bus1, link.bus1)) or
                (overlap(row.bus0, link.bus1) and overlap(row.bus1, link.bus0)))
    for i, link in enumerate(links.itertuples(index=False)):
        key = (str(link.branch_type), str(link.source_id))
        if key not in target_index.index:
            raise ValueError(f"Unknown physical DC identity {key}")
        target_row = target_index.loc[key]
        source_position = source_index.get(key)
        positions = [] if source_position is None else [source_position]
        kind = "same_physical_asset_proportional_capacity"
        internal_members = []
        if target_row.get("link_model") == "collapsed_hvdc_ac" and key[1].startswith("hvdc_ac_"):
            candidates = []
            for pos, row in source.iterrows():
                if (row.get("link_model") != "collapsed_hvdc_ac" or row.branch_type != link.branch_type
                        or row.get("collapse_case") != target_row.get("collapse_case") or not endpoints(row, link)):
                    continue
                numeric = ("length_m", "voltage_kv", "units", "n_converters")
                if all(np.isfinite(float(row[c])) and np.isfinite(float(target_row[c])) and
                       np.isclose(float(row[c]), float(target_row[c]), rtol=1e-8, atol=1e-6) for c in numeric):
                    candidates.append(pos)
            if len(candidates) == 1:
                positions = candidates
                kind = "collapsed_signature_and_raw_bus_overlap"
            elif not candidates and target_row.collapse_case == "dc_path_plus_converters":
                # A changed AC clustering can merge the endpoints of previously
                # separate, already projected DC links (e.g. Fenno-Skan in k256).
                # Recover that *unique* set by original IDs, additive path
                # length, link count, voltage and the reduction's bottleneck.
                # All source links connect the same target pair, hence their
                # remaining MW add; cap at the supplied target equivalent.
                eligible = [pos for pos, row in source.iterrows()
                            if row.get("collapse_case") == "unique_dc_terminal_projection" and endpoints(row, link)
                            and not str(row.source_id).startswith("hvdc_ac_")]
                partitions = []
                if len(eligible) <= 16:
                    for size in range(2, min(len(eligible), int(target_row.units)) + 1):
                        for subset in combinations(eligible, size):
                            members = source.iloc[list(subset)]
                            if (members.units.sum() == target_row.units
                                    and np.isclose(members.length_m.sum(), target_row.length_m, rtol=1e-8, atol=1e-3)
                                    and np.isclose(members.voltage_kv.max(), target_row.voltage_kv)
                                    and np.isclose(members.capacity.min(), target_row.capacity)):
                                partitions.append(list(subset))
                if len(partitions) == 1:
                    positions = partitions[0]
                    kind = "projected_links_merged_by_target_clustering"
                elif not partitions:
                    internal_members = _internal_dc_members(target_row, link, raw_network_dir, source_map, target_map, source_year)
                    if not internal_members or internal_policy != "available":
                        raise ValueError(f"Collapsed HVDC {key} has no unique original-link partition or admitted internal source component")
                    positions = []
                    kind = "internal_to_source_cluster"
                else:
                    raise ValueError(f"Collapsed HVDC {key} has ambiguous original-link partitions")
            else:
                raise ValueError(f"Collapsed HVDC {key} needs one unique source identity; found {len(candidates)}")
        if positions:
            for pos in positions:
                row = source.iloc[pos]
                if not endpoints(row, link):
                    raise ValueError(f"DC identity {key} changed its physical endpoints")
                if pos in used:
                    raise ValueError(f"One source DC asset maps to multiple target assets: {row.source_id}")
                used.add(pos)
            if len(positions) == 1:
                result[i] = fractions[positions[0]]
            else:
                available_mw = source.iloc[positions].capacity.to_numpy(float) @ fractions[positions]
                result[i] = np.minimum(available_mw / float(target_row.capacity), 1.)
        elif not internal_members:
            tags = project_tags(pd.Series([raw_tags.get(key[1], "")]))
            if pd.isna(tags.build_year.iloc[0]) or tags.build_year.iloc[0] <= source_year:
                raise ValueError(f"DC asset {key} has no source TMS plan and no new-project provenance")
            kind = "new_project"
        audit.append({"link_id": str(link.link_id), "source_id": key[1], "mapping": kind,
                      "maintenance_source_ids": source.iloc[positions].source_id.astype(str).tolist(),
                      "internal_raw_link_ids": internal_members})
    return result, audit


def load_network_maintenance(settings, year, weather_years, grid_dir, lines, links, projects=None):
    """Return four aligned block arrays and auditable source/mapping diagnostics."""
    if not enabled(settings):
        return dict.fromkeys(FACTOR_NAMES), {"enabled": False}
    cfg = settings["network"]["maintenance"]
    if cfg.get("extension_policy") != "proportional_corridor":
        raise ValueError("TMS currently requires explicit proportional_corridor reinforcement")
    if cfg.get("internal_source_members") not in ("available", "error"):
        raise ValueError("Set TMS internal_source_members to available or error")
    from planning.thermal_availability import require_maintenance_ready
    ready = require_maintenance_ready(settings, year)
    frozen = ready["network_maintenance"]
    with np.load(frozen["snapshot"], allow_pickle=False) as stored:
        source_lines = pd.DataFrame(json.loads(str(stored["source_lines"])))
        source_map = pd.DataFrame(json.loads(str(stored["source_bus_map"]))).astype(str).set_index("bus_id").bus_id_red
        source_dc = pd.DataFrame(json.loads(str(stored["source_dc"])))
        source_manifest = json.loads(str(stored["source_manifest"]))
        ac_weekly, dc_weekly, weeks = stored["ac_weekly"], stored["dc_weekly"], stored["model_week"]
    if calendar(settings) != frozen["calendar"]:
        raise ValueError("TMS and weather chronology differ")
    grid_dir = Path(grid_dir)
    target_map = read_table(grid_dir / "bus_map.csv").astype(str).set_index("bus_id").bus_id_red
    target_manifest = json.loads((grid_dir / "scenario_manifest.json").read_text(encoding="utf-8-sig"))
    raw_dir = year_path(settings, "network.maintenance.raw_network_dir", year)
    raw_path = raw_dir / "lines.csv"
    raw_hashes = {str(raw_dir / name): file_sha256(raw_dir / name) for name in
                  ("lines.csv", "links.csv", "converters.csv", "buses.csv") if (raw_dir / name).exists()}
    removed = () if projects is None else projects.details.loc[
        projects.details.kind.eq("ac_line") & projects.details.action.str.startswith("removed"), "asset_id"]
    ac, ac_audit = project_ac(source_lines, source_map, ac_weekly, read_table(raw_path), target_map,
                             read_table(grid_dir / "lines.csv"), lines, source_year=frozen["source_year"],
                             rescale_source=bool(source_manifest.get("rescale_380_impedances", False)),
                             rescale_target=bool(target_manifest.get("rescale_380_impedances", False)),
                             internal_policy=cfg["internal_source_members"], removed_ids=removed)
    dc, dc_audit = project_dc(source_dc, dc_weekly, links, grid_dir, source_map, target_map, source_year=frozen["source_year"],
                              raw_network_dir=raw_dir, internal_policy=cfg["internal_source_members"])
    block = int(settings["time"]["block_hours"])
    block_weeks = weeks.reshape(-1, block)
    if np.any(block_weeks != block_weeks[:, :1]):
        raise ValueError("TMS time blocks cross maintenance boundaries; use aligned block_hours")
    arrays = {name: np.tile(value[:, block_weeks[:, 0] - 1], (1, len(weather_years)))
              for name, value in zip(FACTOR_NAMES, (*ac, dc))}
    diagnostics = {"enabled": True, "model": "fixed_native_tms", "calendar": frozen["calendar"],
                   "source_year": frozen["source_year"], "snapshot": frozen["snapshot"],
                   "snapshot_sha256": frozen["sha256"], "raw_network_sha256": raw_hashes,
                   "extension_policy": cfg["extension_policy"], "internal_source_members": cfg["internal_source_members"],
                   "new_projects": "available_without_inherited_plan", "ac_mapping": ac_audit, "dc_mapping": dc_audit,
                   "source_equivalent_projection": "uniform_relative_share_over_original_members"}
    if any(file_sha256(Path(path)) != digest for path, digest in raw_hashes.items()):
        raise ValueError("Raw network changed during TMS projection")
    return arrays, diagnostics
