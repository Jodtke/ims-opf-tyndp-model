"""Write the ``_cep`` variant in the file contract of the normal variant.

Domains with planned content are rewritten, everything else is copied from the
normal variant (bus IDs do not change, so bus-indexed outputs stay valid):

- ``grid_cep``: lines and HVDC links with the built capacity; added AC
  capacity becomes standard circuits of the line's voltage class,
- ``renewables_cep``: PV, onshore and offshore wind per bus and cell,
- ``bess_cep``: ``bess_capacity_country_bus.csv``,
- ``powerplants_cep``: thermal groups with planned CCGT/OCGT, other RES and
  other non-RES copied, consolidated thermal parameters copied,
- ``electrolyser_cep``: electrolyser power as in the normal variant, the H2
  store sized to the intra-week swing of the planning, and the planned power
  per connection bus,
- ``timeseries/<store>_cep``: RES partitions of PV, onshore and offshore wind
  from the planned capacities and calibrated profiles, all other partitions
  copied.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xarray as xr

from planning import res_classes as rc
from planning.artifacts import retry_io, atomic_write_json, file_sha256
from planning.common import (HOURS_PER_YEAR, RES_CARRIERS, read_table, write_json, year_path,
                             export_project_root, export_domain_root, variant_domain_dir, variant_timeseries_root,
                             output_dir)
from planning.thermal_parameters import complete_gas_parameters, modeled_source_countries
from planning.solve import HorizonResult, discretise_lines
from tyndp_common.fileio import windows_io_path
from timeseries.timeseries_store import read_parquet_partition, compact_timeseries_store, partition_metadata

LOG = logging.getLogger(__name__)

# A removed TYNDP link built below this power by the barrier solution (no
# crossover) is numerical residue, not a project; it is left out of the export.
CANDIDATE_LINK_MIN_MW = 1.0


# These sidecars describe how copied inputs or parameter estimates were made;
# flat-model readers consume the resulting tables, not these JSON documents.
# Keep this an explicit allowlist: runtime technology-partition manifests,
# scenario_manifest.json and grid mappings remain standalone reader contracts.
# The H2 audit reads its embedded record from the result manifest after export.
# The normal-layout originals remain available to preprocessing/statistics tools.
SOURCE_METADATA_PATHS = (
    "grid/tyndp_project_policy.json",
    "hydrogen/electrolyser_bus_manifest.json",
    "hydrogen/h2_storage.json",
    "powerplants/thermal_parameters_{year}_imputation.json",
    "powerplants/thermal/thermal_disaggregation_manifest.json",
    "powerplants/other_res/other_res_disaggregation_manifest.json",
    "powerplants/other_nonres/other_nonres_disaggregation_manifest.json",
    "powerplants/other_availability/other_availability_bus_profiles_manifest.json",
    "renewables/res_capacity_preprocessing_manifest.json",
    "operating_parameters/parameter_imputation.json",
)


def source_metadata_files(settings: dict, year: int) -> list[Path]:
    """Select provenance-only flat-export sidecars without modifying any files."""
    if settings.get("model_layout") != "flat":
        return []
    if list(map(int, settings["horizons"])) != [int(year)]:
        raise ValueError("Flat model metadata requires one target year per export root")
    root = export_project_root(settings).resolve()
    return [path for pattern in SOURCE_METADATA_PATHS
            if (path := root / pattern.format(year=int(year))).is_file()
            and path.resolve().is_relative_to(root)]


def consolidate_source_metadata(settings: dict, year: int) -> list[Path]:
    """Embed provenance in the existing result manifest before checkpointing.

    The original byte hash remains alongside each parsed document. An atomic
    write and read-back must succeed before deleting a sidecar; locked files or
    invalid metadata stay in place rather than invalidating a solved horizon.
    Existing records survive a repeated export even if their sidecars were
    already consolidated. This must run before export hashes are certified;
    completed runs need a separate, explicit migration of their pinned files.
    """
    paths = source_metadata_files(settings, year)
    if not paths:
        return []
    root = export_project_root(settings).resolve()
    manifest_path = output_dir(settings, year) / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Result manifest must be an object")
        existing = manifest.get("source_metadata", {})
        if not isinstance(existing, dict):
            raise ValueError("source_metadata must be an object")
        records = dict(existing)
        pending = {}
        for path in paths:
            try:
                raw = path.read_bytes()
                pending[path.relative_to(root).as_posix()] = {
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "content": json.loads(raw),
                }
            except (OSError, ValueError) as error:
                LOG.warning("Source metadata retained at %s: %s", path, error)
        if not pending:
            return []
        records.update(pending)
        manifest["source_metadata"] = records
        atomic_write_json(manifest_path, manifest)
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved.get("source_metadata") != records:
            raise ValueError("Source metadata read-back verification failed")
    except (OSError, ValueError) as error:
        LOG.warning("Source metadata sidecars retained: %s", error)
        return []
    removed = []
    for relative, record in pending.items():
        path = root / relative
        try:
            if file_sha256(path) != record["sha256"]:
                LOG.warning("Source metadata changed during consolidation; retained %s", path)
                continue
            path.unlink()
            removed.append(path)
        except OSError as error:
            LOG.warning("Embedded source metadata still retained at %s: %s", path, error)
    return removed


def variant_path(path: Path, settings: dict) -> Path:
    """Translate a source domain path into the selected export layout."""
    root = Path(str(settings["project_root"]).replace("\\", "/"))
    path = Path(str(path).replace("\\", "/"))
    relative = path.relative_to(root)
    parts = list(relative.parts)
    if settings.get("model_layout") == "flat":
        domain, tail = parts[0], parts[1:]
        years = list(map(int, settings["horizons"]))
        if len(years) != 1:
            raise ValueError("Flat model storage requires one target year")
        year = years[0]
        if tail and tail[0] == f"target_year_{year}":
            tail = tail[1:]
        if tail and tail[0] == settings["network_case"]:
            tail = tail[1:]
        if domain == "renewables":
            cells = year_path(settings, "res.cells_dir", year)
            if path.is_relative_to(cells):
                tail = list(path.relative_to(cells).parts)
        return export_domain_root(settings, domain).joinpath(*tail)
    parts[0] = parts[0] + settings["variant_suffix"]
    return export_project_root(settings).joinpath(*parts)


def _copy_tree(source: Path, target: Path, *, ignore=None) -> None:
    """Copy inherited domain files while retaining the existing merge behavior."""
    if not source.exists():
        LOG.warning("normal-variant folder %s is missing; nothing copied", source)
        return
    retry_io(lambda: shutil.copytree(windows_io_path(source), windows_io_path(target),
                                    dirs_exist_ok=True, ignore=ignore))


def _write_csv(frame: pd.DataFrame, path: Path, *, sep: str = ";") -> None:
    """Write the downstream CSV convention without a pandas index column."""
    path = windows_io_path(path)
    def write():
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, sep=sep, index=False)
    retry_io(write)


# --------------------------------------------------------------------------- grid


def export_grid(settings: dict, year: int, result: HorizonResult) -> Path:
    """Export standard AC circuits and corresponding parallel impedances.

    The LP capacities stay continuous in the result tables. Here the configured
    circuit threshold determines discrete additions and their physical line
    parameters; the downstream grid therefore has its own auditable values.
    """
    source = year_path(settings, "grid_dir", year)
    target = variant_path(source, settings)
    # Grid-construction maps and diagnostics remain at the original grid source.
    # They are not calculation inputs and need no copied archive in each export.
    _copy_tree(source, target, ignore=(shutil.ignore_patterns("diagnostic", "diagnostics.zip", "*.svg")
                                      if settings.get("model_layout") == "flat" else None))
    from planning.inputs import committed_projects
    projects = committed_projects(settings, year, source)
    if projects is None:
        lines = read_table(source / "lines.csv")
    else:
        # The exported baseline is the committed network the LP was built on.
        lines = projects.lines.copy()
        projects.details.to_csv(target / "tyndp_projects.csv", index=False)
        write_json(target / "tyndp_project_policy.json", projects.summary)
    lines["line_id"] = lines["line_id"].astype(str)
    built = result.lines.set_index("line_id")
    templates_path = year_path(settings, "network.line_parameter_templates_csv", year)
    templates = read_table(templates_path) if templates_path and templates_path.exists() else pd.DataFrame()
    unit, r_per_m, x_per_m, b_per_m = _circuit_parameters(
        lines, templates, float(settings["network"]["line_unit_size_mw"])
    )
    plan = pd.DataFrame(
        {
            "s_nom_mw": pd.to_numeric(lines["s_nom"], errors="coerce").fillna(0.0),
            "s_opt_mw": lines["line_id"].map(built["s_opt_mw"]).fillna(pd.to_numeric(lines["s_nom"], errors="coerce")),
        }
    )
    added = discretise_lines(plan, unit, float(settings["network"]["line_threshold"])).to_numpy()
    length = pd.to_numeric(lines["length"], errors="coerce").fillna(0.0).to_numpy()
    has = added > 0
    for column, per_m in (("x_eq", x_per_m), ("r_eq", r_per_m)):
        old = pd.to_numeric(lines[column], errors="coerce").to_numpy(float)
        new_circuit = per_m * np.maximum(length, 1.0)
        parallel = np.where(has & (new_circuit > 0) & (old > 0), 1.0 / (1.0 / old + added / new_circuit), old)
        lines[column] = parallel
    lines["b"] = pd.to_numeric(lines["b"], errors="coerce").fillna(0.0) + added * b_per_m * length
    lines["s_nom"] = plan["s_nom_mw"] + added * unit
    lines["circuits"] = pd.to_numeric(lines["circuits"], errors="coerce").fillna(1.0) + added
    lines["cep_circuits_added"] = added
    _write_csv(lines, target / "lines.csv")

    links_path = source / "links.csv"
    if links_path.exists():
        links = read_table(links_path)
        planned = result.links[result.links["link_id"].str.startswith("link:")].copy()
        planned["source_id"] = planned["link_id"].str.slice(len("link:"))
        added_link = (planned.set_index("source_id")["p_opt_mw"] - planned.set_index("source_id")["p_nom_mw"]).clip(
            lower=0.0
        )
        option = pd.Series(False, index=links.index)
        if projects is not None:
            option = links["link_id"].astype(str).isin(projects.removed_link_ids)
            links["tyndp_option"] = option
            links.loc[option, "p_nom"] = 0.0
        links["cep_added_mw"] = links["link_id"].astype(str).map(added_link).fillna(0.0)
        links["p_nom"] = pd.to_numeric(links["p_nom"], errors="coerce").fillna(0.0) + links["cep_added_mw"]
        # Removed projects exist downstream only if the CEP actually built them.
        links = links.loc[~(option & (links["p_nom"] < CANDIDATE_LINK_MIN_MW))]
        _write_csv(links, target / "links.csv")
    return target


def _circuit_parameters(lines: pd.DataFrame, templates: pd.DataFrame, default_unit: float):
    voltage = pd.to_numeric(lines["voltage"], errors="coerce").fillna(380.0)
    unit = np.full(len(lines), default_unit)
    r = np.zeros(len(lines))
    x = np.zeros(len(lines))
    b = np.zeros(len(lines))
    if templates.empty:
        return unit, r, x, b
    table = templates.assign(voltage_class=pd.to_numeric(templates["voltage_class"], errors="coerce")).dropna(
        subset=["voltage_class"]
    )
    classes = table["voltage_class"].to_numpy(float)
    nearest = np.abs(voltage.to_numpy(float)[:, None] - classes[None, :]).argmin(axis=1)
    rows = table.iloc[nearest].reset_index(drop=True)
    unit = pd.to_numeric(rows["template_s_nom_per_circuit_mva_median"], errors="coerce").fillna(default_unit).to_numpy()
    # Template "per_km" fields use the raw length unit (metres), like lines.csv.
    r = pd.to_numeric(rows["template_r_per_km_median"], errors="coerce").fillna(0.0).to_numpy()
    x = pd.to_numeric(rows["template_x_per_km_median"], errors="coerce").fillna(0.0).to_numpy()
    b = pd.to_numeric(rows["template_b_per_km_median"], errors="coerce").fillna(0.0).to_numpy()
    return unit, r, x, b


# --------------------------------------------------------------------------- renewables


def export_renewables(settings: dict, year: int, cells: pd.DataFrame) -> Path:
    """Write optimized cell capacities in the normal regionalization schema.

    ``cells`` contains cell_id, technology, bus_id, row_ix, col_ix and the
    existing_mw, added_mw and capacity_mw values used for the spatial export.
    """
    source = year_path(settings, "res.cells_dir", year)
    target = variant_path(source, settings)
    _copy_tree(source, target)
    bus_table = pd.read_csv(source / "res_capacity_bus.csv")
    keep = bus_table[~bus_table["technology"].isin(RES_CARRIERS)]
    lookup = bus_table.drop_duplicates("bus_id").set_index("bus_id")
    planned = cells.groupby(["bus_id", "technology"], as_index=False)[["existing_mw", "added_mw", "capacity_mw"]].sum()
    planned = planned.rename(
        columns={
            "existing_mw": "current_capacity_mw",
            "added_mw": "added_capacity_mw",
            "capacity_mw": "scenario_capacity_mw",
        }
    )
    for column in ("country", "market_node", "country_label"):
        if column in lookup:
            planned[column] = planned["bus_id"].map(lookup[column])
    out = pd.concat([keep, planned.reindex(columns=bus_table.columns)], ignore_index=True)
    out.to_csv(target / "res_capacity_bus.csv", index=False)

    with xr.open_dataset(source / "res_capacity_cells.nc") as ds:
        dataset = ds.load()
    shape = dataset["area_km2"].shape
    for technology in RES_CARRIERS:
        frame = cells[cells["technology"].eq(technology)]
        proxy_mask = frame.get("is_brownfield_proxy", pd.Series(False, index=frame.index))
        raster = frame.loc[~proxy_mask]
        proxies = frame.loc[proxy_mask].set_index("bus_id")
        prefix = f"{technology}_brownfield_proxy_"
        proxy_buses = None
        if prefix + "scenario_capacity_mw" in dataset:
            source_lookup = pd.read_csv(source / "res_bus_lookup.csv").set_index("bus_index")["bus_id"].astype(str)
            proxy_buses = source_lookup.reindex(dataset[prefix + "bus_index"].values)
            if proxy_buses.isna().any() or not set(proxies.index.astype(str)) <= set(proxy_buses):
                raise ValueError(f"Cannot match optimized {technology} weather-only brownfield sites")
        elif not proxies.empty:
            raise ValueError(f"Missing {technology} brownfield proxy schema in RES export source")
        for suffix, column in (("current", "existing_mw"), ("added", "added_mw"), ("scenario", "capacity_mw")):
            values = np.full(shape, np.nan)
            values[raster["row_ix"].to_numpy(int), raster["col_ix"].to_numpy(int)] = raster[column].to_numpy(float)
            dataset[f"{technology}_{suffix}_capacity_mw"] = (("y", "x"), values)
            if proxy_buses is not None:
                # Source proxies may have retired by this horizon. Explicit zero
                # prevents copied heuristic capacities from surviving the export.
                proxy_values = proxies[column].reindex(proxy_buses.to_numpy()).fillna(0.0).to_numpy(float)
                dataset[f"{prefix}{suffix}_capacity_mw"] = ((f"{technology}_brownfield_proxy",), proxy_values)
    temporary = target / "res_capacity_cells.nc.tmp"
    dataset.to_netcdf(temporary)
    temporary.replace(target / "res_capacity_cells.nc")
    return target


# --------------------------------------------------------------------------- BESS, powerplants, electrolysers


def export_bess(settings: dict, year: int, result: HorizonResult) -> Path:
    """Export bus-level battery MW and the corresponding fixed-duration MWh."""
    target = variant_domain_dir(settings, "bess", year)
    bess = result.bess[result.bess["optimal_mw"] > 1e-6]
    round_trip = bess["eta_charge"] * bess["eta_discharge"]
    frame = pd.DataFrame(
        {
            "target_year": year,
            "scenario": settings["targets"]["scenario"],
            "country": bess["model_country"],
            "bus_id": bess["bus_id"],
            "discharging_power_mw": bess["optimal_mw"],
            "charging_power_mw": bess["optimal_mw"],
            "capacity_mwh": bess["energy_mwh"],
            "eff": round_trip,
            "effective_capacity_mw": bess["optimal_mw"],
            "capacity_mw": bess["optimal_mw"],
            "current_allocated_mw": bess["brownfield_mw"],
            "added_allocated_mw": bess["added_mw"].clip(lower=0.0),
            "technology": "battery",
            "n_units": 1,
            "unit_capacity_mw": bess["optimal_mw"],
            "unit_id": "battery|" + bess["model_country"].astype(str) + "|" + bess["bus_id"].astype(str),
            "spatial_allocation_level": "cep",
        }
    )
    _write_csv(frame, target / "bess_capacity_country_bus.csv")
    return target


def export_powerplants(settings: dict, year: int, result: HorizonResult) -> Path:
    """Replace planned gas groups while inheriting the remaining thermal fleet."""
    normal_root = year_path(settings, "normal.powerplants_root", year)
    source = normal_root / f"target_year_{year}" / settings["network_case"]
    target_root = export_domain_root(settings, "powerplants")
    target = variant_domain_dir(settings, "powerplants", year)
    _copy_tree(source, target)
    parameters = (year_path(settings, "targets.thermal_parameters_csv", year)
                  if settings.get("targets", {}).get("thermal_parameters_csv")
                  else normal_root / f"thermal_parameters_{year}_consolidated.csv")
    if parameters.exists():
        target_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(parameters, target_root / f"thermal_parameters_{year}_consolidated.csv")

    groups = read_table(source / "thermal" / "thermal_groups.csv")
    planned_types = {
        rule["technology"].upper(): carrier for carrier, rule in settings["normal"]["planned_thermal"].items()
    }
    is_planned = groups["fuel_code"].astype(str).eq("B04") & groups["tech_norm"].astype(str).str.upper().isin(
        planned_types
    )
    kept = groups[~is_planned]
    templates = groups[is_planned]
    rows = []
    gas = result.gas[result.gas["optimal_mw"] > 1e-6]
    for index, unit in enumerate(gas.itertuples(index=False), start=1):
        tech = next(k for k, v in planned_types.items() if v == unit.carrier)
        candidates = templates[templates["tech_norm"].astype(str).str.upper().eq(tech)]
        if candidates.empty:
            raise ValueError(f"the normal variant has no {tech} group to use as template for planned {unit.carrier}")
        same_country = candidates[candidates["country"].astype(str).eq(str(unit.model_country))]
        pool = same_country if not same_country.empty else candidates
        # A condensing unit is the better template for new plants than a CHP group.
        condensing = pool[~pool["chp"].astype(str).str.lower().isin(["true", "1"])]
        template = (condensing if not condensing.empty else pool).iloc[0].copy()
        unit_size = float(pd.to_numeric(template["installed_capacity_mw"], errors="coerce") or 100.0)
        n_units = max(1, math.ceil(float(unit.optimal_mw) / max(unit_size, 1e-6) - 1e-9))
        template["group_id"] = f"grp|{unit.model_country}|{unit.bus_id}|B04|{tech}|cep|{index:06d}"
        template["country"] = unit.model_country
        template["bus_id"] = unit.bus_id
        template["n_units"] = n_units
        template["installed_capacity_mw"] = float(unit.optimal_mw) / n_units
        template["cap_total_mw"] = float(unit.optimal_mw)
        template["chp"] = False
        template["fallback_stage"] = "cep"
        rows.append(template)
    out = pd.concat([kept, pd.DataFrame(rows)], ignore_index=True)
    imputation = settings.get("thermal_parameter_imputation", {})
    if imputation.get("countries"):
        from planning.artifacts import file_sha256 as sha256
        historical = year_path(settings, "thermal_parameter_imputation.historical_csv", year)
        supplemented, provenance = complete_gas_parameters(
            read_table(parameters), out, year, imputation["countries"],
            historical=read_table(historical) if historical is not None else None,
            donor_countries=modeled_source_countries(
                out, Path(settings["project_root"]) / f"grid/target_year_{year}" / settings["network_case"]))
        parameter_target = target_root / f"thermal_parameters_{year}_consolidated.csv"
        if provenance:
            _write_csv(supplemented, parameter_target)
        # Refresh the proof even when a new source now supplies the missing row.
        # Otherwise a repeated export could retain an obsolete imputation claim.
        write_json(target_root / f"thermal_parameters_{year}_imputation.json",
                   {"source": str(parameters), "source_sha256": sha256(parameters),
                    "historical_source": str(historical) if historical is not None else None,
                    "historical_sha256": sha256(historical) if historical is not None else None,
                    "output_sha256": sha256(parameter_target), "estimates": provenance})
    _write_csv(out, target / "thermal" / "thermal_groups.csv")
    for stale in ("thermal_units.csv", "thermal_bus_allocations.csv"):
        path = target / "thermal" / stale
        if path.exists():
            path.unlink()
    return target


def export_electrolysers(settings: dict, year: int, result: HorizonResult) -> Path:
    """Write optimized bus shares and H2 storage sized from weekly energy swings."""
    root = Path(str(settings["project_root"]))
    normal_root = (year_path(settings, "normal.electrolyser_root", year)
                   if settings.get("normal", {}).get("electrolyser_root") else root / "electrolyser")
    source = normal_root / f"target_year_{year}"
    target = variant_domain_dir(settings, "electrolyser", year, include_case=False)
    if settings.get("model_layout") == "flat":
        target.mkdir(parents=True, exist_ok=True)
        for path in source.iterdir():
            if path.is_file():
                shutil.copy2(path, target / path.name)
        _copy_tree(source / settings["network_case"], target)
    else:
        _copy_tree(source, target)
    frame = result.electrolysers.copy()
    frame = frame[frame["power_mw"] > 1e-6]
    out = frame[["country", "bus_id", "power_mw"]].rename(columns={"bus_id": "connection_bus_id"})
    _write_csv(out, variant_domain_dir(settings, "electrolyser", year) / "electrolyser_bus.csv")
    power_path = target / "electrolyser_power.csv"
    if power_path.exists() and not result.h2_weeks.empty:
        fraction = float(settings["hydrogen"]["reference_soc_fraction"])
        required = h2_storage_requirement_mwh(result.h2_weeks, fraction)
        power = read_table(power_path)
        _write_csv(size_h2_storage(power, required), power_path)
        write_json(
            target / "h2_storage.json",
            {
                "reference_soc_fraction": fraction,
                "max_swing_up_mwh": float(result.h2_weeks["swing_up_mwh"].max()),
                "max_swing_down_mwh": float(result.h2_weeks["swing_down_mwh"].max()),
                "required_capacity_mwh": required,
                "tyndp_capacity_mwh": float(pd.to_numeric(power["capacity_mwh"], errors="coerce").fillna(0.0).sum()),
            },
        )
    return target


def h2_storage_requirement_mwh(h2_weeks: pd.DataFrame, reference_fraction: float) -> float:
    """EU store that holds every planned intra-week swing around the anchor level.

    FC-RUC starts each week at ``reference_fraction`` of the capacity, so the
    store needs that share below the anchor and the rest above it.
    """
    if not 0.0 < reference_fraction < 1.0:
        raise ValueError("hydrogen.reference_soc_fraction must lie in (0, 1)")
    down = float(h2_weeks["swing_down_mwh"].max()) / reference_fraction
    up = float(h2_weeks["swing_up_mwh"].max()) / (1.0 - reference_fraction)
    return max(down, up, 0.0)


def size_h2_storage(power: pd.DataFrame, required_mwh: float) -> pd.DataFrame:
    """Raise the TYNDP H2 store to ``required_mwh``, the extra split by electrolyser power.

    Only rows with electrolyser power count, as fc-ruc-dcopf drops the others.
    The TYNDP value is kept in ``capacity_mwh_tyndp``.
    """
    out = power.copy()
    tyndp = pd.to_numeric(out["capacity_mwh"], errors="coerce").fillna(0.0)
    mw = pd.to_numeric(out["power_mw"], errors="coerce").fillna(0.0).clip(lower=0.0)
    extra = max(0.0, required_mwh - float(tyndp[mw > 0.0].sum()))
    share = mw / mw.sum() if mw.sum() > 0.0 else mw
    out["capacity_mwh_tyndp"] = tyndp
    out["capacity_mwh"] = tyndp + extra * share
    return out


# --------------------------------------------------------------------------- time series


def export_timeseries(
    settings: dict,
    year: int,
    cells: pd.DataFrame,
    alpha: pd.DataFrame,
    weather_years: list[int],
) -> Path:
    """Copy the normal store for this case and write the planned RES partitions."""
    normal_root = year_path(settings, "normal.timeseries_root", year)
    target_root = variant_timeseries_root(settings, year)
    case = settings["network_case"]
    import json
    source_manifest_path = normal_root / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8-sig")) if source_manifest_path.is_file() else {}
    target_manifest_path = target_root / "manifest.json"
    # Re-exporting one horizon must retain declarations for other completed
    # horizons sharing the store. A normal-store declaration is not CEP proof.
    previous_exports = (json.loads(target_manifest_path.read_text(encoding="utf-8-sig")).get("cep_exports", {})
                        if target_manifest_path.is_file() else {})
    if not isinstance(previous_exports, dict):
        raise ValueError("Invalid CEP export declarations in time-series manifest")
    source_manifest.pop("cep_exports", None)
    if previous_exports:
        source_manifest["cep_exports"] = previous_exports

    def copy_profiles(relative):
        """Copy just this family, including a previously compacted source store."""
        indexed = source_manifest.get("compact_partitions", {})
        if not indexed:
            _copy_tree(normal_root / relative, target_root / relative)
            return
        for name in indexed:
            if name.startswith(relative.as_posix().rstrip("/") + "/"):
                destination = windows_io_path(target_root / name)
                destination.parent.mkdir(parents=True, exist_ok=True)
                table = pa.Table.from_pandas(read_parquet_partition(normal_root / name), preserve_index=False)
                # Reconstruct the logical partition's provenance as well as its
                # values, including source-specific calendar imputation tags.
                table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                                       **partition_metadata(normal_root / name)})
                pq.write_table(table, destination, compression="zstd")

    for dataset in ("load", "other_res_availability", "other_nonres_availability"):
        copy_profiles(Path("hourly") / dataset / f"target_year={year}" / f"network_case={case}")
    for dataset in ("dsr_band_availability", "h2_country"):
        copy_profiles(Path("hourly") / dataset / f"target_year={year}")
    for exogenous in settings["normal"]["exogenous_res_technologies"]:
        copy_profiles(Path("hourly/res") / f"target_year={year}" / f"network_case={case}" / f"technology={exogenous}")
    for relative in (
        Path("weekly") / "hydro" / f"target_year={year}" / f"network_case={case}",
        Path("metadata") / "dsr_units" / f"target_year={year}" / f"network_case={case}",
        Path("metadata") / "dsr_price_bands" / f"target_year={year}",
    ):
        copy_profiles(relative)
    # A source index cannot describe a newly exported subset or planned RES.
    source_manifest.pop("compact_partitions", None)
    source_manifest.pop("storage_format", None)
    write_json(target_root / "manifest.json", source_manifest)

    atlite_dir = year_path(settings, "res.atlite_dir", year)
    alpha_lookup = (
        alpha.set_index(["technology", "weather_year", "model_country"])["alpha"] if not alpha.empty else None
    )
    for wy in weather_years:
        load_path = (
            normal_root / "hourly" / "load" / f"target_year={year}" / f"network_case={case}" / f"weather_year={wy}"
        )
        load = read_parquet_partition(load_path / "data.parquet")
        stamps = load[[column for column in ("timestamp", "timestep") if column in load.columns]]
        for technology in RES_CARRIERS:
            tech_cells = cells[cells["technology"].eq(technology) & (cells["capacity_mw"] > 0.0)].reset_index(drop=True)
            buses = sorted(tech_cells["bus_id"].astype(str).unique())
            matrix = np.zeros((HOURS_PER_YEAR, len(buses)))
            if len(tech_cells):
                cf = rc.read_cell_cf(atlite_dir, technology, wy, tech_cells)
                scale = np.ones(len(tech_cells))
                if alpha_lookup is not None:
                    scale = np.array(
                        [
                            float(alpha_lookup.get((technology, wy, country), 1.0))
                            for country in tech_cells["model_country"].astype(str)
                        ]
                    )
                generation = np.clip(cf * scale[None, :], 0.0, 1.0) * tech_cells["capacity_mw"].to_numpy(float)[None, :]
                column = tech_cells["bus_id"].astype(str).map({bus: i for i, bus in enumerate(buses)}).to_numpy()
                np.add.at(matrix.T, column, generation.T)
            frame = pd.concat([stamps.reset_index(drop=True), pd.DataFrame(matrix, columns=buses)], axis=1)
            path = (
                target_root
                / "hourly"
                / "res"
                / f"target_year={year}"
                / f"network_case={case}"
                / f"technology={technology}"
                / f"weather_year={wy}"
                / "data.parquet"
            )
            # A share may transiently report EEXIST while its directory stat
            # is unavailable. Retry mkdir and the full partition write together.
            io_path = windows_io_path(path)
            def write_partition():
                io_path.parent.mkdir(parents=True, exist_ok=True)
                frame.to_parquet(io_path, index=False, compression="zstd")
            retry_io(write_partition)
    if settings.get("storage_layout") == "compact":
        compact_timeseries_store(target_root, remove_sources=True)
    # The existing store manifest also carries CEP export provenance. Publish
    # only after writing/compacting the data; readers pin this containing file.
    metadata = {"target_year": year, "network_case": case, "weather_years": weather_years, "source": "planning_cep"}
    manifest = json.loads(target_manifest_path.read_text(encoding="utf-8-sig"))
    manifest.setdefault("cep_exports", {})[str(year)] = metadata
    atomic_write_json(target_manifest_path, manifest)
    saved = json.loads(target_manifest_path.read_text(encoding="utf-8-sig"))
    if saved.get("cep_exports", {}).get(str(year)) != metadata:
        raise ValueError("CEP export declaration read-back verification failed")
    legacy = target_root / f"cep_manifest_{year}.json"
    if legacy.is_file():
        try:
            retry_io(lambda: legacy.unlink(missing_ok=True))
        except OSError as error:
            LOG.warning("Embedded export declaration still has legacy copy %s: %s", legacy, error)
    return target_root


def calibration_for_years(
    settings: dict, year: int, cells: pd.DataFrame, cluster_map, weather_years: list[int]
) -> pd.DataFrame:
    """Calibration factors for export weather years that were not planned."""
    from planning.inputs import res_class_inputs

    *_, alpha = res_class_inputs(
        settings, year, weather_years, cells, cluster_map, int(settings["time"]["block_hours"])
    )
    return alpha
