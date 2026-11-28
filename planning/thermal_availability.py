"""CEP preprocessing: empirical FO scenarios, frozen maintenance, fleet projection.

An explicit reference fleet provides maintenance calendars for target-year
blocks. It may be the raw 2025 fleet or a completed preceding CEP maintenance
case. Forced outages use target-country/category statistics. New gas
uses common country/technology fleet fractions. Every calendar proxy is
reported; an uncovered fuel is an error, never availability=1.

The lifecycle is deliberately two-stage: ``prepare_scenario`` may freeze forced
paths while maintenance is still running; ``freeze_maintenance`` admits a
finished schedule, after which the same forced draws are combined with it.
``load_cep_availability`` projects these immutable unit-level inputs to the LP.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from planning.common import HOURS_PER_YEAR, network_country_map, read_table, year_path
from planning.forced_outages import (
    EmpiricalParameters,
    canonical_units,
    compose_availability,
    monthly_outage_expectation,
    sha256,
    simulate_full_outages,
    simulate_monthly_full_outages,
    statistics_files,
    unit_rng,
)

VERSION = 1


class MaintenancePending(RuntimeError):
    """FO scenarios may be prepared, but no complete CEP availability is ready."""


def maintenance_settings(settings: dict, year: int) -> dict:
    """Resolve an explicit target-year maintenance source without changing settings.

    Once ``maintenance_sources`` is configured every requested horizon must have
    an entry. Missing 2040 data must not silently inherit the global 2025 plan.
    Native file names and the calendar convention inherit the common settings.
    """
    config = settings["thermal_outages"]
    sources = config.get("maintenance_sources")
    if sources is None or sources == {}:
        return settings
    if not isinstance(sources, dict):
        raise ValueError("thermal_outages.maintenance_sources must be a year mapping")
    matches = [value for key, value in sources.items() if str(key) == str(int(year))]
    if len(matches) != 1 or not isinstance(matches[0], dict):
        raise ValueError(f"Exactly one maintenance source is required for target year {year}")
    source = matches[0]
    required = {"reference_units_csv", "run_dir", "calendar_year"}
    # A concrete fleet/calendar is sufficient to freeze raw forced draws while
    # maintenance runs. An explicit null run_dir is never a completed plan.
    if (not required.issubset(source)
            or any(source.get(key) in (None, "") for key in required - {"run_dir"})):
        raise ValueError(f"Maintenance source {year} needs {sorted(required)}")
    allowed = set(config["maintenance"]) | {"reference_units_csv", "calendar"}
    if set(source) - allowed:
        raise ValueError(f"Unknown maintenance source fields: {sorted(set(source) - allowed)}")
    source_year = source["calendar_year"]
    if isinstance(source_year, bool) or int(source_year) != float(source_year) or not 1900 <= int(source_year) <= int(year):
        raise ValueError("Maintenance source calendar_year must be an integer no later than its target year")
    maintenance = {**config["maintenance"], **{key: value for key, value in source.items()
                                             if key != "reference_units_csv"}}
    return {**settings, "thermal_outages": {**config, "maintenance": maintenance,
                                            "reference_units_csv": source["reference_units_csv"]}}


def _json(path: Path, payload: dict):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _digest(payload: dict) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _scenario_file(root: Path, name: str, weather_year: int | None) -> Path:
    """Short weather labels separate flat profiles; identity stays in JSON."""
    name = Path(name)
    return root / (name.name if weather_year is None else f"{name.stem}_{int(weather_year)}{name.suffix}")


def _stored_weather(status: dict) -> int | None:
    stem = Path(status["forced_manifest"]).stem
    return int(stem.removeprefix("forced_manifest_")) if stem.startswith("forced_manifest_") else None


def reference_fleet(units: pd.DataFrame, source_to_model: dict[str, str]) -> pd.DataFrame:
    """Prototypes reuse the size/maintenance distribution of the reference gas fleet.

    Independent CCGT/OCGT draws use the correct technology's outage parameters.
    All candidate buses of a model country receive the SAME prototype profile,
    so location cannot be chosen merely to exploit a favourable random seed.
    """
    base = units.copy()
    base["model_country"] = base.country.map(lambda c: source_to_model.get(c, c))
    base["maintenance_unit_id"] = base.plant_id
    base["profile_kind"] = "reference"
    parts = [base]
    gas = base.loc[base.fuel_code.eq("B04")]
    for carrier in ("ccgt", "ocgt"):
        prototype = gas.copy()
        prototype["plant_id"] = carrier + "|prototype|" + prototype.plant_id
        prototype["tech_norm"] = carrier.upper()
        prototype["profile_kind"] = carrier
        parts.append(prototype)
    return pd.concat(parts, ignore_index=True).sort_values("plant_id").reset_index(drop=True)


def forecast_fleet(reference: pd.DataFrame, target: pd.DataFrame,
                   source_to_model: dict[str, str], seed: int) -> pd.DataFrame:
    """Keep target block sizes/counts; transfer maintenance through explicit donors.

    A donor is a calendar proxy, not a claim of physical plant identity. Within
    each compatible pool, deterministic shuffled cycles use all donors before
    reusing one. No nonexistent 2025 Polish nuclear fleet is silently assumed.
    """
    if "group_id" not in target or target.group_id.isna().any():
        raise ValueError("Target simulation units need their native group_id")
    reference = reference.copy()
    reference["model_country"] = reference.country.map(lambda c: source_to_model.get(c, c))
    target = target.copy()
    target["model_country"] = target.country.map(lambda c: source_to_model.get(c, c))
    cycles, cursor = {}, {}
    donors, mappings, donor_mw = [], [], []
    for row in target.itertuples(index=False):
        if row.plant_id in set(reference.plant_id):
            pool = reference.loc[reference.plant_id.eq(row.plant_id)]
            if not (pool.fuel_code.eq(row.fuel_code) & pool.tech_norm.eq(row.tech_norm)).all():
                raise ValueError(f"Conflicting physical plant identity {row.plant_id}")
            method = "same_plant_id"
        else:
            fuel = reference.fuel_code.eq(row.fuel_code)
            country = reference.model_country.eq(row.model_country)
            tech = reference.tech_norm.eq(row.tech_norm)
            candidates = [
                (fuel & country & tech & reference.bus_id.eq(row.bus_id), "bus_fuel_technology"),
                (fuel & country & tech, "country_fuel_technology"),
                (fuel & country, "country_fuel"),
                (fuel & tech, "all_countries_fuel_technology"),
                (fuel, "all_countries_fuel"),
            ]
            match = next(((mask, label) for mask, label in candidates if mask.any()), None)
            if match is None:
                raise ValueError(f"No maintenance donor with fuel {row.fuel_code} for {row.plant_id}")
            pool, method = reference.loc[match[0]], match[1]
        key = tuple(pool.plant_id)
        if key not in cycles:
            cycles[key] = unit_rng(seed, "|".join(key), "maintenance_donors").permutation(len(pool))
            cursor[key] = 0
        donor = pool.iloc[cycles[key][cursor[key] % len(pool)]]
        cursor[key] += 1
        donors.append(str(donor.plant_id))
        donor_mw.append(float(donor.installed_capacity_mw))
        mappings.append(method)
    target["maintenance_unit_id"] = donors
    target["maintenance_mapping"] = mappings
    target["maintenance_donor_capacity_mw"] = donor_mw
    target["profile_kind"] = np.where(
        target.fuel_code.eq("B04") & target.tech_norm.isin(["CCGT", "OCGT"]),
        target.tech_norm.str.lower(), "target")
    return target.reset_index(drop=True)


def maintenance_from_hourly(frame: pd.DataFrame, units: pd.DataFrame) -> np.ndarray:
    """Complete unit x 8760 table: plant_id,timestep,planned_unavailable_pu."""
    required = {"plant_id", "timestep", "planned_unavailable_pu"}
    if not required.issubset(frame):
        raise ValueError(f"Hourly maintenance needs {sorted(required)}")
    if frame.duplicated(["plant_id", "timestep"]).any():
        raise ValueError("Duplicate hourly maintenance records")
    if set(frame.plant_id.astype(str)) != set(units.plant_id):
        raise ValueError("Hourly maintenance unit IDs differ from the reference fleet")
    steps = pd.to_numeric(frame.timestep, errors="raise").to_numpy(float)
    if not np.isfinite(steps).all() or (steps != np.floor(steps)).any():
        raise ValueError("Maintenance timesteps must be integer hours")
    matrix = frame.pivot(index="plant_id", columns="timestep", values="planned_unavailable_pu")
    if set(matrix.columns) != set(range(1, HOURS_PER_YEAR + 1)):
        raise ValueError("Maintenance must cover hours 1..8760 exactly")
    values = matrix.reindex(index=units.plant_id, columns=range(1, HOURS_PER_YEAR + 1)).to_numpy(np.float32)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Incomplete/invalid planned maintenance shares")
    return values


def retained_gas_units(settings, year):
    """Use exactly CEP's raw-2025 survival rule, rather than inventing blocks."""
    from planning import brownfield as bf
    from planning.costs import load_technology_data, planning_costs
    raw = year_path(settings, "brownfield.plants_csv", year)
    costs_path = year_path(settings, "costs.technology_data_csv", year)
    grid = year_path(settings, "grid_dir", year)
    costs = planning_costs(load_technology_data(costs_path, settings["costs"]["discount_rate"]),
                           settings["costs"]["technologies"], settings["costs"]["length_factor"])
    cfg = settings["brownfield"]
    survivors = bf.surviving_plants(bf.read_raw_plants(raw), carrier_rules=cfg["carriers"],
                                   lifetimes={**cfg["default_lifetime_years"], **costs.lifetime_years},
                                   base_year=int(settings["base_year"]), target_year=int(year))
    survivors = bf.attach_reduced_bus(survivors, read_table(grid / "bus_map.csv").astype(str))
    countries = read_table(grid / "buses.csv").set_index("bus_id").country
    gas = survivors.loc[survivors.carrier.isin(["ccgt", "ocgt"])].copy()
    units = pd.DataFrame({"plant_id": "raw_2025|" + gas.id.astype(str),
                          "country": gas.bus_id.map(countries), "bus_id": gas.bus_id,
                          "fuel_code": "B04", "tech_norm": gas.carrier.str.upper(),
                          "installed_capacity_mw": gas.Capacity,
                          "group_id": "retained|" + gas.carrier + "|" + gas.bus_id})
    paths = [raw, costs_path, grid / "bus_map.csv", grid / "buses.csv"]
    return units, {str(path): sha256(path) for path in paths}


def supplement_retained_gas(fleet, reference, retained, source_to_model, seed):
    """Only missing gas country/technology profiles use actual surviving units."""
    fleet = fleet.copy()
    if "simulation_origin" not in fleet:
        fleet["simulation_origin"] = "target_year_fleet"
    retained = retained.copy()
    retained["model_country"] = retained.country.map(lambda c: source_to_model.get(c, c))
    known = set(zip(fleet.model_country, fleet.profile_kind))
    keep = [(str(row.model_country), str(row.tech_norm).lower()) not in known
            for row in retained.itertuples(index=False)]
    missing = retained.loc[keep]
    if missing.empty:
        return fleet
    extra = forecast_fleet(reference, canonical_units(missing), source_to_model, seed)
    extra["simulation_origin"] = "retained_raw_2025_fleet"
    return pd.concat([fleet, extra], ignore_index=True).sort_values("plant_id").reset_index(drop=True)


def supplement_reference_gas(fleet, reference, source_to_model):
    """Keep previously built gas in the current maintenance/FO simulation.

    A technology can be absent from the next native target fleet even though
    CEP carries its investments forward. The preceding maintenance fleet then
    supplies its real units and their newly optimized calendars; borrowing the
    old horizon's already-combined availability would retain the old calendar.
    """
    reference = reference.copy()
    reference["model_country"] = reference.country.map(lambda c: source_to_model.get(c, c))
    gas = reference.loc[reference.fuel_code.eq("B04") & reference.tech_norm.isin(["CCGT", "OCGT"])].copy()
    known = set(zip(fleet.model_country, fleet.profile_kind))
    gas = gas.loc[[(row.model_country, row.tech_norm.lower()) not in known
                   for row in gas.itertuples(index=False)]]
    if gas.empty:
        return fleet
    if gas.plant_id.isin(fleet.plant_id).any():
        raise ValueError("Conflicting maintenance-reference gas unit identities")
    gas["maintenance_unit_id"] = gas.plant_id
    gas["maintenance_mapping"] = "same_plant_id"
    gas["maintenance_donor_capacity_mw"] = gas.installed_capacity_mw
    gas["profile_kind"] = gas.tech_norm.str.lower()
    gas["simulation_origin"] = "current_maintenance_reference_fleet"
    return pd.concat([fleet, gas], ignore_index=True).sort_values("plant_id").reset_index(drop=True)


def maintenance_from_native(schedule: pd.DataFrame, mapping: pd.DataFrame,
                            units: pd.DataFrame, calendar_year: int, calendar="calendar_year") -> np.ndarray:
    """Native maint_units events and explicit model-week -> calendar-week map.

    w17_w16 follows FRS: fixed 168-hour model weeks, last week 192 hours.
    Legacy calendar modes use ISO weeks (53 capped at 52), without Feb 29.
    """
    required = {"unit_id", "week_start", "revision_dur"}
    if not required.issubset(schedule):
        raise ValueError(f"Native schedule needs {sorted(required)}")
    from planning.chronology import native_maintenance_weeks
    model_week = native_maintenance_weeks(mapping, calendar_year, calendar)
    positions = {item: i for i, item in enumerate(units.plant_id)}
    unknown = set(schedule.unit_id.astype(str)) - set(positions)
    if unknown:
        raise ValueError(f"Maintenance references unknown units: {sorted(unknown)[:5]}")
    result = np.zeros((len(units), HOURS_PER_YEAR), dtype=np.float32)
    for row in schedule.itertuples(index=False):
        start, duration = float(row.week_start), float(row.revision_dur)
        if not np.isfinite([start, duration]).all() or start != int(start) or duration != int(duration):
            raise ValueError("Maintenance start/duration must be integer weeks")
        if not 1 <= start <= 52 or not 1 <= duration <= 52:
            raise ValueError("Maintenance start/duration outside 1..52")
        covered = ((model_week - int(start)) % 52) < int(duration)
        index = positions[str(row.unit_id)]
        if (result[index, covered] != 0).any():
            raise ValueError(f"Overlapping maintenance revisions for {row.unit_id}")
        result[index, covered] = 1.
    return result


def freeze_maintenance(settings: dict, year: int) -> Path:
    """Operator calls this only after the selected maintenance run has finished.

    Immutable snapshot, verified by content hashes outside the maintenance run.
    A native plan must have a feasible incumbent and a complete fleet table; missing
    event rows then mean no scheduled revision, not unknown unit coverage.
    """
    settings = maintenance_settings(settings, year)
    config = settings["thermal_outages"]["maintenance"]
    source = year_path(settings, "thermal_outages.maintenance.run_dir", year)
    if source is None:
        raise MaintenancePending("Set thermal_outages.maintenance.run_dir to the finished run")
    units_path = year_path(settings, "thermal_outages.reference_units_csv", year)
    units = canonical_units(read_table(units_path))
    filenames = ([config["hourly_csv"]] if config["format"] == "hourly" else
                 [config["schedule_csv"], config["units_csv"], config["week_mapping_csv"], config["metrics_csv"]])
    from planning import network_maintenance as tms
    if tms.enabled(settings):
        if config["format"] != "native":
            raise ValueError("Network maintenance requires a native completed GMS/TMS run")
        filenames += list(tms.NATIVE_FILES)
    before = {name: sha256(source / name) for name in filenames}
    if config["format"] == "hourly":
        planned = maintenance_from_hourly(read_table(source / config["hourly_csv"]), units)
    elif config["format"] == "native":
        metrics = read_table(source / config["metrics_csv"])
        if metrics.empty or "sol_count" not in metrics or not (pd.to_numeric(metrics.sol_count) > 0).all():
            raise ValueError("Maintenance run has no feasible incumbent")
        native = canonical_units(read_table(source / config["units_csv"]))
        lookup = native.set_index("plant_id").installed_capacity_mw
        if not set(units.plant_id).issubset(lookup.index):
            raise ValueError("Maintenance fleet does not cover the configured reference fleet")
        if not np.allclose(lookup.reindex(units.plant_id), units.installed_capacity_mw, rtol=1e-6, atol=.01):
            raise ValueError("Maintenance/reference unit capacities differ")
        for column in ("country", "bus_id", "fuel_code", "tech_norm"):
            actual = native.set_index("plant_id")[column].reindex(units.plant_id).to_numpy(str)
            if not np.array_equal(actual, units[column].to_numpy(str)):
                raise ValueError(f"Maintenance/reference unit {column} differs")
        schedule = read_table(source / config["schedule_csv"])
        if not set(schedule.unit_id.astype(str)).issubset(set(native.plant_id)):
            raise ValueError("Native maintenance events contain unknown fleet IDs")
        schedule = schedule.loc[schedule.unit_id.astype(str).isin(units.plant_id)]
        planned = maintenance_from_native(schedule, read_table(source / config["week_mapping_csv"]),
                                          units, int(config["calendar_year"]), config.get("calendar", "calendar_year"))
    else:
        raise ValueError("maintenance.format must be native or hourly")
    network_arrays, network_source = tms.read_native_snapshot(source, config) if tms.enabled(settings) else (None, None)
    after = {name: sha256(source / name) for name in filenames}
    if before != after:
        raise MaintenancePending("Maintenance inputs changed while reading; wait for completion")
    payload = {"version": VERSION, "source_dir": str(source), "source_sha256": before,
               "reference_units_sha256": sha256(units_path), "config": config}
    if network_source is not None:
        payload["network_source"] = network_source
    if settings["thermal_outages"].get("maintenance_sources"):
        payload.update(target_year=int(year), maintenance_source_year=int(config["calendar_year"]))
    base = year_path(settings, "thermal_outages.output_dir", year)
    identity = _digest(payload)
    root = base / f"maintenance_{identity}"
    legacy = base / "maintenance" / identity
    if not root.exists() and legacy.is_dir():
        root = legacy
    if settings.get("storage_layout") == "compact" and (
            (base / "planned.npz").is_file() or not root.is_dir()):
        # An already migrated flat snapshot takes precedence over old folders,
        # including empty directories that a network share could not remove.
        root = base
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "planned.npz"
    if not archive.exists():
        np.savez_compressed(archive, plant_id=units.plant_id.to_numpy(str), planned_unavailable_pu=planned)
    else:
        with np.load(archive, allow_pickle=False) as stored:
            if (not np.array_equal(stored["plant_id"], units.plant_id.to_numpy(str))
                    or not np.array_equal(stored["planned_unavailable_pu"], planned)):
                raise ValueError("Existing maintenance snapshot differs from verified source data")
    payload.update(status="complete", planned_sha256=sha256(archive), snapshot=str(archive))
    if network_arrays is not None:
        network_path = root / "network.npz"
        if network_path.exists():
            with np.load(network_path, allow_pickle=False) as stored:
                if set(stored.files) != set(network_arrays) or any(
                        not np.array_equal(stored[name], value) for name, value in network_arrays.items()):
                    raise ValueError("Frozen TMS snapshot differs from verified source data")
        else:
            temporary = network_path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, **network_arrays)
            temporary.replace(network_path)
        payload["network_maintenance"] = {**network_source, "snapshot": str(network_path), "sha256": sha256(network_path)}
    marker = year_path(settings, "thermal_outages.output_dir", year) / "maintenance_ready.json"
    _json(marker, payload)
    return marker


def require_maintenance_ready(settings, year):
    """Read-only admission shared by preprocessing and production preflight."""
    from planning.chronology import calendar
    settings = maintenance_settings(settings, year)
    config = settings["thermal_outages"]
    if not config["maintenance"].get("run_dir"):
        raise MaintenancePending("Set maintenance.run_dir to the new completed run and finalize maintenance")
    if config["maintenance"].get("calendar", "calendar_year") != calendar(settings):
        raise MaintenancePending("Maintenance and CEP planning calendars must match")
    marker = year_path(settings, "thermal_outages.output_dir", year) / "maintenance_ready.json"
    if not marker.exists():
        raise MaintenancePending("Finished maintenance snapshot is still required")
    ready = json.loads(marker.read_text(encoding="utf-8-sig"))
    if config.get("maintenance_sources") and (
            ready.get("target_year") != int(year)
            or ready.get("maintenance_source_year") != int(config["maintenance"]["calendar_year"])):
        raise MaintenancePending("Maintenance snapshot belongs to a different target/source year; finalize maintenance")
    units_path = year_path(settings, "thermal_outages.reference_units_csv", year)
    if (ready.get("status") != "complete" or ready.get("reference_units_sha256") != sha256(units_path)
            or ready.get("config") != config["maintenance"]):
        raise MaintenancePending("Maintenance snapshot does not match current reference fleet/configuration or was invalidated")
    if sha256(Path(ready["snapshot"])) != ready["planned_sha256"]:
        raise ValueError("Maintenance snapshot checksum mismatch")
    from planning.network_maintenance import enabled
    if enabled(settings):
        network = ready.get("network_maintenance")
        if not network:
            raise MaintenancePending("Frozen TMS is missing; finalize the completed GMS/TMS run again")
        if (network.get("calendar") != calendar(settings)
                or network.get("source_year") != int(config["maintenance"]["calendar_year"])):
            raise MaintenancePending("Frozen TMS belongs to a different calendar/source year")
        if sha256(Path(network["snapshot"])) != network["sha256"]:
            raise ValueError("TMS snapshot checksum mismatch")
    return ready


def prepare_scenario(settings: dict, year: int, weather_year: int, *, allow_new_draws=True) -> tuple[Path, dict]:
    """Create or verify one content-addressed outage scenario and its readiness.

    Seed, fleet, statistics and chronology determine the forced-path identity.
    Maintenance gets a separate checksum, so completing or replacing its plan
    does not redraw forced events. ``allow_new_draws=False`` is used when a
    later myopic horizon must reuse an already accepted earlier gas profile.
    """
    from planning.chronology import calendar, period_metadata, timestamps
    settings = maintenance_settings(settings, year)
    config = settings["thermal_outages"]
    if not config.get("enabled"):
        raise ValueError("thermal_outages.enabled must be true")
    seasonality = config.get("seasonality", "annual")
    # Validate even on cache hits, before creating any scenario artifacts.
    source_files = statistics_files(seasonality)
    if config["maintenance"].get("calendar", "calendar_year") != calendar(settings):
        raise ValueError("Maintenance and CEP planning calendars must match")
    units_path = year_path(settings, "thermal_outages.reference_units_csv", year)
    statistics = year_path(settings, "thermal_outages.statistics_dir", year)
    grid = year_path(settings, "grid_dir", year)
    countries = network_country_map(grid)
    units = canonical_units(read_table(units_path))
    target_path = year_path(settings, "thermal_outages.simulation_units_csv", year)
    fleet = (reference_fleet(units, countries.source_to_target) if target_path is None else
             forecast_fleet(units, canonical_units(read_table(target_path)), countries.source_to_target, config["seed"]))
    include_reference_gas = config.get("include_reference_gas", bool(config.get("maintenance_sources")))
    if target_path is not None and include_reference_gas:
        fleet = supplement_reference_gas(fleet, units, countries.source_to_target)
    retained_sources = None
    if target_path is not None and config.get("include_retained_brownfield", False):
        retained, retained_sources = retained_gas_units(settings, year)
        fleet = supplement_retained_gas(fleet, units, retained, countries.source_to_target, config["seed"])
    identity = {"version": VERSION, "seed": int(config["seed"]), "weather_year": int(weather_year),
                "reference_units_sha256": sha256(units_path), "rate_basis": config["rate_basis"],
                "simulation_units_sha256": None if target_path is None else sha256(target_path),
                "maintenance_donor_policy": "exact_id_else_bus_country_global_same_fuel_shuffled_cycles_v1",
                "statistics_sha256": {n: sha256(statistics / n) for n in source_files},
                "country_sources": countries.target_to_sources, "country_map": countries.source_to_target,
                "event_model": "full_outage_exponential_stationary_continuous_clock"}
    if seasonality == "month_of_year":
        identity.update(seasonality=seasonality,
                        event_model="full_outage_exponential_monthly_hazard_periodic_initial_state_v1",
                        monthly_observation_pool_policy="available_monthly_observations_within_annual_pool_v1")
    # Annual cache identities remain byte-for-byte compatible with legacy inputs.
    if retained_sources is not None:
        identity["missing_gas_profile_policy"] = "surviving_raw_2025_same_country_technology_v1"
        identity["retained_brownfield_sources_sha256"] = retained_sources
        identity["retained_brownfield_rules"] = settings["brownfield"]
    if include_reference_gas:
        identity["reference_gas_policy"] = "current_maintenance_reference_missing_country_technology_v1"
    if calendar(settings) != "calendar_year":
        identity["chronology"] = period_metadata(weather_year, calendar(settings))
    # Compact studies use one flat directory and short weather-labelled files.
    # A matching name alone is insufficient: check the full identity below.
    base = year_path(settings, "thermal_outages.output_dir", year)
    scenario_key = _digest(identity)
    root = base / scenario_key
    legacy = base / f"weather_{weather_year}" / scenario_key
    if not root.exists() and legacy.is_dir():
        root = legacy
    flat = settings.get("storage_layout") == "compact" and (
        _scenario_file(base, "forced_manifest.json", weather_year).is_file() or not root.is_dir())
    if flat:
        root = base
    label = int(weather_year) if flat else None
    file = lambda name: _scenario_file(root, name, label)
    forced_path, manifest_path = file("forced.npz"), file("forced_manifest.json")
    if not allow_new_draws and not manifest_path.is_file():
        raise ValueError(f"Carried gas profiles require a prepared source scenario: {root}")
    root.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_identity = {key: value for key, value in recorded.items() if key not in {"artifact_sha256", "projection"}}
        if _digest(actual_identity) != scenario_key:
            raise ValueError("Prepared forced-outage identity differs from the requested fleet, seed, "
                             "statistics or calendar; use a fresh availability directory for changed inputs")
        expected_files = {file(name).name for name in ("forced.npz", "units.csv", "parameters.csv", "forced_events.csv")}
        if set(recorded["artifact_sha256"]) != expected_files:
            raise ValueError("Forced-outage artifact inventory differs from the expected scenario files")
        for name, checksum in recorded["artifact_sha256"].items():
            if sha256(root / name) != checksum:
                raise ValueError(f"Changed outage artifact: {root / name}")
    else:
        empirical = EmpiricalParameters(statistics, countries.target_to_sources,
                                        rate_basis=config["rate_basis"], seasonality=seasonality)
        forced = np.empty((len(fleet), HOURS_PER_YEAR), dtype=np.float32)
        parameter_rows, event_rows = [], []
        months = timestamps(weather_year, calendar(settings)).month.to_numpy(int)
        for i, row in enumerate(fleet.itertuples(index=False)):
            rng = unit_rng(config["seed"], row.plant_id, f"weather_{weather_year}")
            if seasonality == "month_of_year":
                monthly = [empirical.for_unit(row.country, row.fuel_code, row.tech_norm, month=month)
                           for month in range(1, 13)]
                rates = np.array([params["failure_rate_per_h"] for params in monthly])
                expectation = monthly_outage_expectation(months, rates, monthly[0]["mean_down_h"])
                parameter_rows.extend({"plant_id": row.plant_id, **params, "month": month,
                                       "expected_monthly_down_probability":
                                           expectation["expected_down_probability_by_month"][month - 1],
                                       "periodic_initial_down_probability": expectation["initial_down_probability"],
                                       "expected_annual_down_probability": expectation["expected_down_probability"]}
                                      for month, params in enumerate(monthly, 1))
                # The calendar follows the actual seasonal chronology, including
                # both fragments of April. Repair duration stays the ALL estimate.
                forced[i], events = simulate_monthly_full_outages(
                    months, rates, monthly[0]["mean_down_h"], rng)
            else:
                params = empirical.for_unit(row.country, row.fuel_code, row.tech_norm)
                parameter_rows.append({"plant_id": row.plant_id, **params})
                forced[i], events = simulate_full_outages(
                    HOURS_PER_YEAR, params["failure_rate_per_h"], params["mean_down_h"], rng)
            event_rows.extend({"plant_id": row.plant_id, **event} for event in events)
        fleet.to_csv(file("units.csv"), index=False)
        pd.DataFrame(parameter_rows).to_csv(file("parameters.csv"), index=False)
        pd.DataFrame(event_rows, columns=["plant_id", "start_hour", "end_hour", "left_censored", "right_censored"]).to_csv(
            file("forced_events.csv"), index=False)
        np.savez_compressed(forced_path, plant_id=fleet.plant_id.to_numpy(str), forced_unavailable_pu=forced)
        recorded = {**identity, "artifact_sha256": {file(name).name: sha256(file(name)) for name in
                    ("forced.npz", "units.csv", "parameters.csv", "forced_events.csv")}}
        _json(manifest_path, recorded)
    marker = year_path(settings, "thermal_outages.output_dir", year) / "maintenance_ready.json"
    if not config["maintenance"].get("run_dir") or not marker.exists():
        status = {"status": "pending_maintenance", "forced_manifest": str(manifest_path)}
        return root, status
    ready = require_maintenance_ready(settings, year)
    combined = file("combined.npz") if flat else root / f"combined_{ready['planned_sha256']}.npz"
    combined_manifest = combined.with_suffix(".json")
    if combined_manifest.exists():
        existing = json.loads(combined_manifest.read_text(encoding="utf-8"))
        if flat and existing.get("planned_sha256") != ready["planned_sha256"]:
            raise ValueError("Combined availability belongs to a different maintenance snapshot")
        if sha256(combined) != existing["sha256"] or sha256(combined.with_suffix(".csv")) != existing["audit_sha256"]:
            raise ValueError("Changed combined availability artifact")
    else:
        with np.load(ready["snapshot"], allow_pickle=False) as data:
            positions = {item: i for i, item in enumerate(data["plant_id"])}
            planned = data["planned_unavailable_pu"][[positions[item] for item in fleet.maintenance_unit_id]]
        with np.load(forced_path, allow_pickle=False) as data:
            if not np.array_equal(data["plant_id"], fleet.plant_id.to_numpy(str)):
                raise ValueError("Forced outage IDs differ from current reference fleet")
            forced = data["forced_unavailable_pu"]
        available, additional = compose_availability(planned, forced)
        np.savez_compressed(combined, plant_id=fleet.plant_id.to_numpy(str),
                            planned_unavailable_pu=planned, additional_forced_unavailable_pu=additional,
                            available_pu=available)
        capacity = fleet.installed_capacity_mw.to_numpy(float)
        audit = fleet[["plant_id", "profile_kind", "model_country", "fuel_code", "tech_norm"]].copy()
        audit["planned_unavailable_mwh"] = planned.sum(axis=1, dtype=float) * capacity
        audit["additional_forced_unavailable_mwh"] = additional.sum(axis=1, dtype=float) * capacity
        audit["available_mwh"] = available.sum(axis=1, dtype=float) * capacity
        audit.to_csv(combined.with_suffix(".csv"), index=False)
        _json(combined_manifest, {"sha256": sha256(combined), "audit_sha256": sha256(combined.with_suffix(".csv")),
                                 **({"planned_sha256": ready["planned_sha256"]} if flat else {})})
    status = {"status": "ready", "combined": str(combined), "combined_sha256": sha256(combined),
              "forced_manifest": str(manifest_path), "maintenance_snapshot": str(marker),
              "maintenance_sha256": ready["planned_sha256"],
              "maintenance_source_year": int(config["maintenance"]["calendar_year"])}
    # Callers consume this status directly. Forced/combined manifests above
    # already bind the persistent cache; an extra status sidecar has no reader.
    return root, status


def reference_pool(row, fleet: pd.DataFrame, *, allow_country_fuel_proxy: bool):
    """Select the explicit physical or country/technology pool for one LP row.

    Planned gas uses the same profile at every bus of its model country; the
    optimisation must not gain capacity merely by selecting a luckier RNG draw.
    The returned method is retained in the projection's audit trail.
    """
    same_country = fleet.model_country.eq(str(row.model_country))
    if row.planned:
        mask = same_country & fleet.profile_kind.eq(row.carrier)
        method = "country_technology_reference_gas_prototype"
    elif "group_id" in fleet and fleet.profile_kind.eq("target").any():
        mask = fleet.profile_kind.eq("target") & fleet.group_id.eq(str(row.gen_id))
        method = "native_target_group_unit_profiles"
    else:
        base = same_country & fleet.profile_kind.eq("reference") & fleet.fuel_code.eq(row.fuel_code)
        exact_tech = base & fleet.tech_norm.eq(str(row.technology).upper())
        mask = exact_tech & fleet.bus_id.eq(str(row.bus_id))
        method = "bus_fuel_technology_reference_fleet"
        if not mask.any():
            mask, method = exact_tech, "country_fuel_technology_reference_fleet"
        if not mask.any() and allow_country_fuel_proxy:
            mask, method = base, "country_fuel_reference_proxy"
    return mask, method


def audit_normal_fleet(settings: dict, year: int, root: Path, *, weather_year: int | None = None) -> dict:
    """Cheap coverage audit before maintenance completes or the large LP is built."""
    path = year_path(settings, "normal.powerplants_root", year) / f"target_year_{year}" / settings["network_case"] / "thermal" / "thermal_groups.csv"
    groups = read_table(path)
    label = None if (root / "forced_manifest.json").exists() else weather_year
    fleet = read_table(_scenario_file(root, "units.csv", label))
    rows = []
    for group in groups.itertuples(index=False):
        planned = str(group.fuel_code) == "B04" and str(group.tech_norm) in {"CCGT", "OCGT"}
        row = SimpleNamespace(gen_id=str(group.group_id), model_country=str(group.country),
                              bus_id=str(group.bus_id), planned=planned, fuel_code=str(group.fuel_code),
                              technology=str(group.tech_norm), carrier=str(group.tech_norm).lower())
        mask, method = reference_pool(row, fleet, allow_country_fuel_proxy=settings["thermal_outages"]["allow_country_fuel_proxy"])
        rows.append({"group_id": row.gen_id, "model_country": row.model_country,
                     "fuel_code": row.fuel_code, "technology": row.technology,
                     "capacity_mw": float(group.cap_total_mw), "covered": bool(mask.any()),
                     "mapping": method, "reference_units": int(mask.sum())})
    report = pd.DataFrame(rows)
    report_path = _scenario_file(root, "coverage_normal_fleet.csv", label)
    report.to_csv(report_path, index=False)
    return {"groups": len(report), "uncovered_groups": int((~report.covered).sum()),
            "uncovered_capacity_mw": float(report.loc[~report.covered, "capacity_mw"].sum()),
            "report": str(report_path)}


def project_to_cep(thermal: pd.DataFrame, fleet: pd.DataFrame, available: np.ndarray,
                   block_hours: int, *, allow_country_fuel_proxy: bool) -> tuple[np.ndarray, pd.DataFrame]:
    """Project combined unit fractions to LP groups without averaging outages away.

    The caller composes maintenance/forced outages at unit level first. This
    function then forms a nominal-MW-weighted fleet fraction and takes its
    minimum inside each model block. A full hourly group shutdown therefore
    remains a zero upper bound throughout its three-hour CEP block.
    """
    if HOURS_PER_YEAR % block_hours or block_hours <= 0:
        raise ValueError("block_hours must divide 8760")
    if available.shape != (len(fleet), HOURS_PER_YEAR) or not np.isfinite(available).all():
        raise ValueError("Incomplete reference availability")
    if ((available < 0) | (available > 1)).any():
        raise ValueError("Reference availability outside [0,1]")
    output, reports = [], []
    for row in thermal.itertuples(index=False):
        mask, method = reference_pool(row, fleet, allow_country_fuel_proxy=allow_country_fuel_proxy)
        if not mask.any():
            raise ValueError(f"No maintenance/FO reference pool for {row.gen_id}; provide an explicit compatible fleet")
        index = np.flatnonzero(mask.to_numpy())
        weights = fleet.iloc[index].installed_capacity_mw.to_numpy(float)
        if not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError(f"Reference capacity weights must be positive and finite: {row.gen_id}")
        hourly = np.average(available[index], axis=0, weights=weights)
        # Valid fractions and positive weights imply a convex mean in [0, 1].
        # Floating summation can yield 1 + one ulp for fully available pools.
        # Normalize only roundoff here; invalid source fractions were rejected
        # above, and full maintenance shutdowns remain exactly zero.
        if not np.isfinite(hourly).all() or ((hourly < -1e-12) | (hourly > 1 + 1e-12)).any():
            raise ValueError(f"Invalid weighted availability: {row.gen_id}")
        hourly = np.clip(hourly, 0., 1.)
        # A full hourly shutdown must not become positive through 3h averaging.
        output.append(hourly.reshape(-1, block_hours).min(axis=1))
        reports.append({"gen_id": row.gen_id, "mapping": method, "reference_units": len(index),
                        "simulation_origins": ";".join(sorted(set(fleet.iloc[index].get(
                            "simulation_origin", pd.Series(["reference_fleet"])).fillna("reference_fleet").astype(str)))),
                        "reference_capacity_mw": float(weights.sum()),
                        "reference_ids": ";".join(fleet.iloc[index].plant_id),
                        "minimum_availability_pu": float(hourly.min()),
                        "mean_availability_pu": float(hourly.mean())})
    return np.asarray(output, dtype=float).reshape(len(thermal), HOURS_PER_YEAR // block_hours), pd.DataFrame(reports)


def read_scenario_fleet(root, status):
    """Read an admitted, checksum-verified scenario without altering its draws."""
    if status["status"] != "ready":
        raise MaintenancePending(f"FO scenario saved in {root}; finished maintenance snapshot is still required")
    fleet = read_table(_scenario_file(root, "units.csv", _stored_weather(status)))
    with np.load(status["combined"], allow_pickle=False) as data:
        if not np.array_equal(data["plant_id"], fleet.plant_id.to_numpy(str)):
            raise ValueError("Combined outage profile IDs do not match the fleet")
        available = data["available_pu"].copy()
    return fleet, available


def supplement_carried_profiles(thermal, fleet, available, sources, year, load_source):
    """Keep a built gas technology's prior pool when the future native pool is absent.

    Only explicit myopic carry-over authorises this fallback. The original
    country/technology profiles already combine maintenance and forced outages;
    no outage is redrawn and no other technology/country substitutes for them.
    """
    used, loaded = [], {}
    if thermal.empty:
        return fleet, available, used
    planned = thermal.loc[thermal.planned]
    for row in planned.drop_duplicates(["model_country", "carrier"]).itertuples(index=False):
        mask, _ = reference_pool(row, fleet, allow_country_fuel_proxy=False)
        if mask.any():
            continue
        key = f"{row.model_country}|{row.carrier}"
        if key not in sources:
            continue  # project_to_cep retains the explicit uncovered-pool error.
        source_year = int(sources[key])
        if source_year >= year:
            raise ValueError("Carried gas profiles must originate in an earlier horizon")
        if source_year not in loaded:
            loaded[source_year] = load_source(source_year)
        source_fleet, source_available, status = loaded[source_year]
        mask, _ = reference_pool(row, source_fleet, allow_country_fuel_proxy=False)
        if not mask.any():
            raise ValueError(f"Carried gas profile source {source_year} lacks {key}")
        selected = source_fleet.loc[mask].copy()
        if selected.plant_id.isin(fleet.plant_id).any():
            raise ValueError(f"Conflicting carried gas profile identities for {key}")
        selected["simulation_origin"] = f"carried_gas_profile_from_{source_year}"
        fleet = pd.concat([fleet, selected], ignore_index=True)
        available = np.concatenate([available, source_available[mask.to_numpy()]], axis=0)
        used.append({"model_country": str(row.model_country), "carrier": str(row.carrier),
                     "source_year": source_year, "reference_units": len(selected),
                     "combined": status["combined"], "combined_sha256": status["combined_sha256"],
                     "maintenance_sha256": status["maintenance_sha256"]})
    return fleet, available, used


def load_cep_availability(settings: dict, year: int, weather_years: list[int], thermal: pd.DataFrame,
                          *, gas_profile_sources: dict[str, int] | None = None):
    """Return thermal-row x time-block fractions plus complete source provenance.

    Enabled explicit outages require ready maintenance and verified artifacts;
    only disabled legacy configurations return ``None`` for scalar derating.
    The output concatenation follows exactly ``weather_years`` model order.
    """
    if not settings.get("thermal_outages", {}).get("enabled", False):
        return None, {"model": "constant_mean_for_derating"}
    arrays, reports = [], []
    carried_sources = {}
    for wy in weather_years:
        root, status = prepare_scenario(settings, year, wy)
        fleet, available = read_scenario_fleet(root, status)

        def load_source(source_year, weather_year=wy):
            predecessor = settings.get("production", {}).get("predecessor") or {}
            if source_year not in settings["horizons"] and source_year != predecessor.get("year"):
                raise ValueError("Carried gas profile source is outside the myopic path")
            current_ready = require_maintenance_ready(settings, year)
            source_ready = require_maintenance_ready(settings, source_year)
            if (source_ready["reference_units_sha256"] != current_ready["reference_units_sha256"]
                    or source_ready["planned_sha256"] != current_ready["planned_sha256"]):
                raise ValueError("Carried gas fallback would reuse a different maintenance plan; "
                                 "include its units in the current maintenance reference fleet")
            source_root, source_status = prepare_scenario(settings, source_year, weather_year, allow_new_draws=False)
            source_fleet, source_available = read_scenario_fleet(source_root, source_status)
            return source_fleet, source_available, source_status

        fleet, available, carried = supplement_carried_profiles(
            thermal, fleet, available, gas_profile_sources or {}, year, load_source)
        array, projection = project_to_cep(
            thermal, fleet, available, int(settings["time"]["block_hours"]),
            allow_country_fuel_proxy=bool(settings["thermal_outages"]["allow_country_fuel_proxy"]))
        identity = {"combined": status["combined_sha256"], "rows": projection.to_json(orient="records"),
                    "block_hours": int(settings["time"]["block_hours"])}
        if carried:
            identity["carried_gas_profiles"] = carried
            carried_sources.update({f"{item['model_country']}|{item['carrier']}": item["source_year"]
                                    for item in carried})
        projection_key = _digest(identity)
        label = _stored_weather(status)
        mapping = (root / f"cep_mapping_{projection_key}.csv" if label is None else
                   _scenario_file(root, "cep_mapping.csv", label))
        archive = (root / f"cep_availability_{projection_key}.npz" if label is None else
                   _scenario_file(root, "cep_availability.npz", label))
        manifest_path = Path(status["forced_manifest"])
        manifest = json.loads(manifest_path.read_text())
        stored = manifest.get("projection") if label is not None else None
        if stored:
            if (stored["identity"] != projection_key or sha256(mapping) != stored["mapping_sha256"]
                    or sha256(archive) != stored["array_sha256"]):
                raise ValueError("Saved CEP availability projection differs from the requested model or was modified")
        else:
            projection.to_csv(mapping, index=False)
            np.savez_compressed(archive, gen_id=thermal.gen_id.to_numpy(str), available_pu=array)
            if label is not None:
                manifest["projection"] = {"identity": projection_key, "mapping_sha256": sha256(mapping),
                                          "array_sha256": sha256(archive)}
                _json(manifest_path, manifest)
        arrays.append(array)
        reports.append({"weather_year": int(wy), **status, "mapping_sha256": projection_key,
                        "carried_gas_profiles": carried})
    return np.concatenate(arrays, axis=1), {
        "model": "empirical_full_forced_outages_with_priority_maintenance",
        "rate_basis": settings["thermal_outages"]["rate_basis"], "seed": int(settings["thermal_outages"]["seed"]),
        "seasonality": settings["thermal_outages"].get("seasonality", "annual"),
        "block_aggregation": "minimum_hourly_group_availability", "scenarios": reports,
        "gas_assumption": "country_technology_model_fleet_fraction_scales_total_capacity",
        "gas_profile_sources": carried_sources,
        "partial_forced_deratings": "not_simulated (FO rather than EFO)",
    }
