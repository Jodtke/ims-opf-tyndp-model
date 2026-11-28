"""Translate fixed CEP investments into the operating inputs for a paper maintenance case.

The same certified fleet and grid feed all three weekly dispatch blocks. Hourly
load and renewables identify coincident snapshots. Observed 2025 utilization and
target-year TYNDP limits bound hydro. ERAA classes price the fixed thermal fleet."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model.load_blocks import DEFAULT_LOAD_BLOCK_SHARES, nominal_block_hours, select_block_hours

from model.thermal_cost_classes import (
    DEFAULT_ERAA_CLASS_TABLE, FAMILY_CLASSES, _walk_classes, cost_family, load_eraa_class_table,
    load_tyndp_class_capacity, marginal_cost_eur_per_mwh,
)

RES_TECHNOLOGIES = ("pv", "pv_rooftop", "csp", "onwind", "offwind")


def source_slots(root: Path, year: int) -> tuple[pd.DataFrame, list[int]]:
    """Include full calendar years needed by the seven April-to-April scenarios."""
    weather = root / "weather_year_reduction/scenarios/w17_w16" / f"target_year_{year}"
    selection = pd.read_csv(weather / "k07" / f"weather_year_selection_target_year_{year}_k07.csv", sep=";")
    starts = sorted(map(int, selection["year"].unique()))
    if len(starts) != 7:
        raise ValueError(f"Expected seven weather scenarios in {weather}")
    source_years = sorted(set(starts) | {y + 1 for y in starts})
    seasonal = pd.read_csv(weather / "source_weather_week_schedule.csv", sep=";")
    source = root / "weather_source/residual_load/tyndp2024" / f"res_load_system_peak_wide_{year}_tyndp2024.csv"
    slots = pd.read_csv(source, sep=";", usecols=["Year", "Week", "Week_End", "timestamp"]).rename(
        columns={"Year": "source_weather_year", "Week": "source_week", "timestamp": "peak_timestamp"})
    slots["end"] = pd.to_datetime(slots.Week_End, utc=True)
    slots = slots.sort_values("end")
    # The CEP producer uses (previous Week_End, Week_End], including New Year.
    slots["start"] = slots.end.shift().fillna(slots.end.iloc[0] - pd.Timedelta(days=7))
    # Week 53 bounds the following January even though it is absent from the solver's 52-week calendar.
    slots = slots.merge(seasonal[["source_weather_year", "source_week", "peak_timestamp"]],
                        on=["source_weather_year", "source_week", "peak_timestamp"], validate="one_to_one")
    slots = slots[slots.source_weather_year.isin(source_years) & slots.source_week.between(1, 52)].copy()
    expected = pd.MultiIndex.from_product([source_years, range(1, 53)])
    actual = pd.MultiIndex.from_frame(slots[["source_weather_year", "source_week"]])
    if not actual.is_unique or len(expected.difference(actual)):
        raise ValueError(f"Incomplete source week calendar for {year}")
    return slots, starts


def representative_hours(root: Path, year: int) -> tuple[pd.DataFrame, list[int]]:
    """Select coincident load and renewable snapshots in UTC and check each peak against the CEP calendar."""
    def system_series(domain: str) -> pd.Series:
        path = root / "weather_source" / domain / "tyndp2024" / f"{domain}_hourly_wide_{year}_tyndp2024.csv"
        frame = pd.read_csv(path, sep=";")
        return pd.Series(frame.CEP_SYSTEM.to_numpy(float), index=pd.to_datetime(frame.Timestamp, utc=True))

    load, res = system_series("load"), system_series("res")
    if not load.index.equals(res.index) or not load.index.is_unique or not load.index.is_monotonic_increasing:
        raise ValueError("CEP hourly load and generation must use the same ordered calendar")
    residual = load - res
    slots, starts = source_slots(root, year)
    rows = []
    for slot in slots.itertuples():
        window = residual.loc[slot.start + pd.Timedelta(hours=1):slot.end]
        expected = pd.date_range(max(slot.start + pd.Timedelta(hours=1), residual.index[0]),
                                 min(slot.end, residual.index[-1]), freq="h")
        expected = expected[~((expected.month == 2) & (expected.day == 29))]
        if not window.index.equals(expected) or not np.isfinite(window).all():
            raise ValueError(f"Incomplete CEP hourly interval {slot.source_weather_year}/{slot.source_week}")
        for hour in select_block_hours(window, shares=DEFAULT_LOAD_BLOCK_SHARES):
            stamp = pd.Timestamp(hour.timestamp)
            if hour.block == 1 and stamp != pd.to_datetime(slot.peak_timestamp, utc=True):
                raise ValueError(f"Peak differs from the certified snapshot for {slot.source_weather_year}/{slot.source_week}")
            rows.append((slot.source_weather_year, slot.source_week, hour.block, stamp,
                         hour.hours, load.at[stamp], res.at[stamp], hour.block_mean_residual_load))
    return pd.DataFrame(rows, columns=["weather_year", "week", "block", "timestamp", "hours_in_week",
                                       "system_load_mw", "system_res_mw", "block_mean_residual_load_mw"]), starts


def timesteps(stamps: pd.DatetimeIndex) -> np.ndarray:
    """The store indexes hourly values on a 1-based non-leap calendar."""
    if ((stamps.month == 2) & (stamps.day == 29)).any():
        raise ValueError("Leap-day timestamps are outside the CEP store")
    leap_shift = (stamps.is_leap_year & (stamps.month > 2)).astype(int)
    return np.asarray((stamps.dayofyear - 1 - leap_shift) * 24 + stamps.hour + 1)


def sampled_bus_tables(root: Path, store: Path, year: int, case: str, hours: pd.DataFrame, read_partition):
    """Read the frozen hourly matrices at a common physical hour for every bus."""
    case_dir = Path(f"target_year_{year}") / case
    buses = pd.read_csv(root / "grid" / case_dir / "buses.csv", sep=None, engine="python", usecols=["bus_id"])
    bus_ids = pd.Index(buses.bus_id.astype(str), name="bus")
    capacity = pd.read_csv(root / "renewables" / case_dir / "res_wdpa/res_bus_cap_preprocessed/res_capacity_bus.csv",
                           sep=None, engine="python", usecols=["technology", "bus_id", "scenario_capacity_mw"])
    limits = capacity.groupby(["technology", "bus_id"]).scenario_capacity_mw.sum().unstack(fill_value=0)
    store_manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8-sig"))
    export = store_manifest.get("cep_exports", {}).get(str(year), {})
    if export.get("network_case") != case or int(export.get("target_year", 0)) != year:
        raise ValueError(f"Wrong CEP store for {case}/{year}: {store}")
    other_bases = {}
    for kind in ("other_res", "other_nonres"):
        source = root / "powerplants" / case_dir / kind / f"{kind}_availability_country_bus_weekly.csv"
        cols = ["bus_id", "technology", "bus_capacity_mw", "temporal_resolution"]
        basis = pd.concat([c.drop_duplicates() for c in pd.read_csv(source, sep=";", usecols=cols,
                                                                     chunksize=150_000)]).drop_duplicates()
        modes = set(basis.temporal_resolution)
        if modes <= {"weekly", "weekly_mean"}:
            continue
        if modes != {"specific_timestamp"} or basis.duplicated(["technology", "bus_id"]).any():
            raise ValueError(f"Ambiguous time-dependent capacity in {source}")
        other_bases[kind] = basis
    outputs = {}
    for physical_year, slots in hours[hours.block > 1].groupby(hours.timestamp.dt.year):
        steps = timesteps(pd.DatetimeIndex(slots.timestamp))
        path = Path(f"target_year={year}") / f"network_case={case}"

        def sample(partition: Path):
            frame = read_partition(store / "hourly" / partition / "data.parquet",
                                   filters=[("timestep", "in", sorted(set(steps.tolist())))])
            frame = frame.set_index("timestep", verify_integrity=True).drop(columns="timestamp")
            result = frame.loc[steps].reset_index(drop=True)
            result.index = slots.index
            return result

        def emit(key: str, wide: pd.DataFrame, value: str):
            if not set(wide.columns) <= set(bus_ids) or not np.isfinite(wide.to_numpy()).all():
                raise ValueError(f"Unexpected buses or non-finite values in {key}")
            frame = wide.rename_axis(columns="bus").join(slots[["weather_year", "week", "block", "timestamp"]])
            frame = frame.melt(id_vars=["weather_year", "week", "block", "timestamp"], var_name="bus", value_name=value)
            outputs.setdefault(key, []).append(frame)

        wy = f"weather_year={physical_year}"
        load = sample(Path("load") / path / wy)
        np.testing.assert_allclose(load.sum(axis=1), slots.system_load_mw, rtol=2e-6, atol=.2)
        if (load < -.001).any().any() or not set(load) <= set(bus_ids):
            raise ValueError("Invalid CEP bus load")
        emit("DIRECT_LOAD", load.clip(lower=0).reindex(columns=bus_ids, fill_value=0), "allocated_load_mw")
        generation = pd.DataFrame(0., index=slots.index, columns=bus_ids)
        for tech in RES_TECHNOLOGIES:
            raw = sample(Path("res") / path / f"technology={tech}" / wy)
            if not set(raw) <= set(bus_ids):
                raise ValueError(f"Unknown {tech} bus")
            cap = (limits.loc[tech] if tech in limits.index else pd.Series(dtype=float)).reindex(bus_ids, fill_value=0.)
            if set(cap[cap > 1e-6].index) - set(raw):
                raise ValueError(f"Missing positive-capacity {tech} bus")
            values = raw.reindex(columns=bus_ids, fill_value=0.)
            if (values < -.001).any().any() or (values > cap * (1 + 1e-6) + .1).any().any():
                raise ValueError(f"Hourly {tech} generation exceeds frozen CEP capacity")
            generation += values.clip(lower=0)
        np.testing.assert_allclose(generation.sum(axis=1), slots.system_res_mw, rtol=2e-6, atol=.2)
        emit("DIRECT_RES", generation, "scaled_bus_generation_mw")

        for kind, basis in other_bases.items():
            available = pd.DataFrame(0., index=slots.index, columns=pd.Index(basis.bus_id.unique(), name="bus"))
            paths = store_manifest["other_technology_partitions"][kind][f"{year}/{case}"]
            for tech, group in basis.groupby("technology"):
                factors = sample(Path(kind + "_availability") / path / f"technology={paths[tech]}")
                capacity_mw = group.set_index("bus_id").bus_capacity_mw
                factors = factors.loc[:, capacity_mw.index]
                if not np.isfinite(factors.to_numpy()).all() or (factors < 0).any().any() or (factors > 1.000001).any().any():
                    raise ValueError(f"Invalid {tech} availability in {store}")
                available.loc[:, capacity_mw.index] += factors * capacity_mw
            emit("DIRECT_" + kind.upper() + "_AVAILABILITY", available, "available_capacity_mw")
    return {key: pd.concat(parts, ignore_index=True) for key, parts in outputs.items()}


def write_dispatch_blocks(root: Path, store: Path, year: int, case: str, output: Path, read_partition):
    """Write block inputs below a staging folder; return paths relative to the input root."""
    hours, starts = representative_hours(root, year)
    tables = sampled_bus_tables(root, store, year, case, hours, read_partition)
    base = Path("load") / f"target_year_{year}" / case / "load_blocks"
    hours.to_csv(output / "load_block_hours.csv", sep=";", index=False)
    entries = []
    for block, duration in enumerate(nominal_block_hours(DEFAULT_LOAD_BLOCK_SHARES), 1):
        files = {}
        if block > 1:
            folder = Path(f"block_{block:02d}")
            (output / folder).mkdir()
            for key, table in tables.items():
                relative = folder / (key.removeprefix("DIRECT_").lower() + ".csv")
                table.loc[table.block.eq(block)].drop(columns="block").to_csv(output / relative, index=False)
                files[key] = (base / relative).as_posix()
            # The seasonal reader joins by timestamp. Off-peak hours need their own lookup.
            relative = folder / "source_weeks.csv"
            lookup = hours.loc[hours.block.eq(block), ["weather_year", "week", "timestamp"]]
            lookup.set_axis(["source_weather_year", "source_week", "peak_timestamp"], axis=1).to_csv(output / relative, index=False)
            files["WEATHER_WEEK_SCHEDULE"] = (base / relative).as_posix()
        entries.append({"block": block, "hours": duration, "files": files})
    return {"schema_version": 1, "target_year": year, "model_name": case, "source_variant": "cep",
            "maintenance_year_profile": "w17_w16", "seasonal_weather_years": starts,
            "weather_years": sorted(map(int, hours.weather_year.unique())), "adequacy_block": 1,
            "shares": list(DEFAULT_LOAD_BLOCK_SHARES), "blocks": entries}


def _new_gas_units(units: pd.DataFrame, gas: pd.DataFrame, earlier_gas: pd.DataFrame | None) -> pd.Series:
    """Identify the closest whole-unit representation of installed CEP additions at each site."""
    keys = ["model_country", "bus_id", "carrier"]
    gas = gas.set_index(keys, verify_integrity=True)
    new_mw = gas.added_mw.clip(lower=0).copy()
    if earlier_gas is not None:
        previous = earlier_gas.set_index(keys, verify_integrity=True).added_mw.reindex(gas.index, fill_value=0.)
        new_mw += np.minimum(previous.clip(lower=0), gas.brownfield_mw)
    mask = pd.Series(False, index=units.index)
    planned = units[units.source_group_id.str.contains("|cep|", regex=False)]
    for (country, bus, technology), site in planned.groupby(["country", "bus_id", "tech_norm"]):
        key = (country, bus, technology.lower())
        capacity = site.sort_values("source_unit_index").installed_capacity_mw
        if not np.isclose(capacity.sum(), gas.at[key, "optimal_mw"], atol=1e-5):
            raise ValueError(f"CEP gas capacity differs from the maintenance fleet at {key}")
        midpoint = capacity.cumsum() - .5 * capacity
        mask.loc[capacity.index] = midpoint <= new_mw.at[key]
    return mask


def future_thermal_units(root: Path, year: int, case: str, expansion: Path, data: Path) -> pd.DataFrame:
    """Price fixed units with target-year class shares, fuel prices and carbon prices."""
    aggregation = root / "transmission" / f"target_year_{year}" / case / f"country_aggregation_map_{year}_tyndp2024.csv"
    mapping = pd.read_csv(aggregation, sep=";").set_index("source_country").target_country.to_dict()
    mapping["UK"] = "GB"

    def model_country(country):
        return mapping.get(country, country)

    path = root / "powerplants" / f"target_year_{year}" / case / "thermal/thermal_units.csv"
    units = pd.read_csv(path, sep=";")
    if not units.plant_id.is_unique or not (units.installed_capacity_mw > 0).all():
        raise ValueError(f"Invalid frozen thermal fleet: {path}")
    gas = pd.read_csv(expansion / str(year) / "results/gas.csv", sep=None, engine="python")
    preceding = pd.read_csv(expansion / "2030/results/gas.csv", sep=None, engine="python") if year == 2040 else None
    additions = _new_gas_units(units, gas, preceding)
    classes = load_eraa_class_table(data / "raw/thermal/eraa2024" / DEFAULT_ERAA_CLASS_TABLE.name)
    mix = load_tyndp_class_capacity(data / f"raw/thermal/tyndp2024/thermal_parameters_{year}_tyndp2024.csv",
                                    model_country=model_country)
    mix = mix[mix.country.isin(set(units.country))]
    units["cost_family"] = [cost_family(f, t) for f, t in zip(units.fuel_code, units.tech_norm)]
    if not units.cost_family.isin(FAMILY_CLASSES).all():
        raise ValueError(f"Missing ERAA family in {case}/{year}")
    units["eraa_class"] = ""
    units["class_basis"] = ""
    # Individual commissioning dates do not exist in the CEP export. Spread the
    # country mix reproducibly across synthetic units without sorting them geographically.
    tie = units.plant_id.map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    for (country, family), fleet in units.groupby(["country", "cost_family"]):
        labels = FAMILY_CLASSES[family]
        new = fleet.index[additions.loc[fleet.index]]
        units.loc[new, ["eraa_class", "class_basis"]] = [labels[0], "cep_new_gas"]
        remaining = fleet.index.difference(new)
        if remaining.empty:
            continue
        national = mix[(mix.family == family) & (mix.country == country)]
        source = "target_country_share"
        if national.empty:
            national = mix[mix.family == family]
            source = "target_european_share"
        shares = national.groupby("eraa_class").capacity_mw.sum().reindex(labels, fill_value=0.).to_numpy(float)
        if shares.sum() <= 0:
            if len(labels) != 1:
                raise ValueError(f"Missing target-year ERAA mix for {country}/{family}/{year}")
            shares = np.ones(1)
        limits = shares / shares.sum() * fleet.installed_capacity_mw.sum()
        limits[0] = max(0., limits[0] - fleet.loc[new].installed_capacity_mw.sum())
        capacity = fleet.loc[tie.loc[remaining].sort_values().index, "installed_capacity_mw"]
        if limits.sum() == 0:
            limits[0] = capacity.sum()
        positions = _walk_classes(capacity, limits / limits.sum() * capacity.sum())
        units.loc[capacity.index, "eraa_class"] = [labels[i] for i in positions]
        units.loc[capacity.index, "class_basis"] = source
    prices = pd.read_csv(data / f"prices/fuel_prices_{year}_tyndp2024.csv", sep=";")
    prices["model_country"] = prices.country.map(model_country)
    units["marginal_cost_eur_mwh"] = units.marginal_cost_eur_mwh.astype(float)

    def prices_for(code, column, country):
        country = "GB" if country == "NI" else country
        values = prices.loc[prices.plant_type_code.eq(code), ["model_country", column]].dropna()
        domestic = values.loc[values.model_country.eq(country), column]
        if values.empty:
            raise ValueError(f"No {year} price for {code}")
        return float(domestic.mean() if len(domestic) else values[column].median())

    for (country, fuel, label), group in units.groupby(["country", "fuel_code", "eraa_class"]):
        cls = classes.loc[label]
        fuel_price = prices_for(fuel, "price_eur_mwh", country)
        carbon = prices_for("B100", "price_eur_ton", country)
        units.loc[group.index, ["efficiency", "fuel_price_eur_mwh_th", "co2_price_eur_t",
                                "marginal_cost_eur_mwh"]] = [
            cls.efficiency, fuel_price, carbon,
            marginal_cost_eur_per_mwh(fuel_price_eur_per_mwh_th=fuel_price, efficiency=cls.efficiency,
                                      emission_factor_kg_per_gj=cls.emission_factor_kg_per_gj,
                                      co2_price_eur_per_t=carbon, variable_om_eur_per_mwh=cls.variable_om_eur_per_mwh)]
    return units


def hydro_limits(root: Path, year: int, case: str, observed: Path, block: int) -> pd.DataFrame:
    """Apply observed off-peak capacity factors to the future fleet, within its TYNDP limits."""
    table = pd.read_csv(root / "hydro" / f"target_year_{year}" / case / "disaggregated_hydro_bus_constraints_weekly.csv")
    table = table.loc[table.week.between(1, 52)].copy()
    obs = pd.read_csv(observed, sep=";")
    obs = obs[obs.block.eq(block) & obs.capacity_mw.gt(0)]
    keys = ["country", "plant_type", "week"]
    totals = obs.groupby(keys)[["limit_mw", "capacity_mw"]].sum()
    factors = (totals.limit_mw / totals.capacity_mw).rename("factor")
    pooled = totals.groupby(["plant_type", "week"]).sum()
    fallback = (pooled.limit_mw / pooled.capacity_mw).rename("regional_factor")
    table = table.join(factors, on=keys).join(fallback, on=["plant_type", "week"])
    table["allocation_rule"] = np.where(table.factor.notna(), "observed_country_type", "observed_european_type")
    factor = table.factor.fillna(table.regional_factor)
    if not factor.between(0, 1.000001).all():
        raise ValueError("Missing or invalid reference hydro capacity factor")
    # TYNDP also supplies upper weekly energy and power limits. Convert the
    # energy limit to mean MW using that row's physical period length.
    ceiling = table.max_turb_en_mwh_period / (24 * table.days_in_period)
    table["max_turb_mw"] = np.minimum(table.max_turb_mw, table.installed_turb_mw * factor.clip(upper=1.))
    table["max_turb_mw"] = np.minimum(table.max_turb_mw, ceiling.where(ceiling >= 0, np.inf).fillna(np.inf))
    if not np.isfinite(table.max_turb_mw).all() or (table.max_turb_mw < 0).any():
        raise ValueError("Invalid TYNDP hydro ceiling")
    return table[["country", "bus", "week", "plant_type", "technology", "max_turb_mw", "allocation_rule"]]
