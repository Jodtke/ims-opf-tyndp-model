"""Marginal cost of thermal units by ERAA 2024 plant age class.

A flat cost per fuel code makes all plants of one fuel interchangeable. This
module differentiates them: every unit of a 2025 fleet gets an ERAA 2024 age
class (efficiency, emission factor, variable O&M), and its marginal cost follows
from 2025 fuel and CO2 prices.

The plant list has no unit efficiencies, so the classes are assigned by
commissioning year. Within a model country and plant family the newest units
fill the newest class up to the capacity that TYNDP 2024 reports for that class
in 2030, then the next older class, and so on.

Sources (BibTeX keys of references.bib): class parameters
``entsoe2024eraa``; class capacities and the nuclear, lignite and oil-shale
prices ``entsos2024tyndpscenarios``; market prices at the constants below.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
if __package__:
    from .data_roots import DATA_ROOT, RAW_DATA_ROOT
else:
    from data_roots import DATA_ROOT, RAW_DATA_ROOT

DEFAULT_ERAA_CLASS_TABLE = RAW_DATA_ROOT / "thermal" / "eraa2024" / "thermal_params_eraa2024.csv"
DEFAULT_TYNDP_CLASS_CAPACITY = RAW_DATA_ROOT / "thermal" / "tyndp2024" / "thermal_parameters_2030_tyndp2024.csv"
DEFAULT_TYNDP_FUEL_PRICES = DATA_ROOT / "prices" / "fuel_prices_2030_tyndp2024.csv"

GJ_PER_MWH = 3.6

# 2025 annual averages. The class efficiencies are in net calorific value (NCV)
# terms, so every fuel price is converted to EUR per MWh of NCV fuel energy.
#
# Natural gas: wholesale price from Dutch TTF day-ahead quotations, which refer
# to the gross calorific value (GCV) [ec2026gasQ4]; NCV/GCV of natural gas is 0.90.
GAS_PRICE_EUR_PER_MWH_GCV = 36.0
GAS_NCV_PER_GCV = 0.90
# Hard coal: thermal coal CIF ARA spot at 6000 kcal/kg, i.e. 25.1208 GJ/t
# [ec2026electricityQ4].
HARD_COAL_PRICE_EUR_PER_T = 87.0
HARD_COAL_ENERGY_GJ_PER_T = 25.1208
# CO2: EU allowance spot price [ec2026electricityQ4].
CO2_PRICE_EUR_PER_T = 73.0
# Oil: Brent as a proxy for fuel-oil prices [fredBrent2025], converted with the
# ECB reference rate [bof2025exchangerates] and 6.118 GJ per barrel.
BRENT_PRICE_USD_PER_BBL = 69.14
USD_PER_EUR = 1.1300
OIL_ENERGY_GJ_PER_BBL = 6.118

MARKET_FUEL_PRICE_EUR_PER_MWH_TH: dict[str, float] = {
    "gas": GAS_PRICE_EUR_PER_MWH_GCV / GAS_NCV_PER_GCV,  # 40.0
    "hard_coal": HARD_COAL_PRICE_EUR_PER_T / HARD_COAL_ENERGY_GJ_PER_T * GJ_PER_MWH,  # 12.47
    "oil": BRENT_PRICE_USD_PER_BBL / USD_PER_EUR / OIL_ENERGY_GJ_PER_BBL * GJ_PER_MWH,  # 36.0
}
# Fuels without a market quotation take the country-specific TYNDP 2024 price
# [entsos2024tyndpscenarios]; the values are the plant type codes of that file.
TYNDP_PRICE_CODE_BY_FUEL: dict[str, str] = {"nuclear": "B14", "lignite": "B02", "oil_shale": "B07"}

# Classes of every plant family from newest to oldest. The labels are
# "<Fuel> <Type>" of the ERAA table; CCS and hydrogen classes are not used.
FAMILY_CLASSES: dict[str, tuple[str, ...]] = {
    "nuclear": ("Nuclear",),
    "hard_coal": ("Hard coal New", "Hard coal old 2", "Hard coal old 1"),
    "lignite": ("Lignite New", "Lignite old 2", "Lignite old 1"),
    "gas_ccgt": (
        "Gas CCGT new",
        "Gas CCGT present 2",
        "Gas CCGT present 1",
        "Gas CCGT old 2",
        "Gas CCGT old 1",
    ),
    "gas_ocgt": ("Gas OCGT new", "Gas OCGT old"),
    "gas_conventional": ("Gas conventional old 2", "Gas conventional old 1"),
    "light_oil": ("Light oil",),
    "heavy_oil": ("Heavy oil old 2", "Heavy oil old 1"),
    "oil_shale": ("Oil shale new", "Oil shale old"),
}
FAMILY_FUEL: dict[str, str] = {
    "nuclear": "nuclear",
    "hard_coal": "hard_coal",
    "lignite": "lignite",
    "gas_ccgt": "gas",
    "gas_ocgt": "gas",
    "gas_conventional": "gas",
    "light_oil": "oil",
    "heavy_oil": "oil",
    "oil_shale": "oil_shale",
}
# Northern Ireland is a model country of its own, but TYNDP lists its market
# node under the same source country as Great Britain.
MARKET_NODE_MODEL_COUNTRY: dict[str, str] = {"UKNI": "NI"}

# How units are ranked before they are walked through the classes.
# "europe": one ranking per family over all countries, with the class shares
#   of the TYNDP capacities scaled to the fleet. A unit's class then depends on
#   its commissioning year alone.
# "country": one ranking per country and family against that country's TYNDP
#   capacities. TYNDP 2030 lists no coal at all for several countries with
#   large 2025 coal fleets, and more CCGT capacity than exists in 2025, so
#   this ranking reflects phase-out and expansion plans as much as plant age.
CLASS_RANKINGS = ("europe", "country")

# The plant list marks an unknown commissioning year as 1899.
EARLIEST_PLAUSIBLE_COMMISSIONING_YEAR = 1900

CLASS_TABLE_COLUMNS = ["family", "efficiency", "emission_factor_kg_per_gj", "variable_om_eur_per_mwh"]
CLASS_CAPACITY_COLUMNS = ["country", "family", "eraa_class", "capacity_mw"]


@dataclass(frozen=True)
class TyndpFuelPrices:
    """Country-specific fuel prices in EUR/MWh_th and their median over all listed countries."""

    by_country: Mapping[str, Mapping[str, float]]
    median: Mapping[str, float]


@dataclass(frozen=True)
class ThermalCostClassInputs:
    """Source tables of the class-based marginal cost."""

    class_table: pd.DataFrame
    class_capacity: pd.DataFrame
    fuel_prices: TyndpFuelPrices


def _class_key(fuel: Any, plant_type: Any) -> str:
    """Return a spelling-independent key of a fuel and plant type ("New"/"new", "Conventional"/"conventional")."""
    parts = []
    for value in (fuel, plant_type):
        text = "" if pd.isna(value) else str(value).strip()
        if text and text != "-":
            parts.append(text)
    return " ".join(" ".join(parts).split()).casefold()


def _class_lookup() -> dict[str, tuple[str, str]]:
    return {
        _class_key(eraa_class, ""): (family, eraa_class)
        for family, classes in FAMILY_CLASSES.items()
        for eraa_class in classes
    }


def marginal_cost_eur_per_mwh(
    *,
    fuel_price_eur_per_mwh_th: float,
    efficiency: float,
    emission_factor_kg_per_gj: float,
    co2_price_eur_per_t: float,
    variable_om_eur_per_mwh: float,
) -> float:
    """Return fuel, CO2 and variable O&M cost per MWh of electricity."""
    if not efficiency > 0.0:
        raise ValueError(f"Efficiency must be positive, got {efficiency!r}.")
    emission_t_per_mwh_th = float(emission_factor_kg_per_gj) * GJ_PER_MWH / 1000.0
    return (
        float(fuel_price_eur_per_mwh_th) / float(efficiency)
        + emission_t_per_mwh_th * float(co2_price_eur_per_t) / float(efficiency)
        + float(variable_om_eur_per_mwh)
    )


def load_eraa_class_table(path: Path) -> pd.DataFrame:
    """Return efficiency, emission factor and variable O&M of the ERAA classes in use, indexed by class label."""
    # The unit row holds a currency sign of unknown encoding; it is not read.
    raw = pd.read_csv(path, sep=";", dtype=str, encoding="utf-8-sig", encoding_errors="replace")
    raw = raw.rename(columns=lambda name: str(name).strip())
    lookup = _class_lookup()
    rows: dict[str, dict[str, Any]] = {}
    for record in raw.to_dict("records"):
        match = lookup.get(_class_key(record.get("Fuel"), record.get("Type")))
        if match is None:
            continue
        family, eraa_class = match
        efficiency_text = str(record.get("Standard efficiency in NCV terms") or "").strip().rstrip("%")
        rows[eraa_class] = {
            "family": family,
            "efficiency": pd.to_numeric(efficiency_text, errors="coerce") / 100.0,
            "emission_factor_kg_per_gj": pd.to_numeric(record.get("CO2 emission factor"), errors="coerce"),
            "variable_om_eur_per_mwh": pd.to_numeric(record.get("Variable O&M cost"), errors="coerce"),
        }
    expected = [eraa_class for classes in FAMILY_CLASSES.values() for eraa_class in classes]
    missing = [eraa_class for eraa_class in expected if eraa_class not in rows]
    if missing:
        raise ValueError(f"{path} lacks the ERAA classes {missing}.")
    table = pd.DataFrame.from_dict(rows, orient="index")[CLASS_TABLE_COLUMNS].loc[expected]
    table.index.name = "eraa_class"
    numeric_columns = CLASS_TABLE_COLUMNS[1:]
    table[numeric_columns] = table[numeric_columns].astype(float)
    incomplete = table.index[table[numeric_columns].isna().any(axis=1)].tolist()
    if incomplete:
        raise ValueError(f"{path} has no numeric efficiency, emission factor or variable O&M for {incomplete}.")
    return table


def load_tyndp_class_capacity(path: Path, *, model_country: Callable[[Any], str]) -> pd.DataFrame:
    """Return the TYNDP installed capacity per model country and ERAA class.

    ``model_country`` maps a source country to its model country; the market
    nodes of one model country are summed.
    """
    raw = pd.read_csv(path, sep=";", low_memory=False, encoding="utf-8-sig")
    raw = raw.rename(columns=lambda name: str(name).strip())
    raw = raw[raw["market_node"].notna() & raw["country"].notna()].copy()
    lookup = _class_lookup()
    single_class = {
        _class_key(classes[0], ""): (family, classes[0])
        for family, classes in FAMILY_CLASSES.items()
        if len(classes) == 1
    }
    rows: list[dict[str, Any]] = []
    for record in raw.to_dict("records"):
        # A family with one class needs no plant type (TYNDP files light oil under "OCGT new").
        match = single_class.get(_class_key(record["fuel_type"], "")) or lookup.get(
            _class_key(record["fuel_type"], record["plant_type"])
        )
        if match is None:
            continue
        capacity = pd.to_numeric(record["net_capacity_MW"], errors="coerce")
        if not capacity > 0.0:
            continue
        market_node = str(record["market_node"]).strip().upper()
        family, eraa_class = match
        rows.append(
            {
                "country": MARKET_NODE_MODEL_COUNTRY.get(market_node) or model_country(record["country"]),
                "family": family,
                "eraa_class": eraa_class,
                "capacity_mw": float(capacity),
            }
        )
    if not rows:
        return pd.DataFrame(columns=CLASS_CAPACITY_COLUMNS)
    return (
        pd.DataFrame(rows)
        .groupby(["country", "family", "eraa_class"], as_index=False)["capacity_mw"]
        .sum()[CLASS_CAPACITY_COLUMNS]
    )


def load_tyndp_fuel_prices(path: Path, *, model_country: Callable[[Any], str]) -> TyndpFuelPrices:
    """Return the TYNDP prices of the fuels in ``TYNDP_PRICE_CODE_BY_FUEL`` in EUR/MWh_th."""
    raw = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    raw = raw.rename(columns=lambda name: str(name).strip())
    raw["price_eur_gj"] = pd.to_numeric(raw["price_eur_gj"], errors="coerce")
    by_country: dict[str, dict[str, float]] = {}
    median: dict[str, float] = {}
    for fuel, code in TYNDP_PRICE_CODE_BY_FUEL.items():
        listed = raw[raw["plant_type_code"].astype(str).str.strip().str.upper().eq(code)]
        listed = listed[listed["price_eur_gj"].notna()].copy()
        if listed.empty:
            raise ValueError(f"{path} has no price for plant type code {code} ({fuel}).")
        listed["price_eur_mwh_th"] = listed["price_eur_gj"] * GJ_PER_MWH
        listed["model_country"] = listed["country"].map(model_country)
        by_country[fuel] = {
            str(country): float(price)
            for country, price in listed.groupby("model_country")["price_eur_mwh_th"].mean().items()
        }
        median[fuel] = float(listed["price_eur_mwh_th"].median())
    return TyndpFuelPrices(by_country=by_country, median=median)


def load_thermal_cost_class_inputs(
    *,
    eraa_class_table: Path,
    tyndp_class_capacity: Path,
    tyndp_fuel_prices: Path,
    model_country: Callable[[Any], str],
) -> ThermalCostClassInputs:
    """Read ERAA class parameters, target-fleet capacity shares and country fuel prices."""
    return ThermalCostClassInputs(
        class_table=load_eraa_class_table(Path(eraa_class_table)),
        class_capacity=load_tyndp_class_capacity(Path(tyndp_class_capacity), model_country=model_country),
        fuel_prices=load_tyndp_fuel_prices(Path(tyndp_fuel_prices), model_country=model_country),
    )


def fuel_price_eur_per_mwh_th(fuel: str, country: str, *, fuel_prices: TyndpFuelPrices) -> float:
    """Return the 2025 market price of a fuel or, without a quotation, its TYNDP price in ``country``.

    Countries without a TYNDP price take the median of the listed countries.
    """
    if fuel in MARKET_FUEL_PRICE_EUR_PER_MWH_TH:
        return float(MARKET_FUEL_PRICE_EUR_PER_MWH_TH[fuel])
    country_price = fuel_prices.by_country[fuel].get(str(country))
    if country_price is None:
        return float(fuel_prices.median[fuel])
    return float(country_price)


def class_marginal_cost_eur_per_mwh(
    eraa_class: str,
    country: str,
    *,
    class_table: pd.DataFrame,
    fuel_prices: TyndpFuelPrices,
) -> float:
    """Combine fuel, emissions and variable operating cost per MWh of electrical output."""
    parameters = class_table.loc[eraa_class]
    return marginal_cost_eur_per_mwh(
        fuel_price_eur_per_mwh_th=fuel_price_eur_per_mwh_th(
            FAMILY_FUEL[str(parameters["family"])], country, fuel_prices=fuel_prices
        ),
        efficiency=float(parameters["efficiency"]),
        emission_factor_kg_per_gj=float(parameters["emission_factor_kg_per_gj"]),
        co2_price_eur_per_t=CO2_PRICE_EUR_PER_T,
        variable_om_eur_per_mwh=float(parameters["variable_om_eur_per_mwh"]),
    )


def cost_family(fuel_code: Any, tech_norm: Any) -> str:
    """Return the plant family of a fuel code and normalised technology, or "" without ERAA classes."""
    fuel = str(fuel_code or "").strip().upper()
    tech = str(tech_norm or "").strip().upper()
    if fuel == "B14":
        return "nuclear"
    if fuel == "B05":
        return "hard_coal"
    if fuel == "B02":
        return "lignite"
    if fuel == "B04":
        if tech == "CCGT":
            return "gas_ccgt"
        if tech == "OCGT":
            return "gas_ocgt"
        return "gas_conventional"
    if fuel == "B06":
        return "light_oil" if tech == "OCGT" else "heavy_oil"
    if fuel == "B07":
        return "oil_shale"
    return ""


def capacity_weighted_mean_year(years: Iterable[Any], capacities_mw: Iterable[Any]) -> float:
    """Return the capacity-weighted mean of the known years, NaN if none is known."""
    year = pd.to_numeric(pd.Series(list(years), dtype=object), errors="coerce").to_numpy(dtype=float)
    capacity = pd.to_numeric(pd.Series(list(capacities_mw), dtype=object), errors="coerce").to_numpy(dtype=float)
    known = np.isfinite(year) & np.isfinite(capacity) & (capacity > 0.0)
    if not known.any():
        return float("nan")
    return float(np.sum(year[known] * capacity[known]) / np.sum(capacity[known]))


def capacity_weighted_median_year(years: Iterable[Any], capacities_mw: Iterable[Any]) -> float:
    """Return the earliest known year up to which at least half of the dated capacity was built, NaN if none."""
    year = pd.to_numeric(pd.Series(list(years), dtype=object), errors="coerce").to_numpy(dtype=float)
    capacity = pd.to_numeric(pd.Series(list(capacities_mw), dtype=object), errors="coerce").to_numpy(dtype=float)
    known = np.isfinite(year) & np.isfinite(capacity) & (capacity > 0.0)
    if not known.any():
        return float("nan")
    order = np.argsort(year[known], kind="stable")
    sorted_year = year[known][order]
    cumulative = np.cumsum(capacity[known][order])
    position = int(np.searchsorted(cumulative, 0.5 * cumulative[-1], side="left"))
    return float(sorted_year[min(position, len(sorted_year) - 1)])


def _walk_classes(capacities_mw: Sequence[float], class_limits_mw: Sequence[float]) -> list[int]:
    """Return the class position of every unit; units and classes both run from newest to oldest.

    The classes are consecutive intervals of cumulative fleet capacity and the
    oldest class is open-ended, so it takes whatever exceeds the limits. A unit
    takes the class that holds the larger part of it and is never split; an
    exact half-and-half split goes to the newer class. A unit without capacity
    has no part in any class and takes the oldest one.
    """
    last = len(class_limits_mw) - 1
    positions: list[int] = []
    unit_start = 0.0
    for capacity in capacities_mw:
        unit_end = unit_start + max(0.0, float(capacity))
        best_position = last
        best_overlap = 0.0
        class_start = 0.0
        for position, limit in enumerate(class_limits_mw):
            class_end = math.inf if position == last else class_start + max(0.0, float(limit))
            overlap = min(unit_end, class_end) - max(unit_start, class_start)
            # Strictly larger beyond rounding noise: ties stay with the newer class found first.
            if overlap > best_overlap + 1.0e-9:
                best_position = position
                best_overlap = overlap
            class_start = class_end
        positions.append(best_position)
        unit_start = unit_end
    return positions


def assign_cost_classes(
    units: pd.DataFrame,
    *,
    class_capacity: pd.DataFrame,
    share_countries: Iterable[str] | None = None,
    tie_break_columns: Sequence[str] = (),
    ranking: str = "europe",
) -> pd.DataFrame:
    """Return ``units`` with the columns ``cost_family`` and ``eraa_class``.

    ``units`` needs ``country`` (model country), ``fuel_code``, ``tech_norm``,
    ``capacity_mw`` and ``year_commissioned``. Units outside the ERAA families
    get empty strings.

    The units of a family are ranked from newest to oldest and walked through
    the classes. With ``ranking="europe"`` all countries share one ranking and
    the class limits are the class shares of ``share_countries`` (default: all
    countries of ``class_capacity``) scaled to the fleet. With
    ``ranking="country"`` every country is ranked on its own against its
    capacities in ``class_capacity``; a country without any capacity of the
    family there uses the pool shares scaled to its own fleet. See
    ``CLASS_RANKINGS`` for why the common ranking is the default.

    Units without a plausible year rank at the capacity-weighted median year
    of their family in the country, or of the family in all countries of
    ``units`` if the country has no dated unit. Units of equal year rank by
    descending capacity, then by ``tie_break_columns`` and the row order of
    ``units``.
    """
    if ranking not in CLASS_RANKINGS:
        raise ValueError(f"Unknown class ranking {ranking!r}; use one of {CLASS_RANKINGS}.")
    out = units.copy()
    families = [cost_family(fuel_code, tech_norm) for fuel_code, tech_norm in zip(out["fuel_code"], out["tech_norm"])]
    # Positions instead of labels: the index of ``units`` need not be unique.
    eraa_class = np.full(len(out), "", dtype=object)
    work = pd.DataFrame(
        {
            "country": out["country"].astype(str).to_numpy(),
            "family": families,
            "capacity_mw": pd.to_numeric(out["capacity_mw"], errors="coerce").fillna(0.0).to_numpy(),
            "year": pd.to_numeric(out["year_commissioned"], errors="coerce").to_numpy(),
        }
    )
    work["year"] = work["year"].where(work["year"] >= EARLIEST_PLAUSIBLE_COMMISSIONING_YEAR)
    for column in tie_break_columns:
        work[f"tie_{column}"] = out[column].astype(str).to_numpy()
    work["row"] = np.arange(len(work))

    country_capacity = {
        (str(row.country), str(row.eraa_class)): float(row.capacity_mw)
        for row in class_capacity.itertuples(index=False)
    }
    pool = class_capacity
    if share_countries is not None:
        pool = class_capacity[class_capacity["country"].astype(str).isin({str(name) for name in share_countries})]
    pool_capacity = {
        str(label): float(capacity) for label, capacity in pool.groupby("eraa_class")["capacity_mw"].sum().items()
    }

    sort_columns = ["year", "capacity_mw", *[f"tie_{column}" for column in tie_break_columns], "row"]
    sort_ascending = [False, False, *[True] * len(tie_break_columns), True]
    for family, classes in FAMILY_CLASSES.items():
        family_units = work[work["family"].eq(family)]
        if family_units.empty:
            continue
        family_year = capacity_weighted_median_year(family_units["year"], family_units["capacity_mw"])
        pool_limits = [pool_capacity.get(label, 0.0) for label in classes]
        pool_total = sum(pool_limits)
        dated_fleets: list[pd.DataFrame] = []
        for country, fleet in family_units.groupby("country", sort=True):
            country_year = capacity_weighted_median_year(fleet["year"], fleet["capacity_mw"])
            fill_year = country_year if math.isfinite(country_year) else family_year
            dated = fleet.assign(year=fleet["year"].fillna(fill_year))
            if ranking == "europe":
                dated_fleets.append(dated)
                continue
            ranked = dated.sort_values(sort_columns, ascending=sort_ascending, na_position="last", kind="stable")
            limits = [country_capacity.get((str(country), label), 0.0) for label in classes]
            if sum(limits) <= 0.0 and pool_total > 0.0:
                fleet_total = float(ranked["capacity_mw"].sum())
                limits = [fleet_total * limit / pool_total for limit in pool_limits]
            positions = _walk_classes(ranked["capacity_mw"].tolist(), limits)
            eraa_class[ranked["row"].to_numpy()] = [classes[position] for position in positions]
        if ranking == "europe":
            ranked = pd.concat(dated_fleets).sort_values(
                sort_columns, ascending=sort_ascending, na_position="last", kind="stable"
            )
            fleet_total = float(ranked["capacity_mw"].sum())
            # Without any pool capacity the limits stay zero and the open-ended
            # oldest class takes the whole fleet, as in the country ranking.
            limits = [fleet_total * limit / pool_total for limit in pool_limits] if pool_total > 0.0 else pool_limits
            positions = _walk_classes(ranked["capacity_mw"].tolist(), limits)
            eraa_class[ranked["row"].to_numpy()] = [classes[position] for position in positions]
    out["cost_family"] = families
    out["eraa_class"] = eraa_class
    return out


def add_class_costs(
    units: pd.DataFrame,
    *,
    class_table: pd.DataFrame,
    fuel_prices: TyndpFuelPrices,
) -> pd.DataFrame:
    """Return ``units`` with ``efficiency`` and ``class_marginal_cost_eur_mwh``; NaN for units without a class."""
    out = units.copy()
    efficiency: list[float] = []
    cost: list[float] = []
    cache: dict[tuple[str, str], float] = {}
    for country, eraa_class in zip(out["country"].astype(str), out["eraa_class"].astype(str)):
        if not eraa_class:
            efficiency.append(float("nan"))
            cost.append(float("nan"))
            continue
        key = (country, eraa_class)
        if key not in cache:
            cache[key] = class_marginal_cost_eur_per_mwh(
                eraa_class, country, class_table=class_table, fuel_prices=fuel_prices
            )
        efficiency.append(float(class_table.loc[eraa_class, "efficiency"]))
        cost.append(cache[key])
    out["efficiency"] = efficiency
    out["class_marginal_cost_eur_mwh"] = cost
    return out
