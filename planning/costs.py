"""Annualised investment costs from PyPSA technology-data, as in PyPSA-Eur.

``load_technology_data`` follows ``load_costs`` of PyPSA-Eur: values per kW or
kWh are scaled to MW and MWh, missing parameters get the PyPSA-Eur fill values,
and the annualised cost is ``(annuity(lifetime, r) + FOM / 100) * investment``.
Fuel, CO2 and variable costs of the operation stay with the TYNDP data of the
normal variant and are not taken from here.
"""

# Method and data references
# - horsch2018a: Hoersch et al. (2018), PyPSA-Eur; annuities and technology costs as in
#   load_costs.

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from planning.common import annuity

FILL_VALUES = {
    "FOM": 0.0,
    "VOM": 0.0,
    "efficiency": 1.0,
    "investment": 0.0,
    "lifetime": 25.0,
}


def load_technology_data(path, discount_rate: float) -> pd.DataFrame:
    """Convert technology-data units and annualise investment plus fixed O&M.

    A source unit containing ``/kW`` also covers ``/kWh`` storage entries.
    Investment scales by 1000 to MW/MWh before the annuity is applied; FOM is
    a percentage of investment per year, not an additional currency value.
    """
    raw = pd.read_csv(path, index_col=[0, 1])
    raw = raw.copy()
    unit = raw["unit"].astype(str)
    per_kilo = unit.str.contains("/kW", na=False)
    raw.loc[per_kilo, "value"] = raw.loc[per_kilo, "value"] * 1.0e3
    raw["unit"] = unit.str.replace("/kW", "/MW", regex=False)
    costs = raw["value"].unstack(level=1).groupby(level=0).sum(min_count=1)
    for column, value in FILL_VALUES.items():
        if column not in costs:
            costs[column] = value
        costs[column] = costs[column].fillna(value)
    if "discount rate" not in costs:
        costs["discount rate"] = discount_rate
    costs["discount rate"] = costs["discount rate"].fillna(discount_rate)
    costs["annualised_eur_per_unit"] = [
        (annuity(rate, lifetime) + fom / 100.0) * investment
        for rate, lifetime, fom, investment in zip(
            costs["discount rate"], costs["lifetime"], costs["FOM"], costs["investment"]
        )
    ]
    return costs


@dataclass
class PlanningCosts:
    """Annualised costs in EUR/MW/a (lines and links: EUR/MW/km/a)."""

    carrier_eur_per_mw: dict[str, float]
    lifetime_years: dict[str, float]
    line_eur_per_mw_km: float
    link_overhead_eur_per_mw_km: float
    link_submarine_eur_per_mw_km: float
    link_converter_eur_per_mw: float
    bess_inverter_eur_per_mw: float
    bess_storage_eur_per_mwh: float
    length_factor: float
    source: dict[str, str] = field(default_factory=dict)

    def bess_eur_per_mw(self, max_hours: float) -> float:
        """Combine power and energy capex using the target battery's MWh/MW ratio."""
        return self.bess_inverter_eur_per_mw + float(max_hours) * self.bess_storage_eur_per_mwh

    def line_eur_per_mw(self, length_km: np.ndarray) -> np.ndarray:
        """Annualised AC cost per added MW, including the route-length factor."""
        return self.line_eur_per_mw_km * self.length_factor * np.asarray(length_km, dtype=float)

    def link_eur_per_mw(self, length_km: np.ndarray, submarine: np.ndarray) -> np.ndarray:
        """Annualised HVDC route and converter cost per added MW."""
        per_km = np.where(
            np.asarray(submarine, dtype=bool), self.link_submarine_eur_per_mw_km, self.link_overhead_eur_per_mw_km
        )
        return per_km * self.length_factor * np.asarray(length_km, dtype=float) + self.link_converter_eur_per_mw


def planning_costs(costs: pd.DataFrame, technologies: dict[str, str], length_factor: float) -> PlanningCosts:
    """Resolve configured technology names into the physical-unit cost contract."""
    def annualised(key: str) -> float:
        name = technologies[key]
        if name not in costs.index:
            raise KeyError(f"technology-data has no entry {name!r} for {key}")
        return float(costs.at[name, "annualised_eur_per_unit"])

    def lifetime(key: str) -> float:
        return float(costs.at[technologies[key], "lifetime"])

    carriers = ("pv", "onwind", "offwind", "ccgt", "ocgt")
    return PlanningCosts(
        carrier_eur_per_mw={carrier: annualised(carrier) for carrier in carriers},
        lifetime_years={**{carrier: lifetime(carrier) for carrier in carriers}, "bess": lifetime("bess_storage")},
        line_eur_per_mw_km=annualised("line"),
        link_overhead_eur_per_mw_km=annualised("link_overhead"),
        link_submarine_eur_per_mw_km=annualised("link_submarine"),
        link_converter_eur_per_mw=annualised("link_converter"),
        bess_inverter_eur_per_mw=annualised("bess_inverter"),
        bess_storage_eur_per_mwh=annualised("bess_storage"),
        length_factor=float(length_factor),
        source={key: str(value) for key, value in technologies.items()},
    )
