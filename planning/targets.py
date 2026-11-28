"""TYNDP 2024 National Trends targets of the planned carriers per model country.

The targets come from the raw TYNDP tables, mapped from market nodes to the
model countries of the reduced network with the same rules as the normal
pipeline (for example NI to IE_NOIE, DE and LU to A2):

- PV, onshore and offshore wind: ``solar_power_<year>`` and ``wind_power_<year>``
  (capacity per market node),
- CCGT and OCGT: consolidated national capacity totals, split between mainland
  UK and Northern Ireland using per-market-node capacity shares when supplied,
- BESS: ``battery_<year>.csv`` (power and energy per market node).

Each target gets a band ``(1 -/+ band) * NT``. The EU total of a carrier is the
sum of the NT values of all model countries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from planning.common import model_country, read_table
from tyndp_common.countries import normalize_country_code, normalize_source_country
from tyndp_common.country_clusters import empty_country_cluster_map

SOLAR_TYPES = {"solar_pv": "pv"}
WIND_TYPES = {"onshore": "onwind", "offshore": "offwind"}
GAS_PLANT_TYPES = {"CCGT": "ccgt", "OCGT": "ocgt"}


def _scenario_rows(frame: pd.DataFrame, scenario: str) -> pd.DataFrame:
    if "scenario" not in frame:
        return frame
    key = frame["scenario"].astype(str).str.replace(" ", "", regex=False).str.casefold()
    wanted = scenario.replace(" ", "").casefold()
    return frame[key.eq(wanted) | frame["scenario"].isna()] if key.eq(wanted).any() else frame


def _year_rows(frame: pd.DataFrame, year: int) -> pd.DataFrame:
    if "year" not in frame:
        return frame
    years = pd.to_numeric(frame["year"], errors="coerce")
    return frame[years.eq(year)] if years.eq(year).any() else frame


def res_targets(solar_csv, wind_csv, year: int, scenario: str, cluster_map) -> pd.DataFrame:
    """Sum planned utility PV and wind targets in MW over reduced model countries."""
    solar = _year_rows(_scenario_rows(read_table(solar_csv), scenario), year)
    solar = solar[solar["solar_type"].astype(str).str.strip().isin(SOLAR_TYPES)].copy()
    factor = solar["unit"].astype(str).str.upper().map({"GW": 1000.0, "MW": 1.0}).fillna(1000.0)
    solar["nt_mw"] = pd.to_numeric(solar["capacity"], errors="coerce").fillna(0.0) * factor
    solar["carrier"] = solar["solar_type"].astype(str).str.strip().map(SOLAR_TYPES)

    wind = _year_rows(_scenario_rows(read_table(wind_csv), scenario), year)
    wind = wind[wind["wind_type"].astype(str).str.strip().str.lower().isin(WIND_TYPES)].copy()
    wind["nt_mw"] = pd.to_numeric(wind["installed_capacity_GW"], errors="coerce").fillna(0.0) * 1000.0
    wind["carrier"] = wind["wind_type"].astype(str).str.strip().str.lower().map(WIND_TYPES)

    frame = pd.concat([solar, wind], ignore_index=True)
    frame["model_country"] = [
        model_country(country, zone, cluster_map) for country, zone in zip(frame["country"], frame["market_node"])
    ]
    return frame.groupby(["model_country", "carrier"], as_index=False)["nt_mw"].sum()


def gas_targets(thermal_parameters_csv, year: int, scenario: str, cluster_map,
                *, thermal_capacity_csv=None) -> pd.DataFrame:
    """Extract gas group MW and map market nodes before country aggregation.

    Raw TYNDP labels such as ``CCGT old 2`` use the same CCGT/OCGT families
    as the producer. ``net_capacity_MW`` is already a group total: unit counts
    must never multiply it. UKNI remains distinct from mainland UK even when
    both rows carry ``country=UK``.
    """
    frame = _year_rows(_scenario_rows(read_table(thermal_parameters_csv), scenario), year)
    fuel = frame["fuel_type"].astype(str).str.strip().str.casefold()
    plant = frame["plant_type"].astype(str).str.strip().str.upper()
    raw_capacity = "net_capacity_MW" in frame
    if raw_capacity:
        # Keep the producer's technology grouping, including CCGT CCS rows.
        plant = plant.str.extract(r"\b(CCGT|OCGT)\b", expand=False)
    frame = frame[fuel.eq("gas") & plant.isin(GAS_PLANT_TYPES)].copy()
    frame["carrier"] = plant.loc[frame.index].map(GAS_PLANT_TYPES)
    capacity_column = "net_capacity_MW" if raw_capacity else "installed_capacity"
    # Empty source categories are unpopulated, as in the producer; malformed
    # populated values must still fail rather than silently becoming zero.
    frame = frame.loc[frame[capacity_column].notna()].copy()
    frame["nt_mw"] = pd.to_numeric(frame[capacity_column], errors="coerce")
    if not np.isfinite(frame["nt_mw"]).all() or frame["nt_mw"].lt(0.0).any():
        raise ValueError(f"Invalid gas target capacities in {thermal_parameters_csv}")
    if raw_capacity and "number_of_units" in frame:
        # Match the existing producer: unpopulated/zero-unit categories are not
        # fleet capacity. The MW column remains a total, not MW per unit.
        frame = frame.loc[pd.to_numeric(frame["number_of_units"], errors="coerce").gt(0)].copy()
    if thermal_capacity_csv is not None:
        frame = _split_gas_target_countries(frame, thermal_capacity_csv, year, scenario)
    zones = frame.get("market_node", pd.Series("", index=frame.index))
    frame["model_country"] = [model_country(country, zone, cluster_map)
                              for country, zone in zip(frame["country"], zones)]
    return frame.groupby(["model_country", "carrier"], as_index=False)["nt_mw"].sum()


def _split_gas_target_countries(frame, capacity_csv, year, scenario):
    """Split national target MW without replacing the authoritative totals.

    For example, UK00 and UKNI determine GB/NI shares of the consolidated UK
    target. Countries with one source region, including source-year fallbacks,
    stay unchanged even when the raw national capacity differs.
    """
    raw = _year_rows(_scenario_rows(read_table(capacity_csv), scenario), year)
    raw["national_country"] = raw["country"].map(normalize_country_code)
    raw["source_country"] = [normalize_source_country(country, zone)
                              for country, zone in zip(raw["country"], raw["market_node"])]
    sources = raw.groupby("national_country")["source_country"].agg(lambda values: sorted(set(values)))
    weights = gas_targets(capacity_csv, year, scenario, empty_country_cluster_map())
    weights = weights.set_index(["model_country", "carrier"])["nt_mw"]
    rows = []
    for row in frame.to_dict("records"):
        members = sources.get(normalize_country_code(row["country"]), [])
        zone = row.get("market_node")
        if len(members) <= 1 or (pd.notna(zone) and str(zone).strip()):
            rows.append(row)
            continue
        basis = np.array([float(weights.get((member, row["carrier"]), 0.0)) for member in members])
        total = float(basis.sum())
        if total <= 0.0:
            if row["nt_mw"] > 0.0:
                raise ValueError(f"No positive market-node basis to split {row['country']}/{row['carrier']}")
            rows.append(row)
            continue
        allocations = float(row["nt_mw"]) * basis / total
        allocations[-1] = float(row["nt_mw"]) - float(allocations[:-1].sum())
        rows.extend({**row, "country": member, "market_node": "", "nt_mw": value}
                    for member, value in zip(members, allocations))
    result = pd.DataFrame(rows, columns=frame.columns.union(["market_node"], sort=False))
    before = frame.groupby("carrier")["nt_mw"].sum()
    after = result.groupby("carrier")["nt_mw"].sum().reindex(before.index)
    if not np.allclose(before, after, rtol=0.0, atol=1e-8):
        raise ValueError("Market-node split changed the consolidated gas capacity totals")
    return result


def bess_targets(battery_csv, year: int, scenario: str, cluster_map) -> pd.DataFrame:
    """Aggregate battery MW/MWh and capacity-weighted round-trip efficiency."""
    frame = _year_rows(_scenario_rows(read_table(battery_csv), scenario), year).copy()
    frame["nt_mw"] = pd.to_numeric(frame["net_maximum_capacity_generation_perspective"], errors="coerce").fillna(0.0)
    frame["nt_energy_mwh"] = pd.to_numeric(frame["storage_capacity"], errors="coerce").fillna(0.0)
    frame["round_trip_efficiency"] = pd.to_numeric(frame.get("average_efficiency"), errors="coerce")
    frame["model_country"] = [
        model_country(country, zone, cluster_map) for country, zone in zip(frame["country"], frame["market_node"])
    ]
    frame["eff_weight"] = frame["round_trip_efficiency"].fillna(0.0) * frame["nt_mw"]
    grouped = frame.groupby("model_country", as_index=False)[["nt_mw", "nt_energy_mwh", "eff_weight"]].sum()
    grouped["round_trip_efficiency"] = np.where(
        grouped["nt_mw"] > 0.0, grouped["eff_weight"] / grouped["nt_mw"].where(grouped["nt_mw"] > 0.0), np.nan
    )
    grouped["carrier"] = "bess"
    return grouped.drop(columns="eff_weight")


def build_targets(
    *,
    solar_csv,
    wind_csv,
    thermal_parameters_csv,
    battery_csv,
    year: int,
    scenario: str,
    cluster_map,
    model_countries: list[str],
    band: float,
    thermal_capacity_csv=None,
) -> pd.DataFrame:
    """One row per model country and planned carrier with NT value and band."""
    parts = [
        res_targets(solar_csv, wind_csv, year, scenario, cluster_map),
        gas_targets(thermal_parameters_csv, year, scenario, cluster_map,
                    thermal_capacity_csv=thermal_capacity_csv),
        bess_targets(battery_csv, year, scenario, cluster_map),
    ]
    frame = pd.concat(parts, ignore_index=True)
    outside = sorted(set(frame.loc[frame["nt_mw"] > 0.0, "model_country"]) - set(model_countries))
    frame = frame[frame["model_country"].isin(model_countries)].copy()
    frame["nt_energy_mwh"] = frame.get("nt_energy_mwh", pd.Series(np.nan, index=frame.index))
    frame["lower_mw"] = (1.0 - band) * frame["nt_mw"]
    frame["upper_mw"] = (1.0 + band) * frame["nt_mw"]
    frame["target_year"] = int(year)
    frame.attrs["countries_outside_model"] = outside
    columns = [
        "target_year",
        "model_country",
        "carrier",
        "nt_mw",
        "lower_mw",
        "upper_mw",
        "nt_energy_mwh",
        "round_trip_efficiency",
    ]
    for column in columns:
        if column not in frame:
            frame[column] = np.nan
    return frame[columns].sort_values(["carrier", "model_country"]).reset_index(drop=True)


def apply_brownfield_to_bands(
    targets: pd.DataFrame, brownfield: pd.DataFrame, *, fix_eu_total: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make bands feasible with existing capacity and derive the EU totals.

    Existing capacity is never retired by the LP. Where it exceeds the upper
    band the band is widened to the existing value; the EU total is clipped to
    the feasible range of the country bands. Both adjustments are reported.
    A missing NT row still contributes its fixed existing capacity to that
    feasible range, without granting any expansion beyond the existing stock.
    """
    existing = brownfield.groupby(["model_country", "carrier"])["capacity_mw"].sum()
    out = targets.copy()
    keys = pd.MultiIndex.from_frame(out[["model_country", "carrier"]])
    missing = existing.loc[(existing > 0.0) & ~existing.index.isin(keys)]
    # The LP still contains retained assets without an NT row. Give them an
    # explicit fixed band so the EU right-hand side counts the same assets;
    # otherwise individual lower bounds can exceed the reported EU equality.
    out["brownfield_without_nt"] = False
    if not missing.empty:
        rows = []
        for (country, carrier), _ in missing.items():
            row = {column: np.nan for column in out.columns}
            row.update(model_country=country, carrier=carrier, nt_mw=0.0,
                       lower_mw=0.0, upper_mw=0.0, brownfield_without_nt=True)
            if "target_year" in out and out["target_year"].nunique() == 1:
                row["target_year"] = out["target_year"].dropna().iloc[0]
            rows.append(row)
        out = pd.concat([out, pd.DataFrame(rows)], ignore_index=True)
        out.attrs = targets.attrs.copy()
        keys = pd.MultiIndex.from_frame(out[["model_country", "carrier"]])
    out["brownfield_mw"] = existing.reindex(keys).fillna(0.0).to_numpy()
    out["lower_mw"] = np.maximum(out["lower_mw"], out["brownfield_mw"])
    out["band_widened"] = out["brownfield_mw"] > out["upper_mw"] + 1e-6
    out["upper_mw"] = np.maximum(out["upper_mw"], out["brownfield_mw"])

    rows = []
    for carrier, group in out.groupby("carrier"):
        nt_total = float(group["nt_mw"].sum())
        low, high = float(group["lower_mw"].sum()), float(group["upper_mw"].sum())
        rhs = min(max(nt_total, low), high)
        rows.append(
            {
                "carrier": carrier,
                "nt_total_mw": nt_total,
                "eu_total_mw": rhs if fix_eu_total else np.nan,
                "feasible_low_mw": low,
                "feasible_high_mw": high,
                "clipped": abs(rhs - nt_total) > 1e-6,
            }
        )
    return out, pd.DataFrame(rows)


def apply_site_limited_lower_bounds(targets, res_classes, exceptions, *, year):
    """Admit explicitly listed site limits, including a country without sites.

    With resource classes, only the national minimum changes; the EU target
    stays fixed. With no class at all, an explicit rule also authorises the
    model's exclusion of that unlocated NT target from the European equality.
    The nominal target remains recorded; ``effective_european_totals`` exposes
    the exact exclusion to both model construction and the export audit.
    """
    if not isinstance(exceptions,list):
        raise ValueError("targets.site_limited_lower_bounds must be a list")
    rules=set()
    for rule in exceptions:
        if not isinstance(rule,dict) or set(rule)!={"target_year","model_country","carrier"}:
            raise ValueError("Each site-limit exception requires exactly target_year/model_country/carrier")
        if isinstance(rule["target_year"],bool) or not isinstance(rule["target_year"],int):
            raise ValueError("Exception target_year must be an integer")
        key=(rule["target_year"],str(rule["model_country"]),str(rule["carrier"]))
        if key[0] not in (2030,2040) or key[2] not in ("pv","onwind","offwind") or not key[1]:
            raise ValueError(f"Unsupported site-limit exception: {key}")
        if key in rules:raise ValueError(f"Duplicate site-limit exception: {key}")
        rules.add(key)
    out=targets.copy()
    out["unlocated_target_authorized"] = False
    capacities=res_classes.groupby(["model_country","technology"])["p_max_mw"].sum()
    changes=[]
    for target_year,country,carrier in sorted(rules):
        if target_year!=int(year):continue
        selected=out["model_country"].astype(str).eq(country)&out["carrier"].astype(str).eq(carrier)
        if selected.sum()!=1:raise ValueError(f"Exception must match exactly one target: {(year,country,carrier)}")
        unlocated = (country,carrier) not in capacities.index
        site_max=float(capacities.get((country,carrier), 0.0))
        if not np.isfinite(site_max) or site_max<0:raise ValueError("Invalid resource-class site upper bound")
        index=out.index[selected][0]
        old=float(out.loc[index,"lower_mw"])
        existing=float(out.loc[index,"brownfield_mw"]) if "brownfield_mw" in out else 0.0
        if site_max<existing-1e-6:raise ValueError("Site-limit exception cannot retire surviving brownfield capacity")
        new=min(old,site_max)
        out.loc[index,"lower_mw"]=new
        out.loc[index,"unlocated_target_authorized"] = unlocated
        changes.append({"target_year":int(year),"model_country":country,"carrier":carrier,
            "nt_mw":float(out.loc[index,"nt_mw"]),"original_lower_mw":old,"lower_mw":new,
            "upper_mw":float(out.loc[index,"upper_mw"]),"site_upper_mw":site_max,
            "lower_reduction_mw":old-new,
            "unlocated_nt_mw":float(out.loc[index,"nt_mw"]) if unlocated else 0.0})
    # Unlisted conflicts remain errors rather than receiving implicit relaxation.
    for row in out.itertuples():
        key=(str(row.model_country),str(row.carrier))
        if row.carrier in {"pv", "onwind", "offwind"} and float(row.lower_mw)>float(capacities.get(key, 0.0))+1e-5:
            raise ValueError(f"Unresolved resource limit for {year}/{key}: lower={row.lower_mw}, site_max={capacities.get(key, 0.0)}")
    out.attrs["site_limited_lower_bounds"]=changes
    return out


def effective_european_totals(targets, eu_totals, located):
    """Keep nominal totals except for explicitly authorised, absent candidates.

    A partial site shortage never reduces the EU target. An absent 500 MW NT
    target excludes exactly 500 MW, not its 475 MW lower band. Unapproved
    omissions and an infeasible remaining equality fail before optimization.
    """
    covered = pd.Series(
        [(str(r.model_country), str(r.carrier)) in located for r in targets.itertuples()],
        index=targets.index, dtype=bool,
    )
    absent = targets.loc[~covered]
    approved = absent.get("unlocated_target_authorized", pd.Series(False, index=absent.index)).fillna(False)
    fixed_carriers = set(eu_totals.loc[eu_totals.eu_total_mw.notna(), "carrier"])
    invalid = absent.lower_mw.gt(1e-6) | (
        absent.nt_mw.gt(1e-6) & absent.carrier.isin(fixed_carriers) & ~approved.astype(bool))
    if invalid.any():
        raise ValueError(f"Unapproved unlocated capacity targets: {absent.loc[invalid, ['model_country', 'carrier', 'nt_mw']].to_dict('records')}")
    missing = absent.groupby("carrier").nt_mw.sum()
    available = targets.loc[covered]
    low = available.groupby("carrier").lower_mw.sum()
    high = available.groupby("carrier").upper_mw.sum()
    out = eu_totals.copy()
    out["nominal_eu_total_mw"] = out["eu_total_mw"]
    out["unlocated_nt_mw"] = out.carrier.map(missing).fillna(0.0)
    out["eu_total_mw"] = out["nominal_eu_total_mw"] - out["unlocated_nt_mw"]
    for row in out.dropna(subset=["eu_total_mw"]).itertuples():
        if not float(low.get(row.carrier, 0.0))-1e-5 <= row.eu_total_mw <= float(high.get(row.carrier, 0.0))+1e-5:
            raise ValueError(f"European {row.carrier} target is outside the remaining national bands")
    return out
