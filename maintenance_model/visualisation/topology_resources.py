"""Read effective bus-level resource capacities from the maintenance model snapshots."""

from collections.abc import Sequence
from pathlib import Path
import re

import pandas as pd

def renewable_category(technology: object) -> str:
    """Keep wind/PV technologies distinct without calling solar thermal PV."""
    key = re.sub(r"[_-]+", " ", str(technology)).lower()
    if re.search(r"offwind|offshore", key):
        return "Wind offshore"
    if re.search(r"onwind|onshore", key):
        return "Wind onshore"
    if re.search(r"\bpv\b|photovoltaic", key):
        return "PV"
    if re.search(r"\bcsp\b|solar|wind|\bres\b|renewable", key):
        # CSP and raw inventory rows lacking a subtype retain a broad category.
        return "Other RES"
    raise ValueError(f"Unrecognized renewable technology: {technology!r}")


def thermal_category(fuel_type: object, technology: object) -> str:
    key = re.sub(r"\s+", " ", f"{fuel_type or ''} {technology or ''}".strip()).lower()
    if re.search(r"oil shale|shale oil", key):
        return "Oil"
    if re.search(r"\boil\b", key):
        return "Oil"
    if "peat" in key:
        return "Peat"
    if "waste" in key:
        return "Gas"
    if re.search(r"natural gas|\bgas\b|ccgt|ocgt", key):
        return "Gas"
    if re.search(r"hard coal|steinkohle", key):
        return "Hard Coal"
    if re.search(r"lignite|braunkohle", key):
        return "Lignite"
    if "nuclear" in key:
        return "Nuclear"
    if "other non" in key:
        return "Gas"
    if "other res" in key:
        return "Other RES"
    if re.search(r"wind|offshore|onshore|solar|\bpv\b|\bcsp\b", key):
        return renewable_category(key)
    if re.search(
        r"run.of.river|run-of-river|\bror\b|pumped storage|pump storage|\bphs\b|"
        r"reservoir|water reservoir|seasonal storage|hydro storage|\bhydro\b",
        key,
    ):
        return "Hydro"
    if re.search(r"\bres\b|renewable", key):
        return "Other RES"
    if re.search(r"biogas|biomass|bioenergy|geothermal", key):
        return "Other RES"
    if re.search(r"\bdsr\b|demand response|demand-side|demand side", key):
        return "DSR"
    if re.search(r"battery|\bli\b|\bpb\b|nani|nas|nicd|\bv\b|bess", key):
        return "BESS"
    return "Gas"


def read_semicolon(path: Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path, sep=";", usecols=columns, low_memory=False)


def load_other_resource_capacity(powerplants: Path, kind: str) -> pd.DataFrame:
    """Read detailed future or aggregated actual-2025 other-resource capacity."""
    columns = {
        "other_nonres": ("fuel", ("fuel_group",)),
        "other_res": ("tech", ("other_res_technology", "other_res_kind")),
    }
    suffix, category_columns = columns[kind]
    directory = powerplants / kind
    detailed = directory / f"{kind}_capacity_country_bus_{suffix}.csv"
    if detailed.is_file():
        frame = read_semicolon(detailed, ["bus_id", "capacity_mw", *category_columns])
        frame["category"] = [
            thermal_category(row[0], row[1] if len(row) > 1 else kind)
            for row in frame.loc[:, category_columns].itertuples(index=False, name=None)
        ]
    else:
        frame = read_semicolon(
            directory / f"{kind}_capacity_country_bus.csv", ["bus_id", "capacity_mw"]
        )
        frame["category"] = {"other_nonres": "Gas", "other_res": "Other RES"}[kind]
    return frame.rename(columns={"bus_id": "bus"})


def load_direct_resource_mix(
    input_root: Path,
    year: int,
    variant: str,
    valid_buses: set[str],
) -> pd.DataFrame:
    powerplants = input_root / "powerplants" / f"target_year_{year}" / variant
    hydro = input_root / "hydro" / f"target_year_{year}" / variant
    bess = input_root / "bess" / f"target_year_{year}" / variant
    renewables = input_root / "renewables" / f"target_year_{year}" / variant
    dsr = input_root / "dsr" / f"target_year_{year}" / variant

    thermal_path = powerplants / "thermal" / "thermal_units.csv"
    thermal = read_semicolon(
        thermal_path,
        ["bus_id", "raw_fuel_type", "raw_plant_type", "installed_capacity_mw"],
    ).rename(columns={"bus_id": "bus", "installed_capacity_mw": "capacity_mw"})
    thermal["category"] = [
        thermal_category(fuel, technology)
        for fuel, technology in zip(
            thermal["raw_fuel_type"], thermal["raw_plant_type"], strict=False
        )
    ]

    other_nonres = load_other_resource_capacity(powerplants, "other_nonres")
    other_res = load_other_resource_capacity(powerplants, "other_res")

    hydro_path = hydro / "disaggregated_hydro_bus_capacities.csv"
    hydro_capacity = pd.read_csv(
        hydro_path,
        usecols=["bus", "target_turb_mw"],
        low_memory=False,
    ).rename(columns={"target_turb_mw": "capacity_mw"})
    hydro_capacity["category"] = "Hydro"

    bess_path = bess / "bess_capacity_country_bus.csv"
    bess_capacity = read_semicolon(
        bess_path, ["bus_id", "effective_capacity_mw"]
    ).rename(columns={"bus_id": "bus", "effective_capacity_mw": "capacity_mw"})
    bess_capacity["category"] = "BESS"

    if year == 2025:
        res_path = renewables / "jrc_entsoe_actual_2025/disaggregated/res_capacity_country_bus_actual_2025.csv"
        res_capacity = read_semicolon(
            res_path, ["bus_id", "technology", "bus_installed_capacity_mw"]
        ).rename(columns={"bus_id": "bus", "bus_installed_capacity_mw": "capacity_mw"})
    else:
        res_path = renewables / "res_wdpa/res_bus_cap_preprocessed/res_capacity_bus.csv"
        res_capacity = pd.read_csv(
            res_path, usecols=["bus_id", "technology", "scenario_capacity_mw"], low_memory=False,
        ).rename(columns={"bus_id": "bus", "scenario_capacity_mw": "capacity_mw"})
    res_capacity["category"] = res_capacity["technology"].map(renewable_category)

    dsr_path = dsr / "dsr_capacity_country_bus.csv"
    dsr_column = "capacity_mw" if year == 2025 else "installed_capacity_mw"
    dsr_capacity = read_semicolon(dsr_path, ["bus_id", dsr_column]).rename(
        columns={"bus_id": "bus", dsr_column: "capacity_mw"}
    )
    dsr_capacity["category"] = "DSR"

    resource_mix = pd.concat(
        [
            thermal[["bus", "category", "capacity_mw"]],
            other_nonres[["bus", "category", "capacity_mw"]],
            other_res[["bus", "category", "capacity_mw"]],
            hydro_capacity[["bus", "category", "capacity_mw"]],
            bess_capacity[["bus", "category", "capacity_mw"]],
            res_capacity[["bus", "category", "capacity_mw"]],
            dsr_capacity[["bus", "category", "capacity_mw"]],
        ],
        ignore_index=True,
    )
    resource_mix["bus"] = resource_mix["bus"].astype(str)
    resource_mix["capacity_mw"] = pd.to_numeric(
        resource_mix["capacity_mw"], errors="coerce"
    )
    return (
        resource_mix.dropna(subset=["capacity_mw"])
        .loc[
            lambda data: (data["capacity_mw"] > 0)
            & data["bus"].isin(valid_buses)
        ]
        .groupby(["bus", "category"], as_index=False)["capacity_mw"]
        .sum()
    )
