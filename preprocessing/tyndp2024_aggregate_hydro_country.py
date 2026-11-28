#!/usr/bin/env python3
"""Aggregate the extracted TYNDP 2024 hydro data from market nodes to countries.

Raw-data preparation for network_disaggregation, not part of the maintenance
pipeline. The files in <data-root>/raw/hydro/tyndp2024 carry the
target year in their names, and network_disaggregation takes the capacities
from ``hydro_power_capacity_<year>_tyndp2024.csv`` instead of the
``hydro_capacities_country.csv`` written here.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

if __package__:
    from .hydro_common import sum_optional, write_csv
else:
    from hydro_common import sum_optional, write_csv

INFLOW_FIELDS = [
    "country",
    "ref_year",
    "weather_year",
    "week",
    "plant_type",
    "technology",
    "inflow_gwh_week",
]

UNIFORM_FIELDS = [
    "country",
    "ref_year",
    "week",
    "plant_type",
    "technology",
    "min_turb_en_gwh_day",
    "max_turb_en_gwh_day",
    "min_pump_en_gwh_day",
    "max_pump_en_gwh_day",
    "min_turb_mw",
    "max_turb_mw",
    "min_pump_mw",
    "max_pump_mw",
    "res_level_day",
    "min_res_hist",
    "max_res_hist",
    "min_res_tech",
    "max_res_tech",
]

CAPACITY_FIELDS = [
    "country",
    "ref_year",
    "plant_type",
    "technology",
    "turb_mw",
    "pump_mw",
    "storage_gwh",
]

SUM_FIELDS_UNIFORM = [
    "min_turb_en_gwh_day",
    "max_turb_en_gwh_day",
    "min_pump_en_gwh_day",
    "max_pump_en_gwh_day",
    "min_turb_mw",
    "max_turb_mw",
    "min_pump_mw",
    "max_pump_mw",
]

WEIGHTED_FIELDS_UNIFORM = [
    "res_level_day",
    "min_res_hist",
    "max_res_hist",
    "min_res_tech",
    "max_res_tech",
]


def parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def aggregate_inflows(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str, str, str, str], dict[str, object]] = {}
    for row in rows:
        key = (
            row["country"],
            row["ref_year"],
            row["weather_year"],
            row["week"],
            row["plant_type"],
            row["technology"],
        )
        value = parse_float(row["inflow_gwh_week"])
        target = grouped.get(key)
        if target is None:
            grouped[key] = {
                "country": row["country"],
                "ref_year": int(row["ref_year"]),
                "weather_year": int(row["weather_year"]),
                "week": int(row["week"]),
                "plant_type": row["plant_type"],
                "technology": row["technology"],
                "inflow_gwh_week": value,
            }
            continue
        target["inflow_gwh_week"] = sum_optional(
            target["inflow_gwh_week"],  # type: ignore[arg-type]
            value,
        )
    return [grouped[key] for key in sorted(grouped)]


def aggregate_capacities(rows: list[dict[str, str]]) -> tuple[list[dict[str, object]], dict[tuple[str, str, str, str, str], float]]:
    grouped: dict[tuple[str, str, str, str], dict[str, object]] = {}
    storage_by_market: dict[tuple[str, str, str, str, str], float] = {}

    for row in rows:
        market_key = (
            row["country"],
            row["market_node"],
            row["ref_year"],
            row["plant_type"],
            row["technology"],
        )
        storage_by_market[market_key] = parse_float(row["storage_gwh"]) or 0.0

        key = (
            row["country"],
            row["ref_year"],
            row["plant_type"],
            row["technology"],
        )
        target = grouped.get(key)
        turb = parse_float(row["turb_mw"])
        pump = parse_float(row["pump_mw"])
        storage = parse_float(row["storage_gwh"])
        if target is None:
            grouped[key] = {
                "country": row["country"],
                "ref_year": int(row["ref_year"]),
                "plant_type": row["plant_type"],
                "technology": row["technology"],
                "turb_mw": turb,
                "pump_mw": pump,
                "storage_gwh": storage,
            }
            continue
        target["turb_mw"] = sum_optional(target["turb_mw"], turb)  # type: ignore[arg-type]
        target["pump_mw"] = sum_optional(target["pump_mw"], pump)  # type: ignore[arg-type]
        target["storage_gwh"] = sum_optional(target["storage_gwh"], storage)  # type: ignore[arg-type]

    return [grouped[key] for key in sorted(grouped)], storage_by_market


def aggregate_uniforms(
    rows: list[dict[str, str]],
    storage_by_market: dict[tuple[str, str, str, str, str], float],
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str, str, str], dict[str, object]] = {}
    weighted_accumulators: dict[
        tuple[str, str, str, str, str],
        dict[str, list[float]],
    ] = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))

    for row in rows:
        key = (
            row["country"],
            row["ref_year"],
            row["week"],
            row["plant_type"],
            row["technology"],
        )
        target = grouped.get(key)
        if target is None:
            target = {
                "country": row["country"],
                "ref_year": int(row["ref_year"]),
                "week": int(row["week"]),
                "plant_type": row["plant_type"],
                "technology": row["technology"],
            }
            for field in SUM_FIELDS_UNIFORM + WEIGHTED_FIELDS_UNIFORM:
                target[field] = None
            grouped[key] = target

        for field in SUM_FIELDS_UNIFORM:
            value = parse_float(row[field])
            target[field] = sum_optional(target[field], value)  # type: ignore[arg-type]

        storage_key = (
            row["country"],
            row["market_node"],
            row["ref_year"],
            row["plant_type"],
            row["technology"],
        )
        storage = storage_by_market.get(storage_key, 0.0)
        if storage <= 0:
            continue

        for field in WEIGHTED_FIELDS_UNIFORM:
            value = parse_float(row[field])
            if value is None:
                continue
            weighted_accumulators[key][field][0] += value * storage
            weighted_accumulators[key][field][1] += storage

    for key, target in grouped.items():
        for field in WEIGHTED_FIELDS_UNIFORM:
            numerator, denominator = weighted_accumulators[key][field]
            if denominator > 0:
                target[field] = numerator / denominator

    return [grouped[key] for key in sorted(grouped)]


def build_default_paths(input_dir: Path) -> dict[str, Path]:
    return {
        "inflow": input_dir / "hydro_inflow_profiles_weekly.csv",
        "uniform": input_dir / "hydro_uniform_constraints_weekly.csv",
        "capacity": input_dir / "hydro_market_node_capacities.csv",
    }


def build_output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "inflow": output_dir / "hydro_inflow_profiles_weekly_country.csv",
        "uniform": output_dir / "hydro_uniform_constraints_weekly_country.csv",
        "capacity": output_dir / "hydro_capacities_country.csv",
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate hydro tables from market-node level to country level. "
            "Inflows are summed; reservoir level fields are weighted by storage_gwh."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("."),
        help="Directory containing the three market-node CSV outputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory for the aggregated country-level CSV outputs.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = build_default_paths(input_dir)
    for path in paths.values():
        if not path.exists():
            print(f"Missing required input file: {path}", file=sys.stderr)
            return 1

    inflow_rows = load_csv(paths["inflow"])
    uniform_rows = load_csv(paths["uniform"])
    capacity_rows = load_csv(paths["capacity"])

    country_capacity_rows, storage_by_market = aggregate_capacities(capacity_rows)
    country_inflow_rows = aggregate_inflows(inflow_rows)
    country_uniform_rows = aggregate_uniforms(uniform_rows, storage_by_market)

    outputs = build_output_paths(output_dir)
    inflow_count = write_csv(outputs["inflow"], INFLOW_FIELDS, country_inflow_rows)
    uniform_count = write_csv(outputs["uniform"], UNIFORM_FIELDS, country_uniform_rows)
    capacity_count = write_csv(outputs["capacity"], CAPACITY_FIELDS, country_capacity_rows)

    print(f"Country inflow rows written: {inflow_count}")
    print(f"Country uniform rows written: {uniform_count}")
    print(f"Country capacity rows written: {capacity_count}")
    print(f"Inflow output: {outputs['inflow']}")
    print(f"Uniform output: {outputs['uniform']}")
    print(f"Capacity output: {outputs['capacity']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
