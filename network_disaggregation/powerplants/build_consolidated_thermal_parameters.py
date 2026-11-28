#!/usr/bin/env python3
"""Build consolidated thermal parameter tables for 2030 and 2040.

One-off source preparation: joins the TYNDP thermal capacities
(``<thermal-dir>/tyndp2024/thermal_<year>_tyndp2024.csv``) with the ERAA 2024
technical parameters (``<thermal-dir>/eraa2024/thermal_params_eraa2024.csv``)
and the TYNDP fuel/CO2 prices (``<price-dir>/fuel_prices_<year>_tyndp2024.csv``)
and writes ``thermal_parameters_<year>_consolidated.csv``. The powerplant
configs read it as ``fuel_prices_csv``/``thermal_params_csv``; siting reads it
as ``thermal_parameters_csv``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tyndp_common.constants import MODEL_TARGET_YEARS  # noqa: E402
from tyndp_common.settings import DATA_ROOT, PROJECT_ROOT  # noqa: E402

DEFAULT_THERMAL_DIR = DATA_ROOT / "thermal"
DEFAULT_PRICE_DIR = DATA_ROOT / "prices"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "powerplants"
YEARS = MODEL_TARGET_YEARS

COUNTRY_PRICE_ALIASES = {
    "UK": "GB",
    "Turkey": "TR",
}
FUEL_PRICE_ALIASES = {
    "Gas": "Natural gas",
}

TYNDP_COLUMNS = [
    "country",
    "year",
    "source_year",
    "fuel_type",
    "plant_type",
    "installed_capacity",
    "n_units",
    "min_power_rel",
    "ramp_up_rate_mwh_per_h",
    "ramp_down_rate_mwh_per_h",
    "for_rel",
]
ERAA_META_COLUMNS = [
    "eraa_plant_type",
    "eraa_match_type",
]
ERAA_PARAMETER_COLUMNS = [
    "efficiency",
    "co2_em_factor_kg_gj",
    "co2_em_factor_kg_mwh_th",
    "co2_em_factor_kg_mwh_el",
    "var_cost_om_eur_mwh",
    "min_time_on_h",
    "min_time_off_h",
    "startup_fuel_warm_net_gj_per_mw_start",
    "startup_fix_cost_warm_eur_per_mw_start",
    "startup_fuel_cold_net_gj_per_mw_start",
    "startup_fix_cost_cold_eur_per_mw_start",
    "startup_fuel_hot_net_gj_per_mw_start",
    "startup_fix_cost_hot_eur_per_mw_start",
    "startup_transition_hot_to_warm_h",
    "startup_transition_hot_to_cold_h",
]
PRICE_COLUMNS = [
    "fuel_price_code",
    "fuel_price_type",
    "fuel_price_country",
    "fuel_price_source",
    "fuel_price_eur_mwh",
    "co2_price_code",
    "co2_price_eur_ton",
]
OUTPUT_COLUMNS = TYNDP_COLUMNS + ERAA_META_COLUMNS + ERAA_PARAMETER_COLUMNS + PRICE_COLUMNS


def read_semicolon_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=";"))


def parse_number(value: str | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.upper() == "NA":
        return None
    return float(text)


def format_number(value: float | None) -> str:
    if value is None:
        return ""
    if abs(value - round(value)) < 1e-12:
        return str(int(round(value)))
    return f"{value:.12g}"


def normalize_source_year(value: str) -> str:
    parsed = parse_number(value)
    return format_number(parsed)


def build_eraa_lookup(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    lookup: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        key = (row["fuel_type"], row["plant_type"])
        if key in lookup:
            raise ValueError(f"Duplicate ERAA key: {key}")
        lookup[key] = row
    return lookup


def match_eraa_row(
    row: dict[str, str],
    lookup: dict[tuple[str, str], dict[str, str]],
) -> tuple[dict[str, str], str]:
    exact_key = (row["fuel_type"], row["plant_type"])
    if exact_key in lookup:
        return lookup[exact_key], "exact"

    fallback_key = (row["fuel_type"], "Other")
    if fallback_key in lookup:
        return lookup[fallback_key], "fuel_other_fallback"

    raise ValueError(f"No ERAA parameters for fuel_type={row['fuel_type']!r}, plant_type={row['plant_type']!r}")


def build_price_data(rows: list[dict[str, str]]) -> dict[str, object]:
    exact: dict[tuple[str, str], dict[str, str]] = {}
    by_fuel: defaultdict[str, list[dict[str, str]]] = defaultdict(list)

    for row in rows:
        key = (row["country"], row["plant_type"])
        if key in exact:
            raise ValueError(f"Duplicate fuel-price key: {key}")
        exact[key] = row
        by_fuel[row["plant_type"]].append(row)

    unique_mwh: dict[str, float] = {}
    fuel_codes: dict[str, str] = {}
    for fuel_type, fuel_rows in by_fuel.items():
        codes = {row["plant_type_code"] for row in fuel_rows}
        if len(codes) != 1:
            raise ValueError(f"Multiple price codes for {fuel_type}: {sorted(codes)}")
        fuel_codes[fuel_type] = next(iter(codes))

        values = {value for value in (parse_number(row["price_eur_mwh"]) for row in fuel_rows) if value is not None}
        if len(values) == 1:
            unique_mwh[fuel_type] = next(iter(values))

    co2_rows = by_fuel.get("CO2", [])
    co2_values = {value for value in (parse_number(row["price_eur_ton"]) for row in co2_rows) if value is not None}
    if len(co2_values) != 1:
        raise ValueError(f"Expected one unique CO2 price, found {sorted(co2_values)}")
    if not co2_rows:
        raise ValueError("No CO2 price rows found")

    return {
        "exact": exact,
        "unique_mwh": unique_mwh,
        "fuel_codes": fuel_codes,
        "co2_price": next(iter(co2_values)),
        "co2_code": co2_rows[0]["plant_type_code"],
    }


def match_fuel_price(
    row: dict[str, str],
    price_data: dict[str, object],
) -> dict[str, str]:
    source_country = COUNTRY_PRICE_ALIASES.get(row["country"], row["country"])
    source_fuel = FUEL_PRICE_ALIASES.get(row["fuel_type"], row["fuel_type"])
    exact = price_data["exact"]
    unique_mwh = price_data["unique_mwh"]
    fuel_codes = price_data["fuel_codes"]
    assert isinstance(exact, dict)
    assert isinstance(unique_mwh, dict)
    assert isinstance(fuel_codes, dict)

    price_row = exact.get((source_country, source_fuel))
    exact_price = parse_number(price_row["price_eur_mwh"]) if price_row else None

    if exact_price is not None:
        price = exact_price
        price_source = "country"
        price_country = source_country
    elif source_fuel in unique_mwh:
        price = float(unique_mwh[source_fuel])
        price_source = "global_unique"
        price_country = ""
    else:
        price = None
        price_source = "missing_country_value" if price_row else "missing_no_unique_fallback"
        price_country = source_country if price_row else ""

    return {
        "fuel_price_code": str(fuel_codes.get(source_fuel, "")),
        "fuel_price_type": source_fuel,
        "fuel_price_country": price_country,
        "fuel_price_source": price_source,
        "fuel_price_eur_mwh": format_number(price),
        "co2_price_code": str(price_data["co2_code"]),
        "co2_price_eur_ton": format_number(float(price_data["co2_price"])),
    }


def consolidate_year(
    year: int,
    eraa_lookup: dict[tuple[str, str], dict[str, str]],
    *,
    thermal_dir: Path = DEFAULT_THERMAL_DIR,
    price_dir: Path = DEFAULT_PRICE_DIR,
) -> tuple[list[dict[str, str]], dict[str, object]]:
    thermal_path = thermal_dir / "tyndp2024" / f"thermal_{year}_tyndp2024.csv"
    price_path = price_dir / f"fuel_prices_{year}_tyndp2024.csv"
    thermal_rows = read_semicolon_csv(thermal_path)
    price_data = build_price_data(read_semicolon_csv(price_path))

    output_rows: list[dict[str, str]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    eraa_fallbacks = 0
    price_sources: defaultdict[str, int] = defaultdict(int)
    source_year_mismatches = 0

    for thermal_row in thermal_rows:
        key = (
            thermal_row["country"],
            thermal_row["fuel_type"],
            thermal_row["plant_type"],
        )
        if key in seen_keys:
            raise ValueError(f"Duplicate TYNDP thermal key for {year}: {key}")
        seen_keys.add(key)

        eraa_row, eraa_match_type = match_eraa_row(thermal_row, eraa_lookup)
        if eraa_match_type != "exact":
            eraa_fallbacks += 1

        efficiency = parse_number(eraa_row["efficiency"])
        co2_kg_gj = parse_number(eraa_row["co2_em_factor_kg_gj"])
        co2_kg_mwh_th = co2_kg_gj * 3.6 if co2_kg_gj is not None else None
        co2_kg_mwh_el = (
            co2_kg_mwh_th / efficiency
            if co2_kg_mwh_th is not None and efficiency is not None and efficiency > 0
            else None
        )

        source_year = normalize_source_year(thermal_row["year"])
        if source_year != str(year):
            source_year_mismatches += 1

        out = {
            "country": thermal_row["country"],
            "year": str(year),
            "source_year": source_year,
            "fuel_type": thermal_row["fuel_type"],
            "plant_type": thermal_row["plant_type"],
            "installed_capacity": thermal_row["installed_capacity"],
            "n_units": thermal_row["n_units"],
            "min_power_rel": thermal_row["min_power_rel"],
            "ramp_up_rate_mwh_per_h": thermal_row["ramp_up_rate_mwh_per_h"],
            "ramp_down_rate_mwh_per_h": thermal_row["ramp_down_rate_mwh_per_h"],
            "for_rel": thermal_row["for_rel"],
            "eraa_plant_type": eraa_row["plant_type"],
            "eraa_match_type": eraa_match_type,
            "co2_em_factor_kg_mwh_th": format_number(co2_kg_mwh_th),
            "co2_em_factor_kg_mwh_el": format_number(co2_kg_mwh_el),
        }
        for column in ERAA_PARAMETER_COLUMNS:
            if column not in {"co2_em_factor_kg_mwh_th", "co2_em_factor_kg_mwh_el"}:
                out[column] = eraa_row[column]

        price_fields = match_fuel_price(thermal_row, price_data)
        price_sources[price_fields["fuel_price_source"]] += 1
        out.update(price_fields)
        output_rows.append(out)

    output_rows.sort(key=lambda row: (row["country"], row["fuel_type"], row["plant_type"]))
    diagnostics = {
        "rows": len(output_rows),
        "eraa_fallbacks": eraa_fallbacks,
        "price_sources": dict(sorted(price_sources.items())),
        "source_year_mismatches": source_year_mismatches,
    }
    return output_rows, diagnostics


def write_output(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter=";", fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--thermal-dir",
        type=Path,
        default=DEFAULT_THERMAL_DIR,
        help="Folder with tyndp2024/thermal_<year>_tyndp2024.csv and eraa2024/thermal_params_eraa2024.csv.",
    )
    parser.add_argument(
        "--price-dir",
        type=Path,
        default=DEFAULT_PRICE_DIR,
        help="Folder with fuel_prices_<year>_tyndp2024.csv.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--years", nargs="+", type=int, default=list(YEARS))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    eraa_lookup = build_eraa_lookup(read_semicolon_csv(args.thermal_dir / "eraa2024" / "thermal_params_eraa2024.csv"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for year in args.years:
        rows, diagnostics = consolidate_year(year, eraa_lookup, thermal_dir=args.thermal_dir, price_dir=args.price_dir)
        output_path = args.output_dir / f"thermal_parameters_{year}_consolidated.csv"
        write_output(output_path, rows)
        print(f"Wrote {output_path}")
        print(f"Diagnostics: {diagnostics}")


if __name__ == "__main__":
    main()
