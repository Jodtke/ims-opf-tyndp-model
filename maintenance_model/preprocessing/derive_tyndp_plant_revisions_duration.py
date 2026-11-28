"""
Build country-level thermal revision-duration tables from raw TYNDP 2024 data.

The output schema mirrors the historical ENTSO-E based revision-duration tables
used by the thermal disaggregation workflow:

    country_final;fuel_type_code;technology;...;revision_duration_weeks;...

TYNDP provides planned outage durations in days. This script aggregates those
durations capacity-weighted by country, mapped fuel code, and mapped technology,
then converts the aggregated days to integer weeks. Positive durations below one
week are rounded up only when they are at least `min_positive_week_days`; with
the default threshold of 3, a 3-day planned outage becomes 1 week while 1-2 days
would remain 0 weeks.
"""

# Data source: ENTSO-E/ENTSOG, TYNDP 2024 Scenarios, National Trends inputs:
# https://2024.entsos-tyndp-scenarios.eu/download/
# Capacity weighting and the integer-week threshold above are local processing
# choices, not a claim to reproduce the scenario-building optimization.

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.data_roots import MAINTENANCE_INPUT_ROOT, RAW_DATA_ROOT

DEFAULT_RAW_DIR = RAW_DATA_ROOT / "thermal" / "tyndp2024"
# The model reads the duration tables from the root of the maintenance input tree.
DEFAULT_OUTPUT_DIR = MAINTENANCE_INPUT_ROOT
DEFAULT_HISTORICAL_CSV = (
    DEFAULT_OUTPUT_DIR
    / "plants_median_revision_duration_weeks_country_2015-2025_planned.csv"
)
DEFAULT_SCENARIO = "NationalTrends"
TYNDP_FILE_RE = re.compile(r"thermal_parameters_(?P<year>\d{4})_tyndp2024\.csv$")

OUTPUT_COLUMNS = [
    "country_final",
    "fuel_type_code",
    "technology",
    "n_plants",
    "n_years_median",
    "total_capacity",
    "revision_duration_weeks",
    "weighted_mean_revision_nyears_duration_weeks",
    "weighted_mean_revision_capacity_duration_weeks",
    "weighted_mean_revision_capacity_nyears_duration_weeks",
]

FUEL_MAP = {
    "GAS": "B04",
    "NATURAL GAS": "B04",
    "HARD COAL": "B05",
    "COAL": "B05",
    "LIGNITE": "B02",
    "BROWN COAL": "B02",
    "OIL": "B06",
    "OIL SHALE": "B07",
    "NUCLEAR": "B14",
    "BIOMASS": "B01",
    "BIOFUEL": "B01",
    "BIOGAS": "B01",
    "WASTE": "B17",
    "GEOTHERMAL": "B09",
    "OTHER": "B20",
    "OTHERS": "B20",
}

COUNTRY_ALIASES = {
    "ALGERIA": "DZ",
    "EGYPT": "EG",
    "GEORGIA": "GE",
    "ISRAEL": "IL",
    "LIBYA": "LY",
    "MOROCCO": "MA",
    "PALESTINE": "PS",
    "TUNISIA": "TN",
    "TURKEY": "TR",
    "UK": "GB",
    "GBR": "GB",
    "UNITED KINGDOM": "GB",
    "UNITEDKINGDOM": "GB",
    "GREAT BRITAIN": "GB",
    "GREATBRITAIN": "GB",
    "NORTHERN IRELAND": "NI",
    "NORTHERNIRELAND": "NI",
    "NORTH IRELAND": "NI",
    "NORTHIRELAND": "NI",
    "NORDIRLAND": "NI",
    "NORD IRLAND": "NI",
    "NIR": "NI",
    "UKRAINE": "UA",
    "UKR": "UA",
    "MOLDOVA": "MD",
    "REPUBLIC OF MOLDOVA": "MD",
    "MOLDOVA REPUBLIC OF": "MD",
    "MOLDAU": "MD",
    "MOLDAWIEN": "MD",
    "MOLDAVIEN": "MD",
    "MOLDAVIA": "MD",
    "MDA": "MD",
    "EL": "GR",
}


@dataclass
class GroupAccumulator:
    capacity_mw: float = 0.0
    outage_days_x_capacity: float = 0.0
    n_units: float = 0.0
    row_count: int = 0

    def add(self, *, capacity_mw: float, outage_days: float, n_units: float) -> None:
        self.capacity_mw += capacity_mw
        self.outage_days_x_capacity += outage_days * capacity_mw
        if n_units > 0:
            self.n_units += n_units
        self.row_count += 1

    @property
    def outage_days_weighted(self) -> float:
        if self.capacity_mw <= 0.0:
            return 0.0
        return self.outage_days_x_capacity / self.capacity_mw

    @property
    def n_plants(self) -> float:
        return self.n_units if self.n_units > 0.0 else float(self.row_count)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Derive TYNDP-based revision-duration input tables."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO)
    parser.add_argument("--years", nargs="*", type=int, default=None)
    parser.add_argument("--historical-csv", type=Path, default=DEFAULT_HISTORICAL_CSV)
    parser.add_argument(
        "--min-positive-week-days",
        type=float,
        default=3.0,
        help=(
            "Positive durations below 7 days are set to one week only when "
            "they are at least this many days. Default: 3."
        ),
    )
    parser.add_argument("--skip-comparison", action="store_true")
    return parser.parse_args()


def read_csv_semicolon(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        return [{str(k).strip(): (v or "").strip() for k, v in row.items()} for row in reader]


def write_csv_semicolon(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter=";", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: format_value(row.get(column, "")) for column in columns})


def format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if value.is_integer():
            return str(int(value))
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value)


def safe_float(value: Any, default: float = 0.0) -> float:
    text = str(value or "").strip().replace(",", ".")
    if not text:
        return default
    try:
        parsed = float(text)
    except ValueError:
        return default
    if math.isnan(parsed) or math.isinf(parsed):
        return default
    return parsed


def norm_country(value: Any) -> str:
    code = re.sub(r"[\s_\-]+", " ", str(value or "").strip().upper())
    if code in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[code]
    compact = re.sub(r"[^A-Z0-9]+", "", code)
    return COUNTRY_ALIASES.get(compact, code)


def map_fuel_code(raw_fuel: Any) -> str:
    fuel = str(raw_fuel or "").strip().upper()
    if fuel in FUEL_MAP:
        return FUEL_MAP[fuel]
    if "HYDROGEN" in fuel:
        return "B101"
    if "NUCLEAR" in fuel:
        return "B14"
    if "LIGNITE" in fuel or "BROWN COAL" in fuel:
        return "B02"
    if "COAL" in fuel:
        return "B05"
    if "GAS" in fuel:
        return "B04"
    if "OIL SHALE" in fuel:
        return "B07"
    if "OIL" in fuel:
        return "B06"
    if "BIO" in fuel:
        return "B01"
    if "WASTE" in fuel:
        return "B17"
    if "GEOTHERM" in fuel:
        return "B09"
    return "B20"


def map_technology_label(raw_tech: Any, fuel_code: str) -> str:
    fuel = str(fuel_code or "").strip().upper()
    if fuel == "B14":
        return "Nuclear"

    tech = str(raw_tech or "").strip().upper()
    if "CCGT" in tech:
        return "CCGT"
    if "OCGT" in tech or "OPEN CYCLE" in tech:
        return "OCGT"
    if "STEAM" in tech:
        return "Steam Turbine"
    return ""


def days_to_weeks(days: float, *, min_positive_week_days: float) -> int:
    clean_days = max(0.0, float(days))
    full_weeks = math.floor(clean_days / 7.0)
    if full_weeks == 0 and clean_days >= float(min_positive_week_days):
        return 1
    return full_weeks


def discover_tyndp_files(raw_dir: Path, years: Iterable[int] | None) -> list[Path]:
    wanted = {int(year) for year in years} if years else None
    files: list[Path] = []
    for path in sorted(raw_dir.glob("thermal_parameters_*_tyndp2024.csv")):
        match = TYNDP_FILE_RE.match(path.name)
        if match is None:
            continue
        year = int(match.group("year"))
        if wanted is not None and year not in wanted:
            continue
        files.append(path)
    if not files:
        suffix = "" if wanted is None else f" for years {sorted(wanted)}"
        raise FileNotFoundError(f"No TYNDP thermal parameter CSV files found in {raw_dir}{suffix}.")
    return files


def year_from_file(path: Path) -> int:
    match = TYNDP_FILE_RE.match(path.name)
    if match is None:
        raise ValueError(f"Could not infer TYNDP target year from {path.name}.")
    return int(match.group("year"))


def build_duration_rows(
    path: Path,
    *,
    scenario: str,
    min_positive_week_days: float,
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], GroupAccumulator] = defaultdict(GroupAccumulator)
    rows = read_csv_semicolon(path)
    for row in rows:
        if scenario and str(row.get("scenario", "")).strip() != scenario:
            continue

        capacity = safe_float(row.get("net_capacity_MW"), 0.0)
        if capacity <= 0.0:
            continue

        country = norm_country(row.get("country"))
        if not country:
            continue

        fuel_code = map_fuel_code(row.get("fuel_type"))
        technology = map_technology_label(row.get("plant_type"), fuel_code)
        outage_days = max(0.0, safe_float(row.get("planned_outage_number_of_days"), 0.0))
        n_units = max(0.0, safe_float(row.get("number_of_units"), 0.0))
        groups[(country, fuel_code, technology)].add(
            capacity_mw=capacity,
            outage_days=outage_days,
            n_units=n_units,
        )

    output_rows: list[dict[str, Any]] = []
    for (country, fuel_code, technology), acc in sorted(groups.items()):
        duration_weeks = days_to_weeks(
            acc.outage_days_weighted,
            min_positive_week_days=min_positive_week_days,
        )
        output_rows.append(
            {
                "country_final": country,
                "fuel_type_code": fuel_code,
                "technology": technology,
                "n_plants": round(acc.n_plants, 6),
                "n_years_median": 1,
                "total_capacity": round(acc.capacity_mw, 6),
                "revision_duration_weeks": duration_weeks,
                "weighted_mean_revision_nyears_duration_weeks": duration_weeks,
                "weighted_mean_revision_capacity_duration_weeks": duration_weeks,
                "weighted_mean_revision_capacity_nyears_duration_weeks": duration_weeks,
            }
        )
    return output_rows


def write_duration_tables(
    *,
    raw_dir: Path,
    output_dir: Path,
    years: Iterable[int] | None,
    scenario: str,
    min_positive_week_days: float,
) -> dict[int, list[Path]]:
    written: dict[int, list[Path]] = {}
    for input_file in discover_tyndp_files(raw_dir, years):
        year = year_from_file(input_file)
        rows = build_duration_rows(
            input_file,
            scenario=scenario,
            min_positive_week_days=min_positive_week_days,
        )
        year_paths = []
        for variant in ("std", "long"):
            output_path = (
                output_dir
                / f"plants_{variant}_revision_duration_weeks_country_{year}_tyndp2024.csv"
            )
            write_csv_semicolon(output_path, rows, OUTPUT_COLUMNS)
            year_paths.append(output_path)
        written[year] = year_paths
    return written


def type_key(row: dict[str, str]) -> tuple[str, str]:
    return (
        str(row.get("fuel_type_code", "")).strip().upper(),
        str(row.get("technology", "")).strip(),
    )


def read_type_set(path: Path) -> set[tuple[str, str]]:
    return {type_key(row) for row in read_csv_semicolon(path)}


def write_type_comparison(
    *,
    historical_csv: Path,
    output_dir: Path,
    written: dict[int, list[Path]],
) -> Path:
    historical_types = read_type_set(historical_csv)
    rows: list[dict[str, Any]] = []
    for year, paths in sorted(written.items()):
        tyndp_types = read_type_set(paths[0])
        for fuel_code, technology in sorted(historical_types | tyndp_types):
            in_historical = (fuel_code, technology) in historical_types
            in_tyndp = (fuel_code, technology) in tyndp_types
            if in_historical and in_tyndp:
                status = "common"
            elif in_historical:
                status = "missing_in_tyndp"
            else:
                status = "extra_in_tyndp"
            rows.append(
                {
                    "year": year,
                    "fuel_type_code": fuel_code,
                    "technology": technology,
                    "in_historical": int(in_historical),
                    "in_tyndp": int(in_tyndp),
                    "status": status,
                }
            )

    comparison_path = output_dir / "plants_revision_duration_type_comparison_tyndp2024_vs_historical.csv"
    write_csv_semicolon(
        comparison_path,
        rows,
        ["year", "fuel_type_code", "technology", "in_historical", "in_tyndp", "status"],
    )
    return comparison_path


def print_summary(written: dict[int, list[Path]], comparison_path: Path | None) -> None:
    for year, paths in sorted(written.items()):
        row_count = len(read_csv_semicolon(paths[0]))
        print(f"{year}: wrote {row_count} rows")
        for path in paths:
            print(f"  {path}")

    if comparison_path is not None:
        comparison = read_csv_semicolon(comparison_path)
        by_year: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for row in comparison:
            by_year[row["year"]][row["status"]] += 1
        print(f"type comparison: {comparison_path}")
        for year in sorted(by_year, key=int):
            counts = by_year[year]
            print(
                f"  {year}: common={counts['common']}, "
                f"missing_in_tyndp={counts['missing_in_tyndp']}, "
                f"extra_in_tyndp={counts['extra_in_tyndp']}"
            )


def main() -> None:
    args = parse_args()
    written = write_duration_tables(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        years=args.years,
        scenario=args.scenario,
        min_positive_week_days=args.min_positive_week_days,
    )
    comparison_path = None
    if not args.skip_comparison:
        comparison_path = write_type_comparison(
            historical_csv=args.historical_csv,
            output_dir=args.output_dir,
            written=written,
        )
    print_summary(written, comparison_path)


if __name__ == "__main__":
    main()
