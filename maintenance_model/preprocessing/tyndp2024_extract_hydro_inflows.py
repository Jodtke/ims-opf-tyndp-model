#!/usr/bin/env python3
"""Extract the TYNDP 2024 PEMMDB hydro inflows and constraints per market node.

Raw-data preparation for network_disaggregation, not part of the maintenance
pipeline. network_disaggregation reads the year-specific results from
<data-root>/raw/hydro/tyndp2024 (``..._<year>_tyndp2024.csv``);
see tyndp2024_aggregate_hydro_country.py for the country aggregation.
"""
from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from typing import Self

if __package__:
    from .hydro_common import sum_optional, write_csv
else:
    from hydro_common import sum_optional, write_csv

NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "rel": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}

FILE_RE = re.compile(
    r"^PEMMDB_(?P<market_node>.+?)_Hydro_Inflows_(?P<target_year>\d{4})$",
    re.IGNORECASE,
)

COUNTRY_RE = re.compile(r"^(?P<country>[A-Za-z]{2})")
MISSING_TOKENS = {"", "no value provided", "nan", "n/a", "#n/a"}

UNIFORM_OUTPUT_MAP = {
    "MIN_TURB_EN": "min_turb_en_gwh_day",
    "MAX_TURB_EN": "max_turb_en_gwh_day",
    "MIN_PUMP_EN": "min_pump_en_gwh_day",
    "MAX_PUMP_EN": "max_pump_en_gwh_day",
    "MIN_TURB": "min_turb_mw",
    "MAX_TURB": "max_turb_mw",
    "MIN_PUMP": "min_pump_mw",
    "MAX_PUMP": "max_pump_mw",
    "RES_LEVEL_DAY": "res_level_day",
    "MIN_RES_HIST": "min_res_hist",
    "MAX_RES_HIST": "max_res_hist",
    "MIN_RES_TECH": "min_res_tech",
    "MAX_RES_TECH": "max_res_tech",
}

SUMMABLE_UNIFORM_FIELDS = {
    "min_turb_en_gwh_day",
    "max_turb_en_gwh_day",
    "min_pump_en_gwh_day",
    "max_pump_en_gwh_day",
    "min_turb_mw",
    "max_turb_mw",
    "min_pump_mw",
    "max_pump_mw",
}

LEVEL_UNIFORM_FIELDS = {
    "res_level_day",
    "min_res_hist",
    "max_res_hist",
    "min_res_tech",
    "max_res_tech",
}

INFLOW_FIELDS = [
    "country",
    "market_node",
    "ref_year",
    "weather_year",
    "week",
    "plant_type",
    "technology",
    "inflow_gwh_week",
]

UNIFORM_FIELDS = [
    "country",
    "market_node",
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
    "market_node",
    "ref_year",
    "plant_type",
    "technology",
    "turb_mw",
    "pump_mw",
    "storage_gwh",
]


@dataclass(frozen=True)
class TechSpec:
    sheet_prefix: str
    plant_type: str
    technology: str
    period_kind: str


TECH_SPECS: Sequence[TechSpec] = (
    TechSpec("Run of River", "ror", "open_loop", "day"),
    TechSpec("Pondage", "ror", "open_loop", "day"),
    TechSpec("Reservoir", "wr", "open_loop", "week"),
    TechSpec("PS Open", "phs", "open_loop", "week"),
    TechSpec("PS Closed", "phs", "closed_loop", "week"),
)


@dataclass
class SheetData:
    name: str
    cells: dict[int, dict[int, str | None]]
    max_row: int
    max_col: int

    def get(self, row: int, col: int) -> str | None:
        return self.cells.get(row, {}).get(col)


def normalize_token(value: str | None) -> str | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    if text.lower() in MISSING_TOKENS:
        return None
    return text


def parse_float(value: str | None) -> float | None:
    token = normalize_token(value)
    if token is None:
        return None
    try:
        return float(token)
    except ValueError:
        return None


def parse_int(value: str | None) -> int | None:
    token = normalize_token(value)
    if token is None:
        return None
    try:
        return int(float(token))
    except ValueError:
        return None


def week_from_period(period_kind: str, period_value: int) -> int:
    if period_kind == "week":
        return period_value
    return ((period_value - 1) // 7) + 1


def extract_market_node(path: Path) -> str:
    match = FILE_RE.match(path.stem)
    if match:
        return match.group("market_node")
    return path.stem


def extract_ref_year(path: Path) -> int:
    match = FILE_RE.match(path.stem)
    if match:
        return int(match.group("target_year"))
    raise ValueError(f"Could not extract reference year from '{path.name}'.")


def extract_country(market_node: str) -> str:
    match = COUNTRY_RE.match(market_node)
    if match:
        return match.group("country").upper()
    return market_node[:2].upper()


def column_index(cell_ref: str) -> tuple[int, int]:
    col_value = 0
    row_part: list[str] = []
    for char in cell_ref:
        if char.isalpha():
            col_value = (col_value * 26) + (ord(char.upper()) - 64)
        elif char.isdigit():
            row_part.append(char)
    if not row_part:
        return col_value, 0
    return col_value, int("".join(row_part))


class XlsxWorkbook:
    def __init__(self, path: Path):
        self.path = path
        self.archive = zipfile.ZipFile(path)
        self.shared_strings = self._load_shared_strings()
        self.sheet_targets = self._load_sheet_targets()

    def close(self) -> None:
        self.archive.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _load_shared_strings(self) -> list[str]:
        if "xl/sharedStrings.xml" not in self.archive.namelist():
            return []
        root = ET.fromstring(self.archive.read("xl/sharedStrings.xml"))
        shared: list[str] = []
        for si in root.findall("main:si", NS):
            parts = [text.text or "" for text in si.iterfind(".//main:t", NS)]
            shared.append("".join(parts))
        return shared

    def _load_sheet_targets(self) -> dict[str, str]:
        workbook = ET.fromstring(self.archive.read("xl/workbook.xml"))
        rels = ET.fromstring(self.archive.read("xl/_rels/workbook.xml.rels"))
        rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}
        sheet_targets: dict[str, str] = {}
        for sheet in workbook.find("main:sheets", NS):
            rel_id = sheet.attrib[
                "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
            ]
            target = rel_map[rel_id]
            if target.startswith("/"):
                sheet_targets[sheet.attrib["name"]] = target.lstrip("/")
            elif target.startswith("xl/"):
                sheet_targets[sheet.attrib["name"]] = target
            else:
                sheet_targets[sheet.attrib["name"]] = f"xl/{target}"
        return sheet_targets

    def read_sheet(self, name: str) -> SheetData:
        target = self.sheet_targets[name]
        root = ET.fromstring(self.archive.read(target))
        cells: dict[int, dict[int, str | None]] = {}
        max_row = 0
        max_col = 0
        for cell in root.iterfind(".//main:c", NS):
            col, row = column_index(cell.attrib.get("r", "A1"))
            max_row = max(max_row, row)
            max_col = max(max_col, col)

            cell_type = cell.attrib.get("t")
            value_node = cell.find("main:v", NS)
            if cell_type == "s" and value_node is not None:
                value = self.shared_strings[int(value_node.text)]
            elif cell_type == "inlineStr":
                value = "".join(text.text or "" for text in cell.iterfind(".//main:t", NS))
            elif value_node is not None:
                value = value_node.text
            else:
                value = None

            cells.setdefault(row, {})[col] = value
        return SheetData(name=name, cells=cells, max_row=max_row, max_col=max_col)


def aggregate_uniform_values(
    short_name: str,
    values: Sequence[tuple[int, float]],
    mode: str,
) -> float | None:
    if not values:
        return None
    ordered = sorted(values, key=lambda item: item[0])
    numbers = [value for _, value in ordered]
    if mode == "first":
        return numbers[0]
    if mode == "mean":
        return sum(numbers) / len(numbers)
    if short_name == "RES_LEVEL_DAY":
        return numbers[0]
    if short_name.startswith("MIN_"):
        return max(numbers)
    if short_name.startswith("MAX_"):
        return min(numbers)
    return numbers[0]


def first_non_null(left: float | None, right: float | None) -> float | None:
    if left is not None:
        return left
    return right


def base_dimensions(path: Path) -> dict[str, object]:
    market_node = extract_market_node(path)
    return {
        "country": extract_country(market_node),
        "market_node": market_node,
        "ref_year": extract_ref_year(path),
    }


def extract_inflow_rows(
    workbook: XlsxWorkbook,
    path: Path,
    spec: TechSpec,
    keep_empty_rows: bool,
) -> Iterator[dict[str, object]]:
    sheet = workbook.read_sheet(f"{spec.sheet_prefix} - Year Dependent")
    base = base_dimensions(path)

    year_columns: list[tuple[int, int]] = []
    for col in range(4, sheet.max_col + 1):
        weather_year = parse_int(sheet.get(2, col))
        if weather_year is not None:
            year_columns.append((col, weather_year))

    if spec.period_kind == "week":
        for row in range(3, sheet.max_row + 1):
            if normalize_token(sheet.get(row, 2)) != "INFLOW":
                continue
            week = parse_int(sheet.get(row, 3))
            if week is None:
                continue
            for col, weather_year in year_columns:
                value = parse_float(sheet.get(row, col))
                if value is None and not keep_empty_rows:
                    continue
                yield {
                    **base,
                    "weather_year": weather_year,
                    "week": week,
                    "plant_type": spec.plant_type,
                    "technology": spec.technology,
                    "inflow_gwh_week": value,
                }
        return

    weekly_accumulator: dict[tuple[int, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for row in range(3, sheet.max_row + 1):
        if normalize_token(sheet.get(row, 2)) != "INFLOW":
            continue
        day = parse_int(sheet.get(row, 3))
        if day is None:
            continue
        week = week_from_period(spec.period_kind, day)
        for col, weather_year in year_columns:
            value = parse_float(sheet.get(row, col))
            if value is None:
                continue
            key = (weather_year, week)
            weekly_accumulator[key][0] += value
            weekly_accumulator[key][1] += 1

    max_week = week_from_period(spec.period_kind, 366)
    for _, weather_year in year_columns:
        for week in range(1, max_week + 1):
            total, count = weekly_accumulator.get((weather_year, week), (0.0, 0.0))
            if count == 0 and not keep_empty_rows:
                continue
            yield {
                **base,
                "weather_year": weather_year,
                "week": week,
                "plant_type": spec.plant_type,
                "technology": spec.technology,
                "inflow_gwh_week": total if count else None,
            }


def extract_uniform_rows(
    workbook: XlsxWorkbook,
    path: Path,
    spec: TechSpec,
    daily_uniform_aggregation: str,
    keep_empty_rows: bool,
) -> Iterator[dict[str, object]]:
    sheet = workbook.read_sheet(f"{spec.sheet_prefix} - Uniform")
    base = base_dimensions(path)

    relevant_columns: dict[int, str] = {}
    for col in range(2, sheet.max_col + 1):
        short_name = normalize_token(sheet.get(5, col))
        if short_name in UNIFORM_OUTPUT_MAP:
            relevant_columns[col] = short_name

    if spec.period_kind == "week":
        for row in range(6, sheet.max_row + 1):
            week = parse_int(sheet.get(row, 1))
            if week is None:
                continue
            output_row: dict[str, object] = {
                **base,
                "week": week,
                "plant_type": spec.plant_type,
                "technology": spec.technology,
            }
            has_value = False
            for col, short_name in relevant_columns.items():
                output_field = UNIFORM_OUTPUT_MAP[short_name]
                value = parse_float(sheet.get(row, col))
                output_row[output_field] = value
                has_value = has_value or value is not None
            for field in UNIFORM_FIELDS:
                output_row.setdefault(field, None)
            if has_value or keep_empty_rows:
                yield output_row
        return

    weekly_values: dict[int, dict[str, list[tuple[int, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    observed_weeks = set()
    for row in range(6, sheet.max_row + 1):
        day = parse_int(sheet.get(row, 1))
        if day is None:
            continue
        week = week_from_period(spec.period_kind, day)
        observed_weeks.add(week)
        for col, short_name in relevant_columns.items():
            value = parse_float(sheet.get(row, col))
            if value is not None:
                weekly_values[week][short_name].append((day, value))

    for week in sorted(observed_weeks):
        output_row = {
            **base,
            "week": week,
            "plant_type": spec.plant_type,
            "technology": spec.technology,
        }
        has_value = False
        for short_name, output_field in UNIFORM_OUTPUT_MAP.items():
            value = aggregate_uniform_values(
                short_name=short_name,
                values=weekly_values[week].get(short_name, []),
                mode=daily_uniform_aggregation,
            )
            output_row[output_field] = value
            has_value = has_value or value is not None
        for field in UNIFORM_FIELDS:
            output_row.setdefault(field, None)
        if has_value or keep_empty_rows:
            yield output_row


def extract_capacity_rows(workbook: XlsxWorkbook, path: Path) -> list[dict[str, object]]:
    sheet = workbook.read_sheet("MarketNodeInfo")
    base = base_dimensions(path)

    labels: dict[str, float | None] = {}
    for row in range(1, sheet.max_row + 1):
        label = normalize_token(sheet.get(row, 1))
        if label is None:
            continue
        labels[label] = parse_float(sheet.get(row, 2))

    rows = {
        ("ror", "open_loop"): {
            **base,
            "plant_type": "ror",
            "technology": "open_loop",
            "turb_mw": 0.0,
            "pump_mw": 0.0,
            "storage_gwh": 0.0,
        },
        ("wr", "open_loop"): {
            **base,
            "plant_type": "wr",
            "technology": "open_loop",
            "turb_mw": 0.0,
            "pump_mw": 0.0,
            "storage_gwh": 0.0,
        },
        ("phs", "open_loop"): {
            **base,
            "plant_type": "phs",
            "technology": "open_loop",
            "turb_mw": 0.0,
            "pump_mw": 0.0,
            "storage_gwh": 0.0,
        },
        ("phs", "closed_loop"): {
            **base,
            "plant_type": "phs",
            "technology": "closed_loop",
            "turb_mw": 0.0,
            "pump_mw": 0.0,
            "storage_gwh": 0.0,
        },
    }

    def add_value(key: tuple[str, str], field: str, label: str, absolute: bool = False) -> None:
        value = labels.get(label)
        if value is None:
            return
        if absolute:
            value = abs(value)
        rows[key][field] = float(rows[key][field]) + value

    add_value(("ror", "open_loop"), "turb_mw", "Run of River - MW")
    add_value(("ror", "open_loop"), "turb_mw", "Pondage - MW")
    add_value(("ror", "open_loop"), "storage_gwh", "Pondage - GWh")

    add_value(("wr", "open_loop"), "turb_mw", "Reservoir - MW")
    add_value(("wr", "open_loop"), "storage_gwh", "Reservoir - GWh")

    add_value(("phs", "open_loop"), "turb_mw", "PS Open (turbine) - MW")
    add_value(("phs", "open_loop"), "pump_mw", "PS Open (pump) - MW", absolute=True)
    add_value(("phs", "open_loop"), "storage_gwh", "PS Open - GWh")

    add_value(("phs", "closed_loop"), "turb_mw", "PS Closed (turbine) - MW")
    add_value(("phs", "closed_loop"), "pump_mw", "PS Closed (pump) - MW", absolute=True)
    add_value(("phs", "closed_loop"), "storage_gwh", "PS Closed - GWh")

    return [rows[key] for key in sorted(rows)]


def combine_inflow_rows(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], dict[str, object]] = {}
    for row in rows:
        key = (
            row["country"],
            row["market_node"],
            row["ref_year"],
            row["weather_year"],
            row["week"],
            row["plant_type"],
            row["technology"],
        )
        target = grouped.get(key)
        if target is None:
            grouped[key] = dict(row)
            continue
        target["inflow_gwh_week"] = sum_optional(
            target["inflow_gwh_week"],  # type: ignore[arg-type]
            row["inflow_gwh_week"],  # type: ignore[arg-type]
        )
    return [grouped[key] for key in sorted(grouped)]


def combine_uniform_rows(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], dict[str, object]] = {}
    for row in rows:
        key = (
            row["country"],
            row["market_node"],
            row["ref_year"],
            row["week"],
            row["plant_type"],
            row["technology"],
        )
        target = grouped.get(key)
        if target is None:
            grouped[key] = dict(row)
            continue
        for field in SUMMABLE_UNIFORM_FIELDS:
            target[field] = sum_optional(
                target[field],  # type: ignore[arg-type]
                row[field],  # type: ignore[arg-type]
            )
        for field in LEVEL_UNIFORM_FIELDS:
            target[field] = first_non_null(
                target[field],  # type: ignore[arg-type]
                row[field],  # type: ignore[arg-type]
            )
    return [grouped[key] for key in sorted(grouped)]


def collect_inflow_rows(
    input_files: Sequence[Path],
    keep_empty_rows: bool,
) -> list[dict[str, object]]:
    raw_rows: list[dict[str, object]] = []
    for path in input_files:
        with XlsxWorkbook(path) as workbook:
            for spec in TECH_SPECS:
                raw_rows.extend(extract_inflow_rows(workbook, path, spec, keep_empty_rows))
    return combine_inflow_rows(raw_rows)


def collect_uniform_rows(
    input_files: Sequence[Path],
    daily_uniform_aggregation: str,
    keep_empty_rows: bool,
) -> list[dict[str, object]]:
    raw_rows: list[dict[str, object]] = []
    for path in input_files:
        with XlsxWorkbook(path) as workbook:
            for spec in TECH_SPECS:
                raw_rows.extend(
                    extract_uniform_rows(
                        workbook=workbook,
                        path=path,
                        spec=spec,
                        daily_uniform_aggregation=daily_uniform_aggregation,
                        keep_empty_rows=keep_empty_rows,
                    )
                )
    return combine_uniform_rows(raw_rows)


def collect_capacity_rows(input_files: Sequence[Path]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in input_files:
        with XlsxWorkbook(path) as workbook:
            rows.extend(extract_capacity_rows(workbook, path))
    return rows


def pyarrow_schema(dataset_name: str):
    try:
        import pyarrow as pa  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Parquet export requires pyarrow. Install it with 'python -m pip install pyarrow'."
        ) from exc

    if dataset_name == "inflow":
        return pa.schema(
            [
                ("country", pa.string()),
                ("market_node", pa.string()),
                ("ref_year", pa.int64()),
                ("weather_year", pa.int64()),
                ("week", pa.int64()),
                ("plant_type", pa.string()),
                ("technology", pa.string()),
                ("inflow_gwh_week", pa.float64()),
            ]
        )
    if dataset_name == "uniform":
        return pa.schema(
            [
                ("country", pa.string()),
                ("market_node", pa.string()),
                ("ref_year", pa.int64()),
                ("week", pa.int64()),
                ("plant_type", pa.string()),
                ("technology", pa.string()),
                ("min_turb_en_gwh_day", pa.float64()),
                ("max_turb_en_gwh_day", pa.float64()),
                ("min_pump_en_gwh_day", pa.float64()),
                ("max_pump_en_gwh_day", pa.float64()),
                ("min_turb_mw", pa.float64()),
                ("max_turb_mw", pa.float64()),
                ("min_pump_mw", pa.float64()),
                ("max_pump_mw", pa.float64()),
                ("res_level_day", pa.float64()),
                ("min_res_hist", pa.float64()),
                ("max_res_hist", pa.float64()),
                ("min_res_tech", pa.float64()),
                ("max_res_tech", pa.float64()),
            ]
        )
    return pa.schema(
        [
            ("country", pa.string()),
            ("market_node", pa.string()),
            ("ref_year", pa.int64()),
            ("plant_type", pa.string()),
            ("technology", pa.string()),
            ("turb_mw", pa.float64()),
            ("pump_mw", pa.float64()),
            ("storage_gwh", pa.float64()),
        ]
    )


def write_parquet(
    path: Path,
    rows: Iterable[Mapping[str, object]],
    dataset_name: str,
    chunk_size: int = 100_000,
) -> int:
    import pyarrow as pa  # type: ignore
    import pyarrow.parquet as pq  # type: ignore

    schema = pyarrow_schema(dataset_name)
    writer = None
    buffer: list[Mapping[str, object]] = []
    row_count = 0

    try:
        for row in rows:
            buffer.append(row)
            if len(buffer) < chunk_size:
                continue
            table = pa.Table.from_pylist(buffer, schema=schema)
            if writer is None:
                writer = pq.ParquetWriter(path, schema)
            writer.write_table(table)
            row_count += len(buffer)
            buffer.clear()

        if buffer:
            table = pa.Table.from_pylist(buffer, schema=schema)
            if writer is None:
                writer = pq.ParquetWriter(path, schema)
            writer.write_table(table)
            row_count += len(buffer)
            buffer.clear()

        if writer is None:
            empty_table = pa.Table.from_pylist([], schema=schema)
            writer = pq.ParquetWriter(path, schema)
            writer.write_table(empty_table)
    finally:
        if writer is not None:
            writer.close()

    return row_count


def discover_input_files(input_dir: Path, pattern: str) -> list[Path]:
    files = sorted(input_dir.rglob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No input files found in '{input_dir}' matching pattern '{pattern}'."
        )
    return files


def build_output_paths(output_dir: Path, output_format: str) -> dict[str, Path]:
    suffix = ".parquet" if output_format == "parquet" else ".csv"
    return {
        "inflow": output_dir / f"hydro_inflow_profiles_weekly{suffix}",
        "uniform": output_dir / f"hydro_uniform_constraints_weekly{suffix}",
        "capacity": output_dir / f"hydro_market_node_capacities{suffix}",
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Flatten PEMMDB hydro inflow workbooks across one or multiple reference-year "
            "folders. Pondage is merged into the ror/open_loop group."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("."),
        help="Root directory containing PEMMDB hydro inflow Excel files.",
    )
    parser.add_argument(
        "--pattern",
        default="PEMMDB_*_Hydro_Inflows_*.xlsx",
        help="File pattern used during recursive workbook discovery.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory for the generated CSV or Parquet files.",
    )
    parser.add_argument(
        "--format",
        choices=("csv", "parquet"),
        default="csv",
        help="Output format. Parquet requires pyarrow to be installed.",
    )
    parser.add_argument(
        "--daily-uniform-aggregation",
        choices=("mean", "first", "conservative"),
        default="mean",
        help=(
            "How day-based Uniform sheets are converted to weekly rows. "
            "'mean' averages each field within the week, 'first' takes the "
            "first day of the week, and 'conservative' uses max for MIN_* "
            "fields, min for MAX_* fields, and first-day values for levels."
        ),
    )
    parser.add_argument(
        "--keep-empty-rows",
        action="store_true",
        help="Keep rows where all exported value columns are empty.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        input_files = discover_input_files(input_dir, args.pattern)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    outputs = build_output_paths(output_dir, args.format)
    inflow_rows = collect_inflow_rows(
        input_files=input_files,
        keep_empty_rows=args.keep_empty_rows,
    )
    uniform_rows = collect_uniform_rows(
        input_files=input_files,
        daily_uniform_aggregation=args.daily_uniform_aggregation,
        keep_empty_rows=args.keep_empty_rows,
    )
    capacity_rows = collect_capacity_rows(input_files)

    if args.format == "csv":
        inflow_count = write_csv(outputs["inflow"], INFLOW_FIELDS, inflow_rows)
        uniform_count = write_csv(outputs["uniform"], UNIFORM_FIELDS, uniform_rows)
        capacity_count = write_csv(outputs["capacity"], CAPACITY_FIELDS, capacity_rows)
    else:
        try:
            inflow_count = write_parquet(outputs["inflow"], inflow_rows, "inflow")
            uniform_count = write_parquet(outputs["uniform"], uniform_rows, "uniform")
            capacity_count = write_parquet(outputs["capacity"], capacity_rows, "capacity")
        except (RuntimeError, ImportError) as exc:
            print(str(exc), file=sys.stderr)
            return 1

    print(f"Input files: {len(input_files)}")
    print(f"Inflow rows written: {inflow_count}")
    print(f"Uniform rows written: {uniform_count}")
    print(f"Capacity rows written: {capacity_count}")
    print(f"Inflow output: {outputs['inflow']}")
    print(f"Uniform output: {outputs['uniform']}")
    print(f"Capacity output: {outputs['capacity']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
