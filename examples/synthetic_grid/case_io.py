"""Read and write the editable pre-expansion case tables used by the example."""

import csv
import json


TABLES = {
    "buses": ("id", "area", "resource_zone", "region", "x", "y", "base_load_mw", "peak_shift_hours"),
    "lines": ("id", "bus0", "bus1", "mw", "max_mw", "circuits", "length_km", "v_kv", "r_ohm", "x_ohm"),
    "links": ("id", "bus0", "bus1", "mw", "max_mw", "length_km", "commission_year"),
    "thermal": ("id", "bus", "mw", "cost"),
    "renewables": ("id", "bus", "kind", "mw", "max_mw"),
}
_TEXT = {"id", "area", "resource_zone", "region", "bus", "bus0", "bus1", "kind"}
_INTEGER = {"circuits", "commission_year"}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_inputs(grid, directory):
    directory.mkdir()
    for table, columns in TABLES.items():
        with (directory / f"{table}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(grid[table])
    write_json(directory / "case.json", {key: value for key, value in grid.items() if key not in TABLES})


def read_inputs(directory):
    grid = json.loads((directory / "case.json").read_text(encoding="utf-8"))
    for name, columns in TABLES.items():
        path = directory / f"{name}.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if set(reader.fieldnames or ()) != set(columns):
                raise ValueError(f"Expected columns in {path.name}: {', '.join(columns)}")
            rows = []
            for row in reader:
                for column in columns:
                    if column not in _TEXT:
                        convert = int if column in _INTEGER else float
                        row[column] = convert(row[column])
                rows.append(row)
        grid[name] = rows
    return grid
