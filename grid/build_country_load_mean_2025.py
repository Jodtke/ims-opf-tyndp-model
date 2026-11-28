"""Build the historical 2025 national mean loads of the maintenance-grid node budgets.

The 2025 maintenance reductions weight countries by their observed 2025 mean
load: ENTSO-E Actual Total Load 6.1.A, all monthly exports of both formats
(``..._6.1.A.csv`` and ``..._6.1.A_r3.csv``, see
``grid_reduction.read_entsoe_load_rows``).

Since mid-2021 ENTSO-E reports only Northern Ireland under the UK map codes
(``GB``/``UK`` equal ``NIE``), so mainland GB is missing from every later year.
Mainland GB is therefore the mean over the hour-of-year means of complete
historical mainland years (default 2016-2020; ENTSO-E series
``DATA/raw/load/entsoe/GB_load.csv``). Northern Ireland keeps its 2025
observation (``NIE``) as a separate ``NI`` row.

The CSV lists source countries (``DE`` and ``LU`` separately); the reduction
adds cluster members (e.g. DE + LU -> A2) and adds NI to GB, see
``grid_reduction.read_historical_country_load_means``. The hour-of-year profile
of mainland GB is written beside it for hourly 2025 uses (e.g. the actual-2025
maintenance inputs), and a JSON audit records sources, coverage and method.

Example::

    python grid/build_country_load_mean_2025.py --output-csv <opf>/grid/country_load_mean_2025.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from grid.grid_reduction import (  # noqa: E402
    DEFAULT_ENTSOE_LOAD_DIR,
    ENTSOE_LOAD_EXCLUDED_MAP_CODES,
    read_entsoe_load_rows,
)
from tyndp_common.fileio import detect_delimiter  # noqa: E402
from tyndp_common.settings import PROJECT_ROOT, RAW_DATA_ROOT  # noqa: E402

DEFAULT_YEAR = 2025
DEFAULT_GB_HISTORY_CSV = RAW_DATA_ROOT / "load" / "entsoe" / "GB_load.csv"
DEFAULT_GB_YEARS = (2016, 2017, 2018, 2019, 2020)
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "grid" / "cache" / "country_weights" / "country_load_mean_2025.csv"
# ENTSO-E codes that hold only Northern Ireland after the end of the GB reporting.
UK_NI_ONLY_CODES = ("GB", "UK")
MIN_YEAR_COVERAGE = 0.99
MAX_INTERPOLATED_GAP_HOURS = 6


def gb_mainland_hour_of_year_profile(
    history_csv: Path, years: tuple[int, ...] | list[int]
) -> tuple[pd.DataFrame, dict[int, float]]:
    """Hour-of-year mean of mainland GB load (MW, UTC, 8760 hours without 29 February)."""
    frame = pd.read_csv(history_csv, sep=detect_delimiter(history_csv))
    time_column = next((c for c in frame.columns if c.lower() in {"timestamp", "utc_timestamp", "datetime"}), None)
    value_column = "GB" if "GB" in frame.columns else None
    if time_column is None or value_column is None:
        raise ValueError(f"{history_csv} needs a timestamp and a GB column")
    series = pd.Series(
        pd.to_numeric(frame[value_column], errors="coerce").to_numpy(float),
        index=pd.to_datetime(frame[time_column], utc=True),
    ).sort_index()
    # Half-hourly values on a 15-minute grid: average the reported values per hour.
    hourly = series.resample("1h").mean()
    columns: dict[int, np.ndarray] = {}
    annual_means: dict[int, float] = {}
    for year in years:
        index = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="1h", inclusive="left", tz="UTC")
        values = hourly.reindex(index)
        values = values[~((values.index.month == 2) & (values.index.day == 29))]
        coverage = float(values.notna().mean())
        if coverage < MIN_YEAR_COVERAGE:
            raise ValueError(f"{history_csv}: mainland GB {year} covers only {coverage:.1%} of the hours")
        values = values.interpolate(limit=MAX_INTERPOLATED_GAP_HOURS, limit_area="inside").ffill().bfill()
        if values.isna().any() or len(values) != 8760:
            raise ValueError(f"{history_csv}: mainland GB {year} is incomplete after filling short gaps")
        columns[year] = values.to_numpy(float)
        annual_means[year] = float(values.mean())
    template = pd.date_range("2001-01-01", periods=8760, freq="1h", tz="UTC")
    profile = pd.DataFrame(
        {
            "month": template.month,
            "day": template.day,
            "hour_utc": template.hour,
            "gb_mainland_load_mw": np.mean(np.vstack(list(columns.values())), axis=0),
        }
    )
    return profile, annual_means


def entsoe_country_means(load_dir: Path, year: int) -> pd.DataFrame:
    """Observed mean, hours and period per ENTSO-E map code for one year."""
    rows = read_entsoe_load_rows(load_dir, year=year, excluded_map_codes=ENTSOE_LOAD_EXCLUDED_MAP_CODES)
    if rows.empty:
        raise ValueError(f"No ENTSO-E load rows for {year} in {load_dir}")
    rows = rows.assign(weighted=rows["load_mw"] * rows["resolution_hours"])
    return rows.groupby("country_code").agg(
        weighted=("weighted", "sum"),
        hours=("resolution_hours", "sum"),
        first=("timestamp", "min"),
        last=("timestamp", "max"),
    ).assign(mean_mw=lambda frame: frame["weighted"] / frame["hours"])


def build_country_load_means(
    *,
    entsoe_load_dir: Path,
    gb_history_csv: Path,
    year: int = DEFAULT_YEAR,
    gb_years: tuple[int, ...] | list[int] = DEFAULT_GB_YEARS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    observed = entsoe_country_means(entsoe_load_dir, year)
    if "NIE" not in observed.index:
        raise ValueError(f"ENTSO-E {year} has no NIE (Northern Ireland) load")
    northern_ireland = float(observed.loc["NIE", "mean_mw"])
    for code in UK_NI_ONLY_CODES:
        # Guard the reason for the replacement: these codes must still be NI only.
        if code in observed.index and abs(float(observed.loc[code, "mean_mw"]) / northern_ireland - 1.0) > 0.05:
            raise ValueError(
                f"ENTSO-E {year} {code} mean {observed.loc[code, 'mean_mw']:.0f} MW differs from NIE "
                f"{northern_ireland:.0f} MW; it may contain mainland GB again, so check the GB proxy"
            )
    profile, annual_means = gb_mainland_hour_of_year_profile(gb_history_csv, gb_years)
    rows = []
    for code, row in observed.iterrows():
        if len(str(code)) != 2 or code in UK_NI_ONLY_CODES:
            continue
        rows.append((code, float(row["mean_mw"]), f"ENTSO-E {year} actual total load", float(row["hours"])))
    rows.append(
        ("NI", northern_ireland, f"ENTSO-E {year} actual total load (NIE)", float(observed.loc["NIE", "hours"]))
    )
    contiguous = sorted(gb_years) == list(range(min(gb_years), max(gb_years) + 1))
    years_label = f"{min(gb_years)}-{max(gb_years)}" if contiguous else ",".join(map(str, sorted(gb_years)))
    rows.append(
        (
            "GB",
            float(profile["gb_mainland_load_mw"].mean()),
            f"mainland GB hour-of-year mean of ENTSO-E {years_label} (not observed in {year})",
            float(8760 * len(gb_years)),
        )
    )
    means = pd.DataFrame(rows, columns=["country", "country_load_mean_mw", "source", "hours"]).sort_values("country")
    audit = {
        "year": year,
        "entsoe_load_dir": str(entsoe_load_dir),
        "entsoe_files": "all monthly ActualTotalLoad 6.1.A exports, both formats; r3 wins where both cover a timestamp",
        "excluded_map_codes": list(ENTSOE_LOAD_EXCLUDED_MAP_CODES),
        "coverage_hours": {str(code): float(row["hours"]) for code, row in observed.iterrows()},
        "period_utc": {str(code): [str(row["first"]), str(row["last"])] for code, row in observed.iterrows()},
        "gb_mainland": {
            "method": "mean over the hour-of-year means (8760 UTC hours, 29 February dropped) of complete years",
            "reason": f"ENTSO-E {year} reports only Northern Ireland under GB/UK (equal to NIE)",
            "history_csv": str(gb_history_csv),
            "history_csv_sha256": hashlib.sha256(Path(gb_history_csv).read_bytes()).hexdigest(),
            "years": list(gb_years),
            "annual_means_mw": annual_means,
            "max_interpolated_gap_hours": MAX_INTERPOLATED_GAP_HOURS,
        },
        "convention": "GB = mainland only, NI separate; the reduction adds NI to GB and cluster members (DE+LU->A2)",
    }
    return means, profile, audit


def _write_atomic(text: str, path: Path) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_outputs(
    means: pd.DataFrame, profile: pd.DataFrame, audit: dict[str, Any], output_csv: Path
) -> dict[str, Path]:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    years = audit["gb_mainland"]["years"]
    paths = {
        "means": output_csv,
        "profile": output_csv.with_name(f"gb_mainland_load_hour_of_year_mean_{min(years)}_{max(years)}.csv"),
        "audit": output_csv.with_suffix(".json"),
    }
    _write_atomic(means.to_csv(sep=";", index=False), paths["means"])
    _write_atomic(profile.to_csv(sep=";", index=False), paths["profile"])
    audit = {**audit, "outputs": {key: str(path) for key, path in paths.items()}}
    _write_atomic(json.dumps(audit, indent=2, default=str), paths["audit"])
    return paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entsoe-load-dir", type=Path, default=DEFAULT_ENTSOE_LOAD_DIR)
    parser.add_argument("--gb-history-csv", type=Path, default=DEFAULT_GB_HISTORY_CSV)
    parser.add_argument("--gb-years", nargs="+", type=int, default=list(DEFAULT_GB_YEARS))
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    means, profile, audit = build_country_load_means(
        entsoe_load_dir=args.entsoe_load_dir, gb_history_csv=args.gb_history_csv, year=args.year, gb_years=args.gb_years
    )
    paths = write_outputs(means, profile, audit, args.output_csv)
    print(means.to_string(index=False))
    print({key: str(path) for key, path in paths.items()})


if __name__ == "__main__":
    main()
