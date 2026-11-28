"""Split TYNDP 2024 load exports that hold several market-node series under one label.

``TYNDP2024_Reader/scripts/tyndp_load_extraction.py`` labels every sheet of the
ENTSO-E demand workbooks by its "Market Node" meta cell and writes one file per
label. In the National Trends workbooks four sheets carry the meta block of
another node, so their rows were appended to that node's export:

=====  ======  ==========================  ===============================================
Year   Export  Sheets in file order        Evidence
=====  ======  ==========================  ===============================================
2030   IE00    IL00 (Israel), IE00         sheet IL00 says "Ireland / IE00"; block 1 equals
                                           the Israel series (IL00 of the 2040 workbook,
                                           NT2030 meta): correlation 1.0000, same mean,
                                           summer peak 17.7 GW
2030   LUG1    LUB1, LUF1, LUG1            sheets LUB1/LUF1 say "LUG1"; blocks 1/2 correlate
                                           1.0000 with LUB1/LUF1 2040
2030   TR00    TN00 (Tunisia), TR00        sheet TN00 says "Turkey / TR00"; block 1
                                           correlates 1.0000 with TN00 2040
2040   PL00    PL00, PS00 (Palestine)      sheet PS00 says "Poland / PL00"; block 2 equals
                                           PS00 2030 (correlation 1.0000, same mean)
=====  ======  ==========================  ===============================================

Readers now reject repeated hourly keys instead of summing them
(``timeseries.export_tyndp2024_timeseries.frame_to_cube`` and
``planning.tyndp_profiles``). This script restores one file per market node:
the export keeps its own block, every other block gets its own
``tyndp2024_load_<node>_<year>.csv`` with corrected ``country``/``zone`` labels.
Luxembourg stays the sum of LUB1, LUF1 and LUG1 as in 2040. Each block is
checked against its documented row count and mean before anything is written.

The default is a dry run. ``--apply`` copies each original to
``<root>/_superseded/<stamp>/<year>/`` (outside the per-year globs of the
readers), writes the split files atomically and records the change in
``<root>/tyndp2024_load_export_repairs.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tyndp_common.settings import RAW_DATA_ROOT  # noqa: E402

LOG = logging.getLogger(__name__)

DEFAULT_ROOT = RAW_DATA_ROOT / "load" / "tyndp2024"
KEY_COLUMNS = ["Year", "Date", "Hour"]
REPAIR_LOG_NAME = "tyndp2024_load_export_repairs.json"
MEAN_RELATIVE_TOLERANCE = 1e-3


@dataclass(frozen=True)
class SheetBlock:
    """One source sheet inside a merged export, in file order."""

    market_node: str
    country: str
    rows: int
    mean_mw: float


@dataclass(frozen=True)
class MislabelledExport:
    target_year: int
    label: str
    blocks: tuple[SheetBlock, ...]
    evidence: str

    @property
    def file_name(self) -> str:
        return export_name(self.label, self.target_year)


# Rows and means were measured on the exports of 3 December 2025 (all weather
# years of each block); they identify the blocks before a file is split.
MISLABELLED_EXPORTS: tuple[MislabelledExport, ...] = (
    MislabelledExport(
        2030,
        "IE00",
        (SheetBlock("IL00", "IL", 332_880, 8282.06), SheetBlock("IE00", "IE", 332_880, 5147.14)),
        "2030_National Trends.xlsx: sheet IL00 (Israel) carries 'Country: Ireland, Market Node: IE00'. "
        "Block 1 correlates 1.0000 with IL00 of the 2040 workbook (meta NT2030) and peaks in summer.",
    ),
    MislabelledExport(
        2030,
        "LUG1",
        (
            SheetBlock("LUB1", "LU", 306_600, 60.35),
            SheetBlock("LUF1", "LU", 306_600, 101.37),
            SheetBlock("LUG1", "LU", 306_600, 1020.78),
        ),
        "2030_National Trends.xlsx: sheets LUB1 and LUF1 carry 'Market Node: LUG1'. "
        "Blocks 1 and 2 correlate 1.0000 with LUB1 and LUF1 of 2040.",
    ),
    MislabelledExport(
        2030,
        "TR00",
        (SheetBlock("TN00", "TN", 324_120, 2847.09), SheetBlock("TR00", "TR", 332_880, 48723.83)),
        "2030_National Trends.xlsx: sheet TN00 (Tunisia) carries 'Country: Turkey, Market Node: TR00'. "
        "Block 1 correlates 1.0000 with TN00 of 2040.",
    ),
    MislabelledExport(
        2040,
        "PL00",
        (SheetBlock("PL00", "PL", 332_880, 25560.44), SheetBlock("PS00", "PS", 324_120, 1183.95)),
        "2040_National Trends.xlsx: sheet PS00 (Palestine) carries 'Country: Poland, Market Node: PL00'. "
        "Block 2 equals PS00 of 2030 (correlation 1.0000, identical mean).",
    ),
)


@dataclass
class PlannedFile:
    path: Path
    market_node: str
    country: str
    rows: int
    mean_mw: float
    action: str


@dataclass
class RepairPlan:
    export: MislabelledExport
    source: Path
    status: str
    files: list[PlannedFile]

    def summary(self) -> dict[str, Any]:
        return {
            "target_year": self.export.target_year,
            "export": str(self.source),
            "status": self.status,
            "evidence": self.export.evidence,
            "files": [
                {
                    "path": str(item.path),
                    "market_node": item.market_node,
                    "country": item.country,
                    "rows": item.rows,
                    "mean_mw": item.mean_mw,
                    "action": item.action,
                }
                for item in self.files
            ],
        }


def export_name(market_node: str, target_year: int) -> str:
    return f"tyndp2024_load_{market_node}_{target_year}.csv"


def read_export(path: Path) -> pd.DataFrame:
    # Exact parsing, so the split files hold the very same doubles as the source text.
    return pd.read_csv(path, sep=";", low_memory=False, float_precision="round_trip")


def _matches_mean(value: float, expected: float) -> bool:
    return abs(value - expected) <= MEAN_RELATIVE_TOLERANCE * max(abs(expected), 1.0)


def split_blocks(frame: pd.DataFrame, export: MislabelledExport, source: Path) -> list[pd.DataFrame]:
    """Cut a merged export into its sheets and verify every block."""
    expected_rows = sum(block.rows for block in export.blocks)
    if len(frame) != expected_rows:
        raise ValueError(f"{source}: expected {expected_rows} rows for {len(export.blocks)} sheets, found {len(frame)}")
    labels = frame["zone"].astype(str).str.strip().str.upper().unique().tolist()
    if labels != [export.label]:
        raise ValueError(f"{source}: expected every row to carry zone {export.label}, found {labels}")
    parts: list[pd.DataFrame] = []
    start = 0
    for block in export.blocks:
        part = frame.iloc[start : start + block.rows].copy()
        start += block.rows
        if part.duplicated(KEY_COLUMNS).any():
            raise ValueError(f"{source}: block {block.market_node} repeats hourly keys; the file order changed")
        mean = float(pd.to_numeric(part["Demand"], errors="raise").mean())
        if not _matches_mean(mean, block.mean_mw):
            raise ValueError(
                f"{source}: block {block.market_node} has mean {mean:.2f} MW, documented {block.mean_mw:.2f} MW"
            )
        part["country"] = block.country
        part["zone"] = block.market_node
        parts.append(part)
    return parts


def _own_block(export: MislabelledExport) -> SheetBlock:
    own = [block for block in export.blocks if block.market_node == export.label]
    if len(own) != 1:
        raise ValueError(f"{export.file_name}: the export label must name exactly one of its sheets")
    return own[0]


def _is_repaired(frame: pd.DataFrame, export: MislabelledExport) -> bool:
    own = _own_block(export)
    if len(frame) != own.rows or frame.duplicated(KEY_COLUMNS).any():
        return False
    return _matches_mean(float(pd.to_numeric(frame["Demand"], errors="raise").mean()), own.mean_mw)


def plan_repair(root: Path, export: MislabelledExport) -> tuple[RepairPlan, list[pd.DataFrame] | None]:
    """Return what --apply would do for one export, without writing."""
    year_dir = root / str(export.target_year)
    source = year_dir / export.file_name
    if not source.is_file():
        raise FileNotFoundError(f"Missing TYNDP load export {source}")
    frame = read_export(source)
    if _is_repaired(frame, export):
        files = []
        for block in export.blocks:
            path = year_dir / export_name(block.market_node, export.target_year)
            files.append(PlannedFile(path, block.market_node, block.country, block.rows, block.mean_mw, "present"))
            if not path.is_file():
                raise FileNotFoundError(f"{source} is already split, but {path} is missing")
        return RepairPlan(export, source, "already_repaired", files), None

    parts = split_blocks(frame, export, source)
    files = []
    for block, part in zip(export.blocks, parts):
        path = year_dir / export_name(block.market_node, export.target_year)
        if path == source:
            action = "replace_with_own_sheet"
        elif not path.exists():
            action = "create"
        else:
            existing = read_export(path)
            same = len(existing) == len(part) and existing[KEY_COLUMNS + ["Demand"]].reset_index(drop=True).equals(
                part[KEY_COLUMNS + ["Demand"]].reset_index(drop=True)
            )
            if not same:
                raise FileExistsError(f"{path} exists with different content; refusing to overwrite it")
            action = "present"
        files.append(PlannedFile(path, block.market_node, block.country, len(part), float(part["Demand"].mean()), action))
    return RepairPlan(export, source, "needs_repair", files), parts


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_atomic(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
    frame.to_csv(temporary, sep=";", index=False)
    os.replace(temporary, path)


def apply_repair(root: Path, plan: RepairPlan, parts: list[pd.DataFrame], stamp: str) -> dict[str, Any]:
    """Back up the merged export, then write one file per sheet."""
    backup = root / "_superseded" / stamp / str(plan.export.target_year) / plan.source.name
    backup.parent.mkdir(parents=True, exist_ok=True)
    source_sha256 = _sha256(plan.source)
    shutil.copy2(plan.source, backup)
    if _sha256(backup) != source_sha256:
        raise OSError(f"Backup copy of {plan.source} differs from the original")
    written = []
    # The export itself is replaced last, so an interrupted run leaves it intact.
    order = sorted(zip(plan.files, parts), key=lambda item: item[0].path == plan.source)
    for planned, part in order:
        if planned.action == "present":
            continue
        _write_atomic(part, planned.path)
        written.append({**asdict(planned), "path": str(planned.path), "sha256": _sha256(planned.path)})
    return {
        **plan.summary(),
        "status": "repaired",
        "stamp": stamp,
        "backup": str(backup),
        "source_sha256": source_sha256,
        "written": written,
    }


def append_repair_log(root: Path, entries: list[dict[str, Any]]) -> Path:
    path = root / REPAIR_LOG_NAME
    previous = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(previous + entries, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, path)
    return path


def run(
    root: Path,
    *,
    target_years: list[int] | None = None,
    apply: bool = False,
    exports: tuple[MislabelledExport, ...] = MISLABELLED_EXPORTS,
    stamp: str | None = None,
) -> list[dict[str, Any]]:
    selected = [item for item in exports if target_years is None or item.target_year in target_years]
    stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    # Plan every export first, so one failing check stops the run before any write.
    plans = [plan_repair(root, export) for export in selected]
    results: list[dict[str, Any]] = []
    for plan, parts in plans:
        if parts is None or not apply:
            results.append(plan.summary())
            continue
        results.append(apply_repair(root, plan, parts, stamp))
    applied = [entry for entry in results if entry["status"] == "repaired"]
    if applied:
        append_repair_log(root, applied)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Directory holding the <year>/ export folders")
    parser.add_argument("--target-years", nargs="+", type=int, default=None)
    parser.add_argument("--apply", action="store_true", help="Write the split files (default: dry run)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    results = run(args.root, target_years=args.target_years, apply=args.apply)
    for entry in results:
        LOG.info("%s: %s", entry["export"], entry["status"])
        for item in entry["files"]:
            LOG.info(
                "  %-4s %-2s rows=%7d mean=%10.1f MW  %s  %s",
                item["market_node"],
                item["country"],
                item["rows"],
                item["mean_mw"],
                item["action"],
                item["path"],
            )
    if not args.apply and any(entry["status"] == "needs_repair" for entry in results):
        LOG.info("Dry run only; rerun with --apply to write the split files.")


if __name__ == "__main__":
    main()
