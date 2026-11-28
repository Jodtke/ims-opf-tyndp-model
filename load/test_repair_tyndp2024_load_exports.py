from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from load import repair_tyndp2024_load_exports as repair
from timeseries.export_tyndp2024_timeseries import HOURS_PER_YEAR, load_source_demand

DATES = pd.date_range("2001-01-01", periods=HOURS_PER_YEAR, freq="h")


def sheet(country: str, zone: str, value: float, years: tuple[int, ...] = (2001,)) -> pd.DataFrame:
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "country": country,
                    "zone": zone,
                    "scenario": "National Trends",
                    "target_year": 2030,
                    "Date": DATES.strftime("%d.%m."),
                    "Hour": DATES.hour,
                    "Year": year,
                    "Demand": value,
                }
            )
            for year in years
        ],
        ignore_index=True,
    )


EXPORT = repair.MislabelledExport(
    2030,
    "IE00",
    (
        repair.SheetBlock("IL00", "IL", HOURS_PER_YEAR, 8.0),
        repair.SheetBlock("IE00", "IE", HOURS_PER_YEAR, 5.0),
    ),
    "test",
)


def write_merged_export(root: Path) -> Path:
    """The extraction appended a foreign sheet labelled IE00 before the Irish one."""
    year_dir = root / "2030"
    year_dir.mkdir(parents=True)
    merged = pd.concat([sheet("IE", "IE00", 8.0), sheet("IE", "IE00", 5.0)], ignore_index=True)
    path = year_dir / "tyndp2024_load_IE00_2030.csv"
    merged.to_csv(path, sep=";", index=False)
    return path


def test_readers_reject_a_merged_export_instead_of_summing(tmp_path: Path) -> None:
    write_merged_export(tmp_path / "raw" / "load" / "tyndp2024")

    with pytest.raises(ValueError, match="repeats|sharing"):
        load_source_demand(tmp_path, 2030, [2001])


def test_dry_run_plans_the_split_without_writing(tmp_path: Path) -> None:
    source = write_merged_export(tmp_path)
    before = source.read_bytes()

    results = repair.run(tmp_path, apply=False, exports=(EXPORT,))

    assert results[0]["status"] == "needs_repair"
    assert [item["action"] for item in results[0]["files"]] == ["create", "replace_with_own_sheet"]
    assert source.read_bytes() == before
    assert not (tmp_path / "2030" / "tyndp2024_load_IL00_2030.csv").exists()
    assert not (tmp_path / repair.REPAIR_LOG_NAME).exists()


def test_apply_writes_one_file_per_sheet_and_keeps_a_backup(tmp_path: Path) -> None:
    source = write_merged_export(tmp_path)
    original = source.read_bytes()

    results = repair.run(tmp_path, apply=True, exports=(EXPORT,), stamp="test")

    irish = pd.read_csv(source, sep=";")
    israeli = pd.read_csv(tmp_path / "2030" / "tyndp2024_load_IL00_2030.csv", sep=";")
    assert len(irish) == len(israeli) == HOURS_PER_YEAR
    assert (irish["Demand"] == 5.0).all() and set(irish["zone"]) == {"IE00"} and set(irish["country"]) == {"IE"}
    assert (israeli["Demand"] == 8.0).all() and set(israeli["zone"]) == {"IL00"} and set(israeli["country"]) == {"IL"}
    backup = tmp_path / "_superseded" / "test" / "2030" / source.name
    assert backup.read_bytes() == original
    log = json.loads((tmp_path / repair.REPAIR_LOG_NAME).read_text(encoding="utf-8"))
    assert log[0]["status"] == "repaired" and log[0]["backup"] == str(backup)
    assert results[0]["status"] == "repaired"


def test_repaired_exports_are_read_without_the_foreign_series(tmp_path: Path) -> None:
    root = tmp_path / "raw" / "load" / "tyndp2024"
    write_merged_export(root)
    repair.run(root, apply=True, exports=(EXPORT,), stamp="test")

    national, _, _ = load_source_demand(tmp_path, 2030, [2001])

    assert np.all(national["IE"] == 5.0)
    assert np.all(national["IL"] == 8.0)


def test_second_apply_is_a_no_op(tmp_path: Path) -> None:
    write_merged_export(tmp_path)
    repair.run(tmp_path, apply=True, exports=(EXPORT,), stamp="first")
    snapshot = {path: path.read_bytes() for path in (tmp_path / "2030").iterdir()}

    results = repair.run(tmp_path, apply=True, exports=(EXPORT,), stamp="second")

    assert results[0]["status"] == "already_repaired"
    assert {path: path.read_bytes() for path in (tmp_path / "2030").iterdir()} == snapshot
    assert not (tmp_path / "_superseded" / "second").exists()


def test_unexpected_block_content_stops_before_any_write(tmp_path: Path) -> None:
    source = write_merged_export(tmp_path)
    before = source.read_bytes()
    wrong = repair.MislabelledExport(
        2030,
        "IE00",
        (repair.SheetBlock("IL00", "IL", HOURS_PER_YEAR, 9.0), repair.SheetBlock("IE00", "IE", HOURS_PER_YEAR, 5.0)),
        "test",
    )

    with pytest.raises(ValueError, match="documented"):
        repair.run(tmp_path, apply=True, exports=(wrong,))

    assert source.read_bytes() == before
    assert not (tmp_path / "_superseded").exists()


def test_existing_different_companion_file_is_not_overwritten(tmp_path: Path) -> None:
    write_merged_export(tmp_path)
    sheet("IL", "IL00", 1.0).to_csv(tmp_path / "2030" / "tyndp2024_load_IL00_2030.csv", sep=";", index=False)

    with pytest.raises(FileExistsError):
        repair.run(tmp_path, apply=True, exports=(EXPORT,))


def test_registry_blocks_name_their_own_export_once() -> None:
    for export in repair.MISLABELLED_EXPORTS:
        assert [block.market_node for block in export.blocks].count(export.label) == 1
        assert len({block.market_node for block in export.blocks}) == len(export.blocks)
