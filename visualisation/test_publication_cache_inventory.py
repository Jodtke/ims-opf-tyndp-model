from dataclasses import asdict

import pandas as pd
import pytest

from visualisation import build_modular_publication_figures as figures


def run_record(root, family="n128", method="mip"):
    name = (
        f"k{family[1:]}_mip_ens_gmstms_seqtms_fixedgms_eg_batch"
        if method == "mip" else f"k{family[1:]}_heur_sched_batch"
    )
    return figures.RunRecord(
        "actual2025", "w17_w16", 2025, family, method, "eg",
        figures.model_label(family, method), name, root / name, "linemaint",
    )


def inventory(records):
    return pd.DataFrame([
        {
            **asdict(record), "run_dir": str(record.run_dir),
            "table_schema_version": figures.TABLE_SCHEMA_VERSION,
            "mip_workflow": "heuristic" if record.method == "heur" else "gms-tms",
        }
        for record in records
    ])


def test_matching_cache_identity_ignores_row_order(tmp_path):
    current = inventory([run_record(tmp_path), run_record(tmp_path, method="heur")])
    path = tmp_path / "inventory.csv"
    current.iloc[::-1].to_csv(path, index=False)
    assert figures.cache_inventory_matches(path, current)


@pytest.mark.parametrize("column,value", [
    ("run_dir", "another_run"), ("family", "ed"), ("guard", "ng"),
    ("profile", "jan_dec"), ("target_year", 2040), ("method", "heur"),
    ("mip_workflow", "sequential"), ("run_name", "another_batch"),
    ("dataset", "tyndp2024"), ("output_suffix", ""),
    ("evaluation_available", False),
])
def test_changed_run_identity_rejects_cached_tables(tmp_path, column, value):
    current = inventory([run_record(tmp_path)])
    previous = current.copy()
    previous.loc[0, column] = value
    path = tmp_path / "inventory.csv"
    previous.to_csv(path, index=False)
    assert not figures.cache_inventory_matches(path, current)


@pytest.mark.parametrize("column", ["mip_workflow", "evaluation_available", "table_schema_version"])
def test_incomplete_old_inventory_requires_source_rebuild(tmp_path, column):
    current = inventory([run_record(tmp_path), run_record(tmp_path, method="heur")])
    path = tmp_path / "inventory.csv"
    current.drop(columns=column).to_csv(path, index=False)
    assert not figures.cache_inventory_matches(path, current)


def test_missing_or_invalid_inventory_rejects_cached_tables(tmp_path):
    current = inventory([run_record(tmp_path)])
    path = tmp_path / "inventory.csv"
    assert not figures.cache_inventory_matches(path, current)
    path.write_text("unrelated\nvalue\n", encoding="utf-8")
    assert not figures.cache_inventory_matches(path, current)


def test_failed_rebuild_keeps_old_inventory_and_does_not_reuse_stale_tables(tmp_path, monkeypatch):
    spec = figures.DatasetSpec(
        "actual2025", "Actual 2025", tmp_path, (2025,), "", tmp_path / "results",
        mip_workflow="gms-tms",
    )
    record = run_record(tmp_path)
    tables = tmp_path / "comparison/w17_w16/tables"
    tables.mkdir(parents=True)
    inventory_path = tables / "run_inventory.csv"
    inventory([run_record(tmp_path, family="n256")]).to_csv(inventory_path, index=False)
    old_inventory = inventory_path.read_bytes()
    for name in (
        "relative_available_capacity_weekly", "ens_weather_country_week",
        "ens_weekly_expected", "ens_country_week_expected",
        "ens_annual_by_weather_year", "ens_annual_best_expected_worst",
        "runtime_comparison_without_n1",
    ):
        (tables / f"{name}.csv").write_text("stale\n1\n", encoding="utf-8")
    monkeypatch.setattr(figures, "discover_runs", lambda *args, **kwargs: [record])
    messages = []
    monkeypatch.setattr(figures, "log", messages.append)

    def fail_loading_new_source(records):
        assert records == [record]
        assert inventory_path.read_bytes() == old_inventory
        raise RuntimeError("new source is unavailable")

    monkeypatch.setattr(figures, "load_capacity_data", fail_loading_new_source)
    with pytest.raises(RuntimeError, match="new source is unavailable"):
        figures.build_profile(
            spec, "w17_w16", output_name="comparison", formats=("svg",), dpi=72,
            guards=("eg",), families=("n128",), strict=True, reuse_tables=True,
            include_thermal_unit_maintenance=False, include_transmission_maintenance=False,
        )
    assert any("Rebuilding tables: cached run inventory" in message for message in messages)
    assert inventory_path.read_bytes() == old_inventory
    assert (tables / "relative_available_capacity_weekly.csv").read_text() == "stale\n1\n"
