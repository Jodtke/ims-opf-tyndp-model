"""The compact format must preserve weather separation and all original values."""
import json
import shutil

import pandas as pd
import pytest

from timeseries.timeseries_store import compact_timeseries_store, hourly_partition_path, read_parquet_partition


def test_compact_weather_roundtrip_and_filtered_read(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"source": "fixture"}))
    originals = {}
    for year in (1982, 1983):
        path = hourly_partition_path(tmp_path, "load", target_year=2030, network_case="k128", weather_year=year)
        path.parent.mkdir(parents=True)
        frame = pd.DataFrame({"timestamp": pd.date_range(f"{year}-01-01", periods=3, freq="h", tz="UTC"),
                              "timestep": [1, 2, 3], "bus1": [float(year), None, 0.12345678901234]})
        frame.to_parquet(path, index=False)
        originals[path] = frame
    verified = compact_timeseries_store(tmp_path)
    assert len(verified) == 2
    assert len({v["to"] for v in verified}) == 1
    shutil.rmtree(tmp_path / "hourly")
    for path, frame in originals.items():
        pd.testing.assert_frame_equal(read_parquet_partition(path), frame, check_exact=True)
        pd.testing.assert_frame_equal(read_parquet_partition(path, columns=["bus1"], filters=[("timestep", "==", 1)]),
                                      frame[["bus1"]].iloc[:1], check_exact=True)
    assert compact_timeseries_store(tmp_path) == []
    missing = hourly_partition_path(tmp_path, "load", target_year=2030, network_case="k128", weather_year=1984)
    with pytest.raises(FileNotFoundError):
        read_parquet_partition(missing)


def test_compact_store_does_not_accept_escape(tmp_path):
    path = tmp_path / "hourly/load/data.parquet"
    (tmp_path / "manifest.json").write_text(json.dumps({"compact_partitions": {
        "hourly/load/data.parquet": {"file": "../outside.parquet"}}}))
    with pytest.raises(ValueError, match="escapes"):
        read_parquet_partition(path)


def test_partial_regeneration_preserves_other_weather_years_and_metadata(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from timeseries.timeseries_store import partition_metadata
    (tmp_path / "manifest.json").write_text("{}")
    paths = []
    for year in (1982, 1983):
        path = hourly_partition_path(tmp_path, "res", target_year=2030, technology="pv", weather_year=year)
        path.parent.mkdir(parents=True)
        table = pa.Table.from_pydict({"timestep": [1, 2], "bus": [float(year), 0.]})
        table = table.replace_schema_metadata({b"calendar": str(year).encode()})
        pq.write_table(table, path)
        paths.append(path)
    compact_timeseries_store(tmp_path, remove_sources=True)
    before = read_parquet_partition(paths[1])
    paths[0].parent.mkdir(parents=True)
    pd.DataFrame({"timestep": [1, 2], "bus": [42., 43.]}).to_parquet(paths[0], index=False)
    compact_timeseries_store(tmp_path)
    shutil.rmtree(tmp_path / "hourly")
    pd.testing.assert_frame_equal(read_parquet_partition(paths[1]), before, check_exact=True)
    assert partition_metadata(paths[1])[b"calendar"] == b"1983"
    assert read_parquet_partition(paths[0])["bus"].tolist() == [42., 43.]
