from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from timeseries import export_tyndp2024_timeseries as exporter
from timeseries.timeseries_store import (
    MAX_TECHNOLOGY_PARTITION_LENGTH,
    hourly_partition_path,
    technology_partition,
)


def make_context(network_case: str) -> exporter.NetworkContext:
    return exporter.NetworkContext(
        target_year=2030,
        network_case=network_case,
        network_dir=Path(network_case),
        cluster_map=None,
        excluded_source_countries=set(),
        shares_by_country={},
        bus_ids=[],
    )


@pytest.mark.parametrize("year,start,end", [
    (1982, 0, 1752),
    (1984, 0, 1752),
    (1984, 1400, 1450),
    (1984, 1752, 3504),
    (1984, 8730, 8760),
])
def test_res_cf_chunk_preserves_nonleap_hours_without_backend_fancy_indexing(
    tmp_path, monkeypatch, year, start, end,
):
    import calendar

    import xarray as xr

    hours = 8784 if calendar.isleap(year) else 8760
    values = np.arange(2 * hours * 3, dtype=np.float32).reshape(2, hours, 3)
    values[0, ::19, 1] = np.nan
    path = tmp_path / "cf.nc"
    xr.Dataset({"cf": (("y", "time", "x"), values)}).to_netcdf(
        path, engine="netcdf4", encoding={"cf": {"chunksizes": (1, 1752, 2), "zlib": True}},
    )
    positions = exporter.time_positions_for_weather_year(year)[start:end]
    expected = values.transpose(1, 0, 2)[positions].astype(np.float64)
    original_isel = xr.DataArray.isel
    selections = []

    def slice_only(self, *args, **kwargs):
        if "time" in kwargs:
            assert isinstance(kwargs["time"], slice)
            selections.append(kwargs["time"])
        return original_isel(self, *args, **kwargs)

    monkeypatch.setattr(xr.DataArray, "isel", slice_only)
    with xr.open_dataset(path) as dataset:
        result = exporter.read_res_cf_chunk(dataset.cf.transpose("time", "y", "x"), positions)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.float64
    assert selections == [slice(int(positions[0]), int(positions[-1]) + 1)]


def test_res_raw_reader_normalizes_leap_year_once_including_shared_solar_fallbacks(tmp_path):
    dates = pd.date_range("2001-01-01", periods=8760, freq="h")
    raw = np.random.default_rng(2026).uniform(0, 1, len(dates))
    frame = pd.DataFrame({
        "country": "PL", "zone": "PL00", "Date": dates.strftime("%d.%m."),
        "Hour": dates.hour + 1, "solar": raw, "solar_rooftop": 0.0,
        "solar_utility": 0.0, "wind_onshore": raw, "wind_offshore": raw,
    })
    path = tmp_path / "tyndp2024_res_PL00_2030.csv"
    pd.concat([frame.assign(climate_year=year) for year in (1995, 1996)]).to_csv(path, sep=";", index=False)
    original = path.read_bytes()
    output = exporter.load_res_zone_cfs(path, [1995, 1996])
    for values in output.values():
        np.testing.assert_allclose(values[0], raw, rtol=0, atol=1e-15)
        assert values[1, 1415] == pytest.approx(raw[1415])
        assert values[1, 1416] == pytest.approx(raw[1440])
        assert values[1, 8735] == pytest.approx(raw[8759])
        np.testing.assert_array_equal(values[1, -24:], values[1, -48:-24])
        # Independent post-February weather sample: normalization recovers
        # same-hour agreement, while uncorrected Date labels are decorrelated.
        expected = raw[1440:1776]
        assert np.corrcoef(values[1, 1416:1752], expected)[0, 1] > 0.999999
        assert abs(np.corrcoef(raw[1416:1752], expected)[0, 1]) < 0.2
    assert path.read_bytes() == original


def test_res_partition_calendar_metadata_rejects_old_and_keeps_current_exports(tmp_path):
    path = tmp_path / "res.parquet"
    frame = pd.DataFrame({"value": [1.0, 2.0]})
    exporter.write_parquet_atomic(frame, path, compression="zstd", overwrite=False)
    assert exporter.partition_is_valid(path, 2)
    assert not exporter.partition_is_valid(path, 2, required_metadata=exporter.RES_CALENDAR_METADATA)
    metadata = {**exporter.RES_CALENDAR_METADATA, b"pecd_calendar_imputed_hours": b"24"}
    assert exporter.write_parquet_atomic(frame * 2, path, compression="zstd", overwrite=False, schema_metadata=metadata)
    assert exporter.partition_is_valid(path, 2, required_metadata=exporter.RES_CALENDAR_METADATA)
    assert exporter.pq.ParquetFile(path).schema_arrow.metadata[b"pecd_calendar_imputed_hours"] == b"24"
    assert not exporter.write_parquet_atomic(frame, path, compression="zstd", overwrite=False, schema_metadata=metadata)
    np.testing.assert_array_equal(pd.read_parquet(path)["value"], [2.0, 4.0])


def test_partition_write_recovers_from_transient_share_directory_error(tmp_path, monkeypatch):
    path = tmp_path / "availability" / "values.parquet"
    parent = exporter.windows_io_path(path).parent
    original_mkdir = type(parent).mkdir
    attempts = []
    pauses = []

    def transient_mkdir(self, *args, **kwargs):
        if self == parent:
            attempts.append(self)
            if len(attempts) == 1:
                raise FileExistsError("share metadata temporarily unavailable")
        return original_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(type(parent), "mkdir", transient_mkdir)
    monkeypatch.setattr(exporter.time, "sleep", pauses.append)
    frame = pd.DataFrame({"value": [0.0, 1.0]})
    assert exporter.write_parquet_atomic(frame, path, compression="zstd", overwrite=False)
    assert len(attempts) == 2
    assert pauses == [0.5]
    pd.testing.assert_frame_equal(pd.read_parquet(path), frame)


def test_partition_write_rejects_file_in_place_of_directory(tmp_path, monkeypatch):
    parent = tmp_path / "availability"
    parent.write_text("keep this file", encoding="utf-8")
    pauses = []
    monkeypatch.setattr(exporter.time, "sleep", pauses.append)
    with pytest.raises(OSError):
        exporter.write_parquet_atomic(pd.DataFrame({"value": [1.0]}), parent / "values.parquet",
                                      compression="zstd", overwrite=True)
    assert pauses == []
    assert parent.read_text(encoding="utf-8") == "keep this file"


def test_partition_write_directory_failure_is_bounded_and_preserves_previous_data(tmp_path, monkeypatch):
    path = tmp_path / "values.parquet"
    original = pd.DataFrame({"value": [1.0]})
    exporter.write_parquet_atomic(original, path, compression="zstd", overwrite=True)
    previous = path.read_bytes()
    pauses = []

    def unavailable(*args, **kwargs):
        raise OSError("share unavailable")

    monkeypatch.setattr(type(path), "mkdir", unavailable)
    monkeypatch.setattr(exporter.time, "sleep", pauses.append)
    with pytest.raises(OSError, match="share unavailable"):
        exporter.write_parquet_atomic(original * 2, path, compression="zstd", overwrite=True)
    assert len(pauses) == 9
    assert sum(pauses) == 22.5
    assert path.read_bytes() == previous


def test_res_export_shares_solar_weather_reads_and_resumes_individual_partitions(monkeypatch, tmp_path):
    import xarray as xr

    year, chunk_hours = 1984, 1752
    technologies = ["pv", "pv_rooftop", "csp"]
    hours = np.arange(8784)
    weather_values = np.column_stack([0.2 + (hours % 17) / 30, 0.1 + (hours % 23) / 30])
    weather_values[10:20] = 0.0
    weather_values[123, 0] = np.nan
    weather_values[124] = np.nan
    weather_path = tmp_path / "weather/pv/pv_cf_1984.nc"
    weather_path.parent.mkdir(parents=True)
    # PV files use y,time,x on disk; the exporter must still share the same
    # physical-hour selection across all three independent technology paths.
    xr.Dataset({"cf": (("y", "time", "x"), weather_values[None, :, :])}).to_netcdf(
        weather_path, encoding={"cf": {"zlib": True, "chunksizes": (1, 1752, 2)}},
    )
    contexts, national = [], {}
    for target_year, factor in [(2030, 1), (2040, 2)]:
        context = make_context("case")
        context.target_year = target_year
        context.res_bus_ids = ["ac1", "ac2"]
        context.res_country_indices = {"PL": np.array([0, 1])}
        for technology, matrix, capacity in [
            ("pv", [[10, 0], [0, 30]], [10, 30]),
            ("pv_rooftop", [[8, 2], [4, 6]], [15, 20]),
            ("csp", [[1, 3], [4, 5]], [7, 13]),
        ]:
            weights = exporter.sp.csr_matrix(np.asarray(matrix, dtype=float) * factor)
            context.res_weights[technology] = exporter.ResWeights(
                matrix=weights, bus_weight_sum=np.asarray(weights.sum(axis=0)).ravel(),
                scenario_capacity_mw=np.asarray(capacity, dtype=float) * factor,
            )
        contexts.append(context)
        national[target_year] = {
            tech: {"PL": np.full((1, 8760), target * factor)}
            for tech, target in [("pv", 18.0), ("pv_rooftop", 10.0), ("csp", 25.0)]
        }
    monkeypatch.setattr(exporter, "source_res_generation", lambda _root, target_year, _years: national[target_year])
    monkeypatch.setattr(exporter, "model_res_generation", lambda source, _context: source)
    monkeypatch.setattr(exporter, "prepare_res_context", lambda *args, **kwargs: None)
    opened, chunks, written = [], [], []
    open_dataset, read_chunk, write_partition = exporter.xr.open_dataset, exporter.read_res_cf_chunk, exporter.write_parquet_atomic

    def record_open(path, *args, **kwargs):
        opened.append(path)
        return open_dataset(path, *args, **kwargs)

    def record_chunk(cf, positions):
        chunks.append(len(positions))
        return read_chunk(cf, positions)

    def record_write(frame, path, **kwargs):
        written.append(path)
        return write_partition(frame, path, **kwargs)

    monkeypatch.setattr(exporter.xr, "open_dataset", record_open)
    monkeypatch.setattr(exporter, "read_res_cf_chunk", record_chunk)
    monkeypatch.setattr(exporter, "write_parquet_atomic", record_write)
    kwargs = dict(contexts=contexts, data_root=tmp_path, project_root=tmp_path, output_root=tmp_path / "output",
                  years=[year], technologies=technologies, weather_root=tmp_path / "weather",
                  compression="zstd", overwrite=False, chunk_hours=chunk_hours)
    exporter.export_res(**kwargs)
    assert opened == [weather_path] and chunks == [1752] * 5 and len(written) == 6

    # Reproduce the old separate full-year weighting/scaling independently of
    # the grouped exporter, including missing pixels, zeros and capacity caps.
    physical = weather_values[exporter.time_positions_for_weather_year(year)]
    finite = np.isfinite(physical)
    clean = np.where(finite, physical, 0.0)
    original_files = {}
    for context in contexts:
        for technology in technologies:
            weights = context.res_weights[technology]
            numerator = np.asarray(clean @ weights.matrix)
            valid = np.asarray(finite.astype(float) @ weights.matrix)
            raw = np.divide(numerator, valid, out=np.zeros_like(numerator), where=valid > 0) * weights.bus_weight_sum
            expected = exporter.scale_res_chunk(
                raw, context, technology, national[context.target_year][technology], 0, 0, 8760,
            )
            path = hourly_partition_path(kwargs["output_root"], "res", target_year=context.target_year,
                                         network_case=context.network_case, technology=technology, weather_year=year)
            np.testing.assert_array_equal(pd.read_parquet(path)[context.res_bus_ids].to_numpy(), expected)
            original_files[path] = path.read_bytes()
    opened.clear()
    chunks.clear()
    written.clear()
    exporter.export_res(**kwargs)
    assert not opened and not chunks and not written

    missing = hourly_partition_path(kwargs["output_root"], "res", target_year=2030,
                                    network_case="case", technology="csp", weather_year=year)
    missing.unlink()
    exporter.export_res(**kwargs)
    assert opened == [weather_path] and chunks == [1752] * 5 and written == [missing]
    assert all(path.read_bytes() == content for path, content in original_files.items())


def test_export_load_rounds_only_after_combining_countries(tmp_path, monkeypatch):
    from tyndp_common.country_clusters import empty_country_cluster_map

    context = make_context("network_case")
    context.cluster_map = empty_country_cluster_map()
    context.bus_ids = ["shared_bus", "other_bus"]
    context.shares_by_country = {
        country: [{"bus": "shared_bus", "load_share": 0.1049},
                  {"bus": "other_bus", "load_share": 0.8951}]
        for country in ("FI", "NO", "SE")
    }
    profiles = {country: np.full((1, exporter.HOURS_PER_YEAR), 100.)
                for country in context.shares_by_country}
    monkeypatch.setattr(exporter, "load_source_demand", lambda *args: (profiles, [], []))
    monkeypatch.setattr(exporter, "write_load_share_metadata", lambda *args, **kwargs: None)
    written = []
    monkeypatch.setattr(exporter, "write_parquet_atomic", lambda frame, *args, **kwargs: written.append(frame))
    exporter.export_load([context], tmp_path, tmp_path, [1982], compression="zstd", overwrite=True)
    result = written[0]
    # Independent expected allocation: three contributions of 10.49 MW.
    assert (result.shared_bus == 31).all()
    assert (result.other_bus == 269).all()
    assert (result.shared_bus + result.other_bus == 300).all()


def test_validate_load_peaks_accepts_sub_one_mw_rounding_difference(
    monkeypatch,
    tmp_path: Path,
) -> None:
    context = make_context("network_case")
    source_dir = tmp_path / "load" / "target_year_2030" / context.network_case
    source_dir.mkdir(parents=True)
    timestamp = pd.Timestamp("1982-01-01T00:00:00Z")
    pd.DataFrame(
        {
            "bus": ["bus"],
            "timestamp": [timestamp],
            "weather_year": [1982],
            "allocated_load_mw": [10.0],
        }
    ).to_csv(source_dir / "disaggregated_load_country_bus_load_test.csv", index=False)
    monkeypatch.setattr(
        pd,
        "read_parquet",
        lambda _path: pd.DataFrame({"timestamp": [timestamp], "timestep": [1], "bus": [10.75]}),
    )

    result = exporter.validate_load_peaks(
        tmp_path,
        tmp_path / "output",
        context,
        [1982],
        excluded_weather_years=set(),
    )

    assert result["passed"]
    assert result["max_abs_error_mw"] == 0.75
    assert result["tolerance_mw"] == 1.0


def test_dsr_band_availability_averages_climate_year_variants(tmp_path: Path) -> None:
    path = tmp_path / "raw" / "dsr" / "tyndp2024" / "dsr_available_capacity_2030_tyndp2024.csv"
    path.parent.mkdir(parents=True)
    factors = {("DE00", "pb014"): 0.2, ("DE00", "pb015"): 0.4, ("DE00", "pb016"): 0.9, ("FR00", "pb001"): 0.7}
    frames = [
        pd.DataFrame(
            {
                "year": 2030,
                "scenario": "NationalTrends",
                "market_node": node,
                "band_id": band,
                "timestep": np.arange(1, exporter.HOURS_PER_YEAR + 1),
                "availability_factor": factor,
            }
        )
        for (node, band), factor in factors.items()
    ]
    pd.concat(frames).to_csv(path, sep=";", index=False)

    matrix = exporter.build_dsr_band_availability(
        tmp_path,
        2030,
        ["DE00|pb014", "FR00|pb001"],
        members={"DE00|pb015": "DE00|pb014", "DE00|pb016": "DE00|pb014"},
    )

    assert matrix["DE00|pb014"].to_numpy() == pytest.approx(np.full(exporter.HOURS_PER_YEAR, 0.5))
    assert matrix["FR00|pb001"].to_numpy() == pytest.approx(np.full(exporter.HOURS_PER_YEAR, 0.7))


def test_export_dsr_writes_every_requested_network_case_once(
    monkeypatch,
    tmp_path: Path,
) -> None:
    contexts = [make_context("load_generation"), make_context("load_only")]
    writes: list[Path] = []
    availability_requests: list[tuple[int, list[str]]] = []

    def fake_units(_project_root: Path, context: exporter.NetworkContext) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "unit_id": [f"{context.network_case}_unit"],
                "bus_id": [f"{context.network_case}_bus"],
                "source_band_uid": ["DE00|pb001"],
                "installed_capacity_mw": [10.0],
            }
        )

    price_bands = pd.DataFrame(
        {
            "source_band_uid": ["DE00|pb001"],
            "country": ["DE"],
            "market_node": ["DE00"],
            "band_id": ["pb001"],
            "price_eur_mwh": [100.0],
        }
    )

    def fake_availability(
        _data_root: Path,
        target_year: int,
        source_bands: list[str],
        **_kwargs,
    ) -> pd.DataFrame:
        availability_requests.append((target_year, source_bands))
        return exporter.matrix_frame(
            target_year,
            source_bands,
            np.ones((exporter.HOURS_PER_YEAR, len(source_bands))),
        )

    def fake_write(frame: pd.DataFrame, path: Path, **_kwargs) -> bool:
        assert len(frame) > 0
        writes.append(path)
        return True

    monkeypatch.setattr(exporter, "load_dsr_units", fake_units)
    monkeypatch.setattr(exporter, "load_dsr_price_bands", lambda _project_root, _context: price_bands.copy())
    monkeypatch.setattr(exporter, "dsr_band_partition_is_valid", lambda *_args: False)
    monkeypatch.setattr(exporter, "build_dsr_band_availability", fake_availability)
    monkeypatch.setattr(exporter, "write_parquet_atomic", fake_write)

    summary = exporter.export_dsr(
        contexts,
        tmp_path / "data",
        tmp_path / "project",
        tmp_path / "output",
        compression="zstd",
        overwrite=False,
    )

    assert set(summary) == {"2030/load_generation", "2030/load_only"}
    unit_paths = [path for path in writes if "dsr_units" in path.parts]
    assert {path.parent.name for path in unit_paths} == {
        "network_case=load_generation",
        "network_case=load_only",
    }
    assert sum("dsr_price_bands" in path.parts for path in writes) == 1
    assert sum("dsr_band_availability" in path.parts for path in writes) == 1
    assert availability_requests == [(2030, ["DE00|pb001"])]


def test_load_source_demand_aggregates_market_nodes_to_country(tmp_path: Path) -> None:
    root = tmp_path / "raw" / "load" / "tyndp2024" / "2030"
    root.mkdir(parents=True)
    dates = pd.date_range("2001-01-01", periods=exporter.HOURS_PER_YEAR, freq="h")
    for zone, value in (("ITN1", 10.0), ("ITS1", 20.0)):
        frame = pd.DataFrame(
            {
                "country": "IT",
                "zone": zone,
                "scenario": "National Trends",
                "target_year": 2030,
                "Date": dates.strftime("%d.%m."),
                "Hour": dates.hour,
                "Year": 2001,
                "Demand": value,
            }
        )
        frame.to_csv(root / f"tyndp2024_load_{zone}_2030.csv", sep=";", index=False)

    national, imputations, corrections = exporter.load_source_demand(tmp_path, 2030, [2001])

    assert set(national) == {"IT"}
    assert np.all(national["IT"] == 30.0)
    assert imputations == []
    assert corrections == []


def test_frame_to_cube_rejects_repeated_hourly_keys() -> None:
    dates = pd.date_range("2001-01-01", periods=exporter.HOURS_PER_YEAR, freq="h")
    frame = pd.DataFrame({"Year": 2001, "Date": dates.strftime("%d.%m."), "Hour": dates.hour, "Demand": 1.0})
    arguments = dict(
        years=[2001], year_column="Year", date_column="Date", hour_column="Hour", value_column="Demand", hour_base=0
    )

    assert np.all(exporter.frame_to_cube(frame, **arguments) == 1.0)
    with pytest.raises(ValueError, match="4 rows sharing 2 hourly keys"):
        exporter.frame_to_cube(pd.concat([frame, frame.iloc[:2]], ignore_index=True), **arguments)


def test_source_country_falls_back_to_market_node_prefix() -> None:
    assert exporter.normalize_source_country("", "EEOF") == "EE"
    assert exporter.normalize_source_country("", "NL6H") == "NL"
    assert exporter.normalize_source_country("", "None") == ""


def test_resolve_res_cf_path_uses_nonempty_repaired_file(tmp_path: Path) -> None:
    config = {"weather_subdir": "onwind", "weather_prefix": "profile_"}
    primary = tmp_path / "onwind" / "profile_1982.nc"
    repaired = tmp_path / "onwind" / "profile_1982_repaired.nc"
    primary.parent.mkdir()
    primary.touch()
    repaired.write_bytes(b"repaired")

    assert exporter.resolve_res_cf_path(tmp_path, config, 1982) == repaired


def test_technology_partition_keeps_technology_labels_readable() -> None:
    assert {technology: technology_partition(technology) for technology in exporter.RES_BUS_CONFIG} == {
        technology: technology for technology in exporter.RES_BUS_CONFIG
    }
    assert technology_partition("other_nonres") == "other_nonres"
    assert technology_partition("Small Biomass") == "small_biomass"
    assert technology_partition("not_defined_/_splitting_not_known") == "not_defined_splitting_not_known"
    path = hourly_partition_path("root", "res", target_year=2030, network_case="case", technology="pv_rooftop")
    assert path.parent.name == "technology=pv_rooftop"


def test_technology_partition_hashes_only_overlong_labels() -> None:
    first = technology_partition("A very long technology name with punctuation!")
    second = technology_partition("A very long technology name with punctuation!")
    different = technology_partition("A very long technology name with another suffix")

    assert first == second
    assert len(first) <= MAX_TECHNOLOGY_PARTITION_LENGTH
    assert first.startswith("a_very_long_technology_")
    assert first != different


@pytest.mark.parametrize("res_case_name", [exporter.RES_CASE_NAME, "res_wdpa"])
def test_write_manifest_records_res_technology_partitions(tmp_path: Path, res_case_name: str) -> None:
    case_key = "2030/network_case"
    res_partitions = {case_key: {"pv_rooftop": "pv_rooftop"}}
    other_partitions = {"other_nonres": {case_key: {"other_nonres": "other_nonres"}}}

    exporter.write_manifest(
        tmp_path,
        tmp_path / "project",
        tmp_path / "data",
        [2030],
        [1982],
        [make_context("network_case")],
        res_partitions,
        other_partitions,
        [],
        [],
        [],
        {},
        {},
        {"status": "not_run"},
        res_case_name=res_case_name,
    )

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["res_technology_partitions"] == res_partitions
    assert manifest["other_technology_partitions"] == other_partitions
    assert manifest["network_cases"] == ["network_case"]
    assert manifest["input_domains"]["res"].endswith("/" + res_case_name)


def test_repair_negative_h2_values_mirrors_plausible_values_and_zeros_outliers() -> None:
    values = np.zeros((1, exporter.HOURS_PER_YEAR), dtype=float)
    values[0, :100] = 10.0
    values[0, 100] = -15.0
    values[0, 101] = -25.0

    corrected, diagnostics = exporter.repair_negative_h2_values(values, [1982])

    assert corrected[0, 100] == 15.0
    assert corrected[0, 101] == 0.0
    assert diagnostics == [
        {
            "weather_year": 1982,
            "negative_values": 2,
            "mirrored_to_positive": 1,
            "replaced_with_zero": 1,
            "positive_p99_mw": 10.0,
            "outlier_threshold_mw": 20.0,
            "largest_negative_magnitude_mw": 25.0,
        }
    ]


def test_repair_negative_h2_values_zeros_negatives_without_positive_reference() -> None:
    values = np.zeros((1, exporter.HOURS_PER_YEAR), dtype=float)
    values[0, 5] = -1.0

    corrected, diagnostics = exporter.repair_negative_h2_values(values, [1982])

    assert corrected[0, 5] == 0.0
    assert diagnostics[0]["mirrored_to_positive"] == 0
    assert diagnostics[0]["replaced_with_zero"] == 1


def test_allocate_capped_profile_matrix_uses_capacity_fallback_and_reports_shortfall() -> None:
    target = np.array([100.0, 100.0, 150.0])
    scores = np.array(
        [
            [9.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ]
    )

    allocated, unallocated, fallback, limited = exporter.allocate_capped_profile_matrix(
        target,
        scores,
        np.array([50.0, 70.0]),
    )

    assert np.allclose(allocated[0], [50.0, 50.0])
    assert np.allclose(allocated[1].sum(), 100.0)
    assert np.all(allocated <= np.array([50.0, 70.0]) + 1e-6)
    assert np.allclose(unallocated, [0.0, 0.0, 30.0])
    assert fallback.tolist() == [False, True, True]
    assert limited.tolist() == [True, False, True]


def test_allocate_capped_profile_matrix_accepts_hourly_remaining_capacity() -> None:
    target = np.array([50.0, 50.0])
    scores = np.array([[1.0, 1.0], [1.0, 1.0]])
    remaining_capacity = np.array([[10.0, 50.0], [40.0, 10.0]])

    allocated, unallocated, fallback, limited = exporter.allocate_capped_profile_matrix(
        target,
        scores,
        remaining_capacity,
    )

    assert np.allclose(allocated, [[10.0, 40.0], [40.0, 10.0]])
    assert np.allclose(unallocated, 0.0)
    assert fallback.tolist() == [False, False]
    assert limited.tolist() == [True, True]


def test_scale_res_chunk_respects_bus_capacity() -> None:
    context = make_context("network_case")
    context.res_country_indices = {"DE": np.array([0, 1], dtype=int)}
    context.res_weights["onwind"] = exporter.ResWeights(
        matrix=exporter.sp.csr_matrix((1, 2), dtype=float),
        bus_weight_sum=np.array([1.0, 1.0]),
        scenario_capacity_mw=np.array([50.0, 70.0]),
    )
    national = np.zeros((1, exporter.HOURS_PER_YEAR), dtype=float)
    national[0, 0] = 100.0

    allocated = exporter.scale_res_chunk(
        np.array([[9.0, 1.0]]),
        context,
        "onwind",
        {"DE": national},
        year_index=0,
        start=0,
        end=1,
    )

    np.testing.assert_allclose(allocated, [[50.0, 50.0]])
    assert np.all(allocated <= np.array([50.0, 70.0]))


def test_res_capacity_rows_select_target_year_and_national_trends(tmp_path: Path) -> None:
    root = tmp_path / "raw" / "res" / "tyndp2024"
    root.mkdir(parents=True)
    pd.DataFrame(
        {
            "solar_type": ["solar_pv", "solar_pv", "solar_pv"],
            "capacity": [2.0, 99.0, 88.0],
            "unit": ["GW", "GW", "GW"],
            "country": ["DE", "DE", "DE"],
            "market_node": ["DE00", "DE00", "DE00"],
            "year": [2040, 2030, 2040],
            "scenario": [exporter.SCENARIO, exporter.SCENARIO, "DistributedEnergy"],
        }
    ).to_csv(root / "solar_power_2040_tyndp2024.csv", sep=";", index=False)
    pd.DataFrame(
        {
            "country": ["DE", "DE"],
            "market_node": ["DE00", "DE00"],
            "year": [2040, 2030],
            "scenario": [exporter.SCENARIO, exporter.SCENARIO],
            "wind_type": ["offshore", "offshore"],
            "installed_capacity_GW": [3.0, 77.0],
        }
    ).to_csv(root / "wind_power_2040_tyndp2024.csv", sep=";", index=False)

    rows = exporter.load_res_capacity_rows(tmp_path, 2040)

    capacity = rows.set_index("technology")["capacity_mw"].to_dict()
    assert capacity == {"solar_pv": 2000.0, "wind_offshore": 3000.0}


def test_res_capacity_rows_keep_scenario_independent_corsica_rows(tmp_path: Path) -> None:
    root = tmp_path / "raw" / "res" / "tyndp2024"
    root.mkdir(parents=True)
    # The TYNDP export reports Corsica (FR15) without scenario and only for 2030.
    pd.DataFrame(
        {
            "solar_type": ["solar_pv", "solar_pv", "storage_solar_thermal"],
            "capacity": [2.0, 0.5, 1.0],
            "unit": ["GW", "GW", "GWh"],
            "country": ["FR", "FR", "FR"],
            "market_node": ["FR00", "FR15", "FR15"],
            "year": [2040, 2030, 2030],
            "scenario": [exporter.SCENARIO, None, None],
        }
    ).to_csv(root / "solar_power_2040_tyndp2024.csv", sep=";", index=False)
    pd.DataFrame(
        {
            "country": ["FR", "FR"],
            "market_node": ["FR00", "FR15"],
            "year": [2040, 2030],
            "scenario": [exporter.SCENARIO, None],
            "wind_type": ["onshore", "onshore"],
            "installed_capacity_GW": [3.0, 0.25],
        }
    ).to_csv(root / "wind_power_2040_tyndp2024.csv", sep=";", index=False)

    rows = exporter.load_res_capacity_rows(tmp_path, 2040)

    capacity = rows.set_index(["zone", "technology"])["capacity_mw"].to_dict()
    assert set(rows["country"]) == {"FR"}
    assert capacity == {
        ("FR00", "solar_pv"): 2000.0,
        ("FR00", "wind_onshore"): 3000.0,
        ("FR15", "solar_pv"): 500.0,
        ("FR15", "wind_onshore"): 250.0,
    }


def test_source_res_generation_scales_zone_profiles_to_country_generation(
    monkeypatch,
    tmp_path: Path,
) -> None:
    profile_root = tmp_path / "raw" / "res" / "tyndp2024" / "2040"
    profile_root.mkdir(parents=True)
    for zone in ("ITN1", "ITS1"):
        (profile_root / f"tyndp2024_res_{zone}_2040.csv").touch()
    monkeypatch.setattr(
        exporter,
        "load_res_capacity_rows",
        lambda _root, _year: pd.DataFrame(
            {
                "country": ["IT", "IT", "IT", "IT"],
                "zone": ["ITN1", "ITCA", "ITS1", "ITS1"],
                "technology": ["solar_pv", "solar_pv", "solar_thermal", "solar_thermal_with_storage"],
                "capacity_mw": [100.0, 50.0, 10.0, 20.0],
            }
        ),
    )
    capacity_factors = {"ITN1": 0.2, "ITS1": 0.4}

    def fake_profiles(path: Path, _years: list[int]) -> dict[str, np.ndarray]:
        profile = np.full((1, exporter.HOURS_PER_YEAR), capacity_factors[exporter.res_zone_from_filename(path, 2040)])
        return {technology: profile for technology in exporter.SOURCE_RES_TECHS}

    monkeypatch.setattr(exporter, "load_res_zone_cfs", fake_profiles)

    generation = exporter.source_res_generation(tmp_path, 2040, [1982], apply_italian_pv=False)

    assert set(generation) == {"IT"}
    assert set(generation["IT"]) == set(exporter.RES_SOURCE_GROUPS)
    # ITCA has no profile; its capacity uses the CF of ITS1, which reports a PV profile but no PV capacity.
    assert np.all(generation["IT"]["pv"] == 100.0 * 0.2 + 50.0 * 0.4)
    assert np.all(generation["IT"]["csp"] == (10.0 + 20.0) * 0.4)
    assert np.all(generation["IT"]["pv_rooftop"] == 0.0)
    assert np.all(generation["IT"]["onwind"] == 0.0)
    with pytest.raises(ValueError, match="Prepare Italian PV chronology"):
        exporter.source_res_generation(tmp_path, 2040, [1982])


def test_italian_pv_refresh_keeps_other_bus_columns_and_rejects_old_identity(tmp_path, monkeypatch):
    import hashlib

    from tyndp_common.sources import ITALIAN_PV_POLICY, italian_pv_path
    context = make_context("reference")
    context.res_bus_ids = ["italy", "germany"]
    context.res_country_indices = {"IT": np.array([0]), "DE": np.array([1])}
    context.res_weights["pv"] = exporter.ResWeights(None, np.array([10., 20.]), np.array([10., 20.]))
    raw_dir = tmp_path / "raw/res/tyndp2024/2030"
    raw_dir.mkdir(parents=True)
    (raw_dir / "tyndp2024_res_ITN1_2030.csv").touch()
    archive = italian_pv_path(tmp_path, 2030)
    archive.parent.mkdir(parents=True)
    corrected = np.tile(np.array([0., 1., 2., 0.], dtype=np.float32), 2190)
    np.savez_compressed(archive, weather_years=np.array([1982]), bus_ids=np.array(["italy"]),
                        pv=corrected[None], pv_bus=corrected[None, :, None])
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".json").write_text(json.dumps(dict(policy=ITALIAN_PV_POLICY, status="complete",
        target_year=2030, weather_years=[1982], sha256=digest, sources=[], reference_network_case="reference")))
    path = hourly_partition_path(tmp_path / "output", "res", target_year=2030,
                                 network_case="reference", technology="pv", weather_year=1982)
    original = exporter.matrix_frame(1982, ["italy", "germany"],
                                    np.column_stack([np.ones(8760), np.arange(8760, dtype=np.float32)]))
    exporter.write_parquet_atomic(original, path, compression="zstd", overwrite=True,
                                   schema_metadata=exporter.RES_CALENDAR_METADATA)
    monkeypatch.setattr(exporter, "prepare_res_context", lambda *args, **kwargs: None)
    # A refresh of the frozen reference must not read Europe-wide weather again.
    monkeypatch.setattr(exporter, "source_res_generation", lambda *args, **kwargs: pytest.fail("Unexpected raw-source regeneration"))
    result = exporter.export_res([context], tmp_path, tmp_path, tmp_path / "output", [1982], ["pv"],
                                 weather_root=None, compression="zstd", overwrite=False, chunk_hours=168)
    refreshed = exporter.pq.ParquetFile(path).read().to_pandas()
    np.testing.assert_array_equal(refreshed.italy, corrected)
    pd.testing.assert_frame_equal(refreshed.drop(columns="italy"), original.drop(columns="italy"))
    assert result["italian_pv_chronology"][2030]["sha256"] == digest
    assert exporter.partition_is_valid(path, 8760, required_metadata={b"italian_pv_sha256": digest.encode()})
    assert not exporter.partition_is_valid(path, 8760, required_metadata={b"italian_pv_sha256": b"old"})


@pytest.mark.parametrize("res_case_name", [exporter.RES_CASE_NAME, "res_wdpa"])
def test_validate_res_peaks_reads_country_res_case(monkeypatch, tmp_path: Path, res_case_name: str) -> None:
    context = make_context("network_case")
    requested_csvs: list[Path] = []

    def fake_read_csv(path: Path, **_kwargs) -> pd.DataFrame:
        requested_csvs.append(path)
        return pd.DataFrame(
            {
                "technology": ["pv"],
                "bus": ["bus"],
                "timestamp": ["1982-01-01T00:00:00Z"],
                "weather_year": [1982],
                "scaled_bus_generation_mw": [5.0],
            }
        )

    monkeypatch.setattr(pd, "read_csv", fake_read_csv)
    monkeypatch.setattr(
        pd,
        "read_parquet",
        lambda _path: pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["1982-01-01T00:00:00Z"]),
                "timestep": [1],
                "bus": [5.0],
            }
        ),
    )

    result = exporter.validate_res_peaks(
        tmp_path, tmp_path / "output", context, [1982], res_case_name=res_case_name)

    assert result["passed"]
    assert res_case_name in requested_csvs[0].parts


@pytest.mark.parametrize("res_case_name", [exporter.RES_CASE_NAME, "res_wdpa"])
def test_prepare_res_context_uses_selected_producer_directory(tmp_path: Path, res_case_name: str) -> None:
    import xarray as xr

    context = make_context("paper_case")
    source = tmp_path / "renewables" / "target_year_2030" / context.network_case / res_case_name / "res_bus_cap_preprocessed"
    source.mkdir(parents=True)
    pd.DataFrame({"bus_index": [0], "bus_id": ["bus"], "country": ["DE"]}).to_csv(
        source / "res_bus_lookup.csv", index=False)
    pd.DataFrame([
        {"bus_id": "bus", "technology": technology, "scenario_capacity_mw": 5.0}
        for technology in exporter.RES_BUS_CONFIG
    ]).to_csv(source / "res_capacity_bus.csv", index=False)
    variables = {}
    for config in exporter.RES_BUS_CONFIG.values():
        variables[config["bus_index_var"]] = (("y", "x"), np.array([[0]]))
        variables[config["weight_var"]] = (("y", "x"), np.array([[1.0]]))
    xr.Dataset(variables, coords={"x": [0], "y": [0]}).to_netcdf(source / "res_capacity_cells.nc")

    exporter.prepare_res_context(
        context, tmp_path, tmp_path / "output", compression="zstd", overwrite=False,
        res_case_name=res_case_name)

    assert context.res_bus_ids == ["bus"]
    assert set(context.res_weights) == set(exporter.RES_BUS_CONFIG)
    for weights in context.res_weights.values():
        assert weights.scenario_capacity_mw.tolist() == [5.0]
    import os
    capacity_path = source / "res_capacity_bus.csv"
    changed = capacity_path.stat().st_mtime_ns + 10_000_000_000
    os.utime(capacity_path, ns=(changed, changed))
    with pytest.raises(ValueError, match="inputs changed.*--overwrite"):
        exporter.prepare_res_context(context, tmp_path, tmp_path / "output", compression="zstd", overwrite=False,
                                     res_case_name=res_case_name)


def test_hourly_and_weekly_weights_preserve_weather_only_brownfield_proxy(tmp_path):
    import xarray as xr

    from renewables.res_generation_disaggregation import compute_bus_cf, precompute_cell_weights

    context = make_context("paper_case")
    source = tmp_path / "renewables/target_year_2030" / context.network_case / exporter.RES_CASE_NAME / "res_bus_cap_preprocessed"
    source.mkdir(parents=True)
    lookup = pd.DataFrame({"bus_index": [0, 1], "bus_id": ["land", "coast"], "country": ["FR", "FR"]})
    lookup.to_csv(source / "res_bus_lookup.csv", index=False)
    pd.DataFrame([{"bus_id": bus, "technology": tech, "scenario_capacity_mw": capacity}
                  for tech in exporter.RES_BUS_CONFIG for bus, capacity in [("land", 20.), ("coast", 7.)]]).to_csv(
        source / "res_capacity_bus.csv", index=False)
    variables = {}
    for tech, config in exporter.RES_BUS_CONFIG.items():
        variables[config["bus_index_var"]] = (("y", "x"), [[0]])
        variables[config["weight_var"]] = (("y", "x"), [[20.]])
        prefix = f"{tech}_brownfield_proxy_"
        dimension = f"{tech}_brownfield_proxy"
        for field, values in {"row_ix": [0], "col_ix": [0], "bus_index": [1], "scenario_capacity_mw": [7.]}.items():
            variables[prefix + field] = ((dimension,), values)
    dataset = xr.Dataset(variables, coords={"x": [0], "y": [0]})
    dataset.to_netcdf(source / "res_capacity_cells.nc")
    weekly = precompute_cell_weights(dataset, lookup)
    exporter.prepare_res_context(context, tmp_path, tmp_path / "output", compression="zstd", overwrite=False)
    for tech in exporter.RES_BUS_CONFIG:
        cf, capacity = compute_bus_cf(np.array([[0.5]]), weekly[tech], 2)
        hourly = np.asarray(np.array([[0.5]]) @ context.res_weights[tech].matrix).ravel()
        np.testing.assert_allclose(hourly, cf * capacity)
        np.testing.assert_allclose(hourly, [10., 3.5])
        np.testing.assert_allclose(context.res_weights[tech].scenario_capacity_mw, [20., 7.])


def test_export_refuses_to_reuse_partitions_from_a_different_res_source(monkeypatch, tmp_path: Path) -> None:
    import sys

    (tmp_path / "manifest.json").write_text(json.dumps({
        "input_domains": {"res": f"renewables/target_year_<year>/<network>/{exporter.RES_CASE_NAME}"}
    }), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "export", "--output-root", str(tmp_path), "--network-cases", "res_ward_without_A3_128k",
        "--res-case-name", "res_wdpa", "--datasets", "res",
    ])
    with pytest.raises(ValueError, match="producer subdirectory changed"):
        exporter.main()


@pytest.mark.parametrize("passed", [True, False])
def test_export_validation_controls_success_after_manifest_is_written(monkeypatch, tmp_path, passed):
    """A rejected export keeps its diagnostics and stops the calling pipeline."""
    import sys

    context = make_context("case")
    monkeypatch.setattr(sys, "argv", [
        "export", "--project-root", str(tmp_path), "--data-root", str(tmp_path),
        "--output-root", str(tmp_path / "output"), "--network-cases", "case",
        "--target-years", "2030", "--weather-years", "1982", "--datasets", "dsr",
    ])
    monkeypatch.setattr(exporter, "build_context", lambda *args, **kwargs: context)
    monkeypatch.setattr(exporter, "export_dsr", lambda *args, **kwargs: {})
    monkeypatch.setattr(exporter, "validate_outputs", lambda *args, **kwargs: {
        "checks": {"dsr/2030": {"passed": passed}},
    })
    saved = []
    monkeypatch.setattr(exporter, "write_manifest", lambda *args, **kwargs: saved.append(args[-1]))
    if passed:
        exporter.main()
    else:
        with pytest.raises(RuntimeError, match="Time-series validation failed.*dsr/2030"):
            exporter.main()
    assert saved[0]["status"] == ("passed" if passed else "failed")


def test_successful_res_export_clears_old_calendar_failure_and_retains_other_checks(monkeypatch, tmp_path):
    import sys

    context = make_context("case")
    (tmp_path / "manifest.json").write_text(json.dumps({"validation": {
        "status": "failed", "failed_checks": ["res/source_calendar", "res/2030"],
        "checks": {"res/source_calendar": {"passed": False}, "res/2030": {"passed": False},
                   "load/2030": {"passed": True}},
    }}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "export", "--project-root", str(tmp_path), "--data-root", str(tmp_path),
        "--output-root", str(tmp_path), "--network-cases", "case",
        "--target-years", "2030", "--weather-years", "1996", "--datasets", "res",
    ])
    monkeypatch.setattr(exporter, "build_context", lambda *args, **kwargs: context)
    monkeypatch.setattr(exporter, "export_res", lambda *args, **kwargs: {
        "source_calendar": exporter.pecd_calendar_provenance([1996]),
    })
    monkeypatch.setattr(exporter, "validate_outputs", lambda *args, **kwargs: {
        "checks": {"res/2030": {"passed": True}},
    })
    saved = []
    monkeypatch.setattr(exporter, "write_manifest", lambda *args, **kwargs: saved.append(args[-1]))
    exporter.main()
    assert saved == [{"status": "passed", "failed_checks": [], "checks": {
        "load/2030": {"passed": True}, "res/2030": {"passed": True},
    }}]


def test_validate_other_peaks_reads_powerplant_output(
    monkeypatch,
    tmp_path: Path,
) -> None:
    context = make_context("network_case")
    requested_csvs: list[Path] = []

    def fake_read_csv(path: Path, **_kwargs) -> pd.DataFrame:
        requested_csvs.append(path)
        return pd.DataFrame(
            {
                "bus_id": ["bus"],
                "technology": ["bio"],
                "weather_year": [1982],
                "peak_timestep": [1],
                "available_capacity_mw": [5.0],
                "bus_capacity_mw": [10.0],
            }
        )

    monkeypatch.setattr(pd, "read_csv", fake_read_csv)
    monkeypatch.setattr(
        pd,
        "read_parquet",
        lambda _path: pd.DataFrame({"timestep": [1], "bus": [0.5]}),
    )

    result = exporter.validate_other_peaks(tmp_path, tmp_path / "output", context, "other_res", [1982])

    assert result["passed"]
    assert requested_csvs == [
        tmp_path
        / "powerplants"
        / "target_year_2030"
        / "network_case"
        / "other_res"
        / "other_res_availability_country_bus_weekly.csv"
    ]


def test_validate_other_peaks_includes_last_calendar_year_under_next_source_slot(monkeypatch, tmp_path):
    context = make_context("network_case")
    stamps = ["2016-12-29T17:00:00Z", "2015-12-30T17:00:00Z"]
    steps = [int(exporter.timestamps_for_weather_year(year).get_loc(pd.Timestamp(stamp))) + 1
             for year, stamp in zip([2016, 2015], stamps)]
    source = pd.DataFrame({"bus_id": ["bus", "bus"], "technology": ["bio", "bio"],
                           "weather_year": [2017, 2016], "peak_timestamp": stamps,
                           "peak_timestep": steps, "available_capacity_mw": [5., 4.],
                           "bus_capacity_mw": [10., 10.]})
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: source)
    requested = []

    def read_profile(path):
        requested.append(path)
        return pd.DataFrame({"timestep": steps, "bus": [.5, .9]})

    monkeypatch.setattr(pd, "read_parquet", read_profile)
    result = exporter.validate_other_peaks(tmp_path, tmp_path / "output", context, "other_res", [2016])
    assert result["passed"] and result["rows"] == 1
    assert len(requested) == 1
    assert "weather_year=" not in str(requested[0])


def test_validate_other_peaks_compares_weekly_means(
    monkeypatch,
    tmp_path: Path,
) -> None:
    context = make_context("network_case")

    monkeypatch.setattr(
        pd,
        "read_csv",
        lambda _path, **_kwargs: pd.DataFrame(
            {
                "bus_id": ["bus", "bus"],
                "technology": ["bio", "bio"],
                "week": [0, 1],
                "available_capacity_mw": [5.0, 2.5],
                "bus_capacity_mw": [10.0, 10.0],
            }
        ),
    )
    hourly = np.zeros(exporter.HOURS_PER_YEAR)
    hourly[:168] = 0.5
    hourly[168:336] = 0.25
    monkeypatch.setattr(
        pd,
        "read_parquet",
        lambda _path: pd.DataFrame(
            {
                "timestamp": exporter.timestamps_for_weather_year(2030),
                "timestep": np.arange(1, exporter.HOURS_PER_YEAR + 1),
                "bus": hourly,
            }
        ),
    )

    result = exporter.validate_other_peaks(tmp_path, tmp_path / "output", context, "other_res", [1982])

    assert result["passed"]
    assert result["reference_method"] == "weekly_mean"
    assert result["rows"] == 2
