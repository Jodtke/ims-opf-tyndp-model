from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from weather_raster_profiles.compute_profiles import (
    _build_parser,
    _clip_p_max_pu,
    _config_to_argv,
    _country_code_mask,
    _load_yaml_config,
    _multi_year_cf_statistic,
    _normalize_config_keys,
    _parse_max_depth_by_country,
    _replace_region_mask,
    _update_multi_year_resource_classes,
    _validate_resume_cf_files,
)


def test_clip_p_max_pu_enforces_physical_bounds_and_threshold() -> None:
    cf = xr.DataArray(
        np.array([-0.2, 0.05, 0.2, 1.0, 1.1, np.nan], dtype="float32"),
        attrs={"source": "test"},
    )

    result = _clip_p_max_pu(cf, 0.1)

    xr.testing.assert_allclose(
        result,
        xr.DataArray(
            np.array([0.0, 0.0, 0.2, 1.0, 1.0, 0.0], dtype="float32"),
            attrs={"source": "test"},
        ),
    )


def _write_test_cf(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset(
        {
            "cf": xr.DataArray(
                values[:, None, :].astype("float32"),
                dims=("time", "y", "x"),
                coords={"time": range(len(values)), "y": [0.0], "x": [0.0, 1.0]},
            )
        }
    ).to_netcdf(path, engine="netcdf4")


def test_multi_year_cf_statistic_uses_median_of_annual_means(tmp_path: Path) -> None:
    paths = []
    for year, values in (
            (1982, np.array([[0.1, 0.8], [0.3, 0.6]])),
            (1983, np.array([[0.5, 0.3], [0.5, 0.5]])),
            (1984, np.array([[0.9, 0.1], [0.7, 0.3]])),
    ):
        path = tmp_path / "pv" / f"pv_cf_{year}.nc"
        _write_test_cf(path, values)
        paths.append((year, path))

    result = _multi_year_cf_statistic(paths, "multi_year_median")

    xr.testing.assert_allclose(
        result,
        xr.DataArray(
            np.array([[0.5, 0.4]], dtype="float32"),
            dims=("y", "x"),
            coords={"y": [0.0], "x": [0.0, 1.0]},
        ),
    )


def test_multi_year_resource_classes_are_written_with_provenance(tmp_path: Path) -> None:
    for year, values in (
            (1982, np.array([[0.1, 0.8], [0.3, 0.6]])),
            (1983, np.array([[0.5, 0.3], [0.5, 0.5]])),
            (1984, np.array([[0.9, 0.1], [0.7, 0.3]])),
    ):
        _write_test_cf(tmp_path / "pv" / f"pv_cf_{year}.nc", values)
    xr.Dataset(
        {
            "area_km2": xr.DataArray(
                np.ones((1, 2), dtype="float32"), dims=("y", "x")
            ),
            "availability_pv": xr.DataArray(
                np.ones((1, 2), dtype="float32"), dims=("y", "x")
            ),
        },
        coords={"y": [0.0], "x": [0.0, 1.0]},
    ).to_netcdf(tmp_path / "availability_onshore.nc", engine="netcdf4")

    _update_multi_year_resource_classes(
        tmp_path,
        years=[1982, 1983, 1984],
        technologies={"pv"},
        statistic="multi_year_median",
        resource_classes=2,
        availability_mode="raster",
        resource_class_mode="global",
        capacity_per_sqkm={"pv": 5.5},
    )

    with xr.open_dataset(tmp_path / "availability_onshore.nc", engine="netcdf4") as ds:
        assert ds.attrs["resource_class_statistic"] == "multi_year_median"
        assert ds.attrs["resource_class_year_count"] == "3"
        assert "resource_class_pv" in ds
        assert "resource_bins_pv" in ds
        xr.testing.assert_allclose(
            ds["resource_class_reference_cf_pv"],
            xr.DataArray(
                np.array([[0.5, 0.4]], dtype="float32"),
                dims=("y", "x"),
                coords={"y": [0.0], "x": [0.0, 1.0]},
            ),
        )


def test_resume_validation_rejects_incomplete_latest_profile(tmp_path: Path) -> None:
    _write_test_cf(
        tmp_path / "onwind" / "onwind_cf_1982.nc",
        np.full((8760, 2), np.nan, dtype="float32"),
    )

    with pytest.raises(ValueError, match="incomplete or out of range"):
        _validate_resume_cf_files(
            tmp_path,
            {
                "onwind": xr.DataArray(
                    np.ones((1, 2), dtype="float32"), dims=("y", "x")
                )
            },
            {1982},
        )


def test_max_depth_by_country_config_mapping() -> None:
    parser = _build_parser()
    config = _normalize_config_keys(
        _load_yaml_config(
            Path(__file__).with_name("compute_profiles_global_wdpa_onoff_config.yaml")
        )
    )

    args = parser.parse_args(_config_to_argv(config, parser))

    assert _parse_max_depth_by_country(args.max_depth_by_country) == {"PRT": 100.0}
    assert args.wdpa_iucn_include == ["IA", "IB", "II", "III"]
    assert args.wdpa_status_include == ["ADOPTED", "DESIGNATED", "INSCRIBED"]
    assert args.resource_class_statistic == "multi_year_median"
    assert args.resource_class_year is None


def test_parse_max_depth_by_country_normalizes_codes() -> None:
    assert _parse_max_depth_by_country(["prt=100", "IRL=120.5"]) == {
        "PRT": 100.0,
        "IRL": 120.5,
    }


def test_country_code_mask_uses_offshore_iso_columns() -> None:
    regions = gpd.GeoDataFrame(
        {
            "ISO_SOV1": ["IRL", "PRT", None],
            "ISO_TER1": [None, None, "PRT"],
        }
    )

    result = _country_code_mask(regions, "prt")

    pd.testing.assert_series_equal(
        result,
        pd.Series([False, True, True], dtype=bool),
    )


def test_replace_region_mask_changes_only_selected_contribution() -> None:
    base = xr.DataArray(np.array([[0.2, 0.6], [0.8, 1.0]], dtype="float32"))
    default_region = xr.DataArray(
        np.array([[0.0, 0.2], [0.3, 0.0]], dtype="float32")
    )
    override_region = xr.DataArray(
        np.array([[0.0, 0.4], [0.5, 0.0]], dtype="float32")
    )

    result = _replace_region_mask(base, default_region, override_region)

    xr.testing.assert_allclose(
        result,
        xr.DataArray(np.array([[0.2, 0.8], [1.0, 1.0]], dtype="float32")),
    )
