"""Raster cells, resource classes and calibrated profiles of the planned RES.

Every bus gets up to ``classes_per_bus`` expansion classes per technology. Cells
are ranked by their multi-year reference capacity factor and split into
classes of equal potential, class 0 being the best. A class profile is the
potential-weighted mean of its cells' capacity factors ``min(1, alpha * CF)``.
The calibration factor alpha per model country, technology and weather year
makes the capacity-weighted (NT capacity of the normal variant) annual mean
CF equal to the PECD mean CF of the TYNDP profiles. Spatial and hourly shape
stay Atlite. ERA5-based Atlite onshore wind is far too low in complex terrain
(e.g. North Macedonia, Greece), so alpha is solved with the clipping at 1 and
capped at ``res.alpha_max``; capped countries are flagged.
Existing sites without an eligible pixel use a separate fixed class whose
weather proxy contributes no expansion potential.
"""

# Method and data references
# - hofmann2021: Hofmann et al. (2021), atlite; raster capacity factors of the classes.
# - entso-e2025: ENTSO-E and ENTSOG (2025), TYNDP 2024 (PECD); calibration of the class
#   profiles.

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from planning.common import HOURS_PER_YEAR, RES_CARRIERS

LOG = logging.getLogger(__name__)

CELL_BUS_INDEX = {"pv": "onshore_bus_index", "onwind": "onshore_bus_index", "offwind": "offshore_bus_index"}
REFERENCE_CF = {
    "pv": ("availability_onshore.nc", "resource_class_reference_cf_pv"),
    "onwind": ("availability_onshore.nc", "resource_class_reference_cf_onwind"),
    "offwind": ("availability_offshore.nc", "resource_class_reference_cf_offwind"),
}


def read_case_cells(cells_dir: Path, atlite_dir: Path, buses: pd.DataFrame) -> pd.DataFrame:
    """Expansion cells and weather-only existing sites of the network case.

    Brownfield proxies retain the original AC bus even when its region has no
    eligible raster pixel. They reuse a weather pixel, but have zero expansion
    potential and their own IDs so the donor's capacity is never overwritten.
    """
    ds = xr.open_dataset(cells_dir / "res_capacity_cells.nc")
    lookup = pd.read_csv(cells_dir / "res_bus_lookup.csv")
    bus_by_index = lookup.set_index("bus_index")["bus_id"].astype(str)
    country = buses.set_index("bus_id")["country"].astype(str)
    lat_grid, lon_grid = np.meshgrid(np.asarray(ds["lat"].values), np.asarray(ds["lon"].values), indexing="ij")
    frames = []
    for technology in RES_CARRIERS:
        bus_index = np.asarray(ds[CELL_BUS_INDEX[technology]].values)
        p_nom_max = np.asarray(ds[f"{technology}_p_nom_max_mw"].values, dtype=float)
        valid = (bus_index >= 0) & np.isfinite(p_nom_max) & (p_nom_max > 0.0)
        rows, cols = np.where(valid)
        scenario_var = f"{technology}_scenario_capacity_mw"
        scenario = (
            np.nan_to_num(np.asarray(ds[scenario_var].values, dtype=float))[rows, cols]
            if scenario_var in ds
            else np.zeros(len(rows))
        )
        availability_file, reference_var = REFERENCE_CF[technology]
        with xr.open_dataset(atlite_dir / availability_file) as availability:
            reference_grid = np.asarray(availability[reference_var].values, dtype=float)
            reference = reference_grid[rows, cols]
        frame = pd.DataFrame(
            {
                "technology": technology,
                "row_ix": rows,
                "col_ix": cols,
                "lat": lat_grid[rows, cols],
                "lon": lon_grid[rows, cols],
                "bus_id": bus_by_index.reindex(bus_index[rows, cols]).to_numpy(),
                "p_nom_max_mw": p_nom_max[rows, cols],
                "normal_capacity_mw": scenario,
                "reference_cf": np.nan_to_num(reference),
                "profile_weight_mw": p_nom_max[rows, cols],
                "is_brownfield_proxy": False,
            }
        )
        frame["model_country"] = frame["bus_id"].map(country)
        frames.append(frame.dropna(subset=["bus_id", "model_country"]))
        prefix = f"{technology}_brownfield_proxy_"
        if prefix + "scenario_capacity_mw" not in ds:
            continue
        proxy_rows = np.asarray(ds[prefix + "row_ix"].values, dtype=int)
        proxy_cols = np.asarray(ds[prefix + "col_ix"].values, dtype=int)
        proxy_buses = bus_by_index.reindex(np.asarray(ds[prefix + "bus_index"].values, dtype=int)).to_numpy()
        proxy_capacity = np.asarray(ds[prefix + "scenario_capacity_mw"].values, dtype=float)
        if not (np.isfinite(proxy_capacity).all() and (proxy_capacity >= 0).all()
                and ((proxy_rows >= 0) & (proxy_rows < p_nom_max.shape[0])).all()
                and ((proxy_cols >= 0) & (proxy_cols < p_nom_max.shape[1])).all()
                and (np.asarray(ds[prefix + "p_nom_max_mw"].values) == 0).all()
                and (np.asarray(ds[prefix + "added_capacity_mw"].values) == 0).all()):
            raise ValueError(f"Invalid {technology} brownfield weather-only cells")
        proxies = pd.DataFrame({
            "technology": technology, "row_ix": proxy_rows, "col_ix": proxy_cols,
            "lat": lat_grid[proxy_rows, proxy_cols], "lon": lon_grid[proxy_rows, proxy_cols],
            "bus_id": proxy_buses, "p_nom_max_mw": 0.0, "normal_capacity_mw": proxy_capacity,
            "reference_cf": np.nan_to_num(reference_grid[proxy_rows, proxy_cols]),
            # This is a profile averaging weight, never an investment bound.
            "profile_weight_mw": np.maximum(proxy_capacity, 1.0), "is_brownfield_proxy": True,
        })
        proxies["model_country"] = proxies["bus_id"].map(country)
        if proxies[["bus_id", "model_country"]].isna().any().any() or proxies["bus_id"].duplicated().any():
            raise ValueError(f"Unknown or duplicated {technology} brownfield proxy bus")
        frames.append(proxies)
    ds.close()
    cells = pd.concat(frames, ignore_index=True)
    cells["cell_id"] = cells["technology"] + "|" + cells["row_ix"].astype(str) + "_" + cells["col_ix"].astype(str)
    proxy = cells["is_brownfield_proxy"]
    cells.loc[proxy, "cell_id"] = (
        cells.loc[proxy, "technology"] + "|brownfield|" + cells.loc[proxy, "bus_id"].astype(str)
        + "|" + cells.loc[proxy, "row_ix"].astype(str) + "_" + cells.loc[proxy, "col_ix"].astype(str)
    )
    return cells


def assign_classes(cells: pd.DataFrame, classes_per_bus: int) -> pd.DataFrame:
    """Class 0 holds the best cells; every class covers an equal share of the potential."""
    out = cells.sort_values(["technology", "bus_id", "reference_cf"], ascending=[True, True, False]).copy()
    potential = out["p_nom_max_mw"].clip(lower=0.0)
    group = out.groupby(["technology", "bus_id"], sort=False)
    before = group["p_nom_max_mw"].cumsum() - potential
    total = group["p_nom_max_mw"].transform("sum").replace(0.0, np.nan)
    share = (before / total).fillna(0.0)
    out["res_class"] = np.minimum((share * classes_per_bus).astype(int), classes_per_bus - 1)
    if "is_brownfield_proxy" in out:
        # Keep fixed existing sites separate from any investable resource class.
        out.loc[out["is_brownfield_proxy"], "res_class"] = -1
    out["res_id"] = out["technology"] + "|" + out["bus_id"].astype(str) + "|" + out["res_class"].astype(str)
    return out.sort_index()


def class_table(cells: pd.DataFrame, existing_cells: pd.DataFrame) -> pd.DataFrame:
    """Potential and existing capacity per resource class."""
    frame = cells.merge(existing_cells, on="cell_id", how="left")
    frame["existing_mw"] = frame["existing_mw"].fillna(0.0)
    classes = frame.groupby("res_id", as_index=False).agg(
        technology=("technology", "first"),
        bus_id=("bus_id", "first"),
        res_class=("res_class", "first"),
        model_country=("model_country", "first"),
        p_nom_max_mw=("p_nom_max_mw", "sum"),
        existing_mw=("existing_mw", "sum"),
        reference_cf=("reference_cf", "mean"),
    )
    classes["p_max_mw"] = np.maximum(classes["p_nom_max_mw"], classes["existing_mw"])
    return classes.sort_values("res_id").reset_index(drop=True)


def read_cell_cf(atlite_dir: Path, technology: str, weather_year: int, cells: pd.DataFrame) -> np.ndarray:
    """Hourly capacity factors (8760 x cells) without 29 February."""
    path = atlite_dir / technology / f"{technology}_cf_{weather_year}.nc"
    with xr.open_dataset(path) as ds:
        cf = ds["cf"]
        times = pd.DatetimeIndex(cf["time"].values)
        keep = ~((times.month == 2) & (times.day == 29))
        y0, y1 = int(cells["row_ix"].min()), int(cells["row_ix"].max()) + 1
        x0, x1 = int(cells["col_ix"].min()), int(cells["col_ix"].max()) + 1
        block = cf.isel(y=slice(y0, y1), x=slice(x0, x1)).transpose("time", "y", "x").values
    hourly = block[keep][:, cells["row_ix"].to_numpy() - y0, cells["col_ix"].to_numpy() - x0]
    if hourly.shape[0] != HOURS_PER_YEAR:
        raise ValueError(f"{path} has {hourly.shape[0]} usable hours, expected {HOURS_PER_YEAR}")
    return np.clip(np.nan_to_num(hourly.astype(np.float32)), 0.0, 1.0)


def _clipped_mean(cf: np.ndarray, weights: np.ndarray, alpha: float) -> float:
    return float(np.average(np.minimum(alpha * cf, 1.0).mean(axis=0), weights=weights))


def solve_alpha(cf: np.ndarray, weights: np.ndarray, target: float, alpha_max: float) -> tuple[float, float, bool]:
    """Scale factor whose clipped capacity-weighted mean CF meets ``target``.

    ``min(1, alpha * cf)`` cannot exceed 1, so a plain ratio of means misses
    the target where Atlite is far below PECD (complex terrain). The factor is
    found by bisection; if even ``alpha_max`` falls short it is capped.
    Returns (alpha, achieved mean CF, capped).
    """
    if _clipped_mean(cf, weights, alpha_max) < target:
        return alpha_max, _clipped_mean(cf, weights, alpha_max), True
    low, high = 0.0, alpha_max
    for _ in range(50):
        middle = 0.5 * (low + high)
        if _clipped_mean(cf, weights, middle) < target:
            low = middle
        else:
            high = middle
    return high, _clipped_mean(cf, weights, high), False


def calibrate(
    cf: np.ndarray,
    weights: np.ndarray,
    countries: np.ndarray,
    pecd_mean: dict[str, float],
    *,
    technology: str,
    weather_year: int,
    alpha_max: float,
) -> pd.DataFrame:
    """Calibration factor per model country (cells of ``cf`` are columns)."""
    rows = []
    for country in np.unique(countries):
        mask = countries == country
        weight = weights[mask]
        if weight.sum() <= 0.0:
            continue
        atlite_cf = float(np.average(cf[:, mask].mean(axis=0), weights=weight))
        target = pecd_mean.get(str(country))
        if target is None or not np.isfinite(target) or target <= 0.0 or atlite_cf <= 0.0:
            alpha, achieved, capped, calibrated = 1.0, atlite_cf, False, False
        else:
            alpha, achieved, capped = solve_alpha(cf[:, mask], weight, float(target), alpha_max)
            calibrated = True
        rows.append(
            {
                "model_country": str(country),
                "technology": technology,
                "weather_year": weather_year,
                "atlite_cf": atlite_cf,
                "pecd_cf": np.nan if target is None else float(target),
                "alpha": alpha,
                "calibrated_cf": achieved,
                "calibrated": calibrated,
                "capped": capped,
            }
        )
    return pd.DataFrame(rows)


def class_profiles(
    cf: np.ndarray, cells: pd.DataFrame, res_ids: list[str], alpha_by_country: dict[str, float]
) -> np.ndarray:
    """Calibrated hourly profile per resource class (len(res_ids) x 8760).

    The factor is applied and clipped per cell, as in :func:`solve_alpha`,
    before the potential-weighted expansion-class mean is taken. Fixed
    brownfield classes use separate weather weights despite zero potential.
    """
    from scipy import sparse

    index = {res_id: i for i, res_id in enumerate(res_ids)}
    rows = cells["res_id"].map(index).to_numpy()
    weights = cells.get("profile_weight_mw", cells["p_nom_max_mw"]).to_numpy(float)
    alpha = cells["model_country"].astype(str).map(alpha_by_country).fillna(1.0).to_numpy(float)
    scaled = np.minimum(cf * alpha[None, :], 1.0)
    aggregation = sparse.csr_matrix((weights, (rows, np.arange(len(cells)))), shape=(len(res_ids), len(cells)))
    sums = np.asarray(aggregation @ scaled.T)
    totals = np.bincount(rows, weights=weights, minlength=len(res_ids))
    return np.divide(sums, totals[:, None], out=np.zeros_like(sums), where=totals[:, None] > 0.0)


def zero_small_capacity_factors(cf: np.ndarray, threshold: float = 1e-5) -> np.ndarray:
    """Zero dimensionless planning CFs <= threshold, without changing the source.

    Apply after calibration, spatial class averaging and time aggregation so
    those steps cannot reintroduce tiny positive matrix coefficients. Raw
    weather rasters, class potentials and calibration factors remain intact.
    """
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0.0 <= threshold < 1.0:
        raise ValueError("Capacity-factor zero threshold must be finite and in [0, 1)")
    values = np.array(cf, dtype=float, copy=True)
    # Weighted class means may exceed1 by a few floating-point ulps.
    if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0 + 1e-12)):
        raise ValueError("Capacity factors must be finite and in [0, 1]")
    removed = (values > 0.0) & (values <= threshold)
    LOG.info(
        "Planning RES CF cutoff <= %.8g: zeroing %d positive coefficients",
        threshold,
        np.count_nonzero(removed),
    )
    values[values <= threshold] = 0.0
    return values


def distribute_to_cells(cells: pd.DataFrame, existing_cells: pd.DataFrame, additions: pd.Series) -> pd.DataFrame:
    """Cell capacities after adding class additions in proportion to cell headroom."""
    columns = ["cell_id", "res_id", "technology", "bus_id", "row_ix", "col_ix", "p_nom_max_mw"]
    if "is_brownfield_proxy" in cells:
        columns.append("is_brownfield_proxy")
    frame = cells[columns].merge(
        existing_cells, on="cell_id", how="left"
    )
    frame["existing_mw"] = frame["existing_mw"].fillna(0.0)
    headroom = (frame["p_nom_max_mw"] - frame["existing_mw"]).clip(lower=0.0)
    total = headroom.groupby(frame["res_id"]).transform("sum")
    count = frame.groupby("res_id")["cell_id"].transform("count")
    share = np.where(total > 0.0, headroom / total.where(total > 0.0), 1.0 / count)
    frame["added_mw"] = frame["res_id"].map(additions).fillna(0.0).to_numpy() * share
    if "is_brownfield_proxy" in frame:
        proxy = frame["is_brownfield_proxy"]
        if frame.loc[proxy, "added_mw"].gt(1e-6).any():
            raise ValueError("Weather-only brownfield proxies cannot receive RES expansion")
        frame.loc[proxy, "added_mw"] = 0.0
    frame["capacity_mw"] = frame["existing_mw"] + frame["added_mw"]
    return frame
