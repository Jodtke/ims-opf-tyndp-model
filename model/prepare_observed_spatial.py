"""Prepare observed load shares, renewable potential and climatology on the paper grids."""
from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_actual_2025_opf_inputs import _network_basis, _windows_io_path


def read_csv(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig") as handle:
        separator = ";" if handle.readline().count(";") else ","
    return pd.read_csv(path, sep=separator, low_memory=False)


def prepare_spatial(config: dict) -> None:
    """Use the regionalisation code's load shares and technical RES potentials."""
    sys.path.insert(0, config["network_repo"])
    sys.path.insert(0, str(Path(config["network_repo"]) / "renewables"))
    sys.path.insert(0, str(Path(config["network_repo"]) / "load"))
    from load import load_disaggregation_runner as load
    from renewables import res_capacity_preprocessing as capacity
    from renewables import res_common as common
    from scipy import sparse
    import xarray as xr

    work = _windows_io_path(Path(config["work_input"]))
    case = config["case"]
    grid = work / "grid/target_year_2025" / case
    buses = read_csv(grid / "buses.csv")
    clusters = read_csv(grid / "buses_with_clusters.csv")
    bus_countries = buses.set_index("bus_id").country
    cluster_map = load.read_country_cluster_map(grid / "cesa_country_clusters.csv")
    cluster_map.target_to_label["NI"] = "NI"
    grouped = defaultdict(list)
    for row in clusters.itertuples(index=False):
        if str(row.dc_bool).lower() in {"true", "t", "1"}:
            continue
        country = str(bus_countries.loc[row.cluster_id])
        grouped[country].append(load.OriginalBus(str(row.bus_id), str(row.cluster_id), country, float(row.lat), float(row.lon), math.radians(float(row.lat)), math.radians(float(row.lon))))
    proxies = load.load_nuts3_proxies(Path(config["project_root"]) / "datashapes/nuts3_shapes_pop2021_gdp2024.geojson", cluster_map)
    shares = load.compute_cluster_shares(grouped, proxies, 0.4, 0.6, 1.0)
    share_path = work / "load/target_year_2025" / case / "disaggregated_load_country_bus_shares_load_pop40_gdp60.csv"
    load.write_static_shares(share_path, shares, cluster_map)
    print("Computed population/GDP load shares for the 2025 bus map", flush=True)

    weather = Path(config["weather_root"])
    root = work / "renewables/target_year_2025" / case
    potential_dir = root / "observed_2025_potential/res_bus_cap_preprocessed"
    potential_dir.mkdir(parents=True, exist_ok=True)
    ac = buses.loc[~buses.dc.astype(str).str.lower().isin(["t", "true", "1"])].copy()
    lookup = common.build_bus_lookup(ac)
    masks = [Path(config["project_root"]) / "datashapes/europe_shape.geojson"]
    voronoi = potential_dir / "onshore_voronoi.geojson"
    common.write_onshore_voronoi(voronoi, common.build_onshore_voronoi(ac, masks))
    settings = {"buses_csv": grid / "buses.csv", "country_clusters_csv": grid / "cesa_country_clusters.csv", "excluded_countries_csv": grid / "excluded_countries.csv"}
    country_map = capacity.read_cluster_map(settings)
    with xr.open_dataset(weather / "availability_onshore.nc") as onshore, xr.open_dataset(weather / "availability_offshore.nc") as offshore:
        on_assignment = capacity.build_onshore_assignment(onshore, voronoi)
        off_assignment = capacity.build_offshore_assignment(offshore, Path(config["project_root"]) / "datashapes/eez_offshore_eu27_uk_no_europe_only.geojson", lookup, country_map)
        shape = tuple(onshore.area_km2.shape)
        dataset = xr.Dataset(coords={key: onshore[key] for key in ("y", "x", "lat", "lon")})
        for label, frame in (("onshore", on_assignment), ("offshore", off_assignment)):
            merged = frame.merge(lookup[["bus_id", "bus_index"]], on="bus_id", how="left")
            dataset[f"{label}_bus_index"] = (("y", "x"), capacity.fill_array(shape, merged, "bus_index", dtype=int, fill_value=-1))
        for technology in ("pv", "onwind", "offwind"):
            data = offshore if technology == "offwind" else onshore
            dataset[f"{technology}_p_nom_max_mw"] = data[f"p_nom_max_{technology}"]
            dataset[f"{technology}_resource_class"] = data[f"resource_class_{technology}"]
        dataset.to_netcdf(potential_dir / "res_capacity_cells.nc")
    lookup.to_csv(potential_dir / "res_bus_lookup.csv", index=False)
    capacity_basis(dataset, lookup, potential_dir / "res_capacity_cells.nc").to_csv(potential_dir / "res_capacity_basis.csv", index=False)
    # This observed baseline keeps all PV in one category, including rooftop
    # plants. Its explicit zero separate-rooftop share avoids importing future
    # TYNDP rooftop allocation assumptions into the 2025 case.
    plant_basis = _network_basis(work, 2025, case)
    solar = plant_basis.groupby(["country", "res_tech"]).capacity_mw.sum().to_dict()
    pd.DataFrame([
        {"country_model": country, "technology": technology,
         "target_capacity_mw": float(solar.get((country, technology), 0.0))}
        for country in sorted(lookup.country.unique()) for technology in ("pv", "pv_rooftop", "csp")
    ]).to_csv(potential_dir / "res_capacity_country_summary.csv", index=False)
    if config.get("spatial_check_only", False):
        print(f"Spatial assignment check passed: {len(lookup)} AC allocation buses", flush=True)
        return

    # Store the capacity basis also as CSV; the maintenance environment does
    # not need a NetCDF command-line installation to consume these same cells.
    climatology_rows = []
    for technology in ("pv", "onwind", "offwind"):
        index_array = np.asarray(dataset["offshore_bus_index" if technology == "offwind" else "onshore_bus_index"].values)
        potential = np.asarray(dataset[f"{technology}_p_nom_max_mw"].values)
        valid = (index_array >= 0) & np.isfinite(potential) & (potential > 0)
        row_ix, col_ix = np.where(valid)
        indices = index_array[valid].astype(int)
        cell_indices = np.ravel_multi_index((row_ix, col_ix), shape)
        weights = potential[valid].astype(float)
        matrix = sparse.csr_matrix((weights, (indices, np.arange(len(weights)))), shape=(len(lookup), len(weights)))
        denominators = np.asarray(matrix.sum(axis=1)).ravel()
        sums = np.zeros((len(lookup), 52 * 24))
        counts = np.zeros(52 * 24)
        for year in range(1982, 2017):
            print(f"[2025 RES climatology] {technology} {year}", flush=True)
            path = weather / technology / f"{technology}_cf_{year}.nc"
            with xr.open_dataset(common.resolve_weather_cf_path(path)) as data:
                if not np.array_equal(data.x, dataset.x) or not np.array_equal(data.y, dataset.y):
                    raise ValueError(f"CF and capacity-potential coordinates differ: {technology}/{year}")
                cf = data.cf
                weeks = np.minimum((pd.DatetimeIndex(cf.time.values).dayofyear.to_numpy() - 1) // 7, 51)
                slots = weeks * 24 + pd.DatetimeIndex(cf.time.values).hour.to_numpy()
                for start in range(0, len(weeks), 1752):
                    stop = min(start + 1752, len(weeks))
                    # Slice the NetCDF backend before transposing. Transpose-first
                    # creates a vectorized lazy indexer that can reread the full
                    # year for every block (notably PV stored as y,time,x).
                    block = cf.isel(time=slice(start, stop)).transpose("time", "y", "x")
                    values = np.asarray(block.values).reshape(stop - start, -1)[:, cell_indices]
                    if not np.isfinite(values).all():
                        raise ValueError(f"Missing CF in eligible cells: {technology}/{year}")
                    features = np.asarray(matrix @ values.T)
                    features = np.divide(features, denominators[:, None], out=np.zeros_like(features), where=denominators[:, None] > 0)
                    for slot in np.unique(slots[start:stop]):
                        selected = slots[start:stop] == slot
                        sums[:, slot] += features[:, selected].sum(axis=1)
                        counts[slot] += int(selected.sum())
        means = sums / counts[None, :]
        for bus in lookup.itertuples(index=False):
            if denominators[bus.bus_index] <= 0:
                continue
            climatology_rows.extend({"technology": technology, "country": bus.country, "bus": bus.bus_id, "week": week + 1, "hour": hour, "bus_cf": float(means[bus.bus_index, week * 24 + hour])} for week in range(52) for hour in range(24))
    climate_path = root / "observed_weather_climatology/disaggregated_res_country_bus.csv"
    climate_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(climatology_rows).to_csv(climate_path, index=False)
    print("Completed 1982-2016 RES climatology and technical-potential basis; no future capacities allocated", flush=True)


def capacity_basis(dataset, lookup: pd.DataFrame, source: Path) -> pd.DataFrame:
    frames = []
    for technology in ("pv", "onwind", "offwind"):
        indices = np.asarray(dataset["offshore_bus_index" if technology == "offwind" else "onshore_bus_index"].values).reshape(-1)
        potential = np.asarray(dataset[f"{technology}_p_nom_max_mw"].values).reshape(-1)
        resource = np.asarray(dataset[f"{technology}_resource_class"].values).reshape(-1)
        valid = (indices >= 0) & np.isfinite(potential) & (potential > 0)
        frame = pd.DataFrame({"bus_index": indices[valid].astype(int), "cell_id": np.flatnonzero(valid), "p_nom_max_mw": potential[valid], "resource_class": resource[valid]})
        frame = frame.merge(lookup[["bus_index", "bus_id", "country"]], on="bus_index", validate="many_to_one")
        frame["technology"] = technology
        frame["source_cells_nc"] = str(source)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
