"""Read-only, blockwise multi-weather-year RES features for network clustering."""

# Method and data references
# - frysztacki2022a: Frysztacki et al. (2022), clustering on RES capacity-factor
#   features.
# - ward1963: Ward (1963), Ward criterion evaluated on the exact Gram matrix of these
#   features.
# - hofmann2021: Hofmann et al. (2021), atlite; structure of the capacity-factor rasters
#   used as features.

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import BallTree

from grid.corsica import exclude_island_weather_cells


def _fingerprint(paths, buses, groups, options):
    payload = {
        "version": 1,
        "options": options,
        "buses": buses.to_json(orient="split", double_precision=12),
        "groups": groups,
        "files": [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _cell_countries(x, y, shapes_path, country_column):
    import geopandas as gpd
    import pycountry

    xx, yy = np.meshgrid(x, y)
    points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(xx.ravel(), yy.ravel()), crs=4326)
    shapes = gpd.read_file(shapes_path).to_crs(4326)
    if country_column not in shapes:
        raise ValueError(f"Missing country column {country_column!r} in {shapes_path}")

    def iso2(value):
        value = str(value).upper()
        if len(value) == 2:
            return {"EL": "GR", "UK": "GB"}.get(value, value)
        country = pycountry.countries.get(alpha_3=value)
        return country.alpha_2 if country else value

    shapes["_country"] = shapes[country_column].map(iso2)
    joined = gpd.sjoin_nearest(
        points.to_crs(3035),
        shapes[["_country", "geometry"]].to_crs(3035),
        how="left",
        max_distance=25000,
        distance_col="_distance",
    )
    # Resolve overlapping EEZ polygons deterministically, never count a cell twice.
    joined = joined.sort_values(["_distance", "_country"]).loc[lambda d: ~d.index.duplicated()]
    countries = joined["_country"].reindex(points.index).fillna("").to_numpy(dtype=object)
    corsica = (
        (countries == "FR") & (xx.ravel() >= 8.4) & (xx.ravel() <= 10.1) & (yy.ravel() >= 41.3) & (yy.ravel() <= 43.1)
    )
    countries[corsica] = "FR15"
    return countries


def spatial_weights(buses, x, y, potential, cell_countries, *, offshore=False):
    """Potential-weighted bus catchments; onshore empty catchments use nearest cell.

    Offshore buses without assigned potential have an explicit zero feature.
    They do not inherit the weather at a remote offshore site.
    """
    xx, yy = np.meshgrid(x, y)
    coordinates = np.deg2rad(np.column_stack([yy.ravel(), xx.ravel()]))
    potential = np.asarray(potential, dtype=float).ravel()
    if len(potential) != len(coordinates) or len(cell_countries) != len(coordinates):
        raise ValueError("Potential, country mask and weather grid must align")
    regions = buses.get("profile_region", buses["country"]).astype(str).to_numpy()
    rows, columns, values, diagnostics = [], [], [], []
    for region in sorted(set(regions)):
        bi = np.flatnonzero(regions == region)
        cells = np.flatnonzero((cell_countries == region) & np.isfinite(potential) & (potential > 0))
        if not len(cells):
            if not offshore:
                raise ValueError(f"No eligible onshore weather cells for {region}")
            diagnostics.extend({"bus_id": str(buses.iloc[i].bus_id), "support": "no_offshore_potential"} for i in bi)
            continue
        bus_coords = np.deg2rad(buses.iloc[bi][["lat", "lon"]].to_numpy(float))
        owner = BallTree(bus_coords, metric="haversine").query(coordinates[cells], k=1)[1].ravel()
        for local, i in enumerate(bi):
            selected = cells[owner == local]
            support = "potential_weighted_catchment"
            if not len(selected) and not offshore:
                nearest = BallTree(coordinates[cells], metric="haversine").query(bus_coords[local : local + 1], k=1)[1][
                    0, 0
                ]
                selected = cells[[nearest]]
                support = "nearest_eligible_cell"
            diagnostics.append(
                {"bus_id": str(buses.iloc[i].bus_id), "support": support if len(selected) else "no_offshore_potential"}
            )
            if len(selected):
                rows.extend([i] * len(selected))
                columns.extend(selected.tolist())
                values.extend((potential[selected] / potential[selected].sum()).tolist())
    return sparse.csr_matrix((values, (rows, columns)), shape=(len(buses), len(coordinates))), diagnostics


def _hourly_cell_blocks(cf, used, block_hours):
    """Read each stored time chunk once while preserving computational blocks.

    Keep only eligible cells between reads. A short carry joins storage chunks
    at the requested hour boundaries, so Gram accumulation order is unchanged.
    """
    chunks = cf.encoding.get("chunksizes")
    read_hours = int(chunks[cf.dims.index("time")]) if chunks else block_hours
    if read_hours < 1:
        read_hours = block_hours
    carry = None
    for start in range(0, cf.sizes["time"], read_hours):
        slab = cf.isel(time=slice(start, start + read_hours)).transpose("time", "y", "x").values
        cells = slab.reshape(len(slab), -1)[:, used]
        del slab
        if carry is not None:
            cells = np.concatenate((carry, cells), axis=0)
        complete = len(cells) - len(cells) % block_hours
        for offset in range(0, complete, block_hours):
            yield np.asarray(cells[offset : offset + block_hours], dtype=np.float64)
        carry = cells[complete:].copy() if complete < len(cells) else None
    if carry is not None:
        yield np.asarray(carry, dtype=np.float64)


def accumulate_hourly_grams(cf, weights, group_positions, *, year, block_hours=168):
    """Equal weight per hour within each weather year, including leap days."""
    expected = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left")
    actual = pd.DatetimeIndex(cf.time.values)
    if not actual.equals(expected):
        raise ValueError(f"Weather {year} must contain each hourly timestamp exactly once")
    if block_hours < 1:
        raise ValueError("block_hours must be positive")
    grams = [np.zeros((len(group), len(group))) for group in group_positions]
    used = np.unique(weights.indices)
    compact = weights[:, used]
    for block in _hourly_cell_blocks(cf, used, block_hours):
        if not np.isfinite(block).all() or np.any((block < -1e-6) | (block > 1 + 1e-6)):
            raise ValueError(f"Missing or invalid capacity factors in eligible cells in {year}")
        features = np.asarray(compact @ block.T)
        for gram, positions in zip(grams, group_positions):
            selected = features[positions]
            gram += selected @ selected.T / len(actual)
    return grams


def build_res_grams(buses, groups, options):
    """Return one exact temporal Gram matrix per ordered bus-ID group, with cache."""
    import xarray as xr

    root = Path(options["profile_root"])
    years = list(map(int, options.get("weather_years", range(1982, 2017))))
    if not years or len(years) != len(set(years)):
        raise ValueError("weather_years must be nonempty and unique")
    technologies = options.get("technology_weights", {"pv": 1.0, "onwind": 1.0, "offwind": 1.0})
    if not technologies or set(technologies) - {"pv", "onwind", "offwind"}:
        raise ValueError("RES technologies must be pv, onwind or offwind")
    tech_weights = np.array(list(technologies.values()), dtype=float)
    if not np.isfinite(tech_weights).all() or (tech_weights < 0).any() or tech_weights.sum() <= 0:
        raise ValueError("Technology weights must be finite, nonnegative and have a positive sum")
    technologies = {tech: weight for tech, weight in technologies.items() if float(weight) > 0}
    buses = buses.reset_index(drop=True).copy()
    columns = [c for c in ["bus_id", "country", "lat", "lon", "profile_region"] if c in buses]
    buses = buses[columns]
    paths = [root / tech / f"{tech}_cf_{year}.nc" for tech in technologies for year in years]
    paths += [root / "availability_onshore.nc"]
    if "offwind" in technologies:
        paths += [root / "availability_offshore.nc"]
    paths += [Path(options["country_shapes"])]
    if "offwind" in technologies:
        paths += [Path(options["offshore_shapes"])]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing RES clustering inputs:\n" + "\n".join(missing))
    cache_key = _fingerprint(paths, buses, groups, options)
    cache = Path(options.get("cache_dir", root / "clustering_cache"))
    artifact = cache / f"res_grams_{cache_key}.npz"
    if artifact.is_file():
        with np.load(artifact, allow_pickle=False) as stored:
            return [stored[f"group_{i}"].copy() for i in range(len(groups))]
    ids = pd.Index(buses.bus_id.astype(str))
    positions = [ids.get_indexer(group) for group in groups]
    if not ids.is_unique or any((p < 0).any() for p in positions):
        raise ValueError("Feature groups reference missing or duplicate buses")
    totals = [np.zeros((len(p), len(p))) for p in positions]
    diagnostics = []
    for tech, weight in technologies.items():
        offshore = tech == "offwind"
        with xr.open_dataset(root / ("availability_offshore.nc" if offshore else "availability_onshore.nc")) as mask:
            potential = mask[f"p_nom_max_{tech}"].transpose("y", "x").load()
        x, y = potential.x.values, potential.y.values
        countries = _cell_countries(
            x,
            y,
            options["offshore_shapes" if offshore else "country_shapes"],
            options.get(
                "offshore_country_column" if offshore else "country_column", "ISO_TER1" if offshore else "iso2"
            ),
        )
        countries = exclude_island_weather_cells(x, y, countries, options.get("excluded_island_regions", {}))
        weights, support = spatial_weights(buses, x, y, potential.values, countries, offshore=offshore)
        diagnostics.extend(dict(item, technology=tech) for item in support)
        for year in years:
            print(f"[RES features] {tech} {year}, {len(buses)} buses", flush=True)
            with xr.open_dataset(root / tech / f"{tech}_cf_{year}.nc") as data:
                if not np.array_equal(data.x, x) or not np.array_equal(data.y, y):
                    raise ValueError(f"Weather and potential coordinates differ: {tech} {year}")
                grams = accumulate_hourly_grams(
                    data.cf, weights, positions, year=year, block_hours=int(options.get("block_hours", 168))
                )
            for total, gram in zip(totals, grams):
                total += float(weight) * gram / (len(years) * tech_weights.sum())
    cache.mkdir(parents=True, exist_ok=True)
    temporary = artifact.with_name(f".{artifact.stem}.{uuid.uuid4().hex}.npz")
    np.savez_compressed(temporary, **{f"group_{i}": gram for i, gram in enumerate(totals)})
    temporary.replace(artifact)
    pd.DataFrame(diagnostics).to_csv(artifact.with_suffix(".support.csv"), index=False)
    artifact.with_suffix(".json").write_text(
        json.dumps({"cache_key": cache_key, "options": options, "groups": groups}, indent=2, default=str),
        encoding="utf-8",
    )
    return totals
