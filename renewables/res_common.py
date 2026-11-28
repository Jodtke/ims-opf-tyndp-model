"""Shared utilities for renewable capacity and profile regionalisation.

The renewable modules use the same country aggregation, bus lookup, offshore
filtering, unit conversion, and capacity-factor raster routines. Keeping these
operations here avoids small but consequential differences between capacity
allocation, generation scaling, and diagnostic scripts. Most helpers are kept
side-effect free so that they can be reused in publication checks and sensitivity
runs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from shapely.geometry import MultiPoint
from shapely.ops import voronoi_diagram

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tyndp_common import country_clusters as _clusters

# DC terminal buses (e.g. SACOI) never receive raster cells or RES capacity; the
# same AC/DC rule serves BESS, other RES/non-RES, planning and the exports.
from tyndp_common.buses import ac_buses, dc_bus_mask  # noqa: F401
from tyndp_common.constants import WEATHER_YEAR_END, WEATHER_YEAR_START
from tyndp_common.countries import normalize_country_code, normalize_country_name_or_code
from tyndp_common.country_clusters import CountryClusterMap
from tyndp_common.fileio import detect_delimiter, write_json
from tyndp_common.fileio import windows_io_path as _windows_io_path
from tyndp_common.settings import PROJECT_ROOT

if TYPE_CHECKING:
    import xarray as xr

LOG = logging.getLogger(__name__)

DEFAULT_PROJECT_ROOT = PROJECT_ROOT
DEFAULT_START_YEAR = WEATHER_YEAR_START
DEFAULT_END_YEAR = WEATHER_YEAR_END
SRC_CRS = "EPSG:4326"
WORK_CRS = "EPSG:3035"


def res_cell_weight_arrays(ds: xr.Dataset, technology: str, bus_index_var: str, weight_var: str):
    """Read common raster and weather-only brownfield weights for both exporters.

    Older datasets without proxy variables retain their existing interpretation.
    A proxy may reuse a weather pixel without changing that pixel's original bus
    or adding land potential. Its weight is solely the existing bus capacity.
    """
    indices = np.asarray(ds[bus_index_var].values)
    weights = np.asarray(ds[weight_var].values, dtype=float)
    valid = np.isfinite(weights) & (weights > 0.0) & (indices >= 0)
    rows, cols = np.where(valid)
    buses, values = indices[rows, cols].astype(int), weights[rows, cols]
    prefix = f"{technology}_brownfield_proxy_"
    if prefix + "scenario_capacity_mw" in ds:
        proxy_rows = np.asarray(ds[prefix + "row_ix"].values, dtype=int)
        proxy_cols = np.asarray(ds[prefix + "col_ix"].values, dtype=int)
        proxy_buses = np.asarray(ds[prefix + "bus_index"].values, dtype=int)
        proxy_weights = np.asarray(ds[prefix + "scenario_capacity_mw"].values, dtype=float)
        if not (np.isfinite(proxy_weights).all() and (proxy_weights >= 0).all()
                and (proxy_buses >= 0).all() and ((proxy_rows >= 0) & (proxy_rows < weights.shape[0])).all()
                and ((proxy_cols >= 0) & (proxy_cols < weights.shape[1])).all()):
            raise ValueError(f"Invalid {technology} brownfield weather-proxy weights")
        # A later CEP export may retire a proxy's last surviving installation.
        positive = proxy_weights > 0
        proxy_rows, proxy_cols = proxy_rows[positive], proxy_cols[positive]
        proxy_buses, proxy_weights = proxy_buses[positive], proxy_weights[positive]
        rows, cols = np.r_[rows, proxy_rows], np.r_[cols, proxy_cols]
        buses, values = np.r_[buses, proxy_buses], np.r_[values, proxy_weights]
    return rows.astype(int), cols.astype(int), buses, values


def resolve_path(path_value: object, base_dir: Path | None = None) -> Path | None:
    if path_value in (None, ""):
        return None
    path = Path(str(path_value))
    if path.is_absolute():
        return _windows_io_path(path)
    return _windows_io_path((base_dir or DEFAULT_PROJECT_ROOT) / path)


def resolve_cli_path(path_value: object, base_dir: Path | None = None) -> Path | None:
    if path_value in (None, ""):
        return None
    path = Path(str(path_value)).expanduser()
    if path.is_absolute():
        return _windows_io_path(path)
    return _windows_io_path((base_dir or Path.cwd()) / path)


def resolve_weather_cf_path(cf_path: Path, *, logger: logging.Logger | None = None) -> Path | None:
    try:
        if cf_path.exists() and cf_path.stat().st_size > 0:
            return cf_path
        reason = "empty" if cf_path.exists() else "missing"
    except OSError as exc:
        reason = f"unreadable ({exc})"

    repaired_path = cf_path.with_name(f"{cf_path.stem}_repaired{cf_path.suffix}")
    try:
        if repaired_path.exists() and repaired_path.stat().st_size > 0:
            (logger or LOG).warning(
                "using repaired CF file for %s because original is %s: %s",
                cf_path,
                reason,
                repaired_path,
            )
            return repaired_path
    except OSError as exc:
        (logger or LOG).warning("repaired CF file is unreadable: %s (%s)", repaired_path, exc)
    return None


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def parse_optional_float(value: Any, name: str) -> float | None:
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric value, got {value!r}.") from exc
    if parsed < 0.0:
        raise ValueError(f"{name} must be non-negative, got {parsed}.")
    return parsed


def offshore_distance_filter_enabled(
    min_distance_km: float | None,
    max_distance_km: float | None,
) -> bool:
    return min_distance_km is not None or max_distance_km is not None


def compute_distance_to_shapes_km(cells: pd.DataFrame, shape_paths: list[Path]) -> pd.Series:
    if cells.empty:
        return pd.Series([], dtype=float, index=cells.index, name="offshore_distance_km")
    if not shape_paths:
        raise ValueError("At least one shape path is required for offshore distance filtering.")

    shapes = [gpd.read_file(path).to_crs(SRC_CRS) for path in shape_paths]
    land = gpd.GeoDataFrame(pd.concat(shapes, ignore_index=True), crs=SRC_CRS)
    if land.empty:
        raise ValueError(f"No geometries found in offshore distance shape files: {shape_paths}")

    land_metric = land.to_crs(WORK_CRS)
    merged_land = (
        land_metric.geometry.union_all()
        if hasattr(land_metric.geometry, "union_all")
        else land_metric.geometry.unary_union
    )
    shoreline = merged_land.boundary
    points = gpd.GeoDataFrame(
        cells[["lon", "lat"]].copy(),
        geometry=gpd.points_from_xy(cells["lon"], cells["lat"]),
        crs=SRC_CRS,
    ).to_crs(WORK_CRS)
    distances = points.geometry.distance(shoreline) / 1000.0
    return pd.Series(distances.to_numpy(float), index=cells.index, name="offshore_distance_km")


def apply_offshore_distance_filter(
    cells: pd.DataFrame,
    shape_paths: list[Path],
    *,
    min_distance_km: float | None = None,
    max_distance_km: float | None = None,
) -> pd.DataFrame:
    if not offshore_distance_filter_enabled(min_distance_km, max_distance_km):
        return cells
    if min_distance_km is not None and max_distance_km is not None and min_distance_km > max_distance_km:
        raise ValueError(
            f"min_distance_offshore_km ({min_distance_km}) must be <= max_distance_offshore_km ({max_distance_km})."
        )

    filtered = cells.copy()
    filtered["offshore_distance_km"] = compute_distance_to_shapes_km(filtered, shape_paths)
    keep = filtered["offshore_distance_km"].notna()
    if min_distance_km is not None:
        keep &= filtered["offshore_distance_km"] >= min_distance_km
    if max_distance_km is not None:
        keep &= filtered["offshore_distance_km"] <= max_distance_km

    before_cells = len(filtered)
    filtered = filtered[keep].copy()
    LOG.info(
        "applied offshore distance filter min=%s km max=%s km: kept %d/%d cells",
        min_distance_km,
        max_distance_km,
        len(filtered),
        before_cells,
    )
    return filtered


def build_simulation_case_dir(
    simulation_dir: Path,
    network_dir: Path,
    atlite_case_dir: Path | None = None,
) -> Path:
    if atlite_case_dir is not None:
        atlite_label = f"res_{Path(atlite_case_dir).name}"
        base_dir = simulation_dir.parent if simulation_dir.name.startswith("res_") else simulation_dir
        return base_dir / network_dir.parent.name / network_dir.name / atlite_label
    if simulation_dir.name.startswith("res_"):
        return simulation_dir.parent / network_dir.parent.name / network_dir.name / simulation_dir.name
    return simulation_dir / network_dir.parent.name / network_dir.name


def parse_threshold_value(value: Any) -> float | dict[str, float] | None:
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, dict):
        parsed: dict[str, float] = {}
        for raw_key, raw_value in value.items():
            key = str(raw_key or "").strip()
            if not key:
                raise ValueError(f"Threshold mapping contains an empty key: {value!r}")
            try:
                parsed[key] = float(raw_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid threshold value for {key}: {raw_value!r}") from exc
        return parsed

    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass

    if "=" in text:
        parsed_assignments: dict[str, float] = {}
        for item in text.replace(";", ",").split(","):
            part = item.strip()
            if not part:
                continue
            key, sep, raw_value = part.partition("=")
            if not sep:
                parsed_assignments = {}
                break
            key = key.strip()
            if not key:
                raise ValueError(f"Threshold mapping contains an empty key: {text!r}")
            try:
                parsed_assignments[key] = float(raw_value.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid threshold value for {key}: {raw_value.strip()!r}") from exc
        if parsed_assignments:
            return parsed_assignments

    try:
        parsed_yaml = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Could not parse threshold value: {text!r}") from exc

    if isinstance(parsed_yaml, (int, float, dict)) and not isinstance(parsed_yaml, bool):
        return parse_threshold_value(parsed_yaml)
    raise ValueError("Threshold value must be a number or a mapping such as 'pv=0.05,onwind=0.10,offwind=0.15'.")


def format_threshold_value(value: Any) -> str:
    parsed = parse_threshold_value(value)
    if parsed is None:
        return ""
    if isinstance(parsed, dict):
        return ",".join(f"{key}={raw_value:g}" for key, raw_value in parsed.items())
    return f"{parsed:g}"


def read_excluded_countries(path: Path | None) -> set[str]:
    return _clusters.read_excluded_countries(path, normalize=normalize_country_name_or_code)


def map_country_code(country: object, cluster_map: CountryClusterMap) -> str:
    return _clusters.map_country_code(country, cluster_map, normalize=normalize_country_name_or_code)


def load_reduced_buses(path: Path) -> pd.DataFrame:
    buses = pd.read_csv(path, sep=detect_delimiter(path))
    required = {"bus_id", "lat", "lon", "country", "country_label"}
    missing = sorted(required - set(buses.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    buses = buses.copy()
    buses["bus_id"] = buses["bus_id"].astype(str).str.strip()
    buses["country"] = buses["country"].map(normalize_country_code)
    buses["country_label"] = buses["country_label"].astype(str).str.strip()
    return buses


def first_existing_column(frame: pd.DataFrame, candidates: list[str], *, context: str) -> str:
    by_lower = {str(column).strip().lower(): str(column) for column in frame.columns}
    for candidate in candidates:
        match = by_lower.get(candidate.lower())
        if match is not None:
            return match
    raise ValueError(f"Could not find {context} column. Available columns: {list(frame.columns)}")


def load_plants(path: Path) -> pd.DataFrame:
    plants = pd.read_csv(path, sep=detect_delimiter(path), low_memory=False)
    bus_col = first_existing_column(plants, ["bus_id", "assigned_bus", "bus"], context="plant bus")
    country_col = first_existing_column(plants, ["country", "country_code", "Country"], context="plant country")
    fuel_col = first_existing_column(plants, ["Fueltype", "fuel", "carrier"], context="plant fuel")
    technology_col = first_existing_column(plants, ["Technology", "technology"], context="plant technology")
    capacity_col = first_existing_column(plants, ["Capacity", "capacity_mw", "p_nom"], context="plant capacity")
    plants = plants.copy()
    plants["bus_id"] = plants[bus_col].astype(str).str.strip()
    plants["country"] = plants[country_col].map(normalize_country_name_or_code)
    plants["Fueltype"] = plants[fuel_col].astype(str).str.strip()
    plants["Technology"] = plants[technology_col].astype(str).str.strip()
    plants["Capacity"] = pd.to_numeric(plants[capacity_col], errors="coerce").fillna(0.0)
    return plants


def aggregate_current_capacity_by_bus(plants: pd.DataFrame) -> pd.DataFrame:
    outputs: list[pd.DataFrame] = []

    solar = plants[plants["Fueltype"].str.casefold() == "solar"].copy()
    if not solar.empty:
        # Concentrated solar plants run steam turbines and are kept apart from
        # PV. The plant list does not tell rooftop from utility-scale PV, so all
        # other solar sites form the utility-scale PV basis.
        is_csp = solar["Technology"].fillna("").astype(str).str.strip().str.casefold().eq("csp")
        for technology, rows in (("pv", solar[~is_csp]), ("csp", solar[is_csp])):
            if not rows.empty:
                outputs.append(
                    rows.groupby(["bus_id", "country"], as_index=False)["Capacity"].sum().assign(technology=technology)
                )

    wind = plants[plants["Fueltype"].str.casefold() == "wind"].copy()
    if not wind.empty:
        wind["technology"] = wind["Technology"].str.casefold()
        onshore = wind[wind["technology"] == "onshore"]
        offshore = wind[wind["technology"] == "offshore"]
        if not onshore.empty:
            outputs.append(
                onshore.groupby(["bus_id", "country"], as_index=False)["Capacity"].sum().assign(technology="onwind")
            )
        if not offshore.empty:
            outputs.append(
                offshore.groupby(["bus_id", "country"], as_index=False)["Capacity"].sum().assign(technology="offwind")
            )

    if not outputs:
        return pd.DataFrame(columns=["bus_id", "country", "Capacity", "technology"])
    return pd.concat(outputs, ignore_index=True)


def convert_capacity_series_to_mw(series: pd.Series, unit: str) -> pd.Series:
    unit_norm = str(unit or "MW").strip().upper()
    if unit_norm == "MW":
        return series.astype(float)
    if unit_norm == "GW":
        return series.astype(float) * 1000.0
    raise ValueError(f"Unsupported capacity unit: {unit}")


def _make_valid(geoms: gpd.GeoSeries) -> gpd.GeoSeries:
    try:
        from shapely import make_valid as _make_valid_geom
    except Exception:
        _make_valid_geom = None
    if _make_valid_geom is None:
        return geoms.buffer(0)
    return geoms.apply(_make_valid_geom)


def union_shapes(paths: list[Path]) -> object:
    pieces: list[gpd.GeoSeries] = []
    for path in paths:
        gdf = gpd.read_file(path)
        if gdf.empty:
            LOG.warning("empty shape file: %s", path)
            continue
        if gdf.crs is None:
            raise ValueError(f"shapes missing CRS: {path}")
        gdf = gdf.to_crs(WORK_CRS)
        valid = _make_valid(gdf.geometry)
        valid = valid[~valid.is_empty]
        if not valid.empty:
            pieces.append(valid)
    if not pieces:
        raise ValueError("no valid geometries available for union")
    merged = gpd.GeoSeries(pd.concat(pieces, ignore_index=True), crs=WORK_CRS)
    if hasattr(merged, "union_all"):
        return merged.union_all()
    return merged.unary_union


def assign_points_to_polygons(
    points: gpd.GeoDataFrame,
    polygons: gpd.GeoDataFrame,
    polygon_columns: list[str],
) -> gpd.GeoDataFrame:
    polygon_view = polygons[polygon_columns + ["geometry"]].copy()
    joined = gpd.sjoin(points, polygon_view, how="left", predicate="within")
    joined = joined.drop(columns=["index_right"], errors="ignore")

    missing_mask = joined[polygon_columns[0]].isna()
    if missing_mask.any():
        try:
            points_proj = joined.loc[missing_mask, ["geometry"]].to_crs(WORK_CRS)
            polygons_proj = polygon_view.to_crs(WORK_CRS)
            nearest = gpd.sjoin_nearest(
                points_proj,
                polygons_proj,
                how="left",
                distance_col="dist_m",
            )
            nearest = nearest.drop(columns=["index_right", "dist_m"], errors="ignore")
            for column in polygon_columns:
                joined.loc[missing_mask, column] = nearest[column].values
        except Exception:
            points_work = joined.loc[missing_mask, ["geometry"]].to_crs(WORK_CRS)
            polygons_work = polygon_view.to_crs(WORK_CRS)
            for idx, geom in zip(points_work.index, points_work.geometry):
                nearest_idx = polygons_work.distance(geom).idxmin()
                for column in polygon_columns:
                    joined.loc[idx, column] = polygons.iloc[nearest_idx][column]

    return joined


def assign_polygons_to_points(
    polygons: gpd.GeoDataFrame,
    points: gpd.GeoDataFrame,
    point_columns: list[str],
) -> gpd.GeoDataFrame:
    polygon_view = polygons.copy()
    point_view = points[point_columns + ["geometry"]].copy()
    try:
        joined = gpd.sjoin_nearest(
            polygon_view.to_crs(WORK_CRS),
            point_view.to_crs(WORK_CRS),
            how="left",
            distance_col="dist_m",
        )
        joined = joined.drop(columns=["index_right", "dist_m"], errors="ignore")
        joined = joined.to_crs(polygons.crs)
        return joined
    except Exception:
        polygons_work = polygon_view.to_crs(WORK_CRS)
        points_work = point_view.to_crs(WORK_CRS)
        for idx, geom in zip(polygons_work.index, polygons_work.geometry):
            nearest_idx = points_work.distance(geom).idxmin()
            for column in point_columns:
                polygon_view.loc[idx, column] = point_view.loc[nearest_idx, column]
        return polygon_view


def build_onshore_voronoi(buses: pd.DataFrame, mask_shapes: list[Path]) -> gpd.GeoDataFrame:
    required = {"bus_id", "lat", "lon", "country"}
    missing = sorted(required - set(buses.columns))
    if missing:
        raise ValueError(f"Buses DataFrame is missing required columns: {missing}")

    points = gpd.GeoDataFrame(
        buses[["bus_id", "lat", "lon", "country"]].copy(),
        geometry=gpd.points_from_xy(buses["lon"], buses["lat"]),
        crs=SRC_CRS,
    ).to_crs(WORK_CRS)

    mask_union = union_shapes(mask_shapes)
    within = points.geometry.intersects(mask_union)
    points = points.loc[within].reset_index(drop=True)
    if points.empty:
        raise ValueError("no buses intersect the onshore mask")
    # Co-located seeds share one Voronoi region, and the nearest-point join below
    # would then hand that region (and every cell in it) to each of them.
    colocated = points.loc[points[["lat", "lon"]].duplicated(keep=False), "bus_id"].astype(str)
    if not colocated.empty:
        raise ValueError(
            "Onshore Voronoi seeds must have distinct coordinates; co-located buses: "
            f"{sorted(colocated)}. Pass AC buses only (renewables.res_common.ac_buses)."
        )

    multi = MultiPoint(points.geometry.values)
    vor = voronoi_diagram(multi, envelope=mask_union, edges=False)
    polygons = gpd.GeoDataFrame(geometry=list(vor.geoms), crs=WORK_CRS)
    polygons["geometry"] = polygons.geometry.intersection(mask_union)
    polygons = polygons[~polygons.geometry.is_empty].reset_index(drop=True)

    assigned = assign_polygons_to_points(
        polygons,
        points.rename(columns={"bus_id": "name", "lon": "x", "lat": "y"}),
        ["name", "x", "y", "country"],
    )
    assigned = assigned[["name", "x", "y", "country", "geometry"]].copy()
    return assigned.to_crs(SRC_CRS)


def onshore_voronoi_signature(buses: pd.DataFrame, mask_shapes: list[Path]) -> str:
    """Fingerprint the bus points and mask files that define the onshore Voronoi."""
    points = buses[["bus_id", "country", "lat", "lon"]].astype(
        {"bus_id": str, "country": str, "lat": float, "lon": float}
    )
    points = points.sort_values(["bus_id", "lat", "lon"]).reset_index(drop=True)
    digest = hashlib.sha256(points.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    for path in mask_shapes:
        with Path(path).open("rb") as handle:
            digest.update(hashlib.file_digest(handle, "sha256").digest())
    return digest.hexdigest()


def onshore_voronoi_signature_path(path: Path) -> Path:
    return path.with_suffix(".signature.json")


def onshore_voronoi_is_current(path: Path, signature: str) -> bool:
    """Return whether a generated Voronoi was built from the given network and masks."""
    signature_path = onshore_voronoi_signature_path(path)
    if not path.exists() or not signature_path.exists():
        return False
    try:
        stored = json.loads(signature_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(stored, dict) and stored.get("signature") == signature


def write_onshore_voronoi(path: Path, gdf: gpd.GeoDataFrame, signature: str | None = None) -> None:
    ensure_dir(path.parent)
    signature_path = onshore_voronoi_signature_path(path)
    # The old signature goes first, so an interrupted rewrite is never mistaken
    # for a current Voronoi.
    signature_path.unlink(missing_ok=True)
    gdf.to_file(path, driver="GeoJSON")
    if signature is not None:
        write_json(signature_path, {"signature": signature, "regions": len(gdf)})


def build_bus_lookup(buses: pd.DataFrame) -> pd.DataFrame:
    lookup = buses[["bus_id", "country", "country_label", "lat", "lon"]].copy()
    lookup = lookup.sort_values("bus_id").reset_index(drop=True)
    lookup["bus_index"] = lookup.index.astype(int)
    return lookup[["bus_index", "bus_id", "country", "country_label", "lat", "lon"]]


def normalize_cf_dataarray(cf: xr.DataArray, source: Path) -> xr.DataArray:
    """Return a capacity-factor raster with dimensions ``(time, y, x)``."""
    if set(cf.dims) != {"time", "y", "x"}:
        raise ValueError(f"Unexpected CF dims in {source}: {list(cf.dims)}")
    if tuple(cf.dims) != ("time", "y", "x"):
        cf = cf.transpose("time", "y", "x")
    return cf
