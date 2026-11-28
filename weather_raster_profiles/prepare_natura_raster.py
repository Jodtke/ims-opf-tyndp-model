"""Rasterize the EEA Natura 2000 GeoPackage on an existing reference grid."""

# Method and data references
# - europeanenvironmentagency2025: EEA (2025), Natura 2000; GeoPackage rasterised here.

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import rasterio as rio


LOG = logging.getLogger("prepare_natura_raster")


@dataclass(frozen=True)
class GridSpec:
    width: int
    height: int
    bounds: tuple[float, float, float, float]
    transform: object
    crs: object


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-zip", type=Path, required=True)
    parser.add_argument("--reference-raster", type=Path, required=True)
    parser.add_argument("--output-raster", type=Path, required=True)
    parser.add_argument(
        "--layer",
        help="GeoPackage feature layer; inferred when the archive contains one layer.",
    )
    parser.add_argument(
        "--gdal-rasterize",
        type=Path,
        help="Path to gdal_rasterize; otherwise resolved from PATH or the active environment.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="Parent directory for the temporary GeoPackage extraction.",
    )
    parser.add_argument(
        "--all-touched",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Burn every pixel touched by a protected-area polygon (default: true).",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def find_gdal_rasterize(explicit: Path | None) -> Path:
    if explicit is not None:
        candidate = explicit.expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        return candidate

    executable = shutil.which("gdal_rasterize")
    if executable:
        return Path(executable)

    names = ("gdal_rasterize.exe", "gdal_rasterize")
    directories = (
        Path(sys.prefix) / "Library" / "bin",
        Path(sys.prefix) / "Scripts",
        Path(sys.prefix) / "bin",
    )
    for directory in directories:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        "gdal_rasterize was not found in PATH or the active Python environment"
    )


def find_geopackage_member(archive: zipfile.ZipFile) -> zipfile.ZipInfo:
    members = [
        info
        for info in archive.infolist()
        if not info.is_dir() and Path(info.filename).suffix.casefold() == ".gpkg"
    ]
    if len(members) != 1:
        names = [info.filename for info in members]
        raise ValueError(f"Expected exactly one GeoPackage in the ZIP, found {names}")
    return members[0]


def extract_geopackage(source_zip: Path, destination_dir: Path) -> tuple[Path, str]:
    with zipfile.ZipFile(source_zip) as archive:
        member = find_geopackage_member(archive)
        destination = destination_dir / Path(member.filename).name
        LOG.info(
            "extracting %s (%.2f GiB)",
            member.filename,
            member.file_size / 1024**3,
        )
        with archive.open(member) as source, destination.open("wb") as target:
            shutil.copyfileobj(source, target, length=16 * 1024 * 1024)
    return destination, member.filename


def feature_layers(gpkg_path: Path) -> list[tuple[str, int, str | None, int | None]]:
    query = """
        SELECT g.table_name, g.srs_id, s.organization, s.organization_coordsys_id
        FROM gpkg_geometry_columns AS g
        LEFT JOIN gpkg_spatial_ref_sys AS s ON s.srs_id = g.srs_id
        ORDER BY g.table_name
    """
    with sqlite3.connect(str(gpkg_path)) as connection:
        rows = connection.execute(query).fetchall()
    return [
        (
            str(table_name),
            int(srs_id),
            None if organization is None else str(organization),
            None if organization_id is None else int(organization_id),
        )
        for table_name, srs_id, organization, organization_id in rows
    ]


def select_layer(
    gpkg_path: Path,
    requested_layer: str | None,
    reference_epsg: int | None,
) -> str:
    layers = feature_layers(gpkg_path)
    if requested_layer is None:
        if len(layers) != 1:
            raise ValueError(
                "The GeoPackage layer cannot be inferred; choose one of "
                f"{[row[0] for row in layers]} with --layer"
            )
        selected = layers[0]
    else:
        matches = [row for row in layers if row[0] == requested_layer]
        if len(matches) != 1:
            raise ValueError(
                f"Layer {requested_layer!r} not found; available layers: "
                f"{[row[0] for row in layers]}"
            )
        selected = matches[0]

    layer_name, srs_id, organization, organization_id = selected
    vector_epsg = (
        organization_id
        if organization is not None and organization.casefold() == "epsg"
        else srs_id
    )
    if reference_epsg is not None and vector_epsg != reference_epsg:
        raise ValueError(
            f"Vector layer {layer_name!r} uses EPSG:{vector_epsg}; "
            f"the reference raster uses EPSG:{reference_epsg}"
        )
    return layer_name


def load_grid_spec(reference_raster: Path) -> GridSpec:
    with rio.open(reference_raster) as source:
        if source.crs is None:
            raise ValueError(f"Reference raster has no CRS: {reference_raster}")
        if source.transform.b != 0.0 or source.transform.d != 0.0:
            raise ValueError("Rotated reference rasters are not supported")
        return GridSpec(
            width=source.width,
            height=source.height,
            bounds=tuple(source.bounds),
            transform=source.transform,
            crs=source.crs,
        )


def validate_output(path: Path, grid: GridSpec) -> None:
    with rio.open(path) as source:
        problems: list[str] = []
        if source.count != 1:
            problems.append(f"band count {source.count}")
        if source.width != grid.width or source.height != grid.height:
            problems.append(f"shape {(source.height, source.width)}")
        if source.crs != grid.crs:
            problems.append(f"CRS {source.crs}")
        if not source.transform.almost_equals(grid.transform):
            problems.append(f"transform {source.transform}")
        if source.dtypes != ("uint8",):
            problems.append(f"dtype {source.dtypes}")
        if source.nodata != 0:
            problems.append(f"nodata {source.nodata}")
        sample = source.read(
            1,
            out_shape=(min(source.height, 2048), min(source.width, 2048)),
            resampling=rio.enums.Resampling.nearest,
        )
        if int(sample.min()) < 0 or int(sample.max()) > 1:
            problems.append("values outside the binary 0/1 range")
        if problems:
            raise ValueError(f"Invalid Natura raster {path}: {', '.join(problems)}")


def rasterize(
    source_zip: Path,
    reference_raster: Path,
    output_raster: Path,
    *,
    requested_layer: str | None,
    gdal_rasterize: Path,
    work_dir: Path | None,
    all_touched: bool,
    overwrite: bool,
) -> None:
    source_zip = source_zip.expanduser().resolve()
    reference_raster = reference_raster.expanduser().resolve()
    output_raster = output_raster.expanduser().resolve()
    for source in (source_zip, reference_raster):
        if not source.is_file():
            raise FileNotFoundError(source)
    if output_raster == reference_raster:
        raise ValueError("Output and reference raster must be different files")

    grid = load_grid_spec(reference_raster)
    if output_raster.exists() and not overwrite:
        validate_output(output_raster, grid)
        LOG.info("keeping valid existing output %s", output_raster)
        return

    output_raster.parent.mkdir(parents=True, exist_ok=True)
    temporary_raster = output_raster.with_name(output_raster.stem + ".tmp.tif")
    if temporary_raster.exists():
        temporary_raster.unlink()

    temporary_parent = None
    if work_dir is not None:
        temporary_parent = work_dir.expanduser().resolve()
        temporary_parent.mkdir(parents=True, exist_ok=True)

    try:
        with tempfile.TemporaryDirectory(
            prefix="natura2000_",
            dir=temporary_parent,
            ignore_cleanup_errors=True,
        ) as temporary_dir:
            gpkg_path, source_member = extract_geopackage(
                source_zip,
                Path(temporary_dir),
            )
            layer = select_layer(gpkg_path, requested_layer, grid.crs.to_epsg())
            LOG.info("rasterizing layer %s on the reference grid", layer)

            left, bottom, right, top = grid.bounds
            crs_argument = (
                f"EPSG:{grid.crs.to_epsg()}"
                if grid.crs.to_epsg() is not None
                else grid.crs.to_wkt()
            )
            command = [
                str(gdal_rasterize),
                "-l",
                layer,
                "-burn",
                "1",
                "-ot",
                "Byte",
                "-init",
                "0",
                "-a_nodata",
                "0",
                "-te",
                str(left),
                str(bottom),
                str(right),
                str(top),
                "-ts",
                str(grid.width),
                str(grid.height),
                "-a_srs",
                crs_argument,
                "-co",
                "TILED=YES",
                "-co",
                "BLOCKXSIZE=512",
                "-co",
                "BLOCKYSIZE=512",
                "-co",
                "COMPRESS=LZW",
                "-co",
                "PREDICTOR=2",
                "-co",
                "BIGTIFF=YES",
                "-co",
                "SPARSE_OK=TRUE",
                "-co",
                "NUM_THREADS=ALL_CPUS",
            ]
            if all_touched:
                command.append("-at")
            command.extend([str(gpkg_path), str(temporary_raster)])
            subprocess.run(command, check=True)

            with rio.open(temporary_raster, "r+") as target:
                target.update_tags(
                    source_zip=source_zip.name,
                    source_member=source_member,
                    source_layer=layer,
                    reference_raster=reference_raster.name,
                    all_touched=str(all_touched).lower(),
                )

        remaining_temp_dir = Path(temporary_dir)
        for attempt in range(5):
            if not remaining_temp_dir.exists():
                break
            try:
                shutil.rmtree(remaining_temp_dir)
            except OSError:
                if attempt < 4:
                    time.sleep(1.0)
        if remaining_temp_dir.exists():
            LOG.warning(
                "temporary directory is still locked and must be removed later: %s",
                remaining_temp_dir,
            )

        validate_output(temporary_raster, grid)
        os.replace(temporary_raster, output_raster)
        LOG.info("wrote %s", output_raster)
    finally:
        if temporary_raster.exists():
            temporary_raster.unlink()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rasterize(
        args.source_zip,
        args.reference_raster,
        args.output_raster,
        requested_layer=args.layer,
        gdal_rasterize=find_gdal_rasterize(args.gdal_rasterize),
        work_dir=args.work_dir,
        all_touched=args.all_touched,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
