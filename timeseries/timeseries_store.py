"""Small reader helpers for the partitioned OPF time-series store."""

from __future__ import annotations

import hashlib
import base64
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def _partition_spec(path: Path | str) -> tuple[Path, dict]:
    """Resolve a legacy partition name in a compact store.

    The manifest is the format boundary: one flat Parquet file holds all weather
    years of a data family. The private selector is never returned as a bus or
    technology column. Unconverted OPF stores remain readable as before.
    """
    path = Path(path)
    if path.is_file():
        return path, {}
    for root in path.parents:
        manifest = root / "manifest.json"
        if not manifest.is_file():
            continue
        data = json.loads(manifest.read_text(encoding="utf-8-sig"))
        entry = data.get("compact_partitions", {}).get(path.relative_to(root).as_posix())
        if entry is None:
            continue
        physical = root / entry["file"]
        if not physical.resolve().is_relative_to(root.resolve()):
            raise ValueError("Compact time-series path escapes its store")
        return physical, entry
    return path, {}


def parquet_source(path: Path | str) -> tuple[Path, list]:
    source, entry = _partition_spec(path)
    return source, [("_weather_year", "==", entry["weather_year"])] if "weather_year" in entry else []


def partition_metadata(path: Path | str) -> dict[bytes, bytes]:
    """Preserve per-weather provenance such as PECD calendar imputation tags."""
    source, entry = _partition_spec(path)
    if entry:
        return {base64.b64decode(k): base64.b64decode(v) for k, v in entry.get("schema_metadata", {}).items()}
    return pq.ParquetFile(source).schema_arrow.metadata or {}


def read_parquet_partition(path: Path | str, *, columns=None, filters=None) -> pd.DataFrame:
    """Read exactly one logical partition, preserving original column order/types."""
    source, selectors = parquet_source(path)
    options = {}
    if columns is not None:
        options["columns"] = columns
    if selectors or filters:
        options["filters"] = [*selectors, *(filters or [])]
    frame = pd.read_parquet(source, **options)
    return frame.drop(columns="_weather_year", errors="ignore")


def partition_rows(path: Path | str) -> int:
    source, selectors = parquet_source(path)
    if not selectors:
        return pq.ParquetFile(source).metadata.num_rows
    # Reading only the selector lets Arrow skip every other weather-year group.
    return len(pd.read_parquet(source, columns=["_weather_year"], filters=selectors))


def compact_timeseries_store(root: Path | str, *, destination_root: Path | str | None = None,
                             remove_sources: bool = False) -> list[dict]:
    """Consolidate partitions losslessly; return verified originals for cleanup.

    Stream one weather year at a time, then compare every row, column, dtype and
    null against the original before publishing the manifest. This function
    by default retains the original tree: the caller removes it only after
    downstream readers and pinned source certificates have been updated.
    A second call with no new partitions is a no-op.
    """
    root = Path(root)
    destination_root = Path(destination_root) if destination_root is not None else root
    destination_root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    groups = {}
    for category in ("hourly", "weekly", "metadata"):
        for path in sorted((root / category).rglob("*.parquet")):
            relative = path.relative_to(root)
            key = tuple(part for part in relative.parts if not part.startswith("weather_year="))
            groups.setdefault(key, []).append(path)
    if not groups:
        return []
    entries = dict(manifest.get("compact_partitions", {}))
    # Partial regeneration must retain the other weather years in an existing
    # family, including years that no longer have an individual physical file.
    for name in entries:
        path = root / name
        key = tuple(part for part in Path(name).parts if not part.startswith("weather_year="))
        if path not in groups.setdefault(key, []):
            groups[key].append(path)
    verified = []
    used_names = {}
    for key, paths in groups.items():
        # One store can contain two planning years, but not silently two grids
        # under one filename. Keep a short case discriminator when necessary.
        labels = [part.split("=", 1)[-1] for part in key if not part.startswith("network_case=")]
        if labels[-1] == "data.parquet":
            labels.pop()
        else:
            labels[-1] = Path(labels[-1]).stem
        name = "_".join(labels) + ".parquet"
        if name in used_names and used_names[name] != key:
            name = Path(name).stem + "_" + hashlib.sha256("/".join(key).encode()).hexdigest()[:8] + ".parquet"
        used_names[name] = key
        destination = destination_root / name
        temporary = destination_root / ("." + name + ".tmp")
        writer = None
        local = []
        try:
            for path in sorted(paths):
                table = (pq.ParquetFile(path).read() if path.is_file()
                         else pa.Table.from_pandas(read_parquet_partition(path), preserve_index=False))
                original_metadata = partition_metadata(path)
                if "_weather_year" in table.column_names:
                    raise ValueError(f"Reserved compact-store column in {path}")
                weather = next((int(p.split("=", 1)[1]) for p in path.parts if p.startswith("weather_year=")), None)
                if weather is not None:
                    table = table.append_column("_weather_year", pa.array([weather] * table.num_rows, type=pa.int32()))
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                if not table.schema.equals(writer.schema, check_metadata=False):
                    raise ValueError(f"Different schemas within time-series family: {path}")
                writer.write_table(table)
                entry = {"file": name}
                custom_metadata = {base64.b64encode(k).decode(): base64.b64encode(v).decode()
                                   for k, v in original_metadata.items() if k != b"pandas"}
                if custom_metadata:
                    entry["schema_metadata"] = custom_metadata
                if weather is not None:
                    entry["weather_year"] = weather
                local.append((path, entry))
            writer.close()
            writer = None
            for path, entry in local:
                selectors = [("_weather_year", "==", entry["weather_year"])] if "weather_year" in entry else None
                new = pd.read_parquet(temporary, filters=selectors).drop(columns="_weather_year", errors="ignore")
                pd.testing.assert_frame_equal(read_parquet_partition(path), new.reset_index(drop=True), check_exact=True)
            source_hashes, originals = {}, {}
            for path, _ in local:
                physical = parquet_source(path)[0]
                if physical not in source_hashes:
                    source_hashes[physical] = _sha256(physical)
                originals[path] = source_hashes[physical]
            os.replace(temporary, destination)
            digest = _sha256(destination)
            for path, entry in local:
                entries[path.relative_to(root).as_posix()] = entry
                verified.append({"from": str(path), "to": str(destination),
                                 "old_sha256": originals[path], "new_sha256": digest})
        finally:
            if writer is not None:
                writer.close()
    manifest["compact_partitions"] = entries
    manifest["storage_format"] = "compact_parquet_v1"
    manifest["output_root"] = str(root)
    manifest["target_years"] = sorted({int(part.split("=", 1)[1]) for name in entries
                                      for part in Path(name).parts if part.startswith("target_year=")})
    for family, info in manifest.get("datasets", {}).items():
        selected = {key: item for key, item in entries.items() if key.startswith(family.rstrip("/") + "/")}
        names = sorted({item["file"] for item in selected.values()})
        physical = [destination_root / name for name in names]
        tree = hashlib.sha256()
        hashes = {Path(row["to"]).name: row["new_sha256"] for row in verified}
        for path in physical:
            tree.update(path.name.encode())
            tree.update(bytes.fromhex(hashes.get(path.name) or _sha256(path)))
        info.update(root=str(root), partitions=len(selected), physical_files=names,
                    rows=sum(pq.ParquetFile(path).metadata.num_rows for path in physical),
                    bytes=sum(path.stat().st_size for path in physical), sha256_tree=tree.hexdigest())
    manifest_path = destination_root / "manifest.json"
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, manifest_path)
    if remove_sources:
        if destination_root.resolve() != root.resolve():
            raise ValueError("Automatic cleanup requires in-place compaction")
        # Remove only the exact Parquet inputs that passed the comparison.
        # Unrelated notes/manifests/temp files are never recursively deleted.
        for record in verified:
            path = Path(record["from"])
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Compacted source escapes its store")
            if path.is_file():
                path.unlink()
        for category in ("hourly", "weekly", "metadata"):
            directory = root / category
            for path in sorted([*directory.rglob("*"), directory], key=lambda p: len(p.parts), reverse=True):
                if path.is_dir():
                    try:
                        path.rmdir()
                    except OSError:
                        pass  # Contains an unrelated file; retain it.
    return verified


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

# Partition paths must stay below the classic 260-character Windows limit.
MAX_TECHNOLOGY_PARTITION_LENGTH = 32


def technology_partition(value: str) -> str:
    """Return the ``technology=`` folder name for a technology label.

    Lower-casing and replacing every other character run by ``_`` matches the
    folder names the OPF readers derive from RES labels. Only labels longer
    than :data:`MAX_TECHNOLOGY_PARTITION_LENGTH` get a short hash suffix.
    """

    slug = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")
    if len(slug) > MAX_TECHNOLOGY_PARTITION_LENGTH:
        digest = hashlib.sha1(slug.encode("utf-8")).hexdigest()[:8]
        slug = f"{slug[: MAX_TECHNOLOGY_PARTITION_LENGTH - 9].rstrip('_')}_{digest}"
    return slug or "unknown"


def hourly_partition_path(
    root: Path | str,
    dataset: str,
    *,
    target_year: int,
    weather_year: int | None = None,
    network_case: str | None = None,
    technology: str | None = None,
) -> Path:
    path = Path(root) / "hourly" / dataset / f"target_year={int(target_year)}"
    if network_case is not None:
        path /= f"network_case={network_case}"
    if technology is not None:
        path /= f"technology={technology_partition(technology)}"
    if weather_year is not None:
        path /= f"weather_year={int(weather_year)}"
    return path / "data.parquet"


def load_hourly_matrix(
    root: Path | str,
    dataset: str,
    *,
    target_year: int,
    weather_year: int | None = None,
    network_case: str | None = None,
    technology: str | None = None,
    buses: list[str] | None = None,
) -> pd.DataFrame:
    """Load one exact hourly partition.

    Bus-level datasets use a wide matrix with ``timestamp`` and ``timestep``
    followed by one column per bus. H2 is stored long and therefore does not
    accept ``network_case``, ``technology``, or ``buses``.
    """

    path = hourly_partition_path(
        root,
        dataset,
        target_year=target_year,
        weather_year=weather_year,
        network_case=network_case,
        technology=technology,
    )
    columns = None if buses is None else ["timestamp", "timestep", *buses]
    return read_parquet_partition(path, columns=columns)


def load_dsr_band_availability(
    root: Path | str,
    *,
    target_year: int,
    source_band_uids: list[str] | None = None,
) -> pd.DataFrame:
    """Load hourly DSR factors for selected TYNDP source price bands."""

    return load_hourly_matrix(
        root,
        "dsr_band_availability",
        target_year=target_year,
        buses=source_band_uids,
    )


def load_dsr_units(
    root: Path | str,
    *,
    target_year: int,
    network_case: str,
    buses: list[str] | None = None,
    source_band_uids: list[str] | None = None,
) -> pd.DataFrame:
    """Load positive-capacity bus-price-band units for one reduced network."""

    path = (
        Path(root)
        / "metadata"
        / "dsr_units"
        / f"target_year={int(target_year)}"
        / f"network_case={network_case}"
        / "data.parquet"
    )
    frame = read_parquet_partition(path)
    if buses is not None:
        frame = frame[frame["bus_id"].astype(str).isin({str(value) for value in buses})]
    if source_band_uids is not None:
        frame = frame[frame["source_band_uid"].astype(str).isin({str(value) for value in source_band_uids})]
    return frame.reset_index(drop=True)


def load_dsr_price_bands(root: Path | str, *, target_year: int) -> pd.DataFrame:
    path = Path(root) / "metadata" / "dsr_price_bands" / f"target_year={int(target_year)}" / "data.parquet"
    return read_parquet_partition(path)


def materialize_dsr_unit_matrix(
    root: Path | str,
    *,
    target_year: int,
    network_case: str,
    buses: list[str] | None = None,
    source_band_uids: list[str] | None = None,
    value: str = "available_capacity_mw",
) -> pd.DataFrame:
    """Build a wide 8,760-row matrix with one column per selected DSR unit.

    ``value`` can be ``available_capacity_mw`` or ``availability_factor``.
    Static prices and installed capacities remain available through
    :func:`load_dsr_units`.
    """

    if value not in {"available_capacity_mw", "availability_factor"}:
        raise ValueError("value must be 'available_capacity_mw' or 'availability_factor'")
    units = load_dsr_units(
        root,
        target_year=target_year,
        network_case=network_case,
        buses=buses,
        source_band_uids=source_band_uids,
    )
    if units.empty:
        raise ValueError("No DSR units matched the requested filters")
    unit_ids = units["unit_id"].astype(str).tolist()
    if len(unit_ids) != len(set(unit_ids)):
        raise ValueError("DSR unit_id values must be unique")
    bands = sorted(units["source_band_uid"].astype(str).unique().tolist())
    availability = load_dsr_band_availability(
        root,
        target_year=target_year,
        source_band_uids=bands,
    )
    band_index = {band: index for index, band in enumerate(bands)}
    unit_band_indices = units["source_band_uid"].astype(str).map(band_index).to_numpy(np.int64)
    values = availability[bands].to_numpy(np.float64)[:, unit_band_indices]
    if value == "available_capacity_mw":
        installed = pd.to_numeric(units["installed_capacity_mw"], errors="raise").to_numpy(np.float64)
        values = values * installed[None, :]
    return pd.concat(
        [
            availability[["timestamp", "timestep"]].reset_index(drop=True),
            pd.DataFrame(values, columns=unit_ids),
        ],
        axis=1,
    )
