"""Allocate TYNDP demand-side-response capacities to reduced-grid buses.

DSR is linked to demand rather than to plant locations. The module therefore
uses the static load shares from the load disaggregation as the spatial basis
for the installed DSR capacity. Price-band structure is preserved at the
national level and copied to the bus level after scaling, so that downstream
optimisation can retain the TYNDP flexibility cost structure.

Availability is written weekly by default (``availability_resolution: weekly``):
the weekly mean of the hourly band availability, capacity-weighted over the
price bands of each bus. ``availability_resolution: hourly`` instead streams the
hourly band availability to the buses.

TYNDP reports some price bands once per climate year (``DE00`` bands for 1995,
2008 and 2009). Such climate-year variants are one installed capacity: they are
merged into a single band whose availability is the mean over the variants
(:func:`merge_climate_variants`).
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from grid.pipeline_config import load_yaml_like as load_yaml_config
from tyndp_common import load_shares as _load_shares
from tyndp_common.constants import TYNDP_SCENARIO, scenario_mask
from tyndp_common.countries import normalize_model_country as norm_country
from tyndp_common.fileio import detect_delimiter, join_unique, read_csv_auto, write_csv, write_json
from tyndp_common.market_nodes import map_source_to_model_country
from tyndp_common.settings import PROJECT_ROOT, RAW_DATA_ROOT
from tyndp_common.sources import (
    allocate_rows_to_country_buses,
    prepare_corsica_target_year,
    unspecified_corsica_scenario,
)
from tyndp_common.weeks import add_week_metadata, week_from_timestep
from tyndp_common.years import infer_target_year, validate_tyndp_target_year

LOG = logging.getLogger(__name__)
DEFAULT_PROJECT_ROOT = PROJECT_ROOT
DEFAULT_DSR_INPUT_DIR = RAW_DATA_ROOT / "dsr" / "tyndp2024"
DEFAULT_SCENARIO = TYNDP_SCENARIO
# Band attributes that climate-year variants of one price band share.
VARIANT_KEY_COLUMNS = (
    "country",
    "market_node",
    "year",
    "scenario",
    "band_label",
    "price_eur_mwh",
    "activation_hours",
    "installed_capacity_mw",
    "units",
)


def resolve_path(value: Any, base_dir: Path | None = None) -> Path | None:
    if value in (None, ""):
        return None
    text = str(value)
    if base_dir is not None:
        text = text.format(project_root=str(base_dir))
    path = Path(text)
    if path.is_absolute():
        return path
    return (base_dir or Path.cwd()) / path


def load_load_shares(path: Path) -> pd.DataFrame:
    """Load shares of the load-bearing buses only."""
    return _load_shares.load_load_shares(path, normalize=norm_country, positive_only=True)


def source_country_mapping_from_load_shares(path: Path) -> dict[str, str]:
    """Map TYNDP source countries to model countries (see ``tyndp_common.load_shares``)."""
    return _load_shares.source_country_mapping_from_load_shares(path, normalize=norm_country)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Disaggregate TYNDP 2024 DSR price bands to reduced-grid buses.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--network-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--target-year", type=int, default=None)
    parser.add_argument("--scenario", default=None)
    parser.add_argument("--countries", nargs="*", default=None)
    parser.add_argument("--dsr-input-dir", type=Path, default=None)
    parser.add_argument("--price-bands-csv", type=Path, default=None)
    parser.add_argument("--availability-csv", type=Path, default=None)
    parser.add_argument("--load-shares-csv", type=Path, default=None)
    parser.add_argument("--availability-resolution", choices=["weekly", "hourly"], default=None)
    parser.add_argument("--skip-timeseries", action="store_true")
    parser.add_argument("--chunksize", type=int, default=250_000)
    return parser.parse_args()


def default_settings() -> dict[str, Any]:
    return {
        "project_root": str(DEFAULT_PROJECT_ROOT),
        "network_dir": None,
        "output_dir": None,
        "target_year": None,
        "scenario": DEFAULT_SCENARIO,
        "countries": None,
        "dsr_input_dir": str(DEFAULT_DSR_INPUT_DIR),
        "price_bands_csv": None,
        "availability_csv": None,
        "load_shares_csv": None,
        "availability_resolution": "weekly",
        "skip_timeseries": False,
        "chunksize": 250_000,
    }


def default_output_dir(project_root: Path, network_dir: Path | None, target_year: int) -> Path:
    if network_dir is None:
        return ROOT_DIR / "dsr" / f"target_year_{target_year}" / "dsr_disaggregation"
    return project_root / "dsr" / network_dir.parent.name / network_dir.name


def resolve_settings(args: argparse.Namespace) -> dict[str, Any]:
    settings = default_settings()
    config_dir = None
    if args.config is not None:
        config_path = resolve_path(args.config, Path.cwd())
        assert config_path is not None
        settings.update(load_yaml_config(config_path))
        config_dir = config_path.parent

    for key, value in {
        "project_root": args.project_root,
        "network_dir": args.network_dir,
        "output_dir": args.output_dir,
        "target_year": args.target_year,
        "scenario": args.scenario,
        "countries": args.countries,
        "dsr_input_dir": args.dsr_input_dir,
        "price_bands_csv": args.price_bands_csv,
        "availability_csv": args.availability_csv,
        "load_shares_csv": args.load_shares_csv,
        "availability_resolution": args.availability_resolution,
        "skip_timeseries": args.skip_timeseries if args.skip_timeseries else None,
        "chunksize": args.chunksize,
    }.items():
        if value is not None:
            settings[key] = value

    project_root = resolve_path(settings.get("project_root"), config_dir) or DEFAULT_PROJECT_ROOT
    network_dir = resolve_path(settings.get("network_dir"), project_root)
    target_year = validate_tyndp_target_year(
        infer_target_year(network_dir, settings.get("target_year") or None, required=True)
    )
    dsr_input_dir = resolve_path(settings.get("dsr_input_dir"), project_root) or DEFAULT_DSR_INPUT_DIR

    settings["project_root"] = project_root
    settings["network_dir"] = network_dir
    settings["target_year"] = target_year
    settings["dsr_input_dir"] = dsr_input_dir
    settings["price_bands_csv"] = (
        resolve_path(settings.get("price_bands_csv"), dsr_input_dir)
        or dsr_input_dir / f"dsr_price_bands_{target_year}_tyndp2024.csv"
    )
    settings["availability_csv"] = (
        resolve_path(settings.get("availability_csv"), dsr_input_dir)
        or dsr_input_dir / f"dsr_available_capacity_{target_year}_tyndp2024.csv"
    )
    settings["load_shares_csv"] = resolve_path(settings.get("load_shares_csv"), project_root)
    settings["output_dir"] = resolve_path(settings.get("output_dir"), project_root) or default_output_dir(
        project_root, network_dir, target_year
    )
    availability_resolution = str(settings.get("availability_resolution") or "weekly").strip().lower()
    if availability_resolution not in {"weekly", "hourly"}:
        raise ValueError("availability_resolution must be either 'weekly' or 'hourly'.")
    settings["availability_resolution"] = availability_resolution
    return settings


def merge_climate_variants(bands: pd.DataFrame) -> pd.DataFrame:
    """Merge price bands that differ only in their climate-year range.

    The merged band keeps the first band ID, counts its installed capacity once
    and spans all climate years; ``climate_variant_band_ids`` lists the merged
    source bands (``pb014|pb015|pb016``) whose availability is averaged.
    """
    out = bands.copy()
    out["climate_variant_band_ids"] = out["band_id"].astype(str)
    out["n_climate_variants"] = 1
    climate = ["climate_year_start", "climate_year_end"]
    if out.empty or not set(climate).issubset(out.columns):
        return out
    keys = [column for column in VARIANT_KEY_COLUMNS if column in out.columns]
    keep = pd.Series(True, index=out.index)
    for _, group in out.groupby(keys, dropna=False, sort=False):
        ranges = group[climate]
        if len(group) < 2 or bool(ranges.isna().any(axis=None)) or bool(ranges.duplicated().any()):
            continue
        group = group.sort_values("band_id")
        first = group.index[0]
        out.loc[first, "climate_year_start"] = ranges["climate_year_start"].min()
        out.loc[first, "climate_year_end"] = ranges["climate_year_end"].max()
        out.loc[first, "climate_variant_band_ids"] = "|".join(group["band_id"].astype(str))
        out.loc[first, "n_climate_variants"] = len(group)
        keep.loc[group.index[1:]] = False
        LOG.info(
            "merged %s climate-year variants of %s %s into one DSR band",
            len(group),
            group["market_node"].iloc[0],
            group["band_label"].iloc[0] if "band_label" in group else group["band_id"].iloc[0],
        )
    return out[keep].reset_index(drop=True)


def climate_variant_members(bands: pd.DataFrame) -> dict[str, str]:
    """Map each source band UID (``market_node|band_id``) to its merged band UID."""
    members: dict[str, str] = {}
    variants = bands.get("climate_variant_band_ids", bands["band_id"])
    for market_node, band_id, band_ids in zip(bands["market_node"], bands["band_id"], variants, strict=True):
        merged = f"{market_node}|{band_id}"
        for member in str(band_ids).split("|"):
            members[f"{market_node}|{member}"] = merged
    return members


def load_price_bands(
    settings: Mapping[str, Any], load_shares: pd.DataFrame, country_map: Mapping[str, str]
) -> pd.DataFrame:
    path = Path(settings["price_bands_csv"])
    if not path.exists():
        raise FileNotFoundError(f"Missing DSR price-band file: {path}")
    bands = read_csv_auto(path)
    bands = prepare_corsica_target_year(bands, int(settings["target_year"]), "year", path)
    bands = map_source_to_model_country(bands, country_map)
    bands["year"] = pd.to_numeric(bands["year"], errors="coerce").astype("Int64")
    bands = bands[bands["year"].eq(int(settings["target_year"]))].copy()
    if "scenario" in bands.columns:
        requested = str(settings.get("scenario") or "").strip()
        matches = scenario_mask(bands["scenario"], requested)
        if requested and matches.any():
            bands = bands[matches | unspecified_corsica_scenario(bands)].copy()
    countries = settings.get("countries") or sorted(load_shares["country"].unique().tolist())
    countries = [norm_country(country) for country in countries]
    bands = bands[bands["country"].isin(set(countries))].copy()
    for column in ["installed_capacity_mw", "units", "activation_hours", "price_eur_mwh"]:
        if column in bands.columns:
            bands[column] = pd.to_numeric(bands[column], errors="coerce").fillna(0.0)
    bands = merge_climate_variants(bands)
    bands["source_band_uid"] = bands["market_node"].astype(str) + "|" + bands["band_id"].astype(str)
    return bands.sort_values(["country", "market_node", "band_id"]).reset_index(drop=True)


def build_bus_price_bands(bands: pd.DataFrame, load_shares: pd.DataFrame) -> pd.DataFrame:
    bus = allocate_rows_to_country_buses(bands, country_bus_shares=load_shares)
    bus["capacity_share"] = bus["allocation_share"]
    # Price bands stay intact; only their capacity is split spatially. This keeps
    # the economic merit order from the TYNDP DSR data unchanged.
    bus["source_installed_capacity_mw"] = pd.to_numeric(bus["installed_capacity_mw"], errors="coerce").fillna(0.0)
    bus["installed_capacity_mw"] = bus["source_installed_capacity_mw"] * bus["capacity_share"]
    if "units" in bus.columns:
        bus["source_units"] = pd.to_numeric(bus["units"], errors="coerce").fillna(0.0)
        bus["units"] = bus["source_units"] * bus["capacity_share"]
    bus["technology"] = "dsr"
    bus["unit_id"] = [
        f"dsr|{row.country}|{row.bus_id}|{row.market_node}|{row.band_id}"
        for row in bus[["country", "bus_id", "market_node", "band_id"]].itertuples(index=False)
    ]
    keep = [
        column
        for column in [
            "year",
            "scenario",
            "country",
            "source_country",
            "market_node",
            "bus_id",
            "source_band_uid",
            "band_id",
            "band_label",
            "price_eur_mwh",
            "activation_hours",
            "climate_year_start",
            "climate_year_end",
            "climate_variant_band_ids",
            "n_climate_variants",
            "capacity_share",
            "installed_capacity_mw",
            "source_installed_capacity_mw",
            "units",
            "source_units",
            "technology",
            "unit_id",
        ]
        if column in bus.columns
    ]
    return bus[keep].sort_values(["country", "bus_id", "market_node", "band_id"]).reset_index(drop=True)


def mean_over_climate_variants(rows: pd.DataFrame) -> pd.DataFrame:
    """Average hourly availability rows of merged climate-year variants per band and timestep."""
    values = ["available_capacity_mw", "availability_factor"]
    keys = ["source_band_uid", "timestep"]
    first = rows.drop(columns=values).groupby(keys, as_index=False, sort=False).first()
    means = rows.groupby(keys, as_index=False, sort=False)[values].mean()
    out = first.merge(means, on=keys, how="left")
    out["band_id"] = out["source_band_uid"].str.split("|", n=1).str[1]
    return out


def write_hourly_timeseries(
    settings: Mapping[str, Any],
    load_shares: pd.DataFrame,
    country_map: Mapping[str, str],
    output_path: Path,
    members: Mapping[str, str],
) -> int:
    source_path = Path(settings["availability_csv"])
    if not source_path.exists():
        LOG.warning("Skipping DSR time-series disaggregation; missing %s", source_path)
        return 0
    countries = set(
        norm_country(country) for country in (settings.get("countries") or load_shares["country"].unique().tolist())
    )
    variant_counts = pd.Series(list(members.values()), dtype=object).value_counts()
    merged_bands = set(variant_counts[variant_counts > 1].index)
    delimiter = detect_delimiter(source_path)
    wrote_header = False
    total_rows = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    variant_rows: list[pd.DataFrame] = []

    def write_rows(chunk: pd.DataFrame) -> None:
        nonlocal wrote_header, total_rows
        chunk["source_available_capacity_mw"] = chunk["available_capacity_mw"]
        chunk["source_installed_capacity_mw"] = chunk["installed_capacity_mw"]
        chunk = allocate_rows_to_country_buses(chunk, country_bus_shares=load_shares)
        if chunk.empty:
            return
        chunk["capacity_share"] = chunk["allocation_share"]
        chunk["available_capacity_mw"] = chunk["source_available_capacity_mw"] * chunk["capacity_share"]
        chunk["installed_capacity_mw"] = chunk["source_installed_capacity_mw"] * chunk["capacity_share"]
        keep = [
            "year",
            "scenario",
            "country",
            "source_country",
            "market_node",
            "bus_id",
            "source_band_uid",
            "band_id",
            "band_label",
            "price_eur_mwh",
            "date",
            "hour",
            "timestep",
            "capacity_share",
            "installed_capacity_mw",
            "available_capacity_mw",
            "availability_factor",
            "source_installed_capacity_mw",
            "source_available_capacity_mw",
        ]
        out = chunk[[column for column in keep if column in chunk.columns]].copy()
        out.to_csv(output_path, mode="a", index=False, sep=";", header=not wrote_header)
        wrote_header = True
        total_rows += len(out)

    # Availability can be large, so the national profiles are streamed and
    # multiplied by load shares chunk by chunk. Rows of merged climate-year
    # variants are collected and averaged once all chunks are read.
    for chunk in pd.read_csv(
        source_path, sep=delimiter, chunksize=int(settings.get("chunksize") or 250_000), low_memory=False
    ):
        chunk = chunk.rename(columns=str.strip)
        chunk = map_source_to_model_country(chunk, country_map)
        chunk["year"] = pd.to_numeric(chunk["year"], errors="coerce").astype("Int64")
        chunk = chunk[chunk["year"].eq(int(settings["target_year"])) & chunk["country"].isin(countries)].copy()
        if chunk.empty:
            continue
        if "scenario" in chunk.columns:
            requested = str(settings.get("scenario") or "").strip()
            matches = scenario_mask(chunk["scenario"], requested)
            if requested and matches.any():
                chunk = chunk[matches | unspecified_corsica_scenario(chunk)].copy()
        if chunk.empty:
            continue
        for column in ["installed_capacity_mw", "available_capacity_mw", "availability_factor", "price_eur_mwh"]:
            if column in chunk.columns:
                chunk[column] = pd.to_numeric(chunk[column], errors="coerce").fillna(0.0)
        raw_uid = chunk["market_node"].astype(str) + "|" + chunk["band_id"].astype(str)
        chunk["source_band_uid"] = raw_uid.map(members).fillna(raw_uid)
        variant = chunk["source_band_uid"].isin(merged_bands)
        if bool(variant.any()):
            variant_rows.append(chunk[variant].copy())
        if not bool(variant.all()):
            write_rows(chunk[~variant].copy())
    if variant_rows:
        write_rows(mean_over_climate_variants(pd.concat(variant_rows, ignore_index=True)))
    return total_rows


def write_weekly_timeseries(settings: Mapping[str, Any], bus_bands: pd.DataFrame, output_path: Path) -> int:
    source_path = Path(settings["availability_csv"])
    if not source_path.exists():
        LOG.warning("Skipping DSR weekly availability; missing %s", source_path)
        return 0

    bus_band = (
        bus_bands.groupby(
            ["country", "bus_id", "market_node", "band_id", "source_band_uid"],
            as_index=False,
            dropna=False,
        )
        .agg(installed_capacity_mw=("installed_capacity_mw", "sum"))
        .query("installed_capacity_mw > 0")
    )
    source_bands = set(bus_band["source_band_uid"].astype(str))
    # Raw climate-year variants count towards their merged band, so the weekly
    # factor is the mean over all hours of all variants.
    members = {raw: merged for raw, merged in climate_variant_members(bus_bands).items() if merged in source_bands}
    weekly_columns = [
        "ref_year",
        "country",
        "bus",
        "bus_id",
        "temporal_resolution",
        "week",
        "period_start_date",
        "period_end_date",
        "hours_in_period",
        "installed_capacity_mw",
        "availability_factor",
        "available_capacity_mw",
        "n_price_bands",
        "source_market_nodes",
        "allocation_rule",
    ]
    if not source_bands:
        write_csv(output_path, pd.DataFrame(columns=weekly_columns))
        return 0

    delimiter = detect_delimiter(source_path)
    weekly_parts: list[pd.DataFrame] = []
    requested = str(settings.get("scenario") or "").strip()
    target_year = int(settings["target_year"])

    for chunk in pd.read_csv(
        source_path,
        sep=delimiter,
        usecols=["year", "scenario", "market_node", "band_id", "timestep", "availability_factor"],
        dtype={"market_node": "string", "band_id": "string"},
        chunksize=int(settings.get("chunksize") or 250_000),
        low_memory=False,
    ):
        chunk = chunk.rename(columns=str.strip)
        chunk["year"] = pd.to_numeric(chunk["year"], errors="coerce").astype("Int64")
        chunk = chunk[chunk["year"].eq(target_year)].copy()
        if chunk.empty:
            continue
        if requested:
            chunk = chunk[scenario_mask(chunk["scenario"], requested) | unspecified_corsica_scenario(chunk)].copy()
        if chunk.empty:
            continue
        raw_uid = chunk["market_node"].astype(str) + "|" + chunk["band_id"].astype(str)
        chunk["source_band_uid"] = raw_uid.map(members)
        chunk = chunk[chunk["source_band_uid"].notna()].copy()
        if chunk.empty:
            continue
        chunk["timestep"] = pd.to_numeric(chunk["timestep"], errors="coerce").astype("Int64")
        chunk["week"] = week_from_timestep(chunk["timestep"])
        chunk["availability_factor"] = pd.to_numeric(chunk["availability_factor"], errors="coerce")
        weekly_parts.append(
            chunk.groupby(["source_band_uid", "week"], as_index=False).agg(
                availability_factor_sum=("availability_factor", "sum"),
                profile_hours=("availability_factor", "count"),
            )
        )

    if not weekly_parts:
        raise ValueError(f"No DSR availability rows matched installed bus price bands from {source_path}")

    weekly_band = (
        pd.concat(weekly_parts, ignore_index=True)
        .groupby(["source_band_uid", "week"], as_index=False)
        .agg(
            availability_factor_sum=("availability_factor_sum", "sum"),
            profile_hours=("profile_hours", "sum"),
        )
    )
    weekly_band["availability_factor"] = np.divide(
        weekly_band["availability_factor_sum"],
        weekly_band["profile_hours"],
        out=np.zeros(len(weekly_band), dtype=float),
        where=weekly_band["profile_hours"].to_numpy(dtype=float) > 0.0,
    )
    weekly_band = weekly_band[["source_band_uid", "week", "availability_factor"]]

    expanded = bus_band.merge(weekly_band, on="source_band_uid", how="left")
    expanded["availability_factor"] = expanded["availability_factor"].fillna(0.0)
    expanded["weighted_availability"] = expanded["installed_capacity_mw"] * expanded["availability_factor"]
    weekly_bus = expanded.groupby(["country", "bus_id", "week"], as_index=False).agg(
        installed_capacity_mw=("installed_capacity_mw", "sum"),
        weighted_availability=("weighted_availability", "sum"),
    )
    weekly_bus["availability_factor"] = np.divide(
        weekly_bus["weighted_availability"],
        weekly_bus["installed_capacity_mw"],
        out=np.zeros(len(weekly_bus), dtype=float),
        where=weekly_bus["installed_capacity_mw"].to_numpy(dtype=float) > 0.0,
    )
    weekly_bus["available_capacity_mw"] = weekly_bus["installed_capacity_mw"] * weekly_bus["availability_factor"]
    weekly_bus = add_week_metadata(weekly_bus.drop(columns=["weighted_availability"]), target_year)
    weekly_bus["ref_year"] = target_year
    weekly_bus["temporal_resolution"] = "weekly"
    weekly_bus["allocation_rule"] = "capacity-weighted over DSR price bands"
    weekly_bus["bus"] = weekly_bus["bus_id"]

    bus_summary = bus_band.groupby(["country", "bus_id"], as_index=False).agg(
        n_price_bands=("source_band_uid", "nunique"),
        source_market_nodes=("market_node", join_unique),
    )
    weekly_bus = weekly_bus.merge(bus_summary, on=["country", "bus_id"], how="left")
    write_csv(output_path, weekly_bus[weekly_columns].sort_values(["country", "bus_id", "week"]))
    return int(len(weekly_bus))


def build_diagnostics(bands: pd.DataFrame, bus_bands: pd.DataFrame) -> pd.DataFrame:
    keys = ["country", "market_node"]
    source = (
        bands.groupby(keys, as_index=False)["installed_capacity_mw"]
        .sum()
        .rename(columns={"installed_capacity_mw": "source_installed_capacity_mw"})
    )
    bus = (
        bus_bands.groupby(keys, as_index=False)["installed_capacity_mw"]
        .sum()
        .rename(columns={"installed_capacity_mw": "bus_installed_capacity_mw"})
    )
    out = source.merge(bus, how="outer", on=keys).fillna(0.0)
    out["difference_mw"] = out["source_installed_capacity_mw"] - out["bus_installed_capacity_mw"]
    source_counts = bands.groupby(keys, as_index=False).agg(n_source_bands=("source_band_uid", "nunique"))
    bus_counts = bus_bands.groupby(keys, as_index=False).agg(n_bus_rows=("bus_id", "size"))
    out = out.merge(source_counts, on=keys, how="left").merge(bus_counts, on=keys, how="left")
    out["n_source_bands"] = out["n_source_bands"].fillna(0).astype(int)
    out["n_bus_rows"] = out["n_bus_rows"].fillna(0).astype(int)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = resolve_settings(parse_args())
    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    if settings.get("load_shares_csv") is None or not Path(settings["load_shares_csv"]).exists():
        raise FileNotFoundError("load_shares_csv is required for DSR disaggregation.")

    load_shares = load_load_shares(Path(settings["load_shares_csv"]))
    country_map = source_country_mapping_from_load_shares(Path(settings["load_shares_csv"]))
    bands = load_price_bands(settings, load_shares, country_map)
    bus_bands = build_bus_price_bands(bands, load_shares)
    diagnostics = build_diagnostics(bands, bus_bands)

    availability_resolution = str(settings["availability_resolution"])
    weekly_output = output_dir / "dsr_availability_country_bus_weekly.csv"
    hourly_output = output_dir / "dsr_available_capacity_country_bus.csv"
    outputs = {
        "dsr_price_bands_model_country": output_dir / "dsr_price_bands_model_country.csv",
        "dsr_capacity_country_bus": output_dir / "dsr_capacity_country_bus.csv",
        "dsr_allocation_diagnostics": output_dir / "dsr_allocation_diagnostics_country_bus.csv",
        "manifest": output_dir / "dsr_disaggregation_manifest.json",
    }
    if availability_resolution == "hourly":
        outputs["dsr_available_capacity_country_bus_hourly"] = hourly_output
    else:
        outputs["dsr_availability_country_bus_weekly"] = weekly_output
    write_csv(outputs["dsr_price_bands_model_country"], bands)
    write_csv(outputs["dsr_capacity_country_bus"], bus_bands)
    write_csv(outputs["dsr_allocation_diagnostics"], diagnostics)

    timeseries_rows = 0
    if not bool(settings.get("skip_timeseries", False)):
        if availability_resolution == "hourly":
            timeseries_rows = write_hourly_timeseries(
                settings, load_shares, country_map, hourly_output, climate_variant_members(bands)
            )
        else:
            if hourly_output.exists():
                hourly_output.unlink()
            timeseries_rows = write_weekly_timeseries(settings, bus_bands, weekly_output)

    write_json(
        outputs["manifest"],
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "settings": {str(key): str(value) if isinstance(value, Path) else value for key, value in settings.items()},
            "outputs": {key: str(value) for key, value in outputs.items()},
            "source_installed_capacity_mw": float(bands["installed_capacity_mw"].sum()) if not bands.empty else 0.0,
            "merged_climate_variant_bands": int(bands["n_climate_variants"].gt(1).sum()) if not bands.empty else 0,
            "bus_installed_capacity_mw": float(bus_bands["installed_capacity_mw"].sum())
            if not bus_bands.empty
            else 0.0,
            "timeseries_rows": int(timeseries_rows),
        },
    )
    LOG.info("wrote DSR disaggregation outputs to %s", output_dir)


if __name__ == "__main__":
    main()
