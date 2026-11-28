"""Source-to-model country maps of reduced grids.

A reduced grid aggregates TYNDP source countries to model countries, either
explicitly (``cesa_country_clusters.csv``) or implicitly through the
``original_country`` members of its buses. Each reader takes the country
normaliser of the calling module so that existing code conventions stay intact.
"""

from __future__ import annotations

import csv
import os
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .countries import normalize_country_code
from .fileio import detect_delimiter

Normalizer = Callable[[object], str]


@dataclass(frozen=True)
class CountryClusterMap:
    source_to_target: dict[str, str]
    target_to_sources: dict[str, tuple[str, ...]]
    target_to_label: dict[str, str]


def empty_country_cluster_map() -> CountryClusterMap:
    return CountryClusterMap(source_to_target={}, target_to_sources={}, target_to_label={})


def _sorted_sources(target_to_sources: dict[str, set[str]]) -> dict[str, tuple[str, ...]]:
    return {key: tuple(sorted(value)) for key, value in target_to_sources.items()}


def split_country_members(value: object, *, normalize: Normalizer = normalize_country_code) -> list[str]:
    if value in (None, "", "NA"):
        return []
    return [normalize(part) for part in str(value).split(",") if str(part).strip()]


def read_country_cluster_map(
    path: str | os.PathLike[str] | None, *, normalize: Normalizer = normalize_country_code
) -> CountryClusterMap:
    """Read explicit source-to-target country clusters; conflicting rows raise."""
    if path is None or not Path(path).exists():
        return empty_country_cluster_map()
    path = Path(path)
    source_to_target: dict[str, str] = {}
    target_to_sources: dict[str, set[str]] = defaultdict(set)
    target_to_label: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=detect_delimiter(path))
        required = {"source_country", "target_country"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Country clusters CSV must contain source_country and target_country columns.")
        for row in reader:
            source_country = normalize(row["source_country"])
            target_country = normalize(row["target_country"])
            if not source_country or not target_country:
                continue
            if source_to_target.get(source_country, target_country) != target_country:
                raise ValueError(f"Source country {source_country} maps to multiple targets in {path}.")
            source_to_target[source_country] = target_country
            target_to_sources[target_country].add(source_country)
            target_to_label[target_country] = str(row.get("target_label") or target_country).strip() or target_country
    return CountryClusterMap(source_to_target, _sorted_sources(target_to_sources), target_to_label)


def read_excluded_countries(
    path: str | os.PathLike[str] | None, *, normalize: Normalizer = normalize_country_code
) -> set[str]:
    """Read ``excluded_countries.csv`` (``source_country`` or ``country`` column)."""
    if path is None or not Path(path).exists():
        return set()
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=detect_delimiter(path))
        if reader.fieldnames is None:
            return set()
        country_col = next((name for name in ("source_country", "country") if name in reader.fieldnames), None)
        if country_col is None:
            return set()
        countries = (normalize(row.get(country_col)) for row in reader)
        return {country for country in countries if country}


def derive_network_country_map(
    path: str | os.PathLike[str], *, normalize: Normalizer = normalize_country_code
) -> CountryClusterMap:
    """Derive the implicit country map of a reduced ``buses.csv``.

    A source country is mapped only if all buses list it under one model
    country; its labels come from ``country_label``.
    """
    path = Path(path)
    source_targets: dict[str, set[str]] = defaultdict(set)
    target_to_label: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=detect_delimiter(path))
        if reader.fieldnames is None or "country" not in reader.fieldnames:
            return empty_country_cluster_map()
        for row in reader:
            target_country = normalize(row.get("country"))
            if not target_country:
                continue
            target_to_label[target_country] = str(row.get("country_label") or target_country).strip() or target_country
            members = split_country_members(row.get("original_country") or target_country, normalize=normalize)
            for source_country in members or [target_country]:
                source_targets[source_country].add(target_country)

    source_to_target: dict[str, str] = {}
    target_to_sources: dict[str, set[str]] = defaultdict(set)
    for source_country, targets in source_targets.items():
        if len(targets) != 1:
            continue
        target_country = next(iter(targets))
        source_to_target[source_country] = target_country
        target_to_sources[target_country].add(source_country)
    return CountryClusterMap(source_to_target, _sorted_sources(target_to_sources), target_to_label)


def northern_ireland_model_country(cluster_map: CountryClusterMap) -> str:
    """NI is its own model country unless the grid only has the Irish cluster."""
    if "NI" in cluster_map.target_to_label:
        return "NI"
    if "IE_NOIE" in cluster_map.target_to_label:
        return "IE_NOIE"
    return "NI"


def merge_country_cluster_maps(primary: CountryClusterMap, secondary: CountryClusterMap) -> CountryClusterMap:
    """Combine maps (``primary`` wins) and route Northern Ireland to its model country."""
    source_to_target = dict(secondary.source_to_target)
    source_to_target.update(primary.source_to_target)
    target_to_label = dict(secondary.target_to_label)
    target_to_label.update(primary.target_to_label)

    ni_target = northern_ireland_model_country(CountryClusterMap(source_to_target, {}, target_to_label))
    source_to_target["NI"] = ni_target
    source_to_target["NIR"] = ni_target
    target_to_label.setdefault(ni_target, ni_target)

    target_to_sources: dict[str, set[str]] = defaultdict(set)
    for source_country, target_country in source_to_target.items():
        target_to_sources[target_country].add(source_country)
        target_to_label.setdefault(target_country, target_country)
    return CountryClusterMap(source_to_target, _sorted_sources(target_to_sources), target_to_label)


def map_country_code(
    country: object, cluster_map: CountryClusterMap, *, normalize: Normalizer = normalize_country_code
) -> str:
    country_norm = normalize(country)
    return cluster_map.source_to_target.get(country_norm, country_norm)


def sources_for_country(country_model: str, cluster_map: CountryClusterMap) -> tuple[str, ...]:
    return cluster_map.target_to_sources.get(country_model, (country_model,))


def label_for_country(country_model: str, cluster_map: CountryClusterMap) -> str:
    return cluster_map.target_to_label.get(country_model, country_model)
