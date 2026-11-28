"""Load blocks: several dispatch snapshots per week, carried as solver scenarios.

The solver dispatches one snapshot per scenario and week. Without load blocks a
scenario is a weather year and its snapshot is the weekly peak hour, which
suits an adequacy objective. A cost objective also needs the hours in which the
system is not tight, because a unit's value depends on how many hours of the
week it would run. Each week is therefore split into blocks of hours ordered
by system residual load, and each block is represented by one real hour.

A real hour, rather than a block mean, keeps the simultaneous pattern of load,
wind and solar across all nodes, and with it the network flows. The same hour
is used at every node. The week structure with durations follows Perez Canto
(2008), doi:10.1016/j.ejor.2006.11.018, who uses six demand subperiods per
period at a single node; ordering by residual load and sampling one common
hour per block are local choices for a networked system with weather-driven
supply.

Every (weather year, block) pair becomes one solver scenario:

* ``weather_year_weights`` keep the probability on the adequacy block only, so
  the ENS metric and all expected-load reserve terms equal the single-snapshot
  model;
* ``scenario_probability`` and ``scenario_hours`` weight all blocks in the cost
  objective.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# Shares of the weekly hours in the high, middle and low residual-load block.
# Perez Canto (2008) uses 10 % peak, 60 % middle and 30 % low demand hours.
DEFAULT_LOAD_BLOCK_SHARES = (0.10, 0.60, 0.30)

HOURS_PER_WEEK = 168.0

# Folder of the per-block input files below an input case. Its files repeat the
# names of the single-snapshot inputs and are selected by the block manifest,
# never by input discovery.
LOAD_BLOCK_DIRNAME = "load_blocks"

# Scenario ids must stay integers: the solver keys all scenario data by int.
_SCENARIO_ID_BLOCK_BASE = 100


def block_scenario_id(weather_year: int, block: int) -> int:
    """Scenario id of a one-based block of a weather year, e.g. 2016, 2 -> 201602."""
    block = int(block)
    if not 1 <= block < _SCENARIO_ID_BLOCK_BASE:
        raise ValueError(f"Load block index must be in 1..{_SCENARIO_ID_BLOCK_BASE - 1}, got {block}.")
    return int(weather_year) * _SCENARIO_ID_BLOCK_BASE + block


def split_block_scenario_id(scenario_id: int) -> tuple[int, int]:
    """Inverse of ``block_scenario_id``: (weather year, one-based block)."""
    weather_year, block = divmod(int(scenario_id), _SCENARIO_ID_BLOCK_BASE)
    return int(weather_year), int(block)


def normalize_block_shares(shares: Sequence[float]) -> tuple[float, ...]:
    """Scale positive block durations to fractions summing to one before assigning representative hours."""
    values = tuple(float(share) for share in shares)
    if not values or any(share <= 0.0 for share in values):
        raise ValueError("Load block shares must be positive.")
    total = sum(values)
    return tuple(share / total for share in values)


def nominal_block_hours(
    shares: Sequence[float] = DEFAULT_LOAD_BLOCK_SHARES,
    *,
    hours_per_week: float = HOURS_PER_WEEK,
) -> tuple[float, ...]:
    """Weekly hours each block stands for in the cost objective."""
    return tuple(float(hours_per_week) * share for share in normalize_block_shares(shares))


def _block_sizes(n_hours: int, shares: tuple[float, ...]) -> list[int]:
    """Split ``n_hours`` by share with largest remainders; every block gets an hour."""
    if n_hours < len(shares):
        raise ValueError(f"Cannot form {len(shares)} load blocks from {n_hours} hours.")
    exact = [share * n_hours for share in shares]
    sizes = [max(1, int(np.floor(value))) for value in exact]
    order = sorted(range(len(shares)), key=lambda i: (-(exact[i] - np.floor(exact[i])), i))
    index = 0
    while sum(sizes) < n_hours:
        sizes[order[index % len(order)]] += 1
        index += 1
    while sum(sizes) > n_hours:
        largest = max(range(len(sizes)), key=lambda i: (sizes[i], -i))
        sizes[largest] -= 1
    return sizes


@dataclass(frozen=True)
class BlockHour:
    """One representative hour of a weekly load block."""

    block: int
    timestamp: Any
    hours: int
    residual_load: float
    block_mean_residual_load: float


def _ranked_hours(residual_load: pd.Series, shares: Sequence[float]) -> pd.DataFrame:
    """Hours of one week, highest residual load first, with their one-based block."""
    series = pd.to_numeric(residual_load, errors="coerce").dropna()
    ordered = series.to_frame("value")
    ordered["position"] = np.arange(len(ordered))
    ordered = ordered.sort_values(["value", "position"], ascending=[False, True], kind="mergesort")
    sizes = _block_sizes(len(ordered), normalize_block_shares(shares))
    ordered["block"] = np.repeat(np.arange(1, len(sizes) + 1), sizes)
    return ordered


def block_of_each_hour(
    residual_load: pd.Series,
    *,
    shares: Sequence[float] = DEFAULT_LOAD_BLOCK_SHARES,
) -> pd.Series:
    """One-based load block of every hour of one week, in the order of ``residual_load``.

    The blocks are those of ``select_block_hours``; hours without a value
    belong to no block and are left out.
    """
    ordered = _ranked_hours(residual_load, shares)
    return ordered.sort_values("position", kind="mergesort")["block"].astype(int)


def select_block_hours(
    residual_load: pd.Series,
    *,
    shares: Sequence[float] = DEFAULT_LOAD_BLOCK_SHARES,
    first_block_at_peak: bool = True,
) -> list[BlockHour]:
    """Choose one representative hour per load block of one week.

    Hours are ranked by system residual load, highest first, and cut into
    blocks by ``shares``. A block is represented by the hour closest to its
    mean. With ``first_block_at_peak`` the first block is represented by the
    weekly maximum instead, so that it coincides with the peak snapshot of the
    single-snapshot model; this overstates the cost of the first block and is
    conservative for shortage. Ties resolve to the earliest hour.
    """
    ordered = _ranked_hours(residual_load, shares)

    selected: list[BlockHour] = []
    for index, (_block, block) in enumerate(ordered.groupby("block", sort=True)):
        size = len(block)
        mean = float(block["value"].mean())
        if index == 0 and first_block_at_peak:
            chosen = block.iloc[0]
        else:
            distance = (block["value"] - mean).abs()
            candidates = block.loc[distance == distance.min()]
            chosen = candidates.sort_values("position", kind="mergesort").iloc[0]
        selected.append(
            BlockHour(
                block=index + 1,
                timestamp=chosen.name,
                hours=int(size),
                residual_load=float(chosen["value"]),
                block_mean_residual_load=mean,
            )
        )
    return selected


_STRUCTURE_KEYS = ("years", "weeks", "countries", "buses", "groups", "power_unit", "power_scale_to_mw")


# (power per country bus, power per bus) of storage without a net energy yield.
# The dispatch has no storage balance, so storage output is free energy. In the
# adequacy block that is intended: the block is the snapshot of the
# single-snapshot model, where storage counts as available capacity. Over a
# whole week a battery returns less energy than it takes in, so it is taken out
# of the other blocks. The hydro limits of those blocks are not set here: they
# come with the block inputs, as the output observed in the hours of the block.
NET_ZERO_STORAGE_KEYS = (("bess_cap_country_bus", "bess_cap_bus"),)


def _limit_net_zero_storage_to_adequacy_block(
    merged: dict[str, Any],
    *,
    ids_by_block: Sequence[Mapping[int, int]],
    adequacy_block: int,
) -> dict[str, str]:
    other_scenarios = {
        scenario
        for block, ids in enumerate(ids_by_block, start=1)
        if block != int(adequacy_block)
        for scenario in ids.values()
    }
    status: dict[str, str] = {}
    for country_bus_key, bus_key in NET_ZERO_STORAGE_KEYS:
        for key in (country_bus_key, bus_key):
            values = merged.get(key)
            if not values:
                continue
            limited = [item_key for item_key in values if item_key[0] in other_scenarios]
            for item_key in limited:
                values[item_key] = 0.0
            if limited:
                status[country_bus_key] = "adequacy_block_only"
    return status


def merge_block_scenario_data(
    block_data: Sequence[Mapping[str, Any]],
    *,
    block_hours: Sequence[float],
    nested_year_keys: Sequence[str],
    tuple_year_keys: Sequence[str],
    adequacy_block: int = 1,
) -> dict[str, Any]:
    """Combine one preprocessed data set per block into block scenarios.

    Each element of ``block_data`` is a complete result of the year-input
    preparation for the same weather years, differing only in the hour at
    which load and renewable availability were sampled. Entries keyed by
    weather year are re-keyed by scenario id; everything else is taken from
    the adequacy block. ``nested_year_keys`` hold ``{year: ...}`` mappings and
    ``tuple_year_keys`` hold mappings whose key tuple starts with the year.
    """
    if not block_data:
        raise ValueError("At least one load block is required.")
    if len(block_hours) != len(block_data):
        raise ValueError("block_hours must give one value per load block.")
    if any(float(hours) <= 0.0 for hours in block_hours):
        raise ValueError("block_hours must be positive.")
    adequacy_index = int(adequacy_block) - 1
    if not 0 <= adequacy_index < len(block_data):
        raise ValueError(f"adequacy_block={adequacy_block} is not one of the {len(block_data)} load blocks.")

    base = block_data[adequacy_index]
    for index, data in enumerate(block_data, start=1):
        for key in _STRUCTURE_KEYS:
            if key in base and list(np.atleast_1d(data.get(key))) != list(np.atleast_1d(base[key])):
                raise ValueError(f"Load block {index} differs from block {adequacy_block} in {key!r}.")

    weather_years = [int(year) for year in base["years"]]
    year_set = set(weather_years)
    raw_weights = {
        year: max(0.0, float(base.get("weather_year_weights", {}).get(year, 0.0))) for year in weather_years
    }
    total_weight = sum(raw_weights.values())
    probability = {
        year: (raw_weights[year] / total_weight if total_weight > 0.0 else 1.0 / len(weather_years))
        for year in weather_years
    }

    # Keys the adequacy block lacks are optional inputs of this run; a block
    # that lacks a key the adequacy block has is an error (KeyError below).
    nested_year_keys = [key for key in nested_year_keys if key in base]
    tuple_year_keys = [key for key in tuple_year_keys if key in base]
    merged: dict[str, Any] = dict(base)
    for key in nested_year_keys:
        merged[key] = {}
    for key in tuple_year_keys:
        merged[key] = {}
    scenario_years: list[int] = []
    scenario_weather_year: dict[int, int] = {}
    scenario_block: dict[int, int] = {}
    ids_by_block: list[dict[int, int]] = []
    for block, data in enumerate(block_data, start=1):
        ids = {year: block_scenario_id(year, block) for year in weather_years}
        ids_by_block.append(ids)
        for year in weather_years:
            scenario_years.append(ids[year])
            scenario_weather_year[ids[year]] = year
            scenario_block[ids[year]] = block
        for key in nested_year_keys:
            source = data[key]
            for year in weather_years:
                merged[key][ids[year]] = source[year]
        for key in tuple_year_keys:
            target = merged[key]
            for item_key, value in data[key].items():
                year = int(item_key[0])
                if year in year_set:
                    target[(ids[year], *item_key[1:])] = value

    scenario_years.sort(key=lambda scenario: (scenario_weather_year[scenario], scenario_block[scenario]))
    merged["years"] = scenario_years
    merged["weather_year_weights"] = {
        scenario: (probability[scenario_weather_year[scenario]] if scenario_block[scenario] == adequacy_block else 0.0)
        for scenario in scenario_years
    }
    merged["scenario_probability"] = {
        scenario: probability[scenario_weather_year[scenario]] for scenario in scenario_years
    }
    merged["scenario_hours"] = {
        scenario: float(block_hours[scenario_block[scenario] - 1]) for scenario in scenario_years
    }
    merged["scenario_weather_year"] = scenario_weather_year
    merged["scenario_block"] = scenario_block
    storage_status = _limit_net_zero_storage_to_adequacy_block(
        merged,
        ids_by_block=ids_by_block,
        adequacy_block=int(adequacy_block),
    )
    merged["load_blocks"] = {
        "n_blocks": len(block_data),
        "block_hours": [float(hours) for hours in block_hours],
        "adequacy_block": int(adequacy_block),
        "weather_years": weather_years,
        "storage_limits": storage_status,
    }
    return merged
