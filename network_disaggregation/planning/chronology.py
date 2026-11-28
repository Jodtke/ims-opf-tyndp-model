"""Explicit 8760-hour periods; w17_w16 follows the FRS source-hour contract.

FRS dcopf_ed/data.py: Y[2689:8760] followed by (Y+1)[1:2688], one-based.
Maintenance model weeks are fixed 168-hour blocks; the last gets 24 extra hours.
The older april_march mode remains readable, with its distinct ending-year label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def calendar(settings):
    """Return the configured period convention, rejecting ambiguous calendars."""
    value = settings.get("time", {}).get("calendar", "calendar_year")
    if value not in ("calendar_year", "april_march", "w17_w16"):
        raise ValueError("time.calendar must be calendar_year, april_march or w17_w16")
    return value


def timestamps(year, mode="calendar_year"):
    """Return actual hourly timestamps in model order, always without February 29.

    ``year`` labels the beginning of ``w17_w16`` but the end of the legacy
    ``april_march`` period. Keeping actual dates preserves cross-year weather
    events; rotating a single January--December series would not do so.
    """
    if mode == "w17_w16":
        return timestamps(year)[2688:].append(timestamps(year + 1)[:2688])
    if mode == "calendar_year":
        start, end = f"{year}-01-01", f"{year + 1}-01-01"
    elif mode == "april_march":
        start, end = f"{year - 1}-04-01", f"{year}-04-01"
    else:
        raise ValueError("Unknown planning calendar")
    index = pd.date_range(start, end, freq="h", inclusive="left")
    return index[~((index.month == 2) & (index.day == 29))]


def source_years(years, mode):
    """List calendar-year files required to assemble complete planning periods."""
    return sorted({source for year in years for source in
                   ([year, year + 1] if mode == "w17_w16" else
                    [year - 1, year] if mode == "april_march" else [year])})


def splice(per_year, year, mode, block_hours=1):
    """Join the tail and head of adjacent actual source years.

    Arrays have time on the last axis. Reduction may precede this operation
    only when the April boundary is a block boundary (as for three-hour CEP).
    """
    if mode == "calendar_year":
        return per_year[year]
    offset = {"april_march": 2160, "w17_w16": 2688}.get(mode)
    if offset is None or block_hours <= 0 or offset % block_hours:
        raise ValueError("Seasonal time blocks must align with the source-hour boundary")
    cut = offset // block_hours
    first, second = source_years([year], mode)
    for source in (first, second):
        if per_year[source].shape[-1] != 8760 // block_hours:
            raise ValueError("Seasonal chronology requires two complete source years")
    return np.concatenate((per_year[first][..., cut:], per_year[second][..., :cut]), axis=-1)


def period_labels(dates, mode):
    """Assign each date the same period label used by :func:`timestamps`."""
    if mode == "calendar_year":
        return dates.year
    if mode == "april_march":
        return dates.year + (dates.month >= 4)
    if mode == "w17_w16":
        # Source hour 2689 is April 23 in the no-leap 8760-hour calendar.
        return dates.year - ((dates.month < 4) | ((dates.month == 4) & (dates.day < 23)))
    raise ValueError("Unknown planning calendar")


def period_metadata(year, mode):
    """Describe the exact source-hour contract for persisted input manifests."""
    index = timestamps(year, mode)
    result = {"weather_year": int(year), "calendar": mode,
            "label_convention": "starting_year" if mode == "w17_w16" else
                                "ending_year" if mode == "april_march" else "calendar_year",
            "start": index[0].isoformat(), "end_inclusive": index[-1].isoformat(),
            "hours": len(index), "source_weather_years": source_years([year], mode),
            "leap_day": "omitted"}
    if mode == "w17_w16":
        result.update(start_week=17, week_definition="fixed_168h_blocks",
                      source_timestep_ranges=[[int(year), 2689, 8760], [int(year) + 1, 1, 2688]],
                      maintenance_last_week_hours=192)
    return result


def planning_weeks(block_hours, target_year, mode):
    """Assign model blocks to the weekly hydrogen/maintenance accounting bins.

    In ``w17_w16``, week 52 contains the final 192 hours rather than creating a
    short week 53. These are fixed source-hour weeks, not ISO calendar weeks.
    """
    if mode == "w17_w16":
        return np.minimum(np.arange(0, 8760, block_hours) // 168 + 1, 52)
    # Operational week anchors follow the target-year calendar, as in FC-RUC.
    # A seasonal target starts in April of target_year and ends the next March.
    stamps = timestamps(target_year + (mode == "april_march"), mode)
    closes = stamps.to_period("W") != (stamps + pd.Timedelta(hours=1)).to_period("W")
    weeks = 1 + np.r_[0, np.cumsum(closes[:-1])]
    return weeks[::block_hours]


def native_maintenance_weeks(mapping, calendar_year, mode):
    """Validate the native week map and return its model week for each hour.

    GMS and TMS deliberately share this function: neither may rotate an already
    seasonal schedule a second time. Week 52 of W17--W16 has 192 hours.
    """
    columns = ["model_week_one_based", "source_calendar_week_one_based"]
    if not set(columns).issubset(mapping):
        raise ValueError("Native maintenance needs its explicit calendar-week mapping")
    pairs = mapping[columns].drop_duplicates()
    if (len(pairs) != 52 or set(pairs.iloc[:, 0]) != set(range(1, 53))
            or set(pairs.iloc[:, 1]) != set(range(1, 53))):
        raise ValueError("Maintenance week mapping must be a unique permutation of 1..52")
    if mode == "w17_w16":
        ordered = pairs.sort_values(columns[0])
        if not np.array_equal(ordered.iloc[:, 1].to_numpy(), (np.arange(52) + 16) % 52 + 1):
            raise ValueError("w17_w16 requires maintenance model week 1 to map to source week 17")
        if {"scenario_weather_year", "source_calendar_year"}.issubset(mapping):
            expected_year = mapping.scenario_weather_year.to_numpy(int) + (mapping.model_week_one_based.to_numpy(int) > 36)
            if not np.array_equal(mapping.source_calendar_year.to_numpy(int), expected_year):
                raise ValueError("Maintenance source-year mapping conflicts with w17_w16")
        return planning_weeks(1, calendar_year, mode)
    by_calendar = dict(zip(pairs.iloc[:, 1], pairs.iloc[:, 0]))
    stamps = timestamps(calendar_year + (mode == "april_march"), mode)
    return np.array([by_calendar[w] for w in np.minimum(stamps.isocalendar().week.to_numpy(int), 52)])
