"""Weeks of the 8760-hour TYNDP profiles.

Week ``w`` covers the hourly timesteps ``168 * w + 1`` to ``168 * (w + 1)``;
week 52 holds the last day of the year.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

WEEKS_PER_YEAR = 53


def week_from_timestep(values: pd.Series) -> pd.Series:
    """Return the zero-based week of one-based hourly timesteps."""
    import pandas as pd

    timesteps = pd.to_numeric(values, errors="coerce").astype("Int64")
    return ((timesteps - 1) // 168).clip(lower=0, upper=WEEKS_PER_YEAR - 1)


def week_bounds(year: int, week: int) -> tuple[str, str, int]:
    """Return the first and last date of ``week`` in ``year`` and its hours."""
    # TYNDP profiles are 8760-hour non-leap calendars. Use a non-leap surrogate
    # for month/day labels, while keeping the requested target year in output.
    surrogate_year = 2001
    start = date(surrogate_year, 1, 1) + timedelta(days=7 * int(week))
    end = min(start + timedelta(days=6), date(surrogate_year, 12, 31))
    days = (end - start).days + 1
    return (
        f"{year:04d}-{start.month:02d}-{start.day:02d}",
        f"{year:04d}-{end.month:02d}-{end.day:02d}",
        days * 24,
    )


def add_week_metadata(frame: pd.DataFrame, year: int) -> pd.DataFrame:
    """Add the period dates and hours of each row's ``week``."""
    import pandas as pd

    week_info = pd.DataFrame(
        [
            {
                "week": week,
                "period_start_date": bounds[0],
                "period_end_date": bounds[1],
                "hours_in_period": bounds[2],
            }
            for week in range(WEEKS_PER_YEAR)
            for bounds in [week_bounds(year, week)]
        ]
    )
    return frame.merge(week_info, on="week", how="left")
