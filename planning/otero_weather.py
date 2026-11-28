"""Daily high-residual-load events after Otero (2022) / Biewald (2025).

Independent implementation of the published definitions, not copied source.
Otero: https://doi.org/10.1016/j.renene.2022.10.091 (section 3.1).
Biewald: https://doi.org/10.1088/2753-3751/adcf29 (sections 3.1.2, 5.4).
Default severity is Otero's original sum of absolute threshold deviations.
Biewald's signed adaptation is available explicitly and as a diagnostic.
Annual severity is allocated by the number of event days in each year, as in
the Biewald companion analysis, with inclusive day counts and the final day
of the dataset retained. Consecutive source years are joined; missing years
are never bridged. February 29 is absent from the CEP's 8760-hour calendar.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import numpy as np
import pandas as pd


@dataclass
class OteroResult:
    """Event-level evidence and complete-period metrics for one threshold."""
    metrics: pd.DataFrame
    events: pd.DataFrame
    threshold_mw: float
    sigma_mw: float
    percentile: float
    severity_mode: str


def daily_residual_load(load, generation, countries):
    """Daily mean MW from coherent hourly demand minus wind and solar MW.

    All source weather years use the same target-year NT capacities. The
    normalised severity is identical if daily MWh are used instead of mean MW.
    """
    countries = list(countries)
    if not countries or len(set(countries)) != len(countries):
        raise ValueError("Otero requires a nonempty, unique region-country list")
    if not load or not generation:
        raise ValueError("Otero requires demand and renewable weather series")
    years = sorted(load)
    result = []
    for year in years:
        frame = load[year]
        if len(frame) != 8760 or not set(countries).issubset(frame.columns):
            raise ValueError(f"Incomplete 8760-hour demand for weather year {year}")
        demand = frame.loc[:, countries].to_numpy(dtype=float)
        renewable = np.zeros_like(demand)
        for technology, per_year in generation.items():
            if year not in per_year or len(per_year[year]) != 8760:
                raise ValueError(f"Incomplete {technology} weather year {year}")
            # A country with no installed capacity of this technology has no
            # column in the national profile loader; only those columns are 0.
            renewable += per_year[year].reindex(columns=countries, fill_value=0.).to_numpy(dtype=float)
        if not np.isfinite(demand).all() or not np.isfinite(renewable).all():
            raise ValueError(f"Nonfinite weather inputs for {year}")
        stamps = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
        stamps = stamps[~((stamps.month == 2) & (stamps.day == 29))]
        result.append(pd.Series((demand - renewable).sum(axis=1).reshape(365, 24).mean(axis=1),
                                index=stamps, name="residual_load_mw"))
    return pd.concat(result).rename_axis("date")


def _continuous_days(left, right):
    return ((right - left).days == 1 or
            (left.year == right.year and left.month == 2 and left.day == 28
             and right.month == 3 and right.day == 1))


def analyse(daily: pd.Series, percentile: float = .90, *, severity_mode: str = "otero_absolute",
            calendar: str = "calendar_year") -> OteroResult:
    """Cluster strict threshold exceedances, allowing a single break day.

    The empirical nearest-rank-on-[0,1] threshold and sample standard deviation
    match the Biewald companion implementation. The percentile is NOT fitted to
    ENS here; .90 is Otero's original threshold, not a claim of calibrated skill.
    There is no imposed event duration: even one exceedance day is an event.
    """
    if severity_mode not in ("otero_absolute", "biewald_signed"):
        raise ValueError("Unknown Otero severity mode")
    if isinstance(percentile, bool) or not math.isfinite(float(percentile)) or not 0. < percentile < 1.:
        raise ValueError("Otero percentile must be between zero and one")
    if not isinstance(daily.index, pd.DatetimeIndex) or daily.index.has_duplicates or not daily.index.is_monotonic_increasing:
        raise ValueError("Otero needs sorted unique daily timestamps")
    if not (daily.index == daily.index.normalize()).all():
        raise ValueError("Otero timestamps must be daily midnight values")
    values = daily.to_numpy(dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Otero needs at least two finite daily values")
    sigma = float(values.std(ddof=1))
    if sigma <= 0.:
        raise ValueError("Otero severity is undefined for constant residual load")
    rank = int(np.argmin(np.abs(np.arange(len(values)) / (len(values) - 1) - percentile)))
    threshold = float(np.sort(values)[rank])
    above = np.flatnonzero(values > threshold)
    segments = np.zeros(len(values), dtype=int)
    for i in range(1, len(values)):
        segments[i] = segments[i - 1] + (not _continuous_days(daily.index[i - 1], daily.index[i]))
    groups = []
    # Two exceedance indices separated by two positions have exactly one
    # recovery day between them. Missing source years always split an event.
    for index in above:
        if not groups or index - groups[-1][-1] > 2 or segments[index] != segments[groups[-1][-1]]:
            groups.append([int(index)])
        else:
            groups[-1].append(int(index))
    from planning.chronology import period_labels, timestamps
    labels = period_labels(daily.index, calendar)
    years = sorted(set(labels))
    if calendar != "calendar_year":
        # Do not rank partial seasons at the reference-dataset edges or gaps.
        years = [year for year in years if daily.index[labels == year].equals(timestamps(year, calendar)[::24])]
        if not years:
            raise ValueError("No complete seasonal weather period in the reference dataset")
    metrics = pd.DataFrame(0., index=pd.Index(years, name="weather_year"), columns=[
        "total_severity", "total_absolute_severity", "total_signed_severity", "event_days", "exceedance_days",
        "events_touching_year", "max_event_severity", "max_event_duration_days", "cross_year_events",
    ])
    events = []
    for event_id, group in enumerate(groups, 1):
        first, last = group[0], group[-1]
        dates = daily.index[first:last + 1]
        deviation = (values[first:last + 1] - threshold) / sigma
        # The bridged recovery day contributes its absolute deviation in Otero
        # mode, but subtracts from severity in the explicit signed alternative.
        signed, absolute = float(deviation.sum()), float(np.abs(deviation).sum())
        severity = absolute if severity_mode == "otero_absolute" else signed
        crosses = dates[0].year != dates[-1].year
        events.append(dict(event_id=event_id, start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(),
                           duration_days=len(dates), exceedance_days=len(group), bridge_days=len(dates) - len(group),
                           severity=severity, absolute_severity=absolute, signed_severity=signed, crosses_year=crosses))
        event_labels = labels[first:last + 1]
        for year in sorted(set(event_labels) & set(years)):
            # Rank complete planning periods, sharing cross-boundary severity
            # by inclusive event days; do not silently drop the final event day.
            days = int((event_labels == year).sum())
            fraction = days / len(dates)
            metrics.loc[year, "total_severity"] += severity * fraction
            metrics.loc[year, "total_absolute_severity"] += absolute * fraction
            metrics.loc[year, "total_signed_severity"] += signed * fraction
            metrics.loc[year, "event_days"] += days
            metrics.loc[year, "exceedance_days"] += sum(labels[i] == year for i in group)
            metrics.loc[year, "events_touching_year"] += 1
            metrics.loc[year, "max_event_severity"] = max(metrics.loc[year, "max_event_severity"], severity)
            metrics.loc[year, "max_event_duration_days"] = max(metrics.loc[year, "max_event_duration_days"], len(dates))
            metrics.loc[year, "cross_year_events"] += int(crosses)
    ranked = metrics.sort_values("total_severity", ascending=False, kind="stable").index
    metrics["rank"] = pd.Series(range(1, len(ranked) + 1), index=ranked)
    metrics["percentile"] = float(percentile)
    metrics["threshold_mw"] = threshold
    metrics["sigma_mw"] = sigma
    metrics["severity_mode"] = severity_mode
    event_frame = pd.DataFrame(events, columns=["event_id", "start", "end", "duration_days", "exceedance_days",
                                                "bridge_days", "severity", "absolute_severity", "signed_severity", "crosses_year"])
    return OteroResult(metrics, event_frame, threshold, sigma, float(percentile), severity_mode)


def selected_year(config, target_year):
    """Resolve an optional user-selected weather period, globally or per horizon."""
    value = config.get("selected_year")
    if isinstance(value, dict):
        value = value.get(target_year, value.get(str(target_year)))
    if value is None:
        return None
    if isinstance(value, bool) or int(value) != value:
        raise ValueError("Otero selected_year must be an integer weather year")
    return int(value)


def select(result: OteroResult, config, target_year):
    """Return one full-period scenario with weight one and explicit selection role."""
    chosen = selected_year(config, target_year)
    if chosen is not None and chosen not in result.metrics.index:
        raise ValueError(f"Chosen weather year {chosen} is outside the Otero reference dataset")
    automatic = chosen is None
    if automatic:
        chosen = int(result.metrics["rank"].idxmin())
    row = result.metrics.loc[[chosen]].reset_index()
    row["role"] = "otero_extreme" if automatic else "otero_user_selected"
    row["weight"] = 1.
    row["method"] = "otero22"
    row["target_year"] = int(target_year)
    return row


def series_digest(daily):
    """Fingerprint dates and MW values in fixed byte order for provenance."""
    digest = hashlib.sha256(daily.index.asi8.astype("<i8").tobytes())
    digest.update(daily.to_numpy(dtype="<f8").tobytes())
    return digest.hexdigest()
