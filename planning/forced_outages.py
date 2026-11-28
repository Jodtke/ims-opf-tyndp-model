"""Empirical, reproducible full forced outages on a continuous event clock.

No dependency on the legacy outages_simulation.py: its RR columns have different
units. Here durations are hours, failure/repair intensities are explicitly 1/h.
Partial forced deratings (EFD/EFOR) are deliberately not interpreted as full FO.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from planning.artifacts import file_sha256 as sha256
from planning.common import read_table

ALL_STATISTICS_FILES = ("kpis_technology_ALL.csv", "kpis_plant_ALL.csv")
MONTHLY_STATISTICS_FILES = ("kpis_technology_MOY.csv", "kpis_plant_MOY.csv")
STATISTICS_FILES = ALL_STATISTICS_FILES + MONTHLY_STATISTICS_FILES
FUEL_TYPES = {
    "B01": "Biomass", "B02": "Fossil Brown coal/Lignite",
    "B03": "Fossil Coal-derived gas", "B04": "Fossil Gas",
    "B05": "Fossil Hard coal", "B06": "Fossil Oil", "B07": "Fossil Oil shale",
    "B08": "Fossil Peat", "B14": "Nuclear", "B17": "Waste", "B20": "Other",
}


def statistics_files(seasonality: str) -> tuple[str, ...]:
    """Annual scenarios keep their old identity; monthly ones include MOY data."""
    if seasonality not in {"annual", "month_of_year"}:
        raise ValueError("seasonality must be annual or month_of_year")
    return STATISTICS_FILES if seasonality == "month_of_year" else ALL_STATISTICS_FILES


def copy_statistics(source: Path, destinations: list[Path]) -> dict:
    """Copy unchanged ALL and MOY category tables, verifying every checksum."""
    sources = {name: sha256(source / name) for name in STATISTICS_FILES}
    for destination in destinations:
        destination.mkdir(parents=True, exist_ok=True)
        for name, checksum in sources.items():
            target = destination / name
            if target.exists() and sha256(target) != checksum:
                raise ValueError(f"Different statistics already exist: {target}")
            if not target.exists():
                shutil.copy2(source / name, target)
            if sha256(target) != checksum:
                raise IOError(f"Statistics copy failed verification: {target}")
        (destination / "source_manifest.json").write_text(json.dumps({
            "source_directory": str(source), "files_sha256": sources,
            "separator": ";", "periods": ["ALL", "MOY"],
            "duration_definition": "TOT_FO_h / N_FO (hours), NOT RR_fo_h",
            "monthly_definition": "MOY hours calibrate seasonality; MOY counts split events at month boundaries",
        }, indent=2), encoding="utf-8")
    return sources


def canonical_units(frame: pd.DataFrame) -> pd.DataFrame:
    """Accept both input thermal_units and maintenance's opf_thermal_units."""
    aliases = {
        "plant_country": "country", "plant_bus": "bus_id", "plant_fuel": "fuel_code",
        "plant_tech": "tech_norm", "installed_capacity": "installed_capacity_mw",
    }
    frame = frame.rename(columns={k: v for k, v in aliases.items() if v not in frame}).copy()
    required = {"plant_id", "country", "bus_id", "fuel_code", "tech_norm", "installed_capacity_mw"}
    if not required.issubset(frame):
        raise ValueError(f"Reference fleet missing {sorted(required - set(frame))}")
    for key in required - {"installed_capacity_mw"}:
        if frame[key].isna().any() or frame[key].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty reference fleet identifier: {key}")
        frame[key] = frame[key].astype(str)
    capacity = pd.to_numeric(frame.installed_capacity_mw, errors="raise").to_numpy(float)
    if frame.empty or frame.plant_id.duplicated().any() or not np.isfinite(capacity).all() or (capacity <= 0).any():
        raise ValueError("Reference fleet must have unique plant IDs and positive finite MW")
    frame["installed_capacity_mw"] = capacity
    frame["tech_norm"] = frame.tech_norm.str.upper().replace({"STEAM TURBINE": "STEAM"})
    return frame.sort_values("plant_id").reset_index(drop=True)


class EmpiricalParameters:
    """Calibrate full-outage event rates from ALL and optional monthly tables.

    Calendar-exposure calibration estimates failure events per available hour.
    The optional weighted-FOR calibration instead matches the supplied down
    probability and mean duration. These are distinct denominators, especially
    for rarely dispatched peaking units, and are reported in every result.
    """
    def __init__(self, directory: Path, country_sources: dict[str, tuple[str, ...]], *,
                 rate_basis="calendar_exposure", seasonality="annual"):
        if rate_basis not in {"calendar_exposure", "weighted_for"}:
            raise ValueError("rate_basis must be calendar_exposure or weighted_for")
        self.rate_basis = rate_basis
        statistics_files(seasonality)  # Validate even when no monthly call follows.
        self.seasonality = seasonality
        self.country_sources = country_sources
        self.tables = {}
        for filename, key in zip(ALL_STATISTICS_FILES, ("plant_tech", "plant_type")):
            frame = read_table(directory / filename)
            required = {"country", key, "period_key", "N_FO", "TOT_FO_h", "FOH", "SH",
                        "ACTH", "POH", "MOH", "cap_total_MW", "wFOR", "n_units"}
            if not required.issubset(frame):
                raise ValueError(f"{filename}: missing {sorted(required - set(frame))}")
            frame = frame.loc[frame.period_key.eq("ALL")].copy()
            if frame.duplicated(["country", key]).any():
                raise ValueError(f"Duplicate country/category in {filename}")
            self.tables[key] = frame
        self.monthly_tables = {}
        if seasonality == "month_of_year":
            for filename, key in zip(MONTHLY_STATISTICS_FILES, ("plant_tech", "plant_type")):
                frame = read_table(directory / filename)
                required = {"country", key, "period_key", "FOH", "SH", "ACTH", "POH", "MOH",
                            "cap_total_MW", "wFOR", "n_units"}
                if not required.issubset(frame):
                    raise ValueError(f"{filename}: missing {sorted(required - set(frame))}")
                frame = frame.loc[:, sorted(required)].copy()
                months = pd.to_numeric(frame.period_key, errors="raise")
                if not months.isin(range(1, 13)).all():
                    raise ValueError(f"Invalid month in {filename}")
                frame = frame.assign(month=months.astype(int))
                if frame.duplicated(["country", key, "month"]).any():
                    raise ValueError(f"Duplicate country/category/month in {filename}")
                self.monthly_tables[key] = frame
        self.cache: dict[tuple, dict] = {}

    def for_unit(self, country: str, fuel: str, technology: str, month: int | None = None) -> dict:
        """Return reproducible country/category parameters with explicit fallback.

        Pool raw event counts and exposure hours before taking ratios. CCGT
        and OCGT use separate technology categories; other fuels use fuel pools.
        Missing country observations may use the same category across countries,
        but never silently become a zero-outage assumption.
        """
        if month is not None:
            return self._monthly_for_unit(country, fuel, technology, month)
        key = (country, fuel, technology)
        if key in self.cache:
            return dict(self.cache[key])
        # Distinguish gas turbine technologies; do not mix coal/oil steam units.
        if fuel == "B04" and technology.upper() in {"CCGT", "OCGT"}:
            dimension, category = "plant_tech", technology.upper()
        else:
            dimension, category = "plant_type", FUEL_TYPES.get(fuel)
        if category is None:
            raise ValueError(f"No empirical fuel mapping for {key}")
        all_rows = self.tables[dimension]
        candidates = all_rows.loc[all_rows[dimension].eq(category)]
        sources = self.country_sources.get(country, (country,))
        selected = candidates.loc[candidates.country.isin(sources)]
        fallback = "country_category"
        if selected.empty:
            selected = candidates
            fallback = "all_countries_same_category"
        if selected.empty:
            raise ValueError(f"No empirical outage statistics for {key}")
        # Missing/corrupt observations are not silently replaced by no failures.
        numeric = ["N_FO", "TOT_FO_h", "FOH", "SH", "ACTH", "POH", "MOH", "cap_total_MW", "n_units"]
        values = selected[numeric].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(values.to_numpy(float)).all() or (values < 0).any().any():
            raise ValueError(f"Invalid empirical counts/exposures for {key}")
        sums = values.sum()
        events, duration = float(sums.N_FO), float(sums.TOT_FO_h)
        if (sums.ACTH <= 0 or sums.cap_total_MW <= 0 or sums.n_units <= 0
                or (events == 0) != (duration == 0) or (events == 0 and sums.FOH > 0)):
            raise ValueError(f"Inconsistent outage event counts/durations for {key}")
        mean_down = duration / events if events else 0.0
        service_for = float(sums.FOH / (sums.SH + sums.FOH)) if sums.SH + sums.FOH else 0.0
        weighted = pd.to_numeric(selected.wFOR, errors="raise").to_numpy(float)
        if not np.isfinite(weighted).all() or ((weighted < 0) | (weighted > 1)).any():
            raise ValueError(f"Invalid wFOR for {key}")
        weighted_for = float(np.average(weighted, weights=values.cap_total_MW))
        # FOR's service-hour denominator is not calendar exposure (notably OCGT).
        # Planned full outages are excluded here because they are imposed separately.
        up_exposure = float(sums.ACTH - sums.POH - sums.MOH - sums.FOH)
        if up_exposure <= 0:
            raise ValueError(f"No positive non-maintenance up exposure for {key}")
        if self.rate_basis == "calendar_exposure":
            failure = events / up_exposure
        else:
            # CSV rounds FOR to four decimals; retain rare observed FO events.
            q = weighted_for if weighted_for > 0 or events == 0 else service_for
            if q >= 1 or (events == 0 and q > 0):
                raise ValueError(f"Cannot calibrate weighted FOR/duration for {key}")
            failure = q / ((1.0 - q) * mean_down) if q > 0 else 0.0
        repair = 1.0 / mean_down if mean_down > 0 else 0.0
        q = failure / (failure + repair) if failure else 0.0
        result = {
            "statistics_dimension": dimension, "statistics_category": category,
            "statistics_countries": ",".join(sorted(selected.country.astype(str))),
            "parameter_fallback": fallback, "rate_basis": self.rate_basis,
            "observed_units": int(sums.n_units), "observed_events": int(events),
            "observed_event_hours": duration, "calendar_up_exposure_h": up_exposure,
            "mean_down_h": mean_down, "failure_rate_per_h": failure,
            "repair_rate_per_h": repair, "stationary_down_probability": q,
            "source_weighted_for": weighted_for, "source_pooled_for": service_for,
            "small_sample": bool(sums.n_units < 5 or events < 10),
        }
        self.cache[key] = result
        return dict(result)

    def _monthly_for_unit(self, country: str, fuel: str, technology: str, month: int) -> dict:
        """Use MOY occupation hours without treating monthly fragments as events.

        The statistics producer starts another counted event at each month
        boundary. Consequently MOY TOT_FO_h/N_FO is NOT a full-event duration.
        Keep the ALL mean duration and calibrate lambda_m = mu_ALL * FOH_m/up_m.
        With complete observations, exposure-weighted monthly lambdas recover
        the ALL event rate. The local equilibrium probability is a calibration
        quantity; actual monthly occupation also depends on preceding months.
        """
        if self.seasonality != "month_of_year":
            raise ValueError("Monthly parameters require seasonality=month_of_year")
        if isinstance(month, bool) or not isinstance(month, (int, np.integer)) or month not in range(1, 13):
            raise ValueError("month must be an integer in 1..12")
        key = (country, fuel, technology, int(month))
        if key in self.cache:
            return dict(self.cache[key])
        annual = self.for_unit(country, fuel, technology)
        dimension, category = annual["statistics_dimension"], annual["statistics_category"]
        rows = self.monthly_tables[dimension]
        # Pool observed monthly exposures within the annual country pool. Missing
        # countries are recorded, never assigned invented zero-outage exposure.
        # One unobserved member must not discard all other countries' seasonality.
        countries = annual["statistics_countries"].split(",")
        selected = rows.loc[rows[dimension].eq(category) & rows.country.isin(countries)
                            & rows.month.eq(int(month))]
        result = {**annual, "month": int(month), "seasonality": "month_of_year",
                  "duration_source": "ALL_event_duration_without_additional_month_splitting",
                  "annual_failure_rate_per_h": annual["failure_rate_per_h"],
                  "annual_stationary_down_probability": annual["stationary_down_probability"],
                  "monthly_parameter_source": "MOY_occupation_hours",
                  "monthly_fallback_reason": "", "monthly_up_exposure_h": None,
                  "monthly_forced_hours": None, "monthly_observed_units": None,
                  "monthly_source_weighted_for": None,
                  "monthly_statistics_countries": ",".join(sorted(selected.country.astype(str))),
                  "monthly_missing_countries": ",".join(sorted(set(countries) - set(selected.country)))}

        def fallback(reason):
            result.update(monthly_parameter_source="ALL_fallback", monthly_fallback_reason=reason)
            self.cache[key] = result
            return dict(result)

        if selected.empty:
            return fallback("missing_month_observations_in_annual_country_pool")
        numeric = ["FOH", "SH", "ACTH", "POH", "MOH", "cap_total_MW", "n_units"]
        values = selected[numeric].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(values.to_numpy(float)).all() or (values < 0).any().any():
            raise ValueError(f"Invalid monthly counts/exposures for {key}")
        up_by_country = values.ACTH - values.POH - values.MOH - values.FOH
        if (up_by_country < 0).any():
            raise ValueError(f"Negative monthly up exposure for {key}")
        sums = values.sum()
        up, down = float(up_by_country.sum()), float(sums.FOH)
        result.update(monthly_up_exposure_h=up, monthly_forced_hours=down,
                      monthly_observed_units=int(sums.n_units))
        if up == 0:
            if down > 0:
                raise ValueError(f"Positive monthly FO without up exposure for {key}")
            return fallback("no_nonmaintenance_monthly_up_exposure")
        if sums.cap_total_MW <= 0 or sums.n_units <= 0:
            raise ValueError(f"No observed monthly capacity/units for {key}")
        weighted = pd.to_numeric(selected.wFOR, errors="raise").to_numpy(float)
        if np.isinf(weighted).any() or ((weighted[np.isfinite(weighted)] < 0)
                                      | (weighted[np.isfinite(weighted)] > 1)).any():
            raise ValueError(f"Invalid monthly wFOR for {key}")
        weighted_for = (float(np.average(weighted, weights=values.cap_total_MW))
                        if np.isfinite(weighted).all() else None)
        result["monthly_source_weighted_for"] = weighted_for
        mean_down = annual["mean_down_h"]
        if down > 0 and mean_down <= 0:
            raise ValueError(f"Monthly FO hours contradict zero ALL duration for {key}")
        if self.rate_basis == "calendar_exposure":
            failure = down / (up * mean_down) if down > 0 else 0.0
        else:
            if weighted_for is None:
                return fallback("undefined_monthly_service_hour_FOR")
            # Retain rare observed FO hours if the source rounded wFOR to zero.
            q = weighted_for if weighted_for > 0 or down == 0 else down / (sums.SH + down)
            if q >= 1 or (q > 0 and mean_down <= 0):
                raise ValueError(f"Cannot calibrate monthly weighted FOR/duration for {key}")
            failure = q / ((1.0 - q) * mean_down) if q > 0 else 0.0
        repair = annual["repair_rate_per_h"]
        result.update(failure_rate_per_h=failure,
                      stationary_down_probability=failure / (failure + repair) if failure else 0.0)
        self.cache[key] = result
        return dict(result)


def unit_rng(seed: int, unit_id: str, scenario: str) -> np.random.Generator:
    """Stable even if row order, fleet size or Python's hash seed changes."""
    digest = hashlib.sha256(f"{int(seed)}|{scenario}|{unit_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


def simulate_full_outages(hours: int, failure_rate: float, mean_down_h: float,
                          rng: np.random.Generator) -> tuple[np.ndarray, list[dict]]:
    """Alternating exponential up/down states; integrate overlaps per hour.

    Stationary initial state, continuous across all months. A latent event can
    continue during maintenance and beyond the last hour; maintenance never
    repairs or resets it. The recorded last event retains its uncensored end.
    """
    if hours <= 0 or not np.isfinite([failure_rate, mean_down_h]).all() or min(failure_rate, mean_down_h) < 0:
        raise ValueError("Invalid outage simulation horizon/rates")
    fraction = np.zeros(hours, dtype=np.float32)
    if failure_rate == 0:
        return fraction, []
    if mean_down_h <= 0:
        raise ValueError("Positive failure rate needs a positive mean repair duration")
    q = failure_rate * mean_down_h / (1.0 + failure_rate * mean_down_h)
    initially_down = bool(rng.random() < q)
    start = 0.0 if initially_down else float(rng.exponential(1.0 / failure_rate))
    events = []
    while start < hours:
        end = start + float(rng.exponential(mean_down_h))
        first, stop = int(np.floor(start)), min(hours, int(np.ceil(end)))
        if stop > first:
            indices = np.arange(first, stop)
            overlap = np.minimum(indices + 1.0, end) - np.maximum(indices, start)
            fraction[first:stop] += overlap.astype(np.float32)
        events.append({"start_hour": start, "end_hour": end,
                       "left_censored": initially_down and start == 0., "right_censored": end > hours})
        start = end + float(rng.exponential(1.0 / failure_rate))
    return np.clip(fraction, 0., 1.), events


def _monthly_segments(months, failure_rates, mean_down_h):
    """Build segments in model hours, including the split April of w17_w16."""
    months = np.asarray(months)
    rates = np.asarray(failure_rates, dtype=float)
    if (months.ndim != 1 or not len(months) or not np.issubdtype(months.dtype, np.integer)
            or ((months < 1) | (months > 12)).any()):
        raise ValueError("months must be a nonempty integer vector in 1..12")
    if rates.shape != (12,) or not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError("failure_rates must contain 12 finite nonnegative monthly rates")
    if not np.isfinite(mean_down_h) or mean_down_h < 0 or (rates.any() and mean_down_h == 0):
        raise ValueError("Positive monthly failure rates need a positive finite mean duration")
    boundaries = np.r_[0, np.flatnonzero(months[1:] != months[:-1]) + 1, len(months)]
    segment_months = months[boundaries[:-1]]
    return boundaries, segment_months, rates[segment_months - 1]


def monthly_outage_expectation(months, failure_rates, mean_down_h) -> dict:
    """Exact periodic CTMC probabilities, including carryover between months.

    Each segment maps p to a*p+b. Their composition over the model year maps
    p to A*p+B, so periodicity fixes p0=B/(1-A). Integration gives expected
    monthly occupation, which need not equal the local equilibrium q_m.
    Maintenance does not alter this latent clock; it is overlaid afterwards.
    """
    boundaries, segment_months, rates = _monthly_segments(months, failure_rates, mean_down_h)
    widths = np.diff(boundaries)
    mu = 1.0 / mean_down_h if mean_down_h else 0.0
    total_rates = rates + mu
    q = np.divide(rates, total_rates, out=np.zeros_like(rates), where=total_rates > 0)
    decay = np.exp(-total_rates * widths)
    one_minus_decay = -np.expm1(-total_rates * widths)
    b = 0.0
    for a_j, b_j in zip(decay, q * one_minus_decay):
        b = a_j * b + b_j
    denominator = -np.expm1(-float(np.dot(total_rates, widths)))
    p0 = float(np.clip(b / denominator, 0.0, 1.0)) if denominator > 0 else 0.0
    p, hours_down, hours_month = p0, np.zeros(12), np.zeros(12)
    for month, width, rate, equilibrium, a_j, delta in zip(
            segment_months, widths, total_rates, q, decay, one_minus_decay):
        integral = equilibrium * width + (p - equilibrium) * delta / rate if rate else p * width
        hours_down[month - 1] += integral
        hours_month[month - 1] += width
        p = equilibrium + (p - equilibrium) * a_j
    averages = np.divide(hours_down, hours_month, out=np.full(12, np.nan), where=hours_month > 0)
    return {"initial_down_probability": p0,
            "expected_down_probability": float(hours_down.sum() / widths.sum()),
            "expected_down_probability_by_month": [float(v) if np.isfinite(v) else None for v in averages],
            "hours_by_month": hours_month.astype(int).tolist()}


def simulate_monthly_full_outages(months: np.ndarray, failure_rates: np.ndarray, mean_down_h: float,
                                  rng: np.random.Generator) -> tuple[np.ndarray, list[dict]]:
    """Continuous full outages with monthly failure hazards and ALL repair times.

    For each available spell draw Exp(1) cumulative hazard exactly once, then
    consume it across month segments. Changing month never redraws a clock or
    repairs a unit. Full repair durations retain their uncensored event ends.
    Model-hour offsets deliberately omit February 29 just like CEP chronology.
    """
    boundaries, _, rates = _monthly_segments(months, failure_rates, mean_down_h)
    hours = int(boundaries[-1])
    fraction = np.zeros(hours, dtype=np.float32)
    if not rates.any():
        return fraction, []
    p0 = monthly_outage_expectation(months, failure_rates, mean_down_h)["initial_down_probability"]

    def next_failure(at):
        if at >= hours:
            return float("inf")
        hazard = float(rng.exponential(1.0))
        segment = int(np.searchsorted(boundaries[1:], at, side="right"))
        for index in range(segment, len(rates)):
            duration = float(boundaries[index + 1] - at)
            rate = float(rates[index])
            if rate > 0 and hazard < rate * duration:
                return at + hazard / rate
            hazard -= rate * duration
            at = float(boundaries[index + 1])
        return float("inf")

    initially_down = bool(rng.random() < p0)
    start = 0.0 if initially_down else next_failure(0.0)
    events = []
    while start < hours:
        end = start + float(rng.exponential(mean_down_h))
        first, stop = int(np.floor(start)), min(hours, int(np.ceil(end)))
        if stop > first:
            indices = np.arange(first, stop)
            overlap = np.minimum(indices + 1.0, end) - np.maximum(indices, start)
            fraction[first:stop] += overlap.astype(np.float32)
        events.append({"start_hour": start, "end_hour": end,
                       "left_censored": initially_down and start == 0.0, "right_censored": end > hours})
        start = next_failure(end)
    return np.clip(fraction, 0.0, 1.0), events


def compose_availability(planned_unavailable: np.ndarray, forced_unavailable: np.ndarray):
    """Overlay latent forced events on the capacity left after maintenance.

    For planned share ``m`` and forced share ``f``, available capacity is
    ``(1-m)*(1-f)`` and the additional forced loss is ``(1-m)*f``. Thus full
    maintenance always gives zero availability and zero additional forced loss;
    it does not reset the underlying simulated event. All values are fractions
    of nominal capacity, composed before any fleet or time aggregation.
    """
    m, f = np.asarray(planned_unavailable), np.asarray(forced_unavailable)
    if m.shape != f.shape or not np.isfinite(m).all() or not np.isfinite(f).all():
        raise ValueError("Maintenance/forced arrays need matching finite shapes")
    if ((m < 0) | (m > 1) | (f < 0) | (f > 1)).any():
        raise ValueError("Unavailable shares must be in [0,1]")
    additional = (1.0 - m) * f
    available = (1.0 - m) * (1.0 - f)
    return available.astype(np.float32), additional.astype(np.float32)
