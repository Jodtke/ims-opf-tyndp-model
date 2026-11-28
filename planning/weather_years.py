"""Prepare persisted weather selections for stochastic or deterministic CEP.

All metrics use the target-year system: TYNDP load per weather year minus the
NT capacities of PV, rooftop PV, onshore and offshore wind times the PECD
profiles, aggregated to model countries. CE is the set of model countries whose
AC buses lie in the CESA synchronous area.

- high residual load: maximum of the 168-h rolling mean of RL_CE,
- low residual load: sum of max(0, theta - RL_CE), theta = quantile of RL_CE
  over all weather years,
- spatial imbalance: 1/2 sum_t sum_c |RL_c - L_c / L_EU * RL_EU|,
- typical: medoid in the standardised space of the annual mean CF per
  technology, the mean RL_CE and the three metrics above.

The metrics above belong to ``representative_extremes``: one typical and
three distinct extreme years. A repeated extreme is replaced by the next rank.
For ``otero22``, otero_weather.py instead detects daily events and ranks whole
planning periods by their total severity; the selected period has weight one.
Both paths keep full chronology and perform no TSAM representative-day reduction.

Run in the configured environment:
    python -m planning.weather_years --config planning/configs/cep_maintenance_paper_k128.yaml
"""

# Method and data references
# Related work (not implemented here):
# - kittel2024: Kittel and Schill (2024), measuring Dunkelflaute events.
# - ohlendorf2020: Ohlendorf and Schill (2020), frequency and duration of low-wind
#   events.
# - duinen2026: van Duinen et al. (2026), simulated annealing for representative weather
#   periods.

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planning.common import load_settings, network_country_map, read_table, write_json, year_path  # noqa: E402
from planning.tyndp_profiles import national_load, national_res_generation, zone_capacities  # noqa: E402
from tyndp_common.sources import pecd_calendar_provenance  # noqa: E402

LOG = logging.getLogger(__name__)
EXTREME_ROLES = ("high_residual_load", "low_residual_load", "spatial_imbalance")


def weather_year_metrics(
    load: dict[int, pd.DataFrame],
    generation: dict[str, dict[int, pd.DataFrame]],
    capacity: pd.DataFrame,
    ce_countries: list[str],
    *,
    rolling_hours: int,
    low_quantile: float,
) -> pd.DataFrame:
    """Compute the four-year stochastic selection metrics from hourly MW series."""
    years = sorted(load)
    countries = sorted(set().union(*(frame.columns for frame in load.values())))
    residual: dict[int, pd.DataFrame] = {}
    for wy in years:
        res = sum(
            (
                generation[tech][wy].reindex(columns=countries, fill_value=0.0)
                for tech in generation
                if wy in generation[tech]
            ),
            start=pd.DataFrame(0.0, index=range(8760), columns=countries),
        )
        residual[wy] = load[wy].reindex(columns=countries, fill_value=0.0) - res
    ce = [c for c in countries if c in set(ce_countries)]
    theta = float(np.quantile(np.concatenate([residual[wy][ce].sum(axis=1).to_numpy() for wy in years]), low_quantile))

    rows = []
    for wy in years:
        rl = residual[wy]
        rl_ce = rl[ce].sum(axis=1)
        load_c = load[wy].reindex(columns=countries, fill_value=0.0)
        load_eu = load_c.sum(axis=1).replace(0.0, np.nan)
        expected = load_c.div(load_eu, axis=0).mul(rl.sum(axis=1), axis=0).fillna(0.0)
        row = {
            "weather_year": wy,
            "high_residual_load": float(rl_ce.rolling(rolling_hours, min_periods=rolling_hours).mean().max()),
            "peak_residual_load_ce": float(rl_ce.max()),
            "low_residual_load": float(np.maximum(0.0, theta - rl_ce).sum()),
            "spatial_imbalance": float(0.5 * (rl - expected).abs().to_numpy().sum()),
            "mean_residual_load_ce": float(rl_ce.mean()),
        }
        for tech, per_year in generation.items():
            cap = float(capacity.loc[capacity["technology"].eq(tech), "capacity_mw"].sum())
            energy = float(per_year[wy].to_numpy().sum()) if wy in per_year else 0.0
            row[f"mean_cf_{tech}"] = energy / (cap * 8760.0) if cap > 0.0 else np.nan
        rows.append(row)
    metrics = pd.DataFrame(rows).set_index("weather_year")
    metrics.attrs["low_residual_threshold_mw"] = theta
    return metrics


def select_weather_years(metrics: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """Choose distinct stochastic scenarios and attach configured probabilities."""
    chosen: dict[str, int] = {}
    for role in EXTREME_ROLES:
        ranking = metrics[role].sort_values(ascending=False, kind="stable")
        if role == "high_residual_load":
            ranking = metrics.sort_values([role, "peak_residual_load_ce"], ascending=False, kind="stable")[role]
        for wy in ranking.index:
            if int(wy) not in chosen.values():
                chosen[role] = int(wy)
                break
    features = [c for c in metrics.columns if c.startswith("mean_cf_")] + [
        "mean_residual_load_ce",
        *EXTREME_ROLES,
    ]
    space = metrics[features].astype(float)
    space = space.loc[:, space.std(ddof=0) > 0.0]
    z = (space - space.mean()) / space.std(ddof=0)
    distance = np.sqrt(((z - z.median()) ** 2).sum(axis=1))
    candidates = distance.drop(index=list(chosen.values()), errors="ignore").sort_values(kind="stable")
    chosen = {"typical": int(candidates.index[0]), **chosen}
    rows = []
    for role, wy in chosen.items():
        rows.append({"weather_year": wy, "role": role, "weight": float(weights[role]), **metrics.loc[wy].to_dict()})
    selection = pd.DataFrame(rows)
    selection["weight"] = selection["weight"] / selection["weight"].sum()
    selection["distance_to_median"] = selection["weather_year"].map(distance)
    return selection


def ce_model_countries(grid_dir: Path) -> list[str]:
    """Identify CESA from the reduced network's AC buses, excluding DC-only buses."""
    buses = read_table(grid_dir / "buses.csv")
    ac = buses[~buses["dc"].astype(str).str.lower().isin(["t", "true", "1"])]
    area = ac.groupby("country")["sync_area"].agg(lambda s: s.value_counts().idxmax())
    return sorted(area[area.eq("CESA")].index.astype(str))


def italian_pv_provenance(settings, year, countries):
    """Bind a weather ranking containing Italy to its actual PV chronology."""
    if "IT" not in countries or int(year) not in (2030, 2040):
        return None
    from tyndp_common.sources import italian_pv_identity, italian_pv_path
    pecd = year_path(settings, "res.pecd_dir", year)
    return italian_pv_identity(italian_pv_path(pecd.parents[3], year))


def write_otero_selection(settings, year, load, generation, grid_dir):
    """Build the regional daily residual load used by the deterministic ranking."""
    from planning import otero_weather as otero
    config = settings["weather_years"]["otero"]
    region = config.get("region", "CESA")
    if region == "CESA":
        countries = ce_model_countries(grid_dir)
    elif region == "model":
        countries = sorted(next(iter(load.values())).columns)
    elif isinstance(region, list):
        countries = region
    else:
        raise ValueError("Otero region must be CESA, model, or explicit model-country codes")
    daily = otero.daily_residual_load(load, generation, countries)
    return write_otero_analysis(settings, year, daily, countries)


def write_otero_analysis(settings, year, daily, countries):
    """Write a complete ranking from validated daily residual-load inputs."""
    from planning import otero_weather as otero
    from planning.chronology import calendar, period_metadata
    mode = calendar(settings)
    config = settings["weather_years"]["otero"]
    region = config.get("region", "CESA")
    years = sorted(set(daily.index.year))
    if years != sorted(settings["weather_years"]["years"]):
        raise ValueError("Daily Otero inputs do not cover the configured reference weather years")
    severity_mode = config.get("severity", "otero_absolute")
    result = otero.analyse(daily, config.get("percentile", .90), severity_mode=severity_mode, calendar=mode)
    selection = otero.select(result, config, year)
    selection["calendar"] = mode
    pecd_calendar = pecd_calendar_provenance(years)
    imputed_dates = pd.DatetimeIndex([f"{wy}-12-31" for wy in pecd_calendar["leap_weather_years"]])
    selected_period = period_metadata(int(selection.weather_year.iloc[0]), mode)
    period_start, period_end = pd.Timestamp(selected_period["start"]), pd.Timestamp(selected_period["end_inclusive"])
    imputed_in_period = imputed_dates[(imputed_dates >= period_start) & (imputed_dates <= period_end)]
    event_imputed_dates, selected_imputed_event_ids = [], []
    for event in result.events.itertuples(index=False):
        start, end = pd.Timestamp(event.start), pd.Timestamp(event.end)
        affected = imputed_dates[(imputed_dates >= start) & (imputed_dates <= end)]
        event_imputed_dates.append(affected.strftime("%Y-%m-%d").tolist())
        if len(affected) and start <= period_end and end >= period_start:
            selected_imputed_event_ids.append(int(event.event_id))
    result.events["imputed_res_days"] = [len(dates) for dates in event_imputed_dates]
    result.events["imputed_res_dates"] = [",".join(dates) for dates in event_imputed_dates]
    sensitivities = []
    for percentile in sorted(set([result.percentile, *config.get("sensitivity_percentiles", [])])):
        sensitivity = result if percentile == result.percentile else otero.analyse(
            daily, percentile, severity_mode=severity_mode, calendar=mode)
        sensitivities.append(sensitivity.metrics.reset_index())
    path = year_path(settings, "weather_years.selection_csv", year)
    path.parent.mkdir(parents=True, exist_ok=True)
    selection.to_csv(path, index=False)
    result.metrics.to_csv(path.with_name(path.stem + "_metrics.csv"))
    result.events.to_csv(path.with_name(path.stem + "_events.csv"), index=False)
    daily.to_csv(path.with_name(path.stem + "_daily.csv"))
    pd.concat(sensitivities, ignore_index=True).to_csv(path.with_name(path.stem + "_sensitivity.csv"), index=False)
    write_json(path.with_suffix(".json"), {
        "method": "otero22", "target_year": int(year), "region": region, "model_countries": countries,
        "reference_weather_years": years, "percentile": result.percentile,
        "threshold_mw": result.threshold_mw, "sigma_mw": result.sigma_mw,
        "severity": result.severity_mode, "year_allocation": "inclusive_event_duration_share",
        "event_minimum_days": 1, "allowed_interruption_days": 1,
        "annual_ranking": "sum_of_event_severities; Biewald-type extension of Otero event definition",
        "threshold_calibration": "not_fitted_to_ENS", "selected_weather_year": int(selection.weather_year.iloc[0]),
        "planning_calendar": mode,
        "selected_period": selected_period,
        "ranked_periods": result.metrics.index.astype(int).tolist(),
        "selection_role": str(selection.role.iloc[0]), "daily_input_sha256": otero.series_digest(daily),
        "calendar": "8760 hours, Feb 29 omitted; consecutive source years joined",
        "pecd_calendar": pecd_calendar,
        "italian_pv_chronology": italian_pv_provenance(settings, year, countries),
        "pecd_imputation_diagnostics": {
            "imputed_res_dates": imputed_dates.strftime("%Y-%m-%d").tolist(),
            "selected_period_imputed_res_dates": imputed_in_period.strftime("%Y-%m-%d").tolist(),
            "selected_period_event_ids_with_imputed_res": selected_imputed_event_ids,
            "selected_period_events_include_imputation": bool(selected_imputed_event_ids),
        },
        "references": ["https://doi.org/10.1016/j.renene.2022.10.091", "https://doi.org/10.1088/2753-3751/adcf29"],
        "limitations": ["Weather-severity proxy, not an ENS or adequacy certificate",
                        "Events crossing the selected planning-period boundary are truncated in CEP"],
    })
    LOG.info("Otero %s: selected %s, percentile=%s, ranking=%s", year, int(selection.weather_year.iloc[0]),
             result.percentile, result.metrics.sort_values("rank").head(5).total_severity.to_dict())
    return selection


def run(settings: dict, year: int) -> pd.DataFrame:
    """Read target-system weather data and write the configured selection method."""
    grid_dir = year_path(settings, "grid_dir", year)
    cluster_map = network_country_map(grid_dir)
    config = settings["weather_years"]
    years = [int(y) for y in config["years"]]
    LOG.info("reading TYNDP load and PECD profiles for %s, %d weather years", year, len(years))
    load = national_load(year_path(settings, "load_dir", year), year, cluster_map, years)
    capacities = zone_capacities(
        year_path(settings, "res.solar_capacity_csv", year), year_path(settings, "res.wind_capacity_csv", year), year
    )
    generation = national_res_generation(year_path(settings, "res.pecd_dir", year), capacities, cluster_map, years)
    method = config.get("method", "representative_extremes")
    if method == "otero22":
        return write_otero_selection(settings, year, load, generation, grid_dir)
    if method != "representative_extremes":
        raise ValueError(f"Unknown weather selection method: {method}")
    metrics = weather_year_metrics(
        load,
        generation,
        capacities,
        ce_model_countries(grid_dir),
        rolling_hours=int(config["rolling_hours"]),
        low_quantile=float(config["low_residual_quantile"]),
    )
    selection = select_weather_years(metrics, config["weights"])
    selection["target_year"] = int(year)
    selection["low_residual_threshold_mw"] = metrics.attrs["low_residual_threshold_mw"]
    path = year_path(settings, "weather_years.selection_csv", year)
    path.parent.mkdir(parents=True, exist_ok=True)
    selection.to_csv(path, index=False)
    metrics.to_csv(path.with_name(path.stem + "_metrics.csv"))
    LOG.info("weather years %s: %s", year, dict(zip(selection["role"], selection["weather_year"])))
    return selection


def read_selection(settings: dict, year: int) -> pd.DataFrame:
    """Load a selection and reject stale deterministic provenance before solving.

    A weather-year integer alone is not an input identity: the region, percentile,
    severity convention and seasonal boundary must also match the current setup.
    """
    path = year_path(settings, "weather_years.selection_csv", year)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run planning/weather_years.py first")
    selection = pd.read_csv(path)
    if settings["weather_years"].get("method") == "otero22":
        import json

        from planning.chronology import calendar, period_metadata
        from planning.otero_weather import selected_year
        config = settings["weather_years"]["otero"]
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if metadata.get("invalidated_reason") or metadata.get("status") == "invalidated":
            reason = metadata.get("invalidated_reason") or "explicitly marked invalidated"
            raise ValueError(f"Invalidated Otero selection {path}: {reason}; regenerate after correcting its sources")
        if metadata.get("pecd_calendar") != pecd_calendar_provenance(settings["weather_years"]["years"]):
            raise ValueError(f"Stale PECD calendar provenance in Otero selection {path}; regenerate planning.weather_years")
        if metadata.get("italian_pv_chronology") != italian_pv_provenance(settings, year, metadata.get("model_countries", [])):
            raise ValueError(f"Stale Italian PV chronology in Otero selection {path}; regenerate planning.weather_years")
        expected_year = selected_year(config, year)
        if (len(selection) != 1 or float(selection.weight.iloc[0]) != 1.
                or selection.get("method", pd.Series(dtype=str)).tolist() != ["otero22"]
                or metadata.get("method") != "otero22" or metadata.get("target_year") != int(year)
                or metadata.get("percentile") != config.get("percentile", .90)
                or metadata.get("severity") != config.get("severity", "otero_absolute")
                or selection.get("severity_mode", pd.Series(dtype=str)).tolist() != [config.get("severity", "otero_absolute")]
                or metadata.get("region") != config.get("region", "CESA")
                or metadata.get("reference_weather_years") != sorted(settings["weather_years"]["years"])
                or metadata.get("selected_weather_year") != int(selection.weather_year.iloc[0])
                or metadata.get("planning_calendar", "calendar_year") != calendar(settings)
                or (calendar(settings) != "calendar_year" and (
                    selection.get("calendar", pd.Series(dtype=str)).tolist() != [calendar(settings)]
                    or metadata.get("selected_period") != period_metadata(int(selection.weather_year.iloc[0]), calendar(settings))))
                or (expected_year is not None and expected_year != int(selection.weather_year.iloc[0]))
                or (expected_year is None and selection.role.iloc[0] != "otero_extreme")):
            raise ValueError("Stale or inconsistent Otero selection; regenerate planning.weather_years")
    return selection


def main() -> None:
    """Write weather-selection evidence for the requested or configured target years."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", default=None)
    args = parser.parse_args()
    settings = load_settings(args.config)
    for year in args.years or settings["horizons"]:
        run(settings, int(year))


if __name__ == "__main__":
    main()
