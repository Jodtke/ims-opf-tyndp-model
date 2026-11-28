"""Configuration, identifiers and small helpers shared by the CEP modules.

Paths in the YAML may contain the placeholders ``{project_root}``,
``{data_root}``, ``{input_root}``, ``{output_root}``, ``{year}`` and ``{network_case}``. They are
resolved per target year by :func:`year_path`.
"""

from __future__ import annotations

import errno
import json
import logging
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from grid.pipeline_config import deep_merge, load_yaml_like  # noqa: E402
from planning.res_dispatch import validate_res_dispatch_mode  # noqa: E402
from planning.scaling import SolverScaling  # noqa: E402
from tyndp_common.countries import normalize_source_country  # noqa: E402
from tyndp_common.country_clusters import (  # noqa: E402
    CountryClusterMap,
    derive_network_country_map,
    map_country_code,
    merge_country_cluster_maps,
    read_country_cluster_map,
)

LOG = logging.getLogger(__name__)

RES_CARRIERS = ("pv", "onwind", "offwind")
GAS_CARRIERS = ("ccgt", "ocgt")
PLANNED_CARRIERS = (*RES_CARRIERS, *GAS_CARRIERS, "bess")
HOURS_PER_YEAR = 8760
HOURS_PER_WEEK = 168

DEFAULTS: dict[str, Any] = {
    "network_case": "fcrucopf_res_ward_without_A3_128k",
    "variant_suffix": "_cep",
    "horizons": [2030, 2040],
    "base_year": 2025,
    "output_root": "{project_root}/planning_cep",
    "input_root": "{output_root}/inputs",
    "fc_ruc_src": None,
    "thermal_outages": {
        "enabled": False,
        "seed": 131295,
        "rate_basis": "calendar_exposure",
        # Preserve explicitly annual legacy scenarios; deterministic configs use MOY.
        "seasonality": "annual",
        "statistics_dir": "{project_root}/powerplants/forced_outages",
        "reference_units_csv": None,
        # Optional explicit target-year -> preceding maintenance fleet/run.
        # Each entry requires reference_units_csv, run_dir and calendar_year.
        "maintenance_sources": {},
        "simulation_units_csv": None,
        "output_dir": "{input_root}/{year}/availability",
        "allow_country_fuel_proxy": False,
        "maintenance": {
            "run_dir": None,
            "format": "native",
            "calendar_year": 2025,
            "schedule_csv": "maint_units_linemaint.csv",
            "units_csv": "opf_thermal_units.csv",
            "week_mapping_csv": "opf_maintenance_year_week_mapping.csv",
            "metrics_csv": "run_metrics_linemaint.csv",
            "hourly_csv": "planned_thermal_availability_hourly.csv",
        },
    },
    "normal": {
        "timeseries_root": "{project_root}/timeseries/fcrucopf",
        "powerplants_root": "{project_root}/powerplants",
        "frequency_reserve_root": "{project_root}/frequency_reserve",
        "inertia_factors_path": "{project_root}/inertia_factors_entsoe.csv",
        "country_reductions": "{project_root}/country_reductions.csv",
        # Load-share electrolyser split of the normal variant; read when present.
        "electrolyser_bus_csv": "{project_root}/electrolyser/target_year_{year}/{network_case}/electrolyser_bus.csv",
        "exogenous_res_technologies": ["pv_rooftop", "csp"],
        # CSP steam turbines are synchronous; fc-ruc-dcopf uses 3.5 s on the dispatched MW.
        "csp_inertia_h_s": 3.5,
        "planned_thermal": {
            "ccgt": {"fuel_type": "Gas", "technology": "CCGT"},
            "ocgt": {"fuel_type": "Gas", "technology": "OCGT"},
        },
    },
    "grid_dir": "{project_root}/grid/target_year_{year}/{network_case}",
    "res": {
        "atlite_dir": "{project_root}/renewables/atlite_copy/corine_luisa_wdpa_onoff_acdc",
        "cells_dir": (
            "{project_root}/renewables/target_year_{year}/{network_case}/"
            "res_corine_luisa_wdpa_onoff_acdc/res_bus_cap_preprocessed"
        ),
        "classes_per_bus": 3,
        # Upper bound of the calibration factor Atlite -> PECD (see res_classes.py).
        "alpha_max": 10.0,
        # Zero small dimensionless class CFs after calibration and time aggregation.
        "capacity_factor_zero_threshold": 1e-5,
        "pecd_dir": "{data_root}/raw/res/tyndp2024/{year}",
        "solar_capacity_csv": "{data_root}/raw/res/tyndp2024/solar_power_{year}_tyndp2024.csv",
        "wind_capacity_csv": "{data_root}/raw/res/tyndp2024/wind_power_{year}_tyndp2024.csv",
    },
    "load_dir": "{data_root}/raw/load/tyndp2024/{year}",
    "targets": {
        "band": 0.05,
        "fix_eu_total": True,
        "site_limited_lower_bounds": [],
        "thermal_parameters_csv": "{project_root}/powerplants/thermal_parameters_{year}_consolidated.csv",
        # Market-node shares separate UK00 and UKNI while retaining the
        # consolidated national capacity totals and operating parameters.
        "thermal_capacity_csv": "{data_root}/raw/thermal/tyndp2024/thermal_parameters_{year}_tyndp2024.csv",
        "battery_csv": "{data_root}/raw/bess/tyndp2024/battery_{year}.csv",
        "scenario": "NationalTrends",
    },
    "brownfield": {
        "plants_csv": "{project_root}/grid/sources/xiong2025_v07/plants_with_bus.csv",
        "carriers": {
            "pv": {"Fueltype": ["Solar"], "exclude_Technology": ["CSP"]},
            "onwind": {"Fueltype": ["Wind"], "Technology": ["Onshore"]},
            "offwind": {"Fueltype": ["Wind"], "Technology": ["Offshore"]},
            "ccgt": {"Fueltype": ["Natural Gas"], "Technology": ["CCGT"]},
            "ocgt": {"Fueltype": ["Natural Gas"], "Technology": ["OCGT"]},
            "bess": {"Fueltype": ["Battery"]},
        },
        # Used only when technology-data has no lifetime for a carrier.
        "default_lifetime_years": {"pv": 35, "onwind": 30, "offwind": 30, "ccgt": 30, "ocgt": 30, "bess": 20},
    },
    "costs": {
        "technology_data_csv": "{input_root}/technology_data_v0.13.3/costs_{year}.csv",
        "discount_rate": 0.07,
        "technologies": {
            "pv": "solar-utility",
            "onwind": "onwind",
            "offwind": "offwind",
            "ccgt": "CCGT",
            "ocgt": "OCGT",
            "bess_inverter": "battery inverter",
            "bess_storage": "battery storage",
            "line": "HVAC overhead",
            "link_overhead": "HVDC overhead",
            "link_submarine": "HVDC submarine",
            "link_converter": "HVDC inverter pair",
        },
        "length_factor": 1.25,
        "value_of_lost_load_eur_per_mwh": 2.0e4,
    },
    "weather_years": {
        "method": "representative_extremes",
        "otero": {"region": "CESA", "percentile": .90, "severity": "otero_absolute", "selected_year": None,
                  "sensitivity_percentiles": [.90, .95, .98, .99]},
        "selection_csv": "{input_root}/{year}/weather_selection.csv",
        "weights": {"typical": 0.7, "high_residual_load": 0.1, "low_residual_load": 0.1, "spatial_imbalance": 0.1},
        "low_residual_quantile": 0.05,
        "rolling_hours": 168,
        "years": list(range(1982, 2017)),
    },
    "time": {"block_hours": 3},
    "network": {
        "s_max_pu": 0.7,
        "maintenance": {
            "enabled": False,
            "extension_policy": "proportional_corridor",
            "internal_source_members": "error",
            "raw_network_dir": "{project_root}/grid/raw/{year}",
        },
        "loss_tangents": 2,
        "impedance_iterations": {"min": 2, "max": 3, "tolerance": 0.02},
        "line_unit_size_mw": 1700.0,
        "line_threshold": 0.3,
        "line_parameter_templates_csv": (
            "{project_root}/grid/diagnostics/{year}/line_parameter_templates.csv"
        ),
        "expansion": {
            2030: {"enabled": False, "volume_factor": 1.0, "line_max_extension_mw": 0.0, "link_max_extension_mw": 0.0},
            2040: {"enabled": False, "volume_factor": 1.1, "line_max_extension_mw": 1700.0, "link_max_extension_mw": 2000.0},
        },
    },
    "stability": {
        # Off: RES, BESS and gas are placed without frequency security; the
        # system-split simulation allocates synthetic inertia afterwards. On:
        # RoCoF per synchronous area with generic synthetic inertia and the
        # FFR/FCR requirement (sensitivity).
        "enabled": False,
        "f0_hz": 50.0,
        "rocof_hz_per_s": 1.0,
        "reference_incident_mw": {
            "CESA": 3000.0,
            "NORDICS": 2000.0,
            "GB": 2000.0,
            "IE_NOIE": 600.0,
            "MALLORCA": 400.0,
            "CORSICA": 300.0,
            "SARDINIA": 1000.0,
        },
        "reserve_mw": {"CESA": 4000.0},
        "synthetic_inertia": {"enabled": True, "cost_eur_per_mws_a": None},
    },
    "hydrogen": {
        "commodity_prices_csv": "{data_root}/raw/prices/commodity_prices.csv",
        "price_eur_per_mwh_h2": None,
        # "optimised": the LP splits the country's NT electrolyser power over its
        # AC buses, each bus at most max_electrolyser_share_per_bus of it (at
        # least 1/n for a country with n buses). "load_share": fixed split by
        # annual load, from the normal variant's electrolyser_bus.csv when present.
        "electrolyser_allocation": "optimised",
        "max_electrolyser_share_per_bus": 0.25,
        # Weekly anchor level of the FC-RUC H2 store as share of its capacity;
        # must equal hydrogen_initial/terminal_soc_fraction of fc-ruc-dcopf.
        "reference_soc_fraction": 0.5,
    },
    # Legacy/external snapshots retain native units unless explicitly opted in.
    "numerics": {"unit_system": "native"},
    "formulation": {"res_dispatch": "classes"},
    "benders": {
        "enabled": False,
        "relative_gap": 1e-3,
        "absolute_gap_eur": .01,
        "max_iterations": 200,
        "time_limit_s": 604800.,
        "annual_time_limit_s": 7200.,
        "stabilization": {"enabled": True, "level_fraction": .5, "unrestricted_interval": 5},
        "adaptive_annual": {"enabled": True, "max_barrier_tolerance": 1e-4,
                            "initial_relative_gap": .01, "gap_fraction": .05,
                            "max_attempts": 3, "validation_reserve_fraction": .1,
                            "validation_reserve_s": 5.},
        "annual_budget": {"adaptive": True, "minimum_s": 900., "maximum_s": 14400.,
                          "runtime_factor": 1.5, "retry_factor": 1.75, "max_retries": 1},
        "checkpoint": {"enabled": False, "resume": True},
        "primal_tolerance": 1e-6,
        "require_unchanged_eu_totals": False,
    },
    "solver": {"Method": 2, "Crossover": 0, "BarConvTol": 1.0e-6},
    "deterministic": {"enabled": False},
    "thermal_parameter_imputation": {"countries": [], "historical_csv": None},
    "direct_lp": {"relative_gap": .01, "absolute_gap_eur": .01,
                  "primal_tolerance": 1e-6,
                  "physical_primal_tolerance": {"power_mw": 10., "energy_mwh": 10.,
                                                "transmission_volume_mw_km": 1.},
                  "max_attempts": 3, "min_barrier_tolerance": 1e-8},
    "production": {"wall_limit_s": 604800., "export_reserve_s": 3600.},
}


def load_settings(config_path: str | Path) -> dict[str, Any]:
    """Read the YAML (``extends`` supported) on top of :data:`DEFAULTS`."""
    path = Path(config_path).resolve()
    configured = load_yaml_like(path)
    # YAML accepts quoted horizon keys too; normalize before default merging
    # so a partial '2040' override still inherits its configured MW limits.
    if "expansion" in configured.get("network", {}):
        supplied_expansion = configured["network"]["expansion"]
        configured["network"]["expansion"] = {int(year): value for year, value in supplied_expansion.items()}
    settings = deep_merge(DEFAULTS, configured)
    # Certificate policies are complete maps, not partial default overrides.
    # In particular an archived MW/MWh policy must not acquire a newer MW-km
    # constraint merely because the current defaults gained that optional key.
    for section in ("direct_lp", "benders"):
        supplied = configured.get(section, {})
        if "physical_primal_tolerance" in supplied:
            settings[section]["physical_primal_tolerance"] = deepcopy(supplied["physical_primal_tolerance"])
    SolverScaling(settings["numerics"]["unit_system"])  # fail before expensive input loading
    validate_res_dispatch_mode(settings["formulation"]["res_dispatch"])
    from planning.chronology import calendar
    if calendar(settings) != "calendar_year" and not settings["deterministic"]["enabled"]:
        raise ValueError("The seasonal planning calendar currently requires deterministic CEP")
    for key in ("project_root", "data_root"):
        if not settings.get(key):
            raise ValueError(f"{path} must set {key}")
    settings["config_path"] = str(path)
    expansion = settings["network"]["expansion"]
    settings["network"]["expansion"] = {int(year): value for year, value in expansion.items()}
    # Frozen pre-switch configurations expressed expansion only through limits.
    # Preserve that meaning when reviewing old results; current YAMLs opt out
    # explicitly and require enabled: true to add capacity beyond the input grid.
    for year, supplied in configured.get("network", {}).get("expansion", {}).items():
        if "enabled" not in supplied:
            settings["network"]["expansion"][int(year)]["enabled"] = True
    for year in settings["network"]["expansion"]:
        network_expansion(settings, year)
    # Optional and absent from DEFAULTS, so existing configurations resolve to
    # exactly the same settings; a missing year means mode "all".
    if "tyndp_projects" in settings["network"]:
        projects = settings["network"]["tyndp_projects"] or {}
        if not isinstance(projects, dict):
            raise ValueError("network.tyndp_projects must map target years to policies")
        settings["network"]["tyndp_projects"] = {int(year): value for year, value in projects.items()}
        for year in settings["network"]["tyndp_projects"]:
            tyndp_project_policy(settings, year)
    return settings


TYNDP_PROJECT_MODES = ("all", "committed")
TYNDP_PROJECT_STATUSES = (
    "completed", "confirmed", "under_construction", "in_permitting",
    "planned_not_yet_permitting", "under_consideration",
)


def tyndp_project_policy(settings: dict[str, Any], year: int) -> dict[str, Any]:
    """Which TYNDP 2020 NT projects of the supplied target-year network count as built.

    ``all`` (default) keeps every project the grid pipeline added up to the
    target year. ``committed`` keeps projects commissioned after ``after_year``
    only if their TYNDP 2020 status is in ``statuses``; ``planning.tyndp_projects``
    removes the others from the baseline. With ``network.expansion.<year>.enabled``
    they become expansion options, otherwise they are simply absent.
    """
    policies = settings["network"].get("tyndp_projects") or {}
    supplied = policies.get(int(year), policies.get(str(year))) or {}
    if not isinstance(supplied, dict):
        raise ValueError(f"network.tyndp_projects.{year} must be a mapping")
    unknown = set(supplied) - {"mode", "after_year", "statuses", "raw_network_dir"}
    if unknown:
        raise ValueError(f"Unknown network.tyndp_projects.{year} fields: {sorted(unknown)}")
    mode = supplied.get("mode", "all")
    if mode not in TYNDP_PROJECT_MODES:
        raise ValueError(f"network.tyndp_projects.{year}.mode must be one of {TYNDP_PROJECT_MODES}")
    if mode == "all":
        return {"mode": "all"}
    after_year = supplied.get("after_year", 2030)
    if isinstance(after_year, bool) or int(after_year) != float(after_year) or not int(after_year) < int(year):
        raise ValueError(f"network.tyndp_projects.{year}.after_year must be an integer before {year}")
    statuses = supplied.get("statuses", ["under_construction"])
    if isinstance(statuses, str) or not set(statuses) <= set(TYNDP_PROJECT_STATUSES):
        raise ValueError(f"network.tyndp_projects.{year}.statuses must be a list of {TYNDP_PROJECT_STATUSES}")
    return {
        "mode": "committed",
        "after_year": int(after_year),
        "statuses": sorted(set(statuses)),
        "raw_network_dir": supplied.get(
            "raw_network_dir", "{project_root}/grid/raw/{year}"),
    }


def network_expansion(settings: dict[str, Any], year: int) -> dict[str, Any]:
    """Effective additional AC/HVDC capacity policy for one planning horizon.

    Disabling investment fixes capacities to the supplied TYNDP network plus
    any previous CEP carryover. It does not derate or remove existing circuits;
    the independent s_max_pu operating margin still applies. Keep configured
    extension limits intact so the user can activate them with one switch.
    """
    policies = settings["network"].get("expansion", {})
    policy = deepcopy(policies.get(int(year), policies.get(str(year), {})))
    enabled = policy.get("enabled", True)  # legacy fully supplied policy
    if not isinstance(enabled, bool):
        raise ValueError(f"network.expansion.{year}.enabled must be true or false")
    policy["enabled"] = enabled
    for key in ("line_max_extension_mw", "link_max_extension_mw"):
        value = float(policy.get(key, 0.))
        if not np.isfinite(value) or value < 0.:
            raise ValueError(f"network.expansion.{year}.{key} must be finite and nonnegative")
        policy[key] = value if enabled else 0.
    volume = policy.get("volume_factor")
    if volume is not None and (not np.isfinite(float(volume)) or float(volume) < 1.):
        raise ValueError(f"network.expansion.{year}.volume_factor must be at least one")
    policy["volume_factor"] = float(volume) if enabled and volume is not None else None
    return policy


def format_path(value: str | Path | None, settings: dict[str, Any], *, year: int | None = None) -> Path | None:
    """Expand roots in dependency order: project/data, output, then input.

    Prepared inputs and results use independent roots. Resolving input_root
    before the final value preserves their separation on local or shared storage.
    """
    if value in (None, ""):
        return None
    context = {
        "project_root": str(settings["project_root"]).rstrip("\\/"),
        "data_root": str(settings["data_root"]).rstrip("\\/"),
        "network_case": settings["network_case"],
        "year": "" if year is None else int(year),
    }
    output_root = str(settings.get("output_root") or "").format(**context)
    context["output_root"] = output_root.rstrip("\\/")
    input_root = str(settings.get("input_root") or "{output_root}/inputs").format(**context)
    context["input_root"] = input_root.rstrip("\\/")
    return Path(str(value).format(**context).replace("\\", "/"))


def year_path(settings: dict[str, Any], dotted_key: str, year: int | None = None) -> Path | None:
    """Resolve a (possibly nested) path setting such as ``res.pecd_dir``."""
    node: Any = settings
    for part in dotted_key.split("."):
        node = node[part]
    return format_path(node, settings, year=year)


def output_dir(settings: dict[str, Any], year: int | None = None) -> Path:
    """Return the result root, optionally scoped to one target year/network."""
    root = format_path(settings["output_root"], settings, year=year)
    assert root is not None
    if year is None:
        return root
    if settings.get("storage_layout") == "compact":
        if list(map(int, settings["horizons"])) != [int(year)]:
            raise ValueError("Compact CEP storage requires one target year per result directory")
        return root / "results"
    return root / f"target_year_{int(year)}" / settings["network_case"]


def network_checkpoint_dir(settings: dict[str, Any], run_dir: Path, year: int | str) -> Path:
    """One checkpoint for a compact single-year run; retain multi-year support."""
    return (Path(run_dir) / "checkpoint" if settings.get("storage_layout") == "compact"
            else Path(run_dir) / "network_iterations" / f"target_year_{year}")


def model_inputs_dir(settings: dict[str, Any], year: int, *, for_write: bool = False) -> Path:
    """Locate the effective model inputs retained with a particular run.

    Compact studies keep the prepared target-year tables under their common
    input root. This separates targets/calibration from solved results without
    introducing another input area in the run folder. Older layouts remain
    readable until migrated; new writes always use the central location.
    """
    target = output_dir(settings, year)
    legacy = target / "inputs"
    if settings.get("storage_layout") != "compact":
        return legacy
    root = format_path(settings.get("input_root") or "{output_root}/inputs", settings, year=year)
    current = root / str(int(year))
    if not for_write and not current.exists():
        for previous in (target.parent / "run/model_inputs", legacy):
            if previous.is_dir():
                return previous
    return current


def export_domain_root(settings: dict[str, Any], domain: str) -> Path:
    """Locate one export domain; flat models already belong to a case/year."""
    names = {"grid": "grid", "powerplants": "powerplants", "renewables": "renewables",
             "bess": "storage", "electrolyser": "hydrogen"}
    name = names[domain] if settings.get("model_layout") == "flat" else domain + settings["variant_suffix"]
    return export_project_root(settings) / name


def variant_domain_dir(settings: dict[str, Any], domain: str, year: int, *, include_case: bool = True) -> Path:
    """Return exported case data, without repeating selectors in flat models."""
    root = export_domain_root(settings, domain)
    if settings.get("model_layout") == "flat":
        if list(map(int, settings["horizons"])) != [int(year)]:
            raise ValueError("Flat model storage requires one target year per export root")
        return root
    root = root / f"target_year_{int(year)}"
    return root / settings["network_case"] if include_case else root


def export_project_root(settings: dict[str, Any]) -> Path:
    """Resolve export-root placeholders independently of the input domains."""
    root = format_path(settings.get("export_root") or settings["project_root"], settings)
    assert root is not None
    return root


def overlaps_project_inputs(destination: str | Path, project: str | Path) -> bool:
    """Protect the input project while allowing its reserved planning result area.

    OPF stores results below ``planning_cep`` beside its normal domain folders.
    Only descendants of that result area may be written; its ``inputs`` subtree,
    the project itself and any parent remain protected. Callers must additionally
    protect the exact source export, static-input and prepared-input roots.
    """
    destination, project = Path(destination).resolve(), Path(project).resolve()
    if destination == project or destination in project.parents:
        return True
    if not destination.is_relative_to(project):
        return False
    results, inputs = project / "planning_cep", project / "planning_cep/inputs"
    return (not destination.is_relative_to(results) or destination == results
            or destination.is_relative_to(inputs) or destination in inputs.parents)


def variant_timeseries_root(settings: dict[str, Any], year: int | None = None) -> Path:
    """Mirror the normal time-series layout below the configured export root."""
    # Prepared paper inputs can live outside project_root; their output location
    # is explicit so independent grid resolutions never share generated series.
    if settings.get("export_timeseries_root"):
        return year_path(settings, "export_timeseries_root", year)
    normal = year_path(settings, "normal.timeseries_root", year)
    relative = normal.relative_to(Path(str(settings["project_root"])))
    target = export_project_root(settings) / relative
    return target.with_name(target.name + settings["variant_suffix"])


def annuity(rate: float, lifetime: float) -> float:
    """Capital recovery factor, as ``calculate_annuity`` in PyPSA-Eur."""
    lifetime = float(lifetime)
    if lifetime <= 0.0:
        raise ValueError("lifetime must be positive")
    if rate <= 0.0:
        return 1.0 / lifetime
    return rate / (1.0 - 1.0 / (1.0 + rate) ** lifetime)


def _network_path(path: Path) -> bool:
    """Recognize UNC and mapped network drives before retrying transient I/O."""
    if path.drive.startswith("\\\\"):
        return True
    if sys.platform == "win32" and path.drive:
        import ctypes
        return ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(path.anchor)) == 4
    return False


def read_table(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    """Read a CSV; retry transient network I/O, never data/schema errors."""
    path = Path(path)
    transient_errno = {errno.EINVAL, errno.EIO, errno.EAGAIN, errno.EBUSY,
                       errno.ETIMEDOUT, errno.ECONNRESET, errno.ENETDOWN, errno.ENETUNREACH}
    transient_winerror = {32, 33, 53, 59, 64, 87, 121, 1167, 1231, 2250}
    for attempt in range(5):
        try:
            with path.open("r", encoding="utf-8-sig") as handle:
                header = handle.readline()
            sep = ";" if header.count(";") >= header.count(",") else ","
            return pd.read_csv(path, sep=sep, low_memory=False, **kwargs)
        except OSError as error:
            transient = error.errno in transient_errno or getattr(error, "winerror", None) in transient_winerror
            if attempt == 4 or not transient or not _network_path(path):
                raise
            delay = 2 ** attempt
            logging.getLogger(__name__).warning(
                "Transient network CSV read failed for %s; retry %d/5 in %ss: %s",
                path, attempt + 2, delay, error)
            time.sleep(delay)


def write_json(path: Path, payload: Any) -> None:
    """Write ordinary result metadata, converting NumPy scalars and paths.

    Live status/manifest updates use ``artifacts.atomic_write_json`` instead.
    These writers intentionally retain distinct serialization contracts so
    existing checksums and caller handling of scientific objects stay stable.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def network_country_map(grid_dir: Path) -> CountryClusterMap:
    """Source-to-model country map of a reduced network, with NI routed as in the pipeline."""
    implicit = derive_network_country_map(grid_dir / "buses.csv")
    explicit = read_country_cluster_map(grid_dir / "cesa_country_clusters.csv")
    return merge_country_cluster_maps(explicit, implicit)


def model_country(country: object, zone: object, cluster_map: CountryClusterMap) -> str:
    """Normalize source labels before applying the reduced network's clusters."""
    return map_country_code(normalize_source_country(country, zone), cluster_map)


def model_timestamps(target_year: int) -> pd.DatetimeIndex:
    """The 8760 model hours of fc-ruc-dcopf: the calendar year without 29 February."""
    index = pd.date_range(f"{int(target_year)}-01-01 00:00", f"{int(target_year)}-12-31 23:00", freq="h")
    return index[~((index.month == 2) & (index.day == 29))]


def week_of_timestep(timestep: np.ndarray, target_year: int) -> np.ndarray:
    """Week 1..n of timesteps 1..8760, closed like the FC-RUC weekly anchors.

    A week ends with the last model hour of a calendar week (Sunday 23:00), so
    the first and last week of the year are usually partial.
    """
    stamps = model_timestamps(target_year)
    closes = stamps.to_period("W") != (stamps + pd.Timedelta(hours=1)).to_period("W")
    weeks = 1 + np.concatenate([[0], np.cumsum(closes[:-1])])
    return weeks[np.asarray(timestep, dtype=int) - 1]


def block_reduce(hourly: np.ndarray, block_hours: int, how: str = "mean") -> np.ndarray:
    """Aggregate the last axis (8760 hours) to blocks of ``block_hours``."""
    if HOURS_PER_YEAR % block_hours:
        raise ValueError("block_hours must divide 8760")
    shape = (*hourly.shape[:-1], HOURS_PER_YEAR // block_hours, block_hours)
    blocks = np.asarray(hourly, dtype=float).reshape(shape)
    if how == "mean":
        return blocks.mean(axis=-1)
    if how == "sum":
        return blocks.sum(axis=-1)
    raise ValueError(f"unknown aggregation {how}")


def block_week(block_hours: int, target_year: int) -> np.ndarray:
    """Week index (1..n) of every block, taken from its first hour."""
    first_hour = np.arange(0, HOURS_PER_YEAR, block_hours) + 1
    return week_of_timestep(first_hour, target_year)


def weekly_sums(values: np.ndarray, block_week: np.ndarray) -> np.ndarray:
    """Sum ``(rows, blocks)`` values to ``(rows, weeks)``."""
    values = np.atleast_2d(np.asarray(values, dtype=float))
    index = np.asarray(block_week, dtype=int) - 1
    return np.stack([values[:, index == week].sum(axis=1) for week in range(int(index.max()) + 1)], axis=1)
