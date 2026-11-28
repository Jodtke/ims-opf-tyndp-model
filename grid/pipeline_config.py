"""Load inherited YAML settings and generate portable grid/pipeline cases.

This module deliberately has no numerical dependencies. All workflows share
the same YAML semantics; scenario-specific paths remain in their config files.
Config strings may name the data roots of ``tyndp_common.settings`` as
``${DATA_ROOT}`` etc.; generated configs contain the expanded paths.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tyndp_common import settings  # noqa: E402
from tyndp_common.constants import GRID_YEARS, MODEL_TARGET_YEARS, WEATHER_YEARS  # noqa: E402

_ROOT_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class _ConfigLoader(yaml.SafeLoader):
    """Reject duplicate explicit keys instead of silently discarding settings."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise ValueError(f"Duplicate YAML key {key!r} at {key_node.start_mark}")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def expand_root_variables(value: Any, variables: Mapping[str, str | int] | None = None) -> Any:
    """Replace ``${NAME}`` data-root references in all strings of ``value``.

    Only strings containing ``${`` change, so absolute paths stay as written.
    Without ``variables`` the roots of :mod:`tyndp_common.settings` are used and
    expanded paths get native separators. Explicit ``variables`` (template
    relocation) are substituted verbatim.
    """
    if isinstance(value, dict):
        return {key: expand_root_variables(item, variables) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_root_variables(item, variables) for item in value]
    if not isinstance(value, str) or "${" not in value:
        return value
    names = settings.root_variables() if variables is None else variables

    def replace(match: re.Match[str]) -> str:
        if match.group(1) not in names:
            raise ValueError(f"Unknown config variable ${{{match.group(1)}}} in {value!r}; known: {sorted(names)}")
        return str(names[match.group(1)])

    exact = _ROOT_VARIABLE.fullmatch(value)
    if exact and isinstance(names.get(exact.group(1)), int):
        return names[exact.group(1)]
    expanded = _ROOT_VARIABLE.sub(replace, value)
    return expanded.replace("\\", "/") if variables is None and os.sep == "/" else expanded


def load_yaml_like(
    path: str | Path,
    _seen: set[Path] | None = None,
    *,
    variables: Mapping[str, str | int] | None = None,
) -> dict[str, Any]:
    """Load a mapping, merging ``extends`` parents in order before the child.

    Parent filenames are relative to the declaring config. Cycle detection is
    branch-local so two parents may legitimately extend the same base file.
    ``${DATA_ROOT}`` and the other data roots are expanded, see
    :func:`expand_root_variables`.
    """
    config_path = Path(path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file does not exist: {config_path}")
    seen = set(_seen or ())
    if config_path in seen:
        raise ValueError(f"Circular YAML extends chain at {config_path}")
    seen.add(config_path)
    data = yaml.load(config_path.read_text(encoding="utf-8-sig"), Loader=_ConfigLoader)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping: {config_path}")
    data = expand_root_variables(data, variables)
    extends = data.pop("extends", None)
    if extends in (None, ""):
        return data
    parents = extends if isinstance(extends, list) else [extends]
    merged: dict[str, Any] = {}
    for parent in parents:
        if not isinstance(parent, str) or not parent.strip():
            raise ValueError(f"extends must contain non-empty filenames: {config_path}")
        parent_path = resolve_path(parent, base_dir=config_path.parent)
        merged = deep_merge(merged, load_yaml_like(parent_path, seen, variables=variables))
    return deep_merge(merged, data)


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings; scalar values and lists replace the base."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_cli_yaml(path: Path) -> dict[str, Any]:
    """Use the common YAML loader with concise errors for command-line tools."""
    if not path.exists():
        raise SystemExit(f"config file not found: {path}")
    try:
        return load_yaml_like(path)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def normalize_cli_config_keys(data: dict[str, Any]) -> dict[str, Any]:
    """Map YAML's hyphenated names to argparse destinations without collisions."""
    normalized: dict[str, Any] = {}
    for key, value in data.items():
        if not isinstance(key, str):
            raise SystemExit("config keys must be strings")
        dest = key.strip().replace("-", "_")
        if dest in normalized:
            raise SystemExit(f"duplicate config key: {dest}")
        normalized[dest] = value
    return normalized


def config_to_argv(
    config: dict[str, Any], parser: argparse.ArgumentParser, *, mapping_lists: bool = False,
) -> list[str]:
    """Translate YAML values through the CLI's existing type/choice validation.

    Raster-profile options accept mappings as lists of ``KEY=VALUE`` entries
    (e.g. offshore depth by country). This is opt-in; GISCO's scalar/list CLI
    retains its existing conversion semantics.
    """
    action_by_dest = {
        action.dest: action
        for action in parser._actions
        if action.option_strings and action.dest != "help"
    }
    argv: list[str] = []
    for key, value in config.items():
        if key == "config":
            continue
        action = action_by_dest.get(key)
        if action is None:
            raise SystemExit(f"unknown config key: {key}")
        if isinstance(action, argparse._StoreTrueAction):
            if bool(value):
                argv.append(action.option_strings[-1])
            continue
        if isinstance(action, argparse._StoreFalseAction):
            if not bool(value):
                argv.append(action.option_strings[-1])
            continue
        if value is None:
            continue
        option = action.option_strings[-1]
        if action.nargs is None or action.nargs == 1 or action.nargs == "?":
            if mapping_lists and isinstance(value, dict):
                raise SystemExit(f"config key {key} expects a single value")
            if isinstance(value, (list, tuple)):
                if len(value) != 1:
                    raise SystemExit(f"config key {key} expects a single value")
                value = value[0]
            argv.extend([option, str(value)])
        else:
            if mapping_lists and isinstance(value, dict):
                values = [f"{item_key}={item_value}" for item_key, item_value in value.items()]
            elif isinstance(value, (list, tuple)):
                values = list(value)
            else:
                values = [value]
            if not values:
                continue
            argv.append(option)
            argv.extend(str(v) for v in values)
    return argv


def parse_cli_yaml_args(
    parser: argparse.ArgumentParser, argv: list[str] | None = None, *, mapping_lists: bool = False,
) -> argparse.Namespace:
    """Load optional ``--config`` first, then let explicit CLI values override it."""
    argv = list(sys.argv[1:] if argv is None else argv)
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path)
    pre_args, _ = pre_parser.parse_known_args(argv)
    config_args: list[str] = []
    if pre_args.config:
        config = normalize_cli_config_keys(load_cli_yaml(pre_args.config))
        config_args = config_to_argv(config, parser, mapping_lists=mapping_lists)
    return parser.parse_args(config_args + argv)


def ensure_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return list(value)
    if isinstance(value, str):
        txt = value.strip()
        if not txt:
            return []
        if "," in txt:
            return [part.strip() for part in txt.split(",") if part.strip()]
        return [txt]
    return [value]


def resolve_path(value: Any, *, base_dir: str | Path | None = None) -> Path | None:
    """Resolve native paths and accept either separator in relative configs."""
    if value in (None, ""):
        return None

    path = value if isinstance(value, Path) else Path(str(value))
    path = Path(str(path).replace("\\", "/")).expanduser()
    if path.is_absolute():
        return path

    if base_dir is None:
        return path.resolve()
    return (Path(base_dir) / path).resolve()


RES_METHODS = ["res_ward", "hybrid_ward", "res_spectral", "hybrid_spectral"]

# Methods whose case name carries no similarity token (unlike electrical_spectral).
NON_SPECTRAL_METHODS = [*RES_METHODS, "cnm_admittance"]

VARIANT_BUDGETS = {"fcuc": 128, "maintenance": 256}

METHODS = ["electrical_spectral", *NON_SPECTRAL_METHODS]
DEFAULT_METHOD = "res_ward"
SIMILARITY = "dc_effective_reactance"

# Study cases. The grid suite produces them with two calls:
#   suite --variants fcuc --target-years 2030 2040
#   suite --variants maintenance --target-years 2025 2030 2040
FCUC_YEARS = MODEL_TARGET_YEARS
FCUC_BUDGETS = (128,)
MAINTENANCE_YEARS = GRID_YEARS
MAINTENANCE_BUDGETS = (128, 256)
MAINTENANCE_DOMAINS = ("load", "res", "hydro", "dsr", "bess", "powerplants", "ntc")
# maintenance_model/model/prepare_actual_2025_opf_inputs.py builds every other
# 2025 input itself; it only needs the network-specific load shares and RES
# cell/bus basis on the 2025 grid.
ACTUAL_2025_DOMAINS = ("load", "res")

_CASE_REFERENCE = re.compile(
    r"(?<![A-Za-z0-9])(?:fcrucopf_)?(?:electrical_spectral_[A-Za-z0-9_]+?|"
    + "|".join(NON_SPECTRAL_METHODS)
    + r")_without_A3(?:_[A-Za-z]+)?_\d+k(?![A-Za-z0-9])"
)


def canonical_network_case_name(
    method: str,
    similarity: str,
    *,
    prefix: str = "",
    suffix: str = "",
) -> str:
    """Build the stable case identifier used by grid and downstream pipelines."""
    if method not in METHODS:
        raise ValueError(f"Unknown reduction method: {method}")
    method_token = f"{method}_{similarity}" if method == "electrical_spectral" else method
    return f"{prefix}{method_token}{suffix}"


def network_case_name(method: str, variant: str, k_total: int | None = None) -> str:
    """Return the reduced-network case of one method, variant and AC budget."""
    options = case_options(variant, k_total)
    return canonical_network_case_name(
        method, SIMILARITY, prefix=options["network_case_prefix"], suffix=options["network_case_suffix"]
    )


def network_case_references(text: str) -> set[str]:
    """Return every reduced-network case name referenced in ``text``."""
    return set(_CASE_REFERENCE.findall(text))


def maintenance_domains(year: int) -> tuple[str, ...]:
    """Return the downstream domains the maintenance pipeline runs for ``year``."""
    return ACTUAL_2025_DOMAINS if year == 2025 else MAINTENANCE_DOMAINS


def case_options(variant, k_total=None):
    """Return the variable AC budget and collision-free output naming policy."""
    if variant not in VARIANT_BUDGETS:
        raise ValueError(f"Unknown reduction variant: {variant}")
    budget = VARIANT_BUDGETS[variant] if k_total is None else int(k_total)
    if budget <= 0:
        raise ValueError("Variable AC-node budget must be positive")
    return {
        "k_total": budget,
        "sync_collapse": variant == "fcuc",
        "network_case_prefix": "fcrucopf_" if variant == "fcuc" else "",
        "network_case_suffix": f"_without_A3_{budget}k",
    }


def build_grid_config(
    project_root, variant, year, *, k_total=None, methods=None, weather_root=None, country_load_mean_csv=None
):
    """Build a portable case while preserving fixed islands and exclusions."""
    if year not in GRID_YEARS:
        raise ValueError("Supported grid years are 2025, 2030 and 2040")
    project = Path(project_root).resolve()
    config = load_yaml_like(REPO_ROOT / "grid/modern_reduction_without_A3.yaml")
    config.update(case_options(variant, k_total))
    config.update(
        {
            "scenario_name": f"modern_{variant}_{config['k_total']}k_islands_without_A3_{year}",
            "target_year": year,
            "load_year": year,
            "project_root": str(project),
            "base_data_dir": str(project / "grid"),
            "output_root": str(project / "grid" / f"target_year_{year}"),
            "raw_output_dir": str(project / "grid/raw" / str(year)),
            "country_reductions_csv": str(project / "country_reductions.csv"),
            "countries_shapefile": str(project / "datashapes/country_shapes.geojson"),
            "entsoe_load_dir": None,
            "methods": [DEFAULT_METHOD] if methods is None else list(methods),
        }
    )
    if not config["methods"] or set(config["methods"]) - set(METHODS):
        raise ValueError("Select one or more modern reduction methods")
    config["paths"] = {
        key: str(project / "grid/sources/xiong2025_v07" / filename)
        for key, filename in {
            "plants": "plants_with_bus.csv",
            "buses": "buses.csv",
            "lines": "lines.csv",
            "links": "links.csv",
            "converters": "converters.csv",
            "transformers": "transformers.csv",
        }.items()
    }
    if variant == "fcuc" and year not in FCUC_YEARS:
        raise ValueError(f"FCUC grids are built for {', '.join(map(str, FCUC_YEARS))} only")
    if country_load_mean_csv is not None and year != 2025:
        raise ValueError("Historical load-weight CSV overrides are only valid for 2025; future grids use TYNDP weights")
    # Historical national mean loads weight only the 2025 (maintenance) reduction.
    # grid/build_country_load_mean_2025.py writes them (full-year ENTSO-E 2025, mainland
    # GB from historical hourly means, NI separate); the older
    # country_load_mean_maintenance.csv held NI only under GB and January-June means.
    load_path = Path(country_load_mean_csv or project / "grid/cache/country_weights/country_load_mean_2025.csv").resolve()
    config["country_load_mean_csv"] = str(load_path) if year == 2025 else None
    config["country_load_mean_csv_2025"] = str(load_path)
    config["tyndp_data_root"] = str(project.parent)
    profiles = config["res_profiles"]
    profiles.update(
        {
            "profile_root": str(
                Path(weather_root).resolve()
                if weather_root
                else project / "renewables/atlite_copy/corine_luisa_wdpa_onoff_acdc"
            ),
            "cache_dir": str(project / "grid/cache/clustering_v3"),
            "country_shapes": str(project / "datashapes/country_shapes.geojson"),
            "offshore_shapes": str(project / "datashapes/eez_offshore_eu27_uk_no_europe_only.geojson"),
            "weather_years": list(WEATHER_YEARS),
        }
    )
    return config


def _write_configs(destination: Path, configs: Mapping[str, Mapping[str, Any]]) -> Path:
    """Write flattened configs, refusing to overwrite any existing file."""
    for name in configs:
        if (destination / name).exists():
            raise FileExistsError(f"Refusing to overwrite {destination / name}")
    destination.mkdir(parents=True, exist_ok=True)
    for name, config in configs.items():
        (destination / name).write_text(
            yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=False), encoding="utf-8"
        )
    return destination


def _use_weather_root(config: dict[str, Any], weather_root: Path | None) -> None:
    """Override the canonical Atlite profile directory of a RES workflow config."""
    if weather_root is not None:
        profile_root = Path(weather_root).resolve()
        config["atlite_base_dir"] = str(profile_root.parent)
        config["atlite_cases"] = [profile_root.name]


def build_maintenance_configs(
    project_root: Path,
    year: int,
    method: str,
    output_dir: Path,
    *,
    k_total: int | None = None,
    downstream_root: Path | None = None,
    weather_root: Path | None = None,
):
    """Flatten the maintenance-model templates for one exact reduced network.

    Paths below the template maintenance input root are redirected to
    ``downstream_root``. Without it they follow the project root, i.e.
    ``<project_root>/../inputs/paper``. 2025 only needs
    the load and RES spatial basis of the actual-2025 builder.
    """
    budget = int(case_options("maintenance", k_total)["k_total"])
    if method not in METHODS or year not in MAINTENANCE_YEARS or budget not in MAINTENANCE_BUDGETS:
        raise ValueError("Maintenance configs support 2025/2030/2040, k128/k256 and the reduction methods")
    project = project_root.resolve()
    downstream = downstream_root.resolve() if downstream_root is not None else project.parent / "inputs" / "paper"
    # The 2025 spatial basis uses 2030 TYNDP inputs; observed load and generation
    # replace those provisional profiles in the actual-year IMS preparation.
    variables = {
        **settings.root_variables(project.parent),
        "PROJECT_ROOT": str(project),
        "MAINTENANCE_INPUT_ROOT": str(downstream),
        "NETWORK_CASE": network_case_name(method, "maintenance", budget),
        "GRID_YEAR": year,
        "TYNDP_YEAR": max(year, 2030),
        "BUDGET": budget,
    }
    template_root = REPO_ROOT / "pipeline_configs" / "maintenance_model"
    configs = {
        f"{domain}_{year}.yaml": load_yaml_like(template_root / f"{domain}.yaml", variables=variables)
        for domain in maintenance_domains(year)
    }
    _use_weather_root(configs[f"res_{year}.yaml"], weather_root)
    return _write_configs(output_dir / "maintenance" / str(year) / f"{budget}k" / method, configs)


def main(argv: list[str] | None = None) -> int:
    """Write allocation configs for the paper grid, horizon and resolution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=settings.PROJECT_ROOT)
    parser.add_argument("--downstream-root", type=Path, help="Prepared IMS input directory (default: alongside the network directory under inputs/paper).")
    parser.add_argument("--output-dir", type=Path, default=settings.MAINTENANCE_RESULTS_ROOT / "preparation" / "configs")
    parser.add_argument("--target-year", type=int, choices=MAINTENANCE_YEARS, help="Default: generate all three grid years.")
    parser.add_argument("--k-total", type=int, choices=MAINTENANCE_BUDGETS, help="Default: generate both paper resolutions.")
    parser.add_argument("--method", choices=METHODS, default=DEFAULT_METHOD)
    parser.add_argument("--weather-root", type=Path, help="Override the shared Atlite profile directory.")
    args = parser.parse_args(argv)
    for year in (MAINTENANCE_YEARS if args.target_year is None else [args.target_year]):
        for budget in (MAINTENANCE_BUDGETS if args.k_total is None else [args.k_total]):
            print(build_maintenance_configs(args.project_root, year, args.method, args.output_dir,
                                            k_total=budget, downstream_root=args.downstream_root,
                                            weather_root=args.weather_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
