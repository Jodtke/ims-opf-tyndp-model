"""Shared readers and identifiers for TYNDP 2024 source tables.

TYNDP tables are reported per market node (for example ``ITCA`` or ``DKW1``)
and are aggregated to model countries downstream. These helpers normalise
country and market-node identifiers, apply the explicit Corsica target-year
assumption, and expand country rows to buses by country load shares.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .countries import normalize_model_country

PECD_CALENDAR_VERSION = 1
PECD_CALENDAR_POLICY = "osmose_repeat_dec30"
ITALIAN_PV_POLICY = "atlite_annual_pecd_energy_v1"


def italian_pv_path(data_root: Path, target_year: int) -> Path:
    """One country-level chronology, shared by peaks, hourly export and CEP."""
    return Path(data_root) / "res" / "tyndp2024" / f"italian_pv_hourly_{int(target_year)}.npz"


def italian_pv_identity(path: Path) -> dict[str, Any]:
    """Reject missing, stale or incomplete corrections instead of reverting to PECD.

    Source fingerprints cover the frozen spatial reference, its capacities and
    the original Italian PECD files. The raw files are never edited. The hash
    of the generated archive also invalidates downstream caches after a rebuild.
    """
    path = Path(path)
    manifest_path = path.with_suffix(".json")
    if not path.is_file() or not manifest_path.is_file():
        raise ValueError(f"Prepare Italian PV chronology first: {path}")
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    if metadata.get("policy") != ITALIAN_PV_POLICY or metadata.get("status") != "complete":
        raise ValueError(f"Incompatible Italian PV chronology: {manifest_path}")
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != metadata.get("sha256"):
        raise ValueError(f"Italian PV archive differs from its manifest: {path}")
    for source in metadata.get("sources", []):
        stat = Path(source["path"]).stat()
        if stat.st_size != source["size"] or stat.st_mtime_ns != source["mtime_ns"]:
            raise ValueError(f"Rebuild Italian PV chronology after source change: {source['path']}")
    return {"policy": ITALIAN_PV_POLICY, "sha256": digest,
            "target_year": metadata["target_year"], "weather_years": metadata["weather_years"]}


def read_italian_pv(path: Path, weather_years: list[int]) -> dict[str, np.ndarray]:
    """Read complete physical non-leap years, without a second calendar shift."""
    identity = italian_pv_identity(path)
    with np.load(path, allow_pickle=False) as archive:
        years = archive["weather_years"].astype(int).tolist()
        if years != identity["weather_years"] or len(set(years)) != len(years):
            raise ValueError(f"Invalid Italian PV weather-year axis: {path}")
        missing = set(weather_years) - set(years)
        if missing:
            raise ValueError(f"Italian PV chronology lacks weather years {sorted(missing)}")
        positions = [years.index(int(year)) for year in weather_years]
        output = {}
        for technology in ("pv", "pv_rooftop"):
            values = archive[technology]
            if values.shape != (len(years), 8760) or not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"Invalid Italian {technology} chronology: {path}")
            output[technology] = values[positions].copy()
    return output


def normalize_pecd_calendar(values: np.ndarray, weather_year: int, *, axis: int = -1) -> np.ndarray:
    """Copy one raw PECD year onto the historical calendar without February 29.

    PECD's 8,760 common Date/Hour labels conceal the leap day: source March 1
    contains physical February 29, and source December 31 contains December 30.
    Remove that leap day and explicitly repeat physical December 30 to fill
    the missing December 31, following OSMOSE D1.3 appendix B, section 4.6.2.
    Non-leap years retain every value. Only the designated hour axis changes.

    This transformation is NOT idempotent. Call it once at a raw RES reader,
    never on normalized generation, load/H2, or timestamped Atlite weather.
    Source arrays are never mutated, including views shared by technologies.
    """
    raw = np.moveaxis(np.asarray(values), axis, -1)
    if raw.shape[-1] != 8760:
        raise ValueError(f"PECD normalization requires 8760 raw hours, got {raw.shape[-1]}")
    normalized = raw.copy()
    if calendar.isleap(int(weather_year)):
        normalized[..., 1416:8736] = raw[..., 1440:8760]
        normalized[..., 8736:8760] = raw[..., 8736:8760]
    return np.moveaxis(normalized, -1, axis)


def pecd_calendar_provenance(weather_years: Any) -> dict[str, Any]:
    """Describe the explicit source correction and imputed hours per profile."""
    years = sorted(set(int(year) for year in weather_years))
    leap_years = [year for year in years if calendar.isleap(year)]
    return {
        "version": PECD_CALENDAR_VERSION,
        "policy": PECD_CALENDAR_POLICY,
        "source_calendar": "PECD common 8760 Date/Hour labels; leap years include physical Feb29 and omit physical Dec31",
        "target_calendar": "historical UTC month/day/hour, Feb29 omitted, 8760 hours",
        "weather_years": years,
        "leap_weather_years": leap_years,
        "imputed_hours_by_weather_year": {str(year): 24 if year in leap_years else 0 for year in years},
        "imputed_hours_total": 24 * len(leap_years),
        "imputed_hours_scope": "per source profile; not multiplied by countries, technologies or target years",
        "imputation": "missing physical Dec31 repeats corrected Dec30, hour for hour",
        "reference": "https://www.osmose-h2020.eu/wp-content/uploads/2022/05/OSMOSE_D1.3-Appendix-A-Model-B-Dataset-and-C-Environmental-Impact_20220429_V1.pdf#page=72",
        "application": "once at the raw RES reader; load/H2 and Atlite timestamps unchanged",
    }

# Names used by the pinned PyPSA-Eur source geometries are converted to the
# four-character identifiers used in the TYNDP 2024 input tables.
MARKET_NODE_ALIASES = {
    "GB00": "UK00",
    "GBNI": "UKNI",
    "DELU": "DE00",
    "ITCALA": "ITCA",
    "ITCNOR": "ITCN",
    "ITCSUD": "ITCS",
    "ITNORD": "ITN1",
    "ITSARD": "ITSA",
    "ITSICI": "ITSI",
    "ITSUD": "ITS1",
}


def normalize_market_node(value: Any) -> str:
    """Return the TYNDP-compatible identifier for a source market node."""

    if pd.isna(value):
        return ""
    raw = str(value or "").strip().upper()
    if not raw or raw in {"NAN", "NONE", "NA"}:
        return ""
    compact = re.sub(r"[^A-Z0-9]+", "", raw)
    if compact in MARKET_NODE_ALIASES:
        return MARKET_NODE_ALIASES[compact]

    replacements = {
        "DKDK1": "DKW1",
        "DKDK2": "DKE1",
        "ESCN": "ES00",
        "ESIB": "ES00",
        "FRC": "FR15",
        "UKN": "UKNI",
        "NONO1": "NOS1",
        "NONO2": "NOS2",
        "NONO3": "NOM1",
        "NONO4": "NON1",
        "NONO5": "NOS5",
    }
    if compact in replacements:
        return replacements[compact]
    if compact.startswith("SESE") and compact[-1:].isdigit():
        return f"SE0{compact[-1]}"
    if len(compact) == 2:
        if compact == "LU":
            return "LUG1"
        if compact == "GB":
            return "UK00"
        return compact.ljust(4, "0")
    return compact


def _normalise_weights(
    frame: pd.DataFrame,
    *,
    group_column: str,
    weight_column: str,
    tolerance: float,
) -> pd.DataFrame:
    out = frame.copy()
    out[weight_column] = pd.to_numeric(out[weight_column], errors="coerce").fillna(0.0)
    if bool((out[weight_column] < -tolerance).any()):
        bad = out.loc[out[weight_column] < -tolerance, [group_column, weight_column]].head(10)
        raise ValueError(f"Negative allocation weights are not allowed:\n{bad}")
    out[weight_column] = out[weight_column].clip(lower=0.0)
    totals = out.groupby(group_column)[weight_column].transform("sum")
    if bool((totals <= tolerance).any()):
        groups = sorted(out.loc[totals <= tolerance, group_column].astype(str).unique())
        raise ValueError(f"Non-positive allocation-weight sums for {groups[:10]}")
    out[weight_column] = out[weight_column] / totals
    sums = out.groupby(group_column)[weight_column].sum()
    if not bool(np.allclose(sums.to_numpy(dtype=float), 1.0, atol=tolerance, rtol=0.0)):
        raise ValueError("Allocation weights do not sum to one after normalisation.")
    return out


def unspecified_corsica_scenario(frame: pd.DataFrame, scenario_column: str = "scenario") -> pd.Series:
    """PEMMDB Corsica rows can be scenario-independent, but never year-independent."""
    zone_column = next((c for c in ("market_node", "zone", "market_zone", "bidding_zone") if c in frame), None)
    if zone_column is None or scenario_column not in frame:
        return pd.Series(False, index=frame.index)
    scenario = frame[scenario_column].fillna("").astype(str).str.strip().str.casefold()
    return frame[zone_column].map(normalize_market_node).eq("FR15") & scenario.isin(["", "nan", "none"])


def validate_corsica_target_year(frame: pd.DataFrame, year: int, year_column: str, source: Any) -> None:
    zone_column = next((c for c in ("market_node", "zone", "market_zone", "bidding_zone") if c in frame), None)
    if zone_column is None or year_column not in frame:
        return
    rows = frame.loc[frame[zone_column].map(normalize_market_node).eq("FR15")]
    years = pd.to_numeric(rows[year_column], errors="coerce")
    if len(rows) and not years.eq(int(year)).any():
        raise ValueError(
            f"{source}: FR15 has no verified target year {year}; found {sorted(years.dropna().unique().tolist())}. Correct the source metadata explicitly."
        )


def corsica_target_year_assumptions() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "pipeline_configs" / "corsica_assumptions.json"
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_corsica_target_year(frame: pd.DataFrame, year: int, year_column: str, source: Any) -> pd.DataFrame:
    """Apply the explicitly configured static Corsica assumption in memory only.

    Genuine target-year data takes precedence. Never change the raw export or
    carry another country's values forward; retain source-year provenance.
    """
    out = frame.copy()
    out["source_target_year"] = (
        out["source_target_year"]
        if "source_target_year" in out
        else out.get(year_column, pd.Series(pd.NA, index=out.index))
    )
    if "target_year_assumption" not in out:
        out["target_year_assumption"] = ""
    policy = corsica_target_year_assumptions()
    source_year = policy.get("unchanged_from_year", {}).get(str(int(year)))
    zone_column = next((c for c in ("market_node", "zone", "market_zone", "bidding_zone") if c in out), None)
    if source_year is not None and zone_column is not None and year_column in out:
        if policy.get("market_node") != "FR15" or not policy.get("preserve_explicit_target_year_rows", False):
            raise ValueError("Corsica carry-forward policy must protect explicit FR15 target-year rows")
        is_corsica = out[zone_column].map(normalize_market_node).eq("FR15")
        years = pd.to_numeric(out[year_column], errors="coerce")
        if not (is_corsica & years.eq(int(year))).any():
            use = is_corsica & years.eq(int(source_year))
            if use.any():
                out.loc[use, year_column] = int(year)
                out.loc[use, "target_year_assumption"] = f"FR15:constant:{source_year}->{year}"
                logging.getLogger(__name__).warning(
                    "%s: using %s FR15 rows from %s unchanged for %s", source, int(use.sum()), source_year, year
                )
    validate_corsica_target_year(out, year, year_column, source)
    return out


def prepare_country_bus_shares(frame: pd.DataFrame, *, tolerance: float = 1e-9) -> pd.DataFrame:
    """Convert one of the existing country-share schemas to a common form."""

    country_column = next(
        (column for column in ("country", "country_model") if column in frame.columns),
        None,
    )
    bus_column = next((column for column in ("bus_id", "bus") if column in frame.columns), None)
    share_column = next(
        (column for column in ("load_share", "country_share", "allocation_share", "share") if column in frame.columns),
        None,
    )
    if country_column is None or bus_column is None or share_column is None:
        raise KeyError("Country bus shares require country, bus, and share columns.")
    out = frame[[country_column, bus_column, share_column]].rename(
        columns={country_column: "country", bus_column: "bus_id", share_column: "country_share"}
    )
    out["country"] = out["country"].map(normalize_model_country)
    out["bus_id"] = out["bus_id"].astype(str).str.strip()
    out = out[(out["country"] != "") & (out["bus_id"] != "")].copy()
    out = out.groupby(["country", "bus_id"], as_index=False)["country_share"].sum()
    return _normalise_weights(
        out,
        group_column="country",
        weight_column="country_share",
        tolerance=tolerance,
    )


def allocate_rows_to_country_buses(
    rows: pd.DataFrame,
    *,
    country_bus_shares: pd.DataFrame,
    country_column: str = "country",
) -> pd.DataFrame:
    """Expand source rows to buses by country shares.

    All source columns are preserved; ``bus_id`` and ``allocation_share`` are
    added. Every source row keeps one unit of weight across its buses.
    """

    if country_column not in rows.columns:
        raise KeyError(f"Source rows are missing country column '{country_column}'.")
    source = rows.copy().reset_index(drop=True)
    source["_source_row_id"] = np.arange(len(source), dtype=np.int64)
    source[country_column] = source[country_column].map(normalize_model_country)
    shares = prepare_country_bus_shares(country_bus_shares)
    allocated = source.merge(
        shares,
        left_on=country_column,
        right_on="country",
        how="left",
        validate="many_to_many",
        suffixes=("", "_share"),
    )
    missing_countries = sorted(allocated.loc[allocated["bus_id"].isna(), country_column].astype(str).unique())
    if missing_countries:
        raise ValueError("No country-level bus shares for: " + ", ".join(missing_countries))
    allocated["allocation_share"] = allocated["country_share"]
    allocated["bus_id"] = allocated["bus_id"].astype(str)
    sums = allocated.groupby("_source_row_id")["allocation_share"].sum()
    if not bool(np.allclose(sums.to_numpy(dtype=float), 1.0, atol=1e-9, rtol=0.0)):
        raise ValueError("Bus allocation does not conserve one unit of weight per source row.")
    drop_columns = ["_source_row_id", "country_share"]
    if country_column != "country":
        drop_columns.append("country")
    return allocated.drop(columns=drop_columns, errors="ignore")
