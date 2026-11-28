"""Reduced-network input and topology helpers for the maintenance OPF workflow.

The functions in this module translate raw European grid data into the compact
AC/DC network representation used by the stochastic maintenance model. The
reduced network keeps the quantities that matter for the optimization:
geographic bus positions, country membership, aggregated AC corridors, DC links,
parallel circuit counts, transfer capacities, and reactance-derived DC
susceptances.
"""

# Reduction runs upstream; this module validates and translates its outputs.
# The series DC coefficient follows the angle formulation in Kocuk et al. (2016),
# Section 2.1, doi:10.1287/opre.2015.1471. Shunt b is not that coefficient.

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

AC_NETWORK_PARAMETERIZATION_ID = (
    "ac_snom_total_series_beta_vsq_over_xeq_parallel_share_v1"
)
AC_NETWORK_PARAMETERIZATION_PATH_TAG = "acv1"


def _opf_log(message: str) -> None:
    print(f"[OPF] {message}", flush=True)


# ---------- helpers
def _series_beta_mw_per_rad(voltage_kv: float, x_eq_ohm: float) -> float:
    """Return the lossless DC-flow coefficient for a reduced AC corridor.

    ``x_eq_ohm`` is the equivalent series reactance of the complete reduced
    corridor.  The source column ``b`` is shunt susceptance and must not be used
    in the active-power angle equation.
    """
    voltage = float(voltage_kv)
    reactance = float(x_eq_ohm)
    if not np.isfinite(voltage) or voltage <= 0.0:
        raise ValueError(f"AC voltage must be finite and positive, got {voltage_kv!r}")
    if not np.isfinite(reactance) or reactance <= 0.0:
        raise ValueError(f"AC x_eq must be finite and positive, got {x_eq_ohm!r}")
    # kV^2 / ohm = MW; voltage angles are measured in radians.
    return voltage**2 / reactance


def _total_capacity_mw(s_nom_mva: float) -> float:
    """Interpret reduced-network s_nom as the total corridor capacity."""
    capacity = float(s_nom_mva)
    if not np.isfinite(capacity) or capacity <= 0.0:
        raise ValueError(f"AC s_nom must be finite and positive, got {s_nom_mva!r}")
    # Under the lossless DC approximation the MVA rating is used as an MW limit.
    return capacity


def _require_columns(frame: pd.DataFrame, required: set[str], *, label: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{label} requires columns {missing}")


def _strict_numeric_column(
    frame: pd.DataFrame,
    column: str,
    *,
    label: str,
    positive: bool = False,
) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    invalid = ~np.isfinite(values.to_numpy(dtype=float))
    if positive:
        invalid |= values.to_numpy(dtype=float) <= 0.0
    if invalid.any():
        bad_rows = frame.index[np.flatnonzero(invalid)].tolist()[:5]
        qualifier = "finite and positive" if positive else "finite"
        raise ValueError(
            f"{label} column {column!r} must be {qualifier}; invalid rows={bad_rows}"
        )
    return values.astype(float)


def _strict_parallel_counts(
    frame: pd.DataFrame,
    column: str,
    *,
    label: str,
) -> pd.Series:
    values = _strict_numeric_column(frame, column, label=label, positive=True)
    rounded = np.rint(values.to_numpy(dtype=float))
    invalid = ~np.isclose(values.to_numpy(dtype=float), rounded, rtol=0.0, atol=1e-9)
    if invalid.any():
        bad_rows = frame.index[np.flatnonzero(invalid)].tolist()[:5]
        raise ValueError(
            f"{label} column {column!r} must contain positive integer counts; "
            f"invalid rows={bad_rows}"
        )
    return pd.Series(rounded.astype(int), index=frame.index)


def _strict_parallel_count(value: Any, *, label: str) -> int:
    numeric = float(value)
    if not np.isfinite(numeric) or numeric <= 0.0 or not np.isclose(
        numeric, round(numeric), rtol=0.0, atol=1e-9
    ):
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    return round(numeric)


def _equal_parts(total: float, count: int) -> list[float]:
    """Split a total equally while assigning floating residual to the last part."""
    if count <= 0:
        raise ValueError("Cannot split an AC quantity into zero parts")
    part = float(total) / float(count)
    parts = [part] * count
    parts[-1] = float(total) - sum(parts[:-1])
    return parts


AC_EDGE_COLUMNS = [
    "ac_id",
    "bus0",
    "bus1",
    "branch_type",
    "voltage_kv",
    "x",
    "circuits",
    "s_nom",
    "b_shunt_s",
    "series_beta_mw_per_rad",
    # Compatibility aliases consumed by the existing optimization pipeline.
    "b",
    "fmax",
]
AC_EDGE_NUMERIC_COLUMNS = [
    "voltage_kv",
    "x",
    "circuits",
    "s_nom",
    "b_shunt_s",
    "series_beta_mw_per_rad",
    "b",
    "fmax",
]


def _safe_id_token(value: Any) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    return token.strip("_") or "id"


def _empty_ac_edges() -> pd.DataFrame:
    return pd.DataFrame(
        {
            col: pd.Series(dtype="float64" if col in AC_EDGE_NUMERIC_COLUMNS else "object")
            for col in AC_EDGE_COLUMNS
        }
    )


def _normalize_ac_edges(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in AC_EDGE_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    out = out.loc[:, AC_EDGE_COLUMNS].copy()
    for col in AC_EDGE_NUMERIC_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _concat_ac_edges(*frames: pd.DataFrame) -> pd.DataFrame:
    normalized = [
        _normalize_ac_edges(frame)
        for frame in frames
        if frame is not None and not frame.empty
    ]
    if not normalized:
        return _empty_ac_edges()
    return pd.concat(normalized, axis=0, ignore_index=True)


def _norm_country_upper(x: Any) -> str:
    c = str(x or "").strip().upper()
    if c == "UK":
        return "GB"
    if c == "EL":
        return "GR"
    return c


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _as_bool(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "t", "yes", "y"}


def _first_existing(frame: pd.DataFrame, candidates: list[str], default: Any = None) -> pd.Series:
    for col in candidates:
        if col in frame.columns:
            return frame[col]
    return pd.Series([default] * len(frame), index=frame.index)


def read_reduced_network_csvs(
    *,
    buses_csv: Path,
    lines_csv: Path,
    transformers_csv: Path,
    links_csv: Path,
    converters_csv: Path | None = None,
    min_voltage_kv: int = 220
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read and normalize the reduced network dataset used by the OPF scripts.

    The input data may contain converters, transformers, AC lines, and DC links
    in slightly different table conventions. This function returns a consistent
    bus/AC/DC representation and removes edges whose endpoints are not part of
    the selected high-voltage bus set.
    """
    _opf_log(
        "Reading reduced network CSVs: "
        f"buses={buses_csv}, lines={lines_csv}, transformers={transformers_csv}, links={links_csv}"
    )

    buses = pd.read_csv(buses_csv, sep=";", low_memory=False).rename(columns=str.strip)
    buses["country"] = buses["country"].map(_norm_country_upper)
    buses["voltage"] = pd.to_numeric(buses["voltage"], errors="coerce")
    buses["lat"] = pd.to_numeric(buses["lat"], errors="coerce")
    buses["lon"] = pd.to_numeric(buses["lon"], errors="coerce")
    buses["is_dc"] = _first_existing(buses, ["dc"], False).map(_as_bool)
    buses = buses.dropna(subset=["bus_id", "country", "voltage"]).copy()
    buses = buses[(buses["voltage"] >= float(min_voltage_kv)) | buses["is_dc"]].copy()

    df_buses = buses[["bus_id", "country", "lat", "lon", "voltage", "is_dc"]].rename(
        columns={"voltage": "voltage_kv"}
    )
    valid_buses = set(df_buses["bus_id"].astype(str))

    lines = pd.read_csv(lines_csv, sep=";", low_memory=False).rename(columns=str.strip)
    if not lines.empty:
        _require_columns(
            lines,
            {"line_id", "u", "v", "voltage", "s_nom", "circuits", "x_eq"},
            label="Reduced AC line table",
        )
        lines["u"] = lines["u"].astype(str)
        lines["v"] = lines["v"].astype(str)
        lines = lines[
            lines["u"].isin(valid_buses) & lines["v"].isin(valid_buses)
        ].copy()
        lines["voltage"] = _strict_numeric_column(
            lines, "voltage", label="Reduced AC line table", positive=True
        )
        lines = lines[lines["voltage"] >= float(min_voltage_kv)].copy()
        line_ids = lines["line_id"].astype(str).str.strip()
        if (
            lines["line_id"].isna().any()
            or line_ids.eq("").any()
            or line_ids.duplicated().any()
        ):
            raise ValueError("Reduced AC line_id values must be non-empty and unique")
        if (
            lines[["u", "v"]].isna().to_numpy().any()
            or lines["u"].astype(str).str.strip().eq("").any()
            or lines["v"].astype(str).str.strip().eq("").any()
        ):
            raise ValueError("Reduced AC line endpoints must be non-empty")
        lines["s_nom"] = _strict_numeric_column(
            lines, "s_nom", label="Reduced AC line table", positive=True
        )
        lines["circuits"] = _strict_parallel_counts(
            lines, "circuits", label="Reduced AC line table"
        )
        lines["x_eq"] = _strict_numeric_column(
            lines, "x_eq", label="Reduced AC line table", positive=True
        )
        lines["b_shunt_s"] = (
            pd.to_numeric(lines["b"], errors="coerce")
            if "b" in lines.columns
            else np.nan
        )
        lines["series_beta_mw_per_rad"] = [
            _series_beta_mw_per_rad(voltage, reactance)
            for voltage, reactance in zip(lines["voltage"], lines["x_eq"])
        ]
        lines["fmax"] = [_total_capacity_mw(value) for value in lines["s_nom"]]
        df_lines = pd.DataFrame(
            {
                "ac_id": lines["line_id"].astype(str),
                "bus0": lines["u"].astype(str),
                "bus1": lines["v"].astype(str),
                "branch_type": "line",
                "voltage_kv": lines["voltage"],
                "x": lines["x_eq"],
                "circuits": lines["circuits"],
                "s_nom": lines["s_nom"],
                "b_shunt_s": lines["b_shunt_s"],
                "series_beta_mw_per_rad": lines["series_beta_mw_per_rad"],
                # Keep the old names until all solver callers use explicit units.
                "b": lines["series_beta_mw_per_rad"],
                "fmax": lines["fmax"],
            }
        )
    else:
        df_lines = _empty_ac_edges()

    trafos = pd.read_csv(transformers_csv, sep=";", low_memory=False).rename(
        columns=str.strip
    )
    if not trafos.empty:
        _require_columns(
            trafos,
            {"transformer_id", "bus0_red", "bus1_red", "s_nom"},
            label="Reduced transformer table",
        )
        if "n_tr" in trafos.columns:
            count_column = "n_tr"
        elif "circuits" in trafos.columns:
            count_column = "circuits"
        else:
            count_column = None
        if count_column is None:
            raise ValueError(
                "Reduced transformer table requires n_tr (or circuits) to identify "
                "maintenance units"
            )
        if "series_beta_mw_per_rad" not in trafos.columns:
            raise ValueError(
                "Non-empty reduced transformer table requires an explicit "
                "series_beta_mw_per_rad column; s_nom and voltage levels alone do "
                "not define transformer DC-flow physics"
            )
        transformer_ids = trafos["transformer_id"].astype(str).str.strip()
        if (
            trafos["transformer_id"].isna().any()
            or transformer_ids.eq("").any()
            or transformer_ids.duplicated().any()
        ):
            raise ValueError(
                "Reduced transformer_id values must be non-empty and unique"
            )
        if (
            trafos[["bus0_red", "bus1_red"]].isna().to_numpy().any()
            or trafos["bus0_red"].astype(str).str.strip().eq("").any()
            or trafos["bus1_red"].astype(str).str.strip().eq("").any()
        ):
            raise ValueError("Reduced transformer endpoints must be non-empty")
        trafos["bus0_red"] = trafos["bus0_red"].astype(str)
        trafos["bus1_red"] = trafos["bus1_red"].astype(str)
        trafos["s_nom"] = _strict_numeric_column(
            trafos, "s_nom", label="Reduced transformer table", positive=True
        )
        trafos["circuits"] = _strict_parallel_counts(
            trafos, count_column, label="Reduced transformer table"
        )
        trafos["series_beta_mw_per_rad"] = _strict_numeric_column(
            trafos,
            "series_beta_mw_per_rad",
            label="Reduced transformer table",
            positive=True,
        )
        transformer_x = pd.to_numeric(
            _first_existing(trafos, ["x_eq", "x"], np.nan), errors="coerce"
        )
        transformer_voltage = pd.to_numeric(
            _first_existing(trafos, ["voltage_kv"], np.nan), errors="coerce"
        )
        transformer_b_shunt = pd.to_numeric(
            _first_existing(trafos, ["b"], np.nan), errors="coerce"
        )
        df_trafos = pd.DataFrame(
            {
                "ac_id": trafos["transformer_id"].astype(str),
                "bus0": trafos["bus0_red"].astype(str),
                "bus1": trafos["bus1_red"].astype(str),
                "branch_type": "transformer",
                "voltage_kv": transformer_voltage,
                "x": transformer_x,
                "circuits": trafos["circuits"],
                "s_nom": trafos["s_nom"],
                "b_shunt_s": transformer_b_shunt,
                "series_beta_mw_per_rad": trafos["series_beta_mw_per_rad"],
                "b": trafos["series_beta_mw_per_rad"],
                "fmax": [_total_capacity_mw(value) for value in trafos["s_nom"]],
            }
        )
    else:
        df_trafos = _empty_ac_edges()

    df_ac = _concat_ac_edges(df_lines, df_trafos)

    links = pd.read_csv(links_csv, sep=";", low_memory=False).rename(columns=str.strip)
    if not links.empty:
        links["bus0"] = links["bus0"].astype(str)
        links["bus1"] = links["bus1"].astype(str)
        links["voltage"] = pd.to_numeric(links["voltage"], errors="coerce").fillna(0.0)
        links["p_nom"] = pd.to_numeric(_first_existing(links, ["p_nom"], 0.0), errors="coerce").fillna(0.0)
        links["n_links"] = pd.to_numeric(
            _first_existing(links, ["n_dc_links", "n_links", "n_link", "circuits"], 1.0),
            errors="coerce",
        ).fillna(1.0)
        links["pmax"] = links["p_nom"].abs()
        df_dc = links[["link_id", "bus0", "bus1", "voltage", "p_nom", "pmax", "n_links"]].rename(
            columns={"link_id": "dc_id", "voltage": "voltage_kv"}
        )
    else:
        df_dc = pd.DataFrame(columns=["dc_id", "bus0", "bus1", "voltage_kv", "p_nom", "pmax", "n_links"])

    df_dc["branch_type"] = "link"
    if converters_csv is not None and Path(converters_csv).is_file():
        converters = pd.read_csv(converters_csv, sep=";", low_memory=False).rename(columns=str.strip)
        if not converters.empty:
            required = {"converter_id", "bus0", "bus1", "p_nom"}
            if not required.issubset(converters):
                raise ValueError(f"Converter table requires {sorted(required)}")
            capacities = pd.to_numeric(converters.p_nom, errors="coerce")
            if not np.isfinite(capacities).all() or (capacities <= 0).any():
                raise ValueError("Converter capacities must be finite and positive")
            converter_edges = pd.DataFrame({
                "dc_id": converters.converter_id.astype(str),
                "bus0": converters.bus0.astype(str), "bus1": converters.bus1.astype(str),
                "voltage_kv": pd.to_numeric(_first_existing(converters, ["voltage"], 0.), errors="coerce"),
                "p_nom": capacities, "pmax": capacities, "n_links": 1, "branch_type": "converter",
            })
            df_dc = pd.concat([df_dc, converter_edges], ignore_index=True)

    missing_converter = df_dc.branch_type.eq("converter") & (~df_dc.bus0.isin(valid_buses) | ~df_dc.bus1.isin(valid_buses))
    if missing_converter.any():
        raise ValueError("Voltage filtering removed an explicit converter terminal")
    df_ac = df_ac[df_ac["bus0"].astype(str).isin(valid_buses) & df_ac["bus1"].astype(str).isin(valid_buses)].copy()
    df_dc = df_dc[df_dc["bus0"].astype(str).isin(valid_buses) & df_dc["bus1"].astype(str).isin(valid_buses)].copy()

    _opf_log(
        "Reduced network CSVs loaded: "
        f"buses={len(df_buses)}, ac_edges={len(df_ac)}, dc_links={len(df_dc)}"
    )
    return df_buses.reset_index(drop=True), df_ac.reset_index(drop=True), df_dc.reset_index(drop=True)


def build_reduced_network_topology(
    *,
    df_buses: pd.DataFrame,
    df_ac: pd.DataFrame,
    df_dc: pd.DataFrame,
    disaggregate_parallel_ac: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Build the AC/DC topology tables consumed by the optimization model.

    By default AC edges are aggregated to endpoint corridors. With
    disaggregate_parallel_ac=True, each reduced AC edge is expanded into
    single-circuit model elements while parent_corr_id keeps the aggregated
    corridor identity for outputs and visualisation.
    """
    _opf_log(
        "Building reduced network topology: "
        f"raw_buses={len(df_buses)}, raw_ac_edges={len(df_ac)}, raw_dc_links={len(df_dc)}"
    )

    buses_red = df_buses.copy()
    buses_red["bus_id"] = buses_red["bus_id"].astype(str)
    buses_red["country"] = buses_red["country"].map(_norm_country_upper)

    if not df_ac.empty:
        _require_columns(
            df_ac,
            {
                "ac_id",
                "bus0",
                "bus1",
                "circuits",
                "series_beta_mw_per_rad",
                "fmax",
            },
            label="Normalized AC edge table",
        )
        if df_ac["ac_id"].astype(str).duplicated().any():
            raise ValueError("Normalized AC edge identifiers must be unique")

    def _ordered_endpoints(u: Any, v: Any) -> tuple[str, str]:
        a = str(u)
        b = str(v)
        return (a, b) if a <= b else (b, a)

    line_to_corr: dict[str, str] = {}
    ac_rows: list[dict[str, Any]] = []

    if disaggregate_parallel_ac:
        circuit_seq = 0
        for row in df_ac.itertuples(index=False):
            n0, n1 = _ordered_endpoints(row.bus0, row.bus1)
            if n0 == n1:
                continue
            parent_corr_id = f"ac_{n0}__{n1}"
            source_id = str(getattr(row, "ac_id", f"ac_edge_{circuit_seq}"))
            n_units = _strict_parallel_count(
                row.circuits, label=f"AC circuits for {source_id}"
            )
            beta_total = float(row.series_beta_mw_per_rad)
            fmax_total = float(row.fmax)
            if not np.isfinite(beta_total) or beta_total <= 0.0:
                raise ValueError(
                    f"AC series beta for {source_id} must be finite and positive"
                )
            if not np.isfinite(fmax_total) or fmax_total <= 0.0:
                raise ValueError(f"AC capacity for {source_id} must be finite and positive")
            beta_parts = _equal_parts(beta_total, n_units)
            fmax_parts = _equal_parts(fmax_total, n_units)
            b_shunt_total = _as_float(getattr(row, "b_shunt_s", np.nan), np.nan)
            b_shunt_parts = (
                _equal_parts(b_shunt_total, n_units)
                if np.isfinite(b_shunt_total)
                else [np.nan] * n_units
            )
            line_to_corr[source_id] = parent_corr_id
            for unit_idx in range(1, n_units + 1):
                circuit_seq += 1
                beta_part = beta_parts[unit_idx - 1]
                ac_rows.append(
                    {
                        "corr_id": (
                            f"{parent_corr_id}__{_safe_id_token(source_id)}"
                            f"__c{unit_idx:02d}"
                        ),
                        "parent_corr_id": parent_corr_id,
                        "source_ac_id": source_id,
                        "branch_type": str(getattr(row, "branch_type", "line")),
                        "source_circuits": n_units,
                        "n_from": n0,
                        "n_to": n1,
                        "b_shunt_sum_s": b_shunt_parts[unit_idx - 1],
                        "series_beta_sum_mw_per_rad": beta_part,
                        # Compatibility alias: b_sum is series beta, never shunt b.
                        "b_sum": beta_part,
                        "fmax_sum": fmax_parts[unit_idx - 1],
                        "n_parallel": 1,
                    }
                )
    else:
        ac_agg: dict[tuple[str, str], dict[str, Any]] = defaultdict(
            lambda: {
                "series_beta_sum_mw_per_rad": 0.0,
                "b_shunt_sum_s": 0.0,
                "has_b_shunt": False,
                "fmax_sum": 0.0,
                "n_parallel": 0,
                "branch_types": set(),
            }
        )
        for row in df_ac.itertuples(index=False):
            n0, n1 = _ordered_endpoints(row.bus0, row.bus1)
            if n0 == n1:
                continue
            corr_id = f"ac_{n0}__{n1}"
            source_id = str(row.ac_id)
            beta_total = float(row.series_beta_mw_per_rad)
            fmax_total = float(row.fmax)
            if not np.isfinite(beta_total) or beta_total <= 0.0:
                raise ValueError(
                    f"AC series beta for {source_id} must be finite and positive"
                )
            if not np.isfinite(fmax_total) or fmax_total <= 0.0:
                raise ValueError(f"AC capacity for {source_id} must be finite and positive")
            ac_agg[(n0, n1)]["series_beta_sum_mw_per_rad"] += beta_total
            b_shunt = _as_float(getattr(row, "b_shunt_s", np.nan), np.nan)
            if np.isfinite(b_shunt):
                ac_agg[(n0, n1)]["b_shunt_sum_s"] += b_shunt
                ac_agg[(n0, n1)]["has_b_shunt"] = True
            ac_agg[(n0, n1)]["fmax_sum"] += fmax_total
            ac_agg[(n0, n1)]["n_parallel"] += _strict_parallel_count(
                row.circuits, label=f"AC circuits for {source_id}"
            )
            ac_agg[(n0, n1)]["branch_types"].add(
                str(getattr(row, "branch_type", "line"))
            )
            line_to_corr[str(row.ac_id)] = corr_id

        ac_rows = [
            {
                "corr_id": f"ac_{a}__{b}",
                "parent_corr_id": f"ac_{a}__{b}",
                "source_ac_id": "",
                "branch_type": (
                    next(iter(vals["branch_types"]))
                    if len(vals["branch_types"]) == 1
                    else "mixed"
                ),
                "source_circuits": int(vals["n_parallel"]),
                "n_from": a,
                "n_to": b,
                "b_shunt_sum_s": (
                    vals["b_shunt_sum_s"] if vals["has_b_shunt"] else np.nan
                ),
                "series_beta_sum_mw_per_rad": vals["series_beta_sum_mw_per_rad"],
                # Compatibility alias: b_sum is series beta, never shunt b.
                "b_sum": vals["series_beta_sum_mw_per_rad"],
                "fmax_sum": vals["fmax_sum"],
                "n_parallel": int(vals["n_parallel"]),
            }
            for (a, b), vals in sorted(ac_agg.items())
        ]
    ac_corr = pd.DataFrame(ac_rows)

    dc_rows = []
    for row in df_dc.itertuples(index=False):
        if str(row.bus0) == str(row.bus1):
            continue
        dc_rows.append(
            {
                "dc_id": str(row.dc_id),
                "n_from": str(row.bus0),
                "n_to": str(row.bus1),
                "pmax": _as_float(getattr(row, "pmax", 0.0)),
                "n_parallel": max(1, round(_as_float(getattr(row, "n_links", 1.0), 1.0))),
                "branch_type": str(getattr(row, "branch_type", "link")),
            }
        )
    dc_links = pd.DataFrame(dc_rows)
    if not dc_links.empty:
        dc_links = dc_links.drop_duplicates(subset=["dc_id"]).reset_index(drop=True)

    _opf_log(
        "Reduced network topology built: "
        f"buses={len(buses_red)}, ac_corridors={len(ac_corr)}, dc_links={len(dc_links)}, "
        f"disaggregate_parallel_ac={bool(disaggregate_parallel_ac)}"
    )
    return buses_red.reset_index(drop=True), ac_corr.reset_index(drop=True), dc_links, line_to_corr
