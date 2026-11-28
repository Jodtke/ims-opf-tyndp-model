"""Static bus load shares of the load disaggregation and the country map they imply."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from .fileio import read_csv_auto

if TYPE_CHECKING:
    import pandas as pd

Normalizer = Callable[[object], str]


def load_load_shares(
    path: str | os.PathLike[str],
    *,
    normalize: Normalizer,
    positive_only: bool = False,
    io_path: bool = False,
) -> pd.DataFrame:
    """Return ``country, bus_id, load_share`` with shares summing to one per country.

    ``positive_only`` drops buses without load before normalising.
    """
    import numpy as np
    import pandas as pd

    df = read_csv_auto(path, io_path=io_path)
    if {"country", "bus", "load_share"}.issubset(df.columns):
        out = df[["country", "bus", "load_share"]].rename(columns={"bus": "bus_id"}).copy()
    elif {"country", "bus_id", "load_share"}.issubset(df.columns):
        out = df[["country", "bus_id", "load_share"]].copy()
    elif {"country", "bus", "share"}.issubset(df.columns):
        out = df[["country", "bus", "share"]].rename(columns={"bus": "bus_id", "share": "load_share"}).copy()
    elif {"country", "bus_id", "share"}.issubset(df.columns):
        out = df[["country", "bus_id", "share"]].rename(columns={"share": "load_share"}).copy()
    elif {"country", "bus", "allocated_load_mw"}.issubset(df.columns):
        work = df[["country", "bus", "allocated_load_mw"]].rename(columns={"bus": "bus_id"}).copy()
        work["allocated_load_mw"] = pd.to_numeric(work["allocated_load_mw"], errors="coerce").fillna(0.0)
        out = work.groupby(["country", "bus_id"], as_index=False)["allocated_load_mw"].mean()
        out["load_share"] = out["allocated_load_mw"] / out.groupby("country")["allocated_load_mw"].transform(
            "sum"
        ).replace(0.0, np.nan)
        out = out.drop(columns=["allocated_load_mw"])
    else:
        raise KeyError(f"{path} does not contain a recognized load-share schema.")
    out["country"] = out["country"].map(normalize)
    out["bus_id"] = out["bus_id"].astype(str)
    out["load_share"] = pd.to_numeric(out["load_share"], errors="coerce").fillna(0.0)
    if positive_only:
        out = out[out["load_share"] > 0.0]
    out = out.groupby(["country", "bus_id"], as_index=False)["load_share"].sum()
    total = out.groupby("country")["load_share"].transform("sum")
    out["load_share"] = np.divide(
        out["load_share"],
        total,
        out=np.zeros(len(out), dtype=float),
        where=total.to_numpy(dtype=float) > 0.0,
    )
    return out


def source_country_mapping_from_load_shares(
    path: str | os.PathLike[str] | None,
    *,
    normalize: Normalizer,
    io_path: bool = False,
) -> dict[str, str]:
    """Map TYNDP source countries to the model countries of a load-share file.

    The load disaggregation lists the members of every model country in
    ``source_countries``; each source follows that list, while a source that is
    a model country itself keeps its code. Northern Ireland is therefore a
    separate model country unless the grid clusters it into ``IE_NOIE``
    (FCUC: ``IE_NOIE`` <- ``IE,NI,NIR``). Share files without an NI member fall
    back to the load-runner rule: NI if it is a model country, else IE_NOIE.
    """
    if path is None or not Path(path).exists():
        return {}
    df = read_csv_auto(path, io_path=io_path)
    if "country" not in df.columns or "source_countries" not in df.columns:
        return {}
    model_countries = set(df["country"].map(normalize))
    mapping: dict[str, str] = {}
    for row in df[["country", "source_countries"]].drop_duplicates().itertuples(index=False):
        model_country = normalize(row.country)
        for raw_source in str(row.source_countries or "").split(","):
            source = normalize(raw_source)
            if source:
                mapping[source] = source if source in model_countries else model_country
    if "NI" not in mapping and "NI" not in model_countries and "IE_NOIE" in model_countries:
        mapping["NI"] = "IE_NOIE"
    return mapping
