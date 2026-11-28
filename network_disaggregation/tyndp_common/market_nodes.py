"""Source countries of TYNDP rows reported per market node.

TYNDP 2024 reports Northern Ireland as country ``UK`` with market node ``UKNI``.
Tables with a market-node column take the source country from the node
(:func:`source_countries`). Country-aggregated tables without nodes (the
prepared thermal and BESS tables) are split with the matching per-node source
table (:func:`split_market_node_sources`).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from .countries import normalize_model_country, normalize_source_country

if TYPE_CHECKING:
    import pandas as pd

LOG = logging.getLogger(__name__)
Normalizer = Callable[[object], str]


def source_countries(
    frame: pd.DataFrame,
    *,
    normalize: Normalizer,
    country_column: str = "country",
    node_column: str = "market_node",
) -> pd.Series:
    """Return the source country per row, from the market node when it is known.

    Without ``node_column`` the country column is normalised with ``normalize``.
    """
    import pandas as pd

    if node_column not in frame.columns:
        return frame[country_column].map(normalize)
    cache: dict[tuple[object, object], str] = {}
    values = []
    for key in zip(frame[country_column], frame[node_column]):
        if key not in cache:
            cache[key] = normalize_source_country(key[0], key[1], fallback=normalize)
        values.append(cache[key])
    return pd.Series(values, index=frame.index, dtype=object)


def split_market_node_sources(
    frame: pd.DataFrame,
    nodes: pd.DataFrame,
    *,
    value_columns: Sequence[str],
    normalize: Normalizer,
    key_columns: Sequence[str] = (),
    country_column: str = "country",
    node_country_column: str | None = None,
    node_column: str = "market_node",
    tolerance: float = 1.0,
) -> pd.DataFrame:
    """Move market nodes that are a source country of their own out of country totals.

    ``frame`` holds country totals without market nodes; ``nodes`` the same
    quantities per market node, already restricted to the target year and
    scenario. For each node whose source country differs from its country
    column (``UKNI`` -> ``NI``), the node values are subtracted from the parent
    rows with equal ``key_columns`` and appended as rows of the node's source
    country; the parent keeps the remainder. Other columns are copied from the
    first parent row. ``node_country_column`` names the country column of
    ``nodes`` if it differs from ``country_column``. Rounded country totals may
    be exceeded by ``tolerance`` at most; the parent is then set to zero.
    """
    import pandas as pd

    keys = list(key_columns)
    work = frame.copy()
    work["_split_country"] = work[country_column].map(normalize)
    node_country_column = node_country_column or country_column
    node_rows = nodes.copy()
    node_rows["_split_parent"] = node_rows[node_country_column].map(normalize)
    node_rows["_split_source"] = source_countries(
        node_rows, normalize=normalize, country_column=node_country_column, node_column=node_column
    )
    for column in value_columns:
        node_rows[column] = pd.to_numeric(node_rows[column], errors="coerce").fillna(0.0)
    node_rows = node_rows[node_rows["_split_source"].ne(node_rows["_split_parent"])]
    node_rows = node_rows[node_rows[list(value_columns)].abs().sum(axis=1).gt(0.0)]
    if node_rows.empty:
        return frame.copy()

    splits = node_rows.groupby(["_split_parent", "_split_source", *keys], as_index=False)[list(value_columns)].sum()
    dtypes = {column: work[column].dtype for column in value_columns}
    for column in value_columns:
        work[column] = pd.to_numeric(work[column], errors="coerce").astype(float)
    added = []
    for split in splits.to_dict("records"):
        selector = {key: split[key] for key in keys}
        mask = work["_split_country"].eq(split["_split_parent"])
        for key in keys:
            mask &= work[key].eq(split[key])
        if not mask.any():
            raise ValueError(f"No {split['_split_parent']} row with {selector} to split {split['_split_source']} from.")
        row = work.loc[mask].iloc[0].copy()
        for column in value_columns:
            amount = float(split[column])
            parent = work.loc[mask, column].fillna(0.0)
            total = float(parent.sum())
            if amount > total + tolerance:
                raise ValueError(
                    f"{split['_split_source']} {column}={amount:g} exceeds the {split['_split_parent']} total "
                    f"{total:g} for {selector}."
                )
            if len(parent) == 1:
                work.loc[mask, column] = max(total - amount, 0.0)
            elif total > 0.0:
                work.loc[mask, column] = parent * (max(total - amount, 0.0) / total)
            row[column] = amount
        row[country_column] = split["_split_source"]
        added.append(row)
        LOG.info(
            "split %s from %s %s: %s",
            split["_split_source"],
            split["_split_parent"],
            selector,
            {column: round(float(split[column]), 3) for column in value_columns},
        )
    out = pd.concat([work, pd.DataFrame(added).infer_objects()], ignore_index=True).drop(columns=["_split_country"])
    for column, dtype in dtypes.items():
        values = out[column]
        if pd.api.types.is_integer_dtype(dtype) and values.notna().all() and values.eq(values.round()).all():
            out[column] = values.astype(dtype)
    return out


def map_source_to_model_country(
    frame: pd.DataFrame,
    country_map: Mapping[str, str],
    *,
    normalize: Normalizer = normalize_model_country,
) -> pd.DataFrame:
    """Add the source country from the market node (``UKNI`` -> ``NI``), then the model country."""
    out = frame.copy()
    out["source_country"] = source_countries(out, normalize=normalize)
    out["country"] = out["source_country"].map(lambda country: country_map.get(country, country))
    return out
