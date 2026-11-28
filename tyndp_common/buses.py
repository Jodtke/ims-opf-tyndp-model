"""AC/DC classification of reduced-grid buses.

Reduced grids keep the DC terminal buses of HVDC systems (e.g. the three SACOI
converters) with ``dc = t`` and ``cl_dc`` cluster IDs. Generation, storage and
load are allocated to AC buses only; the converters connect the DC terminals
to the AC grid. The ID rule matches ``powerplants_common.connected_ac_bus_ids``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

DC_FLAG_VALUES = frozenset({"t", "true", "1", "yes", "y"})


def dc_bus_mask(buses: pd.DataFrame, *, flag_column: str = "dc", id_column: str = "bus_id") -> pd.Series:
    """True for DC buses: a truthy ``dc`` flag (``t``/``true``/``1``/bool) or a ``cl_dc`` ID."""
    import pandas as pd

    flag = buses[flag_column] if flag_column in buses.columns else pd.Series(False, index=buses.index)
    is_dc = flag.astype(str).str.strip().str.lower().isin(DC_FLAG_VALUES)
    return is_dc | buses[id_column].astype(str).str.strip().str.lower().str.startswith("cl_dc")


def ac_buses(buses: pd.DataFrame, *, flag_column: str = "dc", id_column: str = "bus_id") -> pd.DataFrame:
    """AC buses only."""
    return buses.loc[~dc_bus_mask(buses, flag_column=flag_column, id_column=id_column)].copy()
