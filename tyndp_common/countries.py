"""Country codes, country names and the source country of TYNDP market nodes.

TYNDP 2024 tables report Northern Ireland as country ``UK`` with market node
``UKNI``. :func:`normalize_source_country` therefore derives the source country
from the market node when it is known (``UKNI`` -> ``NI``) and from the country
column otherwise. Source countries are mapped to model countries afterwards
(cluster maps or load-share files), e.g. ``NI`` -> ``IE_NOIE`` in FCUC grids.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from .constants import SYNTHETIC_REGION_CODES

# Codes and names of the source tables that differ from the model country codes.
COUNTRY_ALIASES = {
    "UK": "GB",
    "GBR": "GB",
    "UNITED KINGDOM": "GB",
    "UNITEDKINGDOM": "GB",
    "GREAT BRITAIN": "GB",
    "GREATBRITAIN": "GB",
    "NORTHERN IRELAND": "NI",
    "NORTHERNIRELAND": "NI",
    "NORTH IRELAND": "NI",
    "NORTHIRELAND": "NI",
    "NORDIRLAND": "NI",
    "NORD IRLAND": "NI",
    "NIR": "NI",
    "UKRAINE": "UA",
    "UKR": "UA",
    "MOLDOVA": "MD",
    "REPUBLIC OF MOLDOVA": "MD",
    "MOLDOVA REPUBLIC OF": "MD",
    "MOLDAU": "MD",
    "MOLDAWIEN": "MD",
    "MOLDAVIEN": "MD",
    "MOLDAVIA": "MD",
    "MDA": "MD",
    "EL": "GR",
    "KV": "XK",
    "KO": "XK",
}
# Synthetic model regions keep their separators to match the grid.
_SYNTHETIC_REGION_BY_COMPACT = {re.sub(r"[^A-Z0-9]+", "", code): code for code in SYNTHETIC_REGION_CODES}

COUNTRY_NAME_TO_ISO2 = {
    "ALBANIA": "AL",
    "ALGERIA": "DZ",
    "AUSTRIA": "AT",
    "BELGIUM": "BE",
    "BOSNIA AND HERZEGOVINA": "BA",
    "BULGARIA": "BG",
    "CROATIA": "HR",
    "CYPRUS": "CY",
    "CZECH REPUBLIC": "CZ",
    "CZECHIA": "CZ",
    "DENMARK": "DK",
    "EGYPT": "EG",
    "ESTONIA": "EE",
    "FINLAND": "FI",
    "FRANCE": "FR",
    "GERMANY": "DE",
    "GREECE": "GR",
    "HUNGARY": "HU",
    "IRELAND": "IE",
    "ISRAEL": "IL",
    "ITALY": "IT",
    "KOSOVO": "XK",
    "LATVIA": "LV",
    "LIBYA": "LY",
    "LITHUANIA": "LT",
    "LUXEMBOURG": "LU",
    "MOLDOVA": "MD",
    "MONTENEGRO": "ME",
    "MOROCCO": "MA",
    "NETHERLANDS": "NL",
    "NORTH MACEDONIA": "MK",
    "NORWAY": "NO",
    "PALESTINE": "PS",
    "POLAND": "PL",
    "PORTUGAL": "PT",
    "ROMANIA": "RO",
    "SERBIA": "RS",
    "SLOVAKIA": "SK",
    "SLOVENIA": "SI",
    "SPAIN": "ES",
    "SWEDEN": "SE",
    "SWITZERLAND": "CH",
    "TUNISIA": "TN",
    "TURKEY": "TR",
    "UKRAINE": "UA",
    "UNITED KINGDOM": "GB",
}

ISO3_TO_ISO2 = {
    "ALB": "AL",
    "AUT": "AT",
    "BEL": "BE",
    "BGR": "BG",
    "BIH": "BA",
    "CHE": "CH",
    "CYP": "CY",
    "CZE": "CZ",
    "DEU": "DE",
    "DNK": "DK",
    "DZA": "DZ",
    "EGY": "EG",
    "ESP": "ES",
    "EST": "EE",
    "FIN": "FI",
    "FRA": "FR",
    "GBR": "GB",
    "GRC": "GR",
    "HRV": "HR",
    "HUN": "HU",
    "IRL": "IE",
    "ISR": "IL",
    "ITA": "IT",
    "LBY": "LY",
    "LTU": "LT",
    "LUX": "LU",
    "LVA": "LV",
    "MAR": "MA",
    "MDA": "MD",
    "MKD": "MK",
    "MNE": "ME",
    "NLD": "NL",
    "NOR": "NO",
    "POL": "PL",
    "PRT": "PT",
    "PSE": "PS",
    "ROU": "RO",
    "SRB": "RS",
    "SVK": "SK",
    "SVN": "SI",
    "SWE": "SE",
    "TUN": "TN",
    "TUR": "TR",
    "UKR": "UA",
    "XKX": "XK",
}

_COUNTRY_MARKET_NODES = {
    "AL": ["AL00"],
    "AT": ["AT00"],
    "BA": ["BA00"],
    "BE": ["BE00", "BEOF"],
    "BG": ["BG00"],
    "CH": ["CH00"],
    "CY": ["CY00"],
    "CZ": ["CZ00"],
    "DE": ["DE00", "DEKF", "DE011", "DE012", "DE013", "DE02", "DEOH001_OFF", "DEOH002_OFF"],
    "DK": ["DKBH", "DKE1", "DKKF", "DKNS", "DKW1", "DK1", "DK2", "DKBI", "DKEOR01_OFF", "DKW11", "DKW12"],
    "EE": ["EE00"],
    "ES": ["ES00", "ESOH001_OFF", "ESOH002_OFF", "ESOH003_OFF"],
    "FI": ["FI00", "FI02", "FIOH001_OFF"],
    "FR": ["FR00", "FR02", "FR03", "FR04", "FR08", "FR09", "FR13", "FR15", "FROH001_OFF", "FROH002_OFF", "FROH003"],
    "GB": ["UK00", "UK011", "UK02", "UK051", "UKOH004_OFF", "UKOR001_OFF"],
    "GR": ["GR00", "GR03", "GROR001_OFF"],
    "HR": ["HR00", "HR01"],
    "HU": ["HU00"],
    "IE": ["IE00"],
    "IT": ["ITCA", "ITCN", "ITCS", "ITN1", "ITS1", "ITSA", "ITSI"],
    "LT": ["LT00"],
    "LU": ["LU00", "LUG1", "LUV1"],
    "LV": ["LV00"],
    "MD": ["MD00"],
    "ME": ["ME00"],
    "MK": ["MK00"],
    "NI": ["UKNI"],
    "NL": ["NL00", "NLLL", "NL011", "NL012", "NL031", "NL032", "NL033", "NLOH001_OFF", "NLOR001_OFF"],
    "NO": ["NOM1", "NON1", "NOS0", "NOS21", "NOS22", "NOS3"],
    "PL": ["PL00", "PLOH001_OFF"],
    "PT": ["PT00", "PTOH001_OFF"],
    "RO": ["RO00", "RO03"],
    "RS": ["RS00"],
    "SE": ["SE01", "SE02", "SE03", "SE04"],
    "SI": ["SI00"],
    "SK": ["SK00"],
    "UA": ["UA00"],
    "XK": ["XK00"],
}
ZONE_TO_COUNTRY = {zone: country for country, zones in _COUNTRY_MARKET_NODES.items() for zone in zones}


def normalize_country_code(country: object) -> str:
    code = str(country or "").strip().upper()
    return COUNTRY_ALIASES.get(code, code)


def normalize_model_country(value: object) -> str:
    """Return the model country code; synthetic regions keep their canonical spelling.

    Spaces, hyphens and underscores are interchangeable, so ``IE NOIE`` and
    ``IE-NOIE`` become ``IE_NOIE``.
    """
    code = re.sub(r"[\s_\-]+", " ", str(value or "").strip().upper())
    if code in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[code]
    compact = re.sub(r"[^A-Z0-9]+", "", code)
    if compact in _SYNTHETIC_REGION_BY_COMPACT:
        return _SYNTHETIC_REGION_BY_COMPACT[compact]
    return COUNTRY_ALIASES.get(compact, code)


def normalize_country_name_or_code(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""

    upper = text.upper()
    if len(upper) == 2:
        return normalize_country_code(upper)
    if len(upper) == 3 and upper.isalpha():
        return normalize_country_code(ISO3_TO_ISO2.get(upper, upper))

    mapped = COUNTRY_NAME_TO_ISO2.get(upper)
    if mapped:
        return normalize_country_code(mapped)

    try:
        import pycountry  # type: ignore

        match = pycountry.countries.search_fuzzy(text)[0]
        alpha2 = getattr(match, "alpha_2", "")
        if alpha2:
            return normalize_country_code(alpha2)
    except Exception:
        pass

    return normalize_country_code(text)


def normalize_source_country(
    raw_country: object,
    zone: object = "",
    *,
    fallback: Callable[[object], str] | None = None,
) -> str:
    """Return the source country of a TYNDP row, preferring its market node.

    Rows of unknown market nodes keep their country column, normalised by
    ``fallback`` when given (a module's own country normaliser).
    """
    zone_key = str(zone or "").strip().upper()
    if zone_key in {"NONE", "NAN", "NA", "N/A"}:
        zone_key = ""
    if zone_key in ZONE_TO_COUNTRY:
        return ZONE_TO_COUNTRY[zone_key]
    if fallback is not None:
        return fallback(raw_country)
    country = normalize_country_code(normalize_country_name_or_code(raw_country))
    if country:
        return country
    return normalize_country_code(zone_key[:2]) if len(zone_key) >= 2 else ""
