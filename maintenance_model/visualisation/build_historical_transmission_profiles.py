"""Historical W17–W16 transmission maintenance profiles from ENTSO-E notices and assets."""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.data_roots import ENTSOE_RAW_ROOT
from visualisation.build_historical_maintenance_comparison_figures import (
    HISTORICAL_COLOUR,
    plot_system_availability,
)
from visualisation.publication_metrics import add_month_segments
from visualisation.publication_plots import save_figure, style_month_axis, style_share_axis, weekly_outage_stack_figure
from visualisation.publication_style import (
    COMBINED_STUDY_YEARS,
    COUNTRY_DISPLAY_AGGREGATION,
    MODEL_ORDER,
    TRANSMISSION_COLOURS,
    WEEKS,
    configure_matplotlib,
)

ARCHIVE = "UnavailabilityInTheTransmissionGrid_10.1.A_B_r3.1"
REGISTER = "TransmissionAssets_r3.1"
SYSTEM = "MODEL"
CLASSES = ("AC+DC", "AC", "DC")
LINE_TYPES = {"AC Link": "AC", "DC Link": "DC"}
FILTERS = {"planned": "Historical planned", "maintenance": "Historical maintenance"}
PAPER_MODELS = tuple(label for label in MODEL_ORDER if label.startswith(("n128-", "n256-")))
PAPER_MIP_MODELS = tuple(label for label in PAPER_MODELS if label.endswith("-MIP"))
RENAME = {
    "InstanceCode": "doc",
    "Version": "version",
    "OldVersion": "old",
    "Status": "status",
    "Type": "kind",
    "VersionPublicationTimestamp(UTC)": "published",
    "StartOutage(UTC)": "out_start",
    "EndOutage(UTC)": "out_end",
    "StartTimeSeries(UTC)": "ts_start",
    "EndTimeSeries(UTC)": "ts_end",
    "AssetsCodes": "codes",
    "AssetsTypes": "types",
    "OutAreaMapCode": "area_from",
    "InAreaMapCode": "area_to",
    "Reason": "reason",
}
REVISION = ["doc", "version", "published"]
DETAIL = ["doc", "start", "end", "codes", "types", "area_from", "area_to", "maintenance"]
INVENTORY_FIELDS = ("registered_line_h", "rated_line_h", "registered_mw_h")
NOTICE_FIELDS = ("line_h", "mw_h", "notice_h", "assigned_h")
WEEK = 7 * 24 * 3600


def iso_start(year: int) -> pd.Timestamp:
    return pd.Timestamp(date.fromisocalendar(year, 17, 1))


def seconds(series: pd.Series) -> pd.Series:
    """Convert the UTC strings to epoch seconds, preserving missing dates."""
    return (pd.to_datetime(series, errors="raise") - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)


def month_files(folder: Path, start: pd.Timestamp, end: pd.Timestamp) -> list[Path]:
    files = sorted(folder.glob(f"????_??_{ARCHIVE}.csv"))
    present = {p.name[:7] for p in files}
    required = {p.strftime("%Y_%m") for p in pd.period_range(start, end - pd.Timedelta(seconds=1), freq="M")}
    if missing := sorted(required - present):
        raise ValueError(f"Missing monthly notice files in {folder}: {', '.join(missing)}")
    return files


def latest_headers(rows: pd.DataFrame) -> pd.DataFrame:
    # A withdrawal in a later version or a month outside the study suppresses
    # the entire earlier document. Keep every interval of the winning issue.
    ordered = rows.drop_duplicates().sort_values(REVISION + ["blocked"])
    return ordered.drop_duplicates("doc", keep="last", ignore_index=True)


def read_notices(files: list[Path], start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Resolve notice revisions before extracting active transmission outage intervals for the study period."""
    headers, details = [], []
    raw_count = 0
    for index, path in enumerate(files, 1):
        month = pd.to_datetime(path.name[:7], format="%Y_%m")
        lo = max(start, month)
        hi = min(end, month + pd.offsets.MonthBegin(1))
        has_detail = hi > lo
        columns = (
            RENAME
            if has_detail
            else (
                "InstanceCode",
                "Version",
                "OldVersion",
                "Status",
                "Type",
                "VersionPublicationTimestamp(UTC)",
            )
        )
        file_headers, file_rows = [], []
        for raw in pd.read_csv(
            path, sep="\t", usecols=columns, dtype=str, keep_default_na=False, chunksize=150_000
        ):
            raw_count += len(raw)
            raw.rename(columns=RENAME, inplace=True)
            if raw.doc.eq("").any():
                raise ValueError(f"Missing InstanceCode in {path.name}")
            raw["version"] = pd.to_numeric(raw.version, errors="raise")
            raw["blocked"] = (
                (raw.old.str.lower() != "false") | (raw.status != "Active") | (raw.kind != "Planned")
            )
            file_headers.append(latest_headers(raw[REVISION + ["blocked"]]))
            if has_detail:
                use = raw.loc[~raw.blocked].copy()
                if use.empty:
                    continue
                # TS windows partition the published outage. Missing TS bounds
                # fall back to event bounds within this source month.
                for side, bound in (("start", lo), ("end", hi)):
                    event = seconds(use[f"out_{side}"])
                    window = seconds(use[f"ts_{side}"])
                    if (event.isna() & window.isna()).any():
                        raise ValueError(f"Missing both {side} bounds in {path.name}")
                    v = pd.concat([event, window], axis=1)
                    t = int((bound - pd.Timestamp("1970-01-01")).total_seconds())
                    use[side] = (
                        v.max(axis=1).clip(lower=t) if side == "start" else v.min(axis=1).clip(upper=t)
                    )
                use["maintenance"] = use.reason.str.strip().str.casefold().eq("foreseen maintenance")
                file_rows.append(use.loc[use.end > use.start, REVISION[1:] + DETAIL].drop_duplicates())
        if file_headers:
            headers.append(latest_headers(pd.concat(file_headers, ignore_index=True)))
        if file_rows:
            details.append(pd.concat(file_rows, ignore_index=True).drop_duplicates())
        if index % 12 == 0 or index == len(files):
            print(f"Read {index}/{len(files)} months ({raw_count:,} source rows)", flush=True)
    current = latest_headers(pd.concat(headers, ignore_index=True))
    current = current.loc[~current.blocked, REVISION]
    if not details:
        return pd.DataFrame(columns=DETAIL), {
            "files": len(files),
            "raw_rows": raw_count,
            "planned_documents_in_period": 0,
        }
    data = pd.concat(details, ignore_index=True).merge(current, on=REVISION, validate="many_to_one")[DETAIL]
    data = data.drop_duplicates(ignore_index=True)
    return data, {
        "files": len(files),
        "raw_rows": raw_count,
        "planned_documents_in_period": data.doc.nunique(),
    }


def register_country(area: str) -> str:
    base = "DE" if area.startswith("DE_") else {"NIE": "NI", "GB_NIR": "NI"}.get(area, area)
    return COUNTRY_DISPLAY_AGGREGATION.get(base, base)


def reporting_countries(area: str, countries: set[str]) -> set[str]:
    # The impacted bidding area can cover several countries. Its role is only
    # to locate the notice in the attribution diagnostic.
    if area == "IE_SEM":
        return {"IE", "NI"} & countries
    if area in {"DE_AT_LU", "DE-AT-LU"}:
        return {"DE+LU", "AT"} & countries
    if area.startswith(("DE_", "GB_NIR")):
        return {register_country(area)} & countries
    parts = re.split("[-_]", area)
    return {register_country(re.sub(r"\d+$", "", p)) for p in parts} & countries


@dataclass(frozen=True)
class AssetPeriod:
    start: int
    end: int
    kind: str
    countries: tuple[str, ...]
    mw: float


def distinct_periods(records):
    """Yield half-open intervals and their simultaneous, distinct metadata."""
    changes = defaultdict(list)
    for start, end, value in records:
        if end > start:
            changes[start].append((value, 1))
            changes[end].append((value, -1))
    active = {}
    previous = None
    for boundary in sorted(changes):
        if active and previous is not None:
            yield previous, boundary, active.keys()
        for value, change in changes[boundary]:
            active[value] = active.get(value, 0) + change
            if active[value] == 0:
                del active[value]
        previous = boundary


def read_register(path: Path, countries: set[str], start: int, end: int):
    """Index registered assets by EIC, reporting country and validity period."""
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    frame["country"] = frame.AreaMapCode.map(register_country)
    all_types = frame.groupby("AssetCode").AssetType.agg(frozenset).to_dict()
    frame = frame.loc[frame.country.isin(countries)].copy()
    frame["start"] = seconds(frame["ValidityPeriodStart(UTC)"])
    frame["end"] = seconds(frame["ValidityPeriodEnd(UTC)"]).fillna(end)
    frame = frame.sort_values(["AssetCode", "AreaCode", "start"])
    if frame.duplicated(["AssetCode", "AreaCode", "start"]).any():
        raise ValueError("Conflicting register records with the same start and reporting area")
    following = frame.groupby(["AssetCode", "AreaCode"]).start.shift(-1)
    frame["end"] = pd.concat([frame.end, following], axis=1).min(axis=1).clip(upper=end)
    frame["start"] = frame.start.clip(lower=start)
    frame = frame.loc[(frame.AssetStatus == "COMMISSIONED") & (frame.end > frame.start)].copy()
    frame["mw"] = pd.to_numeric(frame["InstalledCapacity[MW]"], errors="raise").fillna(0)
    by_code = {}
    for code, group in frame.groupby("AssetCode"):
        if not set(group.AssetType) & LINE_TYPES.keys():
            continue
        rows = (
            (int(a), int(b), (k, c, mw))
            for a, b, k, c, mw in group[["start", "end", "AssetType", "country", "mw"]].itertuples(
                index=False, name=None
            )
        )
        timeline = []
        for a, b, active in distinct_periods(rows):
            types = {v[0] for v in active}
            if len(types) != 1 or not types <= LINE_TYPES.keys():
                continue
            ratings = {v[2] for v in active if v[2] > 0}
            territory = tuple(sorted({v[1] for v in active}))
            timeline.append(
                AssetPeriod(
                    a, b, LINE_TYPES[types.pop()], territory, ratings.pop() if len(ratings) == 1 else 0
                )
            )
        if timeline:
            by_code[code] = timeline
    return by_code, all_types


def union_intervals(intervals):
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


class WeeklyHours:
    """Accumulate exact UTC overlaps without expanding assets or notices to hourly rows."""

    def __init__(self, start, end):
        self.start = start
        self.count = (end - start) // WEEK
        self.values = defaultdict(lambda: np.zeros(self.count))

    def add(self, scopes, kind, field, a, b, weight=1.0):
        if b <= a:
            return
        first, left = divmod(a - self.start, WEEK)
        last = (b - 1 - self.start) // WEEK
        right = b - self.start - last * WEEK
        for scope in scopes:
            values = self.values[scope, kind, field]
            if first == last:
                values[first] += (b - a) / 3600 * weight
            else:
                values[first] += (WEEK - left) / 3600 * weight
                values[first + 1 : last] += 168 * weight
                values[last] += right / 3600 * weight


def assign_notices(data, by_code, all_types, countries, weekly):
    """Match published notices to registered assets and retain coverage gaps for the attribution report."""
    # Count unique document-hours for attribution, then union all matched notice
    # intervals by EIC for the (different) numerator in physical line-hours.
    outages = defaultdict(list)
    gap_docs, gap_hours = defaultdict(set), defaultdict(float)
    area_map = {s: reporting_countries(s, countries) for s in set(data.area_from) | set(data.area_to)}
    token = {
        s: frozenset(part.strip() for part in s.split("/") if part.strip())
        for s in set(data.codes) | set(data.types)
    }

    def account(a, b, kind, reason, record=None):
        if not areas and record is None:
            return
        scopes = (SYSTEM, *areas)
        for label in labels:
            weekly.add(scopes, kind, f"{label}_notice_h", a, b)
            if record is None:
                key = (label, kind, reason)
                gap_docs[key].add(doc)
                gap_hours[key] += (b - a) / 3600
            else:
                weekly.add(scopes, kind, f"{label}_assigned_h", a, b)
                outages[code, label].append((a, b))

    records = data[DETAIL].sort_values("doc").itertuples(index=False, name=None)
    for doc, rows in groupby(records, key=itemgetter(0)):
        windows = ((int(a), int(b), (c, k, f, t, m)) for _, a, b, c, k, f, t, m in rows)
        for a, b, active in distinct_periods(windows):
            codes, hints, areas = set(), set(), set()
            maintenance = False
            for c, k, f, t, m in active:
                codes.update(token[c])
                hints.update(token[k])
                areas.update(area_map[f] | area_map[t])
                maintenance |= m
            labels = FILTERS if maintenance else ("planned",)
            code = next(iter(codes)) if len(codes) == 1 else None
            types = hints or set().union(*(all_types.get(c, ()) for c in codes))
            if types and not types.intersection(LINE_TYPES):
                continue
            candidates = {LINE_TYPES[t] for t in types if t in LINE_TYPES}
            kind = candidates.pop() if len(candidates) == 1 else "unspecified"
            if code is None:
                account(a, b, kind, "multiple_codes" if codes else "missing_code")
                continue
            if code not in all_types:
                account(a, b, kind, "unknown_asset_code")
                continue
            cursor = a
            for period in by_code.get(code, ()):
                lo, hi = max(a, period.start), min(b, period.end)
                if hi <= lo:
                    continue
                if cursor < lo:
                    account(cursor, lo, kind, "no_valid_model_register_entry")
                if hints and hints != {f"{period.kind} Link"}:
                    account(lo, hi, kind, "conflicting_asset_type")
                else:
                    account(lo, hi, period.kind, "", period)
                cursor = hi
            if cursor < b:
                account(cursor, b, kind, "no_valid_model_register_entry")
    gaps = [
        (label, kind, reason, len(docs), gap_hours[label, kind, reason])
        for (label, kind, reason), docs in sorted(gap_docs.items())
    ]
    return outages, pd.DataFrame(
        gaps, columns=["filter", "line_class", "reason", "documents", "notice_hours"]
    )


def build_tables(data, register, countries, start, end):
    """Intersect asset validity and outage intervals to obtain weekly historical availability and coverage."""
    first, last = (int((t - pd.Timestamp("1970-01-01")).total_seconds()) for t in (start, end))
    weekly = WeeklyHours(first, last)
    by_code, all_types = read_register(register, countries, first, last)
    outages, gaps = assign_notices(data, by_code, all_types, countries, weekly)
    for code, periods in by_code.items():
        intervals = {label: union_intervals(outages.get((code, label), [])) for label in FILTERS}
        for p in periods:
            scopes = (SYSTEM, *p.countries)
            weekly.add(scopes, p.kind, "registered_line_h", p.start, p.end)
            if p.mw > 0:
                weekly.add(scopes, p.kind, "rated_line_h", p.start, p.end)
                weekly.add(scopes, p.kind, "registered_mw_h", p.start, p.end, p.mw)
            for label, windows in intervals.items():
                for a, b in windows:
                    lo, hi = max(p.start, a), min(p.end, b)
                    if hi > lo:
                        weekly.add(scopes, p.kind, f"{label}_line_h", lo, hi)
                        if p.mw > 0:
                            weekly.add(scopes, p.kind, f"{label}_mw_h", lo, hi, p.mw)
    iso = pd.date_range(start, end, freq="7D", inclusive="left").isocalendar()
    calendar_week = iso.week.clip(upper=52).to_numpy(dtype=int)
    calendar = {
        "season": iso.year.to_numpy(dtype=int) - (calendar_week < 17),
        "week": (calendar_week - 17) % 52 + 1,
        "iso_week": calendar_week,
    }
    frames = []
    for scope in (SYSTEM, *sorted(countries)):
        for kind in CLASSES:
            members = ("AC", "DC", "unspecified") if kind == "AC+DC" else (kind,)
            for label in FILTERS:
                values = {}
                for field in (*INVENTORY_FIELDS, *NOTICE_FIELDS):
                    source = field if field in INVENTORY_FIELDS else f"{label}_{field}"
                    values[field] = sum(weekly.values[scope, m, source] for m in members)
                frames.append(
                    pd.DataFrame(
                        dict(
                            **calendar, country=scope, line_class=kind, filter=label, elapsed_h=168, **values
                        )
                    )
                )
    keys = ["country", "line_class", "filter", "week", "iso_week"]
    annual = pd.concat(frames, ignore_index=True).groupby(["season", *keys], as_index=False).sum()
    ratios = {
        "line_share": ("line_h", "registered_line_h"),
        "mw_share": ("mw_h", "registered_mw_h"),
        "rating_coverage": ("rated_line_h", "registered_line_h"),
        "notice_coverage": ("assigned_h", "notice_h"),
    }
    for ratio, (num, den) in ratios.items():
        if (annual[num] < -1e-6).any() or (annual[num] > annual[den] + annual[den].abs() * 1e-9 + 1e-5).any():
            raise ValueError(f"Invalid numerator for {ratio}")
        annual[ratio] = annual[num] / annual[den].replace(0, np.nan)
    grouped = annual.groupby(keys, sort=False)
    # Match the thermal publication convention: each observed season contributes
    # one weekly share, regardless of changes in register size between years.
    profile = grouped[list(ratios)].mean()
    for ratio in ratios:
        profile[f"{ratio}_seasons"] = grouped[ratio].count()
    for field in (*INVENTORY_FIELDS, *NOTICE_FIELDS, "elapsed_h"):
        profile[field] = grouped[field].sum()
    for table in (annual, profile):
        table["line_share_without_notice"] = 1 - table.line_share
        table["mw_share_without_notice"] = 1 - table.mw_share
    return annual, profile.reset_index(), gaps


PROFILE_METRICS = (
    ("line_share_without_notice", "Line-hours without a notice"),
    ("mw_share_without_notice", "Rated MW without a notice"),
    ("notice_coverage", "Notice-hours assigned to a line"),
    ("rating_coverage", "Line-hours with a known MW rating"),
)
# Use the transmission asset colours for individual AC and DC series.
CLASS_STYLES = {
    "AC+DC": (HISTORICAL_COLOUR, "-", 2.1),
    "AC": (TRANSMISSION_COLOURS["AC"], "--", 1.5),
    "DC": (TRANSMISSION_COLOURS["DC"], ":", 1.7),
}


def select_paper_weeks(frame, models, *, by_type=False):
    """Require exactly one record per requested seasonal week, model and line type."""
    dimensions = {"target_year": COMBINED_STUDY_YEARS, "model_label": models, "week": WEEKS}
    if by_type:
        dimensions["line_type"] = tuple(TRANSMISSION_COLOURS)
    selected = frame.loc[
        frame.profile.eq("w17_w16") & frame.guard.eq("eg")
        & frame.target_year.isin(COMBINED_STUDY_YEARS) & frame.model_label.isin(models)
    ].copy()
    expected = pd.MultiIndex.from_product(dimensions.values(), names=list(dimensions))
    actual = selected.set_index(list(dimensions), verify_integrity=True).index
    if len(actual) != len(expected) or not expected.isin(actual).all():
        raise ValueError(f"Expected all 52 weeks for every paper series grouped by {', '.join(dimensions)}")
    return selected


def read_comparison_model(path: Path) -> pd.DataFrame:
    """Select complete seasonal, export-guard series from the combined paper table."""
    frame = pd.read_csv(path, usecols=["target_year", "model_label", "week", "profile", "guard", "available_share"])
    selected = select_paper_weeks(frame, PAPER_MODELS)
    if not selected.available_share.between(0, 1).all():
        raise ValueError(f"Invalid model transmission availability in {path}")
    return selected


def read_model_outages_by_type(paths):
    """Read unavailable MW by AC/DC asset type for the paper cases selected from the weekly model output."""
    columns = ["target_year", "model_label", "week", "profile", "guard", "line_type", "unavailable_capacity_mw"]
    data = pd.concat([pd.read_csv(path, usecols=columns) for path in paths], ignore_index=True)
    selected = select_paper_weeks(data, PAPER_MIP_MODELS, by_type=True)
    mw = selected.unavailable_capacity_mw
    if not np.isfinite(mw).all() or (mw < 0).any():
        raise ValueError("Expected finite, non-negative unavailable AC and DC capacity in the model tables")
    return add_month_segments(selected)


def historical_planned_capacity(annual):
    """Average rated MW under planned notice over elapsed hours, then equally over seasons."""
    rows = annual.loc[
        annual.country.eq(SYSTEM) & annual["filter"].eq("planned") & annual.line_class.isin(TRANSMISSION_COLOURS)
    ].copy()
    keys = ["season", "iso_week", "line_class"]
    expected = pd.MultiIndex.from_product([rows.season.unique(), WEEKS, tuple(TRANSMISSION_COLOURS)], names=keys)
    actual = rows.set_index(keys, verify_integrity=True).index
    if rows.empty or len(actual) != len(expected) or not expected.isin(actual).all() or not rows.elapsed_h.gt(0).all():
        raise ValueError("Expected elapsed hours for AC and DC in all 52 historical weeks per season")
    # In long ISO years, W52 includes W53 and has 336 elapsed hours. An unrated
    # inventory gives a missing measurement; a rated inventory with no notice gives zero.
    rows["mean_mw"] = rows.mw_h.div(rows.elapsed_h).where(rows.rated_line_h.gt(0))
    weekly = rows.groupby(["iso_week", "line_class"]).mean_mw.mean().unstack().reindex(columns=TRANSMISSION_COLOURS)
    inventory = rows.groupby("line_class")[["rated_line_h", "registered_line_h"]].sum()
    coverage = inventory.rated_line_h / inventory.registered_line_h.replace(0, np.nan)
    return weekly, coverage


def plot_planned_capacity_by_type(annual, model, figures, formats):
    """Compare historical capacity under notice with scheduled AC and DC maintenance by calendar week."""
    history, coverage = historical_planned_capacity(annual)
    shares = [f"{value:.1%} for {kind}" if pd.notna(value) else f"unavailable for {kind}"
              for kind, value in coverage.items()]
    note = ("Historical bars show the nominal capacity of lines under planned notice.\n"
            "Rating coverage across registered line-hours is " + " and ".join(shares) + ".")
    missing = history.isna().any(axis=1)
    if missing.any():
        history.loc[missing, :] = np.nan
        note += " Gaps mark weeks without ratings for a line type."
    for label in PAPER_MIP_MODELS:
        panels = [(FILTERS["planned"], history)]
        for year in COMBINED_STUDY_YEARS:
            rows = model.loc[model.model_label.eq(label) & model.target_year.eq(year)]
            weekly = rows.pivot(index="calendar_week", columns="line_type", values="unavailable_capacity_mw")
            panels.append((str(year), weekly.loc[:, list(TRANSMISSION_COLOURS)]))
        fig = weekly_outage_stack_figure(panels, ncols=2, colours=TRANSMISSION_COLOURS, note=note)
        slug = label.lower().replace("-", "_")
        save_figure(fig, figures / f"transmission_capacity_outage_by_type_{slug}_eg_historical_mw_planned",
                    formats=formats, dpi=180)


def line_figure(frame, scope, label):
    """Historical availability and coverage by line class for one territory."""
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(8.6, 5.2))
    territory = "Model area" if scope == SYSTEM else scope
    fig.suptitle(f"{territory}  ·  {FILTERS[label]}", fontsize=12, fontweight="semibold", y=0.985)
    for axis, (field, title) in zip(axes.flat, PROFILE_METRICS, strict=True):
        for kind, (colour, linestyle, width) in CLASS_STYLES.items():
            part = frame.loc[frame.line_class.eq(kind)].sort_values("iso_week")
            axis.plot(part.iso_week, part[field], color=colour, ls=linestyle, lw=width, label=kind)
        values = frame[field].dropna()
        lower = max(0.0, values.min() - 0.025) if field.endswith("_without_notice") and not values.empty else 0
        style_share_axis(axis, lower, nbins=5)
        axis.set_title(title, fontsize=10.5, fontweight="semibold", pad=4)
        style_month_axis(axis)
        if values.empty:
            axis.text(0.5, 0.5, "No denominator", transform=axis.transAxes,
                      ha="center", va="center", fontsize=9, color="#606060")
    fig.legend(handles=axes[0, 0].lines, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=len(CLASSES), frameon=False, handlelength=2.6)
    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.89), h_pad=1.25, w_pad=1.4)
    return fig


def write_tables(annual, profile, gaps, info, out):
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    annual.to_csv(tables / "season_week.csv", index=False, float_format="%.10g")
    profile.to_csv(tables / "weekly_profile.csv", index=False, float_format="%.10g")
    gaps.to_csv(tables / "attribution_gaps.csv", index=False, float_format="%.10g")
    first, last = int(annual.season.min()), int(annual.season.max())
    years = f"W17 {first} – W16 {last + 1}  ·  {last - first + 1} complete maintenance years"
    (out / "method.txt").write_text(
        f"{years}\nThe {ARCHIVE} archive contains {info['files']} monthly files and {info['raw_rows']:,} rows. "
        f"The asset register is {REGISTER}. "
        f"{info['planned_documents_in_period']:,} current planned documents have an interval in the period, before asset or area selection.\n"
        "Each ISO week is averaged over seasons with a positive denominator. W53 is combined with W52 within its season before division. "
        "The CSV files also give the contributing seasons and the underlying sums. No denominator gives an empty value.\n"
        "Current means the highest version and publication timestamp of each InstanceCode across the complete archive. "
        "Withdrawn, cancelled, superseded and forced documents are excluded. Time-series, outage, month and register windows are intersected in UTC. "
        "All planned notices and their Foreseen Maintenance subset are reported separately.\n"
        "The unweighted numerator is registered line-hours under a uniquely attributed notice. Overlapping reports for an EIC count once. "
        "The MW-weighted numerator multiplies these hours by the nominal MW valid at that time, over the same rated inventory as the denominator. "
        "Neither measure establishes the magnitude of a physical derating. The complement is the share without an attributed notice.\n"
        "Countries use the register control areas. A line can appear in multiple countries and counts once in MODEL. "
        "A unique positive rating for the same EIC and time is shared across its registered areas. Missing or conflicting ratings are excluded from MW weighting. "
        "Rating coverage is the fraction of registered line-hours with a rating.\n"
        "Notice coverage uses active planned notice-hours (one per InstanceCode at any instant). System scope includes notices affecting a model area "
        "or matched to a model asset. Country coverage refers to affected bidding/control areas in the notice. "
        "The numerator requires one unambiguous EIC valid in the model register. Unknown or mixed line classes appear only in AC+DC. "
        "Explicitly non-line notices are excluded. Gaps are diagnostic notice-hours and do not enter line-hour numerators.\n",
        encoding="utf-8",
    )


def plot_model_comparison(model, system, label, figures, formats):
    """Compare model AC+DC availability with rated historical MW without a notice."""
    history = system.loc[system.line_class.eq("AC+DC")].assign(profile="w17_w16").rename(
        columns={"mw_share_without_notice": "available_share"}
    )
    if sorted(history.week) != list(WEEKS):
        raise ValueError(f"Expected one AC+DC historical observation per study week for {label}")
    coverage = history.rating_coverage.dropna()
    if history.available_share.notna().any() and not coverage.empty:
        note = ("Historical shares use rated MW without a notice. Ratings cover "
                f"{100 * coverage.min():.1f}–{100 * coverage.max():.1f}% of registered line-hours.")
    else:
        note = "Historical MW availability has no rated observations."
    shares = model.pivot(index=["target_year", "week"], columns="model_label", values="available_share")
    if all(shares[f"{net}-Heur"].equals(shares[f"{net}-MIP"]) for net in ("n128", "n256")):
        note += " Heuristic and MIP curves coincide within each network."
    years = "_".join(map(str, COMBINED_STUDY_YEARS))
    plot_system_availability(
        model, history, value_column="available_share", historical_label=FILTERS[label],
        guard="eg", model_order=PAPER_MODELS, note=note,
        output_stem=figures / f"relative_available_transmission_capacity_historical_mw_{label}_eg_{years}",
        formats=formats, dpi=180,
    )


def render_profiles(profile, model, figures, formats):
    figures.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()
    for label in FILTERS:
        data = profile.loc[profile["filter"].eq(label)]
        system = data.loc[data.country.eq(SYSTEM)]
        country = data.loc[~data.country.eq(SYSTEM)]
        plot_model_comparison(model, system, label, figures, formats)
        save_figure(
            line_figure(system, SYSTEM, label),
            figures / f"model_area_{label}",
            formats=formats,
            dpi=180,
        )
        with PdfPages(figures / f"country_profiles_{label}.pdf") as book:
            for scope, part in country.groupby("country", sort=True):
                fig = line_figure(part, scope, label)
                book.savefig(fig)
                plt.close(fig)
        print(
            f"Exported {label} profiles for the model area and {country.country.nunique()} countries",
            flush=True,
        )


@plt.rc_context()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ENTSOE_RAW_ROOT)
    parser.add_argument("--country-table", type=Path)
    parser.add_argument("--model-table", type=Path, help="Combined weekly transmission availability of the paper runs.")
    parser.add_argument("--model-type-tables", nargs="+", type=Path,
                        help="Weekly AC/DC capacity tables from the publication datasets for 2025 and 2030/2040.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--plots-only", action="store_true",
                        help="Redraw from the saved weekly and seasonal historical tables and the model tables.")
    parser.add_argument("--formats", nargs="+", choices=("pdf", "svg", "png"), default=("pdf", "svg"))
    args = parser.parse_args(argv)
    from visualisation.publication_data import figure_base

    base = figure_base() / "base_figures"
    country_table = (
        args.country_table
        or base
        / "transmission_maintenance_country"
        / "transmission_maintenance_country_weekly_2025_2030_2040.csv"
    )
    out = args.output_dir or base / "historical_transmission_maintenance"
    model_table = args.model_table or base / "transmission_available_capacity_weekly_2025_2030_2040.csv"
    model = read_comparison_model(model_table)
    type_paths = args.model_type_tables or [
        model_table.parent.parent / dataset / "w17_w16/tables/transmission_available_capacity_by_type_weekly.csv"
        for dataset in ("actual2025", "tyndp2024")
    ]
    model_outages = read_model_outages_by_type(type_paths)
    if args.plots_only:
        profile = pd.read_csv(out / "tables" / "weekly_profile.csv")
        annual = pd.read_csv(out / "tables" / "season_week.csv")
    else:
        countries = set(pd.read_csv(country_table, usecols=["country"]).country.dropna())
        start, end = iso_start(2016), iso_start(2025)
        data, info = read_notices(month_files(args.inputs / ARCHIVE, start, end), start, end)
        annual, profile, gaps = build_tables(data, args.inputs / REGISTER / f"{REGISTER}.csv", countries, start, end)
        write_tables(annual, profile, gaps, info, out)
    render_profiles(profile, model, out / "figures", args.formats)
    plot_planned_capacity_by_type(annual, model_outages, out / "figures", args.formats)


if __name__ == "__main__":
    main()
