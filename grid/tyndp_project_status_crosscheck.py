"""Cross-check TYNDP 2020 NT transmission projects against the TYNDP 2024 project list.

The grid pipeline adds the TYNDP 2020 NT project assets (new/upgraded lines and
links) up to the target year. The 2040 CEP keeps projects commissioned after
2030 only if their TYNDP 2020 status is ``under_construction``
(``planning/configs/cep.yaml``, ``network.tyndp_projects``). This script
documents, per project asset, its TYNDP 2020 data, whether it is part of the raw
target-year network, its treatment in the 2040 CEP and the status of the same
project number in the TYNDP 2024 project list (status IDs 1-4). Project numbers
are shared between TYNDP editions, so assets are matched by ``tyndp2020_proj_id``.

Read-only for all inputs; writes one CSV and a JSON manifest next to it.

Example::

    python grid/tyndp_project_status_crosscheck.py \
        --project-dir "/path/to/data/network/grid/tyndp2020_nt_transmission_projects" \
        --raw-network "/path/to/data/network/grid/target_year_2040/raw_tyndp2020_network_without_A3" \
        --output "/path/to/data/network/grid/tyndp2020_nt_transmission_projects/tyndp2020_projects_tyndp2024_status.csv"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_FILES = {
    "new_line": "tyndp2020_new_lines.csv",
    "new_link": "tyndp2020_new_links.csv",
    "upgrade_line": "tyndp2020_upgraded_lines.csv",
    "upgrade_link": "tyndp2020_upgraded_links.csv",
}
TYNDP2024_FILE = "tyndp2024_nt_transmission_projects.csv"
TYNDP2024_STATUS = {1: "under_consideration", 2: "in_planning_not_permitting", 3: "in_permitting", 4: "under_construction"}
TAG_PATTERN = re.compile(r'"([^"]+)"=>"([^"]*)"')


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_hstore(text: str) -> dict[str, str]:
    """Parse the PyPSA-Eur style ``"key"=>"value"`` tag strings of the project lists."""
    return dict(TAG_PATTERN.findall(str(text).replace('""', '"')))


def parse_semicolon_tags(text: str) -> dict[str, str]:
    """Parse ``key=value;key=value`` tags of the raw network tables."""
    out = {}
    for part in str(text).split(";"):
        if "=" in part:
            key, value = part.split("=", 1)
            out[key.strip()] = value.strip()
    return out


def read_project_lists(project_dir: Path) -> pd.DataFrame:
    frames = []
    for kind, name in PROJECT_FILES.items():
        frame = pd.read_csv(project_dir / name)
        frame = frame.rename(columns={frame.columns[0]: "row_id"})
        tags = frame["tags"].map(parse_hstore)
        is_line = kind.endswith("line")
        frames.append(pd.DataFrame({
            "kind": kind,
            "row_id": frame["row_id"].astype(str),
            "tyndp2020_proj_id": tags.map(lambda t: t.get("tyndp2020_proj_id", "")),
            "tyndp2020_invest_id": tags.map(lambda t: t.get("tyndp2020_invest_id", "")),
            "build_year": pd.to_numeric(frame["build_year"], errors="coerce").astype("Int64"),
            "status_2020": frame["project_status"].astype(str),
            "status_2020_tag": tags.map(lambda t: t.get("tyndp_status", "")),
            "length_km": pd.to_numeric(frame["length"], errors="coerce"),
            "v_nom_kv": pd.to_numeric(frame["v_nom"], errors="coerce") if is_line else float("nan"),
            "num_parallel": pd.to_numeric(frame["num_parallel"], errors="coerce") if is_line else float("nan"),
            "p_nom_mw": float("nan") if is_line else pd.to_numeric(frame["p_nom"], errors="coerce"),
            "url": tags.map(lambda t: t.get("url", "")),
        }))
    return pd.concat(frames, ignore_index=True)


def add_hub_rows(projects: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Represent offshore-hub legs of the raw network as rows built from their two project-list links.

    The grid pipeline replaces hub projects by direct links between the hub's onshore
    ends (asset ids ``tyndp2020_new_link_HUB_<row>_<row>``); each such link combines
    two rows of ``tyndp2020_new_links.csv``.
    """
    links = projects[projects["kind"].eq("new_link")].set_index("row_id")
    rows = []
    for row_id in raw.loc[raw["row_id"].str.startswith("HUB_"), "row_id"]:
        parts = re.findall(r"TYNDP2020_\d+", row_id)
        missing = [part for part in parts if part not in links.index]
        if len(parts) != 2 or missing:
            raise ValueError(f"Cannot resolve hub link {row_id}: missing {missing}")
        members = links.loc[parts]
        years = members["build_year"].dropna().unique()
        rows.append({
            "kind": "hub_link",
            "row_id": row_id,
            "tyndp2020_proj_id": "|".join(sorted(set(members["tyndp2020_proj_id"]))),
            "tyndp2020_invest_id": "|".join(members["tyndp2020_invest_id"]),
            "build_year": int(max(years)) if len(years) else pd.NA,
            "status_2020": "|".join(sorted(set(members["status_2020"]))),
            "status_2020_tag": "|".join(sorted(set(members["status_2020_tag"]))),
            "length_km": float("nan"),
            "v_nom_kv": float("nan"),
            "num_parallel": float("nan"),
            "p_nom_mw": float("nan"),
            "url": "|".join(sorted(set(members["url"]))),
            "hub_members": "|".join(parts),
        })
    if not rows:
        return projects.assign(hub_members="")
    hub = pd.DataFrame(rows)
    hub["build_year"] = hub["build_year"].astype("Int64")
    members = set("|".join(hub["hub_members"]).split("|"))
    projects = projects.assign(hub_members="")
    projects.loc[projects["kind"].eq("new_link") & projects["row_id"].isin(members), "hub_members"] = "component of hub links"
    return pd.concat([projects, hub], ignore_index=True)


def read_raw_network_assets(raw_dir: Path) -> pd.DataFrame:
    rows = []
    for table, id_column, rating in (("lines", "line_id", "s_nom"), ("links", "link_id", "p_nom")):
        frame = pd.read_csv(
            raw_dir / f"{table}.csv", sep=";", usecols=lambda c: c in {id_column, "grid_source", "tags", rating}
        )
        frame = frame[frame["grid_source"].astype(str).str.startswith("tyndp2020")]
        for asset_id, tags, value in zip(frame[id_column].astype(str), frame["tags"], frame[rating]):
            match = re.match(r"^tyndp2020_(new|upgrade)_(line|link)_(.+)$", asset_id)
            if match is None:
                raise ValueError(f"Unexpected TYNDP asset id in {table}.csv: {asset_id}")
            parsed = parse_semicolon_tags(tags)
            if parsed.get("tyndp_project_id") != match.group(3):
                raise ValueError(f"Asset id and tag disagree for {asset_id}: {parsed.get('tyndp_project_id')}")
            kind = "hub_link" if match.group(3).startswith("HUB_") else f"{match.group(1)}_{match.group(2)}"
            rows.append({
                "kind": kind,
                "row_id": match.group(3),
                "raw_asset_id": asset_id,
                "raw_rating_mw": pd.to_numeric(value, errors="coerce"),
                "raw_status": parsed.get("status", ""),
                "raw_build_year": pd.to_numeric(parsed.get("build_year"), errors="coerce"),
            })
    return pd.DataFrame(rows)


def read_tyndp2024(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            frame = pd.read_csv(path, sep=";", encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Cannot decode {path}")
    # The export contains trailing empty rows; keep rows with a numeric project ID only.
    ids = pd.to_numeric(frame["Project ID"], errors="coerce")
    frame = frame.loc[ids.notna()].copy()
    frame["Project ID"] = ids[ids.notna()].astype(int).astype(str)
    status_column = next(c for c in frame.columns if c.startswith("Status ID"))
    year_column = next(c for c in frame.columns if c.startswith("Commissioning Year"))
    ref2030 = next(c for c in frame.columns if "2030 reference grid" in c)
    ref2035 = next(c for c in frame.columns if "2035 reference grid" in c)
    status_id = pd.to_numeric(frame[status_column], errors="coerce").astype("Int64")
    out = pd.DataFrame({
        "tyndp2020_proj_id": frame["Project ID"].astype(str).str.strip(),
        "tyndp2024_project_name": frame["Project Name"].astype(str).str.strip(),
        "tyndp2024_status_id": status_id,
        "tyndp2024_status": status_id.map(TYNDP2024_STATUS),
        "tyndp2024_commissioning_year": frame[year_column].astype(str).str.strip(),
        "tyndp2024_in_2030_reference_grid": frame[ref2030].astype(str).str.strip(),
        "tyndp2024_in_2035_reference_grid": frame[ref2035].astype(str).str.strip(),
    })
    if out["tyndp2020_proj_id"].duplicated().any():
        raise ValueError("Duplicated project IDs in the TYNDP 2024 list")
    return out


def treatment(row, after_year: int, target_year: int, statuses: set[str]) -> str:
    if not row["in_raw_network"]:
        if row["hub_members"] == "component of hub links":
            return "in raw network via hub links"
        return "not in raw network"
    year = row["effective_build_year"]
    if pd.isna(year):
        return "no build year"
    if year <= after_year:
        return f"fixed (commissioned by {after_year})"
    if year > target_year:
        return f"not built by {target_year}"
    return "fixed (committed status)" if row["effective_status"] in statuses else "expansion option"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--raw-network", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--after-year", type=int, default=2030)
    parser.add_argument("--target-year", type=int, default=2040)
    parser.add_argument("--statuses", nargs="+", default=["under_construction"])
    args = parser.parse_args()

    raw = read_raw_network_assets(args.raw_network)
    projects = add_hub_rows(read_project_lists(args.project_dir), raw)
    merged = projects.merge(raw, on=["kind", "row_id"], how="left", validate="one_to_one")
    merged["in_raw_network"] = merged["raw_asset_id"].notna()
    # The raw-network tags are authoritative; hub links fall back to their project rows.
    merged["effective_build_year"] = merged["raw_build_year"].fillna(merged["build_year"].astype("float"))
    merged["effective_status"] = merged["raw_status"].where(merged["raw_status"].fillna("").ne(""), merged["status_2020"])
    unknown = raw.merge(projects[["kind", "row_id"]], on=["kind", "row_id"], how="left", indicator=True)
    if (unknown["_merge"] != "both").any():
        raise ValueError(f"Raw network assets without project-list row: {unknown.loc[unknown['_merge'] != 'both', 'raw_asset_id'].tolist()}")
    merged["cep_treatment"] = merged.apply(
        treatment, axis=1, after_year=args.after_year, target_year=args.target_year, statuses=set(args.statuses)
    )
    merged = merged.merge(read_tyndp2024(args.project_dir / TYNDP2024_FILE), on="tyndp2020_proj_id", how="left")
    merged["tyndp2024_matched"] = merged["tyndp2024_project_name"].notna()
    merged = merged.sort_values(["cep_treatment", "kind", "build_year", "row_id"]).reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output, index=False)

    window = merged[merged["in_raw_network"] & merged["effective_build_year"].gt(args.after_year)
                    & merged["effective_build_year"].le(args.target_year)]
    summary = {
        "assets_in_window": int(len(window)),
        "assets_in_window_by_kind": window["kind"].value_counts().to_dict(),
        "projects_in_window": int(window["tyndp2020_proj_id"].nunique()),
        "status_2020_in_window": window["effective_status"].value_counts().to_dict(),
        "assets_matched_in_tyndp2024": int(window["tyndp2024_matched"].sum()),
        "tyndp2024_status_in_window": window["tyndp2024_status"].fillna("not matched").value_counts().to_dict(),
        "under_construction_2020_or_2024": int(
            (window["effective_status"].eq("under_construction") | window["tyndp2024_status_id"].eq(4)).sum()
        ),
    }
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "grid/tyndp_project_status_crosscheck.py",
        "after_year": args.after_year,
        "target_year": args.target_year,
        "committed_statuses": args.statuses,
        "inputs_sha256": {
            **{name: sha256(args.project_dir / name) for name in [*PROJECT_FILES.values(), TYNDP2024_FILE]},
            "raw lines.csv": sha256(args.raw_network / "lines.csv"),
            "raw links.csv": sha256(args.raw_network / "links.csv"),
        },
        "inputs": {"project_dir": str(args.project_dir), "raw_network": str(args.raw_network)},
        "summary": summary,
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
