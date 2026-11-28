"""Small, dependency-free helpers for durable CEP run artifacts.

Keep these helpers independent of NumPy, pandas and Gurobi: maintenance
auditors and the production supervisor must also be able to inspect files
without importing the model-building stack. Hashes describe the exact file
bytes, so changing the reader's chunk size does not invalidate old manifests.

Benders generation checkpoints have stronger exclusive-write/fsync rules of
their own. Their transaction protocol is intentionally not replaced by the
single-file JSON replacement below.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
import json
import logging
import os
import zipfile
from pathlib import Path
import time
from typing import Any
import uuid

from tyndp_common.fileio import windows_io_path

LOG = logging.getLogger(__name__)


@lru_cache(maxsize=8192)
def _inside_relocation_root(path: str, root: str) -> bool:
    # A relocation ledger can name thousands of weather partitions. Resolve
    # each location once per auditor process, rather than once per certificate.
    return Path(path).resolve().is_relative_to(Path(root).resolve())


def retry_io(operation, *, timeout_s=30.):
    """Retry a repeatable filesystem operation across a brief share outage.

    A successful return is still required; persistent failures remain errors.
    Callers must preserve the previous complete file or safely overwrite an
    incomplete copy. Serialization and other non-I/O errors are not retried.
    """
    end = time.monotonic() + timeout_s
    delay, attempts = .1, 0
    while True:
        try:
            return operation()
        except OSError as error:
            remaining = end - time.monotonic()
            if remaining <= 0:
                raise
            if attempts == 0:
                LOG.warning("Temporary filesystem failure; retrying for up to %.0fs: %s", timeout_s, error)
            time.sleep(min(delay, remaining))
            delay, attempts = min(delay * 2., 2.), attempts + 1


def file_sha256(path: str | Path) -> str:
    """Hash a file in bounded memory, including multi-GB exported time series."""
    digest = hashlib.sha256()
    with windows_io_path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_support_files(root: str | Path, paths, archive: str | Path) -> list[dict]:
    """Bundle disposable working copies after verifying every archive member.

    Use only for diagnostics/history, never model inputs or current checkpoints.
    Members retain their paths relative to root. Model calculations therefore do
    not need an archive reader, and a human can recover the original evidence.
    """
    root, archive = Path(root).resolve(), Path(archive).resolve()
    sources = sorted({Path(path).resolve() for path in paths})
    if not sources:
        return []
    if not archive.is_relative_to(root):
        raise ValueError("Support archive must stay inside its result root")
    if any(not path.is_relative_to(root) or path == archive or not path.is_file() for path in sources):
        raise ValueError("Support file escapes its result root or is not a file")
    rows = [{"source": str(path), "member": path.relative_to(root).as_posix(), "sha256": file_sha256(path)}
            for path in sources]
    if any(row["member"] == "__archive_checksums__.json" for row in rows):
        raise ValueError("Reserved archive metadata name")
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_name("." + archive.name + "." + uuid.uuid4().hex + ".writing")
    if temporary.exists():
        raise FileExistsError(temporary)
    try:
        with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED) as target:
            for row in rows:
                target.write(row["source"], row["member"])
            target.writestr("__archive_checksums__.json", json.dumps(rows, indent=2))
        with zipfile.ZipFile(temporary) as target:
            for row in rows:
                digest = hashlib.sha256()
                with target.open(row["member"]) as member:
                    for chunk in iter(lambda: member.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != row["sha256"]:
                    raise IOError("Support archive verification failed: " + row["source"])
        if any(file_sha256(row["source"]) != row["sha256"] for row in rows):
            raise RuntimeError("Support files changed during archiving")
        retry_io(lambda: os.replace(temporary, archive))
        for path in sources:
            path.unlink()
        parents = {parent for path in sources for parent in path.parents if parent != root and parent.is_relative_to(root)}
        for parent in sorted(parents, key=lambda path: len(path.parts), reverse=True):
            try:
                parent.rmdir()
            except OSError:
                pass  # Retain directories that still contain data.
    finally:
        if temporary.exists():
            temporary.unlink()
    return rows


def relocated_cep_metadata(value: dict, *, wait_s: float = 600., reverse: bool = False) -> dict:
    """Read an audited storage relocation without rewriting a staged input family.

    A running maintenance job has already pinned its preparation manifest. Keep
    those bytes intact: only its reader view changes after the CEP folders move.
    The root-level ledger records original/new paths and hashes; ordinary source
    hash checks still run afterwards. No ledger means the original behavior.
    During the short folder switch, a finishing maintenance audit waits for the
    complete mapping instead of observing a mixture of old and new locations.
    ``reverse`` canonicalizes diagnostic paths for an existing model fingerprint;
    numerical inputs and immutable checkpoint generations are never rewritten.
    """
    source = value.get("config_path")
    if not source:
        return value
    root = next((p for p in Path(source).parents if p.name.casefold() == "planning_cep"), None)
    if root is None or not (root / "layout.json").is_file():
        return value
    ledger_path = root / "layout.json"
    end = time.monotonic() + wait_s
    while True:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        if ledger.get("version") not in (1, 2):
            raise ValueError("Unknown CEP storage relocation version")
        if ledger.get("status") != "moving":
            break
        if time.monotonic() >= end:
            raise RuntimeError("CEP folder relocation has not completed; retry the audit later")
        time.sleep(min(.5, max(0., end - time.monotonic())))
    if ledger.get("status") != "ready" or not (ledger.get("data_bytes_unchanged") is True
                                               or ledger.get("data_values_unchanged") is True):
        raise ValueError("CEP storage relocation is not verified")

    steps = ledger.get("steps", [ledger])
    relocated = value
    for step in reversed(steps) if reverse else steps:
        relocated = _relocated_cep_step(relocated, step, root, reverse=reverse)
    return relocated


def _relocated_cep_step(value: dict, ledger: dict, root: Path, *, reverse: bool) -> dict:
    """Apply one verified move/compaction; bind changed data hashes to their path.

    Several old partitions can become one Parquet file. Their old hashes must
    only be replaced together with their matching source path, never globally
    or backwards as part of a model fingerprint. A stale original pin therefore
    still fails the ordinary source check instead of being silently blessed.
    """

    normalized = lambda s: str(s).replace("\\", "/").rstrip("/").casefold()
    allowed_roots = [root]
    if ledger.get("scope") == "study_layout":
        # The shared study layout may also relocate prepared maintenance inputs
        # and raw networks. Keep the boundary explicit; a ledger cannot nominate
        # arbitrary external directories or relax pinned source hash checks.
        if root.name != "planning_cep" or root.parent.name != "opf":
            raise ValueError("Study relocation requires an opf/planning_cep root")
        allowed_roots.extend((root.parent / "grid", root.parent.parent / "maintenance_optimisation"))
    def inside(path):
        return any(_inside_relocation_root(str(path), str(allowed)) for allowed in allowed_roots)
    mappings = []
    for item in ledger["mappings"]:
        old, new = item["from"], item["to"]
        if not all(inside(p) for p in (old, new)):
            raise ValueError("CEP storage relocation escapes planning_cep")
        if reverse and item.get("forward_only", False):
            # Flattening merges a domain wrapper and its year/case directory.
            # Only the canonical leaf/file mapping is invertible. Root aliases
            # are still useful forwards for legacy reader configuration fields.
            continue
        if reverse:
            old, new = new, old
        mappings.append((normalized(old), str(new).rstrip("\\/")))
    mappings.sort(key=lambda item: len(item[0]), reverse=True)
    path_heads = {old[:3] for old, _ in mappings}
    export_roots = {}
    for item in ledger.get("export_root_changes", []):
        old, new = (item["to"], item["from"]) if reverse else (item["from"], item["to"])
        if not all(inside(p) for p in (old, new)):
            raise ValueError("CEP storage relocation escapes planning_cep")
        export_roots[normalized(old)] = new
    hash_candidates = {}
    path_changes = {}
    for item in [*ledger.get("metadata_changes", []), *ledger.get("content_changes", [])]:
        if item.get("from") and not all(inside(item[key]) for key in ("from", "to")):
            raise ValueError("CEP storage relocation escapes planning_cep")
    for item in ledger.get("metadata_changes", []):
        old, new = item["old_sha256"], item["new_sha256"]
        if reverse:
            old, new = new, old
        hash_candidates.setdefault(old, set()).add(new)
        if item.get("from"):
            source, target = (item["to"], item["from"]) if reverse else (item["from"], item["to"])
            path_changes[normalized(source)] = (str(target), old, new)
    if not reverse:
        for item in ledger.get("content_changes", []):
            path_changes[normalized(item["from"])] = (item["to"], item["old_sha256"], item["new_sha256"])
    changed_hashes = {old: next(iter(new)) for old, new in hash_candidates.items() if len(new) == 1}

    def visit(item):
        if isinstance(item, dict):
            local = {}
            pinned_source = path_changes.get(normalized(item.get("path", "")))
            # Equal bytes can occur in an unrelated copied manifest. A path/hash
            # assertion may change only through its own exact relocation record,
            # including when this source path is absent from the current step.
            stale_source_hash = (item.get("sha256") if "path" in item and
                                 (pinned_source is None or item.get("sha256") != pinned_source[1]) else None)
            for v in item.values():
                if isinstance(v, str) and normalized(v) in path_changes:
                    _, old, new = path_changes[normalized(v)]
                    local.setdefault(old, set()).add(new)
            result = {}
            for k, v in item.items():
                if k in ("source_export_root", "export_root") and isinstance(v, str) and normalized(v) in export_roots:
                    result[k] = export_roots[normalized(v)]
                    continue
                record = path_changes.get(normalized(k))
                if record and isinstance(v, str):
                    result[record[0] if v == record[1] else visit(k)] = record[2] if v == record[1] else v
                elif k == "sha256" and stale_source_hash is not None:
                    result[k] = stale_source_hash
                else:
                    result[visit(k)] = (next(iter(local[v])) if isinstance(v, str) and v in local and len(local[v]) == 1
                                       else visit(v))
            # The source path and its hash form a single assertion.
            for k, v in item.items():
                record = path_changes.get(normalized(v)) if isinstance(v, str) else None
                if record and record[1] in item.values():
                    result[k] = record[0]
            return result
        if isinstance(item, list):
            values = [visit(v) for v in item]
            if values and all(isinstance(v, dict) and set(v) == {"path", "sha256"} for v in values):
                # Thirty-five logical weather partitions now share one physical
                # file. Hash it once; the separately pinned manifest binds all
                # selectors. Never deduplicate numerical model arrays.
                return list({(v["path"], v["sha256"]): v for v in values}.values())
            return values
        if isinstance(item, str):
            if item in changed_hashes:
                return changed_hashes[item]
            path = item.replace("\\", "/")
            key = normalized(path)
            if key[:3] not in path_heads:
                return item
            for old, new in mappings:
                if key == old or key.startswith(old + "/"):
                    return str(Path(new) / path[len(old):].lstrip("/"))
        return item

    result = visit(value)
    if isinstance(value, dict) and "checkpoint_sources" in value:
        # Source changes normally invalidate checkpoint fingerprints. Only an
        # explicitly reviewed non-numerical change may retain the former pin.
        pins = dict(value["checkpoint_sources"])
        for record in ledger.get("metadata_changes", []):
            if not record.get("checkpoint_compatible"):
                continue
            name = str(record.get("source", "")).replace("\\", "/")
            if not name.startswith("planning/"):
                continue
            name = name.removeprefix("planning/")
            old, new = record["old_sha256"], record["new_sha256"]
            if reverse:
                old, new = new, old
            if pins.get(name) == old:
                pins[name] = new
        result["checkpoint_sources"] = pins
    if not reverse and isinstance(value, dict) and value.get("source_variant") == "cep":
        # A frozen maintenance family can still pin an optional diagnostic ZIP
        # removed from the CEP export. Retire only that explicitly reviewed
        # path/hash pair in the source view; never relax scientific inputs or
        # change the separately pinned, already staged maintenance copies.
        retired = set()
        for record in ledger.get("removed_nonoperational_pins", []):
            path, checksum = str(record.get("path", "")), record.get("sha256")
            if (normalized(path).endswith("/model/grid/diagnostics.zip")
                    and _inside_relocation_root(path, str(root))
                    and isinstance(checksum, str) and len(checksum) == 64
                    and all(char in "0123456789abcdef" for char in checksum)):
                retired.add((normalized(path), checksum))
        if retired and isinstance(result.get("source_files"), list):
            result["source_files"] = [record for record in result["source_files"]
                                      if (normalized(record.get("path", "")), record.get("sha256")) not in retired]
    if isinstance(value, dict) and value.get("source_variant") == "cep" and "files" in value:
        # A staged copy can share a hash with source metadata without having
        # been rewritten. Only the exact staged path authorizes a pin update.
        result["files"] = []
        for record in value["files"]:
            updated = dict(record)
            if ledger.get("scope") == "study_layout" and value.get("destination_root"):
                path = Path(value["destination_root"]) / record["relative_path"]
                change = path_changes.get(normalized(path))
                if change and record.get("sha256") == change[1]:
                    updated["sha256"] = change[2]
            result["files"].append(updated)
    return result


def _replace_existing_windows(source: Path, target: Path) -> None:
    """Replace an existing UNC file when MoveFileEx denies the rename.

    ReplaceFileW preserves the destination ACL and creates a rollback copy.
    Its documented partial-failure cases can move the old file to that copy;
    restore it before propagating the error. Never fall back to truncation.
    """
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    replace = kernel.ReplaceFileW
    replace.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
                       wintypes.DWORD, wintypes.LPVOID, wintypes.LPVOID]
    replace.restype = wintypes.BOOL
    backup = target.with_name(f".{target.name}-{uuid.uuid4().hex}.bak")
    if not replace(str(target), str(source), str(backup), 0, None, None):
        error = ctypes.get_last_error()
        if backup.exists() and not target.exists():
            try:
                os.replace(backup, target)
            except OSError as restore_error:
                raise RuntimeError(f"Cannot restore previous status file; retained at {backup}") from restore_error
        raise ctypes.WinError(error)
    try:
        backup.unlink(missing_ok=True)
    except OSError:
        LOG.warning("Replaced status; previous copy remains at %s", backup)


def atomic_write_json(path: str | Path, data: Any) -> None:
    """Replace a status/manifest file without exposing a partial JSON document.

    The caller creates the parent directory. Serialization deliberately uses
    the original production JSON format (indentation and final newline), so
    existing file hashes and recovery tools keep their meaning. Unlike
    ``common.write_json``, this accepts only JSON-serializable objects.

    Each retry gets a new sibling temporary file: Windows readers or network
    scanners can briefly hold a handle to an earlier name. A failed attempt
    leaves the previous destination intact. This is an atomic replacement,
    not an fsync-backed guarantee against loss of power.
    """
    path = windows_io_path(path)
    payload = json.dumps(data, indent=2) + "\n"

    def replace():
        temporary = path.with_name(f".{path.name}-{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(payload, encoding="utf-8")
            try:
                temporary.replace(path)
            except PermissionError:
                if os.name != "nt" or not path.is_file():
                    raise
                _replace_existing_windows(temporary, path)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                # A scanner may still hold the failed temporary file open.
                # Never hide the original write error with a cleanup error.
                pass
    retry_io(replace)
