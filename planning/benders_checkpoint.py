"""Atomic, content-bound restart state for weather-year Benders.

Checkpoints contain small result tables, capacities and cuts, never a native
solver or full operating/warm-start vectors. JSON, non-pickled NumPy archives
and Parquet are the only payload formats. A new generation becomes visible
only after all its files and checksums have been written.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from datetime import date, datetime
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import time
import tempfile
import uuid
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse

from planning.artifacts import file_sha256 as _file_hash
from tyndp_common.fileio import windows_io_path

LOG = logging.getLogger(__name__)
FORMAT_VERSION = 1
_CHUNK_BYTES = 8 * 1024 * 1024
_GENERATION = re.compile(r"[0-9]{20}-[0-9a-f]{32}")
_ASSET = re.compile(r"(?:arrays\.npz|table-[0-9]{6}\.parquet)")
_ARRAY_MEMBER = re.compile(r"array-[0-9]{6}")
_RUNTIME_KEYS = {
    "config_path", "log_dir", "output_root", "export_root", "deadline_epoch",
    "global_deadline_epoch", "horizon_solve_deadline_epoch", "resume",
    "resume_from", "_remaining_weather", "_weather_count", "_global_deadline_epoch",
}
_FORBIDDEN_STATE_KEYS = {"model", "native_model", "template", "templates", "primal", "dual",
                         "full_dispatch", "warm_start", "warm_starts", "warm_start_vectors"}


class CheckpointError(RuntimeError):
    """A checkpoint is incomplete, incompatible, or fails integrity checks."""


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _write_bytes(path, contents):
    """Durably create a new generation asset; never truncate an existing one.

    This is intentionally stricter than replacing a diagnostic JSON file:
    generation assets are immutable once their CURRENT pointer is published.
    """
    with Path(path).open("xb") as stream:
        stream.write(contents)
        stream.flush()
        os.fsync(stream.fileno())


def _hash_array(digest, value):
    """Stream dtype, shape and ordered values into the model fingerprint."""
    array = np.asarray(value)
    digest.update(_json_bytes(["ndarray", array.dtype.str, list(array.shape)]))
    if array.dtype.hasobject:
        for item in array.flat:
            _hash_value(digest, item)
    elif array.flags.c_contiguous:
        raw = memoryview(array).cast("B") if array.size else memoryview(b"")
        for start in range(0, len(raw), _CHUNK_BYTES):
            digest.update(raw[start:start + _CHUNK_BYTES])
    else:
        # Buffered iteration bounds temporary memory for sliced annual inputs.
        iterator = np.nditer(array, flags=["external_loop", "buffered", "zerosize_ok"],
                             op_flags=["readonly"], order="C", buffersize=1 << 18)
        for chunk in iterator:
            digest.update(np.asarray(chunk).tobytes(order="C"))


def _hash_value(digest, value):
    """Hash supported scientific values with explicit type and ordering tags.

    This version-1 byte representation is a compatibility contract. Even a
    seemingly equivalent serialization change would invalidate archived cuts.
    """
    if isinstance(value, np.ndarray):
        _hash_array(digest, value)
    elif sparse.issparse(value):
        matrix = value.tocsr(copy=False)
        digest.update(_json_bytes(["csr", list(matrix.shape)]))
        for array in (matrix.data, matrix.indices, matrix.indptr):
            _hash_array(digest, array)
    elif isinstance(value, (pd.DataFrame, pd.Series)):
        digest.update(type(value).__name__.encode())
        if isinstance(value, pd.DataFrame):
            _hash_value(digest, list(value.columns))
            _hash_value(digest, [str(dtype) for dtype in value.dtypes])
            for position in range(len(value.columns)):
                column = value.iloc[:, position]
                _hash_array(digest, column.to_numpy(copy=False))
                if isinstance(column.dtype, pd.CategoricalDtype):
                    _hash_value(digest, (list(column.cat.categories), column.cat.ordered))
        else:
            _hash_value(digest, value.name)
            _hash_value(digest, str(value.dtype))
            _hash_array(digest, value.to_numpy(copy=False))
        _hash_value(digest, list(value.index.names))
        _hash_array(digest, value.index.to_numpy(copy=False))
    elif isinstance(value, dict):
        digest.update(b"dict[")
        for key in sorted(value, key=lambda item: (type(item).__name__, repr(item))):
            _hash_value(digest, key)
            _hash_value(digest, value[key])
        digest.update(b"]")
    elif isinstance(value, (list, tuple)):
        digest.update(type(value).__name__.encode() + b"[")
        for item in value:
            _hash_value(digest, item)
        digest.update(b"]")
    elif isinstance(value, slice):
        _hash_value(digest, ("slice", value.start, value.stop, value.step))
    elif isinstance(value, np.generic):
        _hash_value(digest, value.item())
    elif is_dataclass(value) and not isinstance(value, type):
        _hash_value(digest, {field.name: getattr(value, field.name) for field in fields(value)})
    elif isinstance(value, (date, datetime, pd.Timestamp)):
        _hash_value(digest, (type(value).__name__, value.isoformat()))
    elif isinstance(value, Path):
        _hash_value(digest, str(value))
    elif value is pd.NA:
        digest.update(b"pandas.NA")
    elif isinstance(value, float):
        digest.update(_json_bytes(["float", value.hex()]))
    elif value is None or isinstance(value, (str, int, bool)):
        digest.update(_json_bytes([type(value).__name__, value]))
    else:
        raise CheckpointError(f"Cannot fingerprint unsupported value {type(value).__name__}")


def _semantic_settings(value):
    """Drop run locations/control fields, retaining model and accuracy policy."""
    if isinstance(value, dict):
        return {key: _semantic_settings(item) for key, item in value.items()
                if str(key) not in _RUNTIME_KEYS and not str(key).startswith("checkpoint")}
    if isinstance(value, (list, tuple)):
        return [_semantic_settings(item) for item in value]
    return value


def fingerprint_templates(templates, settings):
    """Bind state to numerical models, input tables, chronology and settings.

    Matrices and potentially strided annual arrays are streamed, not assembled
    into another large byte buffer. Changing impedances, weather, scaling,
    feasibility/gap settings or any input data invalidates old cuts/results.
    Only run locations, resume controls and absolute runtime deadlines are
    omitted; the caller still restores and enforces consumed wall time.
    """
    digest = hashlib.sha256()
    _hash_value(digest, ("cep-benders-checkpoint", FORMAT_VERSION, np.__version__, pd.__version__))
    _hash_value(digest, _semantic_settings(settings))
    templates = list(templates)
    if not templates:
        raise CheckpointError("Cannot fingerprint an empty annual template set")
    for template in templates:
        for name in ("matrix", "rhs", "senses", "lower", "upper", "costs", "capacities",
                     "box_lower", "box_upper", "slices", "row_slices", "column_scales", "row_scales"):
            _hash_value(digest, (name, getattr(template, name)))
        _hash_value(digest, ("scaling", template.scaling.name, template.scaling.objective_scale))
        _hash_value(digest, ("res_dispatch", template.res_dispatch_mode,
                             getattr(template, "res_dispatch_groups", None)))
        _hash_value(digest, template.x)
    return digest.hexdigest()


def peek_checkpoint(path):
    """Read integrity-checked state ONLY to schedule compilation and deadlines.

    The current model/data/config compatibility is deliberately UNVERIFIED:
    its templates may not exist yet. The caller must subsequently compute
    ``fingerprint_templates`` and load through that fingerprint's store before
    using any saved cuts, annual dispatch, incumbent or final result. A saved
    complete flag here must never by itself authorize a result/export.
    """
    path = windows_io_path(path)
    pointer_path = path / "CURRENT.json"
    if not pointer_path.exists():
        return _read_archive(path.with_suffix(".zip")) if path.with_suffix(".zip").is_file() else None
    try:
        if pointer_path.is_symlink():
            raise CheckpointError("Checkpoint pointer must not be a symlink")
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        generation = pointer["generation"]
        if (pointer.get("format_version") != FORMAT_VERSION or not isinstance(generation, str)
                or not _GENERATION.fullmatch(generation)):
            raise CheckpointError("Unknown or malformed checkpoint pointer")
        directory = path / "generations" / generation
        manifest = directory / "manifest.json"
        if (directory.is_symlink() or manifest.is_symlink()
                or directory.resolve().parent != (path / "generations").resolve()):
            raise CheckpointError("Checkpoint generation escapes its store")
        fingerprint = json.loads(manifest.read_text(encoding="utf-8"))["fingerprint"]
        # load rechecks the pointer/manifest relationship, all checksums and
        # payload paths. This preliminary lookup never relaxes those checks.
        return CheckpointStore(path, fingerprint).load()
    except CheckpointError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise CheckpointError("Incomplete or corrupt checkpoint header: " + str(error)) from error


def prune_finalized_network(path):
    """Drop superseded final-LP backups after independent production admission.

    The caller must own the run lock and have validated the completed horizon.
    The live CURRENT pointer and generation are never rewritten. Normal save
    retention remains two generations throughout active or interrupted work.
    This only removes verified older ``final_pending`` snapshots from the same
    model, leaving unknown, unfinished and corrupt directories for inspection.
    """
    root = windows_io_path(path)
    pointer_path = root / "CURRENT.json"
    if not pointer_path.exists():
        return []
    pointer_bytes = pointer_path.read_bytes()
    state = peek_checkpoint(root)
    if not state or state.get("kind") != "network_iterations" or state.get("phase") != "complete":
        return []
    if pointer_path.read_bytes() != pointer_bytes:
        raise CheckpointError("CURRENT changed during completed-network cleanup")
    pointer = json.loads(pointer_bytes)
    generations = root / "generations"
    current = generations / pointer["generation"]
    fingerprint = json.loads((current / "manifest.json").read_text(encoding="utf-8"))["fingerprint"]
    removed = []
    for prior in sorted(generations.iterdir()):
        if (not _GENERATION.fullmatch(prior.name) or prior.name >= current.name
                or prior.is_symlink() or not prior.is_dir()
                or prior.resolve().parent != generations.resolve()):
            continue
        try:
            manifest_path = prior / "manifest.json"
            if manifest_path.is_symlink():
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (manifest.get("format_version") != FORMAT_VERSION or manifest.get("generation") != prior.name
                    or manifest.get("fingerprint") != fingerprint):
                continue
            expected = set(manifest["files"])
            if ("state.json" not in expected or any(name != "state.json" and not _ASSET.fullmatch(name) for name in expected)
                    or {file.name for file in prior.iterdir()} != expected | {"manifest.json"}):
                continue
            if any(file.is_symlink() or not file.is_file() or file.resolve().parent != prior.resolve()
                   or file.stat().st_size != record["bytes"] or _file_hash(file) != record["sha256"]
                   for name, record in manifest["files"].items() for file in [prior / name]):
                continue
            encoded = json.loads((prior / "state.json").read_text(encoding="utf-8"))
            # Kind/phase are scalar fields in the existing payload schema; no
            # numerical assets need decoding merely to identify this backup.
            fields = dict(encoded["items"]) if encoded.get("type") == "dict" else {}
            if fields.get("kind") != "network_iterations" or fields.get("phase") != "final_pending":
                continue
            if pointer_path.read_bytes() != pointer_bytes:
                raise CheckpointError("CURRENT changed during completed-network cleanup")
            # Every child was checked above as an ordinary file inside this
            # exact generation. Avoid recursive deletion or following links.
            for name in [*expected, "manifest.json"]:
                (prior / name).unlink()
            prior.rmdir()
            removed.append(prior.name)
        except (OSError, ValueError, KeyError, TypeError) as error:
            LOG.warning("Old final-pending checkpoint retained at %s: %s", prior, error)
    return removed


def _read_archive(path, fingerprint=None):
    """Read a final checkpoint through the same strict generation validator.

    The archive has short, flat member names. Extraction is limited to the
    checkpoint schema and a fresh local temporary directory, never user paths.
    Numerical payload and CURRENT bytes are unchanged by packaging.
    """
    path = Path(path)
    try:
        if path.is_symlink():
            raise CheckpointError("Checkpoint archive must not be a symlink")
        with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory(prefix="cep-checkpoint-") as temporary:
            names = archive.namelist()
            if (len(names) != len(set(names)) or not {"CURRENT.json", "manifest.json", "state.json"}.issubset(names)
                    or any(name not in {"CURRENT.json", "manifest.json", "state.json"} and not _ASSET.fullmatch(name)
                           for name in names) or sum(item.file_size for item in archive.infolist()) > 256 * 1024**2):
                raise CheckpointError("Invalid checkpoint archive members or size")
            pointer = json.loads(archive.read("CURRENT.json"))
            generation = pointer.get("generation")
            if not isinstance(generation, str) or not _GENERATION.fullmatch(generation):
                raise CheckpointError("Malformed checkpoint archive generation")
            manifest = json.loads(archive.read("manifest.json"))
            expected = fingerprint if fingerprint is not None else manifest["fingerprint"]
            root = Path(temporary)
            directory = root / "generations" / generation
            directory.mkdir(parents=True)
            for name in names:
                target = root / name if name == "CURRENT.json" else directory / name
                target.write_bytes(archive.read(name))
            state = CheckpointStore(root, expected).load()
            if state.get("kind") != "network_iterations" or state.get("phase") != "complete":
                raise CheckpointError("Only a complete network checkpoint may be archived")
            return state
    except CheckpointError:
        raise
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
        raise CheckpointError("Incomplete or corrupt checkpoint archive: " + str(error)) from error


def archive_finalized_network(path):
    """Package an admitted final snapshot; keep atomic generations while active.

    Caller owns the run lock and has checked the horizon and downstream export.
    Publish and read back the archive before removing any original bytes.
    Unknown files/generations are retained for inspection, never swept away.
    """
    root = windows_io_path(path)
    destination = root.with_suffix(".zip")
    pointer = root / "CURRENT.json"
    if not pointer.is_file():
        if destination.is_file():
            _read_archive(destination)
            return destination
        return None
    state = peek_checkpoint(root)
    if state.get("kind") != "network_iterations" or state.get("phase") != "complete":
        return None
    prune_finalized_network(root)
    pointer_bytes = pointer.read_bytes()
    header = json.loads(pointer_bytes)
    generation = root / "generations" / header["generation"]
    manifest = json.loads((generation / "manifest.json").read_text())
    files = {"CURRENT.json": pointer, "manifest.json": generation / "manifest.json",
             **{name: generation / name for name in manifest["files"]}}
    actual = set(root.rglob("*"))
    if actual != set(files.values()) | {root / "generations", generation}:
        raise CheckpointError("Unknown files or generations retained beside final checkpoint")
    root_resolved = root.resolve()
    if any(p.is_symlink() or not p.resolve().is_relative_to(root_resolved) for p in actual):
        raise CheckpointError("Final checkpoint contains redirected paths")
    temporary = destination.with_name("." + destination.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_STORED) as archive:
            for name, file in files.items():
                archive.write(file, name)
        _read_archive(temporary, manifest["fingerprint"])
        if pointer.read_bytes() != pointer_bytes or set(root.rglob("*")) != actual:
            raise CheckpointError("Final checkpoint changed during packaging")
        os.replace(temporary, destination)
        # New readers now use the archive. If cleanup is interrupted, the
        # committed archive remains readable even with leftover payload files.
        pointer.unlink()
        for file in files.values():
            if file != pointer:
                file.unlink()
        generation.rmdir()
        (root / "generations").rmdir()
        root.rmdir()
    finally:
        temporary.unlink(missing_ok=True)
    return destination


class _Payload:
    """Encode the explicit checkpoint schema without pickle or solver objects.

    Numerical arrays and tables are external assets referenced by small JSON
    records. Size limits prevent accidental persistence of full annual dispatch
    vectors; checkpoints retain capacities, cuts and extracted result tables.
    """

    def __init__(self, directory):
        self.directory = Path(directory)
        self.assets = []
        self.arrays = {}
        self.array_bytes = 0
        self.array_archive = None

    def _asset(self, kind, suffix):
        name = f"{kind}-{len(self.assets):06d}.{suffix}"
        self.assets.append(name)
        return name, self.directory / name

    def encode(self, value):
        """Write table assets and collect arrays, returning a JSON-safe record."""
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, np.generic):
            return self.encode(value.item())
        if isinstance(value, float):
            return value if math.isfinite(value) else {"type": "float", "value": value.hex()}
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise CheckpointError("Object arrays are forbidden in checkpoint payloads")
            if value.nbytes > 64 * 1024 * 1024:
                raise CheckpointError("Checkpoint array exceeds small-state limit; full operating vectors are forbidden")
            self.array_bytes += value.nbytes
            if self.array_bytes > 128 * 1024 * 1024:
                raise CheckpointError("Checkpoint numerical state exceeds 128 MiB; operating vectors are forbidden")
            name = f"array-{len(self.arrays):06d}"
            self.arrays[name] = value
            if "arrays.npz" not in self.assets:
                self.assets.append("arrays.npz")
            return {"type": "ndarray", "asset": "arrays.npz", "member": name,
                    "dtype": value.dtype.str, "shape": list(value.shape)}
        if isinstance(value, pd.DataFrame):
            name, path = self._asset("table", "parquet")
            value.to_parquet(path, engine="pyarrow", index=True)
            with path.open("r+b") as stream:
                os.fsync(stream.fileno())
            return {"type": "DataFrame", "asset": name}
        if isinstance(value, dict):
            forbidden = _FORBIDDEN_STATE_KEYS.intersection(value)
            # Result provenance uses model="fixed_native_tms" as a label, not a
            # native solver object. Keep that scalar metadata across restarts;
            # containers/objects under model and all operating/start keys stay forbidden.
            if isinstance(value.get("model"), str):
                forbidden.discard("model")
            if forbidden:
                raise CheckpointError("Native models, templates, operating vectors and warm starts are forbidden "
                                      f"in checkpoint state: {sorted(forbidden)}")
            return {"type": "dict", "items": [[self.encode(key), self.encode(item)] for key, item in value.items()]}
        if isinstance(value, (list, tuple)):
            return {"type": type(value).__name__, "items": [self.encode(item) for item in value]}
        from planning.benders import Cut
        from planning.solve import HorizonResult
        if isinstance(value, Cut):
            return {"type": "Cut", "intercept": self.encode(value.intercept),
                    "gradient": self.encode(value.gradient), "roundoff_allowance": self.encode(value.roundoff_allowance)}
        if isinstance(value, HorizonResult):
            return {"type": "HorizonResult", "fields": {
                field.name: self.encode(getattr(value, field.name)) for field in fields(HorizonResult)}}
        raise CheckpointError(f"Unsupported checkpoint value {type(value).__name__}; native models and starts are forbidden")

    def flush_arrays(self):
        """Finish and flush the shared array archive before publishing a pointer."""
        if self.arrays:
            with (self.directory / "arrays.npz").open("xb") as stream:
                np.savez(stream, **self.arrays)
                stream.flush()
                os.fsync(stream.fileno())

    def close(self):
        if self.array_archive is not None:
            self.array_archive.close()
            self.array_archive = None

    def _path(self, name):
        """Resolve only schema-approved assets inside this exact generation."""
        if not isinstance(name, str) or not _ASSET.fullmatch(name):
            raise CheckpointError("Invalid checkpoint asset path")
        path = self.directory / name
        if path.is_symlink() or path.resolve().parent != self.directory.resolve():
            raise CheckpointError("Checkpoint asset escapes its generation")
        return path

    def decode(self, value):
        """Restore approved value types after the store verifies every checksum."""
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        if not isinstance(value, dict):
            raise CheckpointError("Malformed checkpoint payload")
        kind = value.get("type")
        if kind == "float":
            return float.fromhex(value["value"])
        if kind == "ndarray":
            if value["asset"] != "arrays.npz" or not _ARRAY_MEMBER.fullmatch(value["member"]):
                raise CheckpointError("Unexpected NumPy checkpoint member")
            if self.array_archive is None:
                self.array_archive = np.load(self._path(value["asset"]), allow_pickle=False)
                names = self.array_archive.files
                if len(names) != len(set(names)) or any(not _ARRAY_MEMBER.fullmatch(name) for name in names):
                    raise CheckpointError("Unexpected NumPy checkpoint members")
            array = self.array_archive[value["member"]]
            if array.dtype.str != value["dtype"] or list(array.shape) != value["shape"]:
                raise CheckpointError("Checkpoint array shape or dtype changed")
            return array
        if kind == "DataFrame":
            return pd.read_parquet(self._path(value["asset"]), engine="pyarrow")
        if kind == "dict":
            result = {}
            for key, item in value["items"]:
                key = self.decode(key)
                if not isinstance(key, (str, bool, int, float)) or key in result:
                    raise CheckpointError("Invalid or duplicate checkpoint dictionary key")
                result[key] = self.decode(item)
            return result
        if kind in ("list", "tuple"):
            items = [self.decode(item) for item in value["items"]]
            return items if kind == "list" else tuple(items)
        if kind == "Cut":
            from planning.benders import Cut
            cut = Cut(self.decode(value["intercept"]), self.decode(value["gradient"]),
                      self.decode(value["roundoff_allowance"]))
            if (not math.isfinite(cut.intercept) or cut.gradient.ndim != 1
                    or not np.isfinite(cut.gradient).all() or not math.isfinite(cut.roundoff_allowance)):
                raise CheckpointError("Invalid checkpoint cut")
            return cut
        if kind == "HorizonResult":
            from planning.solve import HorizonResult
            current_fields = {field.name for field in fields(HorizonResult)}
            stored_fields = set(value["fields"])
            # The spatial report was added after production checkpoints existed.
            # Its empty default carries no model or certificate information.
            # Every other missing field and every unknown field remain errors.
            if (stored_fields - current_fields
                    or current_fields - stored_fields - {"spatial_stability"}):
                raise CheckpointError("Checkpoint result schema differs from current result schema")
            return HorizonResult(**{key: self.decode(item) for key, item in value["fields"].items()})
        raise CheckpointError(f"Unknown checkpoint payload type {kind!r}")


class CheckpointStore:
    """Two complete generations and an atomically replaced CURRENT pointer.

    ``save`` is called after each completed annual evaluation or full round.
    It stores the caller's elapsed time and deadlines verbatim; it never creates
    a new runtime allowance. A crash before pointer replacement leaves the
    previous completed generation usable. One writer per store is required;
    the production supervisor owns the output-root run lock.
    """
    def __init__(self, path, fingerprint, *, keep_generations=2):
        self.path = windows_io_path(path)
        if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            raise CheckpointError("A SHA-256 model fingerprint is required")
        if isinstance(keep_generations, bool) or int(keep_generations) != keep_generations or keep_generations < 2:
            raise CheckpointError("Keep at least two completed checkpoint generations")
        self.fingerprint = fingerprint
        self.keep_generations = int(keep_generations)

    def save(self, state):
        """Commit a complete new generation, then prune older completed ones."""
        if not isinstance(state, dict):
            raise CheckpointError("Checkpoint state must be a dictionary")
        self.path.mkdir(parents=True, exist_ok=True)
        # Do not overwrite a store belonging to changed model/data/config.
        if (self.path / "CURRENT.json").exists():
            self._manifest()
        elif self.path.with_suffix(".zip").is_file():
            _read_archive(self.path.with_suffix(".zip"), self.fingerprint)
        generations = self.path / "generations"
        generations.mkdir(exist_ok=True)
        name = f"{time.time_ns():020d}-{uuid.uuid4().hex}"
        writing = generations / (".writing-" + name)
        writing.mkdir()
        try:
            payload = _Payload(writing)
            encoded = payload.encode(state)
            payload.flush_arrays()
            _write_bytes(writing / "state.json", _json_bytes(encoded))
            filenames = ["state.json", *payload.assets]
            files = {filename: {"sha256": _file_hash(writing / filename),
                                "bytes": (writing / filename).stat().st_size} for filename in filenames}
            manifest = {"format_version": FORMAT_VERSION, "fingerprint": self.fingerprint,
                        "generation": name, "files": files}
            _write_bytes(writing / "manifest.json", _json_bytes(manifest))
            final = generations / name
            os.replace(writing, final)
            pointer = {"format_version": FORMAT_VERSION, "generation": name,
                       "manifest_sha256": _file_hash(final / "manifest.json")}
            temporary = self.path / (".CURRENT-" + uuid.uuid4().hex + ".tmp")
            _write_bytes(temporary, _json_bytes(pointer))
            os.replace(temporary, self.path / "CURRENT.json")
        except (OSError, TypeError, ValueError, CheckpointError) as error:
            raise CheckpointError("Checkpoint save failed before/at atomic commit: " + str(error)) from error
        self._prune(name)
        return name

    def _manifest(self):
        """Verify the pointer, generation path and expected model fingerprint."""
        try:
            pointer_path = self.path / "CURRENT.json"
            if pointer_path.is_symlink():
                raise CheckpointError("Checkpoint pointer must not be a symlink")
            pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
            name = pointer["generation"]
            if pointer.get("format_version") != FORMAT_VERSION or not isinstance(name, str) or not _GENERATION.fullmatch(name):
                raise CheckpointError("Unknown or malformed checkpoint pointer")
            directory = self.path / "generations" / name
            if directory.is_symlink() or directory.resolve().parent != (self.path / "generations").resolve():
                raise CheckpointError("Checkpoint generation escapes its store")
            manifest_path = directory / "manifest.json"
            if manifest_path.is_symlink() or _file_hash(manifest_path) != pointer["manifest_sha256"]:
                raise CheckpointError("Checkpoint manifest checksum mismatch")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("format_version") != FORMAT_VERSION or manifest.get("generation") != name:
                raise CheckpointError("Checkpoint manifest schema mismatch")
            if manifest.get("fingerprint") != self.fingerprint:
                raise CheckpointError("Checkpoint model/data/config fingerprint is incompatible")
            return directory, manifest
        except CheckpointError:
            raise
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise CheckpointError("Incomplete or corrupt checkpoint: " + str(error)) from error

    def load(self):
        """Return verified state, or None only when no committed pointer exists."""
        if not (self.path / "CURRENT.json").exists():
            return (_read_archive(self.path.with_suffix(".zip"), self.fingerprint)
                    if self.path.with_suffix(".zip").is_file() else None)
        directory, manifest = self._manifest()
        try:
            expected = set(manifest["files"])
            if "state.json" not in expected or any(name != "state.json" and not _ASSET.fullmatch(name) for name in expected):
                raise CheckpointError("Invalid checkpoint manifest payload paths")
            if {path.name for path in directory.iterdir()} != expected | {"manifest.json"}:
                raise CheckpointError("Checkpoint generation has missing or unexpected files")
            for name, record in manifest["files"].items():
                file = directory / name
                if file.is_symlink() or file.stat().st_size != record["bytes"] or _file_hash(file) != record["sha256"]:
                    raise CheckpointError(f"Checkpoint payload checksum mismatch: {name}")
            payload = _Payload(directory)
            try:
                state = payload.decode(json.loads((directory / "state.json").read_text(encoding="utf-8")))
            finally:
                payload.close()
            if not isinstance(state, dict):
                raise CheckpointError("Checkpoint state is not a dictionary")
            return state
        except CheckpointError:
            raise
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise CheckpointError("Incomplete or corrupt checkpoint payload: " + str(error)) from error

    def _prune(self, current):
        """Remove excess completed generations without risking the committed one."""
        generations = self.path / "generations"
        complete = sorted((path for path in generations.iterdir()
                           if _GENERATION.fullmatch(path.name) and path.is_dir() and not path.is_symlink()),
                          key=lambda path: path.name, reverse=True)
        retained = {path.name for path in complete[:self.keep_generations]} | {current}
        for path in complete:
            if path.name not in retained and path.resolve().parent == generations.resolve():
                try:
                    shutil.rmtree(path)
                except OSError:
                    # Cleanup must not invalidate an already committed state.
                    LOG.warning("Could not remove old checkpoint generation %s", path, exc_info=True)
