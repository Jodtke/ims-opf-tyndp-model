"""Status replacement survives temporary Windows sharing errors atomically."""
import json
import hashlib
from pathlib import Path

import pytest

from planning.production import write_json
from planning.artifacts import file_sha256


def deny_native_replace(*args):
    raise PermissionError("simulated persistent sharing failure")


@pytest.mark.parametrize("size", [0, 3, 2 * 1024 * 1024 + 3])
def test_artifact_hash_matches_exact_bytes_without_whole_file_reads(tmp_path, monkeypatch, size):
    path = tmp_path / "export.bin"
    payload = (b"\x00\xff\r\nCEP" * (size // 7 + 1))[:size]
    path.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(Path, "read_bytes", lambda *_: pytest.fail("Hash must stream large exports"))
    assert file_sha256(path) == expected


def test_locked_replace_retries_with_fresh_temp_and_preserves_previous_state(tmp_path, monkeypatch):
    monkeypatch.setattr("planning.artifacts._replace_existing_windows", deny_native_replace)
    path = tmp_path / "state.json"
    path.write_text('{"old":true}')
    original, attempted = Path.replace, []
    def locked_once(source, target):
        attempted.append(source)
        if len(attempted) == 1:
            assert json.loads(path.read_text()) == {"old": True}
            raise PermissionError(32, "temporary Windows sharing violation")
        return original(source, target)
    monkeypatch.setattr(Path, "replace", locked_once)
    write_json(path, {"new": True})
    assert len(attempted) == 2 and attempted[0] != attempted[1]
    assert json.loads(path.read_text()) == {"new": True}
    assert not list(tmp_path.glob("*.tmp"))


def test_open_error_does_not_reuse_a_stale_temporary_name(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    original, attempted = Path.write_text, []
    def failed_once(source, *args, **kwargs):
        attempted.append(source)
        if len(attempted) == 1:
            raise OSError(22, "transient filesystem write error")
        return original(source, *args, **kwargs)
    monkeypatch.setattr(Path, "write_text", failed_once)
    write_json(path, {"running": True})
    assert len(attempted) == 2 and attempted[0] != attempted[1]
    assert json.loads(path.read_text())["running"]


def test_persistent_write_failure_leaves_old_state_intact(tmp_path, monkeypatch):
    import planning.artifacts as artifacts
    monkeypatch.setattr(artifacts, "_replace_existing_windows", deny_native_replace)
    clock = [0.]
    monkeypatch.setattr(artifacts.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(artifacts.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    path = tmp_path / "state.json"
    path.write_text('{"old":true}')
    monkeypatch.setattr(Path, "replace", lambda *args: (_ for _ in ()).throw(PermissionError(32, "locked")))
    with pytest.raises(PermissionError):
        write_json(path, {"new": True})
    assert json.loads(path.read_text()) == {"old": True}
    assert clock[0] == pytest.approx(30.)


def test_status_recovers_after_more_than_four_sharing_failures(tmp_path, monkeypatch):
    import planning.artifacts as artifacts
    monkeypatch.setattr(artifacts, "_replace_existing_windows", deny_native_replace)
    clock, calls = [0.], []
    monkeypatch.setattr(artifacts.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(artifacts.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    path = tmp_path / "state.json"
    path.write_text('{"old":true}')
    original = Path.replace
    def briefly_unavailable(source, target):
        calls.append(source)
        if len(calls) <= 8:
            assert json.loads(path.read_text()) == {"old": True}
            raise PermissionError(5, "share temporarily unavailable")
        return original(source, target)
    monkeypatch.setattr(Path, "replace", briefly_unavailable)
    write_json(path, {"recovered": True})
    assert json.loads(path.read_text()) == {"recovered": True}
    assert 1. < clock[0] < 30. and len(set(calls)) == 9


@pytest.mark.skipif(__import__("os").name != "nt", reason="native Windows replacement")
def test_native_replacement_recovers_denied_rename_without_truncation(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    path.write_text('{"old":true}')
    def denied(source, target):
        assert json.loads(path.read_text()) == {"old": True}
        raise PermissionError(5, "UNC rename denied")
    monkeypatch.setattr(Path, "replace", denied)
    write_json(path, {"recovered": True})
    assert json.loads(path.read_text()) == {"recovered": True}
    assert not list(tmp_path.glob("*.tmp")) and not list(tmp_path.glob("*.bak"))


@pytest.mark.skipif(__import__("os").name != "nt", reason="native Windows replacement")
def test_native_partial_failure_restores_previous_file(tmp_path, monkeypatch):
    import ctypes
    import os
    from types import SimpleNamespace
    from planning.artifacts import _replace_existing_windows
    target, source = tmp_path / "state.json", tmp_path / "new.tmp"
    target.write_text('{"old":true}')
    source.write_text('{"new":true}')
    def partially_moved(old, new, backup, *args):
        os.replace(old, backup)
        ctypes.set_last_error(1177)
        return False
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **k: SimpleNamespace(ReplaceFileW=partially_moved))
    with pytest.raises(OSError): _replace_existing_windows(source, target)
    assert json.loads(target.read_text()) == {"old": True}
    assert json.loads(source.read_text()) == {"new": True}
