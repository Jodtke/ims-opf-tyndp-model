import errno
from pathlib import Path

import pandas as pd
import pytest

from planning import common


@pytest.mark.parametrize("phase", ["header", "data"])
def test_network_read_reopens_after_transient_failure_and_preserves_csv_options(tmp_path, monkeypatch, phase):
    path = tmp_path / "weather.csv"
    path.write_text("zone;value\n001;3.5\n", encoding="utf-8")
    original_open, original_read = Path.open, pd.read_csv
    calls, delays = [], []
    monkeypatch.setattr(common, "_network_path", lambda value: value == path)
    monkeypatch.setattr(common.time, "sleep", delays.append)

    def opening(self, *args, **kwargs):
        if self == path:
            calls.append("header")
            if len(calls) <= 2:
                raise OSError(errno.EINVAL, "transient network open failure")
        return original_open(self, *args, **kwargs)

    def reading(*args, **kwargs):
        calls.append("data")
        if len(calls) <= 2:
            raise OSError(errno.EIO, "network read interrupted")
        return original_read(*args, **kwargs)

    if phase == "header":
        monkeypatch.setattr(Path, "open", opening)
    else:
        monkeypatch.setattr(common.pd, "read_csv", reading)
    frame = common.read_table(path, dtype={"zone": str})
    assert frame.to_dict(orient="records") == [{"zone": "001", "value": 3.5}]
    assert len(calls) == 3 and delays == [1, 2]


def test_network_read_gives_up_after_five_attempts(tmp_path, monkeypatch):
    attempts, delays = [], []
    error = OSError(errno.EINVAL, "persistent network error")

    def opening(*args, **kwargs):
        attempts.append(1)
        raise error

    monkeypatch.setattr(Path, "open", opening)
    monkeypatch.setattr(common, "_network_path", lambda path: True)
    monkeypatch.setattr(common.time, "sleep", delays.append)
    with pytest.raises(OSError) as raised:
        common.read_table(tmp_path / "weather.csv")
    assert raised.value is error and len(attempts) == 5
    assert delays == [1, 2, 4, 8]


@pytest.mark.parametrize("error,network", [(FileNotFoundError(errno.ENOENT, "missing"), True),
                                          (PermissionError(errno.EACCES, "denied"), True),
                                          (OSError(errno.EINVAL, "invalid local path"), False)])
def test_nontransient_and_local_errors_are_not_retried(tmp_path, monkeypatch, error, network):
    def opening(*args, **kwargs):
        raise error

    monkeypatch.setattr(Path, "open", opening)
    monkeypatch.setattr(common, "_network_path", lambda path: network)
    monkeypatch.setattr(common.time, "sleep", lambda *a: pytest.fail("Nontransient error retried"))
    with pytest.raises(type(error)) as raised:
        common.read_table(tmp_path / "weather.csv")
    assert raised.value is error


def test_csv_parse_errors_are_not_retried(tmp_path, monkeypatch):
    path = tmp_path / "weather.csv"
    path.write_text("a;b\n", encoding="utf-8")
    def reading(*args, **kwargs):
        raise pd.errors.ParserError("malformed CSV")
    monkeypatch.setattr(common.pd, "read_csv", reading)
    monkeypatch.setattr(common, "_network_path", lambda path: True)
    monkeypatch.setattr(common.time, "sleep", lambda *a: pytest.fail("Parse error retried"))
    with pytest.raises(pd.errors.ParserError, match="malformed"):
        common.read_table(path)


def test_unc_is_network_and_local_temporary_directory_is_not(tmp_path):
    if common.sys.platform != "win32":
        pytest.skip("Windows drive classification")
    assert common._network_path(Path(r"\\server\share\weather.csv"))
    assert not common._network_path(tmp_path / "weather.csv")
