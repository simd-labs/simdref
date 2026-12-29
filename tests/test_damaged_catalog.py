"""A damaged catalog or an unwritable output gives one message, not a traceback."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from conftest import build_fixture_catalog
from simdref.storage import build_sqlite


def _isa(data_dir, *args, stdout=subprocess.PIPE):
    env = {**os.environ, "SIMDREF_DATA_DIR": str(data_dir), "SIMDREF_SKIP_AUTOUPDATE": "1"}
    return subprocess.run(
        [sys.executable, "-m", "simdref", *args],
        stdout=stdout,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        check=False,
    )


@pytest.mark.parametrize(
    "args", [["vaddps"], ["llm", "query", "vaddps"], ["man", "vaddps"], ["install-manpages"]]
)
@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("catalog.db", b""),
        ("catalog.db", b"not a database " * 100),
        ("catalog.msgpack", b"\xff\xfe\xfd"),
    ],
)
def test_unreadable_catalog(tmp_path, name, content, args):
    (tmp_path / name).write_bytes(content)
    result = _isa(tmp_path, *args)
    message = " ".join(result.stderr.split())
    assert result.returncode == 1
    assert "Traceback" not in message
    assert "cannot read the catalog" in message and "isa update" in message


def test_damaged_snapshot_falls_back_to_the_database(tmp_path):
    build_sqlite(build_fixture_catalog(), tmp_path / "catalog.db")
    (tmp_path / "catalog.msgpack").write_bytes(b"\xff\xfe\xfd")
    result = _isa(tmp_path, "export", "--out-dir", str(tmp_path / "site"))
    assert result.returncode == 0, result.stderr
    assert any((tmp_path / "site").iterdir())


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_full_disk(tmp_path):
    build_sqlite(build_fixture_catalog(), tmp_path / "catalog.db")
    with open("/dev/full", "w") as full:
        result = _isa(tmp_path, "llm", "list", stdout=full)
    assert result.returncode == 1
    assert "Traceback" not in result.stderr and "No space left" in result.stderr
