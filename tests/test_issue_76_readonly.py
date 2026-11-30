"""Issue #76: read-only queries must work when file locks do not work.

Three contracts: ``SIMDREF_DATA_DIR`` moves the data directory, read-only
opens use a read-only URI (``SIMDREF_DB_IMMUTABLE=1`` adds ``immutable=1``)
so a chmod read-only catalog still answers queries, and a lock/I/O error
surfaces as an error instead of a missing schema that starts a rebuild.
"""

from __future__ import annotations

import io
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest
import typer
from rich.console import Console

from conftest import build_fixture_catalog


def _build_db(tmp_path: Path) -> Path:
    from simdref.storage import build_sqlite

    db = tmp_path / "catalog.db"
    build_sqlite(build_fixture_catalog(), path=db)
    return db


def test_simdref_data_dir_env_overrides_data_dir(tmp_path):
    env = os.environ.copy()
    env["SIMDREF_DATA_DIR"] = str(tmp_path)
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import simdref.storage as s; print(s.DATA_DIR); print(s.SQLITE_PATH)",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    data_dir, sqlite_path = (Path(line) for line in out.stdout.splitlines())
    assert data_dir == tmp_path
    assert sqlite_path == tmp_path / "catalog.db"


def test_readonly_open_queries_readonly_catalog(tmp_path, monkeypatch):
    db = _build_db(tmp_path)
    monkeypatch.delenv("SIMDREF_DB_IMMUTABLE", raising=False)
    real_connect = sqlite3.connect
    opened = []

    def guarded_connect(database, *args, **kwargs):
        # A plain open takes file locks; those fail on NFS with local_lock=none.
        if not kwargs.get("uri"):
            raise sqlite3.OperationalError("disk I/O error")
        opened.append(str(database))
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", guarded_connect)
    os.chmod(db, 0o444)
    os.chmod(tmp_path, 0o555)
    try:
        from simdref.storage import open_db

        conn = open_db(db)
        try:
            assert conn.execute("SELECT COUNT(*) FROM intrinsics_data").fetchone()[0] > 0
        finally:
            conn.close()
        monkeypatch.setenv("SIMDREF_DB_IMMUTABLE", "1")
        conn = open_db(db)
        try:
            assert conn.execute("SELECT COUNT(*) FROM instructions_data").fetchone()[0] > 0
        finally:
            conn.close()
    finally:
        os.chmod(tmp_path, 0o755)
    assert opened and all("mode=ro" in uri for uri in opened)
    assert "immutable=1" not in opened[0]  # the default open must stay mutable-locked
    assert any("immutable=1" in uri for uri in opened)


def test_lock_error_is_not_a_missing_schema(tmp_path, monkeypatch):
    from simdref import cli, storage

    db = _build_db(tmp_path)

    def boom(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(sqlite3, "connect", boom)

    # The schema check must raise, not report "schema missing".
    with pytest.raises(sqlite3.OperationalError):
        storage.sqlite_schema_is_current(db)

    # The CLI path must print the error and must not start a rebuild.
    monkeypatch.setattr(storage, "SQLITE_PATH", db)
    monkeypatch.setattr(cli, "SQLITE_PATH", db)
    monkeypatch.setattr(cli, "CATALOG_PATH", tmp_path / "catalog.msgpack")
    rebuild = mock.Mock()
    monkeypatch.setattr(cli, "_refresh_runtime_from_existing_catalog", rebuild)
    buf = io.StringIO()
    with mock.patch.object(cli, "err_console", Console(file=buf, force_terminal=False, width=200)):
        with pytest.raises(typer.Exit):
            cli.ensure_runtime()
    rebuild.assert_not_called()
    output = buf.getvalue()
    assert "disk I/O error" in output
    assert "missing" not in output


def test_lock_error_at_query_time_is_not_a_missing_schema(tmp_path, monkeypatch):
    # A read-time failure after a successful open must also stop the rebuild.
    from simdref import cli, storage

    db = _build_db(tmp_path)
    real_connect = sqlite3.connect

    class _QueryFail:
        def __init__(self, real):
            self._real = real

        def execute(self, *args, **kwargs):
            raise sqlite3.OperationalError("disk I/O error")

        def close(self):
            self._real.close()

    def connect_then_fail(*args, **kwargs):
        return _QueryFail(real_connect(*args, **kwargs))

    monkeypatch.setattr(sqlite3, "connect", connect_then_fail)
    with pytest.raises(sqlite3.OperationalError):
        storage.sqlite_schema_is_current(db)

    monkeypatch.setattr(storage, "SQLITE_PATH", db)
    monkeypatch.setattr(cli, "SQLITE_PATH", db)
    monkeypatch.setattr(cli, "CATALOG_PATH", tmp_path / "catalog.msgpack")
    rebuild = mock.Mock()
    monkeypatch.setattr(cli, "_refresh_runtime_from_existing_catalog", rebuild)
    buf = io.StringIO()
    with mock.patch.object(cli, "err_console", Console(file=buf, force_terminal=False, width=200)):
        with pytest.raises(typer.Exit):
            cli.ensure_runtime()
    rebuild.assert_not_called()


def test_readonly_uri_escapes_special_path_chars(tmp_path):
    # A raw path in a URI turns '#' into a fragment and hides '?mode=ro'.
    from simdref.storage import open_db

    d = tmp_path / "c#at?100%"
    d.mkdir()
    db = d / "catalog.db"
    _build_db(d)
    conn = open_db(db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM intrinsics_data").fetchone()[0] > 0
    finally:
        conn.close()


def test_corrupt_db_recovers_via_local_catalog(tmp_path, monkeypatch):
    # Confirmed corruption is recoverable; a lock/I/O error is not.
    from simdref import cli, storage

    db = tmp_path / "catalog.db"
    db.write_bytes(b"not a database")
    assert storage.sqlite_schema_is_current(db) is False

    monkeypatch.setattr(storage, "SQLITE_PATH", db)
    monkeypatch.setattr(cli, "SQLITE_PATH", db)
    monkeypatch.setattr(cli, "CATALOG_PATH", tmp_path / "catalog.msgpack")
    rebuild = mock.Mock()
    monkeypatch.setattr(cli, "_refresh_runtime_from_existing_catalog", rebuild)
    cli.ensure_runtime()
    rebuild.assert_called_once()


def test_open_db_recovers_a_hot_journal(tmp_path):
    from simdref.storage import open_db

    src = tmp_path / "src"
    src.mkdir()
    p = src / "catalog.db"
    conn = sqlite3.connect(p)
    conn.execute("PRAGMA cache_size=1")
    conn.execute("CREATE TABLE t (k TEXT PRIMARY KEY, v BLOB)")
    conn.commit()
    conn.execute("BEGIN")
    conn.executemany("INSERT INTO t VALUES (?, ?)", [(str(i), b"x" * 400) for i in range(500)])
    # Copy while the write is open: the copy carries a hot rollback journal,
    # as if the writer died.
    dst = tmp_path / "dst"
    dst.mkdir()
    for f in src.iterdir():
        shutil.copy(f, dst / f.name)
    conn.close()
    assert (dst / "catalog.db-journal").exists()
    c = open_db(dst / "catalog.db")
    try:
        assert c.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 0
    finally:
        c.close()
    assert not (dst / "catalog.db-journal").exists()


def test_stat_error_is_not_a_missing_artifact(tmp_path, monkeypatch):
    import errno

    from simdref import cli

    monkeypatch.setattr(cli, "CATALOG_PATH", tmp_path / "catalog.msgpack")
    monkeypatch.setattr(cli, "SQLITE_PATH", tmp_path / "catalog.db")
    bootstrap = mock.Mock()
    rebuild = mock.Mock()
    monkeypatch.setattr(cli, "_bootstrap_interactive", bootstrap)
    monkeypatch.setattr(cli, "_refresh_runtime_from_existing_catalog", rebuild)

    def eio_stat(*args, **kwargs):
        raise OSError(errno.EIO, "Input/output error")

    buf = io.StringIO()
    with mock.patch("os.stat", eio_stat):
        with mock.patch.object(
            cli, "err_console", Console(file=buf, force_terminal=False, width=200)
        ):
            with pytest.raises(typer.Exit):
                cli.ensure_runtime()
    bootstrap.assert_not_called()
    rebuild.assert_not_called()
    assert "Input/output error" in buf.getvalue()


def test_man_dir_independent_of_data_dir(tmp_path):
    # The wheel-layout man dir must follow the platform data root, not the
    # catalog override.
    pkg = tmp_path / "pkg" / "simdref"
    shutil.copytree(Path(__file__).resolve().parents[1] / "src" / "simdref", pkg)
    env = os.environ.copy()
    env["SIMDREF_DATA_DIR"] = str(tmp_path / "catalog")
    env["XDG_DATA_HOME"] = str(tmp_path / "xdg")
    env["PYTHONPATH"] = str(tmp_path / "pkg")
    out = subprocess.run(
        [sys.executable, "-c", "import simdref.storage as s; print(s.DEFAULT_MAN_DIR)"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        cwd=str(tmp_path),
    )
    assert Path(out.stdout.strip()) == tmp_path / "xdg" / "man"


def test_no_module_level_catalog_error(tmp_path, monkeypatch):
    import simdref.lsp as lsp

    assert not hasattr(lsp, "_CATALOG_OPEN_ERROR")
    monkeypatch.setattr(lsp, "sqlite_schema_is_current", lambda path: True)

    def boom(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(lsp, "open_db", boom)
    with pytest.raises(sqlite3.OperationalError):
        lsp._open_catalog()
    assert not hasattr(lsp, "_CATALOG_OPEN_ERROR")


def test_stamp_reader_uses_rebound_sqlite_path(tmp_path, monkeypatch):
    from simdref import storage

    db = _build_db(tmp_path)
    monkeypatch.setattr(storage, "SQLITE_PATH", db)
    storage.write_installed_version_stamp("1.2.3")
    assert storage.read_installed_version_stamp() == "1.2.3"


def test_error_text_is_not_rich_markup(tmp_path, monkeypatch):
    from simdref import cli

    touch = tmp_path / "catalog.db"
    touch.write_bytes(b"")
    monkeypatch.setattr(cli, "CATALOG_PATH", touch)
    monkeypatch.setattr(cli, "SQLITE_PATH", touch)

    def boom(*args, **kwargs):
        raise sqlite3.OperationalError("closing [/] tag")

    monkeypatch.setattr(cli, "sqlite_schema_is_current", boom)
    buf = io.StringIO()
    with mock.patch.object(cli, "err_console", Console(file=buf, force_terminal=False, width=200)):
        with pytest.raises(typer.Exit):
            cli.ensure_runtime()
    assert "closing [/] tag" in buf.getvalue()


class _VanishingPath:
    """stat()s like the real file once, then reports FileNotFoundError."""

    def __init__(self, real: Path):
        self._real = real
        self._calls = 0

    def stat(self):
        self._calls += 1
        if self._calls > 1:
            raise FileNotFoundError(self._real)
        return self._real.stat()

    def exists(self):
        try:
            self.stat()
        except FileNotFoundError:
            return False
        return True

    def __str__(self):
        return str(self._real)

    def __fspath__(self):
        return str(self._real)


def test_doctor_reports_fts_failure_when_db_vanishes(tmp_path, monkeypatch):
    from conftest import build_fixture_catalog

    from simdref import cli, storage

    db = _build_db(tmp_path)
    vanishing = _VanishingPath(db)
    monkeypatch.setattr(cli, "SQLITE_PATH", vanishing)
    monkeypatch.setattr(cli, "CATALOG_PATH", tmp_path / "catalog.msgpack")
    monkeypatch.setattr(cli, "sqlite_schema_is_current", lambda: True)
    monkeypatch.setattr(cli, "load_catalog_from_db", build_fixture_catalog)

    def boom(*args, **kwargs):
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(storage, "open_db", boom)
    buf = io.StringIO()
    with mock.patch.object(cli, "console", Console(file=buf, force_terminal=False, width=200)):
        with pytest.raises(typer.Exit):
            cli.doctor()
    output = buf.getvalue()
    assert "fts search" in output
    assert "error" in output


def test_immutable_open_ignores_an_exclusive_lock(tmp_path):
    import signal

    from simdref.storage import open_db

    db = _build_db(tmp_path)
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import fcntl,sys,time; f=open(sys.argv[1],'r+b'); "
            "fcntl.lockf(f, fcntl.LOCK_EX); print('ready', flush=True); time.sleep(30)",
            str(db),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        out = holder.stdout
        assert out is not None
        assert out.readline().strip() == "ready"  # event: holder owns the lock
        with pytest.raises(sqlite3.OperationalError):
            conn = open_db(db)
            conn.execute("SELECT COUNT(*) FROM intrinsics_data").fetchone()
        os.environ["SIMDREF_DB_IMMUTABLE"] = "1"
        try:
            conn = open_db(db)
            try:
                assert conn.execute("SELECT COUNT(*) FROM intrinsics_data").fetchone()[0] > 0
            finally:
                conn.close()
        finally:
            del os.environ["SIMDREF_DB_IMMUTABLE"]
    finally:
        holder.send_signal(signal.SIGKILL)
        holder.wait()
