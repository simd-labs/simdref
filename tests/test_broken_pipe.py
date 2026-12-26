"""A reader that closes the pipe early gets no traceback and exit status 1."""

from __future__ import annotations

import subprocess
import sys

import pytest

from simdref.storage import SQLITE_PATH, sqlite_schema_is_current

pytestmark = pytest.mark.skipif(
    not (SQLITE_PATH.exists() and sqlite_schema_is_current()), reason="catalog required"
)


@pytest.mark.parametrize("args", [["VPERMD"], ["VPERMD", "--json"], ["isa-list"]])
@pytest.mark.parametrize("lines", [0, 3])
def test_closed_pipe_gives_status_1_and_no_traceback(args, lines):
    process = subprocess.Popen(
        [sys.executable, "-m", "simdref", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    head = [process.stdout.readline() for _ in range(lines)]
    process.stdout.close()
    stderr = process.stderr.read()
    process.stderr.close()
    status = process.wait()
    assert all(head)
    assert stderr == ""
    # A short output is in the pipe before the reader closes it.
    assert status == 1 or (lines and args == ["isa-list"] and status == 0)


def test_complete_output_keeps_status_0():
    result = subprocess.run(
        [sys.executable, "-m", "simdref", "VPERMD"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0 and result.stderr == "" and "VPERMD" in result.stdout
