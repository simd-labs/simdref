"""CLI-level tests for the annotate subcommand."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from simdref.cli import app

runner = CliRunner()


def test_annotate_refuses_directory_input(tmp_path: Path):
    result = runner.invoke(app, ["annotate", str(tmp_path)])
    assert result.exit_code == 1
    assert "directory" in result.output.lower()


def test_annotate_refuses_to_overwrite_input_file(tmp_path: Path):
    src = tmp_path / "foo.s"
    src.write_text("vaddps ymm0, ymm1, ymm2\n")
    result = runner.invoke(app, ["annotate", str(src), "--output", str(src)])
    assert result.exit_code == 1
    assert "same as input" in result.output
    assert src.read_text() == "vaddps ymm0, ymm1, ymm2\n"
