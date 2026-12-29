"""Tests for manpage generation helpers."""

from __future__ import annotations

from pathlib import Path

from simdref.manpages import _roff_escape, write_manpages
from simdref.models import Catalog, InstructionRecord, IntrinsicRecord


def test_roff_escape_disarms_dot_line():
    out = _roff_escape(".SH NAME")
    assert out.startswith(r"\&")
    assert "SH NAME" in out


def test_roff_escape_disarms_apostrophe_line():
    out = _roff_escape("'quote")
    assert out.startswith(r"\&")


def test_roff_escape_leaves_mid_line_dot_alone():
    out = _roff_escape("add r0, .data")
    assert out == r"add r0, .data"


def test_roff_escape_disarms_dot_in_multiline():
    out = _roff_escape("normal\n.rq request\nafter")
    lines = out.split("\n")
    assert lines[0] == "normal"
    assert lines[1].startswith(r"\&")
    assert lines[2] == "after"


def test_write_manpages_mnemonic_page_first_occurrence_wins(tmp_path: Path):
    r1 = InstructionRecord(
        mnemonic="TESTOP", form="TESTOP (R64, R64)", summary="First form", architecture="x86"
    )
    r2 = InstructionRecord(
        mnemonic="TESTOP", form="TESTOP (R64, I32)", summary="Second form", architecture="x86"
    )
    catalog = Catalog(
        intrinsics=[],
        instructions=[r1, r2],
        sources=[],
        generated_at="2026-01-01T00:00:00+00:00",
    )
    write_manpages(catalog, tmp_path)
    page = (tmp_path / "man7" / "TESTOP.7").read_text()
    assert "First form" in page
    assert "Second form" not in page


def test_write_manpages_merges_the_rows_of_one_intrinsic(tmp_path: Path):
    rows = [
        IntrinsicRecord(
            name="_mm_foo", signature="void _mm_foo()", description="d", header="x.h", isa=[isa]
        )
        for isa in ("AVX512_VNNI", "AVX_VNNI")
    ]
    write_manpages(Catalog(intrinsics=rows, instructions=[], sources=[], generated_at=""), tmp_path)
    page = (tmp_path / "man7" / "_mm_foo.7").read_text()
    assert "AVX512_VNNI" in page and "AVX_VNNI" in page.replace("AVX512_VNNI", "")
