"""Tests for manpage generation helpers."""

from __future__ import annotations

from pathlib import Path

from simdref.manpages import _roff_escape, instruction_page, intrinsic_page, write_manpages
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
    assert out.split("\n") == ["normal", ".br", r"\&.rq request", ".br", "after"]


def test_instruction_page_shows_each_section_of_the_record():
    record = InstructionRecord(
        mnemonic="TESTOP FAR",
        form="TESTOP FAR (R64, 0)",
        summary="Short text",
        architecture="x86",
        description={
            "Operation": "a := b\nc := d",
            "Protected Mode Exceptions": "#GP(0) one",
            "Syntax": "testop.type d;",
        },
        arch_details={
            "SKL": {"measurement": {"uops": "1"}},
            "ZEN4": {"measurement": {"uops": "2"}},
        },
    )
    page = instruction_page(record)
    assert "\nTESTOP\\-FAR \\- Short text\n.SH SYNOPSIS\n" in page
    assert "\nTESTOP FAR (R64, 0)\n" in page
    order = ["DESCRIPTION", "OPERATION", "PROTECTED MODE EXCEPTIONS", "SYNTAX", "ARCHITECTURE"]
    places = [page.index(f".SH {title}\n") for title in order]
    assert places == sorted(places)
    assert "Short text" in page[places[0] : places[1]]
    assert "a := b\n.br\nc := d" in page
    assert "SKL: uops=1\n.br\nZEN4: uops=2" in page


def test_intrinsic_page_shows_each_section_of_the_record():
    record = IntrinsicRecord(
        name="foo",
        signature="int foo(int a);",
        description="Short text.\n\tMore text.",
        header="x.h",
        doc_sections={
            "Prototype": "int foo(int a);\nint foo(long a);",
            "Operation": "dst := a",
            "Return": r"Returns \( \pm\infty \).",
        },
    )
    page = intrinsic_page(record, linked_instructions=[])
    assert "foo \\- Short text.\n.SH" in page
    assert "Short text.\n.br\n\tMore text." in page
    assert "int foo(int a);\n.br\nint foo(long a);" in page
    assert ".SH OPERATION\n" in page and "dst := a" in page
    assert "\u00b1\u221e" in page and "infty" not in page
    assert "PROTOTYPE" not in page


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


def test_ptx_man_page_shows_the_qualifier_sets():
    record = InstructionRecord(
        mnemonic="grok",
        form="d, a",
        summary="Grok.",
        architecture="ptx",
        description={"Syntax": "grok.rnd d, a;"},
        metadata={"qualifiers": '{"rnd": [".rn", ".rz"]}'},
    )
    assert ".rnd = { .rn, .rz };" in instruction_page(record).replace("\\&", "")
