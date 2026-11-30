"""Issue 75: the three dropped PTX sections must parse to rows.

Each snippet in ``ptx_isa_issue75_sample.html`` mirrors the shape of the
real doc section that lost its row: a template whose opcode segment names
a qualifier set (tcgen05.wait), a Syntax region of several ``pre`` blocks
(mma kind::f8f6f4), and semicolon-less wrapped statements
(cp.async.bulk.tensor). The tail of the file holds one test per fix-round
finding of ``lanes/i75-rows/sol-review.md``.
"""

from pathlib import Path

import pytest

from simdref.ptx import derive_rows, parse_ptx_instructions_payload, pick_spelling

FIXTURE = Path(__file__).parent / "fixtures" / "ptx_isa_issue75_sample.html"


@pytest.fixture(scope="module")
def ptx_rows():
    return parse_ptx_instructions_payload(FIXTURE.read_text(encoding="utf-8"))


def test_tcgen05_wait_row_keeps_its_name(ptx_rows):
    row = next(r for r in ptx_rows if r.mnemonic.startswith("tcgen05.wait"))
    assert row.mnemonic == "tcgen05.wait.sync.aligned"
    assert "sm_100a" in row.metadata["sm"]
    assert "8.7" in row.metadata["ptx_isa"]


def test_mma_kind_f8f6f4_row_resolves(ptx_rows):
    row = pick_spelling(
        ptx_rows,
        "mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e3m2.e2m3.f32",
        "d, a, b, c",
    )
    assert row is not None
    assert "sm_120a" in row.metadata["sm"]
    assert "8.7" in row.metadata["ptx_isa"]


def test_cp_async_bulk_tensor_row(ptx_rows):
    row = next(r for r in ptx_rows if r.mnemonic == "cp.async.bulk.tensor")
    assert "sm_90" in row.metadata["sm"]
    assert "8.0" in row.metadata["ptx_isa"]
    derived = derive_rows(FIXTURE.read_text(encoding="utf-8"))
    cp = next(r for r in derived if r["mnemonic"] == "cp.async.bulk.tensor")
    assert cp["form"] == "[dstMem], [tensorMap{, gAddrToOverride}, tensorCoords], [mbar]"


def _rows(*blocks: str, heading: str = "Widget Instructions: frob") -> list[dict]:
    body = "".join(f"<pre>{block}</pre>" for block in blocks)
    fragment = (
        '<section id="widget-instructions-frob">'
        f"<h3>9.7.1.1. {heading}</h3>"
        f'<p class="rubric">Syntax</p>{body}</section>'
    )
    return derive_rows(fragment)


def test_qualifier_values_stay_in_their_pre_block():
    rows = _rows(
        "frob.relaxed.dtype a, b;\n\n.dtype = { .f16, .f32 };",
        "frob{.fast}.dtype c, d;\n\n.dtype = { .s32 };\n.relaxed = { .on };",
    )
    first = next(r for r in rows if r["form"] == "a, b")
    second = next(r for r in rows if r["form"] == "c, d")
    assert first["mnemonic"] == "frob.relaxed"
    assert first["qualifiers"]["dtype"] == [".f16", ".f32"]
    assert second["mnemonic"] == "frob"
    assert second["qualifiers"]["dtype"] == [".s32"]


def test_complete_form_before_a_definition_line_keeps_its_row():
    rows = _rows(
        "gret.tensor.dim.src [dstMem], [mbar]\n"
        ".dst = { .shared };\n"
        ".src = { .global };\n"
        ".dim = { .1d };",
        heading="Widget Instructions: gret",
    )
    row = next(r for r in rows if r["mnemonic"] == "gret.tensor")
    assert row["form"] == "[dstMem], [mbar]"


def test_adjacent_semicolonless_forms_stay_separate():
    rows = _rows(
        "gret.tensor.src [dstMem], [mbar]\ngret.tensor2.src [tensorMap], [srcMem]",
        heading="Widget Instructions: gret",
    )
    assert sorted(r["form"] for r in rows) == ["[dstMem], [mbar]", "[tensorMap], [srcMem]"]


def test_op_match_is_by_segment_not_by_prefix():
    rows = _rows(
        "gret.wait_operation.waiting.aligned;\n\n.wait_operation = { .wait::ld, .wait::st };",
        heading="Tensorcore 5th Generation Instructions: gret.wait",
    )
    assert [r["mnemonic"] for r in rows] == ["gret.wait.waiting.aligned"]


def test_comment_and_uppercase_pre_do_not_hide_the_syntax():
    fragment = (
        '<section id="widget-instructions-gret">'
        "<h3>9.7.1.1. Widget Instructions: gret</h3>"
        '<p class="rubric">Syntax</p>'
        "<!-- <section> markup in a comment -->"
        "<PRE>gret.sync.aligned;</PRE>"
        "</section>"
    )
    rows = derive_rows(fragment)
    assert [r["mnemonic"] for r in rows] == ["gret.sync.aligned"]


def test_incomplete_operand_list_is_not_a_row():
    assert _rows("gret.tensor.dim [dstMem") == []
