"""Each x86 row gets the text of its own entry in the Intel manual.

The test writes a small manual with the page layouts of the real one.
"""

from __future__ import annotations

import pytest

from simdref.ingest_catalog import _mark_apx_forms, _take_sdm_titles
from simdref.ingest_pdf import merge_pdf_enrichment
from simdref.models import InstructionRecord
from simdref.pdfparse import intel
from simdref.pdfparse.types import PdfDescriptionPayload

pymupdf = pytest.importorskip("pymupdf")


def _entry(title: str, opcode_row: str, text: str) -> list[tuple[int, int, str]]:
    """Lines of a page: left edge, font size and text. A list holds the cells of a row."""
    return [
        (46, 12, title),
        (49, 9, opcode_row),
        (46, 10, "Description"),
        (46, 9, text),
    ]


_MOV = [
    (46, 12, "MOV\u2014Move"),
    [(49, 9, "Instruction"), (380, 9, "Description")],
    [(49, 9, "MOV r64, r/m64"), (380, 9, "Move r/m64 to r64.")],
    (46, 10, "Description"),
    (46, 9, "Copies the source operand to the"),
    (46, 9, "destination operand:"),
    (63, 9, "a register, or"),
    (63, 9, "a memory location."),
    [(50, 9, "Value"), (150, 9, "Description")],
    [(50, 9, "0"), (150, 9, "cell")],
    [(50, 9, "1"), (150, 9, "cell")],
    [(50, 9, "2"), (150, 9, "cell")],
    [(50, 9, "3"), (150, 9, "cell")],
    [(50, 9, "4"), (150, 9, "cell")],
    (46, 9, "Text after the table."),
    (46, 10, "Operation"),
    (46, 9, "WHILE a"),
    (64, 11, "a := a \u2260 1;"),
    (46, 10, "Protected Mode Exceptions"),
    [(46, 9, "#GP(0)"), (138, 9, "If the segment is not writable.")],
    (138, 9, "If the selector is NULL."),
    [(46, 9, "#UD"), (138, 9, "If the LOCK prefix is used.")],
]

_PROSE = [
    (46, 12, "RET\u2014Return From Procedure"),
    (46, 10, "Description"),
    (46, 9, "VMX INSTRUCTION REFERENCE"),
    (46, 9, "The floating-point registers indi-"),
    (46, 9, "cate a floating-"),
    (46, 9, "point value in"),
    (46, 9, "64-bit mode and for each"),
    (46, 9, "opcode of the table"),
    [(46, 9, "1"), (150, 9, "2"), (250, 9, "3")],
    [(46, 9, "that has the sign "), (115, 11, "\u00b1")],
    (46, 10, "Return to outer level"),
    (46, 9, "The  text  has  wide  spaces"),
    (82, 9, "cell"),
    (82, 10, "a = b"),
    (46, 9, "where b is a number."),
    (46, 10, "Intrinsic Equivalent"),
    (46, 9, "first"),
    (46, 10, "Intel C/C++ Compiler Intrinsic Equivalent for Returning Mask"),
    (46, 9, "second"),
    (46, 10, "Intel C/C++ Compiler Intrinsic Equivalent for Returning Index"),
    (46, 9, "third"),
    (46, 10, "Intel C/C++ Compiler Intrinsics for Reading EFlag Results"),
    (46, 9, "fourth"),
]

_PAGES = [
    _MOV,
    _entry("MOV\u2014Move to/from Control Registers", "MOV r64, CR0\u2013CR7", "Control."),
    _entry("CMP\u2014Compare Two Operands", "CMP r64, r/m64", "Compare."),
    _entry("CMPccXADD\u2014Compare and Add", "CMPBEXADD m32, r32, r32", "Compare and add."),
    _entry("INT n/INTO/INT3/INT1\u2014Call", "INT3", "Interrupt."),
    _entry("PUSHF/PUSHFD\u2014Push EFLAGS", "PUSHF", "Push."),
    _entry("VADDPS\u2014Add", "VADDPS xmm1, xmm2, xmm3", "Add."),
    _entry("VFMADD132PS\u2014Fused", "VFMADD132PS xmm1, xmm2, xmm3", "Fused PS."),
    _entry("VF[,N]MADD[132,213,231]PH\u2014Fused", "VFNMADD132PHxmm1{k1}{z}, xmm2", "Fused PH."),
    _PROSE,
    _entry("AND\u2014Logical AND", "AND r64, r/m64", "And."),
    _entry("VEXTRACTF128/VEXTRACTF32x4\u2014Extract", "VEXTRACTF64x2 xmm1, ymm2", "Extract."),
    _entry("VPAND\u2014Logical AND", "AND AVX512F", "Vector and."),
    _entry("VPSHLD\u2014Concatenate and Shift", "VPSHLDW xmm1, xmm2", "Concatenate."),
    [(46, 9, "Introduction of the next chapter.")],
]


@pytest.fixture(scope="module")
def manual(tmp_path_factory):
    doc = pymupdf.open()
    font = pymupdf.Font("helv")
    for rows in _PAGES:
        page = doc.new_page()
        writer = pymupdf.TextWriter(page.rect)
        for number, row in enumerate(rows):
            for x0, size, text in row if isinstance(row, list) else [row]:
                writer.append((x0, 60 + 15 * number), text, font=font, fontsize=size)
        writer.write_text(page)
    doc.set_toc(
        [
            [1, "Chapter 3 Instruction Set Reference, A-L", 1],
            [1, "Chapter 4 Instruction Set Reference, M-U", len(_PAGES)],
        ]
    )
    path = tmp_path_factory.mktemp("sdm") / "sdm.pdf"
    doc.save(path)
    return intel.parse_intel_sdm(path, status=lambda _message: None)


def _description(manual, mnemonic: str, form: str = "", isa: str = "") -> str:
    record = InstructionRecord(mnemonic=mnemonic, form=form, summary="", isa=[isa])
    merge_pdf_enrichment([record], "intel-sdm", manual)
    return record.description.get("Description", "")


@pytest.mark.parametrize(
    ("mnemonic", "form", "text"),
    [
        ("MOV", "MOV (CR, R64)", "Control."),
        ("MOV", "MOV (R64, CR)", "Control."),
        ("CMP", "CMP (R64, R64)", "Compare."),
        ("CMPBEXADD", "CMPBEXADD (M32, R32, R32)", "Compare and add."),
        ("INT3", "INT3", "Interrupt."),
        ("PUSHFW", "PUSHFW", "Push."),
        ("VFMADD132PS", "VFMADD132PS (XMM, XMM, XMM)", "Fused PS."),
        ("VFNMADD132PH", "VFNMADD132PH (XMM, XMM, XMM)", "Fused PH."),
        ("LOCK CMP", "LOCK CMP (M64, R64)", "Compare."),
        ("REX64 REPE PUSHF", "REX64 REPE PUSHF", "Push."),
        ("REPNE PUSHF", "REPNE PUSHF", "Push."),
        ("AND", "AND (R64, R64)", "And."),
        ("VEXTRACTF64X2", "VEXTRACTF64X2 (XMM, YMM, I8)", "Extract."),
        ("CMP FAR", "CMP FAR (M64)", "Compare."),
        # A similar name is not the same instruction.
        ("VADDBF16", "VADDBF16 (XMM, XMM, XMM)", ""),
        ("VMOV", "VMOV (R64, R64)", ""),
    ],
)
def test_row_gets_its_own_entry(manual, mnemonic, form, text):
    assert _description(manual, mnemonic, form) == text


def test_xop_row_does_not_get_the_avx512_entry(manual):
    assert _description(manual, "VPSHLD", isa="AVX512_VBMI2") == "Concatenate."
    assert _description(manual, "VPSHLD", isa="XOP") == ""


def test_sections_keep_the_text_and_drop_the_tables(manual):
    sections = manual.descriptions["MOV"].sections
    assert sections["Description"].splitlines() == [
        "Copies the source operand to the destination operand:",
        "a register, or a memory location.",
        "Text after the table.",
    ]
    assert sections["Operation"] == "WHILE a\n    a := a \u2260 1;"
    assert sections["Protected Mode Exceptions"].splitlines() == [
        "#GP(0) If the segment is not writable.",
        "If the selector is NULL.",
        "#UD If the LOCK prefix is used.",
    ]


def test_prose_keeps_each_line_and_each_paragraph(manual):
    sections = manual.descriptions["RET"].sections
    assert sections["Description"].splitlines() == [
        "The floating-point registers indicate a floating-point value in 64-bit mode"
        " and for each opcode of the table that has the sign \u00b1",
        "Return to outer level",
        "The text has wide spaces",
        "a = b",
        "where b is a number.",
    ]
    assert sections["Intrinsic Equivalents"].split() == ["first", "second", "third", "fourth"]
    assert _description(manual, "RETFQ", "RET_FAR_Q").startswith("The floating-point")


@pytest.mark.parametrize(
    ("spans", "text"),
    [
        (
            ["less than 2", "^\u2212", "^11", " + 2", "^\u221214", "."],
            "less than 2^\u221211 + 2^\u221214.",
        ),
        (["treats 2", "^M ", "as"], "treats 2^M as"),
        (["<=2", "^p-M-1"], "<=2^(p-M-1)"),
        (["/ 2", "^(D \u2212 N)", ")"], "/ 2^(D \u2212 N))"),
        (["x", "^8", " + x", "^4"], "x^8 + x^4"),
        (["floor(Signature", "^2", " / M)"], "floor(Signature^2 / M)"),
        (["(log2b)", "^\u20131", " x"], "(log2b)^\u20131 x"),
        # Footnote numbers go, other marks stay.
        (["AVX10.2", "^1"], "AVX10.2"),
        (["SRC2", "^1", "[63:0]"], "SRC2[63:0]"),
        (["r/m8", "^1", ", imm8"], "r/m8, imm8"),
        (["RFBM", "^2,3", " x"], "RFBM x"),
        (["the Intel", "^\u00ae", " 64"], "the Intel\u00ae 64"),
    ],
)
def test_exponent_is_marked(spans, text):
    raised = [{"text": span.removeprefix("^"), "flags": int(span[0] == "^")} for span in spans]
    assert "".join(span["text"] for span in intel._mark_exponents(raised)) == text


def test_a_space_span_stays_and_a_bullet_marks_its_item():
    def line(y, *spans):
        return {
            "spans": [
                {"text": text, "size": size, "bbox": (x0, y, x0 + 4, y + size)}
                for x0, size, text in spans
            ]
        }

    lines = [
        line(10, (46, 9, "see Table"), (91, 9, " "), (94, 9, "2-21.")),
        line(30, (46, 14, "\u2022")),
        line(33, (63, 9, "First item")),
    ]
    page = intel._prepare_page_from_pymupdf_dict({"blocks": [{"type": 0, "lines": lines}]})
    assert page.title is None
    assert [text for *_, text in page.body_lines] == ["see Table 2-21.", "\u2022 First item"]


def test_last_entry_ends_with_its_chapter(manual):
    entry = manual.descriptions["VPSHLD"]
    assert entry.page_end == len(_PAGES) - 1
    assert entry.sections["Description"] == "Concatenate."


def test_summary_takes_the_manual_title_where_uops_info_has_none_or_a_wrong_one():
    payload = PdfDescriptionPayload(sections={}, source_url="u", title="Convert Signed Integer")
    rows = [
        InstructionRecord(mnemonic=m, form=m, summary="Old.", metadata=meta)
        for m, meta in (
            ("VPOPCNTD", {}),
            ("CVTSI2SS", {"uops_summary": "Convert Doubleword Integer"}),
            ("ADD", {}),
            ("PAUSE", {"uops_summary": "Spin Loop Hint"}),
        )
    ]
    _take_sdm_titles([(row, payload) for row in rows])
    assert [row.summary for row in rows] == [
        "Convert Signed Integer.",
        "Convert Signed Integer.",
        "Old.",
        "Old.",
    ]


def test_apx_rows_say_so_and_drop_what_the_form_does_not_do():
    def row(form, isa, *operands):
        details = [{"type": "reg", access: "1"} for access in operands]
        return InstructionRecord(
            mnemonic="ADD",
            form=form,
            summary="",
            isa=[isa],
            operand_details=details,
            description={"Opcode & Modes": "x", "Description": "d", "Flags Affected": "f"},
        )

    legacy = row("ADD (R32, R32)", "BASE", "r", "r")
    legacy.operand_details[0]["w"] = "1"
    ndd = row("ADD_NF (R32, R32, R32)", "APX_F", "w", "r", "r")
    promoted = row("ADD_EVEX (R32, R32)", "APX_F", "r", "r")
    _mark_apx_forms([legacy, ndd, promoted])
    assert list(legacy.description) == ["Opcode & Modes", "Description", "Flags Affected"]
    assert list(ndd.description) == ["APX Form", "Description"]
    assert "does not write the status flags" in ndd.description["APX Form"]
    assert "new destination" in ndd.description["APX Form"]
    assert list(promoted.description) == ["APX Form", "Description", "Flags Affected"]
    assert "new destination" not in promoted.description["APX Form"]
