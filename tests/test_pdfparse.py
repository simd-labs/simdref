import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
from simdref.pdfparse.base import extract_sections_from_lines


def test_extract_sections_multiple():
    """Section headers at size 10, body text at size 9."""
    lines = [
        (100, 10.0, 0, "Description"),
        (120, 9.0, 0, "First body."),
        (160, 10.0, 0, "Operation"),
        (180, 9.0, 0, "DEST := SRC"),
    ]
    assert extract_sections_from_lines(lines, heading_min_size=10.0, body_max_size=9.5) == {
        "Description": [(0, "First body.")],
        "Operation": [(0, "DEST := SRC")],
    }


def test_extract_sections_empty():
    assert extract_sections_from_lines([], heading_min_size=10.0, body_max_size=9.5) == {}


from simdref.pdfparse.intel import (
    INTEL_SDM_URL,
    KNOWN_SECTIONS,
    INTEL_PDF_SOURCE,
    _instruction_page_ranges,
    _prepare_page_from_pymupdf_dict,
    normalize_section_name,
    parse_instruction_title,
)
from simdref.ingest_pdf import load_or_parse_pdf_source, merge_pdf_enrichment
from simdref.models import InstructionRecord
from simdref.pdfparse.registry import _PDF_SOURCES, get_pdf_source
from simdref.pdfparse.types import PdfDescriptionPayload, PdfEnrichmentResult


def test_symbol_font_characters_are_readable():
    spans = [
        {"text": text, "size": 9.0, "bbox": (5.0 * i, 0.0, 0.0, 9.0)}
        for i, text in enumerate(("=", "\uf020", "\uf0e1", "O", "\uf0f1"))
    ]
    page = _prepare_page_from_pymupdf_dict({"blocks": [{"type": 0, "lines": [{"spans": spans}]}]})
    assert page.body_lines[0][3] == "= \u27e8O\u27e9"


def test_parse_instruction_title_basic():
    assert parse_instruction_title(
        "ADDPS\u2014Add Packed Single Precision Floating-Point Values"
    ) == ("ADDPS", "Add Packed Single Precision Floating-Point Values")


def test_parse_instruction_title_with_slash():
    result = parse_instruction_title(
        "MOVDQA/VMOVDQA32/VMOVDQA64\u2014Move Aligned Packed Integer Values"
    )
    assert result == ("MOVDQA/VMOVDQA32/VMOVDQA64", "Move Aligned Packed Integer Values")


def test_parse_instruction_title_no_emdash():
    assert parse_instruction_title("CHAPTER 3") is None


def test_parse_instruction_title_lowercase_rejected():
    assert parse_instruction_title("The Intel\u00ae Pentium\u00ae Processor (1995\u2014") is None


def test_normalize_section_name():
    assert normalize_section_name("Description") == "Description"
    assert (
        normalize_section_name("Intel C/C++ Compiler Intrinsic Equivalent")
        == "Intrinsic Equivalents"
    )
    assert (
        normalize_section_name("Intel C/C++Compiler Intrinsic Equivalent")
        == "Intrinsic Equivalents"
    )
    assert (
        normalize_section_name("SIMD Floating-Point Exceptions") == "SIMD Floating-Point Exceptions"
    )
    assert normalize_section_name("Numeric Exceptions") == "Numeric Exceptions"
    assert normalize_section_name("Other Exceptions") == "Other Exceptions"
    assert normalize_section_name("Flags Affected") == "Flags Affected"


def test_known_sections():
    assert "Description" in KNOWN_SECTIONS
    assert "Operation" in KNOWN_SECTIONS
    assert "Intrinsic Equivalents" in KNOWN_SECTIONS
    assert "Flags Affected" in KNOWN_SECTIONS
    assert "FPU Flags Affected" in KNOWN_SECTIONS
    assert "Floating-Point Exceptions" in KNOWN_SECTIONS


def test_normalize_fpu_sections():
    assert normalize_section_name("FPU Flags Affected") == "FPU Flags Affected"
    assert normalize_section_name("Floating-Point Exceptions") == "Floating-Point Exceptions"


def test_whitelist_keeps_other_text_at_heading_size():
    """Table captions and pseudocode with a symbol have the font size of a heading."""
    lines = [
        (100, 10.0, 0, "Description"),
        (120, 9.0, 0, "Body line 1."),
        (140, 10.0, 0, "Table 5-8. VFMSUB Notation"),
        (160, 10.0, 0, "IF (COUNT & COUNTMASK) = 1"),
        (180, 9.0, 0, "Body line 2."),
    ]
    sections = extract_sections_from_lines(
        lines,
        heading_min_size=10.0,
        body_max_size=9.5,
        known_headings=frozenset({"description", "operation"}),
    )
    assert sections == {
        "Description": [
            (0, "Body line 1."),
            (0, "Table 5-8. VFMSUB Notation"),
            (0, "IF (COUNT & COUNTMASK) = 1"),
            (0, "Body line 2."),
        ]
    }


def test_merge_pdf_enrichment_adds_sections_and_pdf_reference():
    instructions = [
        InstructionRecord(
            mnemonic="VADDPD",
            form="VADDPD (YMM, YMM, YMM)",
            summary="Add packed double-precision floating-point values.",
            isa=["AVX"],
        )
    ]
    result = PdfEnrichmentResult(
        descriptions={
            "VADDPD": PdfDescriptionPayload(
                sections={
                    "Description": "Add packed double-precision floating-point values.",
                    "Operation": "DEST := SRC1 + SRC2",
                },
                source_url=INTEL_SDM_URL,
                page_start=123,
                page_end=125,
            )
        }
    )

    merge_pdf_enrichment(instructions, "intel-sdm", result)

    item = instructions[0]
    assert item.description["Description"].startswith("Add packed")
    assert item.metadata["intel-sdm-page-start"] == "123"
    assert item.metadata["intel-sdm-page-end"] == "125"
    assert item.metadata["intel-sdm-url"] == f"{INTEL_SDM_URL}#page=123"


def test_load_or_parse_pdf_source_uses_cache(tmp_path, monkeypatch):
    pdf_path = tmp_path / "intel-sdm.pdf"
    cache_path = tmp_path / "intel-sdm-cache.msgpack"
    pdf_path.write_bytes(b"fake-pdf")

    calls: list[Path] = []

    def _fake_parse(path, *, status=None):
        calls.append(path)
        if status is not None:
            status("parsed")
        return PdfEnrichmentResult(
            descriptions={
                "ADDPD": PdfDescriptionPayload(
                    sections={"Description": "Add packed doubles."},
                    source_url=INTEL_SDM_URL,
                    page_start=10,
                    page_end=11,
                )
            }
        )

    spec = get_pdf_source("intel-sdm")
    monkeypatch.setitem(_PDF_SOURCES, "intel-sdm", dataclasses.replace(spec, parser=_fake_parse))

    first = load_or_parse_pdf_source("intel-sdm", pdf_path, cache_path=cache_path)
    second = load_or_parse_pdf_source("intel-sdm", pdf_path, cache_path=cache_path)

    assert first == second
    assert calls == [pdf_path]


def test_intel_pdf_source_registered():
    spec = get_pdf_source("intel-sdm")
    assert spec.source_id == INTEL_PDF_SOURCE.source_id
    assert spec.display_name == "Intel SDM"


def test_prepare_page_from_pymupdf_dict_extracts_title_and_body_lines():
    prepared = _prepare_page_from_pymupdf_dict(
        {
            "blocks": [
                {
                    "type": 0,
                    "lines": [
                        {
                            "spans": [
                                {
                                    "text": "ADDPS",
                                    "size": 12.0,
                                    "bbox": (72.0, 50.0, 110.0, 62.0),
                                },
                                {
                                    "text": "—",
                                    "size": 12.0,
                                    "bbox": (114.0, 50.0, 118.0, 62.0),
                                },
                                {
                                    "text": "Add Packed Single Precision Floating-Point Values",
                                    "size": 12.0,
                                    "bbox": (122.0, 50.0, 360.0, 62.0),
                                },
                            ]
                        },
                        {
                            "spans": [
                                {
                                    "text": "Description",
                                    "size": 10.0,
                                    "bbox": (72.0, 80.0, 130.0, 90.0),
                                }
                            ]
                        },
                        {
                            "spans": [
                                {
                                    "text": "Adds packed values.",
                                    "size": 9.0,
                                    "bbox": (72.0, 96.0, 170.0, 106.0),
                                }
                            ]
                        },
                    ],
                }
            ]
        }
    )

    assert prepared.title == ("ADDPS", "Add Packed Single Precision Floating-Point Values")
    assert prepared.body_lines == [
        (80.0, 10.0, 72.0, "Description"),
        (96.0, 9.0, 72.0, "Adds packed values."),
    ]


def test_prepare_page_from_pymupdf_dict_filters_tabular_noise():
    prepared = _prepare_page_from_pymupdf_dict(
        {
            "blocks": [
                {
                    "type": 0,
                    "lines": [
                        {
                            "spans": [
                                {
                                    "text": "Opcode",
                                    "size": 9.0,
                                    "bbox": (72.0, 80.0, 100.0, 90.0),
                                }
                            ]
                        },
                        {
                            "spans": [
                                {
                                    "text": "Instruction Operand Encoding",
                                    "size": 9.0,
                                    "bbox": (72.0, 94.0, 210.0, 104.0),
                                }
                            ]
                        },
                        {
                            "spans": [
                                {
                                    "text": "Description",
                                    "size": 10.0,
                                    "bbox": (72.0, 110.0, 130.0, 120.0),
                                }
                            ]
                        },
                    ],
                }
            ]
        }
    )

    assert prepared.body_lines == [(110.0, 10.0, 72.0, "Description")]


def _outline_doc(page_count, outline):
    return SimpleNamespace(page_count=page_count, get_toc=lambda: outline)


def test_instruction_page_ranges_uses_outline_instruction_chapters():
    doc = _outline_doc(
        5000,
        [
            [1, "Volume 2 (2A, 2B, 2C, & 2D): Instruction Set Reference, A-Z", 587],
            [2, "Chapter 3 Instruction Set Reference, A-L", 687],
            [2, "Chapter 4 Instruction Set Reference, M-U", 1284],
            [2, "Chapter 9 Instruction Reference without a page", -1],
            [1, "Volume 3 (3A, 3B, 3C, & 3D): System Programming Guide", 3143],
            [2, "Chapter 33 VMX Instruction Reference", 4327],
            [2, "Chapter 34 System Management Mode", 4359],
            [3, "35.5 SEAM Instruction Reference", 4395],
            [2, "Chapter 36 Intel\u00ae Processor Trace", 4401],
            [2, "Chapter 41 Intel\u00ae SGX Instruction References", 4527],
            [2, "Chapter 42 Intel\u00ae SGX Interactions with IA32", 4655],
        ],
    )

    assert _instruction_page_ranges(doc) == [
        (686, 1283),
        (1283, 3142),
        (4326, 4358),
        (4394, 4400),
        (4526, 4654),
    ]


def test_instruction_page_ranges_falls_back_to_all_pages_without_outline():
    assert _instruction_page_ranges(_outline_doc(100, [])) == [(0, 100)]
