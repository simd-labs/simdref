"""Issue #76: a foreign trailing comment no longer hides the row.

objdump writes a ``# 1f <sym+0x1f>`` comment after each RIP-relative operand.
Annotate must put the row on that line after the kept comment, and a second
annotate run on the annotated output must leave every line byte-identical.
"""

from __future__ import annotations

import json

from simdref.annotate import AnnotateOptions, _record_takes_line, annotate_stream
from simdref.catkey import operands_of_key
from simdref.lsp import NO_CATALOG_ROW
from simdref.models import InstructionRecord

# Verbatim repro lines from issue #76 part 1 (address label removed).
COMMENT1 = "# 1f <_ZN7admiral6detail19even_recombine_simdILb0EfEEmPKSt7complexIT0_ES6_PS4_m+0x1f>"
COMMENT2 = "# 29 <_ZN7admiral6detail19even_recombine_simdILb0EfEEmPKSt7complexIT0_ES6_PS4_m+0x29>"
LINES = [
    f"vmovdqa32 0x0(%rip),%zmm11        {COMMENT1}",
    f"vmovdqa32 0x0(%rip),%zmm10        {COMMENT2}",
    "lea    -0x80(,%rcx,8),%rcx",
]


def _arch_entry(lat: str, cpi: str) -> dict:
    return {
        "latencies": [{"cycles": lat}],
        "measurement": {"TP": cpi},
        "source_kind": "measured",
    }


RECORDS = {
    "vmovdqa32": InstructionRecord(
        mnemonic="vmovdqa32",
        form="VMOVDQA32 (ZMM, M512)",
        summary="Move Aligned Packed Integer Values.",
        arch_details={"EMR": _arch_entry("8", "0.5"), "SKX": _arch_entry("4", "1.0")},
    ),
    "lea": InstructionRecord(
        mnemonic="lea",
        form="LEA (R64, M)",
        summary="Load Effective Address.",
        arch_details={"EMR": _arch_entry("2", "0.33")},
    ),
}


class _FakeConn:
    def close(self):
        pass


def _annotate(lines, monkeypatch, *, fmt="sa", arch=None, mapping=RECORDS, identity=None):
    from simdref import annotate as annotate_mod

    monkeypatch.setattr(
        annotate_mod,
        "lookup",
        lambda mnemonic, conn, isa=None: [
            record for record in (mapping.get(mnemonic.lower()),) if record is not None
        ],
    )
    monkeypatch.setattr(
        annotate_mod,
        "identity_keys",
        lambda texts, intel, conn, **kw: [identity] * len(texts),
    )
    return "".join(
        annotate_stream(
            [line + "\n" for line in lines],
            opts=AnnotateOptions(fmt=fmt, arch=arch),
            conn=_FakeConn(),
        )
    )


class TestForeignTrailingComment:
    def test_each_vmovdqa32_line_gets_a_row_and_keeps_its_comment(self, monkeypatch):
        out = _annotate(LINES, monkeypatch).splitlines()
        assert len(out) == 3
        for line, comment in zip(out[:2], (COMMENT1, COMMENT2), strict=True):
            assert "Move Aligned Packed Integer Values." in line
            assert "lat=" in line
            assert comment in line
            assert line.index(comment) < line.index("Move Aligned Packed Integer Values.")
        assert "Load Effective Address." in out[2]

    def test_second_run_leaves_the_output_byte_identical(self, monkeypatch):
        once = _annotate(LINES, monkeypatch)
        assert _annotate(once.splitlines(), monkeypatch) == once

    def test_foreign_comment_that_looks_like_a_row_is_kept(self, monkeypatch):
        # Round-2 review: a comment in a row shape must survive the rerun pop.
        cases = [
            ("lea    -0x80(,%rcx,8),%rcx   # lat=estimate from the old benchmark", "lat=estimate"),
            ("lea    -0x80(,%rcx,8),%rcx   # old run: SKX | lat=9c", "old run: SKX | lat=9c"),
        ]
        for line, comment in cases:
            out = _annotate([line], monkeypatch, arch="EMR")
            assert comment in out
            assert "Load Effective Address. | lat=2.0c" in out

    def test_row_value_grammar_follows_the_renderer(self, monkeypatch):
        # The renderer writes _fmt_num values ("-", "2.0", "2.50"), a
        # "5.0-90.0c" latency range and uops flags. A comment in one of
        # those shapes is a generated row and is replaced. Punctuation-only
        # values are foreign and stay (round-3 review).
        row = "Load Effective Address. | lat=2.0c cpi=0.33 [EMR, measured]"
        replaced = [
            "lat=3.0c cpi=1.0 [EMR, measured]",
            "lat=2.50c cpi=0.33 [SKX, measured]",
            "lat=5.0-90.0c cpi=0.50 [SKL, measured]",
            "lat=-c cpi=- [missing:EMR]",
            "lat=-c cpi=- [missing:sapphirerapids]",
            "lat=-c cpi=- [no data]",
            "lat=3.0c cpi=1.0 uops=2 [EMR, measured]",
            "lat=3.0c cpi=1.0 uops=0 [EMR, measured]",
            "lat=3.0c cpi=1.0 uops=5 microcoded [EMR, measured]",
            "lat=3.0c cpi=1.0 [EMR, measured (owner uops.info, latency from instlatx64)]",
            "Move Aligned Packed Integer Values. | lat=3.0c cpi=1.0 [avg of 2 archs, measured]",
            "Move Aligned Packed Integer Values. | lat=3.0c cpi=1.0 [median of 3 archs, mixed]",
            "Move Aligned Packed Integer Values. | lat=3.0c cpi=1.0 [worst of 2 archs, modeled]",
        ]
        for comment in replaced:
            out = _annotate([f"lea    -0x80(,%rcx,8),%rcx   # {comment}"], monkeypatch, arch="EMR")
            assert out == f"lea    -0x80(,%rcx,8),%rcx   # {row}\n"
        for comment in (
            "lat=--c cpi=. [pending measurement]",
            "lat=--c cpi=. [pending]",
            "lat=--c cpi=1.0 [pending]",
            "lat=2.0c cpi=. [pending]",
        ):
            kept = _annotate([f"lea    -0x80(,%rcx,8),%rcx   # {comment}"], monkeypatch, arch="EMR")
            assert kept == f"lea    -0x80(,%rcx,8),%rcx   # {comment}   # {row}\n"
            assert _annotate(kept.splitlines(), monkeypatch, arch="EMR") == kept

    def test_foreign_tag_with_valid_numbers_is_kept(self, monkeypatch):
        # Round-5 review: valid numbers plus a foreign [tag] is hand text
        # and stays byte for byte, with the generated row after it.
        row = "Load Effective Address. | lat=2.0c cpi=0.33 [EMR, measured]"
        for comment in (
            "bench notes | lat=3.0c cpi=1.0 [local, hand timed]",
            "lat=2.0c cpi=1.0 [EMR, hand timed]",
        ):
            kept = _annotate([f"lea    -0x80(,%rcx,8),%rcx   # {comment}"], monkeypatch, arch="EMR")
            assert kept == f"lea    -0x80(,%rcx,8),%rcx   # {comment}   # {row}\n"
            assert _annotate(kept.splitlines(), monkeypatch, arch="EMR") == kept

    def test_tag_lookalikes_with_regex_metachar_names_are_kept(self, monkeypatch):
        # Round-6 review: escaping must not let 'uopsXinfo' pass as
        # 'uops.info' or 'ZEN' pass as 'ZEN+' (only ZEN+ is a real core).
        row = "Load Effective Address. | lat=2.0c cpi=0.33 [EMR, measured]"
        for comment in (
            "lat=3.0c cpi=1.0 [EMR, measured (owner uopsXinfo, latency from instlatx64)]",
            "lat=3.0c cpi=1.0 [ZEN, measured]",
        ):
            kept = _annotate([f"lea    -0x80(,%rcx,8),%rcx   # {comment}"], monkeypatch, arch="EMR")
            assert kept == f"lea    -0x80(,%rcx,8),%rcx   # {comment}   # {row}\n"
            assert _annotate(kept.splitlines(), monkeypatch, arch="EMR") == kept
        for comment in (
            "lat=3.0c cpi=1.0 [ZEN+, measured]",
            "lat=-c cpi=- [missing:ZEN+]",
            "lat=3.0c cpi=1.0 [EMR, measured (owner uops.info, latency from instlatx64)]",
        ):
            out = _annotate([f"lea    -0x80(,%rcx,8),%rcx   # {comment}"], monkeypatch, arch="EMR")
            assert out == f"lea    -0x80(,%rcx,8),%rcx   # {row}\n"

    def test_json_records_match_the_text_rows(self, monkeypatch):
        text = _annotate(LINES, monkeypatch).splitlines()
        records = json.loads(_annotate(LINES, monkeypatch, fmt="json"))
        assert [record["mnemonic"] for record in records] == ["vmovdqa32", "vmovdqa32", "lea"]
        assert len(text) == len(records) == 3
        for line, record in zip(text, records, strict=True):
            assert line == record["source"] + "   # " + record["annotation"]
        assert COMMENT1 in records[0]["source"]


class TestRerunBoundaries:
    def test_a_b_a_rerun_replaces_the_row(self, monkeypatch):
        a = _annotate(LINES, monkeypatch, arch="EMR")
        b = _annotate(a.splitlines(), monkeypatch, arch="SKX")
        a2 = _annotate(b.splitlines(), monkeypatch, arch="EMR")
        assert all(line.count("lat=") == 1 for line in b.splitlines())
        assert a2 == a

    def test_marker_branches_rerun_byte_identical(self, monkeypatch):
        cases = [
            (["lock"], None, "lock   # Instruction prefix (lock)."),
            (["imul %rax,%rbx   # c"], None, "imul %rax,%rbx   # c   # ??"),
            (
                ["vmovdqa32 0x0(%rip),%zmm11"],
                NO_CATALOG_ROW,
                "vmovdqa32 0x0(%rip),%zmm11   # vmovdqa32: no measured row",
            ),
        ]
        for lines, identity, expected in cases:
            first = _annotate(lines, monkeypatch, identity=identity)
            assert first == expected + "\n"
            assert _annotate(first.splitlines(), monkeypatch, identity=identity) == first

    def test_marker_row_is_replaced_by_a_real_row(self, monkeypatch):
        unknown = _annotate(["imul %rax,%rbx   # c"], monkeypatch)
        grown = _annotate(
            unknown.splitlines(),
            monkeypatch,
            arch="EMR",
            mapping={"imul": RECORDS["lea"]},
        )
        assert grown == (
            "imul %rax,%rbx   # c   # Load Effective Address. | lat=2.0c cpi=0.33 [EMR, measured]\n"
        )
        no_row = _annotate(["vmovdqa32 0x0(%rip),%zmm11"], monkeypatch, identity=NO_CATALOG_ROW)
        back = _annotate(no_row.splitlines(), monkeypatch, arch="EMR")
        assert back == (
            "vmovdqa32 0x0(%rip),%zmm11   # Move Aligned Packed Integer Values."
            " | lat=8.0c cpi=0.50 [EMR, measured]\n"
        )


class TestFixtureForms:
    def test_fixture_forms_match_their_lines(self):
        assert operands_of_key(RECORDS["vmovdqa32"].key) == ["ZMM", "M512"]
        assert operands_of_key(RECORDS["lea"].key) == ["R64", "M"]
        assert _record_takes_line(RECORDS["vmovdqa32"], "0x0(%rip),%zmm11")
        assert _record_takes_line(RECORDS["lea"], "-0x80(,%rcx,8),%rcx")
