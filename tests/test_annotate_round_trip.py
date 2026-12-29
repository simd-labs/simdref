"""The annotated file assembles to the same object, and a rerun changes nothing."""

from __future__ import annotations

import json
import subprocess
from contextlib import nullcontext

import pytest
from typer.testing import CliRunner

from simdref import annotate as annotate_mod
from simdref import cli
from simdref.annotate import AnnotateOptions, annotate_stream
from simdref.asm_identity import _tool_path, identify_lines
from simdref.models import InstructionRecord
from test_issue_65_identity import LLVM_MC, _db, _iform, _x86_row, needs_tools

NAMES = ("add", "addl", "addps", "vaddps", "call", "movl", "nop", "ret")


def _record(mnemonic: str, isa: str) -> InstructionRecord:
    return InstructionRecord(
        mnemonic=mnemonic,
        form=mnemonic,
        architecture=isa,
        summary=f"Summary of {mnemonic}.",
        arch_details={
            "SKX": {
                "latencies": [{"cycles": "3"}],
                "measurement": {"TP_loop": "0.5"},
                "source_kind": "measured",
            }
        },
    )


@pytest.fixture(autouse=True)
def _rows(monkeypatch):
    def lookup(name, conn, isa=None):
        return [_record(name, isa or "x86")] if name in NAMES else []

    monkeypatch.setattr(annotate_mod, "lookup", lookup)


class _FakeConn:
    def execute(self, *_args):
        return self

    def fetchall(self):
        return []

    def fetchone(self):
        return None


def _run(text: str, **opts) -> str:
    lines = text.splitlines(keepends=True)
    return "".join(annotate_stream(lines, opts=AnnotateOptions(**opts), conn=_FakeConn()))


def _bytes(text: str, triple: str) -> list[str]:
    """The code of each instruction; an error of the assembler fails the test."""
    out = subprocess.run(
        [LLVM_MC, f"-triple={triple}", "-show-encoding"],
        input=text,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [line.split("encoding:")[1] for line in out.splitlines() if "encoding:" in line]


X86 = """\
f:
\taddl %eax, %ebx; addps %xmm0, %xmm1
\tlock; addl %eax, (%rdi)
.L1:\tmovl %eax, %ebx
\t/* why */ movl %ebx, %eax
\t{evex} vaddps %ymm1, %ymm2, %ymm3
\taddl %eax, %ebx  # the author's note
\tret\t
"""
ARM = """\
f:
\tadd x0, x1, #1
\tadd x0, x1, x2 // the author's note
\tadd w0, w1, w2; ret
"""
VARIANTS = [{}, {"docs": False}, {"performance": False}, {"block": True}]
VARIANTS += [{"block": True, "performance": False}, {"unknown": "drop"}]


@needs_tools
@pytest.mark.parametrize("opts", VARIANTS, ids=str)
@pytest.mark.parametrize(
    "text, isa, triple", [(X86, "x86", "x86_64"), (ARM, "arm", "aarch64")], ids=["x86", "arm"]
)
def test_output_assembles_and_a_rerun_is_stable(text, isa, triple, opts):
    first = _run(text, isa=isa, **opts)
    assert first != text
    assert "the author's note" in first
    assert _bytes(first, triple) == _bytes(text, triple)
    assert _run(first, isa=isa, **opts) == first
    # A run with other options in between restores the first output.
    if not opts.get("block"):
        assert _run(_run(first, isa=isa, docs=False), isa=isa, **opts) == first


@needs_tools
def test_each_statement_of_a_line_has_its_row_and_its_record():
    line = "\taddl %eax, %ebx; addps %xmm0, %xmm1"
    row = _run(line + "\n", isa="x86")
    assert row.index("Summary of addl.") < row.index("Summary of addps.")
    records = json.loads(_run(line + "\n", isa="x86", fmt="json"))
    assert [(r["mnemonic"], r["line"], r["source"]) for r in records] == [
        ("addl", 1, line),
        ("addps", 1, line),
    ]


@needs_tools
@pytest.mark.parametrize(
    "line",
    [
        ".L1:\taddl %eax, %ebx",
        "\t/* why */ addl %eax, %ebx",
        "\tlock; addl %eax, (%rdi)",
        "\t{evex} vaddps %ymm1, %ymm2, %ymm3",
    ],
)
def test_text_before_the_mnemonic_does_not_hide_it(line):
    [record] = json.loads(_run(line + "\n", isa="x86", fmt="json"))
    assert record["mnemonic"] in ("addl", "vaddps")


@needs_tools
def test_a_semicolon_comment_and_a_string_get_no_row():
    nasm = "; add the counts\n\tadd eax, ebx ; add it\n"
    [record] = json.loads(_run(nasm, isa="x86", fmt="json"))
    assert record["line"] == 2
    assert _run('\t.ascii "a; add"\n') == '\t.ascii "a; add"\n'


def test_a_full_line_block_row_gives_way_and_a_comment_stays():
    text = "\t# why this add\n\taddl %eax, %ebx\n"
    first = _run(text, isa="x86", block=True)
    assert first.count("\n") == 3 and first.startswith("\t# why this add\n")
    other = _run(first, isa="x86", block=True, docs=False)
    assert other.count("\n") == 3 and "Summary" not in other


def test_an_old_hash_row_on_an_arm_line_becomes_a_slash_row():
    new = _run("\tadd x0, x1, x2\n", isa="arm")
    assert "   // Summary of add." in new
    assert _run(new.replace("   // ", "   # "), isa="arm") == new


GNU_LISTING = """\

s.o:     file format elf64-x86-64

Disassembly of section .text:

0000000000000000 <f>:
int f(int x, int y) {
  if (x > y) return x;
  add it; ret
  call the function g(x)
\t// movl is not needed
   0:\t01 fb                \taddl   %edi,%ebx
   2:\tc3                   \tret
"""


@pytest.mark.parametrize("skip", [0, 5], ids=["whole", "from the symbol line"])
def test_source_lines_of_a_listing_get_no_row(skip):
    listing = "".join(GNU_LISTING.splitlines(keepends=True)[skip:])
    records = json.loads(_run(listing, isa="x86", fmt="json"))
    assert [r["mnemonic"] for r in records] == ["addl", "ret"]
    kept = _run(listing, isa="x86").splitlines()[:-2]
    assert kept == listing.splitlines()[:-2]


@needs_tools
def test_broadcast_of_an_intel_listing_picks_the_broadcast_row(tmp_path):
    column = "62 f1 7c 48 58 07"  # vaddps zmm0,zmm0,[rdi]
    broadcast = "62 f1 7c 58 58 07"
    iform = _iform(column.replace(" ", ""))
    forms = ["VADDPS (ZMM, ZMM, M32_1to16)", "VADDPS (ZMM, ZMM, M512)"]
    db = _db([_x86_row(form, iform) for form in forms], tmp_path)
    lines = [
        ("vaddps zmm0,zmm0,DWORD BCST [rdi]", broadcast),
        ("vaddps zmm0,zmm0,ZMMWORD PTR [rdi]", column),
    ]
    results = identify_lines(lines, catalog_path=db, fallback_family="x86")
    assert ["1to16" in result.row.db_key for result in results] == [True, False]


@pytest.mark.parametrize("stdin", [False, True], ids=["file", "stdin"])
def test_the_command_keeps_each_byte_of_the_input(monkeypatch, tmp_path, stdin):
    # Latin-1, U+2028, NEL and a form feed: none of them ends a line.
    line = "\taddl %eax, %ebx  # caf".encode() + b"\xe9 " + "a\u2028b\x85c\x0cd".encode()
    source = tmp_path / "a.s"
    source.write_bytes(line + b"\n")
    monkeypatch.setattr(cli, "ensure_runtime", lambda *_a, **_k: None)
    monkeypatch.setattr(cli, "open_db", lambda *_a, **_k: nullcontext(_FakeConn()))
    args = ["annotate", "-" if stdin else str(source), "--isa", "x86", "-o", "-"]
    result = CliRunner().invoke(cli.app, args, input=source.read_bytes() if stdin else None)
    assert result.exit_code == 0, result.output
    assert line + b"   # Summary of addl." in result.stdout_bytes
