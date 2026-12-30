"""Lines that compilers print for which the catalog has no row or llvm-mc another spelling."""

from __future__ import annotations

import json

import pytest

from simdref import annotate as annotate_mod
from simdref import asm_identity
from simdref.annotate import AnnotateOptions, annotate_stream


class _FakeConn:
    def close(self):
        pass


@pytest.fixture(autouse=True)
def _empty_catalog(monkeypatch):
    monkeypatch.setattr(annotate_mod, "lookup", lambda *_, **__: [])
    monkeypatch.setattr(annotate_mod, "identity_keys", lambda texts, *_, **__: [None] * len(texts))


def _annotate(line, **options):
    return "".join(annotate_stream([line], opts=AnnotateOptions(**options), conn=_FakeConn()))


@pytest.mark.parametrize(
    ("isa", "line", "text"),
    [
        ("x86", "ffreep %st(0)", "Free an x87 register and pop the stack. No measured row."),
        ("riscv", "call foo@plt", "Macro: auipc, jalr. The cost depends on the target."),
        ("riscv", "tail foo", "Macro: auipc, jalr. The cost depends on the target."),
        ("riscv", "la a0, foo", "Macro: auipc, then addi or ld."),
        ("riscv", "lla a0, .L1", "Macro: auipc, addi."),
        ("riscv", "jump .L1, t0", "Macro: auipc, jalr. The cost depends on the target."),
        ("riscv", "la.tls.gd a0, foo", "Macro: auipc, addi."),
        ("riscv", "la.tls.ie a0, foo", "Macro: auipc, ld."),
        ("riscv", "li a0, 0x12345678", "Macro: lui, addi and slli as the value needs."),
    ],
)
def test_a_line_without_a_row_has_a_text(isa, line, text):
    first = _annotate(f"\t{line}\n", isa=isa)
    assert first == f"\t{line}   # {text}\n"
    assert _annotate(first, isa=isa) == first
    (record,) = json.loads(_annotate(f"\t{line}\n", isa=isa, fmt="json"))
    assert (record["known"], record["annotation"]) == (True, text)


@pytest.mark.parametrize("isa", ["x86", "arm"])
def test_the_macro_text_is_for_risc_v_only(isa):
    assert _annotate("\tla a0, foo\n", isa=isa).endswith(" ??\n")


def test_gcc_spelling_of_a_movi_byte_assembles():
    llvm_mc = asm_identity._tool_path("SIMDREF_LLVM_MC", "llvm-mc")
    if llvm_mc is None:
        pytest.skip("llvm-mc is not installed")
    lines = [
        "movi v0.16b, 0xfffffffffffffffb",
        "movi v0.16b, 0xfb",
        "movi v0.2d, 0xffffffffffffffff",
        "movi v0.2d, 0xff",
    ]
    runs = asm_identity._probe_all_triples(lines, llvm_mc)[("aarch64", "att")]
    gcc, byte, ones, low = (run["bytes"] for run in runs)
    assert gcc == byte
    assert ones != low
