"""Issue #76 class: x87 lines keep their byte-proven form.

``fld %st(0)`` must resolve to the register form FLD (ST0, ST(0), ST),
never the M32 form: the catalog holds a RISC-V row keyed ``fld`` and an
ARM row keyed ``RET``, and an x87 stack-register operand cast no
architecture vote, so the exact-name gate read the line as undecided,
dropped the byte-proven x86 key, and the fallback form matcher scored
the register operand as memory and picked the M32 row. Only spellings
that cannot be a label vote: the %-prefixed %st, %st0-%st7,
%st(0)-%st(7) (AT&T) and the Intel st(0)-st(7). A bare st or st0-st7
is a possible branch target and does not vote. Real-tool tests skip
when llvm-mc is absent or the catalog is missing.
"""

from pathlib import Path

import pytest

from simdref import lsp
from simdref.asm_identity import _tool_path
from simdref.models import Catalog, InstructionRecord, SourceVersion
from simdref.storage import SQLITE_PATH, build_sqlite, open_db

LLVM_MC = _tool_path("SIMDREF_LLVM_MC", "llvm-mc")
needs_tools = pytest.mark.skipif(not LLVM_MC, reason="llvm-mc absent (set SIMDREF_LLVM_MC)")
needs_catalog = pytest.mark.skipif(
    not Path(SQLITE_PATH).exists(), reason=f"catalog absent ({SQLITE_PATH})"
)
FLD_ST_KEY = "x86:fld (st0, st(0), st)"

X87_REG_CASES = [
    # (spelling, %-prefixed, unambiguously a stack register)
    ("st", True, True),
    ("st", False, False),
    ("st0", True, True),
    ("st0", False, False),
    ("st1", True, True),
    ("st(3)", True, True),
    ("st(3)", False, True),  # the Intel register spelling; a label takes no (disp) form
    ("st(8)", False, False),
    ("st(10)", False, False),
    ("zz0", True, False),  # any other three-character spelling is not st0-st7
]


@pytest.mark.parametrize(("spelling", "prefixed", "is_reg"), X87_REG_CASES)
def test_x87_register_spellings(spelling, prefixed, is_reg):
    # A branch target named st or st0 is a label, not a register: only the
    # %-prefixed and the parenthesized spellings may vote (issue #76 review).
    assert lsp._x87_reg(spelling, prefixed) is is_reg


def test_att_x87_operand_votes_x86():
    arch, _classes, _reverse, _weak = lsp._classify_line("%st(0)", False)
    assert arch == frozenset({"x86"})


def test_intel_x87_operand_votes_x86():
    arch, *_ = lsp._classify_line("st(0)", True)
    assert arch == frozenset({"x86"})


def _collision_catalog(tmp_path: Path) -> str:
    """Minimal catalog: the RISC-V ``fld`` row the gate collides with and
    the x86 register row the bytes prove. Returns the x86 row's db_key."""
    riscv_fld = InstructionRecord(mnemonic="fld", form="fld", summary="Load.", architecture="riscv")
    x86_fld = InstructionRecord(
        mnemonic="fld",
        form="FLD (ST0, ST(0), ST)",
        summary="Load Floating-Point Value.",
        architecture="x86",
    )
    build_sqlite(
        Catalog(
            intrinsics=[],
            instructions=[riscv_fld, x86_fld],
            sources=[
                SourceVersion(source="t", version="t", fetched_at="2025-01-01", url="test://")
            ],
            generated_at="2025-01-01",
        ),
        tmp_path / "catalog.db",
    )
    return x86_fld._db_key


@pytest.mark.parametrize(
    ("text", "intel"),
    [
        ("fld %st(0)", False),  # the issue's spelling: undecided without the vote
        ("fld st(0)", True),  # Intel parenthesized spelling
        ("fld st", True),  # Intel top-of-stack spelling; the intel flag decides
    ],
)
def test_gate_keeps_the_byte_proven_register_row(monkeypatch, tmp_path, text, intel):
    # Always-run: the byte-identity batch is stubbed, so the gate itself is
    # what is tested. Before the fix the AT&T case returned [None]: the
    # RISC-V "fld" row won the exact-name collision on the undecided line.
    slot = _collision_catalog(tmp_path)
    monkeypatch.setattr(
        lsp,
        "_identity_batch",
        lambda texts, vote, syntax, byte_cols, catalog, mtime_ns: (slot,) * len(texts),
    )
    conn = open_db(tmp_path / "catalog.db")
    try:
        assert lsp.identity_keys([text], intel, conn) == [slot]
    finally:
        conn.close()


@pytest.mark.parametrize(
    ("text", "intel"),
    [
        ("fld %st(0)", False),
        ("fld st(0)", True),
        ("fld st", True),
    ],
)
@needs_tools
@needs_catalog
def test_identity_keeps_its_byte_proven_register_form(text, intel):
    # Integration: the real assemblers and the installed catalog.
    conn = open_db(SQLITE_PATH)
    try:
        assert lsp.identity_keys([text], intel, conn) == [FLD_ST_KEY]
    finally:
        conn.close()
